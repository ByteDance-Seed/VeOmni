"""BAGEL SigLIP NaViT vision encoder.

The training node is ``bagel_siglip_navit.forward``. It receives local
patchified image tensors from the training hooks on this class, runs SigLIP/NaViT attention,
projects features to the Bagel MoT hidden size, adds visual position embeddings,
and returns ``{"image_embeds": ..., "token_lens": ...}``. The post-hook writes
those feature spans back to the image ``ConversationItem.value`` fields.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from transformers.activations import ACT2FN

from veomni.ops import VeomniOp

from ......distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from ......distributed.sequence_parallel import gather_outputs
from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem, iter_desired_items
from ...module_modeling_base import PretrainedOmniModule
from ..position_embedding import PositionEmbedding
from ..sources import BAGEL_CONTEXT_KEY, BAGEL_SIGLIP_CONTEXT
from .configuration import BagelSiglipNavitConfig
from .processing import _OMNI_POSITION_IDS, _OMNI_TOKEN_LEN, BagelSiglipNavitPreprocessor, BagelSiglipNavitProcessor


def select_siglip_image_items(
    conversation_list: list[list[ConversationItem]] | None,
) -> list[ConversationItem]:
    """Select BAGEL SigLIP image carriers (training + inference)."""
    if conversation_list is None:
        raise ValueError("BagelSiglipNavit requires conversation_list to select image items.")

    return list(
        iter_desired_items(
            conversation_list,
            types=["image"],
            meta={BAGEL_CONTEXT_KEY: [BAGEL_SIGLIP_CONTEXT]},
        )
    )


def siglip_inputs_from_preprocessed_items(
    image_items: list[ConversationItem],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Build NaViT forward inputs from CPU-preprocessed image items."""
    token_lens = torch.tensor(
        [int(item.meta[_OMNI_TOKEN_LEN]) for item in image_items],
        dtype=torch.int32,
        device=device,
    )
    return {
        "patchified_pixel_values": torch.cat([item.value for item in image_items], dim=0).to(
            device=device, dtype=dtype, non_blocking=True
        ),
        "patchified_position_ids": torch.cat(
            [item.meta[_OMNI_POSITION_IDS] for item in image_items],
            dim=0,
        ).to(device=device, dtype=torch.long, non_blocking=True),
        "cu_seqlens": torch.nn.functional.pad(torch.cumsum(token_lens, dim=0), (1, 0)).to(torch.int32),
        "max_seqlen": int(token_lens.max().item()),
        "token_lens": token_lens,
    }


def scatter_siglip_image_embeds(
    image_items: list[ConversationItem],
    image_embeds: torch.Tensor,
    token_lens: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Scatter NaViT outputs back onto conversation image items."""
    offset = 0
    lengths = token_lens.detach().cpu().reshape(-1).tolist()
    for item, length in zip(image_items, lengths, strict=True):
        item.value = image_embeds[offset : offset + int(length)].to(device=device, dtype=dtype)
        item.meta[BAGEL_CONTEXT_KEY] = BAGEL_SIGLIP_CONTEXT
        offset += int(length)

    if offset != int(image_embeds.shape[0]):
        raise RuntimeError("BAGEL SigLIP token count mismatch during feature scatter.")


class InferenceMixin:
    """FSM ``generate`` — HF ``GenerationMixin`` analog.

    Listed *before* :class:`~...module_modeling_base.PretrainedOmniModule` in
    :class:`BagelSiglipNavit`'s bases so its ``generate`` wins over the no-op
    default (see ``janus/llama/modeling.py`` for the full MRO rationale).
    """

    def generate(
        self,
        conversation_list: list[ConversationItem] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Encode SigLIP context images and scatter visual embeddings onto ``conversation_list``."""
        del kwargs
        batched = [conversation_list]
        image_items = select_siglip_image_items(batched)
        if not image_items:
            return {"conversation_list": conversation_list}

        inputs = siglip_inputs_from_preprocessed_items(image_items, device=self.device, dtype=self.dtype)
        outputs = self.forward(**inputs)
        token_lens = outputs.get("token_lens", inputs["token_lens"])
        scatter_siglip_image_embeds(
            image_items,
            outputs["image_embeds"],
            token_lens,
            device=self.device,
            dtype=self.dtype,
        )
        return {"conversation_list": batched[0]}


def _module_weight(module: nn.Module) -> torch.Tensor:
    """Return the underlying weight parameter for plain or LoRA-wrapped modules."""
    return getattr(module, "base_layer", module).weight


class TrainingMixin(TrainingModuleMixin):
    """Training-graph hooks — depends on :class:`BagelSiglipNavit` modeling APIs."""

    config: BagelSiglipNavitConfig
    device: torch.device
    dtype: torch.dtype

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: list[list[ConversationItem]] | None = None
        self._image_items: list[ConversationItem] = []
        self._sp_image_count: int | None = None
        self._sp_token_count: int | None = None

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: list[list[ConversationItem]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Select preprocessed SigLIP image items and slice across Ulysses SP ranks if enabled."""
        del kwargs
        self._conversation_carrier = conversation_list

        self._image_items = select_siglip_image_items(conversation_list)
        out = siglip_inputs_from_preprocessed_items(self._image_items, device=self.device, dtype=self.dtype)
        self.metric_meter_set_seqlens(
            "forward",
            self._metric_sample_token_lens(conversation_list),
            image_seqlens=[int(item.meta[_OMNI_TOKEN_LEN]) for item in self._image_items],
        )

        ps = get_parallel_state()
        if ps.sp_size == 1:
            self._sp_image_count = None
            self._sp_token_count = None
            return out

        if ps.cp_size != 1:
            raise ValueError(f"BAGEL SigLIP NaViT training supports Ulysses groups only; got cp_size={ps.cp_size}.")

        token_lens = out["token_lens"]
        image_count = int(token_lens.numel())
        if image_count == 0:
            raise ValueError("BAGEL SigLIP NaViT SP requires at least one real or dummy image.")
        self._sp_image_count = image_count
        self._sp_token_count = int(token_lens.sum().item())

        pad_images = (-image_count) % ps.sp_size
        if pad_images:
            token_lens = torch.cat((token_lens, token_lens.new_ones(pad_images)), dim=0)
            out["patchified_pixel_values"] = torch.cat(
                (
                    out["patchified_pixel_values"],
                    out["patchified_pixel_values"].new_zeros((pad_images, *out["patchified_pixel_values"].shape[1:])),
                ),
                dim=0,
            )
            out["patchified_position_ids"] = torch.cat(
                (
                    out["patchified_position_ids"],
                    out["patchified_position_ids"].new_zeros((pad_images, *out["patchified_position_ids"].shape[1:])),
                ),
                dim=0,
            )

        images_per_rank = int(token_lens.numel()) // ps.sp_size
        image_start = ps.sp_rank * images_per_rank
        image_end = image_start + images_per_rank
        full_cu_seqlens = torch.nn.functional.pad(torch.cumsum(token_lens, dim=0), (1, 0))
        token_start = int(full_cu_seqlens[image_start].item())
        token_end = int(full_cu_seqlens[image_end].item())
        local_token_lens = token_lens[image_start:image_end].contiguous()
        return {
            "patchified_pixel_values": out["patchified_pixel_values"][token_start:token_end].contiguous(),
            "patchified_position_ids": out["patchified_position_ids"][token_start:token_end].contiguous(),
            "cu_seqlens": torch.nn.functional.pad(torch.cumsum(local_token_lens, dim=0), (1, 0)).to(torch.int32),
            "max_seqlen": int(local_token_lens.max().item()),
            "token_lens": local_token_lens,
        }

    @post_forward("forward")
    def forward_post(
        self,
        image_embeds: torch.Tensor,
        token_lens: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Gather SP image feature shards and scatter ``image_embeds`` onto conversation items."""
        if token_lens is None:
            raise ValueError("BagelSiglipNavit.forward_post requires token_lens for non-dummy outputs.")

        ps = get_parallel_state()
        if ps.sp_size > 1:
            if self._sp_image_count is None or self._sp_token_count is None:
                raise RuntimeError("BAGEL SigLIP NaViT SP image shape was not initialized.")
            image_embeds = gather_outputs(image_embeds, gather_dim=0, group=ps.sp_group)
            token_lens = gather_outputs(token_lens, gather_dim=0, group=ps.sp_group)
            image_embeds = image_embeds.narrow(0, 0, self._sp_token_count)
            token_lens = token_lens.narrow(0, 0, self._sp_image_count)

        conversation = self._conversation_carrier
        image_items = self._image_items
        self._conversation_carrier = None
        self._image_items = []
        self._sp_image_count = None
        self._sp_token_count = None

        scatter_siglip_image_embeds(
            image_items,
            image_embeds,
            token_lens,
            device=self.device,
            dtype=self.dtype,
        )
        return {"conversation_list": conversation}

    def _metric_sample_token_lens(
        self,
        conversation_list: list[list[ConversationItem]],
    ) -> list[int]:
        """Sum SigLIP patch token lengths per sample for FLOPs metering."""
        sample_lens: list[int] = []
        for sample in conversation_list:
            sample_len = 0
            # SigLIP encodes per image, including dummy carriers, but
            # multi-source metering needs one aggregated length per sample.
            for item in iter_desired_items(
                [sample], types=["image"], meta={BAGEL_CONTEXT_KEY: [BAGEL_SIGLIP_CONTEXT]}
            ):
                sample_len += int(item.meta[_OMNI_TOKEN_LEN])
            sample_lens.append(sample_len)
        return sample_lens


class MeterMixin(MetricMeterMixin):
    """Per-module training trace for BAGEL SigLIP NaViT."""

    config: BagelSiglipNavitConfig

    def metric_meter_set_seqlens(
        self,
        method: str,
        seqlens: list[int],
        *,
        image_seqlens: list[int] | None = None,
    ) -> None:
        """Stash per-sample ``seqlens`` plus per-image ``image_seqlens`` for attention FLOPs."""
        super().metric_meter_set_seqlens(method, seqlens)
        if not hasattr(self, "_metric_full_image_seqlens"):
            self._metric_full_image_seqlens: dict[str, list[int]] = {}
        resolved_image_seqlens = seqlens if image_seqlens is None else image_seqlens
        self._metric_full_image_seqlens[method] = [int(s) for s in resolved_image_seqlens]

    def _metric_meter_image_seqlen_buffer(self) -> list[int]:
        if not hasattr(self, "_metric_meter_image_seqlens"):
            self._metric_meter_image_seqlens: list[int] = []
        return self._metric_meter_image_seqlens

    def metric_meter_add(self, method: str) -> None:
        """Move stashed per-sample and per-image token lengths into the step buffers."""
        super().metric_meter_add(method)
        image_stash = getattr(self, "_metric_full_image_seqlens", None)
        if image_stash:
            self._metric_meter_image_seqlen_buffer().extend(image_stash.get(method, []))
            image_stash.clear()

    def metric_meter_collect(self) -> tuple[float, list[int]]:
        """Return ``(theoretical_flops, sample_seqlens)`` using per-image lengths for attention FLOPs."""
        seqlens = self._metric_meter_seqlen_buffer()
        self._metric_meter_seqlens = []
        image_seqlens = self._metric_meter_image_seqlen_buffer()
        self._metric_meter_image_seqlens = []
        return self.estimate_flops(seqlens, image_seqlens=image_seqlens), seqlens

    def estimate_flops(
        self,
        seqlens: list[int],
        *,
        image_seqlens: list[int] | None = None,
    ) -> float:
        """Estimate TFLOPs for the SigLIP-NaViT encoder and MLP connector over ``seqlens``."""
        cfg = self.config
        dim = cfg.hidden_size
        heads = cfg.num_attention_heads
        head_dim = dim // heads
        patch_embed_n = dim * cfg.num_channels * cfg.patch_size * cfg.patch_size
        attn_linear_n = dim * 4 * dim
        mlp_n = dim * cfg.intermediate_size * 2
        connector_n = dim * cfg.output_size + cfg.output_size * cfg.output_size
        dense_n = patch_embed_n + (attn_linear_n + mlp_n) * cfg.num_hidden_layers + connector_n
        if image_seqlens is None:
            buffered = getattr(self, "_metric_meter_image_seqlens", None)
            stashed = getattr(self, "_metric_full_image_seqlens", {}).get("forward")
            if buffered and sum(buffered) == sum(seqlens):
                attn_seqlens = buffered
            elif stashed and sum(stashed) == sum(seqlens):
                attn_seqlens = stashed
            else:
                attn_seqlens = seqlens
        else:
            attn_seqlens = image_seqlens
        tokens = sum(seqlens)
        seqlen_sq = sum(length * length for length in attn_seqlens)
        dense_flops = 6 * dense_n * tokens
        attn_flops = 12 * seqlen_sq * head_dim * heads * cfg.num_hidden_layers
        return (dense_flops + attn_flops) / 1e12


class BagelSiglipNavit(TrainingMixin, MeterMixin, BaseMixin, InferenceMixin, PretrainedOmniModule):
    config_class = BagelSiglipNavitConfig
    image_processor_class = BagelSiglipNavitProcessor
    preprocessor_class = BagelSiglipNavitPreprocessor
    base_model_prefix = "bagel_siglip_navit"
    main_input_name = "patchified_pixel_values"
    _no_split_modules = ["BagelSiglipEncoderLayer"]
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = True

    def __init__(self, config: BagelSiglipNavitConfig) -> None:
        super().__init__(config)
        self.vision_model = BagelSiglipVisionTransformer(config)
        self.connector = MLPConnector(config.hidden_size, config.output_size, config.connector_act)
        self.vit_pos_embed = PositionEmbedding(config.vit_max_num_patch_per_side, config.output_size)
        self._image_processor: BagelSiglipNavitProcessor = None
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, PositionEmbedding):
            module.reset_parameters()
            return
        super()._init_weights(module)

    @property
    def _vit_device(self) -> torch.device:
        return _module_weight(self.vision_model.embeddings.patch_embedding).device

    @property
    def _connector_device(self) -> torch.device:
        return _module_weight(self.connector.fc1).device

    @property
    def _pos_embed_device(self) -> torch.device:
        return self.vit_pos_embed.pos_embed.device

    def forward(  # type: ignore[override]
        self,
        patchified_pixel_values: torch.Tensor,
        patchified_position_ids: torch.LongTensor,
        cu_seqlens: torch.IntTensor,
        max_seqlen: int,
        token_lens: torch.IntTensor,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Isolate SP-sharded attention dropout RNG from downstream modules when enabled.

        Every SP rank runs the same sharded attention with a different dropout
        mask; without the fork, each rank advances the global generator by a
        different amount and the following modules diverge.
        """
        if (
            is_parallel_state_initialized()
            and get_parallel_state().sp_size > 1
            and self.training
            and float(getattr(self.config, "attention_dropout", 0.0)) > 0.0
        ):
            fork_kwargs: dict[str, Any] = (
                {"devices": []}
                if self.device.type == "cpu"
                else {"devices": [self.device], "device_type": self.device.type}
            )
            with torch.random.fork_rng(**fork_kwargs):
                return self._forward_encoder(
                    patchified_pixel_values,
                    patchified_position_ids,
                    cu_seqlens,
                    max_seqlen,
                    token_lens,
                    **kwargs,
                )
        return self._forward_encoder(
            patchified_pixel_values,
            patchified_position_ids,
            cu_seqlens,
            max_seqlen,
            token_lens,
            **kwargs,
        )

    def _forward_encoder(  # type: ignore[override]
        self,
        patchified_pixel_values: torch.Tensor,
        patchified_position_ids: torch.LongTensor,
        cu_seqlens: torch.IntTensor,
        max_seqlen: int,
        token_lens: torch.IntTensor,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        vit_hidden = self._encode_patches(
            patchified_pixel_values=patchified_pixel_values,
            patchified_position_ids=patchified_position_ids,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        image_embeds = self._project_with_position(
            vit_hidden=vit_hidden,
            patchified_position_ids=patchified_position_ids,
        )
        return {"image_embeds": image_embeds, "token_lens": token_lens}

    def _encode_patches(
        self,
        *,
        patchified_pixel_values: torch.Tensor,
        patchified_position_ids: torch.LongTensor,
        cu_seqlens: torch.IntTensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        patchified_pixel_values = patchified_pixel_values.to(device=self._vit_device, dtype=self.dtype)
        patchified_position_ids = patchified_position_ids.to(device=self._vit_device, dtype=torch.long)
        cu_seqlens = cu_seqlens.to(device=self._vit_device, dtype=torch.int32)
        return self.vision_model(
            patchified_pixel_values=patchified_pixel_values,
            patchified_position_ids=patchified_position_ids,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )

    def _project_with_position(
        self,
        *,
        vit_hidden: torch.Tensor,
        patchified_position_ids: torch.LongTensor,
    ) -> torch.Tensor:
        fc1_weight = _module_weight(self.connector.fc1)
        vit_hidden = vit_hidden.to(device=fc1_weight.device, dtype=fc1_weight.dtype)
        patchified_position_ids = patchified_position_ids.to(device=self._pos_embed_device)
        image_embeds = self.connector(vit_hidden)
        return image_embeds + self.vit_pos_embed(patchified_position_ids).to(
            device=image_embeds.device,
            dtype=image_embeds.dtype,
        )


class RotaryEmbedding2D(nn.Module):
    def __init__(self, dim: int, max_h: int, max_w: int, base: int = 10000) -> None:
        super().__init__()
        freq = torch.arange(0, dim, 2, dtype=torch.int64).float() / dim
        inv_freq = 1.0 / (base**freq)

        grid_h = torch.arange(0, max_h).to(inv_freq.dtype)
        grid_h = grid_h[:, None].repeat(1, max_w)

        grid_w = torch.arange(0, max_w).to(inv_freq.dtype)
        grid_w = grid_w[None, :].repeat(max_h, 1)

        cos_h, sin_h = self._forward_one_side(grid_h, inv_freq)
        cos_w, sin_w = self._forward_one_side(grid_w, inv_freq)

        self.register_buffer("cos_h", cos_h, persistent=False)
        self.register_buffer("sin_h", sin_h, persistent=False)
        self.register_buffer("cos_w", cos_w, persistent=False)
        self.register_buffer("sin_w", sin_w, persistent=False)

    @staticmethod
    def _forward_one_side(grid: torch.Tensor, inv_freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = grid[..., None] * inv_freq[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1).flatten(0, 1)
        return emb.cos(), emb.sin()


class MLPConnector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_act: str) -> None:
        super().__init__()
        self.activation_fn = ACT2FN[hidden_act]
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.activation_fn(self.fc1(hidden_states)))


class BagelSiglipVisionEmbeddings(nn.Module):
    def __init__(self, config: BagelSiglipNavitConfig) -> None:
        super().__init__()
        patch_dim = config.num_channels * config.patch_size * config.patch_size
        self.patch_embedding = nn.Linear(patch_dim, config.hidden_size, bias=True)
        self.position_embedding = (
            None if config.rope else nn.Embedding((config.image_size // config.patch_size) ** 2, config.hidden_size)
        )

    def forward(
        self,
        patchified_pixel_values: torch.Tensor,
        patchified_position_ids: torch.LongTensor,
    ) -> torch.Tensor:
        patch_weight = _module_weight(self.patch_embedding)
        patchified_pixel_values = patchified_pixel_values.to(
            device=patch_weight.device,
            dtype=patch_weight.dtype,
        )
        patch_embeds = self.patch_embedding(patchified_pixel_values)
        if self.position_embedding is None:
            return patch_embeds
        position_weight = _module_weight(self.position_embedding)
        position_ids = patchified_position_ids.to(device=position_weight.device, dtype=torch.long)
        position_embeds = self.position_embedding(position_ids)
        return patch_embeds + position_embeds.to(device=patch_embeds.device, dtype=patch_embeds.dtype)


class BagelSiglipAttention(nn.Module):
    def __init__(self, config: BagelSiglipNavitConfig) -> None:
        """Initialize NaViT self-attention projections and instance-local ``VeomniOp`` handles."""
        super().__init__()
        self.config = config
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_key_value_groups = 1
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = False
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)

        rope_impl = (
            config.ops_config.rotary_pos_emb_vision_implementation
            if "rotary_pos_emb_vision_implementation" in config.ops_implementation
            or "rotary_pos_emb_implementation" not in config.ops_implementation
            else config.ops_config.rotary_pos_emb_implementation
        )
        self.veomni_rope = VeomniOp("rope", "full", rope_impl)

        attn_impl = config.ops_config.attn_implementation
        if "attn_implementation" not in config.ops_implementation:
            try:
                self.veomni_attn = VeomniOp("attention", "standard", attn_impl)
            except RuntimeError:
                self.veomni_attn = VeomniOp("attention", "standard", "veomni_sdpa")
        else:
            self.veomni_attn = VeomniOp("attention", "standard", attn_impl)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.IntTensor,
        max_seqlen: int,
        cos_h: torch.Tensor | None = None,
        sin_h: torch.Tensor | None = None,
        cos_w: torch.Tensor | None = None,
        sin_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run varlen non-causal self-attention over packed NaViT patch tokens."""
        total_q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).view(total_q_len, self.num_heads, self.head_dim)
        key_states = self.k_proj(hidden_states).view(total_q_len, self.num_heads, self.head_dim)
        value_states = self.v_proj(hidden_states).view(total_q_len, self.num_heads, self.head_dim)

        if self.config.rope:
            if cos_h is None or sin_h is None or cos_w is None or sin_w is None:
                raise ValueError("2D RoPE tensors are required when BagelSiglipNavitConfig.rope=True.")
            qh, qw = query_states[:, :, : self.head_dim // 2], query_states[:, :, self.head_dim // 2 :]
            kh, kw = key_states[:, :, : self.head_dim // 2], key_states[:, :, self.head_dim // 2 :]
            cos_h = cos_h.to(device=query_states.device, dtype=query_states.dtype)
            sin_h = sin_h.to(device=query_states.device, dtype=query_states.dtype)
            cos_w = cos_w.to(device=query_states.device, dtype=query_states.dtype)
            sin_w = sin_w.to(device=query_states.device, dtype=query_states.dtype)
            qh, kh = self.veomni_rope(qh, kh, cos_h, sin_h)
            qw, kw = self.veomni_rope(qw, kw, cos_w, sin_w)
            query_states = torch.cat([qh, qw], dim=-1)
            key_states = torch.cat([kh, kw], dim=-1)

        attn_dtype = (
            torch.bfloat16
            if value_states.dtype == torch.float32 and "flash_attention" in self.veomni_attn.impl
            else value_states.dtype
        )
        query_states = query_states.to(attn_dtype).transpose(0, 1).unsqueeze(0)
        key_states = key_states.to(attn_dtype).transpose(0, 1).unsqueeze(0)
        value_states = value_states.to(attn_dtype).transpose(0, 1).unsqueeze(0)
        dropout = 0.0 if not self.training else self.attention_dropout

        attn_output, _ = self.veomni_attn(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask=None,
            scaling=self.scaling,
            dropout=dropout,
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=max_seqlen,
            max_length_k=max_seqlen,
            is_causal=False,
            skip_ulysses=True,
        )
        return self.out_proj(attn_output.reshape(total_q_len, -1).to(hidden_states.dtype))


class BagelSiglipMLP(nn.Module):
    def __init__(self, config: BagelSiglipNavitConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=True)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)
        self.activation_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.activation_fn(self.fc1(hidden_states)))


class BagelSiglipEncoderLayer(nn.Module):
    def __init__(self, config: BagelSiglipNavitConfig) -> None:
        super().__init__()
        self.self_attn = BagelSiglipAttention(config)
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = BagelSiglipMLP(config)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.IntTensor,
        max_seqlen: int,
        cos_h: torch.Tensor | None = None,
        sin_h: torch.Tensor | None = None,
        cos_w: torch.Tensor | None = None,
        sin_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.layer_norm1(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            cos_h=cos_h,
            sin_h=sin_h,
            cos_w=cos_w,
            sin_w=sin_w,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class BagelSiglipEncoder(nn.Module):
    def __init__(self, config: BagelSiglipNavitConfig) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        self.layers = nn.ModuleList([BagelSiglipEncoderLayer(config) for _ in range(config.num_hidden_layers)])

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        cu_seqlens: torch.IntTensor,
        max_seqlen: int,
        cos_h: torch.Tensor | None = None,
        sin_h: torch.Tensor | None = None,
        cos_w: torch.Tensor | None = None,
        sin_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = inputs_embeds
        for encoder_layer in self.layers:
            if self.gradient_checkpointing and self.training:
                hidden_states = self._gradient_checkpointing_func(
                    encoder_layer.__call__,
                    hidden_states,
                    cu_seqlens,
                    max_seqlen,
                    cos_h,
                    sin_h,
                    cos_w,
                    sin_w,
                )
            else:
                hidden_states = encoder_layer(
                    hidden_states,
                    cu_seqlens,
                    max_seqlen,
                    cos_h=cos_h,
                    sin_h=sin_h,
                    cos_w=cos_w,
                    sin_w=sin_w,
                )
        return hidden_states


class BagelSiglipVisionTransformer(nn.Module):
    def __init__(self, config: BagelSiglipNavitConfig) -> None:
        super().__init__()
        self.config = config
        self.embeddings = BagelSiglipVisionEmbeddings(config)
        if config.rope:
            max_size = config.image_size // config.patch_size
            dim_head = config.hidden_size // config.num_attention_heads
            self.rope = RotaryEmbedding2D(dim_head // 2, max_size, max_size)
        self.encoder = BagelSiglipEncoder(config)
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(
        self,
        patchified_pixel_values: torch.Tensor,
        patchified_position_ids: torch.LongTensor,
        cu_seqlens: torch.IntTensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        hidden_states = self.embeddings(
            patchified_pixel_values=patchified_pixel_values,
            patchified_position_ids=patchified_position_ids,
        )
        extra_inputs: dict[str, torch.Tensor] = {}
        if self.config.rope:
            rope_position_ids = patchified_position_ids.to(device=self.rope.cos_h.device, dtype=torch.long)
            extra_inputs.update(
                cos_h=self.rope.cos_h[rope_position_ids],
                sin_h=self.rope.sin_h[rope_position_ids],
                cos_w=self.rope.cos_w[rope_position_ids],
                sin_w=self.rope.sin_w[rope_position_ids],
            )
        last_hidden_state = self.encoder(
            inputs_embeds=hidden_states,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            **extra_inputs,
        )
        return self.post_layernorm(last_hidden_state)


__all__ = [
    "BagelSiglipNavit",
    "BagelSiglipNavitConfig",
    "InferenceMixin",
]
