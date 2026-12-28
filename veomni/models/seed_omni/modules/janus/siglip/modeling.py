"""Janus SigLIP vision tower + aligner — HF-native :class:`PretrainedOmniModule`."""

from typing import Any, Dict, List, Optional

import torch
from transformers.models.janus.modeling_janus import JanusVisionAlignerMLP, JanusVisionModel

from veomni.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from veomni.distributed.sequence_parallel import gather_outputs, slice_input_tensor

from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem, iter_desired_items
from ...module_modeling_base import PretrainedOmniModule
from .configuration import JanusSiglipConfig
from .processing import JanusSiglipPreprocessor, JanusSiglipProcessor


class InferenceMixin:
    """FSM ``generate`` — HF ``GenerationMixin`` analog.

    Listed *before* :class:`~...module_modeling_base.PretrainedOmniModule` in
    :class:`JanusSiglip`'s bases for consistency with every other module's
    native / accelerated split (this module has no reset/finalize override
    to worry about shadowing — see the sibling ``janus/llama`` and
    ``janus/vqvae`` ``modeling.py`` docstrings for the MRO rationale where it
    does matter).
    """

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        pending = [part for part in conversation_list if part.type == "image" and part.role != "assistant"]
        if not pending:
            return {"conversation_list": conversation_list}
        pixel_values = torch.stack([part.value for part in pending], dim=0).to(self.device, self.dtype)

        embeds = self._encode_pixel_values(pixel_values)
        for part, emb in zip(pending, embeds, strict=True):
            part.value = emb if emb.dim() == 2 else emb.squeeze(0)

        return {"conversation_list": conversation_list}


class TrainingMixin(TrainingModuleMixin):
    """Training-graph hooks — depends on :class:`JanusSiglip` modeling APIs."""

    config: JanusSiglipConfig
    device: torch.device
    dtype: torch.dtype

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None
        self._sp_own_len: Optional[int] = None

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        # The graph hands a node the whole batch; this hook owns only the carrier.
        # Swallowing the rest keeps framework metadata (``ds_idx`` / ``source_name``,
        # which ``WeightedMultiSourceDataset`` appends) and any sibling module's
        # keys from failing the call.
        del kwargs
        self._conversation_carrier = conversation_list
        items = list(iter_desired_items(conversation_list, types=["image"], exclude_roles=["assistant"]))
        pixel_values = torch.stack([it.value for it in items], dim=0).to(
            device=self.device, dtype=self.dtype, non_blocking=True
        )
        is_dummy_flag = all(it.is_dummy for it in items)
        self._metric_meter_stash_tokens(int(pixel_values.shape[0]))

        if get_parallel_state().sp_size > 1:
            self._sp_own_len = pixel_values.size(0)
            pixel_values = slice_input_tensor(pixel_values, dim=0, padding=True, group=get_parallel_state().sp_group)
        # ``is_dummy`` travels with the slice: ``forward`` uses it to skip the real
        # tower for an all-dummy batch (only an FSDP2 wrap needs the anchor).
        return {"pixel_values": pixel_values, "is_dummy": is_dummy_flag}

    def _metric_meter_stash_tokens(self, num_images: int) -> None:
        cfg = self.config.vision_config
        patches = (cfg.image_size // cfg.patch_size) ** 2
        self.metric_meter_set_seqlens("forward", [patches] * num_images)

    @post_forward("forward")
    def forward_post(self, image_embeds: torch.Tensor) -> Dict[str, Any]:
        if get_parallel_state().sp_size > 1:
            image_embeds = gather_outputs(image_embeds, gather_dim=0, group=get_parallel_state().sp_group)
            image_embeds = image_embeds.narrow(0, 0, self._sp_own_len)
        conversation = self._conversation_carrier
        self._conversation_carrier = None
        items = list(iter_desired_items(conversation, types=["image"], exclude_roles=["assistant"]))
        for item, emb in zip(items, image_embeds, strict=True):
            item.value = emb
        return {"conversation_list": conversation}

    def dummy_inputs(self) -> Dict[str, Any]:
        cfg = self.config.vision_config
        return {
            "pixel_values": torch.zeros(cfg.num_channels, cfg.image_size, cfg.image_size, dtype=self.dtype),
        }


class MeterMixin(MetricMeterMixin):
    config: JanusSiglipConfig

    def estimate_flops(self, seqlens: list[int]) -> float:
        cfg = self.config.vision_config
        dim = cfg.hidden_size
        num_layers = cfg.num_hidden_layers
        num_heads = cfg.num_attention_heads
        head_dim = dim // num_heads
        in_channels = getattr(cfg, "num_channels", 3)
        intermediate_size = int(dim * cfg.mlp_ratio)

        patch_embed_n = dim * in_channels * cfg.patch_size * cfg.patch_size
        attn_linear_n = dim * 4 * dim
        mlp_n = dim * intermediate_size * 2
        dense_n = patch_embed_n + (attn_linear_n + mlp_n) * num_layers

        tokens = sum(seqlens)
        seqlen_sq = sum(s * s for s in seqlens)
        dense_flops = 6 * dense_n * tokens
        attn_flops = 12 * seqlen_sq * head_dim * num_heads * num_layers
        return (dense_flops + attn_flops) / 1e12

    config: JanusSiglipConfig

    _image_processor: JanusSiglipProcessor


class JanusSiglip(TrainingMixin, MeterMixin, BaseMixin, InferenceMixin, PretrainedOmniModule):
    """SigLIP vision tower + MLP aligner for image understanding."""

    config_class = JanusSiglipConfig
    image_processor_class = JanusSiglipProcessor
    preprocessor_class = JanusSiglipPreprocessor
    base_model_prefix = "janus_siglip"
    main_input_name = "pixel_values"
    _no_split_modules = ["JanusVisionEncoderLayer"]
    supports_gradient_checkpointing = True
    # The tower runs through VeOmni's patched attention, which takes the selected
    # backend explicitly; HF gates each spelling on these flags.
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True

    def __init__(self, config: JanusSiglipConfig):
        super().__init__(config)
        self.config = config
        self.vision_model = JanusVisionModel(self.config.vision_config)
        self.aligner = JanusVisionAlignerMLP(self.config.vision_config)

        self._image_processor: Optional[Any] = None
        self.post_init()

    def _dummy_image_embeds(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Zero-row placeholder embeds for an FSDP dummy forward.

        One row per patch, so the shape matches what ``_encode_pixel_values``
        returns without running the vision tower.
        """
        cfg = self.config.vision_config
        b, _, h, w = pixel_values.shape
        num_patches = (h // cfg.patch_size) * (w // cfg.patch_size)
        return pixel_values.new_zeros(b, num_patches, cfg.projection_dim)

    def _encode_pixel_values(
        self, pixel_values: torch.Tensor
    ) -> torch.Tensor:  # ``skip_ulysses`` on the SP path: the accelerated ``forward_pre`` slices
        # the image **batch** across the SP group, so each rank's rows are whole
        # images, not a sequence shard. Letting attention gather along the token
        # axis would splice patches from different images into one sequence and
        # silently corrupt both embeddings and gradients. Under SP the caller
        # all-gathers the batch back in ``forward_post``, so no Ulysses exchange
        # belongs inside the tower. Without SP the flag is a no-op.
        skip_ulysses = is_parallel_state_initialized() and get_parallel_state().sp_size > 1
        vision_out = self.vision_model(pixel_values, return_dict=True, skip_ulysses=skip_ulysses)
        return self.aligner(vision_out.last_hidden_state)

    def forward(
        self,
        pixel_values: Optional[torch.Tensor],
        is_dummy: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if is_dummy and not (self.training and is_parallel_state_initialized() and get_parallel_state().fsdp_enabled):
            image_embeds = self._dummy_image_embeds(pixel_values)
        else:
            image_embeds = self._encode_pixel_values(pixel_values)
        return {"image_embeds": image_embeds}


__all__ = ["InferenceMixin", "JanusSiglip"]
