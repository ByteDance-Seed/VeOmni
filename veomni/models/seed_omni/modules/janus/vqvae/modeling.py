"""Janus VQVAE codec + generation projection head.

``JanusVqvae(InferenceMixin, PretrainedOmniModule)`` — codec weights here;
encode/decode graph hooks on this class.

Call-site split
---------------
* :meth:`pre_forward` — stash ``conversation_list``; ``method="encode"`` pulls
  assistant ``image`` pixels, ``method="decode"`` assembles llama hidden rows +
  ``gen_ids`` labels.
* :meth:`encode` — ``pixel_values`` → ``image_embeds`` + ``vq_token_ids``.
* :meth:`decode` — training CE: ``hidden_states`` + ``labels`` → ``loss``.
* :meth:`post_forward` — write ``image_embeds`` / ``janus_vqvae_labels`` back onto
  ``conversation_list`` (encode path).

Graph entry points (YAML ``module: janus_vqvae.<method>``):

  ``encode``   — training encode node (pixels → image embeds + VQ ids).
  ``decode``   — training VQ cross-entropy loss head.
  ``generate`` — inference VQ AR step (lm_head → sample → embed → merge).
"""

from functools import partial
from typing import Any, Dict, List, Optional

import torch
import torch.distributed
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import FSDPModule
from transformers.models.janus.modeling_janus import (
    JanusVQVAE,
    JanusVQVAEAlignerMLP,
    JanusVQVAEHead,
    JanusVQVAEVectorQuantizer,
)

from veomni.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from veomni.models.loss_utils import ForCausalLMLoss
from veomni.ops import VeomniOp
from veomni.utils import helper

from ......distributed.sequence_parallel import gather_outputs, slice_input_tensor
from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem, iter_desired_items, maybe_merge_outputs, seal_outputs
from ...module_modeling_base import PretrainedOmniModule
from .configuration import JanusVqvaeConfig
from .processing import JanusVqvaePreprocessor, JanusVqvaeProcessor


logger = helper.create_logger(__name__)


def _is_fsdp_sharded(module: Any) -> bool:
    """Whether FSDP2 wrapped ``module`` (so its parameters are sharded)."""
    return isinstance(module, FSDPModule)


class InferenceMixin:
    """FSM ``generate`` (VQ AR sampling + CFG) — HF ``GenerationMixin`` analog.

    Listed *before* :class:`~...module_modeling_base.PretrainedOmniModule` in
    :class:`JanusVqvae`'s bases: ``PretrainedOmniModule`` ships a no-op
    ``finalize`` default (kept as a safety net for modules that don't need
    real inference state), and MRO resolves left-to-right — put second, that
    no-op would shadow the real one below.
    """

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        tail_part = conversation_list[-1]
        hidden_states: torch.Tensor = tail_part.value
        hidden_states = hidden_states.to(self.device)
        batch_size = hidden_states.size(0)
        sampling = self._extract_sampling_kwargs(generation_kwargs)
        cfg_w = sampling.pop("guidance_scale", None)

        if batch_size == 2 and cfg_w > 1.0:
            cond_logits = self.generation_head(hidden_states[:1, -1:, :]).squeeze(1)
            uncond_logits = self.generation_head(hidden_states[1:, -1:, :]).squeeze(1)
            last_logits = uncond_logits + cfg_w * (cond_logits - uncond_logits)
        elif batch_size == 1:
            last_logits = self.generation_head(hidden_states[:, -1:, :]).squeeze(1)
        else:
            raise NotImplementedError(
                f"JanusVqvae.generate received hidden_states with B={batch_size}. "
                "Supported: B=1 (no CFG) or B=2 (CFG cond/uncond pair)."
            )

        sampled = self._sample_vq_token(last_logits, **sampling)
        token_id_int = int(sampled[0].item())
        self._vq_buffer.append(token_id_int)

        outputs: Dict[str, Any] = {}
        target = self._image_processor.num_image_tokens
        if len(self._vq_buffer) == target:
            generated = self._emit_buffered_image()

            tail_part = conversation_list.pop()
            seal_outputs(conversation_list, new_type="image")
            conversation_list.append(tail_part)

            outputs["generated"] = generated
            outputs[FSM_SIGNAL_KEY] = "image_complete"
        else:
            input_embeds = self.generation_aligner(self.generation_embeddings(sampled))
            tail_part.value = input_embeds
            maybe_merge_outputs(conversation_list)

        outputs["conversation_list"] = conversation_list
        return outputs

    def _emit_buffered_image(self) -> Optional[Dict[str, Any]]:
        self._require_unsharded_codec()
        token_ids = torch.tensor([self._vq_buffer], dtype=torch.long, device=self.device)
        self._vq_buffer.clear()
        with torch.inference_mode():
            decoded = self.vqmodel.decode(token_ids).permute(0, 2, 3, 1)
        if self._image_processor is None:
            raise RuntimeError(
                "JanusVqvae: cannot postprocess VQVAE output — no processor was "
                "loaded. Ensure `preprocessor_config.json` ships next to the weights."
            )
        image_pil = self._image_processor.postprocess(decoded)[0]
        return {"type": "image", "value": image_pil}

    def _require_unsharded_codec(self) -> None:
        """Refuse to decode a sharded codec, with a usable message.

        ``JanusVQVAE.decode`` reaches the codebook through
        ``self.quantize.get_codebook_entry`` → ``self.embedding(...)`` — an
        attribute lookup, not a call on the quantizer module — and then runs the
        decoder convolutions. FSDP2 only unshards modules its forward hooks enter,
        so neither step gathers ``embedding.weight`` nor the conv weights: the
        lookup would reshape-fail against this rank's shard (the local rows no
        longer fill ``*(quant_state_dims, emb_dim)``) and the convolutions would
        mix a gathered tensor with sharded ones. Gathering by hand does not work
        either — ``FSDPModule.unshard()`` needs autograd state that
        ``inference_mode`` forbids here.

        The shipped inference config already runs this module under DDP, so this
        only fires for a hand-written FSDP2 inference config; say what to change
        instead of failing inside ``aten::embedding``.
        """
        if _is_fsdp_sharded(self) or _is_fsdp_sharded(self.vqmodel):
            raise RuntimeError(
                "JanusVqvae.generate cannot decode from an FSDP2-sharded codec: "
                "vqmodel.decode() reads the codebook and the decoder convolutions through "
                "attribute access, which FSDP2 only gathers inside a module's own forward. "
                "Run image generation with janus_vqvae under ddp or eager "
                "(see configs/seed_omni/Janus/janus/infer/modules_infer_fsdp.yaml), "
                "or add a forward hook for this path."
            )

    def reset_local_inference_state(self) -> None:
        self._vq_buffer.clear()

    def finalize(self, *, ctx: Dict[str, Any]) -> Dict[str, Any]:
        del ctx
        target = self._image_processor.num_image_tokens
        n = len(self._vq_buffer)
        if n == 0:
            return {}
        if n < target:
            logger.warning_rank0(
                f"JanusVqvae.finalize: incomplete VQ grid ({n}/{target} tokens) — "
                "discarding partial sequence (no image emitted)."
            )
            self._vq_buffer.clear()
            return {}
        if n == target:
            generated = self._emit_buffered_image()
            return {"generated": generated}
        raise RuntimeError(
            "JanusVqvae.finalize: VQ buffer overflowed the grid — "
            "_emit_buffered_image should have fired inside generate() when n == target."
        )

    @staticmethod
    def _extract_sampling_kwargs(generation_kwargs: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        merged: Dict[str, Any] = {
            "temperature": 1.0,
            "top_p": 1.0,
            "do_sample": True,
            "guidance_scale": 1.0,
        }
        if generation_kwargs:
            for k in ("temperature", "top_p", "do_sample", "guidance_scale"):
                if k in generation_kwargs:
                    merged[k] = generation_kwargs[k]
        return merged

    @staticmethod
    def _sample_vq_token(
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_p: float = 1.0,
        do_sample: bool = True,
    ) -> torch.Tensor:
        if not do_sample:
            return logits.argmax(dim=-1)
        if temperature != 1.0:
            logits = logits / max(temperature, 1e-6)
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            to_remove = cumulative - sorted_probs > top_p
            sorted_logits = sorted_logits.masked_fill(to_remove, float("-inf"))
            logits = logits.scatter(1, sorted_indices, sorted_logits)
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)


class JanusVqvaeVectorQuantizer(JanusVQVAEVectorQuantizer):
    """Janus codebook lookup, done in the l2-normalised space the codebook lives in.

    Janus trains its VQ codebook under ``codebook_l2_norm=True``: the reference
    quantiser l2-normalises BOTH the encoder latent and the codebook rows before
    the nearest-neighbour search, i.e. it matches by cosine similarity.  HF's
    ``JanusVQVAEVectorQuantizer.forward`` searches in the raw space and only
    normalises on the decode side (``get_codebook_entry``), so its encode and
    decode disagree: on ImageNet only ~42% of the token ids it returns match the
    reference tokenizer's.  Those ids are the LM's *targets* AND (via
    ``generation_embeddings``) its inputs, so a wrong-but-self-consistent id
    stream is off-distribution for the pretrained model — measured frozen-model
    image cross-entropy sat near ``ln(16384) = 9.7`` (chance) instead of ~7.2.

    Overriding ``forward`` restores exact agreement with the reference ids.
    """

    def forward(self, hidden_state: torch.Tensor):
        hidden_state = hidden_state.permute(0, 2, 3, 1).contiguous()
        flat_state = F.normalize(hidden_state.view(-1, self.embedding_dim), p=2, dim=-1)
        embedding = F.normalize(self.embedding.weight, p=2, dim=-1)

        # (z - e)^2 = z^2 + e^2 - 2 e * z, over the normalised vectors.
        distances = (
            flat_state.pow(2).sum(dim=1, keepdim=True)
            + embedding.pow(2).sum(dim=1)
            - 2 * flat_state @ embedding.transpose(0, 1)
        )
        min_encoding_indices = distances.argmin(dim=1)

        normalized_state = flat_state.view(hidden_state.shape)
        quantized = embedding[min_encoding_indices].view(hidden_state.shape)
        loss = torch.mean((quantized.detach() - normalized_state) ** 2) + self.beta * torch.mean(
            (quantized - normalized_state.detach()) ** 2
        )
        quantized = normalized_state + (quantized - normalized_state).detach()  # straight-through
        quantized = quantized.permute(0, 3, 1, 2).contiguous()

        return quantized, loss, min_encoding_indices


_FUSED_CE_IMPLS = frozenset({"chunk_loss", "liger_kernel"})
"""CE rows that consume ``(hidden_states, weight)`` instead of materialised logits.

They are fused-linear: passing logits leaves ``weight`` empty and the kernel
raises ``chunk_loss requires a nonempty ``weight`` (fused-linear path)``.
"""


class TrainingMixin(TrainingModuleMixin):
    """Training-graph hooks — depends on :class:`JanusVqvae` modeling APIs."""

    config: JanusVqvaeConfig
    device: torch.device
    dtype: torch.dtype
    _image_processor: JanusVqvaeProcessor

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None
        # Active sample's image count. Under SP the encode output-gather hook
        # (``encode_sp_post``) narrows the all-gathered (batch-padded) embeds + VQ ids.
        self._sp_own_len: Optional[int] = None

    # Training hooks — one pre/post pair per call-site (tagged with its method),
    # routed by :class:`BaseMixin` ``pre_forward`` / ``post_forward`` dispatchers.
    @pre_forward("encode")
    def encode_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        # The graph hands a node the whole batch; these hooks own only the carrier.
        # Swallowing the rest keeps framework metadata (``ds_idx`` / ``source_name``,
        # which ``WeightedMultiSourceDataset`` appends) from failing the call.
        del kwargs
        self._conversation_carrier = conversation_list
        # Real gen images and worker-built dummies are both assistant images
        # (normalized on CPU by the JanusVqvaePreprocessor); stack + move.
        items = list(iter_desired_items(conversation_list, types=["image"], roles=["assistant"]))
        pixel_values = torch.stack([it.value for it in items], dim=0).to(
            device=self.device, dtype=self.dtype, non_blocking=True
        )
        # Single batch-level dummy flag: True only when *every* fed image is a
        # worker-injected dummy (the whole batch is dummy); if any image is real
        # it is False. Passed as a scalar so ``encode`` can short-circuit to a
        # dummy output when there is no anchor to maintain.
        is_dummy_flag = all(it.is_dummy for it in items)
        # Metering: this rank's OWN image count, stashed BEFORE the SP slice below.
        # The meter sums over the DP group only, so each rank reports just its own
        # images (not the SP peers that hold the same replicated batch) — identical
        # to the non-SP run for both SP-disabled and uniform SP.
        self._metric_meter_stash_tokens(int(pixel_values.shape[0]))

        if get_parallel_state().sp_size > 1:
            # SP input-slice: hand this rank its ``1/sp_size`` slice of the image
            # batch (the VQVAE codec shards the batch dim — its attention is not
            # Ulysses). Every SP rank already holds the same image batch (the
            # dataloader replicates each shard); pad it to a multiple of ``sp_size``
            # and take this rank's contiguous chunk. ``encode_post`` all-gathers the
            # shards back.
            self._sp_own_len = pixel_values.size(0)
            pixel_values = slice_input_tensor(pixel_values, dim=0, padding=True, group=get_parallel_state().sp_group)
        # ``is_dummy`` travels with the slice: ``encode`` needs it to skip the codec
        # for an all-dummy batch unless an FSDP2 wrap maintains a gradient anchor.
        return {"pixel_values": pixel_values, "is_dummy": is_dummy_flag}

    def _metric_meter_stash_tokens(self, num_images: int) -> None:
        # VQ image tokens per image; counted on encode only (decode is the
        # generation-head path and stashes nothing).
        self.metric_meter_set_seqlens("encode", [int(self._image_processor.num_image_tokens)] * num_images)

    @post_forward("encode")
    def encode_post(self, **outputs: Any) -> Dict[str, Any]:
        image_embeds = outputs["image_embeds"]
        vq_token_ids = outputs["vq_token_ids"]
        if get_parallel_state().sp_size > 1:
            # SP output-gather: all-gather batch shards back to the full image batch
            # (autograd-aware; backward sums grads across the SP group), then drop
            # the SP pad tail so the count matches its conversation items below.
            image_embeds = gather_outputs(image_embeds, gather_dim=0, group=get_parallel_state().sp_group)
            vq_token_ids = gather_outputs(vq_token_ids, gather_dim=0, group=get_parallel_state().sp_group)
            image_embeds = image_embeds.narrow(0, 0, self._sp_own_len)
            vq_token_ids = vq_token_ids.narrow(0, 0, self._sp_own_len)
        conversation = self._conversation_carrier
        self._conversation_carrier = None
        # encode returns one (embed, VQ-id) row per fed item, in conversation order;
        # scatter them back onto the same items (real or dummy alike).
        items = list(iter_desired_items(conversation, types=["image"], roles=["assistant"]))
        for item, emb, ids in zip(items, image_embeds, vq_token_ids, strict=True):
            item.value = emb.to(dtype=self.dtype)
            item.meta["janus_vqvae_labels"] = ids.to(dtype=torch.long)
        return {"conversation_list": conversation}

    @pre_forward("decode")
    def decode_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        self._conversation_carrier = conversation_list
        hidden_states, labels, is_dummy_flag = self._prepare_decode_inputs(conversation_list)
        # No SP sharding here: the generation-head loss is a token-weighted mean over
        # the whole ``dp_sp`` (``fsdp_group``) mesh (``modeling.decode`` →
        # ``reduce_sequence_parallel_loss``), so each rank scoring only its OWN span
        # yields the identical global loss + gradient regardless of the DP/SP split.
        # Skipping the gather-concat keeps peak logits at this rank's own span.
        return {"hidden_states": hidden_states, "labels": labels, "is_dummy": is_dummy_flag}

    @post_forward("decode")
    def decode_post(self, **outputs: Any) -> Dict[str, Any]:
        conversation = self._conversation_carrier
        self._conversation_carrier = None
        loss = outputs.pop("loss", None)
        loss_tokens = outputs.pop("loss_tokens", None)
        if loss is not None:
            outputs["_loss"] = loss
            if loss_tokens is not None:
                ps = get_parallel_state()
                reduce_group = (
                    ps.fsdp_group
                    if ps.fsdp_group is not None
                    else (getattr(ps, "sp_group", None) if getattr(ps, "sp_enabled", False) else None)
                )
                loss_tokens = loss_tokens.detach().to(dtype=torch.int64)
                if reduce_group is not None and dist.is_available() and dist.is_initialized():
                    dist.all_reduce(loss_tokens, op=dist.ReduceOp.SUM, group=reduce_group)
                outputs["_loss_tokens"] = loss_tokens
        outputs["conversation_list"] = conversation
        return outputs

    def _prepare_decode_inputs(
        self,
        conversation_list: Optional[list[list[ConversationItem]]],
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        hidden_chunks: list[torch.Tensor] = []
        label_chunks: list[torch.Tensor] = []
        # Real gen images and worker-built dummies are both assistant images (and
        # carry real-shaped ``janus_vqvae_labels`` after encode), so
        # they build the teacher-forcing span identically. ``all_dummy`` is the
        # batch-level flag returned to ``decode``: True only when *every* gen span
        # is a dummy. Dummy spans are additionally masked with -100 labels so that
        # a mixed real/dummy batch still scores its real rows and ignores its dummy
        # rows.
        all_dummy = True
        saw_span = False
        for sample in conversation_list:
            prev_hidden: torch.Tensor | None = None
            for part in sample:
                hidden_states = part.value
                if part.type == "image" and part.role == "assistant":
                    saw_span = True
                    if prev_hidden is None:
                        raise ValueError(
                            "JanusVqvae._prepare_decode_inputs: generation image has no preceding hidden state."
                        )
                    vq_labels = (
                        part.meta["janus_vqvae_labels"].to(device=hidden_states.device, dtype=torch.long).reshape(-1)
                    )
                    assert vq_labels.shape[0] == hidden_states.shape[0]
                    span_hidden = torch.cat([prev_hidden[-1:], hidden_states[:-1]], dim=0)
                    hidden_chunks.append(span_hidden)
                    if part.is_dummy:
                        vq_labels = torch.full_like(vq_labels, -100)
                    else:
                        all_dummy = False
                    label_chunks.append(vq_labels)
                prev_hidden = hidden_states

        hidden_states = torch.cat(hidden_chunks, dim=0).unsqueeze(0)
        labels = torch.cat(label_chunks, dim=0).unsqueeze(0)
        return hidden_states, labels, (all_dummy and saw_span)

    def dummy_inputs(self) -> Dict[str, Any]:
        cfg = self.config.vq_config
        size = self._image_processor.size
        height = size.get("height")
        width = size.get("width")
        return {
            "pixel_values": torch.zeros(cfg.in_channels, height, width, dtype=self.dtype),
        }


class MeterMixin(MetricMeterMixin):
    """Per-module training meter for the Janus VQVAE codec + generation head."""

    config: JanusVqvaeConfig
    _image_processor: JanusVqvaeProcessor

    def estimate_flops(self, seqlens: List[int]) -> float:
        # The inner VQ codec (``vqmodel``) is a frozen conv stack (``config.freeze``
        # defaults to True → forward-only, no backward) whose conv FLOPs are
        # architecture-specific and not modeled here; the trainable generation
        # head runs on ``decode``, which we deliberately don't count. So this
        # module injects no FLOPs into the global MFU — only its token count is
        # tracked above. (Add the codec conv estimate here if you need it.)
        del seqlens
        return 0.0

    config: JanusVqvaeConfig

    _image_processor: JanusVqvaeProcessor


class JanusVqvae(TrainingMixin, MeterMixin, BaseMixin, InferenceMixin, PretrainedOmniModule):
    """VQVAE + generation head for Janus VQ image generation.

    The VQVAE encoder/decoder is frozen by default (matching the Janus
    paper).  Only the generation projection layers
    (``generation_embeddings``, ``generation_aligner``,
    ``generation_head``) are trainable.
    """

    config_class = JanusVqvaeConfig
    image_processor_class = JanusVqvaeProcessor
    preprocessor_class = JanusVqvaePreprocessor
    base_model_prefix = "janus_vqvae"
    main_input_name = "pixel_values"
    # Mirrors HF ``JanusVQVAE._no_split_modules`` with our quantiser subclass in
    # place of theirs, so the FSDP wrap plan is unchanged by the swap below.
    _no_split_modules = ["JanusVQVAEAttnBlock", "JanusVQVAEResnetBlock", "JanusVqvaeVectorQuantizer"]
    # The codec runs through VeOmni's patched attention, which takes the selected
    # backend explicitly; HF gates each spelling on these flags.
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True

    def __init__(self, config: JanusVqvaeConfig):
        super().__init__(config)
        self.config = config
        self.vqmodel = JanusVQVAE._from_config(config.vq_config)
        self.vqmodel.quantize = JanusVqvaeVectorQuantizer(config.vq_config)
        self.generation_embeddings = nn.Embedding(config.vq_config.num_embeddings, config.vq_config.embed_dim)
        self.generation_aligner = JanusVQVAEAlignerMLP(config.vq_config)
        self.generation_head = JanusVQVAEHead(config.vq_config)
        self._image_processor: JanusVqvaeProcessor = None
        self._vq_buffer: List[int] = []
        ce_impl = self.config.ops_implementation.get("cross_entropy_loss_implementation", "eager")
        self.veomni_ce = VeomniOp("cross_entropy_loss", "standard", ce_impl)
        self.loss_function = partial(ForCausalLMLoss, op=self.veomni_ce)
        self.post_init()

    def freeze_model(self) -> None:
        """Partial freeze: only the inner VQVAE codec (``vqmodel``).

        Matches the Janus recipe — the generation projection heads
        (``generation_embeddings`` / ``generation_aligner`` /
        ``generation_head``) stay trainable, so this module still gets an
        optimizer (over those heads).  Overrides the base whole-module
        default; gated on ``config.freeze`` (default ``True``).
        """
        if self.config.freeze:
            self.vqmodel.requires_grad_(False)

    def _encode_pixels(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        # ``vqmodel.encode`` returns a straight-through quantiser output whose
        # ``embedding_loss`` is the only differentiable codec objective. The graph
        # looks the discrete ``image_tokens`` up through a fresh embedding, so that
        # loss never reaches the total and codec parameters receive no gradient —
        # which is why ``freeze`` must stay on. Reject the other setting here rather
        # than let it look trainable while nothing updates it.
        if not self.config.freeze:
            raise NotImplementedError(
                "JanusVqvae: freeze=False is unsupported — the training graphs consume only the "
                "discrete VQ tokens, so the codec receives no gradient. Add the codec's "
                "embedding_loss to the loss before enabling this."
            )
        with torch.no_grad():
            vq_out = self.vqmodel.encode(pixel_values)
        vq_token_ids = vq_out.image_tokens
        image_embeds = self.generation_aligner(self.generation_embeddings(vq_token_ids))
        if vq_token_ids.dim() == 1:
            b = pixel_values.size(0)
            vq_token_ids = vq_token_ids.reshape(b, -1)
            image_embeds = image_embeds.reshape(b, vq_token_ids.size(1), image_embeds.size(-1))
        return {"image_embeds": image_embeds, "vq_token_ids": vq_token_ids}

    def _dummy_encode_outputs(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Zero stand-ins shaped exactly like :meth:`_encode_pixels`' output (same
        batch + per-image token count) for the non-FSDP dummy, whose codec forward
        is skipped (no gradient anchor needed without FSDP). Emitting real-shaped
        zeros instead of ``None`` lets the pre/post hooks treat every batch
        identically — no ``None`` / dummy special-casing downstream."""
        vq = self.config.vq_config
        downsample = 2 ** (len(vq.channel_multiplier) - 1)
        b, _, h, w = pixel_values.shape
        num_tokens = (h // downsample) * (w // downsample)
        return {
            "image_embeds": pixel_values.new_zeros(b, num_tokens, vq.projection_dim),
            "vq_token_ids": pixel_values.new_zeros(b, num_tokens, dtype=torch.long),
        }

    def encode(
        self,
        pixel_values: Optional[torch.Tensor] = None,
        is_dummy: bool = False,
    ) -> Dict[str, Any]:
        if is_dummy and not (self.training and is_parallel_state_initialized() and get_parallel_state().fsdp_enabled):
            return self._dummy_encode_outputs(pixel_values)
        return self._encode_pixels(pixel_values)

    def decode(
        self,
        hidden_states: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        is_dummy: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs, is_dummy
        if hidden_states is None or labels is None:
            return {}
        # Always route through ``_vq_loss`` — it reduces the loss over the whole
        # ``dp_sp`` (``fsdp_group``) mesh, so EVERY data-parallel rank must reach
        # the collective (an early ``is_dummy`` return on only some DP ranks would
        # desync it and hang). An all-dummy span is handled naturally: its rows are
        # ``-100`` so CE contributes 0 and the clamped denominator yields 0.0 (not
        # NaN), while ``generation_head`` still runs as the FSDP gradient anchor.
        labels_dev = labels.to(hidden_states.device)
        loss_tokens = (labels_dev.reshape(-1) != -100).sum()
        return {"loss": self._vq_loss(hidden_states, labels_dev), "loss_tokens": loss_tokens}

    def _vq_loss(self, hidden_states: torch.Tensor, gt_token_ids: torch.Tensor) -> torch.Tensor:
        labels = gt_token_ids.to(hidden_states.device)
        # The head is ``proj_out -> act -> vision_head``. A fused CE consumes the
        # *last* linear's input (the projection_dim activations) plus its weight,
        # so both the intermediate and the logits are derived from one pass.
        pre_head = self.generation_head.activation_fn(self.generation_head.proj_out(hidden_states))
        logits = self.generation_head.vision_head(pre_head)
        flat_labels = labels.reshape(-1)
        n_valid_local = (flat_labels != -100).sum()
        if not is_parallel_state_initialized():
            # Standalone decode without VeOmni ParallelState: compute local
            # eager CE directly without calling get_parallel_state() or
            # ForCausalLMLoss.
            ce_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                flat_labels,
                ignore_index=-100,
                reduction="sum",
            )
            return ce_sum / n_valid_local.clamp(min=1)
        ps = get_parallel_state()
        if n_valid_local > 0:
            return self._vq_ce(
                pre_head=pre_head,
                logits=logits,
                flat_labels=flat_labels,
                loss_reduction_group=ps.fsdp_group,
            )
        # All-dummy span: no supervised token on this micro-batch, so there is
        # nothing for a fused kernel to reduce. Unweighted eager CE on `-100`
        # labels returns 0, which keeps the head in the graph without dividing
        # by a zero count.
        loss, _, _ = ForCausalLMLoss(
            logits=logits,
            shift_labels=flat_labels,
            vocab_size=logits.size(-1),
            num_items_in_batch=n_valid_local.clamp(min=1),
            loss_reduction_group=ps.fsdp_group,
        )
        return loss

    def _vq_ce(
        self,
        *,
        pre_head: torch.Tensor,
        logits: torch.Tensor,
        flat_labels: torch.Tensor,
        loss_reduction_group,
    ) -> torch.Tensor:
        """Cross-entropy over the generation head, on whichever backend was configured.

        ``chunk_loss`` and ``liger_kernel`` are fused-linear: they need the final
        linear's input activations and its weight, not a materialised logits
        tensor. The eager row takes logits.

        The head has a bias (``nn.Linear`` default), and it must reach the loss:
        omitting it changes the number and leaves ``vision_head.bias`` without a
        gradient. ``chunk_loss`` takes it directly (``logits_bias`` along the
        token axis plus ``logits_bias_weight`` of shape ``(V, 1)`` so the bias
        gradient is projected, not materialised per token). ``liger_kernel``'s
        VeOmni row hardcodes ``bias=None``, so the two are scored separately
        there — a logit-additive bias commutes with the linear term, which keeps
        the fused weight/hidden gradients exact.
        """
        head = self.generation_head.vision_head
        bias = head.bias
        impl = getattr(self.veomni_ce, "impl", None)

        if impl == "chunk_loss":
            # ``hidden_states`` is flattened to ``[tokens, H]`` for the fused
            # linear, so every token-axis argument has to be flattened with it.
            # The training shape is ``[1, T, H]``, where a 3-D ``logits_bias``
            # would fail chunk_loss' row check against the 2-D activations.
            flat_pre_head = pre_head.reshape(-1, pre_head.size(-1))
            if bias is None:
                loss, _, _ = self.loss_function(
                    hidden_states=flat_pre_head,
                    weights=head.weight,
                    shift_labels=flat_labels,
                    vocab_size=logits.size(-1),
                    loss_reduction_group=loss_reduction_group,
                )
                return loss
            # ``logits_bias`` is added to each chunk's logits: rows must line up
            # with the activations, and a ones column turns the (V, 1) bias
            # weight into the plain bias vector.
            ones = flat_pre_head.new_ones(flat_pre_head.shape[:-1] + (1,))
            loss, _, _ = self.loss_function(
                hidden_states=flat_pre_head,
                weights=head.weight,
                shift_labels=flat_labels,
                vocab_size=logits.size(-1),
                logits_bias=ones,
                logits_bias_weight=bias.unsqueeze(-1),
                loss_reduction_group=loss_reduction_group,
            )
            return loss

        if impl == "liger_kernel":
            # The VeOmni liger row hardcodes ``bias=None`` and rejects an empty
            # weight, so it has no bias path at all. Score through the eager row
            # over `logits` (which already carries the bias) rather than dropping
            # it: the number and the ``vision_head.bias`` gradient are then
            # correct, and only the fused kernel is given up.
            loss, _, _ = ForCausalLMLoss(
                logits=logits,
                shift_labels=flat_labels,
                vocab_size=logits.size(-1),
                loss_reduction_group=loss_reduction_group,
            )
            return loss

        loss, _, _ = ForCausalLMLoss(
            logits=logits,
            shift_labels=flat_labels,
            vocab_size=logits.size(-1),
            loss_reduction_group=loss_reduction_group,
        )
        return loss


__all__ = ["InferenceMixin", "JanusVqvae"]
