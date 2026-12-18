"""Adapted from https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_qwenimage.py"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import QwenImageTransformer2DModel as _QwenImageTransformer2DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_qwenimage import (
    apply_rotary_emb_qwen,
    compute_text_seq_len_from_mask,
)
from diffusers.utils import apply_lora_scale
from transformers.modeling_outputs import ModelOutput

from veomni.models.modeling_base import VeOmniPreTrainedModel as PreTrainedModel
from veomni.ops import VeomniOp

from .....distributed.parallel_state import get_parallel_state
from .....distributed.sequence_parallel import (
    gather_heads_scatter_seq,
    gather_outputs,
    gather_seq_scatter_heads,
    slice_input_tensor,
)
from .....utils import logging
from .configuration_qwen_image_transformer import QWEN_IMAGE_INIT_SIGNATURE, QwenImageTransformer2DModelConfig


logger = logging.get_logger(__name__)
QWEN_IMAGE_ORIGINAL_FORWARD = _QwenImageTransformer2DModel.forward


def apply_qwen_rotary_emb(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Apply interleaved Qwen RoPE, accepting complex or real [S, D/2, 2] tables."""
    if freqs.is_complex():
        return apply_rotary_emb_qwen(x, freqs, use_real=False)
    real, imag = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = freqs.float().unbind(-1)
    cos, sin = cos[None, :, None, :], sin[None, :, None, :]
    return torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1).flatten(-2).to(x.dtype)


def qwen_image_rotary_frequencies(pos_embed, img_shapes, text_seq_len, device):
    """Keep complex position tables on CPU when the target is Ascend."""
    if device.type == "npu":
        frequencies = pos_embed(img_shapes, max_txt_seq_len=text_seq_len, device=torch.device("cpu"))
        return tuple(torch.view_as_real(freq).contiguous().to(device) for freq in frequencies)
    return pos_embed(img_shapes, max_txt_seq_len=text_seq_len, device=device)


def _pad_seq(x: torch.Tensor, dim: int, pad_size: int, value: float = 0) -> torch.Tensor:
    """Right-pad ``x`` along ``dim`` with ``pad_size`` entries of ``value``."""
    if pad_size == 0:
        return x
    pad_shape = list(x.shape)
    pad_shape[dim] = pad_size
    if value == 0:
        pad = torch.zeros(pad_shape, dtype=x.dtype, device=x.device)
    else:
        pad = torch.full(pad_shape, value, dtype=x.dtype, device=x.device)
    return torch.cat([x, pad], dim=dim)


_SDPA_ATTN_IMPLS = frozenset({"eager", "veomni_eager", "sdpa", "veomni_sdpa"})


def _is_flash_attn_impl(impl: str) -> bool:
    """FlashAttention rows accept varlen ``cu_seq_lens`` kwargs, so keep-masks can be packed for them."""
    return "flash_attention" in impl


def _as_joint_keep_mask(mask: torch.Tensor) -> torch.Tensor:
    """Accept boolean or binary-integer keep masks, never additive attention bias."""
    if mask.dtype == torch.bool:
        return mask
    integer_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if mask.dtype not in integer_dtypes or bool(((mask != 0) & (mask != 1)).any()):
        raise ValueError(
            "Qwen-Image requires a boolean or binary-integer keep-mask; additive and soft masks are unsupported."
        )
    return mask.bool()


def _validate_flash_joint_mask_shape(attention_mask: torch.Tensor, batch_size: int, joint_len: int) -> None:
    """Require an explicit 2-D ``(batch_size, joint_len)`` keep-mask without broadcasting."""
    if attention_mask.shape != (batch_size, joint_len):
        raise ValueError(
            f"Qwen-Image flash joint mask shape must be {(batch_size, joint_len)}, "
            f"got {tuple(attention_mask.shape)}. Broadcast masks are not supported."
        )


def _joint_varlen_metadata(keep_mask: torch.Tensor) -> dict[str, Any]:
    """Varlen metadata for the tokens a boolean ``[B, S]`` joint keep-mask retains.

    Same derivation as Transformers' ``_get_unpad_data`` (positions from
    ``nonzero``, not prefix lengths), but run once per forward and reused by
    every block, so its host reads are not repeated per layer.
    """
    keep_mask = _as_joint_keep_mask(keep_mask)
    seqlens = keep_mask.sum(dim=-1, dtype=torch.int32)
    return {
        "indices": keep_mask.flatten().nonzero().flatten(),
        "cu_seqlens": F.pad(seqlens.cumsum(0, dtype=torch.int32), (1, 0)),
        "max_seqlen": int(seqlens.max()),
    }


class QwenImageAttentionKernelModule:
    """HF attention-interface view for joint Qwen-Image Q/K/V."""

    def __init__(self, impl: str, attn):
        target_dtype = attn.to_q.weight.dtype
        if target_dtype == torch.float32:
            target_dtype = torch.bfloat16
        self.config = SimpleNamespace(
            _attn_implementation=impl,
            _pre_quantization_dtype=target_dtype,
        )
        self.is_causal = False
        self.layer_idx = getattr(attn, "layer_idx", None)
        self.num_key_value_groups = 1
        self._attn = attn

    def modules(self):
        return self._attn.modules()


def _hf_key_padding_mask(attention_mask: torch.Tensor | None) -> torch.Tensor | None:
    """Expand the joint ``(B, S)`` keep-mask to HF ``(B, 1, 1, S)``."""
    if attention_mask is None:
        return None
    if attention_mask.ndim == 2:
        return attention_mask[:, None, None, :]
    return attention_mask


def _joint_keep_mask(
    *,
    batch_size: int,
    image_seq_len: int,
    txt_seq_len: int,
    device: torch.device,
    encoder_hidden_states_mask: torch.Tensor | None = None,
    img_pad: int = 0,
    txt_pad: int = 0,
) -> torch.Tensor | None:
    """Build a joint ``[text, image]`` keep-mask, or None when every token is valid.

    A dense all-true mask would still take the masked path (varlen packing for
    flash, SDPA for other non-SDPA impls), so omit it unless SP padding or the
    text mask actually drops tokens.
    """
    if encoder_hidden_states_mask is None:
        text_mask = torch.ones((batch_size, txt_seq_len), dtype=torch.bool, device=device)
        text_drops_tokens = False
    else:
        text_mask = encoder_hidden_states_mask.to(dtype=torch.bool)
        text_drops_tokens = not bool(text_mask.all().item())
    if img_pad == 0 and txt_pad == 0 and not text_drops_tokens:
        return None
    text_mask = _pad_seq(text_mask, dim=1, pad_size=txt_pad, value=False)
    image_mask = torch.ones((batch_size, image_seq_len), dtype=torch.bool, device=device)
    image_mask = _pad_seq(image_mask, dim=1, pad_size=img_pad, value=False)
    return torch.cat([text_mask, image_mask], dim=1)


def _prepare_qwen_attention_mask(attention_mask, query_length, device_type, batch_size):
    """Materialize the query dimension required by Ascend FlashAttentionScore."""
    if attention_mask is None or device_type != "npu":
        return attention_mask
    # Match Diffusers' [B, K] key-padding mask convention. A [Q, K] mask
    # already has a query dimension and must retain its row-specific values.
    if attention_mask.ndim == 2 and attention_mask.shape[0] == batch_size:
        attention_mask = attention_mask[:, None, None, :]
    if attention_mask.ndim == 4 and attention_mask.shape[-2] == 1:
        attention_mask = attention_mask.expand(*attention_mask.shape[:-2], query_length, -1).contiguous()
    return attention_mask


class QwenImageSPAttnProcessor:
    """Joint dual-stream attention processor with Ulysses sequence parallelism.

    Mirrors diffusers' ``QwenDoubleStreamAttnProcessor2_0`` but, when SP is
    enabled, gathers the full sequence / scatters heads (all-to-all) on each
    stream independently before the joint attention, then performs the inverse
    all-to-all on the outputs. Because each stream is gathered independently and
    concatenated in the original ``[text, image]`` order, the full joint
    attention mask stays valid without any reordering.

    A joint keep-mask stays on the configured FlashAttention row: the tokens it
    keeps are packed into one varlen call and scattered back, so text padding in
    the middle of the joint sequence is never attended. Other non-SDPA rows
    cannot consume this mask and run masked calls through SDPA, with a warning.
    """

    def __init__(self, config=None):
        impl = config.ops_config.attn_implementation if config is not None else "veomni_sdpa"
        self.veomni_attn = VeomniOp("attention", "standard", impl)
        self.flash_varlen = _is_flash_attn_impl(impl)
        self.veomni_attn_masked = (
            self.veomni_attn
            if impl in _SDPA_ATTN_IMPLS or self.flash_varlen
            else VeomniOp("attention", "standard", "veomni_sdpa")
        )
        self.config = SimpleNamespace(_attn_implementation=impl)

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,  # Image stream
        encoder_hidden_states: torch.Tensor = None,  # Text stream
        encoder_hidden_states_mask: torch.Tensor = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: torch.Tensor | None = None,
        joint_varlen_metadata: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if encoder_hidden_states is None:
            raise ValueError("QwenImageSPAttnProcessor requires encoder_hidden_states (text stream)")

        sp_enabled = get_parallel_state().sp_enabled
        ulysses_group = get_parallel_state().ulysses_group if sp_enabled else None

        # QKV projections for both streams.
        img_query = attn.to_q(hidden_states)
        img_key = attn.to_k(hidden_states)
        img_value = attn.to_v(hidden_states)
        txt_query = attn.add_q_proj(encoder_hidden_states)
        txt_key = attn.add_k_proj(encoder_hidden_states)
        txt_value = attn.add_v_proj(encoder_hidden_states)

        img_query = img_query.unflatten(-1, (attn.heads, -1))
        img_key = img_key.unflatten(-1, (attn.heads, -1))
        img_value = img_value.unflatten(-1, (attn.heads, -1))
        txt_query = txt_query.unflatten(-1, (attn.heads, -1))
        txt_key = txt_key.unflatten(-1, (attn.heads, -1))
        txt_value = txt_value.unflatten(-1, (attn.heads, -1))

        if attn.norm_q is not None:
            img_query = attn.norm_q(img_query)
        if attn.norm_k is not None:
            img_key = attn.norm_k(img_key)
        if attn.norm_added_q is not None:
            txt_query = attn.norm_added_q(txt_query)
        if attn.norm_added_k is not None:
            txt_key = attn.norm_added_k(txt_key)

        # Ulysses all-to-all: gather full sequence, scatter heads. Done per
        # stream and BEFORE RoPE so RoPE is applied on the full (un-sliced)
        # positions using the full frequency tables.
        if sp_enabled:
            img_query = gather_seq_scatter_heads(img_query, seq_dim=1, head_dim=2, group=ulysses_group)
            img_key = gather_seq_scatter_heads(img_key, seq_dim=1, head_dim=2, group=ulysses_group)
            img_value = gather_seq_scatter_heads(img_value, seq_dim=1, head_dim=2, group=ulysses_group)
            txt_query = gather_seq_scatter_heads(txt_query, seq_dim=1, head_dim=2, group=ulysses_group)
            txt_key = gather_seq_scatter_heads(txt_key, seq_dim=1, head_dim=2, group=ulysses_group)
            txt_value = gather_seq_scatter_heads(txt_value, seq_dim=1, head_dim=2, group=ulysses_group)

        if image_rotary_emb is not None:
            img_freqs, txt_freqs = image_rotary_emb
            img_query = apply_qwen_rotary_emb(img_query, img_freqs)
            img_key = apply_qwen_rotary_emb(img_key, img_freqs)
            txt_query = apply_qwen_rotary_emb(txt_query, txt_freqs)
            txt_key = apply_qwen_rotary_emb(txt_key, txt_freqs)

        # Full (post-gather) text length used to split the joint output.
        seq_txt = txt_query.shape[1]

        # Joint attention, order [text, image].
        joint_query = torch.cat([txt_query, img_query], dim=1)
        joint_key = torch.cat([txt_key, img_key], dim=1)
        joint_value = torch.cat([txt_value, img_value], dim=1)

        kernel_module = QwenImageAttentionKernelModule(self.config._attn_implementation, attn)
        if attention_mask is not None and self.flash_varlen:
            joint_hidden_states = self._packed_flash_attention(
                kernel_module, joint_query, joint_key, joint_value, attention_mask, joint_varlen_metadata
            )
        else:
            if attention_mask is not None and self.veomni_attn_masked is not self.veomni_attn:
                logger.warning_once(
                    f"Qwen-Image attn_implementation={self.config._attn_implementation!r} cannot consume the "
                    "joint padding mask; masked joint attention runs through SDPA."
                )
            handle = self.veomni_attn_masked if attention_mask is not None else self.veomni_attn
            joint_hidden_states = handle(
                kernel_module,
                joint_query.transpose(1, 2),
                joint_key.transpose(1, 2),
                joint_value.transpose(1, 2),
                _hf_key_padding_mask(attention_mask),
                dropout=0.0,
                is_causal=False,
                skip_ulysses=True,
            )[0]

        # joint_hidden_states: (B, joint_seq, heads_local, head_dim)
        txt_attn_output = joint_hidden_states[:, :seq_txt]
        img_attn_output = joint_hidden_states[:, seq_txt:]

        # Inverse all-to-all: scatter sequence, gather heads back (per stream).
        if sp_enabled:
            txt_attn_output = gather_heads_scatter_seq(txt_attn_output, seq_dim=1, head_dim=2, group=ulysses_group)
            img_attn_output = gather_heads_scatter_seq(img_attn_output, seq_dim=1, head_dim=2, group=ulysses_group)

        txt_attn_output = txt_attn_output.flatten(2, 3).to(joint_query.dtype)
        img_attn_output = img_attn_output.flatten(2, 3).to(joint_query.dtype)

        img_attn_output = attn.to_out[0](img_attn_output.contiguous())
        if len(attn.to_out) > 1:
            img_attn_output = attn.to_out[1](img_attn_output)
        txt_attn_output = attn.to_add_out(txt_attn_output.contiguous())

        return img_attn_output, txt_attn_output

    def _packed_flash_attention(
        self,
        kernel_module: QwenImageAttentionKernelModule,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor,
        joint_varlen_metadata: dict[str, Any] | None,
    ) -> torch.Tensor:
        """Run the configured flash row on the tokens ``attention_mask`` keeps; ``(B, S, H, D)`` in and out."""
        batch_size, joint_len = query.shape[:2]
        _validate_flash_joint_mask_shape(attention_mask, batch_size, joint_len)
        if joint_varlen_metadata is None:
            joint_varlen_metadata = _joint_varlen_metadata(attention_mask)
        indices = joint_varlen_metadata["indices"]
        cu_seqlens = joint_varlen_metadata["cu_seqlens"]
        max_seqlen = joint_varlen_metadata["max_seqlen"]
        if indices.numel() == 0:
            # All tokens masked out: avoid invoking FlashAttention with a zero-length sequence
            # while keeping the autograd graph connected without reading masked values.
            out = query.new_zeros(batch_size * joint_len, *query.shape[2:])
            if torch.is_grad_enabled() and any(x.requires_grad for x in (query, key, value)):
                empty = (
                    query.flatten(0, 1).index_select(0, indices)
                    + key.flatten(0, 1).index_select(0, indices)
                    + value.flatten(0, 1).index_select(0, indices)
                )
                out = out.index_copy(0, indices, empty)
            return out.unflatten(0, (batch_size, joint_len))
        # [B, S, H, D] -> kept tokens of all samples as one [1, H, T, D] sequence.
        packed_q, packed_k, packed_v = (
            x.flatten(0, 1).index_select(0, indices).unsqueeze(0).transpose(1, 2) for x in (query, key, value)
        )
        packed = self.veomni_attn(
            kernel_module,
            packed_q,
            packed_k,
            packed_v,
            None,
            dropout=0.0,
            is_causal=False,
            skip_ulysses=True,
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=max_seqlen,
            max_length_k=max_seqlen,
        )[0][0]
        # Removed rows get zero raw attention output; they are never attended to.
        out = packed.new_zeros(batch_size * joint_len, *packed.shape[1:])
        out.index_copy_(0, indices, packed)
        return out.unflatten(0, (batch_size, joint_len))


@apply_lora_scale("attention_kwargs")
def QwenImageTransformer2DModel_forward(
    self: _QwenImageTransformer2DModel,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor = None,
    encoder_hidden_states_mask: torch.Tensor = None,
    timestep: torch.LongTensor = None,
    img_shapes: list[tuple[int, int, int]] | None = None,
    txt_seq_lens: list[int] | None = None,
    guidance: torch.Tensor = None,
    attention_kwargs: dict[str, Any] | None = None,
    controlnet_block_samples=None,
    additional_t_cond=None,
    return_dict: bool = True,
):
    """SP-aware ``QwenImageTransformer2DModel.forward``.

    Structurally identical to the diffusers forward, with Ulysses SP inserted:
    both the image and text streams are sliced across SP ranks before the
    transformer blocks (in-model slicing -- the model receives the *full*
    sequence), the joint self-attention performs all-to-all inside
    :class:`QwenImageSPAttnProcessor`, and the image stream is gathered back
    before the output head so that the prediction is identical across SP ranks.
    """
    if encoder_hidden_states_mask is not None:
        if self.transformer_blocks and getattr(self.transformer_blocks[0].attn.processor, "flash_varlen", False):
            encoder_hidden_states_mask = _as_joint_keep_mask(encoder_hidden_states_mask)
        else:
            encoder_hidden_states_mask = encoder_hidden_states_mask.to(torch.bool)
    sp_enabled = get_parallel_state().sp_enabled

    hidden_states = self.img_in(hidden_states)
    timestep = timestep.to(hidden_states.dtype)

    if self.zero_cond_t:
        timestep = torch.cat([timestep, timestep * 0], dim=0)
        modulate_index = torch.tensor(
            [[0] * prod(sample[0]) + [1] * sum([prod(s) for s in sample[1:]]) for sample in img_shapes],
            device=timestep.device,
            dtype=torch.int,
        )
        target_image_seq_len = prod(img_shapes[0][0])
    else:
        modulate_index = None
        target_image_seq_len = None

    encoder_hidden_states = self.txt_norm(encoder_hidden_states)
    encoder_hidden_states = self.txt_in(encoder_hidden_states)

    text_seq_len, _, encoder_hidden_states_mask = compute_text_seq_len_from_mask(
        encoder_hidden_states, encoder_hidden_states_mask
    )

    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000

    temb = (
        self.time_text_embed(timestep, hidden_states, additional_t_cond)
        if guidance is None
        else self.time_text_embed(timestep, guidance, hidden_states, additional_t_cond)
    )

    image_rotary_emb = qwen_image_rotary_frequencies(self.pos_embed, img_shapes, text_seq_len, hidden_states.device)

    batch_size, image_seq_len = hidden_states.shape[:2]
    txt_seq_len_full = encoder_hidden_states.shape[1]

    block_attention_kwargs = attention_kwargs.copy() if attention_kwargs is not None else {}

    if sp_enabled:
        sp_group = get_parallel_state().sp_group
        sp_size = get_parallel_state().sp_size
        num_heads = self.config.num_attention_heads
        if num_heads % sp_size != 0:
            raise ValueError(
                f"num_attention_heads ({num_heads}) must be divisible by the sequence-parallel size ({sp_size})."
            )

        img_pad = (sp_size - image_seq_len % sp_size) % sp_size
        txt_pad = (sp_size - txt_seq_len_full % sp_size) % sp_size

        # Build the (padded) joint attention mask on FULL lengths so that, after
        # the per-stream all-to-all inside attention, padded positions on both
        # streams are masked out. Order matches the processor: [text, image].
        # Omit the mask when nothing is padded and every text token is valid so
        # a configured Flash/flex impl is not forced onto the SDPA fallback.
        joint_mask = _joint_keep_mask(
            batch_size=batch_size,
            image_seq_len=image_seq_len,
            txt_seq_len=txt_seq_len_full,
            device=hidden_states.device,
            encoder_hidden_states_mask=encoder_hidden_states_mask,
            img_pad=img_pad,
            txt_pad=txt_pad,
        )
        if joint_mask is not None:
            block_attention_kwargs["attention_mask"] = joint_mask

        # Pad streams + RoPE to a multiple of sp_size, then slice across ranks.
        hidden_states = _pad_seq(hidden_states, dim=1, pad_size=img_pad, value=0)
        encoder_hidden_states = _pad_seq(encoder_hidden_states, dim=1, pad_size=txt_pad, value=0)
        img_freqs, txt_freqs = image_rotary_emb
        img_freqs = _pad_seq(img_freqs, dim=0, pad_size=img_pad, value=0)
        txt_freqs = _pad_seq(txt_freqs, dim=0, pad_size=txt_pad, value=0)
        image_rotary_emb = (img_freqs, txt_freqs)
        if modulate_index is not None:
            modulate_index = _pad_seq(modulate_index, dim=1, pad_size=img_pad, value=0)

        hidden_states = slice_input_tensor(hidden_states, dim=1, group=sp_group)
        encoder_hidden_states = slice_input_tensor(encoder_hidden_states, dim=1, group=sp_group)
        if modulate_index is not None:
            modulate_index = slice_input_tensor(modulate_index, dim=1, group=sp_group)
    else:
        joint_mask = _joint_keep_mask(
            batch_size=batch_size,
            image_seq_len=image_seq_len,
            txt_seq_len=txt_seq_len_full,
            device=hidden_states.device,
            encoder_hidden_states_mask=encoder_hidden_states_mask,
        )
        if joint_mask is not None:
            block_attention_kwargs["attention_mask"] = joint_mask

    # This forward is also patched onto the diffusers class, so consult the installed processor.
    if (
        self.transformer_blocks
        and "attention_mask" in block_attention_kwargs
        and block_attention_kwargs["attention_mask"] is not None
    ):
        joint_sequence_length = hidden_states.shape[1] + encoder_hidden_states.shape[1]
        if sp_enabled:
            joint_sequence_length *= sp_size
        if getattr(self.transformer_blocks[0].attn.processor, "flash_varlen", False):
            effective_mask = block_attention_kwargs["attention_mask"]
            _validate_flash_joint_mask_shape(effective_mask, batch_size, joint_sequence_length)
            block_attention_kwargs["joint_varlen_metadata"] = _joint_varlen_metadata(effective_mask)
        else:
            # Reuse one full-query mask across blocks instead of allocating one
            # quadratic mask per layer. Include communication padding under SP.
            block_attention_kwargs["attention_mask"] = _prepare_qwen_attention_mask(
                block_attention_kwargs["attention_mask"], joint_sequence_length, hidden_states.device.type, batch_size
            )

    for index_block, block in enumerate(self.transformer_blocks):
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            encoder_hidden_states, hidden_states = self._gradient_checkpointing_func(
                block,
                hidden_states,
                encoder_hidden_states,
                None,
                temb,
                image_rotary_emb,
                block_attention_kwargs,
                modulate_index,
            )
        else:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_mask=None,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=block_attention_kwargs,
                modulate_index=modulate_index,
            )

        if controlnet_block_samples is not None:
            interval_control = len(self.transformer_blocks) / len(controlnet_block_samples)
            interval_control = int(np.ceil(interval_control))
            hidden_states = hidden_states + controlnet_block_samples[index_block // interval_control]

    # Gather the image stream and drop padding before the output head, so every
    # SP rank holds the full prediction and the loss is identical across ranks.
    if sp_enabled:
        hidden_states = gather_outputs(hidden_states, gather_dim=1, group=get_parallel_state().sp_group)
        if hidden_states.shape[1] != image_seq_len:
            hidden_states = hidden_states[:, :image_seq_len]

    if self.zero_cond_t:
        temb = temb.chunk(2, dim=0)[0]
    hidden_states = self.norm_out(hidden_states, temb)
    output = self.proj_out(hidden_states)
    if self.zero_cond_t:
        # The source-image tokens (modulated with timestep 0) only condition the
        # target denoising; drop them so the prediction aligns with training_target.
        output = output[:, :target_image_seq_len]

    if not return_dict:
        return (output,)
    return Transformer2DModelOutput(sample=output)


def apply_veomni_qwen_image_transformer_patch() -> None:
    """Monkey-patch ``_QwenImageTransformer2DModel.forward`` with Ulysses SP support.

    The patched forward is structurally identical to the diffusers forward but
    slices the image/text streams across SP ranks before the transformer blocks
    and gathers the image stream back before the output head. SP only takes
    effect when ``get_parallel_state().sp_enabled`` is True; otherwise the
    forward and :class:`QwenImageSPAttnProcessor` behave exactly like the
    upstream diffusers implementation.
    """
    _QwenImageTransformer2DModel.forward = QwenImageTransformer2DModel_forward
    logger.info_rank0("Applied VeOmni SP patch to QwenImageTransformer2DModel.forward.")


@dataclass
class QwenImageModelOutput(ModelOutput):
    loss: dict[str, torch.FloatTensor] | None = None
    predictions: list[torch.FloatTensor] | None = None


class _QwenImageTransformerInitShim(_QwenImageTransformer2DModel):
    """Avoid constructing the large diffusers default model during PreTrainedModel init."""

    def __init__(self, *args, **kwargs):
        torch.nn.Module.__init__(self)


class QwenImageTransformer2DModel(PreTrainedModel, _QwenImageTransformerInitShim):
    config_class = QwenImageTransformer2DModelConfig
    supports_gradient_checkpointing = True
    _no_split_modules = ["QwenImageTransformerBlock"]
    # Joint attention runs VeOmni ``attention/standard`` SDPA, not HF's SDPA
    # dispatch table. Still declare support so PreTrainedModel accepts
    # ``attn_implementation=sdpa`` / ``veomni_sdpa`` at init.
    _supports_sdpa = True
    _supports_flash_attn = True

    def __init__(self, config: QwenImageTransformer2DModelConfig, **kwargs):
        attn_implementation = kwargs.pop("attn_implementation", None)
        if attn_implementation is not None:
            config._attn_implementation = attn_implementation
        PreTrainedModel.__init__(self, config, **kwargs)
        if hasattr(self, "_internal_dict"):
            del self._internal_dict
        kwargs.pop("torch_dtype", None)
        _QwenImageTransformer2DModel.__init__(self, **config.to_diffuser_dict())
        self.config: QwenImageTransformer2DModelConfig = config
        self.config.tie_word_embeddings = False

        # Install the Ulysses-SP joint-attention processor on every block. It is
        # a no-op (plain diffusers joint attention) when SP is disabled.
        sp_processor = QwenImageSPAttnProcessor(config)
        for block in self.transformer_blocks:
            block.attn.set_processor(sp_processor)

    @property
    def config(self):
        return self._internal_dict

    @config.setter
    def config(self, value):
        self._internal_dict = value

    @staticmethod
    def _as_list(value: Any, length: int | None = None) -> list[Any]:
        if value is None:
            if length is None:
                return []
            return [None] * length
        if isinstance(value, list):
            return value
        if length is not None and isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == length:
            return [value[idx : idx + 1] for idx in range(length)]
        return [value]

    @staticmethod
    def _normalize_img_shapes(sample_img_shapes: Any) -> list[list[tuple[int, int, int]]]:
        if isinstance(sample_img_shapes, torch.Tensor):
            sample_img_shapes = sample_img_shapes.detach().cpu().tolist()

        def _is_fhw(value: Any) -> bool:
            return isinstance(value, (list, tuple)) and len(value) == 3 and all(isinstance(x, int) for x in value)

        if _is_fhw(sample_img_shapes):
            return [[tuple(int(x) for x in sample_img_shapes)]]

        if isinstance(sample_img_shapes, list):
            if len(sample_img_shapes) == 1 and _is_fhw(sample_img_shapes[0]):
                return [[tuple(int(x) for x in sample_img_shapes[0])]]
            if len(sample_img_shapes) == 1 and isinstance(sample_img_shapes[0], list):
                nested = sample_img_shapes[0]
                if all(_is_fhw(item) for item in nested):
                    return [[tuple(int(x) for x in item) for item in nested]]
            if all(_is_fhw(item) for item in sample_img_shapes):
                return [[tuple(int(x) for x in item) for item in sample_img_shapes]]

        raise ValueError(f"Unsupported img_shapes format: {sample_img_shapes}")

    def predict_noise(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor | None = None,
        img_shapes: Any = None,
        guidance: torch.Tensor | None = None,
        additional_t_cond: torch.Tensor | None = None,
        return_dict: bool = False,
    ):
        """Single raw noise prediction via the diffusers backbone.

        This is the sole wrapper around the underlying diffusers ``forward``:
        it casts inputs to the model dtype and forwards everything else
        through. Both the supervised loss path and the inference / RL path
        in :meth:`forward` go through this method to avoid duplicated logic.
        """
        param_dtype = self.dtype
        return _QwenImageTransformer2DModel.forward(
            self,
            hidden_states=hidden_states.to(dtype=param_dtype),
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states.to(dtype=param_dtype),
            encoder_hidden_states_mask=encoder_hidden_states_mask,
            img_shapes=img_shapes,
            guidance=guidance,
            additional_t_cond=additional_t_cond,
            return_dict=return_dict,
        )

    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.Tensor | list[torch.Tensor],
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        training_target: torch.Tensor | list[torch.Tensor] | None = None,
        img_shapes: Any = None,
        encoder_hidden_states_mask: torch.Tensor | list[torch.Tensor] | None = None,
        guidance: torch.Tensor | list[torch.Tensor] | None = None,
        additional_t_cond: torch.Tensor | list[torch.Tensor] | None = None,
        latents: torch.Tensor | list[torch.Tensor] | None = None,
        loss_weights: torch.Tensor | list[torch.Tensor] | None = None,
        return_dict: bool = True,
    ):
        if training_target is None:
            return self.predict_noise(
                hidden_states=hidden_states,
                timestep=timestep,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                img_shapes=img_shapes,
                guidance=guidance,
                additional_t_cond=additional_t_cond,
                return_dict=return_dict,
            )

        if img_shapes is None:
            raise ValueError("Qwen-Image supervised training forward requires `img_shapes`.")

        hidden_states_list = self._as_list(hidden_states)
        sample_count = len(hidden_states_list)
        timestep_list = self._as_list(timestep, sample_count)
        encoder_hidden_states_list = self._as_list(encoder_hidden_states, sample_count)
        target_list = self._as_list(training_target, sample_count)
        img_shapes_list = self._as_list(img_shapes, sample_count)
        mask_list = self._as_list(encoder_hidden_states_mask, sample_count)
        guidance_list = self._as_list(guidance, sample_count)
        additional_t_cond_list = self._as_list(additional_t_cond, sample_count)
        weights_list = self._as_list(loss_weights, sample_count)
        if not sample_count or any(
            len(items) != sample_count
            for items in (
                timestep_list,
                encoder_hidden_states_list,
                target_list,
                img_shapes_list,
                mask_list,
                guidance_list,
                additional_t_cond_list,
                weights_list,
            )
        ):
            raise ValueError("Qwen-Image forward fields must have the same nonzero sample count.")

        per_sample_losses = []
        predictions = []
        for (
            sample_hs,
            sample_ts,
            sample_enc_hs,
            sample_target,
            sample_img_shapes,
            sample_mask,
            sample_guidance,
            sample_add_t_cond,
            sample_weights,
        ) in zip(
            hidden_states_list,
            timestep_list,
            encoder_hidden_states_list,
            target_list,
            img_shapes_list,
            mask_list,
            guidance_list,
            additional_t_cond_list,
            weights_list,
        ):
            prediction = self.predict_noise(
                hidden_states=sample_hs,
                timestep=sample_ts,
                encoder_hidden_states=sample_enc_hs,
                encoder_hidden_states_mask=sample_mask,
                img_shapes=self._normalize_img_shapes(sample_img_shapes),
                guidance=sample_guidance,
                additional_t_cond=sample_add_t_cond,
            )[0]
            if prediction.shape != sample_target.shape:
                raise ValueError("Qwen-Image prediction and training_target shapes must match exactly.")
            predictions.append(prediction)
            per_sample_loss = F.mse_loss(prediction.float(), sample_target.float(), reduction="none")
            per_sample_loss = per_sample_loss.view(per_sample_loss.shape[0], -1).mean(dim=1)
            if sample_weights is not None:
                sample_weights = torch.as_tensor(sample_weights, device=prediction.device, dtype=torch.float32)
                if sample_weights.shape != per_sample_loss.shape:
                    raise ValueError("Qwen-Image loss_weights must contain one weight per image.")
                per_sample_loss = per_sample_loss * sample_weights
            per_sample_losses.append(per_sample_loss)

        loss = torch.cat(per_sample_losses).mean()
        return QwenImageModelOutput(loss={"mse_loss": loss}, predictions=predictions)

    def save_pretrained(self, path, **kwargs):
        hf_config = copy.deepcopy(self.config)
        self.config = {**self.config.to_diffuser_dict(), "ops_implementation": dict(self.config.ops_implementation)}
        try:
            _QwenImageTransformer2DModel.save_pretrained(self, path, **kwargs)
        finally:
            self.config = hf_config

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        ops_implementation = kwargs.pop("ops_implementation", None)
        attn_implementation = kwargs.pop("attn_implementation", None)
        provided_config = kwargs.pop("config", None)

        override_kwargs: dict[str, Any] = {}
        if ops_implementation is not None:
            override_kwargs["ops_implementation"] = ops_implementation
        if attn_implementation is not None:
            override_kwargs["attn_implementation"] = attn_implementation

        valid_keys = set(QWEN_IMAGE_INIT_SIGNATURE.parameters) - {"self"}
        caller_diffuser_overrides = {k: kwargs[k] for k in valid_keys if k in kwargs}

        veomni_cfg = None
        if provided_config is not None:
            if isinstance(provided_config, cls.config_class):
                veomni_cfg = copy.deepcopy(provided_config)
                veomni_cfg._apply_ops_overrides(
                    ops_implementation=ops_implementation,
                    attn_implementation=attn_implementation,
                )
            elif isinstance(provided_config, Mapping):
                veomni_cfg = cls.config_class.from_dict(dict(provided_config), **override_kwargs)
            else:
                raise TypeError(
                    f"config must be a {cls.config_class.__name__} or Mapping, got {type(provided_config).__name__}."
                )
            kwargs = {**veomni_cfg.to_diffuser_dict(), **kwargs}

        if veomni_cfg is None:
            hub_kwargs = {
                key: kwargs[key]
                for key in ("cache_dir", "revision", "token", "local_files_only", "subfolder")
                if key in kwargs
            }
            veomni_cfg = cls.config_class.from_pretrained(
                path, **hub_kwargs, **caller_diffuser_overrides, **override_kwargs
            )
            kwargs = {**veomni_cfg.to_diffuser_dict(), **kwargs}

        loaded = _QwenImageTransformer2DModel.from_pretrained(path, **kwargs)
        diffusers_model = loaded[0] if isinstance(loaded, tuple) else loaded
        diffusers_model.__class__ = cls

        for key, value in caller_diffuser_overrides.items():
            setattr(veomni_cfg, key, value)

        diffusers_model.config = veomni_cfg
        diffusers_model.config.tie_word_embeddings = False

        # __init__ is bypassed by from_pretrained, so install the SP processor here too.
        sp_processor = QwenImageSPAttnProcessor(veomni_cfg)
        for block in diffusers_model.transformer_blocks:
            block.attn.set_processor(sp_processor)
        return loaded
