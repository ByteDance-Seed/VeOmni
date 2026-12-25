"""Unified MiniMax-H3 DiT SeedOmni module (AV T2VA/FL2VA/Ref2VA + Image T2I/I2I).

Standalone single-file implementation of ``MiniMaxH3DiT``, packed sequence
builders, FlowMatch/PDD schedulers, CFG-calibrated FM objectives, and the
SeedOmni module wrapper ``MiniMaxH3DiTModule``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, NamedTuple, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_layers import GradientCheckpointingLayer

from veomni.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from veomni.distributed.sequence_parallel.comm import get_ulysses_sequence_parallel_group
from veomni.distributed.sequence_parallel.ulysses import (
    _all_to_all_single,
    _AsyncA2A,
    _Gather,
)
from veomni.ops import VeomniOp
from veomni.utils.device import is_nvidia_cuda_device

from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ....mixins.base_mixin import BaseMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem
from ...module_modeling_base import PretrainedOmniModule
from ..item_meta import (
    AUDIO_LATENT_KEY,
    COND_KIND_KEY,
    HAS_AUDIO_KEY,
    IMAGE_LATENT_KEY,
    KEYFRAME_INDICES_KEY,
    NEG_TEXT_TOKEN_TAGS_KEY,
    NUM_FRAMES_KEY,
    REF_INDEX_KEY,
    TEXT_ENCODED_KEY,
    TEXT_TOKEN_TAGS_KEY,
    VIDEO_LATENT_KEY,
)
from .configuration import DEFAULT_SIGMAS, MiniMaxH3DiTConfig


# =============================================================================
# Attention Binding & Precision Helpers
# =============================================================================


def bind_minimax_attention(module: nn.Module, *, is_causal: bool, impl: str | None = None, config=None) -> None:
    """Attach the configured ``attention/standard`` handle and HF interface attrs."""
    if impl is None:
        impl = config.ops_config.attn_implementation if config is not None else "veomni_sdpa"
    num_heads = module.num_heads
    module.veomni_attn = VeomniOp("attention", "standard", impl)
    module.is_causal = is_causal
    module.layer_idx = getattr(module, "layer_idx", None)
    module.num_key_value_heads = num_heads
    module.num_key_value_groups = 1
    module.config = SimpleNamespace(_attn_implementation=impl)


def minimax_attention(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    scaling: float | None = None,
    sliding_window: int | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Run interned attention on ``(B, H, S, D)`` and return the same layout."""
    output, _ = module.veomni_attn(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=0.0,
        scaling=scaling,
        sliding_window=sliding_window,
        is_causal=module.is_causal,
        skip_ulysses=True,
        **kwargs,
    )
    return output.transpose(1, 2)


def is_flash_attn_impl(impl: str) -> bool:
    """True when the selected attention impl can take FA varlen kwargs."""
    return "flash_attention" in impl


def is_sdpa_attn_impl(impl: str) -> bool:
    """True when packed segments should use ``F.scaled_dot_product_attention``."""
    return impl in ("sdpa", "veomni_sdpa")


def _validate_fp32_metadata(timesteps: torch.Tensor, position_ids: torch.Tensor) -> None:
    """Reject timestep and position inputs that have already lost FP32 precision."""
    if any(tensor.is_floating_point() and tensor.element_size() < 4 for tensor in (timesteps, position_ids)):
        raise ValueError(
            "H3 floating-point timesteps and positions need FP32 or higher. Set cast_forward_inputs=False."
        )


# =============================================================================
# Standalone MiniMaxH3DiT Backbone
# =============================================================================

MINIMAX_H3_ADALN_MODALITY_NUM = 3
_PATCH_T, _PATCH_H, _PATCH_W = 1, 2, 2


def patchify_video(latent: torch.Tensor) -> torch.Tensor:
    # [1,24,T,H,W] -> [T*(H/2)*(W/2), 96]
    b, c, ft, fh, fw = (int(x) for x in latent.shape)
    t, h, w = ft // _PATCH_T, fh // _PATCH_H, fw // _PATCH_W
    packed = latent.reshape(b, c, t, _PATCH_T, h, _PATCH_H, w, _PATCH_W)
    packed = packed.permute(0, 2, 4, 6, 1, 3, 5, 7)
    return packed.reshape(b * t * h * w, c * _PATCH_T * _PATCH_H * _PATCH_W).contiguous()


def unpatchify_video(rows: torch.Tensor, ft: int, fh: int, fw: int, channel: int = 24) -> torch.Tensor:
    # [T*(H/2)*(W/2), 96] -> [1,24,T,H,W]
    t, h, w = ft // _PATCH_T, fh // _PATCH_H, fw // _PATCH_W
    packed = rows.reshape(-1, t, h, w, channel, _PATCH_T, _PATCH_H, _PATCH_W)
    latent = packed.permute(0, 4, 1, 5, 2, 6, 3, 7)
    return latent.reshape(-1, channel, ft, fh, fw).contiguous()


def pack_audio(latent: torch.Tensor) -> torch.Tensor:
    # [audio_channel, 32, T] -> [audio_channel*T, 32] (channel-major)
    ac, ld, steps = (int(x) for x in latent.shape)
    return latent.permute(0, 2, 1).reshape(ac * steps, ld).contiguous()


def unpack_audio(rows: torch.Tensor, audio_channel: int, steps: int, latent_dim: int = 32) -> torch.Tensor:
    # [audio_channel*T, 32] -> [audio_channel, 32, T]
    return rows.reshape(audio_channel, steps, latent_dim).permute(0, 2, 1).contiguous()


class VeomniRMSNorm(nn.Module):
    """``rms_norm`` / ``standard``. Impl from ``rms_norm_implementation``, else eager."""

    def __init__(self, size: int, *, eps: float, config=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size))
        rms_norm_impl = config.ops_config.rms_norm_implementation if config is not None else "eager"
        self.veomni_rms_norm = VeomniOp("rms_norm", "standard", rms_norm_impl)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.veomni_rms_norm(x, self.weight, eps=self.eps)


def _modulate_scale_shift(x, shift, scale, indices):
    return (x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(x.dtype)


def _modulate_gate(x, gate, other, indices):
    return (x + gate.index_select(0, indices) * other).to(x.dtype)


class _PackedBounds(NamedTuple):
    """Packed segment bounds as device ``int32`` tensor and host integers."""

    device: torch.Tensor
    host: tuple[int, ...]


def _sdpa_varlen_attention(q, k, v, cu_seqlens, softmax_scale, compatibility_mode=False):
    del compatibility_mode
    out = torch.zeros_like(q)
    bounds = tuple(cu_seqlens.tolist()) if isinstance(cu_seqlens, torch.Tensor) else cu_seqlens
    for start, stop in zip(bounds[:-1], bounds[1:]):
        if stop == start:
            continue
        seg_q = q[start:stop].transpose(0, 1).unsqueeze(0)
        seg_k = k[start:stop].transpose(0, 1).unsqueeze(0)
        seg_v = v[start:stop].transpose(0, 1).unsqueeze(0)
        seg_out = nn.functional.scaled_dot_product_attention(seg_q, seg_k, seg_v, scale=softmax_scale)
        out[start:stop] = seg_out.squeeze(0).transpose(0, 1)
    return out


class MiniMaxH3Rope(nn.Module):
    def __init__(self, inv_freq_len: int) -> None:
        super().__init__()
        self.inv_freq_len = inv_freq_len
        self.register_buffer("inv_freq", self._build_inv_freq(), persistent=False)

    def _build_inv_freq(self, device=None) -> torch.Tensor:
        steps = torch.arange(0, self.inv_freq_len, dtype=torch.float32, device=device)
        return 1.0 / (10000.0 ** (steps / self.inv_freq_len))

    def forward(self, img_position_ids: torch.Tensor) -> torch.Tensor:
        if img_position_ids.dim() != 3 or img_position_ids.shape[0] != 1:
            raise ValueError(f"img_position_ids must be [1, S, 3], got {list(img_position_ids.shape)}")
        pos = img_position_ids[0].to(torch.float32)
        inv_freq = self._build_inv_freq(pos.device)
        per_axis = pos.unsqueeze(-1) * inv_freq.view(1, 1, -1)
        t_f, h_f, w_f = per_axis.unbind(dim=1)
        half = torch.cat((t_f, h_f, w_f), dim=-1)
        return torch.cat((half, half), dim=-1)


def _cast_linear_input(module, args):
    """Adapt activations after FSDP has materialized this projection's parameters."""
    return (args[0].to(module.weight.dtype), *args[1:])


class MiniMaxH3FP32Linear(nn.Linear):
    """Keep checkpoint FP32 projections independent of the block/autocast dtype."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, dtype=torch.float32)

    def _apply(self, fn, recurse=True):
        def keep_fp32(tensor):
            converted = fn(tensor)
            if tensor.dtype == torch.float32 and converted.dtype != torch.float32:
                return tensor.to(device=converted.device)
            return converted

        return super()._apply(keep_fp32, recurse=recurse)

    def forward(self, x):
        device_type = x.device.type
        autocast_context = (
            torch.autocast(device_type=device_type, enabled=False)
            if torch.amp.is_autocast_available(device_type)
            else nullcontext()
        )
        with autocast_context:
            return super().forward(x.to(self.weight.dtype))


class MiniMaxH3StandaloneFP32Linear(MiniMaxH3FP32Linear):
    """An FP32 projection with its own FSDP2 boundary."""


class MiniMaxH3PDDHeads(nn.Sequential):
    """Gather all FP32 heads in one FSDP2 unit before rank-local selection."""

    def forward(self, hidden_states, step_index):
        if not isinstance(step_index, list):
            return self._project(hidden_states, step_index)
        lengths = [length for _, length in step_index]
        return torch.cat(
            [self._project(rows, index) for (index, _), rows in zip(step_index, hidden_states.split(lengths))]
        )

    def _project(self, hidden_states, step_index):
        if not 0 <= step_index < len(self):
            raise IndexError(f"pdd_step_index {step_index} is outside [0, {len(self)}).")
        return self[step_index](hidden_states)


class MiniMaxH3TimeEmbedder(nn.Module):
    def __init__(self, timestep_input_dim, time_embed_hidden_size, time_embed_dim):
        super().__init__()
        self.frequency_embedding_size = timestep_input_dim
        self.proj_in = MiniMaxH3StandaloneFP32Linear(timestep_input_dim, time_embed_hidden_size, bias=True)
        self.proj_out = MiniMaxH3StandaloneFP32Linear(time_embed_hidden_size, time_embed_dim, bias=True)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.frequency_embedding_size // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t.to(torch.float32)[:, None] * freqs[None]
        t_freq = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        hidden = self.proj_in(t_freq)
        hidden = nn.functional.silu(hidden)
        return self.proj_out(hidden)


class MiniMaxH3Attention(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, attention_head_dim, qk_norm_eps, config=None):
        super().__init__()
        self.num_heads = num_attention_heads
        self.head_dim = attention_head_dim
        inner_dim = self.num_heads * self.head_dim
        self.softmax_scale = self.head_dim**-0.5
        self.qkv_proj = nn.Linear(hidden_size, inner_dim * 3, bias=False)
        self.q_norm = VeomniRMSNorm(attention_head_dim, eps=qk_norm_eps, config=config)
        self.k_norm = VeomniRMSNorm(attention_head_dim, eps=qk_norm_eps, config=config)
        self.out_proj = nn.Linear(inner_dim, hidden_size, bias=False)
        impl = config.ops_config.attn_implementation if config is not None else "veomni_sdpa"
        if is_flash_attn_impl(impl):
            impl = "veomni_sdpa"
        bind_minimax_attention(self, is_causal=False, impl=impl, config=config)
        rope_impl = config.ops_config.rotary_pos_emb_implementation if config is not None else "eager"
        self.veomni_rope = VeomniOp("rope", "partial", rope_impl)

    def _run_packed_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int | None,
        valid_seqlen: int,
    ) -> torch.Tensor:
        """One FlashAttention varlen call over the packed multi-sample sequence."""
        total = q.shape[0]
        query = q[:valid_seqlen].unsqueeze(0).transpose(1, 2)
        key = k[:valid_seqlen].unsqueeze(0).transpose(1, 2)
        value = v[:valid_seqlen].unsqueeze(0).transpose(1, 2)
        max_seqlen = valid_seqlen if max_seqlen is None else max_seqlen
        if not isinstance(cu_seqlens, torch.Tensor):
            cu_seqlens = torch.tensor(cu_seqlens, device=query.device, dtype=torch.int32)
        cu_seqlens = cu_seqlens.to(device=query.device, dtype=torch.int32)
        packed = minimax_attention(
            self,
            query,
            key,
            value,
            scaling=self.softmax_scale,
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=max_seqlen,
            max_length_k=max_seqlen,
        )
        packed = packed.squeeze(0).transpose(0, 1)
        if packed.shape[0] == total:
            return packed
        out = q.new_zeros(total, q.shape[1], q.shape[2])
        out[:valid_seqlen] = packed
        return out

    def _segment_attention(self, q, k, v, *, cu_seqlens, compatibility_mode=False):
        if compatibility_mode or is_sdpa_attn_impl(self.config._attn_implementation):
            return _sdpa_varlen_attention(
                q,
                k,
                v,
                cu_seqlens=cu_seqlens,
                softmax_scale=self.softmax_scale,
                compatibility_mode=compatibility_mode,
            )
        bounds = tuple(cu_seqlens.tolist()) if isinstance(cu_seqlens, torch.Tensor) else cu_seqlens
        out = torch.zeros_like(q)
        for start, stop in zip(bounds[:-1], bounds[1:]):
            if stop == start:
                continue
            segment = minimax_attention(
                self,
                q[start:stop].transpose(0, 1).unsqueeze(0),
                k[start:stop].transpose(0, 1).unsqueeze(0),
                v[start:stop].transpose(0, 1).unsqueeze(0),
                scaling=self.softmax_scale,
            )
            out[start:stop] = segment.squeeze(0).transpose(0, 1)
        return out

    def _attention(self, q, k, v, *, cu_seqlens, max_seqlen, valid_seqlen):
        packed_attention = isinstance(cu_seqlens, _PackedBounds)
        if packed_attention and is_flash_attn_impl(self.config._attn_implementation):
            return self._run_packed_attention(
                q, k, v, cu_seqlens=cu_seqlens.device, max_seqlen=max_seqlen, valid_seqlen=valid_seqlen
            )
        return self._segment_attention(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens.host if packed_attention else cu_seqlens,
            compatibility_mode=packed_attention,
        )

    def forward(self, x, *, rope_cos, rope_sin, cu_seqlens, max_seqlen=None, valid_seqlen=None, use_ulysses=False):
        if valid_seqlen is None:
            if isinstance(cu_seqlens, _PackedBounds):
                valid_seqlen = cu_seqlens.host[-1]
            elif isinstance(cu_seqlens, tuple):
                valid_seqlen = cu_seqlens[-1]
            else:
                valid_seqlen = x.shape[0]
        sp_group = get_ulysses_sequence_parallel_group() if use_ulysses else None
        total = x.shape[0]
        qkv = self.qkv_proj(x)
        qkv = qkv.view(total, self.num_heads, 3, self.head_dim)
        if sp_group is not None:
            sp_world = dist.get_world_size(sp_group)
            assert self.num_heads % sp_world == 0
            nb = self.num_heads // sp_world
            blocks = qkv.view(total, nb, sp_world, 3, self.head_dim).unbind(1)
            w = _all_to_all_single(blocks[0], 1, 0, sp_group, async_op=True)
            out_blocks = []
            o_wait, o_prev = None, None
            for i, b in enumerate(blocks):
                w_next = None
                if i + 1 < nb:
                    w_next = _all_to_all_single(blocks[i + 1], 1, 0, sp_group, async_op=True)
                full = _AsyncA2A.apply(w, b, 1, 0, sp_group)
                q = self.q_norm(full[:, :, 0])
                k = self.k_norm(full[:, :, 1])
                if rope_cos is not None:
                    q, k = self.veomni_rope(q, k, rope_cos, rope_sin)
                o = self._attention(
                    q,
                    k,
                    full[:, :, 2],
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max_seqlen,
                    valid_seqlen=valid_seqlen,
                )
                if o_wait is not None:
                    out_blocks.append(_AsyncA2A.apply(o_wait, o_prev, 0, 1, sp_group))
                o_wait = _all_to_all_single(o, 0, 1, sp_group, async_op=True)
                o_prev = o
                w = w_next
            out_blocks.append(_AsyncA2A.apply(o_wait, o_prev, 0, 1, sp_group))
            out = torch.cat(out_blocks, dim=1)
        else:
            q = qkv[:, :, 0, :]
            k = qkv[:, :, 1, :]
            v = qkv[:, :, 2, :]
            q = self.q_norm(q)
            k = self.k_norm(k)
            if rope_cos is not None:
                q, k = self.veomni_rope(q, k, rope_cos, rope_sin)
            out = self._attention(q, k, v, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, valid_seqlen=valid_seqlen)
        out = out.reshape(total, self.num_heads * self.head_dim)
        return self.out_proj(out)


class MiniMaxH3MLP(nn.Module):
    def __init__(self, hidden_size, ffn_hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, ffn_hidden_size * 2, bias=False)
        self.fc2 = nn.Linear(ffn_hidden_size, hidden_size, bias=False)

    def forward(self, x):
        hidden = self.fc1(x)
        gate, up = hidden.chunk(2, dim=-1)
        hidden = nn.functional.silu(gate) * up
        return self.fc2(hidden)


class MiniMaxH3AdalnProj(nn.Module):
    def __init__(self, hidden_size, time_embed_dim, out_features, *, expand_ratio, modality_num):
        super().__init__()
        if out_features != expand_ratio * hidden_size * modality_num:
            raise ValueError(
                f"adaln out_features mismatch: {out_features} != {expand_ratio}*{hidden_size}*{modality_num}"
            )
        self.expand_ratio = expand_ratio
        self.modality_num = modality_num
        self.hidden_size = hidden_size
        self.linear = nn.Linear(time_embed_dim, out_features, bias=True)
        self.linear.register_forward_pre_hook(_cast_linear_input)

    def forward(self, t_emb):
        x = nn.functional.silu(t_emb).to(self.linear.weight.dtype)
        x = self.linear(x)
        m = x.shape[0]
        x = x.view(m * self.modality_num, self.expand_ratio * self.hidden_size)
        return tuple(x.chunk(self.expand_ratio, dim=-1))


class MiniMaxH3TokenRefinerBlock(nn.Module):
    def __init__(
        self, hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size, norm_eps, qk_norm_eps, config=None
    ):
        super().__init__()
        self.norm1 = VeomniRMSNorm(hidden_size, eps=norm_eps, config=config)
        self.norm2 = VeomniRMSNorm(hidden_size, eps=norm_eps, config=config)
        self.attn = MiniMaxH3Attention(
            hidden_size, num_attention_heads, attention_head_dim, qk_norm_eps, config=config
        )
        self.mlp = MiniMaxH3MLP(hidden_size, ffn_hidden_size)

    def forward(self, x, *, cu_seqlens, max_seqlen, valid_seqlen):
        x = x + self.attn(
            self.norm1(x),
            rope_cos=None,
            rope_sin=None,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            valid_seqlen=valid_seqlen,
        )
        x = x + self.mlp(self.norm2(x))
        return x


class MiniMaxH3TokenRefiner(nn.Module):
    def __init__(
        self,
        num_layers,
        hidden_size,
        num_attention_heads,
        attention_head_dim,
        ffn_hidden_size,
        norm_eps,
        qk_norm_eps,
        final_norm_eps,
        config=None,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                MiniMaxH3TokenRefinerBlock(
                    hidden_size,
                    num_attention_heads,
                    attention_head_dim,
                    ffn_hidden_size,
                    norm_eps,
                    qk_norm_eps,
                    config=config,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = VeomniRMSNorm(hidden_size, eps=final_norm_eps, config=config)

    def forward(self, x, *, cu_seqlens, max_seqlen, valid_seqlen=None, sample_local=False):
        if sample_local and isinstance(cu_seqlens, _PackedBounds) and len(cu_seqlens.host) > 2:
            bounds = cu_seqlens.host
            segments = [(i, start, stop) for i, (start, stop) in enumerate(zip(bounds, bounds[1:])) if stop > start]
            if len(segments) > 1:
                outputs = []
                for index, start, stop in segments:
                    length = stop - start
                    device_cu = cu_seqlens.device[index : index + 2] - cu_seqlens.device[index]
                    local_cu = _PackedBounds(device_cu, (0, length))
                    outputs.append(
                        self.forward(x[start:stop], cu_seqlens=local_cu, max_seqlen=length, valid_seqlen=length)
                    )
                return torch.cat(outputs, dim=0)
        if valid_seqlen is None:
            valid_seqlen = x.shape[0]
        for block in self.blocks:
            x = block(x, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, valid_seqlen=valid_seqlen)
        return self.final_norm(x)


class MiniMaxH3DiTBlock(GradientCheckpointingLayer):
    def __init__(
        self,
        hidden_size,
        num_attention_heads,
        attention_head_dim,
        ffn_hidden_size,
        time_embed_dim,
        adaln_out_features,
        norm_eps,
        qk_norm_eps,
        config=None,
    ):
        super().__init__()
        self.norm1 = VeomniRMSNorm(hidden_size, eps=norm_eps, config=config)
        self.norm2 = VeomniRMSNorm(hidden_size, eps=norm_eps, config=config)
        self.attn = MiniMaxH3Attention(
            hidden_size, num_attention_heads, attention_head_dim, qk_norm_eps, config=config
        )
        self.mlp = MiniMaxH3MLP(hidden_size, ffn_hidden_size)
        self.adaln_proj = MiniMaxH3AdalnProj(
            hidden_size, time_embed_dim, adaln_out_features, expand_ratio=6, modality_num=MINIMAX_H3_ADALN_MODALITY_NUM
        )

    def forward(
        self,
        x,
        *,
        t_emb,
        combined_indices,
        rope_cos,
        rope_sin,
        cu_seqlens,
        max_seqlen,
        valid_seqlen,
        use_ulysses=False,
    ):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        residual = x
        h = self.norm1(x)
        h = _modulate_scale_shift(h, shift_msa, scale_msa, combined_indices)
        h = self.attn(
            h,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            valid_seqlen=valid_seqlen,
            use_ulysses=use_ulysses,
        )
        x = _modulate_gate(residual, gate_msa, h, combined_indices)
        residual = x
        h = self.norm2(x)
        h = _modulate_scale_shift(h, shift_mlp, scale_mlp, combined_indices)
        h = self.mlp(h)
        out = _modulate_gate(residual, gate_mlp, h, combined_indices)
        return out


class MiniMaxH3FinalLayer(nn.Module):
    def __init__(
        self,
        hidden_size,
        time_embed_dim,
        final_adaln_out_features,
        latents_dim,
        audio_latents_dim,
        patch_size,
        final_norm_eps,
        audio_enabled=True,
        num_pdd_heads=0,
        config=None,
    ):
        super().__init__()
        video_patch_dim = latents_dim * patch_size[0] * patch_size[1] * patch_size[2]
        self.norm = VeomniRMSNorm(hidden_size, eps=final_norm_eps, config=config)
        self.adaln_proj = MiniMaxH3AdalnProj(
            hidden_size, time_embed_dim, final_adaln_out_features, expand_ratio=2, modality_num=1
        )
        self.video_out = MiniMaxH3StandaloneFP32Linear(hidden_size, video_patch_dim, bias=True)
        self.audio_out = (
            MiniMaxH3StandaloneFP32Linear(hidden_size, audio_latents_dim, bias=True) if audio_enabled else None
        )
        self.pdd_out = (
            MiniMaxH3PDDHeads(
                *(MiniMaxH3FP32Linear(hidden_size, video_patch_dim, bias=True) for _ in range(num_pdd_heads))
            )
            if num_pdd_heads > 0
            else None
        )

    def forward(self, x, *, t_emb, inverse_indices, pdd_step_index=None):
        shift, scale = self.adaln_proj(t_emb)
        h = self.norm(x)
        h = _modulate_scale_shift(h, shift, scale, inverse_indices).to(torch.float32)
        if pdd_step_index is not None:
            if self.pdd_out is None:
                raise ValueError("pdd_step_index was provided but this model has no PDD output heads.")
            video = self.pdd_out(h, pdd_step_index)
        else:
            video = self.video_out(h)
        audio = self.audio_out(h) if self.audio_out is not None else None
        return video, audio


class MiniMaxH3DiT(nn.Module):
    _repeated_blocks = ["MiniMaxH3DiTBlock"]

    def __init__(
        self,
        num_layers: int = 8,
        token_refiner_num_layers: int = 2,
        hidden_size: int = 5376,
        num_attention_heads: int = 56,
        attention_head_dim: int = 128,
        ffn_hidden_size: int = 14336,
        latents_dim: int = 24,
        audio_latents_dim: int = 32,
        patch_size: tuple = (1, 2, 2),
        text_dim: int = 5120,
        timestep_input_dim: int = 256,
        time_embed_hidden_size: int = 5376,
        time_embed_dim: int = 2688,
        adaln_out_features: int = 96768,
        final_adaln_out_features: int = 10752,
        rope_inv_freq_len: int = 16,
        norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-5,
        final_norm_eps: float = 1e-5,
        audio_enabled: bool = True,
        num_pdd_heads: int = 0,
        config=None,
        **kwargs,
    ):
        del kwargs
        super().__init__()
        self._block_offload_enabled = False
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_channels_latents = latents_dim
        self.audio_enabled = audio_enabled
        self.num_pdd_heads = num_pdd_heads
        video_patch_dim = latents_dim * patch_size[0] * patch_size[1] * patch_size[2]

        self.video_patch_proj = MiniMaxH3StandaloneFP32Linear(video_patch_dim, hidden_size, bias=True)
        self.audio_patch_proj = (
            MiniMaxH3StandaloneFP32Linear(audio_latents_dim, hidden_size, bias=True) if audio_enabled else None
        )
        self.condition_proj = nn.Linear(text_dim, hidden_size, bias=True)
        self.condition_proj.register_forward_pre_hook(_cast_linear_input)
        self.time_embedder = MiniMaxH3TimeEmbedder(timestep_input_dim, time_embed_hidden_size, time_embed_dim)
        self.rope = MiniMaxH3Rope(rope_inv_freq_len)
        self.token_refiner = MiniMaxH3TokenRefiner(
            token_refiner_num_layers,
            hidden_size,
            num_attention_heads,
            attention_head_dim,
            ffn_hidden_size,
            norm_eps,
            qk_norm_eps,
            final_norm_eps,
            config=config,
        )
        self.blocks = nn.ModuleList(
            [
                MiniMaxH3DiTBlock(
                    hidden_size,
                    num_attention_heads,
                    attention_head_dim,
                    ffn_hidden_size,
                    time_embed_dim,
                    adaln_out_features,
                    norm_eps,
                    qk_norm_eps,
                    config=config,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_layer = MiniMaxH3FinalLayer(
            hidden_size,
            time_embed_dim,
            final_adaln_out_features,
            latents_dim,
            audio_latents_dim,
            patch_size,
            final_norm_eps,
            audio_enabled=audio_enabled,
            num_pdd_heads=num_pdd_heads,
            config=config,
        )

    def enable_block_offload(self, split: int | None = None):
        self._block_offload_enabled = True
        self._block_swap = (len(self.blocks) // 2) if split is None else split

    def _stage_side_modules(self, device):
        modules = (
            self.video_patch_proj,
            self.audio_patch_proj,
            self.condition_proj,
            self.time_embedder,
            self.rope,
            self.token_refiner,
            self.final_layer,
        )
        for module in modules:
            if module is None:
                continue
            module.to(device)

    def _embed(
        self,
        *,
        x,
        audio_x,
        text_embeddings_selected,
        unique_timesteps,
        img_pos,
        audio_pos,
        text_pos,
        refiner_cu_seqlens,
        refiner_max_seqlen,
        packed_batch,
        seq_len,
        device,
    ):
        x_rows = x if x.dim() == 2 else x[0].index_select(0, img_pos)
        video_embed = self.video_patch_proj(x_rows)
        text_rows = text_embeddings_selected.to(device=device)
        text_embed = self.condition_proj(text_rows)
        text_embed = text_embed.to(self.token_refiner.final_norm.weight.dtype)
        text_embed = self.token_refiner(
            text_embed,
            cu_seqlens=refiner_cu_seqlens,
            max_seqlen=refiner_max_seqlen,
            valid_seqlen=text_embed.shape[0],
            sample_local=packed_batch,
        )

        dtype = text_embed.dtype
        embeddings = torch.zeros((seq_len, self.hidden_size), device=device, dtype=dtype)
        embeddings[text_pos] = text_embed.to(dtype)[: text_pos.shape[0]]
        embeddings[img_pos] = video_embed.to(dtype)[: img_pos.shape[0]]
        if audio_x is not None:
            audio_rows = audio_x.view(-1, audio_x.shape[-1]).index_select(0, audio_pos)
            audio_embed = self.audio_patch_proj(audio_rows)
            embeddings[audio_pos] = audio_embed.to(dtype)[: audio_pos.shape[0]]

        t_emb = self.time_embedder(unique_timesteps)
        return embeddings, t_emb

    def forward(
        self,
        x,
        audio_x=None,
        img_position_ids=None,
        unique_timesteps=None,
        inverse_indices=None,
        update_mask=None,
        token_tags=None,
        prompt_embeds=None,
        img_pos_info=None,
        audio_pos_info=None,
        text_pos_info=None,
        img_pos_for_infer_output_info=None,
        packed_seq_params=None,
        refiner_packed_seq_params=None,
        update_audio_mask=None,
        skip_mask_out_condition=False,
        packed_batch=False,
        pdd_step_index=None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the H3 backbone on compact visual rows or a sequence-aligned audio/video input."""
        if self.audio_enabled != (audio_x is not None) or self.audio_enabled != (audio_pos_info is not None):
            raise ValueError("audio_x and audio_pos_info are required only when audio_enabled=True.")
        _validate_fp32_metadata(unique_timesteps, img_position_ids)
        inverse_indices = inverse_indices.view(-1).to(torch.long)
        token_tags = token_tags.view(-1).to(torch.long)
        text_selected = prompt_embeds

        img_pos = img_pos_info["position_ids"].view(-1).to(torch.long)
        audio_pos = audio_pos_info["position_ids"].view(-1).to(torch.long) if audio_x is not None else None
        text_pos = text_pos_info["position_ids"].view(-1).to(torch.long)
        infer_out_pos = img_pos_for_infer_output_info["position_ids"].view(-1).to(torch.long)

        sp_group = get_ulysses_sequence_parallel_group()
        if not self.audio_enabled and sp_group is not None:
            raise NotImplementedError("MiniMax-H3-Image does not support sequence parallelism yet.")
        sp_world = dist.get_world_size(sp_group) if sp_group is not None else 1
        sp_rank = dist.get_rank(sp_group) if sp_group is not None else 0
        if packed_batch and (sp_world != 1 or self._block_offload_enabled):
            raise ValueError("H3 multi-sample packing does not support sequence parallelism or block offload.")
        if packed_batch and (packed_seq_params is None or refiner_packed_seq_params is None):
            raise ValueError("H3 multi-sample packing requires packed_seq_params and refiner_packed_seq_params.")

        if img_position_ids.dim() != 3 or img_position_ids.shape[0] != 1 or img_position_ids.shape[-1] != 3:
            raise ValueError(f"img_position_ids must be [1, S, 3], got {list(img_position_ids.shape)}")
        seq_len = img_position_ids.shape[1]
        if x.dim() == 2:
            if x.shape[0] != img_pos.numel():
                raise ValueError("Compact visual input must have one row per visual position.")
        elif x.dim() != 3 or x.shape[:2] != (1, seq_len):
            raise ValueError(f"x must be [num_visual_rows, C] or [1, S, C], got {list(x.shape)}")
        if prompt_embeds.dim() != 2 or prompt_embeds.shape[0] != text_pos.numel():
            raise ValueError("prompt_embeds must have one embedding row per text position.")
        if token_tags.numel() != seq_len or inverse_indices.numel() != seq_len:
            raise ValueError("token_tags and inverse_indices must both have seq_len entries.")
        device = x.device

        if packed_seq_params is None:
            cu_seqlens, cu_host, max_seqlen = None, (0, seq_len), seq_len
        else:
            cu_seqlens = packed_seq_params["cu_seqlens_q"].to(torch.int32)
            max_seqlen = int(packed_seq_params["max_seqlen_q"])
            cu_host = packed_seq_params.get("cu_seqlens_host") or tuple(cu_seqlens.tolist())
        if refiner_packed_seq_params is None:
            refiner_max = text_pos.numel()
            refiner_cu, refiner_host = None, (0, refiner_max)
        else:
            refiner_cu = refiner_packed_seq_params["cu_seqlens_q"].to(torch.int32)
            refiner_max = int(refiner_packed_seq_params["max_seqlen_q"])
            refiner_host = refiner_packed_seq_params.get("cu_seqlens_host") or tuple(refiner_cu.tolist())

        if self._block_offload_enabled:
            self._stage_side_modules(device)

        unit = (seq_len + sp_world - 1) // sp_world
        padded_seq_len = unit * sp_world
        pad = padded_seq_len - seq_len
        if pad and sp_world > 1:
            img_position_ids = torch.cat((img_position_ids, img_position_ids[:, -1:, :].expand(-1, pad, -1)), dim=1)

        rope_freqs = self.rope(img_position_ids).to(device)

        decoder_input, t_emb = self._embed(
            x=x,
            audio_x=audio_x,
            text_embeddings_selected=text_selected,
            unique_timesteps=unique_timesteps.view(-1).to(device),
            img_pos=img_pos.to(device),
            audio_pos=audio_pos.to(device) if audio_pos is not None else None,
            text_pos=text_pos.to(device),
            refiner_cu_seqlens=_PackedBounds(refiner_cu.to(device), refiner_host) if packed_batch else refiner_host,
            refiner_max_seqlen=refiner_max,
            packed_batch=packed_batch,
            seq_len=padded_seq_len,
            device=device,
        )

        if pad and sp_world > 1:
            inverse_indices = torch.cat((inverse_indices, inverse_indices.new_zeros(pad)))
            token_tags = torch.cat((token_tags, token_tags.new_zeros(pad)))

        combined_indices = (inverse_indices * MINIMAX_H3_ADALN_MODALITY_NUM + token_tags.clamp(min=0)).to(device)
        inverse_indices = inverse_indices.to(device)

        rope_cos = torch.cos(rope_freqs).to(decoder_input.dtype)
        rope_sin = torch.sin(rope_freqs).to(decoder_input.dtype)

        if sp_world > 1:
            decoder_input = decoder_input.narrow(0, unit * sp_rank, unit)
            combined_indices = combined_indices.narrow(0, unit * sp_rank, unit)
            inverse_indices = inverse_indices.narrow(0, unit * sp_rank, unit)

        hidden = decoder_input
        cu_seqlens = _PackedBounds(cu_seqlens.to(device), cu_host) if packed_batch else cu_host
        block_swap = self._block_swap if self._block_offload_enabled else 0
        block_kwargs = {
            "t_emb": t_emb,
            "combined_indices": combined_indices,
            "rope_cos": rope_cos,
            "rope_sin": rope_sin,
            "cu_seqlens": cu_seqlens,
            "max_seqlen": max_seqlen,
            "valid_seqlen": seq_len,
            "use_ulysses": sp_world > 1,
        }
        for i, block in enumerate(self.blocks):
            if self._block_offload_enabled:
                if i == 0:
                    for b in self.blocks[:block_swap]:
                        b.to(device)
                elif i == block_swap:
                    for b in self.blocks[:block_swap]:
                        b.to("cpu")
                    for b in self.blocks[block_swap:]:
                        b.to(device)
            hidden = block(hidden, **block_kwargs)

        if self._block_offload_enabled:
            for b in self.blocks[block_swap:]:
                b.to("cpu")

        video_logits, audio_logits = self.final_layer(
            hidden, t_emb=t_emb, inverse_indices=inverse_indices, pdd_step_index=pdd_step_index
        )

        if sp_group is not None:
            video_logits = _Gather.apply(sp_group, video_logits, 0, True, False)
            if audio_pos is not None:
                audio_logits = _Gather.apply(sp_group, audio_logits, 0, True, False)

        video_logits = video_logits.index_select(0, infer_out_pos.to(device))
        audio_logits = audio_logits.index_select(0, audio_pos.to(device)) if audio_pos is not None else None
        if not skip_mask_out_condition:
            update_mask = update_mask.view(-1).to(device)
            if update_mask.shape[0] != video_logits.shape[0]:
                raise ValueError(f"update_mask length mismatch: {update_mask.shape[0]} != {video_logits.shape[0]}")
            video_logits = video_logits * update_mask.unsqueeze(-1)
            if update_audio_mask is not None and audio_logits is not None:
                audio_logits = audio_logits * update_audio_mask.view(-1).unsqueeze(-1)
        return video_logits, audio_logits


# =============================================================================
# Packed Sequence, Batch Packing, Schedulers, CFG, and Objectives
# =============================================================================

_VIDEO_FIRST_ID = -3
_VIDEO_ID = -2
_VIDEO_LAST_ID = -4
_PAD_ID = -1
_TEXT_ID = -5
_AUDIO_FIRST_ID = -15
_AUDIO_ID = -14
_IMGVID_COND_ID = -11

_INTERP = 32
_T_GROUP = 5
_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
_FRAME_RESCALE = 5.0 / 3.0

MINIMAX_H3_IMAGE_TAG = 0
MINIMAX_H3_TEXT_TAG = 1


def _axis_from_sqrt_area(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) * 0.5
    right = left + ratio
    grid = np.linspace(left, right, dim // patch, endpoint=False) * _INTERP
    return torch.from_numpy(grid).to(torch.float64)


def _video_t_grid(n: int, origin: float) -> torch.Tensor:
    spans = torch.tensor(
        [_FRAME_RESCALE * _FRAME_PER_TOKEN[k % _T_GROUP] for k in range(n)],
        dtype=torch.float64,
    )
    return origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def _temporal_position_span(temporal_length: int) -> float:
    spans = np.ones(int(temporal_length), dtype=np.float64) * _FRAME_RESCALE
    for token_index in range(_T_GROUP):
        spans[token_index::_T_GROUP] *= _FRAME_PER_TOKEN[token_index]
    return float(spans.sum())


def build_packed_fl2va(
    text_len: int,
    latent_t: int,
    latent_h: int,
    latent_w: int,
    audio_t: int,
    keyframe_indices: list[int],
    audio_channel: int = 2,
    text_token_tags: torch.Tensor | None = None,
) -> dict:
    """Build packed sequence for ``[text | cond | audio | video]`` FL2VA layout."""
    ph = latent_h // _PATCH_H
    pw = latent_w // _PATCH_W
    frame_rows = ph * pw
    video_rows = latent_t * frame_rows
    audio_rows = audio_t * audio_channel
    num_keyframes = len(keyframe_indices)
    cond_rows = num_keyframes * frame_rows
    used = text_len + cond_rows + audio_rows + video_rows
    seq_len = used

    text_sl = slice(0, text_len)
    cond_sl = slice(text_len, text_len + cond_rows)
    audio_sl = slice(cond_sl.stop, cond_sl.stop + audio_rows)
    video_sl = slice(audio_sl.stop, audio_sl.stop + video_rows)

    input_ids = torch.full((seq_len,), _PAD_ID, dtype=torch.int64)
    input_ids[text_sl] = _TEXT_ID
    input_ids[cond_sl] = _IMGVID_COND_ID
    input_ids[audio_sl] = _AUDIO_ID
    if audio_rows > 0:
        input_ids[audio_sl.start] = _AUDIO_FIRST_ID
    input_ids[video_sl] = _VIDEO_ID
    if video_rows > 0:
        input_ids[video_sl.start] = _VIDEO_FIRST_ID
        input_ids[video_sl.stop - 1] = _VIDEO_LAST_ID

    img_pos = torch.cat([torch.arange(cond_sl.start, cond_sl.stop), torch.arange(video_sl.start, video_sl.stop)])
    update_mask = torch.zeros(img_pos.shape[0], dtype=torch.bool)
    update_mask[cond_rows:] = True

    audio_pos = torch.arange(audio_sl.start, audio_sl.stop)
    text_pos = torch.arange(0, text_len)

    g = torch.zeros(seq_len, 3, dtype=torch.float64)
    g[text_sl, 0] = torch.arange(text_len, dtype=torch.float64)

    sqrt_area = np.sqrt(latent_h * latent_w)
    h_grid = _axis_from_sqrt_area(latent_h, _PATCH_H, sqrt_area)
    w_grid = _axis_from_sqrt_area(latent_w, _PATCH_W, sqrt_area)
    hh, ww = torch.meshgrid(h_grid, w_grid, indexing="ij")
    frame = torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1)

    t_grid_video = _video_t_grid(latent_t, float(text_len))
    temporal_span = _temporal_position_span(latent_t)
    for i, idx in enumerate(keyframe_indices):
        sl = slice(i * frame_rows, (i + 1) * frame_rows)
        if idx == 0:
            cond_t = float(text_len)
        else:
            cond_t = float(text_len) + temporal_span - _FRAME_RESCALE
        cond_g = torch.empty(frame_rows, 3, dtype=torch.float64)
        cond_g[:, 0] = cond_t
        cond_g[:, 1:] = frame
        g[cond_sl.start + sl.start : cond_sl.start + sl.stop] = cond_g

    video_g = torch.empty(latent_t, frame_rows, 3, dtype=torch.float64)
    video_g[:, :, 0] = t_grid_video[:, None]
    video_g[:, :, 1:] = frame[None]
    g[video_sl] = video_g.reshape(-1, 3)

    audio_t_grid = float(text_len) + torch.arange(audio_t, dtype=torch.float64)
    g[audio_sl, 0] = audio_t_grid.repeat(audio_channel)
    g[audio_sl, 2] = torch.cat(
        [
            torch.full((audio_t,), float(w_grid[0]), dtype=torch.float64),
            torch.full((audio_rows - audio_t,), float(w_grid[-1]), dtype=torch.float64),
        ]
    )

    token_tags = torch.full((seq_len,), -1, dtype=torch.long)
    token_tags[text_sl] = 1
    token_tags[audio_sl] = 2
    token_tags[img_pos] = 0
    if text_token_tags is not None:
        token_tags[text_pos] = text_token_tags.long()

    cu = torch.tensor([0, used], dtype=torch.int32)

    return {
        "seq_len": int(seq_len),
        "img_pos": img_pos.to(torch.long),
        "audio_pos": audio_pos.to(torch.long),
        "text_pos": text_pos.to(torch.long),
        "update_mask": update_mask,
        "img_position_ids": g.unsqueeze(0),
        "token_tags": token_tags,
        "cu_seqlens": cu,
        "text_len": int(text_len),
        "audio_channel": audio_channel,
        "audio_t": audio_t,
        "latent_t": latent_t,
        "latent_h_patched": ph,
        "latent_w_patched": pw,
        "cond_rows": cond_rows,
    }


def build_packed_ref2va(
    text_len: int,
    latent_t: int,
    latent_h: int,
    latent_w: int,
    audio_t: int,
    ref_blocks: list[dict],
    audio_channel: int = 2,
    text_token_tags: torch.Tensor | None = None,
) -> dict:
    """Build compact multimodal Ref2VA metadata using native inference coordinates."""
    if not ref_blocks:
        raise ValueError("Ref2VA requires at least one reference.")
    if audio_channel not in (1, 2):
        raise ValueError("Ref2VA supports mono or stereo audio.")
    pk = build_packed_fl2va(text_len, latent_t, latent_h, latent_w, audio_t, [], audio_channel, text_token_tags)
    grids, image_parts, audio_parts = [], [], []
    cursor, t_cursor = text_len, float(text_len)
    target_w_grid = _axis_from_sqrt_area(latent_w, 2, np.sqrt(latent_h * latent_w))
    for block in ref_blocks:
        kind = block["kind"]
        if kind not in ("image", "video", "audio", "video_audio"):
            raise ValueError(f"Unknown reference kind: {kind}")
        ref_at = int(block.get("ref_audio_t", 0))
        if (kind in ("audio", "video_audio") and ref_at <= 0) or (kind in ("image", "video") and ref_at != 0):
            raise ValueError("Only audio/video_audio references must have positive ref_audio_t.")
        w_grid = target_w_grid
        if kind != "audio":
            t, h, w = (int(block[key]) for key in ("latent_t", "latent_h", "latent_w"))
            if t < 1 or h < 2 or w < 2 or h % 2 or w % 2 or (kind == "image" and t != 1):
                raise ValueError("Reference geometry requires positive T, even H/W, and T=1 for images.")
            sqrt_area = np.sqrt(h * w)
            w_grid = _axis_from_sqrt_area(w, 2, sqrt_area)
            hh, ww = torch.meshgrid(_axis_from_sqrt_area(h, 2, sqrt_area), w_grid, indexing="ij")
            visual_grid = torch.empty(t, (h // 2) * (w // 2), 3, dtype=torch.float64)
            visual_grid[:, :, 0] = _video_t_grid(t, t_cursor)[:, None]
            visual_grid[:, :, 1:] = torch.stack([hh.flatten(), ww.flatten()], dim=-1)[None]
        if ref_at:
            rows = ref_at * audio_channel
            audio_grid = torch.zeros(rows, 3, dtype=torch.float64)
            audio_grid[:, 0] = (t_cursor + torch.arange(ref_at, dtype=torch.float64)).repeat(audio_channel)
            audio_grid[:, 2] = torch.cat(
                [
                    torch.full((ref_at,), float(w_grid[0]), dtype=torch.float64),
                    torch.full((rows - ref_at,), float(w_grid[-1]), dtype=torch.float64),
                ]
            )
            grids.append(audio_grid)
            audio_parts.append(torch.arange(cursor, cursor + rows))
            cursor += rows
        if kind != "audio":
            visual_grid = visual_grid.flatten(0, 1)
            grids.append(visual_grid)
            image_parts.append(torch.arange(cursor, cursor + len(visual_grid)))
            cursor += len(visual_grid)
        span = 0.0 if kind == "audio" else (1.0 if kind == "image" else _temporal_position_span(t))
        t_cursor += max(float(ref_at), span)

    ref_grid = torch.cat(grids)
    ref_rows = len(ref_grid)
    cond_rows = sum(len(p) for p in image_parts)
    audio_cond_rows = sum(len(p) for p in audio_parts)
    target_grid = pk["img_position_ids"][0, text_len:].clone()
    target_grid[:, 0] += t_cursor - text_len
    positions = torch.cat([pk["img_position_ids"][0, :text_len], ref_grid, target_grid]).unsqueeze(0)
    img_pos = torch.cat(image_parts + [pk["img_pos"] + ref_rows])
    audio_pos = torch.cat(audio_parts + [pk["audio_pos"] + ref_rows])
    seq_len = pk["seq_len"] + ref_rows
    tags = torch.full((seq_len,), -1, dtype=torch.long)
    tags[:text_len] = pk["token_tags"][:text_len]
    tags[img_pos], tags[audio_pos] = 0, 2
    pk.update(
        seq_len=seq_len,
        img_position_ids=positions,
        token_tags=tags,
        img_pos=img_pos,
        audio_pos=audio_pos,
        cond_rows=cond_rows,
        audio_cond_rows=audio_cond_rows,
        update_mask=torch.cat([torch.zeros(cond_rows, dtype=torch.bool), pk["update_mask"]]),
        cu_seqlens=torch.tensor([0, seq_len], dtype=torch.int32),
        task="ref2va",
    )
    return pk


def host_cu_seqlens(packed: dict) -> tuple[int, ...]:
    used = int(packed["text_pos"].numel() + packed["img_pos"].numel() + packed["audio_pos"].numel())
    seq_len = int(packed["seq_len"])
    return (0, seq_len) if used == seq_len else (0, used, seq_len)


def _packed_seq_params(pk: dict, device: torch.device) -> dict[str, Any]:
    cu_host = host_cu_seqlens(pk)
    text_len = int(pk["text_len"])
    return {
        "packed_seq_params": {
            "cu_seqlens_q": pk["cu_seqlens"].to(device),
            "cu_seqlens_host": cu_host,
            "max_seqlen_q": cu_host[1],
        },
        "refiner_packed_seq_params": {
            "cu_seqlens_q": torch.arange(2, dtype=torch.int32, device=device) * text_len,
            "cu_seqlens_host": (0, text_len),
            "max_seqlen_q": text_len,
        },
    }


def replace_text_layout(pk: dict, text_len: int, text_token_tags: torch.Tensor) -> dict:
    """Replace a compact Qwen prefix using the paired encoder's token tags."""
    old_len = pk["text_len"]
    delta = text_len - old_len
    result = dict(pk, text_len=text_len, seq_len=pk["seq_len"] + delta)
    device = pk["text_pos"].device
    result["text_pos"] = torch.arange(text_len, device=device)
    for key in ("img_pos", "audio_pos"):
        result[key] = pk[key] + delta
    grid = pk["img_position_ids"].new_zeros((1, result["seq_len"], 3))
    grid[0, :text_len, 0] = torch.arange(text_len, device=grid.device)
    grid[:, text_len:] = pk["img_position_ids"][:, old_len:]
    grid[:, text_len:, 0] += delta
    result["img_position_ids"] = grid
    tags = text_token_tags
    if tags.shape != (text_len,) or tags.dtype not in (torch.int32, torch.int64):
        raise ValueError("Negative text_token_tags must be integer [text_len].")
    result["token_tags"] = torch.cat((tags, pk["token_tags"][old_len:]))
    result["cu_seqlens"] = pk["cu_seqlens"].new_tensor([0, result["seq_len"]])
    result["update_mask"] = None
    return result


def validate_unconditional_metadata(
    positive_pk: dict, negative_pk: dict, prompt: torch.Tensor, positive_prompt: torch.Tensor
) -> None:
    """Check cache shapes and scalar geometry without reading tensor values."""
    for pk in (positive_pk, negative_pk):
        length, text_len, cond = pk["seq_len"], pk["text_len"], pk["cond_rows"]
        image_len, audio_len = pk["img_pos"].numel(), pk["audio_pos"].numel()
        audio_cond = pk.get("audio_cond_rows", 0)
        if audio_cond < 0 or audio_cond > audio_len:
            raise ValueError("CFG audio reference rows must fit the packed layout.")
        if text_len < 1 or cond < 0 or cond > image_len or length != text_len + image_len + audio_len:
            raise ValueError("CFG requires a compact packed layout with nonempty text.")
        if pk["text_pos"].shape != (text_len,) or pk["img_pos"].ndim != 1 or pk["audio_pos"].ndim != 1:
            raise ValueError("CFG packed index shapes must match their modality lengths.")
        if pk["img_position_ids"].shape != (1, length, 3) or pk["token_tags"].shape != (length,):
            raise ValueError("CFG packed coordinates and token tags must match seq_len.")
    geometry = ("latent_t", "latent_h_patched", "latent_w_patched", "audio_t", "audio_channel", "cond_rows")
    if (
        (positive_pk.get("audio_cond_rows", 0) != negative_pk.get("audio_cond_rows", 0))
        or any(positive_pk[key] != negative_pk[key] for key in geometry)
        or any(positive_pk[key].numel() != negative_pk[key].numel() for key in ("img_pos", "audio_pos"))
    ):
        raise ValueError("Conditional and unconditional target/reference geometry must match.")
    if (
        not isinstance(prompt, torch.Tensor)
        or not prompt.is_floating_point()
        or prompt.shape != (negative_pk["text_len"], positive_prompt.shape[-1])
    ):
        raise ValueError("unconditional embedding length/width does not match the packed layout/model.")


def prepare_unconditional(sample: dict, positive_pk: dict, negative_pk: dict, prompt: torch.Tensor) -> dict:
    """Remap paired cache inputs without value checks or a second unique operation."""
    device = sample["x"].device
    result = {
        key: sample[key]
        for key in ("video_latent_shape", "audio_latent_shape", "cond_rows", "skip_mask_out_condition")
    }
    result["audio_cond_rows"] = sample.get("audio_cond_rows", 0)
    result.update(use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False, update_mask=None)
    length = negative_pk["seq_len"]
    inverse = sample["inverse_indices"][0].expand(length).clone()
    for tensor_key, index_key in (("x", "img_pos"), ("audio_x", "audio_pos")):
        source, dest = positive_pk[index_key].to(device), negative_pk[index_key].to(device)
        value = sample[tensor_key].new_zeros((1, length, sample[tensor_key].shape[-1]))
        value[0, dest] = sample[tensor_key][0, source]
        result[tensor_key] = value
        inverse[dest] = sample["inverse_indices"][source]
    result["unique_timesteps"] = sample["unique_timesteps"]
    result["inverse_indices"] = inverse
    for key in ("img_position_ids", "token_tags"):
        result[key] = negative_pk[key].to(device)
    for name, key in (
        ("img_pos_info", "img_pos"),
        ("audio_pos_info", "audio_pos"),
        ("text_pos_info", "text_pos"),
        ("img_pos_for_infer_output_info", "img_pos"),
    ):
        result[name] = {"position_ids": negative_pk[key].to(device)}
    result["prompt_embeds"] = prompt.to(device=device, dtype=sample["prompt_embeds"].dtype)
    result.update(_packed_seq_params(negative_pk, device))
    return result


def pack_samples(samples: list[dict]) -> tuple[dict, list[tuple[int, int]]]:
    """Concatenate complete AV H3 samples while preserving local geometry and timesteps."""
    if not samples:
        raise ValueError("H3 requires a nonempty microbatch.")
    chunks: dict[str, list[torch.Tensor]] = {
        key: []
        for key in (
            "x",
            "audio_x",
            "img_position_ids",
            "token_tags",
            "prompt_embeds",
            "unique_timesteps",
            "inverse_indices",
        )
    }
    positions: dict[str, list[torch.Tensor]] = {
        key: [] for key in ("img_pos_info", "audio_pos_info", "text_pos_info", "img_pos_for_infer_output_info")
    }
    cu, refiner_cu, row_counts = [0], [0], []
    time_offset = 0
    for inp in samples:
        _validate_fp32_metadata(inp["unique_timesteps"], inp["img_position_ids"])
        if not inp["skip_mask_out_condition"]:
            raise ValueError("H3 packing requires explicit condition-row output cropping.")
        length = inp["x"].shape[1]
        text_len = inp["prompt_embeds"].shape[0]
        if length <= 0 or text_len <= 0 or int(inp["packed_seq_params"]["max_seqlen_q"]) != length:
            raise ValueError("H3 samples must contain one valid segment without tail padding; rebuild cached layouts.")
        if inp["text_pos_info"]["position_ids"].numel() != text_len:
            raise ValueError("H3 text rows must match the sample's text positions.")
        for key in chunks:
            chunks[key].append(inp[key] + time_offset if key == "inverse_indices" else inp[key])
        for key in positions:
            positions[key].append(inp[key]["position_ids"] + cu[-1])
        row_counts.append(
            (
                inp["img_pos_for_infer_output_info"]["position_ids"].numel(),
                inp["audio_pos_info"]["position_ids"].numel(),
            )
        )
        time_offset += inp["unique_timesteps"].numel()
        cu.append(cu[-1] + length)
        refiner_cu.append(refiner_cu[-1] + text_len)
    result: dict[str, Any] = {
        key: torch.cat(values, dim=1 if key in ("x", "audio_x", "img_position_ids") else 0)
        for key, values in chunks.items()
    }
    result.update({key: {"position_ids": torch.cat(values)} for key, values in positions.items()})
    device = result["x"].device
    result.update(
        update_mask=None,
        skip_mask_out_condition=True,
        packed_seq_params={
            "cu_seqlens_q": torch.tensor(cu, dtype=torch.int32, device=device),
            "cu_seqlens_host": tuple(cu),
            "max_seqlen_q": max(b - a for a, b in zip(cu, cu[1:])),
        },
        refiner_packed_seq_params={
            "cu_seqlens_q": torch.tensor(refiner_cu, dtype=torch.int32, device=device),
            "cu_seqlens_host": tuple(refiner_cu),
            "max_seqlen_q": max(b - a for a, b in zip(refiner_cu, refiner_cu[1:])),
        },
    )
    return result, row_counts


class FlowMatchScheduler:
    """MiniMax-H3 FlowMatch training and inference scheduler."""

    def __init__(self, shift: float = 12.0):
        self.num_train_timesteps = 1000
        self.shift = shift
        self.sigmas = None
        self.timesteps = None
        self.linear_timesteps_weights = None
        self.training = False

    @staticmethod
    def _set_timesteps_minimax_h3(num_inference_steps=50, denoising_strength=1.0, shift=12.0):
        num_train_timesteps = 1000
        base = torch.linspace(denoising_strength, 0.0, num_inference_steps + 1, dtype=torch.float32)[:-1]
        sigmas = shift * base / (1 + (shift - 1) * base)
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps

    def _set_training_weight(self):
        steps = 1000
        x = self.sigmas * self.num_train_timesteps
        y = torch.exp(-2 * ((x - steps / 2) / steps) ** 2)
        y_shifted = y - y.min()
        bsmntw_weighing = y_shifted * (steps / y_shifted.sum())
        if len(self.timesteps) != 1000:
            bsmntw_weighing = bsmntw_weighing * (len(self.timesteps) / steps)
            bsmntw_weighing = bsmntw_weighing + bsmntw_weighing[1]
        self.linear_timesteps_weights = bsmntw_weighing

    def set_timesteps(self, num_inference_steps=100, denoising_strength=1.0, training=False, **kwargs):
        del kwargs
        self.sigmas, self.timesteps = self._set_timesteps_minimax_h3(
            num_inference_steps=num_inference_steps,
            denoising_strength=denoising_strength,
            shift=self.shift,
        )
        if training:
            self._set_training_weight()
            self.training = True
        else:
            self.training = False

    def step(self, model_output, timestep, sample, to_final=False, **kwargs):
        del kwargs
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.cpu()
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        sigma_ = 0 if (to_final or timestep_id + 1 >= len(self.timesteps)) else self.sigmas[timestep_id + 1]
        return sample + model_output * (sigma_ - sigma)

    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.cpu()
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        return (1 - sigma) * original_samples + sigma * noise

    def training_target(self, sample: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        del timestep
        return noise - sample

    def training_weight(self, timestep: torch.Tensor) -> torch.Tensor:
        timestep_id = torch.argmin((self.timesteps - timestep.to(self.timesteps.device)).abs())
        return self.linear_timesteps_weights[timestep_id]


class MiniMaxH3ImageScheduler:
    """Fixed rectified-flow schedule used by the released PDD heads."""

    def __init__(self, sigmas=DEFAULT_SIGMAS):
        self.sigmas = torch.tensor(sigmas, dtype=torch.float32)
        self.timesteps = 1.0 - self.sigmas[:-1]

    def scale_noise(self, sample: torch.Tensor, timestep: float, noise: torch.Tensor) -> torch.Tensor:
        return timestep * sample + (1.0 - timestep) * noise

    def step(self, model_output: torch.Tensor, index: int, sample: torch.Tensor) -> torch.Tensor:
        sigma = self.sigmas[index].to(sample.device)
        sigma_next = self.sigmas[index + 1].to(sample.device)
        return (sample.to(torch.float32) + (sigma - sigma_next) * model_output.to(torch.float32)).to(sample.dtype)


def resolve_cfg_scales(scale: float, schedule: str, *, t_video: float, t_audio: float) -> tuple[float, float]:
    """Convert H3's t=1-sigma convention to separate video/audio guidance scales."""
    if schedule == "constant":
        return float(scale), float(scale)
    if schedule == "sigma":
        return tuple(1.0 + (scale - 1.0) * (1.0 - t) for t in (t_video, t_audio))
    raise ValueError(f"Unknown training CFG schedule: {schedule}")


def cfg_calibrated_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    unconditional: torch.Tensor | None = None,
    scale: float = 1.0,
    curvature_power: float = 2.0,
) -> torch.Tensor:
    """Calibrate CFG velocity to FM coordinates with configurable loss curvature."""
    if not math.isfinite(scale) or scale < 1:
        raise ValueError("CFG requires a finite scale >= 1.")
    if not math.isfinite(curvature_power) or not 0 <= curvature_power <= 2:
        raise ValueError("CFG curvature_power must be finite and in [0, 2].")
    if prediction.shape != target.shape:
        raise ValueError("Prediction and FM target shapes must match exactly.")
    pred, target_f = prediction.float(), target.float()
    if scale != 1:
        if unconditional is None or unconditional.shape != prediction.shape:
            raise ValueError("CFG requires an unconditional prediction with matching shape.")
        negative = unconditional.detach().float()
        pred = (pred + (scale - 1) * negative) / scale
    return F.mse_loss(pred, target_f) * scale ** (2 - curvature_power)


def _validate_patch_size(patch_size: tuple[int, int, int]) -> None:
    if tuple(patch_size) != (1, 2, 2):
        raise ValueError(f"MiniMax-H3 uses patch size (1, 2, 2), got {patch_size}.")


def patchify_image_latents(latents: torch.Tensor, patch_size: tuple[int, int, int]) -> torch.Tensor:
    _validate_patch_size(patch_size)
    if any(size % patch for size, patch in zip(latents.shape[-3:], patch_size)):
        raise ValueError(f"Latents of shape {tuple(latents.shape)} are not divisible by patch {patch_size}.")
    return patchify_video(latents)


def unpatchify_image_rows(
    rows: torch.Tensor,
    latent_height: int,
    latent_width: int,
    channels: int,
    patch_size: tuple[int, int, int],
) -> torch.Tensor:
    _validate_patch_size(patch_size)
    return unpatchify_video(rows, 1, latent_height, latent_width, channel=channels).squeeze(2)


def get_image_canvas_size(height: int, width: int, min_generation_area: int, multiple: int) -> tuple[int, int]:
    scale = max(1.0, math.sqrt(min_generation_area / (width * height)))
    return (
        max(multiple, round(height * scale / multiple) * multiple),
        max(multiple, round(width * scale / multiple) * multiple),
    )


def build_image_packed_sequence(
    text_token_tags: torch.Tensor,
    reference_grids: list[tuple[int, int]],
    latent_height: int,
    latent_width: int,
    patch_size: tuple[int, int, int],
    image_tag: int = MINIMAX_H3_IMAGE_TAG,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    _validate_patch_size(patch_size)
    num_text_tokens = text_token_tags.shape[0]
    geometry = dict(text_len=num_text_tokens, latent_t=1, latent_h=latent_height, latent_w=latent_width, audio_t=0)
    if reference_grids:
        ref_blocks = [
            {"kind": "image", "latent_t": 1, "latent_h": height, "latent_w": width}
            for height, width in reference_grids
        ]
        packed = build_packed_ref2va(**geometry, ref_blocks=ref_blocks)
    else:
        packed = build_packed_fl2va(**geometry, keyframe_indices=[])

    device = text_token_tags.device
    text_indices = packed["text_pos"].to(device, non_blocking=True)
    image_indices = packed["img_pos"].to(device, non_blocking=True)
    token_tags = packed["token_tags"].to(device, non_blocking=True)
    token_tags[:num_text_tokens] = text_token_tags
    if image_tag != MINIMAX_H3_IMAGE_TAG:
        token_tags[image_indices] = image_tag

    return packed["img_position_ids"].squeeze(0), token_tags, image_indices, text_indices, packed["cond_rows"]


def pack_image_samples(samples: list[dict]) -> tuple[dict, list[int]]:
    chunks: dict[str, list[torch.Tensor]] = {
        key: []
        for key in ("x", "prompt_embeds", "unique_timesteps", "inverse_indices", "token_tags", "img_position_ids")
    }
    placements: dict[str, list[torch.Tensor]] = {
        key: [] for key in ("img_pos_info", "text_pos_info", "img_pos_for_infer_output_info")
    }
    cu, refiner_cu, row_counts, heads = [0], [0], [], []
    time_offset = 0
    for sample in samples:
        _validate_fp32_metadata(sample["unique_timesteps"], sample["img_position_ids"])
        if sample.get("update_mask") is not None and not sample.get("skip_mask_out_condition", False):
            raise ValueError("H3-Image packing requires explicit condition-row output cropping.")
        length = sample["img_position_ids"].shape[1]
        for key in chunks:
            chunks[key].append(sample[key] + time_offset if key == "inverse_indices" else sample[key])
        for key in placements:
            placements[key].append(sample[key]["position_ids"] + cu[-1])
        cu.append(cu[-1] + length)
        refiner_cu.append(refiner_cu[-1] + sample["prompt_embeds"].shape[0])
        time_offset += sample["unique_timesteps"].numel()
        row_counts.append(sample["img_pos_for_infer_output_info"]["position_ids"].numel())
        heads.append((sample["pdd_step_index"], length))
    result: dict[str, Any] = {
        key: torch.cat(values, dim=1 if key == "img_position_ids" else 0) for key, values in chunks.items()
    }
    result.update({key: {"position_ids": torch.cat(values)} for key, values in placements.items()})
    device = result["x"].device
    for key, bounds in (("packed_seq_params", cu), ("refiner_packed_seq_params", refiner_cu)):
        result[key] = {
            "cu_seqlens_q": torch.tensor(bounds, dtype=torch.int32, device="cpu").to(device, non_blocking=True),
            "cu_seqlens_host": tuple(bounds),
            "max_seqlen_q": max(stop - start for start, stop in zip(bounds, bounds[1:])),
        }
    pdd_step_index = heads if any(h is not None for h, _ in heads) else None
    result.update(pdd_step_index=pdd_step_index, skip_mask_out_condition=True)
    return result, row_counts


SIGNAL_DENOISE_COMPLETE = "denoise_complete"
_IMAGE_PATCH_SIZE = (1, 2, 2)
_PACKED_FLASH_BACKENDS = (
    "veomni_flash_attention_2",
    "veomni_flash_attention_2_hub",
    "veomni_flash_attention_3",
    "veomni_flash_attention_3_hub",
    "flash_attention_2",
    "flash_attention_2_hub",
    "flash_attention_3",
    "flash_attention_3_hub",
)


def _veomni_attn_impl(attn_implementation: str | None) -> str | None:
    if attn_implementation in (None, "eager", "veomni_eager", "sdpa", "veomni_sdpa"):
        return None
    if attn_implementation.startswith("flash_attention_"):
        return f"veomni_{attn_implementation}"
    if attn_implementation.startswith("veomni_flash_attention_"):
        return attn_implementation
    return None


def _video_latent_frames(num_frames: int) -> int:
    return (num_frames - 5) // 17 * 5 + 2


def _make_silent_audio_latent(
    num_frames: int, dtype: torch.dtype, device: torch.device, fps: float = 24.0
) -> torch.Tensor:
    t_a = max(1, round(num_frames / fps * 40.0))
    return torch.zeros(2, 32, t_a, device=device, dtype=dtype)


def _scheduler_sigma_and_weight(
    scheduler: FlowMatchScheduler, timestep_id: int, model_dtype: torch.dtype
) -> tuple[float, float, float]:
    """Compute exact (t, sigma, weight) on CPU matching FlowMatchScheduler.add_noise / training_weight."""
    ts = scheduler.timesteps[timestep_id].to(dtype=model_dtype)
    t_val = 1.0 - float(ts.float().item()) / float(scheduler.num_train_timesteps)
    # Match FlowMatchScheduler argmin lookup in float/model_dtype on CPU (zero GPU sync).
    idx = int(torch.argmin((scheduler.timesteps - ts.to(scheduler.timesteps.dtype)).abs()).item())
    sigma = float(scheduler.sigmas[idx].item())
    weight = float(scheduler.linear_timesteps_weights[idx].item())
    return t_val, sigma, weight


@dataclass
class _AvDenoiseState:
    step: int
    num_steps: int
    video_latents: torch.Tensor
    audio_latents: torch.Tensor
    scheduler_video: FlowMatchScheduler
    scheduler_audio: FlowMatchScheduler
    prompt_embeds: torch.Tensor
    packed: dict[str, Any]
    neg_prompt_embeds: torch.Tensor | None
    neg_packed: dict[str, Any] | None
    cond_anchor: torch.Tensor | None
    audio_anchor: torch.Tensor | None
    cfg_scale: float
    fps: float


@dataclass
class _ImageDenoiseState:
    step: int
    num_steps: int
    target_rows: torch.Tensor
    condition_rows: torch.Tensor | None
    num_reference_rows: int
    scheduler: MiniMaxH3ImageScheduler
    prompt_embeds: torch.Tensor
    position_ids: torch.Tensor
    token_tags: torch.Tensor
    image_indices: torch.Tensor
    text_indices: torch.Tensor
    latent_height: int
    latent_width: int
    requested_size: tuple[int, int]


class TrainingMixin(TrainingModuleMixin):
    config: MiniMaxH3DiTConfig
    device: torch.device
    dtype: torch.dtype

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None

    @pre_forward("forward")
    def forward_pre(
        self, conversation_list: Optional[list[list[ConversationItem]]] = None, **kwargs: Any
    ) -> Dict[str, Any]:
        del kwargs
        self._conversation_carrier = conversation_list
        if not conversation_list:
            return {"samples": []}
        if self.config.audio_enabled:
            samples = [
                sample_dict
                for sample in conversation_list
                if (sample_dict := self._prepare_av_training_sample(sample)) is not None
            ]
        else:
            samples = [
                sample_dict
                for sample in conversation_list
                if (sample_dict := self._prepare_image_training_sample(sample)) is not None
            ]
        return {"samples": samples}

    @post_forward("forward")
    def forward_post(
        self,
        loss: dict[str, torch.Tensor] | None = None,
        loss_tokens: dict[str, torch.Tensor] | None = None,
        predictions: Any = None,
    ) -> Dict[str, Any]:
        del predictions
        conversation = self._conversation_carrier
        self._conversation_carrier = None
        out: Dict[str, Any] = {"conversation_list": conversation}
        if loss is not None:
            out["_loss"] = loss
        if loss_tokens is not None:
            out["_loss_tokens"] = loss_tokens
        return out


class MiniMaxH3DiTModule(TrainingMixin, BaseMixin, PretrainedOmniModule):
    """Unified SeedOmni DiT module for MiniMax-H3 AV and MiniMax-H3-Image.

    Owns the FlowMatch / PDD noise and timestep sampling stream via a per-DP-rank
    ``torch.Generator`` checkpointed through ``rng_state_dict`` / ``load_rng_state_dict``.
    """

    config_class = MiniMaxH3DiTConfig
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = True
    # Include MiniMaxH3DiT so FSDP2 scans root-level FP32 projections cleanly.
    _no_split_modules = ["MiniMaxH3DiTBlock", "MiniMaxH3DiT"]
    _activation_offload_target_classes = ["MiniMaxH3DiTBlock"]
    main_input_name = "samples"

    @property
    def dtype(self) -> torch.dtype:
        """Report backbone dtype independently of FP32 projections."""
        return next(self.dit.condition_proj.parameters()).dtype

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        return attn_implementation

    def get_ignore_modules_in_mixed_precision(self):
        """Shard official FP32 projections without FSDP mixed-precision casting."""
        from veomni.lora.layers import LoraLinear

        for module in self.dit.modules():
            if isinstance(module, LoraLinear) and isinstance(module.base_layer, MiniMaxH3FP32Linear):
                raise NotImplementedError("MiniMax-H3 does not support LoRA on its FP32 projections.")
        return (MiniMaxH3StandaloneFP32Linear, MiniMaxH3PDDHeads)

    def __init__(self, config: MiniMaxH3DiTConfig) -> None:
        super().__init__(config)
        self.gradient_checkpointing = False
        self.dit = MiniMaxH3DiT(
            num_layers=config.num_layers,
            token_refiner_num_layers=config.token_refiner_num_layers,
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            attention_head_dim=config.attention_head_dim,
            ffn_hidden_size=config.ffn_hidden_size,
            latents_dim=config.latents_dim,
            audio_latents_dim=config.audio_latents_dim,
            patch_size=tuple(config.patch_size),
            text_dim=config.text_dim,
            timestep_input_dim=config.timestep_input_dim,
            time_embed_hidden_size=config.time_embed_hidden_size,
            time_embed_dim=config.time_embed_dim,
            adaln_out_features=config.adaln_out_features,
            final_adaln_out_features=config.final_adaln_out_features,
            rope_inv_freq_len=config.rope_inv_freq_len,
            norm_eps=config.norm_eps,
            qk_norm_eps=config.qk_norm_eps,
            final_norm_eps=config.final_norm_eps,
            audio_enabled=config.audio_enabled,
            num_pdd_heads=config.num_pdd_heads,
            config=config,
        )

        # CPU schedulers (zero GPU allocations, deterministic across ranks).
        self._scheduler_video = FlowMatchScheduler(shift=config.sigma_shift_video)
        with torch.device("cpu"):
            self._scheduler_video.set_timesteps(config.num_train_timesteps, training=True)

        self._scheduler_audio = FlowMatchScheduler(shift=config.sigma_shift_audio)
        with torch.device("cpu"):
            self._scheduler_audio.set_timesteps(config.num_train_timesteps, training=True)

        self._scheduler_image = FlowMatchScheduler(shift=config.image_training_shift)
        with torch.device("cpu"):
            self._scheduler_image.set_timesteps(config.num_train_timesteps, training=True)
        self._image_training_model_times = 1.0 - self._scheduler_image.timesteps / float(config.num_train_timesteps)
        release_sigmas = torch.tensor(config.pdd_sigmas[:-1], device="cpu", dtype=torch.float32)
        self._image_training_pdd_indices = (
            ((1.0 - self._image_training_model_times[:, None]) - release_sigmas).abs().argmin(dim=1)
        )

        # Lazily seeded inside this module's ParallelState using `seed + dp_rank` so
        # SP ranks share identical noise/timestep draws and DCP resume reproduces them.
        self._generator: Optional[torch.Generator] = None
        self._packed_attn_implementation = config.ops_config.attn_implementation
        self._packed_attn_bound = False
        self._denoise_state: _AvDenoiseState | _ImageDenoiseState | None = None
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module: torch.nn.Module) -> None:
        if isinstance(module, torch.nn.Linear):
            module.reset_parameters()
        else:
            super()._init_weights(module)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, every_n_layers: int = 1) -> None:
        checkpoint_kwargs = dict(gradient_checkpointing_kwargs or {})
        if checkpoint_kwargs.get("use_reentrant"):
            raise ValueError(
                "MiniMax-H3 does not support reentrant gradient checkpointing. "
                "Set gradient_checkpointing.enable_reentrant=False."
            )
        checkpoint_kwargs["use_reentrant"] = False
        super().gradient_checkpointing_enable(checkpoint_kwargs, every_n_layers=every_n_layers)

    def freeze_model(self) -> None:
        if self.config.freeze:
            self.requires_grad_(False)
        elif not self.config.audio_enabled and self.config.freeze_image_output_heads:
            if self.dit.final_layer.pdd_out is not None:
                self.dit.final_layer.pdd_out.requires_grad_(False)
            self.dit.final_layer.video_out.requires_grad_(False)

    # ── Per-rank checkpointed RNG state ───────────────────────────────

    def _sampling_generator(self) -> torch.Generator:
        if self._generator is None:
            self._generator = torch.Generator(device="cpu")
            dp_rank = get_parallel_state().dp_rank if is_parallel_state_initialized() else 0
            self._generator.manual_seed(int(self.config.seed) + dp_rank)
        return self._generator

    def rng_state_dict(self) -> Dict[str, torch.Tensor]:
        """Per-rank FlowMatch/PDD sampling RNG state for DCP checkpoint resume."""
        return {"generator": self._sampling_generator().get_state()}

    def load_rng_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        self._sampling_generator().set_state(state["generator"].to(device="cpu", dtype=torch.uint8))

    def reset_global_inference_state(self) -> None:
        self._denoise_state = None

    # ── Packed FlashAttention lazy binding ────────────────────────────

    def _load_packed_attention_kernel(self) -> None:
        if self._packed_attn_bound:
            return
        implementation = self._packed_attn_implementation
        if implementation in (None, "eager", "veomni_eager", "sdpa", "veomni_sdpa"):
            self._packed_attn_bound = True
            return
        impl = _veomni_attn_impl(implementation)
        if impl is None or implementation not in _PACKED_FLASH_BACKENDS:
            raise ValueError(f"Unsupported MiniMax-H3 packing attention backend: {implementation}")
        for module in self.dit.modules():
            if isinstance(module, MiniMaxH3Attention):
                bind_minimax_attention(module, is_causal=False, impl=impl)
        self._packed_attn_bound = True

    # ── Token-mean multi-loss pre-count ───────────────────────────────

    def count_loss_tokens(
        self,
        *,
        method: str,
        micro_batches: Sequence[Mapping[str, Any]],
    ) -> dict[str, torch.Tensor] | None:
        if method != "forward":
            return None
        device = self.device
        if self.config.audio_enabled:
            video_valid = 0
            audio_valid = 0
            for mb in micro_batches:
                for sample in mb.get("conversation_list") or []:
                    if self._is_supervised_av_sample(sample):
                        video_valid += 1
                        if self._has_supervised_av_audio(sample):
                            audio_valid += 1
            return {
                "mse_video": torch.tensor(video_valid, dtype=torch.int64, device=device),
                "mse_audio": torch.tensor(audio_valid, dtype=torch.int64, device=device),
            }
        valid = 0
        for mb in micro_batches:
            for sample in mb.get("conversation_list") or []:
                if self._is_supervised_image_sample(sample):
                    valid += 1
        return {"mse_image": torch.tensor(valid, dtype=torch.int64, device=device)}

    @staticmethod
    def _is_supervised_av_sample(sample: list[ConversationItem]) -> bool:
        has_text = any(item.role == "user" and item.type == "text" and not item.is_dummy for item in sample)
        has_video = any(item.role == "assistant" and item.type == "video" and not item.is_dummy for item in sample)
        return has_text and has_video

    @staticmethod
    def _has_supervised_av_audio(sample: list[ConversationItem]) -> bool:
        return any(item.role == "assistant" and item.type == "audio" and not item.is_dummy for item in sample)

    @staticmethod
    def _is_supervised_image_sample(sample: list[ConversationItem]) -> bool:
        has_text = any(item.role == "user" and item.type == "text" and not item.is_dummy for item in sample)
        has_image = any(item.role == "assistant" and item.type == "image" and not item.is_dummy for item in sample)
        return has_text and has_image

    # ── Training sample preparation (zero GPU sync) ───────────────────

    @staticmethod
    def _extract_prompt_pair(text_item: ConversationItem) -> tuple[torch.Tensor, torch.Tensor | None]:
        val = text_item.value
        if isinstance(val, Mapping):
            return val["prompt_embeds"], val.get("unconditional_prompt_embeds")
        return val, None

    def _prepare_av_training_sample(self, sample: list[ConversationItem]) -> dict[str, Any] | None:
        text_item = next(
            (
                item
                for item in sample
                if item.role == "user"
                and item.type == "text"
                and not item.is_dummy
                and item.meta.get(TEXT_ENCODED_KEY)
            ),
            None,
        )
        video_item = next(
            (
                item
                for item in sample
                if item.role == "assistant"
                and item.type == "video"
                and not item.is_dummy
                and item.meta.get(VIDEO_LATENT_KEY)
            ),
            None,
        )
        if text_item is None or video_item is None:
            return None

        audio_item = next(
            (
                item
                for item in sample
                if item.role == "assistant"
                and item.type == "audio"
                and not item.is_dummy
                and item.meta.get(AUDIO_LATENT_KEY)
            ),
            None,
        )

        device = self.device
        dtype = self.dtype
        non_blocking = is_nvidia_cuda_device(device)
        gen = self._sampling_generator()

        raw_prompt, raw_neg_prompt = self._extract_prompt_pair(text_item)
        prompt = raw_prompt.to(device=device, dtype=dtype, non_blocking=non_blocking)
        if prompt.ndim == 3:
            prompt = prompt.squeeze(0)
        text_token_tags = text_item.meta.get(TEXT_TOKEN_TAGS_KEY)
        if text_token_tags is None:
            text_token_tags = torch.ones(prompt.shape[0], dtype=torch.long)

        clean_video = video_item.value.to(device=device, dtype=dtype, non_blocking=non_blocking)
        if clean_video.ndim == 4:
            clean_video = clean_video.unsqueeze(0)
        t_v, h_lat, w_lat = int(clean_video.shape[2]), int(clean_video.shape[3]), int(clean_video.shape[4])

        if audio_item is not None:
            clean_audio = audio_item.value.to(device=device, dtype=dtype, non_blocking=non_blocking)
            has_audio = bool(audio_item.meta.get(HAS_AUDIO_KEY, True))
        else:
            num_frames = int(video_item.meta.get(NUM_FRAMES_KEY, 22))
            clean_audio = _make_silent_audio_latent(num_frames, dtype=dtype, device=device, fps=self.config.fps)
            has_audio = False
        audio_ch, t_a = int(clean_audio.shape[0]), int(clean_audio.shape[2])

        # Collect visual keyframes or Ref2VA blocks from user items.
        keyframe_items = [
            item
            for item in sample
            if item.role == "user"
            and item.type == "image"
            and not item.is_dummy
            and item.meta.get(VIDEO_LATENT_KEY)
            and item.meta.get(COND_KIND_KEY, "keyframe") == "keyframe"
        ]
        ref_visual_items = [
            item
            for item in sample
            if item.role == "user"
            and item.type in ("image", "video")
            and not item.is_dummy
            and item.meta.get(VIDEO_LATENT_KEY)
            and item.meta.get(COND_KIND_KEY) in ("ref_image", "ref_video", "ref_video_audio")
        ]
        ref_audio_items = [
            item
            for item in sample
            if item.role == "user" and item.type == "audio" and not item.is_dummy and item.meta.get(AUDIO_LATENT_KEY)
        ]

        cond_anchor: torch.Tensor | None = None
        audio_anchor: torch.Tensor | None = None
        if ref_visual_items or ref_audio_items:
            ref_visual_items.sort(key=lambda it: int(it.meta.get(REF_INDEX_KEY, 0)))
            ref_audio_items.sort(key=lambda it: int(it.meta.get(REF_INDEX_KEY, 0)))
            ref_blocks: list[dict[str, Any]] = []
            visual_rows: list[torch.Tensor] = []
            audio_rows_ref: list[torch.Tensor] = []
            audio_by_idx = {int(it.meta.get(REF_INDEX_KEY, i)): it for i, it in enumerate(ref_audio_items)}
            used_audio: set[int] = set()
            for idx, v_it in enumerate(ref_visual_items):
                r_idx = int(v_it.meta.get(REF_INDEX_KEY, idx))
                lat = v_it.value.to(device=device, dtype=dtype, non_blocking=non_blocking)
                if lat.ndim == 4:
                    lat = lat.unsqueeze(0)
                rows = patchify_video(lat)
                if self.config.imgvid_cond_noise_aug < 1.0:
                    noise = torch.randn(lat.shape, generator=gen, device="cpu", dtype=dtype).to(
                        device=device, non_blocking=non_blocking
                    )
                    rows = self.config.imgvid_cond_noise_aug * rows + (
                        1.0 - self.config.imgvid_cond_noise_aug
                    ) * patchify_video(noise)
                visual_rows.append(rows)
                kind = "image" if v_it.meta.get(COND_KIND_KEY) == "ref_image" else "video"
                block: dict[str, Any] = {
                    "kind": kind,
                    "latent_t": int(lat.shape[2]),
                    "latent_h": int(lat.shape[3]),
                    "latent_w": int(lat.shape[4]),
                }
                if v_it.meta.get(COND_KIND_KEY) == "ref_video_audio" and r_idx in audio_by_idx:
                    a_it = audio_by_idx[r_idx]
                    used_audio.add(r_idx)
                    a_lat = a_it.value.to(device=device, dtype=dtype, non_blocking=non_blocking)
                    a_rows = pack_audio(a_lat)
                    if self.config.audio_cond_noise_aug < 1.0:
                        a_noise = torch.randn(a_lat.shape, generator=gen, device="cpu", dtype=dtype).to(
                            device=device, non_blocking=non_blocking
                        )
                        a_rows = self.config.audio_cond_noise_aug * a_rows + (
                            1.0 - self.config.audio_cond_noise_aug
                        ) * pack_audio(a_noise)
                    audio_rows_ref.append(a_rows)
                    block["kind"] = "video_audio"
                    block["ref_audio_t"] = int(a_lat.shape[2])
                ref_blocks.append(block)
            for idx, a_it in enumerate(ref_audio_items):
                r_idx = int(a_it.meta.get(REF_INDEX_KEY, idx))
                if r_idx in used_audio:
                    continue
                a_lat = a_it.value.to(device=device, dtype=dtype, non_blocking=non_blocking)
                a_rows = pack_audio(a_lat)
                if self.config.audio_cond_noise_aug < 1.0:
                    a_noise = torch.randn(a_lat.shape, generator=gen, device="cpu", dtype=dtype).to(
                        device=device, non_blocking=non_blocking
                    )
                    a_rows = self.config.audio_cond_noise_aug * a_rows + (
                        1.0 - self.config.audio_cond_noise_aug
                    ) * pack_audio(a_noise)
                audio_rows_ref.append(a_rows)
                ref_blocks.append({"kind": "audio", "ref_audio_t": int(a_lat.shape[2])})

            if visual_rows:
                cond_anchor = torch.cat(visual_rows, dim=0).contiguous()
            if audio_rows_ref:
                audio_anchor = torch.cat(audio_rows_ref, dim=0).contiguous()
            pk = build_packed_ref2va(
                text_len=int(prompt.shape[0]),
                latent_t=t_v,
                latent_h=h_lat,
                latent_w=w_lat,
                audio_t=t_a,
                ref_blocks=ref_blocks,
                audio_channel=audio_ch,
                text_token_tags=text_token_tags.cpu(),
            )
        else:
            kf_indices: list[int] = []
            if self.config.use_keyframe_condition and keyframe_items:
                keyframe_items.sort(key=lambda it: int(it.meta.get(REF_INDEX_KEY, 0)))
                kf_indices = [
                    int(it.meta.get(KEYFRAME_INDICES_KEY, self.config.keyframe_indices[i]))
                    for i, it in enumerate(keyframe_items)
                ]
                clean_rows = torch.cat(
                    [
                        patchify_video(
                            it.value.unsqueeze(0).to(device=device, dtype=dtype, non_blocking=non_blocking)
                            if it.value.ndim == 4
                            else it.value.to(device=device, dtype=dtype, non_blocking=non_blocking)
                        )
                        for it in keyframe_items
                    ],
                    dim=0,
                )
                if self.config.imgvid_cond_noise_aug == 1.0:
                    cond_anchor = clean_rows.contiguous()
                else:
                    # Match MiniMaxH3ConditionModel._encode_keyframe_cond: one shared noise frame across keyframes.
                    noise = torch.randn(
                        (1, clean_video.shape[1], t_v + len(keyframe_items), h_lat, w_lat),
                        generator=gen,
                        device="cpu",
                        dtype=dtype,
                    )[:, :, :1].to(device=device, non_blocking=non_blocking)
                    noise_rows = patchify_video(noise)
                    frame_rows = (h_lat // 2) * (w_lat // 2)
                    ts_aug = torch.tensor(self.config.imgvid_cond_noise_aug, dtype=dtype, device=device)
                    cond_anchor = torch.cat(
                        [
                            ts_aug * clean_rows[i * frame_rows : (i + 1) * frame_rows] + (1.0 - ts_aug) * noise_rows
                            for i in range(len(keyframe_items))
                        ],
                        dim=0,
                    ).contiguous()
            pk = build_packed_fl2va(
                text_len=int(prompt.shape[0]),
                latent_t=t_v,
                latent_h=h_lat,
                latent_w=w_lat,
                audio_t=t_a,
                keyframe_indices=kf_indices,
                audio_channel=audio_ch,
                text_token_tags=text_token_tags.cpu(),
            )

        # Sample shared timestep & noises on CPU from the checkpointed per-DP-rank generator (zero GPU sync).
        timestep_id = int(torch.randint(0, self.config.num_train_timesteps, (), generator=gen, device="cpu").item())
        t_video, sigma_v, weight_v = _scheduler_sigma_and_weight(self._scheduler_video, timestep_id, dtype)
        t_audio, sigma_a, weight_a = _scheduler_sigma_and_weight(self._scheduler_audio, timestep_id, dtype)

        video_noise = torch.randn(clean_video.shape, generator=gen, device="cpu", dtype=dtype).to(
            device=device, non_blocking=non_blocking
        )
        video_noised = clean_video * (1.0 - sigma_v) + video_noise * sigma_v
        training_target = video_noise - clean_video

        audio_noise = torch.randn(clean_audio.shape, generator=gen, device="cpu", dtype=dtype).to(
            device=device, non_blocking=non_blocking
        )
        audio_noised = clean_audio * (1.0 - sigma_a) + audio_noise * sigma_a
        training_target_audio = audio_noise - clean_audio

        video_rows = patchify_video(video_noised)
        audio_rows = pack_audio(audio_noised)

        seq_len = pk["seq_len"]
        cond_rows = pk["cond_rows"]
        audio_cond_rows = pk.get("audio_cond_rows", 0)
        img_pos_cpu = pk["img_pos"]
        audio_pos_cpu = pk["audio_pos"]
        img_pos = img_pos_cpu.to(device=device, non_blocking=non_blocking)
        audio_pos = audio_pos_cpu.to(device=device, non_blocking=non_blocking)

        x = torch.zeros(1, seq_len, video_rows.shape[-1], device=device, dtype=dtype)
        x[0, img_pos[cond_rows:]] = video_rows.to(dtype)
        if cond_anchor is not None:
            x[0, img_pos[:cond_rows]] = cond_anchor.to(dtype)

        audio_x = torch.zeros(1, seq_len, audio_rows.shape[-1], device=device, dtype=dtype)
        audio_x[0, audio_pos[audio_cond_rows:]] = audio_rows.to(dtype)
        if audio_anchor is not None:
            audio_x[0, audio_pos[:audio_cond_rows]] = audio_anchor.to(dtype)

        # Build unique_timesteps & inverse_indices on CPU (zero GPU sync!).
        timesteps_cpu = torch.full((seq_len,), t_video, dtype=torch.float32, device="cpu")
        timesteps_cpu[audio_pos_cpu] = t_audio
        if audio_cond_rows:
            timesteps_cpu[audio_pos_cpu[:audio_cond_rows]] = max(
                float(t_audio), float(self.config.audio_cond_noise_aug)
            )
        if cond_rows > 0:
            timesteps_cpu[img_pos_cpu[:cond_rows]] = max(float(t_video), float(self.config.imgvid_cond_noise_aug))
        unique_timesteps_cpu, inverse_indices_cpu = torch.unique(timesteps_cpu, sorted=True, return_inverse=True)

        prepared: dict[str, Any] = {
            "x": x,
            "audio_x": audio_x,
            "img_position_ids": pk["img_position_ids"].to(device=device, non_blocking=non_blocking),
            "unique_timesteps": unique_timesteps_cpu.to(device=device, non_blocking=non_blocking),
            "inverse_indices": inverse_indices_cpu.to(device=device, non_blocking=non_blocking),
            "update_mask": None,
            "token_tags": pk["token_tags"].to(device=device, non_blocking=non_blocking),
            "prompt_embeds": prompt,
            "img_pos_info": {"position_ids": img_pos},
            "audio_pos_info": {"position_ids": audio_pos},
            "text_pos_info": {"position_ids": pk["text_pos"].to(device=device, non_blocking=non_blocking)},
            "img_pos_for_infer_output_info": {"position_ids": img_pos},
            **_packed_seq_params(pk, device),
            "skip_mask_out_condition": True,
            "cond_rows": cond_rows,
            "audio_cond_rows": audio_cond_rows,
            "video_latent_shape": (t_v, pk["latent_h_patched"], pk["latent_w_patched"]),
            "audio_latent_shape": (audio_ch, t_a),
            "training_target": training_target,
            "training_target_audio": training_target_audio,
            "video_weight": weight_v,
            "audio_weight": weight_a,
            "has_audio": has_audio,
        }

        if self.config.training_cfg_scale > 1.0:
            neg_prompt = raw_neg_prompt
            neg_tags = text_item.meta.get(NEG_TEXT_TOKEN_TAGS_KEY)
            if neg_prompt is None or neg_tags is None:
                raise ValueError(
                    "training_cfg_scale > 1.0 requires paired negative prompt embeddings "
                    "(set minimax_h3_text_encoder.enable_unconditional=True)."
                )
            neg_prompt_dev = neg_prompt.to(device=device, dtype=dtype, non_blocking=non_blocking)
            if neg_prompt_dev.ndim == 3:
                neg_prompt_dev = neg_prompt_dev.squeeze(0)
            neg_pk = replace_text_layout(pk, int(neg_prompt_dev.shape[0]), neg_tags.cpu())
            validate_unconditional_metadata(pk, neg_pk, neg_prompt_dev, prompt)
            prepared["unconditional_inputs"] = prepare_unconditional(prepared, pk, neg_pk, neg_prompt_dev)
            prepared["training_cfg_scales"] = resolve_cfg_scales(
                self.config.training_cfg_scale,
                self.config.training_cfg_schedule,
                t_video=t_video,
                t_audio=t_audio,
            )
            prepared["training_cfg_curvature_power"] = self.config.training_cfg_curvature_power
        return prepared

    def _prepare_image_training_sample(self, sample: list[ConversationItem]) -> dict[str, Any] | None:
        text_item = next(
            (
                item
                for item in sample
                if item.role == "user"
                and item.type == "text"
                and not item.is_dummy
                and item.meta.get(TEXT_ENCODED_KEY)
            ),
            None,
        )
        image_item = next(
            (
                item
                for item in sample
                if item.role == "assistant"
                and item.type == "image"
                and not item.is_dummy
                and item.meta.get(IMAGE_LATENT_KEY)
            ),
            None,
        )
        if text_item is None or image_item is None:
            return None

        device = self.device
        dtype = self.dtype
        non_blocking = is_nvidia_cuda_device(device)
        gen = self._sampling_generator()

        raw_prompt, _ = self._extract_prompt_pair(text_item)
        prompt = raw_prompt.to(device=device, dtype=dtype, non_blocking=non_blocking)
        if prompt.ndim == 3:
            prompt = prompt.squeeze(0)
        text_token_tags = text_item.meta.get(TEXT_TOKEN_TAGS_KEY)
        if text_token_tags is None:
            text_token_tags = torch.ones(prompt.shape[0], dtype=torch.long)

        clean_latents = image_item.value.to(device=device, dtype=torch.float32, non_blocking=non_blocking)
        if clean_latents.ndim == 3:
            clean_latents = clean_latents.unsqueeze(0)
        latent_h, latent_w = int(clean_latents.shape[-2]), int(clean_latents.shape[-1])

        ref_items = [
            item
            for item in sample
            if item.role == "user" and item.type == "image" and not item.is_dummy and item.meta.get(IMAGE_LATENT_KEY)
        ]
        ref_latents = [
            (it.value.unsqueeze(0) if it.value.ndim == 3 else it.value).to(
                device=device, dtype=torch.float32, non_blocking=non_blocking
            )
            for it in ref_items
        ]
        ref_grids = [(int(lat.shape[-2]), int(lat.shape[-1])) for lat in ref_latents]

        position_ids, token_tags, image_indices_cpu, text_indices_cpu, cond_rows = build_image_packed_sequence(
            text_token_tags.cpu(),
            ref_grids,
            latent_h,
            latent_w,
            _IMAGE_PATCH_SIZE,
            image_tag=MINIMAX_H3_IMAGE_TAG,
        )
        image_indices = image_indices_cpu.to(device=device, non_blocking=non_blocking)
        text_indices = text_indices_cpu.to(device=device, non_blocking=non_blocking)

        step = int(torch.randint(0, self.config.num_train_timesteps, (), generator=gen, device="cpu").item())
        sigma = float(self._scheduler_image.sigmas[step].item())
        noise = torch.randn(clean_latents.shape, generator=gen, device="cpu", dtype=torch.float32).to(
            device=device, non_blocking=non_blocking
        )
        noised = (1.0 - sigma) * clean_latents + sigma * noise
        image_rows = patchify_image_latents(noised.unsqueeze(2), _IMAGE_PATCH_SIZE)

        unique_timesteps_cpu = self._image_training_model_times[step : step + 1]
        inverse_indices_cpu = torch.zeros(position_ids.shape[0], dtype=torch.long)
        if ref_latents:
            ref_rows = []
            ref_t = float(self.config.image_reference_noise_aug)
            for ref in ref_latents:
                ref_noise = torch.randn(ref.shape, generator=gen, device="cpu", dtype=torch.float32).to(
                    device=device, non_blocking=non_blocking
                )
                noised_ref = ref_t * ref + (1.0 - ref_t) * ref_noise
                ref_rows.append(patchify_image_latents(noised_ref.unsqueeze(2), _IMAGE_PATCH_SIZE))
            image_rows = torch.cat([*ref_rows, image_rows], dim=0)
            unique_timesteps_cpu = torch.cat([torch.tensor([ref_t], dtype=torch.float32), unique_timesteps_cpu])
            inverse_indices_cpu.fill_(1)
            inverse_indices_cpu.index_fill_(0, image_indices_cpu[:cond_rows], 0)

        return {
            "x": image_rows,
            "prompt_embeds": prompt,
            "unique_timesteps": unique_timesteps_cpu.to(device=device, non_blocking=non_blocking),
            "inverse_indices": inverse_indices_cpu.to(device=device, non_blocking=non_blocking),
            "token_tags": token_tags.to(device=device, non_blocking=non_blocking),
            "img_position_ids": position_ids.unsqueeze(0).float().to(device=device, non_blocking=non_blocking),
            "img_pos_info": {"position_ids": image_indices},
            "text_pos_info": {"position_ids": text_indices},
            "img_pos_for_infer_output_info": {"position_ids": image_indices},
            "pdd_step_index": int(self._image_training_pdd_indices[step].item())
            if self.config.num_pdd_heads > 0
            else None,
            "training_target": patchify_image_latents((noise - clean_latents).unsqueeze(2), _IMAGE_PATCH_SIZE),
            "image_loss_weight": float(self._scheduler_image.linear_timesteps_weights[step].item()),
            "cond_rows": cond_rows,
            "skip_mask_out_condition": True,
        }

    # ── Core compute forward (single entry point for train & infer) ───

    def _finish_av_sample(
        self,
        video_tokens: torch.Tensor,
        audio_tokens: torch.Tensor,
        sample: dict[str, Any],
        unconditional_predictions: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], dict[str, torch.Tensor] | None]:
        cond_rows = int(sample.get("cond_rows", 0))
        audio_cond_rows = int(sample.get("audio_cond_rows", 0))
        if cond_rows > 0:
            video_tokens = video_tokens[cond_rows:]
        if audio_cond_rows > 0:
            audio_tokens = audio_tokens[audio_cond_rows:]

        t_v, hp, wp = sample["video_latent_shape"]
        video_pred = -unpatchify_video(video_tokens, t_v, hp * 2, wp * 2)
        c_a, t_a = sample["audio_latent_shape"]
        audio_pred = -unpack_audio(audio_tokens, c_a, t_a)

        training_target = sample.get("training_target")
        training_target_audio = sample.get("training_target_audio")
        if training_target is None or training_target_audio is None:
            return (video_pred, audio_pred), None

        neg = unconditional_predictions if unconditional_predictions is not None else (None, None)
        cfg_scales = sample.get("training_cfg_scales", (1.0, 1.0))
        curvature_power = float(sample.get("training_cfg_curvature_power", 2.0))

        loss_video = cfg_calibrated_mse(
            video_pred,
            training_target,
            unconditional=neg[0],
            scale=cfg_scales[0],
            curvature_power=curvature_power,
        )
        loss_audio = cfg_calibrated_mse(
            audio_pred,
            training_target_audio,
            unconditional=neg[1],
            scale=cfg_scales[1],
            curvature_power=curvature_power,
        )

        video_w = float(sample.get("video_weight", 1.0)) * float(self.config.video_loss_weight)
        audio_w = (
            float(sample.get("audio_weight", 1.0)) * float(self.config.audio_loss_weight)
            if sample.get("has_audio", True)
            else 0.0
        )
        return (video_pred, audio_pred), {
            "mse_video": loss_video * video_w,
            "mse_audio": loss_audio * audio_w,
        }

    def _finish_image_sample(
        self,
        video_tokens: torch.Tensor,
        sample: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        cond_rows = int(sample.get("cond_rows", 0))
        if cond_rows > 0:
            video_tokens = video_tokens[cond_rows:]
        prediction = -video_tokens
        training_target = sample.get("training_target")
        if training_target is None:
            return prediction, None
        loss = cfg_calibrated_mse(prediction, training_target) * float(sample.get("image_loss_weight", 1.0))
        return prediction, {"mse_image": loss}

    def _run_av_samples(self, samples: list[dict[str, Any]]) -> Dict[str, Any]:
        self._load_packed_attention_kernel()
        negatives = [s.get("unconditional_inputs") for s in samples]
        negative_preds: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(samples)
        if any(n is not None for n in negatives):
            if any(n is None for n in negatives):
                raise ValueError("Packed MiniMax-H3 samples must consistently enable or disable CFG.")
            with torch.no_grad():
                neg_out = self._run_av_samples(negatives)
            negative_preds = list(neg_out["predictions"])

        if len(samples) == 1:
            s = samples[0]
            video_tokens, audio_tokens = self.dit(
                x=s["x"],
                audio_x=s["audio_x"],
                img_position_ids=s["img_position_ids"],
                unique_timesteps=s["unique_timesteps"],
                inverse_indices=s["inverse_indices"],
                update_mask=None if s.get("skip_mask_out_condition", True) else s.get("update_mask"),
                token_tags=s["token_tags"],
                prompt_embeds=s["prompt_embeds"],
                img_pos_info=s["img_pos_info"],
                audio_pos_info=s["audio_pos_info"],
                text_pos_info=s["text_pos_info"],
                img_pos_for_infer_output_info=s["img_pos_for_infer_output_info"],
                packed_seq_params=s.get("packed_seq_params"),
                refiner_packed_seq_params=s.get("refiner_packed_seq_params"),
                skip_mask_out_condition=s.get("skip_mask_out_condition", True),
            )
            pred, loss = self._finish_av_sample(video_tokens, audio_tokens, s, negative_preds[0])
            loss_tokens = None
            if loss is not None:
                loss_tokens = {
                    "mse_video": torch.tensor(1, dtype=torch.int64, device=video_tokens.device),
                    "mse_audio": torch.tensor(
                        1 if s.get("has_audio", True) else 0, dtype=torch.int64, device=video_tokens.device
                    ),
                }
            return {"predictions": [pred], "loss": loss, "loss_tokens": loss_tokens}

        packed_inputs, row_counts = pack_samples(samples)
        video_all, audio_all = self.dit(**packed_inputs, packed_batch=True)
        video_parts = video_all.split([v for v, _ in row_counts])
        audio_parts = audio_all.split([a for _, a in row_counts])
        preds = []
        sample_losses = []
        for s, v_part, a_part, neg in zip(samples, video_parts, audio_parts, negative_preds):
            pred, loss = self._finish_av_sample(v_part, a_part, s, neg)
            preds.append(pred)
            sample_losses.append(loss)

        losses = None
        loss_tokens = None
        if sample_losses[0] is not None:
            audio_count = sum(1 for s in samples if s.get("has_audio", True))
            mse_video = torch.stack([sl["mse_video"] for sl in sample_losses]).mean()
            audio_sum = torch.stack([sl["mse_audio"] for sl in sample_losses]).sum()
            mse_audio = audio_sum / audio_count if audio_count > 0 else audio_sum
            losses = {"mse_video": mse_video, "mse_audio": mse_audio}
            loss_tokens = {
                "mse_video": torch.tensor(len(samples), dtype=torch.int64, device=video_all.device),
                "mse_audio": torch.tensor(audio_count, dtype=torch.int64, device=video_all.device),
            }
        return {"predictions": preds, "loss": losses, "loss_tokens": loss_tokens}

    def _run_image_samples(self, samples: list[dict[str, Any]]) -> Dict[str, Any]:
        self._load_packed_attention_kernel()
        if len(samples) == 1:
            s = samples[0]
            video_tokens, _ = self.dit(
                x=s["x"],
                audio_x=None,
                img_position_ids=s["img_position_ids"],
                unique_timesteps=s["unique_timesteps"],
                inverse_indices=s["inverse_indices"],
                update_mask=None,
                token_tags=s["token_tags"],
                prompt_embeds=s["prompt_embeds"],
                img_pos_info=s["img_pos_info"],
                audio_pos_info=None,
                text_pos_info=s["text_pos_info"],
                img_pos_for_infer_output_info=s["img_pos_for_infer_output_info"],
                packed_seq_params=s.get("packed_seq_params"),
                refiner_packed_seq_params=s.get("refiner_packed_seq_params"),
                skip_mask_out_condition=True,
                pdd_step_index=s.get("pdd_step_index"),
            )
            pred, loss = self._finish_image_sample(video_tokens, s)
            loss_tokens = (
                {"mse_image": torch.tensor(1, dtype=torch.int64, device=video_tokens.device)}
                if loss is not None
                else None
            )
            return {"predictions": [pred], "loss": loss, "loss_tokens": loss_tokens}

        packed_inputs, row_counts = pack_image_samples(samples)
        video_all, _ = self.dit(**packed_inputs, packed_batch=True)
        preds = []
        sample_losses = []
        for s, v_part in zip(samples, video_all.split(row_counts)):
            pred, loss = self._finish_image_sample(v_part, s)
            preds.append(pred)
            sample_losses.append(loss)

        losses = None
        loss_tokens = None
        if sample_losses[0] is not None:
            losses = {"mse_image": torch.stack([sl["mse_image"] for sl in sample_losses]).mean()}
            loss_tokens = {"mse_image": torch.tensor(len(samples), dtype=torch.int64, device=video_all.device)}
        return {"predictions": preds, "loss": losses, "loss_tokens": loss_tokens}

    def _zero_supervision_output(self) -> Dict[str, Any]:
        trainable = next((p for p in self.dit.parameters() if p.requires_grad), None)
        if trainable is not None:
            zero = (trainable.sum() * 0.0).to(torch.float32)
        else:
            zero = torch.zeros((), device=self.device, dtype=torch.float32)
        zero_tok = torch.tensor(0, dtype=torch.int64, device=zero.device)
        if self.config.audio_enabled:
            return {
                "predictions": [],
                "loss": {"mse_video": zero, "mse_audio": zero.clone()},
                "loss_tokens": {"mse_video": zero_tok, "mse_audio": zero_tok.clone()},
            }
        return {
            "predictions": [],
            "loss": {"mse_image": zero},
            "loss_tokens": {"mse_image": zero_tok},
        }

    def forward(
        self,
        samples: list[dict[str, Any]] | None = None,
        infer_sample: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Single compute entry point shared by training and generation."""
        del kwargs
        if infer_sample is not None:
            if self.config.audio_enabled:
                return self._run_av_samples([infer_sample])
            self._load_packed_attention_kernel()
            video_tokens, _ = self.dit(
                x=infer_sample["x"],
                audio_x=None,
                img_position_ids=infer_sample["img_position_ids"],
                unique_timesteps=infer_sample["unique_timesteps"],
                inverse_indices=infer_sample["inverse_indices"],
                update_mask=None,
                token_tags=infer_sample["token_tags"],
                prompt_embeds=infer_sample["prompt_embeds"],
                img_pos_info=infer_sample["img_pos_info"],
                audio_pos_info=None,
                text_pos_info=infer_sample["text_pos_info"],
                img_pos_for_infer_output_info=infer_sample["img_pos_for_infer_output_info"],
                skip_mask_out_condition=True,
                pdd_step_index=infer_sample.get("pdd_step_index"),
            )
            return {"raw_video_tokens": video_tokens}

        if not samples:
            return self._zero_supervision_output()
        if self.config.audio_enabled:
            return self._run_av_samples(samples)
        return self._run_image_samples(samples)

    # ── Inference FSM: denoise_step (delegates to self.forward) ───────

    def _init_av_denoise_state(
        self,
        *,
        prompt_embeds: torch.Tensor,
        text_token_tags: torch.Tensor,
        negative_prompt_embeds: torch.Tensor | None,
        negative_text_token_tags: torch.Tensor | None,
        keyframe_latents: list[torch.Tensor] | None,
        ref_visual_entries: list[dict[str, Any]] | None,
        ref_audio_entries: list[dict[str, Any]] | None,
        gen_kwargs: dict[str, Any],
    ) -> _AvDenoiseState:
        device = self.device
        dtype = self.dtype
        non_blocking = is_nvidia_cuda_device(device)

        num_steps = int(gen_kwargs.get("num_inference_steps", 20))
        height = int(gen_kwargs.get("height", 192))
        width = int(gen_kwargs.get("width", 320))
        num_frames = int(gen_kwargs.get("num_frames", 22))
        fps = float(gen_kwargs.get("fps", self.config.fps))
        seed = int(gen_kwargs.get("seed", self.config.seed))
        cfg_scale = float(gen_kwargs.get("cfg_scale", 1.0))

        t_v = _video_latent_frames(num_frames)
        h_lat = height // self.config.vae_spatial_compression_ratio
        w_lat = width // self.config.vae_spatial_compression_ratio
        audio_ch = 2
        t_a = max(1, round(num_frames / fps * 40.0))

        gen = torch.Generator(device="cpu").manual_seed(seed)
        video_latents = torch.randn((1, self.config.latents_dim, t_v, h_lat, w_lat), generator=gen, dtype=dtype).to(
            device=device, non_blocking=non_blocking
        )
        audio_latents = torch.randn((audio_ch, self.config.audio_latents_dim, t_a), generator=gen, dtype=dtype).to(
            device=device, non_blocking=non_blocking
        )

        prompt = prompt_embeds.to(device=device, dtype=dtype, non_blocking=non_blocking)
        if prompt.ndim == 3:
            prompt = prompt.squeeze(0)

        cond_anchor: torch.Tensor | None = None
        audio_anchor: torch.Tensor | None = None
        if ref_visual_entries or ref_audio_entries:
            ref_visual = sorted(ref_visual_entries or [], key=lambda e: int(e["ref_index"]))
            ref_audio = sorted(ref_audio_entries or [], key=lambda e: int(e["ref_index"]))
            audio_by_idx = {int(e["ref_index"]): e for e in ref_audio}
            used_audio: set[int] = set()
            ref_blocks = []
            v_rows = []
            a_rows = []
            for entry in ref_visual:
                lat = entry["latent"].to(device=device, dtype=dtype, non_blocking=non_blocking)
                if lat.ndim == 4:
                    lat = lat.unsqueeze(0)
                rows = patchify_video(lat)
                if self.config.imgvid_cond_noise_aug < 1.0:
                    noise = torch.randn(lat.shape, generator=gen, dtype=dtype).to(
                        device=device, non_blocking=non_blocking
                    )
                    rows = self.config.imgvid_cond_noise_aug * rows + (
                        1.0 - self.config.imgvid_cond_noise_aug
                    ) * patchify_video(noise)
                v_rows.append(rows)
                block = {
                    "kind": entry["kind"],
                    "latent_t": int(lat.shape[2]),
                    "latent_h": int(lat.shape[3]),
                    "latent_w": int(lat.shape[4]),
                }
                r_idx = int(entry["ref_index"])
                if entry["kind"] == "video_audio" and r_idx in audio_by_idx:
                    used_audio.add(r_idx)
                    a_lat = audio_by_idx[r_idx]["latent"].to(device=device, dtype=dtype, non_blocking=non_blocking)
                    a_rows.append(pack_audio(a_lat))
                    block["ref_audio_t"] = int(a_lat.shape[2])
                ref_blocks.append(block)
            for entry in ref_audio:
                r_idx = int(entry["ref_index"])
                if r_idx in used_audio:
                    continue
                a_lat = entry["latent"].to(device=device, dtype=dtype, non_blocking=non_blocking)
                a_rows.append(pack_audio(a_lat))
                ref_blocks.append({"kind": "audio", "ref_audio_t": int(a_lat.shape[2])})
            if v_rows:
                cond_anchor = torch.cat(v_rows, dim=0).contiguous()
            if a_rows:
                audio_anchor = torch.cat(a_rows, dim=0).contiguous()
            pk = build_packed_ref2va(
                text_len=int(prompt.shape[0]),
                latent_t=t_v,
                latent_h=h_lat,
                latent_w=w_lat,
                audio_t=t_a,
                ref_blocks=ref_blocks,
                audio_channel=audio_ch,
                text_token_tags=text_token_tags.cpu(),
            )
        else:
            kf_indices: list[int] = []
            if keyframe_latents:
                kf_indices = list(
                    gen_kwargs.get("keyframe_indices", self.config.keyframe_indices[: len(keyframe_latents)])
                )
                clean_rows = torch.cat(
                    [
                        patchify_video(
                            lat.unsqueeze(0).to(device=device, dtype=dtype, non_blocking=non_blocking)
                            if lat.ndim == 4
                            else lat.to(device=device, dtype=dtype, non_blocking=non_blocking)
                        )
                        for lat in keyframe_latents
                    ],
                    dim=0,
                )
                if self.config.imgvid_cond_noise_aug == 1.0:
                    cond_anchor = clean_rows.contiguous()
                else:
                    noise = torch.randn(
                        (1, self.config.latents_dim, t_v + len(keyframe_latents), h_lat, w_lat),
                        generator=gen,
                        dtype=dtype,
                    )[:, :, :1].to(device=device, non_blocking=non_blocking)
                    noise_rows = patchify_video(noise)
                    frame_rows = (h_lat // 2) * (w_lat // 2)
                    ts_aug = torch.tensor(self.config.imgvid_cond_noise_aug, dtype=dtype, device=device)
                    cond_anchor = torch.cat(
                        [
                            ts_aug * clean_rows[i * frame_rows : (i + 1) * frame_rows] + (1.0 - ts_aug) * noise_rows
                            for i in range(len(keyframe_latents))
                        ],
                        dim=0,
                    ).contiguous()
            pk = build_packed_fl2va(
                text_len=int(prompt.shape[0]),
                latent_t=t_v,
                latent_h=h_lat,
                latent_w=w_lat,
                audio_t=t_a,
                keyframe_indices=kf_indices,
                audio_channel=audio_ch,
                text_token_tags=text_token_tags.cpu(),
            )

        neg_prompt: torch.Tensor | None = None
        neg_pk: dict[str, Any] | None = None
        if cfg_scale > 1.0 and negative_prompt_embeds is not None and negative_text_token_tags is not None:
            neg_prompt = negative_prompt_embeds.to(device=device, dtype=dtype, non_blocking=non_blocking)
            if neg_prompt.ndim == 3:
                neg_prompt = neg_prompt.squeeze(0)
            neg_pk = replace_text_layout(pk, int(neg_prompt.shape[0]), negative_text_token_tags.cpu())

        sched_v = FlowMatchScheduler(shift=self.config.sigma_shift_video)
        sched_a = FlowMatchScheduler(shift=self.config.sigma_shift_audio)
        with torch.device("cpu"):
            sched_v.set_timesteps(num_steps)
            sched_a.set_timesteps(num_steps)

        return _AvDenoiseState(
            step=0,
            num_steps=num_steps,
            video_latents=video_latents,
            audio_latents=audio_latents,
            scheduler_video=sched_v,
            scheduler_audio=sched_a,
            prompt_embeds=prompt,
            packed=pk,
            neg_prompt_embeds=neg_prompt,
            neg_packed=neg_pk,
            cond_anchor=cond_anchor,
            audio_anchor=audio_anchor,
            cfg_scale=cfg_scale,
            fps=fps,
        )

    def _build_av_infer_sample(
        self,
        state: _AvDenoiseState,
        prompt: torch.Tensor,
        pk: dict[str, Any],
        t_video: float,
        t_audio: float,
    ) -> dict[str, Any]:
        device = self.device
        dtype = self.dtype
        non_blocking = is_nvidia_cuda_device(device)

        video_rows = patchify_video(state.video_latents)
        audio_rows = pack_audio(state.audio_latents)
        seq_len = pk["seq_len"]
        cond_rows = pk["cond_rows"]
        audio_cond_rows = pk.get("audio_cond_rows", 0)
        img_pos_cpu = pk["img_pos"]
        audio_pos_cpu = pk["audio_pos"]
        img_pos = img_pos_cpu.to(device=device, non_blocking=non_blocking)
        audio_pos = audio_pos_cpu.to(device=device, non_blocking=non_blocking)

        x = torch.zeros(1, seq_len, video_rows.shape[-1], device=device, dtype=dtype)
        x[0, img_pos[cond_rows:]] = video_rows.to(dtype)
        if state.cond_anchor is not None:
            x[0, img_pos[:cond_rows]] = state.cond_anchor.to(dtype)

        audio_x = torch.zeros(1, seq_len, audio_rows.shape[-1], device=device, dtype=dtype)
        audio_x[0, audio_pos[audio_cond_rows:]] = audio_rows.to(dtype)
        if state.audio_anchor is not None:
            audio_x[0, audio_pos[:audio_cond_rows]] = state.audio_anchor.to(dtype)

        timesteps_cpu = torch.full((seq_len,), t_video, dtype=torch.float32, device="cpu")
        timesteps_cpu[audio_pos_cpu] = t_audio
        if audio_cond_rows:
            timesteps_cpu[audio_pos_cpu[:audio_cond_rows]] = max(
                float(t_audio), float(self.config.audio_cond_noise_aug)
            )
        if cond_rows > 0:
            timesteps_cpu[img_pos_cpu[:cond_rows]] = max(float(t_video), float(self.config.imgvid_cond_noise_aug))
        unique_t, inv_idx = torch.unique(timesteps_cpu, sorted=True, return_inverse=True)

        return {
            "x": x,
            "audio_x": audio_x,
            "img_position_ids": pk["img_position_ids"].to(device=device, non_blocking=non_blocking),
            "unique_timesteps": unique_t.to(device=device, non_blocking=non_blocking),
            "inverse_indices": inv_idx.to(device=device, non_blocking=non_blocking),
            "update_mask": None,
            "token_tags": pk["token_tags"].to(device=device, non_blocking=non_blocking),
            "prompt_embeds": prompt,
            "img_pos_info": {"position_ids": img_pos},
            "audio_pos_info": {"position_ids": audio_pos},
            "text_pos_info": {"position_ids": pk["text_pos"].to(device=device, non_blocking=non_blocking)},
            "img_pos_for_infer_output_info": {"position_ids": img_pos},
            **_packed_seq_params(pk, device),
            "skip_mask_out_condition": True,
            "cond_rows": cond_rows,
            "audio_cond_rows": audio_cond_rows,
            "video_latent_shape": (pk["latent_t"], pk["latent_h_patched"], pk["latent_w_patched"]),
            "audio_latent_shape": (pk["audio_channel"], pk["audio_t"]),
        }

    def _init_image_denoise_state(
        self,
        *,
        prompt_embeds: torch.Tensor,
        text_token_tags: torch.Tensor,
        reference_latents: list[torch.Tensor] | None,
        image_generator: torch.Generator | None,
        gen_kwargs: dict[str, Any],
    ) -> _ImageDenoiseState:
        device = self.device
        dtype = self.dtype
        non_blocking = is_nvidia_cuda_device(device)

        height = int(gen_kwargs.get("height", 1024))
        width = int(gen_kwargs.get("width", 1024))
        min_area = int(gen_kwargs.get("min_generation_area", self.config.min_generation_area))
        canvas_h, canvas_w = get_image_canvas_size(height, width, min_area, 32)
        latent_h = canvas_h // self.config.vae_spatial_compression_ratio
        latent_w = canvas_w // self.config.vae_spatial_compression_ratio

        gen = image_generator
        if gen is None:
            gen = torch.Generator(device="cpu").manual_seed(int(gen_kwargs.get("seed", self.config.seed)))

        scheduler = MiniMaxH3ImageScheduler(self.config.pdd_sigmas)
        ref_lats = reference_latents or []
        ref_grids = [(int(lat.shape[-2]), int(lat.shape[-1])) for lat in ref_lats]
        position_ids, token_tags, image_indices, text_indices, num_ref_rows = build_image_packed_sequence(
            text_token_tags.cpu(),
            ref_grids,
            latent_h,
            latent_w,
            _IMAGE_PATCH_SIZE,
            image_tag=MINIMAX_H3_IMAGE_TAG,
        )

        target_latents = torch.randn(
            (1, self.config.latents_dim, 1, latent_h, latent_w), generator=gen, dtype=torch.float32
        ).to(device=device, non_blocking=non_blocking)
        target_rows = patchify_image_latents(target_latents, _IMAGE_PATCH_SIZE)

        condition_rows: torch.Tensor | None = None
        if ref_lats:
            cond_parts = []
            for lat in ref_lats:
                lat_dev = lat.to(device=device, dtype=torch.float32, non_blocking=non_blocking)
                if lat_dev.ndim == 3:
                    lat_dev = lat_dev.unsqueeze(0)
                noise = torch.randn(lat_dev.shape, generator=gen, dtype=torch.float32).to(
                    device=device, non_blocking=non_blocking
                )
                noised = scheduler.scale_noise(lat_dev, self.config.image_reference_noise_aug, noise)
                cond_parts.append(patchify_image_latents(noised[:, :, None], _IMAGE_PATCH_SIZE))
            condition_rows = torch.cat(cond_parts, dim=0)

        prompt = prompt_embeds.to(device=device, dtype=dtype, non_blocking=non_blocking)
        if prompt.ndim == 3:
            prompt = prompt.squeeze(0)

        return _ImageDenoiseState(
            step=0,
            num_steps=len(scheduler.sigmas) - 1,
            target_rows=target_rows,
            condition_rows=condition_rows,
            num_reference_rows=num_ref_rows,
            scheduler=scheduler,
            prompt_embeds=prompt,
            position_ids=position_ids.to(device=device, dtype=torch.float32, non_blocking=non_blocking),
            token_tags=token_tags.to(device=device, non_blocking=non_blocking),
            image_indices=image_indices.to(device=device, non_blocking=non_blocking),
            text_indices=text_indices.to(device=device, non_blocking=non_blocking),
            latent_height=latent_h,
            latent_width=latent_w,
            requested_size=(height, width),
        )

    @torch.no_grad()
    def denoise_step(
        self,
        prompt_embeds: torch.Tensor | None = None,
        text_token_tags: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        negative_text_token_tags: torch.Tensor | None = None,
        keyframe_latents: list[torch.Tensor] | None = None,
        ref_visual_entries: list[dict[str, Any]] | None = None,
        ref_audio_entries: list[dict[str, Any]] | None = None,
        reference_latents: list[torch.Tensor] | None = None,
        image_generator: torch.Generator | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """FSM endpoint: execute one denoising step via ``self.forward(...)``."""
        del kwargs
        gen_kwargs = generation_kwargs or {}

        if self.config.audio_enabled:
            if self._denoise_state is None:
                if prompt_embeds is None or text_token_tags is None:
                    raise ValueError("minimax_h3_dit.denoise_step requires prompt_embeds and text_token_tags in ctx.")
                self._denoise_state = self._init_av_denoise_state(
                    prompt_embeds=prompt_embeds,
                    text_token_tags=text_token_tags,
                    negative_prompt_embeds=negative_prompt_embeds,
                    negative_text_token_tags=negative_text_token_tags,
                    keyframe_latents=keyframe_latents,
                    ref_visual_entries=ref_visual_entries,
                    ref_audio_entries=ref_audio_entries,
                    gen_kwargs=gen_kwargs,
                )
            state = self._denoise_state
            assert isinstance(state, _AvDenoiseState)
            idx = state.step
            ts_v = state.scheduler_video.timesteps[idx]
            ts_a = state.scheduler_audio.timesteps[idx]
            t_video = 1.0 - float(ts_v.float().item()) / float(state.scheduler_video.num_train_timesteps)
            t_audio = 1.0 - float(ts_a.float().item()) / float(state.scheduler_audio.num_train_timesteps)

            pos_sample = self._build_av_infer_sample(state, state.prompt_embeds, state.packed, t_video, t_audio)
            pred_v, pred_a = self.forward(infer_sample=pos_sample)["predictions"][0]

            if state.cfg_scale > 1.0 and state.neg_prompt_embeds is not None and state.neg_packed is not None:
                neg_sample = self._build_av_infer_sample(
                    state, state.neg_prompt_embeds, state.neg_packed, t_video, t_audio
                )
                neg_v, neg_a = self.forward(infer_sample=neg_sample)["predictions"][0]
                pred_v = neg_v + state.cfg_scale * (pred_v - neg_v)
                pred_a = neg_a + state.cfg_scale * (pred_a - neg_a)

            state.video_latents = state.scheduler_video.step(pred_v, ts_v, state.video_latents)
            state.audio_latents = state.scheduler_audio.step(pred_a, ts_a, state.audio_latents)
            state.step += 1

            if state.step < state.num_steps:
                return {}
            out = {
                "generated_video_latent": state.video_latents,
                "generated_audio_latent": state.audio_latents,
                "video_fps": state.fps,
                FSM_SIGNAL_KEY: SIGNAL_DENOISE_COMPLETE,
            }
            self._denoise_state = None
            return out

        # Image mode (6-step PDD)
        if self._denoise_state is None:
            if prompt_embeds is None or text_token_tags is None:
                raise ValueError("minimax_h3_dit.denoise_step requires prompt_embeds and text_token_tags in ctx.")
            self._denoise_state = self._init_image_denoise_state(
                prompt_embeds=prompt_embeds,
                text_token_tags=text_token_tags,
                reference_latents=reference_latents,
                image_generator=image_generator,
                gen_kwargs=gen_kwargs,
            )
        state = self._denoise_state
        assert isinstance(state, _ImageDenoiseState)
        step = state.step
        device = self.device
        timestep = float(1.0 - state.scheduler.sigmas[step].item())
        seq_len = int(state.position_ids.shape[0])
        if state.condition_rows is not None:
            rows = torch.cat([state.condition_rows, state.target_rows], dim=0)
            unique_t = torch.tensor(
                [self.config.image_reference_noise_aug, timestep], dtype=torch.float32, device=device
            )
            inv_idx = torch.ones(seq_len, dtype=torch.long, device=device)
            inv_idx[state.image_indices[: state.num_reference_rows]] = 0
        else:
            rows = state.target_rows
            unique_t = torch.tensor([timestep], dtype=torch.float32, device=device)
            inv_idx = torch.zeros(seq_len, dtype=torch.long, device=device)

        raw_tokens = self.forward(
            infer_sample={
                "x": rows,
                "prompt_embeds": state.prompt_embeds,
                "unique_timesteps": unique_t,
                "inverse_indices": inv_idx,
                "token_tags": state.token_tags,
                "img_position_ids": state.position_ids.unsqueeze(0),
                "img_pos_info": {"position_ids": state.image_indices},
                "text_pos_info": {"position_ids": state.text_indices},
                "img_pos_for_infer_output_info": {"position_ids": state.image_indices},
                "pdd_step_index": step if self.config.num_pdd_heads > 0 else None,
            }
        )["raw_video_tokens"]
        state.target_rows = state.scheduler.step(raw_tokens[state.num_reference_rows :], step, state.target_rows)
        state.step += 1

        if state.step < state.num_steps:
            return {}
        image_latent = unpatchify_image_rows(
            state.target_rows,
            state.latent_height,
            state.latent_width,
            self.config.latents_dim,
            _IMAGE_PATCH_SIZE,
        )
        out = {
            "generated_image_latent": image_latent,
            "requested_size": state.requested_size,
            FSM_SIGNAL_KEY: SIGNAL_DENOISE_COMPLETE,
        }
        self._denoise_state = None
        return out
