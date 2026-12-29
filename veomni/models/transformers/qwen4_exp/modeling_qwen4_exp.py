# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Upstream-Module: transformers.models.qwen4_exp.modeling_qwen4_exp
# Base-Transformers-Version: 5.27.0

import itertools
import math
from collections.abc import Callable
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from transformers import initialization as init
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.configuration_utils import PreTrainedConfig
from transformers.generation import GenerationMixin
from transformers.integrations import (
    use_kernel_forward_from_hub,
    use_kernel_func_from_hub_with_fallback,
    use_kernelized_func,
)
from transformers.integrations.accelerate import force_accelerate_hooks
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    CausalLMOutputWithPast,
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.models.glm5_next.modeling_glm5_next import prepare_compression_groups
from transformers.models.qwen4_exp.configuration_qwen4_exp import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
)
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, auto_docstring, can_return_tuple, torch_compilable_check
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import (
    accepts_precomputed_kwargs,
    is_flash_attention_requested,
    maybe_autocast,
    merge_with_config_defaults,
)
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from veomni.distributed.context_parallel.dsa_cp import all_gather_compressed_rows, all_gather_kv
from veomni.distributed.moe.comm import all_to_all
from veomni.distributed.parallel_state import _init_parallel_state, get_parallel_state, use_parallel_state
from veomni.distributed.sequence_parallel import gather_outputs, slice_input_tensor, sp_pad_and_slice
from veomni.distributed.sequence_parallel.gdn_exchange import coalesced_gather_aligned
from veomni.distributed.sequence_parallel.ulysses import gather_heads_scatter_seq, gather_seq_scatter_heads
from veomni.models.loss_utils import ForCausalLMLoss, load_balancing_loss

# Additional imports for patches
from veomni.models.modeling_base import VeOmniPreTrainedModel as PreTrainedModel
from veomni.models.transformers.qwen4_exp.checkpoint_tensor_converter import (
    convert_qwen4_exp_fqn_to_index_mapping,
    create_qwen4_exp_checkpoint_tensor_converter,
)
from veomni.models.transformers.qwen4_exp.configuration_qwen4_moe import Qwen4MoeConfig
from veomni.models.transformers.qwen4_exp.packed_ple import (
    correct_packed_ple_convolution,
    local_packed_boundary_indices,
    local_packed_positions,
)
from veomni.models.transformers.qwen4_exp.qsa_metadata import PreparedQSAMetadata, prepare_qsa_metadata
from veomni.ops import VeomniOp
from veomni.ops.kernels.gated_delta_rule import GROUPED_VALUE_HEAD_IMPLS
from veomni.utils import logging
from veomni.utils.constants import IMAGE_INPUT_INDEX, VIDEO_INPUT_INDEX
from veomni.utils.model_outputs import FusedLinearAuxOutputMixin
from veomni.utils.moe_router_replay import get_active_replay, maybe_replay_indices
from veomni.utils.seqlen_pos_transform_utils import pos2culen


# Additional import blocks for patches
_VEOMNI_VISION_ATTENTION_PATCHED = True

logger = logging.get_logger(__name__)


# ======================================================================
# [HELPERS] Module-level helpers injected via config.add_helper
# ======================================================================


def _qwen4_exp_validate_packed_seq_lens(
    packed_seq_lens: tuple[int, ...] | list[int] | None,
    batch_size: int,
    sequence_length: int,
) -> tuple[int, ...]:
    """Validate the collator-provided segment lengths used by stateful token mixers."""
    if packed_seq_lens is None:
        raise ValueError("Qwen4-Exp VeOmni training requires packed sequence lengths.")
    if batch_size != 1:
        raise ValueError("Qwen4-Exp packed sequence metadata currently requires batch_size=1.")

    lengths = tuple(int(length) for length in packed_seq_lens)
    if not lengths or any(length <= 0 for length in lengths) or sum(lengths) != sequence_length:
        raise ValueError(
            "Qwen4-Exp packed sequence lengths must be positive and cover the complete sequence; "
            f"got {lengths} for sequence_length={sequence_length}."
        )
    return lengths


def _qwen4_exp_sequence_parallel_state(parallel_state):
    """Resolve the active sequence-parallel group/rank/size across Ulysses and CP."""
    ulysses_enabled = bool(getattr(parallel_state, "ulysses_enabled", False))
    cp_enabled = bool(getattr(parallel_state, "cp_enabled", False))
    if ulysses_enabled and cp_enabled:
        raise NotImplementedError(
            "Qwen4-Exp does not support simultaneous Ulysses and Context Parallelism (ulysses_size > 1 and cp_size > 1)."
        )
    if cp_enabled:
        return True, parallel_state.cp_group, parallel_state.cp_rank, parallel_state.cp_size
    if ulysses_enabled:
        return True, parallel_state.ulysses_group, parallel_state.ulysses_rank, parallel_state.ulysses_size
    return False, None, 0, 1


def _qwen4_exp_validate_sp_attention_mask(attention_mask, local_seq_len: int, sp_size: int, sp_rank: int):
    """Validate and locally slice a Qwen4-Exp text mask before any collective."""
    if not isinstance(attention_mask, torch.Tensor):
        return attention_mask
    kv_full_len = local_seq_len * sp_size
    if attention_mask.ndim < 3 or attention_mask.shape[-2] not in (1, local_seq_len, kv_full_len):
        raise ValueError(
            "Qwen4-Exp sequence parallelism expects a 3D/4D attention_mask whose query "
            f"dimension (-2) is 1, the local shard length ({local_seq_len}), or the full "
            f"sequence length ({kv_full_len}); got shape {tuple(attention_mask.shape)}."
        )
    if attention_mask.shape[-2] == kv_full_len:
        return attention_mask.narrow(-2, sp_rank * local_seq_len, local_seq_len)
    return attention_mask


def _qwen4_exp_vision_parallel_state(parallel_state):
    """Return a Ulysses-enabled ParallelState for Qwen4-Exp vision modules."""
    if not bool(getattr(parallel_state, "cp_enabled", False)):
        return parallel_state
    return _init_parallel_state(
        dp_size=parallel_state.dp_size,
        dp_replicate_size=parallel_state.dp_replicate_size,
        dp_shard_size=parallel_state.dp_shard_size,
        tp_size=parallel_state.tp_size,
        pp_size=parallel_state.pp_size,
        cp_size=1,
        ulysses_size=parallel_state.cp_size,
        dp_mode=parallel_state.dp_mode,
        device_type=parallel_state.device_type,
        include_sp_in_fsdp=parallel_state.include_sp_in_fsdp,
        async_enabled=parallel_state.async_enabled,
        name=None,
    )


# ================================================================
# Patch: Qwen4ExpTextNGramEmbedding
# 1. Preserve the checkpoint-native 128-table layout instead of concatenating
#    the complete ~95 GiB PLE parameter.
# 2. Pad each independent table on dim 0 so it can be row-sharded by the
#    generic ExtraParallel/FSDP2 streaming loader.
# 3. Route lookup requests to the owning PLE rank with autograd-aware all-to-all
#    so ranks may train on different data-parallel samples.
# 4. Keep each table persistently sharded over PLE rows and complementary
#    PLE-FSDP columns; route requests over the flattened 2D mesh instead of
#    all-gathering parameters.
# 5. Cast lookup results to the requested compute dtype before communicating
#    them, while retaining FP32 master parameters.
# 6. Reuse host-side packed lengths threaded through kwargs so the PLE lookup
#    never derives them from the on-device cu_seq_lens_q (GPU->CPU sync).
# 7. Sort shard ids once and pay a single host sync for the per-shard split
#    sizes instead of one nonzero sync per shard in every PLE lookup.
# ================================================================
class _Qwen4ExpScaleGradient(torch.autograd.Function):
    """Leave lookup values unchanged and average their backward contribution."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, divisor: float) -> torch.Tensor:
        ctx.divisor = divisor
        return tensor

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output / ctx.divisor, None


def qwen4_exp_mm_token_type_ids(input_ids, config):
    """Build Qwen4 multimodal token types from VeOmni's placeholder ids."""
    mm_token_type_ids = torch.zeros_like(input_ids)
    mm_token_type_ids[input_ids == config.image_token_id] = 1
    mm_token_type_ids[input_ids == config.video_token_id] = 2
    return mm_token_type_ids


def qwen4_exp_get_position_id(main_func, self, **kwargs):
    """Picklable wrapper used by preprocessing workers."""
    if kwargs.get("mm_token_type_ids") is None and kwargs.get("input_ids") is not None:
        kwargs["mm_token_type_ids"] = qwen4_exp_mm_token_type_ids(kwargs["input_ids"], self.config)
    position_ids, rope_deltas = main_func(self, **kwargs)
    return {"position_ids": position_ids, "rope_deltas": rope_deltas}


def qwen4_exp_collate_metadata(batch, sp_pad):
    """Precompute Qwen4-Exp position-layout and ViT varlen metadata on CPU."""
    batch["qwen4_exp_position_ids_layout"] = "batch_first"
    multimodal_metadata = {}
    for modality, grid_key, pixel_key in (
        ("image", "image_grid_thw", "pixel_values"),
        ("video", "video_grid_thw", "pixel_values_videos"),
    ):
        grid_thw = batch.get(grid_key)
        if grid_thw is None:
            continue
        grid_thw_list = grid_thw.tolist() if torch.is_tensor(grid_thw) else grid_thw
        if not grid_thw_list:
            continue

        cu_seqlens = [0]
        max_seqlen = 0
        for t, h, w in grid_thw_list:
            frame_seqlen = h * w
            max_seqlen = max(max_seqlen, frame_seqlen)
            for _ in range(t):
                cu_seqlens.append(cu_seqlens[-1] + frame_seqlen)

        padding = sp_pad.get(pixel_key, 0)
        if padding > 0:
            cu_seqlens.append(cu_seqlens[-1] + padding)
            max_seqlen = max(max_seqlen, padding)

        multimodal_metadata[f"{modality}_grid_thw_list"] = grid_thw_list
        multimodal_metadata[f"vit_{modality}_cu_seqlens"] = torch.tensor(
            cu_seqlens,
            dtype=torch.int32,
            device="cpu",
        )
        multimodal_metadata[f"vit_{modality}_max_seqlen"] = max_seqlen

    if multimodal_metadata:
        batch["multimodal_metadata"] = multimodal_metadata


class _Qwen4ExpFakeForPositionIds(SimpleNamespace):
    """Picklable minimal receiver for Qwen4ExpModel.get_rope_index."""

    def get_vision_position_ids(self, *args, **kwargs):
        return Qwen4ExpModel.get_vision_position_ids(self, *args, **kwargs)


class Qwen4ExpTextRotaryEmbedding(nn.Module):
    @deprecate_kwarg("device", version="5.18")
    def __init__(self, config: Qwen4ExpTextConfig, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn: Callable = self.compute_default_rope_parameters
        if self.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config, device)

        self.inv_freq = nn.Buffer(inv_freq, persistent=False)
        self.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)
        self.mrope_section = config.rope_parameters.get("mrope_section", [11, 11, 10])

    @staticmethod
    @deprecate_kwarg("device", version="5.18")
    def compute_default_rope_parameters(
        config: Qwen4ExpTextConfig, device=None, **kwargs
    ) -> tuple[torch.Tensor, float]:
        """
        Computes the inverse frequencies according to the original RoPE implementation
        Args:
            config ([`~transformers.PreTrainedConfig`]):
                The model configuration.
        Returns:
            Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
            post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
        """
        base = config.rope_parameters["rope_theta"]
        partial_rotary_factor = config.rope_parameters.get("partial_rotary_factor", 1.0)
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        dim = int(head_dim * partial_rotary_factor)

        attention_factor = 1.0  # Unused in this type of RoPE
        # Compute the inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        return inv_freq.to(device), attention_factor

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        # In contrast to other models, Qwen4Exp has different position ids for the grids
        # So we expand the inv_freq to shape (3, ...)
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        inv_freq_expanded = (
            self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1).to(x.device)
        )
        position_ids_expanded = position_ids[:, :, None, :].float()  # shape (3, bs, 1, positions)

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    def apply_interleaved_mrope(self, freqs, mrope_section):
        """Apply interleaved MRoPE to 3D rotary embeddings.
        Reorganizes frequency layout from chunked [TTT...HHH...WWW] to
        interleaved [THWTHWTHW...TT], preserving frequency continuity.
        args:
            x: (3, bs, seq_len, head_dim // 2)
            mrope_section: (3,)
        returns:
            x_t: (bs, seq_len, head_dim // 2)
        """
        freqs_t = freqs[0]  # just overwrite the first dimension T
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t


# ======================================================================
# [MODIFIED CLASS] Qwen4ExpTextRMSNorm
# Methods patched: __init__, forward
# ======================================================================


class Qwen4ExpTextRMSNorm(nn.Module):
    def __init__(self, dim: int, group_size: int | None = None, eps: float = 1e-6, config=None) -> None:
        nn.Module.__init__(self)
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))
        self.group_size = group_size
        if group_size is not None and dim % group_size != 0:
            raise ValueError(f"hidden_size ({dim}) must be divisible by group_size ({group_size}).")
        rms_norm_impl = config.ops_config.rms_norm_implementation if config is not None else "eager"
        self.veomni_rms_norm = VeomniOp("rms_norm", "offset", rms_norm_impl)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        if self.group_size is not None:
            x = x.reshape(*x.shape[:-1], -1, self.group_size)
        out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return out.flatten(-2) if self.group_size is not None else out

    def forward(self, x):
        return self.veomni_rms_norm(x, self.weight, eps=self.eps, group_size=self.group_size)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


@use_kernel_forward_from_hub("RMSNormGated")
class Qwen4ExpTextRMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = "silu"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.activation = activation

    def forward(self, hidden_states, gate=None):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        # Norm before gate
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * ACT2FN[self.activation](gate.to(torch.float32))

        return hidden_states.to(input_dtype)


def apply_mask_to_padding_states(hidden_states, attention_mask):
    """
    Tunes out the hidden states for padding tokens, see https://github.com/state-spaces/mamba/issues/66
    """
    # NOTE: attention mask is a 2D boolean tensor
    if attention_mask is not None:
        dtype = hidden_states.dtype
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)

    return hidden_states


@use_kernel_func_from_hub_with_fallback("causal_conv1d_update", "causal_conv1d")
def causal_conv1d_update(
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    weight: nn.Parameter,
    bias: nn.Parameter | None = None,
    activation: str | None = None,
):
    _, hidden_size, seq_len = hidden_states.shape
    state_len = conv_state.shape[-1]

    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(hidden_states_new[:, :, -state_len:])
    out = F.conv1d(hidden_states_new, weight.unsqueeze(1), bias, padding=0, groups=hidden_size)
    out = out[:, :, -seq_len:]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


@use_kernel_func_from_hub_with_fallback("causal_conv1d_fn", "causal_conv1d")
def causal_conv1d_fn(
    hidden_states: torch.Tensor,
    weight: nn.Parameter,
    bias: nn.Parameter | None = None,
    activation: str | None = None,
    **kwargs,
):
    _, hidden_size, seq_len = hidden_states.shape
    padding = weight.shape[-1] - 1

    out = F.conv1d(
        hidden_states.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=padding,
        groups=hidden_size,
    )[:, :, :seq_len]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


def l2norm(x: torch.FloatTensor, dim: int = -1, eps: float = 1e-6):
    """This function is intended to align with the l2norm implementation in the FLA library."""
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


@use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule", "fla")
def torch_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    # reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    # chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    # for each chunk
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


@use_kernel_func_from_hub_with_fallback("fused_recurrent_gated_delta_rule", "fla")
def torch_recurrent_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    initial_state,
    output_final_state,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = torch.zeros(
        batch_size, num_heads, sequence_length, v_head_dim, dtype=value.dtype, device=value.device
    )
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


# ======================================================================
# [MODIFIED CLASS] Qwen4ExpTextGatedDeltaNet
# Methods patched: __init__, forward
# ======================================================================


@use_kernelized_func(
    [torch_recurrent_gated_delta_rule, torch_chunk_gated_delta_rule, causal_conv1d_fn, causal_conv1d_update]
)
class Qwen4ExpTextGatedDeltaNet(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = config.hidden_act
        self.layer_norm_epsilon = config.rms_norm_eps

        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        A = torch.empty(self.num_v_heads).uniform_(0.01, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.norm = Qwen4ExpTextRMSNormGated(
            self.head_v_dim, eps=self.layer_norm_epsilon, activation=config.output_gate_type or config.hidden_act
        )
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.layer_type = config.layer_types[layer_idx]
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        # --- Patch.1 ---
        self.veomni_rms_norm_gated = VeomniOp(
            "rms_norm_gated",
            "standard",
            config.ops_config.rms_norm_gated_implementation,
        )
        self.veomni_causal_conv1d = VeomniOp(
            "causal_conv1d",
            "standard",
            config.ops_config.causal_conv1d_implementation,
        )
        conv_update_impl = "fla" if config.ops_config.causal_conv1d_implementation == "fla" else "eager"
        self.veomni_causal_conv1d_update = VeomniOp(
            "causal_conv1d_update",
            "standard",
            conv_update_impl,
        )
        self.veomni_chunk_gated_delta_rule = VeomniOp(
            "chunk_gated_delta_rule",
            "standard",
            config.ops_config.chunk_gated_delta_rule_implementation,
        )
        recurrent_impl = "fla" if config.ops_config.chunk_gated_delta_rule_implementation == "fla" else "eager"
        self.veomni_recurrent_gated_delta_rule = VeomniOp(
            "recurrent_gated_delta_rule",
            "standard",
            recurrent_impl,
        )
        # --- Patch.1 ---

    @force_accelerate_hooks("conv1d")
    @deprecate_kwarg("cache_params", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        cu_seq_lens_q: torch.Tensor | None = None,
        packed_seq_lens: list[int] | tuple[int, ...] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ):
        # --- Patch.1 ---
        # Freeze the configured GDN kernels on each model instance.
        # Exchange local sequence ownership for local head ownership under Ulysses.
        # Slice depthwise-convolution and recurrent parameters by local head range.
        # Restore local-sequence/full-head layout before the output gate.
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape
        parallel_state = get_parallel_state()
        sp_enabled, sp_group, sp_rank, sp_size = _qwen4_exp_sequence_parallel_state(parallel_state)
        # --- Patch.2: Reuse host-side packed lengths threaded through kwargs. ---
        # The trainer moves cu_seq_lens_q onto the device, so deriving the lengths
        # here would sync GPU->CPU once per layer; the model forward exports the
        # list once and threads it through kwargs instead.
        if cu_seq_lens_q is None:
            packed_seq_lens = None
        else:
            sequence_length = seq_len * sp_size if sp_enabled else seq_len
            if packed_seq_lens is None:
                packed_seq_lens = cu_seq_lens_q.diff().tolist()
            packed_seq_lens = _qwen4_exp_validate_packed_seq_lens(packed_seq_lens, batch_size, sequence_length)
        # --- Patch.2 ---

        if sp_enabled and cache is not None:
            raise NotImplementedError(
                "Qwen4-Exp GatedDeltaNet does not support KV/recurrent cache state under Ulysses/CP."
            )
        if (
            cache is not None
            and callable(getattr(cache, "is_recording_past", None))
            and cache.is_recording_past(self.layer_idx)
        ):
            raise NotImplementedError(
                "Qwen4-Exp GatedDeltaNet does not support cache past-recording / assisted decoding rollback."
            )

        use_precomputed_states = cache is not None and cache.has_previous_state(self.layer_idx, state_idx=0)
        mixed_qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        if sp_enabled:
            if self.num_k_heads % sp_size != 0 or self.num_v_heads % sp_size != 0:
                raise ValueError(
                    f"sp_size ({sp_size}) must divide Qwen4-Exp GatedDeltaNet key heads "
                    f"({self.num_k_heads}) and value heads ({self.num_v_heads})."
                )
            if self.veomni_causal_conv1d.impl == "eager" or self.veomni_chunk_gated_delta_rule.impl == "eager":
                raise RuntimeError(
                    "Qwen4-Exp GatedDeltaNet Ulysses/CP requires non-eager causal_conv1d and "
                    "chunk_gated_delta_rule implementations."
                )

            local_num_k_heads = self.num_k_heads // sp_size
            local_num_v_heads = self.num_v_heads // sp_size
            local_key_dim = local_num_k_heads * self.head_k_dim
            local_value_dim = local_num_v_heads * self.head_v_dim

            q_proj, k_proj, v_proj = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            if q_proj.dtype == k_proj.dtype == v_proj.dtype == b.dtype == a.dtype:
                q_proj, k_proj, v_proj, b, a = coalesced_gather_aligned(
                    q_proj.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim),
                    k_proj.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim),
                    v_proj.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim),
                    b,
                    a,
                    sp_group,
                )
            else:
                q_proj = gather_seq_scatter_heads(
                    q_proj.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim),
                    seq_dim=1,
                    head_dim=2,
                    group=sp_group,
                )
                k_proj = gather_seq_scatter_heads(
                    k_proj.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim),
                    seq_dim=1,
                    head_dim=2,
                    group=sp_group,
                )
                v_proj = gather_seq_scatter_heads(
                    v_proj.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim),
                    seq_dim=1,
                    head_dim=2,
                    group=sp_group,
                )
                b = gather_seq_scatter_heads(b, seq_dim=1, head_dim=2, group=sp_group)
                a = gather_seq_scatter_heads(a, seq_dim=1, head_dim=2, group=sp_group)
            mixed_qkv = torch.cat(
                (
                    q_proj.flatten(2),
                    k_proj.flatten(2),
                    v_proj.flatten(2),
                ),
                dim=-1,
            )

            full_weight = self.conv1d.weight.squeeze(1)
            key_offset = sp_rank * local_key_dim
            value_offset = sp_rank * local_value_dim
            conv_weight = torch.cat(
                (
                    full_weight[key_offset : key_offset + local_key_dim],
                    full_weight[self.key_dim + key_offset : self.key_dim + key_offset + local_key_dim],
                    full_weight[2 * self.key_dim + value_offset : 2 * self.key_dim + value_offset + local_value_dim],
                ),
                dim=0,
            )
            mixed_qkv = self.veomni_causal_conv1d(
                mixed_qkv,
                conv_weight,
                self.conv1d.bias,
                cu_seq_lens_q,
                activation=self.activation,
                seq_idx=None,
                backend="triton",
            )
        else:
            local_num_k_heads = self.num_k_heads
            local_num_v_heads = self.num_v_heads
            local_key_dim = self.key_dim
            local_value_dim = self.value_dim
            if packed_seq_lens is not None:
                if cache is not None:
                    raise ValueError("Qwen4-Exp packed GDN training does not support recurrent cache state.")
                conv_weight = self.conv1d.weight.squeeze(1)
                if self.veomni_causal_conv1d.impl == "eager":
                    # Eager has no varlen path, so run each packed segment on its own.
                    mixed_qkv = torch.cat(
                        [
                            self.veomni_causal_conv1d(
                                segment,
                                conv_weight,
                                self.conv1d.bias,
                                None,
                                activation=self.activation,
                                seq_idx=None,
                                backend="triton",
                            )
                            for segment in mixed_qkv.split(packed_seq_lens, dim=1)
                        ],
                        dim=1,
                    )
                else:
                    mixed_qkv = self.veomni_causal_conv1d(
                        mixed_qkv,
                        conv_weight,
                        self.conv1d.bias,
                        cu_seq_lens_q,
                        activation=self.activation,
                        seq_idx=None,
                        backend="triton",
                    )
            elif use_precomputed_states and seq_len == 1 and not cache.layers[self.layer_idx].record_past:
                cache.increase_count(self.layer_idx, 0)
                conv_state = cache.layers[self.layer_idx].conv_states[0]
                mixed_qkv = self.veomni_causal_conv1d_update(
                    mixed_qkv,
                    conv_state,
                    self.conv1d.weight.squeeze(1),
                    self.conv1d.bias,
                    activation=self.activation,
                )
            else:
                if cache is not None:
                    mixed_qkv = cache.update_conv_state(
                        mixed_qkv.transpose(1, 2), self.layer_idx, conv_kernel_size=self.conv_kernel_size
                    ).transpose(1, 2)
                mixed_qkv = self.veomni_causal_conv1d(
                    mixed_qkv,
                    self.conv1d.weight.squeeze(1),
                    self.conv1d.bias,
                    None,
                    activation=self.activation,
                    seq_idx=None,
                    backend="triton",
                )
                if cache is not None:
                    mixed_qkv = mixed_qkv[:, -seq_len:]

        query, key, value = torch.split(mixed_qkv, [local_key_dim, local_key_dim, local_value_dim], dim=-1)
        query = query.reshape(batch_size, -1, local_num_k_heads, self.head_k_dim).contiguous()
        key = key.reshape(batch_size, -1, local_num_k_heads, self.head_k_dim).contiguous()
        value = value.reshape(batch_size, -1, local_num_v_heads, self.head_v_dim).contiguous()
        beta = b.sigmoid()

        if sp_enabled:
            value_head_start = sp_rank * local_num_v_heads
            value_head_slice = slice(value_head_start, value_head_start + local_num_v_heads)
            g = -self.A_log[value_head_slice].float().exp() * F.softplus(a.float() + self.dt_bias[value_head_slice])
        else:
            g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

        if self.num_v_heads // self.num_k_heads > 1 and not (
            self.veomni_chunk_gated_delta_rule.impl in GROUPED_VALUE_HEAD_IMPLS
            and not use_precomputed_states
            and (self.veomni_chunk_gated_delta_rule.impl != "fla_npu" or self.num_v_heads // self.num_k_heads <= 4)
        ):
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        recurrent_state = cache.layers[self.layer_idx].recurrent_states[0] if use_precomputed_states else None
        if sp_enabled or (packed_seq_lens is not None and self.veomni_chunk_gated_delta_rule.impl != "eager"):
            core_attn_out, last_recurrent_state = self.veomni_chunk_gated_delta_rule(
                query,
                key,
                value,
                g,
                beta,
                None,
                cu_seq_lens_q,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
            )
        elif packed_seq_lens is not None:
            # Eager has no varlen path, so run each packed segment on its own.
            outputs = []
            for q_segment, k_segment, v_segment, g_segment, beta_segment in zip(
                query.split(packed_seq_lens, dim=1),
                key.split(packed_seq_lens, dim=1),
                value.split(packed_seq_lens, dim=1),
                g.split(packed_seq_lens, dim=1),
                beta.split(packed_seq_lens, dim=1),
                strict=True,
            ):
                segment_output, _ = self.veomni_chunk_gated_delta_rule(
                    q_segment,
                    k_segment,
                    v_segment,
                    g_segment,
                    beta_segment,
                    None,
                    None,
                    output_final_state=False,
                    use_qk_l2norm_in_kernel=True,
                )
                outputs.append(segment_output)
            core_attn_out = torch.cat(outputs, dim=1)
            last_recurrent_state = None
        elif use_precomputed_states and seq_len == 1:
            core_attn_out, last_recurrent_state = self.veomni_recurrent_gated_delta_rule(
                query,
                key,
                value,
                g,
                beta,
                recurrent_state,
                kwargs.pop("cu_seq_lens_q", None),
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            core_attn_out, last_recurrent_state = self.veomni_chunk_gated_delta_rule(
                query,
                key,
                value,
                g,
                beta,
                recurrent_state,
                kwargs.pop("cu_seq_lens_q", None),
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=True,
            )

        if cache is not None:
            cache.update_recurrent_state(last_recurrent_state, self.layer_idx)

        if sp_enabled:
            core_attn_out = gather_heads_scatter_seq(
                core_attn_out,
                head_dim=2,
                seq_dim=1,
                group=sp_group,
            )

        core_attn_out = self.veomni_rms_norm_gated(
            core_attn_out.reshape(-1, self.head_v_dim),
            z.reshape(-1, self.head_v_dim),
            self.norm.weight,
            eps=self.layer_norm_epsilon,
            activation=self.norm.activation,
        )
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)
        # --- Patch.1 ---


# ======================================================================
# [MODIFIED CLASS] Qwen4ExpTextQSAIndexer
# Methods patched: __init__, forward
# ======================================================================


class Qwen4ExpTextQSAIndexer(nn.Module):
    """Select QSA token indices from compressed key blocks."""

    def __init__(self, config, layer_idx: int):
        nn.Module.__init__(self)
        self.layer_idx = layer_idx
        self.index_n_heads = config.indexer_n_heads
        self.index_kv_heads = config.indexer_kv_heads
        self.index_head_dim = config.indexer_head_dim
        self.token_budget = config.indexer_budget
        self.compress_ratio = config.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.index_qk_proj = nn.Linear(
            config.hidden_size,
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
        )
        self.q_layernorm = Qwen4ExpTextRMSNorm(self.index_head_dim, eps=config.rms_norm_eps, config=config)
        self.k_layernorm = Qwen4ExpTextRMSNorm(self.index_head_dim, eps=config.rms_norm_eps, config=config)
        self.veomni_rope = VeomniOp("rope", "partial", config.ops_config.rotary_pos_emb_implementation)
        self.veomni_qsa_indexer = VeomniOp("qsa_indexer", "standard", config.ops_config.qsa_indexer_implementation)

    def _forward_cached(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cache: Cache,
    ) -> torch.Tensor:
        """Vectorized causal QSA selection for cached inference using DynamicCompressedLayer."""
        batch_size, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        if self.index_kv_heads != 1:
            raise ValueError(
                f"Qwen4-Exp compact QSA currently requires one indexer KV head; got {self.index_kv_heads}."
            )

        cos, sin = (tensor[:, -seq_len:, :] for tensor in position_embeddings)
        qk = self.index_qk_proj(hidden_states)
        q_width = self.index_n_heads * self.index_head_dim
        q, raw_keys = torch.split(qk, [q_width, self.index_head_dim], dim=-1)
        q = self.q_layernorm(q.reshape(batch_size, seq_len, self.index_n_heads, self.index_head_dim))
        q, _ = self.veomni_rope(q, q, cos, sin, unsqueeze_dim=2)

        past_len = cache.get_seq_length(self.layer_idx)
        kv_len = past_len + seq_len
        counts = torch.arange(kv_len + 1, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)

        rope_dim = cos.shape[-1]
        states = torch.cat((raw_keys, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)
        tail = cache.get_compression_tail(self.layer_idx)
        groups, tail = prepare_compression_groups(states, counts, group_size=self.compress_ratio, tail=tail)
        keys, cos_groups, sin_groups = groups.split([self.index_head_dim, rope_dim, rope_dim], dim=-1)
        pooled = self.k_layernorm(keys.float().mean(dim=2).to(raw_keys.dtype))
        pooled, _ = self.veomni_rope(
            pooled.unsqueeze(1),
            pooled.unsqueeze(1),
            cos_groups[:, :, 0],
            sin_groups[:, :, 0],
        )
        pooled = pooled.squeeze(1)
        pooled_keys = cache.update_compressed_states(
            pooled, self.layer_idx, counts, seq_len, group_size=self.compress_ratio, tail=tail, groups=groups
        )

        output_width = self.token_budget + self.compress_ratio - 1
        query_positions = past_len + torch.arange(seq_len, device=device, dtype=torch.long)

        num_blocks = kv_len // self.compress_ratio
        if num_blocks > 0:
            pooled_complete = pooled_keys[:, :num_blocks, :]
            block_starts = torch.arange(num_blocks, device=device, dtype=torch.long) * self.compress_ratio
            top_count = min(self.block_topk, num_blocks)
            block_offsets = torch.arange(self.compress_ratio, dtype=torch.int32, device=device)
            elements_per_query = max(1, batch_size * num_blocks * self.index_n_heads)
            query_chunk_size = max(1, min(seq_len, 16 * 1024 * 1024 // elements_per_query))
            selected_chunks = []
            for query_start in range(0, seq_len, query_chunk_size):
                query_end = min(query_start + query_chunk_size, seq_len)
                scores = torch.einsum(
                    "blhd,bnd->blnh",
                    q[:, query_start:query_end].float(),
                    pooled_complete.float(),
                )
                scores = torch.relu(scores).sum(dim=-1) / (self.index_head_dim**0.5)
                visible = (
                    (block_starts[None, None, :] + self.compress_ratio - 1)
                    <= query_positions[None, query_start:query_end, None]
                ).expand(batch_size, -1, -1)
                # Stable sort makes exact ReLU 0.0 ties invariant to trailing masked
                # blocks (e.g. AR seq_len=1 vs MTP 2-token verify seq_len=2), matching
                # transformers' select_topk_indices(..., deterministic=True).
                masked_scores = scores.masked_fill(~visible, -1.0)
                top_blocks = masked_scores.sort(dim=-1, descending=True, stable=True).indices[..., :top_count]
                if visible.device.type == "npu":
                    top_valid = visible.to(torch.int8).gather(-1, top_blocks).bool()
                else:
                    top_valid = visible.gather(-1, top_blocks)
                selected_starts = block_starts[top_blocks].to(torch.int32)
                selected_chunks.append(
                    (selected_starts[..., None] + block_offsets).masked_fill(~top_valid[..., None], -1).flatten(-2)
                )
            selected_local = torch.cat(selected_chunks, dim=1)
        else:
            selected_local = torch.empty(batch_size, seq_len, 0, dtype=torch.int32, device=device)

        visible_count = query_positions[None, :] + 1
        tail_count = torch.remainder(visible_count, self.compress_ratio)
        tail_start = torch.div(visible_count, self.compress_ratio, rounding_mode="floor") * self.compress_ratio
        tail_offsets = torch.arange(self.compress_ratio - 1, device=device)
        tails = (tail_start[..., None] + tail_offsets).to(torch.int32)
        tails = tails.masked_fill(tail_offsets[None, None, :] >= tail_count[..., None], -1)
        if batch_size > 1:
            tails = tails.expand(batch_size, -1, -1)

        selected_local = torch.cat((selected_local, tails), dim=-1)
        if selected_local.shape[-1] < output_width:
            selected_local = torch.nn.functional.pad(
                selected_local,
                (0, output_width - selected_local.shape[-1]),
                value=-1,
            )
        return selected_local[..., :output_width].to(torch.int32).contiguous()

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache: Cache | None,
        cu_seq_lens_q: torch.Tensor | None = None,
        packed_seq_lens: list[int] | tuple[int, ...] | None = None,
        qsa_metadata: PreparedQSAMetadata | None = None,
    ) -> torch.Tensor:
        # --- Patch.1: Select compact global QSA token indices for local queries under Ulysses/CP. ---
        # Using sequence-local RoPE inputs and gathering only the compressed keys
        # across the sequence-parallel group while returning local query selections.
        del attention_mask
        parallel_state = get_parallel_state()
        sp_enabled, group, rank, world_size = _qwen4_exp_sequence_parallel_state(parallel_state)
        if cache is not None:
            if sp_enabled:
                raise NotImplementedError("Qwen4-Exp compact QSA does not support a KV/indexer cache under SP/CP.")
            if (packed_seq_lens is not None and len(packed_seq_lens) > 1) or (
                cu_seq_lens_q is not None and cu_seq_lens_q.numel() > 2
            ):
                raise NotImplementedError(
                    "Qwen4-Exp compact QSA does not support packed multi-segment inputs with a KV/indexer cache."
                )
            return self._forward_cached(hidden_states, position_embeddings, cache)
        batch_size, local_seq_len, _ = hidden_states.shape
        global_seq_len = local_seq_len * world_size
        if global_seq_len + self.compress_ratio > torch.iinfo(torch.int32).max:
            raise ValueError("Qwen4-Exp compact QSA token positions must fit int32, including compression padding.")
        if self.index_kv_heads != 1:
            raise ValueError(
                f"Qwen4-Exp compact QSA currently requires one indexer KV head; got {self.index_kv_heads}."
            )
        if self.compress_ratio > local_seq_len:
            raise ValueError(
                "Qwen4-Exp compact QSA needs each sequence-parallel shard to be at least one compression block wide; "
                f"got local_seq_len={local_seq_len}, compress_ratio={self.compress_ratio}."
            )

        qk = self.index_qk_proj(hidden_states)
        q_width = self.index_n_heads * self.index_head_dim
        q, raw_keys = torch.split(qk, [q_width, self.index_head_dim], dim=-1)
        q = self.q_layernorm(q.reshape(batch_size, local_seq_len, self.index_n_heads, self.index_head_dim))
        local_cos, local_sin = position_embeddings
        if local_cos.shape[1] != local_seq_len or local_sin.shape[1] != local_seq_len:
            raise ValueError(
                "Qwen4-Exp compact QSA position embeddings must match the local sequence length; "
                f"got cos={local_cos.shape[1]}, sin={local_sin.shape[1]}, local_seq_len={local_seq_len}."
            )
        local_start = rank * local_seq_len
        q, _ = self.veomni_rope(q, q, local_cos, local_sin, unsqueeze_dim=2)

        # Reuse tensors prepared once outside the decoder/checkpointed layer loop.
        # Direct component callers retain the same boundary validation and layout.
        if qsa_metadata is None:
            qsa_metadata = prepare_qsa_metadata(
                batch_size,
                local_seq_len,
                self.compress_ratio,
                rank,
                world_size,
                hidden_states.device,
                cu_seq_lens_q,
                packed_seq_lens,
            )
        if qsa_metadata.layout != (batch_size, local_seq_len, self.compress_ratio, rank, world_size):
            raise ValueError("Qwen4-Exp QSA metadata does not match the current sequence-parallel layout.")
        if qsa_metadata.local_segment_ids.device != hidden_states.device:
            raise ValueError("Qwen4-Exp QSA metadata must be on the hidden states' device.")
        local_batch_ids = qsa_metadata.local_batch_ids
        local_block_starts = qsa_metadata.local_block_starts
        block_segment_ids = qsa_metadata.block_segment_ids
        block_starts = qsa_metadata.block_starts
        local_segment_ids = qsa_metadata.local_segment_ids
        local_segment_starts = qsa_metadata.local_segment_starts

        halo = self.compress_ratio - 1
        if halo == 0 or world_size == 1:
            right_halo = raw_keys[:, :0]
        else:
            prefixes = gather_outputs(raw_keys[:, :halo].contiguous(), gather_dim=1, group=group)
            if rank + 1 == world_size:
                right_halo = prefixes[:, :halo] * 0
            else:
                halo_start = (rank + 1) * halo
                right_halo = prefixes[:, halo_start : halo_start + halo]
        extended_keys = torch.cat((raw_keys, right_halo), dim=1)

        if local_batch_ids.numel():
            local_offsets = local_block_starts - local_start
            window_indices = (
                local_offsets[:, None] + torch.arange(self.compress_ratio, device=hidden_states.device)[None]
            )
            pooled_keys = (
                extended_keys[local_batch_ids[:, None], window_indices].float().mean(dim=1).to(raw_keys.dtype)
            )
            pooled_keys = self.k_layernorm(pooled_keys)
            # Rotate the owned blocks as one [1, 1, blocks, D] sequence, the rope op's
            # [B, H, S, D] layout, with per-block start positions.
            pooled_keys = pooled_keys[None, None]
            pooled_keys, _ = self.veomni_rope(
                pooled_keys,
                pooled_keys,
                local_cos[local_batch_ids, local_offsets][None],
                local_sin[local_batch_ids, local_offsets][None],
            )
            pooled_keys = pooled_keys[0]
        else:
            # Keep both the projection and RMSNorm parameters in the autograd graph
            # on ranks that own no complete block.
            pooled_keys = self.k_layernorm(extended_keys[:, :0]).reshape(1, 0, self.index_head_dim)

        if world_size > 1:
            pooled_keys = all_gather_compressed_rows(pooled_keys, qsa_metadata.counts, group)
        output_width = self.token_budget + self.compress_ratio - 1
        query_positions = local_start + torch.arange(local_seq_len, device=hidden_states.device)

        if block_starts.numel():
            top_count = min(self.block_topk, block_starts.numel())
            block_offsets = torch.arange(self.compress_ratio, dtype=torch.int32, device=hidden_states.device)
            elements_per_query = max(1, batch_size * block_starts.numel() * self.index_n_heads)
            query_chunk_size = max(1, min(local_seq_len, 16 * 1024 * 1024 // elements_per_query))
            selected_chunks = []
            for query_start in range(0, local_seq_len, query_chunk_size):
                query_end = min(query_start + query_chunk_size, local_seq_len)
                scores = torch.einsum(
                    "blhd,nd->blnh",
                    q[:, query_start:query_end].float(),
                    pooled_keys[0].float(),
                )
                scores = torch.relu(scores).sum(dim=-1) / self.index_head_dim**0.5
                visible = (block_segment_ids[None, None] == local_segment_ids[:, query_start:query_end, None]) & (
                    block_starts[None, None] + self.compress_ratio - 1
                    <= query_positions[None, query_start:query_end, None]
                )
                top_blocks, top_valid = self.veomni_qsa_indexer(scores, visible, top_count)
                selected_starts = block_starts[top_blocks].to(torch.int32)
                selected_chunk = selected_starts[..., None] + block_offsets
                selected_chunks.append(selected_chunk.masked_fill(~top_valid[..., None], -1).flatten(-2))
            selected_local = torch.cat(selected_chunks, dim=1)
        else:
            selected_local = torch.empty(
                batch_size,
                local_seq_len,
                0,
                dtype=torch.long,
                device=hidden_states.device,
            )

        visible_count = query_positions[None] - local_segment_starts + 1
        tail_count = torch.remainder(visible_count, self.compress_ratio)
        tail_start = (
            local_segment_starts
            + torch.div(visible_count, self.compress_ratio, rounding_mode="floor") * self.compress_ratio
        )
        tail_offsets = torch.arange(self.compress_ratio - 1, device=hidden_states.device)
        tails = tail_start[..., None] + tail_offsets
        tails = tails.to(torch.int32).masked_fill(tail_offsets[None, None] >= tail_count[..., None], -1)

        selected_local = torch.cat((selected_local, tails), dim=-1)
        if selected_local.shape[-1] < output_width:
            selected_local = torch.nn.functional.pad(
                selected_local,
                (0, output_width - selected_local.shape[-1]),
                value=-1,
            )
        selected_local = selected_local[..., :output_width].to(torch.int32).contiguous()
        return selected_local
        # --- Patch.1 ---


# ======================================================================
# [MODIFIED CLASS] Qwen4ExpTextAttention
# Methods patched: __init__, forward
# ======================================================================


class Qwen4ExpTextAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config, layer_idx: int):
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim * 2, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen4ExpTextRMSNorm(self.head_dim, eps=config.rms_norm_eps, config=config)
        self.k_norm = Qwen4ExpTextRMSNorm(self.head_dim, eps=config.rms_norm_eps, config=config)
        self.indexer = Qwen4ExpTextQSAIndexer(config, layer_idx)
        self.veomni_rope = VeomniOp("rope", "partial", self.config.ops_config.rotary_pos_emb_implementation)
        self.veomni_qsa_attn = VeomniOp(
            "qsa_attention", "standard", self.config.ops_config.qsa_attention_implementation
        )

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # --- Patch.1 ---
        parallel_state = get_parallel_state()
        sp_enabled, sp_group, sp_rank, sp_size = _qwen4_exp_sequence_parallel_state(parallel_state)
        if sp_enabled and cache is not None:
            raise NotImplementedError("Qwen4-Exp QSA does not support a KV cache under Ulysses/CP.")
        if sp_enabled:
            # Every rank must reject an unsupported mask shape before the indexer
            # enters its compressed-row or halo collectives.
            attention_mask = _qwen4_exp_validate_sp_attention_mask(
                attention_mask,
                hidden_states.shape[1],
                sp_size,
                sp_rank,
            )
        # --- Patch.1 ---

        # --- Patch.4: Forward the host-side packed lengths so the indexer never
        # syncs on cu_seq_lens_q inside the training hot path. ---
        selection = self.indexer(
            hidden_states,
            position_embeddings,
            attention_mask,
            cache,
            cu_seq_lens_q=kwargs.get("cu_seq_lens_q"),
            packed_seq_lens=kwargs.get("packed_seq_lens"),
            qsa_metadata=kwargs.pop("qsa_metadata", None),
        )
        # --- Patch.4 ---
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2),
            2,
            dim=-1,
        )
        gate = gate.reshape(*input_shape, -1)
        query_states = self.q_norm(query_states.view(hidden_shape))
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape))
        value_states = self.v_proj(hidden_states).view(hidden_shape)

        # --- Patch.2: Apply local RoPE before gathering global KV under sequence parallelism. ---
        # Under Ulysses/CP these embeddings already belong to this rank's sequence
        # shard. The trailing slice preserves the non-SP cache continuation path.
        cos, sin = (tensor[:, -hidden_states.shape[1] :, :] for tensor in position_embeddings)
        query_states, key_states = self.veomni_rope(query_states, key_states, cos, sin, unsqueeze_dim=2)
        # --- Patch.2 ---

        if cache is not None:
            key_states, value_states = cache.update(
                key_states.transpose(1, 2),
                value_states.transpose(1, 2),
                self.layer_idx,
            )
            query_states = query_states.transpose(1, 2)
        elif sp_enabled:
            query_states = query_states.transpose(1, 2)
            key_states = all_gather_kv(key_states.transpose(1, 2), sp_group)
            value_states = all_gather_kv(value_states.transpose(1, 2), sp_group)
        else:
            query_states = query_states.transpose(1, 2)
            key_states = key_states.transpose(1, 2)
            value_states = value_states.transpose(1, 2)
        # --- Patch.3 ---
        # The compact selection already encodes causality and packed-sample
        # boundaries, so the QSA op takes it instead of a dense mask.
        attn_output, attn_weights = self.veomni_qsa_attn(
            query_states,
            key_states,
            value_states,
            selection,
            scaling=self.scaling,
            dropout=0.0 if not self.training else self.attention_dropout,
            attention_mask=attention_mask,
        )
        # --- Patch.3 ---
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output * torch.sigmoid(gate))
        return attn_output, attn_weights


# ======================================================================
# [MODIFIED CLASS] Qwen4ExpTextMLP
# Methods patched: __init__, forward
# ======================================================================


class Qwen4ExpTextMLP(nn.Module):
    def __init__(self, config, intermediate_size=None):
        nn.Module.__init__(self)
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]
        self.veomni_gated_mlp = VeomniOp("gated_mlp", "standard", config.ops_config.gated_mlp_implementation)

    def forward(self, x):
        return self.veomni_gated_mlp(self, x, activation=self.config.hidden_act)


# ======================================================================
# [PATCHED CLASS] Qwen4ExpTextExperts
# Original class replaced with: PatchedQwen4ExpTextExperts
# Reason: Always call moe_experts VeomniOp on v5 gate_up_proj weights
# ======================================================================
class Qwen4ExpTextExperts(nn.Module):
    """Qwen4-Exp expert tensors with a local moe_experts VeomniOp."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]
        self.activation = config.hidden_act
        self.veomni_moe = VeomniOp("moe_experts", "standard", config.ops_config.moe_implementation)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        # --- Patch.1 ---
        unused = self.gate_up_proj.new_empty(0)
        return self.veomni_moe(
            hidden_states,
            top_k_weights,
            top_k_index,
            unused,
            unused,
            self.down_proj,
            self.gate_up_proj,
            num_experts=self.num_experts,
            activation=self.activation,
        )
        # --- Patch.1 ---


class Qwen4ExpTextTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.norm_topk_prob = config.norm_topk_prob
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))

    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)  # (seq_len, num_experts)
        router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)  # (seq_len, top_k)
        if self.norm_topk_prob:
            router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        router_top_value = router_top_value.to(router_logits.dtype)
        router_scores = router_top_value
        return router_logits, router_scores, router_indices


# ======================================================================
# [MODIFIED CLASS] Qwen4ExpTextSparseMoeBlock
# Methods patched: forward
# ======================================================================


class Qwen4ExpTextSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = Qwen4ExpTextTopKRouter(config)
        self.experts = Qwen4ExpTextExperts(config)
        self.shared_expert = Qwen4ExpTextMLP(config, intermediate_size=config.shared_expert_intermediate_size)
        self.shared_expert_gate = torch.nn.Linear(config.hidden_size, 1, bias=False)

    # ================================================================
    # Patch: Qwen4ExpTextSparseMoeBlock.forward (MoE router replay)
    # 1. When an RL framework has installed a
    # replay manager via ``set_active_replay``, the manager may substitute
    # ``selected_experts`` with previously recorded target indices. The
    # manager's sole responsibility is choosing indices; all model-specific
    # post-topk weight math (softmax recompute, gather, renorm, dtype cast)
    # is replicated here so the cross-framework controller stays
    # model-agnostic.
    # ================================================================
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Replay expert indices while preserving native top-k weighting and local expert ops."""
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_reshaped = hidden_states.view(-1, hidden_dim)
        shared_expert_output = self.shared_expert(hidden_states_reshaped)
        router_logits, routing_weights, selected_experts = self.gate(hidden_states_reshaped)
        # --- Patch.1: Recompute weights for replayed indices from raw router logits. ---
        # Match the native router's optional normalization and output dtype.
        if get_active_replay() is not None:
            target_dtype = routing_weights.dtype
            routing_scores = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
            selected_experts = maybe_replay_indices(self.gate, routing_scores, selected_experts)
            routing_weights = routing_scores.gather(1, selected_experts)
            if self.gate.norm_topk_prob:
                routing_weights = routing_weights / routing_weights.sum(-1, keepdim=True)
            routing_weights = routing_weights.to(target_dtype)
        # --- Patch.1 ---
        expert_output = self.experts(hidden_states_reshaped, selected_experts, routing_weights)

        shared_expert_output = F.sigmoid(self.shared_expert_gate(hidden_states_reshaped)) * shared_expert_output

        expert_output = expert_output + shared_expert_output
        expert_output = expert_output.reshape(batch_size, sequence_length, hidden_dim)
        return expert_output


# ======================================================================
# [MODIFIED CLASS] Qwen4ExpTextGatedResidual
# Methods patched: __init__
# ======================================================================


class Qwen4ExpTextGatedResidual(nn.Module):
    def __init__(self, config, use_combine: bool = True):
        nn.Module.__init__(self)
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        hc_hidden_size = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4ExpTextRMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps, config=config
        )
        self.input_mix_weight_down = nn.Linear(hc_hidden_size, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, hc_hidden_size, bias=False)
        self.block_inject_weight = nn.Linear(hc_hidden_size, self.hc_count, bias=False) if use_combine else None

    def forward(
        self, hyper_input: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if hyper_input.shape[-1] != self.hc_count * self.hidden_size:
            raise ValueError(
                f"Expected {self.hc_count * self.hidden_size} hyper-connection features, got {hyper_input.shape[-1]}."
            )
        hyper_input_normed = self.hc_norm(hyper_input)
        input_mix_weight = F.silu(self.input_mix_weight_down(hyper_input_normed) / self.hc_count)
        input_mix_weight = torch.sigmoid(self.input_mix_weight_up(input_mix_weight))
        input_mix_weight = input_mix_weight.unflatten(-1, (self.hc_count, self.hidden_size))
        mixed_input = (input_mix_weight * hyper_input_normed.unflatten(-1, (self.hc_count, self.hidden_size))).mean(
            dim=-2
        )
        if self.block_inject_weight is None:
            return mixed_input
        injection_weights = 2 * torch.sigmoid(self.block_inject_weight(hyper_input_normed) / self.hc_count)
        return mixed_input, hyper_input, injection_weights


_MASK64 = (1 << 64) - 1

_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15

_SPLITMIX_M1 = 0xBF58476D1CE4E5B9

_SPLITMIX_M2 = 0x94D049BB133111EB

_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(unigram_vocab_size, ngram_size, ple_layer_index, seed: int) -> torch.Tensor:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return torch.tensor(multipliers, dtype=torch.long)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


# ======================================================================
# [PATCHED CLASS] Qwen4ExpTextNGramEmbedding
# Original class replaced with: PatchedQwen4ExpTextNGramEmbedding
# Reason: Use checkpoint-native row-sharded PLE tables with distributed lookup
# ======================================================================
class Qwen4ExpTextNGramEmbedding(nn.Module):
    def __init__(self, config, embedding_dim: int, layer_idx: int, ple_layer_index: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = config.vocab_size
        self.ngram_vocab_size_base = config.ngram_vocab_size_base
        head_dim_per_ngram = embedding_dim // self.ngram_heads
        self.seed = config.seed
        self.eos_token_id = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id

        self.head_vocab_sizes = []
        self.head_offsets = []
        self.total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(self.ngram_vocab_size_base - 1, global_head_idx + 1)
            self.head_vocab_sizes.append(size)
            self.head_offsets.append(self.total_vocab_size)
            self.total_vocab_size += size

        self.layer_multipliers = nn.Buffer(
            _build_layer_multipliers(self.unigram_vocab_size, self.ngram_size, self.ple_layer_index, self.seed)
        )
        self.ngram_heads_vocab_sizes = nn.Buffer(torch.tensor(self.head_vocab_sizes, dtype=torch.long))
        self.ngram_heads_offsets = nn.Buffer(torch.tensor(self.head_offsets, dtype=torch.long))

        # --- Patch.1 / Patch.2: Add VeOmni n-gram embedding and metadata handling. ---
        vocab_divisor = config.make_ngram_vocab_size_divisible_by
        padded_vocab_size = math.ceil(self.total_vocab_size / vocab_divisor) * vocab_divisor
        if padded_vocab_size % config.split_ngram_parts != 0:
            raise ValueError(
                "Qwen4-Exp PLE padded vocabulary must divide evenly across split_ngram_parts; "
                f"got padded_vocab_size={padded_vocab_size}, split_ngram_parts={config.split_ngram_parts}."
            )
        self.split_ngram_parts = config.split_ngram_parts
        self.rows_per_checkpoint_shard = padded_vocab_size // self.split_ngram_parts
        self.padded_rows_per_shard = math.ceil(self.rows_per_checkpoint_shard / vocab_divisor) * vocab_divisor
        self.ngram_embedding = nn.ModuleDict(
            {
                f"shard_{shard_idx}": nn.Embedding(
                    self.padded_rows_per_shard,
                    head_dim_per_ngram,
                    dtype=torch.float32,
                )
                for shard_idx in range(self.split_ngram_parts)
            }
        )
        # --- Patch.1 / Patch.2 ---

    def _shift_right_ignore_eos(self, token_ids: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return token_ids
        batch_size, seq_len = token_ids.shape
        positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
        eos_positions = torch.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat([eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]], dim=1)
        segment_start = previous_eos + 1
        position_in_segment = positions.unsqueeze(0) - segment_start
        source_positions = positions - shift
        gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
        shifted = token_ids.gather(dim=1, index=gather_positions)
        valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    def _lookup_local_rows(
        self,
        shard_ids: torch.Tensor,
        row_ids: torch.Tensor,
        output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        first_embedding = self.ngram_embedding["shard_0"]
        first_weight = first_embedding.weight
        if hasattr(first_weight, "to_local"):
            first_weight = first_weight.to_local()
        output = first_weight.new_zeros(
            (shard_ids.numel(), first_weight.shape[1]),
            dtype=output_dtype or first_weight.dtype,
        )
        if shard_ids.numel() == 0:
            if first_weight.requires_grad and first_weight.numel() > 0:
                # Keep a zero-valued autograd edge on trainable owners that receive no
                # routed requests so distributed all-to-all backward never deadlocks.
                output = output + (first_weight.reshape(-1)[0] * 0).to(output.dtype)
            return output
        # --- Patch.7: Sort once and take a single host sync for the per-shard
        # split sizes. The previous ``torch.where(shard_ids == shard_idx)[0]``
        # nonzero-synced the match count to the host once per shard per lookup,
        # serialising the host against the device on the PLE hot path. ---
        order = torch.argsort(shard_ids, stable=True)
        shard_counts = torch.bincount(shard_ids, minlength=len(self.ngram_embedding)).tolist()
        shard_start = 0
        for embedding, shard_count in zip(self.ngram_embedding.values(), shard_counts, strict=True):
            shard_end = shard_start + shard_count
            if shard_end > shard_start:
                positions = order[shard_start:shard_end]
                weight = embedding.weight
                if hasattr(weight, "to_local"):
                    weight = weight.to_local()
                values = nn.functional.embedding(row_ids[positions], weight).to(output.dtype)
                output = output.index_copy(0, positions, values)
            shard_start = shard_end
        # --- Patch.7 ---
        return output

    def _distributed_lookup(
        self,
        shard_ids: torch.Tensor,
        row_ids: torch.Tensor,
        output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        parallel_state = get_parallel_state()
        ple_size = parallel_state.extra_parallel_sizes.get("ple", 1)
        if ple_size == 1:
            return self._lookup_local_rows(shard_ids, row_ids, output_dtype=output_dtype)

        # --- Patch.3: Apply VeOmni PLE input preprocessing. ---
        first_embedding = self.ngram_embedding["shard_0"]
        first_weight = first_embedding.weight
        persistent_2d = hasattr(first_weight, "placements") and len(first_weight.placements) == 2
        if persistent_2d:
            ple_mesh = parallel_state.extra_parallel_fsdp_device_mesh["ple"]
            ple_fsdp_size = ple_mesh.size(0)
            group = parallel_state.extra_parallel_flat_group("ple")
            group_size = ple_size * ple_fsdp_size
        else:
            # Compatibility path for an old row-only plan whose local row
            # partition is still managed by FSDP2.
            ple_fsdp_size = 1
            group = parallel_state.extra_parallel_group("ple")
            group_size = ple_size

        if not dist.is_initialized() or dist.get_world_size(group) != group_size:
            raise RuntimeError("Qwen4-Exp PLE parallel lookup requires an initialized 'ple' process group.")
        local_rows = self.padded_rows_per_shard // ple_size
        local_weight = first_weight.to_local() if persistent_2d else first_weight
        expected_local_cols = first_embedding.embedding_dim // ple_fsdp_size
        if tuple(local_weight.shape) != (local_rows, expected_local_cols):
            raise RuntimeError(
                "Qwen4-Exp PLE parameters do not have the expected local row/column shard; "
                f"got {tuple(local_weight.shape)}, expected {(local_rows, expected_local_cols)}."
            )

        owners = torch.div(row_ids, local_rows, rounding_mode="floor")
        local_row_ids = row_ids - owners * local_rows
        if persistent_2d:
            # Each logical request needs one slice from every column owner.
            # Repetition order is [request0-col0..F, request1-col0..F, ...],
            # which lets the inverse permutation reconstruct [K, F, E/F].
            col_owners = torch.arange(ple_fsdp_size, device=row_ids.device).repeat(row_ids.numel())
            routed_owners = owners.repeat_interleave(ple_fsdp_size)
            routed_shard_ids = shard_ids.repeat_interleave(ple_fsdp_size)
            routed_local_row_ids = local_row_ids.repeat_interleave(ple_fsdp_size)
            rank_table = row_ids.new_tensor(parallel_state.extra_parallel_2d_rank_table("ple"))
            destinations = rank_table[col_owners, routed_owners]
        else:
            destinations = owners
            routed_shard_ids = shard_ids
            routed_local_row_ids = local_row_ids

        order = torch.argsort(destinations)
        send_counts_tensor = torch.bincount(destinations, minlength=group_size).to(dtype=torch.int64)
        recv_counts_tensor = torch.empty_like(send_counts_tensor)
        dist.all_to_all_single(recv_counts_tensor, send_counts_tensor, group=group)
        send_counts = send_counts_tensor.tolist()
        recv_counts = recv_counts_tensor.tolist()

        requests = torch.stack((routed_shard_ids[order], routed_local_row_ids[order]), dim=-1)
        received_requests = requests.new_empty((sum(recv_counts), 2))
        dist.all_to_all_single(
            received_requests,
            requests,
            output_split_sizes=recv_counts,
            input_split_sizes=send_counts,
            group=group,
        )
        # --- Patch.5: Use the VeOmni PLE lookup path. ---
        local_output = self._lookup_local_rows(
            received_requests[:, 0],
            received_requests[:, 1],
            output_dtype=output_dtype,
        )
        # --- Patch.5 ---
        returned_output = all_to_all(group, local_output, send_counts, recv_counts)

        inverse_order = torch.empty_like(order)
        inverse_order[order] = torch.arange(order.numel(), device=order.device)
        returned_output = returned_output[inverse_order]
        if persistent_2d:
            # FSDP2 ignores PLE weights, so its reduce-scatter no longer
            # averages their gradients. Every source rank's contribution is
            # routed to the unique 2D owner; average those contributions once
            # in this lookup's backward path.
            returned_output = _Qwen4ExpScaleGradient.apply(
                returned_output, float(parallel_state.extra_parallel_gradient_divide_factor("ple"))
            )
            returned_output = returned_output.view(shard_ids.numel(), ple_fsdp_size, expected_local_cols).flatten(1)
        return returned_output
        # --- Patch.3 ---

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Cache | None,
        output_dtype: torch.dtype | None = None,
        cu_seq_lens_q: torch.Tensor | None = None,
        packed_seq_lens: list[int] | tuple[int, ...] | None = None,
        packed_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del packed_seq_lens
        if cu_seq_lens_q is not None and packed_positions is None:
            parallel_state = get_parallel_state()
            sp_enabled, _, sp_rank, sp_size = _qwen4_exp_sequence_parallel_state(parallel_state)
            packed_positions = local_packed_positions(
                cu_seq_lens_q,
                input_ids.shape[0],
                input_ids.shape[1],
                sp_rank=sp_rank if sp_enabled else 0,
                sp_size=sp_size if sp_enabled else 1,
                device=input_ids.device,
            )
        if packed_positions is not None and cache is not None:
            raise NotImplementedError("Packed PLE boundaries cannot be combined with cached n-gram history.")
        input_ids = input_ids.long()
        parallel_state = get_parallel_state()
        sp_enabled, sp_group, sp_rank, sp_size = _qwen4_exp_sequence_parallel_state(parallel_state)
        if sp_enabled and cache is not None:
            raise NotImplementedError("Qwen4-Exp PLE n-gram history does not support cache state under Ulysses/CP.")
        if sp_enabled and self.context_len > 0:
            if input_ids.shape[1] < self.context_len:
                raise ValueError(
                    f"The local Ulysses/CP sequence length ({input_ids.shape[1]}) must be at least the PLE "
                    f"n-gram halo ({self.context_len})."
                )
            local_tail = input_ids[:, -self.context_len :].contiguous()
            gathered_tails = [torch.empty_like(local_tail) for _ in range(sp_size)]
            dist.all_gather(gathered_tails, local_tail, group=sp_group)
            previous_context = (
                input_ids.new_full((input_ids.shape[0], self.context_len), self.eos_token_id)
                if sp_rank == 0
                else gathered_tails[sp_rank - 1]
            )
        elif cache is not None and cache.has_previous_state(self.layer_idx, state_idx=2):
            previous_context = cache.layers[self.layer_idx].conv_states[2].clone()
        else:
            previous_context = input_ids.new_full((input_ids.shape[0], self.context_len), self.eos_token_id)
        if cache is not None:
            input_ids_to_cache = input_ids
            if not cache.has_previous_state(self.layer_idx, state_idx=2) and input_ids.shape[1] < self.context_len:
                input_ids_to_cache = torch.nn.functional.pad(
                    input_ids_to_cache, (self.context_len - input_ids.shape[1], 0), value=self.eos_token_id
                )
            _ = cache.update_conv_state(
                input_ids_to_cache, self.layer_idx, state_idx=2, conv_kernel_size=self.context_len
            )

        token_history = torch.cat([previous_context, input_ids], dim=-1)
        shifted_tokens = [self._shift_right_ignore_eos(token_history, shift) for shift in range(self.ngram_size)]
        if packed_positions is not None:
            if packed_positions.shape != input_ids.shape:
                raise ValueError("Packed PLE n-gram positions must match the local token IDs.")
            # Reset history at each packed sample boundary, including the SP
            # halo, without gathering or slicing the full global input.
            shifted_tokens = [
                torch.where(
                    packed_positions >= shift,
                    shifted[:, -input_ids.shape[1] :],
                    self.eos_token_id,
                )
                for shift, shifted in enumerate(shifted_tokens)
            ]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed_ids = shifted_tokens[0] * self.layer_multipliers[0]
            for position in range(1, ngram):
                mixed_ids = torch.bitwise_xor(mixed_ids, shifted_tokens[position] * self.layer_multipliers[position])
            head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), head_vocab_sizes.view(1, 1, -1))
            blocks.append(ngram_ids + head_offsets.view(1, 1, -1))

        ngram_ids = torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]
        original_shape = ngram_ids.shape
        flat_ids = ngram_ids.reshape(-1)
        shard_ids = torch.div(flat_ids, self.rows_per_checkpoint_shard, rounding_mode="floor")
        row_ids = torch.remainder(flat_ids, self.rows_per_checkpoint_shard)
        # --- Patch.5: Load distributed PLE rows through the VeOmni lookup path. ---
        embeddings = self._distributed_lookup(shard_ids, row_ids, output_dtype=output_dtype)
        # --- Patch.5 ---
        return embeddings.view(*original_shape, -1).flatten(-2)


# ======================================================================
# [MODIFIED CLASS] Qwen4ExpTextPLELayer
# Methods patched: __init__, _short_conv, forward
# ======================================================================


class Qwen4ExpTextPLELayer(nn.Module):
    """Inject hashed n-gram features into every hyper-connection stream.

    PLE projects each token's concatenated n-gram embedding to a shared value and one key per residual stream. The
    normalized stream activations gate those values, then a dilated depthwise convolution adds local lexical context.
    The returned tensor has shape `(batch_size, sequence_length, hc_count * hidden_size)`.
    """

    def __init__(self, config, layer_idx: int, ple_layer_index: int):
        nn.Module.__init__(self)
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        ple_embed_dim = config.ple_embed_dim
        hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4ExpTextNGramEmbedding(config, ple_embed_dim, layer_idx, ple_layer_index)
        conv_kernel_size = config.ple_conv_kernel_size
        conv_dilation = config.ngram_size
        self.short_conv_state_len = (conv_kernel_size - 1) * conv_dilation
        self.key_proj = nn.Linear(ple_embed_dim, hc_hidden_size, bias=False)
        self.value_proj = nn.Linear(ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = Qwen4ExpTextRMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps, config=config
        )
        self.norm_query = Qwen4ExpTextRMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps, config=config
        )
        self.norm_conv = Qwen4ExpTextRMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps, config=config
        )
        self.conv1d = nn.Conv1d(
            hc_hidden_size,
            hc_hidden_size,
            kernel_size=conv_kernel_size,
            groups=hc_hidden_size,
            dilation=conv_dilation,
            bias=False,
        )

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def _short_conv(
        self,
        hidden_states: torch.Tensor,
        cache: Cache | None,
        cu_seq_lens_q: torch.Tensor | None = None,
        packed_seq_lens: list[int] | tuple[int, ...] | None = None,
        packed_positions: torch.Tensor | None = None,
        packed_boundary_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parallel_state = get_parallel_state()
        sp_enabled, sp_group, sp_rank, sp_size = _qwen4_exp_sequence_parallel_state(parallel_state)
        if cu_seq_lens_q is not None and packed_positions is None:
            packed_positions = local_packed_positions(
                cu_seq_lens_q,
                hidden_states.shape[0],
                hidden_states.shape[1],
                sp_rank=sp_rank if sp_enabled else 0,
                sp_size=sp_size if sp_enabled else 1,
                device=hidden_states.device,
            )
            packed_boundary_indices = local_packed_boundary_indices(
                cu_seq_lens_q,
                hidden_states.shape[0],
                hidden_states.shape[1],
                self.short_conv_state_len,
                sp_rank=sp_rank if sp_enabled else 0,
                sp_size=sp_size if sp_enabled else 1,
                device=hidden_states.device,
                packed_seq_lens=packed_seq_lens,
            )
        if packed_positions is not None and cache is not None:
            raise NotImplementedError("Packed PLE boundaries cannot be combined with cached convolution state.")
        if (packed_positions is None) != (packed_boundary_indices is None):
            raise ValueError("Packed PLE positions and boundary indices must be provided together.")
        if not sp_enabled:
            seq_len = hidden_states.shape[1]
            hidden_states = hidden_states.transpose(1, 2)
            if cache is not None:
                hidden_states = cache.update_conv_state(
                    hidden_states, self.layer_idx, state_idx=1, conv_kernel_size=self.short_conv_state_len
                )
            hidden_states = F.pad(hidden_states, (self.short_conv_state_len, 0))
            hidden_states = hidden_states[..., -(self.short_conv_state_len + seq_len) :]
            conv_output = self.conv1d(hidden_states)
            if packed_positions is not None:
                conv_output = correct_packed_ple_convolution(
                    hidden_states, conv_output, self.conv1d, packed_positions, packed_boundary_indices
                )
            return F.silu(conv_output).transpose(1, 2)

        if cache is not None:
            raise NotImplementedError(
                "Qwen4-Exp PLE dilated convolution does not support cache state under Ulysses/CP."
            )
        # --- Patch.1: Add a differentiable left halo for the dilated depthwise convolution ---
        halo_length = self.short_conv_state_len
        if halo_length == 0:
            return F.silu(self.conv1d(hidden_states.transpose(1, 2))).transpose(1, 2)
        if hidden_states.shape[1] < halo_length:
            raise ValueError(
                f"The local Ulysses/CP sequence length ({hidden_states.shape[1]}) must be at least the PLE "
                f"convolution halo ({halo_length})."
            )

        local_tail = hidden_states[:, -halo_length:, :].contiguous()
        gathered_tails = gather_outputs(
            local_tail,
            gather_dim=1,
            group=sp_group,
        )
        # --- Patch.1 ---
        # --- Patch.2: Keep the original cache/padding path unchanged when Ulysses/CP is disabled. ---
        if sp_rank == 0:
            left_halo = gathered_tails[:, :halo_length, :] * 0
        else:
            start = (sp_rank - 1) * halo_length
            left_halo = gathered_tails[:, start : start + halo_length, :]
        # --- Patch.2 ---
        conv_input = torch.cat((left_halo, hidden_states), dim=1).transpose(1, 2)
        conv_output = self.conv1d(conv_input)
        if packed_positions is not None:
            conv_output = correct_packed_ple_convolution(
                conv_input, conv_output, self.conv1d, packed_positions, packed_boundary_indices
            )
        return F.silu(conv_output).transpose(1, 2)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None,
        cache: Cache | None,
        conv_mask: torch.Tensor | None = None,
        cu_seq_lens_q: torch.Tensor | None = None,
        packed_seq_lens: list[int] | tuple[int, ...] | None = None,
        packed_positions: torch.Tensor | None = None,
        packed_boundary_indices: torch.Tensor | None = None,
        ple_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if packed_positions is not None and cache is not None:
            raise NotImplementedError("Packed PLE boundaries cannot be combined with cached PLE state.")
        if cache is not None:
            ple_sources = getattr(cache, "_qwen4_ple_sources", None)
            if ple_sources is None:
                ple_sources = {}
                cache._qwen4_ple_sources = ple_sources
            source_mode = "external" if ple_embeddings is not None else "internal"
            prev_mode = ple_sources.get(self.layer_idx)
            if prev_mode is not None and prev_mode != source_mode:
                raise ValueError(
                    f"Qwen4-Exp PLE layer {self.layer_idx} cannot switch between {prev_mode!r} and {source_mode!r} "
                    "PLE sources on the same cache without stale n-gram history."
                )
            ple_sources[self.layer_idx] = source_mode
        # --- Patch.1: Run the PLE layer with VeOmni sequence-parallel handling. ---
        # Keep FP32 PLE master weights while casting sparse lookup results to the
        # activation dtype before the result all-to-all and downstream projections.
        if ple_embeddings is not None:
            embeddings = ple_embeddings.to(dtype=hidden_states.dtype)
        else:
            embeddings = self.ple_embedding(
                input_ids,
                cache,
                output_dtype=hidden_states.dtype,
                cu_seq_lens_q=cu_seq_lens_q,
                packed_seq_lens=packed_seq_lens,
                packed_positions=packed_positions,
            )
        # --- Patch.1 ---
        key_normed = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
        value = self.value_proj(embeddings)
        query_normed = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
        gated_value_normed = self.norm_conv(gated_value.flatten(-2))
        gated_value = gated_value.flatten(-2)
        if conv_mask is not None:
            gated_value = apply_mask_to_padding_states(gated_value, conv_mask)
            gated_value_normed = apply_mask_to_padding_states(gated_value_normed, conv_mask)
        output = gated_value + self._short_conv(
            gated_value_normed,
            cache,
            cu_seq_lens_q=cu_seq_lens_q,
            packed_seq_lens=packed_seq_lens,
            packed_positions=packed_positions,
            packed_boundary_indices=packed_boundary_indices,
        )
        return output


# ======================================================================
# [MODIFIED CLASS] Qwen4ExpTextDecoderLayer
# Methods patched: forward
# ======================================================================


class Qwen4ExpTextDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen4ExpTextConfig, layer_idx: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4ExpTextGatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = Qwen4ExpTextAttention(config, layer_idx)
        self.mlp = Qwen4ExpTextSparseMoeBlock(config)
        # CODEPATH: @ArthurZucker fix flagging for no reason here
        ple_layer_index = config.ple_layer_ids.index(layer_idx + 1) if layer_idx + 1 in config.ple_layer_ids else None
        self.ple = Qwen4ExpTextPLELayer(config, layer_idx, ple_layer_index) if ple_layer_index is not None else None
        self.attn_hyper_connection = Qwen4ExpTextGatedResidual(config)
        self.mlp_hyper_connection = Qwen4ExpTextGatedResidual(config)

    # Patch: Qwen4ExpTextDecoderLayer.forward
    # 1. Thread the collator's packed boundaries into the PLE token mixers, so
    #    the PLE n-gram history and short convolution reset state at every packed
    #    boundary instead of leaking context across segments (upstream
    #    DecoderLayer.forward never forwards cu_seq_lens_q to self.ple).
    # 2. Forward the host-side packed lengths exported once per forward alongside
    #    the device tensor, so the PLE mixers reuse them instead of re-deriving
    #    them (GPU->CPU sync) from the on-device cu_seq_lens_q.
    # ================================================================
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        conv_mask: torch.Tensor | None = None,
        cache: Cache | None = None,
        ple_input_ids: torch.LongTensor | None = None,
        cu_seq_lens_q: torch.Tensor | None = None,
        packed_seq_lens: list[int] | tuple[int, ...] | None = None,
        ple_packed_positions: torch.Tensor | None = None,
        ple_packed_boundary_indices: torch.Tensor | None = None,
        qsa_metadata: PreparedQSAMetadata | None = None,
        ple_embeddings: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.FloatTensor:
        # --- Patch.1: Thread the packed boundaries into the PLE token mixers. ---
        # A cached forward with one segment is ordinary decode/prefill, not a
        # packed batch. Keep the cache path's implicit history while retaining
        # cu_seq_lens_q for the attention layers below.
        cached_single_segment = cache is not None and packed_seq_lens is not None and len(packed_seq_lens) == 1
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(
                hidden_states,
                ple_input_ids,
                cache,
                conv_mask=conv_mask,
                cu_seq_lens_q=None if cached_single_segment else cu_seq_lens_q,
                packed_seq_lens=packed_seq_lens,
                packed_positions=ple_packed_positions,
                packed_boundary_indices=ple_packed_boundary_indices,
                ple_embeddings=ple_embeddings,
            )
        # --- Patch.1 ---

        hidden_states, hyper_input, injection_weights = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(
                hidden_states,
                cache=cache,
                attention_mask=conv_mask,
                cu_seq_lens_q=None if cached_single_segment else cu_seq_lens_q,
                packed_seq_lens=None if cached_single_segment else packed_seq_lens,
                **kwargs,
            )
        else:
            hidden_states, _ = self.self_attn(
                hidden_states,
                position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                cu_seq_lens_q=cu_seq_lens_q,
                packed_seq_lens=packed_seq_lens,
                qsa_metadata=qsa_metadata,
                **kwargs,
            )

        injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        hidden_states = hyper_input + injection.flatten(-2)

        hidden_states, hyper_input, injection_weights = self.mlp_hyper_connection(hidden_states)
        hidden_states = self.mlp(hidden_states)

        injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        hidden_states = hyper_input + injection.flatten(-2)
        return hidden_states


@auto_docstring
class Qwen4ExpPreTrainedModel(PreTrainedModel):
    config: Qwen4ExpConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = None  # will be set on text and vision separately
    _skip_keys_device_placement = ["cache"]
    _supports_flash_attn = False  # flash-mla kernels need a bit more work in the way we enable them!
    _supports_sdpa = True
    _keys_to_ignore_on_load_unexpected = [r"^mtp.*"]
    _can_record_outputs = None  # will be set on text and vision separately
    _is_stateful = True
    _can_compile_fullgraph = True
    _supports_flex_attn = False
    # This embedding is so big (~95 GiB) that on most hardware setups, we must completely skip it from the `device_map` as otherwise
    # it will lead to full model offloading, and memory OOM as accelerate tries to put cpu-offloaded params back on accelerator
    # during forward. Note that if it fits on accelerator (e.g. huge B200 gpus), then it will not be skipped, and will be put on device
    _no_placement_params = ["ple.ple_embedding.ngram_embedding.weight"]

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Qwen4ExpTextGatedDeltaNet):
            init.ones_(module.dt_bias)
            # Lower bound kept away from 0 so log(A) never becomes -inf
            init.copy_(
                module.A_log,
                torch.empty(module.num_v_heads, device=module.A_log.device).uniform_(0.01, 16).log_(),
            )
        # We initialize with 0s to be 1 centered as the RMSNorm here does (1 + weight)
        elif isinstance(module, Qwen4ExpTextRMSNorm):
            init.zeros_(module.weight)
        elif isinstance(module, Qwen4ExpTextExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=self.config.initializer_range)
            init.normal_(module.down_proj, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, Qwen4ExpTextSparseMoeBlock):
            init.normal_(module.gate.weight, mean=0.0, std=self.config.initializer_range)
        elif module.__class__.__name__ == "Qwen4ExpVisionRotaryEmbedding":
            inv_freq = 1.0 / (module.theta ** (torch.arange(0, module.dim, 2, dtype=torch.float) / module.dim))
            init.copy_(module.inv_freq, inv_freq)
        if isinstance(module, Qwen4ExpTextNGramEmbedding):
            init.copy_(
                module.layer_multipliers,
                _build_layer_multipliers(
                    module.unigram_vocab_size, module.ngram_size, module.ple_layer_index, module.seed
                ),
            )
            init.copy_(module.ngram_heads_vocab_sizes, torch.tensor(module.head_vocab_sizes, dtype=torch.long))
            init.copy_(module.ngram_heads_offsets, torch.tensor(module.head_offsets, dtype=torch.long))
        elif isinstance(module, Qwen4ExpTextPLELayer):
            init.zeros_(module.conv1d.weight)


@auto_docstring
@dataclass
class Qwen4ExpModelOutputWithPast(BaseModelOutputWithPast):
    r"""
    rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
        The rope index difference between sequence length and multimodal rope.
        The attribute is deprecated and will be removed in v5.20, use `model.base_model.rope_deltas` instead.
    pre_mixer_hidden_states (`torch.FloatTensor` of shape `(batch_size, sequence_length, hc_count * hidden_size)`, *optional*):
        Multi-stream hyper-connection hidden states right before `hyper_connection_mixer`, populated only when
        `return_pre_mixer_hidden_states=True`.
    """

    rope_deltas: torch.LongTensor | None = None
    router_logits: tuple[torch.FloatTensor] | None = None
    pre_mixer_hidden_states: torch.FloatTensor | None = None


# ======================================================================
# [MODIFIED CLASS] Qwen4ExpTextModel
# Methods patched: reverse_embedding, forward
# ======================================================================


@auto_docstring
class Qwen4ExpTextModel(Qwen4ExpPreTrainedModel):
    config: Qwen4ExpTextConfig
    _no_split_modules = ["Qwen4ExpTextDecoderLayer"]
    _can_record_outputs = {
        "router_logits": OutputRecorder(Qwen4ExpTextTopKRouter, index=0),
        "attentions": Qwen4ExpTextAttention,
        "hidden_states": Qwen4ExpTextDecoderLayer,
    }

    def __init__(self, config: Qwen4ExpTextConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [Qwen4ExpTextDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.rotary_emb = Qwen4ExpTextRotaryEmbedding(config=config)
        self.hyper_connection_mixer = Qwen4ExpTextGatedResidual(config, use_combine=False)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        ple_input_ids: torch.Tensor | None = None,
        ple_embeddings_by_layer: dict[int, torch.Tensor] | None = None,
        return_pre_mixer_hidden_states: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        r"""
        ple_input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Original token ids used by Per-Layer Embedding (PLE). This is only needed when PLE is enabled and
            `inputs_embeds` are passed instead of `input_ids`.
        ple_embeddings_by_layer (`dict[int, torch.Tensor]`, *optional*):
            Pre-computed PLE n-gram embeddings keyed by 0-indexed decoder layer id. When supplied for every
            configured PLE layer, skips internal `ple_embedding` lookup and `reverse_embedding`.
        return_pre_mixer_hidden_states (`bool`, *optional*, defaults to `False`):
            Whether to also return the 4-stream hyper-connection hidden states before `hyper_connection_mixer`.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        # --- Patch.1: Prepare VeOmni inputs and sequence-parallel metadata. ---
        # Defer the quadratic QSA mask to the attention backend while retaining
        # sequence-local M-RoPE embeddings under Ulysses/CP.
        parallel_state = get_parallel_state()
        sp_enabled, sp_group, sp_rank, sp_size = _qwen4_exp_sequence_parallel_state(parallel_state)
        if sp_enabled and (use_cache or cache is not None):
            raise NotImplementedError("Qwen4-Exp does not support cache prefill or decode under Ulysses/CP.")
        # --- Patch.1 ---
        # --- Patch.5: Export host-side packed lengths once per forward. ---
        # The trainer moves cu_seq_lens_q onto the device, so every layer deriving
        # the segment lengths from it would sync GPU->CPU once per layer. Pop the
        # list exported by the top-level VLM forward, or derive it here exactly
        # once for direct TextModel callers (external inference, unit tests).
        packed_seq_lens = kwargs.pop("packed_seq_lens", None)
        cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
        if cu_seq_lens_q is not None and packed_seq_lens is None:
            sequence_length = inputs_embeds.shape[1] * sp_size if sp_enabled else inputs_embeds.shape[1]
            packed_seq_lens = _qwen4_exp_validate_packed_seq_lens(
                cu_seq_lens_q.diff().tolist(), inputs_embeds.shape[0], sequence_length
            )
        cache_active = bool(use_cache or cache is not None)
        cached_single_segment = cache_active and packed_seq_lens is not None and len(packed_seq_lens) == 1
        has_qsa_layers = any(
            layer_type != "linear_attention" for layer_type in getattr(self.config, "layer_types", ())
        )
        multi_segment_packed = (packed_seq_lens is not None and len(packed_seq_lens) > 1) or (
            cu_seq_lens_q is not None and cu_seq_lens_q.numel() > 2
        )
        if cache_active and has_qsa_layers and multi_segment_packed:
            raise NotImplementedError(
                "Qwen4-Exp compact QSA does not support packed multi-segment inputs with a KV/indexer cache."
            )
        if cache_active and self.config.ple_layer_ids and cu_seq_lens_q is not None and not cached_single_segment:
            raise NotImplementedError("Packed PLE boundaries cannot be combined with cached PLE state.")
        if cache is not None:
            ple_sources = getattr(cache, "_qwen4_ple_sources", None)
            if ple_sources:
                for layer_idx, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
                    if decoder_layer.ple is None:
                        continue
                    layer_ple_embeddings = (
                        ple_embeddings_by_layer.get(layer_idx) if ple_embeddings_by_layer is not None else None
                    )
                    source_mode = "external" if layer_ple_embeddings is not None else "internal"
                    prev_mode = ple_sources.get(layer_idx)
                    if prev_mode is not None and prev_mode != source_mode:
                        raise ValueError(
                            f"Qwen4-Exp PLE layer {layer_idx} cannot switch between {prev_mode!r} and {source_mode!r} "
                            "PLE sources on the same cache without stale n-gram history."
                        )
        # --- Patch.5 ---
        # CODEPATH: @ArthurZucker fix flagging for no reason here
        external_ple_complete = ple_embeddings_by_layer is not None and all(
            (layer_id - 1) in ple_embeddings_by_layer for layer_id in (self.config.ple_layer_ids or ())
        )
        if self.config.ple_layer_ids and not external_ple_complete and ple_input_ids is None:
            # If we do not have input_ids but have ple, we need to revert the embeddings to find back the ids
            ple_input_ids = input_ids if input_ids is not None else self.reverse_embedding(inputs_embeds)

        # Packed PLE metadata is rank-local and independent of the decoder layer.
        # Build it once here so PLE token mixers never rediscover boundaries or
        # materialize a global segment x reach window on every layer.
        ple_packed_positions = None
        ple_packed_boundary_indices = None
        if self.config.ple_layer_ids and cu_seq_lens_q is not None and not cached_single_segment:
            ple_reach = (self.config.ple_conv_kernel_size - 1) * self.config.ngram_size
            ple_packed_positions = local_packed_positions(
                cu_seq_lens_q,
                inputs_embeds.shape[0],
                inputs_embeds.shape[1],
                sp_rank=sp_rank if sp_enabled else 0,
                sp_size=sp_size if sp_enabled else 1,
                device=inputs_embeds.device,
            )
            ple_packed_boundary_indices = local_packed_boundary_indices(
                cu_seq_lens_q,
                inputs_embeds.shape[0],
                inputs_embeds.shape[1],
                ple_reach,
                sp_rank=sp_rank if sp_enabled else 0,
                sp_size=sp_size if sp_enabled else 1,
                device=inputs_embeds.device,
                packed_seq_lens=packed_seq_lens,
            )

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        if position_ids is None:
            # --- Patch.2: Pass the VeOmni attention mask contract to decoder layers. ---
            if sp_enabled:
                raise ValueError("Qwen4-Exp Ulysses/CP requires collator-provided sequence-local position_ids.")
            # --- Patch.2 ---
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        elif position_ids.shape[0] == 1:
            text_position_ids = position_ids[0]
            position_ids = position_ids.expand(3, -1, -1)
        else:
            text_position_ids = None

        # --- Patch.3: Preserve the VeOmni sequence-parallel decoder layout. ---
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            if sp_enabled:
                mask_seq_len = inputs_embeds.shape[1] * sp_size
                mask_inputs = inputs_embeds.new_empty((inputs_embeds.shape[0], mask_seq_len, 1))
            else:
                mask_inputs = inputs_embeds
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": mask_inputs,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": text_position_ids,
                "allow_is_causal_skip": False,
            }
            causal_mask_mapping = {
                "indexed_attention": None,
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }
        # --- Patch.3 ---

        conv_mask = causal_mask_mapping.get("linear_attention")
        # --- Patch.4: Run the patched decoder layers and restore the output layout. ---
        if sp_enabled:
            if conv_mask is not None:
                conv_mask = slice_input_tensor(
                    conv_mask,
                    dim=-1,
                    padding=False,
                    group=sp_group,
                )
        # --- Patch.4 ---

        # CODEPATH: @ArthurZucker fix flagging for no reason here
        if self.config.ple_layer_ids and ple_input_ids is not None and conv_mask is not None:
            eos_token_id = self.config.eos_token_id
            eos_token_id = eos_token_id[0] if isinstance(eos_token_id, list) else eos_token_id
            ple_input_ids = torch.where(conv_mask.bool(), ple_input_ids, eos_token_id)

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        hidden_states = hidden_states.repeat(1, 1, self.config.hc_count)

        # Integer metadata is independent of layer weights and hidden-state values.
        # Keep it local to this forward so checkpoint recomputation can reuse it,
        # without retaining device tensors in the cross-batch host cache.
        qsa_metadata = None
        if not cache_active and any(
            layer_type in ("full_attention", "qwen_sparse_attention", "indexed_attention")
            for layer_type in getattr(self.config, "layer_types", ())
        ):
            qsa_metadata = prepare_qsa_metadata(
                inputs_embeds.shape[0],
                inputs_embeds.shape[1],
                self.config.indexer_compress_ratio,
                sp_rank,
                sp_size,
                inputs_embeds.device,
                cu_seq_lens_q,
                packed_seq_lens,
            )

        # --- Patch.4: Run the patched decoder layers and restore the output layout. ---
        for layer_idx, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            layer_ple_embeddings = (
                ple_embeddings_by_layer.get(layer_idx) if ple_embeddings_by_layer is not None else None
            )
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                # --- Patch.1: Disable the upstream attention mask for local decoder input. ---
                attention_mask=None,
                # --- Patch.1 ---
                conv_mask=conv_mask,
                cache=cache,
                ple_input_ids=ple_input_ids,
                packed_seq_lens=packed_seq_lens,
                ple_packed_positions=ple_packed_positions,
                ple_packed_boundary_indices=ple_packed_boundary_indices,
                qsa_metadata=qsa_metadata,
                ple_embeddings=layer_ple_embeddings,
                **kwargs,
            )
        # --- Patch.4 ---

        pre_mixer_hidden_states = hidden_states if return_pre_mixer_hidden_states else None
        hidden_states = self.hyper_connection_mixer(hidden_states)

        if return_pre_mixer_hidden_states:
            return Qwen4ExpModelOutputWithPast(
                last_hidden_state=hidden_states,
                cache=cache,
                pre_mixer_hidden_states=pre_mixer_hidden_states,
            )
        return Qwen4ExpModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache,
        )

    def reverse_embedding(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            input_ids = (
                (inputs_embeds[:, :, None, :] == self.embed_tokens.weight[None, None, :, :]).all(dim=3).nonzero()[:, 2]
            )
            try:
                input_ids = input_ids.view(inputs_embeds.shape[:2])
            except RuntimeError:
                # --- Patch.1 ---
                # Preserve the upstream recovery path while making exception chaining
                # explicit so generated code passes the repository's B904 lint gate.
                raise RuntimeError(
                    "It seems like you tried to call `forward` from `inputs_embeds` without providing `input_ids`, and "
                    "the `inputs_embeds` you provided do not exactly match the embedding weights. Since Qwen4-Exp needs "
                    "to reverse the embedding for PLE, provide exact embedding-table values or pass `ple_input_ids`."
                ) from None
                # --- Patch.1 ---
        return input_ids


def load_balancing_loss_func(
    gate_logits: torch.Tensor | tuple[torch.Tensor] | None,
    num_experts: int | None = None,
    top_k=2,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | int:
    r"""
    Computes auxiliary load balancing loss as in Switch Transformer - implemented in Pytorch.

    See Switch Transformer (https://huggingface.co/papers/2101.03961) for more details. This function implements the loss
    function presented in equations (4) - (6) of the paper. It aims at penalizing cases where the routing between
    experts is too unbalanced.

    Args:
        gate_logits:
            Logits from the `gate`, should be a tuple of model.config.num_hidden_layers tensors of
            shape [batch_size X sequence_length, num_experts].
        num_experts:
            Number of experts
        top_k:
            The number of experts to route per-token, can be also interpreted as the `top-k` routing
            parameter.
        attention_mask (`torch.Tensor`, *optional*):
            The attention_mask used in forward function
            shape [batch_size X sequence_length] if not None.

    Returns:
        The auxiliary loss.
    """
    if gate_logits is None or not isinstance(gate_logits, tuple):
        return 0

    # Accumulate assignment counts and probability sums layer by layer, normalizing at the end,
    # so peak memory stays O(seq_len * num_experts) regardless of the number of layers.
    compute_device = gate_logits[0].device
    tokens_per_expert_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
    router_prob_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
    total_rows = 0.0

    if attention_mask is not None:
        # The same flat mask applies to every layer's [batch_size * sequence_length] rows.
        flat_mask = attention_mask.reshape(-1).to(device=compute_device, dtype=torch.float32)

    for layer_gate in gate_logits:
        routing_weights = torch.nn.functional.softmax(layer_gate.to(compute_device), dim=-1)
        _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
        if attention_mask is None:
            # Count of top-k assignments per expert
            tokens_per_expert_sum = (
                tokens_per_expert_sum + torch.bincount(selected_experts.reshape(-1), minlength=num_experts).float()
            )
            # Sum of routing probabilities per expert
            router_prob_sum = router_prob_sum + routing_weights.float().sum(dim=0)
            total_rows = total_rows + routing_weights.shape[0]
        else:
            # Same reductions, weighted by the attention mask to exclude padding tokens
            tokens_per_expert_sum = tokens_per_expert_sum + torch.zeros(
                num_experts, dtype=torch.float32, device=compute_device
            ).scatter_add_(0, selected_experts.reshape(-1), flat_mask.repeat_interleave(top_k))
            router_prob_sum = router_prob_sum + (routing_weights.float() * flat_mask.unsqueeze(-1)).sum(dim=0)
            total_rows = total_rows + flat_mask.sum()

    tokens_per_expert = tokens_per_expert_sum / total_rows
    router_prob_per_expert = router_prob_sum / total_rows

    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))
    return overall_loss * num_experts


@auto_docstring
class Qwen4ExpForCausalLM(Qwen4ExpPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}
    config: Qwen4ExpTextConfig
    _keys_to_ignore_on_load_unexpected = [r"^mtp.*", r"^model.visual.*"]

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen4ExpTextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_router_logits: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeCausalLMOutputWithPast:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Example:

        ```python
        >>> from transformers import AutoTokenizer, Qwen4ExpForCausalLM

        >>> model = Qwen4ExpForCausalLM.from_pretrained("Qwen/Qwen3-Next-80B-A3B-Instruct")
        >>> tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-Next-80B-A3B-Instruct")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""

        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs: MoeModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits, labels, self.vocab_size, **kwargs)

        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(
                outputs.router_logits,
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask,
            )
            if labels is not None:
                loss += self.router_aux_loss_coef * aux_loss.to(loss.device)  # make sure to reside in the same device

        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )

    @staticmethod
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def create_masks_for_generate(
        config: PreTrainedConfig,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        cache: Cache | None,
        position_ids: torch.Tensor | None,
        **kwargs,
    ) -> dict:
        # We need to overwrite to add the `allow_is_causal_skip=False` condition
        mask_kwargs = {
            "config": config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": cache,
            "position_ids": position_ids,
            # Due to the indexer, we always want to create a mask to then simply overlay the indexer mask in each layer - otherwise
            # we may have to recreate it in each layer if it gets skipped
            "allow_is_causal_skip": False,
        }
        causal_mask_mapping = {
            "indexed_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        return causal_mask_mapping


class Qwen4ExpVisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.inv_freq = nn.Buffer(inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        return (position_ids.unsqueeze(-1) * self.inv_freq).flatten(1)


class Qwen4ExpVisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


class Qwen4ExpVisionPatchEmbed(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states


class Qwen4ExpVisionPatchMerger(nn.Module):
    def __init__(self, config: Qwen4ExpVisionConfig, use_postshuffle_norm=False) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x).view(-1, self.hidden_size)
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x


# ======================================================================
# [MODIFIED CLASS] Qwen4ExpVisionAttention
# Methods patched: forward, __init__
# ======================================================================


class Qwen4ExpVisionAttention(nn.Module):
    # [modified __init__] Bind instance-local rope and attention VeomniOps
    def __init__(self, config: Qwen4ExpVisionConfig) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1  # needed for eager attention
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5
        self.config = config
        self.attention_dropout = 0.0
        self.is_causal = False
        # Bind instance-local rope and attention VeomniOps
        self.veomni_rope = VeomniOp("rope", "full", self.config.ops_config.rotary_pos_emb_vision_implementation)
        self.veomni_attn = VeomniOp("attention", "standard", self.config.ops_config.attn_implementation)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        )
        cos, sin = position_embeddings
        query_states, key_states = self.veomni_rope(query_states, key_states, cos, sin)

        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        parallel_state = get_parallel_state()
        if not is_flash_attention_requested(self.config):
            sp_enabled, _, _, _ = _qwen4_exp_sequence_parallel_state(parallel_state)
            if sp_enabled or bool(getattr(parallel_state, "sp_enabled", False)):
                raise NotImplementedError(
                    "Qwen4-Exp vision sequence parallelism requires FlashAttention; eager and SDPA "
                    "receive local visual-token Q/K/V but global cu_seqlens and cannot segment that layout safely."
                )
        # Modification: prefer the int max_seqlen pre-computed once in
        # Qwen4ExpVisionModel.forward (Patch.5). Fall back to the original
        # GPU-side reduction so this method still works when the model forward
        # has not been patched (e.g. external callers, unit tests).
        max_seqlen = kwargs.pop("vision_max_seqlen", None)
        if max_seqlen is None:
            max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
        with use_parallel_state(_qwen4_exp_vision_parallel_state(parallel_state)):
            attn_output, _ = self.veomni_attn(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask=None,
                scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                is_causal=False,
                **kwargs,
            )

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        attn_output = self.proj(attn_output)
        return attn_output


class Qwen4ExpVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config, attn_implementation: str = "sdpa") -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen4ExpVisionAttention(config=config)
        self.mlp = Qwen4ExpVisionMLP(config=config)

    @auto_docstring
    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        r"""
        cu_seqlens (`torch.Tensor`):
            Cumulative sequence lengths used for packed variable-length attention in Flash Attention kernels.
        """
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


# ======================================================================
# [MODIFIED CLASS] Qwen4ExpVisionModel
# Methods patched: rot_pos_emb, fast_pos_embed_interpolate, forward, dummy_forward
# ======================================================================


@auto_docstring
class Qwen4ExpVisionModel(Qwen4ExpPreTrainedModel):
    config: Qwen4ExpVisionConfig
    input_modalities = ("image", "video")
    _can_record_outputs = {
        "hidden_states": Qwen4ExpVisionBlock,
        "attentions": Qwen4ExpVisionAttention,
    }
    _no_split_modules = ["Qwen4ExpVisionBlock"]

    def __init__(self, config, *inputs, **kwargs) -> None:
        super().__init__(config, *inputs, **kwargs)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen4ExpVisionPatchEmbed(
            config=config,
        )

        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        # How the (square) learned position grid is resampled to each image's grid.
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)
        self.interpolation_align_corners = True
        self.interpolation_mode = "bilinear"

        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Qwen4ExpVisionRotaryEmbedding(head_dim // 2)

        self.blocks = nn.ModuleList([Qwen4ExpVisionBlock(config) for _ in range(config.depth)])
        self.merger = Qwen4ExpVisionPatchMerger(
            config=config,
            use_postshuffle_norm=False,
        )

        self.gradient_checkpointing = False

        self.post_init()

    def rot_pos_emb(self, grid_thw) -> torch.Tensor:
        merge_size = self.spatial_merge_size

        # Modification: reuse the host-materialized grid metadata from the caller when available.
        # The upstream body always starts with `grid_thw.tolist()`, which means the patched ViT
        # forward was synchronizing the same tensor twice per call after its own
        # `grid_thw_list = grid_thw.tolist()`. Accept a Python list directly and fall back to
        # `.tolist()` only for non-patched callers that still pass the raw tensor.
        grid_thw_list = grid_thw.tolist() if torch.is_tensor(grid_thw) else grid_thw

        # transformers 5.9 dropped the legacy ``rotary_pos_emb(seqlen: int) -> (seqlen, dim//2)``
        # API in favour of ``rotary_pos_emb(position_ids: Tensor) -> position_ids * inv_freq``
        # (see ``Qwen4ExpVisionRotaryEmbedding.forward``). We now hand the full ``pos_ids``
        # tensor in directly; the upstream module's broadcast (``pos_ids * inv_freq``)
        # produces identical math to the old ``freq_table[pos_ids].flatten(1)`` lookup,
        # so the host-side caching optimization is preserved without a max_hw scan.
        device = self.rotary_pos_emb.inv_freq.device
        total_tokens = sum(t * h * w for t, h, w in grid_thw_list)
        pos_ids = torch.empty((total_tokens, 2), dtype=torch.long, device=device)

        offset = 0
        for num_frames, height, width in grid_thw_list:
            merged_h, merged_w = height // merge_size, width // merge_size

            block_rows = torch.arange(merged_h, device=device)  # block row indices
            block_cols = torch.arange(merged_w, device=device)  # block col indices
            intra_row = torch.arange(merge_size, device=device)  # intra-block row offsets
            intra_col = torch.arange(merge_size, device=device)  # intra-block col offsets

            # Compute full-resolution positions
            row_idx = block_rows[:, None, None, None] * merge_size + intra_row[None, None, :, None]
            col_idx = block_cols[None, :, None, None] * merge_size + intra_col[None, None, None, :]

            row_idx = row_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)
            col_idx = col_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)

            coords = torch.stack((row_idx, col_idx), dim=-1)

            if num_frames > 1:
                coords = coords.repeat(num_frames, 1)

            num_tokens = coords.shape[0]
            pos_ids[offset : offset + num_tokens] = coords
            offset += num_tokens

        return self.rotary_pos_emb(pos_ids)

    def fast_pos_embed_interpolate(self, grid_thw):
        """
        Efficient implementation adapted from vLLM's Qwen-VL optimization.

        Key optimizations over standard Transformers implementation:
        1. Computational Efficiency: Reduces bilinear interpolation multiplications from 4 to 1
           per patch using algebraic simplification (w11=dh*dw; w10=dh-w11; w01=dw-w11; w00=1-dh-w01).
        2. Vectorization: Uses torch.meshgrid to compute indices and weights for the entire
           grid at once, avoiding expensive Python loops.

        Original source: https://github.com/vllm-project/vllm/blob/95c0f92/vllm/model_executor/models/qwen3_vl.py#L470
        """

        num_grid_per_side = self.num_grid_per_side
        m_size = self.spatial_merge_size
        hidden_dim = self.pos_embed.embedding_dim

        outputs = []
        dtype = self.pos_embed.weight.dtype
        # Modification: iterate t/h/w as Python ints, never as 0-D GPU scalars (which would make
        # `torch.linspace(steps=h, ...)`, `combined.reshape(h // m_size, ...)` and
        # `combined.expand(t, ...)` each force an implicit `.item()` — several host-device syncs per
        # image; under `set_sync_debug_mode("warn")` this loop was the single largest source of
        # implicit syncs in the Qwen3.5-VL step). `Qwen4ExpVisionModel.forward` now materializes the
        # one `grid_thw.tolist()` and shares it with both this helper and the `cu_seqlens` build, so
        # accept a list directly; fall back to `.tolist()` if a raw tensor is still passed in.
        grid_thw_list = grid_thw.tolist() if torch.is_tensor(grid_thw) else grid_thw
        for t, h, w in grid_thw_list:
            h_idxs = torch.linspace(0, num_grid_per_side - 1, h, device=self.device, dtype=torch.float64)
            w_idxs = torch.linspace(0, num_grid_per_side - 1, w, device=self.device, dtype=torch.float64)

            h_floor = h_idxs.to(torch.long)
            w_floor = w_idxs.to(torch.long)
            h_ceil = torch.clamp(h_floor + 1, max=num_grid_per_side - 1)
            w_ceil = torch.clamp(w_floor + 1, max=num_grid_per_side - 1)

            dh = h_idxs - h_floor
            dw = w_idxs - w_floor

            # Create meshgrid view for all h, w vars
            dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
            h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
            h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")

            # original computation of weights
            # w00 = (1 - dh_grid) * (1 - dw_grid)
            # w01 = (1 - dh_grid) * dw_grid
            # w10 = dh_grid * (1 - dw_grid)
            # w11 = dh_grid * dw_grid
            # we reuse w11 here to avoid duplicate
            # dh_grid * dw_grid computation
            w11 = dh_grid * dw_grid
            w10 = dh_grid - w11
            w01 = dw_grid - w11
            w00 = 1 - dh_grid - w01

            h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
            w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
            h_grid_idx = h_grid * num_grid_per_side

            indices = (h_grid_idx + w_grid).reshape(4, -1)
            weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1)
            weights = weights.to(dtype=dtype)

            embeds = self.pos_embed(indices) * weights
            combined = embeds[0] + embeds[1] + embeds[2] + embeds[3]
            combined = combined.reshape(h // m_size, m_size, w // m_size, m_size, hidden_dim)

            combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, hidden_dim)
            repeated = combined.expand(t, -1, -1).reshape(-1, hidden_dim)

            outputs.append(repeated)

        return torch.cat(outputs, dim=0)

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Args:
            hidden_states (`torch.Tensor` of shape `(seq_len, hidden_size)`):
                The final hidden states of the model.
            grid_thw (`torch.Tensor` of shape `(num_images_or_videos, 3)`):
                The temporal, height and width of feature shape of each image in LLM.

        Returns:
            `torch.Tensor`: hidden_states.
        """
        # Precomputed ViT metadata — a per-modality sub-dict Model.forward selects
        # from `multimodal_metadata` and passes as the single `vit_metadata` kwarg.
        # All .get() below fall back to None for callers that bypass MainCollator.
        # See .agents/knowledge/multimodal_metadata.md.
        vit_metadata = kwargs.pop("vit_metadata", None) or {}
        precomputed_grid_thw_list = vit_metadata.get("grid_thw_list")
        precomputed_cu_seqlens = vit_metadata.get("cu_seqlens")
        precomputed_max_seqlen = vit_metadata.get("max_seqlen")

        hidden_states = self.patch_embed(hidden_states)

        # Prefer the precomputed Python list (emitted by the data pipeline);
        # fallback `grid_thw.tolist()` covers callers that bypass MainCollator.
        # ``rot_pos_emb`` and ``fast_pos_embed_interpolate`` are permissive
        # (accept list or tensor) so they reuse the same materialisation.
        grid_thw_list = precomputed_grid_thw_list
        if grid_thw_list is None:
            grid_thw_list = grid_thw.tolist()

        pos_embeds = self.fast_pos_embed_interpolate(grid_thw_list)

        # --- Patch.1: Sequence parallel padding and slicing for position embeddings ---
        if get_parallel_state().sp_enabled:
            # Note: grid_thw records the original, unpadded visual shapes. However, the data collator
            # pads the visual sequence (hidden_states) to a multiple of (sp_size * pad_scale)
            # to support Sequence Parallelism and subsequent spatial merging.
            #
            # pad_scale=4 matches the 4-to-1 spatial merge (2x2 pooling) ratio in the Qwen-VL Vision Tower.
            # We must manually pad and slice the generated position embeddings to ensure they
            # correctly align with the padded and sharded hidden states.
            pos_embeds = sp_pad_and_slice(pos_embeds, dim=0, pad_value=0, pad_scale=4)
        # --- Patch.1 ---

        hidden_states = hidden_states + pos_embeds

        # ``total_seq_len`` is the patch count BEFORE any SP-pad. Derived host-side
        # from grid_thw_list so it stays a plain Python int even when cu_seqlens
        # is precomputed.
        total_seq_len = sum(t * h * w for t, h, w in grid_thw_list)

        # Prefer precomputed cu_seqlens (already includes any sp-pad tail entry
        # appended by the model's ``collate_multimodal_metadata`` collate hook).
        # Fallback builds host-side from grid_thw_list and handles sp-pad inline
        # below — same net behaviour. dtype selection:
        #  - FA2 requires cu_seqlens_q dtype int32
        #  - torch.onnx.export requires cu_seqlens_q same dtype as grid_thw
        # See https://github.com/huggingface/transformers/pull/34852 for context.
        if precomputed_cu_seqlens is not None:
            cu_seqlens = precomputed_cu_seqlens.to(
                hidden_states.device,
                dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
                non_blocking=True,
            )
        else:
            cu_seqlens_list = [0]
            for t, h, w in grid_thw_list:
                frame_len = h * w
                for _ in range(t):
                    cu_seqlens_list.append(cu_seqlens_list[-1] + frame_len)
            cu_seqlens = torch.tensor(
                cu_seqlens_list,
                device=hidden_states.device,
                dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
            )

        rotary_pos_emb = self.rot_pos_emb(grid_thw_list)

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)

        # --- Patch.2: Flatten full-sequence rotary embeddings using the actual total sequence length ---
        # In Sequence Parallelism, hidden_states.size(0) only represents the local shard length.
        # We must use total_seq_len (derived from unpadded grid_thw) to flatten the global
        # rotary_pos_emb. This ensures the embeddings cover the entire original sequence
        # before they are padded and sliced in Patch 3 to match the sharded hidden_states.
        rotary_pos_emb = rotary_pos_emb.reshape(total_seq_len, -1)
        # --- Patch.2 ---

        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        pad_seq_len = 0
        if get_parallel_state().sp_enabled:
            # --- Patch.3: Sequence parallel padding and slicing for sin/cos rotary embeddings ---
            cos, sin = position_embeddings
            # Similar to Patch.1, we pad and slice the rotary embeddings to align with the
            # padded hidden states, using pad_scale=4 to match the 4-to-1 spatial merge ratio.
            cos = sp_pad_and_slice(cos, dim=0, pad_value=0, pad_scale=4)
            sin = sp_pad_and_slice(sin, dim=0, pad_value=0, pad_scale=4)
            position_embeddings = (cos, sin)
            # --- Patch.3 ---

            # --- Patch.4: Pad cu_seqlens to align with the padded hidden_states buffer under SP ---
            # The Data Collator pads hidden_states to a multiple of (sp_size * pad_scale),
            # but cu_seqlens (derived from grid_thw) only covers the original unpadded sequence.
            # We must extend cu_seqlens to cover the entire padded buffer by treating the
            # padding region as an additional "virtual sample". This ensures that varlen
            # kernels (like FlashAttention) process the full buffer, preventing shape
            # mismatches or collective communication hangs during subsequent Sequence
            # Parallel operations (e.g., All-to-All).
            sp_size = get_parallel_state().sp_size
            # Calculate global padding: (local_seq_len * num_ranks) - original_total_len
            # (total_seq_len is already a host int — no `.item()` sync needed here.)
            pad_seq_len = seq_len * sp_size - total_seq_len
            # Precomputed cu_seqlens already has the sp-pad tail entry appended by
            # the model's ``collate_multimodal_metadata`` collate hook; only the
            # fallback path needs to extend it here.
            if pad_seq_len > 0 and precomputed_cu_seqlens is None:
                # Append a new entry to cu_seqlens to include the padding tokens as a final segment
                new_cumsum = cu_seqlens[-1] + pad_seq_len
                cu_seqlens = torch.cat([cu_seqlens, new_cumsum.unsqueeze(0)], dim=0)
            # --- Patch.4 ---

        # --- Patch.5: Pre-compute max_seqlen once on the host ---
        # `flash_attn_varlen_func` expects `max_seqlen_q/k` as Python ints; passing
        # a 0-D GPU tensor forces an `.item()` inside the C++ binding. The HF body
        # of Qwen4ExpVisionAttention.forward recomputes `(cu_seqlens[1:] - cu_seqlens[:-1]).max()`
        # per block, costing one host-device sync per ViT block per micro-batch
        # (~32 blocks × micro_batches per step). We hoist the computation here so
        # it happens once per ViT forward and thread the resulting int through
        # `**kwargs` to every block; the patched Qwen4ExpVisionAttention.forward
        # picks it up via `vision_max_seqlen` and falls back to the original
        # recompute when the key is absent (so non-VeOmni callers keep working).
        # Gate: `_VEOMNI_VISION_ATTENTION_PATCHED` is set per generated file when
        # Qwen4ExpVisionAttention.forward is patched to consume ``vision_max_seqlen``.
        # GPU and NPU both register that consumer.
        if _VEOMNI_VISION_ATTENTION_PATCHED:
            if precomputed_max_seqlen is not None:
                # Collator-side max already accounts for sp-pad; use as-is.
                kwargs["vision_max_seqlen"] = precomputed_max_seqlen
            else:
                max_frame_len = max((h * w for _, h, w in grid_thw_list), default=0)
                kwargs["vision_max_seqlen"] = max(max_frame_len, pad_seq_len)
        # --- Patch.5 ---

        for blk in self.blocks:
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        merged_hidden_states = self.merger(hidden_states)

        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
        )

    def dummy_forward(self):
        # --- Patch.1: Reuse VeOmni's SP-aware vision helpers. ---
        # 1. Touch the vision tower on text-only FSDP ranks.
        # 2. Derive shapes and dtype from the live model instead of hardcoding them.
        # 3. Under SP, describe the global grid while supplying only this rank's
        #    local patch rows, and avoid runtime metadata synchronization.
        merge_size = self.spatial_merge_size
        parallel_state = get_parallel_state()
        t = 1
        h = merge_size * parallel_state.sp_size if parallel_state.sp_enabled else merge_size
        w = merge_size
        config = self.config
        flattened_patch_size = config.in_channels * config.temporal_patch_size * config.patch_size**2
        dtype = self.patch_embed.proj.weight.dtype
        device = self.patch_embed.proj.weight.device
        local_patch_count = t * h * w // parallel_state.sp_size
        pixel_values = torch.zeros((local_patch_count, flattened_patch_size), dtype=dtype, device=device)
        grid_thw = torch.tensor([[t, h, w]], dtype=torch.long, device=device)
        attention_seq_len = t * h * w
        vit_metadata = {
            "grid_thw_list": [[t, h, w]],
            "cu_seqlens": torch.tensor([0, attention_seq_len], dtype=torch.int32, device="cpu"),
            "max_seqlen": attention_seq_len,
        }
        return self(hidden_states=pixel_values, grid_thw=grid_thw, vit_metadata=vit_metadata)
        # --- Patch.1 ---


# ======================================================================
# [MODIFIED CLASS] Qwen4ExpModel
# Methods patched: __init__, forward
# ======================================================================


@auto_docstring
class Qwen4ExpModel(Qwen4ExpPreTrainedModel):
    base_model_prefix = "model"
    # Reference: fix gemma3 grad acc #37208
    accepts_loss_kwargs = False
    _no_split_modules = ["Qwen4ExpDecoderLayer", "Qwen4ExpVisionBlock"]

    def __init__(self, config):
        super().__init__(config)
        # --- Patch.1: Build local patched submodels instead of AutoModel ---
        # VeOmni patches are retained inside the VLM wrapper. ---
        self.visual = Qwen4ExpVisionModel._from_config(config.vision_config)
        self.language_model = Qwen4ExpTextModel._from_config(config.text_config)
        # --- Patch.1 ---
        self.rope_deltas = None
        self.post_init()

    def get_vision_position_ids(
        self,
        start_position: int,
        grid_thw: list[int, int, int] | torch.Tensor,
        temp_merge_size: int = 1,
        spatial_merge_size: int = 1,
        time_interval: int = 1,
        device: str | torch.device | None = None,
    ):
        """
        Compute 3D positional indices for vision tokens derived from a single image or video input.

        The positions are generated from the input grid defined by temporal (T), height (H), and
        width (W) dimensions. Temporal and spatial dimensions can be downscaled according to the
        merge sizes used in the vision backbone. The resulting positions are offset by `start_position`.

        Args:
            start_position (`int`):
                Offset added to all computed positional indices.
            grid_thw (`Sequence[int]` or `torch.Tensor` of shape `(3,)`):
                The (T, H, W) grid representing the feature layout of the current image or video after patch embedding.
            temp_merge_size (`int`, *optional*):
                Factor by which the temporal dimension is reduced in the backbone. The temporal grid size is divided
                by this value. Defaults to 1.
            spatial_merge_size (`int`, *optional*):
                Factor by which the spatial dimensions (H and W) are reduced in the backbone. Both H and W are divided
                by this value. Defaults to 1.
            time_interval (`int`, *optional*):
                Spacing factor applied between consecutive temporal position indices.Defaults to 1.
            device (`str` or `torch.device`, *optional*):
                Device on which the resulting tensor is allocated. If `None`, uses the current default device.

        Returns:
            torch.LongTensor of shape (3, sequence_length):
                Positional indices for temporal, height, and width dimensions,
                flattened into sequence form and offset by `start_position`.
        """
        llm_grid_t, llm_grid_h, llm_grid_w = (
            grid_thw[0].item() // temp_merge_size,
            grid_thw[1].item() // spatial_merge_size,
            grid_thw[2].item() // spatial_merge_size,
        )

        position_temporal = torch.arange(llm_grid_t, device=device) * time_interval
        position_height = torch.arange(llm_grid_h, device=device) + start_position
        position_width = torch.arange(llm_grid_w, device=device) + start_position

        T_grid, H_grid, W_grid = torch.meshgrid(position_temporal, position_height, position_width, indexing="ij")
        vision_position_ids = torch.stack([T_grid, H_grid, W_grid], dim=0).reshape(3, -1)
        vision_position_ids[0] += start_position  # must be after time_interval multiply
        return vision_position_ids

    def get_rope_index(
        self,
        input_ids: torch.LongTensor,
        mm_token_type_ids: torch.IntTensor,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Difference from Qwen2VL/Qwen2.5VL's get_rope_index:
        - Since Qwen3.5 use timestamps to separate videos, like <t1> <vision_start> <frame1> <vision_end> <t2> <vision_start> <frame2> <vision_end>, the video_grid_thw should also be split too.

        Args:
            input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                Indices of input sequence tokens in the vocabulary. Padding will be ignored by default should you provide
                it.
            mm_token_type_ids (`torch.IntTensor` of shape `(batch_size, sequence_length)`):
                Token type ids matching each modality to a different value in the input sequence, i.e. text (0), image (1), video (2).
            image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
                The temporal, height and width of feature shape of each image in LLM.
            video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
                The temporal, height and width of feature shape of each video in LLM.
            attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
                Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

                - 1 for tokens that are **not masked**,
                - 0 for tokens that are **masked**.

        Returns:
            position_ids (`torch.LongTensor` of shape `(3, batch_size, sequence_length)`)
            mrope_position_deltas (`torch.Tensor` of shape `(batch_size)`)
        """

        # Separate video grid thw into multiple grids because timestamps are used to separate videos.
        if video_grid_thw is not None:
            video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
            video_grid_thw[:, 0] = 1
        spatial_merge_size = self.config.vision_config.spatial_merge_size

        mrope_position_deltas = []
        position_ids = torch.zeros(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        grid_iters = {
            1: iter(image_grid_thw) if image_grid_thw is not None else None,
            2: iter(video_grid_thw) if video_grid_thw is not None else None,
        }

        for batch_idx, current_input_ids in enumerate(input_ids):
            input_token_type = mm_token_type_ids[batch_idx]
            if attention_mask is not None:
                current_input_ids = current_input_ids[attention_mask[batch_idx].bool()]
                input_token_type = input_token_type[attention_mask[batch_idx].bool()]

            input_type_group = []
            for key, group in itertools.groupby(enumerate(input_token_type.tolist()), lambda x: x[1]):
                group = list(group)
                start_index = group[0][0]
                end_index = group[-1][0] + 1
                input_type_group.append((key, start_index, end_index))

            current_pos = 0
            llm_pos_ids_list = []
            for modality_type, start_idx, end_idx in input_type_group:
                # text == 0
                if modality_type == 0:
                    text_len = end_idx - start_idx
                    llm_pos_ids_list.append(
                        torch.arange(text_len, device=input_ids.device).view(1, -1).expand(3, -1) + current_pos
                    )
                    current_pos += text_len
                # image == 1, video == 2
                else:
                    grid_thw = next(grid_iters[modality_type])
                    vision_position_ids = self.get_vision_position_ids(
                        current_pos, grid_thw, 1, spatial_merge_size, device=input_ids.device
                    )
                    llm_pos_ids_list.append(vision_position_ids)
                    current_pos = vision_position_ids.max() + 1
            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            if attention_mask is not None:
                position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = llm_positions.to(position_ids.device)
            else:
                position_ids[:, batch_idx] = llm_positions.to(position_ids.device)
            mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids))
        mrope_position_deltas = torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)
        return position_ids, mrope_position_deltas

    @accepts_precomputed_kwargs(modality="video")
    @can_return_tuple
    @auto_docstring
    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        # Same implementation as for images
        return self.get_image_features(pixel_values_videos, video_grid_thw, **kwargs)

    @accepts_precomputed_kwargs(modality="image")
    @can_return_tuple
    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        pixel_values = pixel_values.type(self.visual.dtype)
        vision_output: BaseModelOutputWithPooling = self.visual(
            pixel_values, grid_thw=image_grid_thw, return_dict=True, **kwargs
        )
        image_embeds = vision_output.pooler_output
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        image_embeds = torch.split(image_embeds, split_sizes)
        vision_output.pooler_output = image_embeds

        return vision_output

    def get_placeholder_mask(
        self,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.FloatTensor,
        image_features: torch.FloatTensor | None = None,
        video_features: torch.FloatTensor | None = None,
    ):
        """
        Obtains multimodal placeholder mask from `input_ids` or `inputs_embeds`, and checks that the placeholder token count is
        equal to the length of multimodal features. If the lengths are different, an error is raised.
        """
        if input_ids is None:
            special_image_mask = inputs_embeds == self.get_input_embeddings()(
                torch.full((), self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_image_mask = special_image_mask.all(-1)
            special_video_mask = inputs_embeds == self.get_input_embeddings()(
                torch.full((), self.config.video_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_video_mask = special_video_mask.all(-1)
        else:
            special_image_mask = input_ids == self.config.image_token_id
            special_video_mask = input_ids == self.config.video_token_id

        n_image_tokens = special_image_mask.sum()
        special_image_mask = special_image_mask.unsqueeze(-1).to(inputs_embeds.device)
        if image_features is not None:
            torch_compilable_check(
                n_image_tokens * inputs_embeds.shape[-1] == image_features.numel(),
                f"Image features and image tokens do not match, tokens: {n_image_tokens}, features: {image_features.shape[0]}",
            )

        n_video_tokens = special_video_mask.sum()
        special_video_mask = special_video_mask.unsqueeze(-1).to(inputs_embeds.device)
        if video_features is not None:
            torch_compilable_check(
                n_video_tokens * inputs_embeds.shape[-1] == video_features.numel(),
                f"Video features and video tokens do not match, tokens: {n_video_tokens}, features: {video_features.shape[0]}",
            )
        return special_image_mask, special_video_mask

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def compute_3d_position_ids(
        self,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        cache: torch.Tensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
    ) -> torch.Tensor | None:
        past_key_values_length = 0 if cache is None else cache.get_seq_length()
        has_multimodal = image_grid_thw is not None or video_grid_thw is not None
        if has_multimodal and mm_token_type_ids is None and input_ids is not None:
            raise ValueError(
                "Multimodal data was passed (via `image_grid_thw` or `video_grid_thw`) but `mm_token_type_ids` is "
                "missing. Please pass `mm_token_type_ids` to the model so that multimodal RoPE (M-RoPE) can be "
                "computed correctly. `mm_token_type_ids` is returned by the processor alongside `input_ids`."
            )
        can_compute_mrope = input_ids is not None and mm_token_type_ids is not None and has_multimodal

        if can_compute_mrope and (self.rope_deltas is None or past_key_values_length == 0):
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                mm_token_type_ids=mm_token_type_ids,
            )
            self.rope_deltas = rope_deltas
        # Use pre-calculated rope-deltas to infer correct 3D position ids during incremental
        # generation (past_key_values_length > 0) or when only inputs_embeds is provided (no input_ids
        # to recompute from). Skip when input_ids is provided without past_key_values to avoid shape
        # mismatches from stale rope_deltas (e.g., training forward pass after generation).
        elif self.rope_deltas is not None and (past_key_values_length > 0 or input_ids is None):
            batch_size, seq_length, _ = inputs_embeds.shape
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids = position_ids.masked_fill(attention_mask == 0, 0)
                position_ids = position_ids.view(1, batch_size, -1).repeat(3, 1, 1).to(inputs_embeds.device)
            else:
                position_ids = torch.arange(past_key_values_length, past_key_values_length + seq_length)
                position_ids = position_ids.view(1, 1, -1).expand(3, batch_size, -1).to(inputs_embeds.device)
            delta = self.rope_deltas.repeat_interleave(batch_size // self.rope_deltas.shape[0], dim=0)
            position_ids = position_ids + delta.to(device=inputs_embeds.device)
        else:
            # Can't build correct 3D positions. Let the model infer it
            position_ids = None
        return position_ids

    @auto_docstring
    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Qwen4ExpModelOutputWithPast:
        parallel_state = get_parallel_state()
        sp_enabled, sp_group, _, sp_size = _qwen4_exp_sequence_parallel_state(parallel_state)
        if sp_enabled and cache is not None:
            raise NotImplementedError("Qwen4-Exp does not support cache prefill or decode under Ulysses/CP.")
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        local_ple_input_ids = None
        if self.config.text_config.ple_layer_ids:
            local_ple_input_ids = (
                input_ids.clone() if input_ids is not None else self.language_model.reverse_embedding(inputs_embeds)
            )

        image_mask = kwargs.pop("image_mask", None)
        video_mask = kwargs.pop("video_mask", None)
        position_ids_layout = kwargs.pop("qwen4_exp_position_ids_layout", None)
        lm_kwargs = {}
        for key in (
            "cu_seq_lens_q",
            "cu_seq_lens_k",
            "max_length_q",
            "max_length_k",
            "tail_padding_length",
        ):
            if key in kwargs:
                lm_kwargs[key] = kwargs.pop(key)
        multimodal_metadata = kwargs.pop("multimodal_metadata", None) or {}
        # --- Patch.6: Pass precomputed ViT metadata into the vision model. ---
        image_vit_kwargs = {
            "vit_metadata": {
                "grid_thw_list": multimodal_metadata.get("image_grid_thw_list"),
                "cu_seqlens": multimodal_metadata.get("vit_image_cu_seqlens"),
                "max_seqlen": multimodal_metadata.get("vit_image_max_seqlen"),
            }
        }
        video_vit_kwargs = {
            "vit_metadata": {
                "grid_thw_list": multimodal_metadata.get("video_grid_thw_list"),
                "cu_seqlens": multimodal_metadata.get("vit_video_cu_seqlens"),
                "max_seqlen": multimodal_metadata.get("vit_video_max_seqlen"),
            }
        }
        # --- Patch.6 ---

        if position_ids_layout not in (None, "batch_first"):
            raise ValueError(f"Unsupported Qwen4-Exp position_ids layout: {position_ids_layout!r}")

        if sp_enabled:
            inputs_embeds = gather_outputs(
                inputs_embeds,
                gather_dim=1,
                group=sp_group,
            )
        # if None, calculate mask
        if image_mask is None or video_mask is None:
            mask_input_ids = input_ids
            if sp_enabled and input_ids is not None:
                mask_input_ids = gather_outputs(
                    input_ids,
                    gather_dim=1,
                    group=sp_group,
                )
            fallback_image_mask, fallback_video_mask = self.get_placeholder_mask(mask_input_ids, inputs_embeds)
            image_mask = fallback_image_mask.squeeze(-1) if image_mask is None else image_mask
            video_mask = fallback_video_mask.squeeze(-1) if video_mask is None else video_mask
        image_mask = image_mask.bool()
        video_mask = video_mask.bool()

        if pixel_values is not None:
            # --- Patch.6: Run the patched vision model and scatter image features. ---
            with use_parallel_state(_qwen4_exp_vision_parallel_state(parallel_state)):
                image_outputs: BaseModelOutputWithPooling = self.visual(
                    pixel_values.type(self.visual.dtype),
                    grid_thw=image_grid_thw,
                    return_dict=True,
                    **image_vit_kwargs,
                )
            image_embeds = image_outputs.pooler_output
            if sp_enabled:
                image_embeds = gather_outputs(
                    image_embeds,
                    gather_dim=0,
                    group=sp_group,
                )
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask.unsqueeze(-1), image_embeds)
            # --- Patch.6 ---
        elif get_parallel_state().fsdp_enabled:
            # --- Patch.3: Touch the vision path for FSDP when images are absent. ---
            with use_parallel_state(_qwen4_exp_vision_parallel_state(parallel_state)):
                fake_embeds = self.visual.dummy_forward().pooler_output.mean() * 0.0
            inputs_embeds = inputs_embeds + fake_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            # --- Patch.3 ---

        if pixel_values_videos is not None:
            # --- Patch.6: Run the patched vision model and scatter video features. ---
            with use_parallel_state(_qwen4_exp_vision_parallel_state(parallel_state)):
                video_outputs: BaseModelOutputWithPooling = self.visual(
                    pixel_values_videos.type(self.visual.dtype),
                    grid_thw=video_grid_thw,
                    return_dict=True,
                    **video_vit_kwargs,
                )
            video_embeds = video_outputs.pooler_output
            if sp_enabled:
                video_embeds = gather_outputs(
                    video_embeds,
                    gather_dim=0,
                    group=sp_group,
                )
            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask.unsqueeze(-1), video_embeds)
            # --- Patch.6 ---
        elif get_parallel_state().fsdp_enabled:
            # --- Patch.3: Touch the vision path for FSDP when videos are absent. ---
            with use_parallel_state(_qwen4_exp_vision_parallel_state(parallel_state)):
                fake_embeds = self.visual.dummy_forward().pooler_output.mean() * 0.0
            inputs_embeds = inputs_embeds + fake_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            # --- Patch.3 ---

        if sp_enabled:
            inputs_embeds = slice_input_tensor(
                inputs_embeds,
                dim=1,
                padding=False,
                group=sp_group,
            )
            image_mask = slice_input_tensor(
                image_mask,
                dim=1,
                padding=False,
                group=sp_group,
            )
            video_mask = slice_input_tensor(
                video_mask,
                dim=1,
                padding=False,
                group=sp_group,
            )

        ple_input_ids = None
        # Multimodal preprocessing previously zeroed out the image/video placeholders;
        # PLE needs to restore the real model tokens.
        if local_ple_input_ids is not None:
            ple_input_ids = local_ple_input_ids
            ple_input_ids.masked_fill_(image_mask, self.config.image_token_id)
            ple_input_ids.masked_fill_(video_mask, self.config.video_token_id)

        if position_ids is None:
            if sp_enabled:
                raise ValueError("Qwen4-Exp Ulysses/CP requires precomputed position_ids from the data collator.")
            tensor_attention_mask = (
                attention_mask.get("indexed_attention", attention_mask.get("full_attention"))
                if isinstance(attention_mask, dict)
                else attention_mask
            )
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                inputs_embeds=inputs_embeds,
                attention_mask=tensor_attention_mask,
                cache=cache,
                mm_token_type_ids=mm_token_type_ids,
            )
            if position_ids is None:
                # Only a single plain text row has unambiguous positions without collator metadata.
                use_cache = kwargs.get("use_cache")
                if use_cache is None:
                    use_cache = self.config.text_config.use_cache
                if (
                    inputs_embeds.shape[0] != 1
                    or attention_mask is not None
                    or cache is not None
                    or use_cache
                    or image_grid_thw is not None
                    or video_grid_thw is not None
                    or lm_kwargs.get("cu_seq_lens_q") is not None
                ):
                    raise ValueError(
                        "Pack multiple Qwen4 sequences into one row (batch_size=1). "
                        "Pass explicit position_ids for masked, packed or cached inputs. "
                        "To infer positions for a single text sequence, set use_cache=False."
                    )
                position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        # --- Patch.5: Accept VeOmni batch-first precomputed position ids. ---
        elif position_ids_layout == "batch_first":
            if (
                position_ids.ndim != 3
                or position_ids.shape[0] != inputs_embeds.shape[0]
                or position_ids.shape[1] not in (3, 4)
            ):
                raise ValueError(
                    "Qwen4-Exp batch-first position_ids must have shape (batch, 3|4, sequence) matching input_ids."
                )
            position_ids = position_ids.transpose(0, 1).contiguous()
        # --- Patch.5 ---

        cu_seq_lens_q = lm_kwargs.get("cu_seq_lens_q")
        if cu_seq_lens_q is None:
            if sp_enabled:
                raise ValueError("Qwen4-Exp Ulysses/CP requires precomputed cu_seq_lens_q from the data collator.")
            cu_seq_lens_q = pos2culen(position_ids[0])
            lm_kwargs["cu_seq_lens_q"] = cu_seq_lens_q
        global_sequence_length = inputs_embeds.shape[1] * sp_size
        # --- Patch.7: Export host-side packed lengths once per forward. ---
        # Every GDN/QSA/PLE layer needs the same segment boundaries. The trainer
        # moves cu_seq_lens_q onto the device, so deriving lengths per layer would
        # sync GPU->CPU once per layer; derive them here once and thread the list
        # through lm_kwargs for all layers to reuse.
        packed_seq_lens = _qwen4_exp_validate_packed_seq_lens(
            cu_seq_lens_q.diff().tolist(), inputs_embeds.shape[0], global_sequence_length
        )
        lm_kwargs["packed_seq_lens"] = packed_seq_lens
        # --- Patch.7 ---
        # the final shape passed to language_model is [4, B, S_local]
        if position_ids.shape[0] == 3:
            # --- Patch.7: Rebuild text positions from the host list; culen2pos
            # would sync again through its internal .cpu() call. ---
            text_position_ids = (
                torch.cat([torch.arange(length, device=position_ids.device) for length in packed_seq_lens])
                .unsqueeze(0)
                .to(dtype=position_ids.dtype)
            )
            # --- Patch.7 ---
            if sp_enabled:
                text_position_ids = slice_input_tensor(
                    text_position_ids,
                    dim=-1,
                    padding=False,
                    group=sp_group,
                )
            if tuple(text_position_ids.shape) != tuple(position_ids.shape[1:]):
                raise ValueError(
                    "Qwen4-Exp text position ids must have shape (batch, sequence) matching the M-RoPE positions; "
                    f"got {tuple(text_position_ids.shape)} and {tuple(position_ids.shape[1:])}."
                )
            position_ids = torch.cat((text_position_ids.unsqueeze(0), position_ids), dim=0)

        kwargs.update(lm_kwargs)
        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            inputs_embeds=inputs_embeds,
            ple_input_ids=ple_input_ids,
            **kwargs,
        )
        return Qwen4ExpModelOutputWithPast(**outputs, rope_deltas=self.rope_deltas)


@auto_docstring
@dataclass
class Qwen4ExpCausalLMOutputWithPast(CausalLMOutputWithPast):
    r"""
    rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
        The rope index difference between sequence length and multimodal rope.
        The attribute is deprecated and will be removed in v5.20, use `model.base_model.rope_deltas` instead.
    """

    rope_deltas: torch.LongTensor | None = None
    router_logits: tuple[torch.FloatTensor] | None = None
    aux_loss: torch.FloatTensor | None = None


# ======================================================================
# [HELPERS AFTER] Qwen4ExpCausalLMOutputWithPast
# ======================================================================


@dataclass
class Qwen4ExpCausalLMOutputWithLogProbs(FusedLinearAuxOutputMixin, Qwen4ExpCausalLMOutputWithPast):
    """Qwen4-Exp output extended with VeOmni fused-loss auxiliary tensors.

    Args:
        fused_linear_aux (`FusedLinearAuxOutput`, *optional*):
            Per-token values produced by VeOmni's fused-linear loss path.
    """


# ======================================================================
# [MODIFIED CLASS] Qwen4ExpForConditionalGeneration
# Methods patched: get_position_id_func, get_metadata_collate_func, get_parallel_plan, __init__, forward
# ======================================================================


class _Float32LMHead(nn.Linear):
    """Compute rollout-compatible logits without rounding the projection to BF16."""

    def forward(self, hidden_states):
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            return F.linear(hidden_states.float(), self.weight.float())


@auto_docstring
class Qwen4ExpForConditionalGeneration(Qwen4ExpPreTrainedModel, GenerationMixin):
    _create_checkpoint_tensor_converter = staticmethod(create_qwen4_exp_checkpoint_tensor_converter)
    _convert_fqn_to_index_mapping = staticmethod(convert_qwen4_exp_fqn_to_index_mapping)
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    # Reference: fix gemma3 grad acc #37208
    accepts_loss_kwargs = False
    _tp_plan = {"lm_head": "colwise_gather_output"}

    _fsdp_plan = {"lm_head": "keep_full_weight"}

    # ================================================================
    # Patch: Qwen4ExpForConditionalGeneration.__init__
    # 1. Bind instance-local CE and load-balancing VeomniOps used by VLM SFT.
    # ================================================================
    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen4ExpModel(config)
        head_cls = _Float32LMHead if getattr(config, "head_dtype", None) == "float32" else nn.Linear
        self.lm_head = head_cls(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        impl = config.ops_config.cross_entropy_loss_implementation
        self.veomni_ce = VeomniOp("cross_entropy_loss", "standard", impl)
        self.loss_function = partial(ForCausalLMLoss, op=self.veomni_ce)
        self.veomni_lb = VeomniOp(
            "load_balancing_loss",
            "standard",
            config.ops_config.load_balancing_loss_implementation,
        )
        self.load_balancing_loss = partial(load_balancing_loss, op=self.veomni_lb)
        self.post_init()

    @auto_docstring
    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        pixel_values_videos (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
            The tensors corresponding to the input videos.
        """
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, **kwargs)

    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        pixel_values (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
            The tensors corresponding to the input images.
        """
        return self.model.get_image_features(pixel_values, image_grid_thw, **kwargs)

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        output_router_logits: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Qwen4ExpCausalLMOutputWithLogProbs:
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.text_config.output_router_logits
        )
        # --- Patch.1: Forward the packed position-id layout to the VLM model. ---
        position_ids_layout = kwargs.pop("qwen4_exp_position_ids_layout", None)
        # --- Patch.1 ---
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            inputs_embeds=inputs_embeds,
            qwen4_exp_position_ids_layout=position_ids_layout,
            output_router_logits=output_router_logits,
            **kwargs,
        )

        hidden_states = outputs[0]
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        hidden_states = hidden_states[:, slice_indices, :]

        # --- Patch.1: Use the VeOmni fused-linear-compatible loss path. ---
        loss = None
        logits = None
        fused_linear_aux = None
        if labels is not None:
            # Both CE and chunked log probabilities project with the raw weight, bypassing lm_head.forward.
            fp32_head = isinstance(self.lm_head, _Float32LMHead)
            with torch.autocast(hidden_states.device.type, enabled=False) if fp32_head else nullcontext():
                loss, logits, fused_linear_aux = self.loss_function(
                    logits=logits,
                    labels=labels,
                    vocab_size=self.config.text_config.vocab_size,
                    hidden_states=hidden_states.float() if fp32_head else hidden_states,
                    weights=self.lm_head.weight.float() if fp32_head else self.lm_head.weight,
                    **kwargs,
                )
        else:
            logits = self.lm_head(hidden_states)
        # --- Patch.1 ---

        # --- Patch.2: Add the sequence-local router auxiliary loss. ---
        # Preserve Qwen4 MoE router auxiliary loss without enabling MTP loss, using
        # the sequence-local padding mask that matches local router logits under
        # Ulysses, consistent with Qwen3.5-MoE.
        aux_loss = None
        if output_router_logits:
            router_attention_mask = (
                attention_mask if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2 else None
            )
            parallel_state = get_parallel_state()
            sp_enabled, sp_group, _, _ = _qwen4_exp_sequence_parallel_state(parallel_state)
            if (
                sp_enabled
                and router_attention_mask is not None
                and router_attention_mask.shape[-1] != outputs.last_hidden_state.shape[1]
            ):
                router_attention_mask = slice_input_tensor(
                    router_attention_mask,
                    dim=-1,
                    padding=False,
                    group=sp_group,
                )
            aux_loss = self.load_balancing_loss(
                outputs.router_logits,
                self.config.text_config.num_experts,
                self.config.text_config.num_experts_per_tok,
                router_attention_mask,
            )
            if isinstance(loss, torch.Tensor) and isinstance(aux_loss, torch.Tensor):
                loss = loss + self.config.text_config.router_aux_loss_coef * aux_loss.to(loss.device)
        # MTP is intentionally absent: no MTP module is constructed and no MTP
        # objective is added to the SFT loss.
        # --- Patch.2 ---

        return Qwen4ExpCausalLMOutputWithLogProbs(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=outputs.rope_deltas,
            router_logits=outputs.router_logits,
            fused_linear_aux=fused_linear_aux,
        )

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        # Overwritten -- requires 3D position ids

        text_positions = super()._prepare_position_ids_for_generation(inputs_tensor, model_kwargs)

        # Early exit in case we are continuing generation from past kv. The stored `rope_deltas` come from an earlier
        # call, so if the uncached tokens hold new images or videos their 3D positions have to be computed below.
        past_length = 0
        if (cache := model_kwargs.get("cache")) is not None:
            past_length = cache.get_seq_length()
        mm_token_type_ids = model_kwargs.get("mm_token_type_ids")
        has_new_vision_tokens = mm_token_type_ids is not None and bool(mm_token_type_ids[:, past_length:].any())
        if past_length != 0 and self.model.rope_deltas is not None and not has_new_vision_tokens:
            position_ids = text_positions[None, ...] + self.model.rope_deltas
            return position_ids

        # Otherwise compute 3d position ids for vision tokens and concat with text position ids
        if "input_ids" in model_kwargs and model_kwargs["input_ids"].shape[1] > 0:
            inputs_tensor = model_kwargs["input_ids"]

        is_input_ids = len(inputs_tensor.shape) == 2 and inputs_tensor.dtype in [torch.int, torch.long]
        if (
            is_input_ids
            and model_kwargs.get("mm_token_type_ids") is not None
            and (model_kwargs.get("image_grid_thw") is not None or model_kwargs.get("video_grid_thw") is not None)
        ):
            model_kwargs = {k: v for k, v in model_kwargs.items() if k != "input_ids"}
            vision_positions, rope_deltas = self.model.get_rope_index(inputs_tensor, **model_kwargs)
            self.model.rope_deltas = rope_deltas
        else:
            vision_positions = text_positions.unsqueeze(0).expand(3, -1, -1)
            self.model.rope_deltas = torch.zeros(
                inputs_tensor.shape[0], 1, dtype=torch.long, device=inputs_tensor.device
            )

        # Concatenate "text + vision" positions into [4, bs, seq-len]
        text_positions = text_positions[None, ...]
        position_ids = torch.cat([text_positions, vision_positions], dim=0)

        return position_ids

    def _get_image_nums_and_video_nums(
        self,
        input_ids: torch.LongTensor | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get the number of images and videos for each sample to calculate the separation length of the sample tensor.
        These parameters are not passed through the processor to avoid unpredictable impacts from interface modifications.

        Args:
            input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                Indices of input sequence tokens in the vocabulary.

        Returns:
            image_nums (`torch.LongTensor` of shape `(batch_size, num_images_sample)`)
            video_nums (`torch.LongTensor` of shape `(batch_size, num_videos_sample)`)
        """
        image_token_id = self.config.image_token_id
        video_token_id = self.config.video_token_id
        vision_start_token_id = self.config.vision_start_token_id

        if inputs_embeds is not None:
            vision_start_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.full((), vision_start_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            )[..., 0]
            image_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.full((), image_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            )[..., 0]
            video_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.full((), video_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            )[..., 0]
        else:
            vision_start_mask = input_ids == vision_start_token_id
            image_mask = input_ids == image_token_id
            video_mask = input_ids == video_token_id

        vision_first_mask = torch.roll(vision_start_mask, shifts=1, dims=1)
        image_nums = torch.sum(vision_first_mask & image_mask, dim=1)
        video_nums = torch.sum(vision_first_mask & video_mask, dim=1)

        return image_nums, video_nums

    def _expand_inputs_for_generation(
        self,
        expand_size: int = 1,
        is_encoder_decoder: bool = False,
        input_ids: torch.LongTensor | None = None,
        **model_kwargs,
    ) -> tuple[torch.LongTensor, dict[str, Any]]:
        # Overwritten -- Qwen4Exp use timestamps and remove second_per_grid_ts
        # Support for expanding tensors without a batch size dimension
        # e.g., pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw
        # pixel_values.shape[0] is sum(seqlen_images for samples)
        # image_grid_thw.shape[0] is sum(num_images for samples)

        if expand_size == 1:
            return input_ids, model_kwargs

        visual_keys = ["pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"]

        def _expand_dict_for_generation_visual(dict_to_expand):
            image_grid_thw = model_kwargs.get("image_grid_thw", None)
            video_grid_thw = model_kwargs.get("video_grid_thw", None)
            image_nums, video_nums = self._get_image_nums_and_video_nums(
                input_ids, inputs_embeds=model_kwargs.get("inputs_embeds", None)
            )

            # video_nums: (batch_size,)
            # since video_nums is the number of videos in the input dependent on the input_ids(vision_start),
            # but Qwen4Exp append vision_start to each frame of each video, so we need to recover the real video_nums according to video_grid_thw
            if video_grid_thw is not None:
                cumulative_frame_counts = torch.cumsum(video_grid_thw[:, 0], dim=0)
                cumulative_token_video_counts = torch.cumsum(video_nums, dim=0)
                # Find video boundaries in cumulative_frame_counts
                video_boundary_indices = torch.searchsorted(cumulative_frame_counts, cumulative_token_video_counts)
                # example: video_boundary_indices = [3, 5] means video_nums = [4, 2]
                video_nums = torch.diff(torch.cat([-video_boundary_indices.new_ones(1), video_boundary_indices]))

            def _repeat_interleave_samples(x, lengths, repeat_times):
                samples = torch.split(x, lengths)
                repeat_args = [repeat_times] + [1] * (x.dim() - 1)
                result = torch.cat([sample.repeat(*repeat_args) for sample in samples], dim=0)
                return result

            for key in dict_to_expand:
                if key == "pixel_values":
                    # split images into samples
                    samples = torch.split(image_grid_thw, list(image_nums))
                    # compute the sequence length of images for each sample
                    lengths = [torch.prod(sample, dim=1).sum() for sample in samples]
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "image_grid_thw":
                    # get the num of images for each sample
                    lengths = list(image_nums)
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "pixel_values_videos":
                    samples = torch.split(video_grid_thw, list(video_nums))
                    lengths = [torch.prod(sample, dim=1).sum() for sample in samples]
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "video_grid_thw":
                    lengths = list(video_nums)
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
            return dict_to_expand

        def _expand_dict_for_generation(dict_to_expand):
            for key in dict_to_expand:
                if key == "position_ids" and dict_to_expand[key].ndim == 3:
                    dict_to_expand[key] = dict_to_expand[key].repeat_interleave(expand_size, dim=1)
                elif (
                    dict_to_expand[key] is not None
                    and isinstance(dict_to_expand[key], torch.Tensor)
                    and key not in visual_keys
                ):
                    dict_to_expand[key] = dict_to_expand[key].repeat_interleave(expand_size, dim=0)
            return dict_to_expand

        model_kwargs = _expand_dict_for_generation_visual(model_kwargs)

        if input_ids is not None:
            input_ids = input_ids.repeat_interleave(expand_size, dim=0)

        model_kwargs = _expand_dict_for_generation(model_kwargs)

        if is_encoder_decoder:
            if model_kwargs.get("encoder_outputs") is None:
                raise ValueError("If `is_encoder_decoder` is True, make sure that `encoder_outputs` is defined.")
            model_kwargs["encoder_outputs"] = _expand_dict_for_generation(model_kwargs["encoder_outputs"])

        return input_ids, model_kwargs

    @staticmethod
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def create_masks_for_generate(
        config: PreTrainedConfig,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        cache: Cache | None,
        position_ids: torch.Tensor | None,
        **kwargs,
    ) -> dict:
        # We need to overwrite to add the `allow_is_causal_skip=False` condition
        mask_kwargs = {
            "config": config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": cache,
            "position_ids": position_ids,
            # Due to the indexer, we always want to create a mask to then simply overlay the indexer mask in each layer - otherwise
            # we may have to recreate it in each layer if it gets skipped
            "allow_is_causal_skip": False,
        }
        causal_mask_mapping = {
            "indexed_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        return causal_mask_mapping

    def get_position_id_func(self):
        # --- Patch.1: Expose VeOmni multimodal position-id preprocessing. ---
        fake_config = copy(self.config)
        fake_config.image_token_id = IMAGE_INPUT_INDEX
        fake_config.video_token_id = VIDEO_INPUT_INDEX
        fake_model = _Qwen4ExpFakeForPositionIds(config=fake_config)
        return partial(qwen4_exp_get_position_id, Qwen4ExpModel.get_rope_index, fake_model)
        # --- Patch.1 ---

    def get_metadata_collate_func(self):
        # --- Patch.1 : Expose packed position and ViT metadata collation. ---
        # Qwen4ExpForConditionalGeneration.get_metadata_collate_func
        # Mark VeOmni-packed position ids as batch-first so Model.forward can
        # distinguish them from HF's canonical axis-first layout.
        # Precompute image/video ViT varlen metadata after SP padding so the local
        # VisionModel path does not synchronize GPU tensors back to the host.
        return qwen4_exp_collate_metadata
        # --- Patch.1 ---

    def get_parallel_plan(self):
        # --- Patch.1: Register the VeOmni PLE ExtraParallel plan. ---
        from .parallel_plan import get_parallel_plan as _get_parallel_plan

        return _get_parallel_plan()
        # --- Patch.1 ---


class Qwen4MoeForConditionalGeneration(Qwen4ExpForConditionalGeneration):
    """Reuse the Qwen4-Exp SFT implementation with the Qwen4 MoE schema."""

    config_class = Qwen4MoeConfig

    def __init__(self, config):
        head_dtype = getattr(config, "head_dtype", None)
        if head_dtype not in (None, "float32"):
            raise ValueError(f"Unsupported head_dtype={head_dtype!r}. Expected None or 'float32'.")
        super().__init__(config)
        if config.text_config.split_ngram_parts == 1:
            # Some training checkpoints store PLE as one matrix. Resolve the key
            # before the loader reads its rank-local ExtraParallel slice.
            self._checkpoint_conversion_mapping = {
                **(getattr(self, "_checkpoint_conversion_mapping", {}) or {}),
                r"\.ngram_embedding\.weight$": ".ngram_embedding.shard_0.weight",
            }


__all__ = [
    "Qwen4ExpVisionModel",
    "Qwen4ExpTextModel",
    "Qwen4ExpModel",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4MoeForConditionalGeneration",
    "Qwen4ExpPreTrainedModel",
]
