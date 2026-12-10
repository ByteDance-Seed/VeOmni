# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright 2026 the HuggingFace Team. All rights reserved.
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

"""DiffusionGemma single-stack shared encoder/decoder transformer backbone."""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from functools import lru_cache, partial
from typing import Any

import torch
import torch._dynamo.config as dynamo_config
import torch.distributed as dist
import torch.nn as nn
from torch.distributed import ProcessGroup
from torch.distributed._tensor import Shard
from torch.distributed.fsdp import FSDPModule
from transformers import masking_utils
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer, DynamicSlidingWindowLayer
from transformers.configuration_utils import PreTrainedConfig
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import (
    bidirectional_mask_function,
    create_causal_mask,
    create_masks_for_generate,
    create_sliding_window_causal_mask,
    flex_attention_mask,
)
from transformers.modeling_outputs import BaseModelOutput, BaseModelOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.generic import maybe_autocast

from ......distributed.parallel_plan import ParallelPlan
from ......distributed.parallel_state import get_parallel_state
from ......distributed.sequence_parallel.loss import reduce_sequence_parallel_loss
from ......ops import VeomniOp
from ......ops.batch_invariant import set_batch_invariant_mode
from ......utils import logging
from ......utils.constants import IGNORE_INDEX
from ......utils.device import get_torch_device
from ....mixins.base_mixin import BaseMixin
from ....mixins.inference_module_mixin import InferenceModuleMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, pre_forward
from ...module_modeling_base import PretrainedOmniModule
from .configuration import DiffusionGemmaConfig, DiffusionGemmaLlmConfig, DiffusionGemmaTextConfig


logger = logging.get_logger(__name__)

_FLEX_ATTENTION_IMPLS = ("flex_attention", "veomni_flex_attention")
_SDPA_ATTENTION_IMPLS = ("sdpa", "veomni_sdpa")

try:
    from ffpa_attn import TritonBackend, ffpa_attn_func

    FFPA_AVAILABLE = True
    FFPA_IMPORT_ERROR: str | None = None
except Exception as _ffpa_error:  # noqa: BLE001
    FFPA_AVAILABLE = False
    FFPA_IMPORT_ERROR = f"{type(_ffpa_error).__name__}: {_ffpa_error}"

FFPA_MIN_HEAD_DIM = 320
FFPA_MAX_HEAD_DIM = 1024
FFPA_MIN_SEQ_LEN = 512
_FFPA_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
FLASH_HEAD_DIM_LIMIT = 256

_HOLE_KERNEL: Callable | None = None
_DG_PREFIX_KERNEL: Callable | None = None
_FLASH_VARLEN: Callable | None = None
_WIDE_VARLEN: Callable | None = None


def _load_hole_kernel() -> Callable:
    global _HOLE_KERNEL
    if _HOLE_KERNEL is None:
        from ......ops.kernels.dllm_hole_attention import dllm_hole_attention

        _HOLE_KERNEL = dllm_hole_attention
    return _HOLE_KERNEL


def _load_dg_prefix_kernel() -> Callable:
    global _DG_PREFIX_KERNEL
    if _DG_PREFIX_KERNEL is None:
        from ......ops.kernels.dllm_attention import dllm_attention

        _DG_PREFIX_KERNEL = dllm_attention
    return _DG_PREFIX_KERNEL


def _load_flash_varlen() -> Callable:
    global _FLASH_VARLEN
    if _FLASH_VARLEN is None:
        from flash_attn import flash_attn_varlen_func

        _FLASH_VARLEN = flash_attn_varlen_func
    return _FLASH_VARLEN


def _load_wide_varlen() -> Callable:
    global _WIDE_VARLEN
    if _WIDE_VARLEN is None:
        from ......ops.kernels.wide_varlen_attention import wide_varlen_attention

        _WIDE_VARLEN = wide_varlen_attention
    return _WIDE_VARLEN


# ── FFPA / Flex / Eager attention helpers ─────────────────────────────────────


def _require_ffpa(config: DiffusionGemmaTextConfig) -> None:
    if not FFPA_AVAILABLE:
        raise ImportError(
            f"`attn_ffpa` is set but ffpa-attn did not import ({FFPA_IMPORT_ERROR}). "
            "Install it with `uv pip install --no-deps ffpa-attn` or set `attn_ffpa: false`."
        )
    if config._attn_implementation not in ("sdpa", "veomni_sdpa"):
        raise ValueError(f"`attn_ffpa` replaces sdpa, but `attn_implementation` is `{config._attn_implementation}`.")


def ffpa_is_usable(config: DiffusionGemmaTextConfig, head_dim: int) -> bool:
    if not config.attn_ffpa:
        return False
    _require_ffpa(config)
    return FFPA_MIN_HEAD_DIM <= head_dim <= FFPA_MAX_HEAD_DIM


def _as_additive_mask(attention_mask: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor | None:
    if attention_mask is None or attention_mask.dtype != torch.bool:
        return attention_mask
    if attention_mask.dim() >= 2 and attention_mask.stride(-2) == 0:
        attention_mask = attention_mask[..., :1, :]
    return torch.zeros(attention_mask.shape, dtype=dtype, device=attention_mask.device).masked_fill_(
        ~attention_mask, torch.finfo(dtype).min
    )


def ffpa_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    if is_causal is None:
        is_causal = getattr(module, "is_causal", True)
    is_causal = query.shape[2] > 1 and attention_mask is None and is_causal

    if query.dtype not in _FFPA_SUPPORTED_DTYPES:
        logger.warning_once(f"`attn_ffpa` is set but runs in {query.dtype}; global layers stay on sdpa.")
    elif query.device.type != "cuda":
        logger.warning_once(f"`attn_ffpa` is CUDA-only (got {query.device.type}); global layers stay on sdpa.")

    if (
        query.dtype not in _FFPA_SUPPORTED_DTYPES
        or query.device.type != "cuda"
        or dropout > 0.0
        or query.shape[2] < FFPA_MIN_SEQ_LEN
        or key.shape[2] < FFPA_MIN_SEQ_LEN
        or (is_causal and query.shape[2] != key.shape[2])
        or (attention_mask is not None and attention_mask.dim() != 4)
    ):
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
        )

    attn_output = ffpa_attn_func(
        query,
        key,
        value,
        attn_mask=_as_additive_mask(attention_mask, query.dtype),
        scale=scaling,
        is_causal=is_causal,
        enable_gqa=key.shape[1] != query.shape[1],
        forward_backend=TritonBackend(),
        backward_backend=TritonBackend(),
    )
    return attn_output.transpose(1, 2).contiguous(), None


def resolve_attention_interface(config: DiffusionGemmaTextConfig, head_dim: int, default: Callable) -> Callable:
    if ffpa_is_usable(config, head_dim):
        return ffpa_attention_forward
    return ALL_ATTENTION_FUNCTIONS.get_interface(config._attn_implementation, default)


def flex_tile_cap(head_dim: int, shared_memory_limit: int) -> dict[str, int | bool] | None:
    smallest_autotuned = (64 + 4 * 32) * head_dim * torch.finfo(torch.bfloat16).bits // 8 + 4096
    if smallest_autotuned <= shared_memory_limit:
        return None
    return {
        "BLOCK_M": 32,
        "BLOCK_N": 32,
        "BLOCK_M1": 32,
        "BLOCK_N1": 32,
        "BLOCK_M2": 32,
        "BLOCK_N2": 32,
        "FORCE_USE_FLEX_ATTENTION": True,
    }


@lru_cache(maxsize=None)
def flex_kernel_options_for(head_dim: int, device: torch.device) -> dict[str, int | bool] | None:
    if device.type != "cuda":
        return None
    device_mod = get_torch_device()
    index = device.index if device.index is not None else device_mod.current_device()
    return flex_tile_cap(head_dim, device_mod.get_device_properties(index).shared_memory_per_block_optin)


def one_layout_for_flex(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tuple(t.contiguous() for t in tensors)


def widen_flex_recompile_budget() -> None:
    dynamo_config.recompile_limit = max(dynamo_config.recompile_limit, 64)
    dynamo_config.accumulated_recompile_limit = max(dynamo_config.accumulated_recompile_limit, 512)


def refuse_uncompiled_flex() -> None:
    warnings.filterwarnings(
        "error",
        message="flex_attention called without torch.compile",
        category=UserWarning,
    )


_compiled_block_mask_builder = masking_utils.create_block_mask


def _build_block_mask_eagerly(*args: Any, **kwargs: Any):
    return _compiled_block_mask_builder(*args, **{**kwargs, "_compile": False})


@contextmanager
def uncompiled_block_masks(active: bool = True):
    if not active:
        yield
        return
    previous_builder = masking_utils.create_block_mask
    masking_utils.create_block_mask = _build_block_mask_eagerly
    try:
        yield
    finally:
        masking_utils.create_block_mask = previous_builder


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> torch.Tensor:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (x * cos) + (rotate_half(x) * sin)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float | int = 0.0,
    scaling: float | None = None,
    softcap: float | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    del kwargs
    if scaling is None:
        scaling = module.head_dim**-0.5

    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling

    if softcap is not None:
        attn_weights = torch.tanh(attn_weights / softcap) * softcap
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


# ── Ulysses sequence-parallel helpers ─────────────────────────────────────────


def _ulysses(state: Any = None) -> tuple[ProcessGroup | None, int, int]:
    state = state if state is not None else get_parallel_state()
    group = state.ulysses_group
    if group is None:
        return None, state.sp_size, state.sp_rank
    return group, dist.get_world_size(group), dist.get_rank(group)


def shard_packed_row(inputs_embeds: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _, sp_size, sp_rank = _ulysses()
    total = inputs_embeds.shape[1]
    if total % sp_size:
        raise ValueError(f"a packed encoder row of {total} tokens does not divide across {sp_size} SP ranks.")
    if position_ids.shape[1] != total:
        raise ValueError(f"`position_ids` covers {position_ids.shape[1]} tokens and the row holds {total}.")
    local = total // sp_size
    start = sp_rank * local
    return inputs_embeds[:, start : start + local], position_ids[:, start : start + local]


def sharded_ar_slice(
    encoder_hidden: torch.Tensor, ar_labels: torch.Tensor, ar_weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from ......distributed.sequence_parallel import gather_outputs

    group, sp_size, sp_rank = _ulysses()
    local = encoder_hidden.shape[1]
    total = ar_labels.shape[1]
    if total != local * sp_size:
        raise ValueError(f"AR targets cover {total} tokens vs {local} * {sp_size}.")
    boundary = gather_outputs(encoder_hidden[:, -1:, :], gather_dim=1, group=group)
    if float(ar_weights[:, 0].abs().max()) != 0.0:
        raise ValueError("the AR term gives token 0 of the row a non-zero weight.")
    start = sp_rank * local
    previous = (sp_rank - 1) % sp_size
    hidden = torch.cat([boundary[:, previous : previous + 1, :], encoder_hidden], dim=1)
    if sp_rank != 0:
        return hidden, ar_labels[:, start - 1 : start + local], ar_weights[:, start - 1 : start + local]
    ignored = torch.full_like(ar_labels[:, :1], IGNORE_INDEX)
    return (
        hidden,
        torch.cat([ignored, ar_labels[:, :local]], dim=1),
        torch.cat([torch.zeros_like(ar_weights[:, :1]), ar_weights[:, :local]], dim=1),
    )


def sum_over_shards(loss: torch.Tensor) -> torch.Tensor:
    state = get_parallel_state()
    if not state.sp_enabled:
        return loss
    group, sp_size, _ = _ulysses(state)
    ones = torch.ones((), dtype=loss.dtype, device=loss.device)
    return reduce_sequence_parallel_loss(loss, ones, group=group) * sp_size


def refuse_decoder_path_under_sequence_parallelism(what: str, why: str) -> None:
    state = get_parallel_state()
    if not state.sp_enabled:
        return
    raise ValueError(
        f"{what} does not run under sequence parallelism (`ulysses_size`={state.sp_size}): {why} "
        "Use `canvas_batching: flat_seq_pack` with `attn_dg_prefix: true`."
    )


def full_cache_length(local_length: int) -> int:
    state = get_parallel_state()
    if not state.sp_enabled:
        return local_length
    return local_length * state.sp_size


def _kv_repeats(q_heads: int, kv_heads: int, sp_size: int) -> int:
    if q_heads % sp_size:
        raise ValueError(f"num_attention_heads ({q_heads}) must be divisible by sp_size ({sp_size}).")
    if sp_size <= kv_heads:
        if kv_heads % sp_size:
            raise ValueError(f"KV head count ({kv_heads}) must be divisible by sp_size ({sp_size}).")
        return 1
    if sp_size % kv_heads:
        raise ValueError(f"sp_size ({sp_size}) must be divisible by KV head count ({kv_heads}).")
    return sp_size // kv_heads


def ulysses_head_split(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    seq_dim: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from ......distributed.sequence_parallel import gather_seq_scatter_heads

    group, sp_size, _ = _ulysses()
    repeats = _kv_repeats(query_states.shape[head_dim], key_states.shape[head_dim], sp_size)
    if repeats > 1:
        key_states = torch.repeat_interleave(key_states, dim=head_dim, repeats=repeats)
        value_states = torch.repeat_interleave(value_states, dim=head_dim, repeats=repeats)
    return tuple(
        gather_seq_scatter_heads(tensor, seq_dim=seq_dim, head_dim=head_dim, group=group)
        for tensor in (query_states, key_states, value_states)
    )


def _local_heads(tensor: torch.Tensor, head_dim: int, sp_size: int, sp_rank: int) -> torch.Tensor:
    heads = tensor.shape[head_dim]
    if heads % sp_size:
        raise ValueError(f"{heads} heads do not divide across {sp_size} SP ranks.")
    return tensor.tensor_split(sp_size, dim=head_dim)[sp_rank]


def ulysses_decoder_split(
    query_states: torch.Tensor,
    canvas_key_states: torch.Tensor,
    canvas_value_states: torch.Tensor,
    cache_key_states: torch.Tensor,
    cache_value_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from ......distributed.sequence_parallel import gather_seq_scatter_heads

    group, sp_size, sp_rank = _ulysses()
    repeats = _kv_repeats(query_states.shape[1], cache_key_states.shape[1], sp_size)
    if repeats > 1:
        cache_key_states = torch.repeat_interleave(cache_key_states, dim=1, repeats=repeats)
        cache_value_states = torch.repeat_interleave(cache_value_states, dim=1, repeats=repeats)
        canvas_key_states = torch.repeat_interleave(canvas_key_states, dim=1, repeats=repeats)
        canvas_value_states = torch.repeat_interleave(canvas_value_states, dim=1, repeats=repeats)
    return (
        _local_heads(query_states, 1, sp_size, sp_rank),
        _local_heads(canvas_key_states, 1, sp_size, sp_rank),
        _local_heads(canvas_value_states, 1, sp_size, sp_rank),
        gather_seq_scatter_heads(cache_key_states, seq_dim=2, head_dim=1, group=group),
        gather_seq_scatter_heads(cache_value_states, seq_dim=2, head_dim=1, group=group),
    )


def gather_attention_heads(attn_output: torch.Tensor, head_dim: int = 1) -> torch.Tensor:
    from ......distributed.sequence_parallel import gather_outputs

    state = get_parallel_state()
    if not state.sp_enabled:
        return attn_output
    group, _, _ = _ulysses(state)
    return gather_outputs(attn_output, gather_dim=head_dim, group=group)


# ── Varlen encoder / DG_PREFIX / Hole attention helpers ───────────────────────


def encoder_segments(position_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
    if position_ids.dim() != 2 or position_ids.shape[0] != 1:
        raise ValueError(f"a packed encoder row has `position_ids` of shape (1, T), got {tuple(position_ids.shape)}.")
    positions = position_ids[0]
    total_tokens = positions.numel()
    if total_tokens == 0:
        raise ValueError("a packed encoder row cannot be empty")
    starts = (positions == 0).nonzero(as_tuple=True)[0]
    if starts.numel() == 0 or int(starts[0]) != 0:
        raise ValueError("a packed encoder row must start a sample at index 0 (`position_ids[0, 0] == 0`).")
    boundaries = torch.cat([starts, torch.tensor([total_tokens], device=starts.device)])
    lengths = boundaries.diff()
    expected = torch.arange(total_tokens, device=positions.device) - boundaries[:-1].repeat_interleave(lengths)
    if not torch.equal(positions, expected):
        raise ValueError("packed encoder `position_ids` must run 0..L-1 within each sample.")
    cu_seqlens = torch.zeros(lengths.numel() + 1, dtype=torch.int32, device=positions.device)
    cu_seqlens[1:] = lengths.cumsum(0).to(torch.int32)
    return cu_seqlens, int(lengths.max())


def block_diagonal_causal_mask(
    cu_seqlens: torch.Tensor, total_tokens: int, sliding_window: int | None = None
) -> torch.Tensor:
    device = cu_seqlens.device
    positions = torch.arange(total_tokens, device=device)
    lengths = cu_seqlens.diff().to(torch.long)
    segment = torch.repeat_interleave(torch.arange(lengths.numel(), device=device), lengths)
    if segment.numel() != total_tokens:
        raise ValueError(f"`cu_seqlens` covers {segment.numel()} tokens but row holds {total_tokens}.")
    keep = (segment[:, None] == segment[None, :]) & (positions[:, None] >= positions[None, :])
    if sliding_window:
        keep &= positions[:, None] - positions[None, :] < sliding_window
    return keep[None, None]


def _local_varlen_encoder_attention(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    head_dim: int,
    sliding_window: int | None,
    sm_scale: float,
) -> torch.Tensor:
    if sliding_window and head_dim > FLASH_HEAD_DIM_LIMIT:
        raise ValueError(f"a sliding layer {head_dim} wide has no varlen backend.")
    if head_dim > FLASH_HEAD_DIM_LIMIT:
        attn_output = _load_wide_varlen()(
            query_states, key_states, value_states, cu_seqlens, max_seqlen=max_seqlen, sm_scale=sm_scale
        )
        return attn_output.transpose(1, 2)
    if query_states.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"flash varlen requires fp16/bf16, got {query_states.dtype}.")
    attn_output = _load_flash_varlen()(
        query_states[0].transpose(0, 1),
        key_states[0].transpose(0, 1),
        value_states[0].transpose(0, 1),
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen,
        max_seqlen_k=max_seqlen,
        softmax_scale=sm_scale,
        causal=True,
        window_size=(sliding_window - 1, 0) if sliding_window else (-1, -1),
    )
    return attn_output.unsqueeze(0)


def varlen_encoder_attention(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    head_dim: int,
    sliding_window: int | None,
    sm_scale: float,
) -> torch.Tensor:
    if not get_parallel_state().sp_enabled:
        return _local_varlen_encoder_attention(
            query_states, key_states, value_states, cu_seqlens, max_seqlen, head_dim, sliding_window, sm_scale
        )
    from ......distributed.sequence_parallel import gather_heads_scatter_seq

    group, sp_size, _ = _ulysses()
    local_tokens = query_states.shape[2]
    query_states, key_states, value_states = ulysses_head_split(
        query_states, key_states, value_states, seq_dim=2, head_dim=1
    )
    if query_states.shape[2] != local_tokens * sp_size:
        raise ValueError(f"gathered row holds {query_states.shape[2]} tokens vs {local_tokens} * {sp_size}.")
    attn_output = _local_varlen_encoder_attention(
        query_states, key_states, value_states, cu_seqlens, max_seqlen, head_dim, sliding_window, sm_scale
    )
    return gather_heads_scatter_seq(attn_output, seq_dim=1, head_dim=2, group=group)


def should_use_varlen_encoder(config: DiffusionGemmaTextConfig, device: torch.device, dropout: float) -> bool:
    if dropout:
        raise ValueError("a packed encoder row cannot apply attention dropout; set `attention_dropout: 0.0`.")
    if get_parallel_state().sp_enabled and device.type != "cuda":
        raise ValueError(f"packed encoder SP requires CUDA varlen kernels, got {device.type}.")
    if getattr(config, "use_bidirectional_attention", None) == "all":
        raise ValueError("a packed encoder row needs causal attention within each sample.")
    if device.type == "cuda":
        return True
    implementation = getattr(config, "_attn_implementation", "sdpa")
    if implementation not in _SDPA_ATTENTION_IMPLS:
        raise ValueError(f"a packed encoder row off CUDA requires sdpa, got {implementation!r}.")
    return False


def encoder_visible_from_decoder_mask(
    attention_mask: torch.Tensor | None,
    cache_len: int,
    batch_size: int,
    device: torch.device,
    sliding_window: int | None = None,
) -> torch.Tensor:
    if attention_mask is None:
        if sliding_window is None:
            return torch.ones(batch_size, cache_len, dtype=torch.bool, device=device)
        visible = torch.zeros(batch_size, cache_len, dtype=torch.bool, device=device)
        keep = min(max(sliding_window - 1, 0), cache_len)
        if keep:
            visible[:, -keep:] = True
        return visible
    if attention_mask.dim() == 4:
        attention_mask = attention_mask[:, 0, 0, :]
    if attention_mask.dim() != 2 or attention_mask.shape[-1] < cache_len:
        raise ValueError(f"invalid decoder mask shape {tuple(attention_mask.shape)} for cache_len={cache_len}.")
    encoder = attention_mask[:, :cache_len]
    return encoder if encoder.dtype == torch.bool else (encoder >= 0)


def should_use_dg_prefix_decoder(
    config: DiffusionGemmaTextConfig, query_states: torch.Tensor, dropout: float | int
) -> bool:
    if not getattr(config, "attn_dg_prefix", False) or not query_states.is_cuda:
        return False
    if dropout:
        raise ValueError("attn_dg_prefix does not support attention dropout; keep attention_dropout at 0.")
    return True


def dg_prefix_decoder_attention(
    query_states: torch.Tensor,
    canvas_key_states: torch.Tensor,
    canvas_value_states: torch.Tensor,
    encoder_key_states: torch.Tensor,
    encoder_value_states: torch.Tensor,
    encoder_visible: torch.Tensor,
    sm_scale: float = 1.0,
    canvas_groups: int = 1,
) -> torch.Tensor:
    kernel = _load_dg_prefix_kernel()
    batch, heads, cache_len, dim = encoder_key_states.shape
    segments = batch * canvas_groups
    visible = encoder_visible.bool()
    lengths = visible.sum(dim=-1)
    coords = visible.nonzero(as_tuple=False)
    if coords.numel() == 0:
        prefix_k = encoder_key_states.new_empty(1, heads, 0, dim)
        prefix_v = encoder_value_states.new_empty(1, heads, 0, dim)
    else:
        flat = torch.div(coords[:, 0], canvas_groups, rounding_mode="floor") * cache_len + coords[:, 1]
        k_flat = encoder_key_states.permute(0, 2, 1, 3).reshape(batch * cache_len, heads, dim)
        v_flat = encoder_value_states.permute(0, 2, 1, 3).reshape(batch * cache_len, heads, dim)
        prefix_k = k_flat.index_select(0, flat).permute(1, 0, 2).unsqueeze(0).contiguous()
        prefix_v = v_flat.index_select(0, flat).permute(1, 0, 2).unsqueeze(0).contiguous()
    cu_prefix = torch.zeros(segments + 1, device=encoder_key_states.device, dtype=torch.int32)
    cu_prefix[1:] = lengths.to(torch.int32).cumsum(0)

    q_batch, q_heads, canvas, q_dim = query_states.shape
    q_packed = query_states.permute(1, 0, 2, 3).contiguous().view(1, q_heads, q_batch * canvas, q_dim)
    cu_q = torch.arange(0, (q_batch + 1) * canvas, canvas, device=query_states.device, dtype=torch.int32)
    ck_packed = canvas_key_states.permute(1, 0, 2, 3).contiguous().view(1, heads, q_batch * canvas, dim)
    cv_packed = canvas_value_states.permute(1, 0, 2, 3).contiguous().view(1, heads, q_batch * canvas, dim)

    packed_out = kernel(q_packed, prefix_k, prefix_v, ck_packed, cv_packed, cu_q, cu_prefix, sm_scale=sm_scale)
    output = packed_out.view(q_batch, canvas, packed_out.shape[2], packed_out.shape[3])
    if prefix_k.numel() == 0:
        output = output + (encoder_key_states.sum() + encoder_value_states.sum()) * 0
    return output


def hole_decoder_attention(
    query_states: torch.Tensor,
    encoder_key_states: torch.Tensor,
    encoder_value_states: torch.Tensor,
    canvas_key_states: torch.Tensor,
    canvas_value_states: torch.Tensor,
    clean_lo: torch.Tensor,
    clean_hi: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    return _load_hole_kernel()(
        query_states,
        encoder_key_states,
        encoder_value_states,
        canvas_key_states,
        canvas_value_states,
        clean_lo,
        clean_hi,
        sm_scale,
    )


def canvas_visible_intervals(encoder_visible: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if encoder_visible.dim() != 3:
        raise ValueError(f"`encoder_visible` must be (B, K, cache_len), got {tuple(encoder_visible.shape)}.")
    visible = encoder_visible.bool()
    cache_length = visible.shape[-1]
    positions = torch.arange(cache_length, device=visible.device)
    any_visible = visible.any(dim=-1)
    first = torch.where(visible, positions, torch.full_like(positions, cache_length)).amin(dim=-1)
    last = torch.where(visible, positions, torch.full_like(positions, -1)).amax(dim=-1)
    lo = torch.where(any_visible, first, torch.zeros_like(first))
    hi = torch.where(any_visible, last + 1, torch.zeros_like(last))
    if not torch.equal(visible.sum(dim=-1), hi - lo):
        raise ValueError("A canvas's visible encoder positions are not one contiguous run (`flat_seq`).")
    return lo.to(torch.int32), hi.to(torch.int32)


def sliding_visible_intervals(
    lo: torch.Tensor, hi: torch.Tensor, sliding_window: int | None
) -> tuple[torch.Tensor, torch.Tensor]:
    if sliding_window is None or sliding_window <= 0:
        return lo, hi
    narrowed = torch.maximum(lo, hi - (sliding_window - 1))
    return torch.minimum(narrowed, hi).to(torch.int32), hi


def dense_hole_mask(lo: torch.Tensor, hi: torch.Tensor, cache_length: int, canvas_length: int) -> torch.Tensor:
    batch, canvases = lo.shape
    device = lo.device
    tokens = canvases * canvas_length
    canvas_of_query = torch.arange(tokens, device=device) // canvas_length
    keys = torch.arange(cache_length, device=device)
    clean = (keys >= lo[:, canvas_of_query].unsqueeze(-1)) & (keys < hi[:, canvas_of_query].unsqueeze(-1))
    canvas_of_key = torch.arange(tokens, device=device) // canvas_length
    noise = (canvas_of_query.unsqueeze(-1) == canvas_of_key.unsqueeze(0)).unsqueeze(0).expand(batch, tokens, tokens)
    return torch.cat([clean, noise], dim=-1).unsqueeze(1)


def packed_canvas_positions(
    lo: torch.Tensor, hi: torch.Tensor, cu_seqlens: torch.Tensor, canvas_length: int
) -> torch.Tensor:
    if lo.shape != hi.shape or lo.dim() != 2 or lo.shape[0] != 1:
        raise ValueError(f"invalid packed interval shapes lo={tuple(lo.shape)}, hi={tuple(hi.shape)}.")
    bounds = cu_seqlens.to(device=lo.device, dtype=torch.int64)
    starts, ends = bounds[:-1], bounds[1:]
    low, high = lo.to(torch.int64), hi.to(torch.int64)
    if not bool((high > low).all()):
        raise ValueError("canvases of a packed row must see a non-empty encoder cache run.")
    owner = (torch.searchsorted(bounds, low.reshape(-1), right=True) - 1).clamp_(0, starts.numel() - 1)
    if not bool((high.reshape(-1) <= ends[owner]).all()):
        raise ValueError("canvases of a packed row must not straddle sample boundaries.")
    owner = owner.reshape(lo.shape)
    visible_prefix_length = high - starts[owner]
    block = torch.arange(canvas_length, device=lo.device, dtype=torch.int64)
    return (visible_prefix_length.unsqueeze(-1) + block).reshape(1, -1)


def should_use_hole_kernel(config: DiffusionGemmaTextConfig, device: torch.device, dropout: float) -> bool:
    if not getattr(config, "attn_dg_prefix", False):
        return False
    if dropout:
        raise ValueError("`attn_dg_prefix` with `flat_seq` cannot apply attention dropout.")
    if device.type != "cuda" and get_parallel_state().sp_enabled:
        raise ValueError("sequence parallelism requires CUDA for the Triton hole kernel.")
    return device.type == "cuda"


# ── Building blocks ───────────────────────────────────────────────────────────


class DiffusionGemmaRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, with_scale: bool = True):
        super().__init__()
        self.eps = eps
        self.with_scale = with_scale
        if self.with_scale:
            self.weight = nn.Parameter(torch.ones(dim), requires_grad=True)

    def _norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        mean_squared = hidden_states.pow(2).mean(-1, keepdim=True) + self.eps
        return hidden_states * torch.pow(mean_squared, -0.5)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normed_output = self._norm(hidden_states.float())
        if self.with_scale:
            normed_output = normed_output * self.weight.float()
        return normed_output.type_as(hidden_states)


class DiffusionGemmaClippableLinear(nn.Module):
    def __init__(self, config: PreTrainedConfig, in_features: int, out_features: int) -> None:
        super().__init__()
        self.use_clipped_linears = config.use_clipped_linears
        self.linear = nn.Linear(in_features, out_features, bias=False)
        if self.use_clipped_linears:
            self.register_buffer("input_min", torch.tensor(-float("inf")))
            self.register_buffer("input_max", torch.tensor(float("inf")))
            self.register_buffer("output_min", torch.tensor(-float("inf")))
            self.register_buffer("output_max", torch.tensor(float("inf")))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.use_clipped_linears:
            hidden_states = torch.clamp(hidden_states, self.input_min, self.input_max)
        hidden_states = self.linear(hidden_states)
        if self.use_clipped_linears:
            hidden_states = torch.clamp(hidden_states, self.output_min, self.output_max)
        return hidden_states


class DiffusionGemmaTextRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, config: DiffusionGemmaTextConfig, device: Any = None, layer_type: Any = None):
        del layer_type
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.config = config
        self.layer_types = set(config.layer_types)
        self.rope_init_fns: dict[str, Callable[..., tuple[torch.Tensor, float]]] = {}
        self.rope_type: dict[str, str] = {}

        for lt in self.layer_types:
            rope_params = self.config.rope_parameters[lt]
            if rope_params is None:
                continue
            rope_type = rope_params["rope_type"]
            rope_init_fn = (
                ROPE_INIT_FUNCTIONS[rope_type] if rope_type != "default" else self.compute_default_rope_parameters
            )
            self.rope_init_fns[lt] = rope_init_fn
            self.rope_type[lt] = rope_type

            rope_init_fn_kwargs: dict[str, Any] = {"device": device, "layer_type": lt}
            if lt == "full_attention" and rope_type == "proportional":
                rope_init_fn_kwargs["head_dim_key"] = "global_head_dim"

            curr_inv_freq, curr_attention_scaling = rope_init_fn(self.config, **rope_init_fn_kwargs)
            self.register_buffer(f"{lt}_inv_freq", curr_inv_freq, persistent=False)
            self.register_buffer(f"{lt}_original_inv_freq", curr_inv_freq.clone(), persistent=False)
            setattr(self, f"{lt}_attention_scaling", curr_attention_scaling)

    @staticmethod
    def compute_default_rope_parameters(
        config: DiffusionGemmaTextConfig | None = None,
        device: torch.device | None = None,
        seq_len: int | None = None,
        layer_type: str | None = None,
    ) -> tuple[torch.Tensor, float]:
        del seq_len
        base = config.rope_parameters[layer_type]["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, 1.0

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor, layer_type: str | None = None):
        inv_freq = getattr(self, f"{layer_type}_inv_freq")
        attention_scaling = getattr(self, f"{layer_type}_attention_scaling")
        inv_freq_expanded = inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * attention_scaling
            sin = emb.sin() * attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class DiffusionGemmaText4MLP(nn.Module):
    def __init__(self, config: DiffusionGemmaTextConfig, layer_idx: int):
        del layer_idx
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_activation]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class DiffusionGemmaTextRouter(nn.Module):
    def __init__(self, config: DiffusionGemmaTextConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.scalar_root_size = self.hidden_size**-0.5
        self.eps = config.rms_norm_eps
        self.norm = DiffusionGemmaRMSNorm(self.hidden_size, eps=self.eps, with_scale=False)
        self.proj = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.scale = nn.Parameter(torch.ones(self.hidden_size))
        self.per_expert_scale = nn.Parameter(torch.ones(config.num_experts))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = self.norm(hidden_states)
        hidden_states = hidden_states * self.scale * self.scalar_root_size
        expert_scores = self.proj(hidden_states)
        router_probabilities = nn.functional.softmax(expert_scores, dim=-1, dtype=torch.float32)
        top_k_weights, top_k_index = torch.topk(router_probabilities, k=self.config.top_k_experts, dim=-1)
        top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = top_k_weights * self.per_expert_scale[top_k_index]
        return router_probabilities, top_k_weights, top_k_index


class DiffusionGemmaTextExperts(nn.Module):
    def __init__(self, config: DiffusionGemmaTextConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.hidden_activation = config.hidden_activation
        self.act_fn = ACT2FN[config.hidden_activation]
        moe_impl = getattr(getattr(config, "ops_config", None), "moe_implementation", None) or "eager"
        self.veomni_moe = VeomniOp("moe_experts", "standard", moe_impl)

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        unused = self.gate_up_proj.new_empty(0)
        routing_weights = top_k_weights if self.veomni_moe.impl == "eager" else top_k_weights.to(hidden_states.dtype)
        return self.veomni_moe(
            hidden_states,
            routing_weights,
            top_k_index,
            unused,
            unused,
            self.down_proj,
            self.gate_up_proj,
            num_experts=self.num_experts,
            activation=self.hidden_activation,
        )


class SealableCache(DynamicCache):
    """A ``DynamicCache`` that stops accepting writes once prefill ends (for encoder recompute)."""

    sealed = False
    truncate_sliding = True

    def __init__(self, *args: Any, truncate_sliding: bool = True, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.truncate_sliding = truncate_sliding
        if truncate_sliding:
            return
        self.layers = [
            DynamicLayer() if isinstance(layer, DynamicSlidingWindowLayer) else layer for layer in self.layers
        ]

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.sealed:
            return key_states, value_states
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)


class _UnshardForRecompute:
    def __init__(self, module: nn.Module, inner: AbstractContextManager):
        self._module = module
        self._inner = inner

    def __enter__(self):
        for submodule in self._module.modules():
            if not isinstance(submodule, FSDPModule):
                continue
            group = submodule._get_fsdp_state()._fsdp_param_group
            if group is None or group.is_unsharded:
                continue
            submodule.unshard()
            torch.autograd.Variable._execution_engine.queue_callback(submodule.reshard)
        self._inner.__enter__()
        return self

    def __exit__(self, *exc_info: Any):
        return self._inner.__exit__(*exc_info)


class DiffusionGemmaCacheAwareCheckpointLayer(nn.Module):
    """Gradient checkpointing layer that preserves ``past_key_values`` under non-reentrant recompute."""

    gradient_checkpointing = False

    def _recompute_context_fn(self):
        configured = getattr(self._gradient_checkpointing_func, "keywords", {}).get("context_fn")
        forward_context, recompute_context = configured() if configured is not None else (nullcontext(), nullcontext())
        return forward_context, _UnshardForRecompute(self, recompute_context)

    def __call__(self, *args: Any, **kwargs: Any):
        if self.gradient_checkpointing and self.training:
            if getattr(self._gradient_checkpointing_func, "keywords", {}).get("use_reentrant"):
                raise ValueError(
                    "DiffusionGemma requires non-reentrant gradient checkpointing "
                    "(`train.gradient_checkpointing.enable_reentrant=false`)."
                )
            return self._gradient_checkpointing_func(
                partial(super().__call__, **kwargs), *args, context_fn=self._recompute_context_fn
            )
        return super().__call__(*args, **kwargs)


def expand_self_conditioning_mask(mask: torch.Tensor, batch_size: int, sequence_length: int) -> torch.Tensor:
    flags = mask.reshape(-1)
    n_samples = flags.numel()
    if n_samples == batch_size:
        return flags.view(batch_size, 1, 1)
    if batch_size < 1 or n_samples % batch_size != 0:
        raise ValueError(f"`self_conditioning_mask` has {n_samples} flags for batch {batch_size}.")
    canvases_per_row = n_samples // batch_size
    if sequence_length % canvases_per_row != 0:
        raise ValueError(f"sequence_length {sequence_length} is not divisible by {canvases_per_row}.")
    canvas_length = sequence_length // canvases_per_row
    return flags.view(batch_size, canvases_per_row).repeat_interleave(canvas_length, dim=-1).unsqueeze(-1)


class DiffusionGemmaSelfConditioning(nn.Module):
    def __init__(self, config: DiffusionGemmaTextConfig):
        super().__init__()
        hidden_size = config.hidden_size
        intermediate_size = config.intermediate_size
        self.pre_norm = DiffusionGemmaRMSNorm(hidden_size, eps=config.rms_norm_eps)
        self.post_norm = DiffusionGemmaRMSNorm(hidden_size, eps=config.rms_norm_eps, with_scale=False)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_activation]

    def forward(self, inputs_embeds: torch.Tensor, self_conditioning_signal: torch.Tensor) -> torch.Tensor:
        normed = self.pre_norm(self_conditioning_signal)
        sc_signal = self.down_proj(self.act_fn(self.gate_proj(normed)) * self.up_proj(normed))
        return self.post_norm(inputs_embeds + sc_signal)


# ── Mask & canvas batching helpers ────────────────────────────────────────────


def _get_block_sequence_ids_for_mask(mm_token_type_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
    mm_token_type_ids = mm_token_type_ids.to(device)
    is_vision = (mm_token_type_ids == 1) | (mm_token_type_ids == 2)
    is_prev_vision = torch.roll(is_vision, shifts=1, dims=-1)
    is_prev_vision[..., 0] = False
    new_vision_starts = is_vision & ~is_prev_vision
    vision_group_ids = torch.cumsum(new_vision_starts.int(), dim=1) - 1
    return torch.where(is_vision, vision_group_ids, -1)


def _create_encoder_masks_for_generate(
    config: PreTrainedConfig,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    past_key_values: Cache | None,
    position_ids: torch.Tensor | None,
    mm_token_type_ids: torch.Tensor | None = None,
) -> dict[str, Any]:
    text_cfg = config.get_text_config()
    mask_kwargs: dict[str, Any] = {
        "config": text_cfg,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "cache": past_key_values,
        "position_ids": position_ids,
    }
    if getattr(text_cfg, "use_bidirectional_attention", None) == "vision":
        block_sequence_ids = torch.full([*inputs_embeds.size()[:-1]], -1, device=inputs_embeds.device)
        if mm_token_type_ids is not None:
            block_sequence_ids = _get_block_sequence_ids_for_mask(mm_token_type_ids, device=inputs_embeds.device)
        mask_kwargs["block_sequence_ids"] = block_sequence_ids
    with uncompiled_block_masks(text_cfg._attn_implementation in _FLEX_ATTENTION_IMPLS):
        return create_masks_for_generate(**mask_kwargs)


def _cache_truncates_sliding(past_key_values: Cache) -> bool:
    return any(isinstance(layer, DynamicSlidingWindowLayer) for layer in getattr(past_key_values, "layers", ()))


def _sliding_encoder_keys(encoder_visible: torch.Tensor, sliding_window: int) -> torch.Tensor:
    encoder_len = encoder_visible.shape[-1]
    idx = torch.arange(encoder_len, device=encoder_visible.device)
    last = (encoder_visible.to(idx.dtype) * idx).amax(dim=-1)
    start = (last - (sliding_window - 1) + 1).clamp(min=0)
    return encoder_visible & (idx.unsqueeze(0) >= start.unsqueeze(1))


def _encoder_hides_a_suffix(encoder_visible: torch.Tensor) -> bool:
    seen_one = encoder_visible.cummax(dim=-1).values.bool()
    return bool((~encoder_visible & seen_one).any())


def _diffusion_decoder_block_mask(valid_keys: torch.Tensor, q_length: int):
    with uncompiled_block_masks():
        return flex_attention_mask(
            batch_size=valid_keys.shape[0],
            q_length=q_length,
            kv_length=valid_keys.shape[-1],
            mask_function=bidirectional_mask_function,
            attention_mask=valid_keys,
            device=valid_keys.device,
        )


def _create_diffusion_decoder_attention_mask(
    config: DiffusionGemmaTextConfig,
    inputs_embeds: torch.Tensor,
    past_key_values: Cache,
    decoder_attention_mask: torch.Tensor | dict | None = None,
) -> dict[str, torch.Tensor | None]:
    batch_size, canvas_length, _ = inputs_embeds.shape
    if past_key_values is None:
        raise ValueError("`past_key_values` must be a `Cache` instance in decoder mask creation.")
    if past_key_values.is_compileable and decoder_attention_mask is None:
        raise ValueError("static-shaped cache requires `decoder_attention_mask`.")

    backend_applies_sliding_window = config._attn_implementation not in (
        *_SDPA_ATTENTION_IMPLS,
        "eager",
        *_FLEX_ATTENTION_IMPLS,
    )
    has_sliding_layers = "sliding_attention" in (getattr(config, "layer_types", None) or ())
    if backend_applies_sliding_window or not has_sliding_layers:
        if decoder_attention_mask is None or (not past_key_values.is_compileable and decoder_attention_mask.all()):
            return {"full_attention": None, "sliding_attention": None}
    elif decoder_attention_mask is None:
        decoder_attention_mask = torch.ones(
            (batch_size, past_key_values.get_seq_length() + canvas_length),
            dtype=torch.bool,
            device=inputs_embeds.device,
        )

    valid_cache_tokens = past_key_values.get_seq_length()
    full_cache_kv_length = _decoder_cache_span(past_key_values)
    full_kv_length = full_cache_kv_length + canvas_length
    if decoder_attention_mask.shape != (batch_size, full_kv_length):
        raise ValueError(
            f"Expected `decoder_attention_mask` shape {(batch_size, full_kv_length)}, "
            f"got {tuple(decoder_attention_mask.shape)}."
        )
    if (decoder_attention_mask.sum(dim=-1) > valid_cache_tokens + canvas_length).any():
        raise ValueError("`decoder_attention_mask` has more 1s than cached + canvas tokens.")

    full_valid_keys = decoder_attention_mask.bool()
    encoder_visible = full_valid_keys[:, :full_cache_kv_length]
    if _cache_truncates_sliding(past_key_values):
        if _encoder_hides_a_suffix(encoder_visible):
            raise ValueError("decoder mask hides a suffix on a truncated sliding cache.")
        if valid_cache_tokens >= config.sliding_window:
            sliding_start_idx = (
                valid_cache_tokens - config.sliding_window
                if past_key_values.is_compileable
                else valid_cache_tokens - config.sliding_window + 1
            )
            sliding_end_idx = valid_cache_tokens
        else:
            sliding_start_idx = 0
            sliding_end_idx = (
                min(config.sliding_window, past_key_values.max_cache_len)
                if past_key_values.is_compileable
                else valid_cache_tokens
            )
        sliding_valid_keys = torch.nn.functional.pad(
            full_valid_keys[:, sliding_start_idx:sliding_end_idx], (0, canvas_length), value=True
        )
    else:
        sliding_valid_keys = torch.cat(
            [
                _sliding_encoder_keys(encoder_visible, config.sliding_window),
                full_valid_keys[:, full_cache_kv_length:],
            ],
            dim=-1,
        )

    if config._attn_implementation in _FLEX_ATTENTION_IMPLS:
        return {
            "full_attention": _diffusion_decoder_block_mask(full_valid_keys, canvas_length),
            "sliding_attention": _diffusion_decoder_block_mask(sliding_valid_keys, canvas_length),
        }

    def to_4d(valid_keys: torch.Tensor) -> torch.Tensor:
        mask = valid_keys[:, None, None, :].expand(batch_size, 1, canvas_length, valid_keys.shape[-1])
        if config._attn_implementation != "eager":
            return mask
        return torch.zeros(mask.shape, dtype=inputs_embeds.dtype, device=mask.device).masked_fill_(
            ~mask, torch.finfo(inputs_embeds.dtype).min
        )

    return {"full_attention": to_4d(full_valid_keys), "sliding_attention": to_4d(sliding_valid_keys)}


def _repeat_cache_onto_canvas_rows(
    keys: torch.Tensor, values: torch.Tensor, query_rows: int, canvas_groups: int
) -> tuple[torch.Tensor, torch.Tensor]:
    cache_rows = keys.shape[0]
    if query_rows != cache_rows * canvas_groups:
        raise ValueError(
            f"The decoder has {query_rows} rows against an encoder cache of {cache_rows} and "
            f"{canvas_groups} canvases per cached sample."
        )
    if canvas_groups == 1:
        return keys, values
    return keys.repeat_interleave(canvas_groups, dim=0), values.repeat_interleave(canvas_groups, dim=0)


def _canvas_mode(config: Any) -> str:
    return "flat_seq" if config.canvas_batching == "flat_seq_pack" else config.canvas_batching


def _packs_samples(config: Any, pack_samples: bool) -> bool:
    return bool(pack_samples) or config.canvas_batching == "flat_seq_pack"


def _decoder_positions_from_context_mask(
    decoder_attention_mask: torch.Tensor, cache_length: int, canvas_length: int
) -> torch.Tensor:
    if decoder_attention_mask.ndim == 2:
        visible = decoder_attention_mask.unsqueeze(1)
        squeeze_canvas = True
    elif decoder_attention_mask.ndim == 3:
        visible = decoder_attention_mask
        squeeze_canvas = False
    else:
        raise ValueError(f"expected 2D or 3D decoder mask, got {tuple(decoder_attention_mask.shape)}.")
    expected_width = cache_length + canvas_length
    if visible.shape[-1] != expected_width:
        raise ValueError(f"expected mask width {expected_width}, got {visible.shape[-1]}.")
    if not visible[..., cache_length:].bool().all():
        raise ValueError("canvas half of decoder mask must be all ones.")
    encoder_visible = visible[..., :cache_length].bool()
    cache_positions = torch.arange(cache_length, device=visible.device)
    visible_hi = torch.where(encoder_visible, cache_positions, torch.full_like(cache_positions, -1)).amax(dim=-1) + 1
    block = torch.arange(canvas_length, device=visible.device, dtype=torch.long)
    positions = visible_hi.to(torch.long).unsqueeze(-1) + block
    return positions[:, 0] if squeeze_canvas else positions


def _decoder_cache_span(past_key_values: Cache) -> int:
    if past_key_values.is_compileable:
        return past_key_values.max_cache_len
    return full_cache_length(past_key_values.get_seq_length())


def _flat_seq_encoder_visibility(
    decoder_attention_mask: torch.Tensor | None,
    batch_size: int,
    num_canvases: int,
    canvas_length: int,
    cache_length: int,
    device: torch.device,
) -> torch.Tensor:
    if decoder_attention_mask is None:
        return torch.ones(batch_size, num_canvases, cache_length, dtype=torch.bool, device=device)
    expected = (batch_size, num_canvases, cache_length + canvas_length)
    if decoder_attention_mask.ndim != 3 or tuple(decoder_attention_mask.shape) != expected:
        raise ValueError(f"expected decoder mask shape {expected}, got {tuple(decoder_attention_mask.shape)}.")
    mask = decoder_attention_mask.bool()
    if not mask[..., cache_length:].all():
        raise ValueError("canvas half of decoder mask must be all ones.")
    return mask[..., :cache_length]


def _flat_seq_sdpa_mask(
    text_config: DiffusionGemmaTextConfig,
    lo: torch.Tensor,
    hi: torch.Tensor,
    cache_length: int,
    canvas_length: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    mask = dense_hole_mask(lo, hi, cache_length, canvas_length)
    if text_config._attn_implementation != "eager":
        return mask
    return torch.zeros(mask.shape, dtype=dtype, device=mask.device).masked_fill_(~mask, torch.finfo(dtype).min)


def _fold_canvas_axis(
    tensor: torch.Tensor | None, batch_size: int, num_canvases: int, *, stacked_ndim: int
) -> torch.Tensor | None:
    if tensor is None:
        return None
    if tensor.ndim == stacked_ndim:
        if tensor.shape[0] != batch_size or tensor.shape[1] != num_canvases:
            raise ValueError(f"expected leading shape ({batch_size}, {num_canvases}), got {tuple(tensor.shape)}.")
        return tensor.reshape(batch_size * num_canvases, *tensor.shape[2:])
    if tensor.shape[0] != batch_size:
        raise ValueError(f"expected {batch_size} decoder rows, got {tensor.shape[0]}.")
    return tensor.repeat_interleave(num_canvases, dim=0)


def _fold_self_conditioning_flags(
    self_conditioning_mask: torch.Tensor | None, batch_size: int, num_canvases: int
) -> torch.Tensor | None:
    if self_conditioning_mask is None:
        return None
    flags = self_conditioning_mask.reshape(-1)
    if flags.numel() == batch_size * num_canvases:
        return flags
    if flags.numel() == batch_size:
        return flags.repeat_interleave(num_canvases)
    raise ValueError(
        f"`self_conditioning_mask` has {flags.numel()} flags for batch {batch_size} and {num_canvases} canvases."
    )


# ── Single-stack shared encoder/decoder backbone ──────────────────────────────


class _EncoderLayerScalar(nn.Module):
    """Per-layer 1-float encoder residual scalar buffer (no learnable parameters)."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("layer_scalar", torch.ones(1))


class DiffusionGemmaSharedTextAttention(nn.Module):
    """Single attention weight set shared by DiffusionGemma's encoder and decoder passes."""

    def __init__(self, config: DiffusionGemmaTextConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx] if hasattr(config, "layer_types") else None
        self.is_sliding = self.layer_type == "sliding_attention"
        self.sliding_window = config.sliding_window if self.is_sliding else None
        self.encoder_is_causal = config.use_bidirectional_attention != "all"
        self.is_causal = self.encoder_is_causal

        self.head_dim = config.global_head_dim if not self.is_sliding and config.global_head_dim else config.head_dim
        num_key_value_heads = config.num_global_key_value_heads if not self.is_sliding else config.num_key_value_heads
        self.num_key_value_groups = config.num_attention_heads // num_key_value_heads
        self.scaling = 1.0
        self.attention_dropout = self.config.attention_dropout

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(config.hidden_size, num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = (
            nn.Linear(config.hidden_size, num_key_value_heads * self.head_dim, bias=config.attention_bias)
            if self.is_sliding
            else None
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )

        self.q_norm = DiffusionGemmaRMSNorm(dim=self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = DiffusionGemmaRMSNorm(dim=self.head_dim, eps=config.rms_norm_eps)
        self.v_norm = DiffusionGemmaRMSNorm(dim=self.head_dim, eps=config.rms_norm_eps, with_scale=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        *,
        mode: str = "decoder",
        packed_segments: tuple[torch.Tensor, int] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings

        query_states = self.q_proj(hidden_states).view(hidden_shape)
        query_states = self.q_norm(query_states)
        query_states = apply_rotary_pos_emb(query_states, cos, sin, unsqueeze_dim=2)
        query_states = query_states.transpose(1, 2)

        key_states = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else key_states

        key_states = self.k_norm(key_states)
        key_states = apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim=2)
        key_states = key_states.transpose(1, 2)

        value_states = self.v_norm(value_states)
        value_states = value_states.transpose(1, 2)

        if mode == "encoder":
            return self._forward_encoder(
                query_states,
                key_states,
                value_states,
                input_shape=input_shape,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                packed_segments=packed_segments,
                **kwargs,
            )
        return self._forward_decoder(
            query_states,
            key_states,
            value_states,
            input_shape=input_shape,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            **kwargs,
        )

    def _forward_encoder(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *,
        input_shape: tuple[int, ...],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None,
        packed_segments: tuple[torch.Tensor, int] | None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        if packed_segments is not None:
            cu_seqlens, max_seqlen = packed_segments
            attn_output = varlen_encoder_attention(
                query_states,
                key_states,
                value_states,
                cu_seqlens,
                max_seqlen,
                head_dim=self.head_dim,
                sliding_window=self.sliding_window,
                sm_scale=self.scaling,
            )
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            return self.o_proj(attn_output), None

        attention_interface: Callable = resolve_attention_interface(
            self.config, self.head_dim, eager_attention_forward
        )
        if self.config._attn_implementation in _FLEX_ATTENTION_IMPLS:
            kwargs.setdefault("kernel_options", flex_kernel_options_for(self.head_dim, query_states.device))
            query_states, key_states, value_states = one_layout_for_flex(query_states, key_states, value_states)

        self.is_causal = self.encoder_is_causal
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            is_causal=self.encoder_is_causal,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), attn_weights

    def _forward_decoder(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *,
        input_shape: tuple[int, ...],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        canvas_groups = kwargs.pop("canvas_groups", 1)
        canvas_interval = kwargs.pop("canvas_interval", None)
        if past_key_values is not None:
            encoder_key_states = past_key_values.layers[self.layer_idx].keys
            encoder_value_states = past_key_values.layers[self.layer_idx].values
            dropout = self.attention_dropout if self.training else 0.0
            if canvas_interval is not None:
                clean_lo, clean_hi = canvas_interval
                sharded_heads = get_parallel_state().sp_enabled
                if sharded_heads:
                    (
                        query_states,
                        key_states,
                        value_states,
                        encoder_key_states,
                        encoder_value_states,
                    ) = ulysses_decoder_split(
                        query_states, key_states, value_states, encoder_key_states, encoder_value_states
                    )
                attn_output = hole_decoder_attention(
                    query_states,
                    encoder_key_states,
                    encoder_value_states,
                    key_states,
                    value_states,
                    clean_lo,
                    clean_hi,
                    sm_scale=self.scaling,
                )
                if sharded_heads:
                    attn_output = gather_attention_heads(attn_output)
                attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                return self.o_proj(attn_output), None

            if should_use_dg_prefix_decoder(self.config, query_states, dropout):
                refuse_decoder_path_under_sequence_parallelism(
                    "`attn_dg_prefix` on the decoder",
                    "it gathers each canvas's visible prefix out of the cache in one piece.",
                )
                encoder_visible = encoder_visible_from_decoder_mask(
                    attention_mask,
                    encoder_key_states.shape[2],
                    query_states.shape[0],
                    query_states.device,
                    sliding_window=self.sliding_window if attention_mask is None else None,
                )
                attn_output = dg_prefix_decoder_attention(
                    query_states,
                    key_states,
                    value_states,
                    encoder_key_states,
                    encoder_value_states,
                    encoder_visible,
                    sm_scale=self.scaling,
                    canvas_groups=canvas_groups,
                )
                attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                return self.o_proj(attn_output), None

            refuse_decoder_path_under_sequence_parallelism(
                "the decoder's concatenated cache path",
                "it appends the cache to the canvas keys and lets the attention backend mask the pair.",
            )
            encoder_key_states, encoder_value_states = _repeat_cache_onto_canvas_rows(
                encoder_key_states, encoder_value_states, query_states.shape[0], canvas_groups
            )
            key_states = torch.cat([encoder_key_states, key_states], dim=2)
            value_states = torch.cat([encoder_value_states, value_states], dim=2)

        attention_interface: Callable = resolve_attention_interface(
            self.config, self.head_dim, eager_attention_forward
        )
        if self.config._attn_implementation in _FLEX_ATTENTION_IMPLS:
            kwargs.setdefault("kernel_options", flex_kernel_options_for(self.head_dim, query_states.device))
            query_states, key_states, value_states = one_layout_for_flex(query_states, key_states, value_states)

        self.is_causal = False
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            is_causal=False,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


class DiffusionGemmaSharedTextLayer(DiffusionGemmaCacheAwareCheckpointLayer):
    """Single DiffusionGemma transformer block reused by both encoder and decoder passes."""

    def __init__(self, config: DiffusionGemmaTextConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.self_attn = DiffusionGemmaSharedTextAttention(config=config, layer_idx=layer_idx)
        self.mlp = DiffusionGemmaText4MLP(config, layer_idx)
        self.input_layernorm = DiffusionGemmaRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DiffusionGemmaRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = DiffusionGemmaRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = DiffusionGemmaRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.register_buffer("layer_scalar", torch.ones(1))

        self.router = DiffusionGemmaTextRouter(config)
        self.experts = DiffusionGemmaTextExperts(config)
        self.post_feedforward_layernorm_1 = DiffusionGemmaRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm_2 = DiffusionGemmaRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm_2 = DiffusionGemmaRMSNorm(self.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        *,
        mode: str = "decoder",
        **kwargs: Any,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            mode=mode,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states_1 = self.post_feedforward_layernorm_1(hidden_states)

        hidden_states_flat = residual.reshape(-1, residual.shape[-1])
        hidden_states_2_for_experts = self.pre_feedforward_layernorm_2(hidden_states_flat)
        _, top_k_weights, top_k_index = self.router(hidden_states_flat)
        hidden_states_2 = self.experts(hidden_states_2_for_experts, top_k_index, top_k_weights)
        hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2.reshape(residual.shape))

        hidden_states = self.post_feedforward_layernorm(hidden_states_1 + hidden_states_2)
        hidden_states = residual + hidden_states

        if mode == "decoder":
            hidden_states *= self.layer_scalar
        return hidden_states


class DiffusionGemmaSharedBackbone(nn.Module):
    """Single set of transformer layers, norm, RoPE, and self-conditioning MLP."""

    def __init__(self, config: DiffusionGemmaConfig) -> None:
        super().__init__()
        self.config = config
        self.text_config = config.text_config
        self.layers = nn.ModuleList(
            [
                DiffusionGemmaSharedTextLayer(self.text_config, layer_idx)
                for layer_idx in range(self.text_config.num_hidden_layers)
            ]
        )
        self.norm = DiffusionGemmaRMSNorm(self.text_config.hidden_size, eps=self.text_config.rms_norm_eps)
        self.rotary_emb = DiffusionGemmaTextRotaryEmbedding(self.text_config)
        self.self_conditioning = DiffusionGemmaSelfConditioning(self.text_config)
        self.unique_layer_types = set(self.text_config.layer_types)


def _merge_image_embeds(
    encoder_inputs_embeds: torch.FloatTensor | None,
    image_embeds: torch.FloatTensor | None,
    image_mask: torch.BoolTensor | None,
) -> torch.FloatTensor | None:
    if encoder_inputs_embeds is None or image_embeds is None:
        return encoder_inputs_embeds
    if image_mask is None:
        raise ValueError("DiffusionGemmaLlm requires `image_mask` when merging `image_embeds`.")
    feats = image_embeds.to(device=encoder_inputs_embeds.device, dtype=encoder_inputs_embeds.dtype)
    expanded_mask = image_mask.to(encoder_inputs_embeds.device).unsqueeze(-1).expand_as(encoder_inputs_embeds)
    if encoder_inputs_embeds[expanded_mask].numel() != feats.numel():
        raise ValueError(
            f"Image features and image tokens do not match: tokens={int(image_mask.sum())}, features={feats.shape}."
        )
    return encoder_inputs_embeds.masked_scatter(expanded_mask, feats)


_SELF_COND_KEYS = (
    "encoder_inputs_embeds",
    "decoder_inputs_embeds",
    "image_embeds",
    "image_mask",
    "attention_mask",
    "position_ids",
    "mm_token_type_ids",
    "decoder_attention_mask",
    "decoder_position_ids",
    "pack_samples",
    "self_conditioning_active",
    "self_conditioning_batch_invariant",
)

_FORWARD_KEYS = (
    "encoder_inputs_embeds",
    "decoder_inputs_embeds",
    "image_embeds",
    "dummy_image_embeds",
    "image_mask",
    "attention_mask",
    "position_ids",
    "mm_token_type_ids",
    "decoder_attention_mask",
    "decoder_position_ids",
    "self_conditioning_embeddings",
    "self_conditioning_mask",
    "pack_samples",
)


class TrainingMixin(TrainingModuleMixin):
    """Filter inputs for ``self_cond`` and ``forward`` and declare DiffusionGemma's EP plan."""

    @pre_forward("self_cond")
    def self_cond_pre(self, **kwargs: Any) -> dict[str, Any]:
        return {k: kwargs[k] for k in _SELF_COND_KEYS if k in kwargs}

    @pre_forward("forward")
    def forward_pre(self, **kwargs: Any) -> dict[str, Any]:
        return {k: kwargs[k] for k in _FORWARD_KEYS if k in kwargs}

    def get_parallel_plan(self) -> ParallelPlan:
        """Shard the single shared expert weight stack along the expert axis — no retie needed."""
        return ParallelPlan(
            extra_parallel_plan={
                "ep": {
                    "decoder.layers.*.experts.gate_up_proj": Shard(0),
                    "decoder.layers.*.experts.down_proj": Shard(0),
                }
            },
        )


class DiffusionGemmaLlm(TrainingMixin, BaseMixin, InferenceModuleMixin, PretrainedOmniModule):
    """Single-stack shared encoder/decoder transformer backbone for DiffusionGemma."""

    config_class = DiffusionGemmaLlmConfig
    base_model_prefix = "diffusion_gemma_llm"
    main_input_name = "encoder_inputs_embeds"
    _no_split_modules = ["DiffusionGemmaSharedTextLayer"]
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_attention_backend = True

    def __init__(self, config: DiffusionGemmaLlmConfig):
        super().__init__(config)
        config._sync_backbone_config()
        self.config = config
        inner_cfg = copy.deepcopy(config.backbone_config)
        inner_cfg.vision_config = None
        if config._attn_implementation is not None:
            inner_cfg._attn_implementation = config._attn_implementation
            inner_cfg.text_config._attn_implementation = config._attn_implementation
        self._inner_config: DiffusionGemmaConfig = inner_cfg
        self.decoder = DiffusionGemmaSharedBackbone(inner_cfg)
        self.encoder_layers = nn.ModuleList(
            [_EncoderLayerScalar() for _ in range(inner_cfg.text_config.num_hidden_layers)]
        )
        self._infer_kv_cache: Any = None
        self._infer_context_mask: torch.Tensor | None = None
        self.post_init()
        if getattr(inner_cfg, "freeze_router", False):
            self.freeze_router_params()

    def freeze_router_params(self) -> None:
        """Freeze MoE router projections and input scales while keeping ``per_expert_scale`` trainable."""
        for layer in self.decoder.layers:
            router = getattr(layer, "router", None)
            if router is None:
                continue
            router.proj.requires_grad_(False)
            router.scale.requires_grad_(False)
            router.per_expert_scale.requires_grad_(True)

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        std = float(getattr(self._inner_config.text_config, "initializer_range", 0.02))
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, DiffusionGemmaRMSNorm):
            if getattr(module, "weight", None) is not None:
                nn.init.ones_(module.weight)
        elif isinstance(module, DiffusionGemmaTextRotaryEmbedding):
            for layer_type, rope_init_fn in module.rope_init_fns.items():
                rope_init_fn_kwargs: dict[str, Any] = {"layer_type": layer_type}
                if layer_type == "full_attention" and module.rope_type[layer_type] == "proportional":
                    rope_init_fn_kwargs["head_dim_key"] = "global_head_dim"
                curr_inv_freq, _ = rope_init_fn(module.config, **rope_init_fn_kwargs)
                getattr(module, f"{layer_type}_inv_freq").copy_(curr_inv_freq)
                getattr(module, f"{layer_type}_original_inv_freq").copy_(curr_inv_freq)
        elif isinstance(module, DiffusionGemmaTextRouter):
            nn.init.ones_(module.scale)
            nn.init.ones_(module.per_expert_scale)
        elif isinstance(module, DiffusionGemmaTextExperts):
            nn.init.normal_(module.gate_up_proj, mean=0.0, std=std)
            nn.init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, (DiffusionGemmaSharedTextLayer, _EncoderLayerScalar)):
            nn.init.ones_(module.layer_scalar)
        elif isinstance(module, DiffusionGemmaClippableLinear) and module.use_clipped_linears:
            nn.init.constant_(module.input_min, -float("inf"))
            nn.init.constant_(module.input_max, float("inf"))
            nn.init.constant_(module.output_min, -float("inf"))
            nn.init.constant_(module.output_max, float("inf"))

    def reset_local_inference_state(self) -> None:
        super().reset_local_inference_state()
        self._infer_kv_cache = None
        self._infer_context_mask = None

    def freeze_model(self) -> None:
        if getattr(self.config, "freeze", False):
            self.decoder.requires_grad_(False)

    def _run_encoder(
        self,
        inputs_embeds: torch.FloatTensor,
        *,
        attention_mask: torch.Tensor | dict | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        pack_samples: bool = False,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        text_cfg = self._inner_config.text_config
        if pack_samples:
            if isinstance(attention_mask, torch.Tensor):
                zeros = attention_mask == 0
                if bool(zeros.any()):
                    state = get_parallel_state()
                    pad_count = int(zeros.sum().item())
                    # Packed rows allow only trailing SP alignment padding (< sp_size
                    # contiguous zeros at the end of the single packed row).
                    is_valid_sp_tail = (
                        state.sp_size > 1
                        and attention_mask.dim() == 2
                        and attention_mask.shape[0] == 1
                        and pad_count < state.sp_size
                        and bool((attention_mask[:, -pad_count:] == 0).all())
                    )
                    if not is_valid_sp_tail:
                        raise ValueError(f"a packed encoder row cannot carry padding ({pad_count} zeros).")
                attention_mask = None
            if mm_token_type_ids is not None:
                raise ValueError("a packed encoder row cannot carry images (`mm_token_type_ids`).")

        if past_key_values is None:
            past_key_values = SealableCache(config=text_cfg, truncate_sliding=not self.training)

        if self.training and any(layer.gradient_checkpointing for layer in self.decoder.layers):
            if not isinstance(past_key_values, SealableCache):
                raise ValueError(
                    f"Gradient checkpointing needs a `SealableCache`, got {type(past_key_values).__name__}."
                )
            if past_key_values.get_seq_length() != 0:
                raise ValueError("Gradient checkpointing needs the encoder to prefill into an empty cache.")
        if isinstance(past_key_values, SealableCache):
            past_key_values.sealed = False

        positions_were_supplied = position_ids is not None
        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        packed_segments = None
        if pack_samples:
            if not positions_were_supplied:
                raise ValueError("packing samples needs `position_ids` that restart at 0 for each sample.")
            if attention_mask is not None:
                raise ValueError("a packed encoder row builds its own visibility and cannot honour `attention_mask`.")
            if past_key_values is not None and past_key_values.get_seq_length() != 0:
                raise ValueError("a packed encoder row must prefill into an empty cache.")
            packed_segments = encoder_segments(position_ids)
            cu_seqlens, _ = packed_segments
            total_tokens = inputs_embeds.shape[1]
            dropout = text_cfg.attention_dropout if self.training else 0.0
            if should_use_varlen_encoder(text_cfg, inputs_embeds.device, dropout):
                causal_mask_mapping = dict.fromkeys(self.decoder.unique_layer_types)
            else:
                packed_segments = None
                causal_mask_mapping = {
                    "full_attention": block_diagonal_causal_mask(cu_seqlens, total_tokens),
                    "sliding_attention": block_diagonal_causal_mask(cu_seqlens, total_tokens, text_cfg.sliding_window),
                }
        elif not isinstance(causal_mask_mapping := attention_mask, dict):
            if mm_token_type_ids is not None or getattr(text_cfg, "use_bidirectional_attention", None) == "vision":
                causal_mask_mapping = _create_encoder_masks_for_generate(
                    config=self._inner_config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    position_ids=position_ids,
                    mm_token_type_ids=mm_token_type_ids,
                )
            else:
                mask_kwargs = {
                    "config": text_cfg,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "cache": past_key_values,
                    "position_ids": position_ids,
                }
                with uncompiled_block_masks(text_cfg._attn_implementation in _FLEX_ATTENTION_IMPLS):
                    causal_mask_mapping = {
                        "full_attention": create_causal_mask(**mask_kwargs),
                        "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
                    }

        if pack_samples and get_parallel_state().sp_enabled:
            if packed_segments is None:
                raise ValueError("sequence parallelism on a packed encoder row needs varlen segment boundaries.")
            if int(packed_segments[0][-1]) != inputs_embeds.shape[1]:
                raise ValueError("`cu_seqlens` does not match packed row length.")
            inputs_embeds, position_ids = shard_packed_row(inputs_embeds, position_ids)

        hidden_states = inputs_embeds
        position_embeddings = {
            layer_type: self.decoder.rotary_emb(hidden_states, position_ids, layer_type)
            for layer_type in self.decoder.unique_layer_types
        }

        for i, layer in enumerate(self.decoder.layers[: text_cfg.num_hidden_layers]):
            layer_type = text_cfg.layer_types[i]
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings[layer_type],
                attention_mask=causal_mask_mapping[layer_type],
                position_ids=position_ids,
                past_key_values=past_key_values,
                mode="encoder",
                packed_segments=packed_segments,
                **kwargs,
            )
            hidden_states = (hidden_states * self.encoder_layers[i].layer_scalar).to(hidden_states.dtype)

        if isinstance(past_key_values, SealableCache):
            past_key_values.sealed = True

        hidden_states = self.decoder.norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values)

    def _run_decoder(
        self,
        decoder_inputs_embeds: torch.FloatTensor,
        *,
        past_key_values: Cache | None = None,
        self_conditioning_embeddings: torch.FloatTensor | None = None,
        self_conditioning_mask: torch.BoolTensor | None = None,
        decoder_attention_mask: torch.Tensor | dict | None = None,
        decoder_position_ids: torch.LongTensor | None = None,
        canvas_intervals: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        **kwargs: Any,
    ) -> BaseModelOutput:
        text_cfg = self._inner_config.text_config
        inputs_embeds = decoder_inputs_embeds

        if self_conditioning_embeddings is not None:
            if self_conditioning_embeddings.shape != inputs_embeds.shape:
                raise ValueError(
                    "`self_conditioning_embeddings` must match decoder embeddings shape, got "
                    f"{tuple(self_conditioning_embeddings.shape)} vs {tuple(inputs_embeds.shape)}."
                )
            soft_embeddings = self_conditioning_embeddings.to(inputs_embeds.dtype)
        else:
            soft_embeddings = torch.zeros_like(inputs_embeds)

        if self_conditioning_mask is not None and self_conditioning_embeddings is not None:
            mask = expand_self_conditioning_mask(
                self_conditioning_mask.to(soft_embeddings.dtype),
                soft_embeddings.shape[0],
                soft_embeddings.shape[1],
            )
            soft_embeddings = soft_embeddings * mask

        inputs_embeds = self.decoder.self_conditioning(inputs_embeds, soft_embeddings)

        if decoder_position_ids is None:
            canvas_length = inputs_embeds.shape[1]
            cache_seq_length = past_key_values.get_seq_length(layer_idx=0) if past_key_values is not None else 0
            decoder_position_ids = torch.arange(
                cache_seq_length, cache_seq_length + canvas_length, device=inputs_embeds.device, dtype=torch.long
            ).unsqueeze(0)

        if not isinstance(mask_mapping := decoder_attention_mask, dict):
            mask_mapping = _create_diffusion_decoder_attention_mask(
                config=text_cfg,
                inputs_embeds=inputs_embeds,
                past_key_values=past_key_values,
                decoder_attention_mask=decoder_attention_mask,
            )

        hidden_states = inputs_embeds
        position_embeddings = {
            layer_type: self.decoder.rotary_emb(hidden_states, decoder_position_ids, layer_type)
            for layer_type in self.decoder.unique_layer_types
        }

        for i, layer in enumerate(self.decoder.layers[: text_cfg.num_hidden_layers]):
            layer_type = text_cfg.layer_types[i]
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings[layer_type],
                attention_mask=mask_mapping[layer_type],
                position_ids=decoder_position_ids,
                past_key_values=past_key_values,
                mode="decoder",
                canvas_interval=canvas_intervals[layer_type] if canvas_intervals else None,
                **kwargs,
            )

        hidden_states = self.decoder.norm(hidden_states)
        return BaseModelOutput(last_hidden_state=hidden_states)

    def _decode_canvases(
        self,
        decoder_inputs_embeds: torch.FloatTensor,
        *,
        past_key_values: Cache | None,
        self_conditioning_embeddings: torch.FloatTensor | None,
        self_conditioning_mask: torch.BoolTensor | None,
        decoder_attention_mask: torch.Tensor | dict | None,
        decoder_position_ids: torch.LongTensor | None,
        packed_position_ids: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> BaseModelOutput:
        token_ndim = decoder_inputs_embeds.ndim - 1
        canvas_len = decoder_inputs_embeds.shape[-2]

        if (
            decoder_position_ids is None
            and packed_position_ids is None
            and isinstance(decoder_attention_mask, torch.Tensor)
        ):
            if past_key_values is None:
                raise ValueError("deriving decoder positions from context mask requires encoder cache.")
            decoder_position_ids = _decoder_positions_from_context_mask(
                decoder_attention_mask, _decoder_cache_span(past_key_values), canvas_len
            )

        if token_ndim == 2:
            refuse_decoder_path_under_sequence_parallelism("one canvas per row", "generation shape has no intervals.")
            if packed_position_ids is not None:
                raise ValueError("packed encoder row needs stacked `(1, K, C, H)` canvases.")
            return self._run_decoder(
                decoder_inputs_embeds,
                past_key_values=past_key_values,
                self_conditioning_embeddings=self_conditioning_embeddings,
                self_conditioning_mask=self_conditioning_mask,
                decoder_attention_mask=decoder_attention_mask,
                decoder_position_ids=decoder_position_ids,
                **kwargs,
            )

        if token_ndim != 3:
            raise ValueError(
                f"`decoder_inputs_embeds` must be `(B, C, H)` or `(B, K, C, H)`, got {tuple(decoder_inputs_embeds.shape)}."
            )

        if self._inner_config.canvas_batching == "flat_batch":
            refuse_decoder_path_under_sequence_parallelism("`canvas_batching: flat_batch`", "repeats the cache.")
            return self._decode_canvases_flat_batch(
                decoder_inputs_embeds,
                past_key_values=past_key_values,
                self_conditioning_embeddings=self_conditioning_embeddings,
                self_conditioning_mask=self_conditioning_mask,
                decoder_attention_mask=decoder_attention_mask,
                decoder_position_ids=decoder_position_ids,
                **kwargs,
            )

        if _canvas_mode(self._inner_config) == "flat_seq":
            return self._decode_canvases_flat_seq(
                decoder_inputs_embeds,
                past_key_values=past_key_values,
                self_conditioning_embeddings=self_conditioning_embeddings,
                self_conditioning_mask=self_conditioning_mask,
                decoder_attention_mask=decoder_attention_mask,
                decoder_position_ids=decoder_position_ids,
                packed_position_ids=packed_position_ids,
                **kwargs,
            )

        raise ValueError(
            f"Unsupported canvas_batching={self._inner_config.canvas_batching!r}; "
            "expected one of 'flat_batch', 'flat_seq', 'flat_seq_pack'."
        )

    def _decode_canvases_flat_batch(
        self,
        decoder_inputs_embeds: torch.FloatTensor,
        *,
        past_key_values: Cache | None,
        self_conditioning_embeddings: torch.FloatTensor | None,
        self_conditioning_mask: torch.BoolTensor | None,
        decoder_attention_mask: torch.Tensor | dict | None,
        decoder_position_ids: torch.LongTensor | None,
        **kwargs: Any,
    ) -> BaseModelOutput:
        batch_size, num_canvases, canvas_length, hidden_size = decoder_inputs_embeds.shape
        if isinstance(decoder_attention_mask, dict):
            raise ValueError("`canvas_batching='flat_batch'` needs the unbuilt decoder mask.")
        outputs = self._run_decoder(
            decoder_inputs_embeds.reshape(batch_size * num_canvases, canvas_length, hidden_size),
            past_key_values=past_key_values,
            self_conditioning_embeddings=_fold_canvas_axis(
                self_conditioning_embeddings, batch_size, num_canvases, stacked_ndim=4
            ),
            self_conditioning_mask=_fold_self_conditioning_flags(self_conditioning_mask, batch_size, num_canvases),
            decoder_attention_mask=_fold_canvas_axis(decoder_attention_mask, batch_size, num_canvases, stacked_ndim=3),
            decoder_position_ids=_fold_canvas_axis(decoder_position_ids, batch_size, num_canvases, stacked_ndim=3),
            canvas_groups=num_canvases,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        return BaseModelOutput(
            last_hidden_state=hidden_states.view(batch_size, num_canvases, canvas_length, hidden_states.shape[-1])
        )

    def _decode_canvases_flat_seq(
        self,
        decoder_inputs_embeds: torch.FloatTensor,
        *,
        past_key_values: Cache | None,
        self_conditioning_embeddings: torch.FloatTensor | None,
        self_conditioning_mask: torch.BoolTensor | None,
        decoder_attention_mask: torch.Tensor | dict | None,
        decoder_position_ids: torch.LongTensor | None,
        packed_position_ids: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> BaseModelOutput:
        batch_size, num_canvases, canvas_length, hidden_size = decoder_inputs_embeds.shape
        device = decoder_inputs_embeds.device
        if isinstance(decoder_attention_mask, dict):
            raise ValueError("`canvas_batching='flat_seq'` needs the unbuilt decoder mask.")
        if past_key_values is None:
            raise ValueError("`canvas_batching='flat_seq'` requires the encoder KV cache.")
        if _cache_truncates_sliding(past_key_values):
            raise ValueError("`canvas_batching='flat_seq'` needs the untruncated encoder history.")

        text_cfg = self._inner_config.text_config
        cache_length = full_cache_length(past_key_values.get_seq_length())
        tokens = num_canvases * canvas_length

        encoder_visible = _flat_seq_encoder_visibility(
            decoder_attention_mask, batch_size, num_canvases, canvas_length, cache_length, device
        )
        full_lo, full_hi = canvas_visible_intervals(encoder_visible)
        sliding_lo, sliding_hi = sliding_visible_intervals(full_lo, full_hi, text_cfg.sliding_window)

        dropout = text_cfg.attention_dropout if self.training else 0.0
        if should_use_hole_kernel(text_cfg, device, dropout):
            canvas_intervals = {"full_attention": (full_lo, full_hi), "sliding_attention": (sliding_lo, sliding_hi)}
            mask_mapping = {"full_attention": None, "sliding_attention": None}
        else:
            canvas_intervals = None
            mask_mapping = {
                "full_attention": _flat_seq_sdpa_mask(
                    text_cfg, full_lo, full_hi, cache_length, canvas_length, decoder_inputs_embeds.dtype
                ),
                "sliding_attention": _flat_seq_sdpa_mask(
                    text_cfg, sliding_lo, sliding_hi, cache_length, canvas_length, decoder_inputs_embeds.dtype
                ),
            }

        if packed_position_ids is not None:
            if decoder_position_ids is not None:
                raise ValueError("a packed row derives its own `decoder_position_ids`.")
            if batch_size != 1:
                raise ValueError(f"packing puts every sample in one row, got batch_size={batch_size}.")
            cu_seqlens, _ = encoder_segments(packed_position_ids)
            if int(cu_seqlens[-1]) != cache_length:
                raise ValueError(f"packed row covers {int(cu_seqlens[-1])} tokens vs cache {cache_length}.")
            decoder_position_ids = packed_canvas_positions(full_lo, full_hi, cu_seqlens, canvas_length)
        elif decoder_position_ids is None:
            block = torch.arange(cache_length, cache_length + canvas_length, device=device, dtype=torch.long)
            decoder_position_ids = block.repeat(num_canvases).unsqueeze(0)
        elif decoder_position_ids.ndim == 3:
            decoder_position_ids = decoder_position_ids.reshape(decoder_position_ids.shape[0], tokens)

        if self_conditioning_embeddings is not None and self_conditioning_embeddings.ndim == 4:
            self_conditioning_embeddings = self_conditioning_embeddings.reshape(
                batch_size, tokens, self_conditioning_embeddings.shape[-1]
            )

        outputs = self._run_decoder(
            decoder_inputs_embeds.reshape(batch_size, tokens, hidden_size),
            past_key_values=past_key_values,
            self_conditioning_embeddings=self_conditioning_embeddings,
            self_conditioning_mask=self_conditioning_mask,
            decoder_attention_mask=mask_mapping,
            decoder_position_ids=decoder_position_ids,
            canvas_intervals=canvas_intervals,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        return BaseModelOutput(
            last_hidden_state=hidden_states.view(batch_size, num_canvases, canvas_length, hidden_states.shape[-1])
        )

    def _forward_encoder_decoder(
        self,
        *,
        encoder_inputs_embeds: torch.FloatTensor | None,
        decoder_inputs_embeds: torch.FloatTensor,
        attention_mask: torch.Tensor | dict | None,
        position_ids: torch.LongTensor | None,
        mm_token_type_ids: torch.LongTensor | None,
        decoder_attention_mask: torch.Tensor | dict | None,
        decoder_position_ids: torch.LongTensor | None,
        self_conditioning_embeddings: torch.FloatTensor | None = None,
        self_conditioning_mask: torch.BoolTensor | None = None,
        pack_samples: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        pack_samples = _packs_samples(self._inner_config, pack_samples)
        if pack_samples and _canvas_mode(self._inner_config) != "flat_seq":
            raise ValueError(
                f"packing samples needs `flat_seq` or `flat_seq_pack`, got {self._inner_config.canvas_batching!r}."
            )
        if pack_samples and encoder_inputs_embeds is None:
            raise ValueError("packing samples needs `encoder_inputs_embeds`.")

        encoder_last_hidden_state = None
        past_key_values = None
        if encoder_inputs_embeds is not None:
            encoder_outputs = self._run_encoder(
                encoder_inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                mm_token_type_ids=mm_token_type_ids,
                pack_samples=pack_samples,
            )
            past_key_values = encoder_outputs.past_key_values
            encoder_last_hidden_state = encoder_outputs.last_hidden_state

        decoder_outputs = self._decode_canvases(
            decoder_inputs_embeds,
            past_key_values=past_key_values,
            self_conditioning_embeddings=self_conditioning_embeddings,
            self_conditioning_mask=self_conditioning_mask,
            decoder_attention_mask=decoder_attention_mask,
            decoder_position_ids=decoder_position_ids,
            packed_position_ids=position_ids if pack_samples else None,
        )
        return decoder_outputs.last_hidden_state, encoder_last_hidden_state

    def self_cond(
        self,
        encoder_inputs_embeds: torch.FloatTensor | None = None,
        decoder_inputs_embeds: torch.FloatTensor | None = None,
        image_embeds: torch.FloatTensor | None = None,
        image_mask: torch.BoolTensor | None = None,
        attention_mask: torch.Tensor | dict | None = None,
        position_ids: torch.LongTensor | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        decoder_attention_mask: torch.Tensor | dict | None = None,
        decoder_position_ids: torch.LongTensor | None = None,
        pack_samples: bool = False,
        self_conditioning_active: bool = False,
        self_conditioning_batch_invariant: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        if not self.training or not self_conditioning_active or decoder_inputs_embeds is None:
            return {"self_cond_hidden_states": None}
        merged_encoder = _merge_image_embeds(encoder_inputs_embeds, image_embeds, image_mask)
        with torch.no_grad(), set_batch_invariant_mode(bool(self_conditioning_batch_invariant)):
            hidden_states, _ = self._forward_encoder_decoder(
                encoder_inputs_embeds=merged_encoder.detach() if merged_encoder is not None else None,
                decoder_inputs_embeds=decoder_inputs_embeds.detach(),
                attention_mask=attention_mask,
                position_ids=position_ids,
                mm_token_type_ids=mm_token_type_ids,
                decoder_attention_mask=decoder_attention_mask,
                decoder_position_ids=decoder_position_ids,
                pack_samples=pack_samples,
            )
        return {"self_cond_hidden_states": hidden_states}

    def forward(
        self,
        encoder_inputs_embeds: torch.FloatTensor | None = None,
        decoder_inputs_embeds: torch.FloatTensor | None = None,
        image_embeds: torch.FloatTensor | None = None,
        dummy_image_embeds: torch.FloatTensor | None = None,
        image_mask: torch.BoolTensor | None = None,
        attention_mask: torch.Tensor | dict | None = None,
        position_ids: torch.LongTensor | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        decoder_attention_mask: torch.Tensor | dict | None = None,
        decoder_position_ids: torch.LongTensor | None = None,
        self_conditioning_embeddings: torch.FloatTensor | None = None,
        self_conditioning_mask: torch.BoolTensor | None = None,
        pack_samples: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        merged_encoder = _merge_image_embeds(encoder_inputs_embeds, image_embeds, image_mask)
        if dummy_image_embeds is not None and merged_encoder is not None:
            merged_encoder = merged_encoder + dummy_image_embeds.to(
                device=merged_encoder.device, dtype=merged_encoder.dtype
            )
        hidden_states, encoder_hidden_states = self._forward_encoder_decoder(
            encoder_inputs_embeds=merged_encoder,
            decoder_inputs_embeds=decoder_inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            mm_token_type_ids=mm_token_type_ids,
            decoder_attention_mask=decoder_attention_mask,
            decoder_position_ids=decoder_position_ids,
            self_conditioning_embeddings=self_conditioning_embeddings,
            self_conditioning_mask=self_conditioning_mask,
            pack_samples=pack_samples,
        )
        return {"hidden_states": hidden_states, "encoder_hidden_states": encoder_hidden_states}

    @torch.no_grad()
    def generate(
        self,
        encoder_inputs_embeds: torch.FloatTensor | None = None,
        image_embeds: torch.FloatTensor | None = None,
        image_mask: torch.BoolTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        decoder_inputs_embeds: torch.FloatTensor | None = None,
        self_conditioning_embeddings: torch.FloatTensor | None = None,
        commit_canvas_embeds: torch.FloatTensor | None = None,
        is_prompt_prefill: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        if is_prompt_prefill:
            if encoder_inputs_embeds is None:
                raise RuntimeError("DiffusionGemmaLlm.generate: `prompt_encode` requires `encoder_inputs_embeds`.")
            embeds = _merge_image_embeds(encoder_inputs_embeds.to(self.device), image_embeds, image_mask)
            context_mask = (
                torch.ones(embeds.shape[:2], dtype=torch.bool, device=embeds.device)
                if attention_mask is None
                else attention_mask.to(device=embeds.device, dtype=torch.bool)
            )
            encoder_outputs = self._run_encoder(
                embeds,
                attention_mask=context_mask,
                mm_token_type_ids=mm_token_type_ids.to(embeds.device) if mm_token_type_ids is not None else None,
            )
            self._infer_kv_cache = encoder_outputs.past_key_values
            self._infer_context_mask = context_mask
            return {}

        if decoder_inputs_embeds is None:
            return {}
        if self._infer_kv_cache is None or self._infer_context_mask is None:
            raise RuntimeError("DiffusionGemmaLlm.generate: `diffuse` entered before `prompt_encode`.")

        if commit_canvas_embeds is not None:
            commit_embeds = commit_canvas_embeds.to(self.device)
            new_mask = torch.nn.functional.pad(self._infer_context_mask, (0, commit_embeds.shape[1]), value=True)
            self._run_encoder(commit_embeds, attention_mask=new_mask, past_key_values=self._infer_kv_cache)
            self._infer_context_mask = new_mask

        canvas_embeds = decoder_inputs_embeds.to(self.device)
        decoder_attention_mask = torch.nn.functional.pad(
            self._infer_context_mask, (0, canvas_embeds.shape[1]), value=True
        )
        sc_embeds = (
            self_conditioning_embeddings.to(self.device)
            if isinstance(self_conditioning_embeddings, torch.Tensor)
            else None
        )
        outputs = self._run_decoder(
            canvas_embeds,
            past_key_values=self._infer_kv_cache,
            self_conditioning_embeddings=sc_embeds,
            decoder_attention_mask=decoder_attention_mask,
        )
        return {"dg_hidden_states": outputs.last_hidden_state}


__all__ = [
    "DiffusionGemmaCacheAwareCheckpointLayer",
    "DiffusionGemmaClippableLinear",
    "DiffusionGemmaLlm",
    "DiffusionGemmaRMSNorm",
    "DiffusionGemmaSelfConditioning",
    "DiffusionGemmaSharedBackbone",
    "DiffusionGemmaSharedTextAttention",
    "DiffusionGemmaSharedTextLayer",
    "DiffusionGemmaText4MLP",
    "DiffusionGemmaTextExperts",
    "DiffusionGemmaTextRotaryEmbedding",
    "DiffusionGemmaTextRouter",
    "SealableCache",
    "_packs_samples",
    "encoder_segments",
    "sharded_ar_slice",
    "sum_over_shards",
]
