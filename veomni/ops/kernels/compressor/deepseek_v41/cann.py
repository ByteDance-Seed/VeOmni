# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""DeepSeek-V4.1 KV compressor on Ascend CANN (``cann_ops_transformer``).

The ``compressor`` / ``deepseek_v41`` contract pools ``ratio`` consecutive
tokens of a packed ``[1, T, H]`` row into one ``[D]`` latent per full group:
``pooled[g] = sum_r softmax(gate)[r] * kv[r]`` over the two projections, cast
back to the hidden dtype. RMSNorm stays in the model.

Training needs CANN 9.3.0-beta.2 or newer: the 9.2.1 kernel refuses
``grad_enabled=true`` and the backward ships with the beta.

CANN reads TND: one ``[T, H]`` activation and ``cu_seqlens`` marking the packed
samples. Each sample compresses ``len // ratio`` full groups from its own start
and drops its ``len % ratio`` tail tokens, which is what the gather-based eager
path does with ``window_indices``. The kernel sizes its output with the loose
bound ``min(T, T // ratio + num_samples)`` rows, so the adapter slices the exact
``sum(len // ratio)`` the host-side boundaries imply.

The kernel also serves an inference KV state cache. Training has none, so the
adapter hands it a fresh zero cache and a block table that names one unused block
per token block of every sample, which makes each call a full prefill.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import accumulate

import torch
from torch import Tensor
from torch.distributed._tensor import DTensor


def _ops():
    from cann_ops_transformer import ops

    return ops


def compressor_supported() -> bool:
    """Whether the installed ``cann_ops_transformer`` exposes ``ops.compressor``."""
    return callable(getattr(_ops(), "compressor", None))


@lru_cache(maxsize=64)
def _cu_seqlens(slices: tuple[tuple[int, int], ...], device: torch.device) -> Tensor:
    """Packed-sample boundaries as the int32 ``[num_samples + 1]`` table CANN reads."""
    ends = list(accumulate(end - start for start, end in slices))
    # Cached tables may first be built under inference mode; CANN later saves them for backward.
    with torch.inference_mode(False):
        return torch.tensor([0, *ends], dtype=torch.int32, device=device)


_BLOCK_SIZE = 128


@lru_cache(maxsize=8)
def _ape(ratio: int, head_dim: int, device: torch.device) -> Tensor:
    """Zero positional bias; the eager path applies none."""
    with torch.inference_mode(False):
        return torch.zeros((ratio, head_dim), dtype=torch.float32, device=device)


def _state_cache(lengths: tuple[int, ...], head_dim: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Zero state cache and the block table mapping each sample's token blocks to fresh blocks.

    The kernel updates the cache in place and treats block 0 as "unassigned" (never
    written). Training has no KV history, so every call gets a fresh zero cache and
    names blocks ``1..N`` in sample order.
    """
    num_blocks = [-(-length // _BLOCK_SIZE) for length in lengths]
    table = torch.zeros((len(lengths), max(num_blocks)), dtype=torch.int32, device=device)
    next_id = 1
    for row, count in enumerate(num_blocks):
        table[row, :count] = torch.arange(next_id, next_id + count, dtype=torch.int32, device=device)
        next_id += count
    state_cache = torch.zeros((next_id, _BLOCK_SIZE, 2 * head_dim), dtype=torch.float32, device=device)
    return state_cache, table


def wrapper(
    hidden_states: Tensor,
    wkv: Tensor,
    wgate: Tensor,
    window_indices: Tensor,
    slices: tuple[tuple[int, int], ...],
    *,
    shard=None,
) -> Tensor:
    """Pool ``[1, T, H]`` into ``[1, G, D]`` latents, ``G = sum(len // ratio)`` over ``slices``."""
    if shard is not None:
        raise ValueError("compressor deepseek_v41 cann does not support context parallelism; use 'eager'")
    batch, _, _ = hidden_states.shape
    if batch != 1 or isinstance(hidden_states, DTensor):
        raise ValueError(
            "compressor deepseek_v41 cann reads one packed TND row; got "
            f"batch={batch}, sequence_parallel={isinstance(hidden_states, DTensor)}"
        )
    ratio = window_indices.shape[1]
    num_groups = window_indices.shape[0]
    if num_groups == 0:
        return hidden_states.new_zeros((1, 0, wkv.shape[0]))
    if hidden_states.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"compressor deepseek_v41 cann needs bf16 or fp16 hidden states, got {hidden_states.dtype}")
    if not compressor_supported():
        raise ValueError(
            "the installed cann_ops_transformer has no ops.compressor; use a build with the compressor "
            "(CANN 9.3.0-beta.2 or newer for training) or compressor_implementation: eager"
        )
    cu_seqlens = _cu_seqlens(slices, hidden_states.device)
    state_cache, block_table = _state_cache(
        tuple(end - start for start, end in slices), wkv.shape[0], hidden_states.device
    )
    out = _ops().compressor(
        hidden_states[0].contiguous(),
        wkv.to(hidden_states.dtype).contiguous(),
        wgate.to(hidden_states.dtype).contiguous(),
        state_cache,
        _ape(ratio, wkv.shape[0], hidden_states.device),
        ratio,
        state_block_table=block_table,
        cu_seqlens=cu_seqlens,
    )
    # CANN 9.3.0-beta.2 routes the call through an autograd Function that also
    # returns the tensors its backward needs; the latents come first either way.
    cmp_kv = out[0] if isinstance(out, (tuple, list)) else out
    return cmp_kv[:num_groups].unsqueeze(0)
