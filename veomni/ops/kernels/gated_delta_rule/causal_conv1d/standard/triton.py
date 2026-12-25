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

"""standard causal_conv1d vendored Triton-Ascend pair."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

from ......utils.device import get_current_stream
from .....registry import SavedState
from ...optional import optional_tensor, unused_like
from . import head_first_output


@dataclass(frozen=True)
class _Meta:
    """Activation and which optional tensors were real."""

    activation: str | None
    has_bias: bool
    has_cu_seqlens: bool
    head_first: bool


@lru_cache(maxsize=16)
def _host_varlen_metadata(
    device: torch.device,
    dtype: torch.dtype,
    lengths: tuple[int, ...],
    chunk_size: int,
    cpu_boundaries: tuple[int, ...] | None = None,
) -> tuple[Tensor | None, Tensor]:
    """Cache chunk indices by layout, even when each batch has a new device tensor."""
    rows = [
        (seq, chunk) for seq, length in enumerate(lengths) for chunk in range((length + chunk_size - 1) // chunk_size)
    ]
    # Finish uploads before publishing to other streams. Entries created during
    # inference must also be safe to save for backward in later training steps.
    with torch.inference_mode(False):
        indices = torch.tensor(rows, dtype=dtype, device="cpu").reshape(-1, 2).to(device)
        cu = None if cpu_boundaries is None else torch.tensor(cpu_boundaries, dtype=dtype, device="cpu").to(device)
    return cu, indices


def forward(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    cu_seqlens: Tensor | None = None,
    *,
    activation: str | None = "silu",
    seq_idx: Tensor | None = None,
    backend: str | None = None,
    packed_seq_lens: tuple[int, ...] | None = None,
    head_first: bool = False,
) -> tuple[Tensor, SavedState]:
    """NPU causal conv1d with FLA ``[D, W]`` weights and optional host lengths.

    ``packed_seq_lens`` must describe the same segments as ``cu_seqlens``.
    Existing device boundaries are never copied back to check their values.
    """
    from ...vendor.triton.convolution import causal_conv1d_chunk_size, causal_conv1d_fwd_impl

    del seq_idx, backend
    if bias is None:
        bias = unused_like(weight)
    chunk_indices = None
    if cu_seqlens is None:
        cu_seqlens = unused_like(x, dtype=torch.int32)
    else:
        # The trainer moves cu_seqlens to the NPU, but packed lengths stay on
        # the host. Only read the tensor itself when it is already on the CPU.
        boundaries = None
        if cu_seqlens.device.type == "cpu" and cu_seqlens.numel():
            boundaries = tuple(cu_seqlens.tolist())
            packed_seq_lens = tuple(end - start for start, end in zip(boundaries[:-1], boundaries[1:], strict=True))
        if packed_seq_lens:
            if len(packed_seq_lens) + 1 != cu_seqlens.numel():
                raise ValueError("packed_seq_lens must match the number of segments in cu_seqlens")
            cached_cu, chunk_indices = _host_varlen_metadata(
                x.device, cu_seqlens.dtype, packed_seq_lens, causal_conv1d_chunk_size(*x.shape[:2]), boundaries
            )
            # Protect cached storage from eviction while this stream uses it.
            stream = get_current_stream(x.device)
            chunk_indices.record_stream(stream)
            if cached_cu is not None:
                cu_seqlens = cached_cu
                cu_seqlens.record_stream(stream)
        if cu_seqlens.device != x.device:
            cu_seqlens = cu_seqlens.to(device=x.device, non_blocking=True)

    weight_wd = weight.transpose(0, 1).contiguous()
    bias_opt = optional_tensor(bias)
    cu_opt = optional_tensor(cu_seqlens)
    output, _final_state = causal_conv1d_fwd_impl(
        x=x,
        weight=weight_wd,
        bias=bias_opt,
        residual=None,
        initial_state=None,
        activation=activation,
        cu_seqlens=cu_opt,
        output_final_state=False,
        chunk_indices=chunk_indices,
    )
    tensors = (x, weight_wd, bias, cu_seqlens)
    if chunk_indices is not None:
        tensors += (chunk_indices,)
    if head_first:
        output = head_first_output(output)
    return output, SavedState(
        tensors,
        _Meta(activation, bias_opt is not None, cu_opt is not None, head_first),
    )


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor | None, ...]:
    """Return ``(grad_x, grad_weight, grad_bias, grad_cu_seqlens)``."""
    from ...vendor.triton.convolution import causal_conv1d_bwd_impl

    meta = saved.metadata
    assert isinstance(meta, _Meta)
    x, weight_wd, bias, cu_seqlens, *indices = saved.tensors
    if meta.head_first:
        grad_output = grad_output.transpose(1, 2).reshape_as(x).contiguous()
    chunk_indices = indices[0] if indices else None
    if chunk_indices is not None:
        stream = get_current_stream(x.device)
        cu_seqlens.record_stream(stream)
        chunk_indices.record_stream(stream)
    bias_opt = bias if meta.has_bias else None
    cu_opt = cu_seqlens if meta.has_cu_seqlens else None
    grad_x, grad_weight_wd, grad_bias, _grad_residual, _grad_h0 = causal_conv1d_bwd_impl(
        x=x,
        dy=grad_output,
        dht=None,
        weight=weight_wd,
        bias=bias_opt,
        residual=None,
        initial_state=None,
        activation=meta.activation,
        cu_seqlens=cu_opt,
        chunk_indices=chunk_indices,
    )
    grad_weight = None if grad_weight_wd is None else grad_weight_wd.transpose(0, 1)
    if not meta.has_bias:
        grad_bias = None
    return grad_x, grad_weight, grad_bias, None
