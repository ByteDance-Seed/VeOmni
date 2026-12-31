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


"""fla_npu depthwise causal convolution for the standard Qwen GDN layout."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate

from torch import Tensor
from torch.nn import functional as F

from .....registry import SavedState
from ...optional import optional_tensor


@dataclass(frozen=True)
class _Meta:
    """Preserve packed boundaries, activation, bias and output layout for convolution backward."""

    boundaries: tuple[int, ...] | None
    silu: bool
    has_bias: bool
    head_first: bool


def _boundaries(x, cu_seqlens, packed_seq_lens):
    """Accept either packed representation and reject contradictory boundaries."""
    offsets = None
    if packed_seq_lens is not None:
        offsets = tuple(accumulate(packed_seq_lens, initial=0))
    if cu_seqlens is not None and cu_seqlens.numel():
        if cu_seqlens.ndim != 1:
            raise ValueError("cu_seqlens must be one-dimensional")
        actual = tuple(cu_seqlens.tolist())
        if offsets is not None and offsets != actual:
            raise ValueError("packed_seq_lens and cu_seqlens must agree at every boundary")
        offsets = actual
    if offsets is None:
        return None
    if x.shape[0] != 1:
        raise ValueError("Packed fla_npu causal_conv1d expects a single flattened sequence")
    if len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != x.shape[1]:
        raise ValueError("Packed convolution boundaries must cover the input exactly")
    if any(a >= b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("Packed convolution lengths must be positive")
    return offsets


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
    """Use one packed layout for both passes and save the preactivation for SiLU backward."""
    from fla_npu.ops.ascendc import causal_conv1d

    del seq_idx, backend
    if activation not in (None, "silu", "swish"):
        raise ValueError("fla_npu causal_conv1d supports SiLU or no activation")
    batch, tokens, channels = x.shape
    if channels % 128 or weight.ndim != 2 or weight.shape[0] != channels:
        raise ValueError("Expected [D, W] weights and a channel count divisible by 128")
    boundaries = _boundaries(x, cu_seqlens, packed_seq_lens)
    starts = list(boundaries) if boundaries is not None else None
    count = len(starts) - 1 if starts is not None else batch
    source = x.reshape(-1, channels) if starts is not None else x
    kernel = weight.t().contiguous()
    bias = optional_tensor(bias) if bias is not None else None
    state = x.new_zeros((count, kernel.shape[0] - 1, channels))
    heads = channels // 128
    pre = causal_conv1d(
        source.contiguous(),
        kernel,
        bias,
        state,
        query_start_loc=starts,
        initial_state_mode=None,
        activation_mode=0,
        pad_slot_id=-1,
        run_mode=0,
        head_num=heads,
    )
    output = F.silu(pre) if activation else pre
    output = output.reshape(batch, heads, tokens, 128)
    if not head_first:
        output = output.transpose(1, 2).reshape_as(x)
    saved = (x, kernel, pre) if activation else (x, kernel)
    return output, SavedState(saved, _Meta(boundaries, bool(activation), bias is not None, head_first))


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor | None, ...]:
    """Restore BNSD/NTD layout and convert the kernel gradient back to [D, W]."""
    from fla_npu.ops.ascendc import causal_conv1d_bwd

    meta = saved.metadata
    assert isinstance(meta, _Meta)
    x, kernel = saved.tensors[:2]
    batch, tokens, channels = x.shape
    packed = meta.boundaries is not None
    source = x.reshape(-1, channels) if packed else x
    grad = grad_output if meta.head_first else grad_output.reshape(batch, tokens, channels // 128, 128).transpose(1, 2)
    dx, dw, db, _ = causal_conv1d_bwd(
        x=source.contiguous(),
        y=saved.tensors[2] if meta.silu else None,
        weight=kernel,
        dy=(grad.squeeze(0) if packed else grad).contiguous(),
        initial_state=None,
        dht=None,
        query_start_loc=list(meta.boundaries) if packed else None,
        activation=int(meta.silu),
        input_layout="NTD" if packed else "BNSD",
    )
    return dx.reshape_as(x), dw.t().contiguous(), db if meta.has_bias else None, None
