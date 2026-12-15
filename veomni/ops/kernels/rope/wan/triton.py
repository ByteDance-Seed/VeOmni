# Copyright (c) 2023, Tri Dao.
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


"""wan RoPE Triton adapter (interleaved complex multiply by freqs).

Adapted from https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/ops/triton/rotary.py
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .....utils.device import get_torch_device
from ....registry import SavedState
from ....triton_cache import cached_triton_kernel
from . import eager as _eager


@cached_triton_kernel
def _wan_rotary_kernel():
    """Compile and cache the Triton Wan RoPE kernel."""
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(
        OUT,  # Pointers to matrices
        X,
        COS,
        SIN,
        CU_SEQLENS,
        SEQLEN_OFFSETS,  # this could be int or a pointer
        # Matrix dimensions
        seqlen,
        rotary_dim,
        seqlen_ro,
        # strides
        stride_out_batch,
        stride_out_seqlen,
        stride_out_nheads,
        stride_out_headdim,
        stride_x_batch,
        stride_x_seqlen,
        stride_x_nheads,
        stride_x_headdim,
        # Meta-parameters
        BLOCK_K: tl.constexpr,
        IS_SEQLEN_OFFSETS_TENSOR: tl.constexpr,
        IS_VARLEN: tl.constexpr,
        CONJUGATE: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Apply Wan RoPE, optionally with packed ``cu_seqlens``."""
        pid_m = tl.program_id(axis=0).to(tl.int64)
        pid_batch = tl.program_id(axis=1).to(tl.int64)
        pid_head = tl.program_id(axis=2).to(tl.int64)
        rotary_dim_half = rotary_dim // 2

        if not IS_VARLEN:
            X = X + pid_batch * stride_x_batch + pid_head * stride_x_nheads
            OUT = OUT + pid_batch * stride_out_batch + pid_head * stride_out_nheads
        else:
            start_idx = tl.load(CU_SEQLENS + pid_batch).to(tl.int64)
            seqlen = tl.load(CU_SEQLENS + pid_batch + 1) - start_idx
            X = X + start_idx * stride_x_seqlen + pid_head * stride_x_nheads
            OUT = OUT + start_idx * stride_out_seqlen + pid_head * stride_out_nheads

        if pid_m * BLOCK_M >= seqlen:
            return
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        if not IS_SEQLEN_OFFSETS_TENSOR:
            rm_cs = rm + SEQLEN_OFFSETS
        else:
            rm_cs = rm + tl.load(SEQLEN_OFFSETS + pid_batch)
        rk = tl.arange(0, BLOCK_K)

        # We don't want to load X[0, 2, 4, ...] and X[1, 3, 5, ...] separately since both are slow.
        # Instead, we load x0 = X[0, 1, 2, 3, ...] and x1 = X[1, 0, 3, 2, ...].
        # Loading x0 will be fast but x1 will be slow.
        # Then we load cos = COS[0, 0, 1, 1, ...] and sin = SIN[0, 0, 1, 1, ...].
        # Then we do the calculation and use tl.where to pick put the right outputs for the even
        # and for the odd indices.
        rk_swap = rk + ((rk + 1) % 2) * 2 - 1  # 1, 0, 3, 2, 5, 4, ...
        rk_repeat = tl.arange(0, BLOCK_K) // 2
        X0 = X + (rm[:, None] * stride_x_seqlen + rk[None, :] * stride_x_headdim)
        X1 = X + (rm[:, None] * stride_x_seqlen + rk_swap[None, :] * stride_x_headdim)
        COS = COS + (rm_cs[:, None] * rotary_dim_half + rk_repeat[None, :])
        SIN = SIN + (rm_cs[:, None] * rotary_dim_half + rk_repeat[None, :])
        cos = tl.load(
            COS,
            mask=(rm_cs[:, None] < seqlen_ro) & (rk_repeat[None, :] < rotary_dim_half),
            other=1.0,
        )
        sin = tl.load(
            SIN,
            mask=(rm_cs[:, None] < seqlen_ro) & (rk_repeat[None, :] < rotary_dim_half),
            other=0.0,
        )
        x0 = tl.load(X0, mask=(rm[:, None] < seqlen) & (rk[None, :] < rotary_dim), other=0.0).to(tl.float64)
        x1 = tl.load(X1, mask=(rm[:, None] < seqlen) & (rk_swap[None, :] < rotary_dim), other=0.0).to(tl.float64)
        if CONJUGATE:
            sin = -sin
        x0_cos = x0 * cos
        x1_sin = x1 * sin
        out = tl.where(rk[None, :] % 2 == 0, x0_cos - x1_sin, x0_cos + x1_sin)
        OUT = OUT + (rm[:, None] * stride_out_seqlen + rk[None, :] * stride_out_headdim)
        out = out.to(tl.float32)
        tl.store(OUT, out, mask=(rm[:, None] < seqlen) & (rk[None, :] < rotary_dim))

    return kernel


def apply_rotary_interleaved(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    seqlen_offsets: int | torch.Tensor = 0,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: int | None = None,
    inplace=False,
    conjugate=False,
) -> torch.Tensor:
    """
    Arguments:
        x: (batch, seqlen, nheads, headdim) if cu_seqlens is None
            else (total_seqlen, nheads, headdim).
        cos: (seqlen_ro, rotary_dim / 2)
        sin: (seqlen_ro, rotary_dim / 2)
        seqlen_offsets: integer or integer tensor of size (batch,)
        cu_seqlens: (batch + 1,) or None
        max_seqlen: int
    Returns:
        y: (batch, seqlen, nheads, headdim)
    """
    is_varlen = cu_seqlens is not None
    if not is_varlen:
        batch, seqlen, nheads, headdim = x.shape
    else:
        assert max_seqlen is not None, "If cu_seqlens is passed in, then max_seqlen must be passed"
        total_seqlen, nheads, headdim = x.shape
        batch_p_1 = cu_seqlens.shape[0]
        batch = batch_p_1 - 1
        seqlen = max_seqlen
    seqlen_ro, rotary_dim = cos.shape
    assert sin.shape == cos.shape
    rotary_dim *= 2
    assert rotary_dim <= headdim, "rotary_dim must be <= headdim"
    assert headdim <= 256, "Only support headdim <= 256"
    assert seqlen_ro >= seqlen, "seqlen_ro must be >= seqlen"

    assert cos.dtype == sin.dtype, f"cos and sin must have the same dtype, got {cos.dtype} and {sin.dtype}"
    # assert (
    #     x.dtype == cos.dtype
    # ), f"Input and cos/sin must have the same dtype, got {x.dtype} and {cos.dtype}"

    cos, sin = cos.contiguous(), sin.contiguous()
    if isinstance(seqlen_offsets, torch.Tensor):
        assert seqlen_offsets.shape == (batch,)
        assert seqlen_offsets.dtype in [torch.int32, torch.int64]
        seqlen_offsets = seqlen_offsets.contiguous()
    else:
        assert seqlen_offsets + seqlen <= seqlen_ro

    output = torch.empty_like(x) if not inplace else x
    if rotary_dim < headdim and not inplace:
        output[..., rotary_dim:].copy_(x[..., rotary_dim:])

    import triton

    BLOCK_K = 32 if rotary_dim <= 32 else (64 if rotary_dim <= 64 else (128 if rotary_dim <= 128 else 256))
    grid = lambda META: (triton.cdiv(seqlen, META["BLOCK_M"]), batch, nheads)  # noqa
    BLOCK_M = 4

    # Need this, otherwise Triton tries to launch from cuda:0 and we get
    # ValueError: Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)
    with get_torch_device().device(x.device.index):
        _wan_rotary_kernel()[grid](
            output,  # data ptrs
            x,
            cos,
            sin,
            cu_seqlens,
            seqlen_offsets,
            seqlen,  # shapes
            rotary_dim,
            seqlen_ro,
            output.stride(0) if not is_varlen else 0,  # batch_strides if not varlen else 0
            output.stride(-3),  # seqlen_stride or total_seqlen_stride
            output.stride(-2),  # nheads_stride
            output.stride(-1),  # headdim_stride
            x.stride(0) if not is_varlen else 0,  # batch_strides if not varlen else 0
            x.stride(-3),  # seqlen stride or total_seqlen_stride
            x.stride(-2),  # nheads stride
            x.stride(-1),  # headdim stride
            BLOCK_K,
            isinstance(seqlen_offsets, torch.Tensor),
            is_varlen,
            conjugate,
            BLOCK_M,
        )
    return output


@dataclass(frozen=True)
class _Meta:
    """Whether the fused launch ran, plus the caller input shape.

    ``fused=False`` means the empty eager fallback. Forward returns rank-3.
    Backward restores a rank-4 caller shape when one was saved.
    """

    fused: bool
    head_dim: int
    input_shape: tuple[int, ...] = ()


def forward(x: Tensor, freqs: Tensor | tuple[Tensor, Tensor], *, head_dim: int) -> tuple[Tensor, SavedState]:
    """Fused interleaved RoPE. ``freqs`` is split into real/imag ``cos`` / ``sin``.

    A diffusers real pair is reduced to ``[S, D/2]`` without squeezing the
    sequence axis. Empty ``x`` falls back to the eager pair and keeps its
    input rank. Non-empty outputs are rank-3 after ``flatten(2)``. ``freqs``
    is treated as fixed: backward uses the conjugate rotation for ``dx`` and
    returns no frequency gradient.
    """
    if x.numel() == 0:
        output, saved = _eager.forward(x, freqs, head_dim=head_dim)
        return output, SavedState(saved.tensors, _Meta(False, head_dim, tuple(x.shape)))

    if isinstance(freqs, Tensor):
        cos = freqs.real.squeeze(1).contiguous()
        sin = freqs.imag.squeeze(1).contiguous()
    else:
        cos, sin = _eager._real_pair_cos_sin(freqs)
        cos = cos.contiguous()
        sin = sin.contiguous()
    shaped = x.reshape(*x.shape[:2], -1, head_dim)
    output = apply_rotary_interleaved(shaped, cos, sin).flatten(2)
    return output, SavedState((cos, sin), _Meta(True, head_dim, tuple(x.shape)))


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor, None]:
    """Return ``(dx, None)``. The fused path uses the conjugate rotation."""
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    if not meta.fused:
        return _eager.backward(grad_output, SavedState(saved.tensors, _eager._Meta(True, meta.head_dim)))

    cos, sin = saved.tensors
    shaped = grad_output.reshape(*grad_output.shape[:2], -1, meta.head_dim)
    dx = apply_rotary_interleaved(shaped, cos, sin, conjugate=True).flatten(2)
    if meta.input_shape and tuple(dx.shape) != meta.input_shape:
        dx = dx.reshape(meta.input_shape)
    return dx, None
