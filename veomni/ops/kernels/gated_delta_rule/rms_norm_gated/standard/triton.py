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

# Adapted from Ascend/MindSpeed-MM PR !3375, commit
# 9804bb7941e54cd3e6d25e8ca63f2af453815ae5 (songxy).
"""Triton-Ascend gated RMSNorm with a fused forward and a two-stage backward.

Keep the normalized input, gate and partial weight gradients in FP32 until
the final stores, matching the precision policy of the Ascend torch_npu row.
The backward kernel reuses the per-row reciprocal RMS saved in forward.
"""

from __future__ import annotations

from typing import Optional

import torch


try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


_MAX_NUMEL_I32 = 2**31 - 1
_MAX_BLOCK_N = 4096
_MAX_FORWARD_TILE_ELEMENTS = 8192
_MAX_BACKWARD_TILE_ELEMENTS = 4096
_PREFETCH_ROW_THRESHOLD = 131072


if triton is not None:

    @triton.jit(do_not_specialize=["num_rows"])
    def _qwen4_gated_forward_kernel(
        y_ptr,
        rstd_ptr,
        x_ptr,
        gate_ptr,
        weight_ptr,
        num_rows,
        eps: tl.constexpr,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        EVEN_N: tl.constexpr,
        IS_SILU: tl.constexpr,
        CONTIGUOUS_PARTITION: tl.constexpr,
        STORE_RSTD: tl.constexpr,
        PREFETCH_LOADS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_programs = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_N)
        col_mask = cols < N
        if EVEN_N:
            weight = tl.load(weight_ptr + cols).to(tl.float32)
        else:
            weight = tl.load(
                weight_ptr + cols,
                mask=col_mask,
                other=0.0,
            ).to(tl.float32)

        if CONTIGUOUS_PARTITION:
            num_row_blocks = (num_rows + BLOCK_M - 1) // BLOCK_M
            blocks_per_program = (num_row_blocks + num_programs - 1) // num_programs
            rows_per_program = blocks_per_program * BLOCK_M
            row_start = pid * rows_per_program
            row_end = tl.minimum(row_start + rows_per_program, num_rows)
            row_step = BLOCK_M
        else:
            row_start = pid * BLOCK_M
            row_end = num_rows
            row_step = num_programs * BLOCK_M

        for row0 in range(row_start, row_end, row_step):
            rows = row0 + tl.arange(0, BLOCK_M)
            row_mask = rows < num_rows
            if EVEN_N:
                mask = row_mask[:, None]
            else:
                mask = row_mask[:, None] & col_mask[None, :]
            offsets = rows[:, None] * N + cols[None, :]

            if PREFETCH_LOADS:
                x_raw = tl.load(x_ptr + offsets, mask=mask, other=0.0)
                gate_raw = tl.load(gate_ptr + offsets, mask=mask, other=0.0)
                gate = gate_raw.to(tl.float32)
            else:
                x_raw = tl.load(x_ptr + offsets, mask=mask, other=0.0)
                gate = tl.load(
                    gate_ptr + offsets,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
            x = x_raw.to(tl.float32)
            variance = tl.sum(x * x, axis=1) / N
            rstd = 1.0 / tl.sqrt(variance + eps)

            normalized = x * rstd[:, None]
            transformed = normalized * weight[None, :]

            sigmoid_gate = tl.sigmoid(gate)
            if IS_SILU:
                transformed *= gate * sigmoid_gate
            else:
                transformed *= sigmoid_gate

            tl.store(y_ptr + offsets, transformed, mask=mask)
            if STORE_RSTD:
                tl.store(rstd_ptr + rows, rstd, mask=row_mask)

    @triton.jit(do_not_specialize=["num_rows"])
    def _qwen4_gated_backward_kernel(
        dx_ptr,
        dgate_ptr,
        partial_dweight_ptr,
        dy_ptr,
        x_ptr,
        gate_ptr,
        weight_ptr,
        rstd_ptr,
        num_rows,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        EVEN_N: tl.constexpr,
        IS_SILU: tl.constexpr,
        COMPUTE_DWEIGHT: tl.constexpr,
        CONTIGUOUS_PARTITION: tl.constexpr,
        PREFETCH_LOADS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_programs = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_N)
        col_mask = cols < N
        if EVEN_N:
            weight = tl.load(weight_ptr + cols).to(tl.float32)
        else:
            weight = tl.load(
                weight_ptr + cols,
                mask=col_mask,
                other=0.0,
            ).to(tl.float32)
        dweight = tl.zeros((BLOCK_N,), dtype=tl.float32)

        if CONTIGUOUS_PARTITION:
            num_row_blocks = (num_rows + BLOCK_M - 1) // BLOCK_M
            blocks_per_program = (num_row_blocks + num_programs - 1) // num_programs
            rows_per_program = blocks_per_program * BLOCK_M
            row_start = pid * rows_per_program
            row_end = tl.minimum(row_start + rows_per_program, num_rows)
            row_step = BLOCK_M
        else:
            row_start = pid * BLOCK_M
            row_end = num_rows
            row_step = num_programs * BLOCK_M

        for row0 in range(row_start, row_end, row_step):
            rows = row0 + tl.arange(0, BLOCK_M)
            row_mask = rows < num_rows
            if EVEN_N:
                mask = row_mask[:, None]
            else:
                mask = row_mask[:, None] & col_mask[None, :]
            offsets = rows[:, None] * N + cols[None, :]

            if PREFETCH_LOADS:
                x_raw = tl.load(x_ptr + offsets, mask=mask, other=0.0)
                gate_raw = tl.load(gate_ptr + offsets, mask=mask, other=0.0)
                dy_raw = tl.load(dy_ptr + offsets, mask=mask, other=0.0)
                rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0)
                x = x_raw.to(tl.float32)
                gate = gate_raw.to(tl.float32)
                dy = dy_raw.to(tl.float32)
            else:
                x_raw = tl.load(x_ptr + offsets, mask=mask, other=0.0)
                gate = tl.load(
                    gate_ptr + offsets,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                dy = tl.load(
                    dy_ptr + offsets,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0)
                x = x_raw.to(tl.float32)
            normalized = x * rstd[:, None]
            transformed = normalized * weight[None, :]

            sigmoid_gate = tl.sigmoid(gate)
            if IS_SILU:
                activated_gate = gate * sigmoid_gate
                grad_activation = sigmoid_gate * (1.0 + gate * (1.0 - sigmoid_gate))
            else:
                activated_gate = sigmoid_gate
                grad_activation = sigmoid_gate * (1.0 - sigmoid_gate)

            d_transformed = dy * activated_gate
            d_activated_gate = dy * transformed

            d_normalized = d_transformed * weight[None, :]
            dot = tl.sum(d_normalized * x, axis=1)
            rstd3_over_n = rstd * rstd * rstd / N
            dx = rstd[:, None] * d_normalized - (x * dot[:, None] * rstd3_over_n[:, None])
            dgate = d_activated_gate * grad_activation

            tl.store(dx_ptr + offsets, dx, mask=mask)
            tl.store(dgate_ptr + offsets, dgate, mask=mask)
            if COMPUTE_DWEIGHT:
                dweight += tl.sum(d_transformed * normalized, axis=0)

        if COMPUTE_DWEIGHT:
            tl.store(
                partial_dweight_ptr + pid * N + cols,
                dweight,
                mask=col_mask,
            )

    @triton.jit(do_not_specialize=["num_programs"])
    def _qwen4_gated_reduce_dweight_kernel(
        partial_dweight_ptr,
        dweight_ptr,
        num_programs,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        value = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for program in range(num_programs):
            value += tl.load(
                partial_dweight_ptr + program * N + cols,
                mask=mask,
                other=0.0,
            )
        tl.store(dweight_ptr + cols, value, mask=mask)


def _fast_forward_available(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
) -> bool:
    if triton is None:
        return False
    if hidden_states.device.type not in ("npu", "privateuseone"):
        return False
    if hidden_states.shape != gate.shape or hidden_states.ndim == 0:
        return False
    if hidden_states.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if weight.shape != (hidden_states.shape[-1],):
        return False
    if weight.device != hidden_states.device:
        return False
    if weight.dtype not in (hidden_states.dtype, torch.float32):
        return False
    if hidden_states.numel() >= _MAX_NUMEL_I32:
        return False
    return 0 < hidden_states.shape[-1] <= _MAX_BLOCK_N


def _launch_options(block_n: int) -> dict[str, bool]:
    # On 192 KiB Ascend cores, double-buffering wide rows can exceed UB
    # capacity even for a single row. Keep the compiler default for GDN heads.
    return {"multibuffer": False} if block_n >= 1024 else {}


def _program_count(num_rows: int, block_rows: int, limit: int) -> int:
    return max(1, min(triton.cdiv(num_rows, block_rows), limit))


def _tile_rows(
    requested_rows: int,
    block_n: int,
    max_elements: int,
) -> int:
    return min(requested_rows, max(1, max_elements // block_n))


def _launch_forward(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    activation: str,
    block_rows: int,
    program_limit: int,
    contiguous_partition: bool,
    save_rstd: bool,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    x = hidden_states.contiguous()
    g = gate.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()
    dim = x.shape[-1]
    num_rows = x.numel() // dim
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    block_n = triton.next_power_of_2(dim)
    effective_rows = _tile_rows(
        block_rows,
        block_n,
        _MAX_FORWARD_TILE_ELEMENTS,
    )
    rstd = torch.empty(
        num_rows if save_rstd else 1,
        dtype=torch.float32,
        device=x.device,
    )
    grid = (_program_count(num_rows, effective_rows, program_limit),)
    prefetch_loads = num_rows >= _PREFETCH_ROW_THRESHOLD
    _qwen4_gated_forward_kernel[grid](
        y,
        rstd,
        x,
        g,
        w,
        num_rows,
        eps,
        N=dim,
        BLOCK_N=block_n,
        BLOCK_M=effective_rows,
        EVEN_N=block_n == dim,
        IS_SILU=activation == "silu",
        CONTIGUOUS_PARTITION=contiguous_partition,
        STORE_RSTD=save_rstd,
        PREFETCH_LOADS=prefetch_loads,
        **_launch_options(block_n),
    )
    return y, (rstd if save_rstd else None)


def qwen4_rmsnorm_gated_forward(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    activation: str = "silu",
    *,
    block_rows: int = 32,
    program_limit: int = 40,
    contiguous_partition: bool = True,
) -> torch.Tensor:
    """Run the fused forward without building an autograd graph."""
    if not _fast_forward_available(hidden_states, gate, weight):
        raise ValueError("Qwen4 fused forward does not support these inputs")
    if activation not in {"silu", "sigmoid"}:
        raise ValueError("activation must be 'silu' or 'sigmoid'")
    if block_rows <= 0 or program_limit <= 0:
        raise ValueError("block_rows and program_limit must be positive")
    y, _ = _launch_forward(
        hidden_states,
        gate,
        weight,
        eps,
        activation,
        block_rows,
        program_limit,
        contiguous_partition,
        save_rstd=False,
    )
    return y


class _Qwen4RMSNormGatedFunction(torch.autograd.Function):
    """Fused norm/gate autograd with FP32 partial weight gradients."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        gate: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        activation: str,
        block_rows: int,
        program_limit: int,
        backward_block_rows: int,
        contiguous_partition: bool,
    ):
        """Launch fused normalization, scaling, and activation."""
        x = hidden_states.contiguous()
        g = gate.contiguous()
        w = weight if weight.is_contiguous() else weight.contiguous()
        y, rstd = _launch_forward(
            x,
            g,
            w,
            eps,
            activation,
            block_rows,
            program_limit,
            contiguous_partition,
            save_rstd=True,
        )
        ctx.save_for_backward(x, g, w, rstd)
        ctx.activation = activation
        ctx.program_limit = program_limit
        ctx.backward_block_rows = backward_block_rows
        ctx.contiguous_partition = contiguous_partition
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Compute input, gate, and affine-weight gradients."""
        x, gate, weight, rstd = ctx.saved_tensors
        dy = grad_output.contiguous()
        dim = x.shape[-1]
        num_rows = x.numel() // dim
        if num_rows == 0:
            return (
                torch.empty_like(x) if ctx.needs_input_grad[0] else None,
                torch.empty_like(gate) if ctx.needs_input_grad[1] else None,
                (torch.zeros_like(weight) if ctx.needs_input_grad[2] else None),
                None,
                None,
                None,
                None,
                None,
                None,
            )
        block_n = triton.next_power_of_2(dim)
        # SiLU needs additional live vectors for its derivative. Keep the
        # larger tile for the common sigmoid gate on 64/128/256-wide heads.
        tile_limit = _MAX_BACKWARD_TILE_ELEMENTS if ctx.activation == "sigmoid" and block_n <= 256 else 2048
        effective_rows = _tile_rows(ctx.backward_block_rows, block_n, tile_limit)
        num_programs = _program_count(
            num_rows,
            effective_rows,
            ctx.program_limit,
        )
        prefetch_loads = num_rows >= _PREFETCH_ROW_THRESHOLD

        dx = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        dgate = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)
        compute_dweight = ctx.needs_input_grad[2]
        if compute_dweight:
            partial_dweight = torch.empty(
                (num_programs, dim),
                dtype=torch.float32,
                device=weight.device,
            )
            dweight = torch.empty_like(weight)
        else:
            partial_dweight = torch.empty(
                1,
                dtype=torch.float32,
                device=weight.device,
            )
            dweight = None

        _qwen4_gated_backward_kernel[(num_programs,)](
            dx,
            dgate,
            partial_dweight,
            dy,
            x,
            gate,
            weight,
            rstd,
            num_rows,
            N=dim,
            BLOCK_N=block_n,
            BLOCK_M=effective_rows,
            EVEN_N=block_n == dim,
            IS_SILU=ctx.activation == "silu",
            COMPUTE_DWEIGHT=compute_dweight,
            CONTIGUOUS_PARTITION=ctx.contiguous_partition,
            PREFETCH_LOADS=prefetch_loads,
            **_launch_options(block_n),
        )
        if compute_dweight:
            _qwen4_gated_reduce_dweight_kernel[(1,)](
                partial_dweight,
                dweight,
                num_programs,
                N=dim,
                BLOCK_N=block_n,
            )

        return (
            dx if ctx.needs_input_grad[0] else None,
            dgate if ctx.needs_input_grad[1] else None,
            dweight,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def wrapper(x, gate, weight, bias=None, *, eps=1e-6, activation="silu"):
    """Ascend fused GDN RMSNorm/gate; explicit selection never falls back.

    Supports FP16/BF16/FP32 inputs with matching or FP32 weights. The last
    dimension must be in [1, 4096]. Only the result and gradients are rounded.
    """
    from ...optional import optional_tensor

    if optional_tensor(bias) is not None:
        raise ValueError("rms_norm_gated does not use a norm bias")
    if activation not in {None, "silu", "swish", "sigmoid"}:
        raise ValueError(f"unsupported rms_norm_gated activation: {activation!r}")
    if triton is None:
        raise RuntimeError("Gated RMSNorm triton requires torch_npu and triton-ascend")
    try:
        import torch_npu  # noqa: F401
        from triton._C import libtriton
    except ImportError as exc:
        raise RuntimeError("Gated RMSNorm triton requires torch_npu and triton-ascend") from exc

    if not hasattr(libtriton, "ascend"):
        raise RuntimeError("Gated RMSNorm triton requires the Triton Ascend backend")
    if gate.device != x.device or gate.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("gate must be on the input device with a supported floating dtype")
    if not _fast_forward_available(x, gate, weight):
        raise ValueError(
            "Ascend Gated RMSNorm needs matching NPU x/gate shapes, FP16/BF16/FP32, "
            "same-dtype or FP32 weight of shape (D,), 1 <= D <= 4096, and numel < 2**31-1"
        )
    activation = "sigmoid" if activation == "sigmoid" else "silu"
    if x.numel() == 0:
        return (x * weight * gate).to(x.dtype)
    if torch.is_grad_enabled() and (x.requires_grad or gate.requires_grad or weight.requires_grad):
        return _Qwen4RMSNormGatedFunction.apply(x, gate, weight, eps, activation, 32, 40, 32, True)
    return qwen4_rmsnorm_gated_forward(x, gate, weight, eps, activation)
