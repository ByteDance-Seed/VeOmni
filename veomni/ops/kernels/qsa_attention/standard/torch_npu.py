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

"""standard QSA bounded-mask Ascend NPU adapter (``torch_npu``)."""

from __future__ import annotations

import os

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from .....utils import logging
from . import eager


logger = logging.get_logger(__name__)


def _validate_qsa_inputs(
    query: Tensor, key: Tensor, value: Tensor, selected_indices: Tensor, *, check_bounds: bool = True
) -> None:
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            f"query/key/value must be rank-4 tensors; got query={query.shape}, key={key.shape}, value={value.shape}"
        )
    if key.shape != value.shape:
        raise ValueError(f"key/value shapes must match; got key={key.shape}, value={value.shape}")
    if query.shape[0] != key.shape[0] or query.shape[-1] != key.shape[-1]:
        raise ValueError(f"query/key batch and head dimensions must match; got query={query.shape}, key={key.shape}")
    if selected_indices.ndim != 3 or selected_indices.shape[:2] != (query.shape[0], query.shape[2]):
        raise ValueError(
            "query batch and sequence dimensions must match selected_indices; "
            f"got query={query.shape}, selected_indices={selected_indices.shape}"
        )
    if not (query.device == key.device == value.device == selected_indices.device):
        raise ValueError("query/key/value/selected_indices must be on the same device")
    if any(size == 0 for size in query.shape) or key.shape[1] == 0:
        raise ValueError("query dimensions and key/value heads must be positive")
    if selected_indices.shape[-1] == 0:
        raise ValueError("selected_indices must contain at least one slot (use -1 for empty selections)")
    if query.shape[1] % key.shape[1] != 0:
        raise ValueError(f"query heads ({query.shape[1]}) must be divisible by kv heads ({key.shape[1]})")
    if selected_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"selected_indices must use int32 or int64, got {selected_indices.dtype}")
    if key.shape[2] == 0:
        raise ValueError("key/value must contain at least one token")
    if check_bounds and torch.any((selected_indices < -1) | (selected_indices >= key.shape[2])):
        raise ValueError(
            f"selected_indices must contain -1 padding or valid global KV token indices in [0, {key.shape[2]})"
        )


def _blocked_mask(indices: Tensor, kv_length: int) -> Tensor:
    # An extra column absorbs -1 padding without overwriting valid duplicates.
    blocked = torch.ones((*indices.shape[:-1], kv_length + 1), dtype=torch.int8, device=indices.device)
    slots = torch.where(indices >= 0, indices, kv_length).long()
    blocked.scatter_(-1, slots, 0)
    return blocked[..., :kv_length].unsqueeze(1).bool().contiguous()


def _resolve_triton_mask(use_triton_mask: bool | None) -> bool:
    """Prefer the per-op setting, including explicit False, over the legacy environment flag."""
    if use_triton_mask is None:
        use_triton_mask = os.environ.get("VEOMNI_QSA_TRITON_MASK", "0") == "1"
    if not use_triton_mask:
        return False
    _require_triton_ascend()
    return True


def _require_triton_ascend() -> None:
    try:
        from triton._C import libtriton
    except ImportError as exc:
        raise RuntimeError("The QSA Triton mask requires triton-ascend") from exc
    if not hasattr(libtriton, "ascend"):
        raise RuntimeError("The QSA Triton mask requires the Triton Ascend backend")


def _blocked_mask_triton(indices: Tensor, lower: int, upper: int) -> Tensor:
    """Fuse slot preparation and reinterpret contiguous 0/1 bytes as a Bool mask."""
    from ._triton_mask import prepare_slots

    width = upper - lower
    slots = prepare_slots(indices, lower, width)
    blocked = torch.ones((*indices.shape[:-1], width + 1), dtype=torch.int8, device=indices.device)
    blocked.scatter_(-1, slots, 0)
    return blocked[..., :width].contiguous().view(torch.bool).unsqueeze(1)


def _chunk_mask(indices: Tensor, lower: int, upper: int, use_triton: bool) -> Tensor:
    if use_triton and indices.stride(-1) == 1 and indices.stride(-2) == indices.shape[-1]:
        return _blocked_mask_triton(indices, lower, upper)
    return _blocked_mask(indices - lower, upper - lower)


def _kv_ranges(indices: Tensor, kv_length: int, chunk_size: int) -> list[tuple[int, int]]:
    # One host synchronization per attention call, not per query block.
    bounds = []
    for start in range(0, indices.shape[1], chunk_size):
        block = indices[:, start : start + chunk_size].to(torch.int32)
        lo = block.masked_fill(block < 0, kv_length).amin()
        hi = block.amax() + 1
        bounds.append(torch.stack((lo, hi)))
    ranges = torch.stack(bounds).cpu().tolist()
    # Alignment improves native kernel tiling. Never exclude a selected token.
    return [
        (max(0, lo // 128 * 128), min(kv_length, (hi + 127) // 128 * 128)) if hi > 0 else (0, 1) for lo, hi in ranges
    ]


def _forward(q: Tensor, k: Tensor, v: Tensor, blocked: Tensor, scale: float):
    import torch_npu

    return torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        q.shape[1],
        "BNSD",
        atten_mask=blocked,
        scale=scale,
        keep_prob=1.0,
        sparse_mode=0,
        inner_precise=2,
    )


def _backward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    grad: Tensor,
    blocked: Tensor,
    output: Tensor,
    maximum: Tensor,
    denominator: Tensor,
    scale: float,
):
    import torch_npu

    return torch_npu.npu_fusion_attention_grad(
        q,
        k,
        v,
        grad,
        q.shape[1],
        "BNSD",
        atten_mask=blocked,
        softmax_max=maximum,
        softmax_sum=denominator,
        attention_in=output,
        scale_value=scale,
        keep_prob=1.0,
        sparse_mode=0,
        inner_precise=2,
    )[:3]


class _CompactFusedAttention(torch.autograd.Function):
    """Chunked Ascend fused attention over per-block KV intervals and int8 scatter masks."""

    @staticmethod
    def forward(
        ctx,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        indices: Tensor,
        scale: float,
        chunk_size: int,
        use_triton_mask: bool | None = None,
    ):
        """Run chunked BNSD fused attention over pruned KV intervals and save softmax statistics."""
        key, value = key.contiguous(), value.contiguous()
        output = torch.empty_like(query, memory_format=torch.contiguous_format)
        statistics = []
        use_triton = _resolve_triton_mask(use_triton_mask)
        ranges = _kv_ranges(indices, key.shape[2], chunk_size)
        for block, start in enumerate(range(0, query.shape[2], chunk_size)):
            section = slice(start, start + chunk_size)
            q = query[:, :, section].contiguous()
            lo, hi = ranges[block]
            blocked = _chunk_mask(indices[:, section], lo, hi, use_triton)
            result, maximum, denominator, *_ = _forward(
                q, key[:, :, lo:hi].contiguous(), value[:, :, lo:hi].contiguous(), blocked, scale
            )
            valid_rows = (indices[:, section] >= 0).any(-1)[:, None, :, None]
            result.masked_fill_(~valid_rows, 0)
            output[:, :, section].copy_(result)
            statistics.extend((maximum, denominator))
        ctx.save_for_backward(query, key, value, indices, output, *statistics)
        ctx.ranges = ranges
        ctx.use_triton_mask = use_triton
        ctx.scale = scale
        ctx.chunk_size = chunk_size
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: Tensor):
        """Rebuild per-chunk masks and accumulate KV gradients in FP32 without forward replay."""
        query, key, value, indices, output, *statistics = ctx.saved_tensors
        grad_query = torch.empty_like(query, memory_format=torch.contiguous_format)
        # Accumulate disjoint-query contributions before a single BF16 writeback.
        grad_key = torch.zeros_like(key, dtype=torch.float32)
        grad_value = torch.zeros_like(value, dtype=torch.float32)
        for block, start in enumerate(range(0, query.shape[2], ctx.chunk_size)):
            section = slice(start, start + ctx.chunk_size)
            lo, hi = ctx.ranges[block]
            blocked = _chunk_mask(indices[:, section], lo, hi, ctx.use_triton_mask)
            valid_rows = (indices[:, section] >= 0).any(-1)[:, None, :, None]
            dq, dk, dv = _backward(
                query[:, :, section].contiguous(),
                key[:, :, lo:hi].contiguous(),
                value[:, :, lo:hi].contiguous(),
                grad_output[:, :, section].masked_fill(~valid_rows, 0).contiguous(),
                blocked,
                output[:, :, section].contiguous(),
                statistics[2 * block],
                statistics[2 * block + 1],
                ctx.scale,
            )
            # CANN may return subnormals for fully masked rows. Their output
            # is constant zero, so its derivative must also be exactly zero.
            dq.masked_fill_(~valid_rows, 0)
            empty_batch = ~valid_rows.any(-2, keepdim=True)
            dk.masked_fill_(empty_batch, 0)
            dv.masked_fill_(empty_batch, 0)
            grad_query[:, :, section].copy_(dq)
            grad_key[:, :, lo:hi].add_(dk)
            grad_value[:, :, lo:hi].add_(dv)
        return grad_query, grad_key.to(key.dtype), grad_value.to(value.dtype), None, None, None, None


def qsa_attn_npu_fused(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selected_indices: Tensor,
    sm_scale: float | None = None,
    query_chunk_size: int = 2048,
    *,
    use_triton_mask: bool | None = None,
) -> Tensor:
    """Return ``[B, S, H, D]`` QSA output on Ascend NPU, preserving global selection semantics.

    No dense masks are retained across query blocks or forward/backward. Native
    GQA keeps KV heads unexpanded. This is dense fused attention over bounded
    per-chunk KV intervals, not a sparse-FLOP kernel, and does not change
    CP/Ulysses communication or checkpoint keys.
    """
    if query.device.type != "npu":
        raise RuntimeError("QSA torch_npu requires Ascend NPU tensors")
    if query.dtype != torch.bfloat16 or key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError("QSA torch_npu requires BF16 query/key/value")
    _validate_qsa_inputs(query, key, value, selected_indices)
    if not isinstance(query_chunk_size, int) or query_chunk_size <= 0:
        raise ValueError("QSA query_chunk_size must be a positive integer")
    scale = query.shape[-1] ** -0.5 if sm_scale is None else sm_scale
    result = _CompactFusedAttention.apply(
        query, key, value, selected_indices, scale, query_chunk_size, use_triton_mask
    )
    return result.transpose(1, 2).contiguous()


def _equal_length_attention(query, key, value, indices, length, scale, use_triton):
    """Run independent equal-length packed samples as one BNSD batch.

    The compressed indexer includes complete blocks and a tail within each
    sample. Keep the -1 sentinel when converting its global IDs to local IDs.
    """
    batch = query.shape[2] // length

    def split_heads(tensor):
        return tensor.squeeze(0).unflatten(1, (batch, length)).transpose(0, 1).contiguous()

    offsets = torch.arange(batch, device=indices.device, dtype=indices.dtype)[:, None, None] * length
    ids = indices.reshape(batch, length, -1)
    local = torch.where(ids == -1, -1, ids - offsets)
    # A malformed selection must never silently cross a sample boundary.
    if torch.any(((local < 0) & (ids != -1)) | (local >= length)):
        raise ValueError("QSA selection crosses a packed sample boundary")
    output = _PackedAttention.apply(split_heads(query), split_heads(key), split_heads(value), local, scale, use_triton)
    return output.transpose(1, 2).reshape(1, batch * length, query.shape[1], query.shape[3])


def _packed_forward(q, k, v, ids, scale, use_triton):
    blocked = _chunk_mask(ids, 0, k.shape[2], use_triton)
    output, maximum, denominator, *_ = _forward(q, k, v, blocked, scale)
    output.masked_fill_(~(ids >= 0).any(-1)[:, None, :, None], 0)
    return output, maximum, denominator


class _PackedAttention(torch.autograd.Function):
    """Run equal-length packed attention as independent BNSD samples on Ascend."""

    @staticmethod
    def forward(ctx, q, k, v, ids, scale, use_triton):
        """Apply the per-sample selection and save the output and softmax statistics."""
        output, maximum, denominator = _packed_forward(q, k, v, ids, scale, use_triton)
        ctx.save_for_backward(q, k, v, ids, output, maximum, denominator)
        ctx.scale = scale
        ctx.use_triton = use_triton
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        """Rebuild the mask and return QKV gradients with fully masked rows zeroed."""
        q, k, v, ids, output, maximum, denominator = ctx.saved_tensors
        blocked = _chunk_mask(ids, 0, k.shape[2], ctx.use_triton)
        valid = (ids >= 0).any(-1)[:, None, :, None]
        grad = grad_output.masked_fill(~valid, 0).contiguous()
        dq, dk, dv = _backward(q, k, v, grad, blocked, output, maximum, denominator, ctx.scale)
        empty = ~valid.any(-2, keepdim=True)
        return dq.masked_fill_(~valid, 0), dk.masked_fill_(empty, 0), dv.masked_fill_(empty, 0), None, None, None


def wrapper(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selected_indices: Tensor,
    *,
    scaling: float,
    dropout: float = 0.0,
    attention_mask: Tensor | None = None,
    use_triton_mask: bool | None = None,
    packed_seq_lens: tuple[int, ...] | None = None,
) -> tuple[Tensor, None]:
    """Run bounded-mask Ascend fused attention over the compact QSA selection.

    The contract matches ``eager`` and ``tilelang``: *query*, *key*, and *value*
    arrive in ``[B, H, S, D]`` layout, *selected_indices* is ``[B, S, K]`` with
    ``-1`` padding, and the returned output is ``[B, S, H, D]`` with ``None``
    for attention weights.

    The selection already encodes causality and packed-sample boundaries, so an
    additive or boolean *attention_mask* raises. Nonzero *dropout* falls back
    to the dense eager reference with a one-time warning. The optional
    ``use_triton_mask`` setting overrides ``VEOMNI_QSA_TRITON_MASK`` for this handle.
    """
    if attention_mask is not None:
        raise ValueError(
            f"torch_npu QSA attention requires no attention_mask; got attention_mask={type(attention_mask).__name__}."
        )
    if dropout:
        logger.warning_once(
            f"torch_npu QSA attention has no dropout path; attention_dropout={dropout} falls back to the "
            "dense eager QSA reference, which materializes the [B, H, S, S] score tensor."
        )
        return eager.wrapper(query, key, value, selected_indices, scaling=scaling, dropout=dropout)

    if (
        packed_seq_lens
        and len(packed_seq_lens) > 1
        and len(set(packed_seq_lens)) == 1
        and query.shape[0] == 1
        and query.shape[2] == key.shape[2] == sum(packed_seq_lens)
        and query.shape[2] * packed_seq_lens[0] <= 128 * 1024**2
        and packed_seq_lens[0] <= 4096
        and query.device.type == "npu"
        and query.dtype == key.dtype == value.dtype == torch.bfloat16
    ):
        _validate_qsa_inputs(query, key, value, selected_indices, check_bounds=False)
        return _equal_length_attention(
            query, key, value, selected_indices, packed_seq_lens[0], scaling, _resolve_triton_mask(use_triton_mask)
        ), None

    return qsa_attn_npu_fused(
        query, key, value, selected_indices, sm_scale=scaling, use_triton_mask=use_triton_mask
    ), None
