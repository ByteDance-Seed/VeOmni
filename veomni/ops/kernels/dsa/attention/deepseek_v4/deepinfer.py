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

"""DeepSeek-V4 sparse MQA inference-only Triton implementation (``deepinfer``)."""

from __future__ import annotations

import torch
from torch import Tensor

from ......utils.device import IS_CUDA_AVAILABLE, get_torch_device
from ......utils.import_utils import is_package_available
from ...sparse_indices import CompressedCandidates, build_sparse_attention_indices
from . import eager as _eager


_HAS_TRITON = is_package_available("triton")


def wrapper(
    q: Tensor,
    ori_kv: Tensor,
    cmp_kv: Tensor | None,
    attn_sink: Tensor,
    position_ids: Tensor,
    *,
    sliding_window: int,
    compress_ratio: int,
    candidates: CompressedCandidates | None = None,
    packed_sequence_slices: tuple[tuple[int, int], ...] | None = None,
    query_offset: int = 0,
    attention_mask: Tensor | None = None,
    sm_scale: float | None = None,
    return_lse: bool = False,
    dropout: float = 0.0,
    return_attn_weights: bool = False,
    topk_idxs: Tensor | None = None,
) -> Tensor | tuple[Tensor, ...]:
    """Run inference-only DeepSeek-V4 sparse MQA with Triton two-buffer KV gather."""
    del compress_ratio, packed_sequence_slices
    op_label = "dsa_attention/deepseek_v4/deepinfer"
    if torch.is_grad_enabled() and (
        q.requires_grad
        or ori_kv.requires_grad
        or (cmp_kv is not None and cmp_kv.requires_grad)
        or attn_sink.requires_grad
    ):
        raise RuntimeError(f"{op_label} is an inference-only op and does not support autograd.")
    if dropout:
        raise ValueError(f"{op_label} requires dropout=0.")
    if return_attn_weights:
        raise ValueError(f"{op_label} does not support return_attn_weights=True; use eager.")

    if sm_scale is None:
        sm_scale = q.shape[-1] ** -0.5

    b, s = q.shape[0], q.shape[1]
    if topk_idxs is None:
        pos_ids = (
            position_ids.expand(b, -1)
            if (position_ids.ndim == 2 and position_ids.shape[0] == 1 and b > 1)
            else position_ids
        )
        topk_idxs = build_sparse_attention_indices(
            position_ids=pos_ids,
            sliding_window=sliding_window,
            kv_len=ori_kv.shape[1],
            compressed_len=0 if cmp_kv is None else cmp_kv.shape[1],
            candidates=candidates,
            query_offset=query_offset,
            attention_mask=attention_mask,
        )

    if topk_idxs.ndim != 3 or topk_idxs.shape[1] != s or topk_idxs.shape[0] not in (1, b):
        raise ValueError(
            f"{op_label} expects topk_idxs shape ({b}, {s}, K) or (1, {s}, K), got {tuple(topk_idxs.shape)}."
        )
    if topk_idxs.shape[0] == 1 and b > 1:
        topk_idxs = topk_idxs.expand(b, s, topk_idxs.shape[2])

    has_kv2 = cmp_kv is not None and cmp_kv.shape[1] > 0
    s_kv1 = ori_kv.shape[1]
    s_kv2 = cmp_kv.shape[1] if has_kv2 else 0
    s_kv_total = s_kv1 + s_kv2

    if (
        IS_CUDA_AVAILABLE
        and _HAS_TRITON
        and q.is_cuda
        and q.dtype == torch.bfloat16
        and ori_kv.dtype == torch.bfloat16
        and (not has_kv2 or cmp_kv.dtype == torch.bfloat16)
        and q.shape[-1] in (64, 128, 256, 512)
        and s_kv_total > 0
    ):
        import triton

        from ._deepinfer_triton import _triton_sparse_mqa_fwd_kernel

        b, s, h, d = q.shape
        k = topk_idxs.shape[2]
        can_strided_q = q.stride(-1) == 1 and q.stride(-2) == d and (b == 1 or q.is_contiguous())
        q_c = q if can_strided_q else q.contiguous()
        if b > 1 and s == 1:
            q_stride_bs = q_c.stride(0)
        elif s > 1:
            q_stride_bs = q_c.stride(1)
        else:
            q_stride_bs = h * d
        kv_c = ori_kv if (ori_kv.stride(-1) == 1 and ori_kv.stride(-2) == d) else ori_kv.contiguous()
        kv2_c = (
            (cmp_kv if (cmp_kv.stride(-1) == 1 and cmp_kv.stride(-2) == d) else cmp_kv.contiguous())
            if has_kv2
            else kv_c
        )
        sink_c = (
            attn_sink
            if (attn_sink.dtype == torch.float32 and attn_sink.is_contiguous())
            else attn_sink.float().contiguous()
        )
        idxs_c = (
            topk_idxs
            if (topk_idxs.dtype == torch.int32 and topk_idxs.is_contiguous())
            else topk_idxs.to(torch.int32).contiguous()
        )
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        lse = torch.empty((b, s, h), dtype=torch.float32, device=q.device) if return_lse else out
        if b * s > 0:
            block_h = 16
            if d >= 512:
                block_k = 32
                num_stages = 1 if has_kv2 else 2
            else:
                block_k = 64
                num_stages = 2
            grid = (b * s, triton.cdiv(h, block_h))
            with get_torch_device().device(q.device):
                _triton_sparse_mqa_fwd_kernel[grid](
                    q_c,
                    kv_c,
                    kv2_c,
                    sink_c,
                    idxs_c,
                    out,
                    lse,
                    s,
                    q_stride_bs,
                    s_kv1,
                    s_kv_total,
                    kv_c.stride(0),
                    kv2_c.stride(0),
                    k,
                    float(sm_scale),
                    H=h,
                    D=d,
                    BLOCK_H=block_h,
                    BLOCK_K=block_k,
                    HAS_KV2=has_kv2,
                    WRITE_LSE=return_lse,
                    num_warps=4,
                    num_stages=num_stages,
                )
        return (out, lse) if return_lse else out

    kv = ori_kv if not has_kv2 else torch.cat([ori_kv, cmp_kv], dim=1)
    return _eager.dense_sparse_attn(q, kv, attn_sink, topk_idxs, sm_scale=sm_scale, return_lse=return_lse)
