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

"""DeepSeek-V4.1 sparse-attention indexer Ascend CANN adapter (``cann_ops_transformer``).

Accelerates dense non-candidate-source ``DeepseekV41Indexer`` layers on Ascend NPU
using ``cann_ops_transformer.ops.lightning_indexer`` (strict BF16 Q/K + FP32 head
weights, ``mask_mode=3``). Supports single-document, packed multi-document, CP
sharded query layouts using host-precomputed ``_cann_causal_runs`` metadata
from ``CompressionPlan``, and Zigzag layouts via CPU range tensors
without issuing synchronous device-to-host copies in forward.

Falls back cleanly to ``eager.wrapper`` for candidate-source / candidate-consumer
layers, differentiable student scoring (``return_scores=True``), non-NPU / non-BF16
inputs, device ranges without host-precomputed run metadata, or runs shorter than
``topk``.
"""

from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor

from . import eager as _eager


_SEGMENT_CAUSAL_MASK_MODE = 3
_SUPPORTED_TOPK = (512, 1024, 2048)
_MIN_CANN_QUERY_LEN = 16
_MAX_CANN_RATIO = 128


def _is_npu_tensor(x: Tensor) -> bool:
    return x.device.type == "npu"


def _ops():
    from cann_ops_transformer import ops

    return ops


@lru_cache(maxsize=128)
def _causal_metadata(
    num_heads: int,
    head_dim: int,
    topk: int,
    q_len: int,
    k_len: int,
    ratio: int,
    residual: int,
    device_index: int,
) -> tuple[Tensor, Tensor | None]:
    device = torch.device("npu", device_index)
    cmp_residual = None if ratio == 1 else torch.full((1,), residual, dtype=torch.int32, device=device)
    metadata = _ops().lightning_indexer_metadata(
        num_heads,
        1,
        head_dim,
        topk,
        cmp_residual_k=cmp_residual,
        batch_size=1,
        max_seqlen_q=q_len,
        max_seqlen_k=k_len,
        layout_q="BSND",
        layout_k="BSND",
        mask_mode=_SEGMENT_CAUSAL_MASK_MODE,
        cmp_ratio=ratio,
    )
    return metadata, cmp_residual


def _contiguous_4d(x: Tensor) -> Tensor:
    """Return a zero-offset contiguous 4D tensor required by CANN lightning_indexer."""
    if x.is_contiguous() and x.storage_offset() == 0:
        stride = 1
        ok = True
        for size, st in zip(reversed(x.shape), reversed(x.stride())):
            if st != stride:
                ok = False
                break
            stride *= size
        if ok:
            return x
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    out.copy_(x)
    return out


def parse_cann_causal_runs(
    range_starts: Tensor,
    range_ends: Tensor,
    topk: int,
) -> list[tuple[int, int, int, int, int, int, bool]]:
    """Split ``(range_starts, range_ends)`` into contiguous runs and check CANN eligibility.

    Returns a list of ``(q0, q1, k0, vis_end, ratio, residual, use_cann)`` tuples
    partitioning ``[0, seq_len)``. When ``range_starts`` carries host-precomputed
    ``_cann_causal_runs`` metadata (from ``CompressionPlan``), eligibility is
    resolved purely on CPU with zero device-to-host copies. When that metadata is
    absent on non-CPU tensors, returns a single non-CANN span so the caller falls
    back to the device-side eager path without blocking device-to-host transfers.
    CPU range tensors without precomputed metadata are parsed directly on host.
    """
    seq_len = int(range_starts.shape[0])
    if seq_len == 0:
        return []

    precomputed = getattr(range_starts, "_cann_causal_runs", None)
    if precomputed is not None and sum(q1 - q0 for q0, q1, *_ in precomputed) == seq_len:
        runs: list[tuple[int, int, int, int, int, int, bool]] = []
        for q0, q1, k0, vis_end, ratio, residual in precomputed:
            q_len = q1 - q0
            k_len = vis_end - k0
            kv_len = k_len * ratio + residual
            use_cann = (
                q_len > _MIN_CANN_QUERY_LEN and k_len >= topk and 1 <= ratio <= _MAX_CANN_RATIO and kv_len >= q_len
            )
            runs.append((q0, q1, k0, vis_end, ratio if use_cann else 0, residual if use_cann else 0, use_cann))
        return runs

    # Never issue blocking device-to-host copies in forward when host run metadata is absent.
    if range_starts.device.type != "cpu" or range_ends.device.type != "cpu":
        return [(0, seq_len, 0, 0, 0, 0, False)]

    rs = range_starts.detach().to(dtype=torch.int64)
    re = range_ends.detach().to(dtype=torch.int64)
    if seq_len == 1:
        return [(0, 1, int(rs[0]), int(re[0]), 0, 0, False)]

    diffs_re = re[1:] - re[:-1]
    split_mask = (rs[1:] != rs[:-1]) | (diffs_re < 0) | (diffs_re > 1)
    boundaries = [0, *(split_mask.nonzero(as_tuple=True)[0] + 1).tolist(), seq_len]

    runs = []
    for q0, q1 in zip(boundaries[:-1], boundaries[1:]):
        q_len = q1 - q0
        k0 = int(rs[q0])
        vis_end = int(re[q1 - 1])
        k_len = vis_end - k0
        if q_len <= _MIN_CANN_QUERY_LEN or k_len < topk:
            runs.append((q0, q1, k0, vis_end, 0, 0, False))
            continue

        re_seg = re[q0:q1]
        steps = (re_seg[1:] > re_seg[:-1]).nonzero(as_tuple=True)[0] + 1
        if steps.numel() < 2:
            runs.append((q0, q1, k0, vis_end, 0, 0, False))
            continue

        ratio = int(steps[1] - steps[0])
        if not 1 <= ratio <= _MAX_CANN_RATIO:
            runs.append((q0, q1, k0, vis_end, 0, 0, False))
            continue

        s_last = int(steps[-1])
        residual = (q_len - 1 - s_last) % ratio
        kv_len = k_len * ratio + residual
        if kv_len < q_len:
            runs.append((q0, q1, k0, vis_end, 0, 0, False))
            continue

        expected_re = k0 + (
            torch.arange(kv_len - q_len + 1, kv_len + 1, dtype=torch.int64, device=re_seg.device) // ratio
        )
        if not torch.equal(expected_re, re_seg):
            runs.append((q0, q1, k0, vis_end, 0, 0, False))
            continue

        runs.append((q0, q1, k0, vis_end, ratio, residual, True))

    return runs


def wrapper(
    query: Tensor,
    index_k: Tensor,
    weights: Tensor,
    range_starts: Tensor,
    range_ends: Tensor,
    topk: int,
    *,
    return_scores: bool = False,
    candidate_block_size: int = 0,
    candidate_topk_blocks: int = 0,
    is_candidate_source: bool = False,
    candidates: Tensor | None = None,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Run DeepSeek-V4.1 dense sparse-attention indexer via Ascend CANN ``lightning_indexer``.

    CANN requires head_dim=128, 1..64 heads, compression ratio 1..128 and
    effective topk in (512, 1024, 2048). Selected indices need not be sorted.
    """
    batch, seq_len, num_heads, head_dim = query.shape
    compressed_len = index_k.shape[1]
    topk = min(topk, compressed_len)

    if not (
        _is_npu_tensor(query)
        and query.dtype == torch.bfloat16
        and index_k.dtype == torch.bfloat16
        and batch == 1
        and seq_len > _MIN_CANN_QUERY_LEN
        and head_dim == 128
        and 1 <= num_heads <= 64
        and topk in _SUPPORTED_TOPK
        and not return_scores
        and not is_candidate_source
        and candidates is None
    ):
        return _eager.wrapper(
            query,
            index_k,
            weights,
            range_starts.to(device=query.device),
            range_ends.to(device=query.device),
            topk,
            return_scores=return_scores,
            candidate_block_size=candidate_block_size,
            candidate_topk_blocks=candidate_topk_blocks,
            is_candidate_source=is_candidate_source,
            candidates=candidates,
        )

    runs = parse_cann_causal_runs(range_starts, range_ends, topk)
    if not any(use_cann for *_, use_cann in runs):
        return _eager.wrapper(
            query,
            index_k,
            weights,
            range_starts.to(device=query.device),
            range_ends.to(device=query.device),
            topk,
            return_scores=False,
            candidate_block_size=candidate_block_size,
            candidate_topk_blocks=candidate_topk_blocks,
            is_candidate_source=False,
            candidates=None,
        )

    output = torch.full((1, seq_len, topk), -1, dtype=torch.int32, device=query.device)
    dev_idx = query.device.index
    ops = _ops()

    for q0, q1, k0, vis_end, ratio, residual, use_cann in runs:
        if not use_cann:
            sub_idx, _, _ = _eager.wrapper(
                query[:, q0:q1],
                index_k,
                weights[:, q0:q1],
                range_starts[q0:q1].to(device=query.device),
                range_ends[q0:q1].to(device=query.device),
                topk,
                return_scores=False,
                candidate_block_size=candidate_block_size,
                candidate_topk_blocks=candidate_topk_blocks,
                is_candidate_source=False,
                candidates=None,
            )
            output[:, q0:q1, :] = sub_idx
            continue

        q_len = q1 - q0
        k_len = vis_end - k0
        with torch.no_grad():
            q_in = _contiguous_4d(query[:, q0:q1].detach())
            k_in = _contiguous_4d(index_k[:, k0:vis_end].detach().unsqueeze(2))
            w_in = weights[:, q0:q1].detach().float().contiguous()
            meta, cmp_res = _causal_metadata(num_heads, head_dim, topk, q_len, k_len, ratio, residual, dev_idx)
            sel, _ = ops.lightning_indexer(
                q_in,
                k_in,
                w_in,
                topk,
                cmp_residual_k=cmp_res,
                metadata=meta,
                layout_q="BSND",
                layout_k="BSND",
                mask_mode=_SEGMENT_CAUSAL_MASK_MODE,
                cmp_ratio=ratio,
                return_value=0,
            )
            sel = sel.squeeze(2).to(torch.int32)
            if k0 > 0:
                sel = torch.where(sel >= 0, sel + k0, -1)
        output[:, q0:q1, :] = sel

    return output, None, None
