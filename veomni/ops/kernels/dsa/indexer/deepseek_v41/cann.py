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

Accelerates ``DeepseekV41Indexer`` layers on Ascend NPU using
``cann_ops_transformer.ops.lightning_indexer`` (strict BF16 Q/K + FP32 head weights,
``mask_mode=3``): dense layers run the plain kernel, the candidate-source layer runs it in
candidate mode (stage 1 of the official two-stage DSA indexer: rank ``candidate_block_size``
blocks of compressed keys by their best score, keep ``candidate_topk_blocks`` and always the
latest visible block) and every consumer layer runs ``sparse_lightning_indexer`` over exactly
those blocks (stage 2). Each kernel call covers one document like the reference
implementation, so candidate block ids are document-local while the published
``shared.candidates`` stays the packed-grid bool block mask the eager consumers read.
The kernels number blocks from each document's first compressed key, so a source
document whose compressed offset is not block-aligned stays on the eager grid in both
stages and publishes no kernel ids; eager and kernel consumers therefore always share
the same packed-grid candidate set.
Supports single-document, packed multi-document, CP sharded query layouts using
host-precomputed ``_cann_causal_runs`` metadata from ``CompressionPlan``, and Zigzag layouts via
CPU range tensors without issuing synchronous device-to-host copies in forward.

Falls back cleanly to ``eager.wrapper`` for the whole call when the paired kernels are absent (before
CANN 9.3.0-beta.2), for differentiable student scoring (``return_scores=True``), non-NPU / non-BF16
inputs or device ranges without host-precomputed run metadata, and per document for runs shorter
than ``topk``, candidate-source documents that are not block-aligned, or consumer rows whose source
ran eager. Candidate geometry outside the kernel limits raises instead, since the eager fallback
would otherwise silently run every two-stage layer.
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
_MAX_CANDIDATE_BLOCKS = 2048
_CANDIDATE_WIDTH_GRANULARITY = 64


def _is_npu_tensor(x: Tensor) -> bool:
    return x.device.type == "npu"


def _ops():
    from cann_ops_transformer import ops

    return ops


def sparse_indexer_supported() -> bool:
    """Whether ``cann_ops_transformer`` ships the paired two-stage Lightning Indexer kernels."""
    return callable(getattr(_ops(), "sparse_lightning_indexer", None))


def _candidate_geometry_supported(block_size: int, topk_blocks: int) -> bool:
    """Kernel limits shared by the candidate-source and the sparse-consumer calls."""
    return (
        2 <= block_size <= 64
        and block_size & (block_size - 1) == 0
        and 0 < topk_blocks <= _MAX_CANDIDATE_BLOCKS
        and topk_blocks % _CANDIDATE_WIDTH_GRANULARITY == 0
    )


def _cmp_residual(ratio: int, residual: int, device: torch.device) -> Tensor | None:
    return None if ratio == 1 else torch.full((1,), residual, dtype=torch.int32, device=device)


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
) -> Tensor:
    device = torch.device("npu", device_index)
    return _ops().lightning_indexer_metadata(
        num_heads,
        1,
        head_dim,
        topk,
        cmp_residual_k=_cmp_residual(ratio, residual, device),
        batch_size=1,
        max_seqlen_q=q_len,
        max_seqlen_k=k_len,
        layout_q="BSND",
        layout_k="BSND",
        mask_mode=_SEGMENT_CAUSAL_MASK_MODE,
        cmp_ratio=ratio,
    )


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


def _scatter_candidate_blocks(
    target: Tensor,
    k0: int,
    block_ids: Tensor,
    block_size: int,
    num_blocks: int,
) -> None:
    """Mark on ``target`` ``[rows, num_blocks + 1]`` the packed blocks covered by ``block_ids``.

    The kernels number candidate blocks from the first compressed key of each document. The wrapper
    only routes block-aligned documents to them (``k0`` a multiple of ``block_size``), so a
    document-local id is also the packed block of the compressed row. The trailing column absorbs
    invalid slots.
    """
    packed = k0 // block_size + block_ids.clamp_min(0).long()
    valid = (block_ids >= 0) & (packed < num_blocks)
    target.scatter_(-1, packed.masked_fill(~valid, num_blocks), valid)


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
    """Run DeepSeek-V4.1 sparse-attention indexer via Ascend CANN ``lightning_indexer``.

    CANN requires head_dim=128, 1..64 heads, compression ratio 1..128 and
    effective topk in (512, 1024, 2048). Selected indices need not be sorted.

    Candidate-source and candidate-consumer layers need the paired two-stage kernels
    (``sparse_indexer_supported()``) and publish candidates as the packed-grid bool block
    mask the eager consumers read, carrying the kernel's document-local block ids per query
    span as ``_cann_native_spans`` for consumer layers that run the sparse kernel.
    """
    batch, seq_len, num_heads, head_dim = query.shape
    compressed_len = index_k.shape[1]
    topk = min(topk, compressed_len)
    two_stage = is_candidate_source or candidates is not None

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
        and (not two_stage or sparse_indexer_supported())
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

    if two_stage and not _candidate_geometry_supported(candidate_block_size, candidate_topk_blocks):
        raise ValueError(
            f"cann deepseek_v41 dsa_indexer needs candidate_block_size a power of two in [2, 64] and "
            f"candidate_topk_blocks a multiple of 64 in (0, {_MAX_CANDIDATE_BLOCKS}], got "
            f"{candidate_block_size} and {candidate_topk_blocks}; use dsa_indexer_implementation='eager'."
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
            is_candidate_source=is_candidate_source,
            candidates=candidates,
        )

    output = torch.full((1, seq_len, topk), -1, dtype=torch.int32, device=query.device)
    dev_idx = query.device.index
    ops = _ops()
    num_blocks = -(-compressed_len // candidate_block_size) if is_candidate_source else 0
    # Source kernels append ``(q0, q1, ids)``; consumers look their rows up in the published spans.
    native: list[tuple[int, int, Tensor]] = list(getattr(candidates, "_cann_native_spans", ()))
    emitted = None
    if is_candidate_source:
        emitted = torch.zeros((1, seq_len, num_blocks + 1), dtype=torch.bool, device=query.device)

    for q0, q1, k0, vis_end, ratio, residual, use_cann in runs:
        # Consumer rows may only trust the document-local ids the source kernel produced for them.
        ids = None
        if use_cann and candidates is not None:
            ids = next((span_ids[q0 - a : q1 - a] for a, b, span_ids in native if a <= q0 and q1 <= b), None)
        # Kernel candidate blocks start at the document's first compressed key while every consumer
        # addresses packed blocks, so a source document whose offset is not block-aligned stays eager.
        aligned = not is_candidate_source or k0 % candidate_block_size == 0
        if not use_cann or not aligned or (candidates is not None and ids is None):
            sub_idx, _, sub_emitted = _eager.wrapper(
                query[:, q0:q1],
                index_k,
                weights[:, q0:q1],
                range_starts[q0:q1].to(device=query.device),
                range_ends[q0:q1].to(device=query.device),
                topk,
                return_scores=False,
                candidate_block_size=candidate_block_size,
                candidate_topk_blocks=candidate_topk_blocks,
                is_candidate_source=is_candidate_source,
                candidates=None if candidates is None else candidates[:, q0:q1],
            )
            output[:, q0:q1, :] = sub_idx
            if emitted is not None and sub_emitted is not None:
                emitted[0, q0:q1, :num_blocks] = sub_emitted[0]
            continue

        q_len = q1 - q0
        k_len = vis_end - k0
        with torch.no_grad():
            q_in = _contiguous_4d(query[:, q0:q1].detach())
            k_in = _contiguous_4d(index_k[:, k0:vis_end].detach().unsqueeze(2))
            w_in = weights[:, q0:q1].detach().float().contiguous()
            cmp_res = _cmp_residual(ratio, residual, query.device)
            if ids is not None:
                # The source kernel emits unordered -1 padded ids that are ``candidate_topk_blocks`` wide.
                sel, _ = ops.sparse_lightning_indexer(
                    q_in,
                    k_in,
                    w_in,
                    topk,
                    ids.view(1, q_len, 1, ids.shape[-1]),
                    cmp_residual_k=cmp_res,
                    layout_q="BSND",
                    layout_k="BSND",
                    mask_mode=_SEGMENT_CAUSAL_MASK_MODE,
                    cmp_ratio=ratio,
                    candidate_block_size=candidate_block_size,
                )
            elif is_candidate_source:
                sel, _, cand_ids, _ = ops.lightning_indexer(
                    q_in,
                    k_in,
                    w_in,
                    topk,
                    cmp_residual_k=cmp_res,
                    metadata=_causal_metadata(num_heads, head_dim, topk, q_len, k_len, ratio, residual, dev_idx),
                    layout_q="BSND",
                    layout_k="BSND",
                    mask_mode=_SEGMENT_CAUSAL_MASK_MODE,
                    cmp_ratio=ratio,
                    return_value=0,
                    candidate_topk_blocks=candidate_topk_blocks,
                    candidate_block_size=candidate_block_size,
                )
                cand_ids = cand_ids.reshape(q_len, -1)
                native.append((q0, q1, cand_ids))
                _scatter_candidate_blocks(emitted[0, q0:q1], k0, cand_ids, candidate_block_size, num_blocks)
            else:
                sel, _ = ops.lightning_indexer(
                    q_in,
                    k_in,
                    w_in,
                    topk,
                    cmp_residual_k=cmp_res,
                    metadata=_causal_metadata(num_heads, head_dim, topk, q_len, k_len, ratio, residual, dev_idx),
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

    if emitted is None:
        return output, None, None
    candidates_mask = emitted[:, :, :num_blocks]
    if is_candidate_source and native:
        candidates_mask._cann_native_spans = tuple(native)
    return output, None, candidates_mask
