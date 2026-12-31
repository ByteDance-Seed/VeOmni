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

"""Bidirectional attention on one unpadded TND sequence with a trainable zero-value sink per query head."""

from contextlib import nullcontext

import torch


def _validate_inputs(q, k, v, sinks):
    if q.ndim != 3 or k.ndim != 3 or v.shape != k.shape or q.size(-1) != k.size(-1):
        raise ValueError("Expected TND queries, keys and values with matching KV shapes and head dimensions.")
    if not all(q.shape) or not all(k.shape) or q.size(1) % k.size(1):
        raise ValueError("Expected nonempty sequences and a positive integer number of query heads per KV head.")
    if sinks.shape != (q.size(1),):
        raise ValueError("Expected one sink logit per query head.")
    if not (q.device == k.device == v.device == sinks.device):
        raise ValueError("Queries, keys, values and sinks must share one device.")


def eager_attention_with_sinks(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """Apply GQA with differentiable log-normalizers and round ordinary attention before sink scaling."""
    _validate_inputs(q, k, v, sinks)
    rows, heads, dim = q.shape
    groups = k.size(1)
    # Fold all query heads sharing a KV head into one matrix without repeating K/V.
    queries = q.transpose(0, 1).reshape(groups, (heads // groups) * rows, dim)
    with torch.autocast(q.device.type, enabled=False) if not q.is_meta else nullcontext():
        scores = torch.bmm(queries.float(), k.float().permute(1, 2, 0)) * dim**-0.5
        values = torch.bmm(scores.softmax(-1), v.float().transpose(0, 1))
        keep = torch.sigmoid(scores.logsumexp(-1).view(heads, rows) - sinks.float()[:, None])
        values = values.view(heads, rows, dim).to(q.dtype)
        result = (values.float() * keep.unsqueeze(-1)).to(q.dtype)
    return result.transpose(0, 1)


def npu_attention_with_sinks(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """Run Ascend FA with native sink gradients for BF16 TND inputs and FP32 per-head logits."""
    import torch_npu

    _validate_inputs(q, k, v, sinks)
    if q.device.type != "npu" or q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("Ascend bidirectional sink attention requires BF16 queries, keys and values on NPU.")
    if not hasattr(torch_npu, "npu_fusion_attention_v2"):
        raise RuntimeError("Ascend sink attention requires torch_npu.npu_fusion_attention_v2 with sink support.")
    length, heads, dim = q.shape
    return torch_npu.npu_fusion_attention_v2(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        heads,
        "TND",
        scale=dim**-0.5,
        keep_prob=1.0,
        actual_seq_qlen=[length],
        actual_seq_kvlen=[k.size(0)],
        sink=sinks.float().contiguous(),
    )[0]
