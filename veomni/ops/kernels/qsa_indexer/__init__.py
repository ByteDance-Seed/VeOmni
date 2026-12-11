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


"""Qwen4-Exp query-sparse block indexer.

``qsa_indexer`` selects the top-k visible compressed blocks per query;
projections, RoPE, packed metadata, and the compressed-row gather stay in
the model. Two variants carry the two tensor contracts: ``standard`` keeps
the scores-based topk row — ``eager`` takes the already-projected ReLU
block scores and a visibility mask and runs PyTorch topk — and ``fused``
carries the CANN LightningIndexerV2 row ``npu_ascendc``, which fuses the
score computation and the top-k (Ascend NPU with ``cann_ops_transformer``).
"""

from ...platform import NpuKernelRequirement
from ...registry import register_op
from .standard import eager as qsa_indexer_eager
from .standard import npu_ascendc as qsa_indexer_npu_ascendc


register_op(
    "qsa_indexer",
    "standard",
    "eager",
    description="PyTorch QSA block top-k with a finite visibility mask",
    wrapper=qsa_indexer_eager.wrapper,
)

register_op(
    "qsa_indexer",
    "fused",
    "npu_ascendc",
    description="Ascend CANN Lightning Indexer QSA block selection",
    wrapper=qsa_indexer_npu_ascendc.wrapper,
    requirement=NpuKernelRequirement(),
    requires=("cann_ops_transformer",),
)
