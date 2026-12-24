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


# Temporary: ops and older tests still import these from distributed.moe.
from ...ops.kernels.moe_experts.shared.ep import EPGroupGemm, EPMergedFc1GroupGemm
from .comm import allgather_tokens_in_ep, gather_ep_rank_token_counts, reduce_scatter_tokens_in_ep
from .moe_layer import (
    cumsum_to_counts,
    dispatch_to_ep_class,
    expert_parallel_size,
    preprocess,
    token_pre_all2all,
    tokens_post_all2all,
)


__all__ = [
    "preprocess",
    "token_pre_all2all",
    "tokens_post_all2all",
    "dispatch_to_ep_class",
    "cumsum_to_counts",
    "expert_parallel_size",
    "EPGroupGemm",
    "EPMergedFc1GroupGemm",
    "gather_ep_rank_token_counts",
    "allgather_tokens_in_ep",
    "reduce_scatter_tokens_in_ep",
]
