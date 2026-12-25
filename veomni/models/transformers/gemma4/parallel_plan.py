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

from torch.distributed._tensor import Shard

from ....distributed.parallel_plan import ParallelPlan


def get_parallel_plan(text_module_prefix: str = "model"):
    """Expert-parallel plan for Gemma 4's fused expert weights.

    The routed experts are stored as two fused tensors per layer:

    * ``gate_up_proj``: ``[num_experts, 2 * moe_intermediate_size, hidden_size]``
    * ``down_proj``:    ``[num_experts, hidden_size, moe_intermediate_size]``

    Both are sharded on dim 0, so ``ep_size`` splits the expert axis only: with
    the released 128 experts and ``ep_size=2`` each rank owns 64 contiguous
    experts while ``top_k_experts=8`` routing stays global. That is the same
    contract ``qwen3_moe`` and ``kimi_k3`` use for their fused expert tensors.

    ``text_module_prefix`` depends on the top-level wrapper:

    * ``Gemma4ForCausalLM`` -> ``model``  (``model.layers.*.experts.*``)
    * ``Gemma4TextModel``   -> ``""``      (``layers.*.experts.*``)
    """
    prefix = f"{text_module_prefix}." if text_module_prefix else ""
    ep_plan = {
        f"{prefix}layers.*.experts.gate_up_proj": Shard(0),
        f"{prefix}layers.*.experts.down_proj": Shard(0),
    }
    return ParallelPlan(
        extra_parallel_plan={
            "ep": ep_plan,
        }
    )
