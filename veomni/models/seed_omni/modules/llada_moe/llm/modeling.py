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

"""Sparse LLaDA-MoE backbone.

The stack is :class:`~..llada.llm.modeling.LladaLlm` itself: which block gets
built comes from ``text_config.is_moe``, not from the class. Only the module
identity differs -- ``llada_moe_llm``, its sparse-default config, and the graph
and recipe directory keyed on that name -- so this subclass overrides nothing
but the config class and the module prefix.

The renamed aliases below keep the ``LLaDAMoE*`` spellings that existing imports
and the checkpoint converters use; they are the same objects as the ``llada``
ones, not copies.
"""

from __future__ import annotations

from torch.distributed._tensor import Shard

from ......distributed.parallel_plan import ParallelPlan
from ...llada.llm.modeling import (
    LLaDAAttention,
    LLaDACheckpointTensorConverter,
    LLaDADecoderLayer,
    LLaDAExperts,
    LLaDAMLP,
    LLaDAModel,
    LLaDAPreTrainedModel,
    LLaDARMSNorm,
    LLaDARotaryEmbedding,
    LLaDASparseMoeBlock,
    LLaDATopKRouter,
    LladaLlm,
    convert_llada_moe_fqn_to_index_mapping,
    load_balancing_loss_func,
    ulysses_load_balancing_loss,
)
from .configuration import LLaDAMoEConfig, LladaMoeLlmConfig


class LladaMoeLlm(LladaLlm):
    """Sparse LLaDA-MoE transformer stack without ``embed_tokens`` or ``lm_head``.

    ``LladaLlm`` with the sparse module identity. ``LladaMoeLlmConfig`` carries
    ``num_experts > 0``, which is what makes the shared base build the router
    block and emit ``aux_loss``.
    """

    config_class = LladaMoeLlmConfig
    base_model_prefix = "llada_moe_llm"

    def get_parallel_plan(self) -> ParallelPlan:
        """Shard fused expert weights over the ``ep`` group.

        Overridden rather than inherited because the base has to ask the config
        whether it is sparse; this module is sparse by definition, and reading
        no config keeps the plan answerable without a built model.
        """
        ep_plan = {
            "language_model.layers.*.mlp.experts.gate_up_proj": Shard(0),
            "language_model.layers.*.mlp.experts.down_proj": Shard(0),
        }
        return ParallelPlan(extra_parallel_plan={"ep": ep_plan})


LLaDAMoECheckpointTensorConverter = LLaDACheckpointTensorConverter
LLaDAMoEModel = LLaDAModel
LLaDAMoEPreTrainedModel = LLaDAPreTrainedModel
LLaDAMoEAttention = LLaDAAttention
LLaDAMoEDecoderLayer = LLaDADecoderLayer
LLaDAMoERMSNorm = LLaDARMSNorm
LLaDAMoERotaryEmbedding = LLaDARotaryEmbedding
LLaDAMoEMLP = LLaDAMLP
LLaDAMoEExperts = LLaDAExperts
LLaDAMoETopKRouter = LLaDATopKRouter
LLaDAMoESparseMoeBlock = LLaDASparseMoeBlock


def _create_llada_moe_llm_checkpoint_tensor_converter(model: LladaMoeLlm) -> LLaDACheckpointTensorConverter:
    """Per-expert -> fused experts converter for the omni backbone."""
    return LLaDACheckpointTensorConverter(num_experts=model.config.text_config.num_experts)


# Set on the subclass only: the dense backbone has no per-expert keys to fuse.
LladaMoeLlm._create_checkpoint_tensor_converter = staticmethod(_create_llada_moe_llm_checkpoint_tensor_converter)
LladaMoeLlm._convert_fqn_to_index_mapping = staticmethod(convert_llada_moe_fqn_to_index_mapping)


__all__ = [
    "LLaDAMoEAttention",
    "LLaDAMoECheckpointTensorConverter",
    "LLaDAMoEConfig",
    "LLaDAMoEDecoderLayer",
    "LLaDAMoEExperts",
    "LLaDAMoEMLP",
    "LLaDAMoEModel",
    "LLaDAMoEPreTrainedModel",
    "LLaDAMoERMSNorm",
    "LLaDAMoERotaryEmbedding",
    "LLaDAMoESparseMoeBlock",
    "LLaDAMoETopKRouter",
    "LladaMoeLlm",
    "LladaMoeLlmConfig",
    "convert_llada_moe_fqn_to_index_mapping",
    "load_balancing_loss_func",
    "ulysses_load_balancing_loss",
]
