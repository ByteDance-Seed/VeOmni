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

"""Config for :class:`LladaMoeLlm` and its nested :class:`LLaDAMoEConfig`.

Upstream ``inclusionAI/LLaDA-MoE-7B-A1B-Instruct`` declares
``model_type="llada"`` with ``num_experts=128``: the same family as LLaDA-8B,
sparse instead of dense. The two therefore share one schema and one modeling
class, and this config only restates the sparse defaults under a distinct
``model_type`` -- which is what the separate ``llada_moe_llm`` module, its
graph, and its recipe directory are keyed on.
"""

from __future__ import annotations

from typing import Any

from huggingface_hub.dataclasses import strict

from ...llada.llm.configuration import LLaDAConfig
from ...module_configuration_base import OmniModuleConfig


@strict
class LLaDAMoEConfig(LLaDAConfig):
    """Sparse LLaDA config: the dense schema with MoE fields switched on.

    Keeps ``model_type: llada`` because that is what upstream publishes for this
    checkpoint too; ``num_experts`` is the whole difference. Only the module
    around it carries a distinct type (``llada_moe_llm``), which is what selects
    the sparse backbone class and its graph.
    """

    vocab_size: int = 157184
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 24
    num_attention_heads: int = 32
    num_key_value_heads: int = 4
    max_position_embeddings: int = 32768
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    mask_token_id: int = 156895

    num_experts: int = 128
    moe_intermediate_size: int = 768
    num_experts_per_tok: int = 8
    router_aux_loss_coef: float = 0.001
    use_sliding_window: bool = False
    sliding_window: int | None = 4096


class LladaMoeLlmConfig(OmniModuleConfig):
    """Top-level config for the sparse LLaDA-MoE mask-predictor backbone (no wte, no lm_head)."""

    model_type = "llada_moe_llm"
    sub_configs = {"text_config": LLaDAMoEConfig}

    def __init__(
        self,
        text_config: dict[str, Any] | LLaDAMoEConfig | None = None,
        freeze: bool = False,
        mask_eps: float = 1e-3,
        mask_seed: int = 0,
        **kwargs: Any,
    ):
        if isinstance(text_config, LLaDAMoEConfig):
            self.text_config = text_config
        else:
            self.text_config = self.sub_configs["text_config"](**(text_config or {}))
        self.freeze = freeze
        self.mask_eps = float(mask_eps)
        self.mask_seed = int(mask_seed)
        super().__init__(**kwargs)


__all__ = ["LLaDAMoEConfig", "LladaMoeLlmConfig"]
