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

"""Config for :class:`LladaLlm` and its nested :class:`LLaDAConfig`.

Upstream ships one architecture family under one ``model_type="llada"``:
``GSAI-ML/LLaDA-8B-*`` is dense and ``inclusionAI/LLaDA-MoE-7B-A1B-Instruct``
is sparse, and the two are told apart by ``num_experts``, not by a type. This
config carries both shapes; :attr:`is_moe` is the single predicate the modeling
branches on. :class:`LLaDAMoEConfig` in ``llada_moe`` is the same schema with
the sparse defaults and its own ``model_type``, because the two families keep
separate module graphs and default recipe directories.
"""

from __future__ import annotations

from typing import Any

from huggingface_hub.dataclasses import strict
from transformers.configuration_utils import PreTrainedConfig
from transformers.modeling_rope_utils import RopeParameters
from transformers.utils.type_validators import interval

from .....configuration_base import VeOmniPretrainedConfig
from ...module_configuration_base import OmniModuleConfig


_DENSE_TP_PLAN = {
    "layers.*.self_attn.q_proj": "colwise",
    "layers.*.self_attn.k_proj": "colwise",
    "layers.*.self_attn.v_proj": "colwise",
    "layers.*.self_attn.o_proj": "rowwise",
    "layers.*.mlp.gate_proj": "colwise",
    "layers.*.mlp.up_proj": "colwise",
    "layers.*.mlp.down_proj": "rowwise",
}

#: The sparse block adds qk-norm and the fused expert tensors on top of the dense set.
_MOE_TP_PLAN = {
    "layers.*.self_attn.q_proj": "colwise",
    "layers.*.self_attn.k_proj": "colwise",
    "layers.*.self_attn.v_proj": "colwise",
    "layers.*.self_attn.q_norm": "replicated_with_grad_allreduce",
    "layers.*.self_attn.k_norm": "replicated_with_grad_allreduce",
    "layers.*.self_attn.o_proj": "rowwise",
    "layers.*.mlp.experts.gate_up_proj": "packed_colwise",
    "layers.*.mlp.experts.down_proj": "rowwise",
    "layers.*.mlp.experts": "moe_tp_experts",
    "layers.*.mlp.gate_proj": "colwise",
    "layers.*.mlp.up_proj": "colwise",
    "layers.*.mlp.down_proj": "rowwise",
}

_MOE_EP_PLAN = {
    "layers.*.mlp.gate": "ep_router",
    "layers.*.mlp.experts.gate_up_proj": "grouped_gemm",
    "layers.*.mlp.experts.down_proj": "grouped_gemm",
    "layers.*.mlp.experts": "moe_tp_experts",
}

_PP_PLAN = {
    "embed_tokens": (["input_ids"], ["inputs_embeds"]),
    "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
    "norm": (["hidden_states"], ["hidden_states"]),
}


@strict
class LLaDAConfig(VeOmniPretrainedConfig, PreTrainedConfig):
    """Config for a LLaDA mask-predictor backbone, dense or sparse.

    ``num_experts == 0`` (the default, and what LLaDA-8B ships) builds the dense
    Llama-shaped block. ``num_experts > 0`` builds the Qwen3-MoE-shaped block:
    qk-norm on attention, a fused-expert MLP behind a softmax router, and
    optional sliding-window attention. Every default below is a dense-8B value;
    a sparse checkpoint states its own.
    """

    model_type = "llada"
    keys_to_ignore_at_inference = ["past_key_values"]

    vocab_size: int = 126464
    hidden_size: int = 4096
    intermediate_size: int = 11008
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int | None = None
    hidden_act: str = "silu"
    max_position_embeddings: int = 2048
    initializer_range: float = interval(min=0.0, max=1.0)(default=0.02)
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    pad_token_id: int | None = None
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 2
    pretraining_tp: int | None = 1
    tie_word_embeddings: bool = False
    rope_parameters: RopeParameters | dict | None = None
    attention_bias: bool = False
    attention_dropout: int | float | None = 0.0
    mlp_bias: bool = False
    head_dim: int | None = None
    mask_token_id: int = 126336

    # Sparse block. All inert at their defaults, so a dense checkpoint that never
    # states them still builds the dense block.
    num_experts: int = 0
    moe_intermediate_size: int = 0
    num_experts_per_tok: int = 0
    norm_topk_prob: bool = False
    decoder_sparse_step: int = 1
    mlp_only_layers: list[int] | None = None
    router_aux_loss_coef: float = 0.0
    output_router_logits: bool = False
    use_sliding_window: bool = False
    sliding_window: int | None = None

    def __post_init__(self, **kwargs):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.mlp_only_layers is None:
            self.mlp_only_layers = []
        self.sliding_window = self.sliding_window if self.use_sliding_window else None
        super().__post_init__(**kwargs)

    @property
    def is_moe(self) -> bool:
        """Whether the block is sparse. The single predicate the modeling branches on."""
        return self.num_experts > 0

    @property
    def base_model_tp_plan(self) -> dict[str, str]:
        return dict(_MOE_TP_PLAN) if self.is_moe else dict(_DENSE_TP_PLAN)

    @property
    def base_model_ep_plan(self) -> dict[str, str]:
        return dict(_MOE_EP_PLAN) if self.is_moe else {}

    @property
    def base_model_pp_plan(self) -> dict[str, tuple[list[str], list[str]]]:
        return dict(_PP_PLAN)

    def validate_architecture(self):
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"The hidden size ({self.hidden_size}) is not a multiple of the number of attention "
                f"heads ({self.num_attention_heads})."
            )


class LladaLlmConfig(OmniModuleConfig):
    """Top-level config for the dense LLaDA mask-predictor backbone (no wte, no lm_head)."""

    model_type = "llada_llm"
    sub_configs = {"text_config": LLaDAConfig}

    def __init__(
        self,
        text_config: dict[str, Any] | LLaDAConfig | None = None,
        freeze: bool = False,
        mask_eps: float = 1e-3,
        mask_seed: int = 0,
        **kwargs: Any,
    ):
        if isinstance(text_config, LLaDAConfig):
            self.text_config = text_config
        else:
            self.text_config = self.sub_configs["text_config"](**(text_config or {}))
        self.freeze = freeze
        self.mask_eps = float(mask_eps)
        self.mask_seed = int(mask_seed)
        super().__init__(**kwargs)


__all__ = ["LLaDAConfig", "LladaLlmConfig"]
