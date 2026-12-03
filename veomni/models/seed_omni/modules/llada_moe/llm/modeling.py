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

"""Sparse LLaDA-MoE bidirectional backbone (no wte / lm_head)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from ......distributed.parallel_state import get_parallel_state
from .....transformers.llada_moe.checkpoint_tensor_converter import (
    LLaDAMoECheckpointTensorConverter,
    convert_llada_moe_fqn_to_index_mapping,
)
from .....transformers.llada_moe.modeling_llada_moe import (
    LLaDAMoEModel,
    load_balancing_loss_func,
    ulysses_load_balancing_loss,
)
from ...module_modeling_base import PretrainedOmniModule
from .configuration import LladaMoeLlmConfig


class LladaMoeLlm(PretrainedOmniModule):
    """Sparse LLaDA-MoE transformer stack without ``embed_tokens`` or ``lm_head``.

    Reuses the dense :class:`~..llada.text_encoder.modeling.LladaTextEncoder`
    sibling for embedding lookup, masked-CE decoding, and low-confidence
    remasking. Emits ``aux_loss`` (unweighted, unfolded) alongside
    ``hidden_states`` so ``llada_text_encoder.decode`` adds
    ``router_aux_loss_coef * aux_loss`` *after* the global sample-count
    division.
    """

    config_class = LladaMoeLlmConfig
    base_model_prefix = "llada_moe_llm"
    main_input_name = "inputs_embeds"
    _no_split_modules = ["LLaDAMoEDecoderLayer"]
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _supports_attention_backend = True

    def __init__(self, config: LladaMoeLlmConfig):
        super().__init__(config)
        self.config = config
        self.language_model = LLaDAMoEModel._from_config(
            self.config.text_config,
            attn_implementation=self.config._attn_implementation,
        )
        self.language_model.set_input_embeddings(nn.Identity())
        self.num_experts = self.config.text_config.num_experts
        self.num_experts_per_tok = self.config.text_config.num_experts_per_tok
        self.router_aux_loss_coef = self.config.text_config.router_aux_loss_coef
        self.post_init()

    def freeze_model(self) -> None:
        if getattr(self.config, "freeze", False):
            self.language_model.requires_grad_(False)

    def forward(
        self,
        inputs_embeds: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        output_router_logits: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if output_router_logits is None:
            output_router_logits = bool(getattr(self.config.text_config, "output_router_logits", False))
        varlen_kwargs = {
            k: kwargs[k] for k in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k") if k in kwargs
        }
        outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            output_router_logits=output_router_logits,
            **varlen_kwargs,
        )
        result: dict[str, Any] = {"hidden_states": outputs.last_hidden_state}
        if output_router_logits and outputs.router_logits is not None:
            if get_parallel_state().ulysses_enabled:
                aux_loss = ulysses_load_balancing_loss(
                    outputs.router_logits, self.num_experts, self.num_experts_per_tok
                )
            else:
                aux_loss = load_balancing_loss_func(
                    outputs.router_logits,
                    self.num_experts,
                    self.num_experts_per_tok,
                    attention_mask,
                )
            result["aux_loss"] = aux_loss
            result["router_aux_loss_coef"] = self.router_aux_loss_coef
        return result

    def generate(
        self,
        inputs_embeds: torch.FloatTensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run one bidirectional pass over the current denoising row's embeddings."""
        del kwargs
        if inputs_embeds is None:
            return {}
        embeds = inputs_embeds.to(self.device)
        if embeds.dim() == 2:
            embeds = embeds.unsqueeze(0)
        attention_mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
        outputs = self.language_model(
            inputs_embeds=embeds,
            attention_mask=attention_mask,
            use_cache=False,
            output_router_logits=False,
        )
        return {"llada_hidden_states": outputs.last_hidden_state}


def _create_llada_moe_llm_checkpoint_tensor_converter(model: LladaMoeLlm) -> LLaDAMoECheckpointTensorConverter:
    """Per-expert -> fused experts converter for the omni backbone."""
    return LLaDAMoECheckpointTensorConverter(num_experts=model.config.text_config.num_experts)


LladaMoeLlm._create_checkpoint_tensor_converter = staticmethod(_create_llada_moe_llm_checkpoint_tensor_converter)
LladaMoeLlm._convert_fqn_to_index_mapping = staticmethod(convert_llada_moe_fqn_to_index_mapping)


__all__ = ["LladaMoeLlm"]
