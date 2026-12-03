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

"""Dense LLaDA bidirectional backbone (no wte / lm_head)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .....transformers.llada.modeling_llada import LLaDAModel
from ...module_modeling_base import PretrainedOmniModule
from .configuration import LladaLlmConfig


class LladaLlm(PretrainedOmniModule):
    """Dense LLaDA transformer stack without ``embed_tokens`` or ``lm_head``.

    The sibling ``llada_text_encoder`` embeds packed token ids before this node
    and scores ``hidden_states`` against the masked-diffusion objective after it.
    """

    config_class = LladaLlmConfig
    base_model_prefix = "llada_llm"
    main_input_name = "inputs_embeds"
    _no_split_modules = ["LLaDADecoderLayer"]
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _supports_attention_backend = True

    def __init__(self, config: LladaLlmConfig):
        super().__init__(config)
        self.config = config
        self.language_model = LLaDAModel._from_config(
            self.config.text_config,
            attn_implementation=self.config._attn_implementation,
        )
        self.language_model.set_input_embeddings(nn.Identity())
        self.post_init()

    def freeze_model(self) -> None:
        if getattr(self.config, "freeze", False):
            self.language_model.requires_grad_(False)

    def forward(
        self,
        inputs_embeds: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        varlen_kwargs = {
            k: kwargs[k] for k in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k") if k in kwargs
        }
        outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            **varlen_kwargs,
        )
        return {"hidden_states": outputs.last_hidden_state}

    def generate(
        self,
        inputs_embeds: torch.FloatTensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run one bidirectional pass over the current denoising row's embeddings.

        When ``llada_text_encoder`` emitted ``text_done`` on this FSM pass, it sets
        ``inputs_embeds=None`` so the backbone skips a wasted terminal pass.
        """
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
        )
        return {"llada_hidden_states": outputs.last_hidden_state}


__all__ = ["LladaLlm"]
