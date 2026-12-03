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

"""DiffusionGemma shared encoder/decoder transformer backbone (no vision tower, no wte, no lm_head).

Exposes two training endpoints in the multi-endpoint DAG:

* ``self_cond`` — Pass 1 (``torch.no_grad``) over detached embeddings with zero
  self-conditioning signal; returns ``self_cond_hidden_states`` for
  ``diffusion_gemma_text_encoder.soft_embed``.
* ``forward`` — Pass 2 (with grad) using the soft embeddings produced by
  ``diffusion_gemma_text_encoder.soft_embed``; returns ``hidden_states`` and
  ``encoder_hidden_states`` for ``diffusion_gemma_text_encoder.decode``.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn

from .....transformers.diffusion_gemma.modeling_diffusion_gemma import (
    DiffusionGemmaModel,
    set_batch_invariant_mode,
)
from .....transformers.diffusion_gemma.parallel_plan import retie_encoder_to_decoder
from ...module_modeling_base import PretrainedOmniModule
from .configuration import DiffusionGemmaLlmConfig


class DiffusionGemmaLlm(PretrainedOmniModule):
    """Shared encoder/decoder transformer backbone for DiffusionGemma.

    Replaces both ``decoder.embed_tokens`` and
    ``encoder.language_model.embed_tokens`` with ``nn.Identity()`` and constructs
    the inner :class:`DiffusionGemmaModel` with ``vision_config=None``.
    """

    config_class = DiffusionGemmaLlmConfig
    base_model_prefix = "diffusion_gemma_llm"
    main_input_name = "encoder_inputs_embeds"
    # List ONLY the decoder layer class: encoder and decoder share the same
    # parameter objects, so listing both would wrap the shared weights in two
    # FSDP2 units and fail in backward `setStorage` (see
    # `DiffusionGemmaPreTrainedModel._no_split_modules`).
    _no_split_modules = ["DiffusionGemmaDecoderTextLayer"]
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_attention_backend = True

    def __init__(self, config: DiffusionGemmaLlmConfig):
        super().__init__(config)
        self.config = config
        inner_cfg = copy.deepcopy(config.backbone_config)
        inner_cfg.vision_config = None
        if config._attn_implementation is not None:
            inner_cfg._attn_implementation = config._attn_implementation
            inner_cfg.text_config._attn_implementation = config._attn_implementation
        self.model = DiffusionGemmaModel._from_config(inner_cfg)
        self.model.decoder.embed_tokens = nn.Identity()
        self.model.encoder.language_model.set_input_embeddings(nn.Identity())
        # Embeddings live in `diffusion_gemma_text_encoder`; drop the now-absent
        # embed_tokens tie from the instance copy so `post_init()`/`tie_weights()`
        # only ties the encoder/decoder transformer weights.
        if isinstance(self.model._tied_weights_keys, dict):
            self.model._tied_weights_keys = {
                k: v
                for k, v in self.model._tied_weights_keys.items()
                if k != "encoder.language_model.embed_tokens.weight"
            }
        if isinstance(getattr(self.model, "all_tied_weights_keys", None), dict):
            self.model.all_tied_weights_keys.pop("encoder.language_model.embed_tokens.weight", None)
        self._infer_kv_cache: Any = None
        self._infer_context_mask: torch.Tensor | None = None
        self.post_init()

    def reset_local_inference_state(self) -> None:
        super().reset_local_inference_state()
        self._infer_kv_cache = None
        self._infer_context_mask = None

    def freeze_model(self) -> None:
        if getattr(self.config, "freeze", False):
            self.model.requires_grad_(False)

    def retie_shared_weights(self) -> int:
        """Re-point encoder parameters at decoder parameters after meta init or EP sharding."""
        return retie_encoder_to_decoder(self)

    def self_cond(
        self,
        encoder_inputs_embeds: torch.FloatTensor | None = None,
        decoder_inputs_embeds: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | dict | None = None,
        position_ids: torch.LongTensor | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        decoder_attention_mask: torch.Tensor | dict | None = None,
        decoder_position_ids: torch.LongTensor | None = None,
        pack_samples: bool = False,
        self_conditioning_active: bool = False,
        self_conditioning_batch_invariant: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Pass 1 (``no_grad``): compute decoder hidden states with zero self-conditioning."""
        del kwargs
        if not self.training or not self_conditioning_active or decoder_inputs_embeds is None:
            return {"self_cond_hidden_states": None}

        with torch.no_grad(), set_batch_invariant_mode(bool(self_conditioning_batch_invariant)):
            outputs = self.model(
                inputs_embeds=encoder_inputs_embeds.detach() if encoder_inputs_embeds is not None else None,
                decoder_inputs_embeds=decoder_inputs_embeds.detach(),
                attention_mask=attention_mask,
                position_ids=position_ids,
                mm_token_type_ids=mm_token_type_ids,
                decoder_attention_mask=decoder_attention_mask,
                decoder_position_ids=decoder_position_ids,
                pack_samples=pack_samples,
            )
        return {"self_cond_hidden_states": outputs.last_hidden_state}

    def forward(
        self,
        encoder_inputs_embeds: torch.FloatTensor | None = None,
        decoder_inputs_embeds: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | dict | None = None,
        position_ids: torch.LongTensor | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        decoder_attention_mask: torch.Tensor | dict | None = None,
        decoder_position_ids: torch.LongTensor | None = None,
        self_conditioning_embeddings: torch.FloatTensor | None = None,
        self_conditioning_mask: torch.BoolTensor | None = None,
        pack_samples: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Pass 2 (with grad): encoder + decoder forward conditioned on soft embeddings."""
        del kwargs
        outputs = self.model(
            inputs_embeds=encoder_inputs_embeds,
            decoder_inputs_embeds=decoder_inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            mm_token_type_ids=mm_token_type_ids,
            decoder_attention_mask=decoder_attention_mask,
            decoder_position_ids=decoder_position_ids,
            self_conditioning_embeddings=self_conditioning_embeddings,
            self_conditioning_mask=self_conditioning_mask,
            pack_samples=pack_samples,
        )
        return {
            "hidden_states": outputs.last_hidden_state,
            "encoder_hidden_states": outputs.encoder_last_hidden_state,
        }

    @torch.no_grad()
    def generate(
        self,
        encoder_inputs_embeds: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        decoder_inputs_embeds: torch.FloatTensor | None = None,
        self_conditioning_embeddings: torch.FloatTensor | None = None,
        commit_canvas_embeds: torch.FloatTensor | None = None,
        is_prompt_prefill: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Serve both ``prompt_encode`` (causal encoder prefill) and ``diffuse`` (decoder step + block commit)."""
        del kwargs
        if is_prompt_prefill:
            if encoder_inputs_embeds is None:
                raise RuntimeError("DiffusionGemmaLlm.generate: `prompt_encode` requires `encoder_inputs_embeds`.")
            embeds = encoder_inputs_embeds.to(self.device)
            if attention_mask is None:
                context_mask = torch.ones(embeds.shape[:2], dtype=torch.bool, device=embeds.device)
            else:
                context_mask = attention_mask.to(device=embeds.device, dtype=torch.bool)
            encoder_kwargs: dict[str, Any] = {
                "inputs_embeds": embeds,
                "attention_mask": context_mask,
            }
            if mm_token_type_ids is not None:
                encoder_kwargs["mm_token_type_ids"] = mm_token_type_ids.to(embeds.device)
            encoder_outputs = self.model.encoder(**encoder_kwargs)
            self._infer_kv_cache = encoder_outputs.past_key_values
            self._infer_context_mask = context_mask
            return {}

        if decoder_inputs_embeds is None:
            return {}

        if self._infer_kv_cache is None or self._infer_context_mask is None:
            raise RuntimeError(
                "DiffusionGemmaLlm.generate: `diffuse` entered before `prompt_encode` populated KV cache."
            )

        # Equation (4): commit previous finished canvas into the causal encoder KV cache.
        if commit_canvas_embeds is not None:
            commit_embeds = commit_canvas_embeds.to(self.device)
            new_mask = torch.nn.functional.pad(self._infer_context_mask, (0, commit_embeds.shape[1]), value=True)
            self.model.encoder(
                inputs_embeds=commit_embeds,
                attention_mask=new_mask,
                past_key_values=self._infer_kv_cache,
            )
            self._infer_context_mask = new_mask

        canvas_embeds = decoder_inputs_embeds.to(self.device)
        canvas_len = canvas_embeds.shape[1]
        decoder_attention_mask = torch.nn.functional.pad(self._infer_context_mask, (0, canvas_len), value=True)
        sc_embeds = (
            self_conditioning_embeddings.to(self.device)
            if isinstance(self_conditioning_embeddings, torch.Tensor)
            else None
        )
        outputs = self.model.decoder(
            decoder_inputs_embeds=canvas_embeds,
            past_key_values=self._infer_kv_cache,
            self_conditioning_embeddings=sc_embeds,
            decoder_attention_mask=decoder_attention_mask,
        )
        return {"dg_hidden_states": outputs.last_hidden_state}


__all__ = ["DiffusionGemmaLlm"]
