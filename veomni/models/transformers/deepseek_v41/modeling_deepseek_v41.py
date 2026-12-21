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

"""Monolithic transformers shell for DeepSeek-V4.1 multimodal SFT/RL.

Reuses SeedOmni DeepSeek-V4.1 vision encode helpers and the mHC/DSA/MoE
backbone without duplicating core architecture code, while presenting a
standard ``VeOmniPreTrainedModel`` / ``ForCausalLM`` interface for
``verl``'s ``VeOmniEngine``.

Token embeddings and ``lm_head`` stay as top-level ``model.embed_tokens`` /
``lm_head`` modules (rather than composing ``DeepseekV41TextEncoder``) so
released HF checkpoint FQNs and verl weight sync stay aligned. DSpark/MTP
is intentionally not mounted here: set ``return_draft_hiddens=False`` and omit
``deepseek_v41_mtp`` until an RL path needs draft losses.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.distributed.tensor import Shard
from transformers.modeling_outputs import BaseModelOutputWithPast

from ....distributed.parallel_plan import ParallelPlan
from ....distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from ....distributed.sequence_parallel import sp_pad_and_slice
from ....ops import VeomniOp
from ....utils.model_outputs import CausalLMOutputWithLogProbs
from ...loss_utils import ForCausalLMLoss
from ...modeling_base import VeOmniPreTrainedModel
from ...seed_omni.modules.deepseek_v41.checkpoint_tensor_converter import quantized_storage_dtype
from ...seed_omni.modules.deepseek_v41.llm.modeling import (
    DeepseekV41Backbone,
    init_deepseek_v41_module_weights,
    shard_packed_row,
)
from ...seed_omni.modules.deepseek_v41.ngram.modeling import (
    DeepseekV41Ngram,
    DeepseekV41NgramTable,
)
from ...seed_omni.modules.deepseek_v41.vision.modeling import (
    DeepseekV41VisionEncoder,
    build_deepseek_v41_vit_metadata,
)
from ...seed_omni.modules.deepseek_v41.vision.processing import image_token_types
from .configuration_deepseek_v41 import DeepseekV41Config


class DeepseekV41VisionTower(DeepseekV41VisionEncoder):
    """Transformers-facing vision tower reusing SeedOmni ``DeepseekV41VisionEncoder``.

    Keeps released checkpoint FQNs under ``model.visual.{vision,aligner,image_*}``
    while exposing a plain ``(pixel_values, image_grid_hw) -> spans`` forward used
    by the monolithic CausalLM wrapper. Carrier packing stays in SeedOmni
    ``TrainingMixin``; this class only calls the pure ``_encode`` path.
    """

    @property
    def dtype(self) -> torch.dtype:
        return self.image_start.dtype

    @property
    def device(self) -> torch.device:
        return self.image_start.device

    def forward(
        self,
        pixel_values: torch.Tensor,
        image_grid_hw: torch.Tensor,
    ) -> torch.Tensor:
        grids = [[int(h), int(w)] for h, w in image_grid_hw.detach().cpu().tolist()]
        vit_metadata = build_deepseek_v41_vit_metadata(
            grids, self.config.rope_dim, self.config.rope_theta, pixel_values.device
        )
        patches = pixel_values.to(dtype=self.dtype)
        sp_enabled = is_parallel_state_initialized() and get_parallel_state().sp_enabled
        if sp_enabled:
            patches = sp_pad_and_slice(patches, dim=0, pad_value=0)

        ratio = self.config.downsample_ratio
        token_types = [
            image_token_types(-(-int(n_h) // ratio), -(-int(n_w) // ratio)).to(device=patches.device)
            for n_h, n_w in grids
        ]
        return self._encode(patches, grids, token_types, vit_metadata)

    def dummy_forward(self) -> torch.Tensor:
        """Minimal pass touching all vision parameters to keep FSDP2 collectives aligned on text-only steps."""
        ratio = self.config.downsample_ratio
        patch = self.config.patch_size
        pixel_values = torch.zeros(ratio * ratio, 3, patch, patch, device=self.device, dtype=self.dtype)
        image_grid_hw = torch.tensor([[ratio, ratio]], device=self.device, dtype=torch.long)
        return self.forward(pixel_values, image_grid_hw)


class DeepseekV41PreTrainedModel(VeOmniPreTrainedModel):
    config_class = DeepseekV41Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["DeepseekV41DecoderLayer", "DeepseekV41VisionBlock", "DeepseekV41NgramTable"]
    _skip_keys_device_placement = ["past_key_values"]
    # DeepseekV41DecoderLayer requires FP32 pre_mix across layers; FSDP2 mixed precision
    # must not cast forward inputs to BF16. Honored by VeOmni ``torch_parallelize`` and
    # verl ``VeOmniEngine``.
    _fsdp_cast_forward_inputs = False

    def get_ignore_modules_in_mixed_precision(self) -> tuple[type[nn.Module], ...] | None:
        ngram_cfg = getattr(self.config, "ngram_config", None)
        if (
            getattr(self.config, "enable_engram", False)
            and ngram_cfg is not None
            and (quantized_storage_dtype(ngram_cfg) is not None or getattr(self.config, "freeze_engram", True))
        ):
            return (DeepseekV41NgramTable,)
        return None

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, DeepseekV41NgramTable) and getattr(module, "is_quantized", False):
            return
        super()._init_weights(module)
        init_deepseek_v41_module_weights(module, self.config.text_config.initializer_range)
        if isinstance(module, DeepseekV41VisionTower):
            nn.init.zeros_(module.image_start)
            nn.init.zeros_(module.image_end)
            nn.init.zeros_(module.image_newline)

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs: dict[str, Any] | None = None, **kwargs: Any
    ):
        checkpoint_kwargs = dict(gradient_checkpointing_kwargs or {})
        if checkpoint_kwargs.get("use_reentrant", False):
            raise ValueError(
                "DeepseekV41ForCausalLM requires non-reentrant activation checkpointing (`use_reentrant=False`)."
            )
        checkpoint_kwargs["use_reentrant"] = False
        super().gradient_checkpointing_enable(gradient_checkpointing_kwargs=checkpoint_kwargs, **kwargs)


class DeepseekV41Model(DeepseekV41Backbone):
    """DeepSeek-V4.1 backbone with token embeddings and optional vision tower.

    Inheriting from :class:`DeepseekV41Backbone` keeps decoder layer FQNs at
    ``model.layers.{i}.*`` and final norm at ``model.norm.weight``, matching
    :class:`DeepseekV41LlmConverter` with zero key rewriting.
    """

    def __init__(self, config: DeepseekV41Config) -> None:
        super().__init__(config.text_config)
        self.root_config = config
        self.embed_tokens = nn.Embedding(
            config.text_config.vocab_size,
            config.text_config.hidden_size,
            padding_idx=config.pad_token_id,
        )
        self.visual = DeepseekV41VisionTower(config.vision_config) if config.enable_vision else None
        if self.visual is not None:
            if config.freeze_vision:
                self.visual.vision.requires_grad_(False)
            if config.freeze_aligner:
                self.visual.aligner.requires_grad_(False)
                self.visual.image_start.requires_grad_(False)
                self.visual.image_end.requires_grad_(False)
                self.visual.image_newline.requires_grad_(False)

        self.ngram = (
            DeepseekV41Ngram(config.ngram_config)
            if (config.enable_engram and config.ngram_config is not None)
            else None
        )
        if self.ngram is not None and config.freeze_engram:
            self.ngram.freeze_model()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embed_tokens = value

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_hw: Optional[torch.Tensor] = None,
        image_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        del attention_mask, kwargs
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either `input_ids` or `inputs_embeds` must be provided.")
            inputs_embeds = self.embed_tokens(input_ids)

        if inputs_embeds.ndim == 2:
            inputs_embeds = inputs_embeds.unsqueeze(0)
            if input_ids is not None and input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)

        batch_size, seq_len, _ = inputs_embeds.shape
        if position_ids is None:
            position_ids = (
                torch.arange(seq_len, device=inputs_embeds.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(batch_size, -1)
            )
        elif position_ids.ndim == 1:
            position_ids = position_ids.unsqueeze(0)
        elif position_ids.ndim == 3:
            position_ids = position_ids[0]

        has_images = pixel_values is not None and pixel_values.numel() > 0
        resolved_image_mask: Optional[torch.Tensor] = None

        if self.visual is not None:
            if has_images:
                if image_grid_hw is None:
                    raise ValueError("`image_grid_hw` must be provided alongside `pixel_values`.")
                image_embeds = self.visual(pixel_values, image_grid_hw).to(
                    device=inputs_embeds.device, dtype=inputs_embeds.dtype
                )
                if image_mask is None:
                    if input_ids is None:
                        raise ValueError("Either `input_ids` or `image_mask` must be provided when passing images.")
                    resolved_image_mask = input_ids == self.root_config.image_token_id
                else:
                    resolved_image_mask = image_mask.to(device=inputs_embeds.device, dtype=torch.bool)
                    if resolved_image_mask.ndim == 1:
                        resolved_image_mask = resolved_image_mask.unsqueeze(0)

                inputs_embeds = inputs_embeds.clone()
                inputs_embeds[resolved_image_mask] = image_embeds
            elif self.training and any(p.requires_grad for p in self.visual.parameters()):
                dummy_embeds = self.visual.dummy_forward()
                inputs_embeds = inputs_embeds + dummy_embeds.sum().to(inputs_embeds.dtype) * 0.0

        ps = get_parallel_state() if is_parallel_state_initialized() else None
        cp_size = ps.cp_size if ps is not None else 1
        cp_rank = ps.cp_rank if ps is not None else 0

        ngram_embeds = None
        if self.ngram is not None:
            if input_ids is None:
                raise ValueError("`input_ids` must be provided when Engram (`enable_engram=True`) is enabled.")
            if resolved_image_mask is not None:
                token_mask = ~resolved_image_mask
            else:
                token_mask = input_ids != self.root_config.image_token_id
            ngram_out = self.ngram(
                input_ids=input_ids,
                token_mask=token_mask,
                position_ids=position_ids,
                cp_size=cp_size,
                cp_rank=cp_rank,
            )
            ngram_embeds = ngram_out["ngram_embeds"]

        # VeOmni MainCollator already slices sequences when Ulysses SP is on.
        # Internal CP sharding only runs for DSA context-parallel (cp_size > 1)
        # where the collator intentionally leaves the full packed row intact.
        shard = None
        if cp_size > 1:
            inputs_embeds, position_ids, ngram_embeds, resolved_image_mask, shard = shard_packed_row(
                inputs_embeds,
                position_ids,
                ngram_embeds,
                resolved_image_mask,
                ps.cp_group,
                cp_rank,
                cp_size,
            )

        # MTP / DSpark is not mounted on this CausalLM wrapper; draft hiddens stay off.
        backbone_outputs = super().forward(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            ngram_embeds=ngram_embeds,
            image_mask=resolved_image_mask,
            return_draft_hiddens=False,
            shard=shard,
        )
        return BaseModelOutputWithPast(last_hidden_state=backbone_outputs["hidden_states"])


class DeepseekV41ForCausalLM(DeepseekV41PreTrainedModel):
    """Monolithic DeepSeek-V4.1 causal LM with integrated vision tower."""

    _tied_weights_keys = {}

    def __init__(self, config: DeepseekV41Config) -> None:
        super().__init__(config)
        self.model = DeepseekV41Model(config)
        self.vocab_size = config.text_config.vocab_size
        self.lm_head = nn.Linear(config.text_config.hidden_size, self.vocab_size, bias=False)
        ce_impl = (getattr(config, "ops_implementation", None) or {}).get("cross_entropy_loss_implementation")
        self.veomni_ce = VeomniOp("cross_entropy_loss", "standard", ce_impl)
        self.loss_function = partial(ForCausalLMLoss, op=self.veomni_ce)
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.lm_head = new_embeddings

    def float(self):
        ngram = self.model.ngram
        keep_ngram_dtype = ngram is not None and (
            quantized_storage_dtype(ngram.config) is not None or getattr(self.config, "freeze_engram", True)
        )
        if not keep_ngram_dtype:
            return super().float()
        self.model._modules["ngram"] = None
        try:
            return super().float()
        finally:
            self.model._modules["ngram"] = ngram

    def get_parallel_plan(self) -> ParallelPlan:
        extra_plan: dict[str, dict[str, Shard]] = {
            "ep": {
                "model.layers.*.mlp.experts.gate_up_proj": Shard(0),
                "model.layers.*.mlp.experts.down_proj": Shard(0),
            }
        }
        if self.model.ngram is not None:
            ngram_plan = self.model.ngram.get_parallel_plan().extra_parallel_plan.get("emb", {})
            if ngram_plan:
                extra_plan["emb"] = {f"model.ngram.{k}": v for k, v in ngram_plan.items()}
        return ParallelPlan(extra_parallel_plan=extra_plan)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_hw: Optional[torch.Tensor] = None,
        image_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithLogProbs:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            image_grid_hw=image_grid_hw,
            image_mask=image_mask,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state

        loss = None
        logits = None
        fused_linear_aux = None
        if labels is not None or kwargs.get("return_log_probs", False):
            loss, logits, fused_linear_aux = self.loss_function(
                labels=labels,
                hidden_states=hidden_states,
                weights=self.lm_head.weight,
                vocab_size=self.vocab_size,
                **kwargs,
            )
        else:
            logits = self.lm_head(hidden_states)

        return CausalLMOutputWithLogProbs(loss=loss, logits=logits, fused_linear_aux=fused_linear_aux)


__all__ = [
    "DeepseekV41ForCausalLM",
    "DeepseekV41Model",
    "DeepseekV41PreTrainedModel",
    "DeepseekV41VisionTower",
]
