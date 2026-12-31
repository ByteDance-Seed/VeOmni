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

from dataclasses import dataclass
from functools import partial
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import Shard
from transformers.modeling_outputs import BaseModelOutputWithPast

from ....distributed.parallel_plan import ParallelPlan
from ....distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from ....distributed.sequence_parallel import gather_outputs, reduce_sequence_parallel_loss, sp_pad_and_slice
from ....ops import VeomniOp
from ....utils.constants import IGNORE_INDEX
from ....utils.model_outputs import CausalLMOutputWithLogProbs
from ...loss_utils import ForCausalLMLoss
from ...modeling_base import VeOmniPreTrainedModel
from ...seed_omni.modules.deepseek_v41.checkpoint_tensor_converter import quantized_storage_dtype
from ...seed_omni.modules.deepseek_v41.llm.modeling import (
    DeepseekV41Backbone,
    SequenceShard,
    fold_indexer_kl_loss,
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
from ..deepseek_v4.packed_utils import ensure_unmasked_packed_attention
from .configuration_deepseek_v41 import DeepseekV41Config


@dataclass
class DeepseekV41ModelOutput(BaseModelOutputWithPast):
    """Backbone output carrying optional indexer KL loss terms and CP shard metadata."""

    indexer_kl_total: Optional[torch.Tensor] = None
    indexer_query_tokens: Optional[int] = None
    _cp_shard: Optional[SequenceShard] = None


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
        *,
        patches_pre_sharded: bool | None = None,
    ) -> torch.Tensor:
        grids = [[int(h), int(w)] for h, w in image_grid_hw.detach().cpu().tolist()]
        total_patches = sum(h * w for h, w in grids)
        patches = pixel_values.to(dtype=self.dtype)
        sp_enabled = is_parallel_state_initialized() and get_parallel_state().sp_enabled
        padded_total: int | None = None
        if sp_enabled:
            sp_size = get_parallel_state().sp_size
            if patches_pre_sharded is None:
                patches_pre_sharded = patches.shape[0] != total_patches
            if patches_pre_sharded:
                padded_total = patches.shape[0] * sp_size
                if padded_total < total_patches:
                    raise ValueError(
                        f"Pre-sharded pixel_values has {patches.shape[0]} local patches "
                        f"({padded_total} across sp_size={sp_size}), fewer than grid total {total_patches}."
                    )
            else:
                patches = sp_pad_and_slice(patches, dim=0, pad_value=0)

        vit_metadata = build_deepseek_v41_vit_metadata(
            grids,
            self.config.rope_dim,
            self.config.rope_theta,
            pixel_values.device,
            padded_total=padded_total,
        )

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
        return self.forward(pixel_values, image_grid_hw, patches_pre_sharded=False)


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


class DeepseekV41Model(DeepseekV41PreTrainedModel, DeepseekV41Backbone):
    """DeepSeek-V4.1 backbone with token embeddings and optional vision tower.

    Inheriting from :class:`DeepseekV41PreTrainedModel` and
    :class:`DeepseekV41Backbone` provides the full ``PreTrainedModel`` loader
    interface while keeping decoder layer FQNs at ``layers.{i}.*`` (and
    ``model.layers.{i}.*`` inside :class:`DeepseekV41ForCausalLM`), matching
    :class:`DeepseekV41LlmConverter` with zero key rewriting.
    """

    def __init__(self, config: DeepseekV41Config) -> None:
        DeepseekV41PreTrainedModel.__init__(self, config)
        self.root_config = config
        self._init_backbone_modules(config.text_config)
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
        self.post_init()

    @property
    def _backbone_config(self):
        return self.config.text_config

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embed_tokens = value

    def get_parallel_plan(self) -> ParallelPlan:
        extra_plan: dict[str, dict[str, Shard]] = {
            "ep": {
                "layers.*.mlp.experts.gate_up_proj": Shard(0),
                "layers.*.mlp.experts.down_proj": Shard(0),
            }
        }
        if self.ngram is not None:
            ngram_plan = self.ngram.get_parallel_plan().extra_parallel_plan.get("emb", {})
            if ngram_plan:
                extra_plan["emb"] = {f"ngram.{k}": v for k, v in ngram_plan.items()}
        return ParallelPlan(extra_parallel_plan=extra_plan)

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
    ) -> DeepseekV41ModelOutput:
        ensure_unmasked_packed_attention(
            attention_mask,
            attention_mask_is_all_ones=kwargs.get("attention_mask_is_all_ones"),
        )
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
            position_ids._sequence_slices = ((0, seq_len),)
            position_ids._unit_stride_slices = True
        elif position_ids.ndim == 1:
            position_ids = position_ids.unsqueeze(0)
        elif position_ids.ndim == 3:
            position_ids = position_ids[0]

        ps = get_parallel_state() if is_parallel_state_initialized() else None
        cp_size = ps.cp_size if ps is not None else 1
        cp_rank = ps.cp_rank if ps is not None else 0
        sp_size = ps.sp_size if (ps is not None and ps.sp_enabled) else 1

        packed_slices = kwargs.get("packed_sequence_slices")
        # VeOmni MainCollator / SequenceParallelCollator already slices sequence
        # and vision tensors when sp_enabled, while retaining full-length
        # packed_sequence_slices and attention_mask. verl / direct CP callers pass
        # full un-sliced tensors so we slice once below.
        sp_inputs_pre_sharded = sp_size > 1 and (
            (packed_slices is not None and len(packed_slices) > 0 and packed_slices[-1][1] == seq_len * sp_size)
            or (attention_mask is not None and attention_mask.shape[-1] == seq_len * sp_size)
        )
        inputs_pre_sharded = cp_size > 1 and (
            (packed_slices is not None and len(packed_slices) > 0 and packed_slices[-1][1] == seq_len * cp_size)
            or (attention_mask is not None and attention_mask.shape[-1] == seq_len * cp_size)
        )

        has_images = pixel_values is not None and pixel_values.numel() > 0
        resolved_image_mask: Optional[torch.Tensor] = None

        if self.visual is not None:
            if has_images:
                if image_grid_hw is None:
                    raise ValueError("`image_grid_hw` must be provided alongside `pixel_values`.")
                image_embeds = self.visual(
                    pixel_values,
                    image_grid_hw,
                    patches_pre_sharded=True if sp_inputs_pre_sharded else None,
                ).to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
                if image_mask is None:
                    if input_ids is None:
                        raise ValueError("Either `input_ids` or `image_mask` must be provided when passing images.")
                    resolved_image_mask = input_ids == self.config.image_token_id
                else:
                    resolved_image_mask = image_mask.to(device=inputs_embeds.device, dtype=torch.bool)
                    if resolved_image_mask.ndim == 1:
                        resolved_image_mask = resolved_image_mask.unsqueeze(0)

                if inputs_pre_sharded:
                    if resolved_image_mask.shape[-1] == seq_len * cp_size:
                        full_img_mask = resolved_image_mask
                        resolved_image_mask = full_img_mask[:, cp_rank * seq_len : (cp_rank + 1) * seq_len]
                    elif resolved_image_mask.shape[-1] == seq_len:
                        full_img_mask = gather_outputs(resolved_image_mask, gather_dim=-1, group=ps.cp_group)
                    else:
                        raise ValueError(
                            f"`image_mask` length ({resolved_image_mask.shape[-1]}) must match either "
                            f"local sequence length ({seq_len}) or full CP sequence length ({seq_len * cp_size})."
                        )
                    full_idx = full_img_mask.reshape(-1).to(torch.long).cumsum(0).reshape(full_img_mask.shape) - 1
                    local_img_indices = full_idx[:, cp_rank * seq_len : (cp_rank + 1) * seq_len][resolved_image_mask]
                    local_image_embeds = image_embeds.index_select(0, local_img_indices)
                else:
                    local_image_embeds = image_embeds

                inputs_embeds = inputs_embeds.clone()
                inputs_embeds[resolved_image_mask] = local_image_embeds
            elif self.training and any(p.requires_grad for p in self.visual.parameters()):
                dummy_embeds = self.visual.dummy_forward()
                inputs_embeds = inputs_embeds + dummy_embeds.sum().to(inputs_embeds.dtype) * 0.0

        shard: Optional[SequenceShard] = None
        full_position_ids = position_ids
        if inputs_pre_sharded:
            full_position_ids = gather_outputs(position_ids, gather_dim=-1, group=ps.cp_group)

        if packed_slices is not None:
            slices = tuple((int(s), int(e)) for s, e in packed_slices)
            if slices and slices[-1][1] == full_position_ids.shape[1]:
                full_position_ids._sequence_slices = slices
                full_position_ids._unit_stride_slices = True
        elif not getattr(full_position_ids, "_unit_stride_slices", False) and full_position_ids.shape[1] > 0:
            pos0 = full_position_ids[0]
            same_rows = full_position_ids.shape[0] == 1 or bool((full_position_ids == full_position_ids[:1]).all())
            is_unit_stride = same_rows and bool((pos0[0] == 0) & ((pos0[1:] == 0) | (pos0[1:] == pos0[:-1] + 1)).all())
            if is_unit_stride:
                starts = (pos0 == 0).nonzero(as_tuple=True)[0].tolist()
                full_position_ids._sequence_slices = tuple(zip(starts, starts[1:] + [int(pos0.shape[0])]))
                full_position_ids._unit_stride_slices = True

        if inputs_pre_sharded:
            tail_pad = int(kwargs.get("tail_padding_length_host", 0))
            valid_len = max(full_position_ids.shape[1] - tail_pad, 0)
            shard = SequenceShard(
                group=ps.cp_group,
                rank=cp_rank,
                size=cp_size,
                position_ids=full_position_ids,
                valid_len=valid_len,
            )

        ngram_embeds = None
        if self.ngram is not None:
            if input_ids is None:
                raise ValueError("`input_ids` must be provided when Engram (`enable_engram=True`) is enabled.")
            if resolved_image_mask is not None:
                token_mask = ~resolved_image_mask
            else:
                token_mask = input_ids != self.config.image_token_id
            ngram_input_ids = (
                gather_outputs(input_ids, gather_dim=-1, group=ps.cp_group) if inputs_pre_sharded else input_ids
            )
            ngram_token_mask = (
                gather_outputs(token_mask, gather_dim=-1, group=ps.cp_group) if inputs_pre_sharded else token_mask
            )
            ngram_out = self.ngram(
                input_ids=ngram_input_ids,
                token_mask=ngram_token_mask,
                position_ids=full_position_ids,
                cp_size=cp_size,
                cp_rank=cp_rank,
            )
            ngram_embeds = ngram_out["ngram_embeds"]

        if cp_size > 1 and not inputs_pre_sharded:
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
        backbone_outputs = DeepseekV41Backbone.forward(
            self,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            ngram_embeds=ngram_embeds,
            image_mask=resolved_image_mask,
            return_draft_hiddens=False,
            shard=shard,
        )
        return DeepseekV41ModelOutput(
            last_hidden_state=backbone_outputs["hidden_states"],
            indexer_kl_total=backbone_outputs.get("indexer_kl_total"),
            indexer_query_tokens=backbone_outputs.get("indexer_query_tokens"),
            _cp_shard=shard,
        )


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

    def get_decoder(self) -> DeepseekV41Model:
        return self.model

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
        shard = outputs._cp_shard
        if labels is not None or kwargs.get("return_log_probs", False):
            loss_labels = labels
            if (
                loss_labels is not None
                and kwargs.get("shift_labels") is None
                and shard is not None
                and loss_labels.shape[-1] != hidden_states.shape[1]
            ):
                shifted = F.pad(loss_labels[..., 1:], (0, 1), value=IGNORE_INDEX)
                pad = shard.full_len - shifted.shape[-1]
                if pad > 0:
                    shifted = F.pad(shifted, (0, pad), value=IGNORE_INDEX)
                loss_labels = shifted[..., shard.start : shard.end].contiguous()

                topk_ids = kwargs.get("topk_ids")
                if topk_ids is not None:
                    if topk_ids.ndim != labels.ndim + 1 or topk_ids.shape[:-1] != labels.shape:
                        raise ValueError(
                            f"topk_ids leading shape {tuple(topk_ids.shape[:-1])} must match labels shape "
                            f"{tuple(labels.shape)} before CP sharding."
                        )
                    shifted_topk = F.pad(topk_ids[..., 1:, :], (0, 0, 0, 1), value=0)
                    if pad > 0:
                        shifted_topk = F.pad(shifted_topk, (0, 0, 0, pad), value=0)
                    kwargs = {**kwargs, "topk_ids": shifted_topk[..., shard.start : shard.end, :].contiguous()}

            loss, logits, fused_linear_aux = self.loss_function(
                labels=loss_labels,
                hidden_states=hidden_states,
                weights=self.lm_head.weight,
                vocab_size=self.vocab_size,
                **kwargs,
            )
            if loss is not None and outputs.indexer_kl_total is not None:
                coef = float(getattr(self.config.text_config, "dsa_indexer_loss_coef", 0.0))
                if coef > 0:
                    if shard is not None and dist.is_available() and dist.is_initialized():
                        batch = max((outputs.indexer_query_tokens or 0) // max(shard.valid_len, 1), 1)
                        local_kl = outputs.indexer_kl_total / shard.size
                        local_tokens = batch * max(0, min(shard.end, shard.valid_len) - shard.start)
                        local_tokens_t = torch.tensor(local_tokens, device=local_kl.device, dtype=torch.int64)
                        local_mean = coef * (local_kl / local_tokens_t.clamp_min(1))
                        kl_loss = reduce_sequence_parallel_loss(local_mean, local_tokens_t, group=shard.group)
                    else:
                        kl_loss = fold_indexer_kl_loss(
                            {
                                "indexer_kl_total": outputs.indexer_kl_total,
                                "indexer_query_tokens": outputs.indexer_query_tokens,
                            },
                            coef,
                        )
                    if kl_loss is not None:
                        loss = loss + kl_loss.to(loss.device)
        else:
            logits = self.lm_head(hidden_states)

        return CausalLMOutputWithLogProbs(loss=loss, logits=logits, fused_linear_aux=fused_linear_aux)


__all__ = [
    "DeepseekV41ForCausalLM",
    "DeepseekV41Model",
    "DeepseekV41ModelOutput",
    "DeepseekV41PreTrainedModel",
    "DeepseekV41VisionTower",
]
