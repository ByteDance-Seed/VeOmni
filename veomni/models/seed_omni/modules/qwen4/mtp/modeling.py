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

"""Qwen4 standalone 1-layer QSA + MoE + mHC Multi-Token Prediction module."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.distributed.nn.functional as dist_nn
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed._tensor import Shard
from transformers.cache_utils import DynamicCache

from veomni.distributed.parallel_plan import ParallelPlan
from veomni.distributed.parallel_state import get_parallel_state
from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextExperts,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextRMSNorm,
    Qwen4ExpTextRotaryEmbedding,
    Qwen4ExpTextSparseMoeBlock,
    _qwen4_exp_sequence_parallel_state,
)
from veomni.models.transformers.qwen4_exp.qsa_metadata import prepare_qsa_metadata

from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem
from ...base.sp_shard import sp_valid_in_window
from ...module_modeling_base import PretrainedOmniModule
from ..carrier import (
    QWEN4_MTP_CTX,
    QWEN4_MTP_DETACH_LM_HEAD,
    QWEN4_MTP_HIDDEN,
    QWEN4_PRE_MIXER_HIDDEN,
    get_infer_state,
    get_training_meta_anchor,
)
from .configuration import Qwen4MTPConfig


def _shift_embeds_left_one(
    inputs_embeds: torch.Tensor,
    cu_seq_lens_q: Optional[torch.Tensor],
    *,
    sp_enabled: bool = False,
    sp_group: Any = None,
    sp_rank: int = 0,
    sp_size: int = 1,
) -> torch.Tensor:
    """Shift ``inputs_embeds`` left by 1 so position ``t`` receives ``embed(token[t + 1])``.

    Sample boundary tail positions (``end - 1``) are zeroed so embeddings never
    cross packed sample boundaries. Under Ulysses/CP sequence parallelism, the
    first token of ``sp_rank + 1`` is exchanged via all-gather so the boundary
    position at the end of ``sp_rank`` sees its exact next token.
    """
    bsz, seq_len, hidden = inputs_embeds.shape
    if seq_len == 0:
        return inputs_embeds

    if sp_enabled and sp_size > 1:
        first_tok = inputs_embeds[:, :1, :].contiguous()
        gathered = dist_nn.all_gather(first_tok, group=sp_group)
        if sp_rank + 1 < sp_size:
            next_boundary = gathered[sp_rank + 1]
        else:
            # Keep every rank's autograd graph anchored to the collective so
            # backward all-gather never deadlocks when the last rank uses zeros.
            zero_anchor = sum(t.sum() for t in gathered) * 0.0
            next_boundary = torch.zeros_like(first_tok) + zero_anchor
        shifted = torch.cat([inputs_embeds[:, 1:, :], next_boundary], dim=1)
    else:
        shifted = F.pad(inputs_embeds[:, 1:, :], (0, 0, 0, 1))

    if cu_seq_lens_q is not None and cu_seq_lens_q.numel() >= 2:
        # Zero out global indices `end - 1` (last token of each packed sample).
        local_start = sp_rank * seq_len if sp_enabled else 0
        local_end = local_start + seq_len
        ends = cu_seq_lens_q[1:].tolist()
        for end in ends:
            tail_idx = int(end) - 1
            if local_start <= tail_idx < local_end:
                shifted[:, tail_idx - local_start, :] = 0
    return shifted


class InferenceMixin:
    """Streaming FSM ``generate`` for Qwen4 MTP speculative drafting."""

    config: Qwen4MTPConfig

    def reset_local_inference_state(self) -> None:
        self._past_key_values: Optional[DynamicCache] = None

    def reset_global_inference_state(self) -> None:
        self.reset_local_inference_state()

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if not conversation_list:
            return {"conversation_list": conversation_list}
        state = get_infer_state(conversation_list)
        if state.get("text_done"):
            return {"conversation_list": conversation_list}

        if self._past_key_values is None:
            self._past_key_values = DynamicCache(config=self.config.text_config)

        pre_mixer = state["mtp_pre_mixer_hidden"]
        mtp_embeds = state["mtp_input_embeds"]
        pos_ids = state["mtp_position_ids"]

        out = self.forward(
            pre_mixer_hidden_states=pre_mixer,
            next_token_embeds=mtp_embeds,
            position_ids=pos_ids,
            past_key_values=self._past_key_values,
            use_cache=True,
        )
        state["mtp_draft_hidden"] = out["mtp_hidden_states"][:, -1:, :]
        return {"conversation_list": conversation_list}


class TrainingMixin(TrainingModuleMixin):
    config: Qwen4MTPConfig
    device: torch.device

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None
        self._total_len: int = 0

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: Optional[List[List[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        self._conversation_carrier = conversation_list
        anchor = get_training_meta_anchor(conversation_list)
        pre_mixer = anchor.pop(QWEN4_PRE_MIXER_HIDDEN, None)
        mtp_ctx = anchor.pop(QWEN4_MTP_CTX, None)
        if pre_mixer is None or mtp_ctx is None:
            raise RuntimeError(
                "qwen4_mtp.forward_pre requires QWEN4_PRE_MIXER_HIDDEN and QWEN4_MTP_CTX from qwen4_llm. "
                "Ensure qwen4_llm has return_pre_mixer_hidden_states=True in the training graph."
            )

        self._total_len = int(mtp_ctx["total_len"])
        self.metric_meter_set_seqlens("forward", mtp_ctx["sample_seqlens"])

        ps = get_parallel_state()
        sp_enabled, sp_group, sp_rank, sp_size = _qwen4_exp_sequence_parallel_state(ps)
        next_embeds = _shift_embeds_left_one(
            mtp_ctx["inputs_embeds"],
            mtp_ctx["cu_seq_lens_q"],
            sp_enabled=sp_enabled,
            sp_group=sp_group,
            sp_rank=sp_rank,
            sp_size=sp_size,
        )

        return {
            "pre_mixer_hidden_states": pre_mixer,
            "next_token_embeds": next_embeds,
            "position_ids": mtp_ctx["position_ids"],
            "cu_seq_lens_q": mtp_ctx["cu_seq_lens_q"],
            "max_length_q": mtp_ctx["max_length_q"],
            "packed_seq_lens": mtp_ctx["packed_seq_lens"],
        }

    @post_forward("forward")
    def forward_post(
        self,
        mtp_hidden_states: torch.Tensor,
    ) -> Dict[str, Any]:
        conversation = self._conversation_carrier
        total_len = self._total_len
        self._conversation_carrier = None
        self._total_len = 0

        ps = get_parallel_state()
        sp_enabled = ps.sp_enabled and ps.sp_size > 1
        sp_sharded_handoff = sp_enabled and ps.skip_sp_gather_between_modules

        flat_mtp = mtp_hidden_states.squeeze(0)  # [S_local or S_total, H]
        if sp_enabled and not sp_sharded_handoff:
            from veomni.distributed.sequence_parallel import gather_outputs

            flat_mtp = gather_outputs(flat_mtp, gather_dim=0, group=ps.sp_group)
            flat_mtp = flat_mtp.narrow(0, 0, total_len)
        elif sp_sharded_handoff:
            valid_rows = sp_valid_in_window(total_len, ps.sp_rank, ps.sp_size)
            flat_mtp = flat_mtp[:valid_rows]

        anchor = get_training_meta_anchor(conversation)
        anchor[QWEN4_MTP_HIDDEN] = flat_mtp
        anchor[QWEN4_MTP_DETACH_LM_HEAD] = bool(self.config.detach_backbone)
        return {"conversation_list": conversation}


class Qwen4MTP(TrainingMixin, MetricMeterMixin, BaseMixin, InferenceMixin, PretrainedOmniModule):
    """Qwen4 standalone 1-layer QSA + 256-expert MoE + mHC Multi-Token Prediction module."""

    config_class = Qwen4MTPConfig
    base_model_prefix = "qwen4_mtp"
    main_input_name = "pre_mixer_hidden_states"
    supports_sp_sharded_handoff = True
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen4ExpTextDecoderLayer"]
    _supports_sdpa = True
    _supports_flash_attn = True

    def __init__(self, config: Qwen4MTPConfig):
        super().__init__(config)
        self.config: Qwen4MTPConfig = config
        tc = config.text_config
        self.hidden_size = tc.hidden_size
        self.hc_count = tc.hc_count
        hc_hidden_size = self.hc_count * self.hidden_size

        self.pre_fc_norm_embedding = Qwen4ExpTextRMSNorm(self.hidden_size, eps=tc.rms_norm_eps, config=tc)
        self.pre_fc_norm_hidden = Qwen4ExpTextRMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=tc.rms_norm_eps, config=tc
        )
        self.fc_embedding = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.fc_hidden = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        self.layers = nn.ModuleList(
            [Qwen4ExpTextDecoderLayer(tc, layer_idx=layer_idx) for layer_idx in range(tc.num_hidden_layers)]
        )
        self.hyper_connection_mixer = Qwen4ExpTextGatedResidual(tc, use_combine=False)
        self.rotary_emb = Qwen4ExpTextRotaryEmbedding(config=tc)

        self._past_key_values: Optional[DynamicCache] = None
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        std = getattr(self.config.text_config, "initializer_range", 0.02)
        if isinstance(module, Qwen4ExpTextRMSNorm):
            nn.init.zeros_(module.weight)
        elif isinstance(module, Qwen4ExpTextExperts):
            nn.init.normal_(module.gate_up_proj, mean=0.0, std=std)
            nn.init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, Qwen4ExpTextSparseMoeBlock):
            nn.init.normal_(module.gate.weight, mean=0.0, std=std)

    def get_parallel_plan(self) -> ParallelPlan:
        ep_plan = {
            "layers.*.mlp.experts.gate_up_proj": Shard(0),
            "layers.*.mlp.experts.down_proj": Shard(0),
        }
        return ParallelPlan(extra_parallel_plan={"ep": ep_plan})

    def freeze_model(self) -> None:
        if self.config.freeze:
            self.requires_grad_(False)

    def estimate_flops(self, seqlens: List[int]) -> float:
        cfg = self.config.text_config
        total_tokens = sum(max(0, int(s)) for s in seqlens)
        h = cfg.hidden_size
        mlp_params = (
            (cfg.num_experts_per_tok * cfg.moe_intermediate_size + cfg.shared_expert_intermediate_size) * 3 * h
        )
        attn_params = 4 * h * h
        fusion_params = 2 * h * h
        active_params = cfg.num_hidden_layers * (mlp_params + attn_params) + fusion_params
        return (6.0 * active_params * total_tokens) / 1e12

    def forward(
        self,
        pre_mixer_hidden_states: torch.Tensor,
        next_token_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seq_lens_q: Optional[torch.Tensor] = None,
        max_length_q: Optional[int] = None,
        packed_seq_lens: Optional[List[int]] = None,
        past_key_values: Optional[DynamicCache] = None,
        use_cache: bool = False,
    ) -> Dict[str, Any]:
        if self.config.detach_backbone:
            pre_mixer_hidden_states = pre_mixer_hidden_states.detach()
            next_token_embeds = next_token_embeds.detach()

        device = self.fc_hidden.weight.device
        dtype = self.fc_hidden.weight.dtype
        pre_mixer = pre_mixer_hidden_states.to(device=device, dtype=dtype)
        next_embeds = next_token_embeds.to(device=device, dtype=dtype)
        position_ids = position_ids.to(device=device)

        # Normalize embedding (H) and 4-stream pre-mixer hidden state (hc_count * H).
        norm_emb = self.pre_fc_norm_embedding(next_embeds)
        norm_h = self.pre_fc_norm_hidden(pre_mixer)

        # Per-stream hidden projection + broadcast embedding projection -> 4-stream fused hidden.
        h_streams = norm_h.unflatten(-1, (self.hc_count, self.hidden_size))
        fused_streams = self.fc_hidden(h_streams) + self.fc_embedding(norm_emb).unsqueeze(-2)
        hidden_states = fused_streams.flatten(-2)

        if past_key_values is not None:
            if hasattr(past_key_values, "position_ids"):
                position_ids = torch.cat([past_key_values.position_ids, position_ids], dim=-1)
            past_key_values.position_ids = position_ids

        position_embeddings = self.rotary_emb(norm_emb, position_ids)

        qsa_metadata = None
        if not use_cache and past_key_values is None:
            ps = get_parallel_state()
            sp_enabled, _, sp_rank, sp_size = _qwen4_exp_sequence_parallel_state(ps)
            qsa_metadata = prepare_qsa_metadata(
                next_embeds.shape[0],
                next_embeds.shape[1],
                self.config.text_config.indexer_compress_ratio,
                sp_rank if sp_enabled else 0,
                sp_size if sp_enabled else 1,
                device,
                cu_seq_lens_q,
                packed_seq_lens,
            )

        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=None,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cu_seq_lens_q=cu_seq_lens_q,
                cu_seq_lens_k=cu_seq_lens_q,
                max_length_q=max_length_q,
                max_length_k=max_length_q,
                packed_seq_lens=packed_seq_lens,
                qsa_metadata=qsa_metadata,
            )

        mtp_hidden_states = self.hyper_connection_mixer(hidden_states)
        return {"mtp_hidden_states": mtp_hidden_states}


__all__ = ["Qwen4MTP", "_shift_embeds_left_one"]
