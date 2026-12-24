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

"""Qwen4 hybrid GDN + QSA + MoE + mHC backbone as a SeedOmni module."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.distributed._tensor import Shard
from transformers.cache_utils import DynamicCache

from veomni.distributed.parallel_plan import ParallelPlan
from veomni.distributed.parallel_state import get_parallel_state
from veomni.distributed.sequence_parallel import gather_outputs, slice_input_tensor, sp_pad
from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextModel,
    load_balancing_loss_func,
)

from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem
from ...base.llm_packing import item_token_len, item_value_2d
from ...base.sp_shard import (
    gather_sp_sharded_groups,
    modality_groups,
    pad_sp_shard,
    single_modality_shard_batch,
    split_sp_sharded_tensor,
)
from ...module_modeling_base import PretrainedOmniModule
from .configuration import Qwen4LLMConfig


def _vision_position_advance(grid_thw: torch.Tensor, merge: int) -> int:
    t, h, w = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
    return t * (max(h, w) // merge)


def qwen4_vision_position_ids(start: int, grid_thw: torch.Tensor, merge: int) -> torch.Tensor:
    """3-row (t/h/w) M-RoPE positions for one visual item, mirroring ``Qwen4ExpModel.get_rope_index``."""
    t, h, w = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
    gh, gw = h // merge, w // merge
    per_frame = gh * gw
    step = max(h, w) // merge
    frame_starts = [start + frame * step for frame in range(t)]
    temporal = torch.cat([torch.full((per_frame,), s) for s in frame_starts])
    height = torch.cat([torch.arange(gh).repeat_interleave(gw) + s for s in frame_starts])
    width = torch.cat([torch.arange(gw).repeat(gh) + s for s in frame_starts])
    return torch.stack([temporal, height, width], dim=0).long()


def build_qwen4_position_ids(
    conversations: List[List[ConversationItem]],
    spatial_merge_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, List[int], List[int]]:
    """Build 3-row M-RoPE ``position_ids`` ``[3, 1, S]``, per-sample lengths, and end positions."""
    segments: List[torch.Tensor] = []
    sample_seqlens: List[int] = []
    sample_end_pos: List[int] = []
    for sample in conversations:
        current_pos = 0
        sample_len = 0
        for item in sample:
            if item.is_dummy:
                continue
            length = item_token_len(item)
            if item.type in ("image", "video"):
                grid_thw = item.meta["grid_thw"]
                segments.append(qwen4_vision_position_ids(current_pos, grid_thw, spatial_merge_size).to(device))
                current_pos += _vision_position_advance(grid_thw, spatial_merge_size)
            else:
                offsets = torch.arange(length, dtype=torch.long, device=device).view(1, -1).expand(3, -1)
                segments.append(offsets + current_pos)
                current_pos += length
            sample_len += length
        if sample_len > 0:
            sample_seqlens.append(sample_len)
            sample_end_pos.append(current_pos)
    return torch.cat(segments, dim=1).unsqueeze(1), sample_seqlens, sample_end_pos


def _clone_state_container(container: Any) -> Any:
    if isinstance(container, dict):
        return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in container.items()}
    if isinstance(container, list):
        return [v.clone() if isinstance(v, torch.Tensor) else v for v in container]
    if isinstance(container, torch.Tensor):
        return container.clone()
    return container


def _snapshot_cache(cache: DynamicCache) -> Dict[str, Any]:
    """Snapshot all QSA lengths, GDN/PLE states, and accumulated ``position_ids`` before verify."""
    layers_snap: List[Dict[str, Any]] = []
    for layer in cache.layers:
        if hasattr(layer, "recurrent_states"):
            cum_len = getattr(layer, "cumulative_length_linear", None)
            layers_snap.append(
                {
                    "kind": "linear",
                    "conv_states": _clone_state_container(layer.conv_states),
                    "recurrent_states": _clone_state_container(layer.recurrent_states),
                    "cumulative_length_linear": cum_len.clone() if isinstance(cum_len, torch.Tensor) else cum_len,
                }
            )
        else:
            seq_len = int(layer.keys.shape[2]) if getattr(layer, "is_initialized", False) else 0
            layers_snap.append({"kind": "qsa", "seq_len": seq_len})
    pos_ids = getattr(cache, "position_ids", None)
    return {
        "layers": layers_snap,
        "position_ids": pos_ids.clone() if isinstance(pos_ids, torch.Tensor) else None,
    }


def _restore_cache(cache: DynamicCache, snapshot: Dict[str, Any]) -> None:
    """Restore ``cache`` to an earlier ``_snapshot_cache`` point."""
    fallback_indexer = getattr(cache, "_qwen4_indexer_raw_keys", None)
    for layer_idx, (layer, entry) in enumerate(zip(cache.layers, snapshot["layers"], strict=True)):
        if entry["kind"] == "linear":
            layer.conv_states = _clone_state_container(entry["conv_states"])
            layer.recurrent_states = _clone_state_container(entry["recurrent_states"])
            cum_len = entry.get("cumulative_length_linear")
            if isinstance(cum_len, torch.Tensor) and isinstance(
                getattr(layer, "cumulative_length_linear", None), torch.Tensor
            ):
                layer.cumulative_length_linear.copy_(cum_len)
        else:
            seq_len = int(entry["seq_len"])
            if getattr(layer, "is_initialized", False) and layer.keys.shape[2] > seq_len:
                layer.keys = layer.keys[:, :, :seq_len, :].contiguous()
                layer.values = layer.values[:, :, :seq_len, :].contiguous()
            compressed_states = getattr(layer, "compressed_states", None)
            if isinstance(compressed_states, dict) and "indexer_raw_keys" in compressed_states:
                raw_keys = compressed_states["indexer_raw_keys"]
                if raw_keys.shape[1] > seq_len:
                    compressed_states["indexer_raw_keys"] = raw_keys[:, :seq_len, :].contiguous()
            if isinstance(fallback_indexer, dict) and layer_idx in fallback_indexer:
                raw_keys = fallback_indexer[layer_idx]
                if raw_keys.shape[1] > seq_len:
                    fallback_indexer[layer_idx] = raw_keys[:, :seq_len, :].contiguous()
            if getattr(layer, "is_indexer_initialized", False) and layer.indexer_keys.shape[1] > seq_len:
                layer.indexer_keys = layer.indexer_keys[:, :seq_len, :].contiguous()
            if getattr(layer, "indexer_position_ids", None) is not None:
                layer.indexer_position_ids = layer.indexer_position_ids[..., :seq_len].contiguous()
    if snapshot["position_ids"] is not None:
        cache.position_ids = snapshot["position_ids"].clone()


def _attach_dummy_visual_grad_anchor(
    conversations: List[List[ConversationItem]],
    inputs_embeds: torch.Tensor,
) -> torch.Tensor:
    """Keep FSDP2 vision tower parameters in the autograd graph on text-only micro-batches."""
    anchor: Optional[torch.Tensor] = None
    for sample in conversations:
        for item in sample:
            if item.is_dummy and item.type in ("image", "video") and isinstance(item.value, torch.Tensor):
                if item.value.requires_grad:
                    term = item.value.sum() * 0.0
                    anchor = term if anchor is None else anchor + term
    if anchor is not None:
        inputs_embeds = inputs_embeds + anchor.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
    return inputs_embeds


class InferenceMixin:
    """Streaming FSM ``generate`` + ``rollback`` (supports standard AR and 2-token MTP verify)."""

    config: Qwen4LLMConfig

    def reset_local_inference_state(self) -> None:
        self._past_key_values: Optional[DynamicCache] = None
        self._next_position_id: int = 0
        self._pre_verify_snapshot: Optional[List[Dict[str, Any]]] = None
        self._pre_verify_pos_id: int = 0
        self._verify_token0_embed: Optional[torch.Tensor] = None
        self._verify_token0_ple: Optional[Dict[int, torch.Tensor]] = None

    def reset_global_inference_state(self) -> None:
        self.reset_local_inference_state()

    def _run_cached_step(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        ple_by_layer: Optional[Dict[int, torch.Tensor]],
        *,
        return_pre_mixer: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        out = self.forward(
            inputs_embeds=inputs_embeds.to(device=self.device, dtype=self.dtype),
            position_ids=position_ids.to(device=self.device),
            past_key_values=self._past_key_values,
            use_cache=True,
            ple_embeddings_by_layer=ple_by_layer,
            return_pre_mixer_hidden_states=return_pre_mixer,
        )
        return out["hidden_states"], out["pre_mixer_hidden_states"]

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        *,
        phase: str = "prefill",
        ple_embeddings_by_layer: Optional[Dict[int, torch.Tensor]] = None,
        verify_input_embeds: Optional[torch.Tensor] = None,
        ar_input_embeds: Optional[torch.Tensor] = None,
        text_done: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if not conversation_list or text_done:
            return {"conversation_list": conversation_list}

        want_pre_mixer = bool(self.config.return_pre_mixer_hidden_states) or phase == "mtp_verify"

        if self._past_key_values is None:
            # Prefill pass over all non-dummy conversation segments.
            self._past_key_values = DynamicCache(config=self.config.text_config)
            embeds = torch.cat(
                [
                    item_value_2d(it).to(device=self.device, dtype=self.dtype)
                    for it in conversation_list
                    if not it.is_dummy
                ],
                dim=0,
            ).unsqueeze(0)
            position_ids, _, end_positions = build_qwen4_position_ids(
                [conversation_list], self.config.spatial_merge_size, self.device
            )
            self._next_position_id = int(end_positions[0])

            # Always request pre_mixer on prefill when MTP might consume it (zero extra compute).
            hidden_states, pre_mixer = self._run_cached_step(
                embeds, position_ids, ple_embeddings_by_layer, return_pre_mixer=True
            )

            # Append output ConversationItem for standard AR graph (`infer/graph_infer.yaml`).
            conversation_list.append(ConversationItem(type="output", value=hidden_states[:, -1:, :], role="assistant"))
            return {
                "conversation_list": conversation_list,
                "prompt_input_embeds": embeds.detach(),
                "prompt_position_ids": position_ids.detach(),
                "target_hidden": hidden_states,
                "pre_mixer_hidden": pre_mixer,
            }

        # Decode step: either 1-token standard AR or 2-token MTP speculative verify.
        if phase == "mtp_verify":
            embeds = verify_input_embeds  # [1, 2, H]
            seq_len = int(embeds.shape[1])
            pos_range = torch.arange(
                self._next_position_id, self._next_position_id + seq_len, dtype=torch.long, device=self.device
            )
            position_ids = pos_range.view(1, 1, seq_len).expand(3, 1, seq_len)

            # Snapshot cache BEFORE 2-token verify so rejection rollback is 100% bit-exact.
            self._pre_verify_snapshot = _snapshot_cache(self._past_key_values)
            self._pre_verify_pos_id = self._next_position_id
            self._verify_token0_embed = embeds[:, :1, :].detach()
            self._verify_token0_ple = (
                {k: v[:, :1, :].detach() for k, v in ple_embeddings_by_layer.items()}
                if ple_embeddings_by_layer
                else None
            )

            hidden_states, pre_mixer = self._run_cached_step(
                embeds, position_ids, ple_embeddings_by_layer, return_pre_mixer=True
            )
            self._next_position_id += seq_len
            return {
                "conversation_list": conversation_list,
                "verify_position_ids": position_ids,
                "target_hidden": hidden_states,
                "pre_mixer_hidden": pre_mixer,
            }

        # Standard 1-token AR decode.
        embeds = ar_input_embeds
        if embeds is None:
            tail = conversation_list[-1]
            embeds = tail.value[-1:] if tail.value.dim() == 2 else tail.value[:, -1:, :]
        if embeds.dim() == 2:
            embeds = embeds.unsqueeze(0)
        seq_len = int(embeds.shape[1])
        pos_range = torch.arange(
            self._next_position_id, self._next_position_id + seq_len, dtype=torch.long, device=self.device
        )
        position_ids = pos_range.view(1, 1, seq_len).expand(3, 1, seq_len)
        hidden_states, pre_mixer = self._run_cached_step(
            embeds, position_ids, ple_embeddings_by_layer, return_pre_mixer=want_pre_mixer
        )
        self._next_position_id += seq_len
        conversation_list.append(ConversationItem(type="output", value=hidden_states[:, -1:, :], role="assistant"))
        return {
            "conversation_list": conversation_list,
            "target_hidden": hidden_states,
            "pre_mixer_hidden": pre_mixer,
        }

    def rollback(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        *,
        rollback_tokens: int = 0,
        text_done: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Roll back 1 rejected speculative token with exact GDN + PLE + QSA cache state."""
        del kwargs
        if not conversation_list or text_done:
            return {"conversation_list": conversation_list}

        n = int(rollback_tokens)
        if n == 0:
            self._pre_verify_snapshot = None
            return {"conversation_list": conversation_list}
        if n != 1 or self._pre_verify_snapshot is None or self._past_key_values is None:
            raise RuntimeError(f"qwen4_llm.rollback supports 1-token speculative rollback after verify, got n={n}.")

        # Restore pre-verify state (L) and replay only accepted token 0 (t_cur) -> exact state L+1!
        _restore_cache(self._past_key_values, self._pre_verify_snapshot)
        pos0 = torch.full((3, 1, 1), self._pre_verify_pos_id, dtype=torch.long, device=self.device)
        self._run_cached_step(self._verify_token0_embed, pos0, self._verify_token0_ple, return_pre_mixer=False)
        self._next_position_id = self._pre_verify_pos_id + 1
        self._pre_verify_snapshot = None
        return {"conversation_list": conversation_list}


class TrainingMixin(TrainingModuleMixin):
    config: Qwen4LLMConfig
    device: torch.device
    dtype: torch.dtype

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None
        self._part_lengths: List[int] = []
        self._sp_own_len: Optional[int] = None
        self._mtp_ctx_cache: Optional[Dict[str, Any]] = None

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: Optional[List[List[ConversationItem]]] = None,
        ple_embeddings_by_layer: Optional[Dict[int, torch.Tensor]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        self._conversation_carrier = conversation_list
        ps = get_parallel_state()
        sp_enabled = ps.sp_enabled and ps.sp_size > 1
        sp_sharded_handoff = sp_enabled and ps.skip_sp_gather_between_modules

        position_ids, sample_seqlens, _ = build_qwen4_position_ids(
            conversation_list, self.config.spatial_merge_size, self.device
        )
        self.metric_meter_set_seqlens("forward", sample_seqlens)

        non_dummy_items = [item for sample in conversation_list for item in sample if not item.is_dummy]
        self._part_lengths = [item_token_len(item) for item in non_dummy_items]
        total_len = sum(self._part_lengths)

        direct_sharded_input = sp_sharded_handoff and single_modality_shard_batch(conversation_list)
        if sp_sharded_handoff and not direct_sharded_input:
            # Mixed-modality batches have separate per-producer SP windows; gather
            # each producer back onto its items before assembling carrier order.
            gather_sp_sharded_groups(modality_groups(conversation_list), ps.sp_group)

        values = [item_value_2d(item).to(device=self.device, dtype=self.dtype) for item in non_dummy_items]
        if direct_sharded_input:
            embeds = pad_sp_shard(torch.cat(values, dim=0), total_len, ps.sp_size).unsqueeze(0)
        else:
            embeds = torch.cat(values, dim=0).unsqueeze(0)

        embeds = _attach_dummy_visual_grad_anchor(conversation_list, embeds)

        cu_list = [0]
        for sl in sample_seqlens:
            cu_list.append(cu_list[-1] + sl)
        packed_seq_lens = list(sample_seqlens)

        if sp_enabled:
            self._sp_own_len = total_len
            if not direct_sharded_input:
                embeds = sp_pad(embeds, dim=1, pad_value=0.0)
                embeds = slice_input_tensor(embeds, dim=1, padding=False, group=ps.sp_group)
            position_ids = sp_pad(position_ids, dim=2, pad_value=0)
            padded_total = position_ids.shape[2]
            if padded_total > total_len:
                pad_len = padded_total - total_len
                packed_seq_lens.append(pad_len)
                cu_list.append(padded_total)
            position_ids = slice_input_tensor(position_ids, dim=2, padding=False, group=ps.sp_group)
        else:
            self._sp_own_len = None

        cu_seq_lens_q = torch.tensor(cu_list, dtype=torch.int32, device=self.device)
        max_len = max(packed_seq_lens) if packed_seq_lens else 0

        # Stash lightweight context for downstream qwen4_mtp (if enabled).
        self._mtp_ctx_cache = (
            {
                "inputs_embeds": embeds,
                "position_ids": position_ids,
                "cu_seq_lens_q": cu_seq_lens_q,
                "packed_seq_lens": packed_seq_lens,
                "max_length_q": max_len,
                "sample_seqlens": sample_seqlens,
                "total_len": total_len,
            }
            if self.config.return_pre_mixer_hidden_states
            else None
        )

        return {
            "inputs_embeds": embeds,
            "position_ids": position_ids,
            "cu_seq_lens_q": cu_seq_lens_q,
            "cu_seq_lens_k": cu_seq_lens_q,
            "max_length_q": max_len,
            "max_length_k": max_len,
            "packed_seq_lens": packed_seq_lens,
            "ple_embeddings_by_layer": ple_embeddings_by_layer,
        }

    @post_forward("forward")
    def forward_post(
        self,
        hidden_states: torch.Tensor,
        pre_mixer_hidden_states: Optional[torch.Tensor] = None,
        aux_loss: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        conversation = self._conversation_carrier
        part_lengths = self._part_lengths
        sp_own_len = self._sp_own_len
        mtp_ctx = self._mtp_ctx_cache
        self._conversation_carrier = None
        self._part_lengths = []
        self._sp_own_len = None
        self._mtp_ctx_cache = None

        ps = get_parallel_state()
        sp_enabled = ps.sp_enabled and ps.sp_size > 1
        sp_sharded_handoff = sp_enabled and ps.skip_sp_gather_between_modules

        flat_hidden = hidden_states.squeeze(0)  # [S_local or S_total, H]
        if sp_enabled and not sp_sharded_handoff:
            flat_hidden = gather_outputs(flat_hidden, gather_dim=0, group=ps.sp_group)
            flat_hidden = flat_hidden.narrow(0, 0, sp_own_len)

        non_dummy_items = [item for sample in conversation for item in sample if not item.is_dummy]
        if sp_sharded_handoff:
            splits = split_sp_sharded_tensor(flat_hidden, part_lengths, ps.sp_rank, ps.sp_size)
        else:
            splits = torch.split(flat_hidden, part_lengths, dim=0)

        for item, chunk in zip(non_dummy_items, splits, strict=True):
            item.value = chunk

        out: Dict[str, Any] = {
            "conversation_list": conversation,
            "ple_embeddings_by_layer": None,
        }
        if pre_mixer_hidden_states is not None:
            out["pre_mixer_hidden_states"] = pre_mixer_hidden_states
        if mtp_ctx is not None:
            out["mtp_ctx"] = mtp_ctx
        if aux_loss is not None:
            out["_loss"] = {"aux_loss": aux_loss}
        return out


class Qwen4LLM(TrainingMixin, MetricMeterMixin, BaseMixin, InferenceMixin, PretrainedOmniModule):
    """Qwen4 40-layer hybrid GDN + QSA + 256-expert MoE + mHC backbone."""

    config_class = Qwen4LLMConfig
    base_model_prefix = "qwen4_llm"
    main_input_name = "inputs_embeds"
    supports_sp_sharded_handoff = True
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen4ExpTextDecoderLayer"]
    _supports_sdpa = True
    _supports_flash_attn = True

    def __init__(self, config: Qwen4LLMConfig):
        super().__init__(config)
        self.config: Qwen4LLMConfig = config
        self.model = Qwen4ExpTextModel(config.text_config)
        # Word embeddings live in qwen4_text_encoder; PLE lookup tables live in qwen4_ple.
        self.model.embed_tokens = nn.Identity()
        for layer in self.model.layers:
            if getattr(layer, "ple", None) is not None:
                layer.ple.ple_embedding = nn.Identity()

        self._past_key_values: Optional[DynamicCache] = None
        self._next_position_id: int = 0
        self._pre_verify_snapshot: Optional[List[Dict[str, Any]]] = None
        self._pre_verify_pos_id: int = 0
        self._verify_token0_embed: Optional[torch.Tensor] = None
        self._verify_token0_ple: Optional[Dict[int, torch.Tensor]] = None
        self.post_init()

    def get_parallel_plan(self) -> ParallelPlan:
        ep_plan = {
            "model.layers.*.mlp.experts.gate_up_proj": Shard(0),
            "model.layers.*.mlp.experts.down_proj": Shard(0),
        }
        return ParallelPlan(extra_parallel_plan={"ep": ep_plan})

    def freeze_model(self) -> None:
        if self.config.freeze:
            self.requires_grad_(False)

    def estimate_flops(self, seqlens: List[int]) -> float:
        cfg = self.config.text_config
        total_tokens = sum(max(0, int(s)) for s in seqlens)
        h = cfg.hidden_size
        moe_inter = cfg.moe_intermediate_size
        shared_inter = cfg.shared_expert_intermediate_size
        # Active params per token across 40 layers (top-k experts + shared expert + attn/GDN).
        mlp_params_per_layer = (cfg.num_experts_per_tok * moe_inter + shared_inter) * 3 * h
        attn_params_per_layer = 4 * h * h
        active_params = cfg.num_hidden_layers * (mlp_params_per_layer + attn_params_per_layer)
        return (6.0 * active_params * total_tokens) / 1e12

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        cu_seq_lens_q: Optional[torch.Tensor] = None,
        cu_seq_lens_k: Optional[torch.Tensor] = None,
        max_length_q: Optional[int] = None,
        max_length_k: Optional[int] = None,
        packed_seq_lens: Optional[List[int]] = None,
        ple_embeddings_by_layer: Optional[Dict[int, torch.Tensor]] = None,
        past_key_values: Optional[DynamicCache] = None,
        use_cache: bool = False,
        return_pre_mixer_hidden_states: Optional[bool] = None,
    ) -> Dict[str, Any]:
        want_pre_mixer = (
            self.config.return_pre_mixer_hidden_states
            if return_pre_mixer_hidden_states is None
            else bool(return_pre_mixer_hidden_states)
        )
        cfg = self.config.text_config
        output_router_logits = bool(getattr(cfg, "output_router_logits", False)) and not use_cache

        if ple_embeddings_by_layer is not None:
            ple_embeddings_by_layer = {
                k: v.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype, non_blocking=True)
                for k, v in ple_embeddings_by_layer.items()
            }

        out = self.model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            cache=past_key_values,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            cu_seq_lens_q=cu_seq_lens_q,
            cu_seq_lens_k=cu_seq_lens_k,
            max_length_q=max_length_q,
            max_length_k=max_length_k,
            packed_seq_lens=packed_seq_lens,
            ple_embeddings_by_layer=ple_embeddings_by_layer,
            return_pre_mixer_hidden_states=want_pre_mixer,
        )

        aux_loss: Optional[torch.Tensor] = None
        if output_router_logits and out.router_logits:
            aux_loss = (
                load_balancing_loss_func(
                    out.router_logits,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                    attention_mask=None,
                )
                * cfg.router_aux_loss_coef
            )

        return {
            "hidden_states": out.last_hidden_state,
            "pre_mixer_hidden_states": out.pre_mixer_hidden_states,
            "aux_loss": aux_loss,
        }


__all__ = ["Qwen4LLM", "build_qwen4_position_ids", "qwen4_vision_position_ids"]
