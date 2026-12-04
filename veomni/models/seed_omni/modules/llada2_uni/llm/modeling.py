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

"""LLaDA2.0-Uni bidirectional Bailing/DeepSeek-MoE backbone (no wte / lm_head)."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn
from torch.distributed._tensor import Shard
from transformers import initialization as init
from transformers.activations import ACT2FN
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.llama.modeling_llama import rotate_half
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs

from ......distributed.parallel_plan import ParallelPlan
from ......distributed.parallel_state import get_parallel_state
from ......distributed.sequence_parallel import gather_outputs, slice_input_tensor, sp_pad
from ......ops import VeomniOp
from ......utils.device import get_torch_device
from ......utils.seqlen_pos_transform_utils import prepare_fa_kwargs_from_position_ids, valid_seqlens_from_cu_seqlens
from ......utils.tensor_utils import unflatten
from .....modeling_base import VeOmniPreTrainedModel as PreTrainedModel
from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem
from ...base.llm_packing import pack_llm_conversations_for_forward, scatter_llm_hidden_states
from ...base.packing import fold_dummy_anchor
from ...llada.llm.modeling import bidirectional_attention_mask, eager_attention_forward
from ...llada_moe.llm.modeling import LLaDAMoECheckpointTensorConverter, convert_llada_moe_fqn_to_index_mapping
from ...module_modeling_base import PretrainedOmniModule
from .configuration import LLaDA2UniConfig, LladaUniLlmConfig


def apply_partial_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE on the first ``cos.shape[-1]`` channels of each head; the rest pass through."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
    return torch.cat([q_embed, q_pass], dim=-1), torch.cat([k_embed, k_pass], dim=-1)


class LLaDA2UniRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6, config: Any = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        impl = getattr(getattr(config, "ops_config", None), "rms_norm_implementation", None) or "eager"
        self.veomni_rms_norm = VeomniOp("rms_norm", "standard", impl)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.veomni_rms_norm(hidden_states, self.weight, eps=self.variance_epsilon)


class LLaDA2UniRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, config: LLaDA2UniConfig, device: Any = None):
        super().__init__()
        if config.rope_parameters.get("rope_type", "default") != "default":
            raise ValueError("LLaDA2.0-Uni uses the default RoPE; scaled variants are not ported.")
        dim = config.rotary_dim
        base = config.rope_parameters["rope_theta"]
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


class LLaDA2UniAttention(nn.Module):
    def __init__(self, config: LLaDA2UniConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = False
        self.query_key_value = nn.Linear(
            config.hidden_size,
            (self.num_heads + 2 * self.num_key_value_heads) * self.head_dim,
            bias=config.use_qkv_bias,
        )
        if config.use_qk_norm:
            self.query_layernorm = LLaDA2UniRMSNorm(self.head_dim, eps=config.rms_norm_eps, config=config)
            self.key_layernorm = LLaDA2UniRMSNorm(self.head_dim, eps=config.rms_norm_eps, config=config)
        self.dense = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.use_bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]
        qkv = self.query_key_value(hidden_states).view(
            *input_shape, self.num_heads + 2 * self.num_key_value_heads, self.head_dim
        )
        query_states, key_states, value_states = qkv.split(
            [self.num_heads, self.num_key_value_heads, self.num_key_value_heads], dim=-2
        )
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)
        if self.config.use_qk_norm:
            query_states = self.query_layernorm(query_states)
            key_states = self.key_layernorm(key_states)

        cos, sin = position_embeddings
        query_states, key_states = apply_partial_rotary_pos_emb(query_states, key_states, cos, sin)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, _ = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.dense(attn_output)


class LLaDA2UniMLP(nn.Module):
    def __init__(self, config: LLaDA2UniConfig, intermediate_size: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]
        impl = getattr(getattr(config, "ops_config", None), "gated_mlp_implementation", None) or "eager"
        self.veomni_gated_mlp = VeomniOp("gated_mlp", "standard", impl)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.veomni_gated_mlp(self, x, activation=self.config.hidden_act)


class LLaDA2UniExperts(nn.Module):
    """Routed experts, fused as ``gate_up_proj [E, 2I, H]`` (gate rows first) and ``down_proj [E, H, I]``."""

    def __init__(self, config: LLaDA2UniConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]
        self.hidden_act = config.hidden_act
        moe_impl = getattr(getattr(config, "ops_config", None), "moe_implementation", None) or "eager"
        self.veomni_moe = VeomniOp("moe_experts", "standard", moe_impl)

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        if self.veomni_moe.impl != "eager":
            unused = self.gate_up_proj.new_empty(0)
            return self.veomni_moe(
                hidden_states,
                top_k_weights.to(hidden_states.dtype),
                top_k_index,
                unused,
                unused,
                self.down_proj,
                self.gate_up_proj,
                num_experts=self.num_experts,
                activation=self.hidden_act,
            )
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            gate, up = nn.functional.linear(hidden_states[token_idx], self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            current = nn.functional.linear(self.act_fn(gate) * up, self.down_proj[expert_idx])
            current = current * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current.to(final_hidden_states.dtype))
        return final_hidden_states


class LLaDA2UniGate(nn.Module):
    """Sigmoid scores in float32; ``expert_bias`` shifts which experts win, not their weights."""

    def __init__(self, config: LLaDA2UniConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.routed_scaling_factor = config.routed_scaling_factor
        self.weight = nn.Parameter(torch.empty(self.num_experts, config.hidden_size))
        self.register_buffer("expert_bias", torch.zeros(self.num_experts))

    def group_limited_topk(self, scores: torch.Tensor) -> torch.Tensor:
        num_tokens = scores.shape[0]
        group_scores = scores.view(num_tokens, self.n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(num_tokens, self.n_group, self.num_experts // self.n_group)
            .reshape(num_tokens, -1)
        )
        return torch.topk(scores.masked_fill(~score_mask.bool(), float("-inf")), k=self.top_k, dim=-1)[1]

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = nn.functional.linear(hidden_states.float(), self.weight.float())
        scores = torch.sigmoid(logits)
        topk_idx = self.group_limited_topk(scores + self.expert_bias)
        topk_weight = torch.gather(scores, dim=1, index=topk_idx)
        if self.top_k > 1:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        return topk_idx, topk_weight * self.routed_scaling_factor


class LLaDA2UniSparseMoeBlock(nn.Module):
    def __init__(self, config: LLaDA2UniConfig):
        super().__init__()
        self.experts = LLaDA2UniExperts(config)
        self.gate = LLaDA2UniGate(config)
        self.shared_experts = LLaDA2UniMLP(config, config.moe_intermediate_size * config.num_shared_experts)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_flat = hidden_states.view(-1, hidden_states.shape[-1])
        topk_idx, topk_weight = self.gate(hidden_flat)
        routed = self.experts(hidden_flat, topk_idx, topk_weight).view_as(hidden_states)
        return routed + self.shared_experts(hidden_states)


class LLaDA2UniDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: LLaDA2UniConfig, layer_idx: int):
        super().__init__()
        self.attention = LLaDA2UniAttention(config, layer_idx)
        if layer_idx >= config.first_k_dense_replace:
            self.mlp = LLaDA2UniSparseMoeBlock(config)
        else:
            self.mlp = LLaDA2UniMLP(config, config.intermediate_size)
        self.input_layernorm = LLaDA2UniRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.post_attention_layernorm = LLaDA2UniRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.attention(
            self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        return residual + self.mlp(self.post_attention_layernorm(hidden_states))


class LLaDA2UniPreTrainedModel(PreTrainedModel):
    config_class = LLaDA2UniConfig
    config: LLaDA2UniConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["LLaDA2UniDecoderLayer"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_attention_backend = True

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        std = self.config.initializer_range
        if isinstance(module, LLaDA2UniExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=std)
            init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, LLaDA2UniGate):
            init.normal_(module.weight, mean=0.0, std=std)
            init.zeros_(module.expert_bias)


class LladaUniBackbone(LLaDA2UniPreTrainedModel):
    """Bidirectional Bailing/DeepSeek-MoE decoder stack without embeddings or vision tower."""

    _no_split_modules = ["LLaDA2UniDecoderLayer"]

    def __init__(self, config: LLaDA2UniConfig):
        super().__init__(config)
        self.layers = nn.ModuleList(
            [LLaDA2UniDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = LLaDA2UniRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.rotary_emb = LLaDA2UniRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    def forward(
        self,
        inputs_embeds: torch.FloatTensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> MoeModelOutputWithPast:
        if inputs_embeds is None:
            raise ValueError("LladaUniBackbone requires `inputs_embeds`.")
        bsz, seq_len = inputs_embeds.shape[:2]
        device = inputs_embeds.device
        if position_ids is None:
            position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)

        if attention_mask is not None and attention_mask.dim() == 4:
            if attention_mask.dtype == torch.bool:
                min_val = torch.finfo(inputs_embeds.dtype).min
                mask = torch.zeros(attention_mask.shape, dtype=inputs_embeds.dtype, device=device)
                mask = mask.masked_fill(~attention_mask.to(device), min_val)
            else:
                mask = attention_mask.to(dtype=inputs_embeds.dtype, device=device)
        else:
            has_varlen = all(
                kwargs.get(k) is not None for k in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
            )
            mask = bidirectional_attention_mask(
                self.config, inputs_embeds, attention_mask, position_ids, has_varlen=has_varlen
            )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)
        device_mod = get_torch_device()
        for decoder_layer in self.layers:
            layer_device = next(decoder_layer.parameters()).device
            with device_mod.device(layer_device) if layer_device.type != "cpu" else nullcontext():
                hidden_states = decoder_layer(
                    hidden_states,
                    attention_mask=mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    **kwargs,
                )
        norm_device = self.norm.weight.device
        with device_mod.device(norm_device) if norm_device.type != "cpu" else nullcontext():
            hidden_states = self.norm(hidden_states)
        return MoeModelOutputWithPast(last_hidden_state=hidden_states)


class InferenceMixin:
    """FSM ``generate`` — runs one block-diffusion denoising forward with an explicit 4D mask."""

    def generate(
        self,
        llada_inputs_embeds: torch.Tensor | None = None,
        llada_attention_mask: torch.Tensor | None = None,
        llada_position_ids: torch.Tensor | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del generation_kwargs, kwargs
        if llada_inputs_embeds is None:
            raise RuntimeError("llada2_uni_llm.generate expects `llada_inputs_embeds` in the FSM ctx.")

        embeds = llada_inputs_embeds.to(self.device)
        inputs_embeds = embeds.unsqueeze(0) if embeds.dim() == 2 else embeds
        bsz, seq_len = inputs_embeds.shape[:2]
        if llada_position_ids is not None:
            position_ids = llada_position_ids.to(self.device)
            if position_ids.dim() == 1:
                position_ids = position_ids.unsqueeze(0)
        else:
            position_ids = torch.arange(seq_len, dtype=torch.long, device=self.device).unsqueeze(0).expand(bsz, -1)

        attn = llada_attention_mask
        if attn is not None:
            attn = attn.to(self.device)
            if attn.dim() == 2:
                attn = attn.unsqueeze(0).unsqueeze(0)
            elif attn.dim() == 3:
                attn = attn.unsqueeze(1)

        outputs = self.forward(
            inputs_embeds=inputs_embeds,
            attention_mask=attn,
            position_ids=position_ids,
            use_cache=False,
        )
        hidden_states = outputs["hidden_states"]
        if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
            hidden_states = hidden_states.squeeze(0)
        return {"llada_hidden": hidden_states}


def _fold_fsdp_dummy_anchors(
    inputs_embeds: torch.Tensor,
    conversations: list[list[ConversationItem]],
) -> torch.Tensor:
    """Fold dummy items' activations onto ``inputs_embeds`` with ``0.0`` weight so FSDP2 stays connected."""
    for sample in conversations:
        for part in sample:
            if not part.is_dummy or not isinstance(part.value, torch.Tensor):
                continue
            inputs_embeds = fold_dummy_anchor(inputs_embeds, part.value)
    return inputs_embeds


class TrainingMixin(TrainingModuleMixin):
    """Training-graph hooks for :class:`LladaUniLlm` (Ulysses SP + packed segments)."""

    config: LladaUniLlmConfig
    device: torch.device
    training: bool

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: list[list[ConversationItem]] | None = None
        self._pack_inputs_embeds_shape: torch.Tensor | None = None
        self._sp_own_len: int | None = None

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: list[list[ConversationItem]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        inputs_embeds, attention_mask, position_ids, inputs_embeds_shape = pack_llm_conversations_for_forward(
            conversation_list, self.device
        )

        if self.training and get_parallel_state().fsdp_enabled:
            inputs_embeds = _fold_fsdp_dummy_anchors(inputs_embeds, conversation_list)

        self._conversation_carrier = conversation_list
        self._pack_inputs_embeds_shape = inputs_embeds_shape

        (cu_seq_lens_q, cu_seq_lens_k), (max_length_q, max_length_k) = prepare_fa_kwargs_from_position_ids(
            position_ids
        )
        self.metric_meter_set_seqlens(
            "forward", [int(s) for s in valid_seqlens_from_cu_seqlens(cu_seq_lens_q).tolist()]
        )

        if get_parallel_state().sp_size > 1:
            group = get_parallel_state().sp_group
            self._sp_own_len = inputs_embeds.size(1)
            embeds = sp_pad(inputs_embeds, dim=1, pad_value=0)
            mask = sp_pad(attention_mask, dim=1, pad_value=1)
            pids = sp_pad(position_ids, dim=1, pad_value=0)
            (cu_q, cu_k), (max_q, max_k) = prepare_fa_kwargs_from_position_ids(pids)
            embeds = slice_input_tensor(embeds, dim=1, padding=False, group=group)
            pids = slice_input_tensor(pids, dim=1, padding=False, group=group)
            return dict(
                inputs_embeds=embeds,
                attention_mask=mask,
                position_ids=pids,
                cu_seq_lens_q=cu_q,
                cu_seq_lens_k=cu_k,
                max_length_q=max_q,
                max_length_k=max_k,
            )

        return dict(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cu_seq_lens_q=cu_seq_lens_q,
            cu_seq_lens_k=cu_seq_lens_k,
            max_length_q=max_length_q,
            max_length_k=max_length_k,
            **kwargs,
        )

    @post_forward("forward")
    def forward_post(self, **outputs: Any) -> dict[str, Any]:
        hidden_states = outputs.get("hidden_states")

        if get_parallel_state().sp_size > 1:
            hidden_states = gather_outputs(hidden_states, gather_dim=1, group=get_parallel_state().sp_group)
            hidden_states = hidden_states.narrow(1, 0, self._sp_own_len)

        conversation = self._conversation_carrier
        pack_shape = self._pack_inputs_embeds_shape
        self._conversation_carrier = None
        self._pack_inputs_embeds_shape = None

        if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
            hidden_states = hidden_states.squeeze(0)
        scatter_llm_hidden_states(conversation, unflatten(hidden_states, pack_shape))
        return {"conversation_list": conversation}

    def get_parallel_plan(self) -> ParallelPlan:
        ep_plan = {
            "language_model.layers.*.mlp.experts.gate_up_proj": Shard(0),
            "language_model.layers.*.mlp.experts.down_proj": Shard(0),
        }
        return ParallelPlan(extra_parallel_plan={"ep": ep_plan})


class MeterMixin(MetricMeterMixin):
    """Per-module training meter for the LLaDA2.0-Uni backbone (Bailing/DeepSeek-MoE FLOPs)."""

    config: LladaUniLlmConfig

    def estimate_flops(self, seqlens: list[int]) -> float:
        cfg = self.config.text_config
        hidden = cfg.hidden_size
        num_layers = cfg.num_hidden_layers
        num_heads = cfg.num_attention_heads
        num_kv_heads = cfg.num_key_value_heads
        head_dim = getattr(cfg, "head_dim", hidden // num_heads)

        first_k_dense = getattr(cfg, "first_k_dense_replace", 0) or 0
        num_dense_layers = min(first_k_dense, num_layers)
        num_moe_layers = max(num_layers - num_dense_layers, 0)

        dense_mlp_n = hidden * cfg.intermediate_size * 3
        active_experts = cfg.num_experts_per_tok + (getattr(cfg, "num_shared_experts", 0) or 0)
        moe_mlp_n = hidden * cfg.moe_intermediate_size * 3 * active_experts + hidden * cfg.num_experts
        attn_linear_n = hidden * (num_heads * head_dim + 2 * num_kv_heads * head_dim) + (num_heads * head_dim) * hidden

        per_layer_dense = dense_mlp_n + attn_linear_n
        per_layer_moe = moe_mlp_n + attn_linear_n
        dense_n = per_layer_dense * num_dense_layers + per_layer_moe * num_moe_layers

        tokens = sum(seqlens)
        seqlen_sq = sum(s * s for s in seqlens)
        dense_flops = 6 * dense_n * tokens
        attn_flops = 12 * seqlen_sq * head_dim * num_heads * num_layers
        return (dense_flops + attn_flops) / 1e12


class LladaUniLlm(TrainingMixin, BaseMixin, MeterMixin, InferenceMixin, PretrainedOmniModule):
    """LLaDA2.0-Uni bidirectional MoE backbone (no wte, no lm_head)."""

    config_class = LladaUniLlmConfig
    base_model_prefix = "llada2_uni_llm"
    main_input_name = "inputs_embeds"
    _no_split_modules = ["LLaDA2UniDecoderLayer"]
    supports_gradient_checkpointing = True
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_attention_backend = True

    def __init__(self, config: LladaUniLlmConfig):
        super().__init__(config)
        self.config = config
        self.language_model = LladaUniBackbone._from_config(
            self.config.text_config,
            attn_implementation=getattr(config, "_attn_implementation", None),
        )
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        std = self.config.text_config.initializer_range
        if isinstance(module, LLaDA2UniExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=std)
            init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, LLaDA2UniGate):
            init.normal_(module.weight, mean=0.0, std=std)
            init.zeros_(module.expert_bias)

    def freeze_model(self) -> None:
        if getattr(self.config, "freeze", False):
            self.language_model.requires_grad_(False)

    def forward(  # type: ignore[override]
        self,
        inputs_embeds: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del use_cache
        outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            **kwargs,
        )
        return {
            "hidden_states": outputs.last_hidden_state,
            "past_key_values": None,
        }


def _create_llada2_uni_llm_checkpoint_tensor_converter(model: LladaUniLlm) -> LLaDAMoECheckpointTensorConverter:
    return LLaDAMoECheckpointTensorConverter(num_experts=model.config.text_config.num_experts)


for _cls in (LladaUniLlm, LladaUniBackbone):
    _cls._create_checkpoint_tensor_converter = staticmethod(_create_llada2_uni_llm_checkpoint_tensor_converter)
    _cls._convert_fqn_to_index_mapping = staticmethod(convert_llada_moe_fqn_to_index_mapping)


__all__ = [
    "InferenceMixin",
    "LLaDA2UniAttention",
    "LLaDA2UniDecoderLayer",
    "LLaDA2UniExperts",
    "LLaDA2UniGate",
    "LLaDA2UniMLP",
    "LLaDA2UniPreTrainedModel",
    "LLaDA2UniRMSNorm",
    "LLaDA2UniRotaryEmbedding",
    "LLaDA2UniSparseMoeBlock",
    "LladaUniBackbone",
    "LladaUniLlm",
    "apply_partial_rotary_pos_emb",
]
