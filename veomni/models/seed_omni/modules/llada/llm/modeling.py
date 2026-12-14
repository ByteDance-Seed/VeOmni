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

"""LLaDA bidirectional backbone (no wte / lm_head), dense or sparse.

One stack covers both upstream checkpoints. ``GSAI-ML/LLaDA-8B-*`` and
``inclusionAI/LLaDA-MoE-7B-A1B-Instruct`` both declare ``model_type="llada"``
and differ only in ``num_experts``: zero selects the dense SwiGLU MLP, non-zero
the fused-expert router block. :attr:`LLaDAConfig.is_moe` is the one predicate
that branches, so the two families share every other class -- attention, norms,
rotary, the decoder layer and the model itself.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed._tensor import Shard
from transformers import initialization as init
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.integrations import use_kernel_forward_from_hub
from transformers.masking_utils import create_bidirectional_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, MoeModelOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, auto_docstring
from transformers.utils.generic import maybe_autocast, merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from ......distributed.parallel_plan import ParallelPlan
from ......distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from ......distributed.sequence_parallel.loss import reduce_sequence_parallel_loss
from ......ops import VeomniOp
from ......utils.constants import IGNORE_INDEX
from ......utils.moe_router_replay import get_active_replay, maybe_replay_indices
from .....checkpoint.convert import ConvertedCheckpointTensor
from .....checkpoint.moe_map import (
    PER_EXPERT_SPLIT_TO_FUSED_PATTERN,
    convert_per_expert_fqn_mapping_to_fused,
)
from .....modeling_base import VeOmniPreTrainedModel as PreTrainedModel
from ....mixins.base_mixin import BaseMixin
from ....mixins.inference_module_mixin import InferenceModuleMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ...module_modeling_base import PretrainedOmniModule
from ..text_encoder.modeling import TrainingMixin as _LladaTextEncoderTrainingMixin
from ..text_encoder.modeling import add_packed_varlen_kwargs
from ..text_encoder.processing import apply_dllm_masking
from .configuration import LLaDAConfig, LladaLlmConfig


_BACKBONE_KEYS = (
    "inputs_embeds",
    "attention_mask",
    "position_ids",
    "cu_seq_lens_q",
    "cu_seq_lens_k",
    "max_length_q",
    "max_length_k",
)


VARLEN_ATTENTION_TYPES = (
    "flash_attention_2",
    "flash_attention_2_hub",
    "flash_attention_3",
    "flash_attention_3_hub",
    "flash_attention_4",
    "veomni_flash_attention_2",
    "veomni_flash_attention_2_hub",
    "veomni_flash_attention_3",
    "veomni_flash_attention_3_hub",
    "veomni_flash_attention_4",
)

_EXPERT_PATTERN = PER_EXPERT_SPLIT_TO_FUSED_PATTERN


def _cache_is_empty(past_key_values: Any) -> bool:
    if past_key_values is None:
        return True
    get_seq_length = getattr(past_key_values, "get_seq_length", None)
    if callable(get_seq_length):
        return get_seq_length() == 0
    try:
        return len(past_key_values) == 0
    except TypeError:
        return not past_key_values


def bidirectional_attention_mask(
    config: Any,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    past_key_values: Any = None,
    *,
    has_varlen: bool = False,
) -> torch.Tensor | None:
    """Attention mask for a mask predictor, packed or not.

    On varlen flash backends: returns ``None`` when ``cu_seq_lens_*`` are supplied
    (packed training) or when ``position_ids`` encode packed segments; otherwise
    passes a 2D ``attention_mask`` through so ``_flash_attention_forward`` uses
    ``flash_attn_varlen_func`` (which respects 2D padding masks and avoids
    ``flash_attn_func(..., causal=False)`` NaNs on flash-attn 2.8.4 / A100 for
    intermediate sequence lengths).

    Otherwise a packed row (``position_ids`` restarting at 0 mid-row) gets a 4D
    block-diagonal additive mask, and an unpacked batch falls through to
    ``create_bidirectional_mask``.
    """
    if position_ids is not None and position_ids.dim() == 3:
        position_ids = position_ids[:, 0, :]
    is_packed = False
    segment_ids: torch.Tensor | None = None
    if position_ids is not None and position_ids.shape == inputs_embeds.shape[:2] and _cache_is_empty(past_key_values):
        starts = position_ids == 0
        starts[:, 0] = True
        segment_ids = starts.cumsum(dim=-1)
        is_packed = bool((segment_ids[:, -1] > 1).any())

    if config._attn_implementation in VARLEN_ATTENTION_TYPES:
        if has_varlen or is_packed:
            return None
        if attention_mask is not None and attention_mask.dim() == 2:
            return attention_mask
        return None
    if is_packed and segment_ids is not None:
        if config._attn_implementation in ("flex_attention", "veomni_flex_attention"):
            raise ValueError(
                "Packed bidirectional LLaDA sequences are not supported with FlexAttention; "
                "use flash_attention_2, sdpa, or eager."
            )
        allowed = segment_ids[:, :, None] == segment_ids[:, None, :]
        if attention_mask is not None and attention_mask.dim() == 2:
            allowed = allowed & attention_mask[:, None, :].bool()
        mask = torch.zeros(allowed.shape, dtype=inputs_embeds.dtype, device=inputs_embeds.device)
        mask.masked_fill_(~allowed, torch.finfo(inputs_embeds.dtype).min)
        return mask[:, None, :, :]
    return create_bidirectional_mask(
        config=config,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        cache=past_key_values,
    )


@use_kernel_forward_from_hub("RMSNorm")
class LLaDARMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6, config: Any = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        impl = getattr(getattr(config, "ops_config", None), "rms_norm_implementation", None) or "eager"
        self.veomni_rms_norm = VeomniOp("rms_norm", "standard", impl)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.veomni_rms_norm(hidden_states, self.weight, eps=self.variance_epsilon)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class LLaDARotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, config: LLaDAConfig, device: Any = None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn: Callable = self.compute_default_rope_parameters
        if self.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config, device)

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)

    @staticmethod
    def compute_default_rope_parameters(
        config: LLaDAConfig | None = None,
        device: torch.device | None = None,
        seq_len: int | None = None,
    ) -> tuple[torch.Tensor, float]:
        del seq_len
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, 1.0

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class LLaDAMLP(nn.Module):
    """Dense SwiGLU feed-forward, also the sparse block's dense-only layers."""

    def __init__(self, config: LLaDAConfig, intermediate_size: int | None = None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=config.mlp_bias)
        self.act_fn = ACT2FN[config.hidden_act]
        impl = getattr(getattr(config, "ops_config", None), "gated_mlp_implementation", None) or "eager"
        self.veomni_gated_mlp = VeomniOp("gated_mlp", "standard", impl)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.veomni_gated_mlp(self, x, activation=self.config.hidden_act)


class LLaDAExperts(nn.Module):
    """Fused per-expert SwiGLU weights, routed by :class:`LLaDATopKRouter`."""

    def __init__(self, config: LLaDAConfig):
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
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        unused = self.gate_up_proj.new_empty(0)
        routing_weights = top_k_weights if self.veomni_moe.impl == "eager" else top_k_weights.to(hidden_states.dtype)
        return self.veomni_moe(
            hidden_states,
            routing_weights,
            top_k_index,
            unused,
            unused,
            self.down_proj,
            self.gate_up_proj,
            num_experts=self.num_experts,
            activation=self.hidden_act,
        )


class LLaDATopKRouter(nn.Module):
    def __init__(self, config: LLaDAConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.norm_topk_prob = config.norm_topk_prob
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = torch.nn.functional.linear(hidden_states, self.weight)
        routing_weights = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        router_top_value = router_top_value.to(router_logits.dtype)
        return router_logits, router_top_value, router_indices


class LLaDASparseMoeBlock(nn.Module):
    def __init__(self, config: LLaDAConfig):
        super().__init__()
        self.experts = LLaDAExperts(config)
        self.gate = LLaDATopKRouter(config)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_reshaped = hidden_states.view(-1, hidden_dim)
        router_logits, routing_weights, selected_experts = self.gate(hidden_states_reshaped)
        if get_active_replay() is not None:
            target_dtype = routing_weights.dtype
            routing_scores = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
            selected_experts = maybe_replay_indices(self.gate, routing_scores, selected_experts)
            routing_weights = routing_scores.gather(1, selected_experts)
            if self.gate.norm_topk_prob:
                routing_weights = routing_weights / routing_weights.sum(-1, keepdim=True)
            routing_weights = routing_weights.to(target_dtype)
        final_hidden_states = self.experts(hidden_states_reshaped, selected_experts, routing_weights)
        return final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    **kwargs: Unpack[TransformersKwargs],
) -> tuple[torch.Tensor, torch.Tensor]:
    del kwargs
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    if sliding_window is not None:
        q_len, k_len = query.shape[-2], key_states.shape[-2]
        offset = k_len - q_len
        q_pos = torch.arange(q_len, device=query.device)[:, None] + offset
        k_pos = torch.arange(k_len, device=query.device)[None, :]
        window_mask = (q_pos - k_pos).abs() > sliding_window
        attn_weights = attn_weights.masked_fill(window_mask, torch.finfo(attn_weights.dtype).min)

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


class LLaDAAttention(nn.Module):
    """Bidirectional attention; adds qk-norm and sliding window on the sparse block."""

    def __init__(self, config: LLaDAConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = False

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        if config.is_moe:
            # Upstream LLaDA-MoE sets ``qk_layernorm``; the dense 8B does not have it.
            self.q_norm = LLaDARMSNorm(self.head_dim, eps=config.rms_norm_eps, config=config)
            self.k_norm = LLaDARMSNorm(self.head_dim, eps=config.rms_norm_eps, config=config)
        self.sliding_window = getattr(config, "sliding_window", None)
        impl = getattr(getattr(config, "ops_config", None), "rotary_pos_emb_implementation", None) or "eager"
        self.veomni_rope = VeomniOp("rope", "full", impl)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        if self.config.is_moe:
            query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm(key_states.view(hidden_shape)).transpose(1, 2)
        else:
            query_states = query_states.view(hidden_shape).transpose(1, 2)
            key_states = key_states.view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = self.veomni_rope(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class LLaDADecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: LLaDAConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = LLaDAAttention(config=config, layer_idx=layer_idx)
        if (
            config.is_moe
            and (layer_idx not in config.mlp_only_layers)
            and (layer_idx + 1) % config.decoder_sparse_step == 0
        ):
            self.mlp = LLaDASparseMoeBlock(config)
        else:
            self.mlp = LLaDAMLP(config, intermediate_size=config.intermediate_size if config.is_moe else None)
        self.input_layernorm = LLaDARMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.post_attention_layernorm = LLaDARMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


@auto_docstring
class LLaDAPreTrainedModel(PreTrainedModel):
    config_class = LLaDAConfig
    config: LLaDAConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = True
    _supports_attention_backend = True

    _no_split_modules = ["LLaDADecoderLayer"]

    @property
    def _can_record_outputs(self) -> dict[str, Any]:
        """Read once during ``__init__``, after ``self.config`` is set, so the
        sparse stack can record router logits and the dense one cannot."""
        recorded: dict[str, Any] = {
            "hidden_states": LLaDADecoderLayer,
            "attentions": LLaDAAttention,
        }
        if self.config.is_moe:
            recorded["router_logits"] = OutputRecorder(LLaDATopKRouter, index=0)
        return recorded

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        std = self.config.initializer_range
        if isinstance(module, LLaDAExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=std)
            init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, LLaDATopKRouter):
            init.normal_(module.weight, mean=0.0, std=std)


@auto_docstring
class LLaDAModel(LLaDAPreTrainedModel):
    def __init__(self, config: LLaDAConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [LLaDADecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = LLaDARMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.rotary_emb = LLaDARotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast | MoeModelOutputWithPast:
        r"""
        past_key_values (`Cache`, *optional*):
            Pre-computed hidden-states (key and values in the self-attention blocks) that can be used to speed up
            sequential decoding.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        has_varlen = all(
            kwargs.get(k) is not None for k in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
        )
        bidirectional_mask = bidirectional_attention_mask(
            self.config, inputs_embeds, attention_mask, position_ids, past_key_values, has_varlen=has_varlen
        )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=bidirectional_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        # The sparse stack reports router logits; the dense one has nothing to report
        # and keeps the plain output type its loader and tests expect.
        if self.config.is_moe:
            return MoeModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values)


class LladaMaskingMixin:
    """Own the per-rank dLLM corruption RNG and sample masking on the trainable LLM module.

    Keeping corruption on the LLM (rather than ``llada_text_encoder``) ensures
    that ``rng_state_dict`` / ``load_rng_state_dict`` stay checkpointed across
    DCP resume even when the text encoder is frozen (e.g. LoRA targeting
    attention/MLP projections).
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._generator: torch.Generator | None = None

    def _sampling_generator(self) -> torch.Generator:
        if self._generator is None:
            self._generator = torch.Generator(device="cpu")
            dp_rank = get_parallel_state().dp_rank if is_parallel_state_initialized() else 0
            mask_seed = getattr(self.config, "mask_seed", None)
            if mask_seed is None:
                mask_seed = getattr(getattr(self.config, "text_config", None), "mask_seed", 0)
            self._generator.manual_seed(int(mask_seed) + dp_rank)
        return self._generator

    def rng_state_dict(self) -> dict[str, torch.Tensor]:
        """Sampling RNG state to checkpoint per rank; see :meth:`OmniModuleRuntime.extra_state`."""
        return {"generator": self._sampling_generator().get_state()}

    def load_rng_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self._sampling_generator().set_state(state["generator"])

    def _mask_sample_text_items(
        self,
        sample_text_items: list[Any],
        mask_embed: torch.Tensor | None = None,
    ) -> None:
        """Apply one per-sample dLLM mask draw across all unmasked text items in ``sample_text_items``."""
        if not sample_text_items or all("loss_weight" in item.value for item in sample_text_items):
            return
        ids_list = [
            item.value["input_ids"].to(device="cpu", dtype=torch.long).reshape(-1) for item in sample_text_items
        ]
        labels_list = [
            item.value["labels"].to(device="cpu", dtype=torch.long).reshape(-1) for item in sample_text_items
        ]
        lengths = [int(t.numel()) for t in ids_list]
        all_ids = torch.cat(ids_list, dim=0)
        all_labels = torch.cat(labels_list, dim=0)
        answer_mask = (all_labels != IGNORE_INDEX).long()
        text_cfg = getattr(self.config, "text_config", None)
        mask_token_id = int(getattr(self.config, "mask_token_id", getattr(text_cfg, "mask_token_id", 126336)))
        mask_eps = float(getattr(self.config, "mask_eps", getattr(text_cfg, "mask_eps", 1e-3)))
        masked_ids, masked_labels, loss_weight = apply_dllm_masking(
            all_ids,
            all_labels,
            mask_token_id=mask_token_id,
            mask_eps=mask_eps,
            generator=self._sampling_generator(),
        )
        offset = 0
        for item, n in zip(sample_text_items, lengths, strict=True):
            end = offset + n
            new_value = {
                **item.value,
                "input_ids": masked_ids[offset:end].clone(),
                "labels": masked_labels[offset:end].clone(),
                "loss_weight": loss_weight[offset:end].clone(),
                "answer_mask": answer_mask[offset:end].clone(),
            }
            emb = item.value.get("inputs_embeds")
            if isinstance(emb, torch.Tensor):
                if emb.dim() == 3:
                    emb = emb.squeeze(0)
                if mask_embed is None:
                    raise ValueError(
                        "LladaMaskingMixin requires `mask_embed` from `llada_text_encoder.encode` to mask embeddings."
                    )
                is_masked = (masked_labels[offset:end] != IGNORE_INDEX).to(device=emb.device)
                new_value["inputs_embeds"] = torch.where(
                    is_masked.unsqueeze(-1),
                    mask_embed.to(device=emb.device, dtype=emb.dtype),
                    emb,
                )
            item.value = new_value
            offset = end


class TrainingMixin(LladaMaskingMixin, TrainingModuleMixin):
    """Apply dLLM masking on the LLM, forward packed inputs, and publish targets for ``decode``."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._masked_targets: dict[str, Any] = {}

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: list[Any] | None = None,
        mask_embed: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if conversation_list is None:
            self._masked_targets = {}
            return {k: kwargs[k] for k in _BACKBONE_KEYS if k in kwargs}

        device: torch.device | None = None
        embed_dtype: torch.dtype | None = None
        for sample in conversation_list:
            for item in sample:
                if getattr(item, "type", None) == "text" and isinstance(getattr(item, "value", None), dict):
                    emb = item.value.get("inputs_embeds")
                    if isinstance(emb, torch.Tensor):
                        device = emb.device
                        embed_dtype = emb.dtype
                        break
            if device is not None:
                break

        if device is None:
            for sample in conversation_list:
                sample_text_items = [
                    item
                    for item in sample
                    if getattr(item, "type", None) == "text"
                    and isinstance(getattr(item, "value", None), dict)
                    and "input_ids" in item.value
                ]
                self._mask_sample_text_items(sample_text_items, mask_embed)
            self._masked_targets = {}
            return {k: kwargs[k] for k in _BACKBONE_KEYS if k in kwargs}

        embed_parts: list[torch.Tensor] = []
        attn_parts: list[torch.Tensor] = []
        label_parts: list[torch.Tensor] = []
        weight_parts: list[torch.Tensor] = []
        pos_parts: list[torch.Tensor] = []
        sample_lengths: list[int] = []

        for sample in conversation_list:
            sample_text_items = [
                item
                for item in sample
                if getattr(item, "type", None) == "text"
                and isinstance(getattr(item, "value", None), dict)
                and "inputs_embeds" in item.value
            ]
            self._mask_sample_text_items(sample_text_items, mask_embed)
            sample_len = 0
            for item in sample_text_items:
                value = item.value
                emb = value["inputs_embeds"].to(device=device, dtype=embed_dtype)
                if emb.dim() == 3:
                    emb = emb.squeeze(0)
                n = int(emb.shape[0])
                embed_parts.append(emb)
                attn_parts.append(value["attention_mask"].to(device=device, dtype=torch.long).reshape(-1))
                label_parts.append(value["labels"].to(device=device, dtype=torch.long).reshape(-1))
                weight_parts.append(value["loss_weight"].to(device=device, dtype=torch.float32).reshape(-1))
                sample_len += n
            if sample_len > 0:
                pos_parts.append(torch.arange(sample_len, device=device, dtype=torch.long))
                sample_lengths.append(sample_len)

        batch: dict[str, Any] = {
            "inputs_embeds": torch.cat(embed_parts, dim=0).unsqueeze(0),
            "attention_mask": torch.cat(attn_parts, dim=0).unsqueeze(0),
            "position_ids": torch.cat(pos_parts, dim=0).unsqueeze(0),
        }
        varlen_keys = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
        if all(k in kwargs for k in varlen_keys):
            for k in varlen_keys:
                batch[k] = kwargs[k]
        else:
            add_packed_varlen_kwargs(batch, sample_lengths, device)
        self._masked_targets = {
            "labels": torch.cat(label_parts, dim=0).unsqueeze(0),
            "loss_weight": torch.cat(weight_parts, dim=0).unsqueeze(0),
            "num_samples": _LladaTextEncoderTrainingMixin._count_conversation_samples(conversation_list),
        }
        return batch

    @post_forward("forward")
    def forward_post(self, hidden_states: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        """Publish masked ``labels``, ``loss_weight``, and ``num_samples`` alongside ``hidden_states``."""
        targets = self._masked_targets
        self._masked_targets = {}
        out: dict[str, Any] = {"hidden_states": hidden_states, **targets}
        for key in ("aux_loss", "router_aux_loss_coef"):
            if key in kwargs:
                out[key] = kwargs[key]
        return out

    def get_parallel_plan(self) -> ParallelPlan:
        """Shard fused expert weights over the ``ep`` group; empty for the dense stack."""
        if not self.config.text_config.is_moe:
            return ParallelPlan(extra_parallel_plan={})
        ep_plan = {
            "language_model.layers.*.mlp.experts.gate_up_proj": Shard(0),
            "language_model.layers.*.mlp.experts.down_proj": Shard(0),
        }
        return ParallelPlan(extra_parallel_plan={"ep": ep_plan})


class LladaLlm(TrainingMixin, BaseMixin, InferenceModuleMixin, PretrainedOmniModule):
    """LLaDA transformer stack without ``embed_tokens`` or ``lm_head``.

    The sibling ``llada_text_encoder`` embeds packed token ids before this node
    and scores ``hidden_states`` against the masked-diffusion objective after it.
    A sparse config additionally emits ``aux_loss`` (unweighted, unfolded) so
    ``llada_text_encoder.decode`` can add ``router_aux_loss_coef * aux_loss``
    *after* the global sample-count division.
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
        if self.config.text_config.is_moe:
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
        is_moe = self.config.text_config.is_moe
        if output_router_logits is None and is_moe:
            output_router_logits = bool(getattr(self.config.text_config, "output_router_logits", False))
        varlen_kwargs = {
            k: kwargs[k] for k in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k") if k in kwargs
        }
        forward_kwargs: dict[str, Any] = {}
        if is_moe:
            forward_kwargs["output_router_logits"] = output_router_logits
        outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            **forward_kwargs,
            **varlen_kwargs,
        )
        result: dict[str, Any] = {"hidden_states": outputs.last_hidden_state}
        router_logits = getattr(outputs, "router_logits", None)
        if is_moe and output_router_logits and router_logits:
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
        outputs = self.forward(
            inputs_embeds=embeds,
            attention_mask=attention_mask,
            output_router_logits=False,
        )
        return {"llada_hidden_states": outputs["hidden_states"]}


class LLaDACheckpointTensorConverter:
    """Converts per-expert split checkpoint keys to stacked & merged v5 format."""

    def __init__(self, num_experts: int):
        self.num_experts = num_experts
        self._expert_buffer: dict[tuple[str, str], dict[int, torch.Tensor]] = {}
        self._stacked_buffer: dict[str, dict[str, torch.Tensor]] = {}

    def can_handle(self, name: str) -> bool:
        return bool(_EXPERT_PATTERN.match(name))

    def convert(self, name: str, tensor: torch.Tensor) -> ConvertedCheckpointTensor | None:
        match = _EXPERT_PATTERN.match(name)
        if not match:
            return None

        prefix, expert_id_str, proj_name = match.groups()
        expert_id = int(expert_id_str)
        buf_key = (prefix, proj_name)

        if buf_key not in self._expert_buffer:
            self._expert_buffer[buf_key] = {}
        self._expert_buffer[buf_key][expert_id] = tensor

        if len(self._expert_buffer[buf_key]) < self.num_experts:
            return None

        stacked = torch.stack([self._expert_buffer[buf_key][i] for i in range(self.num_experts)])
        del self._expert_buffer[buf_key]

        if proj_name == "down_proj":
            return ConvertedCheckpointTensor(f"{prefix}.experts.down_proj", stacked)

        if prefix not in self._stacked_buffer:
            self._stacked_buffer[prefix] = {}
        self._stacked_buffer[prefix][proj_name] = stacked

        if "gate_proj" in self._stacked_buffer[prefix] and "up_proj" in self._stacked_buffer[prefix]:
            gate = self._stacked_buffer[prefix].pop("gate_proj")
            up = self._stacked_buffer[prefix].pop("up_proj")
            if not self._stacked_buffer[prefix]:
                del self._stacked_buffer[prefix]
            merged = torch.cat([gate, up], dim=1)
            return ConvertedCheckpointTensor(f"{prefix}.experts.gate_up_proj", merged)

        return None

    def finalize(self) -> list[ConvertedCheckpointTensor]:
        errors: list[str] = []
        if self._expert_buffer:
            unflushed = {k: len(v) for k, v in self._expert_buffer.items()}
            errors.append(
                f"unflushed per-expert buffer (incomplete experts, expected {self.num_experts}): {unflushed}"
            )
        if self._stacked_buffer:
            unflushed = {k: list(v.keys()) for k, v in self._stacked_buffer.items()}
            errors.append(f"unflushed stacked buffer (missing gate/up pair): {unflushed}")
        if errors:
            raise RuntimeError("LLaDA-MoE checkpoint converter: incomplete checkpoint detected. " + "; ".join(errors))
        return []


def convert_llada_moe_fqn_to_index_mapping(fqn_to_index_mapping: dict[str, int]) -> dict[str, int]:
    """Align HF safetensors index keys with fused expert parameter names."""
    return convert_per_expert_fqn_mapping_to_fused(fqn_to_index_mapping, _EXPERT_PATTERN)


def ulysses_load_balancing_loss(
    gate_logits: tuple[torch.Tensor, ...],
    num_experts: int,
    top_k: int,
) -> torch.Tensor:
    """Switch load-balancing loss ``E * sum_e f_e * P_e`` over the whole Ulysses group's tokens."""
    state = get_parallel_state()
    device = gate_logits[0].device
    counts = torch.zeros(num_experts + 1, device=device, dtype=torch.float32)
    router_prob_sum = torch.zeros(num_experts, device=device, dtype=torch.float32)
    for layer_logits in gate_logits:
        probs = torch.softmax(layer_logits.to(device).float(), dim=-1)
        selected = torch.topk(probs, top_k, dim=-1).indices.reshape(-1)
        counts.scatter_add_(0, selected, torch.ones_like(selected, dtype=torch.float32))
        counts[num_experts] += layer_logits.shape[0]
        router_prob_sum = router_prob_sum + probs.sum(dim=0)
    dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=state.ulysses_group)
    expert_count, num_tokens = counts[:num_experts], counts[num_experts]
    local_aux = torch.dot(expert_count, router_prob_sum) * (num_experts / (num_tokens * num_tokens))
    ones = torch.ones((), dtype=local_aux.dtype, device=local_aux.device)
    return reduce_sequence_parallel_loss(local_aux, ones, group=state.ulysses_group) * state.ulysses_size


def load_balancing_loss_func(
    gate_logits: torch.Tensor | tuple[torch.Tensor, ...] | None,
    num_experts: int | None = None,
    top_k: int = 2,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | int:
    """Computes Switch Transformer auxiliary load balancing loss."""
    if gate_logits is None or not isinstance(gate_logits, tuple):
        return 0

    compute_device = gate_logits[0].device
    concatenated_gate_logits = torch.cat([layer_gate.to(compute_device) for layer_gate in gate_logits], dim=0)
    routing_weights = torch.nn.functional.softmax(concatenated_gate_logits, dim=-1)
    _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
    expert_mask = torch.nn.functional.one_hot(selected_experts, num_experts)

    if attention_mask is None:
        tokens_per_expert = torch.mean(expert_mask.float(), dim=0)
        router_prob_per_expert = torch.mean(routing_weights, dim=0)
    else:
        batch_size, sequence_length = attention_mask.shape
        num_hidden_layers = concatenated_gate_logits.shape[0] // (batch_size * sequence_length)
        expert_attention_mask = (
            attention_mask[None, :, :, None, None]
            .expand((num_hidden_layers, batch_size, sequence_length, top_k, num_experts))
            .reshape(-1, top_k, num_experts)
            .to(compute_device)
        )
        tokens_per_expert = torch.sum(expert_mask.float() * expert_attention_mask, dim=0) / torch.sum(
            expert_attention_mask, dim=0
        )
        router_per_expert_attention_mask = (
            attention_mask[None, :, :, None]
            .expand((num_hidden_layers, batch_size, sequence_length, num_experts))
            .reshape(-1, num_experts)
            .to(compute_device)
        )
        router_prob_per_expert = torch.sum(routing_weights * router_per_expert_attention_mask, dim=0) / torch.sum(
            router_per_expert_attention_mask, dim=0
        )

    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))
    return overall_loss * num_experts


__all__ = [
    "LLaDAAttention",
    "LLaDACheckpointTensorConverter",
    "LLaDADecoderLayer",
    "LLaDAExperts",
    "LLaDAMLP",
    "LLaDAModel",
    "LLaDAPreTrainedModel",
    "LLaDARMSNorm",
    "LLaDARotaryEmbedding",
    "LLaDASparseMoeBlock",
    "LLaDATopKRouter",
    "LladaLlm",
    "VARLEN_ATTENTION_TYPES",
    "bidirectional_attention_mask",
    "convert_llada_moe_fqn_to_index_mapping",
    "load_balancing_loss_func",
    "ulysses_load_balancing_loss",
]
