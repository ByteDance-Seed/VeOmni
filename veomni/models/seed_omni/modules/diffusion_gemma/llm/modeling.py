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

"""DiffusionGemma single-stack shared encoder/decoder transformer backbone.

DiffusionGemma's encoder and decoder share 100% of their transformer parameters
(attention projections/norms, dense MLP, MoE router + experts, layernorms, and
final norm). Rather than instantiating two duplicate layer stacks and retieing
them post-hoc across meta init, FSDP2, and EP sharding, this module owns ONE
physical stack (:class:`DiffusionGemmaSharedBackbone`) whose layers execute in
either ``mode="encoder"`` (causal/varlen attention that writes the encoder KV
cache) or ``mode="decoder"`` (bidirectional attention that reads the encoder KV
cache read-only).

Exposes two training endpoints in the multi-endpoint DAG:

* ``self_cond`` — Pass 1 (``torch.no_grad``) over detached embeddings with zero
  self-conditioning signal; returns ``self_cond_hidden_states`` for
  ``diffusion_gemma_text_encoder.soft_embed``.
* ``forward`` — Pass 2 (with grad) using the soft embeddings produced by
  ``diffusion_gemma_text_encoder.soft_embed``; returns ``hidden_states`` and
  ``encoder_hidden_states`` for ``diffusion_gemma_text_encoder.decode``.

Also owns merging ``image_embeds`` (from ``diffusion_gemma_vision``) into
``encoder_inputs_embeds`` at ``image_mask`` positions.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
from transformers.cache_utils import Cache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_outputs import BaseModelOutput, BaseModelOutputWithPast

from ......distributed.parallel_state import get_parallel_state
from .....transformers.diffusion_gemma.configuration_diffusion_gemma import (
    DiffusionGemmaConfig,
    DiffusionGemmaTextConfig,
)
from .....transformers.diffusion_gemma.dg_hole import (
    canvas_visible_intervals,
    hole_decoder_attention,
    packed_canvas_positions,
    should_use_hole_kernel,
    sliding_visible_intervals,
)
from .....transformers.diffusion_gemma.dg_prefix import (
    dg_prefix_decoder_attention,
    encoder_visible_from_decoder_mask,
    should_use_dg_prefix_decoder,
)
from .....transformers.diffusion_gemma.dg_sequence_parallel import (
    full_cache_length,
    gather_attention_heads,
    refuse_decoder_path_under_sequence_parallelism,
    shard_packed_row,
    ulysses_decoder_split,
)
from .....transformers.diffusion_gemma.dg_varlen import (
    block_diagonal_causal_mask,
    encoder_segments,
    should_use_varlen_encoder,
    varlen_encoder_attention,
)
from .....transformers.diffusion_gemma.ffpa_attention import resolve_attention_interface
from .....transformers.diffusion_gemma.modeling_diffusion_gemma import (
    _FLEX_ATTENTION_IMPLS,
    DiffusionGemmaCacheAwareCheckpointLayer,
    DiffusionGemmaClippableLinear,
    DiffusionGemmaDecoderModel,
    DiffusionGemmaEncoderModel,
    DiffusionGemmaRMSNorm,
    DiffusionGemmaSelfConditioning,
    DiffusionGemmaText4MLP,
    DiffusionGemmaTextExperts,
    DiffusionGemmaTextRotaryEmbedding,
    DiffusionGemmaTextRouter,
    SealableCache,
    _cache_truncates_sliding,
    _canvas_mode,
    _decoder_cache_span,
    _decoder_positions_from_context_mask,
    _flat_seq_encoder_visibility,
    _flat_seq_sdpa_mask,
    _fold_canvas_axis,
    _fold_self_conditioning_flags,
    _packs_samples,
    _repeat_cache_onto_canvas_rows,
    apply_rotary_pos_emb,
    eager_attention_forward,
    expand_self_conditioning_mask,
    flex_kernel_options_for,
    one_layout_for_flex,
    set_batch_invariant_mode,
    uncompiled_block_masks,
)
from ...module_modeling_base import PretrainedOmniModule
from .configuration import DiffusionGemmaLlmConfig


class _EncoderLayerScalar(nn.Module):
    """Per-layer 1-float encoder residual scalar buffer (no learnable parameters)."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("layer_scalar", torch.ones(1))


class DiffusionGemmaSharedTextAttention(nn.Module):
    """Single attention weight set shared by DiffusionGemma's encoder and decoder passes.

    * ``mode="encoder"`` writes ``(K, V)`` into ``past_key_values`` and runs
      varlen/causal/vision-bidirectional attention.
    * ``mode="decoder"`` reads ``(K, V)`` from ``past_key_values`` (read-only)
      and runs bidirectional attention over ``[encoder cache | canvas]``.
    """

    def __init__(self, config: DiffusionGemmaTextConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx] if hasattr(config, "layer_types") else None
        self.is_sliding = self.layer_type == "sliding_attention"
        self.sliding_window = config.sliding_window if self.is_sliding else None
        self.encoder_is_causal = config.use_bidirectional_attention != "all"
        # Dynamic `is_causal` read by some attention backends when passed `self`.
        self.is_causal = self.encoder_is_causal

        self.head_dim = config.global_head_dim if not self.is_sliding and config.global_head_dim else config.head_dim
        num_key_value_heads = config.num_global_key_value_heads if not self.is_sliding else config.num_key_value_heads
        self.num_key_value_groups = config.num_attention_heads // num_key_value_heads
        self.scaling = 1.0
        self.attention_dropout = self.config.attention_dropout

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(config.hidden_size, num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = (
            nn.Linear(config.hidden_size, num_key_value_heads * self.head_dim, bias=config.attention_bias)
            if self.is_sliding
            else None
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )

        self.q_norm = DiffusionGemmaRMSNorm(dim=self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = DiffusionGemmaRMSNorm(dim=self.head_dim, eps=config.rms_norm_eps)
        self.v_norm = DiffusionGemmaRMSNorm(dim=self.head_dim, eps=config.rms_norm_eps, with_scale=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        *,
        mode: str = "decoder",
        packed_segments: tuple[torch.Tensor, int] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings

        query_states = self.q_proj(hidden_states).view(hidden_shape)
        query_states = self.q_norm(query_states)
        query_states = apply_rotary_pos_emb(query_states, cos, sin, unsqueeze_dim=2)
        query_states = query_states.transpose(1, 2)

        key_states = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else key_states

        key_states = self.k_norm(key_states)
        key_states = apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim=2)
        key_states = key_states.transpose(1, 2)

        value_states = self.v_norm(value_states)
        value_states = value_states.transpose(1, 2)

        if mode == "encoder":
            return self._forward_encoder(
                query_states,
                key_states,
                value_states,
                input_shape=input_shape,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                packed_segments=packed_segments,
                **kwargs,
            )
        return self._forward_decoder(
            query_states,
            key_states,
            value_states,
            input_shape=input_shape,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            **kwargs,
        )

    def _forward_encoder(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *,
        input_shape: tuple[int, ...],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None,
        packed_segments: tuple[torch.Tensor, int] | None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        if packed_segments is not None:
            cu_seqlens, max_seqlen = packed_segments
            attn_output = varlen_encoder_attention(
                query_states,
                key_states,
                value_states,
                cu_seqlens,
                max_seqlen,
                head_dim=self.head_dim,
                sliding_window=self.sliding_window,
                sm_scale=self.scaling,
            )
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            return self.o_proj(attn_output), None

        attention_interface: Callable = resolve_attention_interface(
            self.config, self.head_dim, eager_attention_forward
        )
        if self.config._attn_implementation in _FLEX_ATTENTION_IMPLS:
            kwargs.setdefault("kernel_options", flex_kernel_options_for(self.head_dim, query_states.device))
            query_states, key_states, value_states = one_layout_for_flex(query_states, key_states, value_states)

        self.is_causal = self.encoder_is_causal
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            is_causal=self.encoder_is_causal,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), attn_weights

    def _forward_decoder(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *,
        input_shape: tuple[int, ...],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        canvas_groups = kwargs.pop("canvas_groups", 1)
        canvas_interval = kwargs.pop("canvas_interval", None)
        if past_key_values is not None:
            encoder_key_states = past_key_values.layers[self.layer_idx].keys
            encoder_value_states = past_key_values.layers[self.layer_idx].values
            dropout = self.attention_dropout if self.training else 0.0
            if canvas_interval is not None:
                clean_lo, clean_hi = canvas_interval
                sharded_heads = get_parallel_state().sp_enabled
                if sharded_heads:
                    (
                        query_states,
                        key_states,
                        value_states,
                        encoder_key_states,
                        encoder_value_states,
                    ) = ulysses_decoder_split(
                        query_states, key_states, value_states, encoder_key_states, encoder_value_states
                    )
                attn_output = hole_decoder_attention(
                    query_states,
                    encoder_key_states,
                    encoder_value_states,
                    key_states,
                    value_states,
                    clean_lo,
                    clean_hi,
                    sm_scale=self.scaling,
                )
                if sharded_heads:
                    attn_output = gather_attention_heads(attn_output)
                attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                return self.o_proj(attn_output), None

            if should_use_dg_prefix_decoder(self.config, query_states, dropout):
                refuse_decoder_path_under_sequence_parallelism(
                    "`attn_dg_prefix` on the decoder",
                    "it gathers each canvas's visible prefix out of the cache in one piece.",
                )
                encoder_visible = encoder_visible_from_decoder_mask(
                    attention_mask,
                    encoder_key_states.shape[2],
                    query_states.shape[0],
                    query_states.device,
                    sliding_window=self.sliding_window if attention_mask is None else None,
                )
                attn_output = dg_prefix_decoder_attention(
                    query_states,
                    key_states,
                    value_states,
                    encoder_key_states,
                    encoder_value_states,
                    encoder_visible,
                    sm_scale=self.scaling,
                    canvas_groups=canvas_groups,
                )
                attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                return self.o_proj(attn_output), None

            refuse_decoder_path_under_sequence_parallelism(
                "the decoder's concatenated cache path",
                "it appends the cache to the canvas keys and lets the attention backend mask the pair.",
            )
            encoder_key_states, encoder_value_states = _repeat_cache_onto_canvas_rows(
                encoder_key_states, encoder_value_states, query_states.shape[0], canvas_groups
            )
            key_states = torch.cat([encoder_key_states, key_states], dim=2)
            value_states = torch.cat([encoder_value_states, value_states], dim=2)

        attention_interface: Callable = resolve_attention_interface(
            self.config, self.head_dim, eager_attention_forward
        )
        if self.config._attn_implementation in _FLEX_ATTENTION_IMPLS:
            kwargs.setdefault("kernel_options", flex_kernel_options_for(self.head_dim, query_states.device))
            query_states, key_states, value_states = one_layout_for_flex(query_states, key_states, value_states)

        self.is_causal = False
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            is_causal=False,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


class DiffusionGemmaSharedTextLayer(DiffusionGemmaCacheAwareCheckpointLayer):
    """Single DiffusionGemma transformer block reused by both encoder and decoder passes."""

    def __init__(self, config: DiffusionGemmaTextConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.self_attn = DiffusionGemmaSharedTextAttention(config=config, layer_idx=layer_idx)
        self.mlp = DiffusionGemmaText4MLP(config, layer_idx)
        self.input_layernorm = DiffusionGemmaRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DiffusionGemmaRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = DiffusionGemmaRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = DiffusionGemmaRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.register_buffer("layer_scalar", torch.ones(1))

        self.router = DiffusionGemmaTextRouter(config)
        self.experts = DiffusionGemmaTextExperts(config)
        self.post_feedforward_layernorm_1 = DiffusionGemmaRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm_2 = DiffusionGemmaRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm_2 = DiffusionGemmaRMSNorm(self.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        *,
        mode: str = "decoder",
        **kwargs: Any,
    ) -> torch.Tensor:
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            mode=mode,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states_1 = self.post_feedforward_layernorm_1(hidden_states)

        hidden_states_flat = residual.reshape(-1, residual.shape[-1])
        hidden_states_2_for_routing = hidden_states_flat
        hidden_states_2_for_experts = self.pre_feedforward_layernorm_2(hidden_states_flat)
        _, top_k_weights, top_k_index = self.router(hidden_states_2_for_routing)
        hidden_states_2 = self.experts(hidden_states_2_for_experts, top_k_index, top_k_weights)
        hidden_states_2 = hidden_states_2.reshape(residual.shape)
        hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2)

        hidden_states = hidden_states_1 + hidden_states_2
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        if mode == "decoder":
            hidden_states *= self.layer_scalar
        return hidden_states


class DiffusionGemmaSharedBackbone(nn.Module):
    """Single set of transformer layers, norm, RoPE, and self-conditioning MLP."""

    def __init__(self, config: DiffusionGemmaConfig) -> None:
        super().__init__()
        self.config = config
        self.text_config = config.text_config
        self.layers = nn.ModuleList(
            [
                DiffusionGemmaSharedTextLayer(self.text_config, layer_idx)
                for layer_idx in range(self.text_config.num_hidden_layers)
            ]
        )
        self.norm = DiffusionGemmaRMSNorm(self.text_config.hidden_size, eps=self.text_config.rms_norm_eps)
        self.rotary_emb = DiffusionGemmaTextRotaryEmbedding(self.text_config)
        self.self_conditioning = DiffusionGemmaSelfConditioning(self.text_config)
        self.unique_layer_types = set(self.text_config.layer_types)


def _merge_image_embeds(
    encoder_inputs_embeds: torch.FloatTensor | None,
    image_embeds: torch.FloatTensor | None,
    image_mask: torch.BoolTensor | None,
) -> torch.FloatTensor | None:
    """Scatter projected ``image_embeds`` into ``encoder_inputs_embeds`` at ``image_mask``."""
    if encoder_inputs_embeds is None or image_embeds is None:
        return encoder_inputs_embeds
    if image_mask is None:
        raise ValueError("DiffusionGemmaLlm requires `image_mask` when merging `image_embeds`.")
    feats = image_embeds.to(device=encoder_inputs_embeds.device, dtype=encoder_inputs_embeds.dtype)
    expanded_mask = image_mask.to(encoder_inputs_embeds.device).unsqueeze(-1).expand_as(encoder_inputs_embeds)
    if encoder_inputs_embeds[expanded_mask].numel() != feats.numel():
        raise ValueError(
            f"Image features and image tokens do not match: tokens={int(image_mask.sum())}, features={feats.shape}."
        )
    return encoder_inputs_embeds.masked_scatter(expanded_mask, feats)


class DiffusionGemmaLlm(PretrainedOmniModule):
    """Single-stack shared encoder/decoder transformer backbone for DiffusionGemma.

    Holds ONE physical copy of the transformer layers under ``self.decoder``
    (matching ``model.decoder.*`` in upstream HF checkpoints) plus lightweight
    1-float ``encoder_layers.{i}.layer_scalar`` buffers (matching
    ``model.encoder.language_model.layers.{i}.layer_scalar``). Both the encoder
    pass and the decoder pass reuse ``self.decoder.layers`` and ``self.decoder.norm``
    directly — no duplicate parameters and no post-hoc weight retieing.
    """

    config_class = DiffusionGemmaLlmConfig
    base_model_prefix = "diffusion_gemma_llm"
    main_input_name = "encoder_inputs_embeds"
    _no_split_modules = ["DiffusionGemmaSharedTextLayer"]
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
        self._inner_config: DiffusionGemmaConfig = inner_cfg
        self.decoder = DiffusionGemmaSharedBackbone(inner_cfg)
        self.encoder_layers = nn.ModuleList(
            [_EncoderLayerScalar() for _ in range(inner_cfg.text_config.num_hidden_layers)]
        )
        self._infer_kv_cache: Any = None
        self._infer_context_mask: torch.Tensor | None = None
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        std = float(getattr(self._inner_config.text_config, "initializer_range", 0.02))
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, DiffusionGemmaRMSNorm):
            if getattr(module, "weight", None) is not None:
                nn.init.ones_(module.weight)
        elif isinstance(module, DiffusionGemmaTextRotaryEmbedding):
            for layer_type, rope_init_fn in module.rope_init_fns.items():
                rope_init_fn_kwargs = {"layer_type": layer_type}
                if layer_type == "full_attention" and module.rope_type[layer_type] == "proportional":
                    rope_init_fn_kwargs["head_dim_key"] = "global_head_dim"
                curr_inv_freq, _ = rope_init_fn(module.config, **rope_init_fn_kwargs)
                getattr(module, f"{layer_type}_inv_freq").copy_(curr_inv_freq)
                getattr(module, f"{layer_type}_original_inv_freq").copy_(curr_inv_freq)
        elif isinstance(module, DiffusionGemmaTextRouter):
            nn.init.ones_(module.scale)
            nn.init.ones_(module.per_expert_scale)
        elif isinstance(module, DiffusionGemmaTextExperts):
            nn.init.normal_(module.gate_up_proj, mean=0.0, std=std)
            nn.init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, (DiffusionGemmaSharedTextLayer, _EncoderLayerScalar)):
            nn.init.ones_(module.layer_scalar)
        elif isinstance(module, DiffusionGemmaClippableLinear) and module.use_clipped_linears:
            nn.init.constant_(module.input_min, -float("inf"))
            nn.init.constant_(module.input_max, float("inf"))
            nn.init.constant_(module.output_min, -float("inf"))
            nn.init.constant_(module.output_max, float("inf"))

    def reset_local_inference_state(self) -> None:
        super().reset_local_inference_state()
        self._infer_kv_cache = None
        self._infer_context_mask = None

    def freeze_model(self) -> None:
        if getattr(self.config, "freeze", False):
            self.decoder.requires_grad_(False)

    # ── Shared encoder / decoder passes ──────────────────────────────────────

    def _run_encoder(
        self,
        inputs_embeds: torch.FloatTensor,
        *,
        attention_mask: torch.Tensor | dict | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        pack_samples: bool = False,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        text_cfg = self._inner_config.text_config
        if pack_samples:
            if isinstance(attention_mask, torch.Tensor):
                if (attention_mask == 0).any():
                    raise ValueError(
                        "a packed encoder row cannot carry padding, but its `attention_mask` has "
                        f"{int((attention_mask == 0).sum())} zeros."
                    )
                attention_mask = None
            if mm_token_type_ids is not None:
                raise ValueError("a packed encoder row cannot carry images (`mm_token_type_ids`).")

        if past_key_values is None:
            past_key_values = SealableCache(config=text_cfg, truncate_sliding=not self.training)

        if self.training and any(layer.gradient_checkpointing for layer in self.decoder.layers):
            if not isinstance(past_key_values, SealableCache):
                raise ValueError(
                    f"Gradient checkpointing needs a `SealableCache`, got {type(past_key_values).__name__}."
                )
            if past_key_values.get_seq_length() != 0:
                raise ValueError(
                    "Gradient checkpointing needs the encoder to prefill into an empty cache, but it "
                    f"already holds {past_key_values.get_seq_length()} tokens."
                )
        if isinstance(past_key_values, SealableCache):
            past_key_values.sealed = False

        positions_were_supplied = position_ids is not None
        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        packed_segments = None
        if pack_samples:
            if not positions_were_supplied:
                raise ValueError("packing samples needs `position_ids` that restart at 0 for each sample.")
            if attention_mask is not None:
                raise ValueError("a packed encoder row builds its own visibility and cannot honour `attention_mask`.")
            if past_key_values is not None and past_key_values.get_seq_length() != 0:
                raise ValueError("a packed encoder row must prefill into an empty cache.")
            packed_segments = encoder_segments(position_ids)
            cu_seqlens, _ = packed_segments
            total_tokens = inputs_embeds.shape[1]
            dropout = text_cfg.attention_dropout if self.training else 0.0
            if should_use_varlen_encoder(text_cfg, inputs_embeds.device, dropout):
                causal_mask_mapping = dict.fromkeys(self.decoder.unique_layer_types)
            else:
                packed_segments = None
                causal_mask_mapping = {
                    "full_attention": block_diagonal_causal_mask(cu_seqlens, total_tokens),
                    "sliding_attention": block_diagonal_causal_mask(cu_seqlens, total_tokens, text_cfg.sliding_window),
                }
        elif not isinstance(causal_mask_mapping := attention_mask, dict):
            if mm_token_type_ids is not None or getattr(text_cfg, "use_bidirectional_attention", None) == "vision":
                causal_mask_mapping = DiffusionGemmaEncoderModel.create_masks_for_generate(
                    config=self._inner_config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    position_ids=position_ids,
                    mm_token_type_ids=mm_token_type_ids,
                )
            else:
                mask_kwargs = {
                    "config": text_cfg,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "past_key_values": past_key_values,
                    "position_ids": position_ids,
                }
                with uncompiled_block_masks(text_cfg._attn_implementation in _FLEX_ATTENTION_IMPLS):
                    causal_mask_mapping = {
                        "full_attention": create_causal_mask(**mask_kwargs),
                        "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
                    }

        if pack_samples and get_parallel_state().sp_enabled:
            if packed_segments is None:
                raise ValueError("sequence parallelism on a packed encoder row needs varlen segment boundaries.")
            covered = int(packed_segments[0][-1])
            if covered != inputs_embeds.shape[1]:
                raise ValueError(f"`cu_seqlens` covers {covered} tokens but the row holds {inputs_embeds.shape[1]}.")
            inputs_embeds, position_ids = shard_packed_row(inputs_embeds, position_ids)

        hidden_states = inputs_embeds
        position_embeddings = {
            layer_type: self.decoder.rotary_emb(hidden_states, position_ids, layer_type)
            for layer_type in self.decoder.unique_layer_types
        }

        for i, layer in enumerate(self.decoder.layers[: text_cfg.num_hidden_layers]):
            layer_type = text_cfg.layer_types[i]
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings[layer_type],
                attention_mask=causal_mask_mapping[layer_type],
                position_ids=position_ids,
                past_key_values=past_key_values,
                mode="encoder",
                packed_segments=packed_segments,
                **kwargs,
            )
            hidden_states = (hidden_states * self.encoder_layers[i].layer_scalar).to(hidden_states.dtype)

        if isinstance(past_key_values, SealableCache):
            past_key_values.sealed = True

        hidden_states = self.decoder.norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values)

    def _run_decoder(
        self,
        decoder_inputs_embeds: torch.FloatTensor,
        *,
        past_key_values: Cache | None = None,
        self_conditioning_embeddings: torch.FloatTensor | None = None,
        self_conditioning_mask: torch.BoolTensor | None = None,
        decoder_attention_mask: torch.Tensor | dict | None = None,
        decoder_position_ids: torch.LongTensor | None = None,
        canvas_intervals: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        **kwargs: Any,
    ) -> BaseModelOutput:
        text_cfg = self._inner_config.text_config
        inputs_embeds = decoder_inputs_embeds

        if self_conditioning_embeddings is not None:
            if self_conditioning_embeddings.shape != inputs_embeds.shape:
                raise ValueError(
                    "`self_conditioning_embeddings` must match the decoder embeddings, got "
                    f"{tuple(self_conditioning_embeddings.shape)} and {tuple(inputs_embeds.shape)}."
                )
            soft_embeddings = self_conditioning_embeddings.to(inputs_embeds.dtype)
        else:
            soft_embeddings = torch.zeros_like(inputs_embeds)

        if self_conditioning_mask is not None and self_conditioning_embeddings is not None:
            mask = expand_self_conditioning_mask(
                self_conditioning_mask.to(soft_embeddings.dtype),
                soft_embeddings.shape[0],
                soft_embeddings.shape[1],
            )
            soft_embeddings = soft_embeddings * mask

        inputs_embeds = self.decoder.self_conditioning(inputs_embeds, soft_embeddings)

        if decoder_position_ids is None:
            canvas_length = inputs_embeds.shape[1]
            cache_seq_length = past_key_values.get_seq_length(layer_idx=0) if past_key_values is not None else 0
            decoder_position_ids = torch.arange(
                cache_seq_length,
                cache_seq_length + canvas_length,
                device=inputs_embeds.device,
                dtype=torch.long,
            ).unsqueeze(0)

        if not isinstance(mask_mapping := decoder_attention_mask, dict):
            mask_mapping = DiffusionGemmaDecoderModel.create_diffusion_decoder_attention_mask(
                config=text_cfg,
                inputs_embeds=inputs_embeds,
                past_key_values=past_key_values,
                decoder_attention_mask=decoder_attention_mask,
            )

        hidden_states = inputs_embeds
        position_embeddings = {
            layer_type: self.decoder.rotary_emb(hidden_states, decoder_position_ids, layer_type)
            for layer_type in self.decoder.unique_layer_types
        }

        for i, layer in enumerate(self.decoder.layers[: text_cfg.num_hidden_layers]):
            layer_type = text_cfg.layer_types[i]
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings[layer_type],
                attention_mask=mask_mapping[layer_type],
                position_ids=decoder_position_ids,
                past_key_values=past_key_values,
                mode="decoder",
                canvas_interval=canvas_intervals[layer_type] if canvas_intervals else None,
                **kwargs,
            )

        hidden_states = self.decoder.norm(hidden_states)
        return BaseModelOutput(last_hidden_state=hidden_states)

    def _decode_canvases(
        self,
        decoder_inputs_embeds: torch.FloatTensor,
        *,
        past_key_values: Cache | None,
        self_conditioning_embeddings: torch.FloatTensor | None,
        self_conditioning_mask: torch.BoolTensor | None,
        decoder_attention_mask: torch.Tensor | dict | None,
        decoder_position_ids: torch.LongTensor | None,
        packed_position_ids: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> BaseModelOutput:
        token_ndim = decoder_inputs_embeds.ndim - 1
        canvas_len = decoder_inputs_embeds.shape[-2]

        if (
            decoder_position_ids is None
            and packed_position_ids is None
            and isinstance(decoder_attention_mask, torch.Tensor)
        ):
            if past_key_values is None:
                raise ValueError("deriving decoder positions from its context mask requires the encoder cache")
            decoder_position_ids = _decoder_positions_from_context_mask(
                decoder_attention_mask, _decoder_cache_span(past_key_values), canvas_len
            )

        if token_ndim == 2:
            refuse_decoder_path_under_sequence_parallelism(
                "one canvas per row",
                "it is the generation shape, which carries no intervals over the cache.",
            )
            if packed_position_ids is not None:
                raise ValueError(
                    "a packed encoder row needs its canvases stacked as `(1, num_canvases, canvas_length, hidden)`, "
                    f"got {tuple(decoder_inputs_embeds.shape)}."
                )
            return self._run_decoder(
                decoder_inputs_embeds,
                past_key_values=past_key_values,
                self_conditioning_embeddings=self_conditioning_embeddings,
                self_conditioning_mask=self_conditioning_mask,
                decoder_attention_mask=decoder_attention_mask,
                decoder_position_ids=decoder_position_ids,
                **kwargs,
            )

        if token_ndim != 3:
            raise ValueError(
                "`decoder_inputs_embeds` must be `(B, C, H)` or `(B, K, C, H)`, "
                f"got {tuple(decoder_inputs_embeds.shape)}."
            )

        if self._inner_config.canvas_batching == "flat_batch":
            refuse_decoder_path_under_sequence_parallelism(
                "`canvas_batching: flat_batch`",
                "it repeats the cache onto the canvas rows and concatenates it.",
            )
            return self._decode_canvases_flat_batch(
                decoder_inputs_embeds,
                past_key_values=past_key_values,
                self_conditioning_embeddings=self_conditioning_embeddings,
                self_conditioning_mask=self_conditioning_mask,
                decoder_attention_mask=decoder_attention_mask,
                decoder_position_ids=decoder_position_ids,
                **kwargs,
            )

        if _canvas_mode(self._inner_config) == "flat_seq":
            return self._decode_canvases_flat_seq(
                decoder_inputs_embeds,
                past_key_values=past_key_values,
                self_conditioning_embeddings=self_conditioning_embeddings,
                self_conditioning_mask=self_conditioning_mask,
                decoder_attention_mask=decoder_attention_mask,
                decoder_position_ids=decoder_position_ids,
                packed_position_ids=packed_position_ids,
                **kwargs,
            )

        refuse_decoder_path_under_sequence_parallelism(
            "`canvas_batching: serial`",
            "each canvas is decoded on its own against the whole cache.",
        )
        batch_size, num_canvases = decoder_inputs_embeds.shape[:2]
        hidden_states = []
        for index in range(num_canvases):
            mask_k = decoder_attention_mask
            if isinstance(decoder_attention_mask, torch.Tensor) and decoder_attention_mask.ndim == 3:
                mask_k = decoder_attention_mask[:, index]
            sc_embeddings_k = self_conditioning_embeddings
            if self_conditioning_embeddings is not None and self_conditioning_embeddings.ndim == 4:
                sc_embeddings_k = self_conditioning_embeddings[:, index]
            sc_mask_k = self_conditioning_mask
            if self_conditioning_mask is not None:
                flags = self_conditioning_mask.reshape(-1)
                if flags.numel() == batch_size * num_canvases:
                    sc_mask_k = flags.view(batch_size, num_canvases)[:, index]
                elif flags.numel() != batch_size:
                    raise ValueError(
                        f"`self_conditioning_mask` has {flags.numel()} flags for batch {batch_size} "
                        f"and {num_canvases} canvases."
                    )
            pos_k = decoder_position_ids
            if decoder_position_ids is not None and decoder_position_ids.ndim == 3:
                pos_k = decoder_position_ids[:, index]
            hidden_states.append(
                self._run_decoder(
                    decoder_inputs_embeds[:, index],
                    past_key_values=past_key_values,
                    self_conditioning_embeddings=sc_embeddings_k,
                    self_conditioning_mask=sc_mask_k,
                    decoder_attention_mask=mask_k,
                    decoder_position_ids=pos_k,
                    **kwargs,
                ).last_hidden_state
            )
        return BaseModelOutput(last_hidden_state=torch.stack(hidden_states, dim=1))

    def _decode_canvases_flat_batch(
        self,
        decoder_inputs_embeds: torch.FloatTensor,
        *,
        past_key_values: Cache | None,
        self_conditioning_embeddings: torch.FloatTensor | None,
        self_conditioning_mask: torch.BoolTensor | None,
        decoder_attention_mask: torch.Tensor | dict | None,
        decoder_position_ids: torch.LongTensor | None,
        **kwargs: Any,
    ) -> BaseModelOutput:
        batch_size, num_canvases, canvas_length, hidden_size = decoder_inputs_embeds.shape
        if isinstance(decoder_attention_mask, dict):
            raise ValueError("`canvas_batching='flat_batch'` needs the unbuilt decoder mask.")
        outputs = self._run_decoder(
            decoder_inputs_embeds.reshape(batch_size * num_canvases, canvas_length, hidden_size),
            past_key_values=past_key_values,
            self_conditioning_embeddings=_fold_canvas_axis(
                self_conditioning_embeddings, batch_size, num_canvases, stacked_ndim=4
            ),
            self_conditioning_mask=_fold_self_conditioning_flags(self_conditioning_mask, batch_size, num_canvases),
            decoder_attention_mask=_fold_canvas_axis(decoder_attention_mask, batch_size, num_canvases, stacked_ndim=3),
            decoder_position_ids=_fold_canvas_axis(decoder_position_ids, batch_size, num_canvases, stacked_ndim=3),
            canvas_groups=num_canvases,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        return BaseModelOutput(
            last_hidden_state=hidden_states.view(batch_size, num_canvases, canvas_length, hidden_states.shape[-1])
        )

    def _decode_canvases_flat_seq(
        self,
        decoder_inputs_embeds: torch.FloatTensor,
        *,
        past_key_values: Cache | None,
        self_conditioning_embeddings: torch.FloatTensor | None,
        self_conditioning_mask: torch.BoolTensor | None,
        decoder_attention_mask: torch.Tensor | dict | None,
        decoder_position_ids: torch.LongTensor | None,
        packed_position_ids: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> BaseModelOutput:
        batch_size, num_canvases, canvas_length, hidden_size = decoder_inputs_embeds.shape
        device = decoder_inputs_embeds.device
        if isinstance(decoder_attention_mask, dict):
            raise ValueError("`canvas_batching='flat_seq'` needs the unbuilt decoder mask.")
        if past_key_values is None:
            raise ValueError("`canvas_batching='flat_seq'` requires the encoder KV cache.")
        if _cache_truncates_sliding(past_key_values):
            raise ValueError("`canvas_batching='flat_seq'` needs the untruncated encoder history.")

        text_cfg = self._inner_config.text_config
        cache_length = full_cache_length(past_key_values.get_seq_length())
        tokens = num_canvases * canvas_length

        encoder_visible = _flat_seq_encoder_visibility(
            decoder_attention_mask, batch_size, num_canvases, canvas_length, cache_length, device
        )
        full_lo, full_hi = canvas_visible_intervals(encoder_visible)
        sliding_lo, sliding_hi = sliding_visible_intervals(full_lo, full_hi, text_cfg.sliding_window)

        dropout = text_cfg.attention_dropout if self.training else 0.0
        if should_use_hole_kernel(text_cfg, device, dropout):
            canvas_intervals = {
                "full_attention": (full_lo, full_hi),
                "sliding_attention": (sliding_lo, sliding_hi),
            }
            mask_mapping = {"full_attention": None, "sliding_attention": None}
        else:
            canvas_intervals = None
            mask_mapping = {
                "full_attention": _flat_seq_sdpa_mask(
                    text_cfg, full_lo, full_hi, cache_length, canvas_length, decoder_inputs_embeds.dtype
                ),
                "sliding_attention": _flat_seq_sdpa_mask(
                    text_cfg, sliding_lo, sliding_hi, cache_length, canvas_length, decoder_inputs_embeds.dtype
                ),
            }

        if packed_position_ids is not None:
            if decoder_position_ids is not None:
                raise ValueError("a packed row derives its own `decoder_position_ids`.")
            if batch_size != 1:
                raise ValueError(f"packing puts every sample in one row, got batch_size={batch_size}.")
            cu_seqlens, _ = encoder_segments(packed_position_ids)
            if int(cu_seqlens[-1]) != cache_length:
                raise ValueError(
                    f"the packed encoder row covers {int(cu_seqlens[-1])} tokens but the cache holds {cache_length}."
                )
            decoder_position_ids = packed_canvas_positions(full_lo, full_hi, cu_seqlens, canvas_length)
        elif decoder_position_ids is None:
            block = torch.arange(cache_length, cache_length + canvas_length, device=device, dtype=torch.long)
            decoder_position_ids = block.repeat(num_canvases).unsqueeze(0)
        elif decoder_position_ids.ndim == 3:
            decoder_position_ids = decoder_position_ids.reshape(decoder_position_ids.shape[0], tokens)

        if self_conditioning_embeddings is not None and self_conditioning_embeddings.ndim == 4:
            self_conditioning_embeddings = self_conditioning_embeddings.reshape(
                batch_size, tokens, self_conditioning_embeddings.shape[-1]
            )

        outputs = self._run_decoder(
            decoder_inputs_embeds.reshape(batch_size, tokens, hidden_size),
            past_key_values=past_key_values,
            self_conditioning_embeddings=self_conditioning_embeddings,
            self_conditioning_mask=self_conditioning_mask,
            decoder_attention_mask=mask_mapping,
            decoder_position_ids=decoder_position_ids,
            canvas_intervals=canvas_intervals,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        return BaseModelOutput(
            last_hidden_state=hidden_states.view(batch_size, num_canvases, canvas_length, hidden_states.shape[-1])
        )

    def _forward_encoder_decoder(
        self,
        *,
        encoder_inputs_embeds: torch.FloatTensor | None,
        decoder_inputs_embeds: torch.FloatTensor,
        attention_mask: torch.Tensor | dict | None,
        position_ids: torch.LongTensor | None,
        mm_token_type_ids: torch.LongTensor | None,
        decoder_attention_mask: torch.Tensor | dict | None,
        decoder_position_ids: torch.LongTensor | None,
        self_conditioning_embeddings: torch.FloatTensor | None = None,
        self_conditioning_mask: torch.BoolTensor | None = None,
        pack_samples: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        pack_samples = _packs_samples(self._inner_config, pack_samples)
        if pack_samples and _canvas_mode(self._inner_config) != "flat_seq":
            raise ValueError(
                f"packing samples needs `canvas_batching: flat_seq` or `flat_seq_pack`, "
                f"got {self._inner_config.canvas_batching!r}."
            )
        if pack_samples and encoder_inputs_embeds is None:
            raise ValueError("packing samples needs `encoder_inputs_embeds`.")

        encoder_last_hidden_state = None
        past_key_values = None
        if encoder_inputs_embeds is not None:
            encoder_outputs = self._run_encoder(
                encoder_inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                mm_token_type_ids=mm_token_type_ids,
                pack_samples=pack_samples,
            )
            past_key_values = encoder_outputs.past_key_values
            encoder_last_hidden_state = encoder_outputs.last_hidden_state

        decoder_outputs = self._decode_canvases(
            decoder_inputs_embeds,
            past_key_values=past_key_values,
            self_conditioning_embeddings=self_conditioning_embeddings,
            self_conditioning_mask=self_conditioning_mask,
            decoder_attention_mask=decoder_attention_mask,
            decoder_position_ids=decoder_position_ids,
            packed_position_ids=position_ids if pack_samples else None,
        )
        return decoder_outputs.last_hidden_state, encoder_last_hidden_state

    # ── Graph endpoints ──────────────────────────────────────────────────────

    def self_cond(
        self,
        encoder_inputs_embeds: torch.FloatTensor | None = None,
        decoder_inputs_embeds: torch.FloatTensor | None = None,
        image_embeds: torch.FloatTensor | None = None,
        image_mask: torch.BoolTensor | None = None,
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

        merged_encoder = _merge_image_embeds(encoder_inputs_embeds, image_embeds, image_mask)
        with torch.no_grad(), set_batch_invariant_mode(bool(self_conditioning_batch_invariant)):
            hidden_states, _ = self._forward_encoder_decoder(
                encoder_inputs_embeds=merged_encoder.detach() if merged_encoder is not None else None,
                decoder_inputs_embeds=decoder_inputs_embeds.detach(),
                attention_mask=attention_mask,
                position_ids=position_ids,
                mm_token_type_ids=mm_token_type_ids,
                decoder_attention_mask=decoder_attention_mask,
                decoder_position_ids=decoder_position_ids,
                pack_samples=pack_samples,
            )
        return {"self_cond_hidden_states": hidden_states}

    def forward(
        self,
        encoder_inputs_embeds: torch.FloatTensor | None = None,
        decoder_inputs_embeds: torch.FloatTensor | None = None,
        image_embeds: torch.FloatTensor | None = None,
        image_mask: torch.BoolTensor | None = None,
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
        merged_encoder = _merge_image_embeds(encoder_inputs_embeds, image_embeds, image_mask)
        hidden_states, encoder_hidden_states = self._forward_encoder_decoder(
            encoder_inputs_embeds=merged_encoder,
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
            "hidden_states": hidden_states,
            "encoder_hidden_states": encoder_hidden_states,
        }

    @torch.no_grad()
    def generate(
        self,
        encoder_inputs_embeds: torch.FloatTensor | None = None,
        image_embeds: torch.FloatTensor | None = None,
        image_mask: torch.BoolTensor | None = None,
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
            embeds = _merge_image_embeds(embeds, image_embeds, image_mask)
            if attention_mask is None:
                context_mask = torch.ones(embeds.shape[:2], dtype=torch.bool, device=embeds.device)
            else:
                context_mask = attention_mask.to(device=embeds.device, dtype=torch.bool)
            encoder_outputs = self._run_encoder(
                embeds,
                attention_mask=context_mask,
                mm_token_type_ids=mm_token_type_ids.to(embeds.device) if mm_token_type_ids is not None else None,
            )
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
            self._run_encoder(
                commit_embeds,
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
        outputs = self._run_decoder(
            canvas_embeds,
            past_key_values=self._infer_kv_cache,
            self_conditioning_embeddings=sc_embeds,
            decoder_attention_mask=decoder_attention_mask,
        )
        return {"dg_hidden_states": outputs.last_hidden_state}


__all__ = [
    "DiffusionGemmaLlm",
    "DiffusionGemmaSharedBackbone",
    "DiffusionGemmaSharedTextAttention",
    "DiffusionGemmaSharedTextLayer",
]
