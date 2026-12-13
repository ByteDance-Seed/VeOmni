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
#
# Upstream-Module: transformers.models.qwen3.modeling_qwen3
# Base-Transformers-Version: 5.24.1

from collections.abc import Callable
from functools import partial

import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.integrations import use_kernel_forward_from_hub
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_layers import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    SequenceClassifierOutputWithPast,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, auto_docstring, can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import maybe_autocast, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from veomni.data.prefix_tree import IGNORE_INDEX, PrefixTreePlan, resolve_prefix_tree_plan
from veomni.models.loss_utils import ForCausalLMLoss, ForSequenceClassificationLoss

# Additional imports for patches
from veomni.models.modeling_base import VeOmniPreTrainedModel as PreTrainedModel
from veomni.models.utils.mask_utils import create_causal_mask, create_sliding_window_causal_mask
from veomni.ops import VeomniOp
from veomni.utils.model_outputs import CausalLMOutputWithLogProbs


# ======================================================================
# [MODIFIED CLASS] Qwen3RMSNorm
# Methods patched: __init__, forward
# ======================================================================


@use_kernel_forward_from_hub("RMSNorm")
class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6, config=None) -> None:
        nn.Module.__init__(self)
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        impl = "eager" if config is None else config.ops_config.rms_norm_implementation
        self.veomni_rms_norm = VeomniOp("rms_norm", "standard", impl)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.veomni_rms_norm(hidden_states, self.weight, eps=self.variance_epsilon)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


# ======================================================================
# [MODIFIED CLASS] Qwen3MLP
# Methods patched: __init__, forward
# ======================================================================


class Qwen3MLP(nn.Module):
    def __init__(self, config, layer_idx: int | None = None):
        nn.Module.__init__(self)
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]
        site = f"layers.{layer_idx}.mlp" if layer_idx is not None else None
        self.veomni_gated_mlp = VeomniOp(
            "gated_mlp", "standard", config.ops_config.gated_mlp_implementation, site=site
        )

    def forward(self, x):
        return self.veomni_gated_mlp(self, x, activation=self.config.hidden_act)


class Qwen3RotaryEmbedding(nn.Module):
    @deprecate_kwarg("device", version="5.18")
    def __init__(self, config: Qwen3Config, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn: Callable = self.compute_default_rope_parameters
        if self.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config, device)

        self.inv_freq = nn.Buffer(inv_freq, persistent=False)
        self.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)

    @staticmethod
    @deprecate_kwarg("device", version="5.18")
    def compute_default_rope_parameters(config: Qwen3Config, device=None, **kwargs) -> tuple[torch.Tensor, float]:
        """
        Computes the inverse frequencies according to the original RoPE implementation
        Args:
            config ([`~transformers.PreTrainedConfig`]):
                The model configuration.
        Returns:
            Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
            post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
        """
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads

        attention_factor = 1.0  # Unused in this type of RoPE
        # Compute the inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        return inv_freq.to(device), attention_factor

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# ======================================================================
# [MODIFIED CLASS] Qwen3Attention
# Methods patched: __init__, forward
# ======================================================================


class Qwen3Attention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config, layer_idx: int):
        nn.Module.__init__(self)
        self.layer_type = config.layer_types[layer_idx] if hasattr(config, "layer_types") else None
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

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
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps, config=config)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps, config=config)
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None
        self.veomni_rope = VeomniOp("rope", "full", config.ops_config.rotary_pos_emb_implementation)
        self.veomni_attn = VeomniOp("attention", "standard", self.config.ops_config.attn_implementation)
        linear_impl = config.ops_config.linear_implementation
        self.veomni_q_proj = VeomniOp("linear", "standard", linear_impl, site=f"layers.{layer_idx}.q_proj")
        self.veomni_k_proj = VeomniOp("linear", "standard", linear_impl, site=f"layers.{layer_idx}.k_proj")
        self.veomni_v_proj = VeomniOp("linear", "standard", linear_impl, site=f"layers.{layer_idx}.v_proj")
        self.veomni_o_proj = VeomniOp("linear", "standard", linear_impl, site=f"layers.{layer_idx}.o_proj")

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        # The ``linear`` row takes the projection module: ``eager`` calls it (so a
        # ``basic_modules``-wrapped projection still unshards and a LoRA adapter still
        # runs), while a quantizing row reads its weight and refuses a wrapped one.
        query_states = self.q_norm(self.veomni_q_proj(self.q_proj, hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.veomni_k_proj(self.k_proj, hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.veomni_v_proj(self.v_proj, hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = self.veomni_rope(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        attn_output, attn_weights = self.veomni_attn(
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
        attn_output = self.veomni_o_proj(self.o_proj, attn_output)
        return attn_output, attn_weights


# ======================================================================
# [MODIFIED CLASS] Qwen3DecoderLayer
# Methods patched: __init__
# ======================================================================


class Qwen3DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3Attention(config=config, layer_idx=layer_idx)
        self.mlp = Qwen3MLP(config, layer_idx=layer_idx)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)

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
        # Self Attention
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

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


@auto_docstring
class Qwen3PreTrainedModel(PreTrainedModel):
    config: Qwen3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3DecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": Qwen3DecoderLayer,
        "attentions": Qwen3Attention,
    }


# ======================================================================
# [MODIFIED CLASS] Qwen3Model
# Methods patched: __init__, forward
# ======================================================================


@auto_docstring
class Qwen3Model(Qwen3PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.rotary_emb = Qwen3RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.has_sliding_layers = "sliding_attention" in self.config.layer_types

        self.post_init()

    # ================================================================
    # Patch: Qwen3Model.forward
    # 1. forward ``**kwargs`` (carrying ``cu_seq_lens_q`` / ``cu_seq_lens_k``)
    #    into ``veomni.models.utils.mask_utils.{create_causal_mask,
    #    create_sliding_window_causal_mask}`` so packed sequences build an
    #    isolated mask once in the model forward
    # ================================================================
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
    ) -> BaseModelOutputWithPast:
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

        # It may already have been prepared by e.g. `generate`
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            # --- Patch.1 ---
            # Prepare mask arguments
            mask_kwargs = {
                **kwargs,
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            # Create the masks
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            # The sliding window alternating layers are not always activated depending on the config
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
            # --- Patch.1 ---

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


# ======================================================================
# [MODIFIED CLASS] Qwen3ForCausalLM
# Methods patched: __init__, forward
# ======================================================================


@auto_docstring
class Qwen3ForCausalLM(Qwen3PreTrainedModel, GenerationMixin):
    supports_prefix_tree = True
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config):
        super(Qwen3ForCausalLM, self).__init__(config)
        self.model = Qwen3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        impl = config.ops_config.cross_entropy_loss_implementation
        self.veomni_ce = VeomniOp("cross_entropy_loss", "standard", impl)
        self.loss_function = partial(ForCausalLMLoss, op=self.veomni_ce)
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        prefix_tree: PrefixTreePlan | dict | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        cache_position (`torch.LongTensor` of shape `(sequence_length)`, *optional*):
            Indices depicting the position of input tokens in the sequence. This is
            retained explicitly for callers that pass it positionally.
        prefix_tree (`PrefixTreePlan | dict | None`, *optional*):
            Optional generic token-prefix tree plan. When set, inputs are compacted to
            unique tree nodes and the attention mask is derived from tree ancestry.
        """
        plan = resolve_prefix_tree_plan(prefix_tree)
        prefix_shift_labels = None
        original_length = None
        if plan is not None:
            resolved_use_cache = getattr(self.config, "use_cache", False) if use_cache is None else use_cache
            if past_key_values is not None or resolved_use_cache:
                raise ValueError("Prefix-tree training does not support KV cache / past_key_values.")
            use_cache = False
            if attention_mask is not None:
                if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
                    raise ValueError(
                        "Prefix-tree training accepts only an all-ones 2D padding mask; "
                        f"got {type(attention_mask).__name__}."
                    )
                mask_all_ones = kwargs.get("attention_mask_is_all_ones")
                if mask_all_ones is None:
                    if attention_mask.device.type != "cpu":
                        raise ValueError(
                            "Prefix-tree training requires attention_mask_is_all_ones metadata for "
                            "device-resident masks; build the batch through the collator."
                        )
                    mask_all_ones = bool(attention_mask[..., : plan.total_length].all())
                if not mask_all_ones:
                    raise ValueError(
                        "Prefix-tree training cannot merge tokens hidden by an in-sequence attention mask."
                    )
            # The plan excludes padding and supplies the tree mask.
            attention_mask = None
            if kwargs.get("teacher_topk_ids") is not None:
                raise NotImplementedError("Prefix-tree training does not support top-k distillation yet.")
            if kwargs.get("logits_bias") is not None:
                raise NotImplementedError("Prefix-tree training does not support logits_bias yet.")
            if self.model.has_sliding_layers:
                raise NotImplementedError("Prefix-tree training does not support sliding-attention layers yet.")
            if isinstance(logits_to_keep, int):
                if logits_to_keep > 0:
                    raise ValueError("Prefix-tree training does not support logits_to_keep.")
            elif logits_to_keep is not None:
                raise ValueError("Prefix-tree training does not support logits_to_keep.")

            if inputs_embeds is not None:
                raise NotImplementedError(
                    "Prefix-tree training does not support caller-supplied inputs_embeds; pass input_ids instead."
                )
            if input_ids is None:
                raise ValueError("Prefix-tree training requires input_ids.")
            original_length = input_ids.shape[-1]
            if input_ids.shape[-1] != plan.total_length:
                input_ids = input_ids[..., : plan.total_length]
            inputs_embeds = self.model.embed_tokens(input_ids)
            plan = plan.to(inputs_embeds.device)
            inputs_embeds = plan.compact(inputs_embeds, dim=1)
            if position_ids is None:
                if plan.position_ids.shape[0] != 1:
                    raise ValueError(
                        "Qwen3 prefix-tree training needs explicit position_ids when the plan carries "
                        f"{plan.position_ids.shape[0]} position axes."
                    )
                position_ids = plan.position_ids
            else:
                position_ids = plan.compact(position_ids, dim=-1)
            attention_mask = plan.attention_mask(
                device=inputs_embeds.device,
                backend=self.config.ops_config.attn_implementation,
            )
            for packed_key in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"):
                kwargs.pop(packed_key, None)
            if labels is not None:
                prefix_shift_labels = kwargs.pop("shift_labels", None)
                if labels.shape[-1] != plan.total_length:
                    labels = labels[..., : plan.total_length]
                    if prefix_shift_labels is not None:
                        prefix_shift_labels = prefix_shift_labels[..., : plan.total_length]
            input_ids = None

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep

        loss = None
        logits = None
        fused_linear_aux = None
        if labels is not None:
            if plan is None:
                loss, logits, fused_linear_aux = self.loss_function(
                    logits=logits,
                    labels=labels,
                    vocab_size=self.config.vocab_size,
                    hidden_states=hidden_states,
                    weights=self.lm_head.weight,
                    **kwargs,
                )
            elif kwargs.get("return_log_probs", False):
                shift_labels = prefix_shift_labels
                if shift_labels is None:
                    shift_labels = torch.nn.functional.pad(labels, (0, 1), value=IGNORE_INDEX)[..., 1:].contiguous()
                lm_rows, lm_labels, lm_inverse = plan.lm_rows(shift_labels)
                num_items_in_batch = kwargs.pop("num_items_in_batch", None)
                if num_items_in_batch is None:
                    num_items_in_batch = (shift_labels != IGNORE_INDEX).sum()
                loss, logits, fused_linear_aux = self.loss_function(
                    logits=None,
                    labels=None,
                    vocab_size=self.config.vocab_size,
                    hidden_states=hidden_states.index_select(1, lm_rows),
                    weights=self.lm_head.weight,
                    shift_labels=lm_labels[None],
                    num_items_in_batch=num_items_in_batch,
                    **kwargs,
                )
                if fused_linear_aux is not None:
                    log_probs = getattr(fused_linear_aux, "log_probs", None)
                    if log_probs is not None:
                        fused_linear_aux.log_probs = log_probs.reshape(-1).index_select(0, lm_inverse)[None]
                        pad = original_length - fused_linear_aux.log_probs.shape[-1]
                        if pad > 0:
                            fused_linear_aux.log_probs = torch.nn.functional.pad(fused_linear_aux.log_probs, (0, pad))
                    entropy = getattr(fused_linear_aux, "entropy", None)
                    if entropy is not None:
                        fused_linear_aux.entropy = entropy.reshape(-1).index_select(0, lm_inverse)[None]
                        pad = original_length - fused_linear_aux.entropy.shape[-1]
                        if pad > 0:
                            fused_linear_aux.entropy = torch.nn.functional.pad(fused_linear_aux.entropy, (0, pad))
                    if loss is None and log_probs is not None:
                        valid = shift_labels.reshape(-1) != IGNORE_INDEX
                        flat_log_probs = fused_linear_aux.log_probs.reshape(-1)[: valid.numel()]
                        denominator = torch.as_tensor(
                            num_items_in_batch, device=flat_log_probs.device, dtype=flat_log_probs.dtype
                        ).clamp_min(1)
                        loss = -(flat_log_probs * valid.to(flat_log_probs.dtype)).sum() / denominator
            else:
                # Duplicate (node, label) rows must count once per original
                # position. Expand for the ordinary CE path; the log-prob path
                # above deduplicates and scatters back explicitly.
                loss, logits, fused_linear_aux = self.loss_function(
                    logits=None,
                    labels=labels,
                    vocab_size=self.config.vocab_size,
                    hidden_states=plan.expand(hidden_states),
                    weights=self.lm_head.weight,
                    shift_labels=prefix_shift_labels,
                    **kwargs,
                )
        else:
            if plan is not None:
                hidden_states = plan.expand(hidden_states)
                pad = original_length - hidden_states.shape[1]
                if pad > 0:
                    hidden_states = torch.nn.functional.pad(hidden_states, (0, 0, 0, pad))
            logits = self.lm_head(hidden_states[:, slice_indices, :])

        return CausalLMOutputWithLogProbs(
            loss=loss,
            logits=logits,
            fused_linear_aux=fused_linear_aux,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


# ======================================================================
# [MODIFIED CLASS] Qwen3ForSequenceClassification
# Methods patched: __init__, forward
# ======================================================================


class Qwen3ForSequenceClassification(GenericForSequenceClassification, Qwen3PreTrainedModel):
    def __init__(self, config):
        super(Qwen3ForSequenceClassification, self).__init__(config)
        impl = config.ops_config.cross_entropy_loss_implementation
        self.veomni_ce = VeomniOp("cross_entropy_loss", "standard", impl)
        self.loss_function = partial(ForSequenceClassificationLoss, op=self.veomni_ce)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        cache_position=None,
        **kwargs,
    ):
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        logits = self.score(hidden_states)

        loss = None
        if labels is not None:
            loss, _, _ = self.loss_function(
                logits=None,
                labels=labels,
                num_labels=self.num_labels,
                hidden_states=hidden_states,
                weights=self.score.weight,
                **kwargs,
            )

        return SequenceClassifierOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class Qwen3ForTokenClassification(GenericForTokenClassification, Qwen3PreTrainedModel):
    pass


class Qwen3ForQuestionAnswering(GenericForQuestionAnswering, Qwen3PreTrainedModel):
    base_model_prefix = "transformer"  # For BC, where `transformer` was used instead of `model`


__all__ = [
    "Qwen3ForCausalLM",
    "Qwen3ForQuestionAnswering",
    "Qwen3PreTrainedModel",
    "Qwen3Model",
    "Qwen3ForSequenceClassification",
    "Qwen3ForTokenClassification",
]
