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
#
# Upstream-Module: transformers.models.gemma4.modeling_gemma4
# Base-Transformers-Version: 5.24.1

"""Gemma 4 text modeling that calls local ``VeomniOp`` handles.

Differences from the Gemma 3 port that this file encodes, each with the row it
binds instead of the Gemma 3 one:

* **RMSNorm is offset 0 with an fp32 affine scale.** Gemma 3 stores
  ``weight = 0`` and computes ``1 + weight`` (the ``offset`` row). Gemma 4
  inherits ``Gemma3nRMSNorm``: ``weight = 1``, normalize in fp32, multiply by
  ``weight`` in fp32, then cast back. ``rms_norm/deepseek_v4`` is that exact
  contract and has an NPU row; ``standard`` (Llama-style cast before the
  multiply) and ``offset`` both differ in low precision.
* **Per-layer ``head_dim`` and KV head count.** ``per_layer_config`` resolves
  per layer index, so the projection shapes, the ``q_norm`` / ``k_norm`` width
  and the attention module are per layer rather than per model.
* **``attention_k_eq_v``.** Full-attention layers have no ``v_proj`` and reuse
  the raw ``k_proj`` output as values (before ``k_norm`` / RoPE).
* **Full-attention RoPE is proportional, not prefix.** ``rope_type =
  "proportional"`` returns an inverse-frequency table the size of ``head_dim``
  whose tail is zeros, so ``cos`` / ``sin`` cover every channel and the
  un-rotated channels pass through as ``cos = 1, sin = 0``. That is *not*
  the same pairing as rotating a prefix, so the ``full`` row is the correct
  one here even though only 25% of the channels move.
* **Attention scaling is 1.0.** ``q_norm`` / ``k_norm`` already normalize, so
  Gemma 4 does not divide by ``sqrt(head_dim)``.
* **MoE runs in parallel with the dense MLP.** The router and the MoE branch
  both consume the residual before ``pre_feedforward_layernorm``, and the
  branch outputs are summed before ``post_feedforward_layernorm``.
* **``layer_scalar`` is a persistent buffer**, so it appears in the
  checkpoint and must survive ``load_state_dict``.

Not implemented here (explicitly rejected rather than silently approximated):
Per-Layer Embeddings (``hidden_size_per_layer_input != 0``) and the
multimodal towers. The 26B-A4B checkpoint config sets the PLE width to 0 and
this file targets the text model; a config that asks for PLE raises.

Also not ported: Hugging Face's ``_maybe_slice_kv_shared_inputs`` drops the
unselected prompt positions for ``logits_to_keep`` once the stack reaches the
first ``reuse`` layer. Skipping that optimization cannot change results -- the
shared layers still see the full sequence -- so this port always keeps the full
length and is only slower for that (unused by 26B-A4B, whose
``num_kv_shared_layers`` is 0).
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn as nn
from transformers import initialization as init
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_masks_for_generate
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, auto_docstring, can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import maybe_autocast
from transformers.utils.output_capturing import capture_outputs

from veomni.distributed.parallel_state import get_parallel_state
from veomni.models.checkpoint.convert import ConvertedCheckpointTensor
from veomni.models.checkpoint.weights import rename_checkpoint_keys
from veomni.models.loss_utils import ForCausalLMLoss
from veomni.models.loss_utils.chunk_logprobs import (
    _pad_causal_chunk_outputs,
    _per_token_entropy_from_logits,
    _per_token_log_probs_from_logits,
    _prepare_causal_chunk_inputs,
)
from veomni.models.modeling_base import VeOmniPreTrainedModel as PreTrainedModel
from veomni.models.utils.mask_utils import create_causal_mask, create_sliding_window_causal_mask
from veomni.ops import VeomniOp
from veomni.utils.device import IS_NPU_AVAILABLE
from veomni.utils.model_outputs import FusedLinearAuxOutput, FusedLinearAuxOutputMixin


# ======================================================================
# [HELPERS] Module-level helpers injected via config.add_helper
# ======================================================================


def get_gemma4_position_ids(
    input_ids: torch.LongTensor,
    attention_mask: torch.Tensor | None = None,
    **kwargs,
) -> dict[str, torch.LongTensor]:
    position_ids = torch.arange(input_ids.shape[-1], dtype=torch.long, device=input_ids.device)
    return {"position_ids": position_ids.unsqueeze(0).expand(input_ids.shape[0], -1)}


def create_gemma4_masks(
    config,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    past_key_values: Cache | None,
    position_ids: torch.Tensor | None,
    cu_seq_lens_q: torch.Tensor | None,
    attention_impl: str,
    packed_sequence_slices: tuple[tuple[int, int], ...] | None = None,
) -> dict:
    """Build the ``full_attention`` / ``sliding_attention`` masks for Gemma 4 text.

    The only difference from Gemma 3's text helper is that Gemma 4 has no
    bidirectional image blocks in the text model, so ``token_type_ids`` is not
    threaded through. Packed ``cu_seq_lens_q`` still routes through
    ``veomni.models.utils.mask_utils`` so per-sample boundaries stay isolated.
    For dense masks on Ascend, the collator's host slices, when supplied,
    are the source of truth for boundaries. They must describe the same
    samples as ``cu_seq_lens_q``.
    """
    mask_kwargs = {
        "config": config,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "past_key_values": past_key_values,
        "position_ids": position_ids,
    }

    if cu_seq_lens_q is None:
        previous_impl = config._attn_implementation
        config._attn_implementation = attention_impl
        try:
            return create_masks_for_generate(**mask_kwargs)
        finally:
            config._attn_implementation = previous_impl

    if past_key_values is not None:
        raise ValueError("Packed Gemma 4 attention does not support past_key_values.")

    # Ascend falls back to CPU for _assert_async. Use the collator's host
    # boundaries for both validation and nonblocking dense-mask uploads.
    if (
        IS_NPU_AVAILABLE
        and packed_sequence_slices is not None
        and cu_seq_lens_q.device.type != "cpu"
        and attention_impl.removeprefix("veomni_") in ("eager", "sdpa")
    ):
        if not packed_sequence_slices or cu_seq_lens_q.shape != (len(packed_sequence_slices) + 1,):
            raise ValueError("packed_sequence_slices must match the number of segments")
        starts, ends = zip(*packed_sequence_slices, strict=True)
        if starts[1:] != ends[:-1]:
            raise ValueError("packed_sequence_slices must be contiguous")
        cu_seq_lens_q = torch.tensor((starts[0], *ends), device="cpu", dtype=cu_seq_lens_q.dtype, pin_memory=True)

    packed_mask_kwargs = {
        **mask_kwargs,
        "cu_seq_lens_q": cu_seq_lens_q,
        "attn_implementation": attention_impl,
    }
    return {
        "full_attention": create_causal_mask(**packed_mask_kwargs),
        "sliding_attention": create_sliding_window_causal_mask(**packed_mask_kwargs),
    }


@auto_docstring(
    custom_intro="""
    Base class for Gemma 4 causal language model (or autoregressive) outputs.
    """
)
@dataclass
class Gemma4CausalLMOutputWithPast(CausalLMOutputWithPast):
    r"""
    shared_kv_states (`dict`, *optional*):
        Per layer type ``(key_states, value_states)`` pairs produced by the
        layers that store full-length KV for later reuse.
    router_logits (`tuple(torch.Tensor)`, *optional*):
        Per-token router probabilities, one tensor per MoE layer.
    """

    shared_kv_states: dict | None = None
    router_logits: tuple[torch.Tensor] | None = None


@dataclass
class Gemma4CausalLMOutputWithLogProbs(FusedLinearAuxOutputMixin, Gemma4CausalLMOutputWithPast):
    r"""
    fused_linear_aux (`FusedLinearAuxOutput`, *optional*):
        Per-token tensors produced by the fused-linear loss path. This is
        ``None`` on the plain loss path.
    """


class Gemma4TextScaledWordEmbedding(nn.Embedding):
    """Embedding that multiplies the lookup by ``sqrt(hidden_size)``."""

    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int, embed_scale: float = 1.0):
        super().__init__(num_embeddings, embedding_dim, padding_idx)
        self.scalar_embed_scale = embed_scale
        self.embed_scale = nn.Buffer(torch.tensor(embed_scale), persistent=False)

    def forward(self, input_ids: torch.Tensor):
        return super().forward(input_ids) * self.embed_scale.to(self.weight.dtype)


# ======================================================================
# [MODIFIED CLASS] Gemma4RMSNorm
# Methods patched: __init__, forward
# ======================================================================


class Gemma4RMSNorm(nn.Module):
    """Offset-0 RMSNorm with an fp32 affine scale, matching ``Gemma3nRMSNorm``.

    ``with_scale=False`` drops the affine weight entirely (``v_norm`` and the
    router's pre-softmax norm).
    """

    def __init__(self, dim: int, eps: float = 1e-6, config=None, with_scale: bool = True) -> None:
        nn.Module.__init__(self)
        self.eps = eps
        self.with_scale = with_scale
        if with_scale:
            self.weight = nn.Parameter(torch.ones(dim))
        impl = "eager" if config is None else config.ops_config.rms_norm_implementation
        if with_scale:
            # offset 0 + fp32 affine multiply is exactly `Gemma3nRMSNorm`.
            self.veomni_rms_norm = VeomniOp("rms_norm", "deepseek_v4", impl)
        else:
            # `gemma4`, not `unweighted`: HF's Gemma4RMSNorm casts once on the
            # final product, while the shared `unweighted` row rounds `rstd`
            # first (DeepSeek-V4's contract). The two differ by ~1 bf16 ulp.
            self.veomni_rms_norm = VeomniOp("rms_norm", "gemma4", impl)

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        if not self.with_scale:
            return self.veomni_rms_norm(x, eps=self.eps)
        return self.veomni_rms_norm(x, self.weight, eps=self.eps)

    def extra_repr(self):
        shape = tuple(self.weight.shape) if self.with_scale else "unweighted"
        return f"{shape}, eps={self.eps}"


# ======================================================================
# [MODIFIED CLASS] Gemma4TextRotaryEmbedding
# Methods patched: __init__
# ======================================================================


class Gemma4TextRotaryEmbedding(nn.Module):
    def __init__(self, config: Gemma4TextConfig, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.config = config
        self.layer_types = sorted(set(config.layer_types))
        self.rope_init_fns: dict[str, Callable] = {}
        self.rope_type: dict[str, str] = {}

        for layer_type in self.layer_types:
            rope_params = self.config.rope_parameters[layer_type]
            if rope_params is None:
                continue
            rope_type = rope_params["rope_type"]
            if rope_type != "default":
                rope_init_fn = ROPE_INIT_FUNCTIONS[rope_type]
            else:
                rope_init_fn = self.compute_default_rope_parameters
            self.rope_init_fns[layer_type] = rope_init_fn
            self.rope_type[layer_type] = rope_type

            # The inverse frequencies depend on the layer type's head_dim, so
            # resolve them from that layer type's config view.
            rope_config = config.per_layer_config[layer_type]
            curr_inv_freq, curr_attention_scaling = rope_init_fn(rope_config, device, layer_type=layer_type)
            setattr(self, f"{layer_type}_inv_freq", nn.Buffer(curr_inv_freq, persistent=False))
            setattr(self, f"{layer_type}_original_inv_freq", nn.Buffer(curr_inv_freq.clone(), persistent=False))
            setattr(self, f"{layer_type}_attention_scaling", curr_attention_scaling)

    @staticmethod
    @deprecate_kwarg("device", version="5.18")
    def compute_default_rope_parameters(
        config: Gemma4TextConfig, device=None, layer_type: str | None = None, **kwargs
    ) -> tuple[torch.Tensor, float]:
        """Original RoPE: ``inv_freq = 1 / theta ** (arange(0, dim, 2) / dim)``."""
        base = config.rope_parameters[layer_type]["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        attention_factor = 1.0  # Unused in this type of RoPE
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        return inv_freq.to(device), attention_factor

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids, layer_type):
        inv_freq = getattr(self, f"{layer_type}_inv_freq")
        attention_scaling = getattr(self, f"{layer_type}_attention_scaling")

        inv_freq_expanded = (
            inv_freq[None, :, None].expand(position_ids.shape[0], -1, 1).to(dtype=torch.float, device=x.device)
        )
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * attention_scaling
            sin = emb.sin() * attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# ======================================================================
# [MODIFIED CLASS] Gemma4TextAttention
# Methods patched: __init__, forward
# ======================================================================


class Gemma4TextAttention(nn.Module):
    """Multi-headed attention with per-layer head geometry and shared KV support."""

    def __init__(self, config: Gemma4TextConfig, layer_idx: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx] if hasattr(config, "layer_types") else None
        self.config = config
        self.layer_idx = layer_idx
        self.is_sliding = self.layer_type == "sliding_attention"
        self.sliding_window = config.sliding_window if self.is_sliding else None

        layer_config = config.per_layer_config[layer_idx]
        self.head_dim = layer_config.head_dim
        self.use_alternative_attention = config.attention_k_eq_v and not self.is_sliding
        self.num_key_value_groups = config.num_attention_heads // layer_config.num_key_value_heads
        # `q_norm` / `k_norm` already normalize, so there is no `1/sqrt(d)`.
        self.scaling = 1.0
        self.attention_dropout = self.config.attention_dropout
        self.is_causal = config.use_bidirectional_attention != "all"

        kv_sharing_mode = config.kv_sharing_modes[layer_idx]
        self.is_kv_shared_layer = kv_sharing_mode == "reuse"
        self.store_full_length_kv = kv_sharing_mode == "store"

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.q_norm = Gemma4RMSNorm(dim=self.head_dim, eps=config.rms_norm_eps, config=config)

        if not self.is_kv_shared_layer:
            self.k_norm = Gemma4RMSNorm(dim=self.head_dim, eps=config.rms_norm_eps, config=config)
            self.v_norm = Gemma4RMSNorm(self.head_dim, eps=config.rms_norm_eps, config=config, with_scale=False)
            self.k_proj = nn.Linear(
                config.hidden_size, layer_config.num_key_value_heads * self.head_dim, bias=config.attention_bias
            )
            self.v_proj = (
                nn.Linear(
                    config.hidden_size, layer_config.num_key_value_heads * self.head_dim, bias=config.attention_bias
                )
                if not self.use_alternative_attention
                else None
            )

        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )

        self.veomni_rope = VeomniOp("rope", "full", self.config.ops_config.rotary_pos_emb_implementation)
        self.veomni_attn = VeomniOp("attention", "standard", self.config.ops_config.attn_implementation)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        cache: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        cos, sin = position_embeddings

        # HF rotates in `[B, S, H, D]` with `unsqueeze_dim=2`. Transposing first
        # and broadcasting on the head axis is the same elementwise rotation and
        # matches the layout every other VeOmni model feeds the rope rows.
        query_states = self.q_proj(hidden_states).view(hidden_shape)
        query_states = self.q_norm(query_states).transpose(1, 2)

        if self.is_kv_shared_layer:
            # Already normalized and rotated by the producing layer.
            key_states, value_states = shared_kv_states[self.layer_type]
            # Only the query needs rotating here; rotating it against itself
            # keeps the row signature and leaves the shared keys untouched.
            query_states, _ = self.veomni_rope(query_states, query_states, cos, sin)
        else:
            key_states = self.k_proj(hidden_states).view(hidden_shape)
            # `attention_k_eq_v`: values are the raw key projection, before
            # `k_norm` and RoPE, then get their own (scale-free) RMSNorm.
            value_states = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else key_states

            key_states = self.k_norm(key_states).transpose(1, 2)
            value_states = self.v_norm(value_states).transpose(1, 2)

            query_states, key_states = self.veomni_rope(query_states, key_states, cos, sin)

            if cache is not None:
                key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

            if self.store_full_length_kv:
                shared_kv_states[self.layer_type] = (key_states, value_states)

        attn_output, attn_weights = self.veomni_attn(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


# ======================================================================
# [MODIFIED CLASS] Gemma4TextExperts
# Methods patched: __init__, forward
# ======================================================================


class Gemma4TextExperts(nn.Module):
    """Routed experts stored as two 3-D tensors, run through ``moe_experts``.

    Replaces the upstream ``MixtralExperts`` subclass to drop the
    ``@use_experts_implementation`` decorator (HF's grouped-mm path would
    bypass the VeOmni row) and to always call a local ``moe_experts`` handle.
    """

    def __init__(self, config: Gemma4TextConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_activation]
        self.activation = config.hidden_activation
        self.veomni_moe = VeomniOp("moe_experts", "standard", config.ops_config.moe_implementation)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        unused = self.gate_up_proj.new_empty(0)
        return self.veomni_moe(
            hidden_states,
            top_k_weights,
            top_k_index,
            unused,
            unused,
            self.down_proj,
            self.gate_up_proj,
            num_experts=self.num_experts,
            activation=self.activation,
        )


# ======================================================================
# [MODIFIED CLASS] Gemma4TextRouter
# Methods patched: __init__, forward
# ======================================================================


class Gemma4TextRouter(nn.Module):
    """Unweighted RMSNorm -> scale -> projection -> fp32 softmax -> top-k.

    The top-k weights are renormalized and then multiplied by
    ``per_expert_scale``, so they deliberately do **not** sum to one.
    """

    def __init__(self, config: Gemma4TextConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.scalar_root_size = self.hidden_size**-0.5
        self.eps = config.rms_norm_eps

        self.norm = Gemma4RMSNorm(self.hidden_size, eps=self.eps, config=config, with_scale=False)
        self.proj = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.scale = nn.Parameter(torch.ones(self.hidden_size))
        self.per_expert_scale = nn.Parameter(torch.ones(config.num_experts))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = self.norm(hidden_states)
        hidden_states = hidden_states * self.scale * self.scalar_root_size

        expert_scores = self.proj(hidden_states)  # [B*S, E]
        router_probabilities = nn.functional.softmax(expert_scores, dim=-1, dtype=torch.float32)

        top_k_weights, top_k_index = torch.topk(router_probabilities, k=self.config.top_k_experts, dim=-1)
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = top_k_weights * self.per_expert_scale[top_k_index]

        return router_probabilities, top_k_weights, top_k_index


# ======================================================================
# [MODIFIED CLASS] Gemma4TextMLP
# Methods patched: __init__, forward
# ======================================================================


class Gemma4TextMLP(nn.Module):
    """Dense GeGLU MLP (``gelu_pytorch_tanh``), bound to the ``geglu`` row."""

    def __init__(self, config: Gemma4TextConfig, layer_idx: int):
        super().__init__()
        kv_sharing_mode = config.kv_sharing_modes[layer_idx]
        is_kv_shared_layer = kv_sharing_mode == "reuse"
        use_double_wide_mlp = config.use_double_wide_mlp and is_kv_shared_layer

        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size * (2 if use_double_wide_mlp else 1)
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_activation]
        self.veomni_gated_mlp = VeomniOp("gated_mlp", "geglu", self.config.ops_config.gated_mlp_implementation)

    def forward(self, x):
        return self.veomni_gated_mlp(self, x, activation=self.config.hidden_activation)


# ======================================================================
# [MODIFIED CLASS] Gemma4TextDecoderLayer
# Methods patched: __init__, forward
# ======================================================================


class Gemma4TextDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Gemma4TextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.self_attn = Gemma4TextAttention(config=config, layer_idx=layer_idx)
        self.mlp = Gemma4TextMLP(config, layer_idx)

        self.input_layernorm = Gemma4RMSNorm(self.hidden_size, eps=config.rms_norm_eps, config=config)
        self.post_attention_layernorm = Gemma4RMSNorm(self.hidden_size, eps=config.rms_norm_eps, config=config)
        self.pre_feedforward_layernorm = Gemma4RMSNorm(self.hidden_size, eps=config.rms_norm_eps, config=config)
        self.post_feedforward_layernorm = Gemma4RMSNorm(self.hidden_size, eps=config.rms_norm_eps, config=config)
        # Persistent on purpose: the checkpoint carries it.
        self.layer_scalar = nn.Buffer(torch.ones(1))

        self.hidden_size_per_layer_input = config.hidden_size_per_layer_input
        if self.hidden_size_per_layer_input:
            self.act_fn = ACT2FN[config.hidden_activation]
            self.per_layer_input_gate = nn.Linear(self.hidden_size, self.hidden_size_per_layer_input, bias=False)
            self.per_layer_projection = nn.Linear(self.hidden_size_per_layer_input, self.hidden_size, bias=False)
            self.post_per_layer_input_norm = Gemma4RMSNorm(self.hidden_size, eps=config.rms_norm_eps, config=config)

        self.enable_moe_block = config.enable_moe_block
        if self.enable_moe_block:
            self.router = Gemma4TextRouter(config)
            self.experts = Gemma4TextExperts(config)
            self.post_feedforward_layernorm_1 = Gemma4RMSNorm(self.hidden_size, eps=config.rms_norm_eps, config=config)
            self.post_feedforward_layernorm_2 = Gemma4RMSNorm(self.hidden_size, eps=config.rms_norm_eps, config=config)
            self.pre_feedforward_layernorm_2 = Gemma4RMSNorm(self.hidden_size, eps=config.rms_norm_eps, config=config)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor | None = None,
        shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)

        if self.enable_moe_block:
            hidden_states_1 = self.post_feedforward_layernorm_1(hidden_states)

            # The router and the MoE branch both read the residual *before*
            # `pre_feedforward_layernorm`, so they run in parallel with the MLP.
            hidden_states_flat = residual.reshape(-1, residual.shape[-1])
            _, top_k_weights, top_k_index = self.router(hidden_states_flat)
            hidden_states_2 = self.pre_feedforward_layernorm_2(hidden_states_flat)
            hidden_states_2 = self.experts(hidden_states_2, top_k_index, top_k_weights)
            hidden_states_2 = hidden_states_2.reshape(residual.shape)
            hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2)

            hidden_states = hidden_states_1 + hidden_states_2

        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        if self.hidden_size_per_layer_input:
            residual = hidden_states
            hidden_states = self.per_layer_input_gate(hidden_states)
            hidden_states = self.act_fn(hidden_states)
            hidden_states = hidden_states * per_layer_input
            hidden_states = self.per_layer_projection(hidden_states)
            hidden_states = self.post_per_layer_input_norm(hidden_states)
            hidden_states = residual + hidden_states

        hidden_states = hidden_states * self.layer_scalar
        return hidden_states


# ======================================================================
# [MODIFIED CLASS] Gemma4PreTrainedModel
# Methods patched: _init_weights
# ======================================================================


@auto_docstring
class Gemma4PreTrainedModel(PreTrainedModel):
    config: Gemma4TextConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Gemma4TextDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = True
    _supports_attention_backend = True

    def activation_checkpointing_enable(self, activation_checkpointing_kwargs=None, every_n_layers=1, offload=False):
        # Reentrant checkpointing runs the KV producer under no_grad. Its
        # side-channel dictionary cannot carry gradients back from reuse layers.
        if self.config.num_kv_shared_layers and (activation_checkpointing_kwargs or {}).get("use_reentrant", False):
            raise ValueError("Gemma4 shared KV requires non-reentrant activation checkpointing.")
        return super().activation_checkpointing_enable(activation_checkpointing_kwargs, every_n_layers, offload)

    @torch.no_grad()
    def _init_weights(self, module):
        # Deliberately the HF base initializer, not Gemma 3's: that one zeroes
        # every RMSNorm weight (Gemma 3 stores `1 + w`), which would wipe the
        # ones that Gemma 4 relies on.
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, Gemma4TextRotaryEmbedding):
            for layer_type, rope_init_fn in module.rope_init_fns.items():
                rope_config = module.config.per_layer_config[layer_type]
                curr_inv_freq, _ = rope_init_fn(rope_config, layer_type=layer_type)
                init.copy_(getattr(module, f"{layer_type}_inv_freq"), curr_inv_freq)
                init.copy_(getattr(module, f"{layer_type}_original_inv_freq"), curr_inv_freq)
        elif isinstance(module, Gemma4TextScaledWordEmbedding):
            init.constant_(module.embed_scale, module.scalar_embed_scale)
        elif isinstance(module, Gemma4TextRouter):
            init.ones_(module.scale)
            init.ones_(module.per_expert_scale)
        elif isinstance(module, Gemma4TextExperts):
            std = self.config.initializer_range
            init.normal_(module.gate_up_proj, mean=0.0, std=std)
            init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, Gemma4TextDecoderLayer):
            init.ones_(module.layer_scalar)


# ======================================================================
# [MODIFIED CLASS] Gemma4TextModel
# Methods patched: __init__, forward
# ======================================================================


@auto_docstring
class Gemma4TextModel(Gemma4PreTrainedModel):
    _can_record_outputs = {"hidden_states": Gemma4TextDecoderLayer, "attentions": Gemma4TextAttention}
    config: Gemma4TextConfig

    def __init__(self, config: Gemma4TextConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        if config.hidden_size_per_layer_input:
            raise NotImplementedError(
                "Gemma 4 Per-Layer Embeddings (hidden_size_per_layer_input != 0) are not implemented in "
                "VeOmni yet; the 26B-A4B config sets this to 0."
            )

        self.embed_tokens = Gemma4TextScaledWordEmbedding(
            config.vocab_size, config.hidden_size, self.padding_idx, embed_scale=config.hidden_size**0.5
        )
        self.layers = nn.ModuleList(
            [Gemma4TextDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Gemma4RMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.rotary_emb = Gemma4TextRotaryEmbedding(config)
        self.gradient_checkpointing = False

        self.hidden_size_per_layer_input = config.hidden_size_per_layer_input

        self.post_init()

    def get_parallel_plan(self):
        from .parallel_plan import get_parallel_plan

        return get_parallel_plan(text_module_prefix="")

    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if self.hidden_size_per_layer_input:
            raise NotImplementedError(
                "Gemma 4 Per-Layer Embeddings (hidden_size_per_layer_input != 0) are not implemented in "
                "VeOmni yet; the 26B-A4B config sets this to 0."
            )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
        if cu_seq_lens_q is not None and (use_cache or cache is not None):
            raise ValueError("Packed Gemma 4 attention does not support past_key_values.")
        if use_cache is None:
            use_cache = self.config.use_cache and not self.training and cu_seq_lens_q is None
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            # Masks must follow this instance's resolved attention impl.
            for layer in self.layers[: self.config.num_hidden_layers]:
                handle = getattr(getattr(layer, "self_attn", None), "veomni_attn", None)
                if handle is not None:
                    attn_impl = handle.impl
                    break
            else:
                attn_impl = self.config.ops_config.attn_implementation
            causal_mask_mapping = create_gemma4_masks(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=cache,
                position_ids=position_ids,
                cu_seq_lens_q=cu_seq_lens_q,
                attention_impl=attn_impl,
                packed_sequence_slices=kwargs.get("packed_sequence_slices"),
            )

        hidden_states = inputs_embeds
        position_embeddings = {}
        for layer_type in set(self.config.layer_types):
            position_embeddings[layer_type] = self.rotary_emb(hidden_states, position_ids, layer_type)

        shared_kv_states = kwargs.pop("shared_kv_states", None)
        if shared_kv_states is None:
            shared_kv_states = {}

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer(
                hidden_states,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings[self.config.layer_types[i]],
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=cache,
        )


# ======================================================================
# [MODIFIED CLASS] Gemma4ForCausalLM
# Methods patched: __init__, forward
# ======================================================================


_VISION_PREFIXES = ("model.vision_tower.", "model.embed_vision.")


class _Gemma4TextCheckpoint:
    """Discard the two vision subtrees before reading them from multimodal shards."""

    def __init__(self, model):
        self.model = model
        self.seen = set()
        self.loaded = set()

    def can_handle(self, name: str) -> bool:
        # Streaming loaders inspect keys more than once, including EP tensors
        # that never pass through convert() on an individual rank.
        self.seen.add(name)
        return name.startswith(_VISION_PREFIXES)

    def should_skip_without_loading(self, name: str) -> bool:
        return name.startswith(_VISION_PREFIXES)

    def can_handle_tensor(self, name: str, tensor: torch.Tensor) -> bool:
        # EP streaming supplies local slices; the parallel loader validates those.
        spec = getattr(self.model, "_fqn2spec_info", {}).get(name)
        return name in self.model._text_shapes and (spec is None or not spec.placement.is_shard())

    def convert(self, name: str, tensor: torch.Tensor) -> ConvertedCheckpointTensor | None:
        if name.startswith(_VISION_PREFIXES):
            return None
        if name in self.loaded:
            raise ValueError(f"Duplicate Gemma4 text weight: {name}")
        self.loaded.add(name)
        # copy_ would silently broadcast singleton dimensions into the target.
        expected = self.model._text_shapes[name]
        if tensor.shape != expected:
            raise ValueError(f"Gemma4 shape mismatch for {name}: expected {expected}, got {tensor.shape}")
        return ConvertedCheckpointTensor(name, tensor)

    def finalize(self) -> list[ConvertedCheckpointTensor]:
        # Catch incomplete source shards before the generic loader initializes
        # missing parameters. Native text-only checkpoints keep their own policy.
        if any(key.startswith(_VISION_PREFIXES) for key in self.seen):
            self.model._check_text_keys({key for key in self.seen if not key.startswith(_VISION_PREFIXES)})
        return []


@auto_docstring
class Gemma4ForCausalLM(Gemma4PreTrainedModel, GenerationMixin):
    _checkpoint_conversion_mapping = {r"^model\.language_model\.": "model."}
    _create_checkpoint_tensor_converter = staticmethod(_Gemma4TextCheckpoint)
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}
    config: Gemma4TextConfig

    def __init__(self, config: Gemma4TextConfig):
        super().__init__(config)
        self.model = Gemma4TextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        impl = config.ops_config.cross_entropy_loss_implementation
        self.veomni_ce = VeomniOp("cross_entropy_loss", "standard", impl)
        self.loss_function = partial(ForCausalLMLoss, op=self.veomni_ce)
        # Resolve through the handle: an unset config value falls back to
        # OP_REGISTRY.default_impl, which is ``chunk_loss`` on NPU.
        self._check_softcap_cross_entropy(getattr(self.veomni_ce, "impl", None))
        self.post_init()

        # Capture shapes before FSDP or LoRA wraps the model. Include persistent
        # layer_scalar buffers, excluding config-derived RoPE tables.
        self._text_shapes = {k: v.shape for k, v in self.state_dict().items()}

    def _check_text_keys(self, keys: set[str]) -> None:
        missing = self._text_shapes.keys() - keys
        if self.config.tie_word_embeddings:
            missing = missing - {"lm_head.weight"}
        unexpected = keys - self._text_shapes.keys()
        if missing or unexpected:
            raise ValueError(
                f"Invalid Gemma4 text weights: missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )

    @staticmethod
    def _convert_fqn_to_index_mapping(fqn_to_index_mapping: dict[str, int], model) -> dict[str, int]:
        """Preserve original shard numbers when exporting the text-only HF index."""
        if not any(k.startswith(("model.language_model.", *_VISION_PREFIXES)) for k in fqn_to_index_mapping):
            return fqn_to_index_mapping
        text = {k: v for k, v in fqn_to_index_mapping.items() if not k.startswith(_VISION_PREFIXES)}
        mapped = rename_checkpoint_keys(text, model)
        if len(mapped) != len(text):
            raise ValueError("Duplicate Gemma4 text keys after checkpoint prefix conversion.")
        model._check_text_keys(set(mapped))
        return mapped

    @staticmethod
    def _softcap_log_probs(logits, labels, *, shift_labels=None, ignore_index=-100, temperature=1.0, **kwargs):
        """Use the capped distribution for DPO, preserving causal and SP label alignment."""
        if any(
            kwargs.get(k) is not None
            for k in ("teacher_topk_ids", "teacher_topk_log_probs", "logits_bias", "logits_bias_weight")
        ):
            raise NotImplementedError(
                "Gemma4 softcapped log-probabilities do not support distillation or logits bias."
            )
        logits, targets, _, pad = _prepare_causal_chunk_inputs(
            logits, labels, shift_labels, sp_enabled=get_parallel_state().sp_enabled
        )
        logits = logits.float()
        if temperature != 1.0:
            logits = logits / temperature
        log_probs = _per_token_log_probs_from_logits(logits, targets, ignore_index, impl="eager")
        entropy = _per_token_entropy_from_logits(logits).masked_fill(targets == ignore_index, 0)
        log_probs, entropy = _pad_causal_chunk_outputs((log_probs, entropy), needs_trailing_pad=pad)
        return FusedLinearAuxOutput(log_probs=log_probs, entropy=entropy)

    def _check_softcap_cross_entropy(self, impl: str | None) -> None:
        """Reject CE backends that cannot consume already-softcapped logits.

        ``final_logit_softcapping`` is a nonlinear function of the LM-head
        output, so the loss must see materialized logits. ``chunk_loss`` and
        ``liger_kernel`` only accept the fused-linear path (hidden states plus
        the LM-head weight) and have no logits path, so they would fail inside
        the kernel with a message that names neither the model nor the
        softcap. Fail at construction instead. ``chunk_loss`` is the NPU
        default, so a checkpoint with softcapping must select ``eager``
        explicitly (``configs/text/gemma4.yaml`` does).
        """
        if self.config.final_logit_softcapping is None:
            return
        if impl in ("chunk_loss", "liger_kernel"):
            raise ValueError(
                f"Gemma4 sets final_logit_softcapping={self.config.final_logit_softcapping}, so cross-entropy "
                f"must consume materialized logits, but cross_entropy_loss/standard/{impl} requires the "
                "fused-linear path (hidden_states + lm_head weight) and rejects logits. Set "
                "model.ops_implementation.cross_entropy_loss_implementation: eager for this checkpoint."
            )

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep

        loss = None
        logits = None
        fused_linear_aux = None
        if labels is not None:
            if self.config.final_logit_softcapping is not None:
                logits = self.lm_head(hidden_states)
                logits = logits / self.config.final_logit_softcapping
                logits = torch.tanh(logits)
                logits = logits * self.config.final_logit_softcapping
                if kwargs.get("return_log_probs", False):
                    fused_linear_aux = self._softcap_log_probs(logits, labels, **kwargs)
                    logits = None
                else:
                    loss, _, _ = self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs)
            else:
                loss, logits, fused_linear_aux = self.loss_function(
                    logits=None,
                    labels=labels,
                    vocab_size=self.vocab_size,
                    hidden_states=hidden_states,
                    weights=self.lm_head.weight,
                    **kwargs,
                )
        else:
            logits = self.lm_head(hidden_states[:, slice_indices, :])
            if self.config.final_logit_softcapping is not None:
                logits = logits / self.config.final_logit_softcapping
                logits = torch.tanh(logits)
                logits = logits * self.config.final_logit_softcapping

        return Gemma4CausalLMOutputWithLogProbs(
            loss=loss,
            logits=logits,
            fused_linear_aux=fused_linear_aux,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def get_position_id_func(self):
        return get_gemma4_position_ids

    def get_parallel_plan(self):
        from .parallel_plan import get_parallel_plan as _get_parallel_plan

        return _get_parallel_plan(text_module_prefix="model")


__all__ = [
    "Gemma4PreTrainedModel",
    "Gemma4TextModel",
    "Gemma4ForCausalLM",
]
