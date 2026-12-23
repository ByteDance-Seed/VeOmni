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

"""Gemma 4 text and image/video modeling that calls local ``VeomniOp`` handles.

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

The 26B-A4B checkpoint uses a vision tower and no audio or PLE.

Not ported: Hugging Face's ``_maybe_slice_kv_shared_inputs`` drops the
unselected prompt positions for ``logits_to_keep`` once the stack reaches the
first ``reuse`` layer. Skipping that optimization cannot change results -- the
shared layers still see the full sequence -- so this port always keeps the full
length and is only slower for that (unused by 26B-A4B, whose
``num_kv_shared_layers`` is 0).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property, partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import initialization as init
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import (
    create_bidirectional_mask,
    create_masks_for_generate,
)
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, BaseModelOutputWithPooling, CausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.models.gemma4.configuration_gemma4 import Gemma4AudioConfig, Gemma4TextConfig, Gemma4VisionConfig
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, auto_docstring, can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import maybe_autocast, merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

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

from .configuration_gemma4 import Gemma4Config


_SHARED_KV_IGNORED_MODULES = ("k_proj", "v_proj", "k_norm", "v_norm")


def _gemma4_text_layers(model):
    text_model = getattr(model, "model", model)
    layers = getattr(text_model, "layers", None)
    if layers is None:
        layers = getattr(getattr(text_model, "language_model", None), "layers", ())
    return layers


def _is_ignored_shared_kv_key(name: str, layers) -> bool:
    """Whether ``name`` is a redundant k/v tensor for a KV-sharing reuse layer."""
    parts = name.split(".")
    if len(parts) < 5 or parts[0] != "model":
        return False
    offset = 2 if len(parts) > 1 and parts[1] == "language_model" else 1
    if len(parts) <= offset + 3:
        return False
    if parts[offset] != "layers" or parts[offset + 2] != "self_attn":
        return False
    layer_idx = parts[offset + 1]
    if not layer_idx.isdigit():
        return False
    idx = int(layer_idx)
    if idx >= len(layers):
        return False
    self_attn = getattr(layers[idx], "self_attn", None)
    return bool(getattr(self_attn, "is_kv_shared_layer", False)) and parts[offset + 3] in _SHARED_KV_IGNORED_MODULES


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
        "position_ids": position_ids,
    }

    if cu_seq_lens_q is None:
        previous_impl = config._attn_implementation
        config._attn_implementation = attention_impl
        try:
            return create_masks_for_generate(**mask_kwargs, cache=past_key_values)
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

    batch_size, seq_length = inputs_embeds.shape[0], inputs_embeds.shape[1]
    shared_layout = False
    if batch_size > 1 and cu_seq_lens_q.numel() > 2:
        if packed_sequence_slices:
            shared_layout = len(packed_sequence_slices) > 1 and packed_sequence_slices[-1][1] == seq_length
        else:
            shared_layout = int(cu_seq_lens_q[-1].item()) == seq_length
    if shared_layout:
        # Shared per-row packed boundaries: flatten them so 2D-mask paths keep sample isolation.
        lengths = (cu_seq_lens_q[1:] - cu_seq_lens_q[:-1]).repeat(batch_size)
        cu_seq_lens_q = torch.cat([cu_seq_lens_q.new_zeros(1), lengths.cumsum(0)])

    packed_mask_kwargs = {
        **mask_kwargs,
        "past_key_values": past_key_values,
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
class Gemma4TextModelOutputWithPast(BaseModelOutputWithPast):
    r"""
    shared_kv_states (`dict`, *optional*):
        Per layer type ``(key_states, value_states)`` pairs produced by the
        layers that store full-length KV for later reuse.
    """

    shared_kv_states: dict | None = None


@dataclass
class Gemma4CausalLMOutputWithLogProbs(FusedLinearAuxOutputMixin, Gemma4CausalLMOutputWithPast):
    r"""
    fused_linear_aux (`FusedLinearAuxOutput`, *optional*):
        Per-token tensors produced by the fused-linear loss path. This is
        ``None`` on the plain loss path.
    """


@auto_docstring
@dataclass
class Gemma4AudioModelOutput(BaseModelOutputWithPooling):
    r"""
    attention_mask (`torch.BoolTensor`, *optional*):
        A torch.BoolTensor of shape `(batch_size, num_frames)`. True for valid positions, False for padding.
    """

    attention_mask: torch.BoolTensor | None = None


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

        hidden_states = hidden_states * self.layer_scalar.to(hidden_states.dtype)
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
        if getattr(self.config.get_text_config(), "num_kv_shared_layers", 0):
            activation_checkpointing_kwargs = dict(activation_checkpointing_kwargs or {})
            if activation_checkpointing_kwargs.get("use_reentrant", False):
                raise ValueError("Gemma4 shared KV requires non-reentrant activation checkpointing.")
            activation_checkpointing_kwargs["use_reentrant"] = False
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
            std = self.config.get_text_config().initializer_range
            init.normal_(module.gate_up_proj, mean=0.0, std=std)
            init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, Gemma4TextDecoderLayer):
            init.ones_(module.layer_scalar)
        elif isinstance(module, Gemma4VisionPatchEmbedder):
            init.ones_(module.position_embedding_table)
        elif isinstance(module, Gemma4ClippableLinear) and module.use_clipped_linears:
            for prefix in ("input", "output"):
                init.constant_(getattr(module, prefix + "_min"), -float("inf"))
                init.constant_(getattr(module, prefix + "_max"), float("inf"))
        elif isinstance(module, Gemma4AudioRelPositionalEncoding):
            min_timescale = 1.0
            max_timescale = 10000.0
            num_timescales = module.hidden_size // 2
            log_timescale_increment = math.log(max_timescale / min_timescale) / max(num_timescales - 1, 1)
            inv_timescales = min_timescale * torch.exp(torch.arange(num_timescales) * -log_timescale_increment)
            init.copy_(module.inv_timescales, inv_timescales.unsqueeze(0).unsqueeze(0))
        elif isinstance(module, Gemma4AudioAttention):
            init.constant_(module.softcap, module.attention_logits_soft_cap)
            init.zeros_(module.per_dim_scale)
        elif isinstance(module, Gemma4VisionModel) and module.config.standardize:
            init.zeros_(module.std_bias)
            init.ones_(module.std_scale)


# ======================================================================
# [MODIFIED CLASS] Gemma4TextModel
# Methods patched: __init__, forward
# ======================================================================


@auto_docstring
class Gemma4TextModel(Gemma4PreTrainedModel):
    _can_record_outputs = {
        "router_logits": OutputRecorder(Gemma4TextRouter, index=0),
        "hidden_states": Gemma4TextDecoderLayer,
        "attentions": Gemma4TextAttention,
    }
    config: Gemma4TextConfig

    def __init__(self, config: Gemma4TextConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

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
        if self.hidden_size_per_layer_input:
            self.embed_tokens_per_layer = Gemma4TextScaledWordEmbedding(
                config.vocab_size_per_layer_input,
                config.num_hidden_layers * config.hidden_size_per_layer_input,
                self.padding_idx,
                embed_scale=config.hidden_size_per_layer_input**0.5,
            )
            self.per_layer_input_scale = 2.0**-0.5
            self.per_layer_model_projection = nn.Linear(
                config.hidden_size,
                config.num_hidden_layers * config.hidden_size_per_layer_input,
                bias=False,
            )
            self.per_layer_model_projection_scale = config.hidden_size**-0.5
            self.per_layer_projection_norm = Gemma4RMSNorm(
                config.hidden_size_per_layer_input, eps=config.rms_norm_eps, config=config
            )

        self._keys_to_ignore_on_load_unexpected = [
            f"layers.{i}.self_attn.{module}"
            for i, layer in enumerate(self.layers)
            if layer.self_attn.is_kv_shared_layer
            for module in _SHARED_KV_IGNORED_MODULES
        ]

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
        per_layer_inputs: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Gemma4TextModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if input_ids is not None and per_layer_inputs is not None:
            raise ValueError("Provide input_ids or precomputed per_layer_inputs, not both.")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if self.hidden_size_per_layer_input:
            if per_layer_inputs is None:
                if input_ids is None:
                    raise ValueError("Gemma 4 PLE requires per_layer_inputs when using inputs_embeds.")
                per_layer_inputs = self.get_per_layer_inputs(input_ids)
            per_layer_inputs = self.project_per_layer_inputs(inputs_embeds, per_layer_inputs)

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
                per_layer_input=per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings[self.config.layer_types[i]],
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)

        return Gemma4TextModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=cache,
            shared_kv_states=shared_kv_states if kwargs.get("return_shared_kv_states", False) else None,
        )

    def get_per_layer_inputs(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Look up token-identity embeddings before replacing media token inputs."""
        return self.embed_tokens_per_layer(input_ids).reshape(
            *input_ids.shape, self.config.num_hidden_layers, self.hidden_size_per_layer_input
        )

    def project_per_layer_inputs(
        self,
        inputs_embeds: torch.Tensor,
        per_layer_inputs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the context-aware component of PLE and combine with token-identity.

        Projects `inputs_embeds` through `per_layer_model_projection` (Linear), scales by
        `1/sqrt(hidden_size)`, reshapes to `[batch, seq, num_layers, ple_dim]`, and normalizes
        with `per_layer_projection_norm` (RMSNorm).

        If `per_layer_inputs` (the token-identity component from `get_per_layer_inputs()`)
        is provided, combines both: `(context_projection + token_identity) * (1/sqrt(2))`.
        If `per_layer_inputs` is None (e.g. for multimodal inputs where input_ids are not
        available), returns just the context projection.
        """
        if not self.hidden_size_per_layer_input:
            raise RuntimeError(
                "Attempting to call project_per_layer_inputs() from a model initialized with a config that does not"
                f" support per-layer embeddings. {self.config}"
            )

        expected_shape = (*inputs_embeds.shape[:-1], self.config.num_hidden_layers, self.hidden_size_per_layer_input)
        if per_layer_inputs is not None and per_layer_inputs.shape != expected_shape:
            raise ValueError(f"Gemma 4 per_layer_inputs must have shape {expected_shape}.")

        per_layer_projection = self.per_layer_model_projection(inputs_embeds) * self.per_layer_model_projection_scale
        per_layer_projection = per_layer_projection.reshape(
            *inputs_embeds.shape[:-1],
            self.config.num_hidden_layers,
            self.hidden_size_per_layer_input,
        )
        per_layer_projection = self.per_layer_projection_norm(per_layer_projection)

        if per_layer_inputs is None:
            return per_layer_projection

        return (per_layer_projection + per_layer_inputs) * self.per_layer_input_scale


# ======================================================================
# [MODIFIED CLASS] Gemma4ForCausalLM
# Methods patched: __init__, forward
# ======================================================================


_MEDIA_PREFIXES = ("model.vision_tower.", "model.embed_vision.", "model.audio_tower.", "model.embed_audio.")


def _is_removed_decoder_layer(name: str, num_hidden_layers: int) -> bool:
    """Whether ``name`` belongs to a decoder layer dropped by a depth override."""
    for prefix in ("model.language_model.layers.", "model.layers.", "layers."):
        if name.startswith(prefix):
            index, sep, _ = name[len(prefix) :].partition(".")
            if sep and index.isdigit():
                return int(index) >= num_hidden_layers
    return False


class _Gemma4TextCheckpoint:
    """Discard the media subtrees before reading them from multimodal shards."""

    def __init__(self, model):
        self.model = model
        self.seen = set()
        self.loaded = set()
        self.num_hidden_layers = model.config.num_hidden_layers
        self.layers = _gemma4_text_layers(model)

    def _is_removed_layer(self, name: str) -> bool:
        return _is_removed_decoder_layer(name, self.num_hidden_layers)

    def _is_skipped(self, name: str) -> bool:
        return (
            name.startswith(_MEDIA_PREFIXES)
            or self._is_removed_layer(name)
            or _is_ignored_shared_kv_key(name, self.layers)
        )

    def can_handle(self, name: str) -> bool:
        # Streaming loaders inspect keys more than once, including EP tensors
        # that never pass through convert() on an individual rank.
        self.seen.add(name)
        return self._is_skipped(name)

    def should_skip_without_loading(self, name: str) -> bool:
        return self._is_skipped(name)

    def can_handle_tensor(self, name: str, tensor: torch.Tensor) -> bool:
        # EP streaming supplies local slices; the parallel loader validates those.
        spec = getattr(self.model, "_fqn2spec_info", {}).get(name)
        return name in self.model._text_shapes and (spec is None or not spec.placement.is_shard())

    def validate_full_tensor(self, name: str, tensor: torch.Tensor) -> None:
        # Whole-tensor loaders validate before ExtraParallel slicing can broadcast
        # a mismatched trailing dimension into the local parameter.
        if self._is_skipped(name) or name not in self.model._text_shapes:
            return
        expected = self.model._text_shapes[name]
        if tensor.shape != expected:
            raise ValueError(f"Gemma4 shape mismatch for {name}: expected {expected}, got {tensor.shape}")

    def convert(self, name: str, tensor: torch.Tensor) -> ConvertedCheckpointTensor | None:
        if self._is_skipped(name):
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
        seen_text = {key for key in self.seen if not key.startswith(_MEDIA_PREFIXES)}
        kept = {key for key in seen_text if not self._is_removed_layer(key)}
        if (
            getattr(self.model.config, "_from_composite_checkpoint", False)
            or len(kept) != len(seen_text)
            or any(key.startswith(_MEDIA_PREFIXES) for key in self.seen)
        ):
            self.model._check_text_keys(kept)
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
        layers = _gemma4_text_layers(self)
        keys = {key for key in keys if not _is_ignored_shared_kv_key(key, layers)}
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
        num_hidden_layers = model.config.num_hidden_layers
        layers = _gemma4_text_layers(model)
        if not any(k.startswith(("model.language_model.", *_MEDIA_PREFIXES)) for k in fqn_to_index_mapping):
            kept = {
                key: index
                for key, index in fqn_to_index_mapping.items()
                if not _is_removed_decoder_layer(key, num_hidden_layers) and not _is_ignored_shared_kv_key(key, layers)
            }
            if len(kept) != len(fqn_to_index_mapping):
                model._check_text_keys(set(kept))
                return kept
            return fqn_to_index_mapping
        text = {k: v for k, v in fqn_to_index_mapping.items() if not k.startswith(_MEDIA_PREFIXES)}
        mapped = rename_checkpoint_keys(text, model)
        if len(mapped) != len(text):
            raise ValueError("Duplicate Gemma4 text keys after checkpoint prefix conversion.")
        kept = {
            key: index
            for key, index in mapped.items()
            if not _is_removed_decoder_layer(key, num_hidden_layers) and not _is_ignored_shared_kv_key(key, layers)
        }
        model._check_text_keys(set(kept))
        return kept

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
        per_layer_inputs: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        per_layer_inputs (`torch.Tensor`, *optional*):
            Token-identity PLE of shape `(batch, sequence, layers, ple_width)` for an `inputs_embeds` call.
        """
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            per_layer_inputs=per_layer_inputs,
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
            shared_kv_states=outputs.shared_kv_states,
            router_logits=getattr(outputs, "router_logits", None),
        )

    def prepare_inputs_for_generation(
        self, input_ids, use_cache=True, is_first_iteration=False, inputs_embeds=None, **kwargs
    ):
        inputs = super().prepare_inputs_for_generation(
            input_ids,
            use_cache=use_cache,
            is_first_iteration=is_first_iteration,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        if use_cache and not is_first_iteration:
            inputs.pop("per_layer_inputs", None)
        return inputs

    def get_position_id_func(self):
        return get_gemma4_position_ids

    def get_parallel_plan(self):
        from .parallel_plan import get_parallel_plan as _get_parallel_plan

        return _get_parallel_plan(text_module_prefix="model")


# Vision encoder and projector adapted from Transformers 5.24.1.
class Gemma4ClippableLinear(nn.Module):
    def __init__(
        self,
        config: Gemma4VisionConfig,
        in_features: int,
        out_features: int,
    ) -> None:
        super().__init__()
        self.use_clipped_linears = config.use_clipped_linears
        self.linear = nn.Linear(in_features, out_features, bias=False)

        if self.use_clipped_linears:
            self.input_min = nn.Buffer(torch.tensor(-float("inf")))
            self.input_max = nn.Buffer(torch.tensor(float("inf")))
            self.output_min = nn.Buffer(torch.tensor(-float("inf")))
            self.output_max = nn.Buffer(torch.tensor(float("inf")))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.use_clipped_linears:
            hidden_states = torch.clamp(hidden_states, self.input_min, self.input_max)

        hidden_states = self.linear(hidden_states)

        if self.use_clipped_linears:
            hidden_states = torch.clamp(hidden_states, self.output_min, self.output_max)

        return hidden_states


class Gemma4AudioRelPositionalEncoding(nn.Module):
    """Sinusoidal relative positional encoding for the audio encoder.

    Produces position embeddings of shape [1, context_size // 2 + 1, hidden_size] with
    concatenated [sin..., cos...] layout matching the original Gemma4 convention.
    """

    inv_timescales: torch.Tensor

    def __init__(self, config: Gemma4AudioConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.context_size = (
            config.attention_chunk_size + config.attention_context_left - 1 + config.attention_context_right
        )
        min_timescale = 1.0
        max_timescale = 10000.0
        num_timescales = self.hidden_size // 2
        log_timescale_increment = math.log(max_timescale / min_timescale) / max(num_timescales - 1, 1)
        inv_timescales = min_timescale * torch.exp(torch.arange(num_timescales) * -log_timescale_increment)
        self.inv_timescales = nn.Buffer(inv_timescales.unsqueeze(0).unsqueeze(0), persistent=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        position_ids = torch.arange(self.context_size // 2, -1, -1, device=hidden_states.device)
        position_ids = position_ids[..., None]
        scaled_time = position_ids * self.inv_timescales.to(device=hidden_states.device)
        pos_embed = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=-1)
        return pos_embed.to(dtype=hidden_states.dtype)


class Gemma4AudioAttention(nn.Module):
    """Chunked local attention with relative position bias"""

    def __init__(self, config: Gemma4AudioConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.attention_logits_soft_cap = config.attention_logit_cap
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_heads = config.num_attention_heads

        self.q_scale = (self.head_dim**-0.5) / math.log(2)
        self.k_scale = math.log(1 + math.e) / math.log(2)

        self.chunk_size = config.attention_chunk_size
        self.max_past_horizon = config.attention_context_left - 1
        self.max_future_horizon = config.attention_context_right
        self.context_size = self.chunk_size + self.max_past_horizon + self.max_future_horizon

        self.q_proj = Gemma4ClippableLinear(config, config.hidden_size, self.num_heads * self.head_dim)
        self.k_proj = Gemma4ClippableLinear(config, config.hidden_size, self.num_heads * self.head_dim)
        self.v_proj = Gemma4ClippableLinear(config, config.hidden_size, self.num_heads * self.head_dim)
        self.post = Gemma4ClippableLinear(config, config.hidden_size, config.hidden_size)

        self.relative_k_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.per_dim_scale = nn.Parameter(torch.zeros(self.head_dim))

        self.softcap = nn.Buffer(torch.tensor(self.attention_logits_soft_cap), persistent=False)

    def _convert_to_block(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Splits a `(batch_size, seq_len, num_heads, head_dim)` tensor into non-overlapping blocks of `chunk_size` along the sequence dim."""
        batch_size, seq_len, num_heads, head_dim = hidden_states.shape
        num_blocks = (seq_len + self.chunk_size - 1) // self.chunk_size
        pad = num_blocks * self.chunk_size - seq_len
        hidden_states = F.pad(hidden_states, (0, 0, 0, 0, 0, pad))
        return hidden_states.reshape(batch_size, num_blocks, self.chunk_size, num_heads, head_dim).contiguous()

    def _extract_block_context(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Extracts overlapping context windows of `context_size` for every block, strided by `chunk_size`."""
        batch_size, seq_len, num_heads, head_dim = hidden_states.shape
        hidden_states = F.pad(
            hidden_states, (0, 0, 0, 0, self.max_past_horizon, self.max_future_horizon + self.chunk_size - 1)
        )
        hidden_states = hidden_states.unfold(1, self.context_size, self.chunk_size)
        hidden_states = torch.movedim(hidden_states, -1, 2)
        return hidden_states.contiguous()

    def _rel_shift(self, x: torch.Tensor) -> torch.Tensor:
        """Relative position shift for blocked attention. See appendix B of https://huggingface.co/papers/1901.02860."""
        batch_size, num_heads, num_blocks, block_size, position_length = x.shape
        context_size = self.context_size
        x = F.pad(x, (0, context_size + 1 - position_length))
        x = x.view(batch_size, num_heads, num_blocks, block_size * (context_size + 1))
        x = x[..., : block_size * context_size]
        return x.view(batch_size, num_heads, num_blocks, block_size, context_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None]:
        batch_size, seq_length, _ = hidden_states.shape
        hidden_shape = (batch_size, seq_length, self.num_heads, self.head_dim)

        query_states = self.q_proj(hidden_states).float().view(hidden_shape)
        key_states = self.k_proj(hidden_states).float().view(hidden_shape)
        value_states = self.v_proj(hidden_states).float().view(hidden_shape)

        query_states = query_states * self.q_scale * F.softplus(self.per_dim_scale)
        key_states = key_states * self.k_scale

        query_states = self._convert_to_block(query_states)
        key_states = self._extract_block_context(key_states)
        value_states = self._extract_block_context(value_states)
        num_blocks = query_states.shape[1]

        relative_key_states = self.relative_k_proj(position_embeddings)
        relative_key_states = relative_key_states.view(-1, self.num_heads, self.head_dim)
        relative_key_states = relative_key_states.to(dtype=query_states.dtype)

        queries = query_states.permute(0, 3, 1, 2, 4)
        matrix_ac = queries @ key_states.permute(0, 3, 1, 4, 2)

        queries_flat = queries.reshape(batch_size, self.num_heads, -1, self.head_dim)
        matrix_bd = queries_flat @ relative_key_states.permute(1, 2, 0)
        matrix_bd = matrix_bd.reshape(batch_size, self.num_heads, num_blocks, self.chunk_size, -1)
        matrix_bd = self._rel_shift(matrix_bd)

        attn_weights = matrix_ac + matrix_bd
        attn_weights = attn_weights / self.softcap
        attn_weights = torch.tanh(attn_weights)
        attn_weights = attn_weights * self.softcap

        if attention_mask is not None:
            attn_weights = attn_weights.masked_fill(attention_mask != 0, self.config.attention_invalid_logits_value)

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(value_states.dtype)
        attn_output = attn_weights @ value_states.permute(0, 3, 1, 2, 4)
        attn_output = attn_output.permute(0, 2, 3, 1, 4).reshape(batch_size, num_blocks * self.chunk_size, -1)
        attn_output = attn_output[:, :seq_length].contiguous()
        attn_output = self.post(attn_output.to(hidden_states.dtype))

        return attn_output, attn_weights


class Gemma4AudioSubSampleConvProjectionLayer(nn.Module):
    def __init__(self, in_channels, out_channels, norm_eps):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=1,
            bias=False,
        )
        self.norm = nn.LayerNorm(out_channels, eps=norm_eps, elementwise_affine=True, bias=False)
        self.act = nn.ReLU()

    def forward(self, hidden_states: torch.Tensor, mask: torch.Tensor | None = None):
        if mask is not None:
            mask = mask.to(device=hidden_states.device)
            hidden_states = hidden_states * mask[:, None, :, None]

        hidden_states = self.conv(hidden_states.to(self.conv.weight.dtype))
        hidden_states = self.act(self.norm(hidden_states.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous())

        if mask is not None:
            mask = mask[:, ::2]

        return hidden_states, mask


class Gemma4AudioSubSampleConvProjection(nn.Module):
    def __init__(self, config: Gemma4AudioConfig):
        super().__init__()
        self.layer0 = Gemma4AudioSubSampleConvProjectionLayer(
            in_channels=1,
            out_channels=config.subsampling_conv_channels[0],
            norm_eps=config.rms_norm_eps,
        )
        self.layer1 = Gemma4AudioSubSampleConvProjectionLayer(
            in_channels=config.subsampling_conv_channels[0],
            out_channels=config.subsampling_conv_channels[1],
            norm_eps=config.rms_norm_eps,
        )
        proj_input_dim = (config.subsampling_conv_channels[0] // 4) * config.subsampling_conv_channels[1]
        self.input_proj_linear = nn.Linear(proj_input_dim, config.hidden_size, bias=False)

    def forward(
        self,
        input_features: torch.Tensor,
        input_features_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states = input_features.unsqueeze(1)
        hidden_states, mask = self.layer0(hidden_states, input_features_mask)
        hidden_states, mask = self.layer1(hidden_states, mask)

        batch_size, _, seq_len, _ = hidden_states.shape
        hidden_states = hidden_states.permute(0, 2, 3, 1).contiguous().reshape(batch_size, seq_len, -1)
        return self.input_proj_linear(hidden_states), mask


class Gemma4AudioFeedForward(nn.Module):
    def __init__(self, config: Gemma4AudioConfig):
        super().__init__()
        self.config = config

        self.ffw_layer_1 = Gemma4ClippableLinear(config, config.hidden_size, config.hidden_size * 4)
        self.ffw_layer_2 = Gemma4ClippableLinear(config, config.hidden_size * 4, config.hidden_size)

        self.pre_layer_norm = Gemma4RMSNorm(config.hidden_size)
        self.post_layer_norm = Gemma4RMSNorm(config.hidden_size)
        self.act_fn = ACT2FN[config.hidden_act]

        self.gradient_clipping = config.gradient_clipping
        self.post_layer_scale = config.residual_weight

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # This is needed to avoid any underflow/overflow issues when clipping
        gradient_clipping = min(self.gradient_clipping, torch.finfo(hidden_states.dtype).max)

        residual = hidden_states
        hidden_states = torch.clamp(hidden_states, -gradient_clipping, gradient_clipping)
        hidden_states = self.pre_layer_norm(hidden_states)

        hidden_states = self.ffw_layer_1(hidden_states)
        hidden_states = self.act_fn(hidden_states)
        hidden_states = self.ffw_layer_2(hidden_states)

        hidden_states = torch.clamp(hidden_states, -gradient_clipping, gradient_clipping)
        hidden_states = self.post_layer_norm(hidden_states)
        hidden_states *= self.post_layer_scale
        hidden_states += residual

        return hidden_states


class Gemma4AudioCausalConv1d(nn.Conv1d):
    # def __init__(
    #     self,
    #     in_channels: int,
    #     out_channels: int,
    #     kernel_size: int,
    #     # cache_key: str,
    #     stride: int = 1,
    #     dilation: int = 1,
    #     bias: bool = True,
    # ):
    #     super().__init__(in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, bias=bias)
    # self.cache_key = cache_key

    @cached_property
    def left_pad(self):
        effective_kernel_size = (self.kernel_size[0] - 1) * self.dilation[0] + 1
        return effective_kernel_size - self.stride[0]

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        # if padding_cache is not None:
        #     x = padding_cache.update(x, self.cache_key, self)
        # else:
        #     x = nn.functional.pad(x, (self.left_pad, 0))
        x = nn.functional.pad(x, (self.left_pad, 0))

        return super().forward(x)


class Gemma4AudioLightConv1d(nn.Module):
    def __init__(self, config: Gemma4AudioConfig):
        super().__init__()
        self.config = config

        self.linear_start = Gemma4ClippableLinear(config, config.hidden_size, config.hidden_size * 2)
        self.linear_end = Gemma4ClippableLinear(config, config.hidden_size, config.hidden_size)
        self.depthwise_conv1d = Gemma4AudioCausalConv1d(
            in_channels=config.hidden_size,
            out_channels=config.hidden_size,
            kernel_size=config.conv_kernel_size,
            groups=config.hidden_size,
            bias=False,
        )

        self.pre_layer_norm = Gemma4RMSNorm(config.hidden_size, eps=config.rms_norm_eps, with_scale=True)
        self.conv_norm = Gemma4RMSNorm(config.hidden_size, eps=config.rms_norm_eps, with_scale=True)
        self.act_fn = ACT2FN[config.hidden_act]

        self.gradient_clipping = config.gradient_clipping

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states

        hidden_states = self.pre_layer_norm(hidden_states)
        hidden_states = self.linear_start(hidden_states)
        hidden_states = nn.functional.glu(hidden_states, dim=-1)

        hidden_states = self.depthwise_conv1d(hidden_states.transpose(1, 2)).transpose(1, 2)

        # This is needed to avoid any underflow/overflow issues when clipping
        gradient_clipping = min(self.gradient_clipping, torch.finfo(hidden_states.dtype).max)
        hidden_states = torch.clamp(hidden_states, -gradient_clipping, gradient_clipping)
        hidden_states = self.conv_norm(hidden_states)

        hidden_states = self.act_fn(hidden_states)
        hidden_states = self.linear_end(hidden_states)
        hidden_states += residual
        return hidden_states


class Gemma4AudioLayer(nn.Module):
    def __init__(self, config: Gemma4AudioConfig, layer_idx: int):
        super().__init__()
        self.config = config

        self.feed_forward1 = Gemma4AudioFeedForward(config)
        self.feed_forward2 = Gemma4AudioFeedForward(config)
        self.self_attn = Gemma4AudioAttention(config, layer_idx)
        self.lconv1d = Gemma4AudioLightConv1d(config)

        self.norm_pre_attn = Gemma4RMSNorm(config.hidden_size)
        self.norm_post_attn = Gemma4RMSNorm(config.hidden_size)
        self.norm_out = Gemma4RMSNorm(config.hidden_size)

        self.gradient_clipping = config.gradient_clipping

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.BoolTensor | None,
        position_embeddings: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        # This is needed to avoid any underflow/overflow issues when clipping
        gradient_clipping = min(self.gradient_clipping, torch.finfo(self.norm_pre_attn.weight.dtype).max)

        hidden_states = self.feed_forward1(hidden_states)
        residual = hidden_states

        hidden_states = torch.clamp(hidden_states, -gradient_clipping, gradient_clipping)
        hidden_states = self.norm_pre_attn(hidden_states)

        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
        )

        hidden_states = torch.clamp(hidden_states, -gradient_clipping, gradient_clipping)
        hidden_states = self.norm_post_attn(hidden_states)
        hidden_states += residual

        hidden_states = self.lconv1d(hidden_states)
        hidden_states = self.feed_forward2(hidden_states)

        hidden_states = torch.clamp(hidden_states, -gradient_clipping, gradient_clipping)
        hidden_states = self.norm_out(hidden_states)

        return hidden_states


# ---- Vision Encoder Layers ----


class Gemma4VisionPatchEmbedder(nn.Module):
    def __init__(self, config: Gemma4VisionConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.patch_size = config.patch_size
        self.position_embedding_size = config.position_embedding_size

        self.input_proj = nn.Linear(3 * self.patch_size**2, self.hidden_size, bias=False)
        self.position_embedding_table = nn.Parameter(torch.ones(2, self.position_embedding_size, self.hidden_size))

    def _position_embeddings(self, pixel_position_ids: torch.Tensor, padding_positions: torch.Tensor) -> torch.Tensor:
        """Compute 2-D patch position embeddings via embedding lookup.

        ``pixel_position_ids`` has shape ``(batch, num_patches, 2)`` where the
        last dimension holds (x, y) indices into ``position_embedding_table``
        (shape ``(2, position_embedding_size, hidden_size)``).  The result is the
        sum of the x- and y-embeddings for each patch.
        """
        # Clamp only the lower bound: negative values encode padding and must be
        # mapped to a valid index before lookup (padding embeddings are zeroed
        # out unconditionally below).  Valid positions are always in-range by
        # construction, so no upper-bound clamping is needed.
        clamped_positions = pixel_position_ids.clamp(min=0)
        # position_embedding_table: (2, position_embedding_size, hidden_size)
        # clamped_positions[..., 0]: (batch, num_patches) — x indices
        # clamped_positions[..., 1]: (batch, num_patches) — y indices
        x_emb = F.embedding(clamped_positions[..., 0], self.position_embedding_table[0])
        y_emb = F.embedding(clamped_positions[..., 1], self.position_embedding_table[1])
        position_embeddings = x_emb + y_emb
        position_embeddings = torch.where(padding_positions.unsqueeze(-1), 0.0, position_embeddings)
        return position_embeddings

    def forward(
        self, pixel_values: torch.Tensor, pixel_position_ids: torch.Tensor, padding_positions: torch.Tensor
    ) -> torch.Tensor:
        # Gemma4 applies no normalization and instead scales in model code
        pixel_values = 2 * (pixel_values - 0.5)
        if (target_dtype := self.input_proj.weight.dtype).is_floating_point:
            pixel_values = pixel_values.to(target_dtype)
        hidden_states = self.input_proj(pixel_values)
        position_embeddings = self._position_embeddings(pixel_position_ids, padding_positions)
        return hidden_states + position_embeddings


class Gemma4VisionPooler(nn.Module):
    """Spatial pooling and ``sqrt(hidden_size)`` scaling for vision encodings.

    The scaling expands the activation magnitude, which can exceed the float16 range, so it is
    computed in float32 and the pooled features are returned in float32. The caller
    (``Gemma4VisionModel.forward``) standardizes them and casts back to the working dtype.
    """

    def __init__(self, config: Gemma4VisionConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.root_hidden_size = self.hidden_size**0.5

    def _avg_pool_by_positions(
        self, hidden_states: torch.Tensor, pixel_position_ids: torch.Tensor, length: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        2D spatial pooling according to patch positions.
        Pools the input tokens by averaging patches within a `k^2` grid, where `k` is determined by the ratio between
        input and output lengths
        """
        input_seq_len = hidden_states.shape[1]
        k = int((input_seq_len // length) ** 0.5)
        k_squared = k**2
        if k_squared * length != input_seq_len:
            raise ValueError(
                f"Cannot pool {hidden_states.shape} to {length}: {k=}^2 times {length=} must be {input_seq_len}."
            )

        # Clamp padding positions (which are -1) to 0 so they don't break one_hot.
        # Padding patches have zero hidden states so they contribute nothing to the average.
        clamped_positions = pixel_position_ids.clamp(min=0)
        max_x = clamped_positions[..., 0].max(dim=-1, keepdim=True)[0] + 1
        kernel_idxs = torch.div(clamped_positions, k, rounding_mode="floor")
        kernel_idxs = kernel_idxs[..., 0] + (max_x // k) * kernel_idxs[..., 1]
        weights = F.one_hot(kernel_idxs.long(), length).float() / k_squared
        output = weights.transpose(1, 2) @ hidden_states.float()
        mask = torch.logical_not((weights == 0).all(dim=1))
        return output.to(hidden_states.dtype), mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        pixel_position_ids: torch.Tensor,
        padding_positions: torch.Tensor,
        output_length: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if output_length > hidden_states.shape[1]:
            raise ValueError(
                f"Cannot output more soft tokens (requested {output_length}) than there are patches"
                f" ({hidden_states.shape[1]}). Change the value of `num_soft_tokens` when processing."
            )

        hidden_states = hidden_states.masked_fill(padding_positions.unsqueeze(-1), 0.0)

        if hidden_states.shape[1] == output_length:
            padding_positions = ~padding_positions
        else:
            hidden_states, padding_positions = self._avg_pool_by_positions(
                hidden_states, pixel_position_ids, output_length
            )

        # Scale in float32 and return float32: the sqrt(hidden_size) scaling can push the
        # activations past the float16 range (max 65504), so the magnitude is kept in float32
        # until the caller standardizes it.
        hidden_states = hidden_states.float() * self.root_hidden_size
        return hidden_states, padding_positions


class Gemma4VisionMLP(nn.Module):
    def __init__(self, config: Gemma4VisionConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = Gemma4ClippableLinear(config, self.hidden_size, self.intermediate_size)
        self.up_proj = Gemma4ClippableLinear(config, self.hidden_size, self.intermediate_size)
        self.down_proj = Gemma4ClippableLinear(config, self.intermediate_size, self.hidden_size)
        self.act_fn = ACT2FN[config.hidden_activation]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class Gemma4VisionRotaryEmbedding(nn.Module):
    """
    Simple axial 2D rope with same freqs used for H and W grids. The freqs are
    pre-computed using `head-dim//4` which is later used to concat H and W positions.
    The final angles rotate over the whole head dim, no partial rotation involved.
    """

    def __init__(self, config: Gemma4VisionConfig, device=None):
        super().__init__()
        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn: Callable = self.compute_axial_rope_parameters
        if self.rope_type != "axial":
            raise ValueError(f"{self.__class__.__name__} supports only axial rope, but requested {self.rope_type}")
        inv_freq, self.attention_scaling = rope_init_fn(self.config)

        self.inv_freq = nn.Buffer(inv_freq, persistent=False)
        self.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)

    @staticmethod
    def compute_axial_rope_parameters(config: Gemma4VisionConfig, device=None, **kwargs) -> tuple[torch.Tensor, float]:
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
        spatial_dim = dim // 2

        attention_factor = 1.0  # Unused in this type of RoPE
        inv_freq = 1.0 / (base ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim))
        return inv_freq.to(device), attention_factor

    def forward(self, x, position_ids):
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        cos = freqs.cos() * self.attention_scaling
        sin = freqs.sin() * self.attention_scaling

        cos = self.recomposition_frequencies(cos)
        sin = self.recomposition_frequencies(sin)
        return cos.to(x.dtype), sin.to(x.dtype)

    # Ignore copy
    def recomposition_frequencies(self, freq):
        """
        Recompose the frequencies into the final spatial layout used per each grid.
        """
        # in contrast to other 2D rope modules, interleave grids as H-H-W-W
        freq_h, freq_w = freq[:, :, 0], freq[:, :, 1]
        return torch.cat([freq_h, freq_h, freq_w, freq_w], dim=-1)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        x (`torch.Tensor`): The tensor to embed.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (x * cos) + (rotate_half(x) * sin)


def apply_multidimensional_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    unsqueeze_dim: int = 2,
) -> torch.Tensor:
    """Applies multidimensional RoPE to inputs.

    Args:
        x (`torch.Tensor`): The tensor to embed.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            If position_ids.ndim + 2 == x.ndim, then this function passes through to `apply_rotary_pos_emb()`.
            Otherwise, position_ids is used to split the inputs, x, into multiple pieces, where each piece is fed to
            `apply_rotary_pos_emb()`, and then concatenated back together.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.

    Returns:
      Tensor of shape [B, L, N, H] with RoPE applied.
    """
    ndim = position_ids.shape[-1]
    num_input_channels = x.shape[-1]
    num_rotated_channels_per_dim = 2 * (num_input_channels // (2 * ndim))

    if num_rotated_channels_per_dim <= 0:
        raise ValueError(
            "Invalid configuration: num_rotated_channels_per_dim must be > 0, got"
            f" {num_rotated_channels_per_dim} (num_input_channels={num_input_channels},"
            f" ndim={ndim})"
        )

    # Correctly split the input tensor into ndim parts
    split_sizes = [num_rotated_channels_per_dim] * ndim
    x_parts = torch.split(x, split_sizes, dim=-1)
    cos_parts = torch.split(cos, split_sizes, dim=-1)
    sin_parts = torch.split(sin, split_sizes, dim=-1)
    y_parts = [
        apply_rotary_pos_emb(
            x=x_parts[k],
            cos=cos_parts[k],
            sin=sin_parts[k],
            unsqueeze_dim=unsqueeze_dim,
        )
        for k in range(ndim)
    ]
    return torch.cat(y_parts, dim=-1)


class Gemma4VisionAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: Gemma4VisionConfig, layer_idx: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx] if hasattr(config, "layer_types") else None
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = 1.0
        self.attention_dropout = self.config.attention_dropout
        self.is_causal = False
        self.veomni_attn = VeomniOp("attention", "standard", config.ops_config.attn_implementation)
        self.q_proj = Gemma4ClippableLinear(config, config.hidden_size, config.num_attention_heads * self.head_dim)
        self.k_proj = Gemma4ClippableLinear(config, config.hidden_size, config.num_key_value_heads * self.head_dim)
        self.v_proj = Gemma4ClippableLinear(config, config.hidden_size, config.num_key_value_heads * self.head_dim)
        self.o_proj = Gemma4ClippableLinear(config, config.num_attention_heads * self.head_dim, config.hidden_size)

        self.q_norm = Gemma4RMSNorm(dim=config.head_dim, eps=config.rms_norm_eps, config=config)
        self.k_norm = Gemma4RMSNorm(dim=config.head_dim, eps=config.rms_norm_eps, config=config)
        self.v_norm = Gemma4RMSNorm(self.head_dim, eps=config.rms_norm_eps, config=config, with_scale=False)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: torch.Tensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor] | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        cos, sin = position_embeddings

        query_states = self.q_proj(hidden_states).view(hidden_shape)
        query_states = self.q_norm(query_states)
        query_states = apply_multidimensional_rope(query_states, cos, sin, position_ids)
        query_states = query_states.transpose(1, 2)

        key_states = self.k_proj(hidden_states).view(hidden_shape)
        key_states = self.k_norm(key_states)
        key_states = apply_multidimensional_rope(key_states, cos, sin, position_ids)
        key_states = key_states.transpose(1, 2)

        value_states = self.v_proj(hidden_states).view(hidden_shape)
        value_states = self.v_norm(value_states)
        value_states = value_states.transpose(1, 2)

        attn_output, attn_weights = self.veomni_attn(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class Gemma4VisionEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Gemma4VisionConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.self_attn = Gemma4VisionAttention(config=config, layer_idx=layer_idx)
        self.mlp = Gemma4VisionMLP(config)
        self.input_layernorm = Gemma4RMSNorm(self.hidden_size, eps=config.rms_norm_eps, config=config)
        self.post_attention_layernorm = Gemma4RMSNorm(self.hidden_size, eps=config.rms_norm_eps, config=config)
        self.pre_feedforward_layernorm = Gemma4RMSNorm(self.hidden_size, eps=config.rms_norm_eps, config=config)
        self.post_feedforward_layernorm = Gemma4RMSNorm(self.hidden_size, eps=config.rms_norm_eps, config=config)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: torch.Tensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class Gemma4VisionEncoder(nn.Module):
    def __init__(self, config: Gemma4VisionConfig):
        super().__init__()
        self.config = config
        self.num_layers = config.num_hidden_layers
        self.rotary_emb = Gemma4VisionRotaryEmbedding(config)
        self.layers = nn.ModuleList(
            [Gemma4VisionEncoderLayer(config=config, layer_idx=i) for i in range(self.num_layers)]
        )

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_position_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        r"""
        pixel_position_ids (torch.Tensor):
            Patch positions as (x, y) coordinates in the image as [batch, num_patches, 2].
        """
        attention_mask = attention_mask[:, None, None, :]

        # embed positions
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, pixel_position_ids)

        # decoder layers
        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                position_ids=pixel_position_ids,
                **kwargs,
            )

        return BaseModelOutputWithPast(last_hidden_state=hidden_states)


class Gemma4VisionModel(Gemma4PreTrainedModel):
    """The Gemma 4 Vision Encoder."""

    config: Gemma4VisionConfig
    _no_split_modules = ["Gemma4VisionEncoderLayer", "Gemma4VisionPatchEmbedder"]
    _can_record_outputs = {
        "hidden_states": Gemma4VisionEncoderLayer,
        "attentions": Gemma4VisionAttention,
    }

    def __init__(self, config: Gemma4VisionConfig):
        super().__init__(config)
        self.patch_embedder = Gemma4VisionPatchEmbedder(config)
        self.encoder = Gemma4VisionEncoder(config)
        self.pooler = Gemma4VisionPooler(config)

        if self.config.standardize:
            self.std_bias = nn.Buffer(torch.empty(self.config.hidden_size))
            self.std_scale = nn.Buffer(torch.empty(self.config.hidden_size))

        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring(custom_intro="Encodes image pixels to soft tokens from patches.")
    def forward(
        self,
        pixel_values: torch.Tensor,
        pixel_position_ids: torch.LongTensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        r"""
        pixel_values (`torch.Tensor` or `list[torch.Tensor]`):
            Padded patch vectors of shape (images, patches, 3 * patch_size ** 2).
        pixel_position_ids (`torch.LongTensor` of shape `(batch_size, max_patches, 2)`):
            The patch positions as (x, y) coordinates in the image. Padding patches are indicated by (-1, -1).
        """
        pooling_kernel_size = self.config.pooling_kernel_size
        output_length = pixel_values.shape[-2] // (pooling_kernel_size * pooling_kernel_size)

        padding_positions = (pixel_position_ids == -1).all(dim=-1)
        pool_indices = kwargs.pop("pool_indices", None)
        inputs_embeds = self.patch_embedder(pixel_values, pixel_position_ids, padding_positions)
        output = self.encoder(
            inputs_embeds=inputs_embeds,
            attention_mask=~padding_positions,  # encoder expects True=valid, padding_positions is True=padding
            pixel_position_ids=pixel_position_ids,
            **kwargs,
        )

        hidden_states, pooler_mask = self.pooler(
            hidden_states=output.last_hidden_state,
            pixel_position_ids=pixel_position_ids,
            padding_positions=padding_positions,
            output_length=output_length,
        )

        # Strip padding tokens. pooler_mask is True = valid, False = padding.
        if pool_indices is None:
            hidden_states = hidden_states[pooler_mask]
        else:
            hidden_states = hidden_states.flatten(0, 1).index_select(0, pool_indices)

        # The pooler returns float32-scaled features. Standardize in float32 (the std_bias
        # subtraction cancels large values) and cast back to the working dtype.
        if self.config.standardize:
            hidden_states = (hidden_states - self.std_bias.float()) * self.std_scale.float()
        hidden_states = hidden_states.to(inputs_embeds.dtype)

        return BaseModelOutputWithPooling(last_hidden_state=hidden_states)


def sliding_window_mask_function(sliding_window: tuple[int, int]) -> Callable:
    """
    This creates uni/bidirectional attention mask with sliding window.
    """

    def inner_mask(batch_idx: int, head_idx: int, q_idx: int, kv_idx: int) -> bool:
        left_window_size, right_window_size = sliding_window

        dist = q_idx - kv_idx
        left_mask = (dist >= 0) & (dist < left_window_size)
        right_mask = (dist < 0) & (-dist < right_window_size)
        return left_mask | right_mask

    return inner_mask


class Gemma4AudioModel(Gemma4PreTrainedModel):
    """An audio encoder based on the [Universal Speech Model](https://huggingface.co/papers/2303.01037) architecture."""

    config: Gemma4AudioConfig
    main_input_name = "input_features"
    base_model_prefix = "model.audio_tower"  # prefix for Gemma4ForConditionalGeneration saved checkpoints, required for Gemma4AudioModel.from_pretrained()
    # The chunked local attention is only implemented in eager
    _supports_flash_attn = False
    _supports_sdpa = False
    _supports_flex_attn = False
    _supports_attention_backend = False
    _can_record_outputs = {
        "hidden_states": Gemma4AudioLayer,
        "attentions": Gemma4AudioAttention,
    }

    def __init__(self, config: Gemma4AudioConfig):
        super().__init__(config)
        self.config = config

        self.subsample_conv_projection = Gemma4AudioSubSampleConvProjection(config)
        self.rel_pos_enc = Gemma4AudioRelPositionalEncoding(config)
        self.layers = nn.ModuleList(
            [Gemma4AudioLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.output_proj = nn.Linear(config.hidden_size, config.output_proj_dims, bias=True)

        self.post_init()

    def _convert_4d_mask_to_blocked_5d(self, mask_4d: torch.Tensor) -> torch.Tensor:
        """
        Convert a standard 4D attention mask `[batch_size, 1, seq_len, seq_len]` to the 5D blocked format
        `[batch_size, 1, num_blocks, chunk_size, context_size]` expected by the chunked local attention,
        """
        batch_size, _, seq_len, _ = mask_4d.shape
        device = mask_4d.device

        chunk_size = self.config.attention_chunk_size
        max_past_horizon = self.config.attention_context_left - 1
        max_future_horizon = self.config.attention_context_right

        num_blocks = (seq_len + chunk_size - 1) // chunk_size
        padded_seq_len = num_blocks * chunk_size
        pad_amount = padded_seq_len - seq_len

        min_dtype = torch.finfo(mask_4d.dtype).min
        mask_4d = F.pad(mask_4d, (0, pad_amount, 0, pad_amount), value=min_dtype)
        mask_5d = mask_4d.reshape(batch_size, 1, num_blocks, chunk_size, padded_seq_len)
        mask_5d = F.pad(mask_5d, (max_past_horizon, max_future_horizon), value=min_dtype)

        block_starts = torch.arange(num_blocks, device=device) * chunk_size
        offsets = torch.arange(chunk_size + max_past_horizon + max_future_horizon, device=device)
        kv_indices = block_starts[:, None] + offsets[None, :]
        kv_indices = kv_indices[None, None, :, None, :].expand(batch_size, 1, -1, chunk_size, -1)

        return mask_5d.gather(-1, kv_indices)

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring(custom_intro="Encodes audio features to soft tokens.")
    def forward(
        self,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Gemma4AudioModelOutput:
        hidden_states, output_mask = self.subsample_conv_projection(input_features, attention_mask)
        position_embeddings = self.rel_pos_enc(hidden_states)

        attention_mask = create_bidirectional_mask(
            config=self.config,
            inputs_embeds=hidden_states,
            attention_mask=output_mask,
            and_mask_function=sliding_window_mask_function(
                (self.config.attention_context_left - 1, self.config.attention_context_right)
            ),
        )
        if attention_mask is not None:
            attention_mask = self._convert_4d_mask_to_blocked_5d(attention_mask)

        for encoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = encoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        hidden_states = self.output_proj(hidden_states)
        return Gemma4AudioModelOutput(last_hidden_state=hidden_states, attention_mask=output_mask)


class Gemma4MultimodalEmbedder(nn.Module):
    """Embeds token ids or soft tokens for multimodal content into language model space."""

    def __init__(
        self,
        multimodal_config: Gemma4VisionConfig | Gemma4AudioConfig,
        text_config: Gemma4TextConfig,
    ):
        super().__init__()

        self.multimodal_hidden_size = getattr(multimodal_config, "output_proj_dims", multimodal_config.hidden_size)
        self.eps = multimodal_config.rms_norm_eps
        self.text_hidden_size = text_config.hidden_size
        self.embedding_projection = nn.Linear(self.multimodal_hidden_size, self.text_hidden_size, bias=False)
        self.embedding_pre_projection_norm = Gemma4RMSNorm(
            self.multimodal_hidden_size, eps=self.eps, config=multimodal_config, with_scale=False
        )

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Embeds token ids or soft tokens for multimodal content into language model space.
        Args:
            inputs_embeds: A torch.Tensor containing the soft tokens to embed.
        Returns:
            A torch.Tensor of embeddings with shape `[batch_size, seq_len, self.config.text_config.hidden_size]`.
        """
        embs_normed = self.embedding_pre_projection_norm(inputs_embeds)
        return self.embedding_projection(embs_normed)


def _media_span_lengths(mask: torch.Tensor) -> torch.Tensor:
    """Lengths of contiguous media spans, keeping batch rows independent."""
    rows = mask if mask.ndim > 1 else mask.unsqueeze(0)
    edges = F.pad(rows.bool().int(), (1, 1)).diff(dim=-1)
    starts = (edges == 1).nonzero()[:, 1]
    ends = (edges == -1).nonzero()[:, 1]
    return ends - starts


def collate_gemma4_metadata(batch, sp_pad, *, kernel_size):
    """Validate media spans and precompute compact pooling and insertion indices on CPU."""
    metadata = {}
    area = kernel_size**2
    for kind, key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
        mask = batch.get(kind + "_mask")
        locations = mask.flatten().nonzero().flatten() if mask is not None else torch.empty(0, dtype=torch.long)
        if key not in batch:
            if locations.numel():
                raise ValueError(f"Missing {kind} pixels for placeholder tokens.")
            continue
        if mask is None:
            raise ValueError(f"Missing {kind} placeholder mask.")
        positions = batch[kind + "_position_ids"]
        if positions.shape[:-1] != batch[key].shape[:-1] or positions.shape[1] % area:
            raise ValueError(f"Invalid {kind} patch layout.")
        counts = (positions != -1).all(-1).sum(-1)
        if (counts % area).any() or (counts == 0).any():
            raise ValueError(f"Incomplete {kind} pooling block.")
        lengths = counts // area
        if kind == "video":
            frames = batch["num_frames_per_video"]
            if frames.ndim != 1 or (frames <= 0).any():
                raise ValueError("num_frames_per_video must be a 1D positive tensor.")
            if frames.sum() != len(lengths):
                raise ValueError("Video frame counts do not match the patch batch.")
        width = positions.shape[1] // area
        indices = (torch.arange(width)[None, :] < lengths[:, None]).flatten().nonzero().flatten()
        # The processor wraps each image or frame in a separate contiguous token span.
        # Matching just the total lets one sample consume another sample's features.
        spans = _media_span_lengths(mask)
        if not torch.equal(spans, lengths):
            raise ValueError(f"{kind} features and tokens do not match per image or frame.")
        metadata[kind] = {"indices": indices, "locations": locations}
    audio_features = batch.pop("audio_features", None)
    audio_feature_mask = batch.pop("audio_feature_mask", None)
    audio_mask = batch.get("audio_mask")
    if audio_features is not None:
        if audio_feature_mask is None or audio_mask is None:
            raise ValueError("Audio features require feature and placeholder masks.")
        if isinstance(audio_features, list):
            width = max(features.shape[1] for features in audio_features)
            audio_features = torch.cat(
                [F.pad(features, (0, 0, 0, width - features.shape[1])) for features in audio_features]
            )
            audio_feature_mask = torch.cat([F.pad(mask, (0, width - mask.shape[1])) for mask in audio_feature_mask])
        valid = audio_feature_mask[:, ::4].bool()
        if not torch.equal(_media_span_lengths(audio_mask), valid.sum(-1)):
            raise ValueError("Audio features and tokens do not match per clip.")
        metadata["audio"] = {
            "indices": valid.flatten().nonzero().flatten(),
            "locations": audio_mask.flatten().nonzero().flatten(),
        }
        batch["input_features"] = audio_features
        batch["input_features_mask"] = audio_feature_mask.bool()
    elif audio_mask is not None and audio_mask.any():
        raise ValueError("Missing audio features for placeholder tokens.")
    batch["multimodal_metadata"] = metadata


def _vision_masks(config, embeds, mask, cache, positions, types, kwargs):
    """Allow forward edges within one visual block only on local layers."""
    masks = create_gemma4_masks(
        config,
        embeds,
        mask,
        cache,
        positions,
        kwargs.get("cu_seq_lens_q"),
        config.ops_config.attn_implementation,
        kwargs.get("packed_sequence_slices"),
    )
    if types is None or config.use_bidirectional_attention != "vision":
        return masks
    if "sliding_attention" not in masks:
        return masks
    if mask is not None and mask.dim() != 2:
        raise ValueError(f"Gemma 4 vision attention requires a 2D attention_mask, got a {mask.dim()}D mask.")
    past = cache.get_seq_length() if cache is not None else 0
    visual = (types == 1) | (types == 2)
    if mask is not None:
        current_mask = mask
        if current_mask.shape[-1] != visual.shape[-1]:
            current_mask = current_mask[:, past : past + visual.shape[-1]]
        if current_mask.shape[-1] != visual.shape[-1]:
            raise ValueError("Gemma 4 attention_mask does not cover the current media tokens.")
        visual = visual & current_mask.bool()
    starts = ~visual
    if (cu := kwargs.get("cu_seq_lens_q")) is not None:
        # cu can describe either one layout shared by every row or the flattened batch.
        cu = cu.to(device=visual.device, non_blocking=True)
        boundaries = torch.zeros_like(visual).flatten().index_fill_(0, cu[:-1].long(), True).view_as(visual)
        if visual.shape[0] > 1:
            boundaries = torch.where(cu[-1:] == visual.shape[1], boundaries[:1], boundaries)
        starts = starts | boundaries
    blocks = starts.int().cumsum(-1)
    same = (blocks[:, :, None] == blocks[:, None, :]) & visual[:, :, None] & visual[:, None, :]
    # The causal sliding mask already contains all eligible backward edges.
    extra = same.triu(1)[:, None]
    local = masks["sliding_attention"]
    if local is None:
        # SDPA can skip a causal sliding mask; the visual overlay needs a materialized tensor.
        local = create_sliding_window_causal_mask(
            config,
            embeds,
            mask,
            cache,
            positions,
            allow_is_causal_skip=False,
            attn_implementation=config.ops_config.attn_implementation,
        )
        if local is None:
            raise ValueError("Gemma 4 visual attention requires a materialized sliding mask.")
    # Cached prefixes shift current keys right; local layers only keep the sliding window origin.
    sliding_window = getattr(config, "sliding_window", None)
    origin = max(past - sliding_window + 1, 0) if sliding_window is not None else 0
    left = past - origin
    right = local.shape[-1] - left - extra.shape[-1]
    if left < 0 or right < 0:
        raise ValueError("Gemma 4 visual mask does not fit the attention key length.")
    extra = F.pad(extra, (left, right))
    masks["sliding_attention"] = local.masked_fill(extra, True if local.dtype == torch.bool else 0.0)
    return masks


class Gemma4Model(Gemma4PreTrainedModel):
    """Gemma 4 vision-language backbone with the native composite checkpoint layout."""

    config: Gemma4Config
    _no_split_modules = [
        "Gemma4VisionEncoderLayer",
        "Gemma4VisionPatchEmbedder",
        "Gemma4AudioLayer",
        "Gemma4TextDecoderLayer",
    ]

    def __init__(self, config):
        super().__init__(config)
        if config.vision_config is None:
            raise ValueError("Gemma 4 requires vision_config or explicit text_only=True.")
        for tower in (config.vision_config, config.text_config):
            if tower.ops_config.attn_implementation.removeprefix("veomni_") not in ("eager", "sdpa"):
                raise ValueError("Gemma 4 vision blocks require eager or SDPA attention for bidirectional masks.")
        self.vision_tower = Gemma4VisionModel(config.vision_config)
        self.language_model = Gemma4TextModel(config.text_config)
        self.embed_vision = Gemma4MultimodalEmbedder(config.vision_config, config.text_config)
        if config.audio_config is not None:
            config.audio_config._attn_implementation = "eager"
        self.audio_tower = Gemma4AudioModel(config.audio_config) if config.audio_config is not None else None
        self.embed_audio = (
            Gemma4MultimodalEmbedder(config.audio_config, config.text_config) if self.audio_tower is not None else None
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.embed_tokens

    def set_input_embeddings(self, value):
        self.language_model.embed_tokens = value

    def get_parallel_plan(self):
        from .parallel_plan import get_parallel_plan

        return get_parallel_plan(text_module_prefix="language_model")

    def _insert(self, embeds, kind, pixels, positions, mask, metadata):
        # FSDP peers must execute the same number of tower calls, even on text-only ranks.
        if pixels is None:
            # Packed training validates the masks on CPU. Direct inference has no such guarantee.
            if metadata is None and mask is not None and mask.any():
                raise ValueError(f"Missing {kind} pixels for placeholder tokens.")
            if get_parallel_state().fsdp_enabled:
                cfg = self.config.vision_config
                axis = torch.arange(cfg.pooling_kernel_size, device=embeds.device)
                grid = torch.cartesian_prod(axis, axis).flip(-1).unsqueeze(0)
                dummy = embeds.new_zeros(1, grid.shape[1], 3 * cfg.patch_size**2)
                features = self.vision_tower(dummy, grid, pool_indices=axis[:1]).last_hidden_state
                embeds = embeds + self.embed_vision(features).sum() * 0.0
            return embeds
        if positions is None:
            raise ValueError(f"Missing {kind}_position_ids.")
        if metadata is None:
            if mask is None:
                raise ValueError(f"Missing {kind} placeholder mask.")
            area = self.config.vision_config.pooling_kernel_size**2
            if positions.shape[1] % area:
                raise ValueError(f"Invalid {kind} patch layout.")
            counts = (positions != -1).all(-1).sum(-1)
            if (counts % area).any() or (counts == 0).any():
                raise ValueError(f"Incomplete {kind} pooling block.")
            lengths = counts // area
            spans = _media_span_lengths(mask)
            if not torch.equal(spans, lengths):
                raise ValueError(f"{kind} features and tokens do not match per image or frame.")
            indices, locations = None, mask.flatten().nonzero().flatten()
        else:
            indices, locations = metadata[kind]["indices"], metadata[kind]["locations"]
        hidden = self.vision_tower(pixels, positions, pool_indices=indices).last_hidden_state
        features = self.embed_vision(hidden).to(embeds.dtype)
        if locations.numel() != features.shape[0]:
            raise ValueError(f"{kind} features and tokens do not match.")
        return embeds.flatten(0, 1).index_copy(0, locations, features).view_as(embeds)

    def _insert_audio(self, embeds, input_features, input_features_mask, audio_mask, metadata):
        if input_features is None:
            if metadata is None and audio_mask is not None and audio_mask.any():
                raise ValueError("Missing audio features for placeholder tokens.")
            if self.audio_tower is not None and get_parallel_state().fsdp_enabled:
                feature_size = self.config.audio_config.subsampling_conv_channels[0]
                dummy = embeds.new_zeros(1, 4, feature_size)
                valid = torch.ones(dummy.shape[:2], dtype=torch.bool, device=dummy.device)
                features = self.audio_tower(dummy, valid).last_hidden_state
                embeds = embeds + self.embed_audio(features).sum() * 0.0
            return embeds
        if self.audio_tower is None:
            raise ValueError("Audio features require an audio_config.")
        if input_features_mask is None or audio_mask is None:
            raise ValueError("Audio features require feature and placeholder masks.")
        output = self.audio_tower(input_features, input_features_mask)
        if metadata is None:
            locations = audio_mask.flatten().nonzero().flatten()
            features = output.last_hidden_state[output.attention_mask]
            if not torch.equal(_media_span_lengths(audio_mask), output.attention_mask.sum(-1)):
                raise ValueError("Audio features and tokens do not match per clip.")
        else:
            locations = metadata["audio"]["locations"]
            features = output.last_hidden_state.flatten(0, 1).index_select(0, metadata["audio"]["indices"])
        features = self.embed_audio(features).to(embeds.dtype)
        if locations.numel() != features.shape[0]:
            raise ValueError("Audio features and tokens do not match.")
        return embeds.flatten(0, 1).index_copy(0, locations, features).view_as(embeds)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_position_ids=None,
        video_position_ids=None,
        num_frames_per_video=None,
        mm_token_type_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        image_mask=None,
        video_mask=None,
        audio_mask=None,
        input_features=None,
        input_features_mask=None,
        multimodal_metadata=None,
        per_layer_inputs=None,
        **kwargs,
    ):
        if get_parallel_state().sp_enabled:
            raise NotImplementedError("Gemma 4 vision training requires ulysses_size=1.")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds.")
        if kwargs.get("mm_encoder_outputs") is not None:
            raise NotImplementedError("Precomputed Gemma 4 encoder outputs are not supported.")
        if pixel_values_videos is not None:
            if num_frames_per_video is None:
                raise ValueError("Video inputs require num_frames_per_video.")
            if num_frames_per_video.ndim != 1:
                raise ValueError("num_frames_per_video must be a 1D tensor.")
            if video_position_ids is None:
                raise ValueError("Missing video_position_ids.")
            if multimodal_metadata is None:
                if (num_frames_per_video <= 0).any():
                    raise ValueError("num_frames_per_video must be a positive tensor.")
                if int(num_frames_per_video.sum().item()) != pixel_values_videos.shape[0]:
                    raise ValueError("Video frame counts do not match the patch batch.")
        if input_ids is not None:
            if image_mask is None:
                image_mask = input_ids == self.config.image_token_id
            if video_mask is None:
                video_mask = input_ids == self.config.video_token_id
            if audio_mask is None and self.config.audio_token_id is not None:
                audio_mask = input_ids == self.config.audio_token_id
            media_mask = image_mask | video_mask
            if audio_mask is not None:
                media_mask = media_mask | audio_mask
            tokens = input_ids.masked_fill(media_mask, self.config.text_config.pad_token_id)
            inputs_embeds = self.get_input_embeddings()(tokens)
            if self.language_model.hidden_size_per_layer_input and per_layer_inputs is None:
                per_layer_inputs = self.language_model.get_per_layer_inputs(tokens)
        elif (
            (pixel_values is not None and image_mask is None)
            or (pixel_values_videos is not None and video_mask is None)
            or (input_features is not None and audio_mask is None)
        ):
            raise ValueError("Media with inputs_embeds requires explicit placeholder masks.")
        embeds = self._insert(
            inputs_embeds, "image", pixel_values, image_position_ids, image_mask, multimodal_metadata
        )
        embeds = self._insert(
            embeds, "video", pixel_values_videos, video_position_ids, video_mask, multimodal_metadata
        )
        embeds = self._insert_audio(embeds, input_features, input_features_mask, audio_mask, multimodal_metadata)
        if mm_token_type_ids is None and (pixel_values is not None or pixel_values_videos is not None):
            mm_token_type_ids = torch.zeros(embeds.shape[:2], device=embeds.device, dtype=torch.long)
            if image_mask is not None:
                mm_token_type_ids.masked_fill_(image_mask, 1)
            if video_mask is not None:
                mm_token_type_ids.masked_fill_(video_mask, 2)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(embeds.shape[1], device=embeds.device)[None] + offset
        if not isinstance(attention_mask, dict) and mm_token_type_ids is not None:
            current_length = embeds.shape[1]
            if mm_token_type_ids.shape[-1] != current_length:
                past_seen = cache.get_seq_length() if cache is not None else 0
                if mm_token_type_ids.shape[-1] == past_seen + current_length:
                    mm_token_type_ids = mm_token_type_ids[:, past_seen : past_seen + current_length]
                else:
                    raise ValueError("Gemma 4 mm_token_type_ids length does not match the input sequence.")
            attention_mask = _vision_masks(
                self.config.text_config, embeds, attention_mask, cache, position_ids, mm_token_type_ids, kwargs
            )
        return self.language_model(
            inputs_embeds=embeds,
            per_layer_inputs=per_layer_inputs,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )


class Gemma4ForConditionalGeneration(Gemma4PreTrainedModel, GenerationMixin):
    """Image/video conditional generation and assistant-only SFT for Gemma 4."""

    config: Gemma4Config
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    _no_split_modules = Gemma4Model._no_split_modules
    accepts_loss_kwargs = False

    def __init__(self, config):
        super().__init__(config)
        self.model = Gemma4Model(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.veomni_ce = VeomniOp(
            "cross_entropy_loss", "standard", config.ops_config.cross_entropy_loss_implementation
        )
        if config.text_config.final_logit_softcapping is not None and self.veomni_ce.impl in (
            "chunk_loss",
            "liger_kernel",
        ):
            raise ValueError("Gemma 4 multimodal training requires eager cross entropy for softcapped logits.")
        self.loss_function = partial(ForCausalLMLoss, op=self.veomni_ce)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_position_id_func(self):
        return get_gemma4_position_ids

    def get_extra_collate_infos(self):
        return {
            "mm_token_type_ids": (-1, False, 0, 1),
            "audio_mask": (-1, False, 0, 1),
            **dict.fromkeys(
                (
                    "pixel_values",
                    "image_position_ids",
                    "pixel_values_videos",
                    "video_position_ids",
                    "num_frames_per_video",
                ),
                (0, False, None, None),
            ),
        }

    def get_metadata_collate_func(self):
        return partial(collate_gemma4_metadata, kernel_size=self.config.vision_config.pooling_kernel_size)

    def get_parallel_plan(self):
        from .parallel_plan import get_parallel_plan

        return get_parallel_plan(text_module_prefix="model.language_model")

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_position_ids=None,
        video_position_ids=None,
        num_frames_per_video=None,
        mm_token_type_ids=None,
        image_mask=None,
        video_mask=None,
        audio_mask=None,
        input_features=None,
        input_features_mask=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        per_layer_inputs: torch.Tensor | None = None,
        **kwargs,
    ):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            per_layer_inputs=per_layer_inputs,
            use_cache=use_cache,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_position_ids=image_position_ids,
            video_position_ids=video_position_ids,
            num_frames_per_video=num_frames_per_video,
            mm_token_type_ids=mm_token_type_ids,
            image_mask=image_mask,
            video_mask=video_mask,
            audio_mask=audio_mask,
            input_features=input_features,
            input_features_mask=input_features_mask,
            **kwargs,
        )
        hidden = outputs.last_hidden_state
        if labels is None:
            keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            hidden = hidden[:, keep, :]
        cap = self.config.text_config.final_logit_softcapping
        loss = None
        logits = None
        fused_linear_aux = None
        if labels is not None:
            if cap is not None:
                logits = self.lm_head(hidden)
                logits = torch.tanh(logits / cap) * cap
                if kwargs.get("return_log_probs", False):
                    fused_linear_aux = Gemma4ForCausalLM._softcap_log_probs(logits, labels, **kwargs)
                    logits = None
                else:
                    loss, _, _ = self.loss_function(
                        logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs
                    )
            else:
                loss, logits, fused_linear_aux = self.loss_function(
                    logits=None,
                    labels=labels,
                    vocab_size=self.config.text_config.vocab_size,
                    hidden_states=hidden,
                    weights=self.lm_head.weight,
                    **kwargs,
                )
        else:
            logits = self.lm_head(hidden)
            if cap is not None:
                logits = torch.tanh(logits / cap) * cap
        return Gemma4CausalLMOutputWithLogProbs(
            loss=loss,
            logits=logits,
            fused_linear_aux=fused_linear_aux,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            shared_kv_states=outputs.shared_kv_states,
            router_logits=getattr(outputs, "router_logits", None),
        )

    def _expand_inputs_for_generation(self, expand_size=1, is_encoder_decoder=False, input_ids=None, **model_kwargs):
        # Visual tensors are indexed by image or frame, not by prompt. The default
        # row-wise expansion would turn [A, B] into [A, A, B, B] for two beams.
        media = {}
        if expand_size > 1:
            for kind, key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
                if model_kwargs.get(key) is None:
                    continue
                if model_kwargs.get("multimodal_metadata") is not None:
                    raise ValueError("Beam expansion requires unpacked Gemma 4 media.")
                pos = kind + "_position_ids"
                if model_kwargs.get(pos) is None:
                    raise ValueError(f"Missing {pos}.")
                mask = model_kwargs.get(kind + "_mask")
                if mask is None:
                    if input_ids is None:
                        raise ValueError(f"Beam expansion needs input_ids or an explicit {kind} mask.")
                    mask = input_ids == getattr(self.config, kind + "_token_id")
                starts = mask & ~F.pad(mask[:, :-1], (1, 0))
                ends = starts.sum(-1).cumsum(0)
                pixels = model_kwargs.pop(key)
                owners = torch.searchsorted(ends, torch.arange(pixels.shape[0], device=ends.device), right=True)
                # Group complete prompt copies stably, including prompts with no media.
                order = owners.repeat(expand_size).argsort(stable=True) % pixels.shape[0]
                media[key] = pixels.index_select(0, order)
                media[pos] = model_kwargs.pop(pos).index_select(0, order)
                if kind == "video":
                    counts = model_kwargs.pop("num_frames_per_video", None)
                    if counts is None:
                        raise ValueError("Video inputs require num_frames_per_video.")
                    if counts.ndim != 1 or (counts <= 0).any():
                        raise ValueError("num_frames_per_video must be a 1D positive tensor.")
                    if counts.sum() != owners.numel():
                        raise ValueError("Video frame counts do not match the patch batch.")
                    video_owners = owners.index_select(0, counts.cumsum(0) - counts)
                    video_order = video_owners.repeat(expand_size).argsort(stable=True) % counts.shape[0]
                    media["num_frames_per_video"] = counts.index_select(0, video_order)
        if expand_size > 1 and model_kwargs.get("input_features") is not None:
            if model_kwargs.get("multimodal_metadata") is not None:
                raise ValueError("Beam expansion requires unpacked Gemma 4 media.")
            audio_mask = model_kwargs.get("audio_mask")
            if audio_mask is None:
                if input_ids is None:
                    raise ValueError("Audio beam expansion without input_ids requires audio_mask.")
                audio_mask = input_ids == self.config.audio_token_id
            ends = (audio_mask & ~F.pad(audio_mask[:, :-1], (1, 0))).sum(-1).cumsum(0)
            features = model_kwargs.pop("input_features")
            if ends[-1] != features.shape[0]:
                raise ValueError("Audio beam expansion requires one feature row per placeholder span.")
            owners = torch.searchsorted(ends, torch.arange(features.shape[0], device=ends.device), right=True)
            order = owners.repeat(expand_size).argsort(stable=True) % features.shape[0]
            media["input_features"] = features.index_select(0, order)
            media["input_features_mask"] = model_kwargs.pop("input_features_mask").index_select(0, order)
        input_ids, expanded = super()._expand_inputs_for_generation(
            expand_size=expand_size, is_encoder_decoder=is_encoder_decoder, input_ids=input_ids, **model_kwargs
        )
        expanded.update(media)
        return input_ids, expanded

    def prepare_inputs_for_generation(
        self, input_ids, use_cache=True, is_first_iteration=False, inputs_embeds=None, **kwargs
    ):
        inputs = super().prepare_inputs_for_generation(
            input_ids,
            use_cache=use_cache,
            is_first_iteration=is_first_iteration,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        if (
            is_first_iteration
            and isinstance(inputs.get("attention_mask"), dict)
            and (inputs.get("pixel_values") is not None or inputs.get("pixel_values_videos") is not None)
        ):
            # Rebuild static-cache prefill masks with the same visual edges as dynamic prefill.
            inputs["attention_mask"] = kwargs.get("attention_mask")
        if use_cache and not is_first_iteration:
            for key in (
                "pixel_values",
                "pixel_values_videos",
                "image_position_ids",
                "video_position_ids",
                "num_frames_per_video",
                "mm_token_type_ids",
                "image_mask",
                "video_mask",
                "audio_mask",
                "input_features",
                "input_features_mask",
                "per_layer_inputs",
                "multimodal_metadata",
            ):
                inputs.pop(key, None)
        elif not use_cache:
            for key in ("mm_token_type_ids", "image_mask", "video_mask", "audio_mask"):
                if (values := inputs.get(key)) is not None and values.shape[-1] < input_ids.shape[-1]:
                    inputs[key] = F.pad(values, (0, input_ids.shape[-1] - values.shape[-1]))
        return inputs


__all__ = [
    "Gemma4AudioModel",
    "Gemma4ForCausalLM",
    "Gemma4ForConditionalGeneration",
    "Gemma4Model",
    "Gemma4PreTrainedModel",
    "Gemma4TextModel",
    "Gemma4VisionModel",
]
