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
# Upstream-Module: transformers.models.glm_moe_dsa.modeling_glm_moe_dsa
# Base-Transformers-Version: 5.27.0

import math
from collections.abc import Callable
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn
from transformers import initialization as init
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import packed_sequence_mask_function
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, auto_docstring, can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import maybe_autocast, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from veomni.models.loss_utils import ForCausalLMLoss

# Additional imports for patches
from veomni.models.modeling_base import VeOmniPreTrainedModel as PreTrainedModel
from veomni.ops import VeomniOp
from veomni.ops.kernels.attention.ulysses import should_apply_ulysses
from veomni.ops.kernels.dsa.mask import (
    copy_dsa_mask_provenance,
    create_standard_causal_mask,
    mark_standard_causal_mask,
    translate_fused_dsa_mask,
)
from veomni.utils.model_outputs import CausalLMOutputWithLogProbs
from veomni.utils.moe_monitor import record_router_indices


# Additional import blocks for patches
create_causal_mask = create_standard_causal_mask


# ======================================================================
# [MODIFIED CLASS] GlmMoeDsaRMSNorm
# Methods patched: __init__, forward
# ======================================================================


class GlmMoeDsaRMSNorm(nn.Module):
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


class GlmMoeDsaRotaryEmbedding(nn.Module):
    @deprecate_kwarg("device", version="5.18")
    def __init__(self, config: GlmMoeDsaConfig, device=None):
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
    def compute_default_rope_parameters(config: GlmMoeDsaConfig, device=None, **kwargs) -> tuple[torch.Tensor, float]:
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
        inv_freq_expanded = (
            self.inv_freq[None, :, None].expand(position_ids.shape[0], -1, 1).to(dtype=torch.float, device=x.device)
        )
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        # Disable any outside autocast context if any, to really force fp32
        with maybe_autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# ======================================================================
# [MODIFIED CLASS] GlmMoeDsaIndexer
# Methods patched: __init__, forward
# ======================================================================


class GlmMoeDsaIndexer(nn.Module):
    """
    DeepSeek Sparse Attention (DSA) indexer for selecting top-k tokens.

    The Indexer has its own lightweight projections (wq_b, wk) separate from the main MLA attention,
    and returns the additive top-k sparse mask directly (`0` at the selected tokens, `-inf` elsewhere);
    the raw top-k indices are only ever scattered into that mask, so they are not surfaced.

    **Cache strategy**: the indexer key cache lives on the per-layer `DynamicCompressedLayer` (or the
    `StaticCompressedLayer` for static caches) inside the shared cache, accessed via
    `cache.update_compressed_states()`.
    """

    def __init__(self, config: "GlmMoeDsaConfig", layer_idx: int):
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx

        self.hidden_size: int = config.hidden_size
        self.n_heads: int = config.index_n_heads
        self.head_dim: int = config.index_head_dim
        self.qk_rope_head_dim: int = config.qk_rope_head_dim
        self.index_topk: int = config.index_topk
        self.q_lora_rank: int = config.q_lora_rank

        self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(self.hidden_size, self.n_heads, bias=False)
        self.softmax_scale = self.head_dim**-0.5
        self.veomni_rope = VeomniOp("rope", "interleave", "eager")
        self.veomni_dsa_indexer = VeomniOp(
            "dsa_indexer",
            "glm",
            config.ops_config.dsa_indexer_implementation,
            site=f"layers.{layer_idx}.indexer",
        )

    @torch.no_grad()
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        q_resid: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        cache: Cache | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        cos, sin = position_embeddings

        q = self.wq_b(q_resid)
        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim)
        q_rot, q_pass = torch.split(q, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)

        k = self.k_norm(self.wk(hidden_states)).unsqueeze(2)
        k_rot, k_pass = torch.split(k, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)

        q_rot, k_rot = self.veomni_rope(q_rot, k_rot, cos, sin, unsqueeze_dim=2)
        q = torch.cat([q_rot, q_pass], dim=-1)
        k = torch.cat([k_rot, k_pass], dim=-1).squeeze(2)

        if cache is not None:
            kv_len = cache.get_seq_length(self.layer_idx)
            layer_cache = cache.layers[self.layer_idx] if hasattr(cache, "layers") else None
            max_cache_len = layer_cache.get_max_length() if layer_cache is not None else -1
            if max_cache_len is not None and max_cache_len > 0:
                write_offset = torch.as_tensor(kv_len - seq_len, device=k.device, dtype=torch.long)
                compression_mask = write_offset.expand(batch_size, max_cache_len + 1)
            else:
                compression_mask = torch.arange(kv_len + 1, device=k.device).expand(batch_size, -1)
            k = cache.update_compressed_states(k, self.layer_idx, compression_mask, seq_len)

        weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float() * (self.n_heads**-0.5)
        kv_len = k.shape[1]
        attention_mask = translate_fused_dsa_mask(
            attention_mask,
            q_len=seq_len,
            kv_len=kv_len,
            fused=self.veomni_dsa_indexer.impl != "eager",
            what="cuDNN GLM sparse-attention indexer",
        )
        # Keep FP32 weights on the eager backend (matching HF 5.27.0); cuDNN
        # expects weights in `q.dtype`.
        indexer_weights = weights if self.veomni_dsa_indexer.impl == "eager" else weights.to(q.dtype)
        return self.veomni_dsa_indexer(
            q,
            k,
            indexer_weights,
            self.index_topk,
            ratio=1,
            qhead_per_kv_head=self.n_heads,
            sm_scale=self.softmax_scale,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=cache is not None,
        ).to(torch.int32)


def yarn_get_mscale(scale=1, mscale=1):
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def yarn_apply_mscale(rope_parameters, scaling):
    if rope_parameters.get("rope_type", "default") != "default":
        mscale_all_dim = rope_parameters.get("mscale_all_dim", 0)
        scaling_factor = rope_parameters["factor"]
        if mscale_all_dim:
            mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
            scaling = scaling * mscale * mscale
    return scaling


# ======================================================================
# [MODIFIED CLASS] GlmMoeDsaAttention
# Methods patched: __init__, forward
# ======================================================================


class GlmMoeDsaAttention(nn.Module):
    """
    DeepSeek-V3 MLA + a DSA indexer, extended with **cross-layer top-k sharing**.

    `config.indexer_types[layer_idx]` decides whether this layer runs its own indexer (`"full"`) or
    reuses the previous full layer's top-k selection (`"shared"`).
    `next_skip_topk` signals that the *next* layer will reuse this
    layer's top-k, so it is propagated upward via `prev_topk_indices`.
    """

    def __init__(self, config: GlmMoeDsaConfig, layer_idx: int):
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.num_heads = config.num_attention_heads

        self.q_lora_rank = config.q_lora_rank
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_head_dim = config.qk_head_dim

        self.is_causal = True

        self.q_proj = (
            nn.Linear(config.hidden_size, self.num_heads * self.qk_head_dim, bias=False)
            if self.q_lora_rank is None
            else None
        )
        self.q_a_proj = (
            nn.Linear(config.hidden_size, config.q_lora_rank, bias=config.attention_bias)
            if self.q_lora_rank is not None
            else None
        )
        self.q_a_layernorm = (
            GlmMoeDsaRMSNorm(config.q_lora_rank, config=config) if self.q_lora_rank is not None else None
        )
        self.q_b_proj = (
            nn.Linear(config.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)
            if self.q_lora_rank is not None
            else None
        )

        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=config.attention_bias,
        )
        self.kv_a_layernorm = GlmMoeDsaRMSNorm(self.kv_lora_rank, config=config)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.scaling = yarn_apply_mscale(config.rope_parameters, self.qk_head_dim ** (-0.5))
        self.skip_topk = config.indexer_types[layer_idx] == "shared"
        self.indexer = None if self.skip_topk else GlmMoeDsaIndexer(config, layer_idx)
        self.veomni_rope = VeomniOp("rope", "interleave", "eager")
        self.veomni_dsa_attention = VeomniOp(
            "dsa_attention",
            "glm",
            config.ops_config.dsa_attention_implementation,
            site=f"layers.{layer_idx}.attn",
        )
        self.veomni_attn = None
        if self.veomni_dsa_attention.impl == "eager":
            # Eager DSA folds the top-k selection into the attention mask, which
            # only the eager and SDPA rows consume; any other row would silently
            # run dense attention.
            attn_impl = config.ops_config.attn_implementation
            if attn_impl not in ("eager", "veomni_eager", "sdpa", "veomni_sdpa"):
                raise ValueError(
                    "GLM-MoE-DSA with dsa_attention_implementation='eager' requires attn_implementation "
                    f"'eager', 'veomni_eager', 'sdpa', or 'veomni_sdpa', got {attn_impl!r}."
                )
            self.veomni_attn = VeomniOp("attention", "standard", attn_impl)

    def expand_kv(self, kv_nope: torch.Tensor, k_rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Expands the compressed latents into key and value states. Args:
            - kv_nope: key + value without positional encoding, shape [batch_size, 1, seqlen, self.kv_lora_rank]
            - k_rot: shared key with positional encoding, shape [batch_size, 1, seqlen, self.qk_rope_head_dim]
        Returns the key and value states, two tensors of shape [batch, num_heads, seq, (k or v)_head_dim].
        """
        batch_size, _, seq_length, _ = kv_nope.shape
        key_shape = (batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim)

        kv_nope = self.kv_b_proj(kv_nope).view(key_shape).transpose(1, 2)
        k_nope, value_states = torch.split(kv_nope, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_rot = k_rot.expand(-1, k_nope.shape[1], -1, -1)  # does not affect the underlying storage

        # Concatenate k_nope and k_rot in a new tensor
        key_states = kv_nope.new_empty(*kv_nope.shape[:-1], self.qk_nope_head_dim + self.qk_rope_head_dim)
        key_states[..., : self.qk_nope_head_dim].copy_(k_nope)
        key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        return key_states, value_states

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache: Cache | None = None,
        position_ids: torch.Tensor | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        batch_size, seq_length = hidden_states.shape[:-1]
        cos, sin = position_embeddings

        if self.q_lora_rank is None:
            query_states = self.q_proj(hidden_states)
            q_resid = None
        else:
            q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
            query_states = self.q_b_proj(q_resid)
        query_states = query_states.view(batch_size, seq_length, -1, self.qk_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(query_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        k_compressed, k_pe = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_compressed = self.kv_a_layernorm(k_compressed)
        k_pe = k_pe.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

        q_pe, k_pe = self.veomni_rope(q_pe, k_pe, cos, sin)

        past_seen_tokens = cache.get_seq_length(self.layer_idx) if cache is not None else 0
        if isinstance(past_seen_tokens, torch.Tensor):
            # StaticCache returns its live cumulative_length counter, which update() mutates in place.
            past_seen_tokens = past_seen_tokens.to(device=hidden_states.device, copy=True)
        eager_attention = self.veomni_dsa_attention.impl == "eager"
        if eager_attention:
            if should_apply_ulysses(skip_ulysses=False):
                # Top-k indices address the local sequence. Gathering Q/K/V inside
                # attention leaves this mask too small, and skip_ulysses would only
                # attend inside each rank.
                raise ValueError(
                    "GLM-MoE-DSA eager top-k attention does not support Ulysses sequence parallelism; "
                    "the top-k mask uses local sequence coordinates and cannot be applied to gathered Q/K/V."
                )
            # Eager keeps Hugging Face's expanded MLA: kv_b_proj K/V on the cache and
            # standard attention over the top-k mask, so it matches HF bitwise.
            query_states = torch.cat((q_nope, q_pe), dim=-1)
            key_states, value_states = self.expand_kv(
                k_compressed.view(batch_size, 1, seq_length, self.kv_lora_rank), k_pe
            )
            if cache is not None:
                key_states, value_states = cache.update(key_states, value_states, self.layer_idx)
        else:
            # Fused DSA consumes MQA compressed latents. Keep them on the shared Cache
            # object (BHSD, concat on seq) instead of module buffers so chunked
            # prefill, independent requests, and reorder_cache share one lifecycle.
            k_pe_states = k_pe
            kv_states = k_compressed.unsqueeze(1)
            if cache is not None:
                k_pe_states, kv_states = cache.update(k_pe_states, kv_states, self.layer_idx)

        if attention_mask is None:
            kv_length = key_states.shape[2] if eager_attention else k_pe_states.shape[2]
            is_standard_cache_shape = isinstance(past_seen_tokens, int) and kv_length == past_seen_tokens + seq_length
            if eager_attention or not is_standard_cache_shape:
                q_positions = torch.arange(seq_length, device=hidden_states.device)[:, None] + past_seen_tokens
                key_positions = torch.arange(kv_length, device=hidden_states.device)[None, :]
                attention_mask = (key_positions <= q_positions)[None, None, :, :]
                if is_standard_cache_shape:
                    attention_mask = mark_standard_causal_mask(attention_mask)

        if self.indexer is not None:
            indexer_mask = (
                attention_mask[:, 0, :, :]
                if attention_mask is not None and attention_mask.dim() == 4
                else attention_mask.unsqueeze(1)
                if attention_mask is not None
                else None
            )
            indexer_mask = copy_dsa_mask_provenance(attention_mask, indexer_mask)
            topk_indices = self.indexer(
                hidden_states,
                q_resid,
                position_embeddings,
                indexer_mask,
                position_ids,
                cache=cache,
            )
        else:
            if prev_topk_indices is None:
                raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
            topk_indices = prev_topk_indices

        if eager_attention:
            # The indexer marks unselectable slots -1. Their keys are already causal-
            # or padding-masked, so scatter them into a spare column and drop it.
            kv_length = key_states.shape[2]
            scatter_indices = torch.where(topk_indices < 0, kv_length, topk_indices).long()
            index_mask = (
                topk_indices.new_ones((batch_size, seq_length, kv_length + 1), dtype=torch.bool)
                .scatter(-1, scatter_indices, False)[..., :kv_length]
                .unsqueeze(1)
            )
            if attention_mask.dtype == torch.bool:
                attention_mask = attention_mask & ~index_mask
            else:
                attention_mask = attention_mask.masked_fill(index_mask, float("-inf"))
            attn_output, attn_weights = self.veomni_attn(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                **kwargs,
            )
            attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
            attn_output = self.o_proj(attn_output)
            return attn_output, attn_weights, topk_indices

        kv_b_weight = self.kv_b_proj.weight.contiguous().view(
            self.num_heads,
            self.qk_nope_head_dim + self.v_head_dim,
            self.kv_lora_rank,
        )
        k_nope_weight = kv_b_weight[:, : self.qk_nope_head_dim, :]
        value_weight = kv_b_weight[:, self.qk_nope_head_dim :, :]
        q_nope_absorbed = torch.einsum("bhsd,hdr->bshr", q_nope, k_nope_weight).contiguous()
        k_pe_kernel = k_pe_states.transpose(1, 2).contiguous()
        kv_cache = kv_states.transpose(1, 2).contiguous()
        output_attentions = bool(kwargs.get("output_attentions", False)) or bool(
            getattr(self.config, "output_attentions", False)
        )
        if output_attentions:
            raise ValueError(
                "flashmla_cudnn GLM sparse attention does not support output_attentions=True; "
                "use the eager implementation."
            )
        attention_mask = translate_fused_dsa_mask(
            attention_mask,
            q_len=seq_length,
            kv_len=k_pe_kernel.shape[1],
            fused=True,
            what="flashmla_cudnn GLM sparse attention",
        )
        attention_dropout = 0.0 if not self.training else self.attention_dropout
        compressed_attn_output = self.veomni_dsa_attention(
            q_pe.transpose(1, 2).contiguous(),
            k_pe_kernel,
            kv_cache,
            q_nope_absorbed,
            topk_indices,
            softmax_scale=self.scaling,
            attention_mask=attention_mask,
            use_cache=cache is not None,
            training=self.training,
            attention_dropout=attention_dropout,
        )
        attn_output = torch.einsum("bshr,hvr->bshv", compressed_attn_output, value_weight)
        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, None, topk_indices


# ======================================================================
# [MODIFIED CLASS] GlmMoeDsaMLP
# Methods patched: __init__, forward
# ======================================================================


class GlmMoeDsaMLP(nn.Module):
    def __init__(self, config, intermediate_size=None):
        nn.Module.__init__(self)
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]
        self.veomni_gated_mlp = VeomniOp("gated_mlp", "standard", config.ops_config.gated_mlp_implementation)

    def forward(self, x):
        return self.veomni_gated_mlp(self, x, activation=self.config.hidden_act)


# ======================================================================
# [MODIFIED CLASS] GlmMoeDsaTopkRouter
# Methods patched: forward
# ======================================================================


class GlmMoeDsaTopkRouter(nn.Module):
    def __init__(self, config: GlmMoeDsaConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_local_experts
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim, dtype=torch.float32))
        self.routed_scaling_factor = config.routed_scaling_factor
        self.num_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.e_score_correction_bias = nn.Buffer(torch.zeros((self.num_experts), dtype=torch.float32))

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, self.hidden_dim)
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            router_logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))
        scores = router_logits.sigmoid()
        scores_for_choice = scores + self.e_score_correction_bias
        group_scores = (
            scores_for_choice.view(-1, self.num_group, self.num_experts // self.num_group)
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, self.num_group, self.num_experts // self.num_group)
            .reshape(-1, self.num_experts)
        )
        scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            topk_weights /= topk_weights.sum(dim=-1, keepdim=True) + 1e-20
        topk_weights = topk_weights * self.routed_scaling_factor
        return router_logits, topk_weights, topk_indices


# ======================================================================
# [PATCHED CLASS] GlmMoeDsaExperts
# Original class replaced with: PatchedDeepseekV3Experts
# Reason: Always call moe_experts VeomniOp on v5 gate_up_proj weights
# ======================================================================
class GlmMoeDsaExperts(nn.Module):
    """Collection of expert weights stored as 3D tensors."""

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_local_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]
        self.activation = config.hidden_act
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
# [MODIFIED CLASS] GlmMoeDsaMoE
# Methods patched: forward
# ======================================================================


class GlmMoeDsaMoE(nn.Module):
    """
    A mixed expert module containing shared experts.
    """

    def __init__(self, config: GlmMoeDsaConfig):
        super().__init__()
        self.config = config
        self.experts = GlmMoeDsaExperts(config)
        self.gate = GlmMoeDsaTopkRouter(config)
        self.shared_experts = GlmMoeDsaMLP(
            config=config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts
        )

    def forward(self, hidden_states):
        residuals = hidden_states
        orig_shape = hidden_states.shape
        _, topk_weights, topk_indices = self.gate(hidden_states)
        record_router_indices(self.gate, topk_indices)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        hidden_states = self.experts(hidden_states, topk_indices, topk_weights).view(*orig_shape)
        hidden_states = hidden_states + self.shared_experts(residuals)
        return hidden_states


# ======================================================================
# [MODIFIED CLASS] GlmMoeDsaDecoderLayer
# Methods patched: __init__
# ======================================================================


class GlmMoeDsaDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: GlmMoeDsaConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = GlmMoeDsaAttention(config, layer_idx)

        self.mlp = GlmMoeDsaMoE(config) if config.mlp_layer_types[layer_idx] == "sparse" else GlmMoeDsaMLP(config)

        self.input_layernorm = GlmMoeDsaRMSNorm(config.hidden_size, config.rms_norm_eps, config=config)
        self.post_attention_layernorm = GlmMoeDsaRMSNorm(config.hidden_size, config.rms_norm_eps, config=config)
        self.veomni_rms_norm_residual_add = VeomniOp(
            "rms_norm", "residual_add", config.ops_config.rms_norm_implementation
        )

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_topk_indices: torch.Tensor | None = None,  # MAIN DIFF with DSV3.2
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states, _, topk_indices = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            prev_topk_indices=prev_topk_indices,  # MAIN DIFF with DSV3.2
            **kwargs,
        )
        hidden_states, residual = self.veomni_rms_norm_residual_add(
            hidden_states,
            residual,
            self.post_attention_layernorm.weight,
            eps=self.post_attention_layernorm.variance_epsilon,
        )
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states, topk_indices


@auto_docstring
class GlmMoeDsaPreTrainedModel(PreTrainedModel):
    config: GlmMoeDsaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["GlmMoeDsaDecoderLayer"]
    _skip_keys_device_placement = ["cache"]
    _supports_flash_attn = False  # flash-mla kernels need a bit more work in the way we enable them!
    _supports_sdpa = True
    _supports_flex_attn = False

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": GlmMoeDsaDecoderLayer,
        "attentions": GlmMoeDsaAttention,
    }
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "gate.weight"]
    _keys_to_ignore_on_load_unexpected = [r"model\.layers\.78.*"]
    _keep_in_fp32_modules = ["indexer.weights_proj"]

    def get_ignore_modules_in_mixed_precision(self):
        """Keep FP32 MoE router weights in a dedicated FSDP unit so decoder layers stay uniform-dtype."""
        return (GlmMoeDsaTopkRouter,)

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, GlmMoeDsaTopkRouter):
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, GlmMoeDsaExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=self.config.initializer_range)
            init.normal_(module.down_proj, mean=0.0, std=self.config.initializer_range)

    @staticmethod
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def create_masks_for_generate(
        config: GlmMoeDsaConfig,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        cache: Cache | None = None,
        position_ids: torch.Tensor | None = None,
        **_,
    ) -> dict[str, torch.Tensor | None]:
        return {
            "indexed_attention": create_causal_mask(
                config=config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache=cache,
                position_ids=position_ids,
            )
        }


# ======================================================================
# [MODIFIED CLASS] GlmMoeDsaModel
# Methods patched: __init__
# ======================================================================


def _cache_empty_flag(cache: Cache | None, device: torch.device) -> bool | torch.Tensor:
    """Return whether ``cache`` has 0 cached tokens without syncing device tensors.

    Returns a Python ``bool`` when known host-side, or a 0-D bool tensor on ``device`` when an
    initialized ``StaticCache`` tracks ``cumulative_length`` as a device tensor (e.g. after
    ``StaticCache.reset()`` or ``early_initialization()``).
    """
    if cache is None:
        return True
    layers = getattr(cache, "layers", None)
    if layers is not None:
        if not layers:
            return True
        layer0 = layers[0]
        if hasattr(layer0, "is_initialized") and not layer0.is_initialized:
            return True
    seq_len = cache.get_seq_length()
    if isinstance(seq_len, torch.Tensor):
        return seq_len.to(device=device) == 0
    return seq_len == 0


@auto_docstring
class GlmMoeDsaModel(GlmMoeDsaPreTrainedModel):
    def __init__(self, config: GlmMoeDsaConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [GlmMoeDsaDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = GlmMoeDsaRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.rotary_emb = GlmMoeDsaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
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

        if inputs_embeds is None:
            inputs_embeds: torch.Tensor = self.embed_tokens(input_ids)

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        # It may already have been prepared by e.g. `generate`
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            # When packed varlen metadata (``cu_seq_lens_q``) is supplied:
            # - drop a known all-ones 2D mask to ``None`` without syncing device tensors
            # - decouple packed document isolation (``and_mask_function``) from whether a
            #   2D mask was passed or dropped, so callers omitting ``position_ids`` still
            #   get cross-document isolation whenever ``cu_seq_lens_q`` has >1 document.
            mask_for_causal = attention_mask
            and_mask_function = None
            cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
            if cu_seq_lens_q is not None and attention_mask is not None and attention_mask.ndim == 2:
                is_all_ones = kwargs.get("attention_mask_is_all_ones")
                if is_all_ones is None and attention_mask.device.type == "cpu":
                    is_all_ones = bool(attention_mask.all())
                if is_all_ones is True:
                    mask_for_causal = None
            if cu_seq_lens_q is not None:
                cache_empty = _cache_empty_flag(cache, inputs_embeds.device)
                if cache_empty is not False:
                    batch_size, seq_len = inputs_embeds.shape[:2]
                    kv_len = seq_len
                    if cache is not None and hasattr(cache, "layers") and cache.layers:
                        max_cache_len = cache.layers[0].get_max_length()
                        if max_cache_len is not None and max_cache_len > kv_len:
                            kv_len = max_cache_len
                    doc_ids = None
                    if batch_size == 1 and torch.is_tensor(cu_seq_lens_q) and cu_seq_lens_q.ndim == 1:
                        if cu_seq_lens_q.numel() > 2:
                            cu_ends = cu_seq_lens_q[1:].to(device=inputs_embeds.device)
                            positions = torch.arange(kv_len, device=inputs_embeds.device, dtype=cu_ends.dtype)
                            doc_ids = torch.searchsorted(cu_ends, positions, right=True).unsqueeze(0)
                    elif (mask_for_causal is not None or cache is not None) and (
                        not (torch.is_tensor(cu_seq_lens_q) and cu_seq_lens_q.ndim == 1)
                        or cu_seq_lens_q.numel() > batch_size + 1
                    ):
                        pos = (
                            position_ids.expand(batch_size, -1)
                            if position_ids.shape[0] != batch_size
                            else position_ids
                        )
                        doc_ids = (torch.diff(pos, prepend=pos[:, :1] - 1, dim=-1) != 1).cumsum(-1)
                        if kv_len > seq_len:
                            doc_ids = F.pad(doc_ids, (0, kv_len - seq_len), value=-1)
                    if doc_ids is not None:
                        base_mask_fn = packed_sequence_mask_function(doc_ids)
                        if isinstance(cache_empty, torch.Tensor):
                            not_empty = ~cache_empty

                            def and_mask_function(batch_idx, head_idx, q_idx, kv_idx, _fn=base_mask_fn, _ne=not_empty):
                                return _ne | _fn(batch_idx, head_idx, q_idx, kv_idx)
                        else:
                            and_mask_function = base_mask_fn
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": mask_for_causal,
                "cache": cache,
                # When ``and_mask_function`` enforces physical document IDs, omit ``position_ids``
                # so HF's ``create_causal_mask`` does not also detect packing and remap the
                # overlay's physical (q_idx, kv_idx) coordinates through ``position_ids``.
                "position_ids": None if and_mask_function is not None else position_ids,
                "and_mask_function": and_mask_function,
            }
            causal_mask_mapping = {"indexed_attention": create_causal_mask(**mask_kwargs)}

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

        topk_indices = None  # MAIN DIFF with DSV3.2
        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states, topk_indices = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                prev_topk_indices=topk_indices,  # MAIN DIFF with DSV3.2
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache,
        )


# ======================================================================
# [MODIFIED CLASS] GlmMoeDsaForCausalLM
# Methods patched: get_parallel_plan, __init__, forward
# ======================================================================


@auto_docstring
class GlmMoeDsaForCausalLM(GlmMoeDsaPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = GlmMoeDsaModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        impl = config.ops_config.cross_entropy_loss_implementation
        self.veomni_ce = VeomniOp("cross_entropy_loss", "standard", impl)
        self.loss_function = partial(ForCausalLMLoss, op=self.veomni_ce)
        self.post_init()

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
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        cache_position (`torch.LongTensor` of shape `(sequence_length)`, *optional*):
            Indices depicting the position of input tokens in the sequence. This is
            retained explicitly for callers that pass it positionally.
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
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
            loss, logits, fused_linear_aux = self.loss_function(
                logits=None,
                labels=labels,
                vocab_size=self.config.vocab_size,
                hidden_states=hidden_states,
                weights=self.lm_head.weight,
                **kwargs,
            )
        else:
            logits = self.lm_head(hidden_states[:, slice_indices, :])

        return CausalLMOutputWithLogProbs(
            loss=loss,
            logits=logits,
            fused_linear_aux=fused_linear_aux,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def get_parallel_plan(self):
        from .parallel_plan import get_parallel_plan as _get_parallel_plan

        return _get_parallel_plan()


__all__ = [
    "GlmMoeDsaPreTrainedModel",
    "GlmMoeDsaModel",
    "GlmMoeDsaForCausalLM",
]
