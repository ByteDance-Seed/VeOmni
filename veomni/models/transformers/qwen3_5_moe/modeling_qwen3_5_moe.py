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
# Upstream-Module: transformers.models.qwen3_5_moe.modeling_qwen3_5_moe
# Base-Transformers-Version: 5.27.0

import itertools
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from transformers import initialization as init
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.integrations import (
    use_kernel_forward_from_hub,
    use_kernel_func_from_hub_with_fallback,
)
from transformers.integrations.accelerate import force_accelerate_hooks
from transformers.masking_utils import create_recurrent_attention_mask
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    CausalLMOutputWithPast,
    MoeModelOutputWithPast,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig,
    Qwen3_5MoeVisionConfig,
)
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, auto_docstring, can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import (
    accepts_precomputed_kwargs,
    maybe_autocast,
    merge_with_config_defaults,
)
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from veomni.distributed.parallel_state import get_parallel_state
from veomni.distributed.sequence_parallel import gather_outputs, slice_input_tensor, sp_pad_and_slice
from veomni.distributed.sequence_parallel.gdn_exchange import coalesced_gather_aligned
from veomni.distributed.sequence_parallel.ulysses import gather_heads_scatter_seq, gather_seq_scatter_heads
from veomni.models.loss_utils import ForCausalLMLoss, load_balancing_loss

# Additional imports for patches
from veomni.models.modeling_base import VeOmniPreTrainedModel as PreTrainedModel
from veomni.models.utils.mask_utils import create_causal_mask
from veomni.ops import VeomniOp
from veomni.utils import logging
from veomni.utils.constants import IGNORE_INDEX, IMAGE_INPUT_INDEX, VIDEO_INPUT_INDEX
from veomni.utils.model_outputs import FusedLinearAuxOutputMixin, MoeCausalLMOutputWithLogProbs
from veomni.utils.moe_monitor import record_router_indices, register_external_record_router
from veomni.utils.moe_router_replay import get_active_replay, maybe_replay_indices


# Additional import blocks for patches
_VEOMNI_VISION_ATTENTION_PATCHED = True

logger = logging.get_logger(__name__)


# ======================================================================
# [HELPERS] Module-level helpers injected via config.add_helper
# ======================================================================


# ── MTP (multi-token prediction) ─────────────────────────────────────────────
def _mtp_loss_weight(text_config):
    """Resolve the MTP loss weight, or None when MTP is disabled."""
    weight = getattr(text_config, "mtp_loss_weight", None)
    if weight is None:
        return None
    weight = float(weight)
    if weight <= 0.0:
        return None
    if int(getattr(text_config, "mtp_num_hidden_layers", 0) or 0) <= 0:
        return None
    return weight


def compute_mtp_loss(mtp_loss_fn, hidden_states, mtp_labels, weights, vocab_size, **kwargs):
    """Compute one token-normalized loss over all MTP depths."""
    if mtp_labels.ndim != 3:
        raise ValueError(
            f"MTP labels must have shape [batch, depth, sequence]; got mtp_labels.shape={tuple(mtp_labels.shape)}."
        )
    if len(hidden_states) != mtp_labels.shape[1]:
        raise ValueError(
            "MTP hidden-state depth must match the label depth; "
            f"got {len(hidden_states)} hidden-state row(s) and {mtp_labels.shape[1]} label row(s)."
        )

    batch_size, num_depths, sequence_length = mtp_labels.shape
    stacked_hidden_states = torch.stack(hidden_states, dim=1)
    flat_hidden_states = stacked_hidden_states.reshape(batch_size * num_depths, sequence_length, -1)
    flat_labels = mtp_labels.reshape(batch_size * num_depths, sequence_length)

    valid_target_count = (flat_labels != IGNORE_INDEX).sum()
    has_valid_target = valid_target_count > 0
    safe_labels = flat_labels.clone()
    safe_labels.reshape(-1)[0] = torch.where(
        has_valid_target,
        safe_labels.reshape(-1)[0],
        safe_labels.new_zeros(()),
    )

    loss_kwargs = dict(kwargs)
    loss_kwargs.pop("shift_labels", None)
    loss_kwargs["num_items_in_batch"] = valid_target_count.clamp_min(1)
    mtp_loss, _, _ = mtp_loss_fn(
        logits=None,
        labels=safe_labels,
        vocab_size=vocab_size,
        hidden_states=flat_hidden_states,
        weights=weights,
        shift_labels=safe_labels,
        **loss_kwargs,
    )
    return mtp_loss * has_valid_target.to(mtp_loss.dtype)


def compute_mtp_router_aux_loss(
    router_loss_fn,
    foundation_router_logits,
    mtp_router_logits,
    attention_mask,
    mtp_labels,
    num_experts,
    top_k,
):
    """Compute one load-balancing loss over trunk and MTP routers with layer-specific masks."""
    if not isinstance(foundation_router_logits, tuple) or not isinstance(mtp_router_logits, tuple):
        raise ValueError("Foundation and MTP router logits must both be tuples when router output is enabled.")
    if mtp_labels.ndim != 3:
        raise ValueError(
            f"MTP labels must have shape [batch, depth, sequence]; got mtp_labels.shape={tuple(mtp_labels.shape)}."
        )

    batch_size, num_depths, sequence_length = mtp_labels.shape
    if len(mtp_router_logits) != num_depths:
        raise ValueError(
            "MTP router-logit depth must match the label depth; "
            f"got {len(mtp_router_logits)} router row(s) and {num_depths} label row(s)."
        )

    combined_router_logits = foundation_router_logits + mtp_router_logits
    expected_tokens = batch_size * sequence_length
    for layer_idx, router_logits in enumerate(combined_router_logits):
        if router_logits.ndim != 2 or router_logits.shape != (expected_tokens, num_experts):
            raise ValueError(
                "Each router-logit tensor must have shape [batch * sequence, num_experts]; "
                f"layer {layer_idx} has shape={tuple(router_logits.shape)}, "
                f"expected=({expected_tokens}, {num_experts})."
            )

    if attention_mask is None:
        foundation_mask = torch.ones(
            (batch_size, sequence_length),
            dtype=torch.bool,
            device=mtp_labels.device,
        )
    else:
        if attention_mask.ndim != 2 or attention_mask.shape != (batch_size, sequence_length):
            raise ValueError(
                "Router attention_mask must have shape [batch, sequence]; "
                f"got attention_mask.shape={tuple(attention_mask.shape)}, "
                f"expected=({batch_size}, {sequence_length})."
            )
        foundation_mask = attention_mask

    foundation_masks = foundation_mask.unsqueeze(0).expand(len(foundation_router_logits), -1, -1)
    mtp_masks = (
        (mtp_labels != IGNORE_INDEX)
        .to(
            device=foundation_mask.device,
            dtype=foundation_mask.dtype,
        )
        .transpose(0, 1)
    )
    layer_attention_mask = torch.cat((foundation_masks, mtp_masks), dim=0)
    # Present all router rows as one logical layer so both the upstream eager
    # implementation (2D masks only) and VeOmni kernels apply the same global
    # load-balancing formula with depth-specific masks.
    flattened_router_logits = (torch.cat(combined_router_logits, dim=0),)
    flattened_attention_mask = layer_attention_mask.flatten(0, 1)
    aux_loss = router_loss_fn(
        flattened_router_logits,
        num_experts,
        top_k,
        flattened_attention_mask,
    )
    return aux_loss, combined_router_logits


def mm_token_type_ids_from_input_ids(input_ids, config):
    # transformers v5 VLMs require `mm_token_type_ids` to compute multimodal
    # RoPE (M-RoPE): text=0, image=1, video=2 per token. HF's processor emits
    # it; VeOmni's data pipeline carries modality only via the multimodal
    # token ids inside `input_ids`, so derive the type ids from those here.
    # `config` selects the token-id namespace and must match `input_ids`: the
    # live model config on the `forward` path, the IMAGE/VIDEO_INPUT_INDEX fake
    # config in the `get_position_id` precompute path. Do not unify the two
    # call sites onto one config.
    mm_token_type_ids = torch.zeros_like(input_ids)
    mm_token_type_ids[input_ids == config.image_token_id] = 1
    mm_token_type_ids[input_ids == config.video_token_id] = 2
    return mm_token_type_ids


def get_position_id(main_func, self, **kwargs):
    # Must be a module-level function for multiprocessing pickle
    # v5 `get_rope_index` requires `mm_token_type_ids`; derive it from
    # `input_ids` when the data pipeline did not pass it explicitly.
    if kwargs.get("mm_token_type_ids") is None and kwargs.get("input_ids") is not None:
        kwargs["mm_token_type_ids"] = mm_token_type_ids_from_input_ids(kwargs["input_ids"], self.config)
    position_ids, rope_deltas = main_func(self, **kwargs)
    return {"position_ids": position_ids, "rope_deltas": rope_deltas}


def collate_multimodal_metadata(batch, sp_pad):
    """Derive ``multimodal_metadata`` for the Qwen3.5-VL-MoE ViT.

    Module-level so ``get_metadata_collate_func`` can hand it to VeOmni's
    collator as a picklable callable (mirrors ``get_position_id``). Runs
    purely on CPU inside the collator after SP padding — every value it
    produces (CPU int tensors / Python ints / lists) is consumed by the ViT
    forward without a host-device sync.

    ``batch`` is the packed (+ SP-padded) batch dict; ``sp_pad`` maps
    ``pixel_values`` / ``pixel_values_videos`` to the number of patch rows
    the SP collator appended. Mutates ``batch`` in place, writing
    ``batch["multimodal_metadata"]``.
    """
    md = {}
    # ViT varlen-attention metadata, derived from the HF processor's
    # ``*_grid_thw`` CPU LongTensor (packed across the batch by the collator
    # via DataCollateInfo pack_dim=0). ``.tolist()`` here is a pure-CPU op —
    # the collator runs in dataloader workers, no host-device sync.
    # Temporal unroll: each (t, h, w) expands to ``t`` cu steps of ``h * w``.
    for modality, grid_key, pad_key in (
        ("image", "image_grid_thw", "pixel_values"),
        ("video", "video_grid_thw", "pixel_values_videos"),
    ):
        grid = batch.get(grid_key)
        if grid is None:
            continue
        grid_list = grid.tolist() if torch.is_tensor(grid) else grid
        if not grid_list:
            continue
        md[f"{modality}_grid_thw_list"] = grid_list
        cu = [0]
        max_hw = 0
        for t, h, w in grid_list:
            hw = h * w
            max_hw = max(max_hw, hw)
            for _ in range(t):
                cu.append(cu[-1] + hw)
        # SP-pad tail: the collator zero-pads pixel_values to SP-divisible;
        # those patches become one synthetic "image" so varlen attention
        # treats them as an independent sequence (mirrors the position_ids==0
        # text-side SP-pad convention). Discarded after the per-rank slice.
        pad = sp_pad.get(pad_key, 0)
        if pad > 0:
            cu.append(cu[-1] + pad)
            max_hw = max(max_hw, pad)
        # device='cpu': this runs in CPU dataloader workers — pin to CPU so a
        # global torch.set_default_device('cuda') can't misallocate it.
        md[f"vit_{modality}_cu_seqlens"] = torch.tensor(cu, dtype=torch.int32, device="cpu")
        md[f"vit_{modality}_max_seqlen"] = max_hw

    if md:
        batch["multimodal_metadata"] = md


# ================================================================
# Helper: _Qwen3_5MoeFakeForPosID  (emitted into the generated file via
# add_helper). Picklable fake `self` used by `get_position_id_func`.
# ================================================================
class _Qwen3_5MoeFakeForPosID(SimpleNamespace):
    """Picklable fake `self` used by `get_position_id_func` — must be a
    module-level class so `get_vision_position_ids` survives the pickle
    round-trip that happens when this object reaches a dataloader worker
    via `multiprocessing.spawn`. Assigning a bound method to a plain
    `SimpleNamespace` instance deadlocks on unpickle (`AttributeError:
    'types.SimpleNamespace' object has no attribute 'get_vision_position_ids'`)
    because pickle reduces a bound method to `getattr(self.__self__, name)`
    and `name` is the very attribute being restored from `__dict__`. As a
    class attribute, the method is resolved via class lookup and never has
    to be pickled."""

    def get_vision_position_ids(self, *args, **kwargs):
        return Qwen3_5MoeModel.get_vision_position_ids(self, *args, **kwargs)


class Qwen3_5MoeVisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.inv_freq = nn.Buffer(inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        return (position_ids.unsqueeze(-1) * self.inv_freq).flatten(1)


class Qwen3_5MoeTextRotaryEmbedding(nn.Module):
    @deprecate_kwarg("device", version="5.18")
    def __init__(self, config: Qwen3_5MoeTextConfig, device=None):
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
        self.mrope_section = config.rope_parameters.get("mrope_section", [11, 11, 10])

    @staticmethod
    @deprecate_kwarg("device", version="5.18")
    def compute_default_rope_parameters(
        config: Qwen3_5MoeTextConfig, device=None, **kwargs
    ) -> tuple[torch.Tensor, float]:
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
        partial_rotary_factor = config.rope_parameters.get("partial_rotary_factor", 1.0)
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        dim = int(head_dim * partial_rotary_factor)

        attention_factor = 1.0  # Unused in this type of RoPE
        # Compute the inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        return inv_freq.to(device), attention_factor

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        # In contrast to other models, Qwen3_5Moe has different position ids for the grids
        # So we expand the inv_freq to shape (3, ...)
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        inv_freq_expanded = (
            self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1).to(x.device)
        )
        position_ids_expanded = position_ids[:, :, None, :].float()  # shape (3, bs, 1, positions)

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    def apply_interleaved_mrope(self, freqs, mrope_section):
        """Apply interleaved MRoPE to 3D rotary embeddings.
        Reorganizes frequency layout from chunked [TTT...HHH...WWW] to
        interleaved [THWTHWTHW...TT], preserving frequency continuity.
        args:
            x: (3, bs, seq_len, head_dim // 2)
            mrope_section: (3,)
        returns:
            x_t: (bs, seq_len, head_dim // 2)
        """
        freqs_t = freqs[0]  # just overwrite the first dimension T
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t


@use_kernel_forward_from_hub("RMSNormGated")
class Qwen3_5MoeRMSNormGated(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.activation = "silu"

    def forward(self, hidden_states, gate=None):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        # Norm before gate
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * ACT2FN[self.activation](gate.to(torch.float32))

        return hidden_states.to(input_dtype)


def apply_mask_to_padding_states(hidden_states, attention_mask):
    """
    Tunes out the hidden states for padding tokens, see https://github.com/state-spaces/mamba/issues/66
    """
    # NOTE: attention mask is a 2D boolean tensor
    if attention_mask is not None:
        dtype = hidden_states.dtype
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)

    return hidden_states


@use_kernel_func_from_hub_with_fallback("causal_conv1d_update", "causal_conv1d")
def causal_conv1d_update(
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    weight: nn.Parameter,
    bias: nn.Parameter | None = None,
    activation: str | None = None,
):
    _, hidden_size, seq_len = hidden_states.shape
    state_len = conv_state.shape[-1]

    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(hidden_states_new[:, :, -state_len:])
    out = F.conv1d(hidden_states_new, weight.unsqueeze(1), bias, padding=0, groups=hidden_size)
    out = out[:, :, -seq_len:]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


@use_kernel_func_from_hub_with_fallback("causal_conv1d_fn", "causal_conv1d")
def causal_conv1d_fn(
    hidden_states: torch.Tensor,
    weight: nn.Parameter,
    bias: nn.Parameter | None = None,
    activation: str | None = None,
    **kwargs,
):
    _, hidden_size, seq_len = hidden_states.shape
    padding = weight.shape[-1] - 1

    out = F.conv1d(
        hidden_states.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=padding,
        groups=hidden_size,
    )[:, :, :seq_len]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


def l2norm(x: torch.FloatTensor, dim: int = -1, eps: float = 1e-6):
    """This function is intended to align with the l2norm implementation in the FLA library."""
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


@use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule", "fla")
def torch_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    # reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    # chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    # for each chunk
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


@use_kernel_func_from_hub_with_fallback("fused_recurrent_gated_delta_rule", "fla")
def torch_recurrent_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    initial_state,
    output_final_state,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = torch.zeros(
        batch_size, num_heads, sequence_length, v_head_dim, dtype=value.dtype, device=value.device
    )
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


# ======================================================================
# [MODIFIED CLASS] Qwen3_5MoeGatedDeltaNet
# Methods patched: __init__, _get_local_conv1d_weight, forward
# ======================================================================


@use_kernel_forward_from_hub("Qwen3_5GatedDeltaNet")
class Qwen3_5MoeGatedDeltaNet(nn.Module):
    def __init__(self, config: Qwen3_5MoeConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = config.hidden_act
        self.act = ACT2FN[config.hidden_act]
        self.layer_norm_epsilon = config.rms_norm_eps

        # QKV
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )

        # time step projection (discretization)
        # instantiate once and copy inv_dt in init_weights of PretrainedModel
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))

        A = torch.empty(self.num_v_heads).uniform_(0.01, 16)
        self.A_log = nn.Parameter(torch.log(A))

        self.norm = Qwen3_5MoeRMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)
        self.veomni_rms_norm_gated = VeomniOp(
            "rms_norm_gated",
            "standard",
            config.ops_config.rms_norm_gated_implementation,
        )
        self.veomni_causal_conv1d = VeomniOp(
            "causal_conv1d",
            "standard",
            config.ops_config.causal_conv1d_implementation,
        )
        self.veomni_chunk_gated_delta_rule = VeomniOp(
            "chunk_gated_delta_rule",
            "standard",
            config.ops_config.chunk_gated_delta_rule_implementation,
        )

        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.layer_type = config.layer_types[layer_idx]

        # Transformers 5.16 exposes the decode fallbacks as module-level torch
        # implementations instead of optional FLA imports. The precomputed-state
        # branch below is still intentionally unsupported, but keep the attributes
        # aligned with upstream for callers that inspect the module.
        self.causal_conv1d_update = causal_conv1d_update
        self.recurrent_gated_delta_rule = torch_recurrent_gated_delta_rule

        self.in_proj_qkv = nn.Linear(self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

    @force_accelerate_hooks("conv1d")
    @deprecate_kwarg("cache_params", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Cache | None = None,
        cache_position: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        # Modification: plumb varlen sequence metadata to FLA / AscendC GDN kernels.
        cu_seq_lens_q: torch.Tensor | None = None,
        cu_seqlens_list: list[int] | None = None,
        chunk_indices: dict | None = None,
        chunk_indices_list: dict | None = None,
        # Modification: shared-prefix plan; the conv and the delta rule run on its compact row.
        shared_prefix_plan=None,
    ):
        if shared_prefix_plan is not None and get_parallel_state().sp_enabled:
            raise NotImplementedError("Shared-prefix training does not support sequence parallelism yet.")
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)

        # Set up dimensions for reshapes later
        batch_size, seq_len, _ = hidden_states.shape

        if cache is not None and cache.is_recording_past(self.layer_idx):
            raise NotImplementedError(
                "Qwen3.5 MoE GatedDeltaNet does not support cache past-recording / assisted decoding rollback yet."
            )

        # Keep single-token cached continuations on the update_conv_state + causal_conv1d +
        # chunk_gated_delta_rule path until fused causal_conv1d_update decode is wired.
        use_precomputed_states = False

        # getting projected states from cache if it exists
        recurrent_state = cache.get_recurrent_state(self.layer_idx, state_idx=0) if cache is not None else None

        mixed_qkv = self.in_proj_qkv(hidden_states)

        z = self.in_proj_z(hidden_states)
        z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)

        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        # Modification: Ulysses SP all-to-all for linear attention heads.
        ulysses_enabled = get_parallel_state().ulysses_enabled
        if ulysses_enabled:
            ulysses_group = get_parallel_state().ulysses_group
            ulysses_size = get_parallel_state().ulysses_size
            ulysses_rank = get_parallel_state().ulysses_rank
            assert self.num_k_heads % ulysses_size == 0 and self.num_v_heads % ulysses_size == 0, (
                f"SP size ({ulysses_size}) must divide num_k_heads ({self.num_k_heads}) "
                f"and num_v_heads ({self.num_v_heads}) for gated deltanet LASP"
            )

            local_num_k_heads = self.num_k_heads // ulysses_size
            local_num_v_heads = self.num_v_heads // ulysses_size
            local_key_dim = self.head_k_dim * local_num_k_heads
            local_value_dim = self.head_v_dim * local_num_v_heads

            # Reshape mixed_qkv to head layout for all-to-all: [B, S_local, D] -> split+reshape to heads
            q_proj, k_proj, v_proj = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            q_proj = q_proj.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
            k_proj = k_proj.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
            v_proj = v_proj.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)

            b = b.reshape(batch_size, seq_len, self.num_v_heads)
            a = a.reshape(batch_size, seq_len, self.num_v_heads)
            if q_proj.dtype == k_proj.dtype == v_proj.dtype == b.dtype == a.dtype:
                q_proj, k_proj, v_proj, b, a = coalesced_gather_aligned(q_proj, k_proj, v_proj, b, a, ulysses_group)
            else:
                q_proj = gather_seq_scatter_heads(q_proj, seq_dim=1, head_dim=2, group=ulysses_group)
                k_proj = gather_seq_scatter_heads(k_proj, seq_dim=1, head_dim=2, group=ulysses_group)
                v_proj = gather_seq_scatter_heads(v_proj, seq_dim=1, head_dim=2, group=ulysses_group)
                b = gather_seq_scatter_heads(b, seq_dim=1, head_dim=2, group=ulysses_group)
                a = gather_seq_scatter_heads(a, seq_dim=1, head_dim=2, group=ulysses_group)

            # Flatten heads back to channels and concat for conv1d: [B, S_full, local_dim]
            q_proj = q_proj.reshape(q_proj.shape[0], q_proj.shape[1], -1)
            k_proj = k_proj.reshape(k_proj.shape[0], k_proj.shape[1], -1)
            v_proj = v_proj.reshape(v_proj.shape[0], v_proj.shape[1], -1)
            mixed_qkv = torch.cat((q_proj, k_proj, v_proj), dim=-1)
        else:
            local_num_k_heads = self.num_k_heads
            local_num_v_heads = self.num_v_heads
            local_key_dim = self.key_dim
            local_value_dim = self.value_dim

        if use_precomputed_states:
            # Modification: keep this disabled until FLA causal_conv1d_update decode path is validated.
            raise NotImplementedError("use_precomputed_states=True is not supported yet for causal_conv1d_update now.")
        else:
            conv_input_len = mixed_qkv.shape[1]
            if cache is not None:
                if cu_seq_lens_q is not None and cu_seq_lens_q.numel() - 1 > batch_size:
                    raise ValueError(
                        "Packed multi-segment `cu_seq_lens_q` is not supported with linear-attention cache."
                    )
                mixed_qkv = cache.update_conv_state(
                    mixed_qkv.transpose(1, 2), self.layer_idx, conv_kernel_size=self.conv_kernel_size
                ).transpose(1, 2)
            # Modification: shard conv1d weights per Ulysses rank to match head-sharded channels.
            if ulysses_enabled:
                conv_weight = self._get_local_conv1d_weight(
                    ulysses_rank=ulysses_rank,
                    local_key_dim=local_key_dim,
                    local_value_dim=local_value_dim,
                )
            else:
                conv_weight = self.conv1d.weight.squeeze(1)
            if shared_prefix_plan is not None:
                # Modification: one varlen call; suffixes take the prefix tail as look-back context.
                mixed_qkv = shared_prefix_plan.causal_conv1d(
                    self.veomni_causal_conv1d,
                    mixed_qkv,
                    weight=conv_weight,
                    bias=self.conv1d.bias,
                    activation=self.activation,
                    seq_idx=None,
                    backend="triton",
                )
            else:
                mixed_qkv = self.veomni_causal_conv1d(
                    mixed_qkv,
                    conv_weight,
                    self.conv1d.bias,
                    None if cache is not None else cu_seq_lens_q,
                    activation=self.activation,
                    seq_idx=None,
                    backend="triton",
                )
            if cache is not None:
                mixed_qkv = mixed_qkv[:, -conv_input_len:]

        query, key, value = torch.split(
            mixed_qkv,
            [
                local_key_dim,
                local_key_dim,
                local_value_dim,
            ],
            dim=-1,
        )

        query = query.reshape(query.shape[0], query.shape[1], local_num_k_heads, self.head_k_dim)
        key = key.reshape(key.shape[0], key.shape[1], local_num_k_heads, self.head_k_dim)
        value = value.reshape(value.shape[0], value.shape[1], local_num_v_heads, self.head_v_dim)

        # Contiguous-ify q/k/v before chunk_gated_delta_rule so views over mixed_qkv
        # have tightly packed token strides (required by FlashQLA and non-GQA paths).
        query = query.contiguous()
        key = key.contiguous()
        value = value.contiguous()

        beta = b.sigmoid()
        # If the model is loaded in fp16, without the .float() here, A might be -inf
        # Modification: slice A_log/dt_bias for local V-heads under Ulysses SP.
        if ulysses_enabled:
            v_head_offset = ulysses_rank * local_num_v_heads
            v_head_slice = slice(v_head_offset, v_head_offset + local_num_v_heads)
            g = -self.A_log[v_head_slice].float().exp() * F.softplus(a.float() + self.dt_bias[v_head_slice])
        else:
            g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

        # Model policy, not a row capability: fla_npu accepts grouped heads as well,
        # but Qwen3.5 keeps the expanded layout; Qwen4-Exp opts in explicitly.
        if self.num_v_heads // self.num_k_heads > 1 and not (
            self.veomni_chunk_gated_delta_rule.impl == "flash_qla" and not use_precomputed_states
        ):
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        if not use_precomputed_states:
            if shared_prefix_plan is not None:
                if self.veomni_chunk_gated_delta_rule.impl == "eager":
                    raise RuntimeError(
                        "Shared-prefix training requires a varlen-capable chunk_gated_delta_rule backend. "
                        "On GPU, set the implementation to 'fla' or 'flash_qla'; on NPU, set it to 'fla' or 'triton'."
                    )
                if self.veomni_chunk_gated_delta_rule.impl == "fla_npu":
                    raise NotImplementedError(
                        "Shared-prefix training requires gradient propagation through recurrent state, "
                        "which the 'fla_npu' backend does not support (it discards dht and returns dh0=None). "
                        "Use the 'triton' backend on NPU, or unset text_config.shared_prefix_training."
                    )
                # Modification: two varlen calls; suffixes start from the prefix state at its last chunk boundary.
                core_attn_out = shared_prefix_plan.gated_delta_rule(
                    self.veomni_chunk_gated_delta_rule, query, key, value, g, beta, use_qk_l2norm_in_kernel=True
                )
                last_recurrent_state = None
            else:
                core_attn_out, last_recurrent_state = self.veomni_chunk_gated_delta_rule(
                    query,
                    key,
                    value,
                    g,
                    beta,
                    recurrent_state,
                    cu_seq_lens_q,
                    output_final_state=cache is not None,
                    use_qk_l2norm_in_kernel=True,
                    cu_seqlens_list=cu_seqlens_list,
                    chunk_indices=chunk_indices,
                    chunk_indices_list=chunk_indices_list,
                )
        else:
            core_attn_out, last_recurrent_state = self.recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=True,
            )

        # Update cache
        if cache is not None:
            cache.update_recurrent_state(last_recurrent_state, self.layer_idx)

        # Modification: gather attention output back to sequence-sharded layout before gated norm.
        if ulysses_enabled:
            core_attn_out = gather_heads_scatter_seq(
                core_attn_out, head_dim=2, seq_dim=1, group=get_parallel_state().ulysses_group
            )

        # reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.veomni_rms_norm_gated(
            core_attn_out,
            z,
            self.norm.weight,
            eps=self.layer_norm_epsilon,
            activation=self.activation,
        )
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

        output = self.out_proj(core_attn_out)
        return output

    def _get_local_conv1d_weight(self, ulysses_rank: int, local_key_dim: int, local_value_dim: int) -> torch.Tensor:
        # Modification: shard depthwise conv1d weights to match head-sharded mixed_qkv channels.
        w_full = self.conv1d.weight.squeeze(1)
        assert w_full.shape[0] == self.key_dim * 2 + self.value_dim, (
            f"conv1d weight dim ({w_full.shape[0]}) must match "
            f"(2 * key_dim + value_dim) ({self.key_dim * 2 + self.value_dim})"
        )
        k_off = ulysses_rank * local_key_dim
        v_off = ulysses_rank * local_value_dim
        w_q = w_full[k_off : k_off + local_key_dim]
        w_k = w_full[self.key_dim + k_off : self.key_dim + k_off + local_key_dim]
        w_v = w_full[2 * self.key_dim + v_off : 2 * self.key_dim + v_off + local_value_dim]
        return torch.cat([w_q, w_k, w_v], dim=0)


# ======================================================================
# [MODIFIED CLASS] Qwen3_5MoeAttention
# Methods patched: __init__, forward
# ======================================================================


class Qwen3_5MoeAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config, layer_idx: int):
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim * 2, bias=config.attention_bias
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
        self.q_norm = Qwen3_5MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps, config=config)
        self.k_norm = Qwen3_5MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps, config=config)
        self.veomni_rope = VeomniOp("rope", "partial", self.config.ops_config.rotary_pos_emb_implementation)
        self.veomni_attn = VeomniOp("attention", "standard", self.config.ops_config.attn_implementation)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache: Cache | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)

        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = self.veomni_rope(query_states, key_states, cos, sin)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx)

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

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)

        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


# ======================================================================
# [MODIFIED CLASS] Qwen3_5MoeMLP
# Methods patched: __init__, forward
# ======================================================================


class Qwen3_5MoeMLP(nn.Module):
    def __init__(self, config, intermediate_size: int):
        nn.Module.__init__(self)
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]
        self.veomni_gated_mlp = VeomniOp("gated_mlp", "standard", config.ops_config.gated_mlp_implementation)

    def forward(self, x):
        return self.veomni_gated_mlp(self, x, activation=self.config.hidden_act)


# ======================================================================
# [PATCHED CLASS] Qwen3_5MoeExperts
# Original class replaced with: PatchedQwen3_5MoeExperts
# Reason: Always call moe_experts VeomniOp on v5 gate_up_proj weights
# ======================================================================
# ── MoE Expert replacement (merged gate_up_proj layout) ─────────────────────────
class Qwen3_5MoeExperts(nn.Module):
    """Collection of expert weights stored as 3D tensors."""

    _veomni_supports_ep_replicas = True
    _veomni_ep_load_balancer = None

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts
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
        balance = self._veomni_ep_load_balancer
        kwargs = {"load_balancer": balance} if balance is not None else {}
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
            **kwargs,
        )


class Qwen3_5MoeTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))

    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)  # (seq_len, num_experts)
        router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)  # (seq_len, top_k)
        router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        router_top_value = router_top_value.to(router_logits.dtype)
        router_scores = router_top_value
        return router_logits, router_scores, router_indices


register_external_record_router(Qwen3_5MoeTopKRouter)


# ======================================================================
# [MODIFIED CLASS] Qwen3_5MoeSparseMoeBlock
# Methods patched: forward
# ======================================================================


class Qwen3_5MoeSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = Qwen3_5MoeTopKRouter(config)
        self.experts = Qwen3_5MoeExperts(config)
        self.shared_expert = Qwen3_5MoeMLP(config, intermediate_size=config.shared_expert_intermediate_size)
        self.shared_expert_gate = torch.nn.Linear(config.hidden_size, 1, bias=False)

    # ── SparseMoeBlock forward (avoid in-place op on autograd Function output) ────
    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_reshaped = hidden_states.view(-1, hidden_dim)
        shared_expert_output = self.shared_expert(hidden_states_reshaped)
        router_logits, routing_weights, selected_experts = self.gate(hidden_states_reshaped)
        # MoE router replay: when an RL framework has installed a manager via
        # ``set_active_replay``, the manager may substitute ``selected_experts``
        # with previously recorded target indices. The manager's sole
        # responsibility is choosing indices; all model-specific post-topk
        # weight math (softmax recompute, gather, renorm, dtype cast) is
        # replicated here so the cross-framework controller stays
        # model-agnostic. transformers v5.8 fixed Qwen3.5-MoE's ``TopKRouter``
        # the same way as Qwen3-MoE (#715): it now returns pre-softmax
        # ``router_logits`` and discards its internal post-softmax matrix after
        # top-k, so we recompute ``softmax`` here to feed the RR contract.
        # Qwen3.5-MoE's native router always renormalizes the top-k probs, so
        # the gathered weights are renormalized unconditionally.
        if get_active_replay() is not None:
            target_dtype = routing_weights.dtype
            routing_scores = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
            selected_experts = maybe_replay_indices(self.gate, routing_scores, selected_experts)
            routing_weights = routing_scores.gather(1, selected_experts)
            routing_weights = routing_weights / routing_weights.sum(-1, keepdim=True)
            routing_weights = routing_weights.to(target_dtype)
        record_router_indices(self.gate, selected_experts)
        expert_output = self.experts(hidden_states_reshaped, selected_experts, routing_weights)

        shared_expert_output = F.sigmoid(self.shared_expert_gate(hidden_states_reshaped)) * shared_expert_output

        # Modification: use out-of-place add instead of `expert_output += shared_expert_output`
        # to avoid "Output of MergedFc1TritonFusedMoeExpertFunctionBackward is a view and is
        # being modified inplace" RuntimeError from PyTorch autograd.
        expert_output = expert_output + shared_expert_output
        expert_output = expert_output.reshape(batch_size, sequence_length, hidden_dim)
        return expert_output, router_logits


# ======================================================================
# [MODIFIED CLASS] Qwen3_5MoeRMSNorm
# Methods patched: __init__, forward
# ======================================================================


class Qwen3_5MoeRMSNorm(nn.Module):
    # ── RMSNorm (always call local qwen3_5 VeomniOp) ─────────────────────────
    def __init__(self, dim: int, eps: float = 1e-6, config=None) -> None:
        nn.Module.__init__(self)
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))
        impl = "eager" if config is None else config.ops_config.rms_norm_implementation
        self.veomni_rms_norm = VeomniOp("rms_norm", "offset", impl)

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return self.veomni_rms_norm(x, self.weight, eps=self.eps)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


def _validate_linear_attention_cache_inputs(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.LongTensor | None,
    cu_seq_lens_q: torch.Tensor | None,
) -> None:
    if cu_seq_lens_q is not None and cu_seq_lens_q.numel() - 1 > hidden_states.shape[0]:
        raise ValueError("Packed multi-segment `cu_seq_lens_q` is not supported with linear-attention cache.")
    if position_ids is not None and position_ids.shape[-1] > 1:
        restarts = position_ids[..., 1:] == 0
        if position_ids.ndim == 3:
            # 3-row (T, H, W) multimodal positions: only a reset of all three coordinates to 0
            # marks a document boundary; spatial/temporal zeros within an image/video patch grid do not.
            restarts = restarts.all(dim=0)
        if (
            isinstance(attention_mask, torch.Tensor)
            and attention_mask.ndim == 2
            and attention_mask.shape == position_ids.shape[-2:]
        ):
            valid = attention_mask.to(device=position_ids.device) != 0
            seen_valid_before = valid.cumsum(dim=-1)[..., :-1] > 0
            restarts = restarts & valid[..., 1:] & seen_valid_before
        if bool(restarts.any()):
            raise ValueError("Packed multi-segment `position_ids` is not supported with linear-attention cache.")


# ======================================================================
# [MODIFIED CLASS] Qwen3_5MoeDecoderLayer
# Methods patched: __init__, forward
# ======================================================================


class Qwen3_5MoeDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.block_type = config.layer_types[layer_idx]
        if self.block_type == "linear_attention":
            self.linear_attn = Qwen3_5MoeGatedDeltaNet(config, layer_idx)
        elif self.block_type == "full_attention":
            self.self_attn = Qwen3_5MoeAttention(config, layer_idx)
        self.mlp = Qwen3_5MoeSparseMoeBlock(config)
        self.input_layernorm = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.post_attention_layernorm = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.veomni_rms_norm_residual_add = VeomniOp(
            "rms_norm", "residual_add_offset", config.ops_config.rms_norm_implementation
        )

    # ── DecoderLayer forward ────────────────────────────────────────────────────────
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> torch.FloatTensor:
        return_router_logits = kwargs.pop("return_router_logits", False)
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Modification: read varlen metadata from kwargs and enforce it for linear-attention varlen kernels.
        cu_seq_lens_q = kwargs.get("cu_seq_lens_q", None)
        assert cu_seq_lens_q is not None or cache is not None, (
            "cu_seq_lens_q must be provided to support varlen Flash Linear Attention, varlen Conv1D,"
            "and to remove the full Flash Attention CPU-GPU sync."
        )
        raw_linear_cu_seq_lens_q = kwargs.pop("linear_attn_cu_seq_lens_q", cu_seq_lens_q)
        linear_cache_positions_validated = kwargs.pop("_linear_cache_positions_validated", False)
        if cache is not None and self.block_type == "linear_attention":
            if not linear_cache_positions_validated:
                _validate_linear_attention_cache_inputs(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cu_seq_lens_q=raw_linear_cu_seq_lens_q,
                )
            linear_attn_cu_seq_lens_q = None
        else:
            linear_attn_cu_seq_lens_q = raw_linear_cu_seq_lens_q
        linear_attn_cu_seqlens_list = kwargs.pop("cu_seqlens_list_q", None)
        linear_attn_chunk_indices = kwargs.pop("chunk_indices_q", None)
        linear_attn_chunk_indices_list = kwargs.pop("chunk_indices_list_q", None)

        # Token Mixer
        if self.block_type == "linear_attention":
            # Modification: pass linear-attention cu_seqlens + precomputed metadata through to Qwen3_5MoeGatedDeltaNet.forward.
            hidden_states = self.linear_attn(
                hidden_states=hidden_states,
                cache=cache,
                cache_position=cache_position,
                attention_mask=attention_mask,
                cu_seq_lens_q=linear_attn_cu_seq_lens_q,
                cu_seqlens_list=linear_attn_cu_seqlens_list,
                chunk_indices=linear_attn_chunk_indices,
                chunk_indices_list=linear_attn_chunk_indices_list,
            )
        elif self.block_type == "full_attention":
            # Self Attention
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        # Fully Connected
        hidden_states, residual = self.veomni_rms_norm_residual_add(
            hidden_states,
            residual,
            self.post_attention_layernorm.weight,
            eps=self.post_attention_layernorm.eps,
        )
        hidden_states = self.mlp(hidden_states)
        # For the MoE layers, we need to unpack
        router_logits = None
        if isinstance(hidden_states, tuple):
            hidden_states, router_logits = hidden_states
        hidden_states = residual + hidden_states
        if return_router_logits:
            return hidden_states, router_logits
        return hidden_states


# ======================================================================
# [HELPERS AFTER] Qwen3_5MoeDecoderLayer
# ======================================================================


class Qwen3_5MoeMTP(nn.Module):
    """Qwen3.5 MoE multi-token predictor with one layer per prediction depth."""

    def __init__(self, config):
        """Build the shared fusion modules and depth-specific decoder layers."""
        super().__init__()
        assert not getattr(config, "mtp_use_dedicated_embeddings", False)
        num_layers = int(config.mtp_num_hidden_layers)
        assert "full_attention" in config.layer_types
        layer_idx = config.layer_types.index("full_attention")
        self.pre_fc_norm_embedding = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.pre_fc_norm_hidden = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.fc = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)
        self.layers = nn.ModuleList([Qwen3_5MoeDecoderLayer(config, layer_idx) for _ in range(num_layers)])
        self.norm = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)

    def forward(
        self, hidden_states, inputs_embeds, position_embeddings, attention_mask=None, position_ids=None, **kwargs
    ):
        """Return recurrent hidden states and optional router logits for every MTP depth."""
        cache = kwargs.pop("cache", None)
        past_key_values = kwargs.pop("past_key_values", None)
        use_cache = kwargs.pop("use_cache", False)
        if cache is not None or past_key_values is not None or use_cache:
            raise ValueError(
                "Qwen3.5 MoE MTP only supports full-sequence objective computation; cached decoding runs in the "
                "inference engine."
            )
        output_router_logits = kwargs.pop("output_router_logits", False)
        depth_hidden_states = []
        depth_router_logits = [] if output_router_logits else None
        for depth, layer in enumerate(self.layers):
            shift = depth + 1
            shifted_embeds = F.pad(inputs_embeds, (0, 0, 0, shift))[:, shift:, :]
            hidden_states = self.fc(
                torch.cat([self.pre_fc_norm_embedding(shifted_embeds), self.pre_fc_norm_hidden(hidden_states)], dim=-1)
            )
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=None,
                use_cache=False,
                return_router_logits=output_router_logits,
                **kwargs,
            )
            if output_router_logits:
                hidden_states, router_logits = hidden_states
                if router_logits is None:
                    raise ValueError(f"MTP depth {depth} returned no router logits.")
                depth_router_logits.append(router_logits)
            hidden_states = self.norm(hidden_states)
            depth_hidden_states.append(hidden_states)
        return tuple(depth_hidden_states), tuple(depth_router_logits) if depth_router_logits is not None else None


class Qwen3_5MoePreTrainedModel(PreTrainedModel):
    config: Qwen3_5MoeConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3_5MoeDecoderLayer", "Qwen3_5MoeVisionBlock"]
    _skip_keys_device_placement = ["cache"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _keys_to_ignore_on_load_unexpected = [r"^mtp.*"]
    _can_record_outputs = {
        "router_logits": OutputRecorder(Qwen3_5MoeTopKRouter, index=0),
        "hidden_states": Qwen3_5MoeDecoderLayer,
        "attentions": Qwen3_5MoeAttention,
    }
    _is_stateful = True
    _can_compile_fullgraph = True

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Qwen3_5MoeGatedDeltaNet):
            init.ones_(module.dt_bias)
            # Lower bound kept away from 0 so log(A) never becomes -inf
            init.copy_(
                module.A_log,
                torch.empty(module.num_v_heads, device=module.A_log.device).uniform_(0.01, 16).log_(),
            )
        # We initialize with 0s to be 1 centered as the RMSNorm here does (1 + weight)
        elif isinstance(module, Qwen3_5MoeRMSNorm):
            init.zeros_(module.weight)
        elif isinstance(module, Qwen3_5MoeExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=self.config.initializer_range)
            init.normal_(module.down_proj, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, Qwen3_5MoeSparseMoeBlock):
            init.normal_(module.gate.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, Qwen3_5MoeVisionRotaryEmbedding):
            inv_freq = 1.0 / (module.theta ** (torch.arange(0, module.dim, 2, dtype=torch.float) / module.dim))
            init.copy_(module.inv_freq, inv_freq)


class Qwen3_5MoeVisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


class Qwen3_5MoeVisionPatchEmbed(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states


class Qwen3_5MoeVisionPatchMerger(nn.Module):
    def __init__(self, config: Qwen3_5MoeVisionConfig, use_postshuffle_norm=False) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x).view(-1, self.hidden_size)
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x


# ======================================================================
# [MODIFIED CLASS] Qwen3_5MoeVisionAttention
# Methods patched: forward, __init__
# ======================================================================


class Qwen3_5MoeVisionAttention(nn.Module):
    # [modified __init__] Bind instance-local attention VeomniOp
    def __init__(self, config: Qwen3_5MoeVisionConfig) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1  # needed for eager attention
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5
        self.config = config
        self.attention_dropout = 0.0
        self.is_causal = False
        # Bind instance-local attention VeomniOp
        self.veomni_rope = VeomniOp("rope", "full", self.config.ops_config.rotary_pos_emb_vision_implementation)
        self.veomni_attn = VeomniOp("attention", "standard", self.config.ops_config.attn_implementation)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        )
        cos, sin = position_embeddings
        query_states, key_states = self.veomni_rope(query_states, key_states, cos, sin)

        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        # Modification: prefer the int max_seqlen pre-computed once in
        # Qwen3_5VisionModel.forward (Patch.5). Fall back to the original
        # GPU-side reduction so this method still works when the model forward
        # has not been patched (e.g. external callers, unit tests).
        max_seqlen = kwargs.pop("vision_max_seqlen", None)
        if max_seqlen is None:
            max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
        attn_output, _ = self.veomni_attn(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask=None,
            scaling=self.scaling,
            dropout=0.0 if not self.training else self.attention_dropout,
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=max_seqlen,
            max_length_k=max_seqlen,
            is_causal=False,
            **kwargs,
        )

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        attn_output = self.proj(attn_output)
        return attn_output


class Qwen3_5MoeVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config, attn_implementation: str = "sdpa") -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3_5MoeVisionAttention(config=config)
        self.mlp = Qwen3_5MoeVisionMLP(config=config)

    @auto_docstring
    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        r"""
        cu_seqlens (`torch.Tensor`):
            Cumulative sequence lengths used for packed variable-length attention in Flash Attention kernels.
        """
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


# ======================================================================
# [MODIFIED CLASS] Qwen3_5MoeVisionModel
# Methods patched: rot_pos_emb, fast_pos_embed_interpolate, forward, dummy_forward
# ======================================================================


class Qwen3_5MoeVisionModel(Qwen3_5MoePreTrainedModel):
    config: Qwen3_5MoeVisionConfig
    input_modalities = ("image", "video")
    _can_record_outputs = {
        "hidden_states": Qwen3_5MoeVisionBlock,
        "attentions": Qwen3_5MoeVisionAttention,
    }
    _no_split_modules = ["Qwen3_5MoeVisionBlock"]

    def __init__(self, config, *inputs, **kwargs) -> None:
        super().__init__(config, *inputs, **kwargs)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen3_5MoeVisionPatchEmbed(
            config=config,
        )

        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        # How the (square) learned position grid is resampled to each image's grid.
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)
        self.interpolation_align_corners = True
        self.interpolation_mode = "bilinear"

        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Qwen3_5MoeVisionRotaryEmbedding(head_dim // 2)

        self.blocks = nn.ModuleList([Qwen3_5MoeVisionBlock(config) for _ in range(config.depth)])
        self.merger = Qwen3_5MoeVisionPatchMerger(
            config=config,
            use_postshuffle_norm=False,
        )

        self.gradient_checkpointing = False

        self.post_init()

    def rot_pos_emb(self, grid_thw) -> torch.Tensor:
        merge_size = self.spatial_merge_size

        # Modification: reuse the host-materialized grid metadata from the caller when available.
        # The upstream body always starts with `grid_thw.tolist()`, which means the patched ViT
        # forward was synchronizing the same tensor twice per call after its own
        # `grid_thw_list = grid_thw.tolist()`. Accept a Python list directly and fall back to
        # `.tolist()` only for non-patched callers that still pass the raw tensor.
        grid_thw_list = grid_thw.tolist() if torch.is_tensor(grid_thw) else grid_thw

        # transformers 5.9 dropped the legacy ``rotary_pos_emb(seqlen: int) -> (seqlen, dim//2)``
        # API in favour of ``rotary_pos_emb(position_ids: Tensor) -> position_ids * inv_freq``
        # (see ``Qwen3_5VisionRotaryEmbedding.forward``). We now hand the full ``pos_ids``
        # tensor in directly; the upstream module's broadcast (``pos_ids * inv_freq``)
        # produces identical math to the old ``freq_table[pos_ids].flatten(1)`` lookup,
        # so the host-side caching optimization is preserved without a max_hw scan.
        device = self.rotary_pos_emb.inv_freq.device
        total_tokens = sum(t * h * w for t, h, w in grid_thw_list)
        pos_ids = torch.empty((total_tokens, 2), dtype=torch.long, device=device)

        offset = 0
        for num_frames, height, width in grid_thw_list:
            merged_h, merged_w = height // merge_size, width // merge_size

            block_rows = torch.arange(merged_h, device=device)  # block row indices
            block_cols = torch.arange(merged_w, device=device)  # block col indices
            intra_row = torch.arange(merge_size, device=device)  # intra-block row offsets
            intra_col = torch.arange(merge_size, device=device)  # intra-block col offsets

            # Compute full-resolution positions
            row_idx = block_rows[:, None, None, None] * merge_size + intra_row[None, None, :, None]
            col_idx = block_cols[None, :, None, None] * merge_size + intra_col[None, None, None, :]

            row_idx = row_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)
            col_idx = col_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)

            coords = torch.stack((row_idx, col_idx), dim=-1)

            if num_frames > 1:
                coords = coords.repeat(num_frames, 1)

            num_tokens = coords.shape[0]
            pos_ids[offset : offset + num_tokens] = coords
            offset += num_tokens

        return self.rotary_pos_emb(pos_ids)

    def fast_pos_embed_interpolate(self, grid_thw):
        """
        Efficient implementation adapted from vLLM's Qwen-VL optimization.

        Key optimizations over standard Transformers implementation:
        1. Computational Efficiency: Reduces bilinear interpolation multiplications from 4 to 1
           per patch using algebraic simplification (w11=dh*dw; w10=dh-w11; w01=dw-w11; w00=1-dh-w01).
        2. Vectorization: Uses torch.meshgrid to compute indices and weights for the entire
           grid at once, avoiding expensive Python loops.

        Original source: https://github.com/vllm-project/vllm/blob/95c0f92/vllm/model_executor/models/qwen3_vl.py#L470
        """

        num_grid_per_side = self.num_grid_per_side
        m_size = self.spatial_merge_size
        hidden_dim = self.pos_embed.embedding_dim

        outputs = []
        dtype = self.pos_embed.weight.dtype
        # Modification: iterate t/h/w as Python ints, never as 0-D GPU scalars (which would make
        # `torch.linspace(steps=h, ...)`, `combined.reshape(h // m_size, ...)` and
        # `combined.expand(t, ...)` each force an implicit `.item()` — several host-device syncs per
        # image; under `set_sync_debug_mode("warn")` this loop was the single largest source of
        # implicit syncs in the Qwen3.5-VL step). `Qwen3_5VisionModel.forward` now materializes the
        # one `grid_thw.tolist()` and shares it with both this helper and the `cu_seqlens` build, so
        # accept a list directly; fall back to `.tolist()` if a raw tensor is still passed in.
        grid_thw_list = grid_thw.tolist() if torch.is_tensor(grid_thw) else grid_thw
        for t, h, w in grid_thw_list:
            h_idxs = torch.linspace(0, num_grid_per_side - 1, h, device=self.device, dtype=torch.float64)
            w_idxs = torch.linspace(0, num_grid_per_side - 1, w, device=self.device, dtype=torch.float64)

            h_floor = h_idxs.to(torch.long)
            w_floor = w_idxs.to(torch.long)
            h_ceil = torch.clamp(h_floor + 1, max=num_grid_per_side - 1)
            w_ceil = torch.clamp(w_floor + 1, max=num_grid_per_side - 1)

            dh = h_idxs - h_floor
            dw = w_idxs - w_floor

            # Create meshgrid view for all h, w vars
            dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
            h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
            h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")

            # original computation of weights
            # w00 = (1 - dh_grid) * (1 - dw_grid)
            # w01 = (1 - dh_grid) * dw_grid
            # w10 = dh_grid * (1 - dw_grid)
            # w11 = dh_grid * dw_grid
            # we reuse w11 here to avoid duplicate
            # dh_grid * dw_grid computation
            w11 = dh_grid * dw_grid
            w10 = dh_grid - w11
            w01 = dw_grid - w11
            w00 = 1 - dh_grid - w01

            h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
            w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
            h_grid_idx = h_grid * num_grid_per_side

            indices = (h_grid_idx + w_grid).reshape(4, -1)
            weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1)
            weights = weights.to(dtype=dtype)

            embeds = self.pos_embed(indices) * weights
            combined = embeds[0] + embeds[1] + embeds[2] + embeds[3]
            combined = combined.reshape(h // m_size, m_size, w // m_size, m_size, hidden_dim)

            combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, hidden_dim)
            repeated = combined.expand(t, -1, -1).reshape(-1, hidden_dim)

            outputs.append(repeated)

        return torch.cat(outputs, dim=0)

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Args:
            hidden_states (`torch.Tensor` of shape `(seq_len, hidden_size)`):
                The final hidden states of the model.
            grid_thw (`torch.Tensor` of shape `(num_images_or_videos, 3)`):
                The temporal, height and width of feature shape of each image in LLM.

        Returns:
            `torch.Tensor`: hidden_states.
        """
        # Precomputed ViT metadata — a per-modality sub-dict Model.forward selects
        # from `multimodal_metadata` and passes as the single `vit_metadata` kwarg.
        # All .get() below fall back to None for callers that bypass MainCollator.
        # See .agents/knowledge/multimodal_metadata.md.
        vit_metadata = kwargs.pop("vit_metadata", None) or {}
        precomputed_grid_thw_list = vit_metadata.get("grid_thw_list")
        precomputed_cu_seqlens = vit_metadata.get("cu_seqlens")
        precomputed_max_seqlen = vit_metadata.get("max_seqlen")

        hidden_states = self.patch_embed(hidden_states)

        # Prefer the precomputed Python list (emitted by the data pipeline);
        # fallback `grid_thw.tolist()` covers callers that bypass MainCollator.
        # ``rot_pos_emb`` and ``fast_pos_embed_interpolate`` are permissive
        # (accept list or tensor) so they reuse the same materialisation.
        grid_thw_list = precomputed_grid_thw_list
        if grid_thw_list is None:
            grid_thw_list = grid_thw.tolist()

        pos_embeds = self.fast_pos_embed_interpolate(grid_thw_list)

        # --- Patch.1: Sequence parallel padding and slicing for position embeddings ---
        if get_parallel_state().sp_enabled:
            # Note: grid_thw records the original, unpadded visual shapes. However, the data collator
            # pads the visual sequence (hidden_states) to a multiple of (sp_size * pad_scale)
            # to support Sequence Parallelism and subsequent spatial merging.
            #
            # pad_scale=4 matches the 4-to-1 spatial merge (2x2 pooling) ratio in the Qwen-VL Vision Tower.
            # We must manually pad and slice the generated position embeddings to ensure they
            # correctly align with the padded and sharded hidden states.
            pos_embeds = sp_pad_and_slice(pos_embeds, dim=0, pad_value=0, pad_scale=4)
        # --- Patch.1 ---

        hidden_states = hidden_states + pos_embeds

        # ``total_seq_len`` is the patch count BEFORE any SP-pad. Derived host-side
        # from grid_thw_list so it stays a plain Python int even when cu_seqlens
        # is precomputed.
        total_seq_len = sum(t * h * w for t, h, w in grid_thw_list)

        # Prefer precomputed cu_seqlens (already includes any sp-pad tail entry
        # appended by the model's ``collate_multimodal_metadata`` collate hook).
        # Fallback builds host-side from grid_thw_list and handles sp-pad inline
        # below — same net behaviour. dtype selection:
        #  - FA2 requires cu_seqlens_q dtype int32
        #  - torch.onnx.export requires cu_seqlens_q same dtype as grid_thw
        # See https://github.com/huggingface/transformers/pull/34852 for context.
        if precomputed_cu_seqlens is not None:
            cu_seqlens = precomputed_cu_seqlens.to(
                hidden_states.device,
                dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
                non_blocking=True,
            )
        else:
            cu_seqlens_list = [0]
            for t, h, w in grid_thw_list:
                frame_len = h * w
                for _ in range(t):
                    cu_seqlens_list.append(cu_seqlens_list[-1] + frame_len)
            cu_seqlens = torch.tensor(
                cu_seqlens_list,
                device=hidden_states.device,
                dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
            )

        rotary_pos_emb = self.rot_pos_emb(grid_thw_list)

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)

        # --- Patch.2: Flatten full-sequence rotary embeddings using the actual total sequence length ---
        # In Sequence Parallelism, hidden_states.size(0) only represents the local shard length.
        # We must use total_seq_len (derived from unpadded grid_thw) to flatten the global
        # rotary_pos_emb. This ensures the embeddings cover the entire original sequence
        # before they are padded and sliced in Patch 3 to match the sharded hidden_states.
        rotary_pos_emb = rotary_pos_emb.reshape(total_seq_len, -1)
        # --- Patch.2 ---

        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        pad_seq_len = 0
        if get_parallel_state().sp_enabled:
            # --- Patch.3: Sequence parallel padding and slicing for sin/cos rotary embeddings ---
            cos, sin = position_embeddings
            # Similar to Patch.1, we pad and slice the rotary embeddings to align with the
            # padded hidden states, using pad_scale=4 to match the 4-to-1 spatial merge ratio.
            cos = sp_pad_and_slice(cos, dim=0, pad_value=0, pad_scale=4)
            sin = sp_pad_and_slice(sin, dim=0, pad_value=0, pad_scale=4)
            position_embeddings = (cos, sin)
            # --- Patch.3 ---

            # --- Patch.4: Pad cu_seqlens to align with the padded hidden_states buffer under SP ---
            # The Data Collator pads hidden_states to a multiple of (sp_size * pad_scale),
            # but cu_seqlens (derived from grid_thw) only covers the original unpadded sequence.
            # We must extend cu_seqlens to cover the entire padded buffer by treating the
            # padding region as an additional "virtual sample". This ensures that varlen
            # kernels (like FlashAttention) process the full buffer, preventing shape
            # mismatches or collective communication hangs during subsequent Sequence
            # Parallel operations (e.g., All-to-All).
            sp_size = get_parallel_state().sp_size
            # Calculate global padding: (local_seq_len * num_ranks) - original_total_len
            # (total_seq_len is already a host int — no `.item()` sync needed here.)
            pad_seq_len = seq_len * sp_size - total_seq_len
            # Precomputed cu_seqlens already has the sp-pad tail entry appended by
            # the model's ``collate_multimodal_metadata`` collate hook; only the
            # fallback path needs to extend it here.
            if pad_seq_len > 0 and precomputed_cu_seqlens is None:
                # Append a new entry to cu_seqlens to include the padding tokens as a final segment
                new_cumsum = cu_seqlens[-1] + pad_seq_len
                cu_seqlens = torch.cat([cu_seqlens, new_cumsum.unsqueeze(0)], dim=0)
            # --- Patch.4 ---

        # --- Patch.5: Pre-compute max_seqlen once on the host ---
        # `flash_attn_varlen_func` expects `max_seqlen_q/k` as Python ints; passing
        # a 0-D GPU tensor forces an `.item()` inside the C++ binding. The HF body
        # of Qwen3_5VisionAttention.forward recomputes `(cu_seqlens[1:] - cu_seqlens[:-1]).max()`
        # per block, costing one host-device sync per ViT block per micro-batch
        # (~32 blocks × micro_batches per step). We hoist the computation here so
        # it happens once per ViT forward and thread the resulting int through
        # `**kwargs` to every block; the patched Qwen3_5VisionAttention.forward
        # picks it up via `vision_max_seqlen` and falls back to the original
        # recompute when the key is absent (so non-VeOmni callers keep working).
        # Gate: `_VEOMNI_VISION_ATTENTION_PATCHED` is set per generated file when
        # Qwen3_5VisionAttention.forward is patched to consume ``vision_max_seqlen``.
        # GPU and NPU both register that consumer.
        if _VEOMNI_VISION_ATTENTION_PATCHED:
            if precomputed_max_seqlen is not None:
                # Collator-side max already accounts for sp-pad; use as-is.
                kwargs["vision_max_seqlen"] = precomputed_max_seqlen
            else:
                max_frame_len = max((h * w for _, h, w in grid_thw_list), default=0)
                kwargs["vision_max_seqlen"] = max(max_frame_len, pad_seq_len)
        # --- Patch.5 ---

        for blk in self.blocks:
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        merged_hidden_states = self.merger(hidden_states)

        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
        )

    def dummy_forward(self):
        """
        # Run a fake ViT forward so every FSDP rank touches the vision tower.
        # This prevents reduce-scatter hangs when some ranks have no real images/videos.
        """
        # 16 patch tokens, each flattened from 3 channels * 2 temporal * 16 * 16 spatial.
        pixel_values = torch.zeros((16, 3 * 2 * 16 * 16), dtype=self.dtype, device=self.device)
        if get_parallel_state().sp_enabled:
            # grid_thw describes the *global* pre-sharded vision grid (H scaled by
            # sp_size): total patch tokens = 1 * (4 * sp_size) * 4 = 16 * sp_size.
            t, h, w = 1, 4 * get_parallel_state().sp_size, 4
        else:
            # Non-SP case: a minimal valid 4x4 patch grid (1 * 4 * 4 = 16 tokens).
            t, h, w = 1, 4, 4
        grid_thw = torch.tensor([[t, h, w]], dtype=torch.int32, device=self.device)

        # Precompute the ViT metadata host-side and pass it straight to forward:
        # dummy_forward runs inside Model.forward, so the collator can't precompute
        # it — but t / h / w are Python ints here, so the dummy ViT forward skips
        # the `grid_thw.tolist()` + cu_seqlens build it would otherwise sync on.
        cu = [0]
        for _ in range(t):
            cu.append(cu[-1] + h * w)
        vit_metadata = {
            "grid_thw_list": [[t, h, w]],
            "cu_seqlens": torch.tensor(cu, dtype=torch.int32, device="cpu"),
            "max_seqlen": h * w,
        }
        return self(hidden_states=pixel_values, grid_thw=grid_thw, vit_metadata=vit_metadata)


@auto_docstring
@dataclass
class Qwen3_5MoeModelOutputWithPast(BaseModelOutputWithPast):
    r"""
    rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
        The rope index difference between sequence length and multimodal rope.
        The attribute is deprecated and will be removed in v5.20, use `model.base_model.rope_deltas` instead.
    """

    rope_deltas: torch.LongTensor | None = None
    router_logits: tuple[torch.FloatTensor] | None = None


# ======================================================================
# [HELPERS AFTER] Qwen3_5MoeModelOutputWithPast
# ======================================================================


@dataclass
class Qwen3_5MoeMTPContextOutput(Qwen3_5MoeModelOutputWithPast):
    mtp_context: dict | None = None


@auto_docstring
@dataclass
class Qwen3_5MoeCausalLMOutputWithPast(CausalLMOutputWithPast):
    r"""
    rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
        The rope index difference between sequence length and multimodal rope.
        The attribute is deprecated and will be removed in v5.20, use `model.base_model.rope_deltas` instead.
    """

    rope_deltas: torch.LongTensor | None = None
    router_logits: tuple[torch.FloatTensor] | None = None
    aux_loss: torch.FloatTensor | None = None


# ======================================================================
# [HELPERS AFTER] Qwen3_5MoeCausalLMOutputWithPast
# ======================================================================


# Surface ``Qwen3_5MoeCausalLMOutputWithLogProbs`` so the patched multimodal
# ``forward`` can return per-token log-probs while preserving ``rope_deltas``.
# See modeling_qwen3_5.py for why @auto_docstring is skipped.
@dataclass
class Qwen3_5MoeCausalLMOutputWithLogProbs(FusedLinearAuxOutputMixin, Qwen3_5MoeCausalLMOutputWithPast):
    r"""
    loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is provided):
        Language modeling loss (for next-token prediction).
    logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, config.vocab_size)`):
        Prediction scores of the language modeling head (scores for each vocabulary token before SoftMax).
    rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
        The rope index difference between sequence length and multimodal rope.
    fused_linear_aux (`FusedLinearAuxOutput`, *optional*):
        Per-token tensors produced by the fused-linear loss path
        (``log_probs`` / ``entropy``; plus ``distillation_losses`` /
        ``student_mass`` / ``teacher_mass`` on the top-k distillation path).
        ``None`` on the plain loss path; populated when ``return_log_probs=True``.
    """


# ======================================================================
# [MODIFIED CLASS] Qwen3_5MoeTextModel
# Methods patched: __init__, forward
# ======================================================================


class Qwen3_5MoeTextModel(Qwen3_5MoePreTrainedModel):
    config: Qwen3_5MoeTextConfig

    def __init__(self, config: Qwen3_5MoeTextConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [Qwen3_5MoeDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.rotary_emb = Qwen3_5MoeTextRotaryEmbedding(config=config)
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
        return_mtp_context: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Qwen3_5MoeModelOutputWithPast:
        """Run the text backbone and expose the inputs required by the MTP head.

        Args:
            return_mtp_context (`bool`, *optional*): Whether to retain the backbone inputs required by the MTP objective.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        # Modification: shared-prefix training runs the decoder stack on a compact row in which
        # every shared prefix appears once; the final hidden states are expanded back below.
        shared_prefix_plan = kwargs.get("shared_prefix_plan", None)
        if shared_prefix_plan is not None:
            if get_parallel_state().sp_enabled:
                raise NotImplementedError("Shared-prefix training does not support sequence parallelism yet.")
            if return_mtp_context or use_cache or cache is not None:
                raise NotImplementedError("Shared-prefix training supports neither MTP nor KV cache.")
            inputs_embeds = shared_prefix_plan.compact(inputs_embeds)
            position_ids = shared_prefix_plan.compact(position_ids, dim=-1)
            attention_mask = None
            for key in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"):
                kwargs.pop(key, None)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = None

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": text_position_ids,
            }
            # --- Patch.1 ---
            # Only build the mask for layer types present in ``self.config.layer_types``
            # and forward ``**kwargs`` into ``create_causal_mask`` for packed sequences.
            causal_mask_mapping = {}
            if "full_attention" in self.config.layer_types:
                causal_mask_mapping["full_attention"] = create_causal_mask(**{**kwargs, **mask_kwargs})
            if "linear_attention" in self.config.layer_types:
                causal_mask_mapping["linear_attention"] = create_recurrent_attention_mask(**mask_kwargs)
            # --- Patch.1 ---

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        if cache is not None and "linear_attention" in self.config.layer_types:
            _validate_linear_attention_cache_inputs(
                hidden_states=hidden_states,
                attention_mask=causal_mask_mapping.get("linear_attention"),
                position_ids=text_position_ids if text_position_ids is not None else position_ids,
                cu_seq_lens_q=kwargs.get("linear_attn_cu_seq_lens_q", kwargs.get("cu_seq_lens_q", None)),
            )
            kwargs["_linear_cache_positions_validated"] = True

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_ids=text_position_ids,
                cache=cache,
                use_cache=use_cache,
                **kwargs,
            )

        # Modification: under shared prefix the compact row is returned; the caller expands it (after the LM
        # head where possible), and backward sums the copies of each shared row.
        hidden_states = self.norm(hidden_states)

        mtp_context = None
        if return_mtp_context:
            mtp_context = {
                "inputs_embeds": inputs_embeds,
                "position_embeddings": position_embeddings,
                "attention_mask": causal_mask_mapping["full_attention"],
                "position_ids": text_position_ids,
            }

        return Qwen3_5MoeMTPContextOutput(
            last_hidden_state=hidden_states,
            cache=cache,
            mtp_context=mtp_context,
        )


# ======================================================================
# [MODIFIED CLASS] Qwen3_5MoeModel
# Methods patched: __init__, get_image_features, get_placeholder_mask, forward
# ======================================================================


@auto_docstring
class Qwen3_5MoeModel(Qwen3_5MoePreTrainedModel):
    base_model_prefix = "model"
    # Reference: fix gemma3 grad acc #37208
    accepts_loss_kwargs = False
    _no_split_modules = ["Qwen3_5MoeDecoderLayer", "Qwen3_5MoeVisionBlock"]

    # NOTE: apply_rotary_pos_emb is NOT replaced with LigerKernel rotary because
    # Qwen3_5Moe uses partial_rotary_factor=0.25 with mrope_interleaved=True.
    # The HF implementation correctly handles partial rotary (applying RoPE only
    # to the first `rotary_dim` dims and passing through the rest), while
    # liger_rotary_pos_emb applies RoPE to the full head_dim, producing incorrect
    # results and NaN in attention output.

    # ── Construct generated vision / text towers ──────────────────────────────────
    def __init__(self, config):
        super().__init__(config)
        self.visual = Qwen3_5MoeVisionModel._from_config(config.vision_config)
        self.language_model = Qwen3_5MoeTextModel._from_config(config.text_config)
        self.rope_deltas = None  # cache rope_deltas here

        # Initialize weights and apply final processing
        self.post_init()

    def get_vision_position_ids(
        self,
        start_position: int,
        grid_thw: list[int, int, int] | torch.Tensor,
        temp_merge_size: int = 1,
        spatial_merge_size: int = 1,
        time_interval: int = 1,
        device: str | torch.device | None = None,
    ):
        """
        Compute 3D positional indices for vision tokens derived from a single image or video input.

        The positions are generated from the input grid defined by temporal (T), height (H), and
        width (W) dimensions. Temporal and spatial dimensions can be downscaled according to the
        merge sizes used in the vision backbone. The resulting positions are offset by `start_position`.

        Args:
            start_position (`int`):
                Offset added to all computed positional indices.
            grid_thw (`Sequence[int]` or `torch.Tensor` of shape `(3,)`):
                The (T, H, W) grid representing the feature layout of the current image or video after patch embedding.
            temp_merge_size (`int`, *optional*):
                Factor by which the temporal dimension is reduced in the backbone. The temporal grid size is divided
                by this value. Defaults to 1.
            spatial_merge_size (`int`, *optional*):
                Factor by which the spatial dimensions (H and W) are reduced in the backbone. Both H and W are divided
                by this value. Defaults to 1.
            time_interval (`int`, *optional*):
                Spacing factor applied between consecutive temporal position indices.Defaults to 1.
            device (`str` or `torch.device`, *optional*):
                Device on which the resulting tensor is allocated. If `None`, uses the current default device.

        Returns:
            torch.LongTensor of shape (3, sequence_length):
                Positional indices for temporal, height, and width dimensions,
                flattened into sequence form and offset by `start_position`.
        """
        llm_grid_t, llm_grid_h, llm_grid_w = (
            grid_thw[0].item() // temp_merge_size,
            grid_thw[1].item() // spatial_merge_size,
            grid_thw[2].item() // spatial_merge_size,
        )

        position_temporal = torch.arange(llm_grid_t, device=device) * time_interval
        position_height = torch.arange(llm_grid_h, device=device) + start_position
        position_width = torch.arange(llm_grid_w, device=device) + start_position

        T_grid, H_grid, W_grid = torch.meshgrid(position_temporal, position_height, position_width, indexing="ij")
        vision_position_ids = torch.stack([T_grid, H_grid, W_grid], dim=0).reshape(3, -1)
        vision_position_ids[0] += start_position  # must be after time_interval multiply
        return vision_position_ids

    def get_rope_index(
        self,
        input_ids: torch.LongTensor,
        mm_token_type_ids: torch.IntTensor,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Difference from Qwen2VL/Qwen2.5VL's get_rope_index:
        - Since Qwen3.5 use timestamps to separate videos, like <t1> <vision_start> <frame1> <vision_end> <t2> <vision_start> <frame2> <vision_end>, the video_grid_thw should also be split too.

        Args:
            input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                Indices of input sequence tokens in the vocabulary. Padding will be ignored by default should you provide
                it.
            mm_token_type_ids (`torch.IntTensor` of shape `(batch_size, sequence_length)`):
                Token type ids matching each modality to a different value in the input sequence, i.e. text (0), image (1), video (2).
            image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
                The temporal, height and width of feature shape of each image in LLM.
            video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
                The temporal, height and width of feature shape of each video in LLM.
            attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
                Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

                - 1 for tokens that are **not masked**,
                - 0 for tokens that are **masked**.

        Returns:
            position_ids (`torch.LongTensor` of shape `(3, batch_size, sequence_length)`)
            mrope_position_deltas (`torch.Tensor` of shape `(batch_size)`)
        """

        # Separate video grid thw into multiple grids because timestamps are used to separate videos.
        if video_grid_thw is not None:
            video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
            video_grid_thw[:, 0] = 1
        spatial_merge_size = self.config.vision_config.spatial_merge_size

        mrope_position_deltas = []
        position_ids = torch.zeros(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        grid_iters = {
            1: iter(image_grid_thw) if image_grid_thw is not None else None,
            2: iter(video_grid_thw) if video_grid_thw is not None else None,
        }

        for batch_idx, current_input_ids in enumerate(input_ids):
            input_token_type = mm_token_type_ids[batch_idx]
            if attention_mask is not None:
                current_input_ids = current_input_ids[attention_mask[batch_idx].bool()]
                input_token_type = input_token_type[attention_mask[batch_idx].bool()]

            input_type_group = []
            for key, group in itertools.groupby(enumerate(input_token_type.tolist()), lambda x: x[1]):
                group = list(group)
                start_index = group[0][0]
                end_index = group[-1][0] + 1
                input_type_group.append((key, start_index, end_index))

            current_pos = 0
            llm_pos_ids_list = []
            for modality_type, start_idx, end_idx in input_type_group:
                # text == 0
                if modality_type == 0:
                    text_len = end_idx - start_idx
                    llm_pos_ids_list.append(
                        torch.arange(text_len, device=input_ids.device).view(1, -1).expand(3, -1) + current_pos
                    )
                    current_pos += text_len
                # image == 1, video == 2
                else:
                    grid_thw = next(grid_iters[modality_type])
                    vision_position_ids = self.get_vision_position_ids(
                        current_pos, grid_thw, 1, spatial_merge_size, device=input_ids.device
                    )
                    llm_pos_ids_list.append(vision_position_ids)
                    current_pos = vision_position_ids.max() + 1
            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            if attention_mask is not None:
                position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = llm_positions.to(position_ids.device)
            else:
                position_ids[:, batch_idx] = llm_positions.to(position_ids.device)
            mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids))
        mrope_position_deltas = torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)
        return position_ids, mrope_position_deltas

    @accepts_precomputed_kwargs(modality="video")
    @can_return_tuple
    @auto_docstring
    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        # Same implementation as for images
        return self.get_image_features(pixel_values_videos, video_grid_thw, **kwargs)

    @accepts_precomputed_kwargs(modality="image")
    @can_return_tuple
    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
        **kwargs,
    ):
        r"""
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.

        Processes images through the vision tower and returns features as a single contiguous tensor.

        Optimization Note:
        We removed the original implementation's 'split' operation that breaks vision
        features into a list of tensors. In VeOmni, we maintain a single flattened tensor
        to support Sequence Parallelism (SP) and FSDP2 efficiently. Keeping features
        contiguous avoids Python list-overhead and enables direct execution of
        vectorized kernels in the main forward pass.

        ``**kwargs`` carries the collator-precomputed ``vit_metadata`` sub-dict
        which is forwarded to the patched ViT forward. See
        .agents/knowledge/multimodal_metadata.md.
        """
        pixel_values = pixel_values.type(self.visual.dtype)
        vision_output: BaseModelOutputWithPooling = self.visual(
            pixel_values, grid_thw=image_grid_thw, return_dict=True, **kwargs
        )
        return vision_output

    def get_placeholder_mask(self, input_ids: torch.LongTensor, **kwargs):
        """
        Identifies positions of multimodal placeholder tokens (images and videos) in input_ids.

        Optimization Note:
        We simplified this method by removing 'inputs_embeds' from the argument list.
        In VeOmni, we primarily rely on 'input_ids' and self-defined placeholder IDs
        (e.g., IMAGE_INPUT_INDEX) instead of original Qwen token IDs. This decoupling
        ensures that the data pipeline remains model-agnostic.
        """
        special_image_mask = input_ids == self.config.image_token_id
        special_video_mask = input_ids == self.config.video_token_id
        return special_image_mask, special_video_mask

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def compute_3d_position_ids(
        self,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        cache: torch.Tensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
    ) -> torch.Tensor | None:
        past_key_values_length = 0 if cache is None else cache.get_seq_length()
        has_multimodal = image_grid_thw is not None or video_grid_thw is not None
        if has_multimodal and mm_token_type_ids is None and input_ids is not None:
            raise ValueError(
                "Multimodal data was passed (via `image_grid_thw` or `video_grid_thw`) but `mm_token_type_ids` is "
                "missing. Please pass `mm_token_type_ids` to the model so that multimodal RoPE (M-RoPE) can be "
                "computed correctly. `mm_token_type_ids` is returned by the processor alongside `input_ids`."
            )
        can_compute_mrope = input_ids is not None and mm_token_type_ids is not None and has_multimodal

        if can_compute_mrope and (self.rope_deltas is None or past_key_values_length == 0):
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                mm_token_type_ids=mm_token_type_ids,
            )
            self.rope_deltas = rope_deltas
        # Use pre-calculated rope-deltas to infer correct 3D position ids during incremental
        # generation (past_key_values_length > 0) or when only inputs_embeds is provided (no input_ids
        # to recompute from). Skip when input_ids is provided without past_key_values to avoid shape
        # mismatches from stale rope_deltas (e.g., training forward pass after generation).
        elif self.rope_deltas is not None and (past_key_values_length > 0 or input_ids is None):
            batch_size, seq_length, _ = inputs_embeds.shape
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids = position_ids.masked_fill(attention_mask == 0, 0)
                position_ids = position_ids.view(1, batch_size, -1).repeat(3, 1, 1).to(inputs_embeds.device)
            else:
                position_ids = torch.arange(past_key_values_length, past_key_values_length + seq_length)
                position_ids = position_ids.view(1, 1, -1).expand(3, batch_size, -1).to(inputs_embeds.device)
            delta = self.rope_deltas.repeat_interleave(batch_size // self.rope_deltas.shape[0], dim=0)
            position_ids = position_ids + delta.to(device=inputs_embeds.device)
        else:
            # Can't build correct 3D positions. Let the model infer it
            position_ids = None
        return position_ids

    @auto_docstring
    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Qwen3_5MoeModelOutputWithPast:
        r"""
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        mm_token_type_ids (`torch.IntTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Token type IDs for multimodal inputs.
        cache_position (`torch.LongTensor`, *optional*):
            Indices depicting the position of the input sequence tokens in the sequence.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        # --- Patch.1: Support Ulysses SP by using pre-computed image and video masks ---
        # We use pre-computed masks to ensure all ranks have a consistent view of multimodal
        # placeholder positions. If masks are not provided, we reconstruct the full sequence
        # via all_gather to compute them locally.
        image_mask = kwargs.get("image_mask", None)
        video_mask = kwargs.get("video_mask", None)

        # if None, calculate mask
        if video_mask is None and image_mask is None:
            if get_parallel_state().sp_enabled:
                input_ids_list = [torch.zeros_like(input_ids) for i in range(get_parallel_state().sp_size)]
                dist.all_gather(input_ids_list, input_ids, group=get_parallel_state().sp_group)
                input_ids = torch.cat(input_ids_list, dim=1)
            image_mask, video_mask = self.get_placeholder_mask(input_ids)
        # --- Patch.1 ---

        # --- Patch.4: Pop pre-computed Flash Attention kwargs to avoid ViT forward re-computation ---
        # The LM-level flash-attention kwargs (`cu_seq_lens_q`, `cu_seq_lens_k`, `max_length_q`, `max_length_k`) are injected for packed-sequence attention. They must not reach the ViT, which computes its own `cu_seqlens`
        flash_attn_kwargs = {}
        flash_attn_kwargs = {}
        for key in ["cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"]:
            if key in kwargs:
                flash_attn_kwargs[key] = kwargs.pop(key)
        # --- Patch.4 ---

        # --- Patch.6 ---
        # Mirror of qwen3_5: unpack per-modality ViT kwargs from
        # `multimodal_metadata` (collator-precomputed) so the patched ViT
        # forward can skip the in-forward .tolist() / cu_seqlens build.
        multimodal_metadata = kwargs.pop("multimodal_metadata", None) or {}
        image_vit_kwargs = {
            "vit_metadata": {
                "grid_thw_list": multimodal_metadata.get("image_grid_thw_list"),
                "cu_seqlens": multimodal_metadata.get("vit_image_cu_seqlens"),
                "max_seqlen": multimodal_metadata.get("vit_image_max_seqlen"),
            }
        }
        video_vit_kwargs = {
            "vit_metadata": {
                "grid_thw_list": multimodal_metadata.get("video_grid_thw_list"),
                "cu_seqlens": multimodal_metadata.get("vit_video_cu_seqlens"),
                "max_seqlen": multimodal_metadata.get("vit_video_max_seqlen"),
            }
        }
        # --- Patch.6 ---

        # --- Patch.1: Support Ulysses SP by transposing layout for multimodal scattering ---
        if get_parallel_state().sp_enabled:
            # Transpose from (batch, local_seq, full_hidden) to (batch, full_seq, local_hidden).
            # This gives each rank visibility over the ENTIRE sequence length, which is
            # necessary to scatter vision features into their correct global positions
            # as defined by the global pre-computed masks.
            inputs_embeds = gather_outputs(inputs_embeds, gather_dim=1, group=get_parallel_state().sp_group)

        # --- Patch.1 ---

        if pixel_values is not None:
            image_outputs: BaseModelOutputWithPooling = self.get_image_features(
                pixel_values, image_grid_thw, return_dict=True, **image_vit_kwargs
            )
            image_embeds = image_outputs.pooler_output

            # --- Patch.1: Shard image_embeds for sequence parallel scatter ---
            if get_parallel_state().sp_enabled:
                # (seq_len // sp_size, hidden_size) to  (seq_len, hidden_size // sp_size)
                image_embeds = gather_outputs(image_embeds, gather_dim=0, group=get_parallel_state().sp_group)

            embeds_image_mask = (
                image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device, non_blocking=True)
            )
            # `masked_scatter` consumes exactly `image_mask.sum()` elements from `image_embeds`, taking the
            # leading rows in order — image-placeholder positions in `input_ids` are laid out in the same
            # order as their vision tokens, and the data collator pads the vision sequence only at the
            # *end*. So any padded vision rows are trailing and simply go unused; no `image_embeds[:n]`
            # slice is needed, which also removes the `image_mask.sum().item()` host-device sync.
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(embeds_image_mask, image_embeds)

            # sequence parallel patch for image_mask
            if get_parallel_state().sp_enabled:
                seq_len = image_mask.shape[1]

                seq_per_rank = seq_len // get_parallel_state().sp_size
                rank_start = get_parallel_state().sp_rank * seq_per_rank
                rank_end = rank_start + seq_per_rank

                image_mask = image_mask[:, rank_start:rank_end]
            # --- Patch.1 ---
        elif get_parallel_state().fsdp_enabled:
            # --- Patch.2: Dummy forward to prevent FSDP reduce-scatter hang on uneven multimodal batches ---
            # add dummy ViT forward to avoid FSDP reduce-scatter hang
            # when some ranks get None pixel_values while others get valid pixel_values
            vision_output = self.visual.dummy_forward()
            fake_embeds = vision_output.pooler_output
            fake_embeds = fake_embeds.mean() * 0.0
            fake_embeds = fake_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds + fake_embeds
            # --- Patch.2 ---

        if pixel_values_videos is not None:
            video_outputs: BaseModelOutputWithPooling = self.get_video_features(
                pixel_values_videos, video_grid_thw, return_dict=True, **video_vit_kwargs
            )
            video_embeds = video_outputs.pooler_output

            # --- Patch.1: Shard video_embeds for sequence parallel scatter ---
            # sequence parallel patch for video embeds
            if get_parallel_state().sp_enabled:
                # (seq_len // sp_size, hidden_size) to  (seq_len, hidden_size // sp_size)
                video_embeds = gather_outputs(video_embeds, gather_dim=0, group=get_parallel_state().sp_group)

            embeds_video_mask = (
                video_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device, non_blocking=True)
            )
            # As with `image_embeds` above: `masked_scatter` uses exactly `video_mask.sum()` leading rows,
            # any collator-padded vision rows are trailing and unused — no `video_embeds[:n]` slice (and no
            # `video_mask.sum().item()` host-device sync) needed.
            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(embeds_video_mask, video_embeds)

            # sequence parallel patch for video_mask
            if get_parallel_state().sp_enabled:
                seq_len = video_mask.shape[1]

                seq_per_rank = seq_len // get_parallel_state().sp_size
                rank_start = get_parallel_state().sp_rank * seq_per_rank
                rank_end = rank_start + seq_per_rank

                video_mask = video_mask[:, rank_start:rank_end]
            # --- Patch.1 ---
        elif get_parallel_state().fsdp_enabled:
            # --- Patch.2: Dummy forward for video encoder to avoid FSDP hang ---
            # add dummy ViT forward to avoid FSDP reduce-scatter hang
            # when some ranks get None pixel_values_videos while others get valid pixel_values_videos
            vision_output = self.visual.dummy_forward()
            fake_embeds = vision_output.pooler_output
            fake_embeds = fake_embeds.mean() * 0.0
            fake_embeds = fake_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds + fake_embeds
            # --- Patch.2 ---

        # --- Patch.1: Final transpose back to standard sequence-sharded layout ---
        if get_parallel_state().sp_enabled:
            # Restore the layout to (batch, local_seq, full_hidden) for subsequent
            # transformer layers, which expect standard Sequence Parallel sharding.
            inputs_embeds = slice_input_tensor(inputs_embeds, dim=1, group=get_parallel_state().sp_group)

        # --- Patch.1 ---

        if position_ids is None:
            # v5 `compute_3d_position_ids` gates M-RoPE on `mm_token_type_ids`
            # via its `can_compute_mrope` check; without it the multimodal
            # branch silently falls through and the call returns `None`,
            # leaving `position_ids=None` for the language model. Derive
            # `mm_token_type_ids` from `input_ids` here so the M-RoPE branch
            # actually runs whenever multimodal grids are present.
            if (
                mm_token_type_ids is None
                and input_ids is not None
                and (image_grid_thw is not None or video_grid_thw is not None)
            ):
                mm_token_type_ids = mm_token_type_ids_from_input_ids(input_ids, self.config)
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache=cache,
                mm_token_type_ids=mm_token_type_ids,
            )
        else:
            # --- Patch.3: Transpose pre-computed position_ids if they follow VeOmni collation format ---
            # When position_ids are pre-computed during data preprocessing (for varlen/packed data),
            # they are typically collated into (batch_size, 3, seq_len) shape. We transpose them
            if position_ids.dim() == 3 and position_ids.shape[1] == 3:
                position_ids = position_ids.transpose(0, 1).contiguous()
            # --- Patch.3 ---

        # --- Patch.4: Restore pre-computed Flash Attention kwargs for language model ---
        kwargs.update(flash_attn_kwargs)
        # --- Patch.4 ---

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            **kwargs,
        )

        output_kwargs = dict(outputs)
        output_kwargs["rope_deltas"] = self.rope_deltas
        if getattr(outputs, "mtp_context", None) is not None:
            return Qwen3_5MoeMTPContextOutput(**output_kwargs)
        return Qwen3_5MoeModelOutputWithPast(**output_kwargs)


def load_balancing_loss_func(
    gate_logits: torch.Tensor | tuple[torch.Tensor] | None,
    num_experts: int | None = None,
    top_k=2,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | int:
    r"""
    Computes auxiliary load balancing loss as in Switch Transformer - implemented in Pytorch.

    See Switch Transformer (https://huggingface.co/papers/2101.03961) for more details. This function implements the loss
    function presented in equations (4) - (6) of the paper. It aims at penalizing cases where the routing between
    experts is too unbalanced.

    Args:
        gate_logits:
            Logits from the `gate`, should be a tuple of model.config.num_hidden_layers tensors of
            shape [batch_size X sequence_length, num_experts].
        num_experts:
            Number of experts
        top_k:
            The number of experts to route per-token, can be also interpreted as the `top-k` routing
            parameter.
        attention_mask (`torch.Tensor`, *optional*):
            The attention_mask used in forward function
            shape [batch_size X sequence_length] if not None.

    Returns:
        The auxiliary loss.
    """
    if gate_logits is None or not isinstance(gate_logits, tuple):
        return 0

    # Accumulate assignment counts and probability sums layer by layer, normalizing at the end,
    # so peak memory stays O(seq_len * num_experts) regardless of the number of layers.
    compute_device = gate_logits[0].device
    tokens_per_expert_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
    router_prob_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
    total_rows = 0.0

    if attention_mask is not None:
        # The same flat mask applies to every layer's [batch_size * sequence_length] rows.
        flat_mask = attention_mask.reshape(-1).to(device=compute_device, dtype=torch.float32)

    for layer_gate in gate_logits:
        routing_weights = torch.nn.functional.softmax(layer_gate.to(compute_device), dim=-1)
        _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
        if attention_mask is None:
            # Count of top-k assignments per expert
            tokens_per_expert_sum = (
                tokens_per_expert_sum + torch.bincount(selected_experts.reshape(-1), minlength=num_experts).float()
            )
            # Sum of routing probabilities per expert
            router_prob_sum = router_prob_sum + routing_weights.float().sum(dim=0)
            total_rows = total_rows + routing_weights.shape[0]
        else:
            # Same reductions, weighted by the attention mask to exclude padding tokens
            tokens_per_expert_sum = tokens_per_expert_sum + torch.zeros(
                num_experts, dtype=torch.float32, device=compute_device
            ).scatter_add_(0, selected_experts.reshape(-1), flat_mask.repeat_interleave(top_k))
            router_prob_sum = router_prob_sum + (routing_weights.float() * flat_mask.unsqueeze(-1)).sum(dim=0)
            total_rows = total_rows + flat_mask.sum()

    tokens_per_expert = tokens_per_expert_sum / total_rows
    router_prob_per_expert = router_prob_sum / total_rows

    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))
    return overall_loss * num_experts


# ======================================================================
# [MODIFIED CLASS] Qwen3_5MoeForCausalLM
# Methods patched: __init__, forward, get_parallel_plan
# ======================================================================


@auto_docstring
class Qwen3_5MoeForCausalLM(Qwen3_5MoePreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}
    config: Qwen3_5MoeTextConfig
    _keys_to_ignore_on_load_unexpected = [r"^mtp.*", r"^model.visual.*"]

    # ── ForCausalLM (always call ForCausalLMLoss + load_balancing_loss) ──────────
    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3_5MoeTextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        impl = config.ops_config.cross_entropy_loss_implementation
        self.veomni_ce = VeomniOp("cross_entropy_loss", "standard", impl)
        self.loss_function = partial(ForCausalLMLoss, op=self.veomni_ce)
        self.veomni_lb = VeomniOp(
            "load_balancing_loss",
            "standard",
            config.ops_config.load_balancing_loss_implementation,
        )
        self.load_balancing_loss = partial(load_balancing_loss, op=self.veomni_lb)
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
        output_router_logits: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeCausalLMOutputWithLogProbs:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.
        cache_position (`torch.LongTensor`, *optional*):
            Indices depicting the position of the input sequence tokens in the sequence.

        Example:

        ```python
        >>> from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM

        >>> model = Qwen3_5MoeForCausalLM.from_pretrained("Qwen/Qwen3-Next-80B-A3B-Instruct")
        >>> tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-Next-80B-A3B-Instruct")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""

        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs: MoeModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        hidden_states = hidden_states[:, slice_indices, :]

        loss = None
        logits = None
        fused_linear_aux = None
        if labels is not None:
            loss, logits, fused_linear_aux = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab_size,
                hidden_states=hidden_states,
                weights=self.lm_head.weight,
                **kwargs,
            )
        else:
            logits = self.lm_head(hidden_states)

        aux_loss = None
        if output_router_logits:
            router_attention_mask = (
                attention_mask if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2 else None
            )
            if (
                get_parallel_state().sp_enabled
                and router_attention_mask is not None
                and router_attention_mask.shape[-1] != outputs.last_hidden_state.shape[1]
            ):
                router_attention_mask = slice_input_tensor(
                    router_attention_mask,
                    dim=-1,
                    padding=False,
                    group=get_parallel_state().sp_group,
                )
            aux_loss = self.load_balancing_loss(
                outputs.router_logits,
                self.config.num_experts,
                self.config.num_experts_per_tok,
                router_attention_mask,
                gather_sequence_parallel=True,
                tail_padding_length=kwargs.get("tail_padding_length_host", 0),
            )
            if isinstance(loss, torch.Tensor) and isinstance(aux_loss, torch.Tensor):
                loss = loss + self.config.router_aux_loss_coef * aux_loss.to(loss.device)

        return MoeCausalLMOutputWithLogProbs(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            fused_linear_aux=fused_linear_aux,
        )

    def get_parallel_plan(self):
        from .parallel_plan import get_causal_lm_parallel_plan as _get_causal_lm_parallel_plan

        return _get_causal_lm_parallel_plan()


# ======================================================================
# [MODIFIED CLASS] Qwen3_5MoeForConditionalGeneration
# Methods patched: get_position_id_func, get_metadata_collate_func, __init__, forward, get_parallel_plan
# ======================================================================


class Qwen3_5MoeForConditionalGeneration(Qwen3_5MoePreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    # Reference: fix gemma3 grad acc #37208
    accepts_loss_kwargs = False
    _tp_plan = {"lm_head": "colwise_gather_output"}

    _fsdp_plan = {"lm_head": "keep_full_weight"}

    # ── ForConditionalGeneration forward (fused loss + aux_loss) ─────────────────────
    def __init__(self, config):
        """Initialize Qwen3.5-MoE conditional generation, bind fused loss, and its optional MTP head."""
        super().__init__(config)
        self.model = Qwen3_5MoeModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        impl = config.ops_config.cross_entropy_loss_implementation
        self.veomni_ce = VeomniOp("cross_entropy_loss", "standard", impl)
        self.loss_function = partial(ForCausalLMLoss, op=self.veomni_ce)
        self.veomni_lb = VeomniOp(
            "load_balancing_loss",
            "standard",
            config.ops_config.load_balancing_loss_implementation,
        )
        self.load_balancing_loss = partial(load_balancing_loss, op=self.veomni_lb)
        self.mtp = None
        weight = _mtp_loss_weight(config.text_config)
        if weight is not None:
            assert not get_parallel_state().sp_enabled, "Qwen3.5 MoE MTP does not support sequence parallel."
            self.mtp = Qwen3_5MoeMTP(config.text_config)
            logger.info_rank0(
                f"Qwen3.5 MoE MTP enabled: {config.text_config.mtp_num_hidden_layers} layer(s), loss weight {weight}."
            )
        self.post_init()

    @auto_docstring
    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        pixel_values_videos (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
            The tensors corresponding to the input videos.
        """
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, **kwargs)

    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        pixel_values (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
            The tensors corresponding to the input images.
        """
        return self.model.get_image_features(pixel_values, image_grid_thw, **kwargs)

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        output_router_logits: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mtp_labels: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Qwen3_5MoeCausalLMOutputWithLogProbs:
        r"""
        cache_position (`torch.LongTensor` of shape `(sequence_length,)`, *optional*):
            Indices depicting the position of the input sequence tokens in the sequence.
        mtp_labels (`torch.LongTensor` of shape `(batch_size, mtp_num_hidden_layers, sequence_length)`, *optional*):
            Target token ids for multi-token prediction heads when `self.mtp` is enabled.
        """
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.text_config.output_router_logits
        )
        requires_mtp_context = self.mtp is not None and labels is not None
        if requires_mtp_context and mtp_labels is None:
            raise ValueError("Qwen3.5 MoE MTP loss requires `mtp_labels` when `labels` are provided.")

        model_kwargs = dict(kwargs)
        model_kwargs["return_mtp_context"] = requires_mtp_context
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            inputs_embeds=inputs_embeds,
            output_router_logits=output_router_logits,
            cache_position=cache_position,
            **model_kwargs,
        )

        hidden_states = outputs[0]
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        hidden_states = hidden_states[:, slice_indices, :]

        loss = None
        logits = None
        fused_linear_aux = None
        if labels is not None:
            loss, logits, fused_linear_aux = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.text_config.vocab_size,
                hidden_states=hidden_states,
                weights=self.lm_head.weight,
                **kwargs,
            )
        else:
            logits = self.lm_head(hidden_states)

        loss_dict = None
        mtp_router_logits = None
        if requires_mtp_context:
            mtp_context = getattr(outputs, "mtp_context", None)
            if mtp_context is None:
                raise RuntimeError("Qwen3.5 MoE MTP context was requested but the language model did not return it.")
            mtp_hidden_states, mtp_router_logits = self.mtp(
                hidden_states=outputs[0],
                inputs_embeds=mtp_context["inputs_embeds"],
                position_embeddings=mtp_context["position_embeddings"],
                attention_mask=mtp_context["attention_mask"],
                position_ids=mtp_context["position_ids"],
                cu_seq_lens_q=kwargs.get("cu_seq_lens_q"),
                cu_seq_lens_k=kwargs.get("cu_seq_lens_k"),
                max_length_q=kwargs.get("max_length_q"),
                max_length_k=kwargs.get("max_length_k"),
                output_router_logits=output_router_logits,
            )
            mtp_loss = compute_mtp_loss(
                self.loss_function,
                mtp_hidden_states,
                mtp_labels,
                weights=self.lm_head.weight,
                vocab_size=self.config.text_config.vocab_size,
                **kwargs,
            )
            weight = _mtp_loss_weight(self.config.text_config)
            loss_dict = {"foundation_loss": loss, "mtp_loss": weight * mtp_loss}

        router_logits = outputs.router_logits
        aux_loss = None
        if output_router_logits:
            if mtp_router_logits is not None:
                aux_loss, router_logits = compute_mtp_router_aux_loss(
                    self.load_balancing_loss,
                    outputs.router_logits,
                    mtp_router_logits,
                    attention_mask,
                    mtp_labels,
                    self.config.text_config.num_experts,
                    self.config.text_config.num_experts_per_tok,
                )
            else:
                aux_loss = self.load_balancing_loss(
                    outputs.router_logits,
                    self.config.text_config.num_experts,
                    self.config.text_config.num_experts_per_tok,
                    attention_mask,
                    gather_sequence_parallel=True,
                    tail_padding_length=kwargs.get("tail_padding_length_host", 0),
                )
            if labels is not None and isinstance(aux_loss, torch.Tensor):
                loss = loss + self.config.text_config.router_aux_loss_coef * aux_loss.to(loss.device)
                if loss_dict is not None:
                    loss_dict["foundation_loss"] = loss

        output = Qwen3_5MoeCausalLMOutputWithLogProbs(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=router_logits,
            rope_deltas=outputs.rope_deltas,
            fused_linear_aux=fused_linear_aux,
        )
        if loss_dict is not None:
            output.loss = loss_dict
        return output

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        # Overwritten -- requires 3D position ids

        text_positions = super()._prepare_position_ids_for_generation(inputs_tensor, model_kwargs)

        # Early exit in case we are continuing generation from past kv. The stored `rope_deltas` come from an earlier
        # call, so if the uncached tokens hold new images or videos their 3D positions have to be computed below.
        past_length = 0
        if (cache := model_kwargs.get("cache")) is not None:
            past_length = cache.get_seq_length()
        mm_token_type_ids = model_kwargs.get("mm_token_type_ids")
        has_new_vision_tokens = mm_token_type_ids is not None and bool(mm_token_type_ids[:, past_length:].any())
        if past_length != 0 and self.model.rope_deltas is not None and not has_new_vision_tokens:
            position_ids = text_positions[None, ...] + self.model.rope_deltas
            return position_ids

        # Otherwise compute 3d position ids for vision tokens and concat with text position ids
        if "input_ids" in model_kwargs and model_kwargs["input_ids"].shape[1] > 0:
            inputs_tensor = model_kwargs["input_ids"]

        is_input_ids = len(inputs_tensor.shape) == 2 and inputs_tensor.dtype in [torch.int, torch.long]
        if (
            is_input_ids
            and model_kwargs.get("mm_token_type_ids") is not None
            and (model_kwargs.get("image_grid_thw") is not None or model_kwargs.get("video_grid_thw") is not None)
        ):
            model_kwargs = {k: v for k, v in model_kwargs.items() if k != "input_ids"}
            vision_positions, rope_deltas = self.model.get_rope_index(inputs_tensor, **model_kwargs)
            self.model.rope_deltas = rope_deltas
        else:
            vision_positions = text_positions.unsqueeze(0).expand(3, -1, -1)
            self.model.rope_deltas = torch.zeros(
                inputs_tensor.shape[0], 1, dtype=torch.long, device=inputs_tensor.device
            )

        # Concatenate "text + vision" positions into [4, bs, seq-len]
        text_positions = text_positions[None, ...]
        position_ids = torch.cat([text_positions, vision_positions], dim=0)

        return position_ids

    def _get_image_nums_and_video_nums(
        self,
        input_ids: torch.LongTensor | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get the number of images and videos for each sample to calculate the separation length of the sample tensor.
        These parameters are not passed through the processor to avoid unpredictable impacts from interface modifications.

        Args:
            input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                Indices of input sequence tokens in the vocabulary.

        Returns:
            image_nums (`torch.LongTensor` of shape `(batch_size, num_images_sample)`)
            video_nums (`torch.LongTensor` of shape `(batch_size, num_videos_sample)`)
        """
        image_token_id = self.config.image_token_id
        video_token_id = self.config.video_token_id
        vision_start_token_id = self.config.vision_start_token_id

        if inputs_embeds is not None:
            vision_start_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.full((), vision_start_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            )[..., 0]
            image_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.full((), image_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            )[..., 0]
            video_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.full((), video_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            )[..., 0]
        else:
            vision_start_mask = input_ids == vision_start_token_id
            image_mask = input_ids == image_token_id
            video_mask = input_ids == video_token_id

        vision_first_mask = torch.roll(vision_start_mask, shifts=1, dims=1)
        image_nums = torch.sum(vision_first_mask & image_mask, dim=1)
        video_nums = torch.sum(vision_first_mask & video_mask, dim=1)

        return image_nums, video_nums

    def _expand_inputs_for_generation(
        self,
        expand_size: int = 1,
        is_encoder_decoder: bool = False,
        input_ids: torch.LongTensor | None = None,
        **model_kwargs,
    ) -> tuple[torch.LongTensor, dict[str, Any]]:
        # Overwritten -- Qwen3_5Moe use timestamps and remove second_per_grid_ts
        # Support for expanding tensors without a batch size dimension
        # e.g., pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw
        # pixel_values.shape[0] is sum(seqlen_images for samples)
        # image_grid_thw.shape[0] is sum(num_images for samples)

        if expand_size == 1:
            return input_ids, model_kwargs

        visual_keys = ["pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"]

        def _expand_dict_for_generation_visual(dict_to_expand):
            image_grid_thw = model_kwargs.get("image_grid_thw", None)
            video_grid_thw = model_kwargs.get("video_grid_thw", None)
            image_nums, video_nums = self._get_image_nums_and_video_nums(
                input_ids, inputs_embeds=model_kwargs.get("inputs_embeds", None)
            )

            # video_nums: (batch_size,)
            # since video_nums is the number of videos in the input dependent on the input_ids(vision_start),
            # but Qwen3_5Moe append vision_start to each frame of each video, so we need to recover the real video_nums according to video_grid_thw
            if video_grid_thw is not None:
                cumulative_frame_counts = torch.cumsum(video_grid_thw[:, 0], dim=0)
                cumulative_token_video_counts = torch.cumsum(video_nums, dim=0)
                # Find video boundaries in cumulative_frame_counts
                video_boundary_indices = torch.searchsorted(cumulative_frame_counts, cumulative_token_video_counts)
                # example: video_boundary_indices = [3, 5] means video_nums = [4, 2]
                video_nums = torch.diff(torch.cat([-video_boundary_indices.new_ones(1), video_boundary_indices]))

            def _repeat_interleave_samples(x, lengths, repeat_times):
                samples = torch.split(x, lengths)
                repeat_args = [repeat_times] + [1] * (x.dim() - 1)
                result = torch.cat([sample.repeat(*repeat_args) for sample in samples], dim=0)
                return result

            for key in dict_to_expand:
                if key == "pixel_values":
                    # split images into samples
                    samples = torch.split(image_grid_thw, list(image_nums))
                    # compute the sequence length of images for each sample
                    lengths = [torch.prod(sample, dim=1).sum() for sample in samples]
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "image_grid_thw":
                    # get the num of images for each sample
                    lengths = list(image_nums)
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "pixel_values_videos":
                    samples = torch.split(video_grid_thw, list(video_nums))
                    lengths = [torch.prod(sample, dim=1).sum() for sample in samples]
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "video_grid_thw":
                    lengths = list(video_nums)
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
            return dict_to_expand

        def _expand_dict_for_generation(dict_to_expand):
            for key in dict_to_expand:
                if key == "position_ids" and dict_to_expand[key].ndim == 3:
                    dict_to_expand[key] = dict_to_expand[key].repeat_interleave(expand_size, dim=1)
                elif (
                    dict_to_expand[key] is not None
                    and isinstance(dict_to_expand[key], torch.Tensor)
                    and key not in visual_keys
                ):
                    dict_to_expand[key] = dict_to_expand[key].repeat_interleave(expand_size, dim=0)
            return dict_to_expand

        model_kwargs = _expand_dict_for_generation_visual(model_kwargs)

        if input_ids is not None:
            input_ids = input_ids.repeat_interleave(expand_size, dim=0)

        model_kwargs = _expand_dict_for_generation(model_kwargs)

        if is_encoder_decoder:
            if model_kwargs.get("encoder_outputs") is None:
                raise ValueError("If `is_encoder_decoder` is True, make sure that `encoder_outputs` is defined.")
            model_kwargs["encoder_outputs"] = _expand_dict_for_generation(model_kwargs["encoder_outputs"])

        return input_ids, model_kwargs

    def get_position_id_func(self):
        fake_config = copy(self.config)
        fake_config.image_token_id = IMAGE_INPUT_INDEX
        fake_config.video_token_id = VIDEO_INPUT_INDEX
        # Use a module-level fake-self class (see `_Qwen3_5MoeFakeForPosID`
        # above) instead of `SimpleNamespace + bound-method on instance`. The
        # bound-method form survives single-process callers but deadlocks on
        # `multiprocessing.spawn`'s pickle round-trip used by the streaming
        # dataloader workers — see the class's docstring for the full rationale.
        fake_model = _Qwen3_5MoeFakeForPosID(config=fake_config)
        return partial(get_position_id, Qwen3_5MoeModel.get_rope_index, fake_model)

    def get_metadata_collate_func(self):
        # collate_multimodal_metadata is a module-level helper (added via
        # add_helper) — a bare function reference is picklable for the DataLoader
        # workers; the Qwen3.5-VL-MoE ViT formula needs no model config.
        return collate_multimodal_metadata

    # ── Expert parallel plan ─────────────────────────────────────────────────────
    def get_parallel_plan(self):
        from .parallel_plan import get_parallel_plan as _get_parallel_plan

        return _get_parallel_plan()


__all__ = [
    "Qwen3_5MoeVisionModel",
    "Qwen3_5MoeTextModel",
    "Qwen3_5MoeModel",
    "Qwen3_5MoeForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
    "Qwen3_5MoePreTrainedModel",
]
