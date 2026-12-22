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
# Upstream-Module: transformers.models.glm5_next.modeling_glm5_next
# Base-Transformers-Version: 5.24.1

import math
import warnings
from collections.abc import Callable
from functools import partial
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import LayerNorm
from transformers import initialization as init
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.integrations import (
    use_kernel_forward_from_hub,
    use_kernel_func_from_hub_with_fallback,
    use_kernelized_func,
)
from transformers.integrations.accelerate import force_accelerate_hooks
from transformers.masking_utils import create_recurrent_attention_mask
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPooling, MoeModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.glm5_next.configuration_glm5_next import (
    Glm5NextConfig,
    Glm5NextTextConfig,
    Glm5NextVisionConfig,
)
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, auto_docstring, can_return_tuple
from transformers.utils.generic import (
    accepts_precomputed_kwargs,
    merge_with_config_defaults,
)
from transformers.utils.output_capturing import OutputRecorder, capture_outputs
from transformers.vision_utils import get_vision_attention_seqlens, get_vision_position_ids

from veomni.distributed.parallel_state import get_parallel_state
from veomni.distributed.sequence_parallel import (
    gather_heads_scatter_seq,
    gather_outputs,
    gather_seq_scatter_heads,
    slice_input_tensor,
    sp_pad_and_slice,
)
from veomni.models.loss_utils import ForCausalLMLoss
from veomni.models.modeling_base import VeOmniPreTrainedModel as PreTrainedModel
from veomni.ops import VeomniOp
from veomni.utils.device import IS_NPU_AVAILABLE
from veomni.utils.model_outputs import MoeCausalLMOutputWithLogProbs
from veomni.utils.moe_monitor import record_router_indices
from veomni.utils.seqlen_pos_transform_utils import packed_sequence_slices_from_cu_seqlens


# ======================================================================
# Module-level helpers
# ======================================================================


# ── VLM helpers: 1D position ids + multimodal metadata ───────────────────
def get_glm5_next_position_ids(
    input_ids: torch.LongTensor,
    attention_mask: torch.Tensor | None = None,
    **kwargs,
) -> dict[str, torch.LongTensor]:
    """GLM-5.3-Flash has no M-RoPE; expose standard 1D position ids to the VLM pipeline."""
    del attention_mask, kwargs
    position_ids = torch.arange(input_ids.shape[-1], dtype=torch.long, device=input_ids.device)
    return {"position_ids": position_ids.unsqueeze(0).expand(input_ids.shape[0], -1)}


def _vision_position_ids_from_grid_list(
    grid_thw_list: list,
    spatial_merge_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Host-list twin of ``get_vision_position_ids(..., include_temporal=False)``.

    Avoids ``grid_thw.tolist()`` / device merge-size syncs when the collator already
    shipped a Python grid list. Temporal axis is expanded with ``.repeat(t, 1)`` in
    the same order as the transformers helper.
    """
    merge_size = int(spatial_merge_size)
    position_ids = []
    for t, h, w in grid_thw_list:
        t, h, w = int(t), int(h), int(w)
        hpos_ids, wpos_ids = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        block_shape = (h // merge_size, merge_size, w // merge_size, merge_size)
        hpos_ids = hpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        wpos_ids = wpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        position_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
    return torch.cat(position_ids, dim=0)


def _reject_switch_style_router_aux(
    output_router_logits: bool | None,
    *,
    config_flag: bool,
) -> None:
    """Refuse Switch-style LB on GLM-5.3-Flash's sigmoid + bias router (constraint 8d)."""
    if output_router_logits or config_flag:
        raise ValueError(
            "glm5_next router auxiliary loss is disabled: the shared Switch-style "
            "load_balancing_loss applies softmax + its own top-k, which does not match "
            "GLM-5.3-Flash's sigmoid routing with e_score_correction_bias / group top-k. "
            "Keep output_router_logits=false until a model-specific balancing loss lands."
        )


def _reject_unsupported_context_parallel() -> None:
    """CP would shard the sequence without a gather path for KDA/DSA."""
    if get_parallel_state().cp_size > 1:
        raise ValueError("glm5_next does not support context parallelism (cp_size > 1). Set accelerator.cp_size=1.")


def _ulysses_head_shard_meta(num_heads: int, *, what: str) -> tuple[int, int, int]:
    """Return ``(ulysses_size, ulysses_rank, local_heads)`` or raise if heads do not shard."""
    parallel_state = get_parallel_state()
    sp_size = int(parallel_state.ulysses_size)
    if num_heads % sp_size != 0:
        raise ValueError(f"glm5_next Ulysses SP requires {what} ({num_heads}) divisible by ulysses_size ({sp_size})")
    return sp_size, int(parallel_state.ulysses_rank), num_heads // sp_size


def _host_tail_padding_length(kwargs: dict) -> int:
    """Return the known SP/pad tail length without touching accelerator tensors.

    Prefer ``tail_padding_length_host`` (Python int from the collator). A CPU
    ``tail_padding_length`` tensor is accepted for direct callers. An
    accelerator tensor is ignored rather than synchronized: host slices must
    then already be content-only, or the pad segment will count as a sample.
    """
    host = kwargs.get("tail_padding_length_host")
    if host is not None:
        return int(host)
    value = kwargs.get("tail_padding_length", 0)
    if value is None:
        return 0
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            return 0
        return int(value.item())
    return int(value)


def _resolve_attention_mask_all_ones(attention_mask, hint: bool | None) -> bool | None:
    """Resolve the host mask flag once at the model boundary.

    The collator precomputes ``attention_mask_is_all_ones`` on CPU; a caller
    that bypasses it is validated once here so the fused DSA rows never inspect
    device tensor values in the per-layer forward (which would sync).
    """
    if hint is not None:
        return hint
    if attention_mask is None:
        return True
    if isinstance(attention_mask, dict):
        masks = []
        seen = set()
        for value in attention_mask.values():
            if isinstance(value, torch.Tensor) and id(value) not in seen:
                seen.add(id(value))
                masks.append(value)
        if not masks:
            return True
        return all(bool(mask.all()) for mask in masks)
    if isinstance(attention_mask, torch.Tensor):
        return bool(attention_mask.all()) if attention_mask.dim() == 2 else None
    return None


def _reject_fused_dsa_dense_mask(
    attention_mask,
    dsa_attention_implementation: str,
    dsa_indexer_implementation: str,
) -> None:
    """Refuse dense masks the fused DSA rows cannot consume without silently dropping them.

    ``create_recurrent_attention_mask`` drops non-2-D masks and the model then
    builds an all-ones mask; with fused sparse FlashMLA that would let queries
    attend keys the caller explicitly blocked. Fused rows therefore require a
    plain 2-D ``[B, S]`` padding mask.
    """
    if dsa_attention_implementation in (None, "eager") and dsa_indexer_implementation in (None, "eager"):
        return
    if attention_mask is None:
        return
    if isinstance(attention_mask, dict):
        masks = [value for value in attention_mask.values() if isinstance(value, torch.Tensor)]
    elif isinstance(attention_mask, torch.Tensor):
        masks = [attention_mask]
    else:
        return
    if any(mask.dim() != 2 for mask in masks):
        raise ValueError(
            "GLM fused DSA rows only support a 2-D [B, S] padding mask; dense 4-D / sliding-window "
            "masks are not forwarded to the fused rows. Use dsa_attention_implementation='eager' and "
            "dsa_indexer_implementation='eager' with a dense mask."
        )


def _validate_glm_packed_sequence_slices(
    slices: tuple[tuple[int, int], ...],
    sequence_length: int,
) -> tuple[tuple[int, int], ...]:
    """Validate host TND slices for GLM-5.3-Flash with model-specific errors."""
    if not slices:
        raise ValueError(f"glm5_next packed sequence slices cannot be empty for length {sequence_length}.")
    boundaries = [slices[0][0], *(end for _, end in slices)]
    if boundaries[0] != 0 or boundaries[-1] != sequence_length:
        raise ValueError(
            f"glm5_next packed sequence slices must span the full sequence length {sequence_length}; got {boundaries}."
        )
    if any(end <= start for start, end in slices):
        raise ValueError(f"glm5_next packed sequence slices must be non-empty; got {slices}.")
    if any(slices[index][1] != slices[index + 1][0] for index in range(len(slices) - 1)):
        raise ValueError(f"glm5_next packed sequence slices must be contiguous; got {slices}.")
    return slices


def _resolve_glm_packed_sequence_slices(kwargs: dict, sequence_length: int) -> tuple[tuple[int, int], ...] | None:
    """Resolve packed TND slices from host tuples, copying accelerator cu_seqlens at most once.

    The model boundary calls this once before the DSA layers so an accelerator
    ``cu_seq_lens_q`` fallback cannot synchronize on every layer; layers receive
    the validated host tuples through ``kwargs``.
    """
    slices = kwargs.get("packed_sequence_slices")
    if slices is not None:
        resolved = tuple((int(start), int(end)) for start, end in slices)
    else:
        cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
        if cu_seq_lens_q is None:
            return None
        if not isinstance(cu_seq_lens_q, torch.Tensor):
            cu_seq_lens_q = torch.as_tensor(cu_seq_lens_q, dtype=torch.long)
        host = cu_seq_lens_q if cu_seq_lens_q.device.type == "cpu" else cu_seq_lens_q.detach().cpu()
        try:
            resolved = packed_sequence_slices_from_cu_seqlens(host)
        except ValueError as exc:
            raise ValueError(f"glm5_next packed cu_seq_lens_q is invalid: {exc}") from exc
    return _validate_glm_packed_sequence_slices(resolved, sequence_length)


def _reject_packed_multi_sample_batch(kwargs: dict) -> None:
    """Fail fast when multiple samples share one packed row.

    KDA keeps a recurrent state across the whole row and DSA visibility is only
    causal+padding, so packed multi-sample batches silently leak across samples.
    Prefer the collator's host-side ``packed_sequence_slices`` (no device sync);
    fall back to ``cu_seq_lens_q`` for direct callers. Ignore a known SP/pad tail.
    """
    tail_pads = _host_tail_padding_length(kwargs)

    slices = kwargs.get("packed_sequence_slices")
    if slices is not None:
        segs = [(int(start), int(end)) for start, end in slices]
        if tail_pads > 0 and segs and (segs[-1][1] - segs[-1][0]) == tail_pads:
            segs = segs[:-1]
        num_samples = sum(1 for start, end in segs if end > start)
    else:
        cu = kwargs.get("cu_seq_lens_q")
        if cu is None:
            return
        if not isinstance(cu, torch.Tensor):
            cu = torch.as_tensor(cu, dtype=torch.long)
        elif cu.device.type != "cpu":
            # ``numel`` is shape metadata — no device sync. Without host slices
            # we cannot prove a trailing segment is padding (reading segment
            # lengths would sync), so only accept an unambiguous single sample
            # ``[0, S]``. SP/pad layouts must supply ``packed_sequence_slices``.
            if cu.numel() <= 2:
                return
            raise ValueError(
                "glm5_next does not support packed multi-sample batches "
                f"(accelerator cu_seq_lens_q has {int(cu.numel())} boundaries without "
                "host packed_sequence_slices): KDA recurrent state and DSA "
                "visibility ignore pack boundaries. Pass packed_sequence_slices "
                "from the collator, or keep one sample per row."
            )
        seg_lens = torch.diff(cu)
        if tail_pads > 0 and seg_lens.numel() > 0 and int(seg_lens[-1].item()) == tail_pads:
            seg_lens = seg_lens[:-1]
        num_samples = int((seg_lens > 0).sum().item())

    if num_samples > 1:
        raise ValueError(
            f"glm5_next does not support packed multi-sample batches "
            f"({num_samples} samples share a row): KDA recurrent state and DSA "
            f"visibility ignore pack boundaries. Keep train.dyn_bsz=false and "
            f"train.micro_batch_size=1 (one sample per row)."
        )


_DSA_LAYER_TYPES = ("indexed_attention", "deepseek_sparse_attention")


def _validate_glm5_next_text_layer_tables(config: Glm5NextTextConfig) -> None:
    """Construct-time checks for layer / MLP / indexer schedule tables."""
    n = config.num_hidden_layers
    for name in ("layer_types", "mlp_layer_types", "indexer_types"):
        table = getattr(config, name)
        if len(table) != n:
            raise ValueError(f"config.{name} length {len(table)} != num_hidden_layers={n}")
    for i, (layer_type, indexer_type) in enumerate(zip(config.layer_types, config.indexer_types, strict=True)):
        if layer_type not in _DSA_LAYER_TYPES or indexer_type != "shared":
            continue
        if i == 0 or config.layer_types[i - 1] not in _DSA_LAYER_TYPES or config.indexer_types[i - 1] != "full":
            raise ValueError(
                f"indexer_types[{i}]=shared requires the previous layer to be an "
                f"indexed_attention layer with indexer_types[{i - 1}]=full "
                f"(cross-layer top-k is only forwarded from an adjacent full DSA)."
            )


def collate_multimodal_metadata(batch, sp_pad):
    """Derive ``multimodal_metadata`` for the GLM-5.3-Flash ViT (Qwen-VL-family formula).

    Module-level so ``get_metadata_collate_func`` can hand it to VeOmni's
    collator as a picklable callable. Temporal unroll: each ``(t, h, w)``
    expands to ``t`` cu steps of ``h * w`` — matches HF
    ``get_vision_cu_seqlens(..., merge_temporal=False)`` and the flattened
    video grid built inside ``get_video_features``.
    """
    md = {}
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
        pad = sp_pad.get(pad_key, 0)
        if pad > 0:
            cu.append(cu[-1] + pad)
            max_hw = max(max_hw, pad)
        md[f"vit_{modality}_cu_seqlens"] = torch.tensor(cu, dtype=torch.int32, device="cpu")
        md[f"vit_{modality}_max_seqlen"] = max_hw
    if md:
        batch["multimodal_metadata"] = md


# ======================================================================
# [MODIFIED CLASS] Glm5NextTextRMSNorm
# Methods patched: __init__, forward
# ======================================================================


@use_kernel_forward_from_hub("RMSNorm")
class Glm5NextTextRMSNorm(nn.Module):
    # ── RMSNorm ──────────────────────────────────────────────────────────────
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
# [MODIFIED CLASS] Glm5NextTextMLP
# Methods patched: __init__, forward
# ======================================================================


class Glm5NextTextMLP(nn.Module):
    # ── Dense MLP and shared experts. ───────────────────────────────────────
    # HF GLM-5 clamps in the projection dtype; pass ``clamp_dtype="input"`` so
    # ``gated_mlp`` does not use the DeepSeek-V4 eager fp32 widen. Routed
    # experts stay on ``moe_experts``.
    def __init__(self, config, intermediate_size=None):
        nn.Module.__init__(self)
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]
        self.limit = config.swiglu_limit
        self.veomni_gated_mlp = VeomniOp("gated_mlp", "standard", config.ops_config.gated_mlp_implementation)

    def forward(self, x):
        return self.veomni_gated_mlp(
            self,
            x,
            swiglu_limit=self.limit,
            activation=self.config.hidden_act,
            clamp_dtype="input",
        )


# ======================================================================
# [PATCHED CLASS] Glm5NextTextExperts
# Original class replaced with: PatchedGlm5NextTextExperts
# Reason: Always call moe_experts VeomniOp on v5 gate_up_proj with swiglu_limit
# ======================================================================
# ── MoE experts + router monitor ─────────────────────────────────────────
class Glm5NextTextExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_local_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]
        self.activation = config.hidden_act
        self.limit = config.swiglu_limit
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
            swiglu_limit=self.limit,
        )


class Glm5NextTextTopkRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_local_experts
        self.hidden_dim = config.hidden_size
        # Keep router math in FP32 under BF16/FP16 model dtype (matches HF).
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim, dtype=torch.float32))
        self.routed_scaling_factor = config.routed_scaling_factor
        self.num_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.e_score_correction_bias = nn.Buffer(torch.zeros(self.num_experts, dtype=torch.float32))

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
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights /= denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return router_logits, topk_weights, topk_indices


# ======================================================================
# [MODIFIED CLASS] Glm5NextTextMoE
# Methods patched: forward
# ======================================================================


class Glm5NextTextMoE(nn.Module):
    """
    A mixed expert module containing shared experts.
    """

    def __init__(self, config: Glm5NextConfig):
        super().__init__()
        self.config = config
        self.experts = Glm5NextTextExperts(config)
        self.gate = Glm5NextTextTopkRouter(config)
        self.shared_experts = Glm5NextTextMLP(
            config=config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states
        orig_shape = hidden_states.shape
        _, topk_weights, topk_indices = self.gate(hidden_states)
        record_router_indices(self.gate, topk_indices)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        hidden_states = self.experts(hidden_states, topk_indices, topk_weights).view(*orig_shape)
        hidden_states = hidden_states + self.shared_experts(residuals)
        return hidden_states


class Glm5NextTextUnweightedRMSNorm(nn.Module):
    def __init__(self, eps: float = 1.0e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps).to(x.dtype)


class Glm5NextTextHyperConnection(nn.Module):
    r"""
    Manifold-Constrained Hyper-Connections
    (mHC) (Xie et al., 2026) to strengthen the conventional residual connections between adjacent
    Transformer blocks

    Owns the learned (`fn`, `base`, `scale`)
    parameters that turn the incoming `hc_mult` residual streams into collapse / expand
    weights. The decoder layer instantiates two of these (one for the attention site,
    one for the mlp site).

    ASCII shape guide — `B` = batch, `S` = seq, `H` = hc_mult, `D` = hidden_size::

              hidden_streams        flatten(2)        RMSNorm-rescale + F.linear(fn)
         [B, S, H, D]  ──────────►  [B, S, H*D]  ─────────────────────────────────►
                                                             mix-logits
                                                             [B, S, (2+H)*H]
                                                                    │
                            ┌───────────────────────────────────────┴──────────────────────────────┐
                            ▼                          ▼                                           ▼
                        pre logits                post logits                               comb logits
                        [B, S, H]                 [B, S, H]                                 [B, S, H, H]
                        × scale[0]                × scale[1]                                × scale[2]
                        + base[:H]                + base[H:2H]                              + base[2H:]
                        σ() + eps                 2·σ()                                     softmax(-1) + eps
                        │                         │                                         │
                        pre                       post                                      Sinkhorn(iters)
                        (stream collapse weights) (block-output placement, range [0, 2])    row/col normalise
                                                                                            │
                                                                                            comb
                                                                                            (stream mixer)
    """

    def __init__(self, config: Glm5NextTextConfig):
        super().__init__()
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.input_norm = Glm5NextTextUnweightedRMSNorm(eps=config.rms_norm_eps)
        mix = (2 + self.hc_mult) * self.hc_mult
        self.fn = nn.Parameter(torch.empty(mix, self.hc_mult * config.hidden_size))
        # base/scale stay FP32 under low-precision model dtype (matches HF).
        self.base = nn.Parameter(torch.empty(mix, dtype=torch.float32))
        # 3 = number of outputs from the mHC mapping: `pre` (input projection
        # weights), `post` (sublayer output projection weights), `comb` (the
        # H×H residual combine matrix that gets Sinkhorn-projected onto the
        # doubly-stochastic manifold). Each output gets its own learned scale.
        self.scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        self.veomni_mhc_pre = VeomniOp("mhc", "pre", config.ops_config.mhc_implementation)

    def forward(self, hidden_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""
        Compute `pre`, `post`, `comb` from the mHC mapping (paper §2.2 eq. 8).
        `comb` is projected onto the doubly-stochastic manifold via Sinkhorn-
        Knopp: starting from the sigmoid-positive matrix, alternate row and
        column normalisation for `hc_sinkhorn_iters` steps. `pre` then collapses
        the `hc_mult` parallel streams into a single sequence (input projection
        into the sublayer); `post` and `comb` are returned for the caller to
        apply on the sublayer output.
        """
        return self.veomni_mhc_pre(
            hidden_streams,
            self.fn,
            self.scale,
            self.base,
            self.input_norm.eps,
            self.hc_mult,
            self.hc_sinkhorn_iters,
            self.hc_eps,
        )


class Glm5NextTextHyperHead(nn.Module):
    """Final GLM-5.3-Flash HC-stream collapse.

    Unweighted mean over ``hc_mult`` streams — intentionally *not* the learned
    ``mhc/head`` op used by DeepSeek-V4. ``mhc/pre`` / ``mhc/post`` bind through
    ``VeomniOp``; head stays local.
    """

    def forward(self, hidden_streams: torch.Tensor) -> torch.Tensor:
        return hidden_streams.mean(dim=2)


class Glm5NextTextForgetGate(nn.Module):
    def __init__(self, config: Glm5NextTextConfig):
        super().__init__()
        self.head_dim = config.linear_head_dim
        self.num_heads = config.linear_num_heads
        self.qkv_dim = self.head_dim * self.num_heads

        self.f_a_proj = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.f_b_proj = nn.Linear(self.head_dim, self.qkv_dim, bias=False)
        # Forget-gate rate parameters stay FP32 under low-precision model dtype.
        self.dt_bias = nn.Parameter(torch.empty(self.qkv_dim, dtype=torch.float32))
        self.A_log = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))

        self.safe_gate_lower_bound = config.linear_lower_bound

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_shape = (*hidden_states.shape[:2], -1, self.head_dim)

        forget_gate = self.f_b_proj(self.f_a_proj(hidden_states))
        g = (forget_gate.float() + self.dt_bias.float().view(1, 1, -1)).view(hidden_shape)
        A_log = self.A_log.float().view(1, 1, self.num_heads, 1)
        decay_rate = torch.exp(A_log)

        # Safe lower bound decay
        if self.safe_gate_lower_bound is not None:
            return self.safe_gate_lower_bound * torch.sigmoid(decay_rate * g)

        # F.softplus is backward-safe for large finite inputs; a manual
        # ``where(g > 20, g, log1p(exp(g)))`` still evaluates ``exp(g)`` and can
        # produce Inf/NaN gradients when ``linear_lower_bound`` is unset.
        return -decay_rate * F.softplus(g)


@use_kernel_forward_from_hub("RMSNormGated")
class Glm5NextTextRMSNormGated(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.activation = "sigmoid"

    def forward(self, hidden_states, gate=None):
        input_dtype = hidden_states.dtype

        # Strict FP32 norm (do not downcast on the weights)
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight.to(torch.float32) * hidden_states

        # Apply gating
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
    """
    This function is intended to align with the l2norm implementation in the FLA library.

    # NOTE: FLA compares against `F.normalize` but does + eps instead of max(..., eps) leading to a slight differences
    """
    # main difference to qwen's gdn variation: intentionally use sqrt and / to match original triton
    inv_norm = torch.sqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x / inv_norm


@use_kernel_func_from_hub_with_fallback("fused_recurrent_kda", "fla")
def recurrent_kimi_delta_attention(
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
    # calculations happen in float as states are more susceptible to rounding errors
    initial_dtype = query.dtype
    query, key, value, g, beta = [x.to(torch.float32) for x in (query, key, value, g, beta)]

    # important: FLA calculates these in fp32 so we do this after the float casts
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)

    # shapes and other metadata
    batch_size, sequence_length, num_heads, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = torch.zeros(
        batch_size, sequence_length, num_heads, v_head_dim, dtype=value.dtype, device=value.device
    )
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )

    # recurrent iteration
    for i in range(sequence_length):
        q_i = query[:, i]
        k_i = key[:, i]
        v_i = value[:, i]
        g_i = g[:, i][..., None].exp()
        b_i = beta[:, i][..., None]

        last_recurrent_state = last_recurrent_state * g_i
        kv_mem = (last_recurrent_state * k_i[..., None]).sum(dim=-2)
        delta = (v_i - kv_mem) * b_i

        last_recurrent_state = last_recurrent_state + k_i.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, i] = (last_recurrent_state * q_i.unsqueeze(-1)).sum(dim=-2)

    return core_attn_out.to(initial_dtype), last_recurrent_state if output_final_state else None


@use_kernel_func_from_hub_with_fallback("chunk_kda", "fla")
def chunk_kimi_delta_attention(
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
    # calculations happen in float as states are more susceptible to rounding errors
    initial_dtype = query.dtype

    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    # important: FLA calculates these in fp32 so we do this after the float casts
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)

    # shapes and other metadata
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    total_sequence_length = sequence_length + pad_size

    # prepare all the relevant input
    query = F.pad(query, (0, 0, 0, pad_size)) * scale
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    g = F.pad(g, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    # reshape to chunks
    query, key, value, g, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, g, k_beta, v_beta)
    ]
    beta = beta.reshape(beta.shape[0], beta.shape[1], -1, chunk_size)

    # Intra chunk
    # Main difference to GDN is the per head application of `g` which was broadcasted across heads instead
    g = g.cumsum(dim=-2)
    # Mask strict-future (j > i) *before* exp so long-chunk autograd cannot see
    # exp(overflow)=inf under a later zero mask (NaN grads). Build decay one
    # chunk at a time so peak working set stays O(chunk^2 * head_dim) instead of
    # O(n_chunks * chunk^2 * head_dim) (~8 GiB at 4k / 64 heads / dim 128).
    eye = torch.eye(chunk_size, dtype=torch.float32, device=query.device)
    causal_incl_diag = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0
    )
    future_mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)
    future_mask_bd = future_mask.view(1, 1, chunk_size, chunk_size, 1)
    n_chunks = total_sequence_length // chunk_size
    attn = torch.zeros(
        batch_size,
        num_heads,
        n_chunks,
        chunk_size,
        chunk_size,
        dtype=torch.float32,
        device=query.device,
    )
    for chunk_idx in range(n_chunks):
        g_c = g[:, :, chunk_idx]
        diff = g_c.unsqueeze(-2) - g_c.unsqueeze(-3)
        diff = diff.masked_fill(future_mask_bd, torch.finfo(diff.dtype).min)
        decay_c = diff.exp()
        attn_c = -(k_beta[:, :, chunk_idx].unsqueeze(-2) * key[:, :, chunk_idx].unsqueeze(-3) * decay_c).sum(dim=-1)
        attn_c = attn_c.masked_fill(causal_incl_diag, 0)
        for i in range(1, chunk_size):
            row = attn_c[..., i, :i].clone()
            sub = attn_c[..., :i, :i].clone()
            attn_c[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
        attn[:, :, chunk_idx] = attn_c + eye

    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp())

    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)

    for i in range(n_chunks):
        q_i = query[:, :, i]
        k_i = key[:, :, i]
        v_i = value[:, :, i]
        g_i = g[:, :, i]

        # Inter chunk
        attn_inter = (q_i * g_i.exp()) @ last_recurrent_state
        # Intra chunk — recompute per-chunk decay (same mask-before-exp rule)
        diff = g_i.unsqueeze(-2) - g_i.unsqueeze(-3)
        diff = diff.masked_fill(future_mask_bd, torch.finfo(diff.dtype).min)
        decay_c = diff.exp()
        attn_intra = (q_i.unsqueeze(-2) * k_i.unsqueeze(-3) * decay_c).sum(dim=-1).masked_fill(future_mask, 0)
        # New update rule
        v_prime = k_cumdecay[:, :, i] @ last_recurrent_state
        v_new = v_i - v_prime

        core_attn_out[:, :, i] = attn_inter + attn_intra @ v_new
        last_recurrent_state = (
            last_recurrent_state * g_i[:, :, -1].exp().unsqueeze(-1)
            + (k_i * (g_i[:, :, -1:] - g_i).exp()).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None

    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)

    return core_attn_out, last_recurrent_state


@use_kernelized_func(
    [chunk_kimi_delta_attention, recurrent_kimi_delta_attention, causal_conv1d_fn, causal_conv1d_update]
)
class Glm5NextTextLinearAttention(nn.Module):
    """Kimi-style KDA (Kimi Linear Attention) for GLM-5.3-Flash."""

    def __init__(
        self,
        config: Glm5NextTextConfig,
        layer_idx: int,
    ):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.linear_num_heads
        self.head_dim = config.linear_head_dim
        self.qkv_dim = self.head_dim * self.num_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = config.hidden_act
        self.layer_norm_epsilon = config.rms_norm_eps

        self.q_proj = nn.Linear(self.hidden_size, self.qkv_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.qkv_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.qkv_dim, bias=False)

        self.conv_dim = self.qkv_dim * 3
        # Short-conv weights stay FP32 under BF16/FP16 model dtype (matches HF).
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
            dtype=torch.float32,
        )

        self.forget_gate = Glm5NextTextForgetGate(config)
        self.b_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)

        self.g_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.g_b_proj = nn.Linear(self.head_dim, self.qkv_dim, bias=False)
        self.o_norm = Glm5NextTextRMSNormGated(self.head_dim, eps=self.layer_norm_epsilon)
        self.o_proj = nn.Linear(self.qkv_dim, self.hidden_size, bias=False)

        self.layer_type = config.layer_types[layer_idx]

    def _forget_gate_from_pre(self, forget_pre: torch.Tensor, head_slice: slice) -> torch.Tensor:
        """Apply A_log / dt_bias / softplus on a head-sharded forget projection."""
        gate = self.forget_gate
        hs = head_slice.stop - head_slice.start
        hidden_shape = (*forget_pre.shape[:2], hs, self.head_dim)
        dt_bias = gate.dt_bias.float().view(self.num_heads, self.head_dim)[head_slice].reshape(-1)
        g = (forget_pre.float() + dt_bias.view(1, 1, -1)).view(hidden_shape)
        a_log = gate.A_log.float()[head_slice].view(1, 1, hs, 1)
        decay_rate = torch.exp(a_log)
        if gate.safe_gate_lower_bound is not None:
            return gate.safe_gate_lower_bound * torch.sigmoid(decay_rate * g)
        return -decay_rate * F.softplus(g)

    def _forward_ulysses(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        """Head-sharded KDA under Ulysses (kimi_k3 pattern).

        Projections + o_proj stay on the local sequence shard; short-conv + chunk
        KDA run on the full sequence restricted to this rank's head slice.
        ``g_post`` never crosses the SP group (o_norm after restore).
        """
        if kwargs.get("cache_params") is not None:
            raise RuntimeError("glm5_next KDA Ulysses SP does not support KV-cache decode")

        parallel_state = get_parallel_state()
        sp_size, sp_rank, local_heads = _ulysses_head_shard_meta(self.num_heads, what="linear_num_heads")
        group = parallel_state.ulysses_group
        head_slice = slice(sp_rank * local_heads, (sp_rank + 1) * local_heads)

        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, local_seq = hidden_states.shape[:2]
        head_dim = self.head_dim

        q = self.q_proj(hidden_states).view(batch_size, local_seq, self.num_heads, head_dim)
        k = self.k_proj(hidden_states).view(batch_size, local_seq, self.num_heads, head_dim)
        v = self.v_proj(hidden_states).view(batch_size, local_seq, self.num_heads, head_dim)
        forget_pre = self.forget_gate.f_b_proj(self.forget_gate.f_a_proj(hidden_states)).view(
            batch_size, local_seq, self.num_heads, head_dim
        )
        beta = self.b_proj(hidden_states).unsqueeze(-1)  # [B, S, H, 1] so head_dim a2a works
        g_post = self.g_b_proj(self.g_a_proj(hidden_states))

        q = gather_seq_scatter_heads(q, seq_dim=1, head_dim=2, group=group)
        k = gather_seq_scatter_heads(k, seq_dim=1, head_dim=2, group=group)
        v = gather_seq_scatter_heads(v, seq_dim=1, head_dim=2, group=group)
        forget_pre = gather_seq_scatter_heads(forget_pre, seq_dim=1, head_dim=2, group=group)
        beta = gather_seq_scatter_heads(beta, seq_dim=1, head_dim=2, group=group).squeeze(-1)
        beta = torch.sigmoid(beta)

        full_seq = q.shape[1]
        mixed_qkv = torch.cat([q, k, v], dim=2).reshape(batch_size, full_seq, -1).transpose(1, 2)
        channel_index = torch.cat(
            [
                torch.arange(
                    sp_rank * local_heads * head_dim, (sp_rank + 1) * local_heads * head_dim, device=q.device
                ),
                torch.arange(
                    self.qkv_dim + sp_rank * local_heads * head_dim,
                    self.qkv_dim + (sp_rank + 1) * local_heads * head_dim,
                    device=q.device,
                ),
                torch.arange(
                    2 * self.qkv_dim + sp_rank * local_heads * head_dim,
                    2 * self.qkv_dim + (sp_rank + 1) * local_heads * head_dim,
                    device=q.device,
                ),
            ]
        )
        conv_weight = self.conv1d.weight.squeeze(1).index_select(0, channel_index)
        conv_bias = None if self.conv1d.bias is None else self.conv1d.bias.index_select(0, channel_index)
        mixed_qkv = causal_conv1d_fn(
            mixed_qkv,
            weight=conv_weight,
            bias=conv_bias,
            activation=self.activation,
            **kwargs,
        )[:, :, -full_seq:]

        local_qkv = local_heads * head_dim
        query, key, value = torch.split(mixed_qkv.transpose(1, 2), [local_qkv] * 3, dim=-1)
        hidden_shape = (batch_size, full_seq, local_heads, head_dim)
        query = query.view(hidden_shape)
        key = key.view(hidden_shape)
        value = value.view(hidden_shape)
        g = self._forget_gate_from_pre(forget_pre.reshape(batch_size, full_seq, -1), head_slice)

        _kda_gate_kwargs = {
            "use_qk_l2norm_in_kernel": True,
            "use_beta_sigmoid_in_kernel": False,
            "use_gate_in_kernel": False,
            "safe_gate": False,
            "lower_bound": None,
        }
        core_attn_out, _ = chunk_kimi_delta_attention(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            **kwargs,
            **_kda_gate_kwargs,
        )

        core_attn_out = gather_heads_scatter_seq(core_attn_out, head_dim=2, seq_dim=1, group=group)
        gate = g_post.view(batch_size, local_seq, self.num_heads, head_dim)
        output = self.o_norm(core_attn_out, gate).reshape(batch_size, local_seq, -1)
        return self.o_proj(output)

    @force_accelerate_hooks("conv1d")
    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ):
        if get_parallel_state().ulysses_enabled:
            return self._forward_ulysses(
                hidden_states,
                attention_mask,
                cache_params=cache_params,
                **kwargs,
            )

        # Zero out padding
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)

        # Set up dimensions for reshapes later
        batch_size, seq_len = hidden_states.shape[:2]
        hidden_shape = (batch_size, seq_len, -1, self.head_dim)

        mixed_qkv = torch.cat(
            [
                self.q_proj(hidden_states),
                self.k_proj(hidden_states),
                self.v_proj(hidden_states),
            ],
            dim=-1,
        ).transpose(1, 2)

        # Acts for normal prefill but also for multi-token prefill continue
        use_precomputed_states = cache_params is not None and cache_params.has_previous_state(self.layer_idx)
        if use_precomputed_states:
            conv_state = cache_params.layers[self.layer_idx].conv_states[0]
            recurrent_state = cache_params.layers[self.layer_idx].recurrent_states[0]

        # Single token decode path
        if use_precomputed_states and seq_len == 1:
            mixed_qkv = causal_conv1d_update(
                mixed_qkv,
                conv_state,
                weight=self.conv1d.weight.squeeze(1),
                bias=self.conv1d.bias,
                activation=self.activation,
            )
        # Multi token prefill or simple "full" prefill
        else:
            # Concatenated state for prefill
            if cache_params is not None:
                mixed_qkv = cache_params.update_conv_state(
                    mixed_qkv, self.layer_idx, conv_kernel_size=self.conv_kernel_size
                )

            mixed_qkv = causal_conv1d_fn(
                mixed_qkv,
                weight=self.conv1d.weight.squeeze(1),
                bias=self.conv1d.bias,
                activation=self.activation,
                **kwargs,
            )

            # Cut out any tail
            mixed_qkv = mixed_qkv[:, :, -seq_len:]

        query, key, value = torch.split(
            mixed_qkv.transpose(1, 2),
            [self.qkv_dim] * 3,
            dim=-1,
        )

        query = query.view(hidden_shape)
        key = key.view(hidden_shape)
        value = value.view(hidden_shape)

        # Forget gate and input gate
        g = self.forget_gate(hidden_states)
        beta = torch.sigmoid(self.b_proj(hidden_states))

        # KDA. Gate/beta are applied in modeling (ForgetGate + sigmoid); pass the
        # fla/hub knobs explicitly so an installed hub kernel cannot silently
        # re-apply sigmoid/bounds via defaults (env-dependent math fork).
        _kda_gate_kwargs = {
            "use_qk_l2norm_in_kernel": True,
            "use_beta_sigmoid_in_kernel": False,
            "use_gate_in_kernel": False,
            "safe_gate": False,
            "lower_bound": None,
        }
        if use_precomputed_states and seq_len == 1:
            core_attn_out, last_recurrent_state = recurrent_kimi_delta_attention(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache_params is not None,
                **kwargs,
                **_kda_gate_kwargs,
            )
        else:
            core_attn_out, last_recurrent_state = chunk_kimi_delta_attention(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state if use_precomputed_states else None,
                output_final_state=cache_params is not None,
                **kwargs,
                **_kda_gate_kwargs,
            )

        if cache_params is not None:
            cache_params.update_recurrent_state(last_recurrent_state.to(torch.float32), self.layer_idx)

        # Final gated norm and proj
        gate = self.g_b_proj(self.g_a_proj(hidden_states)).view(hidden_shape)
        output = self.o_norm(core_attn_out, gate).reshape(batch_size, seq_len, -1)
        output = self.o_proj(output)

        return output


class Glm5NextTextIndexer(nn.Module):
    """
    DeepSeek Sparse Attention (DSA) indexer with k-pool compression for GLM-5.3-Flash.

    The indexer uses lightweight projections (`wq_b`, `wk`) separate from the main MLA
    attention path. It scores compressed k-pool candidates, expands selected pools back
    into raw cache indices, and optionally appends the current incomplete tail pool.

    **Cache strategy**: the indexer state cache lives on the per-layer `DynamicIndexedLayer`
    (or the `StaticIndexedLayer` for static caches) inside the shared cache, accessed via
    `past_key_values.update_indexer()`.
    """

    def __init__(self, config, layer_idx: int):
        super().__init__()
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

        self.index_kpool = config.index_kpool
        self.index_kpool_always_select_tail = config.index_kpool_always_select_tail

        self.index_kpool_compress_ape = nn.Parameter(torch.zeros(self.index_kpool, self.head_dim))
        self.index_kpool_compress_gate = nn.Parameter(torch.zeros(self.head_dim, self.hidden_size))
        # Indexer scores are discrete top-k selections with no training objective yet
        # (no indexer_loss). Freeze so Adam state is not allocated for dead params.
        for _p in self.parameters():
            _p.requires_grad_(False)

        # Selection stage (score pools -> top-k over pools -> expand to token ids ->
        # append the incomplete tail). Both the eager reference and the fused CANN
        # `pool_key_indexer` row implement the same contract; see the row docstrings.
        self.veomni_indexer_selection = VeomniOp(
            "dsa_indexer",
            "glm5_next",
            config.ops_config.dsa_indexer_implementation,
        )

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        q_resid: torch.Tensor,
        attention_mask: torch.BoolTensor,
        past_key_values: Cache | None,
        query_start: int | None = None,
        query_end: int | None = None,
        attention_mask_is_all_ones: bool | None = None,
    ) -> torch.LongTensor:
        """
        Selects the top-k tokens per query for DeepSeek Sparse Attention (DSA) based on grouping pools (and tails).

        Args:
            hidden_states: Input hidden states `[B, S, hidden_size]`.
            q_resid: Query residual from `q_a_layernorm(q_a_proj(x))`, shape `[B, S, q_lora_rank]`.
            attention_mask: Local boolean padding mask of shape `[B, S]`.
            past_key_values: Cache object containing the indexer state cache for this layer.
            query_start / query_end: Optional half-open query-row window. Under Ulysses the
                caller gathers the full sequence then asks each rank to score only its shard
                of query rows (deepseek_v4 pattern); keys / pools stay full-sequence.
            attention_mask_is_all_ones: Host-side hint resolved at the model boundary (or by the
                collator) so the fused row can validate padding without reading device tensors.

        Returns:
            `torch.Tensor`: the `int32` top-k token indices of shape `[B, S_q, topk]` (or
            `[B, S_q, 2*topk - 1]` with tail). ``S_q`` is the query window width.
            The eager / SDPA paths turn these into an additive sparse mask; the Ulysses
            path uses indices attention directly.
        """
        batch_size, seq_len = hidden_states.shape[:2]
        hidden_shape = (batch_size, seq_len, -1, self.head_dim)
        q_start = 0 if query_start is None else int(query_start)
        q_end = seq_len if query_end is None else int(query_end)
        if not (0 <= q_start <= q_end <= seq_len):
            raise ValueError(f"Invalid indexer query window [{q_start}, {q_end}) for seq_len={seq_len}")
        q_len = q_end - q_start

        q = self.wq_b(q_resid).view(hidden_shape)[:, q_start:q_end]
        k = self.k_norm(self.wk(hidden_states)).view(hidden_shape).squeeze(2)

        gate_scores = F.linear(hidden_states, self.index_kpool_compress_gate)
        valid_channel = attention_mask.to(k.dtype)[..., None]

        packed_states = torch.cat([k, gate_scores, valid_channel], dim=-1)

        current_length = seq_len
        if past_key_values is not None:
            packed_states = past_key_values.update_indexer(packed_states, self.layer_idx)
            current_length = past_key_values.layers[self.layer_idx].get_seq_length()

        # Get pools based on the valid key entries (based on padding / causality)
        valid_keys = packed_states[..., -1].bool()
        # Windowed queries sit at absolute rows [q_start, q_end) inside the KV buffer.
        visible_tokens = self.get_visible_tokens(
            valid_keys=valid_keys,
            q_length=q_len,
            current_length=current_length - (seq_len - q_end),
        )

        # Key difference: Score across pools, not on a per token basis.
        # The selection stage lives in `dsa_indexer`/`glm5_next` so the eager
        # reference and the fused CANN row are one implementation.
        pool_keys, pool_indices, pool_valid = self.get_pooled_states(packed_states=packed_states)
        weights_raw = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype))[:, q_start:q_end]
        # The model's pool builder guarantees complete, zero-based contiguous
        # pools only when the batch is unpadded, uncached and not query-windowed.
        pool_layout_is_canonical = (
            attention_mask_is_all_ones is True and past_key_values is None and q_start == 0 and q_end == seq_len
        )
        return self.veomni_indexer_selection(
            q,
            pool_keys,
            pool_indices,
            pool_valid,
            weights_raw,
            visible_tokens,
            valid_keys,
            attention_mask[:, q_start:q_end],
            index_topk=self.index_topk,
            index_kpool=self.index_kpool,
            sm_scale=self.softmax_scale,
            always_tail=self.index_kpool_always_select_tail,
            attention_mask_is_all_ones=attention_mask_is_all_ones,
            pool_layout_is_canonical=pool_layout_is_canonical,
        )

    def get_visible_tokens(
        self,
        valid_keys: torch.BoolTensor,
        q_length: int,
        current_length: int,
    ) -> torch.BoolTensor:
        """
        Check whether a token is visible for Q based on
            - Causality
            - Padding status
                - Valid keys which is a (cached) variation of the attention mask
        """
        device = valid_keys.device

        kv_positions = torch.arange(valid_keys.shape[-1], device=device)
        q_positions = current_length - q_length + torch.arange(q_length, device=device)
        causal = kv_positions[None, None, :] <= q_positions[None, :, None]

        return causal & valid_keys[:, None, :]

    def get_pooled_states(
        self,
        packed_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.LongTensor, torch.BoolTensor]:
        """
        (Re-)Build compressed k-pool candidates from the packed state.

        Pooling starts at the first real token, not raw slot 0. This is the part
        that makes:

            [P, P, A, B, C, D, ...]

        behave like:

            [A, B, C, D, ...]

        for k-pool grouping.
        """
        # All states we need
        #   1. The actual keys
        #   2. The compressed gate scores
        #   3. The valid keys based on padding and causality
        keys, gate_scores, valid_keys = torch.split(
            packed_states,
            [self.head_dim, self.head_dim, 1],
            dim=-1,
        )
        valid_keys = valid_keys.bool().squeeze(-1)

        # Metadata
        batch_size, seq_len = keys.shape[:2]
        number_of_pools = (seq_len + self.index_kpool - 1) // self.index_kpool
        device = keys.device

        # Example, index_kpool=4:
        #   [P, P, A, B, C, D, E, F]
        #          ^
        #      first_key
        #
        #   pool 0 -> first_key + [0, 1, 2, 3] -> [A, B, C, D]
        #   pool 1 -> first_key + [4, 5, 6, 7] -> [E, F, out, out]
        first_key = torch.where(
            valid_keys.any(-1),
            valid_keys.long().argmax(-1),
            torch.full((batch_size,), seq_len, dtype=torch.long, device=device),
        )
        pool_offsets = torch.arange(number_of_pools * self.index_kpool, device=device)
        pool_offsets = pool_offsets.view(1, number_of_pools, self.index_kpool)
        pool_indices = first_key[:, None, None] + pool_offsets

        batch_idx = torch.arange(batch_size, device=device)[:, None, None]
        safe_indices = pool_indices.clamp(0, seq_len - 1)

        grouped_keys = keys[batch_idx, safe_indices]
        grouped_gate_scores = gate_scores[batch_idx, safe_indices]
        grouped_valid_keys = valid_keys[batch_idx, safe_indices]

        # Only allow those within range (clamp)
        grouped_valid_keys = grouped_valid_keys & (pool_indices < seq_len)
        pool_valid = grouped_valid_keys.all(-1)
        pool_indices = pool_indices.masked_fill(~grouped_valid_keys, -1)

        # Learn a weighted average over the tokens inside each complete pool
        logits = grouped_gate_scores.float() + self.index_kpool_compress_ape.float()[None, None]
        logits = logits.masked_fill(~grouped_valid_keys[..., None], float("-inf"))
        probabilities = torch.nan_to_num(logits.softmax(dim=2)).to(
            grouped_keys.dtype
        )  # nan to num for full invalid pools
        pool_keys = (probabilities * grouped_keys).sum(dim=2)

        # Keep fixed pool dimension to avoid GPU->CPU sync from boolean indexing;
        # callers mask invalid pools via pool_valid.
        return pool_keys, pool_indices, pool_valid


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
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
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    empty_query_rows = None
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
        # Queries with no selected keys would otherwise softmax-uniform over the
        # masked (including future) logits. Zero those rows after softmax.
        min_dtype = torch.finfo(attention_mask.dtype).min
        empty_query_rows = (attention_mask <= (min_dtype / 2)).all(dim=-1, keepdim=True)

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    if empty_query_rows is not None:
        attn_weights = attn_weights.masked_fill(empty_query_rows, 0.0)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


def eager_topk_indexed_attention(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    topk_indices: torch.Tensor,
    scaling: float,
    dropout: float = 0.0,
    num_key_value_groups: int | None = None,
) -> tuple[torch.Tensor, None]:
    """O(S·K) DSA attention over raw token indices (NoPE).

    ``query`` / ``key`` / ``value`` are ``[B, H, S, D]`` (key/value may use fewer
    KV heads; ``repeat_kv`` expands them). ``topk_indices`` is ``[B, S_q, K]`` with
    ``-1`` marking invalid slots. Used under Ulysses so ranks never materialise a
    dense ``[B,1,S,S]`` mask after head-sharding. Pass ``num_key_value_groups=1``
    when Q/KV are already head-aligned after an Ulysses shard.
    """
    groups = module.num_key_value_groups if num_key_value_groups is None else num_key_value_groups
    key_states = repeat_kv(key, groups)
    value_states = repeat_kv(value, groups)

    batch, num_heads, q_len, head_dim = query.shape
    # V may use a narrower head than Q/K (official configs allow v_head_dim != qk).
    v_head_dim = value_states.shape[-1]
    kv_len = key_states.shape[2]
    topk = topk_indices.shape[-1]
    valid = topk_indices.ge(0) & topk_indices.lt(kv_len)
    safe = topk_indices.clamp(0, max(kv_len - 1, 0)).long()

    batch_offset = torch.arange(batch, device=query.device, dtype=torch.long).view(batch, 1, 1) * kv_len
    flat_idx = (safe + batch_offset).reshape(-1)
    # [B, H, Sk, D] -> [B*Sk, H, D] so one index_select gathers every (b, q, k) row.
    k_flat = key_states.permute(0, 2, 1, 3).reshape(batch * kv_len, num_heads, head_dim)
    v_flat = value_states.permute(0, 2, 1, 3).reshape(batch * kv_len, num_heads, v_head_dim)
    gathered_k = k_flat.index_select(0, flat_idx).view(batch, q_len, topk, num_heads, head_dim)
    gathered_v = v_flat.index_select(0, flat_idx).view(batch, q_len, topk, num_heads, v_head_dim)
    gathered_k = gathered_k.permute(0, 3, 1, 2, 4)  # [B, H, Sq, K, D]
    gathered_v = gathered_v.permute(0, 3, 1, 2, 4)

    scores = (query.unsqueeze(3).float() * gathered_k.float()).sum(-1) * scaling
    scores = scores.masked_fill(~valid.unsqueeze(1), torch.finfo(scores.dtype).min)
    attn_weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    empty_rows = ~valid.any(dim=-1)  # [B, Sq]
    attn_weights = attn_weights.masked_fill(empty_rows.unsqueeze(1).unsqueeze(-1), 0.0)
    if dropout > 0.0 and module.training:
        attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=True)
    attn_output = (attn_weights.unsqueeze(-1) * gathered_v).sum(dim=3)  # [B, H, Sq, D]
    return attn_output.transpose(1, 2).contiguous(), None


class Glm5NextTextAttention(nn.Module):
    """
    DeepSeek-V3 MLA + a DSA indexer, extended with **cross-layer top-k sharing**.

    `config.indexer_types[layer_idx]` decides whether this layer runs its own indexer (`"full"`) or
    reuses the previous full layer's top-k selection (`"shared"`).
    `next_skip_topk` signals that the *next* layer will reuse this
    layer's top-k, so it is propagated upward via `prev_topk_indices`.
    """

    def __init__(self, config: Glm5NextTextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads

        self.q_lora_rank = config.q_lora_rank
        if self.q_lora_rank is None:
            raise ValueError("Glm5NextTextAttention requires config.q_lora_rank to be set.")
        attn_impl = getattr(getattr(config, "ops_config", None), "attn_implementation", None) or getattr(
            config, "_attn_implementation", None
        )
        if attn_impl is not None and attn_impl not in {"eager", "sdpa", "veomni_eager", "veomni_sdpa"}:
            raise ValueError(
                f"Glm5NextTextAttention (DSA) only supports eager/sdpa attention backends, got {attn_impl!r}."
            )
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads

        self.is_causal = True

        self.q_proj = (
            nn.Linear(self.hidden_size, self.num_heads * self.qk_head_dim, bias=False)
            if self.q_lora_rank is None
            else None
        )
        self.q_a_proj = (
            nn.Linear(self.hidden_size, config.q_lora_rank, bias=config.attention_bias)
            if self.q_lora_rank is not None
            else None
        )
        self.q_a_layernorm = (
            Glm5NextTextRMSNorm(config.q_lora_rank, eps=config.rms_norm_eps, config=config)
            if self.q_lora_rank is not None
            else None
        )
        self.q_b_proj = (
            nn.Linear(config.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)
            if self.q_lora_rank is not None
            else None
        )

        self.kv_a_proj_with_mqa = nn.Linear(
            self.hidden_size,
            config.kv_lora_rank + config.qk_rope_head_dim,
            bias=config.attention_bias,
        )
        self.kv_a_layernorm = Glm5NextTextRMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps, config=config)
        self.kv_b_proj = nn.Linear(
            config.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )

        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=config.attention_bias,
        )
        self.scaling = self.qk_head_dim ** (-0.5)
        # Refer: https://arxiv.org/abs/2603.12201 for more details.
        self.skip_topk = config.indexer_types[layer_idx] == "shared"
        self.indexer = None if self.skip_topk else Glm5NextTextIndexer(config, layer_idx)
        self.next_skip_topk = (
            not self.skip_topk and config.indexer_types[min(layer_idx + 1, len(config.indexer_types) - 1)] == "shared"
        )
        # ``eager`` keeps Hugging Face's own math; ``cann`` consumes absorbed
        # MLA latents and runs sparse FlashMLA on the index list.
        self.veomni_dsa_attention = VeomniOp(
            "dsa_attention",
            "glm",
            config.ops_config.dsa_attention_implementation,
        )
        if self.veomni_dsa_attention.impl not in {"eager", "cann"}:
            raise ValueError(
                "Glm5NextTextAttention supports dsa_attention_implementation 'eager' or 'cann', "
                f"got {self.veomni_dsa_attention.impl!r}."
            )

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

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        batch_size, seq_length = hidden_states.shape[:-1]
        query_shape = (batch_size, seq_length, -1, self.qk_head_dim)
        parallel_state = get_parallel_state()
        ulysses_enabled = bool(parallel_state.ulysses_enabled)
        dsa_attn_impl = self.veomni_dsa_attention.impl
        mask_all_ones = kwargs.get("attention_mask_is_all_ones")

        # LoRA based path is guaranteed based on the config validation
        q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query_states = self.q_b_proj(q_resid).view(query_shape).transpose(1, 2)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_pass = self.kv_a_layernorm(kv_pass).view(batch_size, 1, seq_length, self.kv_lora_rank)
        k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

        if ulysses_enabled:
            if dsa_attn_impl != "eager":
                raise ValueError(
                    "glm5_next fused dsa_attention does not support Ulysses SP yet; "
                    "use dsa_attention_implementation='eager'."
                )
            if self.indexer is not None and self.indexer.veomni_indexer_selection.impl != "eager":
                raise ValueError(
                    "glm5_next fused dsa_indexer does not support Ulysses SP query windows yet; "
                    "use dsa_indexer_implementation='eager'."
                )
            # Refuse before mutating the cache (same order as KDA `_forward_ulysses`).
            if past_key_values is not None:
                raise RuntimeError("glm5_next DSA Ulysses SP does not support KV-cache decode")
            sp_size, sp_rank, local_heads = _ulysses_head_shard_meta(self.num_heads, what="num_attention_heads")
            group = parallel_state.ulysses_group
            if attention_mask is not None and attention_mask.dim() >= 2 and attention_mask.shape[-1] != seq_length:
                raise ValueError(
                    f"Ulysses SP expects a local attention_mask shard "
                    f"(got last-dim {attention_mask.shape[-1]}, hidden_states {seq_length})."
                )
            # Q uses true Ulysses a2a; expanded KV is all-gathered then narrowed
            # to this rank's heads (deepseek_v4 hybrid skeleton; GLM expands MLA
            # to multi-head). Full-indexer inputs are gathered only when this
            # layer owns an indexer — shared layers reuse prev top-k and must
            # not pay three unused sequence all-gathers.
            key_states, value_states = self.expand_kv(k_pass, k_rot)
            query_states = (
                gather_seq_scatter_heads(
                    query_states.transpose(1, 2).contiguous(),
                    seq_dim=1,
                    head_dim=2,
                    group=group,
                )
                .transpose(1, 2)
                .contiguous()
            )
            key_states = gather_outputs(key_states, gather_dim=2, group=group)
            value_states = gather_outputs(value_states, gather_dim=2, group=group)
            head_start = sp_rank * local_heads
            key_states = key_states[:, head_start : head_start + local_heads]
            value_states = value_states[:, head_start : head_start + local_heads]

            full_seq = query_states.shape[2]
            if full_seq % sp_size != 0:
                raise ValueError(
                    f"glm5_next DSA Ulysses SP requires sequence length ({full_seq}) "
                    f"divisible by ulysses_size ({sp_size})"
                )
            local_q = full_seq // sp_size
            q_start = sp_rank * local_q
            q_end = q_start + local_q

            if self.indexer is not None:
                indexer_hidden = gather_outputs(hidden_states, gather_dim=1, group=group)
                indexer_q_resid = gather_outputs(q_resid, gather_dim=1, group=group)
                indexer_mask = (
                    gather_outputs(attention_mask, gather_dim=-1, group=group) if attention_mask is not None else None
                )
                topk_local = self.indexer(
                    hidden_states=indexer_hidden,
                    q_resid=indexer_q_resid,
                    attention_mask=indexer_mask,
                    past_key_values=None,
                    query_start=q_start,
                    query_end=q_end,
                    attention_mask_is_all_ones=mask_all_ones,
                )
                topk_indices = gather_outputs(topk_local, gather_dim=1, group=group)
            else:
                if prev_topk_indices is None:
                    raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
                topk_indices = prev_topk_indices

            attn_output, attn_weights = eager_topk_indexed_attention(
                self,
                query_states,
                key_states,
                value_states,
                topk_indices,
                scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                # expand_kv already materialised every query head; the Ulysses
                # slice keeps Q/KV head-aligned, so do not repeat_kv again.
                num_key_value_groups=1,
            )
            # eager returns [B, S_full, H_local, D]; restore local seq + full heads.
            attn_output = gather_heads_scatter_seq(attn_output, head_dim=2, seq_dim=1, group=group)
            attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
            attn_output = self.o_proj(attn_output)
            # Keep full-sequence top-k for the next shared indexer layer.
            return attn_output, attn_weights, topk_indices if self.next_skip_topk else None

        if dsa_attn_impl == "cann":
            # Fused rows: check the model contract here rather than letting the
            # operator drop arguments it cannot honour.
            if self.qk_rope_head_dim:
                raise ValueError(
                    "GLM fused dsa_attention has no fused RoPE and requires qk_rope_head_dim=0; "
                    f"got {self.qk_rope_head_dim}. Use dsa_attention_implementation='eager'."
                )
            if past_key_values is not None:
                raise ValueError(
                    "GLM fused dsa_attention covers training forward/backward only and takes no inference cache; "
                    "use dsa_attention_implementation='eager'."
                )
            if attention_mask is None:
                raise ValueError(
                    "GLM fused dsa_attention needs the indexer's [B, S] validity mask to exclude padding."
                )
            if attention_mask.dim() != 2:
                raise ValueError(
                    "GLM fused dsa_attention only supports a 2-D [B, S] padding mask; dense masks require "
                    "dsa_attention_implementation='eager'."
                )
            if not self.config.index_kpool_always_select_tail and self.config.index_kpool > 1:
                raise ValueError(
                    "GLM fused dsa_attention requires index_kpool_always_select_tail=True when "
                    "index_kpool > 1: early query rows cannot see any complete pool and would have zero "
                    "selected keys. Use dsa_attention_implementation='eager'."
                )
            output_attentions = bool(kwargs.get("output_attentions", False)) or bool(
                getattr(self.config, "output_attentions", False)
            )
            if output_attentions:
                raise ValueError(
                    "GLM fused dsa_attention does not return attention weights; "
                    "use dsa_attention_implementation='eager'."
                )
            # The operator takes no dense mask: the indexer already encoded causality
            # and padding as ``-1`` slots. A *padded* batch would additionally hand it a
            # fully masked query row with no keys to select, which this path does not
            # validate, so refuse it instead of guessing. The model boundary resolves
            # ``attention_mask_is_all_ones`` once; CPU callers without the hint validate
            # locally, accelerator callers must supply the host flag instead of syncing.
            if mask_all_ones is None:
                if attention_mask.device.type != "cpu":
                    raise ValueError(
                        "GLM fused dsa_attention needs the host attention_mask_is_all_ones flag on "
                        "accelerator inputs; call through Glm5NextTextModel or pass "
                        "attention_mask_is_all_ones=True/False."
                    )
                mask_all_ones = bool(attention_mask.all())
            if not mask_all_ones:
                raise ValueError(
                    "GLM fused dsa_attention requires an unpadded batch: the operator takes no dense mask and a "
                    "fully masked query row would select no keys. Use dsa_attention_implementation='eager'."
                )

            if self.indexer is not None:
                topk_indices = self.indexer(
                    hidden_states=hidden_states,
                    q_resid=q_resid,
                    attention_mask=attention_mask,
                    past_key_values=None,
                    attention_mask_is_all_ones=mask_all_ones,
                )
            else:
                if prev_topk_indices is None:
                    raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
                topk_indices = prev_topk_indices

            # Absorb the K/V projection into the query so the operator sees the same
            # low-rank pair it was validated against: [B, S, H, 512] query latent,
            # [B, S, 1, 512] KV latent, [B, S, K] indices, empty RoPE. A wrapped
            # ``kv_b_proj`` (e.g. LoRA) cannot be absorbed from its own forward, so
            # reading the raw weight below is only valid for an exact ``nn.Linear``.
            if type(self.kv_b_proj) is not nn.Linear:
                raise ValueError(
                    "GLM fused dsa_attention reads kv_b_proj.weight directly and cannot run when "
                    "kv_b_proj is wrapped (for example by LoRA); exclude kv_b_proj from the LoRA "
                    "targets or use dsa_attention_implementation='eager'."
                )
            kv_b_weight = self.kv_b_proj.weight.contiguous().view(
                self.num_heads,
                self.qk_nope_head_dim + self.v_head_dim,
                self.kv_lora_rank,
            )
            k_nope_weight = kv_b_weight[:, : self.qk_nope_head_dim, :]
            value_weight = kv_b_weight[:, self.qk_nope_head_dim :, :]
            q_nope_absorbed = torch.einsum("bhsd,hdr->bshr", query_states, k_nope_weight).contiguous()
            kv_cache = k_pass.transpose(1, 2).contiguous()
            # A packed batch's document boundaries travel as host tuples from the
            # collator; the device-tensor fallback may synchronize, which is why the
            # training path supplies the tuples.
            packed_sequence_slices = _resolve_glm_packed_sequence_slices(kwargs, batch_size * seq_length)
            # The GLM indexer has no document boundaries: it scores the whole row as one
            # cache, so a truly packed batch hands the operator indices that belong to a
            # different document and the operator rejects them. One document per batch
            # row is what the collator emits for an unpacked batch and is accepted;
            # anything narrower is refused here rather than producing garbage.
            if packed_sequence_slices is not None:
                per_row = tuple((row * seq_length, (row + 1) * seq_length) for row in range(batch_size))
                if tuple(packed_sequence_slices) != per_row:
                    raise ValueError(
                        "GLM fused dsa_attention cannot isolate packed documents: the indexer scores the whole row "
                        "as a single cache, so its indices would point across document boundaries. Got "
                        f"packed_sequence_slices={tuple(packed_sequence_slices)}, expected one document per batch "
                        f"row {per_row}. Use dsa_attention_implementation='eager'."
                    )
            attention_dropout = 0.0 if not self.training else self.attention_dropout
            compressed_attn_output = self.veomni_dsa_attention(
                query_states.new_empty(batch_size, seq_length, self.num_heads, 0),
                k_pass.new_empty(batch_size, seq_length, 1, 0),
                kv_cache,
                q_nope_absorbed,
                topk_indices,
                softmax_scale=self.scaling,
                attention_mask=None,
                use_cache=False,
                training=self.training,
                attention_dropout=attention_dropout,
                packed_sequence_slices=packed_sequence_slices,
            )
            attn_output = torch.einsum("bshr,hvr->bshv", compressed_attn_output, value_weight)
            attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
            attn_output = self.o_proj(attn_output)
            return attn_output, None, topk_indices if self.next_skip_topk else None

        # Eager path (non-Ulysses).
        key_states, value_states = self.expand_kv(k_pass, k_rot)
        # Cache update (non-Ulysses path only; SP refused cache above).
        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        if self.indexer is not None:
            topk_indices = self.indexer(
                hidden_states=hidden_states,
                q_resid=q_resid,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                attention_mask_is_all_ones=mask_all_ones,
            )
        else:
            if prev_topk_indices is None:
                raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
            topk_indices = prev_topk_indices

        attention_mask = self.build_attention_mask_from_topk(
            topk_indices=topk_indices,
            query_states=query_states,
            kv_length=key_states.shape[2],
        )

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
            **kwargs,
        )
        # SDPA backends do not consistently zero a query whose sparse mask has
        # no selected keys. Enforce the same empty-row contract as eager DSA.
        empty_query_rows = ~topk_indices.ge(0).logical_and(topk_indices.lt(key_states.shape[2])).any(dim=-1)
        attn_output = attn_output.masked_fill(empty_query_rows[..., None, None], 0.0)

        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights, topk_indices if self.next_skip_topk else None

    def build_attention_mask_from_topk(
        self,
        topk_indices: torch.Tensor,
        query_states: torch.Tensor,
        kv_length: int,
    ) -> torch.Tensor | None:
        """
        Convert topk_indices into the mask expected by the active backend.

        Only supporting SDPA and Eager as we have a 3D dependency which cannot be mapped to FA
        without a custom kernel that can select on a per indices bases per row (query -> topk keys).
        """
        # -1 is invalid as per convention in the indexer
        # NOTE: The indexer already took care of also excluding padding tokens and causality
        topk_valid = topk_indices.ge(0) & topk_indices.lt(kv_length)

        # Clamp only so scatter has a legal index
        safe_indices = topk_indices.clamp(0, kv_length - 1)
        selected_counts = torch.zeros(
            topk_indices.shape[0],  # batch size
            topk_indices.shape[1],  # q_length
            kv_length,  # kv_length
            dtype=torch.int32,
            device=topk_indices.device,
        )
        selected_counts.scatter_add_(-1, safe_indices, topk_valid.to(torch.int32))

        # Final mask 0 == False (not visible), 1 == True (visible)
        mask = selected_counts.ne(0).unsqueeze(1)

        # SDPA / veomni_sdpa (YAML ``sdpa`` normalizes to ``veomni_sdpa``).
        if self.config._attn_implementation in ("sdpa", "veomni_sdpa"):
            return mask

        # Eager
        min_dtype = torch.finfo(query_states.dtype).min
        # we need 0s where the tokens should be taken into account, and -inf otherwise (mask is already of boolean type)
        mask = torch.where(mask, torch.full((), 0.0, device=query_states.device, dtype=query_states.dtype), min_dtype)
        return mask


# ======================================================================
# [MODIFIED CLASS] Glm5NextTextDecoderLayer
# Methods patched: __init__, forward
# ======================================================================


class Glm5NextTextDecoderLayer(GradientCheckpointingLayer):
    # ── Pass config into RMSNorm constructors ────────────────────────────────
    def __init__(self, config, layer_idx: int):
        nn.Module.__init__(self)
        self.block_type = config.layer_types[layer_idx]
        self.hidden_size = config.hidden_size
        self.self_attn = (
            Glm5NextTextLinearAttention(config, layer_idx)
            if self.block_type == "linear_attention"
            else Glm5NextTextAttention(config, layer_idx)
        )
        self.mlp = (
            Glm5NextTextMoE(config) if config.mlp_layer_types[layer_idx] == "sparse" else Glm5NextTextMLP(config)
        )
        self.input_layernorm = Glm5NextTextRMSNorm(config.hidden_size, config.rms_norm_eps, config=config)
        self.post_attention_layernorm = Glm5NextTextRMSNorm(config.hidden_size, config.rms_norm_eps, config=config)
        self.attn_hc = Glm5NextTextHyperConnection(config)
        self.ffn_hc = Glm5NextTextHyperConnection(config)
        self.veomni_mhc_post = VeomniOp("mhc", "post", config.ops_config.mhc_implementation)

    # ── DecoderLayer: KDA/DSA own their Ulysses exchange; MoE stays local ─────
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        residual = hidden_states
        post, comb, hidden_states = self.attn_hc(hidden_states)
        hidden_states = self.input_layernorm(hidden_states)
        topk_indices = None

        if self.block_type == "linear_attention":
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                cache_params=past_key_values,
                attention_mask=attention_mask,
                **kwargs,
            )
        else:
            hidden_states, _, topk_indices = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                prev_topk_indices=prev_topk_indices,
                **kwargs,
            )

        hidden_states = self.veomni_mhc_post(hidden_states, residual, post, comb)

        residual = hidden_states
        post, comb, hidden_states = self.ffn_hc(hidden_states)
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.veomni_mhc_post(hidden_states, residual, post, comb)

        return hidden_states, topk_indices


@auto_docstring
class Glm5NextPreTrainedModel(PreTrainedModel):
    config: Glm5NextConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True

    # needs index based kernel
    _supports_flash_attn = False
    _supports_sdpa = True
    # needs per layer creation, too expensive
    _supports_flex_attn = False
    _supports_attention_backend = True

    _no_split_modules = ["Glm5NextTextDecoderLayer", "Glm5NextVisionBlock"]
    _skip_keys_device_placement = ["past_key_values"]
    # TODO: this can be fixed but is limited by
    # 1. assuming the cache name
    # 2. linear attention not being considered atm
    _is_stateful = True
    # topk / control-flow / SP collectives / host metadata — not fullgraph-safe
    _can_compile_fullgraph = False

    _can_record_outputs = {
        "attentions": Glm5NextTextAttention,
        "hidden_states": Glm5NextTextDecoderLayer,
        "router_logits": OutputRecorder(Glm5NextTextTopkRouter, index=0),
    }
    # Mirror HF 5.24.1: these stay FP32 when the rest of the model is BF16/FP16.
    _keep_in_fp32_modules_strict = [
        "e_score_correction_bias",
        "gate.weight",
        "conv1d",
        "dt_bias",
        "A_log",
        "attn_hc.base",
        "attn_hc.scale",
        "ffn_hc.base",
        "ffn_hc.scale",
    ]
    _keys_to_ignore_on_load_unexpected = [r"layers\.45\.", r"layers\.\d+\.shared_head\."]

    def get_ignore_modules_in_mixed_precision(self):
        """Shard FP32 MoE router weights in a dedicated FSDP unit outside mixed-precision downcasting."""
        return (Glm5NextTextTopkRouter,)

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Glm5NextTextForgetGate):
            # Following FLA initialization
            # NOTE: This is incredibly important so keep it this way at all costs
            if module.safe_gate_lower_bound is not None:
                init.zeros_(module.A_log)
            else:
                init.copy_(
                    module.A_log,
                    init.uniform_(module.A_log, a=1.0, b=16.0).log(),
                )

            init.uniform_(
                module.dt_bias,
                a=math.log(1e-3),
                b=math.log(1e-1),
            )
            dt = module.dt_bias.exp().clamp_min(1e-4)

            # (stable) inverse softplus
            init.copy_(
                module.dt_bias,
                dt + torch.log(-torch.expm1(-dt)),
            )
        elif isinstance(module, Glm5NextTextRMSNormGated):
            init.ones_(module.weight)
        elif isinstance(module, Glm5NextTextHyperConnection):
            init.normal_(module.fn, mean=0.0, std=0.02)
            init.zeros_(module.base)
            init.ones_(module.scale)
        elif isinstance(module, Glm5NextTextExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=self.config.initializer_range)
            init.normal_(module.down_proj, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, Glm5NextTextTopkRouter):
            init.zeros_(module.e_score_correction_bias)
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, Glm5NextTextIndexer):
            init.zeros_(module.index_kpool_compress_ape)
            init.ones_(module.index_kpool_compress_gate)
        elif isinstance(module, Glm5NextVisionRotaryEmbedding):
            inv_freq = 1.0 / (module.theta ** (torch.arange(0, module.dim, 2, dtype=torch.float) / module.dim))
            init.copy_(module.inv_freq, inv_freq)


# ======================================================================
# [MODIFIED CLASS] Glm5NextTextModel
# Methods patched: __init__, get_parallel_plan
# ======================================================================


# Do not inherit from DSv4 as it messes modular prefixes up for the PreTrainedModel
@auto_docstring
class Glm5NextTextModel(Glm5NextPreTrainedModel):
    config: Glm5NextTextConfig

    def __init__(self, config):
        super().__init__(config)
        _validate_glm5_next_text_layer_tables(config)
        # Keep HF `_attn_implementation` in sync with ops_config so YAML
        # `attn_implementation` actually selects the DSA dense path backend.
        config._attn_implementation = config.ops_config.attn_implementation
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Glm5NextTextDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Glm5NextTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.gradient_checkpointing = False
        self.hc_head = Glm5NextTextHyperHead()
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
    ) -> MoeModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        _reject_unsupported_context_parallel()
        _reject_packed_multi_sample_batch(kwargs)
        dsa_attention_impl = self.config.ops_config.dsa_attention_implementation
        dsa_indexer_impl = self.config.ops_config.dsa_indexer_implementation
        _reject_fused_dsa_dense_mask(attention_mask, dsa_attention_impl, dsa_indexer_impl)
        if dsa_attention_impl in (None, "eager") and dsa_indexer_impl in (None, "eager"):
            # Eager rows discard the host padding flag; do not read a device mask.
            mask_all_ones = kwargs.get("attention_mask_is_all_ones")
        else:
            mask_all_ones = _resolve_attention_mask_all_ones(attention_mask, kwargs.get("attention_mask_is_all_ones"))
        if mask_all_ones is not None:
            kwargs["attention_mask_is_all_ones"] = mask_all_ones
        output_router_logits = kwargs.pop("output_router_logits", None)
        _reject_switch_style_router_aux(
            output_router_logits,
            config_flag=bool(getattr(self.config, "output_router_logits", False)),
        )

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        # Resolve packed TND boundaries once at the entry so a direct caller
        # passing only accelerator cu_seq_lens_q does not sync in every DSA layer.
        if dsa_attention_impl == "cann" and not get_parallel_state().ulysses_enabled:
            kwargs["packed_sequence_slices"] = _resolve_glm_packed_sequence_slices(
                kwargs, inputs_embeds.shape[0] * inputs_embeds.shape[1]
            )

        # Collator keeps attention_mask full-sequence (sp_slice=False) while
        # input_ids / embeds are local. Slice the mask to the local shard so
        # create_recurrent_attention_mask and KDA/DSA Ulysses paths see matching
        # lengths. Skip when already local (e.g. VLM pre-sliced). Mirror
        # Glm5NextModel for dict causal_mask_mapping entries.
        # Gate on ulysses_enabled; CP is refused above.
        if get_parallel_state().ulysses_enabled and attention_mask is not None:
            sp_group = get_parallel_state().sp_group
            if isinstance(attention_mask, dict):
                full_seq_len = inputs_embeds.shape[1] * get_parallel_state().ulysses_size
                attention_mask = {
                    k: (
                        slice_input_tensor(v, dim=-1, group=sp_group)
                        if isinstance(v, torch.Tensor) and v.dim() >= 2 and v.shape[-1] == full_seq_len
                        else v
                    )
                    for k, v in attention_mask.items()
                }
            elif attention_mask.dim() >= 2 and attention_mask.shape[-1] != inputs_embeds.shape[1]:
                attention_mask = slice_input_tensor(attention_mask, dim=-1, group=sp_group)

        if position_ids is None and get_parallel_state().ulysses_enabled:
            raise RuntimeError(
                "Glm5NextTextModel.forward: position_ids is None while Ulysses sequence "
                "parallel is enabled; position_ids must be precomputed via the VeOmni "
                "data pipeline (gathering per-rank arange would repeat local [0..L/sp) "
                "segments)."
            )
        if position_ids is None:
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen
            position_ids = position_ids.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            attention_mask = create_recurrent_attention_mask(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
            )
            # Guarantee the mask to exist for the indexer
            if attention_mask is None:
                attention_mask = torch.ones(
                    inputs_embeds.shape[0],
                    inputs_embeds.shape[1],
                    dtype=torch.bool,
                    device=inputs_embeds.device,
                )
            attention_mask = attention_mask.bool()

            causal_mask_mapping = {
                "indexed_attention": attention_mask,
                "deepseek_sparse_attention": attention_mask,
                "linear_attention": attention_mask,
            }

        hidden_states = inputs_embeds.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()

        topk_indices = None
        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states, topk_indices = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_ids=position_ids,
                # Key change using NoPE
                position_embeddings=None,
                input_ids=input_ids,
                past_key_values=past_key_values,
                prev_topk_indices=topk_indices,
                **kwargs,
            )

        hidden_states = self.norm(self.hc_head(hidden_states))
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values)

    def get_parallel_plan(self):
        from .parallel_plan import get_text_parallel_plan as _get_parallel_plan

        return _get_parallel_plan()


# ======================================================================
# [MODIFIED CLASS] Glm5NextVisionMLP
# Methods patched: __init__, forward
# ======================================================================


class Glm5NextVisionMLP(nn.Module):
    def __init__(self, config, bias: bool = True):
        nn.Module.__init__(self)
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias)
        self.act_fn = ACT2FN[config.hidden_act]
        self.limit = config.swiglu_limit
        self.veomni_gated_mlp = VeomniOp("gated_mlp", "standard", config.ops_config.gated_mlp_implementation)

    def forward(self, hidden_state):
        return self.veomni_gated_mlp(
            self,
            hidden_state,
            swiglu_limit=self.limit,
            activation=self.config.hidden_act,
            clamp_dtype="input",
        )


class Glm5NextVisionPatchMerger(nn.Module):
    def __init__(
        self,
        dim: int,
        context_dim: int,
        hidden_act: str,
        swiglu_limit: float,
        bias: bool = False,
        *,
        config=None,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=bias)
        self.post_projection_norm = LayerNorm(dim)
        self.gate_proj = nn.Linear(dim, context_dim, bias=bias)
        self.up_proj = nn.Linear(dim, context_dim, bias=bias)
        self.down_proj = nn.Linear(context_dim, dim, bias=bias)
        self.act1 = nn.GELU()
        self.act_fn = ACT2FN[hidden_act]
        self.hidden_act = hidden_act
        self.swiglu_limit = swiglu_limit
        impl = "eager" if config is None else config.ops_config.gated_mlp_implementation
        self.veomni_gated_mlp = VeomniOp("gated_mlp", "standard", impl)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        hidden_state = self.proj(hidden_state)
        hidden_state = self.act1(self.post_projection_norm(hidden_state))
        # Same projection-dtype clamp as text / vision MLP (HF merger math).
        return self.veomni_gated_mlp(
            self,
            hidden_state,
            swiglu_limit=self.swiglu_limit,
            activation=self.hidden_act,
            clamp_dtype="input",
        )


# ======================================================================
# [MODIFIED CLASS] Glm5NextRMSNorm
# Methods patched: __init__, forward
# ======================================================================


@use_kernel_forward_from_hub("RMSNorm")
class Glm5NextRMSNorm(nn.Module):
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


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    q_embed = q_embed.to(orig_q_dtype)
    k_embed = k_embed.to(orig_k_dtype)
    return q_embed, k_embed


# ======================================================================
# [MODIFIED CLASS] Glm5NextVisionAttention
# Methods patched: __init__, forward
# ======================================================================


class Glm5NextVisionAttention(nn.Module):
    # ── Vision: pass config into RMSNorm + VeomniOp attention ────────────────

    # Patch: Glm5NextVisionAttention.__init__
    # 1. pass config into q/k RMSNorm so vision can select fused rms_norm
    # 2. bind local rope + attention VeomniOps (attention carries Ulysses SP)
    # 3. map text-DSA eager/sdpa to veomni_sdpa — vision tokens are SP-sharded
    def __init__(self, config) -> None:
        nn.Module.__init__(self)
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1
        self.qkv = nn.Linear(config.hidden_size, config.hidden_size * 3, bias=config.attention_bias)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.scaling = self.head_dim**-0.5
        self.config = config
        self.attention_dropout = config.attention_dropout
        self.is_causal = False
        # --- Patch.1 ---
        self.q_norm = Glm5NextRMSNorm(self.head_dim, eps=config.rms_norm_eps, config=config)
        self.k_norm = Glm5NextRMSNorm(self.head_dim, eps=config.rms_norm_eps, config=config)
        # --- Patch.1 ---
        # --- Patch.2 ---
        self.veomni_rope = VeomniOp("rope", "full", config.ops_config.rotary_pos_emb_vision_implementation)
        # --- Patch.2 ---
        # --- Patch.3 ---
        # Text KDA/DSA exchange heads/sequence inside their modules. Vision
        # patches are already sequence-sharded, so raw eager raises under
        # Ulysses; use a VeOmni attention that performs the exchange.
        attn_impl = config.ops_config.attn_implementation
        if attn_impl in (None, "eager", "sdpa"):
            attn_impl = "veomni_sdpa"
        self.veomni_attn = VeomniOp("attention", "standard", attn_impl)
        # --- Patch.3 ---

    # Patch: Glm5NextVisionAttention.forward
    # 1. route through local rope + attention VeomniOps (Ulysses-aware)
    # 2. accept precomputed max_seqlen to avoid per-layer cu_seqlens sync
    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_seqlen: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        )
        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)
        cos, sin = position_embeddings
        # --- Patch.1 ---
        query_states, key_states = self.veomni_rope(query_states, key_states, cos, sin)
        # --- Patch.1 ---
        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)
        # --- Patch.2 ---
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
        # --- Patch.2 ---
        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        return self.proj(attn_output)


# ======================================================================
# [MODIFIED CLASS] Glm5NextVisionBlock
# Methods patched: __init__, forward
# ======================================================================


class Glm5NextVisionBlock(GradientCheckpointingLayer):
    # Patch: Glm5NextVisionBlock.__init__
    # 1. pass config into norm1/norm2 RMSNorm constructors
    def __init__(self, config) -> None:
        nn.Module.__init__(self)
        # --- Patch.1 ---
        self.norm1 = Glm5NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.norm2 = Glm5NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        # --- Patch.1 ---
        self.attn = Glm5NextVisionAttention(config)
        self.mlp = Glm5NextVisionMLP(config, bias=config.attention_bias)

    # Patch: Glm5NextVisionBlock.forward
    # 1. thread precomputed max_seqlen into attention
    @auto_docstring
    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        r"""
        Args:
            hidden_states (`torch.Tensor`):
                Input to the block.
            cu_seqlens (`torch.Tensor`):
                Cumulative sequence lengths for packed vision tokens.
            max_seqlen (`int`, *optional*):
                Max segment length for varlen attention (precomputed to avoid per-layer sync).
            position_embeddings (`tuple[torch.Tensor, torch.Tensor]`, *optional*):
                Tuple of `(cos, sin)` rotary embeddings.
        """
        residual = hidden_states
        hidden_states = self.norm1(hidden_states)
        hidden_states = self.attn(
            hidden_states,
            cu_seqlens=cu_seqlens,
            # --- Patch.1 ---
            max_seqlen=max_seqlen,
            # --- Patch.1 ---
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class Glm5NextVisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.inv_freq = nn.Buffer(inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        return (position_ids.unsqueeze(-1) * self.inv_freq).flatten(1)


class Glm5NextVisionPatchEmbed(nn.Module):
    def __init__(self, config: Glm5NextVisionConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states


# ======================================================================
# [MODIFIED CLASS] Glm5NextVisionModel
# Methods patched: __init__, forward, dummy_forward
# ======================================================================


@auto_docstring
class Glm5NextVisionModel(Glm5NextPreTrainedModel):
    config: Glm5NextVisionConfig
    input_modalities = ("image", "video")
    _no_split_modules = ["Glm5NextVisionBlock"]
    _can_record_outputs = {
        "hidden_states": Glm5NextVisionBlock,
        "attentions": Glm5NextVisionAttention,
    }

    # Patch: Glm5NextVisionModel.__init__
    # 1. pass config into post_layernorm RMSNorm
    def __init__(self, config) -> None:
        super().__init__(config)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.patch_embed = Glm5NextVisionPatchEmbed(config)
        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Glm5NextVisionRotaryEmbedding(head_dim // 2)
        self.blocks = nn.ModuleList([Glm5NextVisionBlock(config) for _ in range(config.depth)])
        self.merger = Glm5NextVisionPatchMerger(
            dim=config.out_hidden_size,
            context_dim=config.projection_intermediate_size,
            hidden_act=config.hidden_act,
            swiglu_limit=config.swiglu_limit,
            config=config,
        )
        self.downsample = nn.Conv2d(
            in_channels=config.hidden_size,
            out_channels=config.out_hidden_size,
            kernel_size=config.spatial_merge_size,
            stride=config.spatial_merge_size,
        )
        # --- Patch.1 ---
        self.post_layernorm = Glm5NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        # --- Patch.1 ---
        self.gradient_checkpointing = False
        self.post_init()

    def rot_pos_emb(self, grid_thw):
        warnings.warn(
            f"`{self.__class__.__name__}.rot_pos_emb` is deprecated and will be removed in v5.11. Use `get_vision_position_ids` from `transformers.vision_utils` and apply the rotary embedding module.",
            FutureWarning,
            stacklevel=2,
        )
        position_ids = get_vision_position_ids(grid_thw, self.spatial_merge_size)
        rotary_pos_emb = self.rotary_pos_emb(position_ids)
        return rotary_pos_emb, position_ids

    # Patch: Glm5NextVisionModel.forward
    # 1. consume vit_metadata (cu_seqlens / max_seqlen) with runtime fallback
    # 2. SP-slice rotary tables to match per-rank pixel shards (pad_scale=4)
    # 3. extend cu_seqlens with SP-pad tail when metadata was not precomputed
    # 4. move cu_seqlens to CPU on NPU (FA2 varlen requirement)
    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor,
        **kwargs,
    ) -> BaseModelOutputWithPooling:
        r"""
        Args:
            hidden_states (`torch.Tensor` of shape `(seq_len, hidden_size)`):
                Flattened vision patch features.
            grid_thw (`torch.Tensor` of shape `(num_images_or_videos, 3)`):
                The temporal, height and width of feature shape of each image/video.
        """
        # --- Patch.1 ---
        vit_metadata = kwargs.pop("vit_metadata", None) or {}
        precomputed_grid_thw_list = vit_metadata.get("grid_thw_list")
        precomputed_cu_seqlens = vit_metadata.get("cu_seqlens")
        precomputed_max_seqlen = vit_metadata.get("max_seqlen")
        # --- Patch.1 ---

        # Match Transformers 5.16.1 ``get_vision_position_ids``: an explicit
        # ``kwargs["position_ids"]`` override wins even when host vit_metadata is
        # present. Only then fall back to host-list RoPE (no device sync) or the
        # runtime helper. Unflattened video [t,h,w] expands with the same
        # .repeat(t, 1) order as the HF helper / flattened [[1,h,w]] * t path.
        position_ids = kwargs.pop("position_ids", None)
        if position_ids is None and precomputed_grid_thw_list is not None:
            position_ids = _vision_position_ids_from_grid_list(
                precomputed_grid_thw_list,
                self.spatial_merge_size,
                device=hidden_states.device,
            )
        elif position_ids is None:
            position_ids = get_vision_position_ids(grid_thw, self.spatial_merge_size, kwargs=kwargs)

        if precomputed_cu_seqlens is not None:
            cu_device = torch.device("cpu") if IS_NPU_AVAILABLE else hidden_states.device
            cu_seqlens = precomputed_cu_seqlens.to(
                cu_device,
                dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
                non_blocking=cu_device.type != "cpu",
            )
            max_seqlen = precomputed_max_seqlen
        else:
            cu_seqlens, max_seqlen = get_vision_attention_seqlens(grid_thw, self.config, kwargs=kwargs)

        # Prefer collator-precomputed host list to avoid a per-forward
        # `grid_thw.tolist()` device sync. Fallback covers callers that bypass
        # MainCollator. Do not use cu_seqlens[-1]: precomputed cu may already
        # include an SP-pad tail that is not content tokens.
        grid_list = precomputed_grid_thw_list
        if grid_list is None:
            grid_list = grid_thw.tolist() if torch.is_tensor(grid_thw) else grid_thw
        total_seq_len = sum(int(t) * int(h) * int(w) for t, h, w in grid_list)

        hidden_states = self.patch_embed(hidden_states)
        rotary_emb = self.rotary_pos_emb(position_ids)
        emb = torch.cat((rotary_emb, rotary_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        seq_len, _ = hidden_states.size()
        sp_pad_seq_len = 0
        # --- Patch.2 ---
        if get_parallel_state().sp_enabled:
            cos, sin = position_embeddings
            cos = sp_pad_and_slice(cos, dim=0, pad_value=0, pad_scale=4)
            sin = sp_pad_and_slice(sin, dim=0, pad_value=0, pad_scale=4)
            position_embeddings = (cos, sin)
            sp_size = get_parallel_state().sp_size
            sp_pad_seq_len = seq_len * sp_size - total_seq_len
            # --- Patch.3 ---
            if sp_pad_seq_len > 0 and precomputed_cu_seqlens is None:
                new_cumsum = cu_seqlens[-1] + sp_pad_seq_len
                cu_seqlens = torch.cat([cu_seqlens, new_cumsum.unsqueeze(0)], dim=0)
                if max_seqlen is not None:
                    max_seqlen = max(max_seqlen, sp_pad_seq_len)
            # --- Patch.3 ---
        # --- Patch.2 ---

        if precomputed_max_seqlen is not None:
            max_seqlen = precomputed_max_seqlen
        elif max_seqlen is None:
            max_seqlen = max((int(c2 - c1) for c1, c2 in zip(cu_seqlens[:-1], cu_seqlens[1:])), default=0)

        # --- Patch.4 ---
        if IS_NPU_AVAILABLE and cu_seqlens.device.type != "cpu":
            cu_seqlens = cu_seqlens.cpu()
        # --- Patch.4 ---

        for blk in self.blocks:
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        hidden_states = self.post_layernorm(hidden_states)
        hidden_states = hidden_states.view(
            -1, self.spatial_merge_size, self.spatial_merge_size, hidden_states.shape[-1]
        )
        hidden_states = hidden_states.permute(0, 3, 1, 2)
        hidden_states = self.downsample(hidden_states).view(-1, self.config.out_hidden_size)
        merged_hidden_states = self.merger(hidden_states)
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
        )

    # Patch: Glm5NextVisionModel.dummy_forward (new)
    # 1. FSDP ranks without pixel_values still run the visual encoder
    # 2. SP-aware grid (height scaled by sp_size) + pad_scale=4 pixel slice
    # 3. host-side vit_metadata so dummy forward skips sync-heavy fallback
    def dummy_forward(self):
        patch_size = self.config.patch_size
        temporal_patch_size = self.config.temporal_patch_size
        in_channels = self.config.in_channels
        merge_size = self.spatial_merge_size
        t = 1
        h_base = 2 * merge_size
        w = 2 * merge_size
        # --- Patch.2 ---
        if get_parallel_state().sp_enabled:
            h = h_base * get_parallel_state().sp_size
        else:
            h = h_base
        # --- Patch.2 ---
        num_patches = t * h * w
        pixel_row_size = in_channels * temporal_patch_size * patch_size * patch_size
        # Live parameter dtype — never cache across calls under FSDP2+MP.
        dtype = self.patch_embed.proj.weight.dtype
        device = self.patch_embed.proj.weight.device
        pixel_values = torch.zeros((num_patches, pixel_row_size), dtype=dtype, device=device)
        grid_thw = torch.tensor([[t, h, w]], dtype=torch.int32, device=device)
        # --- Patch.2 ---
        if get_parallel_state().sp_enabled:
            pixel_values = sp_pad_and_slice(pixel_values, dim=0, pad_value=0, pad_scale=4)
        # --- Patch.2 ---
        # --- Patch.3 ---
        cu = [0]
        for _ in range(t):
            cu.append(cu[-1] + h * w)
        vit_metadata = {
            "grid_thw_list": [[t, h, w]],
            "cu_seqlens": torch.tensor(cu, dtype=torch.int32, device="cpu"),
            "max_seqlen": h * w,
        }
        # --- Patch.3 ---
        return self(hidden_states=pixel_values, grid_thw=grid_thw, vit_metadata=vit_metadata)


# ======================================================================
# [MODIFIED CLASS] Glm5NextModel
# Methods patched: get_image_features, get_video_features, get_placeholder_mask, forward
# ======================================================================


@auto_docstring
class Glm5NextModel(Glm5NextPreTrainedModel):
    base_model_prefix = "model"
    # Reference: fix gemma3 grad acc #37208
    accepts_loss_kwargs = False
    config: Glm5NextConfig

    def __init__(self, config):
        super().__init__(config)
        self.visual = Glm5NextVisionModel._from_config(config.vision_config)
        self.language_model = Glm5NextTextModel._from_config(config.text_config)

        # Initialize weights and apply final processing
        self.post_init()

    @accepts_precomputed_kwargs(modality="video")
    @can_return_tuple
    @auto_docstring
    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        # Prefer host grid_thw_list from vit_metadata so frame expansion needs no
        # device→host sync. Fallback keeps the tensor path for direct callers.
        vit_metadata = kwargs.get("vit_metadata") or {}
        grid_thw_list = vit_metadata.get("grid_thw_list")
        if grid_thw_list is not None:
            rows: list[list[int]] = []
            for entry in grid_thw_list:
                t_i, h_i, w_i = (int(x) for x in entry)
                rows.extend([[1, h_i, w_i]] * t_i)
            flattened_video_grid_thw = torch.tensor(rows, dtype=video_grid_thw.dtype, device=video_grid_thw.device)
        else:
            t = video_grid_thw[:, 0]
            hw = video_grid_thw[:, 1:]
            output_size = int(t.sum().item())
            flattened_hw = torch.repeat_interleave(hw, t, dim=0, output_size=output_size)
            prefix_ones = video_grid_thw.new_ones(flattened_hw.shape[0], 1)
            flattened_video_grid_thw = torch.cat([prefix_ones, flattened_hw], dim=1)
        pixel_values_videos = pixel_values_videos.type(self.visual.dtype)
        return self.visual(pixel_values_videos, grid_thw=flattened_video_grid_thw, **kwargs)

    # Patch: Glm5NextModel.get_image_features / get_video_features
    # 1. keep pooler_output flat (skip per-image torch.split) so SP gather works
    @accepts_precomputed_kwargs(modality="image")
    @can_return_tuple
    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        pixel_values = pixel_values.type(self.visual.dtype)
        return self.visual(pixel_values, grid_thw=image_grid_thw, **kwargs)

    # Patch: Glm5NextModel.get_placeholder_mask
    # 1. return raw bool masks without feature-count validation (SP seq lens differ)
    # 2. restore HF embeds-based placeholder detection when input_ids is absent
    def get_placeholder_mask(
        self,
        input_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        image_features: torch.FloatTensor | None = None,
        video_features: torch.FloatTensor | None = None,
    ):
        del image_features, video_features
        if input_ids is None:
            if inputs_embeds is None:
                raise ValueError("get_placeholder_mask requires input_ids or inputs_embeds")
            embed_tokens = self.get_input_embeddings()
            special_mm_mask = (
                inputs_embeds
                == embed_tokens(
                    torch.full((), self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            ).all(-1)
            video_start_mask = (
                inputs_embeds
                == embed_tokens(
                    torch.full((), self.config.video_start_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            ).all(-1)
            video_end_mask = (
                inputs_embeds
                == embed_tokens(
                    torch.full((), self.config.video_end_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            ).all(-1)
            in_video_span = video_start_mask.cumsum(-1) > video_end_mask.cumsum(-1)
        else:
            special_mm_mask = input_ids == self.config.image_token_id
            in_video_span = (input_ids == self.config.video_start_token_id).cumsum(-1) > (
                input_ids == self.config.video_end_token_id
            ).cumsum(-1)
        return special_mm_mask & ~in_video_span, special_mm_mask & in_video_span

    # Patch: Glm5NextModel.forward
    # 1. SP gather embeds + vision features, scatter, then slice back
    # 2. prefer collator image_mask/video_mask; gather input_ids fallback under SP
    # 3. thread vit_metadata from multimodal_metadata
    # 4. FSDP dummy_forward when a rank has no pixels
    # 5. fail fast if position_ids is None under SP (no on-the-fly mrope here)
    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        _reject_unsupported_context_parallel()
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        # --- Patch.2 ---
        image_mask = kwargs.pop("image_mask", None)
        video_mask = kwargs.pop("video_mask", None)
        mm_token_type_ids = kwargs.pop("mm_token_type_ids", None)
        del mm_token_type_ids  # accepted for HF processor compatibility; unused (no M-RoPE)
        # Accepted for API compatibility; encoder-output short-circuit is not
        # implemented. Drop it so it cannot leak into KDA/DSA **kwargs.
        kwargs.pop("mm_encoder_outputs", None)
        # Explicit collator masks stay authoritative. Detect each missing mask
        # independently so a sole image_mask does not skip video detection.
        need_mask_detect = image_mask is None or video_mask is None
        if need_mask_detect and input_ids is not None:
            if get_parallel_state().sp_enabled:
                input_ids_list = [torch.zeros_like(input_ids) for _ in range(get_parallel_state().sp_size)]
                dist.all_gather(input_ids_list, input_ids, group=get_parallel_state().sp_group)
                input_ids_full = torch.cat(input_ids_list, dim=1)
            else:
                input_ids_full = input_ids
            detected_image_mask, detected_video_mask = self.get_placeholder_mask(input_ids_full)
            if image_mask is None:
                image_mask = detected_image_mask
            if video_mask is None:
                video_mask = detected_video_mask
        # embeds-only fallback runs after SP gather below (local shard is wrong).
        # --- Patch.2 ---

        # --- Patch.3 ---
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
        # --- Patch.3 ---

        # --- Patch.1 ---
        if get_parallel_state().sp_enabled:
            inputs_embeds = gather_outputs(inputs_embeds, gather_dim=1, group=get_parallel_state().sp_group)
        # --- Patch.1 ---

        # Embedding-based placeholder detection must see the full sequence under SP.
        if (image_mask is None or video_mask is None) and input_ids is None:
            detected_image_mask, detected_video_mask = self.get_placeholder_mask(None, inputs_embeds=inputs_embeds)
            if image_mask is None:
                image_mask = detected_image_mask
            if video_mask is None:
                video_mask = detected_video_mask

        # --- Patch.4 ---
        # Fixed image then video vision-tower slots on every FSDP rank. A rank
        # that only has one modality (or neither) still runs a dummy through the
        # missing slot so all-gather / reshard collectives stay matched.
        if pixel_values is not None:
            image_embeds = self.get_image_features(pixel_values, image_grid_thw, **image_vit_kwargs).pooler_output
            # --- Patch.1 ---
            if get_parallel_state().sp_enabled:
                image_embeds = gather_outputs(image_embeds, gather_dim=0, group=get_parallel_state().sp_group)
            # --- Patch.1 ---
            embeds_image_mask = (
                image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device, non_blocking=True)
            )
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(embeds_image_mask, image_embeds)
        elif get_parallel_state().fsdp_enabled:
            fake_vision = self.visual.dummy_forward()
            fake_embeds = fake_vision.pooler_output.mean() * 0.0
            inputs_embeds = inputs_embeds + fake_embeds.to(inputs_embeds.device, inputs_embeds.dtype)

        if pixel_values_videos is not None:
            video_embeds = self.get_video_features(
                pixel_values_videos, video_grid_thw, **video_vit_kwargs
            ).pooler_output
            # --- Patch.1 ---
            if get_parallel_state().sp_enabled:
                video_embeds = gather_outputs(video_embeds, gather_dim=0, group=get_parallel_state().sp_group)
            # --- Patch.1 ---
            embeds_video_mask = (
                video_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device, non_blocking=True)
            )
            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(embeds_video_mask, video_embeds)
        elif get_parallel_state().fsdp_enabled:
            fake_vision = self.visual.dummy_forward()
            fake_embeds = fake_vision.pooler_output.mean() * 0.0
            inputs_embeds = inputs_embeds + fake_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        # --- Patch.4 ---

        # --- Patch.1 ---
        # Gate on ulysses_enabled; CP is refused above. Text KDA/DSA exchange
        # heads/sequence internally, so embeds and the padding mask stay local.
        if get_parallel_state().ulysses_enabled:
            sp_group = get_parallel_state().sp_group
            full_seq_len = inputs_embeds.shape[1]
            inputs_embeds = slice_input_tensor(inputs_embeds, dim=1, group=sp_group)
            # Collator keeps attention_mask full-sequence (sp_slice=False). Slice it
            # with embeds so the language tower sees a matching local shard.
            if isinstance(attention_mask, dict):
                attention_mask = {
                    k: (
                        slice_input_tensor(v, dim=-1, group=sp_group)
                        if isinstance(v, torch.Tensor) and v.dim() >= 2 and v.shape[-1] == full_seq_len
                        else v
                    )
                    for k, v in attention_mask.items()
                }
            elif attention_mask is not None and attention_mask.dim() >= 2 and attention_mask.shape[-1] == full_seq_len:
                attention_mask = slice_input_tensor(attention_mask, dim=-1, group=sp_group)
        # --- Patch.1 ---

        # --- Patch.5 ---
        if position_ids is None and get_parallel_state().ulysses_enabled:
            raise RuntimeError(
                "Glm5NextModel.forward: position_ids is None while Ulysses sequence "
                "parallel is enabled; position_ids must be precomputed via "
                "get_position_id_func in the VeOmni data pipeline."
            )
        # --- Patch.5 ---

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        return MoeModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=None,
        )

    def get_parallel_plan(self):
        from .parallel_plan import get_model_parallel_plan as _get_parallel_plan

        return _get_parallel_plan()


# ======================================================================
# [NEW CLASS] Glm5NextForCausalLM
# Text-tower CausalLM entry (lm_head + CE); no vision path.
# ======================================================================


@auto_docstring
class Glm5NextForCausalLM(Glm5NextPreTrainedModel, GenerationMixin):
    """Text-only CausalLM wrapper around ``Glm5NextTextModel``."""

    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}
    config: Glm5NextTextConfig
    _keys_to_ignore_on_load_unexpected = [r"^model.visual.*", r"^visual.*"]
    accepts_loss_kwargs = False

    def __init__(self, config: Glm5NextTextConfig):
        super().__init__(config)
        self.model = Glm5NextTextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        impl = config.ops_config.cross_entropy_loss_implementation
        self.veomni_ce = VeomniOp("cross_entropy_loss", "standard", impl)
        self.loss_function = partial(ForCausalLMLoss, op=self.veomni_ce)
        # Switch-style load_balancing_loss is intentionally not bound: the text
        # router uses sigmoid + e_score_correction_bias (constraint 8d).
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
        output_router_logits: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeCausalLMOutputWithLogProbs:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.
        output_router_logits (`bool`, *optional*):
            Must stay false/None: Switch-style aux LB is disabled for this router (constraint 8d).
        logits_to_keep (`int` or `torch.Tensor`, *optional*, defaults to 0):
            If an `int`, compute logits for only the last `logits_to_keep` tokens.
        """
        _reject_switch_style_router_aux(
            output_router_logits,
            config_flag=bool(self.config.output_router_logits),
        )

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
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
            # Keep full sequence for causal loss; logits_to_keep only trims returned logits.
            loss, logits, fused_linear_aux = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab_size,
                hidden_states=hidden_states,
                weights=self.lm_head.weight,
                **kwargs,
            )
            # ForCausalLMLoss often returns logits=None when given hidden states +
            # weights. Project the requested slice when the caller asks for it.
            if not isinstance(logits_to_keep, int) or logits_to_keep != 0:
                if logits is None:
                    logits = self.lm_head(hidden_states[:, slice_indices, :])
                else:
                    logits = logits[:, slice_indices, ...]
        else:
            logits = self.lm_head(hidden_states[:, slice_indices, :])

        return MoeCausalLMOutputWithLogProbs(
            loss=loss,
            aux_loss=None,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=None,
            fused_linear_aux=fused_linear_aux,
        )

    def get_parallel_plan(self):
        from .parallel_plan import get_causal_lm_parallel_plan as _get_parallel_plan

        return _get_parallel_plan()


# ======================================================================
# [MODIFIED CLASS] Glm5NextForConditionalGeneration
# Methods patched: get_parallel_plan, get_position_id_func, get_metadata_collate_func, __init__, forward
# ======================================================================


@auto_docstring
class Glm5NextForConditionalGeneration(Glm5NextPreTrainedModel, GenerationMixin):
    """
    Main Glm5Next conditional generation class.
    """

    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    # Reference: fix gemma3 grad acc #37208
    accepts_loss_kwargs = False

    # ── ForConditionalGeneration: fused CE (Switch-style LB refused) ─────────
    def __init__(self, config):
        super().__init__(config)
        self.model = Glm5NextModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        impl = config.ops_config.cross_entropy_loss_implementation
        self.veomni_ce = VeomniOp("cross_entropy_loss", "standard", impl)
        self.loss_function = partial(ForCausalLMLoss, op=self.veomni_ce)
        # Switch-style load_balancing_loss is intentionally not bound: the text
        # router uses sigmoid + e_score_correction_bias (constraint 8d).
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
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        output_router_logits: bool | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ):
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.
        pixel_values (`torch.Tensor`, *optional*):
            Image pixel values.
        pixel_values_videos (`torch.FloatTensor`, *optional*):
            Video pixel values.
        image_grid_thw (`torch.LongTensor`, *optional*):
            Image grid metadata.
        video_grid_thw (`torch.LongTensor`, *optional*):
            Video grid metadata.
        output_router_logits (`bool`, *optional*):
            Must stay false/None: Switch-style aux LB is disabled for this router (constraint 8d).
        mm_token_type_ids (`torch.IntTensor`, *optional*):
            Multimodal token type ids (accepted for HF processor compatibility).
        logits_to_keep (`int` or `torch.Tensor`, *optional*, defaults to 0):
            If an `int`, compute logits for only the last `logits_to_keep` tokens.
        mm_encoder_outputs (`dict`, *optional*):
            Optional precomputed multimodal encoder outputs.
        """
        _reject_switch_style_router_aux(
            output_router_logits,
            config_flag=bool(self.config.text_config.output_router_logits),
        )

        image_mask = kwargs.pop("image_mask", None)
        video_mask = kwargs.pop("video_mask", None)
        multimodal_metadata = kwargs.pop("multimodal_metadata", None)
        del mm_encoder_outputs  # accepted for API compatibility; not consumed yet

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_token_type_ids=mm_token_type_ids,
            image_mask=image_mask,
            video_mask=video_mask,
            multimodal_metadata=multimodal_metadata,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep

        loss = None
        logits = None
        fused_linear_aux = None
        if labels is not None:
            # Keep full sequence for causal loss; logits_to_keep only trims returned logits.
            loss, logits, fused_linear_aux = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.text_config.vocab_size,
                hidden_states=hidden_states,
                weights=self.lm_head.weight,
                **kwargs,
            )
            # ForCausalLMLoss often returns logits=None when given hidden states +
            # weights. Project the requested slice when the caller asks for it.
            if not isinstance(logits_to_keep, int) or logits_to_keep != 0:
                if logits is None:
                    logits = self.lm_head(hidden_states[:, slice_indices, :])
                else:
                    logits = logits[:, slice_indices, ...]
        else:
            logits = self.lm_head(hidden_states[:, slice_indices, :])

        return MoeCausalLMOutputWithLogProbs(
            loss=loss,
            aux_loss=None,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=None,
            fused_linear_aux=fused_linear_aux,
        )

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

        if inputs_embeds is not None:
            is_image = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.full((), self.config.image_start_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            )[..., 0]
            is_video_start = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.full((), self.config.video_start_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            )[..., 0]
            is_video_end = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.full((), self.config.video_end_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            )[..., 0]
        else:
            is_image = input_ids == self.config.image_start_token_id
            is_video_start = input_ids == self.config.video_start_token_id
            is_video_end = input_ids == self.config.video_end_token_id

        # Cumulative sum to track if we're inside a video span
        # We'll assume well-formed video tags (i.e. matching starts and ends)
        video_level = torch.cumsum(is_video_start.int() - is_video_end.int(), dim=1)
        inside_video = video_level > 0  # shape (batch_size, seq_length)

        # Mask out image tokens that are inside video spans
        standalone_images = is_image & (~inside_video)

        # Count per batch
        image_counts = standalone_images.sum(dim=1)
        video_counts = is_video_start.sum(dim=1)

        return image_counts, video_counts

    def _expand_inputs_for_generation(
        self,
        expand_size: int = 1,
        is_encoder_decoder: bool = False,
        input_ids: torch.LongTensor | None = None,
        **model_kwargs,
    ) -> tuple[torch.LongTensor, dict[str, Any]]:
        # Overwritten -- Support for expanding tensors without a batch size dimension
        # e.g., pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw, second_per_grid_t
        # pixel_values.shape[0] is sum(seqlen_images for samples)
        # image_grid_thw.shape[0] is sum(num_images for samples)

        if expand_size == 1:
            return input_ids, model_kwargs

        visual_keys = ["pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw", "second_per_grid_ts"]

        def _expand_dict_for_generation_visual(dict_to_expand):
            image_grid_thw = model_kwargs.get("image_grid_thw", None)
            video_grid_thw = model_kwargs.get("video_grid_thw", None)
            image_nums, video_nums = self._get_image_nums_and_video_nums(
                input_ids, inputs_embeds=model_kwargs.get("inputs_embeds", None)
            )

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
                elif key == "second_per_grid_ts":
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=list(video_nums), repeat_times=expand_size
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
        if model_kwargs.get("multimodal_metadata") is not None and (
            model_kwargs.get("image_grid_thw") is not None or model_kwargs.get("video_grid_thw") is not None
        ):
            # Visual tensors/grids have been repeated per beam; cached ViT
            # boundaries must describe the expanded grids rather than the
            # pre-expansion batch.
            model_kwargs.pop("multimodal_metadata")
            collate_multimodal_metadata(model_kwargs, {})

        if input_ids is not None:
            input_ids = input_ids.repeat_interleave(expand_size, dim=0)

        model_kwargs = _expand_dict_for_generation(model_kwargs)

        if is_encoder_decoder:
            if model_kwargs.get("encoder_outputs") is None:
                raise ValueError("If `is_encoder_decoder` is True, make sure that `encoder_outputs` is defined.")
            model_kwargs["encoder_outputs"] = _expand_dict_for_generation(model_kwargs["encoder_outputs"])

        return input_ids, model_kwargs

    @staticmethod
    def create_masks_for_generate(config, inputs_embeds, attention_mask, past_key_values, **_):
        # We only use the base 2D mask as the indexer is reliant on the padding, not the expanded masks.
        # I.e. 4D masks are built afterwards after subsets have been selected in the indexer.
        # Linear attention can reuse the mask as is, making the layer type difference only
        # necessary for the cache.
        attention_mask = create_recurrent_attention_mask(
            config=config.get_text_config(),
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
        )
        # Guarantee the mask to exist for the indexer
        if attention_mask is None:
            attention_mask = torch.ones(
                inputs_embeds.shape[0],
                inputs_embeds.shape[1],
                dtype=torch.bool,
                device=inputs_embeds.device,
            )
        attention_mask = attention_mask.bool()

        return {
            "indexed_attention": attention_mask,
            "deepseek_sparse_attention": attention_mask,
            "linear_attention": attention_mask,
        }

    # ── Parallel plans ───────────────────────────────────────────────────────
    def get_parallel_plan(self):
        from .parallel_plan import get_parallel_plan as _get_parallel_plan

        return _get_parallel_plan()

    def get_position_id_func(self):
        return get_glm5_next_position_ids

    def get_metadata_collate_func(self):
        return collate_multimodal_metadata


__all__ = [
    "Glm5NextPreTrainedModel",
    "Glm5NextTextModel",
    "Glm5NextVisionModel",
    "Glm5NextModel",
    "Glm5NextForCausalLM",
    "Glm5NextForConditionalGeneration",
]
