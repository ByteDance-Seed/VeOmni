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

"""DeepSeek-V4.1 vision tower (``deepseek_v41_vision``): ViT + aligner + span.

Ported from the released ``inference/vision.py``; transformers 5.16.1 has no
``deepseek_v41_vision`` to patch, so the stack is written out here.

This module emits an image's **entire** LLM span, not just the patch rows:

    [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]

The three delimiters are learned ``(out_hidden_size,)`` embeddings, and they live
here rather than in the text encoder because they are not tokenizer tokens -- in
the released checkpoint every position of the span carries ``image_token_id`` in
``input_ids`` and only the token *type* tells them apart. Keeping the whole span
on this side means the sibling text encoder never has to know an image layout and
the backbone just splices one contiguous segment.

The released reference runs one image per forward (its attention is full and
bidirectional *within* an image). Here the images of a micro-batch are packed into
one varlen sequence with ``cu_seqlens`` at the image boundaries, which is the same
computation -- an image still attends only to itself -- in one kernel call.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_layers import GradientCheckpointingLayer

from veomni.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from veomni.distributed.sequence_parallel import (
    gather_heads_scatter_seq,
    gather_outputs,
    gather_seq_scatter_heads,
    sp_pad_and_slice,
)
from veomni.ops import VeomniOp

from ....mixins.base_mixin import BaseMixin
from ....mixins.training_module_mixin import (
    TrainingModuleMixin,
    packed_pre_forward,
    post_forward,
    pre_forward,
)
from ....utils.conversation import ConversationItem, iter_desired_items
from ...module_modeling_base import PretrainedOmniModule
from .configuration import DeepseekV41VisionEncoderConfig
from .processing import (
    _OMNI_TOKEN_TYPES,
    _OMNI_VIT_GRID,
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    DeepseekV41VisionImageProcessor,
    DeepseekV41VisionPreprocessor,
    image_token_types,
)


class _VisualOutputSlot(NamedTuple):
    """How ``forward_post`` scatters one encoded image's span back onto the carrier."""

    item: ConversationItem
    span_len: int


@lru_cache(maxsize=32)
def _vision_freqs(n_h: int, n_w: int, dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """2D RoPE cos/sin for an ``n_h x n_w`` patch grid, ``(n_h * n_w, 1, dim)`` each.

    The first half of ``dim`` rotates by the row index and the second half by the
    column index, so one rotate-half over the full head dim carries both axes.
    Cached because a training batch repeats a handful of distinct grids.
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)


class DeepseekV41VisionRMSNorm(nn.Module):
    """RMS norm with an fp32 weight, normalizing in fp32.

    Written out rather than imported from ``deepseek_v4``: the backbone's norm is
    tied to that config's ``rms_norm_eps`` (1e-20), while the ViT's is a plain 1e-6
    that the released ``vision.py`` hardcodes and the vision config never mentions.
    """

    def __init__(self, dim: int, eps: float = 1e-6, rms_impl: str | None = None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.veomni_rms_norm = VeomniOp("rms_norm", "deepseek_v4", rms_impl)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.veomni_rms_norm(x, self.weight, eps=self.eps)


class DeepseekV41VisionPatchEmbed(nn.Module):
    def __init__(self, config: DeepseekV41VisionEncoderConfig):
        super().__init__()
        self.proj = nn.Linear(3 * config.patch_size**2, config.hidden_size)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return self.proj(patches.flatten(1))


class DeepseekV41VisionAttention(nn.Module):
    """Full bidirectional attention within one image, packed varlen across images."""

    def __init__(self, config: DeepseekV41VisionEncoderConfig):
        super().__init__()
        self.config = config
        self.n_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scaling = 1.0 / math.sqrt(self.head_dim)
        self.is_causal = False
        self.wqkv = nn.Linear(config.hidden_size, 3 * config.hidden_size)
        self.wo = nn.Linear(config.hidden_size, config.hidden_size)
        rope_impl = config.ops_implementation.get("rotary_pos_emb_vision_implementation")
        if rope_impl is None:
            rope_impl = config.ops_implementation.get("rotary_pos_emb_implementation")
        self.veomni_rope = VeomniOp("rope", "full", rope_impl)
        attn_impl = config.ops_implementation.get(
            "attn_implementation",
            getattr(config, "_attn_implementation", None),
        )
        self.veomni_attn = VeomniOp("attention", "standard", attn_impl or "sdpa")

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        n = x.size(0)
        q, k, v = (t.view(n, self.n_heads, self.head_dim) for t in self.wqkv(x).chunk(3, dim=-1))
        cos_half = cos.squeeze(1)
        sin_half = sin.squeeze(1)
        cos_full = torch.cat([cos_half, cos_half], dim=-1)
        sin_full = torch.cat([sin_half, sin_half], dim=-1)
        q, k = self.veomni_rope(q, k, cos_full, sin_full)

        sp_enabled = is_parallel_state_initialized() and get_parallel_state().sp_enabled
        if sp_enabled:
            sp_group = get_parallel_state().sp_group
            q = gather_seq_scatter_heads(q, seq_dim=0, head_dim=1, group=sp_group)
            k = gather_seq_scatter_heads(k, seq_dim=0, head_dim=1, group=sp_group)
            v = gather_seq_scatter_heads(v, seq_dim=0, head_dim=1, group=sp_group)

        attn_dtype = (
            torch.bfloat16 if v.dtype == torch.float32 and "flash_attention" in self.veomni_attn.impl else v.dtype
        )
        q_attn = q.to(attn_dtype).transpose(0, 1).unsqueeze(0)
        k_attn = k.to(attn_dtype).transpose(0, 1).unsqueeze(0)
        v_attn = v.to(attn_dtype).transpose(0, 1).unsqueeze(0)
        packed_slices = getattr(cu_seqlens, "_packed_sequence_slices", None)
        slice_kwargs = (
            {"packed_sequence_slices": packed_slices, "packed_sequence_slices_k": packed_slices}
            if packed_slices is not None
            else {}
        )
        out, _ = self.veomni_attn(
            self,
            q_attn,
            k_attn,
            v_attn,
            attention_mask=None,
            scaling=self.scaling,
            dropout=0.0,
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=max_seqlen,
            max_length_k=max_seqlen,
            is_causal=False,
            skip_ulysses=True,
            **slice_kwargs,
        )
        out = out.squeeze(0)

        if sp_enabled:
            out = gather_heads_scatter_seq(out, head_dim=1, seq_dim=0, group=sp_group)
        return self.wo(out.reshape(n, -1).to(x.dtype))


class DeepseekV41VisionMLP(nn.Module):
    """Fused-gate SwiGLU: ``w1`` emits gate and up in one ``2 * intermediate`` matmul."""

    def __init__(self, config: DeepseekV41VisionEncoderConfig):
        super().__init__()
        self.w1 = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class DeepseekV41VisionBlock(GradientCheckpointingLayer):
    def __init__(self, config: DeepseekV41VisionEncoderConfig):
        super().__init__()
        rms_impl = config.ops_implementation.get("rms_norm_implementation")
        self.norm1 = DeepseekV41VisionRMSNorm(config.hidden_size, rms_impl=rms_impl)
        self.attn = DeepseekV41VisionAttention(config)
        self.norm2 = DeepseekV41VisionRMSNorm(config.hidden_size, rms_impl=rms_impl)
        self.mlp = DeepseekV41VisionMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, cu_seqlens, max_seqlen)
        return x + self.mlp(self.norm2(x))


class DeepseekV41ViT(nn.Module):
    """DeepSeek ViT: patch embed -> 32 blocks with 2D RoPE -> final norm."""

    def __init__(self, config: DeepseekV41VisionEncoderConfig):
        super().__init__()
        self.gradient_checkpointing = False
        rms_impl = config.ops_implementation.get("rms_norm_implementation")
        self.patch_embed = DeepseekV41VisionPatchEmbed(config)
        self.blocks = nn.ModuleList([DeepseekV41VisionBlock(config) for _ in range(config.num_hidden_layers)])
        self.norm = DeepseekV41VisionRMSNorm(config.hidden_size, rms_impl=rms_impl)

    def forward(
        self,
        patches: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        x = self.patch_embed(patches)
        for block in self.blocks:
            x = block(x, cos, sin, cu_seqlens, max_seqlen)
        return self.norm(x)


class DeepseekV41Aligner(nn.Module):
    """``downsample_ratio``-square patch cells -> one backbone-width token each."""

    def __init__(self, config: DeepseekV41VisionEncoderConfig):
        super().__init__()
        self.downsample_ratio = config.downsample_ratio
        in_dim = config.hidden_size * self.downsample_ratio**2
        self.w1 = nn.Linear(in_dim, config.out_hidden_size)
        self.w2 = nn.Linear(config.out_hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        ratio = self.downsample_ratio
        x = x.view(n_h, n_w, -1).permute(2, 0, 1)
        # Pad right/bottom to whole cells; a partial cell at the edge is kept, which
        # is why the token grid is a ceil-divide rather than a floor-divide.
        x = F.pad(x, (0, -n_w % ratio, 0, -n_h % ratio))
        x = F.unfold(x.unsqueeze(0), ratio, stride=ratio).squeeze(0).transpose(0, 1)
        return self.w2(F.gelu(self.w1(x)))


def build_deepseek_v41_vit_batch(
    items: list[ConversationItem],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, list[list[int]], list[torch.Tensor], list[_VisualOutputSlot]]:
    """One packed ViT batch from CPU-preprocessed image items."""
    patches, grids, token_types, slots = [], [], [], []
    for item in items:
        patches.append(item.value.to(device=device, dtype=dtype))
        grids.append(list(item.meta[_OMNI_VIT_GRID]))
        types = item.meta[_OMNI_TOKEN_TYPES]
        token_types.append(types)
        slots.append(_VisualOutputSlot(item=item, span_len=int(types.numel())))
    return torch.cat(patches, dim=0), grids, token_types, slots


def build_deepseek_v41_vit_metadata(
    grids: list[list[int]],
    rope_dim: int,
    rope_theta: float,
    device: torch.device,
    *,
    padded_total: int | None = None,
) -> dict[str, Any]:
    """``cu_seqlens`` at the image boundaries plus the concatenated 2D RoPE tables."""
    cu: list[int] = [0]
    cos_parts, sin_parts = [], []
    for n_h, n_w in grids:
        cu.append(cu[-1] + n_h * n_w)
        cos, sin = _vision_freqs(int(n_h), int(n_w), rope_dim, float(rope_theta))
        cos_parts.append(cos)
        sin_parts.append(sin)
    cos = torch.cat(cos_parts, dim=0).to(device)
    sin = torch.cat(sin_parts, dim=0).to(device)
    if is_parallel_state_initialized() and get_parallel_state().sp_enabled:
        sp_size = get_parallel_state().sp_size
        if padded_total is not None:
            if padded_total < cu[-1] or padded_total % sp_size != 0:
                raise ValueError(
                    f"padded_total={padded_total} must be >= {cu[-1]} and divisible by sp_size={sp_size}."
                )
            pad = padded_total - cu[-1]
        else:
            pad = -cu[-1] % sp_size
        if pad:
            cu.append(cu[-1] + pad)
            if padded_total is not None:
                pad_shape = list(cos.shape)
                pad_shape[0] = pad
                cos = torch.cat((cos, cos.new_zeros(pad_shape)), dim=0)
                sin = torch.cat((sin, sin.new_zeros(pad_shape)), dim=0)
        cos = sp_pad_and_slice(cos, dim=0, pad_value=0)
        sin = sp_pad_and_slice(sin, dim=0, pad_value=0)
    packed_slices = tuple(zip(cu, cu[1:]))
    cu_tensor = torch.tensor(cu, dtype=torch.int32, device=device)
    cu_tensor._packed_sequence_slices = packed_slices
    cu_tensor._host_cu = tuple(cu)
    return {
        "cu_seqlens": cu_tensor,
        "max_seqlen": max((b - a for a, b in packed_slices), default=0),
        "cos": cos,
        "sin": sin,
    }


def scatter_deepseek_v41_visual_embeds(
    slots: list[_VisualOutputSlot],
    spans: torch.Tensor,
    *,
    sp_rank: int = 0,
    sp_size: int = 1,
) -> None:
    """Write each image's assembled span back onto its conversation item.

    With ``sp_size > 1`` (``skip_sp_gather_between_modules``) the tensor holds the
    *full* packed row of spans — this tower's own sequence parallelism is over patch
    rows and is gathered inside :meth:`_encode` — so each item receives its
    intersection with this rank's carrier window rather than a whole span, and the
    backbone receives the shard it expects.
    """
    lengths = [slot.span_len for slot in slots]
    if not lengths:
        return
    if sp_size <= 1:
        for item_span, slot in zip(torch.split(spans, lengths, dim=0), slots, strict=True):
            slot.item.value = item_span
        return

    from ...base.sp_shard import pad_sp_shard, sp_local_len, sp_valid_in_window, split_sp_sharded_tensor

    valid_len = sum(lengths)
    local_len = sp_local_len(valid_len, sp_size)
    rows = sp_valid_in_window(valid_len, sp_rank, sp_size)
    start = min(sp_rank * local_len, valid_len)
    # ``split_sp_sharded_tensor`` takes the padded window width and drops the pad
    # tail itself, so rebuild it here from the real rows this rank owns.
    window = pad_sp_shard(spans.narrow(0, start, rows), valid_len, sp_size, dim=0)
    for item_span, slot in zip(split_sp_sharded_tensor(window, lengths, sp_rank, sp_size), slots, strict=True):
        slot.item.value = item_span


class TrainingMixin(TrainingModuleMixin):
    """Graph hooks for the DeepSeek-V4.1 ViT (training path).

    Every user image in the micro-batch goes through one packed forward. When a
    micro-batch holds no image at all, the CPU worker has appended a single
    ``is_dummy`` user-image anchor, which travels the same path -- it carries patches
    and a grid exactly like a real one, so the FSDP collectives still fire and the
    branch stays out of the forward.
    """

    config: DeepseekV41VisionEncoderConfig
    device: torch.device
    dtype: torch.dtype

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None
        self._visual_output_slots: list[_VisualOutputSlot] | None = None

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: list[list[ConversationItem]] | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        self._conversation_carrier = conversation_list
        if not getattr(self.config, "enable_vision", True):
            self._visual_output_slots = []
            return {"pixel_values": None}
        image_items = list(iter_desired_items(conversation_list, types=["image"], exclude_roles=["assistant"]))
        real_items = [item for item in image_items if not item.is_dummy]
        # Mirror ``modality_groups``: run real images when any exist; fall back to
        # the dummy placeholder(s) only on an all-dummy micro-batch so SP scatter
        # and gather partition the exact same item list.
        items = real_items if real_items else image_items
        if not items:
            self._visual_output_slots = []
            return {"pixel_values": None}
        pixel_values, grids, token_types, slots = build_deepseek_v41_vit_batch(
            items, device=self.device, dtype=self.dtype
        )
        vit_metadata = build_deepseek_v41_vit_metadata(
            grids, self.config.rope_dim, self.config.rope_theta, self.device
        )
        if get_parallel_state().sp_size > 1:
            pixel_values = sp_pad_and_slice(pixel_values, dim=0, pad_value=0)
        self._visual_output_slots = slots
        return {
            "pixel_values": pixel_values,
            "grids": grids,
            "token_types": token_types,
            "vit_metadata": vit_metadata,
        }

    @post_forward("forward")
    def forward_post(self, image_embeds: torch.Tensor | None = None) -> dict[str, Any]:
        conversation = self._conversation_carrier
        slots = self._visual_output_slots
        self._conversation_carrier = None
        self._visual_output_slots = None
        if image_embeds is not None and slots:
            ps = get_parallel_state()
            if ps.sp_size > 1 and ps.skip_sp_gather_between_modules:
                scatter_deepseek_v41_visual_embeds(
                    slots,
                    image_embeds,
                    sp_rank=ps.sp_rank,
                    sp_size=ps.sp_size,
                )
            else:
                scatter_deepseek_v41_visual_embeds(slots, image_embeds)
        return {"conversation_list": conversation}

    @packed_pre_forward("forward")
    def packed_forward_pre(
        self,
        pixel_values: torch.Tensor | None = None,
        image_grid_hw: torch.Tensor | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        if not getattr(self.config, "enable_vision", True):
            return {"pixel_values": None}
        if pixel_values is None or pixel_values.numel() == 0:
            return self.dummy_inputs()
        if image_grid_hw is None:
            raise ValueError("`image_grid_hw` must be provided alongside `pixel_values`.")
        grids = [[int(h), int(w)] for h, w in image_grid_hw.detach().reshape(-1, 2).cpu().tolist()]
        ratio = self.config.downsample_ratio
        token_types = [image_token_types(-(-h // ratio), -(-w // ratio)) for h, w in grids]
        patches = pixel_values.to(device=self.device, dtype=self.dtype, non_blocking=True)
        vit_metadata = build_deepseek_v41_vit_metadata(
            grids, self.config.rope_dim, self.config.rope_theta, self.device
        )
        if is_parallel_state_initialized() and get_parallel_state().sp_enabled:
            patches = sp_pad_and_slice(patches, dim=0, pad_value=0)
        return {
            "pixel_values": patches,
            "grids": grids,
            "token_types": token_types,
            "vit_metadata": vit_metadata,
        }

    def dummy_inputs(self) -> dict[str, Any]:
        ratio, patch = self.config.downsample_ratio, self.config.patch_size
        grids = [[ratio, ratio]]
        pixel_values = torch.zeros(ratio * ratio, 3, patch, patch, device=self.device, dtype=self.dtype)
        vit_metadata = build_deepseek_v41_vit_metadata(
            grids, self.config.rope_dim, self.config.rope_theta, self.device
        )
        if is_parallel_state_initialized() and get_parallel_state().sp_enabled:
            pixel_values = sp_pad_and_slice(pixel_values, dim=0, pad_value=0)
        return {
            "pixel_values": pixel_values,
            "grids": grids,
            "token_types": [image_token_types(1, 1)],
            "vit_metadata": vit_metadata,
        }


class DeepseekV41VisionEncoder(TrainingMixin, BaseMixin, PretrainedOmniModule):
    """DeepSeek-V4.1 vision tower: ViT + aligner + the three learned span delimiters."""

    config_class = DeepseekV41VisionEncoderConfig
    # Each image's span is a carrier item, so the assembled spans split at this
    # rank's carrier window and are written back item by item. This tower's own
    # sequence parallelism is over patch rows and is gathered inside ``_encode``
    # before the spans are built; the carrier handoff is what ``forward_post``
    # applies on top of that, so the backbone gets a shard rather than full spans.
    supports_sp_sharded_handoff = True
    image_processor_class = DeepseekV41VisionImageProcessor
    preprocessor_class = DeepseekV41VisionPreprocessor
    base_model_prefix = "deepseek_v41_vision"
    main_input_name = "pixel_values"
    _no_split_modules = ["DeepseekV41VisionBlock"]
    supports_gradient_checkpointing = True

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        # Vision blocks resolve attention locally via VeomniOp / varlen FA2 / SDPA.
        return attn_implementation

    def __init__(self, config: DeepseekV41VisionEncoderConfig):
        super().__init__(config)
        self.config = config
        self.vision = DeepseekV41ViT(config)
        self.aligner = DeepseekV41Aligner(config)
        # Span delimiters, in backbone width. Named as in the released checkpoint so
        # the convert step moves them across without a rename table.
        self.image_start = nn.Parameter(torch.zeros(config.out_hidden_size))
        self.image_end = nn.Parameter(torch.zeros(config.out_hidden_size))
        self.image_newline = nn.Parameter(torch.zeros(config.out_hidden_size))
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        if isinstance(module, DeepseekV41VisionEncoder):
            nn.init.zeros_(module.image_start)
            nn.init.zeros_(module.image_end)
            nn.init.zeros_(module.image_newline)

    def freeze_model(self) -> None:
        """When ``config.freeze``, freeze the ViT but keep the aligner trainable.

        The aligner is the projection into the backbone's embedding space, so it is
        the part that has to move when the backbone does; the ViT itself is a
        general-purpose encoder. When ``enable_vision=False`` (or ``freeze_aligner=True``),
        the aligner and span delimiters are also frozen.
        """
        vision_disabled = not getattr(self.config, "enable_vision", True)
        if self.config.freeze or vision_disabled:
            self.vision.requires_grad_(False)
        if getattr(self.config, "freeze_aligner", False) or vision_disabled:
            self.aligner.requires_grad_(False)
            self.image_start.requires_grad_(False)
            self.image_end.requires_grad_(False)
            self.image_newline.requires_grad_(False)
        elif self.config.freeze:
            self.aligner.requires_grad_(True)

    def _assemble_span(
        self,
        rows: torch.Tensor,
        types: torch.Tensor,
        *,
        n_llm_h: int | None = None,
        n_llm_w: int | None = None,
    ) -> torch.Tensor:
        """Aligner rows + learned delimiters -> one ``(span_len, out_hidden_size)`` block."""
        if (
            n_llm_h is not None
            and n_llm_w is not None
            and rows.shape[0] == n_llm_h * n_llm_w
            and types.numel() == n_llm_h * (n_llm_w + 1) + 2
        ):
            dtype = rows.dtype
            hidden = rows.size(-1)
            start = self.image_start.to(dtype).unsqueeze(0)
            end = self.image_end.to(dtype).unsqueeze(0)
            newline = self.image_newline.to(dtype).view(1, 1, hidden).expand(n_llm_h, 1, hidden)
            body = torch.cat([rows.view(n_llm_h, n_llm_w, hidden), newline], dim=1).reshape(-1, hidden)
            return torch.cat([start, body, end], dim=0)
        types = types.to(rows.device)
        span = rows.new_empty(types.numel(), rows.size(-1))
        span[types == IMAGE] = rows
        span[types == IMAGE_START] = self.image_start.to(rows.dtype)
        span[types == IMAGE_END] = self.image_end.to(rows.dtype)
        span[types == IMAGE_NEW_LINE] = self.image_newline.to(rows.dtype)
        return span

    def _encode(
        self,
        pixel_values: torch.Tensor,
        grids: list[list[int]],
        token_types: list[torch.Tensor],
        vit_metadata: dict[str, Any],
    ) -> torch.Tensor:
        if self.config.freeze and not any(p.requires_grad for p in self.vision.parameters()):
            with torch.no_grad():
                features = self.vision(
                    pixel_values.to(self.dtype),
                    vit_metadata["cos"],
                    vit_metadata["sin"],
                    vit_metadata["cu_seqlens"],
                    vit_metadata["max_seqlen"],
                )
        else:
            features = self.vision(
                pixel_values.to(self.dtype),
                vit_metadata["cos"],
                vit_metadata["sin"],
                vit_metadata["cu_seqlens"],
                vit_metadata["max_seqlen"],
            )
        if is_parallel_state_initialized() and get_parallel_state().sp_enabled:
            features = gather_outputs(features, gather_dim=0, group=get_parallel_state().sp_group)
        cu_tensor = vit_metadata["cu_seqlens"]
        cu = getattr(cu_tensor, "_host_cu", None)
        if cu is None:
            cu = cu_tensor.tolist()
        ratio = self.config.downsample_ratio
        spans = []
        for index, (n_h, n_w) in enumerate(grids):
            patch_rows = features[int(cu[index]) : int(cu[index + 1])]
            n_llm_h = -(-int(n_h) // ratio)
            n_llm_w = -(-int(n_w) // ratio)
            spans.append(
                self._assemble_span(
                    self.aligner(patch_rows, int(n_h), int(n_w)),
                    token_types[index],
                    n_llm_h=n_llm_h,
                    n_llm_w=n_llm_w,
                )
            )
        return torch.cat(spans, dim=0)

    def generate(
        self,
        conversation_list: list[ConversationItem] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Encode user images in ``conversation_list`` and scatter visual spans in place."""
        del kwargs
        if not conversation_list:
            return {"conversation_list": conversation_list}
        items = [p for p in conversation_list if p.type == "image" and p.role == "user" and not p.is_dummy]
        if not getattr(self.config, "enable_vision", True):
            if items:
                raise ValueError(
                    "DeepseekV41VisionEncoder received image inputs while enable_vision=False; "
                    "enable vision or omit images from the request."
                )
            return {"conversation_list": conversation_list}
        if not items:
            return {"conversation_list": conversation_list}
        patches, grids, token_types, slots = build_deepseek_v41_vit_batch(items, device=self.device, dtype=self.dtype)
        metadata = build_deepseek_v41_vit_metadata(grids, self.config.rope_dim, self.config.rope_theta, self.device)
        if is_parallel_state_initialized() and get_parallel_state().sp_enabled:
            patches = sp_pad_and_slice(patches, dim=0, pad_value=0)
        spans = self.forward(
            pixel_values=patches,
            grids=grids,
            token_types=token_types,
            vit_metadata=metadata,
        )["image_embeds"]
        scatter_deepseek_v41_visual_embeds(slots, spans)
        return {"conversation_list": conversation_list}

    def forward(  # type: ignore[override]
        self,
        pixel_values: torch.Tensor | None = None,
        grids: list[list[int]] | None = None,
        token_types: list[torch.Tensor] | None = None,
        vit_metadata: dict[str, Any] | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        del kwargs
        if pixel_values is None or not getattr(self.config, "enable_vision", True):
            return {"image_embeds": None}
        return {"image_embeds": self._encode(pixel_values, grids, token_types, vit_metadata)}


__all__ = [
    "DeepseekV41Aligner",
    "DeepseekV41ViT",
    "DeepseekV41VisionEncoder",
    "build_deepseek_v41_vit_batch",
    "build_deepseek_v41_vit_metadata",
    "scatter_deepseek_v41_visual_embeds",
]
