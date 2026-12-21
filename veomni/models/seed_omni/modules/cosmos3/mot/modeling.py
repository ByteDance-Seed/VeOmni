"""Cosmos3 mixture-of-towers backbone: the reasoner (``und``) and generation (``gen``) towers.

Both towers stay in one module because every block's two passes share one
attention softmax: the generation queries attend to the reasoner's keys of the
same block. A micro-batch of several samples runs as one packed (TND) sequence
in which each sample keeps its own positions, fps and attention range.

Parameter names are the released checkpoint's: the reasoner's ``to_q`` /
``to_k`` / ``to_v`` / ``to_out``, the generator's ``add_*`` / ``to_add_out`` and
everything suffixed ``_moe_gen``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import accumulate
from types import SimpleNamespace
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor
from transformers.activations import ACT2FN

from veomni.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from veomni.ops import VeomniOp
from veomni.utils import logging

from ....mixins.base_mixin import BaseMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem
from ...module_modeling_base import PretrainedOmniModule
from ..action.configuration import ACTION_FPS_KEY
from ..flow_connector.configuration import LATENT_SHAPE_KEY
from ..vae.configuration import FPS_KEY
from .configuration import GEN_LENGTH_KEY, Cosmos3MotConfig


logger = logging.get_logger(__name__)

# Policy with no action history and no initial state: action 0 lines up with source frame 1.
POLICY_ACTION_START_FRAME_OFFSET = 1

# Attention rows that accept a packed call with independent ``cu_seq_lens_q`` /
# ``cu_seq_lens_k``.
PACKED_VARLEN_IMPLS = frozenset(
    {
        "eager",
        "veomni_eager",
        "sdpa",
        "veomni_sdpa",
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
    }
)

# Substring whitelist of the parameters trained when the reasoner tower is frozen:
# the recipe's ``keys_to_select = ["moe_gen", ...]`` in checkpoint spelling, where
# the generation attention is exported as ``add_*`` / ``norm_added_*``.
TRAINABLE_NAME_KEYS = (
    "moe_gen",
    "add_q_proj",
    "add_k_proj",
    "add_v_proj",
    "to_add_out",
    "norm_added_q",
    "norm_added_k",
)

# Reasoner parameters whose output only reaches the reasoner's own final hidden
# state, which nothing decodes: the final reasoner ``norm`` and, in the last block,
# everything past the keys / values the generation pass reads. They stay frozen
# under ``train_joint_reasoner`` too, so every trainable parameter gets a gradient
# (what DDP's ``find_unused_parameters=False`` needs) and the freeze table says
# what actually trains. Freezing them changes no update: they never had a gradient.
LAST_LAYER_REASONER_ONLY_KEYS = (
    "self_attn.to_q.",
    "self_attn.norm_q.",
    "self_attn.to_out.",
    "post_attention_layernorm.",
    "mlp.",
)


# ---------------------------------------------------------------------------
# Packed (TND) layout
# ---------------------------------------------------------------------------


def _cumulative(lengths: tuple[int, ...], *, device) -> Tensor:
    return torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device=device)


@dataclass(frozen=True)
class PackedLayout:
    und_lengths: tuple[int, ...]
    gen_lengths: tuple[int, ...]
    und_cu: Tensor
    gen_cu: Tensor
    joint_cu: Tensor

    @property
    def joint_lengths(self) -> tuple[int, ...]:
        return tuple(und + gen for und, gen in zip(self.und_lengths, self.gen_lengths))


def build_packed_layout(und_lengths, gen_lengths, *, device=None) -> PackedLayout:
    und = tuple(int(length) for length in und_lengths)
    gen = tuple(int(length) for length in gen_lengths)
    if len(und) != len(gen) or not und or min(und + gen) <= 0:
        raise ValueError(f"a pack needs one positive (und, gen) length pair per sample, got {und} and {gen}.")
    return PackedLayout(
        und_lengths=und,
        gen_lengths=gen,
        und_cu=_cumulative(und, device=device),
        gen_cu=_cumulative(gen, device=device),
        joint_cu=_cumulative(tuple(a + b for a, b in zip(und, gen)), device=device),
    )


def interleave_und_gen(und: Tensor, gen: Tensor, layout: PackedLayout) -> Tensor:
    """``[und_0..und_n]`` + ``[gen_0..gen_n]`` -> ``[und_0; gen_0; und_1; gen_1; ...]``."""
    parts: list[Tensor] = []
    for und_part, gen_part in zip(und.split(list(layout.und_lengths)), gen.split(list(layout.gen_lengths))):
        parts.extend((und_part, gen_part))
    return torch.cat(parts, dim=0)


# ---------------------------------------------------------------------------
# 3-D interleaved mRoPE
# ---------------------------------------------------------------------------


def build_text_position_ids(num_tokens: int, *, temporal_offset: float = 0, device=None) -> Tensor:
    """``(3, num_tokens)`` ids, identical on all three axes."""
    ids = torch.arange(num_tokens, dtype=torch.float32, device=device) + temporal_offset
    return ids.unsqueeze(0).expand(3, -1).contiguous()


def build_latent_grid(latent_shape: Sequence[int], patch_size: Sequence[int] = (1, 2, 2)) -> tuple[int, int, int]:
    """Patch grid ``(t, h, w)`` of a ``(C, F, H, W)`` latent."""
    _, frames, height, width = (int(size) for size in latent_shape)
    pt, ph, pw = patch_size
    if frames % pt or height % ph or width % pw:
        raise ValueError(f"latent {tuple(latent_shape)} is not divisible by patch {tuple(patch_size)}.")
    return frames // pt, height // ph, width // pw


def latent_temporal_positions(
    grid_t: int,
    *,
    fps: float | None = None,
    base_fps: float = 24.0,
    temporal_compression_factor: int = 4,
    enable_fps_modulation: bool | None = None,
    temporal_offset: float = 0.0,
    device=None,
) -> Tensor:
    """``i * base_fps / fps + temporal_offset`` for ``i < grid_t``.

    ``enable_fps_modulation=None`` modulates only when ``fps`` is given; ``True``
    requires an ``fps``; ``False`` keeps the integer layout.
    """
    modulated = fps is not None if enable_fps_modulation is None else bool(enable_fps_modulation)
    if modulated and fps is None:
        raise ValueError("enable_fps_modulation=True needs the clip's fps.")
    if fps is not None and (fps <= 0 or not math.isfinite(float(fps))):
        raise ValueError(f"fps must be positive and finite, got {fps!r}.")

    index = torch.arange(grid_t, dtype=torch.float32, device=device)
    if not modulated:
        return index + float(temporal_offset)
    # Written in tokens per second like the reference; the compression factor cancels.
    tps = float(fps) / float(temporal_compression_factor)
    base_tps = float(base_fps) / float(temporal_compression_factor)
    return index / tps * base_tps + float(temporal_offset)


def build_latent_position_ids(grid_t: int, grid_h: int, grid_w: int, *, device=None, **temporal_kwargs) -> Tensor:
    """``(3, t*h*w)`` ids in the patchifier's ``t, h, w`` order."""
    t_index = latent_temporal_positions(grid_t, device=device, **temporal_kwargs).view(-1, 1, 1)
    h_index = torch.arange(grid_h, dtype=torch.float32, device=device).view(1, -1, 1)
    w_index = torch.arange(grid_w, dtype=torch.float32, device=device).view(1, 1, -1)
    return torch.stack(
        [
            t_index.expand(grid_t, grid_h, grid_w).reshape(-1),
            h_index.expand(grid_t, grid_h, grid_w).reshape(-1),
            w_index.expand(grid_t, grid_h, grid_w).reshape(-1),
        ],
        dim=0,
    )


def policy_action_alignment(
    latent_frames: int,
    action_steps: int,
    *,
    num_history_actions: int = 0,
    temporal_compression_factor: int = 4,
) -> tuple[bool, int]:
    """Whether the action stream starts with a state row, and its frame offset.

    Infer a state row at source frame 0 only if removing it leaves a positive
    whole number of actions per source-frame interval. A lone row after
    history is a command at frame 1, not an initial state.
    """
    frames = int(latent_frames)
    steps = int(action_steps)
    history = int(num_history_actions)
    factor = int(temporal_compression_factor)
    if frames < 1:
        raise ValueError(f"latent frames must be positive, got {latent_frames}.")
    if factor < 1:
        raise ValueError(f"temporal_compression_factor must be positive, got {temporal_compression_factor}.")
    if history < 0:
        raise ValueError(f"num_history_actions must be >= 0, got {num_history_actions}.")
    if history > steps:
        raise ValueError(f"num_history_actions {history} exceeds the {steps} action steps.")
    pixel_frames = (frames - 1) * factor + 1
    base = steps - history
    if base < 1:
        raise ValueError(f"action steps after history must be positive, got {base}.")
    has_initial_state = base > 1 and pixel_frames > 1 and (base - 1) % (pixel_frames - 1) == 0
    offset = -history if has_initial_state else 1 - history
    return has_initial_state, offset


def build_action_position_ids(
    num_actions: int,
    *,
    fps: float | None,
    base_fps: float,
    base_temporal_compression_factor: int,
    start_frame_offset: int = 1,
    temporal_offset: float = 0.0,
    device=None,
) -> Tensor:
    """``(3, num_actions)`` ids, one token per action step on a ``1x1`` grid.

    This is the official action layout: ``temporal_compression_factor=1`` and
    ``start_frame_offset`` (1 for a policy with no history), while the base
    compression stays the video VAE's. A step therefore lands on a source frame,
    four times finer than a latent frame, and action 0 lines up with source
    frame 1 rather than latent frame 1.
    """
    if num_actions < 1:
        raise ValueError(f"num_actions must be positive, got {num_actions}.")
    if base_temporal_compression_factor < 1:
        raise ValueError(f"base_temporal_compression_factor must be positive, got {base_temporal_compression_factor}.")
    index = torch.arange(num_actions, dtype=torch.float32, device=device)
    if fps is None:
        temporal = index + float(int(temporal_offset) + int(start_frame_offset))
    else:
        if fps <= 0 or not math.isfinite(float(fps)):
            raise ValueError(f"action fps must be positive and finite, got {fps!r}.")
        # tps = fps / 1. base_tps = base_fps / video_compression.
        base_tps = float(base_fps) / float(base_temporal_compression_factor)
        temporal = (index + float(start_frame_offset)) / float(fps) * base_tps + float(temporal_offset)
    return torch.stack(
        [
            temporal,
            torch.zeros(num_actions, dtype=torch.float32, device=device),
            torch.zeros(num_actions, dtype=torch.float32, device=device),
        ],
        dim=0,
    )


def build_segmented_text_position_ids(num_tokens_per_segment: Sequence[int], *, device=None) -> Tensor:
    """Text ids restarting at zero for every sample of a pack."""
    return torch.cat([build_text_position_ids(int(length), device=device) for length in num_tokens_per_segment], dim=1)


def build_segmented_latent_position_ids(
    grids: Sequence[Sequence[int]],
    *,
    fps: Sequence[float | None],
    temporal_offsets: Sequence[float],
    device=None,
    **temporal_kwargs,
) -> Tensor:
    """Latent ids per sample of a pack, each with its own fps and temporal start."""
    return torch.cat(
        [
            build_latent_position_ids(
                int(t), int(h), int(w), fps=fps_i, temporal_offset=offset_i, device=device, **temporal_kwargs
            )
            for (t, h, w), fps_i, offset_i in zip(grids, fps, temporal_offsets)
        ],
        dim=1,
    )


def interleave_mrope_frequencies(axis_frequencies: Tensor, mrope_section: Sequence[int], *, interleaved: bool = True):
    """Fold ``(3, L, F)`` per-axis angles into ``(L, F)``.

    Interleaved (Qwen3-VL): start from the temporal axis and overwrite the H/W stripes
    ``1, 4, 7, ...`` / ``2, 5, 8, ...``. Otherwise a contiguous section split.
    """
    if not interleaved:
        chunks, offset = [], 0
        for axis, size in enumerate(mrope_section):
            chunks.append(axis_frequencies[axis, :, offset : offset + size])
            offset += size
        return torch.cat(chunks, dim=-1)
    mixed = axis_frequencies[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
        index = slice(offset, mrope_section[axis] * 3, 3)
        mixed[:, index] = axis_frequencies[axis][:, index]
    return mixed


class MotRope(nn.Module):
    """``(3, L)`` position ids -> ``(cos, sin)`` tables of shape ``(L, head_dim)``.

    ``inv_freq`` stays fp32. A module-wide ``.to(bfloat16)`` would otherwise round
    the table, and casting it back cannot recover the angles at the generation
    offset (prompt length plus the 15000 modality margin).
    """

    def __init__(self, head_dim: int, *, rope_theta: float, mrope_section: Sequence[int], interleaved: bool = True):
        super().__init__()
        if sum(mrope_section) != head_dim // 2:
            raise ValueError(f"mrope_section {tuple(mrope_section)} must sum to head_dim/2 = {head_dim // 2}.")
        self.head_dim = int(head_dim)
        self.rope_theta = float(rope_theta)
        self.mrope_section = tuple(int(size) for size in mrope_section)
        self.interleaved = interleaved
        self.register_buffer("inv_freq", self._build_inv_freq(torch.device("cpu")), persistent=False)

    def _build_inv_freq(self, device: torch.device) -> Tensor:
        steps = torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim
        return 1.0 / (self.rope_theta**steps)

    def _rebuild_inv_freq(self) -> None:
        """Replace the fp32 table. ``from_pretrained`` installs an uninitialized copy and skips ``_apply``."""
        inv_freq = self.inv_freq
        if inv_freq.device.type == "meta":
            return
        self.inv_freq = self._build_inv_freq(inv_freq.device)

    def _apply(self, fn, recurse: bool = True) -> nn.Module:
        """Rebuild the fp32 table after a dtype or device cast, including ``to_empty``."""
        module = super()._apply(fn, recurse=recurse)
        self._rebuild_inv_freq()
        return module

    def forward(self, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        inv_freq = self.inv_freq
        if inv_freq.device != position_ids.device or inv_freq.dtype != torch.float32:
            inv_freq = self._build_inv_freq(position_ids.device)
            self.inv_freq = inv_freq
        position_ids = position_ids.to(dtype=torch.float32)
        device_type = position_ids.device.type
        autocast = (
            torch.autocast(device_type=device_type, enabled=False)
            if torch.amp.is_autocast_available(device_type)
            else nullcontext()
        )
        with autocast:
            angles = position_ids.unsqueeze(-1) * inv_freq.view(1, 1, -1)
        mixed = interleave_mrope_frequencies(angles, self.mrope_section, interleaved=self.interleaved)
        emb = torch.cat((mixed, mixed), dim=-1)  # rotate-half layout
        return emb.cos(), emb.sin()


# ---------------------------------------------------------------------------
# Joint two-pass attention & decoder block
# ---------------------------------------------------------------------------


class MotRMSNorm(nn.Module):
    """RMSNorm through the ``rms_norm/standard`` op."""

    def __init__(self, size: int, *, eps: float, config=None) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size))
        impl = config.ops_config.rms_norm_implementation if config is not None else "eager"
        self.veomni_rms_norm = VeomniOp("rms_norm", "standard", impl)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.veomni_rms_norm(hidden, self.weight, eps=self.eps)


def bind_mot_attention(module: nn.Module, *, impl: str | None = None, config=None) -> None:
    """Attach the ``attention/standard`` handle and the attributes HF attention interfaces read."""
    if impl is None:
        impl = config.ops_config.attn_implementation if config is not None else "veomni_sdpa"
    module.veomni_attn = VeomniOp("attention", "standard", impl)
    module.is_causal = False
    module.layer_idx = getattr(module, "layer_idx", None)
    module.num_key_value_groups = module.num_attention_heads // module.num_key_value_heads
    module.config = SimpleNamespace(_attn_implementation=impl)


def _attend(
    module: nn.Module, query: Tensor, key: Tensor, value: Tensor, *, is_causal: bool, scaling, dropout
) -> Tensor:
    """One dense attention call on ``(T, heads, head_dim)``; returns the same layout."""
    output, _ = module.veomni_attn(
        module,
        query.unsqueeze(0).transpose(1, 2),
        key.unsqueeze(0).transpose(1, 2),
        value.unsqueeze(0).transpose(1, 2),
        None,
        dropout=dropout,
        scaling=scaling,
        is_causal=is_causal,
        skip_ulysses=True,
    )
    return output.squeeze(0)


def packed_attention_impl(module: nn.Module) -> str:
    """The resolved attention row of ``module`` (``eager`` / ``veomni_sdpa`` / ...)."""
    return str(module.veomni_attn.impl)


def _attend_varlen(
    module: nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    cu_query: Tensor,
    cu_key: Tensor,
    query_lengths: Sequence[int],
    key_lengths: Sequence[int],
    is_causal: bool,
    scaling: float | None,
    dropout: float,
) -> Tensor:
    """One packed (TND) attention call on ``(T, heads, head_dim)`` tensors."""
    impl = packed_attention_impl(module)
    if impl not in PACKED_VARLEN_IMPLS:
        # A dense call over the whole pack would let samples attend to each other.
        raise NotImplementedError(f"Cosmos3 packed attention does not support the {impl!r} attention row.")
    output, _ = module.veomni_attn(
        module,
        query.unsqueeze(0).transpose(1, 2),
        key.unsqueeze(0).transpose(1, 2),
        value.unsqueeze(0).transpose(1, 2),
        None,
        dropout=dropout,
        scaling=scaling,
        is_causal=is_causal,
        skip_ulysses=True,
        cu_seq_lens_q=cu_query,
        cu_seq_lens_k=cu_key,
        max_length_q=max(int(length) for length in query_lengths),
        max_length_k=max(int(length) for length in key_lengths),
    )
    return output.squeeze(0)


def joint_attention(
    module: nn.Module,
    q_und: Tensor,
    k_und: Tensor,
    v_und: Tensor,
    q_gen: Tensor,
    k_gen: Tensor,
    v_gen: Tensor,
    *,
    k_und_for_gen: Tensor | None = None,
    scaling: float | None = None,
    dropout: float = 0.0,
    layout: PackedLayout | None = None,
) -> tuple[Tensor, Tensor]:
    """Causal reasoner pass + full generation pass; ``layout=None`` is one dense sample.

    ``k_und_for_gen`` optionally replaces the und keys in the generation pass only.
    """
    und_keys = k_und if k_und_for_gen is None else k_und_for_gen
    if layout is None:
        out_und = _attend(module, q_und, k_und, v_und, is_causal=True, scaling=scaling, dropout=dropout)
        full_key = torch.cat((und_keys, k_gen), dim=0)
        full_value = torch.cat((v_und, v_gen), dim=0)
        out_gen = _attend(module, q_gen, full_key, full_value, is_causal=False, scaling=scaling, dropout=dropout)
        return out_und, out_gen

    out_und = _attend_varlen(
        module,
        q_und,
        k_und,
        v_und,
        cu_query=layout.und_cu,
        cu_key=layout.und_cu,
        query_lengths=layout.und_lengths,
        key_lengths=layout.und_lengths,
        is_causal=True,
        scaling=scaling,
        dropout=dropout,
    )
    out_gen = _attend_varlen(
        module,
        q_gen,
        interleave_und_gen(und_keys, k_gen, layout),
        interleave_und_gen(v_und, v_gen, layout),
        cu_query=layout.gen_cu,
        cu_key=layout.joint_cu,
        query_lengths=layout.gen_lengths,
        key_lengths=layout.joint_lengths,
        is_causal=False,
        scaling=scaling,
        dropout=dropout,
    )
    return out_und, out_gen


class MotAttention(nn.Module):
    """Two QKVO projection sets (one per tower) feeding one joint attention.

    Attribute names are the released checkpoint's: the reasoner tower uses
    ``to_q/to_k/to_v/to_out`` and ``norm_q/norm_k``, the generation tower the
    diffusers "added" spellings ``add_{q,k,v}_proj/to_add_out`` and
    ``norm_added_{q,k}``.
    """

    def __init__(self, config, *, layer_idx: int = 0) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        head_dim = config.head_dim
        bias = config.attention_bias
        eps = config.rms_norm_eps
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = head_dim
        self.layer_idx = layer_idx
        self.scaling = head_dim**-0.5
        self.attention_dropout = config.attention_dropout

        query_out = self.num_attention_heads * head_dim
        key_value_out = self.num_key_value_heads * head_dim
        self.to_q = nn.Linear(hidden_size, query_out, bias=bias)
        self.to_k = nn.Linear(hidden_size, key_value_out, bias=bias)
        self.to_v = nn.Linear(hidden_size, key_value_out, bias=bias)
        self.to_out = nn.Linear(query_out, hidden_size, bias=bias)

        def qk_norm(enabled: bool) -> nn.Module:
            return MotRMSNorm(head_dim, eps=eps, config=config) if enabled else nn.Identity()

        # Registration order is load-bearing and must not be regrouped: it fixes the order of
        # ``named_parameters()``, which FSDP2 uses to lay out each block's flat gradient buffer
        # and its manual-prefetch list. Reordering these submodules leaves the forward bitwise
        # equal but shifts the last bit of some gradients, which bf16 weights and Adam amplify
        # into a visibly different grad_norm within two steps at dp=8 (dp=4 is unaffected).
        self.norm_q = qk_norm(config.qk_norm_for_text)
        self.norm_k = qk_norm(config.qk_norm_for_text)
        # Only when the generation pass normalises K but the reasoner does not.
        self.k_norm_und_for_gen = (
            MotRMSNorm(head_dim, eps=eps, config=config)
            if config.use_und_k_norm_for_gen and config.qk_norm_for_diffusion and not config.qk_norm_for_text
            else None
        )
        self.norm_added_q = qk_norm(config.qk_norm_for_diffusion)
        self.norm_added_k = qk_norm(config.qk_norm_for_diffusion)
        self.add_q_proj = nn.Linear(hidden_size, query_out, bias=bias)
        self.add_k_proj = nn.Linear(hidden_size, key_value_out, bias=bias)
        self.add_v_proj = nn.Linear(hidden_size, key_value_out, bias=bias)
        self.to_add_out = nn.Linear(query_out, hidden_size, bias=bias)

        rope_impl = config.ops_config.rotary_pos_emb_implementation if config is not None else "eager"
        self.veomni_rope = VeomniOp("rope", "full", rope_impl)
        bind_mot_attention(self, config=config)

    def _project(self, proj_q: nn.Linear, proj_k: nn.Linear, proj_v: nn.Linear, hidden: Tensor):
        query = proj_q(hidden).view(-1, self.num_attention_heads, self.head_dim)
        key = proj_k(hidden).view(-1, self.num_key_value_heads, self.head_dim)
        value = proj_v(hidden).view(-1, self.num_key_value_heads, self.head_dim)
        return query, key, value

    def forward(
        self,
        hidden_und: Tensor,
        hidden_gen: Tensor,
        *,
        und_rope: tuple[Tensor, Tensor],
        gen_rope: tuple[Tensor, Tensor],
        layout: PackedLayout | None = None,
    ) -> tuple[Tensor, Tensor]:
        """``(L_und, hidden)``, ``(L_gen, hidden)`` in, the same shapes out."""
        q_und, k_und, v_und = self._project(self.to_q, self.to_k, self.to_v, hidden_und)
        q_und = self.norm_q(q_und)
        k_und = self.norm_k(k_und)
        k_und_for_gen = None
        if self.k_norm_und_for_gen is not None:
            k_und_for_gen = self.veomni_rope(k_und, self.k_norm_und_for_gen(k_und), und_rope[0], und_rope[1])[1]
        q_und, k_und = self.veomni_rope(q_und, k_und, und_rope[0], und_rope[1])

        q_gen, k_gen, v_gen = self._project(self.add_q_proj, self.add_k_proj, self.add_v_proj, hidden_gen)
        q_gen = self.norm_added_q(q_gen)
        k_gen = self.norm_added_k(k_gen)
        q_gen, k_gen = self.veomni_rope(q_gen, k_gen, gen_rope[0], gen_rope[1])

        out_und, out_gen = joint_attention(
            self,
            q_und,
            k_und,
            v_und,
            q_gen,
            k_gen,
            v_gen,
            k_und_for_gen=k_und_for_gen,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            layout=layout,
        )
        out_und = self.to_out(out_und.reshape(out_und.shape[0], -1))
        out_gen = self.to_add_out(out_gen.reshape(out_gen.shape[0], -1))
        return out_und, out_gen


class MotMLP(nn.Module):
    """SwiGLU feed-forward used by both towers."""

    def __init__(self, hidden_size: int, intermediate_size: int, *, hidden_act: str = "silu") -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(hidden)) * self.up_proj(hidden))


class MoTDecoderLayer(nn.Module):
    """One mixture-of-towers block: per-tower pre-norm, joint attention, per-tower FFN."""

    def __init__(self, config, *, layer_idx: int = 0) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        eps = config.rms_norm_eps
        self.layer_idx = layer_idx
        self.self_attn = MotAttention(config, layer_idx=layer_idx)
        self.mlp = MotMLP(hidden_size, config.intermediate_size, hidden_act=config.hidden_act)
        self.mlp_moe_gen = MotMLP(hidden_size, config.intermediate_size, hidden_act=config.hidden_act)
        self.input_layernorm = MotRMSNorm(hidden_size, eps=eps, config=config)
        self.post_attention_layernorm = MotRMSNorm(hidden_size, eps=eps, config=config)
        self.input_layernorm_moe_gen = MotRMSNorm(hidden_size, eps=eps, config=config)
        self.post_attention_layernorm_moe_gen = MotRMSNorm(hidden_size, eps=eps, config=config)

    def forward(
        self,
        hidden_und: Tensor,
        hidden_gen: Tensor,
        *,
        und_rope: tuple[Tensor, Tensor],
        gen_rope: tuple[Tensor, Tensor],
        layout: PackedLayout | None = None,
    ) -> tuple[Tensor, Tensor]:
        attn_und, attn_gen = self.self_attn(
            self.input_layernorm(hidden_und),
            self.input_layernorm_moe_gen(hidden_gen),
            und_rope=und_rope,
            gen_rope=gen_rope,
            layout=layout,
        )
        residual_und = hidden_und + attn_und
        out_und = residual_und + self.mlp(self.post_attention_layernorm(residual_und))
        residual_gen = hidden_gen + attn_gen
        out_gen = residual_gen + self.mlp_moe_gen(self.post_attention_layernorm_moe_gen(residual_gen))
        return out_und, out_gen


# ---------------------------------------------------------------------------
# Cosmos3MoT OmniModule
# ---------------------------------------------------------------------------


def _action_start_offsets(offset: int | Sequence[int], count: int) -> list[int]:
    """One frame offset per packed sample. A single int applies to every sample."""
    if isinstance(offset, int):
        return [offset] * count
    values = [int(item) for item in offset]
    if len(values) != count:
        raise ValueError(f"action_start_frame_offset has {len(values)} samples, the video pack has {count}.")
    return values


class TrainingMixin(TrainingModuleMixin):
    config: Cosmos3MotConfig

    @pre_forward("forward")
    def forward_pre(
        self, conversation_list: Optional[list[list[ConversationItem]]] = None, **kwargs: Any
    ) -> Dict[str, Any]:
        del kwargs
        if get_parallel_state().sp_size > 1:
            raise NotImplementedError(
                "Cosmos3 joint attention does not support sequence parallelism; set ulysses_size: 1."
            )
        patch = (1, self.config.latent_patch_size, self.config.latent_patch_size)
        hidden_und, hidden_gen, und_lengths, latent_grids, fps = [], [], [], [], []
        action_lengths, action_fps, action_offsets = [], [], []
        self._gen_items = []
        saw_action = False
        for index, sample in enumerate(conversation_list or []):
            prompts = [item for item in sample if item.type == "text" and not item.is_dummy]
            clips = [item for item in sample if item.type == "video" and not item.is_dummy]
            actions = [item for item in sample if item.type == "action" and not item.is_dummy]
            if len(prompts) != 1 or len(clips) != 1 or len(actions) > 1:
                raise ValueError(
                    f"Cosmos3 sample {index} has {len(prompts)} prompt(s), {len(clips)} clip(s) and "
                    f"{len(actions)} action(s); expected one prompt, one clip and at most one action."
                )
            prompt, clip = prompts[0], clips[0]
            hidden_und.append(prompt.value)
            hidden_gen.append(clip.value)
            und_lengths.append(int(prompt.value.shape[0]))
            latent_grids.append(build_latent_grid(clip.meta[LATENT_SHAPE_KEY], patch))
            fps.append(clip.meta.get(FPS_KEY))
            clip.meta[GEN_LENGTH_KEY] = int(clip.value.shape[0])
            self._gen_items.append(clip)
            if actions:
                action = actions[0]
                if ACTION_FPS_KEY not in action.meta:
                    raise ValueError(f"Cosmos3 sample {index} action is missing {ACTION_FPS_KEY}.")
                hidden_gen.append(action.value)
                action.meta[GEN_LENGTH_KEY] = int(action.value.shape[0])
                self._gen_items.append(action)
                action_length = int(action.value.shape[0])
                action_lengths.append(action_length)
                action_fps.append(float(action.meta[ACTION_FPS_KEY]))
                _, offset = policy_action_alignment(
                    latent_grids[-1][0],
                    action_length,
                    temporal_compression_factor=self.config.temporal_compression_factor,
                )
                action_offsets.append(offset)
                saw_action = True
            else:
                action_lengths.append(0)
                action_fps.append(None)
                action_offsets.append(POLICY_ACTION_START_FRAME_OFFSET)
        self._conversation_carrier = conversation_list
        packed = {
            "hidden_und": torch.cat(hidden_und, dim=0),
            "hidden_gen": torch.cat(hidden_gen, dim=0),
            "und_lengths": und_lengths,
            "latent_grids": latent_grids,
            "fps": fps,
        }
        # Omit the action arguments when the batch has none, so the backbone takes
        # the video path it had before action rows existed.
        if saw_action:
            packed["action_lengths"] = action_lengths
            packed["action_fps"] = action_fps
            packed["action_start_frame_offset"] = action_offsets
        return packed

    @post_forward("forward")
    def forward_post(self, hidden_gen: torch.Tensor) -> Dict[str, Any]:
        lengths = [int(item.meta[GEN_LENGTH_KEY]) for item in self._gen_items]
        for item, rows in zip(self._gen_items, hidden_gen.split(lengths)):
            item.value = rows
        conversation = self._conversation_carrier
        self._conversation_carrier, self._gen_items = None, []
        return {"conversation_list": conversation}

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None
        self._gen_items: list[ConversationItem] = []


class Cosmos3Mot(TrainingMixin, BaseMixin, PretrainedOmniModule):
    config_class = Cosmos3MotConfig
    main_input_name = "hidden_gen"
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = True
    _no_split_modules = ["MoTDecoderLayer"]

    def __init__(self, config: Cosmos3MotConfig):
        super().__init__(config)
        # HF's marker; the block loop hands each block to ``_gradient_checkpointing_func``.
        self.gradient_checkpointing = False
        self.layers = nn.ModuleList(
            [MoTDecoderLayer(config, layer_idx=layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        # One final norm per tower; only the generation tower's output is decoded.
        self.norm = MotRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.norm_moe_gen = MotRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.rotary_emb = MotRope(
            config.head_dim,
            rope_theta=config.rope_theta,
            mrope_section=config.mrope_section,
            interleaved=config.mrope_interleaved,
        )
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        """Rebuild ``MotRope.inv_freq`` after HF replaces the non-persistent buffer."""
        if isinstance(module, MotRope):
            module._rebuild_inv_freq()
            return
        super()._init_weights(module)

    def freeze_model(self) -> None:
        """Called by the module runtime before the parallel wrap."""
        train_joint = self.config.train_joint_reasoner
        for name, parameter in self.named_parameters():
            if train_joint:
                parameter.requires_grad_(not self._never_reaches_loss(name))
            else:
                parameter.requires_grad_(any(key in name for key in TRAINABLE_NAME_KEYS))

    def _never_reaches_loss(self, name: str) -> bool:
        if name.startswith("norm."):
            return True
        last_layer = f"layers.{len(self.layers) - 1}."
        return name.startswith(last_layer) and name[len(last_layer) :].startswith(LAST_LAYER_REASONER_ONLY_KEYS)

    @torch.no_grad()
    def forward_policy(
        self,
        policy_prompt: torch.Tensor,
        negative_hidden: torch.Tensor,
        video_hidden: torch.Tensor,
        action_hidden: list[torch.Tensor],
        latent_grid: tuple[int, int, int],
        video_fps: float,
        action_fps: float,
        action_start_frame_offset: int,
        **kwargs: Any,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Pack one policy request for CFG, then return each modality's positive and negative rows."""
        (action,) = action_hidden
        placement = self.norm_moe_gen.weight
        video = video_hidden.to(placement)
        action = action.to(placement)
        hidden = self.forward(
            hidden_und=torch.cat([policy_prompt.to(placement), negative_hidden.to(placement)]),
            hidden_gen=torch.cat([video, action, video, action]),
            und_lengths=[policy_prompt.shape[0], negative_hidden.shape[0]],
            latent_grids=[latent_grid, latent_grid],
            fps=[video_fps, video_fps],
            action_lengths=[action.shape[0], action.shape[0]],
            action_fps=[action_fps, action_fps],
            action_start_frame_offset=action_start_frame_offset,
        )["hidden_gen"]
        pos_video, pos_action, neg_video, neg_action = hidden.split([video.shape[0], action.shape[0]] * 2)
        return {"video_branches": (pos_video, neg_video), "action_branches": (pos_action, neg_action)}

    def forward(
        self,
        hidden_und: torch.Tensor,
        hidden_gen: torch.Tensor,
        *,
        und_lengths: Sequence[int],
        latent_grids: Sequence[tuple[int, int, int]],
        fps: Optional[Sequence[Optional[float]]] = None,
        action_lengths: Optional[Sequence[int]] = None,
        action_fps: Optional[Sequence[Optional[float]]] = None,
        action_start_frame_offset: int | Sequence[int] = POLICY_ACTION_START_FRAME_OFFSET,
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        """Packed ``(sum L_und, H)`` prompt embeddings + ``(sum L_gen, H)`` latent rows in.

        ``und_lengths`` / ``latent_grids`` / ``fps`` describe each sample in pack
        order; ``fps`` is the rate of the frames each latent was encoded from
        (``None`` falls back to ``base_fps``). ``action_lengths`` appends that
        many action tokens after each sample's video rows. Without them the
        positions and the pack are the video forward. Returns the generation
        tower's normalized output; the reasoner's is never decoded.
        """
        del kwargs
        if is_parallel_state_initialized() and get_parallel_state().sp_size > 1:
            raise NotImplementedError(
                "Cosmos3 joint attention does not support sequence parallelism; set ulysses_size: 1 and cp_size: 1."
            )
        if not self.training:
            # Inference may have embedded the prompt on another module's device.
            device = self.norm_moe_gen.weight.device
            dtype = self.norm_moe_gen.weight.dtype
            hidden_und = hidden_und.to(device=device, dtype=dtype)
            hidden_gen = hidden_gen.to(device=device, dtype=dtype)
        device = hidden_gen.device
        fps = list(fps) if fps is not None else [None] * len(und_lengths)
        temporal_offsets = [self._gen_temporal_offset(length) for length in und_lengths]
        sample_fps = [self._sample_fps(value) for value in fps]
        und_rope = self.rotary_emb(build_segmented_text_position_ids(und_lengths, device=device))
        video_ids = build_segmented_latent_position_ids(
            latent_grids,
            fps=sample_fps,
            base_fps=self.config.base_fps,
            temporal_compression_factor=self.config.temporal_compression_factor,
            enable_fps_modulation=self.config.enable_fps_modulation,
            temporal_offsets=temporal_offsets,
            device=device,
        )
        gen_lengths = [t * h * w for t, h, w in latent_grids]
        if action_lengths is not None:
            video_ids, gen_lengths = self._append_action_positions(
                video_ids,
                gen_lengths,
                action_lengths,
                action_fps,
                temporal_offsets,
                action_start_frame_offset,
                device,
            )
        if int(hidden_gen.shape[0]) != sum(gen_lengths):
            raise ValueError(
                f"generation rows are {int(hidden_gen.shape[0])}, the video and action grids cover {sum(gen_lengths)}."
            )
        gen_rope = self.rotary_emb(video_ids)
        layout = None
        if len(und_lengths) > 1:
            layout = build_packed_layout(und_lengths, gen_lengths, device=device)
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                hidden_und, hidden_gen = self._gradient_checkpointing_func(
                    layer, hidden_und, hidden_gen, und_rope=und_rope, gen_rope=gen_rope, layout=layout
                )
            else:
                hidden_und, hidden_gen = layer(
                    hidden_und, hidden_gen, und_rope=und_rope, gen_rope=gen_rope, layout=layout
                )
        return {"hidden_gen": self.norm_moe_gen(hidden_gen)}

    def _append_action_positions(
        self,
        video_ids: torch.Tensor,
        video_lengths: list[int],
        action_lengths: Sequence[int],
        action_fps: Optional[Sequence[Optional[float]]],
        temporal_offsets: Sequence[float],
        start_frame_offset: int | Sequence[int],
        device,
    ) -> tuple[torch.Tensor, list[int]]:
        """Append action ids after each sample's video ids. A 0 length leaves that sample unchanged."""
        lengths = [int(length) for length in action_lengths]
        if len(lengths) != len(video_lengths):
            raise ValueError(f"action_lengths has {len(lengths)} samples, the video pack has {len(video_lengths)}.")
        rates: Sequence[Optional[float]] = list(action_fps) if action_fps is not None else [None] * len(lengths)
        if len(rates) != len(lengths):
            raise ValueError(f"action_fps has {len(rates)} samples, action_lengths has {len(lengths)}.")
        offsets = _action_start_offsets(start_frame_offset, len(lengths))
        parts = []
        cursor = 0
        gen_lengths = []
        for video_length, action_length, offset, rate, frame_offset in zip(
            video_lengths, lengths, temporal_offsets, rates, offsets
        ):
            if action_length < 0:
                raise ValueError(f"action length must be >= 0, got {action_length}.")
            video_part = video_ids[:, cursor : cursor + video_length]
            cursor += video_length
            if action_length:
                if self.config.enable_fps_modulation and rate is None:
                    raise ValueError(f"an action row needs {ACTION_FPS_KEY} when fps modulation is on.")
                action_rate = float(rate) if self.config.enable_fps_modulation else None
                action_part = build_action_position_ids(
                    action_length,
                    fps=action_rate,
                    base_fps=self.config.base_fps,
                    base_temporal_compression_factor=self.config.temporal_compression_factor,
                    start_frame_offset=frame_offset,
                    temporal_offset=offset,
                    device=device,
                )
                parts.append(torch.cat([video_part, action_part], dim=1))
            else:
                parts.append(video_part)
            gen_lengths.append(video_length + action_length)
        if cursor != int(video_ids.shape[1]):
            raise ValueError(f"video position ids cover {int(video_ids.shape[1])} rows, the grids cover {cursor}.")
        return torch.cat(parts, dim=1), gen_lengths

    def _gen_temporal_offset(self, und_len: int) -> float:
        """The generation span starts after the prompt plus the modality margin."""
        return float(und_len) + float(self.config.unified_3d_mrope_temporal_modality_margin)

    def _sample_fps(self, fps: Optional[float]) -> Optional[float]:
        """Without a clip fps the reference falls back to ``base_fps`` (step 1.0 per latent frame)."""
        if fps is None:
            if not self.config.enable_fps_modulation:
                return None
            logger.warning_once(
                f"Cosmos3 mRoPE: no per-sample fps reached the MoT; using base_fps={self.config.base_fps}."
            )
            return self.config.base_fps
        fps = float(fps)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"fps must be positive and finite, got {fps!r}.")
        return fps


__all__ = [
    "LAST_LAYER_REASONER_ONLY_KEYS",
    "POLICY_ACTION_START_FRAME_OFFSET",
    "TRAINABLE_NAME_KEYS",
    "Cosmos3Mot",
    "MoTDecoderLayer",
    "MotAttention",
    "MotRMSNorm",
    "MotRope",
    "PackedLayout",
    "build_action_position_ids",
    "build_latent_grid",
    "build_latent_position_ids",
    "build_packed_layout",
    "build_segmented_latent_position_ids",
    "build_segmented_text_position_ids",
    "build_text_position_ids",
    "joint_attention",
    "latent_temporal_positions",
    "policy_action_alignment",
]
