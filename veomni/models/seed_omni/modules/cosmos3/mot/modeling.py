"""Cosmos3 mixture-of-towers backbone: the reasoner (``und``) and generation (``gen``) towers.

Both towers stay in one module because every block's two passes share one
attention softmax: the generation queries attend to the reasoner's keys of the
same block. A micro-batch of several samples runs as one packed (TND) sequence
in which each sample keeps its own positions, fps and attention range.

Parameter names are the released checkpoint's: the reasoner's ``to_q`` /
``to_k`` / ``to_v`` / ``to_out``, the generator's ``add_*`` / ``to_add_out`` and
everything suffixed ``_moe_gen``.
"""

import math
from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn as nn

from veomni.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from veomni.utils import logging

from ....mixins.base_mixin import BaseMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem
from ...module_modeling_base import PretrainedOmniModule
from ..action.configuration import ACTION_FPS_KEY
from ..flow_connector.configuration import LATENT_SHAPE_KEY
from ..vae.configuration import FPS_KEY
from .configuration import GEN_LENGTH_KEY, Cosmos3MotConfig
from .mot_attention import MotRMSNorm
from .mot_decoder_layer import MoTDecoderLayer
from .mot_rope import (
    MotRope,
    build_action_position_ids,
    build_latent_grid,
    build_segmented_latent_position_ids,
    build_segmented_text_position_ids,
    policy_action_alignment,
)
from .packed_layout import build_packed_layout


logger = logging.get_logger(__name__)

# Policy with no action history and no initial state: action 0 lines up with source frame 1.
POLICY_ACTION_START_FRAME_OFFSET = 1


def _action_start_offsets(offset: int | Sequence[int], count: int) -> list[int]:
    """One frame offset per packed sample. A single int applies to every sample."""
    if isinstance(offset, int):
        return [offset] * count
    values = [int(item) for item in offset]
    if len(values) != count:
        raise ValueError(f"action_start_frame_offset has {len(values)} samples, the video pack has {count}.")
    return values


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
]
