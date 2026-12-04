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
from ..core import (
    MoTDecoderLayer,
    MotRMSNorm,
    MotRope,
    build_latent_grid,
    build_packed_layout,
    build_segmented_latent_position_ids,
    build_segmented_text_position_ids,
)
from ..item_meta import FPS_KEY, LATENT_SHAPE_KEY
from .configuration import Cosmos3MotConfig


logger = logging.get_logger(__name__)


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
        self._clip_items = []
        for index, sample in enumerate(conversation_list or []):
            prompts = [item for item in sample if item.type == "text" and not item.is_dummy]
            clips = [item for item in sample if item.type == "video" and not item.is_dummy]
            if len(prompts) != 1 or len(clips) != 1:
                raise ValueError(
                    f"Cosmos3 sample {index} has {len(prompts)} prompt(s) and {len(clips)} clip(s); expected one of each."
                )
            prompt, clip = prompts[0], clips[0]
            hidden_und.append(prompt.value)
            hidden_gen.append(clip.value)
            und_lengths.append(int(prompt.value.shape[0]))
            latent_grids.append(build_latent_grid(clip.meta[LATENT_SHAPE_KEY], patch))
            fps.append(clip.meta.get(FPS_KEY))
            self._clip_items.append(clip)
        self._conversation_carrier = conversation_list
        return {
            "hidden_und": torch.cat(hidden_und, dim=0),
            "hidden_gen": torch.cat(hidden_gen, dim=0),
            "und_lengths": und_lengths,
            "latent_grids": latent_grids,
            "fps": fps,
        }

    @post_forward("forward")
    def forward_post(self, hidden_gen: torch.Tensor) -> Dict[str, Any]:
        lengths = [int(item.value.shape[0]) for item in self._clip_items]
        for item, rows in zip(self._clip_items, hidden_gen.split(lengths)):
            item.value = rows
        conversation = self._conversation_carrier
        self._conversation_carrier, self._clip_items = None, []
        return {"conversation_list": conversation}

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None
        self._clip_items: list[ConversationItem] = []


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

    def forward(
        self,
        hidden_und: torch.Tensor,
        hidden_gen: torch.Tensor,
        *,
        und_lengths: Sequence[int],
        latent_grids: Sequence[tuple[int, int, int]],
        fps: Optional[Sequence[Optional[float]]] = None,
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        """Packed ``(sum L_und, H)`` prompt embeddings + ``(sum L_gen, H)`` latent rows in.

        ``und_lengths`` / ``latent_grids`` / ``fps`` describe each sample in pack
        order; ``fps`` is the rate of the frames each latent was encoded from
        (``None`` falls back to ``base_fps``). Returns the generation tower's
        normalized output; the reasoner's is never decoded.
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
        und_rope = self.rotary_emb(build_segmented_text_position_ids(und_lengths, device=device))
        gen_rope = self.rotary_emb(
            build_segmented_latent_position_ids(
                latent_grids,
                fps=[self._sample_fps(value) for value in fps],
                base_fps=self.config.base_fps,
                temporal_compression_factor=self.config.temporal_compression_factor,
                enable_fps_modulation=self.config.enable_fps_modulation,
                temporal_offsets=[self._gen_temporal_offset(length) for length in und_lengths],
                device=device,
            )
        )
        layout = None
        if len(und_lengths) > 1:
            layout = build_packed_layout(und_lengths, [t * h * w for t, h, w in latent_grids], device=device)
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


__all__ = ["LAST_LAYER_REASONER_ONLY_KEYS", "TRAINABLE_NAME_KEYS", "Cosmos3Mot"]
