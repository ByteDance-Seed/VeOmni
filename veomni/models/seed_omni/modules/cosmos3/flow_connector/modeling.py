"""Cosmos3 flow connector: video projections, shared sampling and time conditioning.

``embed_latent`` draws sigma, the noise and the T2V / I2V / V2V clean-prefix mask
from one CPU generator, builds ``x_t``, patchifies it and adds the timestep
embedding; ``decode_velocity`` projects the generation tower's output back to
latent patches and returns the flow-matching loss. The parameter names
(``proj_in`` / ``proj_out`` / ``time_embedder``) are the released checkpoint's.

Inference FSMs live in ``generation_state``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor

from veomni.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from veomni.lora.layers import is_lora_linear

from ....mixins.base_mixin import BaseMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem, iter_desired_items
from ...module_modeling_base import PretrainedOmniModule
from ..action.configuration import (
    ACTION_MODE_KEY,
    DOMAIN_ID_KEY,
    FORWARD_DYNAMICS_ACTION_MODE,
    INVERSE_DYNAMICS_ACTION_MODE,
    RAW_ACTION_DIM_KEY,
    WAM_ACTION_MODE,
)
from ..mot.modeling import build_latent_grid, policy_action_alignment
from ..vae.configuration import LATENT_KEY
from .configuration import LATENT_SHAPE_KEY, Cosmos3FlowConnectorConfig
from .generation_state import (
    SIGNAL_FORWARD_DYNAMICS_COMPLETE,
    SIGNAL_INVERSE_DYNAMICS_COMPLETE,
    SIGNAL_VIDEO_COMPLETE,
    SIGNAL_WAM_COMPLETE,
    Cosmos3InferenceMixin,
    _DenoiseState,
    _WamState,
    combine_cfg,
    video_latent_shape,
)


# ---------------------------------------------------------------------------
# Latent <-> patch rows
# ---------------------------------------------------------------------------


def patchify_latent(latent: torch.Tensor, patch_size: tuple[int, int]) -> torch.Tensor:
    """``[C, F, H, W]`` -> ``[F * H/p * W/p, p*p*C]``."""
    channels, frames, height, width = latent.shape
    ph, pw = patch_size
    if height % ph or width % pw:
        raise ValueError(f"latent spatial size {(height, width)} is not divisible by the patch size {(ph, pw)}.")
    patches = latent.reshape(channels, frames, height // ph, ph, width // pw, pw)
    patches = torch.einsum("cthpwq->thwpqc", patches)
    return patches.reshape(-1, ph * pw * channels)


def unpatchify_latent(
    patches: torch.Tensor, latent_shape: tuple[int, int, int, int], patch_size: tuple[int, int]
) -> torch.Tensor:
    """Inverse of :func:`patchify_latent`."""
    channels, frames, height, width = latent_shape
    ph, pw = patch_size
    shaped = patches.reshape(frames, height // ph, width // pw, ph, pw, channels)
    latent = torch.einsum("thwpqc->cthpwq", shaped)
    return latent.reshape(channels, frames, height, width)


def patch_row_count(latent_shape: tuple[int, int, int, int], patch_size: tuple[int, int]) -> int:
    """Rows :func:`patchify_latent` produces for one latent."""
    _, frames, height, width = latent_shape
    return frames * (height // patch_size[0]) * (width // patch_size[1])


# ---------------------------------------------------------------------------
# Sinusoidal timestep conditioning
# ---------------------------------------------------------------------------


def _build_frequencies(dim: int, max_period: int, *, device=None) -> Tensor:
    half = dim // 2
    return torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=device) / half
    )


def timestep_embedding(t: Tensor, dim: int, *, max_period: int = 10000, frequencies: Tensor | None = None) -> Tensor:
    """``(N,)`` timesteps -> ``(N, dim)`` ``[cos, sin]`` features."""
    if frequencies is None:
        frequencies = _build_frequencies(dim, max_period)
    args = t.to(torch.float32)[:, None] * frequencies.to(device=t.device, dtype=torch.float32)[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class TimestepEmbedder(nn.Module):
    """256-dim sinusoid -> Linear -> SiLU -> Linear."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(frequency_embedding_size, hidden_size)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(hidden_size, hidden_size)
        self.frequency_embedding_size = frequency_embedding_size
        self.hidden_size = hidden_size
        # Keep sinusoid constants in fp32 even when the MLP weights are bf16.
        self.register_buffer(
            "_timestep_frequencies", _build_frequencies(frequency_embedding_size, 10000), persistent=False
        )

    def _rebuild_frequencies(self) -> None:
        """Replace the fp32 table. ``from_pretrained`` installs an uninitialized copy and skips ``_apply``."""
        frequencies = self._timestep_frequencies
        if frequencies.device.type == "meta":
            return
        self._timestep_frequencies = _build_frequencies(
            self.frequency_embedding_size, 10000, device=frequencies.device
        )

    def _apply(self, fn, recurse: bool = True) -> nn.Module:
        """Rebuild fp32 frequencies instead of widening rounded or uninitialized values."""
        module = super()._apply(fn, recurse=recurse)
        self._rebuild_frequencies()
        return module

    def reset_parameters(self) -> None:
        std = 1.0 / math.sqrt(self.frequency_embedding_size)
        nn.init.trunc_normal_(self.linear_1.weight, std=std, a=-3 * std, b=3 * std)
        nn.init.zeros_(self.linear_1.bias)
        std = 1.0 / math.sqrt(self.hidden_size)
        nn.init.trunc_normal_(self.linear_2.weight, std=std, a=-3 * std, b=3 * std)
        nn.init.zeros_(self.linear_2.bias)

    def forward(self, t: Tensor) -> Tensor:
        # The MLP runs in fp32 like the reference's (never bf16-cast) embedder; a bf16
        # MLP is ~3e-3 off on the conditioning vector.
        features = timestep_embedding(t, self.frequency_embedding_size, frequencies=self._timestep_frequencies)
        hidden = nn.functional.linear(
            features, self.linear_1.weight.to(torch.float32), self.linear_1.bias.to(torch.float32)
        )
        hidden = self.act(hidden)
        out = nn.functional.linear(
            hidden, self.linear_2.weight.to(torch.float32), self.linear_2.bias.to(torch.float32)
        )
        return out.to(self.linear_1.weight.dtype)


def add_time_conditioning(
    hidden: Tensor,
    sigma: Tensor,
    embedder: TimestepEmbedder,
    timestep_scale: float,
    *,
    row_weight: Tensor | None = None,
) -> Tensor:
    """``hidden + embedder(sigma * timestep_scale) * row_weight``.

    ``row_weight`` is ``1 - condition_mask`` per row: clean conditioning frames get no
    timestep embedding, as in the reference.
    """
    sigma = torch.as_tensor(sigma).to(device=hidden.device, dtype=torch.float32).reshape(-1)
    if sigma.numel() == 1:
        # One timestep per sample: embed once and broadcast, like the reference; an
        # [N, F] GEMM over repeated rows accumulates differently.
        embedding = embedder(sigma * timestep_scale).to(hidden.dtype).expand(hidden.shape[0], -1)
    else:
        embedding = embedder(sigma * timestep_scale).to(hidden.dtype)
    if row_weight is not None:
        embedding = embedding * row_weight.to(device=hidden.device, dtype=hidden.dtype).reshape(-1, 1)
    return hidden + embedding


# ---------------------------------------------------------------------------
# Rectified-flow sampling & loss
# ---------------------------------------------------------------------------


def shift_times(t: Tensor, shift: float | Tensor | Sequence[float]) -> Tensor:
    """Resolution shift ``shift * t / (1 + (shift - 1) * t)``; scalar or per-sample ``shift``."""
    shift = torch.as_tensor(shift).to(device=t.device, dtype=t.dtype).reshape(-1)
    if shift.numel() == 1:
        shift = shift.reshape(())
    elif shift.numel() != t.shape[0]:
        raise ValueError(f"shift must hold 1 or {t.shape[0]} values, got {shift.numel()}")
    else:
        shift = shift.reshape(*t.shape)
    return shift * t / (1 + (shift - 1) * t)


class TrainTimeSampler:
    """Training-time ``sigma`` sampler: ``uniform``, ``logitnormal`` or ``waver``.

    ``waver`` (the video default) is ``t = 1 - u - s * (cos(pi/2 * u) ** 2 - 1 + u)``
    with ``s = 1.29``. Draws happen in fp32 on the CPU generator, then are cast.
    """

    _WAVER_MODE_S = 1.29

    def __init__(self, distribution: str = "uniform") -> None:
        if distribution not in ("uniform", "logitnormal", "waver"):
            raise NotImplementedError(f"Time distribution {distribution!r} is not implemented.")
        self.distribution = distribution

    @torch.no_grad()
    def __call__(
        self,
        batch_size: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
        shift: float | Tensor | Sequence[float] | None = None,
    ) -> Tensor:
        if self.distribution == "uniform":
            t = torch.rand((batch_size,), generator=generator)
        elif self.distribution == "logitnormal":
            t = torch.sigmoid(torch.randn((batch_size,), generator=generator))
        else:
            u = torch.rand((batch_size,), dtype=torch.float32, generator=generator)
            t = 1.0 - u - self._WAVER_MODE_S * (torch.cos(torch.pi / 2.0 * u) ** 2 - 1 + u)
        t = t.to(device=device, dtype=dtype)
        if shift is not None:
            t = shift_times(t, shift)
        return t


def _broadcast_sigma(sigma: Tensor | float, like: Tensor) -> Tensor:
    """Accept a scalar, ``(batch,)``, a pre-broadcast tensor, or a per-frame ``(T, 1, 1)`` against ``(C, T, H, W)``."""
    if not isinstance(sigma, Tensor):
        return torch.as_tensor(sigma, dtype=like.dtype, device=like.device)
    sigma = sigma.to(device=like.device, dtype=like.dtype)
    if sigma.ndim == like.ndim:
        return sigma
    if sigma.numel() == 1:
        return sigma.reshape(1)
    if sigma.ndim == 1:
        return sigma.reshape(sigma.shape[0], *([1] * (like.ndim - 1)))
    if sigma.ndim == like.ndim - 1 and sigma.shape[0] == like.shape[1]:
        return sigma.reshape(1, *sigma.shape)
    raise ValueError(f"sigma shape {tuple(sigma.shape)} does not broadcast to {tuple(like.shape)}")


def interpolate(noise: Tensor, clean: Tensor, sigma: Tensor | float) -> tuple[Tensor, Tensor]:
    """``x_t = noise * sigma + clean * (1 - sigma)`` and ``target = noise - clean``.

    A per-frame ``sigma * (1 - condition_mask)`` puts conditioning frames on the clean latent.
    """
    weight = _broadcast_sigma(sigma, noise)
    return noise * weight + clean * (1 - weight), noise - clean


def flow_matching_loss(
    pred: Tensor | Sequence[Tensor],
    target: Tensor | Sequence[Tensor],
    *,
    condition_mask: Tensor | Sequence[Tensor] | None = None,
    loss_scale: float = 10.0,
) -> Tensor:
    """Mean over samples of ``(sqerr * (1 - condition_mask)).mean()``, times ``loss_scale``.

    Conditioning frames stay in each sample's denominator, as in the reference.
    """
    preds = list(pred.unbind(0)) if isinstance(pred, Tensor) else list(pred)
    targets = list(target.unbind(0)) if isinstance(target, Tensor) else list(target)
    if condition_mask is None:
        masks = [None] * len(preds)
    else:
        masks = list(condition_mask.unbind(0)) if isinstance(condition_mask, Tensor) else list(condition_mask)
    if not len(preds) == len(targets) == len(masks):
        raise ValueError(f"got {len(preds)} predictions, {len(targets)} targets and {len(masks)} masks.")
    per_sample = []
    for pred_i, target_i, mask_i in zip(preds, targets, masks):
        sqerr = (pred_i - target_i) ** 2
        noisy = torch.ones_like(sqerr) if mask_i is None else (1.0 - mask_i).expand_as(sqerr)
        per_sample.append((sqerr * noisy).mean())
    return torch.stack(per_sample).mean() * loss_scale


# ---------------------------------------------------------------------------
# Cosmos3FlowConnector OmniModule
# ---------------------------------------------------------------------------


def _training_action_mode(action: ConversationItem, index: int) -> str:
    """The mode this graph can train."""
    mode = action.meta.get(ACTION_MODE_KEY)
    if mode in (WAM_ACTION_MODE, FORWARD_DYNAMICS_ACTION_MODE, INVERSE_DYNAMICS_ACTION_MODE):
        return str(mode)
    raise ValueError(
        f"policy sample {index} has action_mode {mode!r}; "
        f"this graph trains {WAM_ACTION_MODE!r}, {FORWARD_DYNAMICS_ACTION_MODE!r}, "
        f"or {INVERSE_DYNAMICS_ACTION_MODE!r}."
    )


def _condition_masks(
    mode: str, frames: int, steps: int, history: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clean-frame masks. 1 is conditioning and stays out of the noised region.

    ``wam`` and ``forward_dynamics`` keep latent frame 0. ``inverse_dynamics``
    keeps every latent frame. ``wam`` and ``inverse_dynamics`` keep the action
    history, and one more row when the action count includes the initial state.
    ``forward_dynamics`` keeps every action step.
    """
    if mode not in (WAM_ACTION_MODE, FORWARD_DYNAMICS_ACTION_MODE, INVERSE_DYNAMICS_ACTION_MODE):
        raise ValueError(f"no condition mask for action_mode {mode!r}.")
    video = torch.zeros((frames, 1, 1), device=device, dtype=torch.float32)
    if mode == INVERSE_DYNAMICS_ACTION_MODE:
        video.fill_(1.0)
    else:
        video[:1] = 1.0
    action = torch.zeros((steps, 1), device=device, dtype=torch.float32)
    if mode == FORWARD_DYNAMICS_ACTION_MODE:
        action.fill_(1.0)
    else:
        has_initial_state, _ = policy_action_alignment(frames, steps, num_history_actions=history)
        clean = history + (1 if has_initial_state else 0)
        if clean:
            action[:clean] = 1.0
    return video, action


class TrainingMixin(TrainingModuleMixin):
    config: Cosmos3FlowConnectorConfig

    @pre_forward("embed_latent")
    def embed_latent_pre(
        self, conversation_list: Optional[list[list[ConversationItem]]] = None, **kwargs: Any
    ) -> Dict[str, Any]:
        del kwargs
        self._conversation_carrier = conversation_list
        self._clip_items = list(iter_desired_items(conversation_list or [], types=["video"]))
        unencoded = [item for item in self._clip_items if not item.meta.get(LATENT_KEY)]
        if unencoded:
            raise ValueError(f"cosmos3_flow_connector.embed_latent got {len(unencoded)} clip(s) with no latent yet.")
        # Cached rows come back on CPU: `batch_to_device` does not traverse conversation
        # items, so placing them is this module's job (the VAE's `encode_pre` does the
        # same). Dtype untouched — `sample_flow` promotes bf16 latents to fp32 itself.
        return {"latents": [item.value.to(self.device) for item in self._clip_items]}

    @post_forward("embed_latent")
    def embed_latent_post(
        self,
        hidden_gen: torch.Tensor,
        gen_lengths: list[int],
        latent_shapes: list[tuple[int, int, int, int]],
        training_target: list[torch.Tensor],
        condition_mask: list[torch.Tensor],
    ) -> Dict[str, Any]:
        for item, rows, shape in zip(self._clip_items, hidden_gen.split(gen_lengths), latent_shapes):
            item.value = rows
            item.meta[LATENT_SHAPE_KEY] = shape
        conversation = self._conversation_carrier
        self._conversation_carrier, self._clip_items = None, []
        return {
            "conversation_list": conversation,
            "training_target": training_target,
            "condition_mask": condition_mask,
        }

    @pre_forward("embed_policy")
    def embed_policy_pre(
        self, conversation_list: Optional[list[list[ConversationItem]]] = None, **kwargs: Any
    ) -> Dict[str, Any]:
        del kwargs
        clips, actions = [], []
        for index, sample in enumerate(conversation_list or []):
            videos = [item for item in sample if item.type == "video" and not item.is_dummy]
            rows = [item for item in sample if item.type == "action" and not item.is_dummy]
            if len(videos) != 1 or len(rows) != 1:
                raise ValueError(
                    f"policy sample {index} has {len(videos)} clip(s) and {len(rows)} action(s); expected one of each."
                )
            clip, action = videos[0], rows[0]
            if not clip.meta.get(LATENT_KEY):
                raise ValueError(f"policy sample {index} has no latent yet.")
            if DOMAIN_ID_KEY not in action.meta or RAW_ACTION_DIM_KEY not in action.meta:
                raise ValueError(f"policy sample {index} action is missing its domain id or raw dim.")
            clips.append(clip)
            actions.append(action)
        self._conversation_carrier = conversation_list
        self._policy_clips = clips
        self._policy_actions = actions
        return {
            "latents": [item.value.to(self.device) for item in clips],
            "actions": [item.value.to(self.device) for item in actions],
            "raw_action_dims": [int(item.meta[RAW_ACTION_DIM_KEY]) for item in actions],
            "action_modes": [_training_action_mode(item, index) for index, item in enumerate(actions)],
        }

    @post_forward("embed_policy")
    def embed_policy_post(
        self,
        video_hidden: list[torch.Tensor],
        noisy_actions: list[torch.Tensor],
        time_embeddings: list[torch.Tensor],
        action_modes: list[str],
        latent_shapes: list[tuple[int, int, int, int]],
        video_target: list[torch.Tensor],
        video_mask: list[torch.Tensor],
        action_target: list[torch.Tensor],
        action_mask: list[torch.Tensor],
    ) -> Dict[str, Any]:
        clips, actions = self._policy_clips, self._policy_actions
        for clip, rows, shape in zip(clips, video_hidden, latent_shapes, strict=True):
            clip.value = rows
            clip.meta[LATENT_SHAPE_KEY] = shape
        for action, tokens in zip(actions, noisy_actions, strict=True):
            action.value = tokens
        conversation = self._conversation_carrier
        self._conversation_carrier, self._policy_clips, self._policy_actions = None, [], []
        return {
            "conversation_list": conversation,
            "time_embeddings": time_embeddings,
            "action_modes": action_modes,
            "video_target": video_target,
            "video_mask": video_mask,
            "action_target": action_target,
            "action_mask": action_mask,
        }

    @pre_forward("decode_velocity")
    def decode_velocity_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        training_target: Optional[list[torch.Tensor]] = None,
        condition_mask: Optional[list[torch.Tensor]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if training_target is None or condition_mask is None:
            raise ValueError("cosmos3_flow_connector.decode_velocity needs embed_latent to run earlier in the graph.")
        clip_items = list(iter_desired_items(conversation_list or [], types=["video"]))
        return {
            "hidden_gen": torch.cat([item.value for item in clip_items], dim=0),
            "latent_shapes": [item.meta[LATENT_SHAPE_KEY] for item in clip_items],
            "training_target": training_target,
            "condition_mask": condition_mask,
        }

    @pre_forward("decode_policy")
    def decode_policy_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        video_target: Optional[list[torch.Tensor]] = None,
        action_modes: Optional[list[str]] = None,
        video_mask: Optional[list[torch.Tensor]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if video_target is None or video_mask is None or action_modes is None:
            raise ValueError("cosmos3_flow_connector.decode_policy needs embed_policy to run earlier in the graph.")
        clips = [item for item in iter_desired_items(conversation_list or [], types=["video"]) if not item.is_dummy]
        return {
            "video_hidden": [item.value for item in clips],
            "latent_shapes": [item.meta[LATENT_SHAPE_KEY] for item in clips],
            "video_target": video_target,
            "video_mask": video_mask,
            "action_modes": action_modes,
        }

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None
        self._clip_items: list[ConversationItem] = []
        self._policy_clips: list[ConversationItem] = []
        self._policy_actions: list[ConversationItem] = []


class Cosmos3FlowConnector(
    TrainingMixin,
    BaseMixin,
    Cosmos3InferenceMixin,
    PretrainedOmniModule,
):
    """Video projections, joint diffusion, and inference FSMs."""

    config_class = Cosmos3FlowConnectorConfig
    main_input_name = "latents"

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        # Projections and the timestep MLP only; the MoT owns the attention.
        return attn_implementation

    def __init__(self, config: Cosmos3FlowConnectorConfig):
        super().__init__(config)
        self.time_embedder = TimestepEmbedder(config.hidden_size)
        self.proj_in = nn.Linear(config.patch_latent_dim, config.hidden_size)
        self.proj_out = nn.Linear(config.hidden_size, config.patch_latent_dim)
        self.train_time_sampler = TrainTimeSampler(config.train_time_video_distribution)
        # Built on first use, inside this module's ParallelState, so it can be seeded per dp rank.
        self._generator: Optional[torch.Generator] = None
        self._denoise_state: Optional[_DenoiseState] = None
        self._wam_state: Optional[_WamState] = None
        self._forward_dynamics_state: Optional[_WamState] = None
        self._inverse_dynamics_state: Optional[_WamState] = None
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """The reference's truncated-normal init; only matters without a checkpoint."""
        if module is self.time_embedder:
            module.reset_parameters()
            module._rebuild_frequencies()
        elif module is self.proj_in or module is self.proj_out:
            std = 1.0 / math.sqrt(module.in_features)
            nn.init.trunc_normal_(module.weight, std=std, a=-3 * std, b=3 * std)
            nn.init.zeros_(module.bias)

    @property
    def patch_size(self) -> tuple[int, int]:
        return (self.config.latent_patch_size, self.config.latent_patch_size)

    def _embed_denoise_video(self, latents: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        rows = patchify_latent(latents, self.patch_size)
        hidden = self.proj_in(rows.to(dtype=self.proj_in.weight.dtype))
        return add_time_conditioning(hidden, timestep, self.time_embedder, self.config.timestep_scale)

    def _unpatchify_latent(self, patches: torch.Tensor, latent_shape: tuple[int, int, int, int]) -> torch.Tensor:
        return unpatchify_latent(patches, latent_shape, self.patch_size)

    def embed_latent(self, latents: list[torch.Tensor], **kwargs: Any) -> Dict[str, Any]:
        """Clean ``(C, T, H, W)`` latents -> noised generation-tower rows, plus what the loss needs.

        A micro-batch of one sample embeds its single timestep once and broadcasts
        it, as the reference does; a packed one embeds one timestep per row.
        """
        del kwargs
        self._refuse_lora()
        noisy, targets, masks, timesteps = self.sample_flow(latents)
        rows = [patchify_latent(latent, self.patch_size) for latent in noisy]
        hidden = self.proj_in(torch.cat(rows, dim=0).to(self.proj_in.weight.dtype))
        gen_lengths = [int(row.shape[0]) for row in rows]
        row_weight = torch.cat(
            [self._noisy_row_weight(mask, tuple(latent.shape), hidden.device) for mask, latent in zip(masks, noisy)]
        )
        if len(noisy) == 1:
            sigma = timesteps[0]
        else:
            sigma = torch.repeat_interleave(
                torch.cat(
                    [timestep.to(device=hidden.device, dtype=torch.float32).reshape(-1) for timestep in timesteps]
                ),
                torch.tensor(gen_lengths, dtype=torch.long, device=hidden.device),
            )
        hidden = add_time_conditioning(
            hidden, sigma, self.time_embedder, self.config.timestep_scale, row_weight=row_weight
        )
        return {
            "hidden_gen": hidden,
            "gen_lengths": gen_lengths,
            "latent_shapes": [tuple(latent.shape) for latent in noisy],
            "training_target": targets,
            "condition_mask": masks,
        }

    def decode_velocity(
        self,
        hidden_gen: torch.Tensor,
        latent_shapes: list[tuple[int, int, int, int]],
        training_target: list[torch.Tensor],
        condition_mask: list[torch.Tensor],
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        """Generation-tower rows -> per-sample velocity -> the mean per-sample loss.

        A plain mean over the micro-batch's samples, packed or not; the trainer
        divides by the number of micro-batches.
        """
        del kwargs
        rows = self.proj_out(hidden_gen)
        lengths = [patch_row_count(shape, self.patch_size) for shape in latent_shapes]
        predictions = [
            unpatchify_latent(part, shape, self.patch_size) for part, shape in zip(rows.split(lengths), latent_shapes)
        ]
        losses = [
            flow_matching_loss(
                prediction.float().unsqueeze(0),
                target.float().unsqueeze(0),
                condition_mask=[mask.to(device=prediction.device, dtype=torch.float32).unsqueeze(0)],
                loss_scale=self.config.loss_scale,
            )
            for prediction, target, mask in zip(predictions, training_target, condition_mask)
        ]
        return {"_loss": torch.stack(losses).mean()}

    def _embed_policy_video(
        self, latent: torch.Tensor, mask: torch.Tensor, timestep: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One timestep vector per sample, shared with the action rows without detaching it."""
        rows = patchify_latent(latent, self.patch_size)
        hidden = self.proj_in(rows.to(self.proj_in.weight))
        time = timestep.to(device=hidden.device, dtype=torch.float32).reshape(1)
        embedding = self.time_embedder(time * self.config.timestep_scale)
        weight = self._noisy_row_weight(mask, tuple(latent.shape), hidden.device)
        return hidden + embedding.to(hidden.dtype) * weight.to(hidden.dtype), embedding

    def embed_policy(
        self,
        latents: list[torch.Tensor],
        actions: list[torch.Tensor],
        raw_action_dims: list[int],
        action_modes: list[str],
        *,
        num_history_actions: int = 0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Sample both modalities together, then hand the same timestep embedding to the action module."""
        del kwargs
        self._refuse_lora()
        history = int(num_history_actions)
        if history < 0:
            raise ValueError(f"num_history_actions must be >= 0, got {num_history_actions}.")
        noisy, video_targets, video_masks, action_noisy, action_targets, action_masks, timesteps = self.sample_policy(
            latents, actions, raw_action_dims, action_modes, num_history_actions=history
        )
        video_hidden, time_embeddings = [], []
        for latent, mask, timestep in zip(noisy, video_masks, timesteps, strict=True):
            hidden, embedding = self._embed_policy_video(latent, mask, timestep)
            video_hidden.append(hidden)
            time_embeddings.append(embedding)
        return {
            "video_hidden": video_hidden,
            "noisy_actions": action_noisy,
            "time_embeddings": time_embeddings,
            "action_modes": action_modes,
            "latent_shapes": [tuple(latent.shape) for latent in noisy],
            "video_target": video_targets,
            "video_mask": video_masks,
            "action_target": action_targets,
            "action_mask": action_masks,
        }

    def decode_policy(
        self,
        video_hidden: list[torch.Tensor],
        latent_shapes: list[tuple[int, int, int, int]],
        video_target: list[torch.Tensor],
        video_mask: list[torch.Tensor],
        action_modes: list[str],
    ) -> Dict[str, torch.Tensor]:
        """Reduce the masked video term. OmniModel adds the action node's loss."""
        if not len(video_hidden) == len(latent_shapes) == len(video_target) == len(video_mask) == len(action_modes):
            raise ValueError("decode_policy received mismatched per-sample lists.")
        video_predictions = [
            unpatchify_latent(self.proj_out(rows), shape, self.patch_size)
            for rows, shape in zip(video_hidden, latent_shapes)
        ]
        video_losses = [
            flow_matching_loss(
                prediction.float().unsqueeze(0),
                target.float().unsqueeze(0),
                condition_mask=[mask.to(device=prediction.device, dtype=torch.float32).unsqueeze(0)],
                loss_scale=self._policy_video_loss_scale(mode),
            )
            for prediction, target, mask, mode in zip(video_predictions, video_target, video_mask, action_modes)
        ]
        video_loss = torch.stack(video_losses).mean()
        return {"_loss": video_loss, "video_loss": video_loss}

    def _policy_video_loss_scale(self, mode: str) -> float:
        """Video multiplier for one sample.

        A ``wam`` sample uses ``loss_scale`` as written, so 0 drops its video term.
        A ``forward_dynamics`` sample with scale 0 still counts the later video
        frames, at the connector default of 10. A non-zero recipe scale is kept.
        """
        scale = float(self.config.loss_scale)
        if mode == FORWARD_DYNAMICS_ACTION_MODE and scale == 0.0:
            return 10.0
        return scale

    @torch.no_grad()
    def sample_policy(
        self,
        latents: list[torch.Tensor],
        actions: list[torch.Tensor],
        raw_action_dims: list[int],
        action_modes: list[str],
        *,
        num_history_actions: int = 0,
    ) -> tuple[
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
    ]:
        """One shared sigma per sample, then video noise, then action noise.

        ``wam`` and ``forward_dynamics`` keep latent frame 0. ``inverse_dynamics``
        keeps every latent frame. ``wam`` and ``inverse_dynamics`` keep the
        action history and noise the rest. ``forward_dynamics`` keeps every
        action step. Columns ``raw_action_dim:`` of the action noise and of
        ``x_t`` stay 0.
        """
        if not len(latents) == len(actions) == len(raw_action_dims) == len(action_modes) or not latents:
            raise ValueError(
                "sample_policy needs one latent, action, raw dim and mode per sample, "
                f"got {len(latents)}, {len(actions)}, {len(raw_action_dims)} and {len(action_modes)}."
            )
        history = int(num_history_actions)
        generator = self._sampling_generator()
        count = len(latents)
        shift = torch.tensor([self.config.shift_for_resolution()] * count, dtype=torch.float32)
        sigmas = self.train_time_sampler(count, generator=generator, shift=shift).to(torch.float32)
        noisy, video_targets, video_masks = [], [], []
        action_noisy, action_targets, action_masks, timesteps = [], [], [], []
        for index, (clean, action, raw_dim, mode) in enumerate(zip(latents, actions, raw_action_dims, action_modes)):
            clean = clean.float()
            if clean.ndim != 4 or int(clean.shape[1]) < 1:
                raise ValueError(f"policy latent must be (C, T, H, W) with T >= 1, got {tuple(clean.shape)}.")
            sigma = sigmas[index : index + 1]
            matrix = action.float()
            if matrix.ndim != 2 or int(matrix.shape[1]) != self.config.action_dim:
                raise ValueError(
                    f"policy action must be [steps, {self.config.action_dim}], got {tuple(matrix.shape)}."
                )
            width = int(raw_dim)
            if width < 1 or width > int(matrix.shape[1]):
                raise ValueError(f"raw_action_dim must be in 1..{int(matrix.shape[1])}, got {raw_dim}.")
            steps = int(matrix.shape[0])
            if history > steps:
                raise ValueError(f"num_history_actions {history} exceeds the {steps} action steps.")
            video_mask, action_mask = _condition_masks(str(mode), int(clean.shape[1]), steps, history, clean.device)
            video_noise = torch.randn(clean.shape, generator=generator, dtype=torch.float32).to(clean.device)
            effective = sigma.to(device=video_noise.device).reshape(1, 1, 1) * (1.0 - video_mask)
            x_t, target = interpolate(video_noise, clean, effective)
            noisy.append(x_t)
            video_targets.append(target)
            video_masks.append(video_mask)

            matrix = matrix.clone()
            matrix[:, width:] = 0
            action_noise = torch.randn(matrix.shape, generator=generator, dtype=torch.float32).to(matrix.device)
            action_noise[:, width:] = 0
            action_mask = action_mask.to(device=matrix.device)
            effective_action = sigma.to(device=action_noise.device).reshape(1, 1) * (1.0 - action_mask)
            action_x, action_target = interpolate(action_noise, matrix, effective_action)
            action_x = action_x.clone()
            action_x[:, width:] = 0
            action_noisy.append(action_x)
            action_targets.append(action_target)
            action_masks.append(action_mask)
            timesteps.append((sigma * self.config.num_train_timesteps).to(torch.float32))
        return noisy, video_targets, video_masks, action_noisy, action_targets, action_masks, timesteps

    def _refuse_lora(self) -> None:
        adapted = [name for name, module in self.named_modules() if is_lora_linear(module)]
        if adapted:
            raise ValueError(
                f"cosmos3_flow_connector is trained in full and takes no LoRA adapters; the LoRA config matched {adapted}. "
                "Narrow lora_config.target_modules to the other modules."
            )

    @torch.no_grad()
    def sample_flow(
        self, latents: list[torch.Tensor]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """``(x_t, target, condition_mask, timestep)`` per sample.

        ``x_t = noise * sigma + clean * (1 - sigma)`` with ``sigma = 0`` on the clean
        prefix frames; ``target = noise - clean``; ``condition_mask`` is
        ``(T_lat, 1, 1)`` with ``1`` on clean frames; ``timestep = sigma *
        num_train_timesteps``. Draw order — every sigma, then per sample its noise
        and then its mask — is the reference's.
        """
        generator = self._sampling_generator()
        count = len(latents)
        shift = torch.tensor([self.config.shift_for_resolution()] * count, dtype=torch.float32)
        sigmas = self.train_time_sampler(count, generator=generator, shift=shift).to(torch.float32)
        noisy, targets, masks, timesteps = [], [], [], []
        for index, clean in enumerate(latents):
            # fp32 from here to the ``proj_in`` cast, as the reference: in the latents' bf16,
            # ``x_t`` would round sigma (0.999 -> 1.0) away from the timestep the model is told.
            clean = clean.float()
            sigma = sigmas[index : index + 1]
            noise = torch.randn(clean.shape, generator=generator, dtype=torch.float32).to(clean.device)
            # Drawn after the noise, so the noise stream does not depend on the mixture.
            mask = self._sample_condition_mask(clean, generator)
            effective_sigma = sigma.to(device=noise.device).reshape(1, 1, 1) * (
                1.0 - mask.to(device=noise.device, dtype=sigma.dtype)
            )
            x_t, target = interpolate(noise, clean, effective_sigma)
            noisy.append(x_t)
            targets.append(target)
            masks.append(mask)
            timesteps.append((sigma * self.config.num_train_timesteps).to(torch.float32))
        return noisy, targets, masks, timesteps

    def _sample_condition_mask(self, clean: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """Clean prefix of 0 (T2V), 1 (I2V) or 2 (V2V) latent frames, at least one frame left noisy."""
        latent_frames = int(clean.shape[1])
        options = self.config.conditioning_probabilities()
        draw = float(torch.rand((), generator=generator, dtype=torch.float32))
        cumulative = 0.0
        num_clean = options[-1][0]
        for frames, probability in options:
            cumulative += probability
            if draw < cumulative:
                num_clean = frames
                break
        num_clean = max(0, min(num_clean, latent_frames - 1))
        # float32: a bf16 mask would round ``1 - mask`` and leak sigma into clean frames.
        mask = torch.zeros((latent_frames, 1, 1), device=clean.device, dtype=torch.float32)
        if num_clean:
            mask[:num_clean] = 1.0
        return mask

    def _noisy_row_weight(self, mask: torch.Tensor, latent_shape: tuple[int, ...], device) -> torch.Tensor:
        """Per-frame mask -> per-patch-row ``1 - mask``: clean frames get no timestep embedding."""
        weight = mask.to(device=device, dtype=torch.float32).reshape(-1)
        grid_t, grid_h, grid_w = build_latent_grid(latent_shape, (1, *self.patch_size))
        if weight.numel() != grid_t:
            raise ValueError(f"condition_mask has {weight.numel()} frames but the latent has {grid_t}.")
        return (1.0 - weight).reshape(grid_t, 1).expand(grid_t, grid_h * grid_w).reshape(-1, 1).contiguous()

    def _sampling_generator(self) -> torch.Generator:
        if self._generator is None:
            self._generator = torch.Generator(device="cpu")
            dp_rank = get_parallel_state().dp_rank if is_parallel_state_initialized() else 0
            self._generator.manual_seed(int(self.config.seed) + dp_rank)
        return self._generator

    def rng_state_dict(self) -> Dict[str, torch.Tensor]:
        """Sampling state to checkpoint per rank; see :meth:`OmniModuleRuntime.extra_state`."""
        return {"generator": self._sampling_generator().get_state()}

    def load_rng_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        self._sampling_generator().set_state(state["generator"])


__all__ = [
    "SIGNAL_FORWARD_DYNAMICS_COMPLETE",
    "SIGNAL_INVERSE_DYNAMICS_COMPLETE",
    "SIGNAL_VIDEO_COMPLETE",
    "SIGNAL_WAM_COMPLETE",
    "Cosmos3FlowConnector",
    "TimestepEmbedder",
    "TrainTimeSampler",
    "add_time_conditioning",
    "combine_cfg",
    "flow_matching_loss",
    "interpolate",
    "patch_row_count",
    "patchify_latent",
    "shift_times",
    "timestep_embedding",
    "unpatchify_latent",
    "video_latent_shape",
]
