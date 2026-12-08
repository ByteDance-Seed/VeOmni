"""Shared denoise state, UniPC setup, and the video-plus-action row projection.

Wam and forward dynamics both pack video rows then action rows and pin the
conditioned coordinates after each UniPC step. Text-to-video uses the latent
shape, CFG, and channel helpers from this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from diffusers import UniPCMultistepScheduler

from .....utils.conversation import ConversationItem
from ...core import add_time_conditioning, patchify_latent, unpatchify_latent
from ...item_meta import FPS_KEY
from ..configuration import T2V_GENERATION_DEFAULTS


SIGNAL_VIDEO_COMPLETE = "video_complete"
SIGNAL_WAM_COMPLETE = "wam_complete"
SIGNAL_FORWARD_DYNAMICS_COMPLETE = "forward_dynamics_complete"
SIGNAL_INVERSE_DYNAMICS_COMPLETE = "inverse_dynamics_complete"


# Fallback transcription of the release ``scheduler/scheduler_config.json``.
# A connector loaded from that checkpoint uses ``config.scheduler_config`` instead.
# UniPC gives Karras sigmas precedence over shifted-flow sigmas, so flow_shift
# does not change this schedule.
_UNIPC_CONFIG = {
    "beta_end": 0.02,
    "beta_schedule": "linear",
    "beta_start": 0.0001,
    "disable_corrector": [],
    "dynamic_thresholding_ratio": 0.995,
    "final_sigmas_type": "zero",
    "flow_shift": 1.0,
    "lower_order_final": True,
    "num_train_timesteps": 1000,
    "predict_x0": True,
    "prediction_type": "flow_prediction",
    "rescale_betas_zero_snr": False,
    "sample_max_value": 1.0,
    "sigma_max": 200.0,
    "sigma_min": 0.147,
    "solver_order": 2,
    "solver_type": "bh2",
    "steps_offset": 0,
    "thresholding": False,
    "time_shift_type": "exponential",
    "timestep_spacing": "linspace",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": False,
    "use_exponential_sigmas": False,
    "use_flow_sigmas": True,
    "use_karras_sigmas": True,
}


def video_latent_shape(
    *,
    num_frames: int,
    height: int,
    width: int,
    latent_channels: int,
    spatial_scale: int = 16,
    temporal_scale: int = 4,
    latent_patch_size: int = 2,
) -> tuple[int, int, int, int]:
    """Pixel video -> ``(C, T_lat, H_lat, W_lat)`` on the Wan grid the patchifier can cut."""
    if spatial_scale <= 0 or temporal_scale <= 0 or latent_patch_size <= 0 or latent_channels <= 0:
        raise ValueError(
            "spatial_scale, temporal_scale, latent_patch_size and latent_channels must be positive, "
            f"got {(spatial_scale, temporal_scale, latent_patch_size, latent_channels)}."
        )
    unit = spatial_scale * latent_patch_size
    if height % unit or width % unit or height <= 0 or width <= 0:
        raise ValueError(
            f"height and width must be positive multiples of {unit} "
            f"(VAE stride {spatial_scale} x patch {latent_patch_size}), got {height}x{width}."
        )
    if num_frames < 1 or (num_frames - 1) % temporal_scale:
        raise ValueError(
            f"num_frames must be {temporal_scale}k+1 so the Wan VAE emits an integer frame count, got {num_frames}."
        )
    return (
        latent_channels,
        (num_frames - 1) // temporal_scale + 1,
        height // spatial_scale,
        width // spatial_scale,
    )


def combine_cfg(positive: torch.Tensor, negative: torch.Tensor, scale: float) -> torch.Tensor:
    """``v = v_neg + scale * (v_pos - v_neg)`` in fp32."""
    positive = positive.float()
    negative = negative.float()
    return negative + float(scale) * (positive - negative)


@dataclass
class _DenoiseState:
    latents: torch.Tensor
    prompt: torch.Tensor
    negative: torch.Tensor
    grid: tuple[int, int, int]
    fps: float
    guidance_scale: float
    step_index: int
    scheduler: Any


@dataclass
class _WamState:
    """One wam denoise. Frame 0 of ``clean_latent`` and the action history stay put."""

    latents: torch.Tensor
    clean_latent: torch.Tensor
    action: torch.Tensor
    clean_action: torch.Tensor
    video_mask: torch.Tensor
    action_mask: torch.Tensor
    raw_dim: int
    domain_id: int
    action_fps: float
    prompt: torch.Tensor
    negative: torch.Tensor
    grid: tuple[int, int, int]
    fps: float
    guidance_scale: float
    step_index: int
    video_scheduler: Any
    action_scheduler: Any


def _prompt_embedding(conversation_list: list[Any] | None) -> torch.Tensor:
    if not conversation_list:
        raise ValueError("cosmos3_flow_connector denoising requires a conversation_list.")
    sample = conversation_list if isinstance(conversation_list[0], ConversationItem) else conversation_list[0]
    prompts = [item for item in sample if item.type == "text" and not item.is_dummy]
    if len(prompts) != 1 or not torch.is_tensor(prompts[0].value) or not prompts[0].value.is_floating_point():
        raise ValueError("cosmos3_flow_connector denoising needs the prompt embedding from encode_prompt.")
    embedding = prompts[0].value
    if embedding.dim() != 2:
        raise ValueError(f"prompt embedding must be (tokens, hidden), got {tuple(embedding.shape)}.")
    return embedding


def _conversation_samples(conversation_list: list[Any] | None) -> list[list[ConversationItem]]:
    if not conversation_list:
        raise ValueError("cosmos3_flow_connector wam denoising requires a conversation_list.")
    if isinstance(conversation_list[0], ConversationItem):
        return [list(conversation_list)]
    return conversation_list


def _wam_items(conversation_list: list[Any] | None) -> tuple[ConversationItem, ConversationItem | None]:
    samples = _conversation_samples(conversation_list)
    if len(samples) != 1:
        raise ValueError(f"wam denoising encodes one sample, got {len(samples)}.")
    videos = [item for item in samples[0] if item.type == "video" and not item.is_dummy]
    actions = [item for item in samples[0] if item.type == "action" and not item.is_dummy]
    if len(videos) != 1 or len(actions) > 1:
        raise ValueError(f"wam denoising needs one clip and at most one action, got {len(videos)} and {len(actions)}.")
    return videos[0], actions[0] if actions else None


def _positive_whole(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        or value != int(value)
    ):
        raise ValueError(f"{name} must be a positive whole number, got {value!r}.")
    return float(value)


def _video_fps(video: ConversationItem, generation_kwargs: dict[str, Any]) -> float:
    fps = video.meta.get(FPS_KEY, generation_kwargs.get("fps", T2V_GENERATION_DEFAULTS["fps"]))
    return _positive_whole(fps, "fps")


def _unipc_scheduler(flow_shift: float, num_train_timesteps: int, scheduler_config: dict[str, Any] | None = None):
    """Build UniPC from the checkpoint config, or the in-code fallback when it is absent.

    ``from_config`` ignores ``_class_name`` and ``_diffusers_version``, so the
    release JSON can be passed through. ``flow_shift`` is overwritten either way;
    with ``use_karras_sigmas`` it does not change the timesteps.
    """
    config = dict(scheduler_config or _UNIPC_CONFIG)
    config["flow_shift"] = float(flow_shift)
    config["num_train_timesteps"] = int(num_train_timesteps)
    return UniPCMultistepScheduler.from_config(config)


class DenoiseMixin:
    """Row projection, velocity readout, and the pin shared by the action modes.

    Listed on the connector after the mode mixins. ``_latent_channels`` is also
    what text-to-video uses to size its noise.
    """

    def _wam_rows(self, state: _WamState, timestep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows = patchify_latent(state.latents, self.patch_size)
        video_hidden = self.proj_in(rows.to(dtype=self.proj_in.weight.dtype))
        video_hidden = add_time_conditioning(
            video_hidden,
            timestep,
            self.time_embedder,
            self.config.timestep_scale,
            row_weight=self._noisy_row_weight(state.video_mask, tuple(state.latents.shape), video_hidden.device),
        )
        projected = self._project_action(self.action_proj_in, state.action, state.domain_id)
        projected = projected + self.action_modality_embed.to(dtype=projected.dtype).view(1, -1)
        action_hidden = add_time_conditioning(
            projected,
            timestep,
            self.time_embedder,
            self.config.timestep_scale,
            row_weight=(1.0 - state.action_mask).to(device=projected.device, dtype=torch.float32).reshape(-1, 1),
        )
        return video_hidden, action_hidden

    def _wam_velocity(
        self, rows: torch.Tensor, state: _WamState, video_rows: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video = unpatchify_latent(self.proj_out(rows[:video_rows]), tuple(state.latents.shape), self.patch_size)
        action = self._project_action(self.action_proj_out, rows[video_rows:], state.domain_id)
        return video.float(), action.float()

    def _pin_wam(self, state: _WamState) -> None:
        """Put conditioned video frames and the action history back, and clear the padded tail."""
        state.latents = state.latents.clone()
        clean_frames = state.video_mask.reshape(-1) > 0
        state.latents[:, clean_frames] = state.clean_latent[:, clean_frames]
        history = int(state.action_mask[:, 0].sum().item())
        state.action = state.action.clone()
        if history:
            state.action[:history] = state.clean_action[:history]
        state.action[:, state.raw_dim :] = 0

    def _latent_channels(self) -> int:
        patch = int(self.config.latent_patch_size)
        channels, remainder = divmod(int(self.config.patch_latent_dim), patch * patch)
        if remainder or channels <= 0:
            raise ValueError(
                f"patch_latent_dim {self.config.patch_latent_dim} is not {patch}x{patch} latent channels."
            )
        return channels
