"""Shared denoise state, UniPC setup and joint video/action diffusion steps."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from diffusers import UniPCMultistepScheduler

from veomni.data.seed_omni.utils.action_meta import ACTION_FPS_KEY, DOMAIN_ID_KEY, RAW_ACTION_DIM_KEY
from veomni.data.seed_omni.utils.media_metadata import is_frame_rate

from .....utils.conversation import ConversationItem
from ...core import policy_action_alignment, unpatchify_latent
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
    clean_frames: int
    clean_rows: int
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
    action_start_frame_offset: int = 1
    output_fps: int | None = None

    def action_output(self) -> dict[str, Any]:
        return {
            "generated_action": self.action[:, : self.raw_dim].contiguous(),
            "generated_action_meta": {
                DOMAIN_ID_KEY: self.domain_id,
                ACTION_FPS_KEY: self.action_fps,
                RAW_ACTION_DIM_KEY: self.raw_dim,
            },
        }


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


def _action_conditioning(action: ConversationItem | None, latent_frames: int, history: int) -> tuple[int, int]:
    """Clean prefix length and RoPE offset for WAM and inverse dynamics."""
    if action is None:
        # Synthetic rows are all predictions, never an observed frame-zero state.
        if history:
            raise ValueError("num_history_actions requires an action item.")
        return 0, 1
    has_state, offset = policy_action_alignment(latent_frames, action.value.shape[0], num_history_actions=history)
    return history + int(has_state), offset


def _positive_rate(value: Any, name: str) -> float:
    if not is_frame_rate(value):
        raise ValueError(f"{name} must be positive and finite, got {value!r}.")
    return float(value)


def _video_fps(video: ConversationItem, generation_kwargs: dict[str, Any]) -> float:
    fps = video.meta.get(FPS_KEY, generation_kwargs.get("fps", T2V_GENERATION_DEFAULTS["fps"]))
    return _positive_rate(fps, "fps")


def _output_fps(generation_kwargs: dict[str, Any], conditioning_fps: float) -> int:
    """Only the video writer needs a whole rate. Never round the RoPE timeline."""
    if "fps" not in generation_kwargs:
        return max(1, round(conditioning_fps))
    fps = _positive_rate(generation_kwargs["fps"], "fps")
    if not math.isclose(fps, round(fps), rel_tol=1e-12):
        raise ValueError(f"Video output fps must be a positive whole number, got {fps!r}.")
    return round(fps)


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

    def _prepare_policy_query(self, state: _WamState, conversation_list: list[Any] | None) -> dict[str, Any]:
        timestep = state.video_scheduler.timesteps[state.step_index]
        hidden, embedding = self._embed_policy_video(state.latents, state.video_mask, timestep)
        return {
            "conversation_list": conversation_list,
            "policy_prompt": state.prompt,
            "negative_hidden": state.negative,
            "video_hidden": hidden,
            "latent_grid": state.grid,
            "video_fps": state.fps,
            "action_fps": state.action_fps,
            "action_start_frame_offset": state.action_start_frame_offset,
            # The same embed endpoint handles a training pack and this one inference sample.
            "noisy_actions": [state.action],
            "action_mask": [state.action_mask],
            "time_embeddings": [embedding],
            "domain_ids": [state.domain_id],
        }

    def _advance_policy(
        self,
        state: _WamState,
        video_branches: tuple[torch.Tensor, torch.Tensor],
        action_velocities: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """Guide projected velocities in fp32 and step the two schedules in lockstep."""
        positive, negative = (
            unpatchify_latent(
                self.proj_out(rows.to(self.proj_out.weight)), tuple(state.latents.shape), self.patch_size
            )
            for rows in video_branches
        )
        video_velocity = combine_cfg(positive, negative, state.guidance_scale)
        action_velocity = combine_cfg(*action_velocities, state.guidance_scale).to(state.action.device)
        video_velocity = video_velocity * (1.0 - state.video_mask)
        action_velocity = action_velocity * (1.0 - state.action_mask)
        action_velocity[:, state.raw_dim :] = 0
        timestep = state.video_scheduler.timesteps[state.step_index]
        state.latents = state.video_scheduler.step(video_velocity, timestep, state.latents).prev_sample
        state.action = state.action_scheduler.step(action_velocity, timestep, state.action).prev_sample
        self._pin_wam(state)
        state.step_index += 1

    def _pin_wam(self, state: _WamState) -> None:
        """Put conditioned video frames and the action history back, and clear the padded tail."""
        state.latents = state.latents.clone()
        state.latents[:, : state.clean_frames] = state.clean_latent[:, : state.clean_frames]
        state.action = state.action.clone()
        state.action[: state.clean_rows] = state.clean_action[: state.clean_rows]
        state.action[:, state.raw_dim :] = 0

    def _latent_channels(self) -> int:
        patch = int(self.config.latent_patch_size)
        channels, remainder = divmod(int(self.config.patch_latent_dim), patch * patch)
        if remainder or channels <= 0:
            raise ValueError(
                f"patch_latent_dim {self.config.patch_latent_dim} is not {patch}x{patch} latent channels."
            )
        return channels
