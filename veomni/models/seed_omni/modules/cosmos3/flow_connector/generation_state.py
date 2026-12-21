"""Cosmos3 flow-connector inference state and mode denoise FSMs.

Matches bagel's ``generation_state`` layout: shared UniPC/CFG helpers and the
T2V / WAM / forward-dynamics / inverse-dynamics denoise loops live here, while
``modeling.py`` keeps the trainable projections and training mixins.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from diffusers import UniPCMultistepScheduler

from veomni.data.seed_omni.utils.media_metadata import is_frame_rate

from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ....utils.conversation import ConversationItem
from ..action.configuration import (
    ACTION_FPS_KEY,
    ACTION_MODE_KEY,
    DOMAIN_ID_KEY,
    FORWARD_DYNAMICS_ACTION_MODE,
    INVERSE_DYNAMICS_ACTION_MODE,
    RAW_ACTION_DIM_KEY,
    WAM_ACTION_MODE,
)
from ..mot.mot_rope import build_latent_grid, policy_action_alignment
from ..vae.configuration import FPS_KEY, LATENT_KEY
from .configuration import T2V_GENERATION_DEFAULTS
from .latent_patch import patchify_latent, unpatchify_latent
from .timestep_embedder import add_time_conditioning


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
    action_start_frame_offset: int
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


class T2VInferenceMixin:
    """T2V denoise FSM: ``prepare_denoise_query`` / ``advance_denoise``."""

    def reset_global_inference_state(self) -> None:
        self._denoise_state = None
        super().reset_global_inference_state()

    @torch.no_grad()
    def prepare_denoise_query(
        self,
        conversation_list: list[Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        negative_hidden: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Current ``x_t`` -> packed conditional / negative generation rows for one MoT forward."""
        del kwargs
        if self._denoise_state is None:
            self._denoise_state = self._begin_denoise(conversation_list, negative_hidden, generation_kwargs or {})
        state = self._denoise_state
        timestep = state.scheduler.timesteps[state.step_index]
        rows = patchify_latent(state.latents, self.patch_size)
        hidden = self.proj_in(rows.to(dtype=self.proj_in.weight.dtype))
        hidden = add_time_conditioning(hidden, timestep, self.time_embedder, self.config.timestep_scale)
        hidden_gen = torch.cat([hidden, hidden], dim=0)
        prompt = state.prompt.to(device=hidden.device, dtype=hidden.dtype)
        negative = state.negative.to(device=hidden.device, dtype=hidden.dtype)
        return {
            "conversation_list": conversation_list,
            "hidden_und": torch.cat([prompt, negative], dim=0),
            "hidden_gen": hidden_gen,
            "und_lengths": [int(prompt.shape[0]), int(negative.shape[0])],
            "latent_grids": [state.grid, state.grid],
            "fps": [state.fps, state.fps],
        }

    @torch.no_grad()
    def advance_denoise(
        self,
        hidden_gen: torch.Tensor | None = None,
        conversation_list: list[Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """MoT rows -> CFG velocity -> one UniPC step. The last step emits the latent."""
        del generation_kwargs, kwargs
        state = self._denoise_state
        if state is None or hidden_gen is None:
            raise ValueError("cosmos3_flow_connector.advance_denoise needs prepare_denoise_query earlier in the step.")
        hidden_gen = hidden_gen.to(device=self.proj_out.weight.device, dtype=self.proj_out.weight.dtype)
        rows = self.proj_out(hidden_gen)
        branch = int(rows.shape[0]) // 2
        if branch * 2 != int(rows.shape[0]):
            raise ValueError(f"CFG denoise expected an even row count, got {tuple(rows.shape)}.")
        shape = tuple(state.latents.shape)
        positive = unpatchify_latent(rows[:branch], shape, self.patch_size)
        negative = unpatchify_latent(rows[branch:], shape, self.patch_size)
        velocity = combine_cfg(positive, negative, state.guidance_scale).to(
            device=state.latents.device, dtype=state.latents.dtype
        )
        timestep = state.scheduler.timesteps[state.step_index]
        state.latents = state.scheduler.step(velocity, timestep, state.latents).prev_sample
        state.step_index += 1
        outputs: dict[str, Any] = {"conversation_list": conversation_list, "video_fps": state.fps}
        if state.step_index >= int(state.scheduler.timesteps.shape[0]):
            outputs["generated_latent"] = state.latents
            outputs[FSM_SIGNAL_KEY] = SIGNAL_VIDEO_COMPLETE
            self._denoise_state = None
        return outputs

    def _begin_denoise(
        self,
        conversation_list: list[Any] | None,
        negative_hidden: torch.Tensor | None,
        generation_kwargs: dict[str, Any],
    ) -> _DenoiseState:
        if negative_hidden is None or not torch.is_tensor(negative_hidden):
            raise ValueError("cosmos3_flow_connector denoising needs negative_hidden from encode_prompt.")
        prompt = _prompt_embedding(conversation_list)
        height = int(generation_kwargs.get("height", T2V_GENERATION_DEFAULTS["height"]))
        width = int(generation_kwargs.get("width", T2V_GENERATION_DEFAULTS["width"]))
        num_frames = int(generation_kwargs.get("num_frames", T2V_GENERATION_DEFAULTS["num_frames"]))
        steps = int(generation_kwargs.get("num_inference_steps", T2V_GENERATION_DEFAULTS["num_inference_steps"]))
        step_limit = int(self.config.num_train_timesteps)
        if steps < 1 or steps > step_limit:
            raise ValueError(f"num_inference_steps must be in 1..{step_limit}, got {steps}.")
        fps = generation_kwargs.get("fps", T2V_GENERATION_DEFAULTS["fps"])
        if (
            isinstance(fps, bool)
            or not isinstance(fps, (int, float))
            or not math.isfinite(fps)
            or fps <= 0
            or fps != int(fps)
        ):
            raise ValueError(f"fps must be a positive whole number, got {fps!r}.")
        guidance = float(generation_kwargs.get("guidance_scale", T2V_GENERATION_DEFAULTS["guidance_scale"]))
        spatial_scale = int(generation_kwargs.get("spatial_scale", 16))
        temporal_scale = int(generation_kwargs.get("temporal_scale", 4))
        if (spatial_scale, temporal_scale) != (16, 4):
            raise ValueError(
                "Cosmos3-Nano's released VAE compression requires spatial_scale=16 and temporal_scale=4; "
                f"got spatial_scale={spatial_scale}, temporal_scale={temporal_scale}."
            )
        channels = self._latent_channels()
        shape = video_latent_shape(
            num_frames=num_frames,
            height=height,
            width=width,
            latent_channels=channels,
            spatial_scale=spatial_scale,
            temporal_scale=temporal_scale,
            latent_patch_size=self.config.latent_patch_size,
        )
        # ``resolution`` is ignored. Karras sigmas take precedence over the shift
        # table, so an unknown bucket must not fail a request the schedule does not use.
        flow_shift = generation_kwargs.get("flow_shift", _UNIPC_CONFIG["flow_shift"])
        if isinstance(flow_shift, bool) or not isinstance(flow_shift, (int, float)) or not math.isfinite(flow_shift):
            raise ValueError(f"flow_shift must be a finite number, got {flow_shift!r}.")
        device = self.proj_in.weight.device
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(generation_kwargs.get("seed", T2V_GENERATION_DEFAULTS["seed"])))
        latents = torch.randn(shape, generator=generator, dtype=torch.float32).to(device)
        scheduler = _unipc_scheduler(
            float(flow_shift), int(self.config.num_train_timesteps), self.config.scheduler_config
        )
        scheduler.set_timesteps(steps, device=device)
        # ``set_timesteps`` clears the begin index. A repeated first timestep otherwise
        # starts UniPC one step ahead, and the last iteration asserts ``this_order > 0``.
        scheduler.set_begin_index(0)
        dtype = self.proj_in.weight.dtype
        grid = build_latent_grid(shape, (1, *self.patch_size))
        return _DenoiseState(
            latents=latents,
            prompt=prompt.to(device=device, dtype=dtype),
            negative=negative_hidden.to(device=device, dtype=dtype),
            grid=grid,
            fps=float(fps),
            guidance_scale=guidance,
            step_index=0,
            scheduler=scheduler,
        )


def _wam_action(
    action: ConversationItem | None,
    generation_kwargs: dict[str, Any],
    action_dim: int,
    video_fps: float,
) -> tuple[torch.Tensor, int, int, float, int]:
    """Clean action, raw width, domain, action fps, and how many leading steps stay clean."""
    history = int(generation_kwargs.get("num_history_actions", 0))
    if history < 0:
        raise ValueError(f"num_history_actions must be >= 0, got {history}.")
    if action is None:
        raw_dim = generation_kwargs.get("raw_action_dim")
        domain_id = generation_kwargs.get("domain_id")
        if raw_dim is None or domain_id is None:
            raise ValueError("wam denoising needs an action item, or domain_id and raw_action_dim.")
        steps = int(generation_kwargs.get("action_steps", 16))
        if steps < 1:
            raise ValueError(f"action_steps must be >= 1, got {steps}.")
        clean = torch.zeros(steps, int(action_dim), dtype=torch.float32)
        action_fps = generation_kwargs.get("action_fps", video_fps)
        mode = WAM_ACTION_MODE
    else:
        if not torch.is_tensor(action.value) or action.value.dim() != 2:
            raise ValueError("wam action must be a [steps, action_dim] tensor.")
        clean = action.value.float().clone()
        raw_dim = action.meta.get(RAW_ACTION_DIM_KEY, generation_kwargs.get("raw_action_dim"))
        domain_id = action.meta.get(DOMAIN_ID_KEY, generation_kwargs.get("domain_id"))
        if raw_dim is None or domain_id is None:
            raise ValueError("wam action is missing its domain id or raw dim.")
        action_fps = action.meta.get(ACTION_FPS_KEY, generation_kwargs.get("action_fps", video_fps))
        mode = action.meta.get(ACTION_MODE_KEY, WAM_ACTION_MODE)
    if mode != WAM_ACTION_MODE:
        raise ValueError(f"wam denoising received action_mode {mode!r}.")
    raw_dim = int(raw_dim)
    domain_id = int(domain_id)
    if clean.shape[1] != int(action_dim):
        raise ValueError(f"wam action must be [steps, {action_dim}], got {tuple(clean.shape)}.")
    if raw_dim < 1 or raw_dim > int(clean.shape[1]):
        raise ValueError(f"raw_action_dim must be in 1..{int(clean.shape[1])}, got {raw_dim}.")
    if history > int(clean.shape[0]):
        raise ValueError(f"num_history_actions {history} exceeds the {int(clean.shape[0])} action steps.")
    clean[:, raw_dim:] = 0
    return clean, raw_dim, domain_id, _positive_rate(action_fps, "action_fps"), history


class WamInferenceMixin:
    """Wam denoise FSM: ``prepare_wam_query`` / ``advance_wam`` / ``read_action``."""

    def reset_global_inference_state(self) -> None:
        self._wam_state = None
        super().reset_global_inference_state()

    @torch.no_grad()
    def prepare_wam_query(
        self,
        conversation_list: list[Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        negative_hidden: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Prepare the video and the matching action inputs for this denoise step."""
        del kwargs
        if self._wam_state is None:
            self._wam_state = self._begin_wam(conversation_list, negative_hidden, generation_kwargs or {})
        return self._prepare_policy_query(self._wam_state, conversation_list)

    @torch.no_grad()
    def advance_wam(
        self,
        video_branches: tuple[torch.Tensor, torch.Tensor],
        action_velocities: tuple[torch.Tensor, torch.Tensor],
        conversation_list: list[Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """MoT rows -> CFG velocity -> one UniPC step on the video and the action.

        Conditioned video frames and action steps get a zero velocity, then the
        step writes the clean observation and the action history back. Padding
        columns stay 0. The last step emits the latent and ``wam_complete``.
        """
        del generation_kwargs, kwargs
        state = self._wam_state
        if state is None:
            raise ValueError("advance_wam needs prepare_wam_query earlier in the step.")
        self._advance_policy(state, video_branches, action_velocities)
        outputs: dict[str, Any] = {"conversation_list": conversation_list, "video_fps": state.output_fps}
        if state.step_index >= int(state.video_scheduler.timesteps.shape[0]):
            outputs["generated_latent"] = state.latents
            outputs.update(state.action_output())
            outputs[FSM_SIGNAL_KEY] = SIGNAL_WAM_COMPLETE
            self._wam_state = None
        return outputs

    @torch.no_grad()
    def read_action(
        self,
        generated_action: torch.Tensor | None = None,
        generated_action_meta: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Emit the denoised action, already cut to ``raw_action_dim``."""
        del kwargs
        if generated_action is None or not torch.is_tensor(generated_action):
            raise ValueError("cosmos3_flow_connector.read_action needs generated_action from advance_wam.")
        return {"generated": {"type": "action", "value": generated_action, "meta": generated_action_meta or {}}}

    def _begin_wam(
        self,
        conversation_list: list[Any] | None,
        negative_hidden: torch.Tensor | None,
        generation_kwargs: dict[str, Any],
    ) -> _WamState:
        if negative_hidden is None or not torch.is_tensor(negative_hidden):
            raise ValueError("cosmos3_flow_connector wam denoising needs negative_hidden from encode_prompt.")
        prompt = _prompt_embedding(conversation_list)
        video, action_item = _wam_items(conversation_list)
        if not video.meta.get(LATENT_KEY) or not torch.is_tensor(video.value) or video.value.dim() != 4:
            raise ValueError("wam denoising needs the encoded observation latent from cosmos3_vae.encode.")
        clean_latent = video.value.float()
        channels = self._latent_channels()
        if int(clean_latent.shape[0]) != channels or int(clean_latent.shape[1]) < 1:
            raise ValueError(f"wam latent must be ({channels}, T, H, W) with T >= 1, got {tuple(clean_latent.shape)}.")
        fps = _video_fps(video, generation_kwargs)
        output_fps = _output_fps(generation_kwargs, fps)
        clean_action, raw_dim, domain_id, action_fps, history = _wam_action(
            action_item, generation_kwargs, self.config.action_dim, fps
        )
        clean_rows, offset = _action_conditioning(action_item, clean_latent.shape[1], history)
        steps = int(generation_kwargs.get("num_inference_steps", T2V_GENERATION_DEFAULTS["num_inference_steps"]))
        step_limit = int(self.config.num_train_timesteps)
        if steps < 1 or steps > step_limit:
            raise ValueError(f"num_inference_steps must be in 1..{step_limit}, got {steps}.")
        guidance = float(generation_kwargs.get("guidance_scale", T2V_GENERATION_DEFAULTS["guidance_scale"]))
        flow_shift = generation_kwargs.get("flow_shift", _UNIPC_CONFIG["flow_shift"])
        if isinstance(flow_shift, bool) or not isinstance(flow_shift, (int, float)) or not math.isfinite(flow_shift):
            raise ValueError(f"flow_shift must be a finite number, got {flow_shift!r}.")
        device = self.proj_in.weight.device
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(generation_kwargs.get("seed", T2V_GENERATION_DEFAULTS["seed"])))
        clean_latent = clean_latent.to(device)
        clean_action = clean_action.to(device)
        video_noise = torch.randn(clean_latent.shape, generator=generator, dtype=torch.float32).to(device)
        video_mask = torch.zeros((int(clean_latent.shape[1]), 1, 1), device=device, dtype=torch.float32)
        video_mask[:1] = 1.0
        latents = video_mask * clean_latent + (1.0 - video_mask) * video_noise
        action_noise = torch.randn(clean_action.shape, generator=generator, dtype=torch.float32).to(device)
        action_noise[:, raw_dim:] = 0
        action_mask = torch.zeros((int(clean_action.shape[0]), 1), device=device, dtype=torch.float32)
        action_mask[:clean_rows] = 1.0
        action = action_mask * clean_action + (1.0 - action_mask) * action_noise
        action[:, raw_dim:] = 0
        video_scheduler = _unipc_scheduler(
            float(flow_shift), int(self.config.num_train_timesteps), self.config.scheduler_config
        )
        action_scheduler = _unipc_scheduler(
            float(flow_shift), int(self.config.num_train_timesteps), self.config.scheduler_config
        )
        video_scheduler.set_timesteps(steps, device=device)
        action_scheduler.set_timesteps(steps, device=device)
        video_scheduler.set_begin_index(0)
        action_scheduler.set_begin_index(0)
        dtype = self.proj_in.weight.dtype
        return _WamState(
            latents=latents,
            clean_latent=clean_latent,
            action=action,
            clean_action=clean_action,
            video_mask=video_mask,
            action_mask=action_mask,
            clean_frames=1,
            clean_rows=clean_rows,
            action_start_frame_offset=offset,
            raw_dim=raw_dim,
            domain_id=domain_id,
            action_fps=action_fps,
            prompt=prompt.to(device=device, dtype=dtype),
            negative=negative_hidden.to(device=device, dtype=dtype),
            grid=build_latent_grid(tuple(clean_latent.shape), (1, *self.patch_size)),
            fps=fps,
            output_fps=output_fps,
            guidance_scale=guidance,
            step_index=0,
            video_scheduler=video_scheduler,
            action_scheduler=action_scheduler,
        )


def _check_finite_action(values: torch.Tensor) -> None:
    if not torch.isfinite(values).all():
        raise ValueError("forward dynamics action values must be finite in FP32.")


def _read_action_file(path: str, action_dim: int) -> tuple[torch.Tensor, int]:
    """A JSON list of action rows, padded with zeros out to ``action_dim``."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"forward dynamics action file {path} must be a JSON list of rows.")
    raw = torch.tensor(payload, dtype=torch.float32)
    if raw.ndim != 2 or int(raw.shape[0]) < 1 or int(raw.shape[1]) < 1:
        raise ValueError(f"forward dynamics action file {path} must be [steps, dim], got {tuple(raw.shape)}.")
    raw_dim = int(raw.shape[1])
    if raw_dim > int(action_dim):
        raise ValueError(f"forward dynamics action width {raw_dim} exceeds action_dim {action_dim}.")
    _check_finite_action(raw)
    clean = torch.zeros(int(raw.shape[0]), int(action_dim), dtype=torch.float32)
    clean[:, :raw_dim] = raw
    return clean, raw_dim


def _forward_dynamics_action(
    action: ConversationItem | None,
    generation_kwargs: dict[str, Any],
    action_dim: int,
    video_fps: float,
) -> tuple[torch.Tensor, int, int, float]:
    """Clean action, raw width, domain, and action fps. Every step stays clean."""
    if action is None:
        path = generation_kwargs.get("action_path")
        if not path:
            raise ValueError("forward dynamics needs an action item or generation_kwargs.action_path.")
        clean, file_dim = _read_action_file(str(path), action_dim)
        raw_dim = generation_kwargs.get("raw_action_dim", file_dim)
        domain_id = generation_kwargs.get("domain_id")
        if domain_id is None:
            raise ValueError("forward dynamics action_path needs generation_kwargs.domain_id.")
        if int(raw_dim) != file_dim:
            raise ValueError(f"raw_action_dim {raw_dim} does not match the {file_dim} columns in {path}.")
        action_fps = generation_kwargs.get("action_fps", video_fps)
    else:
        mode = action.meta.get(ACTION_MODE_KEY, FORWARD_DYNAMICS_ACTION_MODE)
        if mode != FORWARD_DYNAMICS_ACTION_MODE:
            raise ValueError(f"forward dynamics received action_mode {mode!r}.")
        if not torch.is_tensor(action.value) or action.value.dim() != 2:
            raise ValueError("forward dynamics action must be a [steps, action_dim] tensor.")
        clean = action.value.float().clone()
        if int(clean.shape[1]) != int(action_dim):
            raise ValueError(f"forward dynamics action must be [steps, {action_dim}], got {tuple(clean.shape)}.")
        raw_dim = action.meta.get(RAW_ACTION_DIM_KEY, generation_kwargs.get("raw_action_dim"))
        domain_id = action.meta.get(DOMAIN_ID_KEY, generation_kwargs.get("domain_id"))
        if raw_dim is None or domain_id is None:
            raise ValueError("forward dynamics action is missing its domain id or raw dim.")
        action_fps = action.meta.get(ACTION_FPS_KEY, generation_kwargs.get("action_fps", video_fps))
    raw_dim = int(raw_dim)
    if raw_dim < 1 or raw_dim > int(clean.shape[1]):
        raise ValueError(f"raw_action_dim must be in 1..{int(clean.shape[1])}, got {raw_dim}.")
    if action is not None:
        _check_finite_action(clean[:, :raw_dim])
    clean[:, raw_dim:] = 0
    return clean, raw_dim, int(domain_id), _positive_rate(action_fps, "action_fps")


class ForwardDynamicsInferenceMixin:
    """Forward-dynamics FSM: ``prepare_forward_dynamics_query`` / ``advance_forward_dynamics``."""

    def reset_global_inference_state(self) -> None:
        self._forward_dynamics_state = None
        super().reset_global_inference_state()

    @torch.no_grad()
    def prepare_forward_dynamics_query(
        self,
        conversation_list: list[Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        negative_hidden: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Prepare the video and the matching action inputs for this denoise step."""
        del kwargs
        if self._forward_dynamics_state is None:
            self._forward_dynamics_state = self._begin_forward_dynamics(
                conversation_list, negative_hidden, generation_kwargs or {}
            )
        return self._prepare_policy_query(self._forward_dynamics_state, conversation_list)

    @torch.no_grad()
    def advance_forward_dynamics(
        self,
        video_branches: tuple[torch.Tensor, torch.Tensor],
        action_velocities: tuple[torch.Tensor, torch.Tensor],
        conversation_list: list[Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """MoT rows -> CFG velocity -> one UniPC step on the later video frames.

        The action velocity is zero and the clean action is written back, so the
        conditioning action does not move. The last step emits the latent and
        ``forward_dynamics_complete``.
        """
        del generation_kwargs, kwargs
        state = self._forward_dynamics_state
        if state is None:
            raise ValueError("advance_forward_dynamics needs prepare_forward_dynamics_query earlier in the step.")
        self._advance_policy(state, video_branches, action_velocities)
        outputs: dict[str, Any] = {"conversation_list": conversation_list, "video_fps": state.output_fps}
        if state.step_index >= int(state.video_scheduler.timesteps.shape[0]):
            outputs["generated_latent"] = state.latents
            outputs[FSM_SIGNAL_KEY] = SIGNAL_FORWARD_DYNAMICS_COMPLETE
            self._forward_dynamics_state = None
        return outputs

    def _begin_forward_dynamics(
        self,
        conversation_list: list[Any] | None,
        negative_hidden: torch.Tensor | None,
        generation_kwargs: dict[str, Any],
    ) -> _WamState:
        if negative_hidden is None or not torch.is_tensor(negative_hidden):
            raise ValueError("cosmos3_flow_connector forward dynamics needs negative_hidden from encode_prompt.")
        prompt = _prompt_embedding(conversation_list)
        video, action_item = _wam_items(conversation_list)
        if not video.meta.get(LATENT_KEY) or not torch.is_tensor(video.value) or video.value.dim() != 4:
            raise ValueError("forward dynamics needs the encoded observation latent from cosmos3_vae.encode.")
        clean_latent = video.value.float()
        channels = self._latent_channels()
        if int(clean_latent.shape[0]) != channels or int(clean_latent.shape[1]) < 2:
            raise ValueError(
                f"forward dynamics latent must be ({channels}, T, H, W) with T >= 2, got {tuple(clean_latent.shape)}."
            )
        fps = _video_fps(video, generation_kwargs)
        output_fps = _output_fps(generation_kwargs, fps)
        clean_action, raw_dim, domain_id, action_fps = _forward_dynamics_action(
            action_item, generation_kwargs, self.config.action_dim, fps
        )
        _, offset = policy_action_alignment(
            clean_latent.shape[1],
            clean_action.shape[0],
            num_history_actions=int(generation_kwargs.get("num_history_actions", 0)),
        )
        steps = int(generation_kwargs.get("num_inference_steps", T2V_GENERATION_DEFAULTS["num_inference_steps"]))
        step_limit = int(self.config.num_train_timesteps)
        if steps < 1 or steps > step_limit:
            raise ValueError(f"num_inference_steps must be in 1..{step_limit}, got {steps}.")
        guidance = float(generation_kwargs.get("guidance_scale", T2V_GENERATION_DEFAULTS["guidance_scale"]))
        flow_shift = generation_kwargs.get("flow_shift", _UNIPC_CONFIG["flow_shift"])
        if isinstance(flow_shift, bool) or not isinstance(flow_shift, (int, float)) or not math.isfinite(flow_shift):
            raise ValueError(f"flow_shift must be a finite number, got {flow_shift!r}.")
        device = self.proj_in.weight.device
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(generation_kwargs.get("seed", T2V_GENERATION_DEFAULTS["seed"])))
        clean_latent = clean_latent.to(device)
        clean_action = clean_action.to(device)
        video_noise = torch.randn(clean_latent.shape, generator=generator, dtype=torch.float32).to(device)
        video_mask = torch.zeros((int(clean_latent.shape[1]), 1, 1), device=device, dtype=torch.float32)
        video_mask[:1] = 1.0
        latents = video_mask * clean_latent + (1.0 - video_mask) * video_noise
        action_mask = torch.ones((int(clean_action.shape[0]), 1), device=device, dtype=torch.float32)
        action = clean_action.clone()
        action[:, raw_dim:] = 0
        video_scheduler = _unipc_scheduler(
            float(flow_shift), int(self.config.num_train_timesteps), self.config.scheduler_config
        )
        action_scheduler = _unipc_scheduler(
            float(flow_shift), int(self.config.num_train_timesteps), self.config.scheduler_config
        )
        video_scheduler.set_timesteps(steps, device=device)
        action_scheduler.set_timesteps(steps, device=device)
        video_scheduler.set_begin_index(0)
        action_scheduler.set_begin_index(0)
        dtype = self.proj_in.weight.dtype
        return _WamState(
            latents=latents,
            clean_latent=clean_latent,
            action=action,
            clean_action=clean_action,
            video_mask=video_mask,
            action_mask=action_mask,
            clean_frames=1,
            clean_rows=clean_action.shape[0],
            action_start_frame_offset=offset,
            raw_dim=raw_dim,
            domain_id=domain_id,
            action_fps=action_fps,
            prompt=prompt.to(device=device, dtype=dtype),
            negative=negative_hidden.to(device=device, dtype=dtype),
            grid=build_latent_grid(tuple(clean_latent.shape), (1, *self.patch_size)),
            fps=fps,
            output_fps=output_fps,
            guidance_scale=guidance,
            step_index=0,
            video_scheduler=video_scheduler,
            action_scheduler=action_scheduler,
        )


def _inverse_dynamics_action(
    action: ConversationItem | None,
    generation_kwargs: dict[str, Any],
    action_dim: int,
    video_fps: float,
) -> tuple[torch.Tensor, int, int, float, int]:
    """Clean action, raw width, domain, action fps, and how many leading steps stay clean.

    With no action item the clean action is zeros. The steps past the history are
    noised by the caller.
    """
    history = int(generation_kwargs.get("num_history_actions", 0))
    if history < 0:
        raise ValueError(f"num_history_actions must be >= 0, got {history}.")
    if action is None:
        raw_dim = generation_kwargs.get("raw_action_dim")
        domain_id = generation_kwargs.get("domain_id")
        if raw_dim is None or domain_id is None:
            raise ValueError("inverse dynamics needs an action item, or domain_id and raw_action_dim.")
        steps = int(generation_kwargs.get("action_steps", 16))
        if steps < 1:
            raise ValueError(f"action_steps must be >= 1, got {steps}.")
        clean = torch.zeros(steps, int(action_dim), dtype=torch.float32)
        action_fps = generation_kwargs.get("action_fps", video_fps)
        mode = INVERSE_DYNAMICS_ACTION_MODE
    else:
        if not torch.is_tensor(action.value) or action.value.dim() != 2:
            raise ValueError("inverse dynamics action must be a [steps, action_dim] tensor.")
        clean = action.value.float().clone()
        raw_dim = action.meta.get(RAW_ACTION_DIM_KEY, generation_kwargs.get("raw_action_dim"))
        domain_id = action.meta.get(DOMAIN_ID_KEY, generation_kwargs.get("domain_id"))
        if raw_dim is None or domain_id is None:
            raise ValueError("inverse dynamics action is missing its domain id or raw dim.")
        action_fps = action.meta.get(ACTION_FPS_KEY, generation_kwargs.get("action_fps", video_fps))
        mode = action.meta.get(ACTION_MODE_KEY, INVERSE_DYNAMICS_ACTION_MODE)
    if mode != INVERSE_DYNAMICS_ACTION_MODE:
        raise ValueError(f"inverse dynamics received action_mode {mode!r}.")
    raw_dim = int(raw_dim)
    domain_id = int(domain_id)
    if clean.shape[1] != int(action_dim):
        raise ValueError(f"inverse dynamics action must be [steps, {action_dim}], got {tuple(clean.shape)}.")
    if raw_dim < 1 or raw_dim > int(clean.shape[1]):
        raise ValueError(f"raw_action_dim must be in 1..{int(clean.shape[1])}, got {raw_dim}.")
    if history > int(clean.shape[0]):
        raise ValueError(f"num_history_actions {history} exceeds the {int(clean.shape[0])} action steps.")
    clean[:, raw_dim:] = 0
    return clean, raw_dim, domain_id, _positive_rate(action_fps, "action_fps"), history


class InverseDynamicsInferenceMixin:
    """Inverse-dynamics FSM: ``prepare_inverse_dynamics_query`` / ``advance_inverse_dynamics``."""

    def reset_global_inference_state(self) -> None:
        self._inverse_dynamics_state = None
        super().reset_global_inference_state()

    @torch.no_grad()
    def prepare_inverse_dynamics_query(
        self,
        conversation_list: list[Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        negative_hidden: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Prepare the video and the matching action inputs for this denoise step."""
        del kwargs
        if self._inverse_dynamics_state is None:
            self._inverse_dynamics_state = self._begin_inverse_dynamics(
                conversation_list, negative_hidden, generation_kwargs or {}
            )
        return self._prepare_policy_query(self._inverse_dynamics_state, conversation_list)

    @torch.no_grad()
    def advance_inverse_dynamics(
        self,
        video_branches: tuple[torch.Tensor, torch.Tensor],
        action_velocities: tuple[torch.Tensor, torch.Tensor],
        conversation_list: list[Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """MoT rows -> CFG velocity -> one UniPC step on the action.

        The video velocity is zero and the clean clip is written back. Conditioned
        action steps are written back and padding columns stay 0. The last step
        emits the action and ``inverse_dynamics_complete``.
        """
        del generation_kwargs, kwargs
        state = self._inverse_dynamics_state
        if state is None:
            raise ValueError("advance_inverse_dynamics needs prepare_inverse_dynamics_query earlier in the step.")
        self._advance_policy(state, video_branches, action_velocities)
        outputs: dict[str, Any] = {"conversation_list": conversation_list}
        if state.step_index >= int(state.video_scheduler.timesteps.shape[0]):
            outputs.update(state.action_output())
            outputs[FSM_SIGNAL_KEY] = SIGNAL_INVERSE_DYNAMICS_COMPLETE
            self._inverse_dynamics_state = None
        return outputs

    def _begin_inverse_dynamics(
        self,
        conversation_list: list[Any] | None,
        negative_hidden: torch.Tensor | None,
        generation_kwargs: dict[str, Any],
    ) -> _WamState:
        if negative_hidden is None or not torch.is_tensor(negative_hidden):
            raise ValueError("cosmos3_flow_connector inverse dynamics needs negative_hidden from encode_prompt.")
        prompt = _prompt_embedding(conversation_list)
        video, action_item = _wam_items(conversation_list)
        if not video.meta.get(LATENT_KEY) or not torch.is_tensor(video.value) or video.value.dim() != 4:
            raise ValueError("inverse dynamics needs the encoded clip latent from cosmos3_vae.encode.")
        clean_latent = video.value.float()
        channels = self._latent_channels()
        if int(clean_latent.shape[0]) != channels or int(clean_latent.shape[1]) < 1:
            raise ValueError(
                f"inverse dynamics latent must be ({channels}, T, H, W) with T >= 1, got {tuple(clean_latent.shape)}."
            )
        fps = _video_fps(video, generation_kwargs)
        clean_action, raw_dim, domain_id, action_fps, history = _inverse_dynamics_action(
            action_item, generation_kwargs, self.config.action_dim, fps
        )
        clean_rows, offset = _action_conditioning(action_item, clean_latent.shape[1], history)
        steps = int(generation_kwargs.get("num_inference_steps", T2V_GENERATION_DEFAULTS["num_inference_steps"]))
        step_limit = int(self.config.num_train_timesteps)
        if steps < 1 or steps > step_limit:
            raise ValueError(f"num_inference_steps must be in 1..{step_limit}, got {steps}.")
        guidance = float(generation_kwargs.get("guidance_scale", T2V_GENERATION_DEFAULTS["guidance_scale"]))
        flow_shift = generation_kwargs.get("flow_shift", _UNIPC_CONFIG["flow_shift"])
        if isinstance(flow_shift, bool) or not isinstance(flow_shift, (int, float)) or not math.isfinite(flow_shift):
            raise ValueError(f"flow_shift must be a finite number, got {flow_shift!r}.")
        device = self.proj_in.weight.device
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(generation_kwargs.get("seed", T2V_GENERATION_DEFAULTS["seed"])))
        clean_latent = clean_latent.to(device)
        clean_action = clean_action.to(device)
        video_mask = torch.ones((int(clean_latent.shape[1]), 1, 1), device=device, dtype=torch.float32)
        latents = clean_latent.clone()
        action_noise = torch.randn(clean_action.shape, generator=generator, dtype=torch.float32).to(device)
        action_noise[:, raw_dim:] = 0
        action_mask = torch.zeros((int(clean_action.shape[0]), 1), device=device, dtype=torch.float32)
        action_mask[:clean_rows] = 1.0
        action = action_mask * clean_action + (1.0 - action_mask) * action_noise
        action[:, raw_dim:] = 0
        video_scheduler = _unipc_scheduler(
            float(flow_shift), int(self.config.num_train_timesteps), self.config.scheduler_config
        )
        action_scheduler = _unipc_scheduler(
            float(flow_shift), int(self.config.num_train_timesteps), self.config.scheduler_config
        )
        video_scheduler.set_timesteps(steps, device=device)
        action_scheduler.set_timesteps(steps, device=device)
        video_scheduler.set_begin_index(0)
        action_scheduler.set_begin_index(0)
        dtype = self.proj_in.weight.dtype
        return _WamState(
            latents=latents,
            clean_latent=clean_latent,
            action=action,
            clean_action=clean_action,
            video_mask=video_mask,
            action_mask=action_mask,
            clean_frames=clean_latent.shape[1],
            clean_rows=clean_rows,
            action_start_frame_offset=offset,
            raw_dim=raw_dim,
            domain_id=domain_id,
            action_fps=action_fps,
            prompt=prompt.to(device=device, dtype=dtype),
            negative=negative_hidden.to(device=device, dtype=dtype),
            grid=build_latent_grid(tuple(clean_latent.shape), (1, *self.patch_size)),
            fps=fps,
            guidance_scale=guidance,
            step_index=0,
            video_scheduler=video_scheduler,
            action_scheduler=action_scheduler,
        )
