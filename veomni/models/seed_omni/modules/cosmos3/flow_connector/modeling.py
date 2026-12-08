"""Cosmos3 flow connector: everything trainable outside the MoT blocks.

``embed_latent`` draws sigma, the noise and the T2V / I2V / V2V clean-prefix mask
from one CPU generator, builds ``x_t``, patchifies it and adds the timestep
embedding; ``decode_velocity`` projects the generation tower's output back to
latent patches and returns the flow-matching loss. The parameter names
(``proj_in`` / ``proj_out`` / ``time_embedder``) are the released checkpoint's.

T2V inference lives here too. ``prepare_denoise_query`` turns the current noisy
latent into generation-tower rows (conditional and negative, packed as two
samples) and ``advance_denoise`` turns the MoT output back into a velocity,
applies CFG, and steps the checkpoint's UniPC scheduler. The velocity is the
training target ``noise - clean``: UniPC's ``flow_prediction`` recovers the clean
latent as ``x_t - sigma * velocity``.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from diffusers import UniPCMultistepScheduler

from veomni.data.seed_omni.utils.action_meta import (
    ACTION_FPS_KEY,
    ACTION_MODE_KEY,
    DOMAIN_ID_KEY,
    FORWARD_DYNAMICS_ACTION_MODE,
    INVERSE_DYNAMICS_ACTION_MODE,
    RAW_ACTION_DIM_KEY,
    WAM_ACTION_MODE,
)
from veomni.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from veomni.lora.layers import is_lora_linear

from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ....mixins.base_mixin import BaseMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem, iter_desired_items
from ...module_modeling_base import PretrainedOmniModule
from ..core import (
    TimestepEmbedder,
    TrainTimeSampler,
    add_time_conditioning,
    build_latent_grid,
    flow_matching_loss,
    interpolate,
    patch_row_count,
    patchify_latent,
    unpatchify_latent,
)
from ..item_meta import FPS_KEY, LATENT_KEY, LATENT_SHAPE_KEY
from .configuration import T2V_GENERATION_DEFAULTS, Cosmos3FlowConnectorConfig


SIGNAL_VIDEO_COMPLETE = "video_complete"
SIGNAL_WAM_COMPLETE = "wam_complete"
SIGNAL_FORWARD_DYNAMICS_COMPLETE = "forward_dynamics_complete"


def _training_action_mode(action: ConversationItem, index: int) -> str:
    """The mode this graph can train. Inverse dynamics stays rejected until its mask exists."""
    mode = action.meta.get(ACTION_MODE_KEY)
    if mode in (WAM_ACTION_MODE, FORWARD_DYNAMICS_ACTION_MODE):
        return str(mode)
    if mode == INVERSE_DYNAMICS_ACTION_MODE:
        raise ValueError(
            f"policy sample {index} has action_mode {mode!r}; inverse dynamics is not trained on this graph yet."
        )
    raise ValueError(
        f"policy sample {index} has action_mode {mode!r}; "
        f"this graph trains {WAM_ACTION_MODE!r} or {FORWARD_DYNAMICS_ACTION_MODE!r}."
    )


def _condition_masks(
    mode: str, frames: int, steps: int, history: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clean-frame masks. 1 is conditioning and stays out of the noised region.

    ``wam`` and ``forward_dynamics`` both keep latent frame 0. ``wam`` also keeps
    the action history. ``forward_dynamics`` keeps every action step.
    """
    if mode not in (WAM_ACTION_MODE, FORWARD_DYNAMICS_ACTION_MODE):
        raise ValueError(f"no condition mask for action_mode {mode!r}.")
    video = torch.zeros((frames, 1, 1), device=device, dtype=torch.float32)
    video[:1] = 1.0
    action = torch.zeros((steps, 1), device=device, dtype=torch.float32)
    if mode == FORWARD_DYNAMICS_ACTION_MODE:
        action.fill_(1.0)
    elif history:
        action[:history] = 1.0
    return video, action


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
    return clean, raw_dim, domain_id, _positive_whole(action_fps, "action_fps"), history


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
    clean[:, raw_dim:] = 0
    return clean, raw_dim, int(domain_id), _positive_whole(action_fps, "action_fps")


class InferenceMixin:
    """T2V denoise FSM: ``prepare_denoise_query`` / ``advance_denoise``.

    Listed before :class:`PretrainedOmniModule` so ``reset_global_inference_state``
    here wins over the base no-op.
    """

    def reset_global_inference_state(self) -> None:
        self._denoise_state = None
        self._wam_state = None
        self._forward_dynamics_state = None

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

    @torch.no_grad()
    def prepare_wam_query(
        self,
        conversation_list: list[Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        negative_hidden: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Current video ``x_t`` and action ``x_t`` -> one packed conditional / negative MoT query.

        Video rows then action rows, twice: the conditional prompt and the negative
        prompt share the latents. Latent frame 0 carries no timestep embedding.
        """
        del kwargs
        if self._wam_state is None:
            self._wam_state = self._begin_wam(conversation_list, negative_hidden, generation_kwargs or {})
        state = self._wam_state
        timestep = state.video_scheduler.timesteps[state.step_index]
        video_hidden, action_hidden = self._wam_rows(state, timestep)
        hidden_gen = torch.cat([video_hidden, action_hidden, video_hidden, action_hidden], dim=0)
        prompt = state.prompt.to(device=hidden_gen.device, dtype=hidden_gen.dtype)
        negative = state.negative.to(device=hidden_gen.device, dtype=hidden_gen.dtype)
        return {
            "conversation_list": conversation_list,
            "hidden_und": torch.cat([prompt, negative], dim=0),
            "hidden_gen": hidden_gen,
            "und_lengths": [int(prompt.shape[0]), int(negative.shape[0])],
            "latent_grids": [state.grid, state.grid],
            "fps": [state.fps, state.fps],
            "action_lengths": [int(state.action.shape[0]), int(state.action.shape[0])],
            "action_fps": [state.action_fps, state.action_fps],
            "action_start_frame_offset": 1,
        }

    @torch.no_grad()
    def advance_wam(
        self,
        hidden_gen: torch.Tensor | None = None,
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
        if state is None or hidden_gen is None:
            raise ValueError("cosmos3_flow_connector.advance_wam needs prepare_wam_query earlier in the step.")
        hidden_gen = hidden_gen.to(device=self.proj_out.weight.device, dtype=self.proj_out.weight.dtype)
        video_rows = patch_row_count(tuple(state.latents.shape), self.patch_size)
        action_rows = int(state.action.shape[0])
        branch = video_rows + action_rows
        if int(hidden_gen.shape[0]) != branch * 2:
            raise ValueError(
                f"wam denoise expected {branch * 2} rows ({video_rows} video + {action_rows} action, twice), "
                f"got {tuple(hidden_gen.shape)}."
            )
        positive_video, positive_action = self._wam_velocity(hidden_gen[:branch], state, video_rows)
        negative_video, negative_action = self._wam_velocity(hidden_gen[branch:], state, video_rows)
        video_velocity = combine_cfg(positive_video, negative_video, state.guidance_scale)
        action_velocity = combine_cfg(positive_action, negative_action, state.guidance_scale)
        video_velocity = video_velocity * (1.0 - state.video_mask)
        action_velocity = action_velocity * (1.0 - state.action_mask)
        action_velocity[:, state.raw_dim :] = 0
        timestep = state.video_scheduler.timesteps[state.step_index]
        state.latents = state.video_scheduler.step(video_velocity, timestep, state.latents).prev_sample
        state.action = state.action_scheduler.step(action_velocity, timestep, state.action).prev_sample
        self._pin_wam(state)
        state.step_index += 1
        outputs: dict[str, Any] = {"conversation_list": conversation_list, "video_fps": state.fps}
        if state.step_index >= int(state.video_scheduler.timesteps.shape[0]):
            outputs["generated_latent"] = state.latents
            outputs["generated_action"] = state.action[:, : state.raw_dim].contiguous()
            outputs[FSM_SIGNAL_KEY] = SIGNAL_WAM_COMPLETE
            self._wam_state = None
        return outputs

    @torch.no_grad()
    def read_action(
        self,
        generated_action: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Emit the denoised action, already cut to ``raw_action_dim``."""
        del kwargs
        if generated_action is None or not torch.is_tensor(generated_action):
            raise ValueError("cosmos3_flow_connector.read_action needs generated_action from advance_wam.")
        return {"generated": {"type": "action", "value": generated_action}}

    @torch.no_grad()
    def prepare_forward_dynamics_query(
        self,
        conversation_list: list[Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        negative_hidden: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Current video ``x_t`` plus the clean action -> one packed conditional / negative MoT query.

        The action is conditioning, so its rows carry no timestep embedding. Video
        rows then action rows are packed twice, once per prompt.
        """
        del kwargs
        if self._forward_dynamics_state is None:
            self._forward_dynamics_state = self._begin_forward_dynamics(
                conversation_list, negative_hidden, generation_kwargs or {}
            )
        state = self._forward_dynamics_state
        timestep = state.video_scheduler.timesteps[state.step_index]
        video_hidden, action_hidden = self._wam_rows(state, timestep)
        hidden_gen = torch.cat([video_hidden, action_hidden, video_hidden, action_hidden], dim=0)
        prompt = state.prompt.to(device=hidden_gen.device, dtype=hidden_gen.dtype)
        negative = state.negative.to(device=hidden_gen.device, dtype=hidden_gen.dtype)
        return {
            "conversation_list": conversation_list,
            "hidden_und": torch.cat([prompt, negative], dim=0),
            "hidden_gen": hidden_gen,
            "und_lengths": [int(prompt.shape[0]), int(negative.shape[0])],
            "latent_grids": [state.grid, state.grid],
            "fps": [state.fps, state.fps],
            "action_lengths": [int(state.action.shape[0]), int(state.action.shape[0])],
            "action_fps": [state.action_fps, state.action_fps],
            "action_start_frame_offset": 1,
        }

    @torch.no_grad()
    def advance_forward_dynamics(
        self,
        hidden_gen: torch.Tensor | None = None,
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
        if state is None or hidden_gen is None:
            raise ValueError(
                "cosmos3_flow_connector.advance_forward_dynamics needs prepare_forward_dynamics_query "
                "earlier in the step."
            )
        hidden_gen = hidden_gen.to(device=self.proj_out.weight.device, dtype=self.proj_out.weight.dtype)
        video_rows = patch_row_count(tuple(state.latents.shape), self.patch_size)
        action_rows = int(state.action.shape[0])
        branch = video_rows + action_rows
        if int(hidden_gen.shape[0]) != branch * 2:
            raise ValueError(
                f"forward dynamics denoise expected {branch * 2} rows "
                f"({video_rows} video + {action_rows} action, twice), got {tuple(hidden_gen.shape)}."
            )
        positive_video, positive_action = self._wam_velocity(hidden_gen[:branch], state, video_rows)
        negative_video, negative_action = self._wam_velocity(hidden_gen[branch:], state, video_rows)
        video_velocity = combine_cfg(positive_video, negative_video, state.guidance_scale)
        action_velocity = combine_cfg(positive_action, negative_action, state.guidance_scale)
        video_velocity = video_velocity * (1.0 - state.video_mask)
        action_velocity = action_velocity * (1.0 - state.action_mask)
        action_velocity[:, state.raw_dim :] = 0
        timestep = state.video_scheduler.timesteps[state.step_index]
        state.latents = state.video_scheduler.step(video_velocity, timestep, state.latents).prev_sample
        state.action = state.action_scheduler.step(action_velocity, timestep, state.action).prev_sample
        self._pin_wam(state)
        state.step_index += 1
        outputs: dict[str, Any] = {"conversation_list": conversation_list, "video_fps": state.fps}
        if state.step_index >= int(state.video_scheduler.timesteps.shape[0]):
            outputs["generated_latent"] = state.latents
            outputs[FSM_SIGNAL_KEY] = SIGNAL_FORWARD_DYNAMICS_COMPLETE
            self._forward_dynamics_state = None
        return outputs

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
        """Put the observation and the action history back, and clear the padded tail."""
        state.latents = state.latents.clone()
        state.latents[:, :1] = state.clean_latent[:, :1]
        history = int(state.action_mask[:, 0].sum().item())
        state.action = state.action.clone()
        if history:
            state.action[:history] = state.clean_action[:history]
        state.action[:, state.raw_dim :] = 0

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
        clean_action, raw_dim, domain_id, action_fps, history = _wam_action(
            action_item, generation_kwargs, self.config.action_dim, _video_fps(video, generation_kwargs)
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
        action_noise = torch.randn(clean_action.shape, generator=generator, dtype=torch.float32).to(device)
        action_noise[:, raw_dim:] = 0
        action_mask = torch.zeros((int(clean_action.shape[0]), 1), device=device, dtype=torch.float32)
        if history:
            action_mask[:history] = 1.0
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
        fps = _video_fps(video, generation_kwargs)
        return _WamState(
            latents=latents,
            clean_latent=clean_latent,
            action=action,
            clean_action=clean_action,
            video_mask=video_mask,
            action_mask=action_mask,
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
        clean_action, raw_dim, domain_id, action_fps = _forward_dynamics_action(
            action_item, generation_kwargs, self.config.action_dim, _video_fps(video, generation_kwargs)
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
            raw_dim=raw_dim,
            domain_id=domain_id,
            action_fps=action_fps,
            prompt=prompt.to(device=device, dtype=dtype),
            negative=negative_hidden.to(device=device, dtype=dtype),
            grid=build_latent_grid(tuple(clean_latent.shape), (1, *self.patch_size)),
            fps=_video_fps(video, generation_kwargs),
            guidance_scale=guidance,
            step_index=0,
            video_scheduler=video_scheduler,
            action_scheduler=action_scheduler,
        )

    def _latent_channels(self) -> int:
        patch = int(self.config.latent_patch_size)
        channels, remainder = divmod(int(self.config.patch_latent_dim), patch * patch)
        if remainder or channels <= 0:
            raise ValueError(
                f"patch_latent_dim {self.config.patch_latent_dim} is not {patch}x{patch} latent channels."
            )
        return channels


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


class _Weight(nn.Module):
    """A parameter the checkpoint stores as ``*.weight``.

    Init has to happen on this module. The parent projection has no parameters of
    its own, and the loader skips ``_init_weights`` for a module like that.
    """

    def __init__(self, *shape: int, zero: bool = False, fan_in: int | None = None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(*shape))
        self.zero = zero
        self.fan_in = fan_in


class _ActionProjection(nn.Module):
    """One linear per embodiment. The checkpoint stores ``fc.weight`` and ``bias.weight``."""

    def __init__(self, num_domains: int, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.fc = _Weight(num_domains, out_features * in_features, fan_in=in_features)
        self.bias = _Weight(num_domains, out_features, zero=True)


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
            "domain_ids": [int(item.meta[DOMAIN_ID_KEY]) for item in actions],
            "raw_action_dims": [int(item.meta[RAW_ACTION_DIM_KEY]) for item in actions],
            "action_modes": [_training_action_mode(item, index) for index, item in enumerate(actions)],
        }

    @post_forward("embed_policy")
    def embed_policy_post(
        self,
        video_hidden: list[torch.Tensor],
        action_hidden: list[torch.Tensor],
        latent_shapes: list[tuple[int, int, int, int]],
        video_target: list[torch.Tensor],
        video_mask: list[torch.Tensor],
        action_target: list[torch.Tensor],
        action_mask: list[torch.Tensor],
    ) -> Dict[str, Any]:
        clips, actions = self._policy_clips, self._policy_actions
        if not len(clips) == len(actions) == len(video_hidden) == len(action_hidden):
            raise ValueError(
                f"embed_policy returned {len(video_hidden)} video row(s) and {len(action_hidden)} action row(s) "
                f"for {len(clips)} sample(s)."
            )
        for clip, rows, shape in zip(clips, video_hidden, latent_shapes):
            clip.value = rows
            clip.meta[LATENT_SHAPE_KEY] = shape
        for action, rows in zip(actions, action_hidden):
            action.value = rows
        conversation = self._conversation_carrier
        self._conversation_carrier, self._policy_clips, self._policy_actions = None, [], []
        return {
            "conversation_list": conversation,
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
        video_mask: Optional[list[torch.Tensor]] = None,
        action_target: Optional[list[torch.Tensor]] = None,
        action_mask: Optional[list[torch.Tensor]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if video_target is None or video_mask is None or action_target is None or action_mask is None:
            raise ValueError("cosmos3_flow_connector.decode_policy needs embed_policy to run earlier in the graph.")
        clips, actions = [], []
        for index, sample in enumerate(conversation_list or []):
            videos = [item for item in sample if item.type == "video" and not item.is_dummy]
            rows = [item for item in sample if item.type == "action" and not item.is_dummy]
            if len(videos) != 1 or len(rows) != 1:
                raise ValueError(
                    f"policy sample {index} has {len(videos)} clip(s) and {len(rows)} action(s); expected one of each."
                )
            clip, action = videos[0], rows[0]
            if DOMAIN_ID_KEY not in action.meta or RAW_ACTION_DIM_KEY not in action.meta:
                raise ValueError(f"policy sample {index} action is missing its domain id or raw dim.")
            _training_action_mode(action, index)
            clips.append(clip)
            actions.append(action)
        return {
            "video_hidden": [item.value for item in clips],
            "action_hidden": [item.value for item in actions],
            "latent_shapes": [item.meta[LATENT_SHAPE_KEY] for item in clips],
            "video_target": video_target,
            "video_mask": video_mask,
            "action_target": action_target,
            "action_mask": action_mask,
            "domain_ids": [int(item.meta[DOMAIN_ID_KEY]) for item in actions],
            "raw_action_dims": [int(item.meta[RAW_ACTION_DIM_KEY]) for item in actions],
        }

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None
        self._clip_items: list[ConversationItem] = []
        self._policy_clips: list[ConversationItem] = []
        self._policy_actions: list[ConversationItem] = []


class Cosmos3FlowConnector(TrainingMixin, BaseMixin, InferenceMixin, PretrainedOmniModule):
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
        self.action_proj_in = _ActionProjection(config.num_embodiment_domains, config.action_dim, config.hidden_size)
        self.action_proj_out = _ActionProjection(config.num_embodiment_domains, config.hidden_size, config.action_dim)
        self.action_modality_embed = nn.Parameter(torch.empty(config.hidden_size))
        self.train_time_sampler = TrainTimeSampler(config.train_time_video_distribution)
        # Built on first use, inside this module's ParallelState, so it can be seeded per dp rank.
        self._generator: Optional[torch.Generator] = None
        self._denoise_state: Optional[_DenoiseState] = None
        self._wam_state: Optional[_WamState] = None
        self._forward_dynamics_state: Optional[_WamState] = None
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
        elif isinstance(module, _Weight):
            if module.zero:
                nn.init.zeros_(module.weight)
            else:
                std = 1.0 / math.sqrt(int(module.fan_in))
                nn.init.trunc_normal_(module.weight, std=std, a=-3 * std, b=3 * std)
        elif module is self:
            std = 1.0 / math.sqrt(self.config.hidden_size)
            nn.init.trunc_normal_(self.action_modality_embed, std=std, a=-3 * std, b=3 * std)

    def freeze_model(self) -> None:
        """Freeze the action projection when ``config.freeze_action`` is set.

        A video step never reads these parameters. Leaving them trainable gives
        DDP a parameter with no gradient. The action recipe turns the switch off.
        """
        trainable = not self.config.freeze_action
        for name, parameter in self.named_parameters():
            if name == "action_modality_embed" or name.startswith("action_proj_"):
                parameter.requires_grad_(trainable)

    @property
    def patch_size(self) -> tuple[int, int]:
        return (self.config.latent_patch_size, self.config.latent_patch_size)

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

    def embed_policy(
        self,
        latents: list[torch.Tensor],
        actions: list[torch.Tensor],
        domain_ids: list[int],
        raw_action_dims: list[int],
        action_modes: list[str],
        *,
        num_history_actions: int = 0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Noise one sample from its ``action_mode``.

        ``wam`` keeps latent frame 0 and the action history. ``forward_dynamics``
        keeps latent frame 0 and every action step. Video rows go through
        ``proj_in``. Action rows go through ``action_proj_in`` plus
        ``action_modality_embed``. Both get the same per-sample sigma. The padded
        action tail stays 0. This does not draw the T2V / I2V / V2V prefix.
        """
        del kwargs
        self._refuse_lora()
        history = int(num_history_actions)
        if history < 0:
            raise ValueError(f"num_history_actions must be >= 0, got {num_history_actions}.")
        noisy, video_targets, video_masks, action_noisy, action_targets, action_masks, timesteps = self.sample_policy(
            latents, actions, raw_action_dims, action_modes, num_history_actions=history
        )
        video_rows = [patchify_latent(latent, self.patch_size) for latent in noisy]
        video_hidden = [self.proj_in(rows.to(self.proj_in.weight.dtype)) for rows in video_rows]
        video_hidden = [
            add_time_conditioning(
                rows,
                sigma,
                self.time_embedder,
                self.config.timestep_scale,
                row_weight=self._noisy_row_weight(mask, tuple(latent.shape), rows.device),
            )
            for rows, sigma, mask, latent in zip(video_hidden, timesteps, video_masks, noisy)
        ]
        action_hidden = []
        for tokens, sigma, mask, domain_id in zip(action_noisy, timesteps, action_masks, domain_ids):
            projected = self._project_action(self.action_proj_in, tokens, domain_id)
            projected = projected + self.action_modality_embed.to(dtype=projected.dtype).view(1, -1)
            weight = (1.0 - mask.to(device=projected.device, dtype=torch.float32)).reshape(-1, 1)
            action_hidden.append(
                add_time_conditioning(
                    projected, sigma, self.time_embedder, self.config.timestep_scale, row_weight=weight
                )
            )
        return {
            "video_hidden": video_hidden,
            "action_hidden": action_hidden,
            "latent_shapes": [tuple(latent.shape) for latent in noisy],
            "video_target": video_targets,
            "video_mask": video_masks,
            "action_target": action_targets,
            "action_mask": action_masks,
        }

    def decode_policy(
        self,
        video_hidden: list[torch.Tensor],
        action_hidden: list[torch.Tensor],
        latent_shapes: list[tuple[int, int, int, int]],
        video_target: list[torch.Tensor],
        video_mask: list[torch.Tensor],
        action_target: list[torch.Tensor],
        action_mask: list[torch.Tensor],
        domain_ids: list[int],
        raw_action_dims: list[int],
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        """Video velocity through ``proj_out`` plus action velocity through ``action_proj_out``.

        The video term uses ``config.loss_scale``. The action term does not, and it
        drops the padded tail (``raw_action_dim:``), which the noise left at 0.
        ``_loss`` is the sum, so a later recipe can set the video scale to 0
        without removing the action term.
        """
        del kwargs
        if not (
            len(video_hidden)
            == len(action_hidden)
            == len(latent_shapes)
            == len(video_target)
            == len(video_mask)
            == len(action_target)
            == len(action_mask)
            == len(domain_ids)
            == len(raw_action_dims)
        ):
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
                loss_scale=self.config.loss_scale,
            )
            for prediction, target, mask in zip(video_predictions, video_target, video_mask)
        ]
        action_losses = []
        for hidden, target, mask, domain_id, raw_dim in zip(
            action_hidden, action_target, action_mask, domain_ids, raw_action_dims
        ):
            prediction = self._project_action(self.action_proj_out, hidden, domain_id)
            width = int(raw_dim)
            if width < 1 or width > int(prediction.shape[-1]):
                raise ValueError(f"raw_action_dim must be in 1..{int(prediction.shape[-1])}, got {raw_dim}.")
            action_losses.append(
                flow_matching_loss(
                    prediction[:, :width].float().unsqueeze(0),
                    target[:, :width].float().unsqueeze(0),
                    condition_mask=[mask.to(device=prediction.device, dtype=torch.float32)],
                    loss_scale=1.0,
                )
            )
        video_loss = torch.stack(video_losses).mean()
        action_loss = torch.stack(action_losses).mean()
        return {"_loss": video_loss + action_loss, "video_loss": video_loss, "action_loss": action_loss}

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

        ``wam`` and ``forward_dynamics`` keep latent frame 0. ``wam`` keeps the
        action history and noises the rest. ``forward_dynamics`` keeps every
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

    def _project_action(self, projection: _ActionProjection, tokens: torch.Tensor, domain_id: int) -> torch.Tensor:
        """One embodiment row of ``fc`` / ``bias``, applied as ``tokens @ weight``."""
        index = int(domain_id)
        domains = int(projection.fc.weight.shape[0])
        if index < 0 or index >= domains:
            raise ValueError(f"domain id {domain_id} is outside 0..{domains - 1}.")
        weight = projection.fc.weight[index].view(projection.in_features, projection.out_features)
        bias = projection.bias.weight[index]
        return tokens.to(dtype=weight.dtype) @ weight + bias.to(dtype=weight.dtype)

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
        """Sampling state to checkpoint per rank; see :meth:`ModuleRuntime.extra_state`."""
        return {"generator": self._sampling_generator().get_state()}

    def load_rng_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        self._sampling_generator().set_state(state["generator"])


__all__ = [
    "SIGNAL_FORWARD_DYNAMICS_COMPLETE",
    "SIGNAL_VIDEO_COMPLETE",
    "SIGNAL_WAM_COMPLETE",
    "Cosmos3FlowConnector",
    "combine_cfg",
    "video_latent_shape",
]
