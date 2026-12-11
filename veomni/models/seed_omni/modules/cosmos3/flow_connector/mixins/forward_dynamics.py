"""Forward-dynamics inference: the action stays clean and later video frames are denoised."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from veomni.data.seed_omni.utils.action_meta import (
    ACTION_FPS_KEY,
    ACTION_MODE_KEY,
    DOMAIN_ID_KEY,
    FORWARD_DYNAMICS_ACTION_MODE,
    RAW_ACTION_DIM_KEY,
)

from .....graphs.generation_graph import FSM_SIGNAL_KEY
from .....utils.conversation import ConversationItem
from ...core import build_latent_grid, patch_row_count
from ...item_meta import LATENT_KEY
from ..configuration import T2V_GENERATION_DEFAULTS
from .common import (
    _UNIPC_CONFIG,
    SIGNAL_FORWARD_DYNAMICS_COMPLETE,
    _positive_whole,
    _prompt_embedding,
    _unipc_scheduler,
    _video_fps,
    _wam_items,
    _WamState,
    combine_cfg,
)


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
