"""Inverse-dynamics inference: the whole clip stays clean and the action is denoised."""

from __future__ import annotations

import math
from typing import Any

import torch

from veomni.data.seed_omni.utils.action_meta import (
    ACTION_FPS_KEY,
    ACTION_MODE_KEY,
    DOMAIN_ID_KEY,
    INVERSE_DYNAMICS_ACTION_MODE,
    RAW_ACTION_DIM_KEY,
)

from .....graphs.generation_graph import FSM_SIGNAL_KEY
from .....utils.conversation import ConversationItem
from ...core import build_latent_grid, patch_row_count
from ...item_meta import LATENT_KEY
from ..configuration import T2V_GENERATION_DEFAULTS
from .common import (
    _UNIPC_CONFIG,
    SIGNAL_INVERSE_DYNAMICS_COMPLETE,
    _positive_whole,
    _prompt_embedding,
    _unipc_scheduler,
    _video_fps,
    _wam_items,
    _WamState,
    combine_cfg,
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
    return clean, raw_dim, domain_id, _positive_whole(action_fps, "action_fps"), history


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
        """The clean clip plus the current action ``x_t`` -> one packed conditional / negative MoT query.

        Every video row is conditioning, so none carries a timestep embedding.
        Video rows then action rows are packed twice, once per prompt.
        """
        del kwargs
        if self._inverse_dynamics_state is None:
            self._inverse_dynamics_state = self._begin_inverse_dynamics(
                conversation_list, negative_hidden, generation_kwargs or {}
            )
        state = self._inverse_dynamics_state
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
    def advance_inverse_dynamics(
        self,
        hidden_gen: torch.Tensor | None = None,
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
        if state is None or hidden_gen is None:
            raise ValueError(
                "cosmos3_flow_connector.advance_inverse_dynamics needs prepare_inverse_dynamics_query "
                "earlier in the step."
            )
        hidden_gen = hidden_gen.to(device=self.proj_out.weight.device, dtype=self.proj_out.weight.dtype)
        video_rows = patch_row_count(tuple(state.latents.shape), self.patch_size)
        action_rows = int(state.action.shape[0])
        branch = video_rows + action_rows
        if int(hidden_gen.shape[0]) != branch * 2:
            raise ValueError(
                f"inverse dynamics denoise expected {branch * 2} rows "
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
        outputs: dict[str, Any] = {"conversation_list": conversation_list}
        if state.step_index >= int(state.video_scheduler.timesteps.shape[0]):
            outputs["generated_action"] = state.action[:, : state.raw_dim].contiguous()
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
        clean_action, raw_dim, domain_id, action_fps, history = _inverse_dynamics_action(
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
        video_mask = torch.ones((int(clean_latent.shape[1]), 1, 1), device=device, dtype=torch.float32)
        latents = clean_latent.clone()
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
