"""Text-to-video denoise for the Cosmos3 flow connector.

``prepare_denoise_query`` turns the current noisy latent into generation-tower
rows (conditional and negative, packed as two samples) and ``advance_denoise``
turns the MoT output back into a velocity, applies CFG, and steps the
checkpoint's UniPC scheduler. The velocity is the training target
``noise - clean``: UniPC's ``flow_prediction`` recovers the clean latent as
``x_t - sigma * velocity``.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from .....graphs.generation_graph import FSM_SIGNAL_KEY
from ...core import add_time_conditioning, build_latent_grid, patchify_latent, unpatchify_latent
from ..configuration import T2V_GENERATION_DEFAULTS
from .common import (
    _UNIPC_CONFIG,
    SIGNAL_VIDEO_COMPLETE,
    _DenoiseState,
    _prompt_embedding,
    _unipc_scheduler,
    combine_cfg,
    video_latent_shape,
)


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
