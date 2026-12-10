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

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from diffusers import UniPCMultistepScheduler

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
from ..item_meta import LATENT_KEY, LATENT_SHAPE_KEY
from .configuration import T2V_GENERATION_DEFAULTS, Cosmos3FlowConnectorConfig


SIGNAL_VIDEO_COMPLETE = "video_complete"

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


class InferenceMixin:
    """T2V denoise FSM: ``prepare_denoise_query`` / ``advance_denoise``.

    Listed before :class:`PretrainedOmniModule` so ``reset_global_inference_state``
    here wins over the base no-op.
    """

    def reset_global_inference_state(self) -> None:
        self._denoise_state = None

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

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None
        self._clip_items: list[ConversationItem] = []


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
        self.train_time_sampler = TrainTimeSampler(config.train_time_video_distribution)
        # Built on first use, inside this module's ParallelState, so it can be seeded per dp rank.
        self._generator: Optional[torch.Generator] = None
        self._denoise_state: Optional[_DenoiseState] = None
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

    def embed_latent(self, latents: list[torch.Tensor], **kwargs: Any) -> Dict[str, Any]:
        """Clean ``(C, T, H, W)`` latents -> noised generation-tower rows, plus what the loss needs.

        A micro-batch of one sample embeds its single timestep once and broadcasts
        it, as the reference does; a packed one embeds one timestep per row.
        """
        del kwargs
        adapted = [name for name, module in self.named_modules() if is_lora_linear(module)]
        if adapted:
            raise ValueError(
                f"cosmos3_flow_connector is trained in full and takes no LoRA adapters; the LoRA config matched {adapted}. "
                "Narrow lora_config.target_modules to the other modules."
            )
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
    "SIGNAL_VIDEO_COMPLETE",
    "Cosmos3FlowConnector",
    "combine_cfg",
    "video_latent_shape",
]
