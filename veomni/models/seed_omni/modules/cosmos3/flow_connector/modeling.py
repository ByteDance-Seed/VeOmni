"""Cosmos3 flow connector: everything trainable outside the MoT blocks.

``embed_latent`` draws sigma, the noise and the T2V / I2V / V2V clean-prefix mask
from one CPU generator, builds ``x_t``, patchifies it and adds the timestep
embedding; ``decode_velocity`` projects the generation tower's output back to
latent patches and returns the flow-matching loss. The parameter names
(``proj_in`` / ``proj_out`` / ``time_embedder``) are the released checkpoint's.

Inference is split by mode under ``mixins/``. ``Cosmos3FlowConnector`` inherits
one mixin per generation graph. Wam and forward dynamics share the row
projection and the pin helper on ``DenoiseMixin``.
"""

import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from veomni.data.seed_omni.utils.action_meta import (
    ACTION_MODE_KEY,
    DOMAIN_ID_KEY,
    FORWARD_DYNAMICS_ACTION_MODE,
    INVERSE_DYNAMICS_ACTION_MODE,
    RAW_ACTION_DIM_KEY,
    WAM_ACTION_MODE,
)
from veomni.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from veomni.lora.layers import is_lora_linear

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
    policy_action_alignment,
    unpatchify_latent,
)
from ..item_meta import LATENT_KEY, LATENT_SHAPE_KEY
from .configuration import Cosmos3FlowConnectorConfig
from .mixins import (
    SIGNAL_FORWARD_DYNAMICS_COMPLETE,
    SIGNAL_INVERSE_DYNAMICS_COMPLETE,
    SIGNAL_VIDEO_COMPLETE,
    SIGNAL_WAM_COMPLETE,
    DenoiseMixin,
    ForwardDynamicsInferenceMixin,
    InverseDynamicsInferenceMixin,
    T2VInferenceMixin,
    WamInferenceMixin,
    combine_cfg,
    video_latent_shape,
)
from .mixins.common import _DenoiseState, _WamState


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
            "action_modes": [_training_action_mode(action, index) for index, action in enumerate(actions)],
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
    T2VInferenceMixin,
    WamInferenceMixin,
    ForwardDynamicsInferenceMixin,
    InverseDynamicsInferenceMixin,
    DenoiseMixin,
    PretrainedOmniModule,
):
    """Projections, the shared action loss, and one inference mixin per mode.

    The mode mixins sit before ``PretrainedOmniModule`` so
    ``reset_global_inference_state`` clears each denoise slot and then reaches
    the base reset.
    """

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
        action_modes: list[str],
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        """Video velocity through ``proj_out`` plus action velocity through ``action_proj_out``.

        ``wam`` uses ``config.loss_scale``, so a recipe can drop that video term.
        ``forward_dynamics`` keeps the video term when that scale is 0, at the
        connector default of 10; a non-zero scale is used as written.
        ``inverse_dynamics`` covers every latent frame, so its video term is 0
        at either scale. The action term stays at scale 1
        and drops the padded tail (``raw_action_dim:``), which the noise left at 0.
        ``_loss`` is the sum of the two means.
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
            == len(action_modes)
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
                loss_scale=self._policy_video_loss_scale(mode),
            )
            for prediction, target, mask, mode in zip(video_predictions, video_target, video_mask, action_modes)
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
    "combine_cfg",
    "video_latent_shape",
]
