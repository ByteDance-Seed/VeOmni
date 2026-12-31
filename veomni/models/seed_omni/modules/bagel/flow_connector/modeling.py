"""BAGEL flow connector.

``embed_latent`` projects patchified VAE latent tokens, timestep embeddings,
and latent position embeddings to MoT hidden width. ``decode_velocity`` projects
MoT hidden states back to patch-latent velocity tokens. Carrier selection,
dummy alignment, and loss computation live in the SeedOmni module mixin.

The flow-matching FSM ``generate``-family endpoints (``embed_context_latents``
/ ``prepare_denoise_query`` / ``decode_velocity_from_hidden`` / ``advance_denoise``)
and their shared :class:`~.generation_state.FlowGenerationState` live here too —
pure inference over an already-loaded ``BagelFlowConnector`` needs no VeOmni
training-graph machinery. The training-graph
pre/forward/post hooks (carrier selection, SP token slicing, dummy alignment)
live on this class's own ``TrainingMixin``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from ......distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from ......distributed.sequence_parallel import (
    gather_outputs,
    reduce_sequence_parallel_loss,
    slice_input_tensor,
    sp_pad,
)
from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import _IMG_TAG_KEY, _OMNI_TOKEN_LEN, ConversationItem, iter_desired_items
from ...module_modeling_base import PretrainedOmniModule
from ..position_embedding import PositionEmbedding
from ..sources import (
    BAGEL_CONTEXT_KEY,
    BAGEL_FLOW_HIDDEN,
    BAGEL_FLOW_QUERY,
    BAGEL_FLOW_VELOCITY,
    BAGEL_GENERATED_LATENT,
    BAGEL_PHASE_KEY,
    BAGEL_VAE_CONTEXT,
    bagel_phase,
    get_tail_phase_item,
)
from ..vae.processing import BAGEL_VAE_POSTERIOR
from .configuration import BagelFlowConnectorConfig
from .generation_state import FlowGenerationState
from .processing import (
    flattened_position_ids,
    preprocess_context_latent_embed,
    preprocess_decode_velocity,
    preprocess_latent_embed,
    unpatchify_latent_tokens,
)


SIGNAL_IMAGE_COMPLETE = "image_complete"


def select_vae_context_latent_items(
    conversation_list: list[list[ConversationItem]] | None,
) -> list[ConversationItem]:
    """Select per-sample VAE context latents shared by training and inference hooks."""
    if conversation_list is None:
        raise ValueError("BAGEL flow connector requires conversation_list to select VAE context latents.")

    # VAE preprocessing already makes BAGEL_VAE_CONTEXT per-sample by
    # appending a dummy carrier only for samples without real VAE context.
    # Reuse those existing carriers here; do not append another dummy.
    return list(iter_desired_items(conversation_list, types=["image"], meta={BAGEL_CONTEXT_KEY: [BAGEL_VAE_CONTEXT]}))


def scatter_flow_latent_embeds(
    embed_items: list[ConversationItem],
    embed_lengths: list[int],
    latent_embeds: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Write flow latent embeds back onto carrier items (training + inference)."""
    offset = 0
    for item, length in zip(embed_items, embed_lengths, strict=True):
        item.value = latent_embeds[offset : offset + length].to(device=device, dtype=dtype)
        offset += length

        # Hand the upstream VAE dummy carrier off as a flow dummy anchor;
        # downstream MoT should not treat it as another VAE image span. Only
        # the context tag survives: it is how MoT recognizes the flow anchor.
        if item.is_dummy:
            item.type = "output"
            item.meta = {BAGEL_CONTEXT_KEY: BAGEL_VAE_CONTEXT}

    if offset != int(latent_embeds.shape[0]):
        raise RuntimeError("BAGEL flow connector latent count mismatch during embed scatter.")


class InferenceMixin:
    """Flow-matching denoise FSM (``embed_context_latents`` / ``prepare_denoise_query``
    / ``decode_velocity_from_hidden`` / ``advance_denoise``) — HF ``GenerationMixin``
    analog.

    Listed *before* :class:`~...module_modeling_base.PretrainedOmniModule` in
    :class:`BagelFlowConnector`'s bases: ``PretrainedOmniModule`` ships a no-op
    ``reset_local_inference_state`` default (kept as a safety net for modules
    that don't need real inference state), and MRO resolves left-to-right —
    put second, that no-op would shadow the real one below.
    """

    def reset_local_inference_state(self) -> None:
        self._generation_state.reset()

    def embed_context_latents(
        self,
        conversation_list: list[ConversationItem] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Embed clean VAE context latents into LLM hidden space during prompt encoding."""
        del generation_kwargs, kwargs
        if conversation_list is None:
            return {"conversation_list": conversation_list}

        batched = [conversation_list]
        embed_items = [item for item in select_vae_context_latent_items(batched) if not item.is_dummy]
        if not embed_items:
            return {"conversation_list": conversation_list}

        inputs, embed_lengths = preprocess_context_latent_embed(
            embed_items,
            config=self.config,
            device=self.device,
            dtype=self.dtype,
        )
        outputs = self.embed_latent(**inputs)
        scatter_flow_latent_embeds(
            embed_items,
            embed_lengths,
            outputs["latent_embeds"],
            device=self.device,
            dtype=self.dtype,
        )
        return {"conversation_list": conversation_list}

    def prepare_denoise_query(
        self,
        conversation_list: list[ConversationItem] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Embed the current noisy latent tokens and write a ``flow_query`` output item."""
        del kwargs
        if conversation_list is None:
            raise ValueError("BAGEL flow inference requires conversation_list.")

        state = self._generation_state
        if not state.initialized:
            self._generation_state.initialize(
                generation_kwargs or {},
                resolution=int(getattr(self.config, "resolution", 1024)),
                patch_latent_dim=int(self.config.patch_latent_dim),
                device=self._vae2llm_device,
            )

        x_t = state.latents
        timestep = state.current_timestep()
        timestep_tokens = state.current_timestep_tokens()
        position_ids = flattened_position_ids(
            state.grid_shape,
            max_latent_size=int(self.config.max_latent_size),
            device=x_t.device,
        )
        outputs = self.embed_latent(
            latents=x_t,
            position_ids=position_ids,
            timesteps=timestep_tokens,
        )
        query = outputs["latent_embeds"].to(device=self.device, dtype=self.dtype)
        timestep_meta = timestep.detach().to(device=query.device, dtype=torch.float32)

        item = get_tail_phase_item(conversation_list, BAGEL_FLOW_VELOCITY)
        if item is None:
            conversation_list.append(
                ConversationItem(
                    type="output",
                    value=query,
                    role="assistant",
                    meta={"timestep": timestep_meta, BAGEL_PHASE_KEY: BAGEL_FLOW_QUERY},
                )
            )
        else:
            item.type = "output"
            item.role = "assistant"
            item.value = query
            item.meta = {"timestep": timestep_meta, BAGEL_PHASE_KEY: BAGEL_FLOW_QUERY}
        return {"conversation_list": conversation_list}

    def decode_velocity_from_hidden(
        self,
        conversation_list: list[ConversationItem] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Project MoT denoise hidden states to patch-latent velocity tokens."""
        del generation_kwargs, kwargs
        if conversation_list is None:
            raise ValueError("BAGEL flow inference requires conversation_list.")

        item = get_tail_phase_item(conversation_list, BAGEL_FLOW_HIDDEN)
        if item is None or not torch.is_tensor(item.value):
            raise ValueError(f"BAGEL flow decode_velocity requires an output in phase {BAGEL_FLOW_HIDDEN!r}.")

        hidden = item.value
        if hidden.dim() == 3 and hidden.shape[0] == 1:
            hidden = hidden.squeeze(0)
        if hidden.dim() != 2:
            raise ValueError(f"BAGEL flow decode_velocity expected rank-2 hidden states, got {tuple(hidden.shape)}.")
        if int(hidden.shape[-1]) != int(self.config.hidden_size):
            raise ValueError(
                "BAGEL flow decode_velocity hidden-size mismatch: "
                f"got {hidden.shape[-1]}, expected {self.config.hidden_size}."
            )

        # Official llm2vae is one GEMM per CFG branch. A stacked GEMM over
        # concatenated branches is not bitwise even when each branch hidden
        # matches, so split back to the per-branch query length.
        query_len = int(self._generation_state.token_count) + 2
        if (
            self._generation_state.initialized
            and query_len >= 3
            and int(hidden.shape[0]) >= query_len
            and int(hidden.shape[0]) % query_len == 0
        ):
            velocity = torch.cat(
                [self.decode_velocity(hidden_states=chunk)["velocity"] for chunk in hidden.split(query_len, dim=0)],
                dim=0,
            )
        else:
            velocity = self.decode_velocity(hidden_states=hidden)["velocity"]
        item.type = "output"
        item.role = "assistant"
        item.meta[BAGEL_PHASE_KEY] = BAGEL_FLOW_VELOCITY
        item.value = velocity.to(device=self.device, dtype=self.dtype)
        return {"conversation_list": conversation_list}

    def advance_denoise(
        self,
        conversation_list: list[ConversationItem] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Advance the Euler denoise state by one step or emit the final unpatchified latent."""
        del generation_kwargs, kwargs
        if conversation_list is None:
            raise ValueError("BAGEL flow inference requires conversation_list.")

        item = get_tail_phase_item(conversation_list, BAGEL_FLOW_VELOCITY)
        if item is None or not torch.is_tensor(item.value):
            raise ValueError(f"BAGEL flow advance requires an output in phase {BAGEL_FLOW_VELOCITY!r}.")

        velocity = item.value
        if velocity.dim() == 3 and velocity.shape[0] == 1:
            velocity = velocity.squeeze(0)
        complete = self._generation_state.advance(velocity)

        if complete:
            return self._emit_final_latent(conversation_list)
        item.meta.pop("timestep", None)
        return {"conversation_list": conversation_list}

    def _emit_final_latent(
        self,
        conversation_list: list[ConversationItem],
    ) -> dict[str, Any]:
        """Unpatchify the completed latent grid and emit ``image_complete``."""
        x_t = self._generation_state.latents
        item = get_tail_phase_item(conversation_list, BAGEL_FLOW_VELOCITY)
        latent = unpatchify_latent_tokens(
            x_t,
            self._generation_state.grid_shape,
            z_channels=int(self.config.z_channels),
            latent_patch_size=int(self.config.latent_patch_size),
        )
        if item is None:
            conversation_list.append(
                ConversationItem(
                    type="output",
                    value=latent,
                    role="assistant",
                    meta={BAGEL_PHASE_KEY: BAGEL_GENERATED_LATENT},
                )
            )
        else:
            item.type = "output"
            item.role = "assistant"
            item.value = latent.to(device=self.device, dtype=self.dtype)
            item.meta = {BAGEL_PHASE_KEY: BAGEL_GENERATED_LATENT}

        self._generation_state.reset()
        return {"conversation_list": conversation_list, FSM_SIGNAL_KEY: SIGNAL_IMAGE_COMPLETE}


def _module_weight(module: nn.Module) -> torch.Tensor:
    """Return the underlying weight parameter for plain or LoRA-wrapped linear modules."""
    return getattr(module, "base_layer", module).weight


def _has_incompatible_velocity_metadata(item: ConversationItem) -> bool:
    return (
        item.is_dummy
        or (BAGEL_CONTEXT_KEY in item.meta and item.meta[BAGEL_CONTEXT_KEY] != BAGEL_VAE_CONTEXT)
        or (_IMG_TAG_KEY in item.meta and item.meta[_IMG_TAG_KEY] != "gen")
    )


def _reduce_velocity_loss(
    num_valid_tokens: torch.Tensor, loss: torch.Tensor | None = None
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Reduce the count and optional token-mean loss over the same module group."""
    if not (is_parallel_state_initialized() and dist.is_available() and dist.is_initialized()):
        return loss, num_valid_tokens
    ps = get_parallel_state()
    loss_reduction_group = ps.fsdp_group if ps.fsdp_group is not None else (ps.sp_group if ps.sp_size > 1 else None)
    if loss_reduction_group is None:
        return loss, num_valid_tokens

    if loss is not None:
        loss = reduce_sequence_parallel_loss(loss, num_valid_tokens.clone(), group=loss_reduction_group)
    global_n = num_valid_tokens.clone()
    dist.all_reduce(global_n, op=dist.ReduceOp.SUM, group=loss_reduction_group)
    # Every SP rank scores the full gathered sequence. Replicas cancel in the mean, but not in the count.
    if ps.sp_size > 1:
        global_n = global_n // ps.sp_size
    return loss, global_n


class TrainingMixin(TrainingModuleMixin):
    """Training-graph carrier hooks — depends on :class:`BagelFlowConnector` modeling APIs."""

    config: BagelFlowConnectorConfig
    device: torch.device
    dtype: torch.dtype

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: list[list[ConversationItem]] | None = None
        self._embed_items: list[ConversationItem] = []
        self._embed_lengths: list[int] = []
        self._sp_embed_length: int | None = None
        self._decode_target_groups: list[list[ConversationItem]] = []
        self._decode_lengths: list[int] = []
        self._decode_target: torch.Tensor | None = None
        self._sp_decode_length: int | None = None

    @pre_forward("embed_latent")
    def embed_latent_pre(
        self,
        conversation_list: list[list[ConversationItem]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Prepare patchified latent tokens, position IDs, and timesteps for ``embed_latent``."""
        del kwargs
        self._conversation_carrier = conversation_list
        self._embed_lengths = []
        self._sp_embed_length = None

        self._embed_items = select_vae_context_latent_items(conversation_list)
        if not self._embed_items:
            raise ValueError("BAGEL flow connector requires per-sample VAE context carriers before embed_latent.")

        parts: list[dict[str, torch.Tensor]] = []
        meter_lengths: list[int] = []
        for item in self._embed_items:
            if item.is_dummy:
                inputs, lengths = preprocess_context_latent_embed(
                    [item],
                    config=self.config,
                    device=self.device,
                    dtype=self.dtype,
                )
                anchor = item.value.to(device=self.device, dtype=self.dtype).sum() * 0.0
                inputs["latents"] = inputs["latents"] + anchor
                parts.append(inputs)
                self._embed_lengths.extend(lengths)
                meter_lengths.extend(int(v) for v in lengths)
                continue

            tag = item.meta.get(_IMG_TAG_KEY)
            if tag == "gen":
                inputs, lengths = preprocess_latent_embed(
                    [item],
                    config=self.config,
                    device=self.device,
                    dtype=self.dtype,
                    timestep_shift=float(self.config.timestep_shift),
                )
                token_len = item.meta.get(_OMNI_TOKEN_LEN)
                num_patches = lengths[0]
                if token_len is not None and int(token_len) != num_patches:
                    raise ValueError(
                        f"BAGEL generation image has {_OMNI_TOKEN_LEN}={token_len} but produced {num_patches} latent "
                        "patches. image_stride must match vae_downsample * latent_patch_size."
                    )
            elif tag == "edit":
                inputs, lengths = preprocess_context_latent_embed(
                    [item],
                    config=self.config,
                    device=self.device,
                    dtype=self.dtype,
                )
            else:
                raise ValueError(
                    f"BAGEL flow connector training expects VAE image {_IMG_TAG_KEY} to be 'edit' or 'gen', got {tag!r}."
                )

            parts.append(inputs)
            self._embed_lengths.extend(lengths)
            meter_lengths.extend(int(v) for v in lengths)

        self.metric_meter_set_seqlens("embed_latent", meter_lengths)

        inputs = {
            "latents": torch.cat([part["latents"] for part in parts], dim=0),
            "position_ids": torch.cat([part["position_ids"] for part in parts], dim=0),
            "timesteps": torch.cat([part["timesteps"] for part in parts], dim=0),
        }
        ps = get_parallel_state()
        if ps.sp_size == 1:
            self._sp_embed_length = None
            return inputs

        self._sp_embed_length, inputs = slice_sp_token_inputs("embed_latent", **inputs)
        return inputs

    @post_forward("embed_latent")
    def embed_latent_post(self, latent_embeds: torch.Tensor) -> dict[str, Any]:
        """Gather SP shards if needed and scatter ``latent_embeds`` back onto conversation items."""
        if get_parallel_state().sp_size > 1:
            latent_embeds = gather_sp_token_output("embed_latent", latent_embeds, self._sp_embed_length)

        conversation = self._conversation_carrier
        embed_items = self._embed_items
        embed_lengths = self._embed_lengths
        self._conversation_carrier = None
        self._embed_items = []
        self._embed_lengths = []
        self._sp_embed_length = None

        scatter_flow_latent_embeds(
            embed_items,
            embed_lengths,
            latent_embeds,
            device=self.device,
            dtype=self.dtype,
        )
        return {"conversation_list": conversation}

    @pre_forward("decode_velocity")
    def decode_velocity_pre(
        self,
        conversation_list: list[list[ConversationItem]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Collect latent-token hidden states and velocity targets for ``decode_velocity``."""
        del kwargs
        self._conversation_carrier = conversation_list
        self._decode_lengths = []
        self._decode_target = None
        self._sp_decode_length = None

        self._decode_target_groups = self._select_velocity_target_groups(conversation_list)

        inputs_parts: list[dict[str, torch.Tensor]] = []
        target_parts: list[torch.Tensor] = []
        for sample, group in zip(conversation_list, self._decode_target_groups, strict=True):
            if not group:
                # No velocity target for this sample; run an anchored dummy decode
                # so the decode head stays in the graph with zero loss.
                dummy = self._anchor_dummy_decode_velocity_inputs([sample])
                inputs_parts.append(dummy)
                self._decode_lengths.append(1)
                continue

            inputs, lengths, target = preprocess_decode_velocity(
                group,
                config=self.config,
                device=self.device,
                dtype=self.dtype,
            )
            inputs_parts.append(inputs)
            self._decode_lengths.extend(lengths)
            target_parts.append(target)
        if target_parts:
            self._decode_target = torch.cat(target_parts, dim=0)

        inputs = {"hidden_states": torch.cat([part["hidden_states"] for part in inputs_parts], dim=0)}
        if is_parallel_state_initialized() and get_parallel_state().sp_size > 1:
            self._sp_decode_length, inputs = slice_sp_token_inputs("decode_velocity", **inputs)
        return inputs

    @post_forward("decode_velocity")
    def decode_velocity_post(self, velocity: torch.Tensor) -> dict[str, Any]:
        """Gather predicted velocity tokens, scatter onto items, and compute MSE flow loss."""
        if is_parallel_state_initialized() and get_parallel_state().sp_size > 1:
            velocity = gather_sp_token_output("decode_velocity", velocity, self._sp_decode_length)

        conversation = self._conversation_carrier
        decode_target_groups = self._decode_target_groups
        decode_lengths = self._decode_lengths
        target = self._decode_target
        self._conversation_carrier = None
        self._decode_target_groups = []
        self._decode_lengths = []
        self._decode_target = None
        self._sp_decode_length = None

        real_velocity_parts = self._scatter_velocity(decode_target_groups, decode_lengths, velocity)
        loss = velocity.float().sum() * 0.0
        if target is not None and real_velocity_parts:
            real_velocity = torch.cat(real_velocity_parts, dim=0)
            mse = (real_velocity - target.to(device=velocity.device, dtype=velocity.dtype)).float().square()
            num_valid_tokens = torch.tensor(mse.shape[0], device=velocity.device, dtype=torch.long)
            loss = loss + mse.mean(dim=-1).sum() / num_valid_tokens.to(dtype=loss.dtype)
        else:
            num_valid_tokens = torch.zeros((), device=velocity.device, dtype=torch.long)

        loss, global_n = _reduce_velocity_loss(num_valid_tokens, loss)
        return {"conversation_list": conversation, "_loss": loss, "_loss_tokens": global_n}

    def _item_velocity_token_count(self, item: ConversationItem) -> int:
        if _has_incompatible_velocity_metadata(item):
            return 0
        target = item.meta.get("flow_velocity_target")
        if torch.is_tensor(target):
            return target.shape[0]

        # Before embed_latent creates targets, only generation images will contribute.
        if item.meta.get(BAGEL_CONTEXT_KEY) != BAGEL_VAE_CONTEXT or item.meta.get(_IMG_TAG_KEY) != "gen":
            return 0
        cached = item.meta.get(BAGEL_VAE_POSTERIOR)
        token_len = item.meta.get(_OMNI_TOKEN_LEN)
        if not cached and token_len is not None:
            return int(token_len)
        value = item.value
        if not torch.is_tensor(value) or value.ndim < 3:
            return 0
        if not cached and value.shape[-3] != self.config.z_channels:
            return 0
        patch = self.config.latent_patch_size
        return (value.shape[-2] // patch) * (value.shape[-1] // patch)

    def count_loss_tokens(self, method: str, micro_batches: Sequence[Mapping[str, Any]]) -> torch.Tensor | None:
        """Count supervised velocity tokens across the accumulation window before forward."""
        if method != "decode_velocity":
            return None
        local_total = sum(
            self._item_velocity_token_count(item)
            for batch in micro_batches
            for item in iter_desired_items(batch.get("conversation_list") or [], types=["image"])
        )
        _, global_n = _reduce_velocity_loss(torch.tensor(local_total, device=self.device, dtype=torch.long))
        return global_n

    def _anchor_dummy_decode_velocity_inputs(
        self,
        conversation_list: list[list[ConversationItem]] | None,
    ) -> dict[str, torch.Tensor]:
        """Tie dummy flow loss to MoT hidden states without changing its value."""
        dummy = {
            "hidden_states": torch.zeros(
                1,
                int(self.config.hidden_size),
                device=self.device,
                dtype=self.dtype,
            )
        }

        if conversation_list is None:
            return dummy

        anchor = None
        for item in iter_desired_items(
            conversation_list,
            types=["text", "image", "output"],
            exclude_roles=["system"],
        ):
            if item.is_dummy:
                continue
            value = item.value
            if not torch.is_tensor(value):
                continue
            if value.dim() == 3 and value.shape[0] == 1:
                value = value.squeeze(0)
            if value.dim() == 2 and int(value.shape[-1]) == int(self.config.hidden_size):
                anchor = value.to(device=self.device, dtype=self.dtype).sum() * 0.0
                break
        if anchor is None:
            return dummy

        return {"hidden_states": dummy["hidden_states"] + anchor}

    def _select_velocity_target_groups(
        self,
        conversation_list: list[list[ConversationItem]] | None,
    ) -> list[list[ConversationItem]]:
        """Group non-dummy image items carrying ``flow_velocity_target`` per sample."""
        if conversation_list is None:
            raise ValueError("BAGEL flow connector requires conversation_list to select velocity targets.")

        target_groups: list[list[ConversationItem]] = []
        for sample in conversation_list:
            # Keep one target group per sample. An empty group means the hook
            # should run a sample-level dummy decode anchored to this sample's
            # MoT hidden states.
            sample_target_items: list[ConversationItem] = []
            for item in iter_desired_items([sample], types=["image"]):
                if _has_incompatible_velocity_metadata(item):
                    continue
                target = item.meta.get("flow_velocity_target")
                if torch.is_tensor(target) and target.shape[0] > 0:
                    sample_target_items.append(item)
            target_groups.append(sample_target_items)
        return target_groups

    def _scatter_velocity(
        self,
        target_groups: list[list[ConversationItem]],
        decode_lengths: list[int],
        velocity: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Write predicted velocity spans onto target items and return non-dummy spans."""
        real_velocity_parts: list[torch.Tensor] = []
        offset = 0
        length_iter = iter(decode_lengths)
        for group in target_groups:
            if not group:
                length = next(length_iter)
                offset += length
                continue
            for item in group:
                length = next(length_iter)
                span = velocity[offset : offset + length]
                offset += length
                item.value = span.to(device=self.device, dtype=self.dtype)
                if bagel_phase(item) == BAGEL_FLOW_HIDDEN:
                    item.meta[BAGEL_PHASE_KEY] = BAGEL_FLOW_VELOCITY
                real_velocity_parts.append(span)
        if offset != int(velocity.shape[0]):
            raise RuntimeError("BAGEL flow connector token count mismatch during velocity scatter.")
        return real_velocity_parts


class MeterMixin(MetricMeterMixin):
    """Per-module training meter for BAGEL's flow connector."""

    config: BagelFlowConnectorConfig

    def estimate_flops(self, seqlens: list[int]) -> float:
        # Only ``embed_latent`` stashes lengths. Per latent token it runs vae2llm
        # and the per-token timestep MLP (freq -> hidden -> hidden); the hidden x
        # hidden layer dominates. ``decode_velocity``'s llm2vae is folded in per
        # embedded token, which slightly over-counts edit-context tokens that are
        # never decoded (llm2vae is ~2% of the per-token cost).
        cfg = self.config
        hidden = int(cfg.hidden_size)
        latent = int(cfg.patch_latent_dim)
        freq = int(cfg.timestep_frequency_embedding_size)
        per_token_n = latent * hidden + freq * hidden + hidden * hidden + hidden * latent
        return 6 * per_token_n * sum(seqlens) / 1e12


class BagelFlowConnector(TrainingMixin, MeterMixin, BaseMixin, InferenceMixin, PretrainedOmniModule):
    config_class = BagelFlowConnectorConfig
    base_model_prefix = "bagel_flow_connector"
    main_input_name = "hidden_states"
    _no_split_modules: list[str] = []

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        # The flow connector projects latent tokens and timesteps; it does not execute attention.
        return attn_implementation

    def __init__(self, config: BagelFlowConnectorConfig) -> None:
        super().__init__(config)
        self.time_embedder = TimestepEmbedder(config.hidden_size, config.timestep_frequency_embedding_size)
        self.vae2llm = nn.Linear(config.patch_latent_dim, config.hidden_size)
        self.llm2vae = nn.Linear(config.hidden_size, config.patch_latent_dim)
        self.latent_pos_embed = PositionEmbedding(config.max_latent_size, config.hidden_size)
        self._generation_state = FlowGenerationState()
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, PositionEmbedding):
            module.reset_parameters()
            return
        if module is self.llm2vae:
            nn.init.constant_(module.weight, 0)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
            return
        super()._init_weights(module)

    @property
    def _vae2llm_device(self) -> torch.device:
        return _module_weight(self.vae2llm).device

    @property
    def _llm2vae_device(self) -> torch.device:
        return _module_weight(self.llm2vae).device

    @property
    def _pos_embed_device(self) -> torch.device:
        return self.latent_pos_embed.pos_embed.device

    @property
    def _time_embedder_device(self) -> torch.device:
        return _module_weight(self.time_embedder.mlp[0]).device

    def embed_latent(
        self,
        latents: torch.Tensor,
        position_ids: torch.LongTensor,
        timesteps: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Project patchified latents and add timestep and 2D sinusoidal position embeddings."""
        vae2llm_weight = _module_weight(self.vae2llm)
        latents = latents.to(device=vae2llm_weight.device, dtype=vae2llm_weight.dtype)
        position_ids = position_ids.to(device=self._pos_embed_device, dtype=torch.long).reshape(-1)
        timesteps = timesteps.to(device=self._time_embedder_device, dtype=torch.float32).reshape(-1)
        if position_ids.numel() != latents.shape[0]:
            raise ValueError("position_ids must have one value per latent token.")

        latent_embeds = self.vae2llm(latents)
        time_embeds = self.time_embedder(timesteps)
        pos_embeds = self.latent_pos_embed(position_ids)
        return {
            "latent_embeds": latent_embeds
            + time_embeds.to(device=latent_embeds.device, dtype=latent_embeds.dtype)
            + pos_embeds.to(device=latent_embeds.device, dtype=latent_embeds.dtype)
        }

    def decode_velocity(self, hidden_states: torch.Tensor) -> dict[str, torch.Tensor]:
        llm2vae_weight = _module_weight(self.llm2vae)
        hidden_states = hidden_states.to(device=llm2vae_weight.device, dtype=llm2vae_weight.dtype)
        return {"velocity": self.llm2vae(hidden_states)}


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        """Create sinusoidal timestep embeddings of width ``dim``."""
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        first_weight = _module_weight(self.mlp[0])
        return self.mlp(t_freq.to(device=first_weight.device, dtype=first_weight.dtype))


def slice_sp_token_inputs(method: str, **inputs: torch.Tensor) -> tuple[int, dict[str, torch.Tensor]]:
    """Pad and slice token-level ``inputs`` across the active Ulysses SP group."""
    ps = get_parallel_state()
    if ps.cp_size != 1:
        raise ValueError(f"BAGEL flow connector {method} supports Ulysses groups only; got cp_size={ps.cp_size}.")

    lengths = {name: int(tensor.shape[0]) for name, tensor in inputs.items()}
    if not lengths or next(iter(lengths.values())) == 0:
        raise ValueError(f"BAGEL flow connector {method} SP requires at least one token.")
    if len(set(lengths.values())) != 1:
        raise ValueError(f"BAGEL flow connector {method} SP inputs must have matching token lengths: {lengths}.")

    full_length = next(iter(lengths.values()))
    local_inputs = {
        name: slice_input_tensor(
            sp_pad(tensor, dim=0, pad_value=0),
            dim=0,
            padding=False,
            group=ps.sp_group,
        )
        for name, tensor in inputs.items()
    }
    return full_length, local_inputs


def gather_sp_token_output(method: str, output: torch.Tensor, full_length: int | None) -> torch.Tensor:
    """All-gather token-level ``output`` across the SP group and trim SP padding."""
    if full_length is None:
        raise RuntimeError(f"BAGEL flow connector {method} SP token length was not initialized.")
    output = gather_outputs(output, gather_dim=0, group=get_parallel_state().sp_group)
    return output.narrow(0, 0, full_length)


__all__ = [
    "BagelFlowConnector",
    "BagelFlowConnectorConfig",
    "InferenceMixin",
    "SIGNAL_IMAGE_COMPLETE",
    "select_vae_context_latent_items",
    "scatter_flow_latent_embeds",
]
