"""Qwen3-VL AR backbone (no wte / lm_head, with DeepStack injection)."""

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from veomni.distributed.parallel_state import get_parallel_state
from veomni.distributed.sequence_parallel import gather_outputs, slice_input_tensor, sp_pad
from veomni.models.transformers.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel
from veomni.utils.tensor_utils import naflatten, unflatten

from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem
from ...base.llm_packing import item_token_len, scatter_llm_hidden_states
from ...base.sp_shard import gather_sp_sharded_groups, modality_groups, sp_varlen_row, split_sp_sharded_tensor
from ...module_modeling_base import PretrainedOmniModule
from .configuration import Qwen3VLLlmConfig
from .packed import PackedTrainingMixin


def _cumsum(values: list[int]) -> list[int]:
    out: list[int] = []
    total = 0
    for v in values:
        total += v
        out.append(total)
    return out


def qwen3vl_vision_position_advance(grid_thw: torch.Tensor, merge: int) -> int:
    """How far M-RoPE positions move past one visual item.

    A video is a run of ``t`` single-frame grids (see
    :func:`qwen3vl_vision_position_ids`), and each frame advances positions by
    ``max(h, w) // merge``, so the item advances ``t`` times that.
    """
    t, h, w = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
    return t * (max(h, w) // merge)


def qwen3vl_vision_position_ids(start: int, grid_thw: torch.Tensor, merge: int) -> torch.Tensor:
    """3-row (t/h/w) M-RoPE positions for one visual item, mirroring HF ``get_rope_index``.

    Qwen3-VL separates video frames with timestamps, so HF splits a video's
    ``(T, H, W)`` grid into ``T`` single-frame grids *before* assigning
    positions: each frame restarts height/width and advances the running
    position by ``max(h, w) // merge``. Emitting the whole grid at once would
    share one temporal axis and one h/w range across all frames, which does not
    match the checkpoint's training distribution. An image is ``T == 1``, where
    both schemes coincide.
    """
    t, h, w = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
    gh, gw = h // merge, w // merge
    per_frame = gh * gw
    step = max(h, w) // merge
    # One single-frame grid per timestamp: its temporal coordinate is the frame's
    # own start position, and h/w restart there.
    frame_starts = [start + frame * step for frame in range(t)]
    temporal = torch.cat([torch.full((per_frame,), s) for s in frame_starts])
    height = torch.cat([torch.arange(gh).repeat_interleave(gw) + s for s in frame_starts])
    width = torch.cat([torch.arange(gw).repeat(gh) + s for s in frame_starts])
    return torch.stack([temporal, height, width], dim=0).long()


def collect_qwen3vl_dummy_deepstack(
    conversations: list[list[ConversationItem]],
    device: torch.device,
) -> Optional[List[torch.Tensor]]:
    """The dummy image placeholder's DeepStack rows, or ``None`` when there are none.

    A zero-row tensor is returned rather than ``None``: on a rank whose SP window
    misses the dummy entirely, the rows are empty but the tensor still carries the
    ViT's ``grad_fn``, and handing it on is what keeps the vision parameters in
    that rank's backward. ``None`` would drop them from the graph on some ranks
    only, and FSDP2 would then never issue its reduce-scatter there.
    """
    for sample in conversations:
        for item in sample:
            if item.is_dummy and item.type == "image" and "deepstack" in item.meta:
                return [d.to(device) for d in item.meta["deepstack"]]
    return None


def pack_sp_sharded_qwen3vl_conversations_for_forward(
    conversations: list[list[ConversationItem]],
    device: torch.device,
    spatial_merge_size: int,
) -> Optional[Dict[str, Any]]:
    """Pack a single-modality Qwen3-VL batch from shards, or ``None`` when one cannot.

    Every returned tensor except ``position_ids`` is **already this rank's
    window**: the embeds and the DeepStack features are the items' shards
    concatenated in carrier order and padded to the window width, and the visual
    mask is a run of ones over that width. That is sound only because the batch is
    single-modality, so whether a row is visual is a property of the batch rather
    than of its position — which is what lets the DeepStack rows line up 1:1 with
    token rows and drops the per-row ``visual_pos_masks.sum()`` bookkeeping the
    general packer needs.

    The result has the same keys (and the same ``None`` conventions) as
    :func:`pack_qwen3vl_conversations_for_forward`, so ``forward_pre`` normalizes
    both through ``_normalize_visual_inputs``. ``position_ids`` stays over the
    **full** row for the same reason: the caller pads and narrows it identically.
    """
    from ...base.llm_packing import item_token_len, item_value_2d
    from ...base.sp_shard import pad_sp_shard, single_modality_shard_batch, sp_local_len

    if not single_modality_shard_batch(conversations):
        return None
    ps = get_parallel_state()
    items = [item for sample in conversations for item in sample if not item.is_dummy]
    valid_len = sum(item_token_len(item) for item in items)
    local_len = sp_local_len(valid_len, ps.sp_size)
    values = [item_value_2d(item) for item in items]
    embeds = pad_sp_shard(torch.cat(values, dim=0).to(device), valid_len, ps.sp_size)
    position_ids, sample_seqlens = qwen3vl_position_ids(conversations, spatial_merge_size, device)

    # A single-modality batch makes "is this row visual?" a property of the batch,
    # so the mask is a constant run and the DeepStack rows line up 1:1 with the
    # window's token rows without tracking where the visual tokens landed.
    if items[0].type not in ("image", "video"):
        return {
            "inputs_embeds": embeds.unsqueeze(0),
            "position_ids": position_ids.unsqueeze(1),
            "visual_pos_masks": None,
            "deepstack_visual_embeds": collect_qwen3vl_dummy_deepstack(conversations, device),
            "sample_seqlens": sample_seqlens,
        }
    layers = len(items[0].meta["deepstack"])
    if layers == 0:
        # ``deepstack_visual_indexes: []`` (``disable_deepstack``): nothing to
        # inject, and handing the backbone a mask that promises layer features
        # would fail. Same ``None`` convention as the gathered packer.
        return {
            "inputs_embeds": embeds.unsqueeze(0),
            "position_ids": position_ids.unsqueeze(1),
            "visual_pos_masks": None,
            "deepstack_visual_embeds": None,
            "sample_seqlens": sample_seqlens,
        }
    return {
        "inputs_embeds": embeds.unsqueeze(0),
        "position_ids": position_ids.unsqueeze(1),
        "visual_pos_masks": torch.ones(1, local_len, dtype=torch.bool, device=device),
        "deepstack_visual_embeds": [
            pad_sp_shard(
                torch.cat([item.meta["deepstack"][i].to(device) for item in items], dim=0), valid_len, ps.sp_size
            )
            for i in range(layers)
        ],
        "sample_seqlens": sample_seqlens,
    }


def qwen3vl_position_ids(
    conversations: list[list[ConversationItem]],
    spatial_merge_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, list[int]]:
    """3-row M-RoPE over the full packed row, plus one length per sample.

    Positions are read from the unsharded per-item lengths and restart at zero
    for every sample, so this is the same tensor the gathered packer builds —
    the caller then pads and narrows it to this rank's window.
    """
    from ...base.llm_packing import item_token_len

    segments: list[torch.Tensor] = []
    sample_seqlens: list[int] = []
    for sample in conversations:
        current_pos = 0
        sample_len = 0
        for item in sample:
            if item.is_dummy:
                continue
            length = item_token_len(item)
            if item.type in ("image", "video"):
                grid_thw = item.meta["grid_thw"]
                segments.append(qwen3vl_vision_position_ids(current_pos, grid_thw, spatial_merge_size).to(device))
                current_pos += qwen3vl_vision_position_advance(grid_thw, spatial_merge_size)
            else:
                offsets = torch.arange(length, dtype=torch.long, device=device).view(1, -1).expand(3, -1)
                segments.append(offsets + current_pos)
                current_pos += length
            sample_len += length
        sample_seqlens.append(sample_len)
    return torch.cat(segments, dim=1), sample_seqlens


def pack_qwen3vl_conversations_for_forward(
    conversations: list[list[ConversationItem]],
    device: torch.device,
    spatial_merge_size: int,
) -> Dict[str, Any]:
    """Pack Qwen3-VL conversation embeds for backbone forward (training + inference)."""
    inputs_embeds_list: list[torch.Tensor] = []
    visual_pos_masks_list: list[torch.Tensor] = []
    deepstack_chunks: list[list[torch.Tensor]] = []

    for sample in conversations:
        for item in sample:
            if item.is_dummy:
                continue
            embeds = item.value.to(device)
            length = embeds.size(0)
            inputs_embeds_list.append(embeds)
            if item.type in ("image", "video"):
                visual_pos_masks_list.append(torch.ones(length, dtype=torch.bool, device=device))
                deepstack_chunks.append([d.to(device) for d in item.meta["deepstack"]])
            else:
                visual_pos_masks_list.append(torch.zeros(length, dtype=torch.bool, device=device))

    inputs_embeds, inputs_embeds_shape = naflatten(inputs_embeds_list)
    if inputs_embeds.dim() == 2:
        inputs_embeds = inputs_embeds.unsqueeze(0)
    position_ids, sample_lengths = qwen3vl_position_ids(conversations, spatial_merge_size, device)
    position_ids = position_ids.unsqueeze(1)
    visual_pos_masks = torch.cat(visual_pos_masks_list, dim=0).unsqueeze(0)

    if deepstack_chunks:
        num_layers = len(deepstack_chunks[0])
        deepstack_visual_embeds = [
            torch.cat([chunk[layer] for chunk in deepstack_chunks], dim=0) for layer in range(num_layers)
        ]
    else:
        deepstack_visual_embeds = collect_qwen3vl_dummy_deepstack(conversations, device)
        visual_pos_masks = None
    if not deepstack_visual_embeds:
        # ``deepstack_visual_indexes: []`` (``disable_deepstack``) leaves every
        # item's ``deepstack`` list empty, so there is nothing to inject and the
        # backbone must not receive a mask that promises layer features.
        deepstack_visual_embeds = None
        visual_pos_masks = None

    cu_seq_lens = torch.tensor([0, *_cumsum(sample_lengths)], dtype=torch.int32, device=device)
    max_length = max(sample_lengths) if sample_lengths else 0

    return {
        "inputs_embeds": inputs_embeds,
        "position_ids": position_ids,
        "visual_pos_masks": visual_pos_masks,
        "deepstack_visual_embeds": deepstack_visual_embeds,
        "cu_seq_lens": cu_seq_lens,
        "max_length": max_length,
        "inputs_embeds_shape": inputs_embeds_shape,
    }


class InferenceMixin:
    """FSM ``generate`` (with M-RoPE + DeepStack) — HF ``GenerationMixin`` analog.

    Listed *before* :class:`~...module_modeling_base.PretrainedOmniModule` in
    :class:`Qwen3VLLlm`'s bases: ``PretrainedOmniModule`` ships no-op
    ``reset_local_inference_state`` / ``reset_global_inference_state`` defaults
    (kept as a safety net for modules that don't need real inference state),
    and MRO resolves left-to-right — put second, those no-ops would shadow the
    real implementations below.
    """

    def reset_local_inference_state(self) -> None:
        return

    def reset_global_inference_state(self) -> None:
        self.reset_local_inference_state()
        self._past_key_values = None
        self._next_position = 0

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if get_parallel_state().sp_size > 1:
            raise ValueError(
                "Qwen3VLLlm.generate feeds the full prompt to the backbone, which conflicts with "
                "Ulysses sequence parallelism (attention expects this rank's shard); run inference "
                "with sp_size=1."
            )
        if self._past_key_values is None:
            packed = pack_qwen3vl_conversations_for_forward([conversation_list], self.device, self._spatial_merge_size)
            position_ids = packed["position_ids"]
            outputs = self.forward(
                inputs_embeds=packed["inputs_embeds"],
                attention_mask=None,
                position_ids=position_ids,
                visual_pos_masks=packed["visual_pos_masks"],
                deepstack_visual_embeds=packed["deepstack_visual_embeds"],
                past_key_values=self._past_key_values,
                cu_seq_lens_q=packed["cu_seq_lens"],
                cu_seq_lens_k=packed["cu_seq_lens"],
                max_length_q=packed["max_length"],
                max_length_k=packed["max_length"],
                use_cache=True,
            )
            self._past_key_values = outputs["past_key_values"]
            self._next_position = int(position_ids.max()) + 1
            conversation_list.append(
                ConversationItem(
                    type="output",
                    value=self._tail_hidden_from_forward(outputs["hidden_states"]),
                    role="assistant",
                )
            )
            return {"conversation_list": conversation_list}

        tail_part = conversation_list[-1]
        assert tail_part.type == "output"
        inputs_embeds = tail_part.value[-1:].to(self.device).unsqueeze(0)
        position_ids = torch.full((3, 1, 1), self._next_position, dtype=torch.long, device=self.device)
        outputs = self.forward(
            inputs_embeds=inputs_embeds,
            attention_mask=None,
            position_ids=position_ids,
            past_key_values=self._past_key_values,
            use_cache=True,
        )
        self._past_key_values = outputs["past_key_values"]
        self._next_position += 1
        conversation_list.append(
            ConversationItem(
                type="output",
                value=self._tail_hidden_from_forward(outputs["hidden_states"]),
                role="assistant",
            )
        )
        return {"conversation_list": conversation_list}

    @staticmethod
    def _tail_hidden_from_forward(hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
            hidden_states = hidden_states.squeeze(0)
            return hidden_states[-1:].contiguous()
        return hidden_states[:, -1:, :].contiguous()


class Qwen3VLLlm(
    BaseMixin, PackedTrainingMixin, TrainingModuleMixin, MetricMeterMixin, InferenceMixin, PretrainedOmniModule
):
    """Qwen3-VL text backbone (no wte, no lm_head).

    Token / image embeds are produced by the sibling ``qwen3vl_text_encoder`` /
    ``qwen3vl_vision`` modules and live on ``conversation_list`` items.
    :meth:`pre_forward` concatenates them per sample, rebuilds M-RoPE position
    ids, and threads the per-layer DeepStack features into the text model.
    """

    config_class = Qwen3VLLlmConfig
    base_model_prefix = "qwen3vl_llm"
    # Hidden states are a plain per-item concatenation of the carrier, so
    # ``forward_post`` can write this rank's slice back item by item.
    supports_sp_sharded_handoff = True
    main_input_name = "inputs_embeds"
    _no_split_modules = ["Qwen3VLTextDecoderLayer"]
    supports_gradient_checkpointing = True
    # This wrapper owns no attention — `self.language_model` does, and it supports
    # both SDPA and eager. Without this the base `_supports_sdpa = False` rejects
    # `sdpa` / `veomni_sdpa` at construction.
    _supports_sdpa = True

    def __init__(self, config: Qwen3VLLlmConfig):
        super().__init__(config)
        self.config = config
        self.language_model = Qwen3VLTextModel._from_config(self.config.text_config)
        self.language_model.set_input_embeddings(nn.Identity())
        self._past_key_values: Any = None
        self._next_position: int = 0
        self.post_init()

    @property
    def _spatial_merge_size(self) -> int:
        return self.config.spatial_merge_size

    def forward(  # type: ignore[override]
        self,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[List[torch.Tensor]] = None,
        past_key_values=None,
        use_cache: Optional[bool] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **kwargs,
        )
        return {
            "hidden_states": outputs.last_hidden_state,
            "past_key_values": outputs.past_key_values,
        }


class TrainingMixin(TrainingModuleMixin):
    """Graph hooks for the Qwen3-VL AR backbone (training path).

    Packs every non-dummy ``conversation_list`` item's embedding segment into one
    bs=1 varlen sequence, rebuilds 3-row M-RoPE position ids (text runs +
    per-image grid positions), marks image positions for DeepStack, and threads
    the per-layer DeepStack features into ``Qwen3VLTextModel``.
    """

    config: Qwen3VLLlmConfig
    device: torch.device
    training: bool

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Optional[list[list[ConversationItem]]] = None
        self._pack_inputs_embeds_shape: Optional[torch.Tensor] = None
        # Active sample's pre-pad packed length. Under SP the output-gather hook
        # (``forward_sp_post``) narrows the all-gathered (padded) output back to it.
        self._sp_own_len: Optional[int] = None

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ps = get_parallel_state()
        if ps.sp_size > 1 and ps.skip_sp_gather_between_modules:
            packed = pack_sp_sharded_qwen3vl_conversations_for_forward(
                conversation_list, self.device, self._spatial_merge_size
            )
            if packed is not None:
                local_embeds, visual_pos_masks, deepstack_visual_embeds = self._normalize_visual_inputs(
                    packed["inputs_embeds"], packed["visual_pos_masks"], packed["deepstack_visual_embeds"]
                )
                self._conversation_carrier = conversation_list
                self._pack_inputs_embeds_shape = None
                valid_len = sum(packed["sample_seqlens"])
                self._sp_own_len = valid_len
                self.metric_meter_set_seqlens("forward", packed["sample_seqlens"])
                if self.training and ps.fsdp_enabled:
                    local_embeds = _fold_fsdp_dummy_anchors(local_embeds, conversation_list)
                _, pids, (cu_q, cu_k, max_q, max_k) = sp_varlen_row(
                    packed["position_ids"],
                    None,
                    valid_len,
                    pos_dim=2,
                    group=ps.sp_group,
                    sample_seqlens=packed["sample_seqlens"],
                )
                return dict(
                    inputs_embeds=local_embeds,
                    position_ids=pids,
                    visual_pos_masks=visual_pos_masks,
                    deepstack_visual_embeds=deepstack_visual_embeds,
                    cu_seq_lens_q=cu_q,
                    cu_seq_lens_k=cu_k,
                    max_length_q=max_q,
                    max_length_k=max_k,
                )
            gather_sp_sharded_groups(modality_groups(conversation_list), ps.sp_group, meta_list_keys=("deepstack",))

        packed = pack_qwen3vl_conversations_for_forward(conversation_list, self.device, self._spatial_merge_size)
        inputs_embeds = packed["inputs_embeds"]

        # Metering: one length per sample, from the packer's `cu_seq_lens`, so
        # `estimate_flops` squares each sample instead of the batch total and
        # `OmniEnvironMeter` can align the list with `ds_idx`. Stashed BEFORE the
        # SP slice below so the count does not depend on `sp_size`.
        cu = packed["cu_seq_lens"].reshape(-1)
        self.metric_meter_set_seqlens("forward", [int(s) for s in (cu[1:] - cu[:-1]).tolist()])

        if self.training and get_parallel_state().fsdp_enabled:
            inputs_embeds = _fold_fsdp_dummy_anchors(inputs_embeds, conversation_list)

        self._conversation_carrier = conversation_list
        self._pack_inputs_embeds_shape = packed["inputs_embeds_shape"]

        # Normalize the visual side to always-real tensors: the SP input-slice branch
        # below slices ``visual_pos_masks`` and indexes the per-layer DeepStack embeds,
        # so they must be real tensors (not Python ``None`` / lists) on every rank. So
        # ``visual_pos_masks`` becomes a real (possibly all-False) bool tensor and the
        # per-layer DeepStack embeds become one stacked ``(num_layers, N, D)`` tensor
        # (the generated modeling indexes it per layer exactly like the list). The old
        # cross-rank reconciliation (all_gather_object cu_seqlens, MAX-reduce
        # has_visual) is gone — each sample is self-describing.
        inputs_embeds, visual_pos_masks, deepstack_visual_embeds = self._normalize_visual_inputs(
            inputs_embeds, packed["visual_pos_masks"], packed["deepstack_visual_embeds"]
        )

        if get_parallel_state().sp_size > 1:
            # SP input-slice: slice the (replicated) packed sample to this rank's
            # Ulysses shard, including the M-RoPE positions and DeepStack rows. Every
            # SP rank holds the active sample's exact ``forward_pre`` output (the
            # dataloader replicates each shard). Pad the sample to a multiple of
            # ``sp_size``, extend the full-sample varlen ``cu_seqlens`` with the pad
            # tail (the attention all-to-all reconstructs the full sequence before the
            # kernel), then hand this rank only its ``1/sp_size`` chunk of embeds
            # (dim 1), 3-row positions (dim 2) and ``visual_pos_masks`` (dim 1). The
            # DeepStack embeds are indexed by visual position, so slice out exactly
            # the rows whose visual tokens fall in this rank's chunk (``n_before``
            # skipped + ``k_local`` kept). ``forward_post`` all-gathers the output.
            ps = get_parallel_state()
            group, sp_size, sp_rank = ps.sp_group, ps.sp_size, ps.sp_rank

            self._sp_own_len = inputs_embeds.size(1)
            cu = packed["cu_seq_lens"]
            max_length = int((cu[1:] - cu[:-1]).max().item()) if cu.numel() > 1 else 0

            embeds = sp_pad(inputs_embeds, dim=1, pad_value=0)
            pids = sp_pad(packed["position_ids"], dim=2, pad_value=0)
            mask = sp_pad(visual_pos_masks, dim=1, pad_value=0)
            padded_len = embeds.size(1)
            pad_len = padded_len - self._sp_own_len
            if pad_len > 0:
                tail = torch.tensor([padded_len], dtype=cu.dtype, device=cu.device)
                cu = torch.cat([cu, tail], dim=0)
                max_length = max(max_length, pad_len)

            unit = padded_len // sp_size
            n_before = int(mask[:, : unit * sp_rank].sum().item())
            embeds = slice_input_tensor(embeds, dim=1, padding=False, group=group)
            pids = slice_input_tensor(pids, dim=2, padding=False, group=group)
            mask = slice_input_tensor(mask, dim=1, padding=False, group=group)
            if deepstack_visual_embeds is not None:
                k_local = int(mask.sum().item())
                deepstack_visual_embeds = deepstack_visual_embeds[:, n_before : n_before + k_local, :]

            return dict(
                inputs_embeds=embeds,
                position_ids=pids,
                visual_pos_masks=mask,
                deepstack_visual_embeds=deepstack_visual_embeds,
                cu_seq_lens_q=cu,
                cu_seq_lens_k=cu,
                max_length_q=max_length,
                max_length_k=max_length,
            )

        return dict(
            inputs_embeds=inputs_embeds,
            position_ids=packed["position_ids"],
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            cu_seq_lens_q=packed["cu_seq_lens"],
            cu_seq_lens_k=packed["cu_seq_lens"],
            max_length_q=packed["max_length"],
            max_length_k=packed["max_length"],
            **kwargs,
        )

    def _normalize_visual_inputs(
        self,
        inputs_embeds: torch.Tensor,
        visual_pos_masks: Optional[torch.Tensor],
        deepstack_visual_embeds: Optional[List[torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Turn the packed visual side into always-real tensors (see ``forward_pre``).

        Real visuals: stack the per-layer DeepStack embeds into ``(num_layers, N, D)``.
        All-text sample: return an all-False mask + an EMPTY ``(num_layers, 0, D)``
        deepstack, and fold the dummy DeepStack anchor into ``inputs_embeds`` so the
        vision mergers that produced it still get (zero) gradient. This replaces the
        modeling's ``visual_pos_masks=None`` anchor path, which we can no longer use
        because the SP input-slice needs a real mask on every rank.
        """
        if visual_pos_masks is not None:
            return inputs_embeds, visual_pos_masks, torch.stack(deepstack_visual_embeds, dim=0)

        mask = torch.zeros(1, inputs_embeds.size(1), dtype=torch.bool, device=self.device)
        if not deepstack_visual_embeds:
            # No DeepStack layers to anchor (e.g. text-only run without vision).
            return inputs_embeds, mask, None
        num_layers = len(deepstack_visual_embeds)
        hidden_dim = deepstack_visual_embeds[0].size(-1)
        # ``sum``, not ``mean``: on a rank whose SP window misses the dummy the
        # DeepStack rows are empty, and ``mean`` of that is NaN (0.0 * NaN is
        # still NaN). ``sum`` of no rows is 0.0 and keeps the ``grad_fn``, so the
        # vision parameters stay in this rank's backward.
        anchor = sum(layer.float().sum() for layer in deepstack_visual_embeds) * 0.0
        inputs_embeds = inputs_embeds + anchor.to(inputs_embeds.dtype)
        empty_deepstack = inputs_embeds.new_zeros(num_layers, 0, hidden_dim)
        return inputs_embeds, mask, empty_deepstack

    @post_forward("forward")
    def forward_post(self, **outputs: Any) -> Dict[str, Any]:
        hidden_states = outputs.get("hidden_states")
        ps = get_parallel_state()
        conversation = self._conversation_carrier
        pack_shape = self._pack_inputs_embeds_shape
        # The switch governs this boundary, not the path ``forward_pre`` took: a
        # batch that had to gather its modalities still hands a shard on, because
        # the consumer decides whether it wants full spans. Lengths come from
        # ``meta`` — the output is a window, so its row count cannot tell the
        # segments apart.
        item_lengths = (
            [item_token_len(item) for sample in conversation for item in sample if not item.is_dummy]
            if ps.sp_size > 1 and ps.skip_sp_gather_between_modules
            else None
        )
        self._conversation_carrier = None
        self._pack_inputs_embeds_shape = None

        if ps.sp_size > 1:
            if item_lengths is not None:
                self._sp_own_len = None
                if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
                    hidden_states = hidden_states.squeeze(0)
                scatter_llm_hidden_states(
                    conversation,
                    split_sp_sharded_tensor(hidden_states, item_lengths, ps.sp_rank, ps.sp_size),
                )
                return {"conversation_list": conversation}
            # SP output-gather: all-gather Ulysses shards back to the full sequence
            # (autograd-aware; backward sums grads across the SP group), then strip
            # the SP pad tail so the packed length matches its carrier below.
            hidden_states = gather_outputs(hidden_states, gather_dim=1, group=ps.sp_group)
            hidden_states = hidden_states.narrow(1, 0, self._sp_own_len)
            self._sp_own_len = None

        if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
            hidden_states = hidden_states.squeeze(0)
        scatter_llm_hidden_states(conversation, unflatten(hidden_states, pack_shape))
        return {"conversation_list": conversation}


class LlmMeterMixin(MetricMeterMixin):
    """Per-module training meter for the Qwen3-VL backbone (decoder layers only).

    Mirrors the Qwen3 meter: this module owns no wte / lm_head (the text encoder
    does), so no vocabulary projection is counted.
    """

    config: Qwen3VLLlmConfig

    def estimate_flops(self, seqlens: List[int]) -> float:
        cfg = self.config.text_config
        hidden = cfg.hidden_size
        num_layers = cfg.num_hidden_layers
        num_heads = cfg.num_attention_heads
        num_kv_heads = cfg.num_key_value_heads
        head_dim = getattr(cfg, "head_dim", hidden // num_heads)

        mlp_n = hidden * cfg.intermediate_size * 3
        attn_linear_n = hidden * (num_heads * head_dim * 2 + num_kv_heads * head_dim * 2)
        dense_n = (mlp_n + attn_linear_n) * num_layers

        tokens = sum(seqlens)
        seqlen_sq = sum(s * s for s in seqlens)
        dense_flops = 6 * dense_n * tokens
        attn_flops = 12 * seqlen_sq * head_dim * num_heads * num_layers
        return (dense_flops + attn_flops) / 1e12


def _fold_fsdp_dummy_anchors(
    inputs_embeds: torch.Tensor,
    conversations: list[list[ConversationItem]],
) -> torch.Tensor:
    for sample in conversations:
        for part in sample:
            if not part.is_dummy:
                continue
            if not isinstance(part.value, torch.Tensor):
                continue
            # ``sum``, not ``mean``: a dummy whose rows all fell outside this rank's
            # SP window is 0 rows, and ``mean`` of that is NaN — and a NaN times
            # 0.0 is still NaN. ``sum`` also keeps the anchor on every rank, which
            # is the whole point: it is what keeps the vision parameters in each
            # rank's backward (FSDP2 has no unused-parameter pass, so a rank that
            # skipped the anchor would simply not issue its reduce-scatter).
            fake = part.value.sum().to(device=inputs_embeds.device, dtype=inputs_embeds.dtype) * 0.0
            inputs_embeds = inputs_embeds + fake
    return inputs_embeds
