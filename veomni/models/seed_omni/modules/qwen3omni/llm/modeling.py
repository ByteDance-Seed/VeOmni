"""Qwen3-Omni thinker AR backbone (no wte / lm_head, with DeepStack injection)."""

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.distributed.tensor.placement_types import Shard

from veomni.distributed.parallel_state import get_parallel_state
from veomni.distributed.sequence_parallel import gather_outputs, slice_input_tensor, sp_pad
from veomni.models.loss_utils import load_balancing_loss
from veomni.models.transformers.qwen3_omni_moe.checkpoint_tensor_converter import (
    Qwen3OmniMoeCheckpointTensorConverter,
    convert_qwen3_omni_moe_fqn_to_index_mapping,
)
from veomni.models.transformers.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeThinkerTextModel,
)
from veomni.ops import VeomniOp
from veomni.utils.tensor_utils import naflatten, unflatten

from ......distributed.parallel_plan import ParallelPlan
from ....mixins.base_mixin import BaseMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem, iter_desired_items
from ...base.llm_packing import item_token_len
from ...base.sp_shard import gather_sp_sharded_groups, pad_sp_shard, split_sp_sharded_tensor
from ...module_modeling_base import PretrainedOmniModule
from ..carrier import is_thinker_input, scatter_hidden_states
from .configuration import Qwen3OmniLlmConfig


# Where the training path leaves the two traces the talker consumes, one entry
# per non-dummy carrier item. Inference cannot use the carrier for this (see
# ``flush_thinker_states``) but training can: it is a single forward over the
# whole packed sequence, so the same per-item split that returns hidden states
# to ``item.value`` returns these to ``item.meta``.
THINKER_EMBED = "thinker_embed"
THINKER_HIDDEN = "thinker_hidden"


def _cumsum(values: list[int]) -> list[int]:
    out: list[int] = []
    total = 0
    for v in values:
        total += v
        out.append(total)
    return out


def qwen3omni_vision_position_ids(
    start: int,
    grid_thw: torch.Tensor,
    merge: int,
    *,
    position_id_per_seconds: int = 13,
    second_per_grid: float = 1.0,
) -> torch.Tensor:
    """3-row (t/h/w) TMRoPE positions for one image or video clip.

    Mirrors ``Qwen3OmniMoePreTrainedModelForConditionalGeneration.get_llm_pos_ids_for_vision``.
    The temporal row is scaled to *seconds* (``second_per_grid *
    position_id_per_seconds``) rather than frame index, which is what lets an
    audio track share a timeline with video. For a still image the caller passes
    ``second_per_grid=1.0``, matching upstream's ``t_index = arange(grid_t) * 1 *
    position_id_per_seconds``.

    Returns a **float** tensor: ``second_per_grid`` is ``temporal_patch_size /
    fps`` and is rarely an integral number of position units, so rounding the
    temporal row here would shift every position after the clip.
    """
    t, h, w = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
    gh, gw = h // merge, w // merge
    t_index = torch.arange(t, dtype=torch.float) * float(second_per_grid) * position_id_per_seconds
    temporal = t_index.repeat_interleave(gh * gw)
    height = torch.arange(gh, dtype=torch.float).repeat_interleave(gw).repeat(t)
    width = torch.arange(gw, dtype=torch.float).repeat(gh * t)
    return torch.stack([temporal, height, width], dim=0) + start


def _second_per_grid(item: ConversationItem) -> float:
    """Seconds covered by one temporal grid step of a vision item.

    A still image is one instant, so upstream uses 1.0 for it. A video clip's
    value depends on the sampling rate (``temporal_patch_size / fps``) and only
    the vision preprocessor knows it, so a video that arrives without it is a
    bug rather than something to default: guessing 1.0 would place the clip on a
    wrong timeline and, worse, shift every position after it.
    """
    if item.type == "image":
        return float(item.meta.get("second_per_grid", 1.0))
    second_per_grid = item.meta.get("second_per_grid")
    if second_per_grid is None:
        raise ValueError(
            "qwen3omni_llm: video item is missing meta['second_per_grid'] (temporal_patch_size / fps). "
            "The vision preprocessor must set it — TMRoPE's temporal row is in seconds, not frame index."
        )
    return float(second_per_grid)


def collect_qwen3omni_dummy_deepstack(
    conversations: list[list[ConversationItem]],
    device: torch.device,
) -> Optional[List[torch.Tensor]]:
    for sample in conversations:
        for item in sample:
            if item.is_dummy and item.type in ("image", "video") and "deepstack" in item.meta:
                return [d.to(device) for d in item.meta["deepstack"]]
    return None


def pack_qwen3omni_conversations_for_forward(
    conversations: list[list[ConversationItem]],
    device: torch.device,
    spatial_merge_size: int,
    position_id_per_seconds: int = 13,
    *,
    sharded: bool = False,
) -> Dict[str, Any]:
    """Pack Qwen3-Omni conversation embeds for backbone forward (training + inference).

    Position ids follow upstream ``get_rope_index``: every segment starts at
    ``previous_segment.max() + 1``. Text and standalone-audio segments get plain
    ``arange`` on all three rows (TMRoPE degenerates to 1-D there); only vision
    segments spread across t/h/w. They are float, like upstream's — see
    :func:`qwen3omni_vision_position_ids`.

    ``sharded`` reads the batch after a ``skip_sp_gather_between_modules``
    handoff: each ``item.value`` then holds only this rank's window, so lengths
    and positions must come from ``meta`` (:func:`item_token_len`) rather than
    from the value's row count. The returned ``position_ids`` /
    ``visual_pos_masks`` / ``deepstack`` are still over the **full** row — the
    caller pads and slices them — and ``inputs_embeds_shape`` holds the window
    row counts the hidden-state scatter needs.
    """
    from ...base.llm_packing import item_token_len

    inputs_embeds_list: list[torch.Tensor] = []
    position_ids_list: list[torch.Tensor] = []
    visual_pos_masks_list: list[torch.Tensor] = []
    sample_lengths: list[int] = []
    deepstack_chunks: list[list[torch.Tensor]] = []
    for sample in conversations:
        sample_len = 0
        current_pos = 0.0
        for item in sample:
            # Assistant audio is the talker's label; the thinker never reads it.
            if not is_thinker_input(item):
                continue
            embeds = item.value.to(device)
            length = item_token_len(item) if sharded else embeds.size(0)
            if length == 0:
                # An empty segment carries no position and would break the
                # ``seg_pos.max()`` cursor below. It is kept in the packed
                # sequence as a zero-row entry rather than dropped, because the
                # hidden-state scatter pairs rows to items by position: dropping
                # it here while ``scatter_llm_hidden_states`` visits every
                # backbone-input item would hand this row's slice to the empty
                # item and raise ``StopIteration`` on the next — after the
                # carrier had already been partly overwritten.
                #
                # ``embeds`` is already ``(0, H)``: every backbone-input producer
                # emits a 2-D ``(rows, hidden)`` row, and an empty one keeps its
                # hidden width (a text row is embedded to `(0, hidden)`, a clip to
                # `(0, num_mel_bins)` patches). So there is no width to recover
                # here — only the row to keep, so packing and the hidden-state
                # scatter visit the same segments.
                inputs_embeds_list.append(embeds)
                position_ids_list.append(torch.zeros(3, 0, dtype=torch.float, device=device))
                visual_pos_masks_list.append(torch.zeros(0, dtype=torch.bool, device=device))
                if item.type in ("image", "video") and "deepstack" in item.meta:
                    deepstack_chunks.append([d.to(device)[:0] for d in item.meta["deepstack"]])
                continue
            inputs_embeds_list.append(embeds)
            is_visual = item.type in ("image", "video")
            if is_visual:
                seg_pos = qwen3omni_vision_position_ids(
                    current_pos,
                    item.meta["grid_thw"],
                    spatial_merge_size,
                    position_id_per_seconds=position_id_per_seconds,
                    second_per_grid=_second_per_grid(item),
                ).to(device)
                visual_pos_masks_list.append(torch.ones(length, dtype=torch.bool, device=device))
                deepstack_chunks.append([d.to(device) for d in item.meta["deepstack"]])
            else:
                seg_pos = (
                    torch.arange(length, dtype=torch.float, device=device).view(1, -1).expand(3, -1) + current_pos
                )
                visual_pos_masks_list.append(torch.zeros(length, dtype=torch.bool, device=device))
            current_pos = float(seg_pos.max()) + 1.0
            position_ids_list.append(seg_pos)
            sample_len += length
        sample_lengths.append(sample_len)

    inputs_embeds, inputs_embeds_shape = naflatten(inputs_embeds_list)
    if inputs_embeds.dim() == 2:
        inputs_embeds = inputs_embeds.unsqueeze(0)
    if sharded:
        # ``naflatten`` reported the *window* row counts, which is what the
        # hidden-state scatter needs. The sequence metadata below is over the full
        # row, so the batch shape is restated in full lengths.
        inputs_embeds_shape = torch.tensor(
            [[int(item_token_len(item))] for sample in conversations for item in sample if is_thinker_input(item)],
            dtype=torch.long,
            device="cpu",
        )
    position_ids = torch.cat(position_ids_list, dim=1).unsqueeze(1)
    visual_pos_masks = torch.cat(visual_pos_masks_list, dim=0).unsqueeze(0)

    if deepstack_chunks:
        num_layers = len(deepstack_chunks[0])
        deepstack_visual_embeds = [
            torch.cat([chunk[layer] for chunk in deepstack_chunks], dim=0) for layer in range(num_layers)
        ]
    else:
        deepstack_visual_embeds = collect_qwen3omni_dummy_deepstack(conversations, device)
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
    """FSM ``generate`` (with TMRoPE + DeepStack) — HF ``GenerationMixin`` analog.

    Listed *before* :class:`~...module_modeling_base.PretrainedOmniModule` in
    :class:`Qwen3OmniLlm`'s bases: ``PretrainedOmniModule`` ships no-op
    ``reset_local_inference_state`` / ``reset_global_inference_state`` defaults,
    and MRO resolves left-to-right — put second, those no-ops would shadow the
    real implementations below.

    Each step appends the tail hidden state as an ``output`` item. The talker
    consumes those same hidden states later in the graph, so they must stay on
    the carrier rather than be reduced to token ids here.
    """

    def reset_local_inference_state(self) -> None:
        return

    def reset_global_inference_state(self) -> None:
        self.reset_local_inference_state()
        self._past_key_values = None
        self._next_position = 0.0
        self._thinker_embed_cache = []
        self._accept_hidden_cache = []

    def flush_thinker_states(self, **kwargs: Any) -> Dict[str, torch.Tensor]:
        """Hand the talker the two thinker traces it consumes, then clear them.

        Reached as its own generation-graph node (the FSM splats ``ctx`` into
        node methods, hence ``**kwargs``), so the returned keys land in ``ctx``
        and the talker node picks them up by parameter name. A node rather than
        a sibling-module call because only the graph knows when the thinking
        phase has ended — the backbone itself never sees the ``text_done``
        signal that the text encoder raises.

        Upstream builds these by concatenating ``hidden_states[0]`` and
        ``hidden_states[accept_hidden_layer]`` across every thinker generation
        step (``Qwen3OmniMoeForConditionalGeneration.generate``). The FSM sees
        the same steps one at a time, so the backbone accumulates them here
        instead — the carrier cannot, because ``maybe_merge_outputs`` merges only
        item values and would drop per-step metadata.

        Returns ``(1, T, D)`` tensors covering the prompt plus every generated
        token except the last (the final token's embedding is never fed back, so
        it has no step of its own — matching upstream, where ``thinker_embed`` is
        one shorter than ``sequences``).
        """
        if not self._thinker_embed_cache or not self._accept_hidden_cache:
            raise RuntimeError(
                "qwen3omni_llm: flush_thinker_states called with an empty cache. "
                "Set collect_thinker_states=True and run thinker generation before flushing."
            )
        states = {
            "thinker_embed": torch.cat(self._thinker_embed_cache, dim=1),
            "thinker_hidden": torch.cat(self._accept_hidden_cache, dim=1),
        }
        self._thinker_embed_cache = []
        self._accept_hidden_cache = []
        return states

    def _cache_thinker_states(self, inputs_embeds: torch.Tensor, all_hidden_states: Any) -> None:
        accept = all_hidden_states[self.config.accept_hidden_layer]
        self._thinker_embed_cache.append(inputs_embeds.detach())
        self._accept_hidden_cache.append(accept.detach())

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        # ``forward_pre`` slices the packed sample to this rank's Ulysses shard;
        # ``generate`` has no such hook, so under sequence parallelism the
        # Ulysses exchange would rebuild the full sequence from a prompt every
        # rank already holds (4 rows in, 8 out) while ``cu_seq_lens`` still
        # described the original — a wrong answer rather than a crash. The shared
        # ``SimpleArGenerationMixin`` refuses this the same way.
        if get_parallel_state().sp_size > 1:
            raise ValueError(
                "qwen3omni_llm.generate feeds the full prompt to the backbone, which conflicts with Ulysses "
                "sequence parallelism (attention expects this rank's shard). Run inference with sp_size=1."
            )
        if self._past_key_values is None:
            packed = pack_qwen3omni_conversations_for_forward(
                [conversation_list],
                self.device,
                self._spatial_merge_size,
                self.config.position_id_per_seconds,
            )
            position_ids = packed["position_ids"]
            collect = self.config.collect_thinker_states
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
                output_hidden_states=collect,
            )
            if collect:
                self._cache_thinker_states(packed["inputs_embeds"], outputs["all_hidden_states"])
            self._past_key_values = outputs["past_key_values"]
            self._next_position = float(position_ids.max()) + 1.0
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
        position_ids = torch.full((3, 1, 1), self._next_position, dtype=torch.float, device=self.device)
        collect = self.config.collect_thinker_states
        outputs = self.forward(
            inputs_embeds=inputs_embeds,
            attention_mask=None,
            position_ids=position_ids,
            past_key_values=self._past_key_values,
            use_cache=True,
            output_hidden_states=collect,
        )
        if collect:
            self._cache_thinker_states(inputs_embeds, outputs["all_hidden_states"])
        self._past_key_values = outputs["past_key_values"]
        self._next_position += 1.0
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


class TrainingMixin(TrainingModuleMixin):
    """Graph hooks for the Qwen3-Omni thinker backbone (training path).

    Packs every backbone-input ``conversation_list`` item's embedding segment into
    one bs=1 varlen sequence, rebuilds 3-row TMRoPE position ids (text / audio runs +
    per-image grid positions), marks visual positions for DeepStack, and threads
    the per-layer DeepStack features into the thinker text model.
    """

    config: Qwen3OmniLlmConfig
    device: torch.device
    training: bool

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Optional[list[list[ConversationItem]]] = None
        self._pack_inputs_embeds_shape: Optional[torch.Tensor] = None
        # Active sample's pre-pad packed length. Under SP the output-gather hook
        # narrows the all-gathered (padded) output back to it.
        self._sp_own_len: Optional[int] = None
        # Pre-slice row count for the router-logits gather (see
        # ``_full_sequence_router_logits``).
        self._sp_router_own_len: Optional[int] = None

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ps = get_parallel_state()
        sharded = ps.sp_size > 1 and ps.skip_sp_gather_between_modules
        if sharded and not _qwen3omni_single_modality_shard_batch(conversation_list):
            # Mixed producers: each one sliced only the subsequence *it* wrote
            # (text in carrier order, images+videos in ViT order, user audio in
            # audio-tower order), so concatenating their windows does not
            # reconstruct this rank's window over the packed row. Gather each
            # producer back to full length and let the ordinary packer slice the
            # reassembled row below.
            gather_sp_sharded_groups(
                _qwen3omni_modality_groups(conversation_list),
                ps.sp_group,
                meta_list_keys=("deepstack",),
            )
            sharded = False
        # ``sharded`` here means only "the values on the carrier are windows, so
        # lengths must come from ``meta``". It is deliberately *not* what decides
        # the output shape: the switch is run-wide, so this module owes the next
        # one a window whatever path its own input took — see ``forward_post``.
        # ``sharded`` means the producers handed this rank their windows, so the
        # packed embeds are already this rank's row and the lengths/positions come
        # from ``meta``. Everything else is the same packer.
        packed = pack_qwen3omni_conversations_for_forward(
            conversation_list,
            self.device,
            self._spatial_merge_size,
            self.config.position_id_per_seconds,
            sharded=sharded,
        )
        inputs_embeds = packed["inputs_embeds"]

        if self.training and get_parallel_state().fsdp_enabled:
            inputs_embeds = _fold_fsdp_dummy_anchors(inputs_embeds, conversation_list)

        self._conversation_carrier = conversation_list
        self._pack_inputs_embeds_shape = packed["inputs_embeds_shape"]

        # The packed row's length, independent of whether the values arrived
        # already sliced: the mask and the DeepStack schedule below are always
        # expressed over the full row and narrowed once by the SP slice.
        #
        # ``is_thinker_input``, not merely "not dummy": the assistant's speech is a
        # talker label that never enters this backbone, and the packer skips it.
        # Counting it here sized the mask by the waveform's sample count, which in
        # the talker and joint graphs is thousands of rows against a few dozen real
        # ones — the DeepStack indexing then ran off the end.
        full_len = sum(
            item_token_len(item) for sample in conversation_list for item in sample if is_thinker_input(item)
        )

        # Normalize the visual side to always-real tensors: the SP input-slice branch
        # below slices ``visual_pos_masks`` and indexes the per-layer DeepStack embeds,
        # so they must be real tensors (not ``None`` / lists) on every rank.
        inputs_embeds, visual_pos_masks, deepstack_visual_embeds = self._normalize_visual_inputs(
            inputs_embeds,
            packed["visual_pos_masks"],
            packed["deepstack_visual_embeds"],
            full_len=full_len,
        )

        if ps.sp_size > 1:
            # SP: hand this rank its Ulysses shard of the packed sample, including
            # the TMRoPE positions and DeepStack rows. Pad the sample to a multiple
            # of ``sp_size``, extend the full-sample varlen ``cu_seqlens`` with the
            # pad tail (the attention all-to-all reconstructs the full sequence
            # before the kernel), then hand this rank only its ``1/sp_size`` chunk
            # of embeds (dim 1), 3-row positions (dim 2) and ``visual_pos_masks``
            # (dim 1). The DeepStack embeds are indexed by visual position, so slice
            # out exactly the rows whose visual tokens fall in this rank's chunk
            # (``n_before`` skipped + ``k_local`` kept).
            #
            # ``sharded`` changes what "this rank's chunk" means for the embeds
            # only: the producers already wrote their windows onto the carrier, so
            # ``inputs_embeds`` *is* the shard and must not be sliced a second time.
            # Padding restores the window width the attention gathers to. The
            # metadata is built over the full row either way, so it is padded and
            # sliced in both modes.
            group, sp_size, sp_rank = ps.sp_group, ps.sp_size, ps.sp_rank

            # Same length the mask above was built over; recomputing it here would
            # be a second chance to disagree with the packer.
            self._sp_own_len = full_len
            # Same length, but tracked apart from ``_sp_own_len``: the router loss
            # gathers its own tensor set and is consumed before the hidden-state
            # gather, so sharing one field would have them clobber each other.
            self._sp_router_own_len = full_len
            cu = packed["cu_seq_lens"]
            max_length = int((cu[1:] - cu[:-1]).max().item()) if cu.numel() > 1 else 0

            if sharded:
                embeds = pad_sp_shard(inputs_embeds, full_len, sp_size, dim=1)
            else:
                embeds = sp_pad(inputs_embeds, dim=1, pad_value=0)
            pids = sp_pad(packed["position_ids"], dim=2, pad_value=0)
            mask = sp_pad(visual_pos_masks, dim=1, pad_value=0)
            padded_len = pids.size(2)
            pad_len = padded_len - self._sp_own_len
            if pad_len > 0:
                tail = torch.tensor([padded_len], dtype=cu.dtype, device=cu.device)
                cu = torch.cat([cu, tail], dim=0)
                max_length = max(max_length, pad_len)

            unit = padded_len // sp_size
            n_before = int(mask[:, : unit * sp_rank].sum().item())
            if not sharded:
                embeds = slice_input_tensor(embeds, dim=1, padding=False, group=group)
            pids = slice_input_tensor(pids, dim=2, padding=False, group=group)
            mask = slice_input_tensor(mask, dim=1, padding=False, group=group)
            if deepstack_visual_embeds is not None and not sharded:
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
                output_hidden_states=self.config.collect_thinker_states,
            )

        return dict(
            inputs_embeds=inputs_embeds,
            # 3-axis TMRoPE only. Every training return below also carries
            # ``cu_seq_lens_q``, so the causal mask is built from the packed
            # boundaries and never from these positions — the extra contiguous
            # text row the non-packed path needs (see ``pack_*_for_forward``)
            # would just be a fourth row nobody reads.
            position_ids=packed["position_ids"],
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            cu_seq_lens_q=packed["cu_seq_lens"],
            cu_seq_lens_k=packed["cu_seq_lens"],
            max_length_q=packed["max_length"],
            max_length_k=packed["max_length"],
            output_hidden_states=self.config.collect_thinker_states,
            **kwargs,
        )

    def _normalize_visual_inputs(
        self,
        inputs_embeds: torch.Tensor,
        visual_pos_masks: Optional[torch.Tensor],
        deepstack_visual_embeds: Optional[List[torch.Tensor]],
        *,
        full_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Turn the packed visual side into always-real tensors (see ``forward_pre``).

        Real visuals: stack the per-layer DeepStack embeds into ``(num_layers, N, D)``.
        No visuals (text and/or audio only): return an all-False mask + an EMPTY
        ``(num_layers, 0, D)`` deepstack, and fold the dummy DeepStack anchor into
        ``inputs_embeds`` so the vision mergers that produced it still get (zero)
        gradient. This replaces the modeling's ``visual_pos_masks=None`` anchor path,
        which the SP input-slice cannot use (it needs a real mask on every rank).

        The mask is built over ``full_len``, the length of the **packed row**, not over
        ``inputs_embeds.size(1)``: under the shard handoff the embeds already hold this
        rank's window, and the caller pads and narrows the mask by that same full-row
        schedule. Building it at the window width made the second narrowing halve it
        again, so the mask described half the rows it was paired with.
        """
        if visual_pos_masks is not None:
            return inputs_embeds, visual_pos_masks, torch.stack(deepstack_visual_embeds, dim=0)

        mask = torch.zeros(1, full_len, dtype=torch.bool, device=self.device)
        if not deepstack_visual_embeds:
            # No DeepStack layers to anchor (e.g. text/audio-only run without vision).
            return inputs_embeds, mask, None
        num_layers = len(deepstack_visual_embeds)
        hidden_dim = deepstack_visual_embeds[0].size(-1)
        # ``sum`` for the same reason as ``_fold_fsdp_dummy_anchors``: a zero-row
        # slice is NaN under ``mean``, and ``NaN * 0`` still poisons the row.
        anchor = sum(layer.float().sum() for layer in deepstack_visual_embeds) * 0.0
        inputs_embeds = inputs_embeds + anchor.to(inputs_embeds.dtype)
        empty_deepstack = inputs_embeds.new_zeros(num_layers, 0, hidden_dim)
        return inputs_embeds, mask, empty_deepstack

    @post_forward("forward")
    def forward_post(self, **outputs: Any) -> Dict[str, Any]:
        hidden_states = outputs.pop("hidden_states")
        router_logits = outputs.pop("router_logits", None)
        # Dropped rather than used: the balancing loss is computed over the full
        # gathered sequence, where every row is real, so no mask applies. Keeping
        # the key would only invite passing a local-width mask to a full-width
        # tensor — the shape mismatch this replaced.
        outputs.pop("router_attention_mask", None)
        traces = self._thinker_traces(outputs)

        ps = get_parallel_state()
        # The switch is run-wide, so the output is a window whenever it is on —
        # regardless of whether *this* module's inputs needed regathering. The
        # consumer (`decode_pre`, or the next module's packer) follows the same
        # switch, and a full-length output here would leave, for instance, full
        # hidden states scored against a half-length label slice.
        if ps.sp_size > 1 and ps.skip_sp_gather_between_modules:
            # Shard handoff: this rank keeps its own window and the consumer (the
            # next module's packer, or ``decode``'s label slice) concatenates from
            # the carrier. The traces follow the same split so they stay aligned
            # with the hidden states the talker pairs them against.
            conversation = self._conversation_carrier
            self._conversation_carrier = None
            self._pack_inputs_embeds_shape = None
            self._sp_own_len = None
            # The same predicate the packer used, so the split lands on the same
            # segments it concatenated.
            window_lengths = [
                item_token_len(item) for sample in conversation for item in sample if is_thinker_input(item)
            ]
            if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
                hidden_states = hidden_states.squeeze(0)
            scatter_hidden_states(
                conversation,
                split_sp_sharded_tensor(hidden_states, window_lengths, ps.sp_rank, ps.sp_size),
            )
            if traces:
                embed_trace, hidden_trace = (_unbatch(t) for t in traces[:2])
                _scatter_thinker_trace_slices(
                    conversation,
                    split_sp_sharded_tensor(embed_trace, window_lengths, ps.sp_rank, ps.sp_size),
                    split_sp_sharded_tensor(hidden_trace, window_lengths, ps.sp_rank, ps.sp_size),
                )
            result: Dict[str, Any] = {"conversation_list": conversation}
            # Cleared *after* the router loss has consumed the length, the same
            # ordering the gathering path uses below.
            result = self._with_router_loss(result, router_logits, conversation)
            self._sp_router_own_len = None
            return result

        if ps.sp_size > 1:
            # SP output-gather: all-gather Ulysses shards back to the full sequence
            # (autograd-aware; backward sums grads across the SP group), then strip
            # the SP pad tail so the packed length matches its carrier below.
            hidden_states = gather_outputs(hidden_states, gather_dim=1, group=get_parallel_state().sp_group)
            hidden_states = hidden_states.narrow(1, 0, self._sp_own_len)
            traces = tuple(
                gather_outputs(t, gather_dim=1, group=get_parallel_state().sp_group).narrow(1, 0, self._sp_own_len)
                for t in traces
            )
            self._sp_own_len = None

        conversation = self._conversation_carrier
        pack_shape = self._pack_inputs_embeds_shape
        self._conversation_carrier = None
        self._pack_inputs_embeds_shape = None

        if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
            hidden_states = hidden_states.squeeze(0)
        scatter_hidden_states(conversation, unflatten(hidden_states, pack_shape))
        if traces:
            _scatter_thinker_traces(conversation, *(unflatten(_unbatch(t), pack_shape) for t in traces))

        result: Dict[str, Any] = {"conversation_list": conversation}
        # Cleared only after every consumer has run: ``_full_sequence_router_logits``
        # needs it, and it is read *after* the block above cleared the others.
        # Clearing it up there left `None` reaching `.narrow(..., None)`.
        result = self._with_router_loss(result, router_logits, conversation)
        self._sp_router_own_len = None
        return result

    def _with_router_loss(
        self,
        result: Dict[str, Any],
        router_logits: Any,
        conversation: list[list[ConversationItem]],
    ) -> Dict[str, Any]:
        """Attach the router-balancing term, if this run collects router logits.

        Shared by the gathering and the shard-handoff exits, so the two cannot
        drift on the coefficient or on which tensor the objective sees.
        """
        if router_logits is not None:
            # ``OmniModel.forward`` sums every node's ``_loss``, so a mid-graph
            # module contributes by returning one. Without this the objective was
            # configured and the logits were collected, then dropped: the run
            # silently trained on the decode head's CE alone.
            cfg = self.config.text_config
            aux_loss = self.router_balancing_loss(self._full_sequence_router_logits(router_logits))
            if isinstance(aux_loss, torch.Tensor):
                # ``router_aux_loss_coef`` is applied here rather than inside the
                # loss so a zero coefficient still reports the raw term.
                coefficient = getattr(cfg, "router_aux_loss_coef", 0.0)
                result["_loss"] = aux_loss.to(device=self.device) * coefficient
        return result

    def _full_sequence_router_logits(self, router_logits: Any) -> Any:
        """Router logits over the whole packed sequence, not this rank's window.

        The balancing term is a *product* of two batch-level means (per-expert
        token share times mean router probability), so it is not linear in the
        rows: averaging per-rank values does not reproduce the value over the
        combined rows. Under Ulysses each rank therefore has to see every row
        before the product forms, so the per-layer logits are gathered back and
        the SP pad tail stripped — the same concatenation the hidden-state
        gather below produces.

        With ``sp_size == 1`` this is the identity, and there is no pad, so the
        single-device result is unchanged.
        """
        if router_logits is None or get_parallel_state().sp_size == 1:
            return router_logits
        group = get_parallel_state().sp_group
        own_len = self._sp_router_own_len
        gathered = tuple(
            gather_outputs(layer, gather_dim=0, group=group).narrow(0, 0, own_len) for layer in router_logits
        )
        return gathered

    def _thinker_traces(self, outputs: Dict[str, Any]) -> tuple:
        """The talker's two inputs, pulled out of the layer stack this forward kept.

        Index 0 of ``all_hidden_states`` is the input embedding and index i>0 is
        decoder layer i's output, so both traces come from the one forward the
        thinker already ran — no second pass and no separate embedding lookup.

        Detached on purpose. The talker's loss must not reach back through the
        thinker: this round trains the talker against a frozen understanding
        stack, and letting the gradient in would keep every thinker activation
        alive to produce parameter gradients that are all masked off anyway.
        Joint training would be a deliberate change here, not an accident.
        """
        if not self.config.collect_thinker_states:
            return ()
        all_hidden_states = outputs.get("all_hidden_states")
        if all_hidden_states is None:
            raise RuntimeError(
                "qwen3omni_llm: collect_thinker_states is on but the backbone returned no all_hidden_states. "
                "forward_pre must pass output_hidden_states=True."
            )
        accept = self.config.accept_hidden_layer
        if accept >= len(all_hidden_states):
            # Bare indexing would raise IndexError from inside a post hook,
            # which says nothing about the checkpoint split that set the layer.
            raise ValueError(
                f"qwen3omni_llm: accept_hidden_layer={accept} but this backbone has "
                f"{len(all_hidden_states) - 1} layers. The talker reads an interior layer of the thinker; "
                f"the checkpoint split copies the index from talker_config.accept_hidden_layer."
            )
        return (all_hidden_states[0].detach(), all_hidden_states[accept].detach())

    def get_parallel_plan(self) -> ParallelPlan:
        # The thinker backbone is MoE (30B-A3B), so it needs the same Expert
        # Parallel plan as qwen3_moe — the dense qwen3vl sibling this module is
        # otherwise modelled on has none. fqn is module-local: ``self.language_model``
        # is the bare thinker text model with layers directly under it, so there is
        # no ``model.`` prefix (unlike the transformers-level parallel plan).
        ep_plan = {
            "language_model.layers.*.mlp.experts.gate_up_proj": Shard(0),
            "language_model.layers.*.mlp.experts.down_proj": Shard(0),
        }
        return ParallelPlan(extra_parallel_plan={"ep": ep_plan})


class Qwen3OmniLlm(TrainingMixin, BaseMixin, InferenceMixin, PretrainedOmniModule):
    """Qwen3-Omni thinker backbone (no wte, no lm_head).

    Token / image / audio embeds are produced by the sibling
    ``qwen3omni_text_encoder`` / ``qwen3omni_vision`` / ``qwen3omni_audio``
    modules and live on ``conversation_list`` items. :meth:`pre_forward`
    concatenates them per sample, rebuilds TMRoPE position ids, and threads the
    per-layer DeepStack features into the text model.
    """

    config_class = Qwen3OmniLlmConfig
    base_model_prefix = "qwen3omni_llm"
    main_input_name = "inputs_embeds"
    # Hidden states and both thinker traces are plain per-item concatenations of
    # the carrier, so ``forward_post`` can hand this rank's window on item by item
    # and the consumer concatenates it back — the same contract the qwen3 backbone
    # implements.
    supports_sp_sharded_handoff = True
    _no_split_modules = ["Qwen3OmniMoeThinkerTextDecoderLayer"]
    supports_gradient_checkpointing = True

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        # Attention-free container: let ``self.language_model`` validate the backend.
        return attn_implementation

    def __init__(self, config: Qwen3OmniLlmConfig):
        super().__init__(config)
        self.config = config
        self.language_model = Qwen3OmniMoeThinkerTextModel._from_config(self.config.text_config)
        self.language_model.set_input_embeddings(nn.Identity())
        # Instance-local handle for the router-balancing objective (see
        # ``router_balancing_loss``). Built from ``ops_config``, so changing the
        # config after construction does not replace it — the same rule every
        # other op handle follows.
        self.veomni_load_balancing_loss = VeomniOp(
            "load_balancing_loss",
            "standard",
            self.config.ops_config.load_balancing_loss_implementation,
        )
        self._past_key_values: Any = None
        self._next_position: float = 0.0
        self._thinker_embed_cache: List[torch.Tensor] = []
        self._accept_hidden_cache: List[torch.Tensor] = []
        self.post_init()

    @property
    def _spatial_merge_size(self) -> int:
        return self.config.spatial_merge_size

    def _router_aux_loss_enabled(self) -> bool:
        """Whether the upstream router-balancing objective is configured.

        Mirrors ``Qwen3OmniMoeThinkerForConditionalGeneration.forward``:
        ``output_router_logits`` defaults to the config field. Off by default, so
        the common path collects nothing.
        """
        return bool(getattr(self.config.text_config, "output_router_logits", False))

    def router_balancing_loss(self, gate_logits: Any, attention_mask: Any = None) -> Any:
        """The router-balancing term, through this module's bound ``VeomniOp``.

        Bind it here rather than calling the raw function: the row is what
        ``ops_config.load_balancing_loss_implementation`` selects, so a fused
        backend configured for the run actually reaches this objective — the same
        handle the standalone thinker builds in its own ``__init__``.
        """
        return load_balancing_loss(
            gate_logits,
            self.config.text_config.num_experts,
            self.config.text_config.num_experts_per_tok,
            attention_mask,
            op=self.veomni_load_balancing_loss,
        )

    def freeze_model(self) -> None:
        """Freeze the whole backbone when ``config.freeze`` (talker training)."""
        if self.config.freeze:
            self.language_model.requires_grad_(False)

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
        # The backbone's causal mask must come from an explicit one whenever it
        # cannot be derived from ``cu_seq_lens``.
        #
        # ``mask_utils._should_use_packed_mask`` declines a single-segment
        # ``cu_seq_lens`` ("one segment per row is not packing"), which would
        # leave the mask to Transformers' ``find_packed_sequence_indices``. That
        # helper treats a position *gap* as a sequence boundary, and TMRoPE
        # guarantees gaps — its temporal row repeats across a vision span and
        # jumps at the segment after it. A single-sample image+text batch then
        # reads as several packed sequences, and the resulting mask indexes past
        # the row count and raises.
        if attention_mask is None and position_ids is not None and "cu_seq_lens_q" in kwargs:
            cu = kwargs["cu_seq_lens_q"]
            if cu is not None and int(cu.numel()) == 2:
                # One sequence: plain causal, over the *full* sequence. Taken from
                # ``cu_seqlens`` and not from ``inputs_embeds``, because under
                # Ulysses that tensor already holds this rank's shard — and the
                # backends that consume a mask (SDPA in particular) describe the
                # full sequence that ``cu_seqlens`` names.
                rows = cu[-1].item()
                attention_mask = torch.ones(1, rows, dtype=torch.long, device=position_ids.device)

        # Router logits are only collected when the router-balancing objective is
        # configured; passing the flag unconditionally would make every layer
        # build the list for nothing. Same gate as the qwen3_moe sibling.
        output_router_logits = self._router_aux_loss_enabled()
        outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            **kwargs,
        )
        result = {
            "hidden_states": outputs.last_hidden_state,
            "past_key_values": outputs.past_key_values,
            # ``None`` unless the objective is on, and popped by the graph hook
            # rather than carried through the DAG.
            "router_logits": outputs.router_logits if output_router_logits else None,
            # Deliberately *not* ``attention_mask``. That one describes the rows
            # this call's backend consumed, which under Ulysses is this rank's
            # shard — while the router logits the hook passes to the balancing
            # loss are laid out the same way. The hook builds its own mask from
            # the logits' own row count, so the two can never disagree.
            "router_attention_mask": None,
        }
        if kwargs.get("output_hidden_states"):
            # Named apart from ``hidden_states`` (the last layer, what the lm_head
            # reads) so the graph cannot confuse the two. Index 0 is the input
            # embedding; index i>0 is decoder layer i's output.
            result["all_hidden_states"] = outputs.hidden_states
        return result


def _create_qwen3omni_llm_checkpoint_tensor_converter(model: "Qwen3OmniLlm"):
    """Per-expert -> fused experts converter for the omni backbone.

    An upstream checkpoint stores experts per expert
    (``thinker.model.language_model.layers.N.mlp.experts.{j}.{gate,up,down}_proj.weight``,
    or ``thinker.model.layers.N...`` before transformers 5.23.0 inserted the
    ``*ThinkerModel`` hop); the v5 modeling holds one stacked
    ``experts.gate_up_proj`` / ``experts.down_proj``.
    HF ``from_pretrained`` fuses natively, but the VeOmni meta-init / FSDP loader
    needs the converter explicitly — without it those keys match no parameter and
    the experts keep their fused-shape *initialisation*, so a direct upstream-root
    load silently trains on random experts while the offline split works fine.
    """
    return Qwen3OmniMoeCheckpointTensorConverter(num_experts=model.config.text_config.num_experts)


# Wire the conversion onto this wrapper, the way the qwen3_moe sibling does: the
# loader resolves the class through ``OMNI_MODEL_REGISTRY``, so the hook has to
# be registered here rather than on the transformers-side model.
Qwen3OmniLlm._create_checkpoint_tensor_converter = staticmethod(_create_qwen3omni_llm_checkpoint_tensor_converter)
Qwen3OmniLlm._convert_fqn_to_index_mapping = staticmethod(convert_qwen3_omni_moe_fqn_to_index_mapping)


def _scatter_thinker_trace_slices(
    conversation: list[list[ConversationItem]],
    embed_slices: list[torch.Tensor],
    hidden_slices: list[torch.Tensor],
) -> None:
    """Leave each item's window slice of both traces on the item, in carrier order.

    The shard-handoff counterpart of :func:`_scatter_thinker_traces`: the walk and
    the order are identical (``is_thinker_input`` items only, paired by position),
    but each item receives the intersection of its span with this rank's window.
    """
    embed_iterator = iter(embed_slices)
    hidden_iterator = iter(hidden_slices)
    for sample in conversation:
        for part in sample:
            if not is_thinker_input(part):
                continue
            part.meta[THINKER_EMBED] = next(embed_iterator)
            part.meta[THINKER_HIDDEN] = next(hidden_iterator)


def _qwen3omni_single_modality_shard_batch(conversations: Optional[list[list[ConversationItem]]]) -> bool:
    """Whether all thinker-input items share one modality, already sharded in carrier order.

    Decided from replicated metadata (``item.type`` / ``item.meta``) alone so
    every SP rank agrees on whether to enter :func:`gather_sp_sharded_groups`.
    """
    ps = get_parallel_state()
    if ps.sp_size <= 1 or not ps.skip_sp_gather_between_modules or not conversations:
        return False
    items = [item for sample in conversations for item in sample if is_thinker_input(item)]
    return bool(items) and len({item.type for item in items}) == 1


def _qwen3omni_modality_groups(
    conversations: Optional[list[list[ConversationItem]]],
) -> list[list[ConversationItem]]:
    """Producer groups for Qwen3-Omni SP regathering: text, vision (images+videos), and user audio."""
    if not conversations:
        return []
    groups: list[list[ConversationItem]] = []
    text = [item for sample in conversations for item in sample if item.type == "text"]
    if text:
        groups.append(text)
    image_items = list(iter_desired_items(conversations, types=["image"], exclude_roles=["assistant"]))
    video_items = list(iter_desired_items(conversations, types=["video"], exclude_roles=["assistant"]))
    real_images = [item for item in image_items if not item.is_dummy]
    media = (real_images + video_items) if (real_images or video_items) else image_items
    if media:
        groups.append(media)
    audio_items = list(iter_desired_items(conversations, types=["audio"], exclude_roles=["assistant"]))
    real_audio = [item for item in audio_items if not item.is_dummy]
    audio = real_audio or audio_items
    if audio:
        groups.append(audio)
    return groups


def _unbatch(trace: torch.Tensor) -> torch.Tensor:
    return trace.squeeze(0) if trace.dim() == 3 and trace.size(0) == 1 else trace


def _scatter_thinker_traces(
    conversation: list[list[ConversationItem]],
    embeds: list[torch.Tensor],
    hiddens: list[torch.Tensor],
) -> None:
    """Leave each item's slice of the two traces on the item itself.

    ``item.value`` is already spoken for — ``scatter_hidden_states`` puts
    the final hidden state there for the text head — so these go to ``meta``.
    Same walk, same order, so an item's traces line up with the value beside
    them, and the talker can read a prompt straight off the carrier instead of
    the graph having to route tensors between two modules.
    """
    embeds_iter, hiddens_iter = iter(embeds), iter(hiddens)
    for sample in conversation:
        for part in sample:
            # Same skip as the packer: these are paired by position.
            if not is_thinker_input(part):
                continue
            part.meta[THINKER_EMBED] = next(embeds_iter)
            part.meta[THINKER_HIDDEN] = next(hiddens_iter)
    if next(embeds_iter, None) is not None or next(hiddens_iter, None) is not None:
        raise RuntimeError("_scatter_thinker_traces: trace segment count exceeds packed conversation items.")


def _fold_fsdp_dummy_anchors(
    inputs_embeds: torch.Tensor,
    conversations: list[list[ConversationItem]],
) -> torch.Tensor:
    for sample in conversations:
        for part in sample:
            if not part.is_dummy:
                continue
            if isinstance(part.value, torch.Tensor):
                # ``sum``, not ``mean``: under the shard handoff a dummy can hold a
                # zero-row window (it lies outside this rank's slice), and ``mean``
                # of an empty tensor is NaN — which ``NaN * 0`` propagates into the
                # real embeddings. ``sum`` of an empty tensor is 0.0, and the
                # multiplication still keeps the anchor differentiable.
                inputs_embeds = (
                    inputs_embeds + part.value.sum().to(device=inputs_embeds.device, dtype=inputs_embeds.dtype) * 0.0
                )
    return inputs_embeds


__all__ = [
    "THINKER_EMBED",
    "THINKER_HIDDEN",
    "Qwen3OmniLlm",
    "collect_qwen3omni_dummy_deepstack",
    "pack_qwen3omni_conversations_for_forward",
    "qwen3omni_vision_position_ids",
]
