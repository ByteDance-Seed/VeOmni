"""Qwen3-VL vision tower (ViT + patch merger + deepstack mergers).

``Qwen3VLVisionEncoder(InferenceMixin, PretrainedOmniModule)`` — HF
vision stack in this file, together with the graph hooks.

The ``forward`` returns two payloads consumed by the backbone:

* ``image_embeds`` — merged patch tokens ``(sum_merged_tokens, hidden)`` that
  fill the ``<|image_pad|>`` placeholder positions in the LLM sequence.
* ``deepstack_features`` — one ``(sum_merged_tokens, hidden)`` tensor per
  ``deepstack_visual_indexes`` layer; the backbone adds each into the matching
  interior decoder layer (DeepStack, https://arxiv.org/abs/2406.04334). Empty
  when ``config.disable_deepstack`` (a plain LLM backbone ignores them).

Bootstrapping a different-sized LLM (e.g. Qwen3-0.6B, hidden 1024) onto this
2048-d ViT is done **without an extra projector**: the config retargets the patch
merger's ``out_hidden_size`` directly, so the merger's own ``linear_fc2`` is the
trainable projection. Since a stock checkpoint's ``linear_fc2`` then has the wrong
shape, :class:`_MergerProjectionConverter` drops it at load so it's re-initialised.
"""

from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import torch

from veomni.models.transformers.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
from veomni.utils import logging

from ......distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from ......distributed.sequence_parallel import gather_outputs, sp_pad_and_slice
from ......models.checkpoint.convert import ConvertedCheckpointTensor
from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem, iter_desired_items
from ...module_modeling_base import PretrainedOmniModule
from .configuration import Qwen3VLVisionEncoderConfig
from .packed import PackedTrainingMixin
from .processing import (
    _OMNI_GRID,
    Qwen3VLVisionImageProcessor,
    Qwen3VLVisionPreprocessor,
    Qwen3VLVisionVideoProcessor,
)


class _VisualOutputSlot(NamedTuple):
    """How ``forward_post`` scatters one encoded image/video back onto the carrier.

    The ViT returns all items' merged patch tokens as one flat ``(sum_merged,
    hidden)`` tensor. One slot per encoded item, in the ViT's concat order, records
    how to split + place that item's slice — the qwen3vl analog of the text
    backbone's ``_pack_inputs_embeds_shape`` (which unflattens the packed hidden
    states back into per-item segments):

    * ``item``        — the ``ConversationItem`` to receive its merged tokens.
    * ``grid``        — its ``(t, h, w)`` grid, restashed on ``item.meta`` for the
                        backbone's M-RoPE.
    * ``num_merged``  — its merged-token count, i.e. the split size along dim 0.
    """

    item: ConversationItem
    grid: torch.Tensor
    num_merged: int


def pixels_and_grid_from_items(items: list) -> Tuple[torch.Tensor, list[list[int]]]:
    """Concat CPU-preprocessed patch tensors and read their stashed grid metadata.

    The grid is read with ``get``, not popped: packing is not the item's last
    reader (an eval pass or a reference re-forward walks the same carrier), and
    ``ConversationItem.meta`` is durable per-module baggage.
    """
    pixel_values = torch.cat([it.value for it in items], dim=0)
    grids = [it.meta.get(_OMNI_GRID) for it in items]
    missing = [i for i, grid in enumerate(grids) if grid is None]
    if missing:
        raise ValueError(
            f"pixels_and_grid_from_items: item(s) {missing} carry no {_OMNI_GRID!r}; the vision CPU "
            "preprocessor did not run (or ran for a different module) before this forward."
        )
    return pixel_values, grids


def process_qwen3vl_visual_items(
    image_items: list,
    video_items: list,
    *,
    device: torch.device,
    dtype: torch.dtype,
    spatial_merge_size: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], List[_VisualOutputSlot]]:
    """Build one ViT batch from preprocessed image/video items (training + inference)."""
    if not image_items and not video_items:
        return None, None, []

    pv_list: list[torch.Tensor] = []
    grid_rows: list[list[int]] = []
    output_slots: List[_VisualOutputSlot] = []
    merge_area = spatial_merge_size**2

    def _add(items: list) -> None:
        pixel_values, grids = pixels_and_grid_from_items(items)
        pv_list.append(pixel_values)
        for it, g in zip(items, grids):
            grid_rows.append(g)
            output_slots.append(
                _VisualOutputSlot(
                    item=it,
                    grid=torch.tensor(g, dtype=torch.long, device=device),
                    num_merged=int(g[0] * g[1] * g[2]) // merge_area,
                )
            )

    if image_items:
        _add(image_items)
    if video_items:
        _add(video_items)

    pixel_values = torch.cat(pv_list, dim=0).to(device=device, dtype=dtype)
    grid_thw = torch.tensor(grid_rows, dtype=torch.long, device=device)
    return pixel_values, grid_thw, output_slots


def build_qwen3vl_vit_metadata(
    grid_thw_list: list[list[int]],
    spatial_merge_size: int,
) -> Dict[str, Any]:
    """Host-side ViT cu_seqlens metadata (training + inference)."""
    cu: list[int] = [0]
    for t, h, w in grid_thw_list:
        frame_len = h * w
        for _ in range(t):
            cu.append(cu[-1] + frame_len)
    max_seqlen = max((c2 - c1 for c1, c2 in zip(cu, cu[1:])), default=0)
    ps = get_parallel_state()
    if ps.sp_enabled:
        merge_area = spatial_merge_size**2
        total = cu[-1]
        scale = ps.sp_size * merge_area
        padded_total = ((total + scale - 1) // scale) * scale
        sp_pad_seq_len = padded_total - total
        if sp_pad_seq_len > 0:
            cu.append(padded_total)
            max_seqlen = max(max_seqlen, sp_pad_seq_len)
    return {
        "grid_thw_list": grid_thw_list,
        "cu_seqlens": torch.tensor(cu, dtype=torch.int32, device="cpu"),
        "max_seqlen": max_seqlen,
    }


def scatter_qwen3vl_visual_embeds(
    output_slots: List[_VisualOutputSlot],
    embeds: torch.Tensor,
    deepstack_features: List[torch.Tensor],
    *,
    sp_rank: int = 0,
    sp_size: int = 1,
) -> None:
    """Scatter merged ViT tokens back onto conversation items.

    With ``sp_size > 1`` the tensors hold this rank's window only, so each item
    receives its intersection with that window (:func:`split_sp_sharded_tensor`)
    rather than a whole span; ``sp_size == 1`` keeps the plain split.
    """
    sizes = [slot.num_merged for slot in output_slots]
    if sp_size > 1:
        from ...base.sp_shard import split_sp_sharded_tensor

        embeds_split = split_sp_sharded_tensor(embeds, sizes, sp_rank, sp_size)
        deepstack_split = [split_sp_sharded_tensor(layer, sizes, sp_rank, sp_size) for layer in deepstack_features]
    else:
        embeds_split = torch.split(embeds, sizes, dim=0)
        deepstack_split = [torch.split(layer, sizes, dim=0) for layer in deepstack_features]
    for idx, slot in enumerate(output_slots):
        slot.item.value = embeds_split[idx]
        slot.item.meta["grid_thw"] = slot.grid
        slot.item.meta["deepstack"] = [layer[idx] for layer in deepstack_split]


logger = logging.get_logger(__name__)

# The checkpoint keys a retargeted merger re-initialises. Named once because both
# the VeOmni loader (which drops them) and HF's (which refuses to) need the same pair.
_RETARGETED_MERGER_KEYS = frozenset({"visual.merger.linear_fc2.weight", "visual.merger.linear_fc2.bias"})


class _MergerProjectionConverter:
    """Drop the patch-merger output projection (``merger.linear_fc2``) from the
    checkpoint when it was retargeted to a different ``out_hidden_size``.

    Its shape no longer matches the stock checkpoint, so it must be
    re-initialised (and trained) rather than loaded. Non-matching keys (and the
    deepstack mergers' ``linear_fc2``) pass through untouched; when shapes do
    match (standard Qwen3-VL load) nothing is dropped.
    """

    def __init__(self, model: "PretrainedOmniModule"):
        self._model = model

    def can_handle(self, name: str) -> bool:
        return name.endswith(("merger.linear_fc2.weight", "merger.linear_fc2.bias")) and "deepstack" not in name

    def convert(self, name: str, tensor: "torch.Tensor") -> Optional["ConvertedCheckpointTensor"]:
        try:
            param = self._model.get_parameter(name)
        except AttributeError:
            return ConvertedCheckpointTensor(name=name, tensor=tensor)
        if tuple(param.shape) != tuple(tensor.shape):
            logger.warning_rank0(
                f"qwen3vl_vision: re-initialising '{name}' "
                f"(checkpoint {tuple(tensor.shape)} != model {tuple(param.shape)} — retargeted merger)."
            )
            return None
        return ConvertedCheckpointTensor(name=name, tensor=tensor)

    def finalize(self) -> List["ConvertedCheckpointTensor"]:
        return []


class InferenceMixin:
    """FSM ``generate`` — reads patchified image/video items, runs the ViT, scatters
    merged tokens + DeepStack features back onto the carrier.

    Listed *before* :class:`~...module_modeling_base.PretrainedOmniModule` in
    :class:`Qwen3VLVisionEncoder`'s bases so MRO resolves this concrete
    ``generate`` (there are no inference-state resets to worry about shadowing
    here — this module is stateless across FSM steps).
    """

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        image_items = [p for p in conversation_list if p.type == "image" and p.role != "assistant"]
        video_items = [p for p in conversation_list if p.type == "video" and p.role != "assistant"]
        if not image_items and not video_items:
            return {"conversation_list": conversation_list}

        # Items were patchified by the inference CPU preprocessor before the FSM
        # (patches on ``value`` + grid on ``meta``, exactly as in training), so this
        # only reads them back, runs the ViT, and scatters the merged tokens.
        merge = self.config.vision_config.spatial_merge_size
        pixel_values, grid_thw, output_slots = process_qwen3vl_visual_items(
            image_items,
            video_items,
            device=self.device,
            dtype=self.dtype,
            spatial_merge_size=merge,
        )
        vit_metadata = build_qwen3vl_vit_metadata(grid_thw.tolist(), merge)
        image_embeds, deepstack_features = self._encode(pixel_values, grid_thw, vit_metadata)
        scatter_qwen3vl_visual_embeds(output_slots, image_embeds, deepstack_features)
        return {"conversation_list": conversation_list}


class TrainingMixin(TrainingModuleMixin):
    """Graph hooks for the Qwen3-VL vision tower (training path).

    Both ``image`` and ``video`` user items are encoded by the **same** ViT in a
    single forward (image patches + video patches concatenated) so the FSDP unit
    runs exactly one visual forward per step regardless of which modality a
    micro-batch holds.  Each item's merged patch tokens are written back onto its
    ``value``; per-item ``grid_thw`` (for backbone M-RoPE) and ``deepstack``
    features (for interior-layer injection) ride on ``item.meta``.

    Video frames come pre-decoded as a :class:`VideoInputs` bundle (``item.value``)
    and go through the dedicated ``Qwen3VLVideoProcessor`` (temporal patchify);
    images use the ``Qwen2VLImageProcessor``.      Qwen3-VL has no audio modality.
    """

    config: Qwen3VLVisionEncoderConfig
    device: torch.device
    dtype: torch.dtype

    def _merged_tokens_per_item(self, item: ConversationItem) -> int:
        """Merged visual tokens one item contributes: ``prod(grid) / merge²``.

        The tower's token domain is its *output* rows, not patch rows — the
        merger collapses ``merge²`` patches into one. Reads the grid the
        preprocessor stamped on the item, so it works for image and video alike.
        """
        grid = (item.meta or {}).get("_omni_grid") or (item.meta or {}).get("grid_thw")
        if grid is None:
            return 0
        values = grid.tolist() if isinstance(grid, torch.Tensor) else list(grid)
        t, h, w = (int(x) for x in values)
        merge_area = int(self.config.vision_config.spatial_merge_size) ** 2
        return int(t * h * w) // merge_area

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None
        self._visual_output_slots: Optional[List[_VisualOutputSlot]] = None
        # Active sample's real MERGED-token count, stashed by ``forward_sp_pre``
        # so ``forward_sp_post`` can drop the sp-pad tail from the all-gathered
        # merged tokens.
        self._sp_own_len: Optional[int] = None

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        # The graph hands a node the whole batch; this hook owns only the carrier.
        # Swallowing the rest keeps framework metadata (`ds_idx`, …) and any
        # sibling module's keys from failing the call.
        del kwargs
        self._conversation_carrier = conversation_list
        image_items = list(iter_desired_items(conversation_list, types=["image"], exclude_roles=["assistant"]))
        video_items = list(iter_desired_items(conversation_list, types=["video"], exclude_roles=["assistant"]))
        real_image_items = [it for it in image_items if not it.is_dummy]
        # Metering: this rank's own merged visual tokens, stashed BEFORE any SP
        # slice so the count does not depend on `sp_size`.
        self.metric_meter_set_seqlens(
            "forward",
            [self._merged_tokens_per_item(it) for it in (*real_image_items, *video_items) if not it.is_dummy],
        )
        dummy = not (real_image_items or video_items)
        if not dummy:
            image_items = real_image_items
        # Otherwise ``image_items`` holds only the worker-built dummy placeholders,
        # fed through the same path as real images — they carry patches +
        # ``_OMNI_GRID`` like real items. Under FSDP these run the ViT (gradient
        # anchor); without FSDP modeling.forward emits real-shaped zeros, so the
        # batch stays uniform either way.
        merge = self.config.vision_config.spatial_merge_size
        pixel_values, grid_thw, output_slots = process_qwen3vl_visual_items(
            image_items,
            video_items,
            device=self.device,
            dtype=self.dtype,
            spatial_merge_size=merge,
        )
        self._visual_output_slots = output_slots
        # ViT metadata (cu_seqlens). ``build_qwen3vl_vit_metadata`` itself appends the sp-pad
        # tail segment when SP is enabled, so it matches the sliced patches below.
        vit_metadata = build_qwen3vl_vit_metadata(grid_thw.tolist(), merge) if grid_thw is not None else None

        if get_parallel_state().sp_size > 1:
            # SP input-slice: hand this rank its Ulysses shard of the sample's flat
            # patch sequence. Every SP rank already holds the same patches +
            # ``grid_thw`` (the dataloader replicates each shard). Pad+slice the
            # patches with ``pad_scale = spatial_merge_size**2`` (keeps each chunk
            # aligned to merge-group boundaries); the ViT slices its own pos-embeds /
            # cos / sin internally and runs the sp-pad tail segment. ``is_dummy`` is
            # dropped: the SP path is a training path that always runs the ViT (the
            # FSDP grad anchor). ``forward_post`` all-gathers the merged tokens.
            merge_area = self.config.vision_config.spatial_merge_size**2
            # The generated Qwen3-VL ViT hardcodes its internal SP pad_scale to 4
            # (pos-embed / cos / sin slicing). Keep the two in lockstep so a future
            # variant with a different merge size fails loudly instead of mis-slicing.
            assert merge_area == 4, (
                "qwen3vl_vision SP requires spatial_merge_size**2 == 4 to match the patchgen ViT pad_scale, "
                f"got {merge_area}."
            )
            # Active sample's real merged-token count (drop the sp-pad tail in the gather).
            self._sp_own_len = int(grid_thw.prod(dim=1).sum().item()) // merge_area
            pixel_values = sp_pad_and_slice(pixel_values, dim=0, pad_value=0, pad_scale=merge_area)
            return {
                "pixel_values": pixel_values,
                "image_grid_thw": grid_thw,
                "vit_metadata": vit_metadata,
            }
        # ``is_dummy`` stays for the plain (non-SP) forward: a non-SP inference/eval
        # short-circuit that skips the ViT for an all-dummy batch with no anchor.
        return {
            "pixel_values": pixel_values,
            "image_grid_thw": grid_thw,
            "vit_metadata": vit_metadata,
            "is_dummy": dummy,
        }

    @post_forward("forward")
    def forward_post(
        self,
        image_embeds: torch.Tensor,
        deepstack_features: List[torch.Tensor],
        image_grid_thw: torch.Tensor,
    ) -> Dict[str, Any]:
        ps = get_parallel_state()
        conversation = self._conversation_carrier
        output_slots = self._visual_output_slots
        self._conversation_carrier = None
        self._visual_output_slots = None
        if ps.sp_size > 1:
            if ps.skip_sp_gather_between_modules:
                self._sp_own_len = None
                scatter_qwen3vl_visual_embeds(
                    output_slots,
                    image_embeds,
                    deepstack_features,
                    sp_rank=ps.sp_rank,
                    sp_size=ps.sp_size,
                )
                return {"conversation_list": conversation}
            # SP output-gather: all-gather Ulysses shards of merged tokens (+
            # deepstack) back to the full sequence (autograd-aware; backward sums
            # grads across the SP group), then drop the sp-pad tail.
            group = ps.sp_group

            def _gather(t: torch.Tensor) -> torch.Tensor:
                t = gather_outputs(t, gather_dim=0, group=group)
                return t.narrow(0, 0, self._sp_own_len)

            image_embeds = _gather(image_embeds)
            deepstack_features = [_gather(layer) for layer in deepstack_features]
            self._sp_own_len = None

        # forward returns merged tokens in slot order (real or dummy alike); scatter
        # them back onto the originating items.
        scatter_qwen3vl_visual_embeds(output_slots, image_embeds, deepstack_features)
        return {"conversation_list": conversation}

    def dummy_inputs(self) -> Dict[str, Any]:
        cfg = self.config.vision_config
        merge = cfg.spatial_merge_size
        t, h, w = 1, 2 * merge, 2 * merge
        pixel_row = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size
        pixel_values = torch.zeros(t * h * w, pixel_row, device=self.device, dtype=self.dtype)
        image_grid_thw = torch.tensor([[t, h, w]], dtype=torch.long, device=self.device)
        vit_metadata = build_qwen3vl_vit_metadata([[t, h, w]], merge)
        return {"pixel_values": pixel_values, "image_grid_thw": image_grid_thw, "vit_metadata": vit_metadata}


class VisionMeterMixin(MetricMeterMixin):
    """Per-module training meter for the Qwen3-VL vision tower.

    `seqlens` carries **merged visual tokens** (the tower's output rows, what the
    backbone sees), but the tower's own compute runs on **raw patch rows**: the
    merger collapses `merge²` patches into one *after* the blocks. So the block
    and patch-embed terms are scaled back up by `merge²`, and the merger terms are
    the two projections that do the collapsing.
    """

    config: Qwen3VLVisionEncoderConfig

    def estimate_flops(self, seqlens: List[int]) -> float:
        cfg = self.config.vision_config
        hidden = cfg.hidden_size
        depth = cfg.depth
        merge_area = int(cfg.spatial_merge_size) ** 2
        num_heads = cfg.num_heads
        head_dim = hidden // num_heads

        # The blocks see raw patches, `merge²` per merged token.
        raw_seqlens = [max(0, int(s)) * merge_area for s in seqlens]
        raw_tokens = sum(raw_seqlens)
        raw_sq = sum(s * s for s in raw_seqlens)
        merged_tokens = sum(max(0, int(s)) for s in seqlens)

        # The vision block's MLP is a plain two-layer GELU MLP — `linear_fc1`
        # (hidden -> intermediate) then `linear_fc2` (intermediate -> hidden) —
        # not the SwiGLU of the language stack, so it carries no third
        # projection.
        mlp_n = hidden * cfg.intermediate_size * 2
        attn_linear_n = hidden * (3 * hidden + hidden)  # qkv + o
        dense_n = (mlp_n + attn_linear_n) * depth
        dense_flops = 6 * dense_n * raw_tokens
        # Quadratic term: per layer, per token pair, `head_dim * num_heads` MACs.
        attn_flops = 12 * raw_sq * head_dim * num_heads * depth

        # patch_embed (Conv3d over each patch) — one pass per raw patch.
        patch_n = hidden * cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size**2
        patch_flops = 6 * patch_n * raw_tokens

        # Mergers: the patch merger widens to `hidden * merge²` and keeps that
        # width, so `linear_fc1` maps `hidden*merge² -> hidden*merge²` and
        # `linear_fc2` maps `hidden*merge² -> out_hidden_size`. Both run once
        # per merged token, by the spatial merger plus one per DeepStack layer.
        merger_count = 1 + len(cfg.deepstack_visual_indexes)
        merged_width = hidden * merge_area
        fc1_n = merged_width * merged_width
        fc2_n = merged_width * cfg.out_hidden_size
        merger_flops = 6 * (fc1_n + fc2_n) * merged_tokens * merger_count

        return (dense_flops + attn_flops + patch_flops + merger_flops) / 1e12


class Qwen3VLVisionEncoder(
    TrainingMixin, VisionMeterMixin, BaseMixin, PackedTrainingMixin, InferenceMixin, PretrainedOmniModule
):
    """Qwen3-VL vision tower for image understanding."""

    config_class = Qwen3VLVisionEncoderConfig
    # Merged tokens (and DeepStack features) are a run of carrier items, so both
    # can be split at this rank's shard boundary and written back item by item.
    supports_sp_sharded_handoff = True
    image_processor_class = Qwen3VLVisionImageProcessor
    video_processor_class = Qwen3VLVisionVideoProcessor
    preprocessor_class = Qwen3VLVisionPreprocessor
    base_model_prefix = "qwen3vl_vision"
    main_input_name = "pixel_values"
    _no_split_modules = ["Qwen3VLVisionBlock"]
    supports_gradient_checkpointing = True
    # This wrapper owns no attention — the tower inside `self.visual` does, and
    # `Qwen3VLVisionModel` supports both SDPA and eager. Without this the base
    # `_supports_sdpa = False` rejects `sdpa` / `veomni_sdpa` at construction,
    # before the nested model gets a say.
    _supports_sdpa = True

    def __init__(self, config: Qwen3VLVisionEncoderConfig):
        super().__init__(config)
        self.config = config
        # `model_config` overrides reach us through HF `from_pretrained`, which
        # applies them via post-construction `setattr` on the top-level config —
        # bypassing the vision_config derivation in Qwen3VLVisionEncoderConfig
        # `__init__`. Reconcile here (idempotent) so the merger is built at the
        # retargeted `out_hidden_size` and with deepstack disabled.
        if config.out_hidden_size is not None:
            config.vision_config.out_hidden_size = config.out_hidden_size
        if config.disable_deepstack:
            config.vision_config.deepstack_visual_indexes = []
        self.visual = Qwen3VLVisionModel._from_config(self.config.vision_config)
        self._image_processor: Optional[Any] = None
        self._video_processor: Optional[Any] = None
        self.post_init()

    @staticmethod
    def _create_checkpoint_tensor_converter(model: "PretrainedOmniModule") -> _MergerProjectionConverter:
        return _MergerProjectionConverter(model)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Any, *args: Any, **kwargs: Any):
        """Load the tower, re-initialising a merger this config retargeted.

        ``out_hidden_size`` rebuilds ``merger.linear_fc2`` at the LLM's width, so a
        stock Qwen3-VL checkpoint no longer matches it. VeOmni's own loaders drop
        that tensor through :class:`_MergerProjectionConverter`; single-process
        eager inference loads through this HF entry point instead, which refuses to
        start on the mismatch. Retry once accepting mismatches and keep that result
        only when every mismatched key is one of the retargeted pair — any other
        mismatch is re-raised with the offending keys. With ``out_hidden_size``
        unset nothing is retried, so a standard Qwen3-VL load is untouched.

        A caller's own ``ignore_mismatched_sizes=True`` still bypasses the check,
        as it would on any HF model; this only supplies the retry the recipe needs.
        """
        if getattr(kwargs.get("config"), "out_hidden_size", None) is None:
            return super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)

        # Both are popped so the attempts below can pass their own values: leaving
        # either in `kwargs` would collide with the explicit keyword on the retry
        # (`TypeError: got multiple values`). A caller's explicit `True` still wins —
        # it is a deliberate override of the check this method adds.
        want_info = kwargs.pop("output_loading_info", False)
        user_ignore = kwargs.pop("ignore_mismatched_sizes", False)
        try:
            model, info = super().from_pretrained(
                pretrained_model_name_or_path,
                *args,
                ignore_mismatched_sizes=user_ignore,
                output_loading_info=True,
                **kwargs,
            )
        except RuntimeError as error:
            if user_ignore:
                raise
            # HF reports the mismatch two ways depending on version (a "size mismatch"
            # state-dict error, or the generic "ignore_mismatched_sizes is False"), so
            # retry rather than matching on the message, and let the check below decide.
            model, info = super().from_pretrained(
                pretrained_model_name_or_path,
                *args,
                ignore_mismatched_sizes=True,
                output_loading_info=True,
                **kwargs,
            )
            unexpected = {name for name, _, _ in info["mismatched_keys"]} - _RETARGETED_MERGER_KEYS
            if unexpected:
                raise RuntimeError(
                    f"{cls.__name__}: the load failed, and its size mismatches are not the retargeted merger "
                    f"({sorted(unexpected)})."
                ) from error

        # The base class received `(model, info)` above and so skipped its asset
        # binding (`bind_module_assets` sees no `preprocessor_class` on a tuple and
        # returns). Bind the bare model here instead of loading twice.
        from ...module_processing_base import bind_module_assets

        bind_module_assets(
            model,
            checkpoint_path=str(pretrained_model_name_or_path),
            config_overrides={k: v for k, v in kwargs.items() if k != "config"},
        )
        return (model, info) if want_info else model

    def freeze_model(self) -> None:
        """When ``config.freeze``, freeze the ViT but keep the patch merger
        trainable — the merger (with its retargeted ``linear_fc2``) is the
        projection into the LLM embedding space."""
        if self.config.freeze:
            self.visual.requires_grad_(False)
            self.visual.merger.requires_grad_(True)

    def _encode(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        vit_metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        out = self.visual(pixel_values.type(self.visual.dtype), grid_thw=image_grid_thw, vit_metadata=vit_metadata)
        return out.pooler_output, list(out.deepstack_features)

    def _dummy_outputs(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Zero stand-ins shaped exactly like :meth:`_encode`' output (merged-token
        count + per-deepstack-layer features) for the non-FSDP dummy, whose ViT
        forward is skipped (no gradient anchor needed without FSDP). Emitting
        real-shaped zeros instead of ``None`` keeps the pre/post hooks branch-free."""
        cfg = self.config.vision_config
        merge_area = cfg.spatial_merge_size**2
        num_merged = int(image_grid_thw.prod(dim=1).sum().item()) // merge_area
        image_embeds = pixel_values.new_zeros(num_merged, cfg.out_hidden_size)
        deepstack_features = [
            pixel_values.new_zeros(num_merged, cfg.out_hidden_size) for _ in cfg.deepstack_visual_indexes
        ]
        return image_embeds, deepstack_features

    def forward(
        self,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        vit_metadata: Optional[Dict[str, Any]] = None,
        is_dummy: bool = False,
    ) -> Dict[str, Any]:
        if is_dummy and not (self.training and is_parallel_state_initialized() and get_parallel_state().fsdp_enabled):
            image_embeds, deepstack_features = self._dummy_outputs(pixel_values, image_grid_thw)
        else:
            image_embeds, deepstack_features = self._encode(pixel_values, image_grid_thw, vit_metadata)
        return {
            "image_embeds": image_embeds,
            "deepstack_features": deepstack_features,
            "image_grid_thw": image_grid_thw,
        }
