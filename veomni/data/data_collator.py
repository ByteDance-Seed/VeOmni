# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch.utils.data._utils.collate import default_collate
from transformers.modeling_outputs import ModelOutput

from ..distributed.parallel_state import get_parallel_state
from ..distributed.sequence_parallel import gather_outputs, undo_zigzag_for_batch
from ..utils import logging
from ..utils.constants import IGNORE_INDEX, MODALITY
from ..utils.seqlen_pos_transform_utils import (
    coalesce_tail_padding_cu_seqlens,
    packed_sequence_slices_from_cu_seqlens,
    prepare_fa_kwargs_from_position_ids,
    valid_seqlens_from_cu_seqlens,
)


# A model-provided hook that derives ``multimodal_metadata`` from a packed +
# SP-padded batch. It mirrors ``get_position_id_func``: a picklable callable
# (``partial`` over a module-level patchgen helper closed over config constants,
# never an ``nn.Module``) so it survives shipping to DataLoader workers.
# Signature: ``fn(batch: dict, sp_pad: dict[str, int]) -> None`` — mutates
# ``batch`` in place, writing ``batch["multimodal_metadata"]``.
MetadataCollateFunc = Callable[[Dict[str, Any], Dict[str, int]], None]


logger = logging.get_logger(__name__)

_LINEAR_ATTN_TAIL_PADDING_LENGTH = "_linear_attn_tail_padding_length"


def add_flash_attention_kwargs_from_position_ids(
    batch: Dict[str, "torch.Tensor"],
    linear_attn_tail_padding_length: int = 0,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """
    Calculate and add Flash Attention kwargs (cu_seq_lens and max_length) from position_ids.

    Pass down already computed cu_seq_lens and max_length as the HF transformers
    FlashAttentionKwargs naming so that it can be used without recomputation every layer.
    HF model code would handle the pass down of those kwargs for us.
    Note that the recomputation would cause host->device sync which hurts performance and
    stability due to CPU instability.

    Args:
        batch: The batch dictionary containing position_ids. Will be modified in-place to add
               cu_seq_lens_q, cu_seq_lens_k, max_length_q, max_length_k,
               linear_attn_cu_seq_lens_q, packed_sequence_slices, packed_sequence_slices_k, and
               attention_mask_is_all_ones. When ``linear_attn_tail_padding_length > 0``,
               also stores ``tail_padding_length`` (0-d ``torch.int32`` tensor) and
               ``tail_padding_length_host`` (Python ``int``) so downstream valid-seqlens
               / packing guards can strip the coalesced pad segment without device sync,
               while distributed/PP stages still preserve the tensor metadata.
        linear_attn_tail_padding_length: Number of known padding tokens appended at the tail by
               collators (``pad_to_length`` / SP pad). ``position_ids == 0`` encodes each pad
               token as its own 1-token boundary; both FlashAttention and linear-attention
               cu-seqlens coalesce that tail into one segment. Ascend NPU
               ``npu_fusion_attention`` SIGSEGVs on the uncoalesced per-token form.

    Returns:
        Tuple of (cu_seq_lens_q, cu_seq_lens_k, max_length_q, max_length_k) for additional use.
    """
    position_ids = batch["position_ids"]
    if position_ids.dim() == 3:  # bs, dim, seq_len
        position_ids = position_ids[:, 0, :]
    (cu_seq_lens_q, cu_seq_lens_k), (max_length_q, max_length_k) = prepare_fa_kwargs_from_position_ids(position_ids)

    if linear_attn_tail_padding_length > 0:
        cu_seq_lens_q = coalesce_tail_padding_cu_seqlens(cu_seq_lens_q, linear_attn_tail_padding_length)
        cu_seq_lens_k = cu_seq_lens_q
        seqlens = cu_seq_lens_q[1:] - cu_seq_lens_q[:-1]
        max_length_q = int(seqlens.max().item()) if seqlens.numel() else 0
        max_length_k = max_length_q
        # Keep as a 0-d tensor so PP / distributed stages preserve the metadata.
        batch["tail_padding_length"] = torch.tensor(
            linear_attn_tail_padding_length,
            dtype=torch.int32,
            device=cu_seq_lens_q.device,
        )
        # Python int survives ``preforward`` device moves; packing guards must
        # read this instead of ``int(tail_padding_length)`` on an accelerator tensor.
        batch["tail_padding_length_host"] = int(linear_attn_tail_padding_length)

    batch["cu_seq_lens_q"] = cu_seq_lens_q
    batch["cu_seq_lens_k"] = cu_seq_lens_k
    batch["max_length_q"] = max_length_q
    batch["max_length_k"] = max_length_k
    batch["linear_attn_cu_seq_lens_q"] = cu_seq_lens_q
    # Slice conversion is host-side. Compile/GPU callers may already have moved
    # ``cu_seq_lens_q``; copy rather than reject, matching DSV4's fallback.
    host_cu = cu_seq_lens_q if cu_seq_lens_q.device.type == "cpu" else cu_seq_lens_q.detach().cpu()
    batch["packed_sequence_slices"] = packed_sequence_slices_from_cu_seqlens(host_cu)
    # ``prepare_fa_kwargs_from_position_ids`` always returns the same tensor for
    # query and key, so both adapters can use the same host slices.
    batch["packed_sequence_slices_k"] = batch["packed_sequence_slices"]
    attention_mask = batch.get("attention_mask")
    if not isinstance(attention_mask, torch.Tensor):
        batch["attention_mask_is_all_ones"] = True
    elif attention_mask.device.type == "cpu":
        batch["attention_mask_is_all_ones"] = bool(attention_mask.all())
    else:
        # ``None`` leaves the device-side check to the consumer.
        batch["attention_mask_is_all_ones"] = None

    return cu_seq_lens_q, cu_seq_lens_k, max_length_q, max_length_k


@dataclass
class DataCollateInfo:
    pack_dim: int = field(
        default=0,
        metadata={"help": "Dim to pack in batch. Default is 0. If -1, pack in last dim and unsqueeze(0)"},
    )
    sp_slice: bool = field(
        default=False,
        metadata={"help": "Whether to sp slice in batch. Default is False"},
    )
    sp_pad_value: int = field(
        default=None,
        metadata={"help": "sp_pad value of a sequence in batch. Not pad if None. Default is None"},
    )
    sp_pad_scale: int = field(
        default=1,
        metadata={"help": "sp_pad scale of a sequence in batch. Default is 1"},
    )

    def __post_init__(self):
        assert self.pack_dim is not None, "pack_dim must be specified"
        if self.sp_slice:
            assert self.sp_pad_value is not None and self.sp_pad_scale is not None, (
                "sp_pad_value and sp_pad_scale must be specified when sp_slice is True"
            )

        assert (self.sp_pad_value is None) == (self.sp_pad_scale is None), (
            "sp_pad_value and sp_pad_scale must be specified together or None"
        )


# pack_dim, sp_slice, sp_pad_value, sp_pad_scale
DEFAULT_DATA_COLLATE_INFO: Dict[str, DataCollateInfo] = {
    "input_ids": DataCollateInfo(-1, True, 0, 1),
    "labels": DataCollateInfo(-1, True, IGNORE_INDEX, 1),
    "mtp_labels": DataCollateInfo(-1, True, IGNORE_INDEX, 1),
    "attention_mask": DataCollateInfo(-1, False, 1, 1),
    "position_ids": DataCollateInfo(-1, False, 0, 1),
    "pixel_values": DataCollateInfo(0, True, 0, 4),
    "pixel_values_videos": DataCollateInfo(0, True, 0, 4),
    "image_mask": DataCollateInfo(-1, False, 0, 1),
    "video_mask": DataCollateInfo(-1, False, 0, 1),
    "image_grid_hw": DataCollateInfo(0, False, None, None),
    "image_grid_thw": DataCollateInfo(0, False, None, None),
    "video_grid_thw": DataCollateInfo(0, False, None, None),
}


@dataclass
class DataCollator(ABC):
    """
    Used in dataloader as a collate_fn.
    """

    @abstractmethod
    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, "torch.Tensor"]:
        """
        Converts a list of features to batched tensor dict.
        """
        ...


@dataclass
class NoopDataCollator(DataCollator):
    """
    Data collator with no operation, used when collating in preforward.
    """

    def __call__(self, features: Sequence[Dict[str, "torch.Tensor"]]) -> List[Dict[str, "torch.Tensor"]]:
        return features


@dataclass
class UnpackDataCollator(DataCollator):
    """
    Data collator to unpack examples, used in dynamic batch dataloader.
    """

    def __call__(self, features: Sequence[Dict[str, "torch.Tensor"]]) -> Dict[str, "torch.Tensor"]:
        return features[0]


@dataclass
class MakeMicroBatchCollator(DataCollator):
    """
    Data collator to build micro batches, used in mapping dataloader.
    """

    num_micro_batch: int
    internal_data_collator: "DataCollator"

    def __call__(self, features: Sequence[Tuple[Dict[str, "torch.Tensor"]]]) -> List[Dict[str, "torch.Tensor"]]:
        # The last batch is smaller when ``drop_last=False``, so round the split
        # size up: every sample lands in a non-empty micro batch and the split
        # never emits more than ``num_micro_batch`` chunks.
        micro_batch_size = math.ceil(len(features) / self.num_micro_batch)
        for i in range(len(features)):
            features[i] = features[i][0]  # 1-to-N inverse transform

        micro_batches = []
        for i in range(0, len(features), micro_batch_size):
            micro_batches.append(self.internal_data_collator(features[i : i + micro_batch_size]))

        return micro_batches


@dataclass
class PrecomputePositionIDsCollator(DataCollator):
    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        for feature in features:
            if "position_ids" not in feature:
                # default position_ids is 0 ~ seq_len - 1 for text models
                feature["position_ids"] = torch.arange(feature["input_ids"].size(-1), dtype=torch.int64)
        return features


@dataclass
class PackingCollator(DataCollator):
    collate_infos: Dict[str, DataCollateInfo] = field(default_factory=lambda: DEFAULT_DATA_COLLATE_INFO.copy())
    pad_to_length: int = False
    seq_classification: bool = (
        False  # whether the training task is sequence classification, if true, do not mask boundary labels
    )
    # Model-provided hook (see ``MetadataCollateFunc``). ``None`` for text
    # models / pipelines without multimodal metadata — then this is a no-op.
    metadata_collate_func: Optional[MetadataCollateFunc] = None

    def __post_init__(self):
        parallel_state = get_parallel_state()
        self.sp_enabled = parallel_state.sp_enabled
        self.cp_size = (
            getattr(parallel_state, "cp_size", 1)
            if getattr(parallel_state, "cp_layout", "contiguous") == "zigzag"
            else 1
        )

    def _pad_position_ids(self, position_ids: torch.Tensor, dim: int, pad_size: int) -> torch.Tensor:
        """Extend positions monotonically so CP alignment pads are not segment starts."""
        dim %= position_ids.dim()
        last_position = position_ids.select(dim, position_ids.size(dim) - 1).unsqueeze(dim)
        offset_shape = [1] * position_ids.dim()
        offset_shape[dim] = pad_size
        offsets = torch.arange(1, pad_size + 1, dtype=position_ids.dtype, device=position_ids.device).reshape(
            offset_shape
        )
        return torch.cat((position_ids, last_position + offsets), dim=dim)

    def _align_features_for_cp(self, features: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Pad every packed document to the zig-zag block alignment."""
        if self.cp_size <= 1:
            return features

        alignment = 2 * self.cp_size
        aligned_features = []
        for feature in features:
            document_length = feature["input_ids"].size(-1)
            pad_size = (-document_length) % alignment
            if pad_size == 0:
                aligned_features.append(feature)
                continue

            aligned_feature = dict(feature)
            for key, value in feature.items():
                collate_info = self.collate_infos.get(key)
                if (
                    collate_info is None
                    or collate_info.pack_dim != -1
                    or collate_info.sp_pad_value is None
                    or not isinstance(value, torch.Tensor)
                    or value.size(collate_info.pack_dim) != document_length
                    or (key == "labels" and self.seq_classification)
                ):
                    continue

                if key == "position_ids":
                    aligned_feature[key] = self._pad_position_ids(value, collate_info.pack_dim, pad_size)
                else:
                    aligned_feature[key] = self.pad_feature_to_length(
                        value,
                        dim=collate_info.pack_dim,
                        pad_value=collate_info.sp_pad_value,
                        pad_size=pad_size,
                    )
            aligned_features.append(aligned_feature)
        return aligned_features

    def pad_feature_to_length(
        self,
        feature: Union[torch.Tensor, List[torch.Tensor]],
        dim: int = -1,
        pad_value: int = 0,
        pad_size: int = 0,
    ) -> torch.Tensor:
        pad_shape = list(feature.shape)
        pad_shape[dim] = pad_size
        pad = torch.full(pad_shape, fill_value=pad_value, dtype=feature.dtype, device=feature.device)
        return torch.cat((feature, pad), dim=dim)

    def pad_batch_to_length(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        seq_len = batch["input_ids"].shape[-1]
        assert seq_len <= self.pad_to_length, "pad_to_length must be >= packed sequence length."

        pad_len = self.pad_to_length - seq_len
        if pad_len == 0:
            return batch

        keys_to_pad = []
        for key in self.collate_infos.keys():
            if self.collate_infos[key].pack_dim == -1:
                keys_to_pad.append(key)

        for key in keys_to_pad:
            if key in batch:
                batch[key] = self.pad_feature_to_length(
                    batch[key],
                    dim=self.collate_infos[key].pack_dim,
                    pad_value=self.collate_infos[key].sp_pad_value,
                    pad_size=pad_len,
                )
        return batch

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        features = self._align_features_for_cp(features)
        batch = defaultdict(list)
        for feature in features:
            for key in feature.keys():
                batch[key].append(feature[key])

        for key in batch.keys():
            collate_info: DataCollateInfo = self.collate_infos.get(key, None)
            if collate_info is None:
                try:
                    if key.split("_")[0] in MODALITY:
                        batch[key] = torch.cat(batch[key], dim=0)
                    else:
                        batch[key] = default_collate(batch[key])
                except Exception:
                    # use List of tensor, for example: num, height, width, c in different resolution
                    pass
            else:
                pack_dim = collate_info.pack_dim

                # first token of packed sequence must be IGNORE_INDEX
                if key == "labels" and not self.seq_classification:
                    for i in range(1, len(batch[key])):
                        batch[key][i][0] = IGNORE_INDEX

                batch[key] = torch.cat(batch[key], dim=pack_dim)
                if pack_dim == -1:
                    batch[key] = batch[key].unsqueeze(0)

        linear_attn_tail_padding_length = 0
        if self.pad_to_length:
            input_ids_len_before = batch["input_ids"].shape[-1]
            batch = self.pad_batch_to_length(batch)
            linear_attn_tail_padding_length = max(0, batch["input_ids"].shape[-1] - input_ids_len_before)

        if not self.sp_enabled:
            add_flash_attention_kwargs_from_position_ids(batch, linear_attn_tail_padding_length)
            # No SP downstream → no sp-pad. Hand the packed batch to the
            # model-provided hook (if any), which derives ``multimodal_metadata``
            # from the packed ``*_grid_thw`` tensors using its own config. When
            # SP is enabled this is deferred to ``SequenceParallelCollator`` so
            # the hook sees the SP-padded batch + per-modality pad counts.
            if self.metadata_collate_func is not None:
                self.metadata_collate_func(batch, {"pixel_values": 0, "pixel_values_videos": 0})
        elif linear_attn_tail_padding_length:
            batch[_LINEAR_ATTN_TAIL_PADDING_LENGTH] = linear_attn_tail_padding_length
        return batch


@dataclass
class SequenceParallelCollator(DataCollator):
    collate_infos: Dict[str, DataCollateInfo] = field(default_factory=lambda: DEFAULT_DATA_COLLATE_INFO.copy())
    seq_classification: bool = (
        False  # whether the training task is sequence classification, if true, do not shift labels
    )
    # Model-provided hook (see ``MetadataCollateFunc``). ``None`` for text
    # models / pipelines without multimodal metadata — then this is a no-op.
    metadata_collate_func: Optional[MetadataCollateFunc] = None

    def __post_init__(self):
        ps = get_parallel_state()
        self.sp_size = ps.sp_size
        self.sp_rank = ps.sp_rank
        # USP (context-parallel / Ring-Attention) layout. When ``cp_size > 1`` the
        # sequence is split as: ``cp`` OUTER in zig-zag block order (for balanced
        # causal ring attention) and ``ulysses`` INNER as contiguous sub-chunks
        # (so the in-attention Ulysses all-to-all reassembles each cp region's
        # full sequence). See ``sequence_parallel.data.zigzag_reorder`` and the
        # ring branch in ``veomni/ops/kernels/attention``.
        self.cp_size = getattr(ps, "cp_size", 1) if getattr(ps, "cp_layout", "contiguous") == "zigzag" else 1
        self.ulysses_size = getattr(ps, "ulysses_size", self.sp_size)
        self.cp_rank = getattr(ps, "cp_rank", 0)
        self.ulysses_rank = getattr(ps, "ulysses_rank", self.sp_rank)
        # Per-document offsets (on the FULL pre-slice sequence) used by the USP
        # varlen path to zig-zag split each packed document independently across
        # ``cp``. Populated per-batch in ``__call__`` when ``cp_size > 1``.
        self._cp_cu_seqlens = None

    def sp_slice(self, key: str, feature: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if self.cp_size > 1:
            assert not isinstance(feature, list), (
                f"context-parallel (cp_size>1) does not support list feature {key!r} "
                "(multimodal packing under cp is unsupported)"
            )
            return self._usp_slice(feature, dim)
        if isinstance(feature, list):
            assert dim == 0, f"Only support dim=0 for {key} as it is a List"
            seq_length = len(feature)
            sp_chunk_size = seq_length // self.sp_size
            return feature[self.sp_rank * sp_chunk_size : (self.sp_rank + 1) * sp_chunk_size]
        else:
            seq_length = feature.size(dim)
            sp_chunk_size = seq_length // self.sp_size
            return feature.narrow(dim, self.sp_rank * sp_chunk_size, sp_chunk_size)

    def _usp_slice(self, feature: torch.Tensor, dim: int) -> torch.Tensor:
        """cp-outer (zig-zag) + ulysses-inner (contiguous) slice for this rank.

        For packed sequences (``self._cp_cu_seqlens`` set, more than one segment)
        each document is zig-zag split INDEPENDENTLY across ``cp`` so causal ring
        attention stays balanced per document. Otherwise the whole sequence is
        treated as one document (dense zig-zag).
        """
        from ..distributed.sequence_parallel.data import zigzag_reorder, zigzag_reorder_varlen

        cu = self._cp_cu_seqlens
        if cu is not None and cu.numel() > 2:
            reordered = zigzag_reorder_varlen(feature, cu, dim=dim, cp_size=self.cp_size)
        else:
            reordered = zigzag_reorder(feature, dim=dim, cp_size=self.cp_size)
        cp_chunk = reordered.size(dim) // self.cp_size
        cp_region = reordered.narrow(dim, self.cp_rank * cp_chunk, cp_chunk)
        uly_chunk = cp_region.size(dim) // self.ulysses_size
        return cp_region.narrow(dim, self.ulysses_rank * uly_chunk, uly_chunk).contiguous()

    def _compute_cp_cu_seqlens(
        self,
        batch: Dict[str, Any],
        known_tail_padding_length: int = 0,
    ) -> Optional["torch.Tensor"]:
        """Per-document offsets on the FULL SP-padded sequence for USP varlen.

        Document starts are the ``position_ids == 0`` indices (packing
        convention). Fixed-length and SP padding use ``pad_value == 0``, so every
        tail token would otherwise register as its own length-1 boundary; the
        trailing run is coalesced into a single segment (identical to how
        ``add_flash_attention_kwargs_from_position_ids`` handles it via
        ``coalesce_tail_padding_cu_seqlens``).

        Balanced ring attention requires EVERY document length (including the
        coalesced tail-pad segment) to be divisible by ``2 * cp_size`` so each
        document splits evenly into the ``2*cp_size`` zig-zag blocks. This is
        asserted here with an actionable error rather than deep inside the
        reorder helpers. Returns ``None`` when there is a single document (the
        dense zig-zag path handles that case).
        """
        position_ids = batch.get("position_ids")
        if position_ids is None:
            return None
        position_info = self.collate_infos["position_ids"]
        pack_dim = position_info.pack_dim
        pre_pad_len = position_ids.size(pack_dim)
        padded = self.sp_padding(
            "position_ids",
            position_ids,
            dim=pack_dim,
            pad_value=0,
            pad_scale=position_info.sp_pad_scale or 1,
        )
        tail_padding_length = known_tail_padding_length + padded.size(pack_dim) - pre_pad_len

        pos = padded
        if pos.dim() == 3:  # (b, dim, seq)
            pos = pos[:, 0, :]
        pos = pos.reshape(-1)
        total = pos.numel()
        starts = (pos == 0).nonzero().view(-1)
        cu = torch.cat(
            [
                starts.to(dtype=torch.int32, device=pos.device),
                torch.tensor([total], dtype=torch.int32, device=pos.device),
            ]
        )
        cu = torch.unique_consecutive(cu)
        # Fold fixed-length and SP padding into one tail segment so pad tokens do
        # not appear as length-1 documents.
        if tail_padding_length > 0:
            cu = coalesce_tail_padding_cu_seqlens(cu, tail_padding_length)
        if cu.numel() <= 2:
            return None

        seglens = (cu[1:] - cu[:-1]).tolist()
        n_blocks = 2 * self.cp_size
        bad = [seg for seg in seglens if seg % n_blocks != 0]
        if bad:
            raise ValueError(
                "USP context-parallel (cp_size>1) with packed/varlen data requires every "
                f"packed document length to be divisible by 2*cp_size ({n_blocks}); got document "
                f"lengths {seglens} (offending: {bad}). Pack your data so each document (and the "
                "SP-pad tail) aligns to 2*cp_size, or set cp_size=1 for arbitrary document lengths."
            )
        return cu

    def sp_padding(
        self,
        key: str,
        feature: Union[torch.Tensor, List[torch.Tensor]],
        dim: int = -1,
        pad_value: int = 0,
        pad_scale: int = 1,
    ) -> torch.Tensor:
        if isinstance(feature, List):
            assert dim == 0, f"Only support dim=0 for {key} as {key} is a List of Tensor"
            seq_length = len(feature)
        else:
            seq_length = feature.size(dim)

        # Under USP (cp_size>1) each cp rank owns 2 zig-zag blocks, so the
        # sequence must be divisible by ``2 * cp_size * ulysses_size`` (i.e.
        # ``2 * sp_size``) rather than just ``sp_size``.
        zigzag_factor = 2 if self.cp_size > 1 else 1
        scale_sp_size = self.sp_size * pad_scale * zigzag_factor
        sp_chunk_size = (seq_length + scale_sp_size - 1) // scale_sp_size
        pad_size = sp_chunk_size * scale_sp_size - seq_length
        if pad_size == 0:
            return feature

        if isinstance(feature, List):
            # if feature is uncatable, pad pad_size num feature[-1] to the List
            feature += [feature[-1]] * pad_size
            return feature
        else:
            pad_shape = list(feature.shape)
            pad_shape[dim] = pad_size
            pad = torch.full(pad_shape, fill_value=pad_value, dtype=feature.dtype, device=feature.device)
            return torch.cat((feature, pad), dim=dim)

    def __call__(self, batch: Dict[str, Union[torch.Tensor, List[torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        if not self.seq_classification:
            # shift labels
            labels = batch["labels"][..., 1:].contiguous()
            labels = F.pad(labels, (0, 1), "constant", IGNORE_INDEX)
            batch["labels"] = labels

        linear_attn_tail_padding_length = int(batch.pop(_LINEAR_ATTN_TAIL_PADDING_LENGTH, 0))

        # Track sp_pad sizes for pixel_values{,_videos} so the ViT metadata
        # ``cu_seqlens`` can be extended with the sp-pad tail entry (mirrors
        # how the text-side cu_seq_lens picks up sp-pad via the position_ids==0
        # convention in ``add_flash_attention_kwargs_from_position_ids``).
        vit_sp_pad: Dict[str, int] = {"pixel_values": 0, "pixel_values_videos": 0}

        # For USP varlen (cp_size>1) precompute per-document offsets on the FULL
        # SP-padded sequence so every feature is zig-zag split per document with
        # the SAME boundaries. position_ids is padded with the ``== 0`` boundary
        # convention, so document starts are exactly the ``position_ids == 0``
        # indices. Must be computed BEFORE any feature (incl. position_ids) is
        # sliced, matching constraint 13 (FA kwargs on full position_ids).
        self._cp_cu_seqlens = None
        try:
            if self.cp_size > 1:
                self._cp_cu_seqlens = self._compute_cp_cu_seqlens(batch, linear_attn_tail_padding_length)

            for key in batch.keys():
                collate_info: DataCollateInfo = self.collate_infos.get(key, None)
                if collate_info is None:
                    continue
                pack_dim = collate_info.pack_dim
                sp_slice = collate_info.sp_slice
                sp_pad_value = collate_info.sp_pad_value
                sp_pad_scale = collate_info.sp_pad_scale
                if sp_pad_value is not None:
                    # sp padding
                    pre_pad_len = len(batch[key]) if isinstance(batch[key], list) else batch[key].size(pack_dim)
                    batch[key] = self.sp_padding(
                        key,
                        batch[key],
                        dim=pack_dim,
                        pad_value=sp_pad_value,
                        pad_scale=sp_pad_scale,
                    )
                    post_pad_len = len(batch[key]) if isinstance(batch[key], list) else batch[key].size(pack_dim)
                    if key in vit_sp_pad:
                        vit_sp_pad[key] = post_pad_len - pre_pad_len
                    if key == "position_ids":
                        linear_attn_tail_padding_length += post_pad_len - pre_pad_len

                if sp_slice and key != "position_ids":  # position_ids should be sp sliced after precompute fa kwargs
                    # sp slice
                    batch[key] = self.sp_slice(key, batch[key], dim=pack_dim)

            add_flash_attention_kwargs_from_position_ids(batch, linear_attn_tail_padding_length)
            if self.cp_size > 1 and self._cp_cu_seqlens is not None:
                from ..distributed.sequence_parallel.data import prepare_usp_metadata

                batch.update(prepare_usp_metadata(self._cp_cu_seqlens, self.cp_size))

            batch["position_ids"] = self.sp_slice(
                "position_ids", batch["position_ids"], dim=self.collate_infos["position_ids"].pack_dim
            )
        finally:
            self._cp_cu_seqlens = None

        # Hand the SP-padded batch + per-modality sp-pad patch counts to the
        # model-provided hook, which derives ``multimodal_metadata`` (cu_seqlens,
        # window cu_seqlens, …) using its own config — including the sp-pad tail.
        # No-op for text models / third-party pipelines without a hook.
        if self.metadata_collate_func is not None:
            self.metadata_collate_func(batch, vit_sp_pad)

        return batch


@dataclass
class MainCollator(DataCollator):
    data_collate_info: Dict[str, Union[DataCollateInfo, tuple, Dict]] = field(default_factory=lambda: {})
    pad_to_length: bool = False
    seq_classification: bool = False
    metadata_collate_func: Optional[MetadataCollateFunc] = None

    """
    Data collator pipeline with a unified collate info.

    Args:
        data_collate_info:
            User config to override the default collate info.
        pad_to_length:
            Whether to pad sequence to a fixed length. Default is False.
            Under context parallelism, each document is first padded to a
            multiple of ``2 * cp_size``.
        seq_classification:
            If True, sequence classification task. Default is False.
        metadata_collate_func:
            Optional model-provided hook (``model.get_metadata_collate_func()``)
            that derives ``multimodal_metadata`` from the packed + SP-padded
            batch. ``None`` for text models. See ``MetadataCollateFunc``.
    """

    def __post_init__(self):
        """Build the ordered collation pipeline and merge model-specific field rules."""
        self.preforward_pipeline = []
        self.collate_infos: Dict[str, DataCollateInfo] = {}

        full_info = DEFAULT_DATA_COLLATE_INFO.copy()
        full_info.update(self.data_collate_info)

        for name, params in full_info.items():
            if isinstance(params, DataCollateInfo):
                self.collate_infos[name] = params
            elif isinstance(params, dict):
                self.collate_infos[name] = DataCollateInfo(**params)
            elif isinstance(params, tuple):
                self.collate_infos[name] = DataCollateInfo(*params)

        """attention_mask always pad 1
        VeOmni sp slice `input_ids` & `labels` while keeps the full sequence of `attention_mask`. This leads to wrong behavior of `create_causal_mask` in transformers.
        `create_causal_mask` will slice the `attention_mask` to `attention_mask[-len(input_ids):]`.
        refer to https://github.com/huggingface/transformers/blob/bdc85cb85c8772d37aa29ce447860b44d7fad6ef/src/transformers/masking_utils.py#L770
        So VeOmni make sure attention_mask is all_ones when using flash_attn, and precalculate the position_ids & cu_seqlens & max_seqlens.
        """
        assert self.collate_infos["attention_mask"].sp_pad_value == 1

        self.preforward_pipeline.append(PrecomputePositionIDsCollator())
        self.preforward_pipeline.append(
            PackingCollator(
                collate_infos=self.collate_infos,
                pad_to_length=self.pad_to_length,
                seq_classification=self.seq_classification,
                metadata_collate_func=self.metadata_collate_func,
            )
        )
        if get_parallel_state().sp_enabled:
            self.preforward_pipeline.append(
                SequenceParallelCollator(
                    collate_infos=self.collate_infos,
                    seq_classification=self.seq_classification,
                    metadata_collate_func=self.metadata_collate_func,
                )
            )
        logger.info_rank0(self.log_collate_infos())

    def __call__(self, micro_batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        for preforward_func in self.preforward_pipeline:
            micro_batch = preforward_func(micro_batch)
        return micro_batch

    def log_collate_infos(self) -> None:
        sample_info = next(iter(self.collate_infos.values()))
        fields = list(asdict(sample_info).keys())

        header = ["name"] + fields

        row_format = "{:<25}" + "{:<18}" * len(fields)

        log_str = ""
        log_str += "\n" + "=" * (25 + 18 * len(fields)) + "\n"
        log_str += "Main Collate Configuration\n"
        log_str += "-" * (25 + 18 * len(fields)) + "\n"

        log_str += row_format.format(*header) + "\n"
        log_str += "-" * (25 + 18 * len(fields)) + "\n"

        for name, info in self.collate_infos.items():
            row_data = [name] + [str(getattr(info, f)) for f in fields]
            log_str += row_format.format(*row_data) + "\n"

        log_str += "=" * (25 + 18 * len(fields)) + "\n"
        return log_str


@dataclass
class PostCollator(DataCollator):
    def __init__(self):
        self.postforward_pipeline = []
        self.compute_seqlens_func = SeqlensComputePostCollator()
        self.postforward_pipeline.append(PackingPostCollator())

    def __call__(self, outputs: ModelOutput, micro_batch: Dict[str, torch.Tensor]):
        seq_lens = self.compute_seqlens_func(micro_batch)
        for postforward_func in self.postforward_pipeline:
            outputs = postforward_func(outputs, seq_lens, micro_batch)
        return outputs


@dataclass
class SeqlensComputePostCollator(DataCollator):
    def __call__(self, micro_batch: Dict[str, torch.Tensor]):
        tail_padding_length = micro_batch.get("tail_padding_length")
        seq_lens = valid_seqlens_from_cu_seqlens(
            micro_batch["cu_seq_lens_q"],
            tail_padding_length=int(tail_padding_length) if tail_padding_length is not None else None,
        ).tolist()
        return seq_lens


@dataclass
class PackingPostCollator(DataCollator):
    def __call__(self, outputs: ModelOutput, seq_lens, micro_batch: Optional[Dict[str, torch.Tensor]] = None):
        logits = outputs.logits
        if get_parallel_state().sp_enabled:
            logits = gather_outputs(logits, gather_dim=0, group=get_parallel_state().sp_group)
            logits = undo_zigzag_for_batch(logits, micro_batch, dim=0)
            logits = logits[: sum(seq_lens)]  # remove sp padding
        logits_list = logits.split(seq_lens, dim=0)
        outputs.logits = logits_list
        return outputs
