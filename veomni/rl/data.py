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

"""Generic RL input preprocessing, dynamic VLM masking, and SP/FP8 padding.

Designed to run on CPU before H2D transfer so the training hot path avoids
implicit GPU-CPU ``.item()`` synchronizations and eliminates hardcoded
model-specific token ID lookup tables.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from ..utils.seqlen_pos_transform_utils import prepare_fa_kwargs_from_position_ids


def compute_alignment_factor(
    sp_size: int = 1,
    *,
    enable_fp8: bool = False,
    fp8_alignment: int = 16,
    bucket_size: int = 0,
) -> int:
    """Compute the required packed sequence length multiple.

    Returns ``lcm(sp_size, fp8_alignment if enable_fp8 else 1)``, lifted to a
    multiple of ``bucket_size`` when ``bucket_size > 0``.
    """
    sp_size = max(1, int(sp_size))
    fp8_mul = max(1, int(fp8_alignment)) if enable_fp8 else 1
    align = math.lcm(sp_size, fp8_mul)
    if bucket_size and bucket_size > 0:
        align = math.lcm(align, int(bucket_size))
    return align


def compute_pad_size(
    seq_len: int,
    *,
    sp_size: int = 1,
    enable_fp8: bool = False,
    fp8_alignment: int = 16,
    bucket_size: int = 0,
) -> int:
    """Return number of pad tokens needed to reach the alignment multiple."""
    align = compute_alignment_factor(
        sp_size=sp_size,
        enable_fp8=enable_fp8,
        fp8_alignment=fp8_alignment,
        bucket_size=bucket_size,
    )
    rem = seq_len % align
    return 0 if rem == 0 else (align - rem)


def resolve_vlm_token_ids(config: Any) -> tuple[int | None, int | None]:
    """Dynamically resolve ``(image_token_id, video_token_id)`` from ``config``.

    Inspects top-level and nested text/vision configs instead of maintaining a
    hardcoded ``VL_TYPE2INDEX`` table.
    """
    candidates = [config]
    for attr in ("text_config", "vision_config", "thinker_config", "language_model"):
        sub = getattr(config, attr, None)
        if sub is not None:
            candidates.append(sub)

    image_token_id = None
    video_token_id = None
    for cfg in candidates:
        if image_token_id is None:
            for key in ("image_token_id", "image_token_index"):
                val = getattr(cfg, key, None)
                if val is not None:
                    image_token_id = int(val)
                    break
        if video_token_id is None:
            for key in ("video_token_id", "video_token_index"):
                val = getattr(cfg, key, None)
                if val is not None:
                    video_token_id = int(val)
                    break
    return image_token_id, video_token_id


def prepare_packed_fa_kwargs(position_ids: torch.Tensor) -> dict[str, Any]:
    """Compute FlashAttention varlen kwargs from 2D ``[1, T]`` or 3D mRoPE ``[D, 1, T]`` positions."""
    if position_ids.dim() == 2:
        fa_position_ids = position_ids
    elif position_ids.dim() == 3:
        if position_ids.shape[1] == 1:
            fa_position_ids = position_ids[0]
        else:
            raise ValueError(
                f"Unsupported 3D position_ids shape {tuple(position_ids.shape)}; expected (rope_dim, 1, total_nnz)."
            )
    else:
        raise ValueError(f"Unsupported position_ids rank {position_ids.dim()}; expected 2 or 3.")

    (cu_seq_lens_q, cu_seq_lens_k), (max_length_q, max_length_k) = prepare_fa_kwargs_from_position_ids(fa_position_ids)
    return {
        "cu_seq_lens_q": cu_seq_lens_q,
        "cu_seq_lens_k": cu_seq_lens_k,
        "max_length_q": int(max_length_q),
        "max_length_k": int(max_length_k),
    }


def _pad_last_seq_dim(
    tensor: torch.Tensor, pad_size: int, pad_value: int | float = 0, seq_dim: int = -1
) -> torch.Tensor:
    if pad_size <= 0:
        return tensor
    ndim = tensor.ndim
    dim = seq_dim if seq_dim >= 0 else ndim + seq_dim
    pad_shape = list(tensor.shape)
    pad_shape[dim] = pad_size
    pad_tensor = torch.full(pad_shape, pad_value, dtype=tensor.dtype, device=tensor.device)
    return torch.cat([tensor, pad_tensor], dim=dim)


@dataclass
class PackedRLBatchMeta:
    """Metadata required to strip SP/FP8 padding and restore per-sample shapes."""

    orig_total_tokens: int
    padded_total_tokens: int
    pad_size: int
    sp_size: int
    sp_rank: int
    seq_lens: list[int]
    alignment: int


def pack_and_pad_rl_inputs(
    input_ids: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    routed_experts: torch.Tensor | None = None,
    sampling_mask: torch.Tensor | None = None,
    model_config: Any | None = None,
    sp_size: int = 1,
    sp_rank: int = 0,
    enable_fp8: bool = False,
    fp8_alignment: int = 16,
    pad_to_length: bool = False,
    pad_to_length_bucket: int = 0,
    ignore_index: int = -100,
) -> tuple[dict[str, Any], PackedRLBatchMeta]:
    """Pack dense or already-packed RL inputs, compute FA/VLM metadata, and pad for SP/FP8.

    All length computations run on CPU tensors when inputs are on CPU, avoiding
    GPU-CPU ``.item()`` stalls on the training hot path.
    """
    if input_ids.dim() == 2 and attention_mask is not None:
        keep = attention_mask.bool()
        seq_lens = keep.sum(dim=-1).tolist()
        packed_ids = input_ids[keep].unsqueeze(0)
        if position_ids is None:
            pos_list = [torch.arange(L, dtype=torch.long, device=input_ids.device) for L in seq_lens]
            packed_pos = torch.cat(pos_list, dim=0).unsqueeze(0) if pos_list else torch.empty((1, 0), dtype=torch.long)
        elif position_ids.dim() == 3:
            # [B, rope_dim, S] or [rope_dim, B, S]
            if position_ids.shape[0] == input_ids.shape[0]:
                # [B, rope_dim, S] -> [rope_dim, 1, total_nnz]
                pieces = [position_ids[b, :, keep[b]] for b in range(input_ids.shape[0])]
                packed_pos = torch.cat(pieces, dim=-1).unsqueeze(1)
            else:
                # [rope_dim, B, S] -> [rope_dim, 1, total_nnz]
                pieces = [position_ids[:, b, keep[b]] for b in range(input_ids.shape[0])]
                packed_pos = torch.cat(pieces, dim=-1).unsqueeze(1)
        else:
            packed_pos = position_ids[keep].unsqueeze(0)

        packed_labels = labels[keep].unsqueeze(0) if labels is not None else packed_ids.clone()
        if shift_labels is not None:
            packed_shift = shift_labels[keep].unsqueeze(0)
        else:
            # Causal roll per sequence so boundaries never leak across packed rows.
            rolled_rows = []
            offset = 0
            for L in seq_lens:
                row_ids = packed_labels[0, offset : offset + L]
                if L > 1:
                    rolled = torch.cat([row_ids[1:], row_ids.new_full((1,), ignore_index)])
                else:
                    rolled = row_ids.new_full((L,), ignore_index)
                rolled_rows.append(rolled)
                offset += L
            packed_shift = torch.cat(rolled_rows, dim=0).unsqueeze(0) if rolled_rows else packed_labels.clone()

        packed_experts = routed_experts[keep] if routed_experts is not None else None
        packed_sm = sampling_mask[keep].unsqueeze(0) if sampling_mask is not None else None
    else:
        # Already packed: [1, T]
        packed_ids = input_ids if input_ids.dim() == 2 else input_ids.unsqueeze(0)
        total_t = packed_ids.shape[-1]
        if position_ids is None:
            packed_pos = torch.arange(total_t, dtype=torch.long, device=packed_ids.device).unsqueeze(0)
        else:
            packed_pos = position_ids if position_ids.dim() >= 2 else position_ids.unsqueeze(0)
        packed_labels = labels if labels is not None else packed_ids.clone()
        if packed_labels.dim() == 1:
            packed_labels = packed_labels.unsqueeze(0)
        if shift_labels is not None:
            packed_shift = shift_labels if shift_labels.dim() == 2 else shift_labels.unsqueeze(0)
        else:
            packed_shift = F.pad(packed_labels[..., 1:], (0, 1), value=ignore_index)
        packed_experts = routed_experts
        packed_sm = sampling_mask
        seq_lens = [total_t]

    orig_total = int(packed_ids.shape[-1])
    bucket = pad_to_length_bucket if pad_to_length else 0
    alignment = compute_alignment_factor(
        sp_size=sp_size,
        enable_fp8=enable_fp8,
        fp8_alignment=fp8_alignment,
        bucket_size=bucket,
    )
    pad_size = compute_pad_size(
        orig_total,
        sp_size=sp_size,
        enable_fp8=enable_fp8,
        fp8_alignment=fp8_alignment,
        bucket_size=bucket,
    )

    if pad_size > 0:
        packed_ids = _pad_last_seq_dim(packed_ids, pad_size, pad_value=0, seq_dim=-1)
        packed_pos = _pad_last_seq_dim(packed_pos, pad_size, pad_value=0, seq_dim=-1)
        packed_labels = _pad_last_seq_dim(packed_labels, pad_size, pad_value=ignore_index, seq_dim=-1)
        packed_shift = _pad_last_seq_dim(packed_shift, pad_size, pad_value=ignore_index, seq_dim=-1)
        if packed_experts is not None:
            packed_experts = _pad_last_seq_dim(packed_experts, pad_size, pad_value=-1, seq_dim=0)
        if packed_sm is not None:
            packed_sm = _pad_last_seq_dim(packed_sm, pad_size, pad_value=True, seq_dim=-2)

    fa_kwargs = prepare_packed_fa_kwargs(packed_pos)

    model_inputs: dict[str, Any] = {
        "input_ids": packed_ids,
        "position_ids": packed_pos,
        "labels": packed_labels,
        "shift_labels": packed_shift,
        **fa_kwargs,
    }

    if model_config is not None:
        image_token_id, video_token_id = resolve_vlm_token_ids(model_config)
        if image_token_id is not None:
            model_inputs["image_mask"] = packed_ids == image_token_id
        if video_token_id is not None:
            model_inputs["video_mask"] = packed_ids == video_token_id

    if packed_experts is not None:
        model_inputs["routed_experts"] = packed_experts
    if packed_sm is not None:
        model_inputs["sampling_mask"] = packed_sm

    # Slice along sequence dim if SP is active.
    if sp_size > 1:
        chunk_len = packed_ids.shape[-1] // sp_size
        start = sp_rank * chunk_len
        for key in ("input_ids", "position_ids", "labels", "shift_labels", "image_mask", "video_mask"):
            if key in model_inputs and isinstance(model_inputs[key], torch.Tensor):
                model_inputs[key] = model_inputs[key].narrow(-1, start, chunk_len).contiguous()
        if "routed_experts" in model_inputs:
            model_inputs["routed_experts"] = model_inputs["routed_experts"].narrow(0, start, chunk_len).contiguous()
        if "sampling_mask" in model_inputs:
            model_inputs["sampling_mask"] = model_inputs["sampling_mask"].narrow(-2, start, chunk_len).contiguous()

    meta = PackedRLBatchMeta(
        orig_total_tokens=orig_total,
        padded_total_tokens=orig_total + pad_size,
        pad_size=pad_size,
        sp_size=sp_size,
        sp_rank=sp_rank,
        seq_lens=seq_lens,
        alignment=alignment,
    )
    return model_inputs, meta


def strip_rl_padding(tensor: torch.Tensor, meta: PackedRLBatchMeta, *, seq_dim: int = -1) -> torch.Tensor:
    """Strip trailing SP/FP8 padding from a gathered packed output tensor."""
    if meta.pad_size <= 0:
        return tensor
    return tensor.narrow(seq_dim, 0, meta.orig_total_tokens)
