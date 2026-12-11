# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""SP-aware FlexAttention mask builder."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.nn.attention.flex_attention import BlockMask, create_block_mask
from transformers.masking_utils import (
    and_masks,
    bidirectional_mask_function,
    causal_mask_function,
    or_masks,
    padding_mask_function,
    prepare_padding_mask,
)


try:
    from transformers.masking_utils import fast_all
except ImportError:
    def fast_all(x: torch.Tensor) -> bool:
        return bool(x.all().item())

from .....utils.device import get_gpu_compute_capability, is_nvidia_cuda_device
from ..ulysses import should_apply_ulysses, ulysses_mask_lengths
from .packed import packed_mask_function


_COMPILED_CREATE_BLOCK_MASK = None
_SM100_BLOCK_SIZE = (256, 128)
_DEFAULT_BLOCK_SIZE = 128


def _flex_block_size(device: torch.device | str | int | None) -> int | tuple[int, int]:
    """Use FA4's SM100 Q tile, and retain the default size elsewhere."""
    if is_nvidia_cuda_device(device):
        if get_gpu_compute_capability(device) >= 100:
            return _SM100_BLOCK_SIZE
    return _DEFAULT_BLOCK_SIZE


def _compiled_create_block_mask():
    """Return a cached ``torch.compile(create_block_mask)``."""
    global _COMPILED_CREATE_BLOCK_MASK
    if _COMPILED_CREATE_BLOCK_MASK is None:
        _COMPILED_CREATE_BLOCK_MASK = torch.compile(create_block_mask)
    return _COMPILED_CREATE_BLOCK_MASK


def _create_block_mask(*args, **kwargs):
    """Compiled ``create_block_mask`` with HF's deprecated ``_compile`` forced off."""
    kwargs["_compile"] = False
    return _compiled_create_block_mask()(*args, **kwargs)


def _eager_create_block_mask(*args, **kwargs):
    """Eager ``create_block_mask`` with HF's deprecated ``_compile`` forced off."""
    kwargs["_compile"] = False
    return create_block_mask(*args, **kwargs)


def _tensor_offset_mask(
    mask_function: Callable, q_offset: int, kv_offset: int, *, device, q_length, kv_length
) -> Callable:
    """Preserve HF's absolute coordinates without capturing Python offsets."""
    if q_offset == 0 and kv_offset == 0:
        return mask_function
    q_offsets = torch.tensor([q_offset], device=device, dtype=torch.int64).expand(q_length)
    k_offsets = torch.tensor([kv_offset], device=device, dtype=torch.int64).expand(kv_length)

    def offset_mask(batch_idx, head_idx, q_idx, kv_idx):
        """Read offsets from an indexed device buffer for dynamic FLASH."""
        return mask_function(
            batch_idx,
            head_idx,
            q_idx + q_offsets[q_idx].to(q_idx.dtype),
            kv_idx + k_offsets[kv_idx].to(kv_idx.dtype),
        )

    return offset_mask


def flex_attention_mask_builder(
    batch_size: int,
    q_length: int,
    kv_length: int,
    q_offset: int = 0,
    kv_offset: int = 0,
    mask_function: Callable = causal_mask_function,
    attention_mask: torch.Tensor | None = None,
    skip_ulysses: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    compile_block_mask: bool = True,
    **kwargs,
) -> BlockMask:
    """Build an SP-aware native BlockMask without replacing HF module globals.

    Expand local lengths to the Ulysses-global sequence only when the
    adapter would gather Q/K/V itself: ``ulysses_size > 1`` and not
    ``skip_ulysses``. Callers that already gathered pass
    ``skip_ulysses=True``, so the lengths already passed in are the
    effective/global ones and the mask is built at that scale. Explicit
    cumulative lengths are sufficient packed-sequence metadata and do not
    require an additional 2D mask.
    Canonical masks can be rebuilt from global lengths; custom predicates
    require global metadata.

    ``create_block_mask`` is compiled by default so the eager dense
    ``[B, H, Q, KV]`` materialization can be fused. Pass
    ``compile_block_mask=False`` to keep the uncompiled path.

    Keep ``mask_function`` a fixed predicate. Put per-step geometry in
    captured tensors (document ids, span ids, ``cu_seqlens``) and reuse the
    same callable. Captured Python constants can specialize static FA4
    programs or be rejected by dynamic FLASH lowering. A new closure that
    bakes changing range endpoints as ints can retrace or fail on new layouts.

    A packed prefix-plus-causal mask can keep one callable and refresh two
    ``int32 [S]`` buffers each step::

        def mask_mod(batch_idx, head_idx, q_idx, kv_idx):
            same_document = document_ids[q_idx] == document_ids[kv_idx]
            causal = q_idx >= kv_idx
            same_full_span = (full_span_ids[q_idx] >= 0) & (
                full_span_ids[q_idx] == full_span_ids[kv_idx]
            )
            return same_document & (causal | same_full_span)
    """
    sliding_window = kwargs.pop("sliding_window", None)
    or_mask_function = kwargs.pop("or_mask_function", None)
    and_mask_function = kwargs.pop("and_mask_function", None)
    if cu_seqlens_k is None:
        cu_seqlens_k = kwargs.pop("cu_seq_lens_k", None)
    device = kwargs.get("device", attention_mask.device if attention_mask is not None else "cpu")
    if should_apply_ulysses(skip_ulysses=skip_ulysses):
        if q_offset != 0 or kv_offset != 0:
            raise ValueError("FlexAttention with Ulysses does not support cached mask offsets.")
        if (
            attention_mask is None
            and cu_seqlens is None
            and (
                mask_function not in (causal_mask_function, bidirectional_mask_function)
                or or_mask_function is not None
                or and_mask_function is not None
            )
        ):
            raise ValueError(
                "FlexAttention with Ulysses requires full-sequence metadata for a custom mask function; "
                "pass a 2D attention mask or cu_seqlens."
            )
        if attention_mask is not None and attention_mask.ndim != 2:
            raise ValueError("FlexAttention with Ulysses requires a full-sequence 2D attention mask.")

        full_q_length, full_kv_length = ulysses_mask_lengths(
            q_length,
            kv_length,
            None if attention_mask is None else attention_mask.shape[-1],
        )
        if attention_mask is not None and attention_mask.shape[-1] != full_kv_length:
            raise ValueError(
                "FlexAttention with Ulysses requires the full attention-mask sequence length to equal "
                f"the post-Ulysses key length, got attention_mask.shape[-1]={attention_mask.shape[-1]} "
                f"and expected {full_kv_length}."
            )
        q_length, kv_length = full_q_length, full_kv_length
        q_offset = kv_offset = 0

    if sliding_window is not None:
        # FLASH's pinned codegen requires a tensor-derived index even for a
        # uniform value. Expand a one-element allocation over absolute Q/K
        # coordinates, including packed Q positions mapped into K documents.
        window = torch.tensor([sliding_window], device=device, dtype=torch.int64).expand(
            max(q_length + max(q_offset, 0), kv_length + max(kv_offset, 0))
        )
        if mask_function is bidirectional_mask_function:

            def window_mask(batch_idx, head_idx, q_idx, kv_idx):
                """Keep the symmetric window bound in indexed device metadata, not a Python capture."""
                bound = window[q_idx]
                return (kv_idx >= q_idx - bound) & (kv_idx <= q_idx + bound)

        else:

            def window_mask(batch_idx, head_idx, q_idx, kv_idx):
                """Keep the window bound in indexed device metadata, not a Python capture."""
                return kv_idx > q_idx - window[q_idx]

        mask_function = and_masks(mask_function, window_mask)
    if or_mask_function is not None:
        mask_function = or_masks(mask_function, or_mask_function)
    if and_mask_function is not None:
        mask_function = and_masks(mask_function, and_mask_function)
    if cu_seqlens is not None:
        mask_function = packed_mask_function(
            mask_function=mask_function,
            q_length=q_length,
            kv_length=kv_length,
            q_offset=q_offset,
            kv_offset=kv_offset,
            cu_seqlens=cu_seqlens,
            cu_seqlens_k=cu_seqlens_k,
            device=device,
            batch_size=batch_size,
        )

    # Match the pinned HF padding/offset composition. Keep the all-valid
    # fast path, including its behavior for short all-valid padding masks.
    if attention_mask is not None and not fast_all(attention_mask):
        padding_mask = prepare_padding_mask(attention_mask, kv_length, kv_offset)
        mask_function = and_masks(mask_function, padding_mask_function(padding_mask))
    mask_function = _tensor_offset_mask(
        mask_function, q_offset, kv_offset, device=device, q_length=q_length, kv_length=kv_length
    )
    builder = _create_block_mask if compile_block_mask else _eager_create_block_mask
    return builder(
        mask_mod=mask_function,
        B=batch_size,
        H=None,
        Q_LEN=q_length,
        KV_LEN=kv_length,
        device=device,
        BLOCK_SIZE=_flex_block_size(device),
    )
