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

"""Shared helpers for attention adapters and mask builders."""

import weakref
from collections.abc import Callable, Sequence

import torch


_SDPA_CU_SEQLENS_KEYS = ("cu_seqlens", "cu_seqlens_q", "cu_seqlens_k", "cu_seq_lens_q", "cu_seq_lens_k")
_SDPA_PACKED_METADATA_KEYS = (*_SDPA_CU_SEQLENS_KEYS, "max_length_q", "max_length_k", "max_seqlen_q", "max_seqlen_k")
_HOST_SLICE_KEYS = ("packed_sequence_slices", "packed_sequence_slices_k")
_FA_CU_SEQLENS_KEYS = ("cu_seq_lens_q", "cu_seq_lens_k", "cu_seqlens_q", "cu_seqlens_k")
# One forward usually carries one or two distinct cu_seqlens tensors, shared by
# Q and K and reused across layers. 16 is that budget, not a prefix-cache size.
# The list is unlocked and process-global: interleaved forwards still return
# the right copy or miss and copy again. They do not corrupt each other.
_NPU_HOST_CU_SEQLENS_CACHE_MAX = 16
# Trainable tensors key on ``_version``. Inference tensors have no version
# counter, so they key on storage identity and are not rewritten in place.
# Shape and dtype stay in that key so two views of one storage do not collide.
_HostCacheKey = int | tuple[int, tuple[int, ...], torch.dtype]
_NPU_HOST_CU_SEQLENS_CACHE: list[tuple[weakref.ref[torch.Tensor], _HostCacheKey, torch.Tensor]] = []


def _host_cache_key(tensor: torch.Tensor) -> _HostCacheKey:
    """Key a host copy without reading ``_version`` on an inference tensor."""
    if tensor.is_inference():
        return (tensor.data_ptr(), tuple(tensor.shape), tensor.dtype)
    return tensor._version


def _cached_cpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Return a CPU copy of ``tensor``, reusing a cached copy across layers."""
    if tensor.device.type == "cpu":
        return tensor
    key = _host_cache_key(tensor)
    alive: list[tuple[weakref.ref[torch.Tensor], _HostCacheKey, torch.Tensor]] = []
    cached: torch.Tensor | None = None
    for ref, cached_key, cpu_tensor in _NPU_HOST_CU_SEQLENS_CACHE:
        owner = ref()
        if owner is None:
            continue
        alive.append((ref, cached_key, cpu_tensor))
        if owner is tensor and cached_key == key:
            cached = cpu_tensor
    if cached is not None:
        _NPU_HOST_CU_SEQLENS_CACHE[:] = alive
        return cached
    cpu_tensor = tensor.detach().cpu()
    alive.append((weakref.ref(tensor), key, cpu_tensor))
    if len(alive) > _NPU_HOST_CU_SEQLENS_CACHE_MAX:
        alive = alive[-_NPU_HOST_CU_SEQLENS_CACHE_MAX:]
    _NPU_HOST_CU_SEQLENS_CACHE[:] = alive
    return cpu_tensor


def ensure_npu_host_cu_seqlens(kwargs: dict, device_type: str) -> dict:
    """Cache host copies of FlashAttention varlen ``cu_seq_lens_*`` on Ascend NPU.

    Ascend ``npu_fusion_attention`` consumes host-resident cumulative lengths.
    Hugging Face's own NPU flash attention already copies these tensors to the
    host. This helper keeps that copy so one forward does not repeat the
    transfer at every layer. Inference tensors have no ``_version``, so those
    copies are keyed by storage identity instead.
    """
    if device_type != "npu":
        return kwargs
    updated: dict | None = None
    for key in _FA_CU_SEQLENS_KEYS:
        value = kwargs.get(key)
        if torch.is_tensor(value) and value.device.type != "cpu":
            if updated is None:
                updated = dict(kwargs)
            updated[key] = _cached_cpu_tensor(value)
    return kwargs if updated is None else updated


def has_isolating_attention_mask(attention_mask: torch.Tensor | None) -> bool:
    """Return True when ``attention_mask`` is a 3-D/4-D dense mask."""
    return torch.is_tensor(attention_mask) and attention_mask.ndim >= 3


def _strip_host_slices(kwargs: dict) -> dict:
    """Drop the host slice metadata on the paths that do not split by segment.

    ``packed_split_attention_forward`` pops both keys itself; stripping them on
    the single-forward paths keeps the kwargs handed to the backend identical
    whether or not the batch was split.
    """
    if not any(key in kwargs for key in _HOST_SLICE_KEYS):
        return kwargs
    return {key: value for key, value in kwargs.items() if key not in _HOST_SLICE_KEYS}


def _lengths_from_packed_slices(
    slices: Sequence[tuple[int, int]],
    *,
    cu_seqlens: torch.Tensor,
    name: str,
) -> list[int]:
    """Validate host slices against ``cu_seqlens`` without a device sync.

    ``cu_seqlens.numel()`` is host-side shape metadata, so stale, overlapping or
    shifted slices cannot silently replace the segments the tensors describe.
    """
    expected = cu_seqlens.numel() - 1
    if len(slices) != expected:
        raise ValueError(f"{name} has {len(slices)} segments, but cu_seqlens has {expected}.")
    lengths: list[int] = []
    cursor = 0
    for start, end in slices:
        if start != cursor or end <= start:
            raise ValueError(
                f"{name} must be contiguous positive slices starting at 0; got {(start, end)} at offset {cursor}."
            )
        lengths.append(end - start)
        cursor = end
    return lengths


def strip_sdpa_packed_metadata(
    kwargs: dict,
    *,
    batch_size: int,
    dense_mask: torch.Tensor | None,
) -> dict:
    """Drop packed/varlen arguments absent from the SDPA API.

    The collator always emits this metadata. It is dropped when it describes
    at most one segment per batch row, or when ``dense_mask`` is a 3-D/4-D
    mask, which the caller built to isolate the segments. Several segments in
    a row without such a mask would attend across samples, so that raises.
    Dense mask contents are not inspected.
    """
    packed = [name for name in _SDPA_PACKED_METADATA_KEYS if kwargs.get(name) is not None]
    if not packed:
        return _strip_host_slices(kwargs)
    multi_segment = [
        name
        for name in _SDPA_CU_SEQLENS_KEYS
        if torch.is_tensor(kwargs.get(name)) and kwargs[name].numel() - 1 > batch_size
    ]
    if multi_segment and not has_isolating_attention_mask(dense_mask):
        raise ValueError(
            "Dense attention received packed metadata with several segments per row ("
            + ", ".join(multi_segment)
            + ") but no dense attention mask that isolates them. Build one with "
            "packed_causal_mask or use a packed-capable attention implementation."
        )
    return _strip_host_slices({key: value for key, value in kwargs.items() if key not in packed})


def extract_packed_varlen_cu_seqlens(
    kwargs: dict,
    *,
    batch_size: int,
    attention_mask: torch.Tensor | None,
) -> tuple[dict, tuple[torch.Tensor | None, torch.Tensor | None] | None]:
    """Extract multi-segment ``cu_seqlens`` for unmasked varlen splitting or strip packed metadata.

    When ``attention_mask`` is a 3-D/4-D dense mask or the cumulative lengths
    describe at most one segment per batch row, packed metadata is dropped and
    ``None`` is returned so the caller runs a single attention forward. When
    ``attention_mask is None`` and ``batch_size == 1`` with multiple segments,
    packed metadata is stripped from ``kwargs`` and
    ``(cu_seqlens_q, cu_seqlens_k)`` is returned for chunked varlen execution.
    Multi-segment metadata with a 2-D mask or ``batch_size != 1`` is rejected
    via :func:`strip_sdpa_packed_metadata`.
    """
    packed = [name for name in _SDPA_PACKED_METADATA_KEYS if kwargs.get(name) is not None]
    if not packed:
        return _strip_host_slices(kwargs), None

    multi_segment = [
        name
        for name in _SDPA_CU_SEQLENS_KEYS
        if torch.is_tensor(kwargs.get(name)) and kwargs[name].numel() - 1 > batch_size
    ]
    if not multi_segment or has_isolating_attention_mask(attention_mask):
        return _strip_host_slices({key: value for key, value in kwargs.items() if key not in packed}), None

    if attention_mask is not None or batch_size != 1:
        return strip_sdpa_packed_metadata(kwargs, batch_size=batch_size, dense_mask=attention_mask), None

    cu_seqlens = kwargs.get("cu_seqlens")
    cu_q = kwargs.get("cu_seq_lens_q")
    if cu_q is None:
        cu_q = kwargs.get("cu_seqlens_q")
    if cu_q is None:
        cu_q = cu_seqlens

    cu_k = kwargs.get("cu_seq_lens_k")
    if cu_k is None:
        cu_k = kwargs.get("cu_seqlens_k")
    if cu_k is None:
        cu_k = cu_seqlens

    for name, tensor in (("cu_seqlens_q", cu_q), ("cu_seqlens_k", cu_k)):
        if tensor is not None and (not torch.is_tensor(tensor) or tensor.ndim != 1 or tensor.numel() < 2):
            raise ValueError(f"{name} must be a 1-D tensor with at least 2 elements.")

    if cu_q is not None and cu_k is not None and cu_q.numel() != cu_k.numel():
        raise ValueError(
            "Packed varlen attention requires the same number of query and key segments, "
            f"got {cu_q.numel() - 1} and {cu_k.numel() - 1}."
        )

    cleaned = {key: value for key, value in kwargs.items() if key not in packed}
    return cleaned, (cu_q, cu_k)


def _cu_seqlens_segment_lengths(cu_seqlens: torch.Tensor) -> list[int]:
    """Return packed segment lengths, reusing precomputed host metadata when attached."""
    cached = getattr(cu_seqlens, "_segment_lengths", None)
    if cached is not None:
        return list(cached)
    return (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()


def packed_split_attention_forward(
    forward_fn: Callable,
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Split packed ``[1, H, S, D]`` Q/K/V by ``cu_seqlens`` and run ``forward_fn`` per segment.

    The collator also passes host ``packed_sequence_slices`` /
    ``packed_sequence_slices_k`` metadata; when present it drives the split so
    no GPU ``cu_seqlens`` tensor is copied back to the host per layer. The
    ``.tolist()`` fallback only runs for callers without that metadata.
    """
    if kwargs.get("position_bias") is not None:
        raise ValueError("Packed varlen attention splitting does not support position_bias.")
    if query.shape[0] != 1 or key.shape[0] != 1 or value.shape[0] != 1:
        raise ValueError(
            "Packed varlen attention requires batch_size == 1 for query, key, and value; "
            f"got query={query.shape[0]}, key={key.shape[0]}, value={value.shape[0]}."
        )
    if key.shape[2] != value.shape[2]:
        raise ValueError(
            "Packed varlen attention requires matching key and value sequence lengths; "
            f"got key={key.shape[2]}, value={value.shape[2]}."
        )
    if cu_seqlens_q is None or cu_seqlens_k is None:
        if query.shape[2] != key.shape[2]:
            raise ValueError(
                "Packed varlen attention with query_length != kv_length requires both query and key cu_seqlens."
            )
        shared = cu_seqlens_q if cu_seqlens_q is not None else cu_seqlens_k
        if shared is None:
            raise ValueError("Packed varlen attention requires cu_seqlens.")
        cu_seqlens_q = shared
        cu_seqlens_k = shared

    slices_q = kwargs.pop("packed_sequence_slices", None)
    slices_k = kwargs.pop("packed_sequence_slices_k", None)
    if slices_q is not None:
        lengths_q = _lengths_from_packed_slices(slices_q, cu_seqlens=cu_seqlens_q, name="packed_sequence_slices")
    else:
        lengths_q = _cu_seqlens_segment_lengths(cu_seqlens_q)
    if slices_k is not None:
        lengths_k = _lengths_from_packed_slices(slices_k, cu_seqlens=cu_seqlens_k, name="packed_sequence_slices_k")
    elif cu_seqlens_k is cu_seqlens_q:
        lengths_k = lengths_q
    else:
        lengths_k = _cu_seqlens_segment_lengths(cu_seqlens_k)
    if len(lengths_q) != len(lengths_k):
        raise ValueError(
            "Packed varlen attention requires the same number of query and key segments, "
            f"got {len(lengths_q)} and {len(lengths_k)}."
        )
    if any(length <= 0 for length in lengths_q) or any(length <= 0 for length in lengths_k):
        raise ValueError("Packed varlen cu_seqlens segment lengths must be positive.")
    if sum(lengths_q) != query.shape[2]:
        raise ValueError(
            f"Packed varlen cu_seqlens_q total length ({sum(lengths_q)}) must match "
            f"query sequence length ({query.shape[2]})."
        )
    if sum(lengths_k) != key.shape[2]:
        raise ValueError(
            f"Packed varlen cu_seqlens_k total length ({sum(lengths_k)}) must match "
            f"key/value sequence length ({key.shape[2]})."
        )

    q_splits = torch.split(query, lengths_q, dim=2)
    k_splits = torch.split(key, lengths_k, dim=2)
    v_splits = torch.split(value, lengths_k, dim=2)
    attn_outputs = [
        forward_fn(
            module,
            q_chunk,
            k_chunk,
            v_chunk,
            None,
            dropout=dropout,
            scaling=scaling,
            **kwargs,
        )[0]
        for q_chunk, k_chunk, v_chunk in zip(q_splits, k_splits, v_splits, strict=True)
    ]
    return torch.cat(attn_outputs, dim=1), None


def require_all(condition: torch.Tensor, message: str) -> None:
    """Require every element to be true without synchronizing CUDA to Python.

    ``torch._assert_async`` is private but supported by the pinned PyTorch 2.10
    and 2.11 releases. On CUDA, a failed assertion surfaces at a later kernel
    launch and invalidates the process's CUDA context instead of raising the
    catchable ``ValueError`` used by the CPU branch.
    """
    all_true = condition.all()
    if all_true.device.type == "cpu":
        if not bool(all_true):
            raise ValueError(message)
        return

    torch._assert_async(all_true, message)
