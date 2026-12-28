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

"""standard chunk_gated_delta_rule AscendC pair.

Uses the stable ``fla_npu.ops.ascendc`` GDN forward/backward pair on Atlas A3 training products/Ascend 950PR&950DT products.
The library selects arch22/arch35; this adapter uses their common BF16,
K=V=128, chunk_size=64 contract. Forward can use the Phase6 fused kernel;
backward is a composite ACLNN executor, not a single fused kernel.
The public layout is FLA ``[B, T, H, D]``; AscendC consumes BNSD QKV.
Q/K normalization reuses the vendored Triton L2Norm pair, with FP32
intermediate arithmetic and reciprocal norms. QKV are materialized in BNSD.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

from .....registry import SavedState
from ...optional import optional_tensor, unused_like


_DEFAULT_VARLEN_CHUNK_SIZES = (16, 32, 64, 128, 608 * 2)


@dataclass(frozen=True)
class _Meta:
    """Scale, chunk size, optional-tensor flags, and host-side varlen tables."""

    scale: float
    chunk_size: int
    output_final_state: bool
    use_qk_l2norm: bool
    has_initial_state: bool
    has_cu_seqlens: bool
    cu_seqlens_list: list[int] | None
    chunk_indices: dict[str, Tensor | None] | None
    chunk_indices_list: dict[str, list[int] | None] | None
    reuse_intermediates: bool = False


def _l2norm_fwd(x: Tensor, dim: int = -1, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    """Reuse fused NPU L2Norm, retaining FP32 reciprocal norms for backward."""
    if x.device.type == "npu" and dim == -1:
        from ...vendor.triton_core.l2norm import l2norm_fwd

        with torch.npu.device(x.device):
            y, inv_norm = l2norm_fwd(x.resolve_neg().contiguous(), eps=eps)
        return y, inv_norm.unsqueeze(-1)
    original_dtype = x.dtype
    x_fp32 = x.float()
    inv_norm = torch.rsqrt((x_fp32 * x_fp32).sum(dim=dim, keepdim=True) + eps)
    return (x_fp32 * inv_norm).to(original_dtype), inv_norm


def _l2norm_bwd(y: Tensor, inv_norm: Tensor, grad_y: Tensor, dim: int = -1) -> Tensor:
    """Apply the L2-normalization Jacobian to ``grad_y``."""
    if y.device.type == "npu" and dim == -1 and inv_norm.dtype == torch.float32:
        from ...vendor.triton_core.l2norm import l2norm_bwd

        with torch.npu.device(y.device):
            return l2norm_bwd(
                y.resolve_neg().contiguous(),
                inv_norm.resolve_neg().contiguous(),
                grad_y.resolve_neg().contiguous(),
            )
    y_fp32, grad_fp32 = y.float(), grad_y.float()
    projection = (grad_fp32 * y_fp32).sum(dim=dim, keepdim=True)
    return ((grad_fp32 - y_fp32 * projection) * inv_norm).to(y)


def _cdiv(a: Tensor, b: int) -> Tensor:
    """Compute integer ceiling division elementwise."""
    return (a + b - 1) // b


def _prepare_lens(cu_seqlens: Tensor) -> Tensor:
    """Return individual sequence lengths from cumulative boundaries."""
    return cu_seqlens[1:] - cu_seqlens[:-1]


def _prepare_chunk_indices(cu_seqlens: Tensor, chunk_size: int) -> Tensor:
    """Build device-side sequence and chunk indices for variable lengths.

    Empty sequences emit no rows, but later sequences keep their original
    ``cu_seqlens`` index. Do not renumber after a zero-length gap.
    """
    lengths = _prepare_lens(cu_seqlens)
    n_chunks = _cdiv(lengths, chunk_size)
    seq_ids = torch.repeat_interleave(
        torch.arange(n_chunks.numel(), device=cu_seqlens.device, dtype=cu_seqlens.dtype),
        n_chunks,
    )
    chunk_ids = (
        torch.cat([torch.arange(int(n), device=cu_seqlens.device, dtype=cu_seqlens.dtype) for n in n_chunks.tolist()])
        if int(n_chunks.sum().item()) > 0
        else cu_seqlens.new_empty(0)
    )
    if seq_ids.numel() == 0:
        return cu_seqlens.new_empty((0, 2))
    return torch.stack([seq_ids, chunk_ids], 1)


def _prepare_chunk_indices_list(cu_seqlens: list[int] | Tensor, chunk_size: int) -> list[int]:
    """Build the flattened host-side sequence and chunk index table."""
    if isinstance(cu_seqlens, Tensor):
        cu_seqlens = [int(x) for x in cu_seqlens.detach().cpu().tolist()]

    indices: list[int] = []
    for seq_idx in range(len(cu_seqlens) - 1):
        length = int(cu_seqlens[seq_idx + 1]) - int(cu_seqlens[seq_idx])
        if length <= 0:
            continue
        for chunk_idx in range((length + chunk_size - 1) // chunk_size):
            indices.extend([seq_idx, chunk_idx])
    return indices


@lru_cache(maxsize=8)
def _chunk_indices_table(cu_seqlens: tuple[int, ...], chunk_size: int) -> tuple[int, ...]:
    """Cache the host chunk-index table across the layers of one forward pass.

    Keyed on the integer boundaries, never on the tensor: ``Tensor.__hash__``
    is id-based, so a tensor key would hit for every layer while pinning device
    memory and going cold whenever the caller rebuilds the tensor.
    """
    return tuple(_prepare_chunk_indices_list(list(cu_seqlens), chunk_size))


_HOST_CU_SEQLENS_LIST_CACHE_MAX = 16
# Cache ``cu_seqlens`` tensor -> host tuple per (weakref, _version) so multi-layer
# forwards avoid repeated D2H transfers without model-level precomputation.
_HOST_CU_SEQLENS_LIST_CACHE: list[tuple[weakref.ref[Tensor], int, tuple[int, ...]]] = []


def _as_int_list(value: list[int] | Tensor | None) -> list[int] | None:
    """Normalize an optional integer tensor or sequence to a Python list."""
    if value is None:
        return None
    if isinstance(value, Tensor):
        # Inference tensors have no version counter, including CPU metadata.
        if value.is_inference():
            return [int(x) for x in value.detach().cpu().flatten().tolist()]
        version = value._version
        alive: list[tuple[weakref.ref[Tensor], int, tuple[int, ...]]] = []
        cached: tuple[int, ...] | None = None
        for ref, cached_version, cached_list in _HOST_CU_SEQLENS_LIST_CACHE:
            owner = ref()
            if owner is None:
                continue
            alive.append((ref, cached_version, cached_list))
            if owner is value and cached_version == version:
                cached = cached_list
        if cached is not None:
            _HOST_CU_SEQLENS_LIST_CACHE[:] = alive
            return list(cached)
        converted = tuple(int(x) for x in value.detach().cpu().flatten().tolist())
        alive.append((weakref.ref(value), version, converted))
        if len(alive) > _HOST_CU_SEQLENS_LIST_CACHE_MAX:
            alive = alive[-_HOST_CU_SEQLENS_LIST_CACHE_MAX:]
        _HOST_CU_SEQLENS_LIST_CACHE[:] = alive
        return list(converted)
    return [int(x) for x in value]


def _validate_packed_boundaries(cu_seqlens: list[int], sequence_length: int | None = None) -> None:
    """Reject malformed host boundaries before expanding chunk metadata."""
    if (
        not cu_seqlens
        or cu_seqlens[0] != 0
        or cu_seqlens != sorted(cu_seqlens)
        or (sequence_length is not None and cu_seqlens[-1] != sequence_length)
    ):
        raise ValueError("Packed boundaries must be nondecreasing and span the input.")


def _as_chunk_dict(
    value: dict[str, Tensor | None] | Tensor | None,
    chunk_size: int,
) -> dict[str, Tensor | None]:
    """Normalize device chunk metadata to a mapping keyed by chunk size."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    return {str(chunk_size): value}


def _as_chunk_list_dict(
    value: dict[str, list[int] | None] | list[int] | Tensor | None,
    chunk_size: int,
) -> dict[str, list[int] | None]:
    """Normalize host chunk metadata to a mapping keyed by chunk size."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return {str(k): _as_int_list(v) for k, v in value.items()}
    return {str(chunk_size): _as_int_list(value)}


def _next_power_of_2(value: int) -> int:
    """Return the smallest power of two greater than or equal to ``value``."""
    value = max(1, int(value))
    return 1 << (value - 1).bit_length()


def _cumsum_block_t(g: Tensor, chunk_size: int) -> int:
    """Choose the sequence tile used by the cumulative-sum kernel."""
    heads = int(g.shape[-1])
    return _next_power_of_2((1 << 17) // max(1, heads * int(chunk_size)))


def _ensure_varlen_metadata(
    g: Tensor,
    cu_seqlens: Tensor,
    chunk_size: int,
    cu_seqlens_list: list[int] | None = None,
    chunk_indices: dict[str, Tensor | None] | Tensor | None = None,
    chunk_indices_list: dict[str, list[int] | None] | list[int] | Tensor | None = None,
) -> tuple[Tensor, list[int], dict[str, Tensor | None], dict[str, list[int] | None]]:
    """Resolve only host tables consumed by the stable AscendC API.

    Device boundaries and chunk tensors are legacy Triton metadata. Keep
    supplied tensors untouched; creating or uploading them here introduces
    synchronization although neither AscendC entry consumes them.
    """
    cu_seqlens_list = _as_int_list(cu_seqlens_list) or _as_int_list(cu_seqlens)
    assert cu_seqlens_list is not None
    # Validate before expanding chunk metadata, so a malformed large offset
    # cannot request an unbounded host-side index table.
    _validate_packed_boundaries(cu_seqlens_list, g.shape[1])
    tensor_indices = _as_chunk_dict(chunk_indices, chunk_size)
    list_indices = _as_chunk_list_dict(chunk_indices_list, chunk_size)
    key = str(chunk_size)
    if list_indices.get(key) is None:
        list_indices[key] = list(_chunk_indices_table(tuple(cu_seqlens_list), chunk_size))
    return cu_seqlens, cu_seqlens_list, tensor_indices, list_indices


def precompute_varlen_metadata(
    cu_seqlens: Tensor,
    num_heads: int,
    chunk_size: int = 64,
    device: torch.device | str | None = None,
) -> tuple[list[int], dict[str, Tensor | None], dict[str, list[int] | None]]:
    """Build host-side varlen tables once for every GDN layer.

    Hoists ``cu_seqlens.tolist()`` and chunk-index construction so later
    layers can reuse the same tables.
    """
    if cu_seqlens.device.type != "cpu":
        cu_seqlens = cu_seqlens.cpu()
    cu_seqlens_list = _as_int_list(cu_seqlens)
    assert cu_seqlens_list is not None
    # At this call site the post-parallel sequence length is not yet known;
    # reject malformed ordering here and validate the final offset at dispatch.
    _validate_packed_boundaries(cu_seqlens_list)
    cumsum_block_size = _next_power_of_2((1 << 17) // max(1, int(num_heads) * int(chunk_size)))
    required_sizes = set(_DEFAULT_VARLEN_CHUNK_SIZES) | {int(chunk_size), cumsum_block_size}
    chunk_indices: dict[str, Tensor | None] = {}
    chunk_indices_list: dict[str, list[int] | None] = {}
    for size in required_sizes:
        key = str(size)
        chunk_indices[key] = _prepare_chunk_indices(cu_seqlens, size)
        chunk_indices_list[key] = _prepare_chunk_indices_list(cu_seqlens_list, size)
    if device is not None:
        chunk_indices = {k: v.to(device=device) if v is not None else None for k, v in chunk_indices.items()}
    return cu_seqlens_list, chunk_indices, chunk_indices_list


def _chunk_tensor(
    chunk_indices: dict[str, Tensor | None] | None,
    chunk_size: int,
) -> Tensor | None:
    """Select device chunk metadata for one chunk size."""
    if chunk_indices is None:
        return None
    return chunk_indices.get(str(chunk_size))


def _chunk_list(
    chunk_indices_list: dict[str, list[int] | None] | None,
    chunk_size: int,
) -> list[int] | None:
    """Select host chunk metadata for one chunk size."""
    if chunk_indices_list is None:
        return None
    return chunk_indices_list.get(str(chunk_size))


def _expand_empty_final_states(
    initial_state: Tensor | None,
    compact_final_state: Tensor,
    nonempty_indices: list[int],
    num_sequences: int,
    key: Tensor,
    value: Tensor,
) -> Tensor:
    """Restore empty sequence slots without changing their initial state."""
    dtype = compact_final_state.dtype
    device = compact_final_state.device
    if initial_state is None:
        full_state = torch.zeros(
            (num_sequences, value.shape[1], key.shape[-1], value.shape[-1]), dtype=dtype, device=device
        )
    else:
        full_state = initial_state.to(device=device, dtype=dtype).clone()
    indices = torch.tensor(nonempty_indices, dtype=torch.long, device=device)
    full_state.index_copy_(0, indices, compact_final_state)
    return full_state


def _get_gdn_ops():
    """Load the stable AscendC API without legacy dispatcher registration."""
    try:
        from fla_npu.ops import ascendc
    except ImportError as error:
        raise RuntimeError(
            "The fla_npu backend requires an installed A3/A5 fla_npu build with "
            "fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd and "
            "chunk_gated_delta_rule_bwd. Check the package and CANN environment."
        ) from error
    for name in ("chunk_gated_delta_rule_fwd", "chunk_gated_delta_rule_bwd"):
        if not callable(getattr(ascendc, name, None)):
            raise RuntimeError(f"Installed fla_npu is missing the stable GDN entry {name}.")
    return ascendc


def _validate_gdn_contract(q: Tensor, k: Tensor, v: Tensor, chunk_size: int, initial_state: Tensor | None):
    """Reject inputs outside the common Atlas A3 training products/Ascend 950PR&950DT products complete forward/backward domain."""
    if any(x.dtype != torch.bfloat16 for x in (q, k, v)):
        raise ValueError("fla_npu GDN on A3/A5 requires bfloat16 q/k/v.")
    if any(x.shape[-1] != 128 for x in (q, k, v)) or chunk_size != 64:
        raise ValueError("fla_npu GDN on A3/A5 requires K=V=128 and chunk_size=64.")
    if initial_state is not None and initial_state.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("fla_npu GDN requires a bfloat16 or float32 initial_state.")


def _chunk_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    scale: float,
    initial_state: Tensor | None,
    output_final_state: bool,
    cu_seqlens: Tensor | None,
    cu_seqlens_list: list[int] | None,
    chunk_indices: dict[str, Tensor | None] | None,
    chunk_indices_list: dict[str, list[int] | None] | None,
    chunk_size: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    """Run GDN with head-first QKV and sequence-major gates/output."""
    _validate_gdn_contract(q, k, v, chunk_size, initial_state)
    ops = _get_gdn_ops()
    # Keep normalization outside the kernel and natural-exponent gates on both
    # architectures. disable_recompute exports the two backward intermediates.
    output, final_state, g_cum, a, _, _, _, _, _, _ = ops.chunk_gated_delta_rule_fwd(
        q,
        k,
        v,
        g,
        beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens_list,
        chunk_indices=_chunk_list(chunk_indices_list, chunk_size),
        scale=scale,
        layout="BNSD",
        use_exp2=False,
        use_qk_l2norm_in_kernel=False,
        use_gate_in_kernel=False,
        use_beta_sigmoid_in_kernel=False,
        disable_recompute=True,
        return_intermediate_states=False,
        state_v_first=False,
    )
    if g_cum is None or a is None:
        raise RuntimeError("fla_npu GDN forward did not export g_cumsum/A with disable_recompute=True.")
    # The stable API already returns output and cumulative gates in BSND/BSN.
    return g_cum, output, a, final_state if output_final_state else None


def _chunk_bwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    a: Tensor,
    scale: float,
    initial_state: Tensor | None,
    grad_output: Tensor,
    cu_seqlens: Tensor | None,
    cu_seqlens_list: list[int] | None,
    chunk_indices: dict[str, Tensor | None] | None,
    chunk_indices_list: dict[str, list[int] | None] | None,
    chunk_size: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Consume saved cumulative gates/A and return gradients of raw inputs."""
    if initial_state is not None and initial_state.dtype != torch.bfloat16:
        raise ValueError("fla_npu GDN backward requires a bfloat16 initial_state.")
    ops = _get_gdn_ops()
    grad_q, grad_k, grad_v, grad_beta, grad_g, _, _, _ = ops.chunk_gated_delta_rule_bwd(
        q,
        k,
        v,
        g,
        beta,
        a,
        grad_output,
        scale,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens_list,
        chunk_indices=_chunk_list(chunk_indices_list, chunk_size),
        initial_state=initial_state,
        dht=None,
        layout="BNSD",
        use_exp2=False,
        use_qk_l2norm_in_kernel=False,
        use_gate_in_kernel=False,
        use_beta_sigmoid_in_kernel=False,
        state_v_first=False,
    )
    # dG is already with respect to the raw gate: do not reverse-cumsum again.
    return grad_q, grad_k, grad_v, grad_beta, grad_g


def _input_guard(fn):
    """Apply the vendored Triton input guard lazily."""
    from ...vendor.triton.utils import input_guard

    return input_guard(fn)


def forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    initial_state: Tensor | None = None,
    cu_seqlens: Tensor | None = None,
    *,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    chunk_size: int = 64,
    cu_seqlens_list: list[int] | None = None,
    chunk_indices: object = None,
    chunk_indices_list: object = None,
    scale: float | None = None,
    _reuse_intermediates: bool = False,
) -> tuple[tuple[Tensor, Tensor], SavedState]:
    """AscendC fused chunk gated delta rule. Layout is FLA ``[B, T, H, D]``.

    Empty or omitted *initial_state* / *cu_seqlens* are unused. Unused final
    state is an empty tensor so the registry output stays tensors-only. This
    adapter does not expose ``dh0`` or consume ``dht``. Trainable
    ``initial_state`` and ``output_final_state=True`` with trainable inputs
    are rejected. Extra NPU varlen tables are accepted; missing
    host chunk tables are filled from ``cu_seqlens`` without device uploads.
    Packed inputs may contain empty segments, but the token dimension must be nonzero.
    Grouped value attention is supported natively: ``q``/``k`` may have fewer
    heads than ``v``, with ``Hv/Hk`` an integer in ``{1, 2, 3, 4}``, and
    ``g``/``beta`` stay in value-head space. Grouped value heads require a
    v26.9.1+ build that ships both AscendC GDN entries. The installs for Atlas A2 training products and Atlas A3 training products in
    ``docs/examples/qwen3_5.md`` pin the v26.10 line.
    The reuse path requires explicitly expanded q/k heads until its grouped kernels are validated.
    """
    if initial_state is None:
        initial_state = unused_like(query)
    if cu_seqlens is None:
        cu_seqlens = unused_like(query, dtype=torch.int32)

    # The vendored L2Norm adapter materializes these BNSD views before launch.
    query_h = query.transpose(1, 2)
    key_h = key.transpose(1, 2)
    value_h = value.transpose(1, 2).contiguous()

    if query_h.dtype != key_h.dtype or key_h.dtype != value_h.dtype:
        raise ValueError(
            f"q current type is {query_h.dtype}, k current type is {key_h.dtype}, "
            f"v current type is {value_h.dtype}; they should be equal"
        )
    if query_h.dtype == torch.float32:
        raise ValueError("chunk_gated_delta_rule fla_npu does not support float32. Please use bfloat16.")
    if beta.ndim != 3 or g.ndim != 3:
        raise ValueError("g and beta must be rank-3 tensors with shape [B, T, H].")
    if query_h.ndim != 4 or key_h.ndim != 4 or value_h.ndim != 4:
        raise ValueError("q, k and v must be rank-4 tensors with shape [B, H, T, D] after layout convert.")
    if query_h.shape[:3] != key_h.shape[:3]:
        raise ValueError(f"q/k shape prefixes must match, got {query_h.shape}, {key_h.shape}.")
    if value_h.shape[0] != query_h.shape[0] or value_h.shape[2] != query_h.shape[2]:
        raise ValueError(f"q/k/v batch and sequence dims must match, got {query_h.shape}, {value_h.shape}.")
    key_heads, value_heads = query_h.shape[1], value_h.shape[1]
    # The composite backward rejects Hv/Hk outside [1, 4]; refuse it here rather
    # than surfacing an operator error after the forward has already run.
    if value_heads % key_heads != 0 or value_heads // key_heads > 4:
        raise ValueError(
            "value head count must be 1-4x the q/k head count (grouped value attention), "
            f"got q/k={key_heads}, v={value_heads}."
        )
    if _reuse_intermediates and value_heads != key_heads:
        raise ValueError("fla_npu_reuse requires q/k heads expanded to the value-head count.")
    if g.shape != beta.shape:
        raise ValueError(f"g and beta shapes must match, got {g.shape} and {beta.shape}.")
    if g.shape[0] != value_h.shape[0] or g.shape[1] != value_h.shape[2] or g.shape[2] != value_h.shape[1]:
        raise ValueError(
            f"Expected q/k in [B, T, Hk, D], v in [B, T, Hv, D] and g/beta in [B, T, Hv]; "
            f"got q={tuple(query.shape)}, v={tuple(value.shape)}, g={tuple(g.shape)}."
        )
    if query_h.shape[2] == 0:
        raise ValueError("fla_npu GDN requires at least one token.")
    if chunk_size <= 0 or chunk_size & (chunk_size - 1):
        raise ValueError(f"chunk_size must be a power of 2, got {chunk_size}.")

    initial_opt = optional_tensor(initial_state)
    if initial_opt is not None and initial_opt.requires_grad:
        raise NotImplementedError(
            "fla_npu chunk_gated_delta_rule cannot differentiate initial_state "
            "(this adapter does not expose state gradients). Detach "
            "initial_state, or use the 'triton' backend if you need that gradient."
        )
    inputs_need_grad = any(tensor.requires_grad for tensor in (query, key, value, g, beta))
    if inputs_need_grad and initial_opt is not None and initial_opt.dtype != torch.bfloat16:
        raise ValueError(
            "fla_npu GDN backward requires a bfloat16 initial_state; float32 states are supported for inference only."
        )
    if output_final_state and inputs_need_grad:
        raise NotImplementedError(
            "fla_npu chunk_gated_delta_rule cannot differentiate the final state "
            "(this adapter does not pass dht). Set output_final_state=False, or use "
            "the 'triton' backend if you need a final-state loss."
        )

    cu_opt = optional_tensor(cu_seqlens)
    original_initial_opt = initial_opt
    nonempty_indices = None
    original_num_sequences = 0
    if cu_opt is not None:
        cu_opt, cu_seqlens_list, chunk_indices, chunk_indices_list = _ensure_varlen_metadata(
            g,
            cu_opt,
            chunk_size,
            cu_seqlens_list=cu_seqlens_list,
            chunk_indices=chunk_indices,
            chunk_indices_list=chunk_indices_list,
        )
        if query_h.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {query_h.shape[0]} when using cu_seqlens. "
                "Please flatten variable-length inputs before processing."
            )
        if initial_opt is not None and initial_opt.shape[0] != len(cu_seqlens_list) - 1:
            raise ValueError(
                "The number of initial states is expected to match the number of input sequences, "
                f"got initial_state.shape[0]={initial_opt.shape[0]} and sequences={len(cu_seqlens_list) - 1}."
            )

        # Both the fused and decomposed AscendC APIs require strictly
        # increasing boundaries. Removing empty segments preserves token
        # order, provided the state and chunk-owner indices are remapped too.
        has_empty_segment = len(cu_seqlens_list) == 1 or len(set(cu_seqlens_list)) != len(cu_seqlens_list)
        if has_empty_segment:
            original_num_sequences = len(cu_seqlens_list) - 1
            if initial_opt is not None:
                expected_state_shape = (
                    original_num_sequences,
                    value_h.shape[1],
                    key_h.shape[-1],
                    value_h.shape[-1],
                )
                if tuple(initial_opt.shape) != expected_state_shape or initial_opt.device != query_h.device:
                    raise ValueError("Packed initial_state must match the sequence, head and device layout.")
            nonempty_indices = [
                index for index, (start, end) in enumerate(zip(cu_seqlens_list, cu_seqlens_list[1:])) if end > start
            ]
            cu_seqlens_list = [0] + [cu_seqlens_list[index + 1] for index in nonempty_indices]
            # AscendC consumes host metadata; do not upload a replacement cu
            # tensor on every layer when the input boundaries live on NPU.
            cu_opt = torch.tensor(cu_seqlens_list, dtype=cu_opt.dtype, device="cpu")
            chunk_indices = {}
            chunk_indices_list = {str(chunk_size): _prepare_chunk_indices_list(cu_seqlens_list, chunk_size)}
            if initial_opt is not None:
                index = torch.tensor(nonempty_indices, dtype=torch.long, device=initial_opt.device)
                initial_opt = initial_opt.index_select(0, index)
                initial_state = initial_opt

    if use_qk_l2norm_in_kernel:
        query_h, query_inv_norm = _l2norm_fwd(query_h)
        key_h, key_inv_norm = _l2norm_fwd(key_h)
    else:
        query_h = query_h.contiguous()
        key_h = key_h.contiguous()
        query_inv_norm = unused_like(query_h)
        key_inv_norm = unused_like(key_h)

    if scale is None:
        scale = key_h.shape[-1] ** -0.5
    if _reuse_intermediates:
        from .fla_npu_reuse import _chunk_fwd_reuse

        selected_fwd = _chunk_fwd_reuse
    else:
        selected_fwd = _chunk_fwd
    guarded_fwd = _input_guard(selected_fwd)
    result = guarded_fwd(
        query_h,
        key_h,
        value_h,
        g,
        beta,
        scale,
        initial_opt,
        output_final_state,
        cu_opt,
        cu_seqlens_list,
        chunk_indices,
        chunk_indices_list,
        chunk_size,
    )
    g_cum, output, a, final_state = result[:4]
    retained = result[4:] if _reuse_intermediates else ()
    if nonempty_indices is not None and output_final_state:
        if final_state is None:
            raise RuntimeError("AscendC GDN did not return the requested final state.")
        final_state = _expand_empty_final_states(
            original_initial_opt, final_state, nonempty_indices, original_num_sequences, key_h, value_h
        )
    if final_state is None:
        final_state = output.new_empty(0)
    saved_cu_seqlens = cu_opt if cu_opt is not None else cu_seqlens
    return (output.to(query_h.dtype), final_state), SavedState(
        (
            query_h,
            key_h,
            value_h,
            g_cum,
            beta,
            a,
            initial_state,
            saved_cu_seqlens,
            query_inv_norm,
            key_inv_norm,
        )
        + retained,
        _Meta(
            scale,
            chunk_size,
            output_final_state,
            use_qk_l2norm_in_kernel,
            initial_opt is not None,
            cu_opt is not None,
            cu_seqlens_list,
            chunk_indices,
            chunk_indices_list,
            _reuse_intermediates,
        ),
    )


def backward(grad_output: tuple[Tensor, Tensor], saved: SavedState) -> tuple[Tensor | None, ...]:
    """Return grads for ``query, key, value, g, beta, initial_state, cu_seqlens``.

    ``query`` / ``key`` / ``value`` grads are converted back to FLA ``[B, T, H, D]``.
    ``initial_state`` grad is always ``None`` on this path.
    """
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    (
        query_h,
        key_h,
        value_h,
        g_cum,
        beta,
        a,
        initial_state,
        cu_seqlens,
        query_inv_norm,
        key_inv_norm,
    ) = saved.tensors[:10]
    do, _dht = grad_output
    initial_opt = initial_state if meta.has_initial_state else None
    cu_opt = cu_seqlens if meta.has_cu_seqlens else None

    if meta.reuse_intermediates:
        from .fla_npu_reuse import _chunk_bwd_reuse

        selected_bwd = _chunk_bwd_reuse
    else:
        selected_bwd = _chunk_bwd
    guarded_bwd = _input_guard(selected_bwd)
    grad_q_h, grad_k_h, grad_v_h, grad_beta, grad_g = guarded_bwd(
        query_h,
        key_h,
        value_h,
        g_cum,
        beta,
        a,
        meta.scale,
        initial_opt,
        do,
        cu_opt,
        meta.cu_seqlens_list,
        meta.chunk_indices,
        meta.chunk_indices_list,
        meta.chunk_size,
        *saved.tensors[10:],
    )
    if meta.use_qk_l2norm:
        grad_q_h = _l2norm_bwd(query_h, query_inv_norm, grad_q_h)
        grad_k_h = _l2norm_bwd(key_h, key_inv_norm, grad_k_h)
    return (
        grad_q_h.transpose(1, 2).to(query_h),
        grad_k_h.transpose(1, 2).to(key_h),
        grad_v_h.transpose(1, 2).to(value_h),
        grad_g.to(g_cum),
        grad_beta.to(beta),
        None,
        None,
    )
