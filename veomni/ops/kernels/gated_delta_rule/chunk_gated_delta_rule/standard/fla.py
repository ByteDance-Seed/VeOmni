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

"""standard chunk_gated_delta_rule FLA adapter."""

from __future__ import annotations

import inspect

import torch
from torch import Tensor

from ...optional import optional_tensor


_CACHED_FLA_ENTRYPOINT = None
_CACHED_NATIVE_ENTRYPOINT = None


def _load_fla_chunk_gated_delta_rule():
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    return chunk_gated_delta_rule


def _resolve_native_chunk_gated_delta_rule(entrypoint):
    """Strip FLA's optional backend dispatch wrapper and keep the compile boundary."""
    # FLA >=0.5.2 dispatches eligible calls to FlashQLA by default. Explicit
    # selection of "fla" must keep the native Triton fallback independent.
    # Unwrap both dispatch and Dynamo wrappers, then restore the compile boundary.
    return torch.compiler.disable(inspect.unwrap(entrypoint))


@torch.compiler.disable
def _call_native_chunk_gated_delta_rule(*args, **kwargs):
    global _CACHED_FLA_ENTRYPOINT, _CACHED_NATIVE_ENTRYPOINT
    entrypoint = _load_fla_chunk_gated_delta_rule()
    if entrypoint is not _CACHED_FLA_ENTRYPOINT:
        _CACHED_NATIVE_ENTRYPOINT = _resolve_native_chunk_gated_delta_rule(entrypoint)
        _CACHED_FLA_ENTRYPOINT = entrypoint
    return _CACHED_NATIVE_ENTRYPOINT(*args, **kwargs)


def wrapper(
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
) -> tuple[Tensor, Tensor | None]:
    """FLA chunk gated delta rule. Lazy-imports ``fla``.

    Vendor ``fla`` does not take ``chunk_size``. The kwarg stays on the
    common face so callers can pass it; this adapter ignores it. Fused-vs-eager
    tests must compare at the vendor default (64), not an eager-only override.
    """
    del chunk_size, cu_seqlens_list, chunk_indices, chunk_indices_list

    cu_opt = optional_tensor(cu_seqlens)
    if cu_opt is not None and cu_opt.device != query.device:
        cu_opt = cu_opt.to(device=query.device, non_blocking=True)

    return _call_native_chunk_gated_delta_rule(
        query,
        key,
        value,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=optional_tensor(initial_state),
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        cu_seqlens=cu_opt,
    )
