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

"""standard recurrent_gated_delta_rule FLA adapter (cached inference decode)."""

from __future__ import annotations

from torch import Tensor

from ...optional import optional_tensor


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
    scale: float | None = None,
) -> tuple[Tensor, Tensor | None]:
    """FLA fused recurrent gated delta rule on ``[B, T, H, D]``. Lazy-imports ``fla``.

    Forward-only inference decode kernel. Moves host-resident *cu_seqlens* onto
    ``query.device`` before calling ``fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule``.
    """
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule

    cu_opt = optional_tensor(cu_seqlens)
    if cu_opt is not None and cu_opt.device != query.device:
        cu_opt = cu_opt.to(device=query.device, non_blocking=True)

    return fused_recurrent_gated_delta_rule(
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
