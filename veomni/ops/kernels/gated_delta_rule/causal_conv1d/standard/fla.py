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

"""standard causal_conv1d FLA adapter."""

from __future__ import annotations

from torch import Tensor

from ...optional import optional_tensor
from . import head_first_output


def wrapper(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    cu_seqlens: Tensor | None = None,
    *,
    activation: str | None = "silu",
    seq_idx: Tensor | None = None,
    backend: str | None = None,
    packed_seq_lens: tuple[int, ...] | None = None,
    head_first: bool = False,
) -> Tensor:
    """FLA Triton causal conv1d. Returns ``y`` only. Lazy-imports ``fla``."""
    del seq_idx, packed_seq_lens
    from fla.modules.convolution import causal_conv1d

    cu_opt = optional_tensor(cu_seqlens)
    if cu_opt is not None and cu_opt.device != x.device:
        cu_opt = cu_opt.to(device=x.device, non_blocking=True)

    output, _final_state = causal_conv1d(
        x=x,
        weight=weight,
        bias=optional_tensor(bias),
        activation=activation,
        cu_seqlens=cu_opt,
        backend=backend or "triton",
    )
    return head_first_output(output) if head_first else output
