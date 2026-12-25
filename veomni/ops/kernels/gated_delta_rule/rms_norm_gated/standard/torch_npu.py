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

"""standard rms_norm_gated torch_npu adapter."""

from __future__ import annotations

import torch
from torch import Tensor


def wrapper(
    x: Tensor,
    gate: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    *,
    eps: float = 1e-6,
    activation: str | None = "silu",
) -> Tensor:
    """NPU ``npu_rms_norm`` plus a gate.

    SiLU and swish use ``npu_swiglu`` on ``cat(gate, normed)``. That op
    hard-codes SiLU, so a sigmoid gate (Qwen4-Exp ``output_gate_type``)
    multiplies the eager activation instead. Low-precision inputs use fp32
    through the norm and gate, and the result is cast back to the input dtype.
    Lazy-imports ``torch_npu``.
    """
    from ...optional import optional_tensor

    if optional_tensor(bias) is not None:
        raise ValueError("rms_norm_gated does not use a norm bias")
    if activation not in {None, "silu", "swish", "sigmoid"}:
        raise ValueError(f"unsupported rms_norm_gated activation: {activation!r}")

    import torch_npu

    output_dtype = x.dtype
    if output_dtype in {torch.bfloat16, torch.float16}:
        # Keep the gate's gradient into RMSNorm in fp32 until the weight reduction.
        x, gate, weight = x.float(), gate.float(), weight.float()
    normed = torch_npu.npu_rms_norm(x, weight, eps)[0]
    if activation in {None, "silu", "swish"}:
        output = torch_npu.npu_swiglu(torch.cat([gate, normed], dim=-1), dim=-1)
    else:
        output = normed * torch.sigmoid(gate.float())
    return output.to(dtype=output_dtype)
