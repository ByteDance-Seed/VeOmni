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

"""Container that keeps FP32 rotary tables opaque to FSDP2 input casting."""

from __future__ import annotations

import torch


__all__ = ["RotaryTables"]


class RotaryTables:
    """FP32 rotary tables that FSDP2 mixed precision must not downcast.

    With ``MixedPrecisionPolicy(cast_forward_inputs=True)`` FSDP2 walks tensor
    arguments and casts every floating-point tensor to ``param_dtype``. A
    ``tuple``, ``list``, ``dict`` or dataclass of ``cos``/``sin`` therefore
    reaches the wrapped block as BF16, even when the rotation itself is computed
    in FP32. A plain object is not traversed, so wrapping the tables keeps their
    FP32 values on the forward pass and on activation-checkpoint recomputation.

    Instances unpack like a two-element sequence (``cos, sin = tables``), which
    keeps call sites unchanged. ``inverse_sin`` is only materialized for models
    whose output rotation needs ``-sin`` (for example DeepSeek-V4).
    """

    __slots__ = ("values", "inverse_sin")

    def __init__(self, cos: torch.Tensor, sin: torch.Tensor, *, with_inverse_sin: bool = False) -> None:
        self.values = (cos.float(), sin.float())
        self.inverse_sin = -self.values[1] if with_inverse_sin else None

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.values[index]

    def __len__(self) -> int:
        return len(self.values)
