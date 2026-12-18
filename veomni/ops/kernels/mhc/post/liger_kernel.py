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

"""DeepSeek-V4 mHC post on Cambricon Liger Kernel."""

from __future__ import annotations

from torch import Tensor

from ..helper import require_liger_input


def wrapper(output: Tensor, residual: Tensor, post: Tensor, comb: Tensor) -> Tensor:
    """Convert VeOmni's [in,out] mixing matrix to Liger's [out,in] convention."""
    require_liger_input(residual)
    from liger_kernel.ops.backends._cambricon.ops.mhc import LigerMHCPostResFunction

    return LigerMHCPostResFunction.apply(residual, output, post, comb.transpose(-1, -2).contiguous())
