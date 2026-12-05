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


"""Unscaled E4M3 storage round trip: a plain cast to ``float8_e4m3fn`` and back.

vLLM's Qwen4-Exp QSA indexer (``--attention-config.indexer_kv_dtype fp8``) stores
the RMSNormed, rotated query and compressed key as bare E4M3 with no scale and dots
them FP8 x FP8. The operands are RMS-normalized, so they sit far inside E4M3's
range (largest finite value 448); this row does not define out-of-range behaviour.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ....registry import SavedState


def e4m3_roundtrip(x: Tensor) -> Tensor:
    """Round ``x`` to the nearest E4M3 value and return it in ``x.dtype``."""
    if x.numel() == 0:
        return x
    return x.to(torch.float8_e4m3fn).to(x.dtype)


def forward(x: Tensor) -> tuple[Tensor, SavedState]:
    """Round ``x`` through unscaled E4M3."""
    return e4m3_roundtrip(x), SavedState(())


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor]:
    """Straight-through estimator: pass the gradient to the input."""
    del saved
    return (grad_output,)
