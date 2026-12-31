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

"""Fused attention-to-FFN boundary for DeepSeek-V4.1."""

import torch


def wrapper(output, residual, pre, post, comb, fn, scale, base, norm_weight, *, hc_eps, norm_eps):
    """Update four streams, predict the next mixes and normalize the FFN input."""
    from hyper_multicore.modules.mega_mhc import hyper_mega_mhc

    if residual.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        raise ValueError("MegaMHC requires BF16 residual streams and attention output.")
    return hyper_mega_mhc(
        output,
        residual,
        pre,
        post,
        comb,
        fn.float(),
        scale.float(),
        base.float(),
        norm_weight.bfloat16(),
        hc_eps=hc_eps,
        norm_eps=norm_eps,
    )
