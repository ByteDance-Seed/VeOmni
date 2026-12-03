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

"""Helpers for tests that compare against HF's GatedDeltaNet reference."""

from __future__ import annotations

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule


def hf_gdn_bound_to_fla() -> bool:
    """Whether HF's GatedDeltaNet reference resolved to FLA rather than torch.

    transformers 5.22.0 added a nested-package lookup to
    `use_kernel_func_from_hub_with_fallback`, so with `fla` installed the
    decorated `torch_chunk_gated_delta_rule` binds
    `fla.ops.gated_delta_rule` where 5.16 silently kept the torch path. FLA
    0.4.1 raises `AttributeError: module 'torch.cpu' has no attribute 'device'`
    without Triton, so the HF reference cannot run on CPU.

    The binding is resolved when the function is decorated, so it is readable
    from the closure rather than from any module attribute.
    """
    closure = getattr(torch_chunk_gated_delta_rule, "__closure__", None) or ()
    for cell in closure:
        try:
            content = cell.cell_contents
        except ValueError:
            continue
        if isinstance(content, str) and content == "fla":
            return True
    return False


HF_GDN_NEEDS_ACCELERATOR = hf_gdn_bound_to_fla() and not torch.cuda.is_available()

HF_GDN_SKIP_REASON = (
    "HF GatedDeltaNet resolved to FLA, which requires Triton; "
    "FLA 0.4.1 fails on CPU with 'torch.cpu has no attribute device'"
)
