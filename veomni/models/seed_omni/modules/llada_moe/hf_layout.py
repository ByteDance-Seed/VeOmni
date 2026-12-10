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

"""Sparse LLaDA-MoE layout: the ``llada`` one, built for a sparse checkpoint.

Upstream publishes LLaDA-MoE under ``model_type: llada`` with ``num_experts``
set, so there is one layout for the family and it picks the backbone module
name from that field. This module keeps the ``llada_moe`` spellings that tests
and callers import, pointing at the shared implementation rather than
duplicating a second key map that could drift from it.
"""

from __future__ import annotations

from ..llada.hf_layout import (
    SPARSE_LLM_MODULE,
    LladaHFLayout,
    _split_fused_experts,
    build_llada_layout,
)


class LladaMoeHFLayout(LladaHFLayout):
    """The sparse backbone's layout: the shared one, with the sparse module name."""


def build_llada_moe_layout(source_path: str | None = None) -> LladaMoeHFLayout:
    """The ``llada`` layout for a sparse checkpoint."""
    base = build_llada_layout(source_path, sparse=True)
    return LladaMoeHFLayout(
        modules=base.modules,
        tied_source_keys=base.tied_source_keys,
        graph_dir=base.graph_dir,
        training_graphs=base.training_graphs,
        generation_graphs=base.generation_graphs,
        load_hf_config=base.load_hf_config,
    )


#: The sparse layout with no checkpoint attached. Callers that have one go through
#: the ``llada`` factory, which reads ``num_experts`` off it.
LLADA_MOE_HF_LAYOUT = build_llada_moe_layout()


__all__ = [
    "LLADA_MOE_HF_LAYOUT",
    "LladaMoeHFLayout",
    "SPARSE_LLM_MODULE",
    "_split_fused_experts",
    "build_llada_moe_layout",
]
