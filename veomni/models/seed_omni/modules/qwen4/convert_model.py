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

"""Offline converter for splitting an upstream Qwen4 checkpoint into 5 SeedOmni modules.

Registered under both ``OMNI_CONVERT_REGISTRY["qwen4_moe"]`` and
``OMNI_CONVERT_REGISTRY["qwen4_exp"]``, delegating to SeedOmni's layout-driven
converter :func:`convert_with_hf_layout`.
"""

from __future__ import annotations

from typing import Any

from ...utils.convert_registry import OMNI_CONVERT_REGISTRY
from ...utils.hf_layout import convert_with_hf_layout
from .hf_layout import build_qwen4_hf_layout


def convert_qwen4_checkpoint(model_path: str, **kwargs: Any) -> dict[str, Any]:
    """Split an upstream ``qwen4_moe`` / ``qwen4_exp`` checkpoint into 5 SeedOmni modules."""
    layout = build_qwen4_hf_layout(model_path)
    return convert_with_hf_layout(model_path, layout, **kwargs)


@OMNI_CONVERT_REGISTRY.register("qwen4_moe")
def _register_qwen4_moe_convert():
    return convert_qwen4_checkpoint


@OMNI_CONVERT_REGISTRY.register("qwen4_exp")
def _register_qwen4_exp_convert():
    return convert_qwen4_checkpoint


__all__ = ["convert_qwen4_checkpoint"]
