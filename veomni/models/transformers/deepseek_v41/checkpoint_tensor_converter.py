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

"""Checkpoint tensor converter for the monolithic DeepSeek-V4.1 transformers shell.

Maps released ``DeepSeek-V4.1-Flash`` safetensors keys directly onto
``DeepseekV41ForCausalLM`` FQNs (``model.embed_tokens.weight``, ``lm_head.weight``,
``model.visual.*``, ``model.layers.{i}.*``, ``model.norm.weight``) and delegates
FP8 dense dequantization, packed FP4 expert dequantization, and per-expert
``w1``/``w2``/``w3`` fusion to :class:`DeepseekV41LlmConverter` from
``seed_omni/modules/deepseek_v41``. Also passes through already-normalized
``model.*`` / ``lm_head.weight`` keys so resumed HF/DCP checkpoints load seamlessly.
"""

from __future__ import annotations

import torch

from ...checkpoint.convert import (
    ConvertedCheckpointTensor,
    maybe_convert_checkpoint_tensor,
)
from ...seed_omni.modules.deepseek_v41 import hf_layout
from ...seed_omni.modules.deepseek_v41.checkpoint_tensor_converter import DeepseekV41LlmConverter


def _build_release_key_map(config) -> tuple[dict[str, str], tuple[tuple[str, str], ...]]:
    """Build exact dense key map and expert prefix map from release names -> released-index module FQNs.

    Uses the full 40-layer released indices (``layers.{i}.*`` -> ``model.layers.{i}.*``)
    so :class:`DeepseekV41LlmConverter` performs its own shrunk-stack remapping
    (e.g. ``2 -> 0``, ``20 -> 1`` when ``num_hidden_layers=2``) without double-remapping.
    """
    text_cfg = config.text_config
    num_source_layers = max(int(text_cfg.num_hidden_layers), hf_layout.RELEASED_NUM_HIDDEN_LAYERS)
    engram_enabled = bool(getattr(text_cfg, "engram_layer_ids", []) or [])

    dense_names: dict[str, str] = {
        "embed.weight": "model.embed_tokens.weight",
        "head.weight": "lm_head.weight",
        "norm.weight": "model.norm.weight",
    }
    for layer in range(num_source_layers):
        dense_names.update(hf_layout.llm_layer_names(layer))
        if engram_enabled:
            dense_names.update(hf_layout.engram_connection_names(layer))

    expert_prefixes = tuple(hf_layout.expert_prefixes(num_source_layers).items())

    exact_map: dict[str, str] = {}
    for released_key, target_key in dense_names.items():
        exact_map[released_key] = target_key
        exact_map[hf_layout.released_scale_name(released_key)] = hf_layout.module_scale_name(target_key)

    return exact_map, expert_prefixes


class DeepseekV41ReleaseSourceConverter:
    """Streaming release-to-module converter supporting both dense and EP-sharded load."""

    def __init__(
        self,
        config,
        inner: DeepseekV41LlmConverter,
        *,
        exact_map: dict[str, str] | None = None,
        expert_prefixes: tuple[tuple[str, str], ...] | None = None,
    ) -> None:
        self.config = config
        self.inner = inner
        self.enable_vision = bool(getattr(config, "enable_vision", True))
        if exact_map is None or expert_prefixes is None:
            exact_map, expert_prefixes = _build_release_key_map(config)
        self._exact_map = exact_map
        self._expert_prefixes = expert_prefixes
        self._skipped = 0

    def module_key(self, raw_name: str) -> str | None:
        # Pass through already-normalized HF/VeOmni keys (e.g. saved checkpoints).
        if raw_name == "lm_head.weight" or raw_name.startswith("model."):
            return raw_name

        # Vision tower keys: vision.*, aligner.*, image_start, image_end, image_newline.
        if raw_name.startswith(hf_layout.VISION_PREFIXES):
            if not self.enable_vision:
                return None
            return f"model.visual.{raw_name}"

        mapped = self._exact_map.get(raw_name)
        if mapped is not None:
            return mapped

        for src_prefix, dst_prefix in self._expert_prefixes:
            if raw_name.startswith(src_prefix):
                return dst_prefix + raw_name[len(src_prefix) :]

        # Skip mtp.*, engram tables/connections (when disabled), and pruned layers.
        return None

    def can_handle(self, name: str) -> bool:
        return True

    def should_skip_without_loading(self, name: str) -> bool:
        target = self.module_key(name)
        if target is None:
            return True
        if self.inner is not None and self.inner.should_skip_without_loading(target):
            return True
        return False

    def record_skip_without_loading(self, name: str) -> None:
        self._skipped += 1

    def convert(self, name: str, tensor: torch.Tensor) -> ConvertedCheckpointTensor | None:
        target = self.module_key(name)
        if target is None:
            self._skipped += 1
            return None
        return maybe_convert_checkpoint_tensor(target, tensor, self.inner)

    def finalize(self) -> list[ConvertedCheckpointTensor]:
        if self.inner is None:
            return []
        return self.inner.finalize()

    def generated_tensors(self) -> list[ConvertedCheckpointTensor]:
        return []

    def is_dim0_zero_pad(self, name: str) -> bool:
        return False

    def fused_expert_target(self, name: str) -> tuple[str, int, int] | None:
        if self.inner is None:
            return None
        target = self.module_key(name)
        if target is None:
            return None
        return self.inner.fused_expert_target(target)

    def for_expert_range(self, start: int, num_local: int) -> DeepseekV41ReleaseSourceConverter:
        scoped_inner = self.inner.for_expert_range(start, num_local) if self.inner is not None else None
        return DeepseekV41ReleaseSourceConverter(
            self.config,
            scoped_inner,
            exact_map=self._exact_map,
            expert_prefixes=self._expert_prefixes,
        )


def create_deepseek_v41_checkpoint_tensor_converter(model) -> DeepseekV41ReleaseSourceConverter:
    """Factory registered on ``DeepseekV41ForCausalLM`` / ``DeepseekV41Model``."""
    inner = DeepseekV41LlmConverter(model.config.text_config, dequantize=True)
    return DeepseekV41ReleaseSourceConverter(model.config, inner)


__all__ = [
    "DeepseekV41ReleaseSourceConverter",
    "create_deepseek_v41_checkpoint_tensor_converter",
]
