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

import os

import torch

from ...checkpoint.convert import (
    ConvertedCheckpointTensor,
    maybe_convert_checkpoint_tensor,
)
from ...seed_omni.modules.deepseek_v41 import hf_layout
from ...seed_omni.modules.deepseek_v41.checkpoint_tensor_converter import DeepseekV41LlmConverter
from ...seed_omni.modules.deepseek_v41.ngram.modeling import create_ngram_table_converter


_NGRAM_PREFIX = "model.ngram."


def _is_normalized_key(name: str) -> bool:
    """Whether *name* is already in monolithic ``DeepseekV41ForCausalLM`` FQN layout."""
    return name == "lm_head.weight" or name.startswith("model.")


def _build_release_key_map(config) -> tuple[dict[str, str], tuple[tuple[str, str], ...]]:
    """Build exact dense key map and expert prefix map from release names -> released-index module FQNs.

    Uses the full 40-layer released indices (``layers.{i}.*`` -> ``model.layers.{i}.*``)
    so :class:`DeepseekV41LlmConverter` performs its own shrunk-stack remapping
    (e.g. ``2 -> 0``, ``20 -> 1`` when ``num_hidden_layers=2``) without double-remapping.
    """
    text_cfg = config.text_config
    num_source_layers = max(int(text_cfg.num_hidden_layers), hf_layout.RELEASED_NUM_HIDDEN_LAYERS)
    engram_enabled = bool(getattr(config, "enable_engram", False)) and bool(
        getattr(text_cfg, "engram_layer_ids", []) or []
    )

    dense_names: dict[str, str] = {
        "embed.weight": "model.embed_tokens.weight",
        "head.weight": "lm_head.weight",
        "norm.weight": "model.norm.weight",
    }
    for layer in range(num_source_layers):
        dense_names.update(hf_layout.llm_layer_names(layer))
        if engram_enabled:
            dense_names.update(hf_layout.engram_connection_names(layer))

    if engram_enabled and getattr(config, "ngram_config", None) is not None:
        for released_key, table_key in hf_layout.ngram_table_names(config.ngram_config.layer_ids).items():
            dense_names[released_key] = f"{_NGRAM_PREFIX}{table_key}"

    expert_prefixes = tuple(hf_layout.expert_prefixes(num_source_layers).items())

    exact_map: dict[str, str] = {}
    for released_key, target_key in dense_names.items():
        exact_map[released_key] = target_key
        exact_map[hf_layout.released_scale_name(released_key)] = hf_layout.module_scale_name(target_key)

    return exact_map, expert_prefixes


class _DeepseekV41CompositeInnerConverter:
    """Routes ``model.ngram.*`` keys to the n-gram table converter and LLM keys to ``DeepseekV41LlmConverter``."""

    def __init__(self, llm_converter: DeepseekV41LlmConverter, ngram_converter=None) -> None:
        self.llm_converter = llm_converter
        self.ngram_converter = ngram_converter
        self._normalized_keys: set[str] = set()

    def mark_normalized_key(self, name: str) -> None:
        """Record an already-normalized FQN so release shrink-remapping is skipped."""
        self._normalized_keys.add(name)

    @staticmethod
    def _strip_ngram(name: str) -> str | None:
        if name.startswith(_NGRAM_PREFIX):
            return name[len(_NGRAM_PREFIX) :]
        return None

    def can_handle(self, name: str) -> bool:
        sub = self._strip_ngram(name)
        if sub is not None:
            return self.ngram_converter is not None and self.ngram_converter.can_handle(sub)
        if name in self._normalized_keys:
            return False
        return self.llm_converter.can_handle(name)

    def can_handle_tensor(self, name: str, tensor: torch.Tensor) -> bool:
        sub = self._strip_ngram(name)
        if sub is not None:
            if self.ngram_converter is None:
                return False
            fn = getattr(self.ngram_converter, "can_handle_tensor", None)
            return bool(fn(sub, tensor)) if callable(fn) else False
        if name in self._normalized_keys:
            return False
        fn = getattr(self.llm_converter, "can_handle_tensor", None)
        return bool(fn(name, tensor)) if callable(fn) else False

    def should_skip_without_loading(self, name: str) -> bool:
        if self._strip_ngram(name) is not None or name in self._normalized_keys:
            return False
        return self.llm_converter.should_skip_without_loading(name)

    def is_dim0_zero_pad(self, name: str) -> bool:
        sub = self._strip_ngram(name)
        if sub is not None and self.ngram_converter is not None:
            fn = getattr(self.ngram_converter, "is_dim0_zero_pad", None)
            return bool(fn(sub)) if callable(fn) else False
        return False

    def dim0_min_rows(self, name: str) -> int | None:
        sub = self._strip_ngram(name)
        if sub is not None and self.ngram_converter is not None:
            fn = getattr(self.ngram_converter, "dim0_min_rows", None)
            return fn(sub) if callable(fn) else None
        return None

    def dim0_rowwise_companion(self, name: str) -> str | None:
        sub = self._strip_ngram(name)
        if sub is not None and self.ngram_converter is not None:
            fn = getattr(self.ngram_converter, "dim0_rowwise_companion", None)
            if callable(fn):
                comp = fn(sub)
                return f"{_NGRAM_PREFIX}{comp}" if comp is not None else None
        return None

    def convert_rows(self, name: str, rows: torch.Tensor, companion_rows: torch.Tensor) -> torch.Tensor:
        sub = self._strip_ngram(name)
        if sub is not None and self.ngram_converter is not None:
            return self.ngram_converter.convert_rows(sub, rows, companion_rows)
        raise NotImplementedError(f"convert_rows is not implemented for '{name}'")

    def convert(self, name: str, tensor: torch.Tensor) -> ConvertedCheckpointTensor | None:
        sub = self._strip_ngram(name)
        if sub is not None:
            if self.ngram_converter is None:
                return ConvertedCheckpointTensor(name=name, tensor=tensor)
            result = self.ngram_converter.convert(sub, tensor)
            if result is None:
                return None
            return ConvertedCheckpointTensor(name=f"{_NGRAM_PREFIX}{result.name}", tensor=result.tensor)
        if name in self._normalized_keys:
            return ConvertedCheckpointTensor(name=name, tensor=tensor)
        return self.llm_converter.convert(name, tensor)

    def finalize(self) -> list[ConvertedCheckpointTensor]:
        out = list(self.llm_converter.finalize())
        if self.ngram_converter is not None:
            for item in self.ngram_converter.finalize():
                out.append(ConvertedCheckpointTensor(name=f"{_NGRAM_PREFIX}{item.name}", tensor=item.tensor))
        return out

    def fused_expert_target(self, name: str) -> tuple[str, int, int] | None:
        if self._strip_ngram(name) is not None or name in self._normalized_keys:
            return None
        return self.llm_converter.fused_expert_target(name)

    def for_expert_range(self, start: int, num_local: int) -> _DeepseekV41CompositeInnerConverter:
        scoped = _DeepseekV41CompositeInnerConverter(
            self.llm_converter.for_expert_range(start, num_local),
            ngram_converter=None,
        )
        scoped._normalized_keys = self._normalized_keys
        return scoped


class DeepseekV41ReleaseSourceConverter:
    """Streaming release-to-module converter supporting both dense and EP/EMB-sharded load."""

    def __init__(
        self,
        config,
        inner: _DeepseekV41CompositeInnerConverter | DeepseekV41LlmConverter,
        *,
        exact_map: dict[str, str] | None = None,
        expert_prefixes: tuple[tuple[str, str], ...] | None = None,
        source_path: str | None = None,
    ) -> None:
        self.config = config
        self.inner = inner
        self.enable_vision = bool(getattr(config, "enable_vision", True))
        if exact_map is None or expert_prefixes is None:
            exact_map, expert_prefixes = _build_release_key_map(config)
        self._exact_map = exact_map
        self._expert_prefixes = expert_prefixes
        self._skipped = 0
        self._saw_token_map = False
        self._source_path = source_path if source_path is not None else (getattr(config, "_name_or_path", "") or "")

    def set_source_path(self, source_path: str) -> None:
        if source_path:
            self._source_path = source_path

    def module_key(self, raw_name: str) -> str | None:
        # Pass through already-normalized HF/VeOmni keys (e.g. saved checkpoints)
        # without applying release-index layer shrink-remapping.
        if _is_normalized_key(raw_name):
            if not self.enable_vision and raw_name.startswith("model.visual."):
                return None
            if raw_name == f"{_NGRAM_PREFIX}token_map":
                self._saw_token_map = True
            if self.inner is not None and hasattr(self.inner, "mark_normalized_key"):
                self.inner.mark_normalized_key(raw_name)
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
        if _is_normalized_key(name):
            return False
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
        if _is_normalized_key(name) and not name.startswith(_NGRAM_PREFIX):
            return ConvertedCheckpointTensor(name=target, tensor=tensor)
        return maybe_convert_checkpoint_tensor(target, tensor, self.inner)

    def finalize(self) -> list[ConvertedCheckpointTensor]:
        out = list(self.inner.finalize()) if self.inner is not None else []
        out.extend(self.generated_tensors())
        return out

    def generated_tensors(self) -> list[ConvertedCheckpointTensor]:
        if self._saw_token_map:
            return []
        ngram_cfg = getattr(self.config, "ngram_config", None)
        if not getattr(self.config, "enable_engram", False) or ngram_cfg is None:
            return []
        source_path = self._source_path or getattr(self.config, "_name_or_path", "") or ""
        if not source_path or not os.path.isdir(source_path):
            return []
        if not (
            os.path.exists(os.path.join(source_path, "tokenizer.json"))
            or os.path.exists(os.path.join(source_path, "tokenizer_config.json"))
        ):
            return []
        token_map = hf_layout.build_ngram_token_map(source_path, ngram_cfg)
        return [ConvertedCheckpointTensor(name=f"{_NGRAM_PREFIX}token_map", tensor=token_map)]

    def is_dim0_zero_pad(self, name: str) -> bool:
        target = self.module_key(name)
        if target is None or self.inner is None:
            return False
        fn = getattr(self.inner, "is_dim0_zero_pad", None)
        return bool(fn(target)) if callable(fn) else False

    def fused_expert_target(self, name: str) -> tuple[str, int, int] | None:
        if self.inner is None or _is_normalized_key(name):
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
            source_path=self._source_path,
        )


def create_deepseek_v41_checkpoint_tensor_converter(model) -> DeepseekV41ReleaseSourceConverter:
    """Factory registered on ``DeepseekV41ForCausalLM`` / ``DeepseekV41Model``."""
    root_config = getattr(model, "root_config", model.config)
    text_config = getattr(root_config, "text_config", root_config)
    llm_converter = DeepseekV41LlmConverter(text_config, dequantize=True)
    backbone = getattr(model, "model", model)
    ngram_module = getattr(backbone, "ngram", None)
    ngram_converter = create_ngram_table_converter(ngram_module) if ngram_module is not None else None
    inner = _DeepseekV41CompositeInnerConverter(llm_converter, ngram_converter=ngram_converter)
    return DeepseekV41ReleaseSourceConverter(root_config, inner)


def convert_deepseek_v41_fqn_to_index_mapping(
    fqn_to_index_mapping: dict[str, int],
    model=None,
) -> dict[str, int]:
    """Translate release safetensors index keys onto monolithic ``DeepseekV41ForCausalLM`` FQNs."""
    if not fqn_to_index_mapping or model is None:
        return dict(fqn_to_index_mapping)

    converter = create_deepseek_v41_checkpoint_tensor_converter(model)
    llm_converter = converter.inner.llm_converter
    converted: dict[str, int] = {}
    ngram_shard: int | None = None

    for raw_key, shard_idx in fqn_to_index_mapping.items():
        if _is_normalized_key(raw_key):
            converted[raw_key] = shard_idx
            if raw_key.startswith(_NGRAM_PREFIX) and ngram_shard is None:
                ngram_shard = shard_idx
            continue

        expert_target = converter.fused_expert_target(raw_key)
        if expert_target is not None:
            converted.setdefault(expert_target[0], shard_idx)
            continue

        target = converter.module_key(raw_key)
        if target is None:
            continue
        if target.startswith(_NGRAM_PREFIX):
            converted.setdefault(target, shard_idx)
            if ngram_shard is None:
                ngram_shard = shard_idx
            continue

        rewritten = llm_converter._rewrite(target)
        if rewritten is not None:
            converted.setdefault(rewritten, shard_idx)

    if (
        getattr(converter.config, "enable_engram", False)
        and getattr(converter.config, "ngram_config", None) is not None
    ):
        converted.setdefault(f"{_NGRAM_PREFIX}token_map", ngram_shard if ngram_shard is not None else 1)

    return converted


__all__ = [
    "DeepseekV41ReleaseSourceConverter",
    "convert_deepseek_v41_fqn_to_index_mapping",
    "create_deepseek_v41_checkpoint_tensor_converter",
]
