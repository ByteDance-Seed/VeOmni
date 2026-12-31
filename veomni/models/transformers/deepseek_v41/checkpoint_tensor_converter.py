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
``model.visual.*``, ``model.layers.{i}.*``, ``model.norm.weight``) or bare
``DeepseekV41Model`` FQNs (``embed_tokens.weight``, ``visual.*``,
``layers.{i}.*``, ``norm.weight``) and delegates FP8 dense dequantization,
packed FP4 expert dequantization, and per-expert ``w1``/``w2``/``w3`` fusion to
:class:`DeepseekV41LlmConverter` from ``seed_omni/modules/deepseek_v41``. Also
passes through already-normalized HF/VeOmni checkpoints so resumed HF/DCP
checkpoints load seamlessly.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Generator

import torch

from ....utils import logging
from ...checkpoint.convert import (
    ConvertedCheckpointTensor,
    ExportNameMapper,
    maybe_convert_checkpoint_tensor,
    unwrap_checkpoint_model,
)
from ...checkpoint.convert import (
    export_weights as _export_weights,
)
from ...seed_omni.modules.deepseek_v41 import hf_layout
from ...seed_omni.modules.deepseek_v41.checkpoint_tensor_converter import DeepseekV41LlmConverter
from ...seed_omni.modules.deepseek_v41.llm.configuration import RELEASED_ENGRAM_LAYER_IDS
from ...seed_omni.modules.deepseek_v41.ngram.modeling import create_ngram_table_converter


logger = logging.get_logger(__name__)

_MODEL_PREFIX = "model."
_BARE_LAYER_NORMALIZED_RE = re.compile(
    r"^layers\.\d+\.(?:self_attn|input_layernorm|post_attention_layernorm|mlp|attn_hc|ffn_hc)\."
)
_BARE_ENGRAM_CONN_RE = re.compile(r"^layers\.(\d+)\.engram\.(?:q_weight|k_weight|wkv\.weight)$")
_EXPERT_PROJ_TO_W: dict[str, str] = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}
_RELEASE_FP8_DENSE_SUFFIXES: tuple[str, ...] = (
    ".attn.wq_a.weight",
    ".attn.wq_b.weight",
    ".attn.wkv.weight",
    ".attn.wo_a.weight",
    ".attn.wo_b.weight",
    ".attn.indexer.wq_b.weight",
    ".engram.wkv.weight",
    ".ffn.shared_experts.w1.weight",
    ".ffn.shared_experts.w2.weight",
    ".ffn.shared_experts.w3.weight",
)
_RELEASE_FP32_SUFFIXES: tuple[str, ...] = (
    ".attn.attn_sink",
    ".ffn.gate.bias",
    ".ffn.gate.bias_vl",
    ".hc_attn_fn",
    ".hc_attn_base",
    ".hc_attn_scale",
    ".hc_ffn_fn",
    ".hc_ffn_base",
    ".hc_ffn_scale",
)


def _extract_v41_quant_config(config) -> tuple[bool, int, str, str | None]:
    """Return ``(has_quant, fp8_block_size, scale_fmt, expert_dtype)`` from a V4.1 config."""
    text_cfg = getattr(config, "text_config", None)
    qcfg = getattr(config, "quantization_config", None) or getattr(text_cfg, "quantization_config", None)
    if not isinstance(qcfg, dict) or str(qcfg.get("quant_method", "")).lower() != "fp8":
        return False, 32, "ue8m0", None
    wbs = qcfg.get("weight_block_size") or [32, 32]
    fp8_block_size = int(wbs[0]) if isinstance(wbs, (list, tuple)) else int(wbs)
    scale_fmt = str(qcfg.get("scale_fmt") or "ue8m0")
    expert_dtype = qcfg.get("expert_dtype")
    return True, fp8_block_size, scale_fmt, (str(expert_dtype) if expert_dtype is not None else None)


def _strip_model_prefix(name: str) -> str:
    return name[len(_MODEL_PREFIX) :] if name.startswith(_MODEL_PREFIX) else name


def _is_causal_lm_normalized_key(name: str) -> bool:
    """Whether *name* is in monolithic ``DeepseekV41ForCausalLM`` FQN layout."""
    return name == "lm_head.weight" or name.startswith(_MODEL_PREFIX)


def _is_bare_normalized_key(name: str) -> bool:
    """Whether *name* is unambiguously in bare ``DeepseekV41Model`` FQN layout."""
    return (
        name == "embed_tokens.weight"
        or name.startswith(("embed_tokens.", "visual.", "ngram."))
        or bool(_BARE_LAYER_NORMALIZED_RE.match(name))
    )


def _build_release_key_map(
    config, *, bare_backbone: bool = False
) -> tuple[dict[str, str], tuple[tuple[str, str], ...]]:
    """Build exact dense key map and expert prefix map from release names -> released-index module FQNs.

    Uses the full 40-layer released indices (``layers.{i}.*`` -> ``[model.]layers.{i}.*``)
    so :class:`DeepseekV41LlmConverter` performs its own shrunk-stack remapping
    (e.g. ``2 -> 0``, ``20 -> 1`` when ``num_hidden_layers=2``) without double-remapping.
    """
    text_cfg = config.text_config
    num_source_layers = max(int(text_cfg.num_hidden_layers), hf_layout.RELEASED_NUM_HIDDEN_LAYERS)
    engram_enabled = bool(getattr(config, "enable_engram", False)) and bool(
        getattr(text_cfg, "engram_layer_ids", []) or []
    )
    ngram_prefix = "ngram." if bare_backbone else "model.ngram."

    dense_names: dict[str, str] = {
        "embed.weight": "model.embed_tokens.weight",
        "norm.weight": "model.norm.weight",
    }
    if not bare_backbone:
        dense_names["head.weight"] = "lm_head.weight"

    for layer in range(num_source_layers):
        dense_names.update(hf_layout.llm_layer_names(layer))
        if engram_enabled:
            dense_names.update(hf_layout.engram_connection_names(layer))

    if engram_enabled and getattr(config, "ngram_config", None) is not None:
        for released_key, table_key in hf_layout.ngram_table_names(config.ngram_config.layer_ids).items():
            dense_names[released_key] = f"{ngram_prefix}{table_key}"

    if bare_backbone:
        dense_names = {k: _strip_model_prefix(v) for k, v in dense_names.items()}
        expert_prefixes = tuple(
            (src, _strip_model_prefix(dst)) for src, dst in hf_layout.expert_prefixes(num_source_layers).items()
        )
    else:
        expert_prefixes = tuple(hf_layout.expert_prefixes(num_source_layers).items())

    exact_map: dict[str, str] = {}
    for released_key, target_key in dense_names.items():
        exact_map[released_key] = target_key
        exact_map[hf_layout.released_scale_name(released_key)] = hf_layout.module_scale_name(target_key)

    return exact_map, expert_prefixes


class _DeepseekV41CompositeInnerConverter:
    """Routes ``[model.]ngram.*`` keys to the n-gram table converter and LLM keys to ``DeepseekV41LlmConverter``."""

    def __init__(
        self,
        llm_converter: DeepseekV41LlmConverter,
        ngram_converter=None,
        *,
        bare_backbone: bool = False,
    ) -> None:
        self.llm_converter = llm_converter
        self.ngram_converter = ngram_converter
        self.bare_backbone = bare_backbone
        self.ngram_prefix = "ngram." if bare_backbone else "model.ngram."
        self._normalized_keys: set[str] = set()

    def mark_normalized_key(self, name: str) -> None:
        """Record an already-normalized FQN so release shrink-remapping is skipped."""
        self._normalized_keys.add(name)

    def _to_llm_key(self, name: str) -> str:
        if self.bare_backbone and not name.startswith(_MODEL_PREFIX):
            return f"{_MODEL_PREFIX}{name}"
        return name

    def _from_llm_key(self, name: str) -> str:
        return _strip_model_prefix(name) if self.bare_backbone else name

    def _strip_ngram(self, name: str) -> str | None:
        if name.startswith(self.ngram_prefix):
            return name[len(self.ngram_prefix) :]
        return None

    def checkpoint_row_counts(self) -> dict[str, tuple[int, int]]:
        if self.ngram_converter is None:
            return {}
        return {
            f"{self.ngram_prefix}{name}": rows for name, rows in self.ngram_converter.checkpoint_row_counts().items()
        }

    def crop_hf_export_tensor(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        sub = self._strip_ngram(name)
        if sub is None or self.ngram_converter is None:
            return tensor
        return self.ngram_converter.crop_hf_export_tensor(sub, tensor)

    def can_handle(self, name: str) -> bool:
        sub = self._strip_ngram(name)
        if sub is not None:
            return self.ngram_converter is not None and self.ngram_converter.can_handle(sub)
        if name in self._normalized_keys:
            return False
        return self.llm_converter.can_handle(self._to_llm_key(name))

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
        return bool(fn(self._to_llm_key(name), tensor)) if callable(fn) else False

    def should_skip_without_loading(self, name: str) -> bool:
        if self._strip_ngram(name) is not None or name in self._normalized_keys:
            return False
        return self.llm_converter.should_skip_without_loading(self._to_llm_key(name))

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
                return f"{self.ngram_prefix}{comp}" if comp is not None else None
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
            return ConvertedCheckpointTensor(name=f"{self.ngram_prefix}{result.name}", tensor=result.tensor)
        if name in self._normalized_keys:
            return ConvertedCheckpointTensor(name=name, tensor=tensor)
        result = self.llm_converter.convert(self._to_llm_key(name), tensor)
        if result is None:
            return None
        return ConvertedCheckpointTensor(name=self._from_llm_key(result.name), tensor=result.tensor)

    def finalize(self) -> list[ConvertedCheckpointTensor]:
        out = [
            ConvertedCheckpointTensor(name=self._from_llm_key(item.name), tensor=item.tensor)
            for item in self.llm_converter.finalize()
        ]
        if self.ngram_converter is not None:
            for item in self.ngram_converter.finalize():
                out.append(ConvertedCheckpointTensor(name=f"{self.ngram_prefix}{item.name}", tensor=item.tensor))
        return out

    def fused_expert_target(self, name: str) -> tuple[str, int] | None:
        if self._strip_ngram(name) is not None or name in self._normalized_keys:
            return None
        target = self.llm_converter.fused_expert_target(self._to_llm_key(name))
        if target is None:
            return None
        return (self._from_llm_key(target[0]), *target[1:])

    def for_expert_range(self, start: int, num_local: int) -> _DeepseekV41CompositeInnerConverter:
        scoped = _DeepseekV41CompositeInnerConverter(
            self.llm_converter.for_expert_range(start, num_local),
            ngram_converter=None,
            bare_backbone=self.bare_backbone,
        )
        scoped._normalized_keys = self._normalized_keys
        return scoped


class DeepseekV41ReleaseSourceConverter:
    """Streaming release-to-module converter supporting both dense and EP/EMB-sharded load."""

    # HF saves keep native normalized FQNs (including frozen Engram tables);
    # export_weights() targets rollout engines in DeepSeek-V4.1 release layout.
    use_export_weights_for_hf_save = False

    def __init__(
        self,
        config,
        inner: _DeepseekV41CompositeInnerConverter | DeepseekV41LlmConverter,
        *,
        bare_backbone: bool = False,
        exact_map: dict[str, str] | None = None,
        expert_prefixes: tuple[tuple[str, str], ...] | None = None,
        source_path: str | None = None,
        expert_scoped: bool = False,
    ) -> None:
        self.config = config
        self.inner = inner
        self.bare_backbone = bare_backbone
        self._vision_prefix = "visual." if bare_backbone else "model.visual."
        self._ngram_prefix = "ngram." if bare_backbone else "model.ngram."
        self.enable_vision = bool(getattr(config, "enable_vision", True))
        if exact_map is None or expert_prefixes is None:
            exact_map, expert_prefixes = _build_release_key_map(config, bare_backbone=bare_backbone)
        self._exact_map = exact_map
        self._expert_prefixes = expert_prefixes
        text_cfg = getattr(config, "text_config", config)
        self._local_engram_layers = {int(i) for i in (getattr(text_cfg, "engram_layer_ids", []) or [])}
        self._skipped = 0
        self._saw_token_map = False
        self._expert_scoped = expert_scoped
        self._saw_bare_normalized = False
        self._source_path = source_path if source_path is not None else (getattr(config, "_name_or_path", "") or "")

    def set_source_path(self, source_path: str) -> None:
        if source_path:
            self._source_path = source_path

    def _is_normalized_input(self, raw_name: str) -> bool:
        if _is_causal_lm_normalized_key(raw_name):
            return True
        if not self.bare_backbone:
            return False
        if _is_bare_normalized_key(raw_name):
            self._saw_bare_normalized = True
            return True
        match = _BARE_ENGRAM_CONN_RE.match(raw_name)
        if match is not None:
            layer_id = int(match.group(1))
            if self._saw_bare_normalized or (
                layer_id in self._local_engram_layers and layer_id not in RELEASED_ENGRAM_LAYER_IDS
            ):
                return True
        return False

    def module_key(self, raw_name: str) -> str | None:
        # Pass through already-normalized HF/VeOmni keys (e.g. saved checkpoints)
        # without applying release-index layer shrink-remapping.
        if self._is_normalized_input(raw_name):
            if self.bare_backbone and raw_name == "lm_head.weight":
                return None
            target = _strip_model_prefix(raw_name) if self.bare_backbone else raw_name
            if not self.enable_vision and target.startswith(self._vision_prefix):
                return None
            if target == f"{self._ngram_prefix}token_map":
                self._saw_token_map = True
            if self.inner is not None and hasattr(self.inner, "mark_normalized_key"):
                self.inner.mark_normalized_key(target)
            return target

        # Vision tower keys: vision.*, aligner.*, image_start, image_end, image_newline.
        if raw_name.startswith(hf_layout.VISION_PREFIXES):
            if not self.enable_vision:
                return None
            return f"{self._vision_prefix}{raw_name}"

        mapped = self._exact_map.get(raw_name)
        if mapped is not None:
            return mapped

        for src_prefix, dst_prefix in self._expert_prefixes:
            if raw_name.startswith(src_prefix):
                return dst_prefix + raw_name[len(src_prefix) :]

        # Skip mtp.*, engram tables/connections (when disabled), head (on bare backbone), and pruned layers.
        return None

    def can_handle(self, name: str) -> bool:
        return True

    def should_skip_without_loading(self, name: str) -> bool:
        target = self.module_key(name)
        if target is None:
            return True
        if self._is_normalized_input(name):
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
        if self._is_normalized_input(name) and not target.startswith(self._ngram_prefix):
            return ConvertedCheckpointTensor(name=target, tensor=tensor)
        return maybe_convert_checkpoint_tensor(target, tensor, self.inner)

    def finalize(self) -> list[ConvertedCheckpointTensor]:
        out = list(self.inner.finalize()) if self.inner is not None else []
        out.extend(self.generated_tensors())
        return out

    def _resolve_tokenizer_source(self) -> str:
        source_path = self._source_path or getattr(self.config, "_name_or_path", "") or ""
        if not source_path:
            raise FileNotFoundError(
                "Cannot generate DeepSeek-V4.1 Engram `token_map`: checkpoint does not contain "
                f"`{self._ngram_prefix}token_map` and no source_path / `_name_or_path` was provided."
            )
        if os.path.isdir(source_path):
            if os.path.exists(os.path.join(source_path, "tokenizer.json")) or os.path.exists(
                os.path.join(source_path, "tokenizer_config.json")
            ):
                return source_path
            raise FileNotFoundError(
                f"Cannot generate DeepSeek-V4.1 Engram `token_map`: local directory '{source_path}' "
                "contains neither 'tokenizer.json' nor 'tokenizer_config.json'."
            )

        from transformers.utils.hub import cached_file

        for filename in ("tokenizer.json", "tokenizer_config.json"):
            resolved = cached_file(
                source_path,
                filename,
                _raise_exceptions_for_gated_repo=False,
                _raise_exceptions_for_missing_entries=False,
                _raise_exceptions_for_connection_errors=False,
            )
            if resolved is not None:
                return os.path.dirname(resolved)

        raise FileNotFoundError(
            f"Cannot generate DeepSeek-V4.1 Engram `token_map`: could not resolve tokenizer files "
            f"('tokenizer.json' or 'tokenizer_config.json') from '{source_path}'."
        )

    def generated_tensors(self) -> list[ConvertedCheckpointTensor]:
        if self._saw_token_map or self._expert_scoped:
            return []
        ngram_cfg = getattr(self.config, "ngram_config", None)
        if not getattr(self.config, "enable_engram", False) or ngram_cfg is None:
            return []
        tokenizer_dir = self._resolve_tokenizer_source()
        token_map = hf_layout.build_ngram_token_map(tokenizer_dir, ngram_cfg)
        return [ConvertedCheckpointTensor(name=f"{self._ngram_prefix}token_map", tensor=token_map)]

    def is_dim0_zero_pad(self, name: str) -> bool:
        target = self.module_key(name)
        if target is None or self.inner is None:
            return False
        fn = getattr(self.inner, "is_dim0_zero_pad", None)
        return bool(fn(target)) if callable(fn) else False

    def checkpoint_row_counts(self) -> dict[str, tuple[int, int]]:
        getter = getattr(self.inner, "checkpoint_row_counts", None)
        return getter() if callable(getter) else {}

    def crop_hf_export_tensor(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """Export receives model FQNs before conversion to release keys."""
        crop = getattr(self.inner, "crop_hf_export_tensor", None)
        return crop(name, tensor) if callable(crop) else tensor

    def fused_expert_target(self, name: str) -> tuple[str, int] | None:
        if self.inner is None or self._is_normalized_input(name):
            return None
        target = self.module_key(name)
        if target is None:
            return None
        return self.inner.fused_expert_target(target)

    def for_expert_range(self, start: int, num_local: int) -> DeepseekV41ReleaseSourceConverter:
        """Return a range-restricted copy that emits no whole-tensor generated outputs."""
        scoped_inner = self.inner.for_expert_range(start, num_local) if self.inner is not None else None
        return DeepseekV41ReleaseSourceConverter(
            self.config,
            scoped_inner,
            bare_backbone=self.bare_backbone,
            exact_map=self._exact_map,
            expert_prefixes=self._expert_prefixes,
            source_path=self._source_path,
            expert_scoped=True,
        )

    def get_export_name_mapper(
        self,
        model: torch.nn.Module,
        *,
        skip_frozen_engram: bool = True,
    ) -> ExportNameMapper:
        """Pure release-format name mapper for sharded weight export (without quantization)."""
        unwrapped = unwrap_checkpoint_model(model)

        skip_names: set[str] = set()
        if skip_frozen_engram:
            for pname, param in unwrapped.named_parameters():
                if pname.startswith(self._ngram_prefix) and not param.requires_grad:
                    skip_names.add(pname)
            for bname, _ in unwrapped.named_buffers():
                if bname.startswith(self._ngram_prefix):
                    skip_names.add(bname)

        reverse_dense_map: dict[str, str] = {
            target: released for released, target in self._exact_map.items() if not released.endswith(".scale")
        }
        reverse_ngram_scale_map: dict[str, str] = {
            hf_layout.module_scale_name(target): hf_layout.released_scale_name(released)
            for released, target in self._exact_map.items()
            if not released.endswith(".scale") and target.startswith(self._ngram_prefix)
        }
        reverse_expert_prefixes = tuple((dst, src) for src, dst in self._expert_prefixes)
        vision_prefix = self._vision_prefix

        def _map_dense(name: str) -> str | None:
            if name.startswith(vision_prefix):
                return name[len(vision_prefix) :]
            ngram_scale = reverse_ngram_scale_map.get(name)
            if ngram_scale is not None:
                return ngram_scale
            return reverse_dense_map.get(name)

        def _map_expert(name: str, expert_id: int) -> list[tuple[str, str]]:
            for dst_prefix, src_prefix in reverse_expert_prefixes:
                if name.startswith(dst_prefix):
                    proj = name[len(dst_prefix) :]
                    if proj == "gate_up_proj":
                        return [
                            (f"{src_prefix}{expert_id}.w1.weight", "gate"),
                            (f"{src_prefix}{expert_id}.w3.weight", "up"),
                        ]
                    if proj == "down_proj":
                        return [(f"{src_prefix}{expert_id}.w2.weight", "down")]
                    break
            return []

        def _keep_fp32(hf_name: str) -> bool:
            return hf_name.endswith(_RELEASE_FP32_SUFFIXES)

        return ExportNameMapper(
            skip_names=frozenset(skip_names),
            map_dense=_map_dense,
            map_expert=_map_expert,
            keep_fp32=_keep_fp32,
        )

    def export_weights(
        self,
        model: torch.nn.Module,
        *,
        should_quantize: Callable[[str], bool] | None = None,
        skip_frozen_engram: bool = True,
    ) -> Generator[tuple[str, torch.Tensor]]:
        """Export ``DeepseekV41ForCausalLM`` / ``DeepseekV41Model`` in release format with FP8/FP4 quantization.

        Skips frozen Engram n-gram tables (``[model.]ngram.*``) before unsharding their EMB-sharded
        ``DTensor``s when ``skip_frozen_engram=True`` (the rollout weight-sync default, since the
        91.6 GiB/table Engram embeddings are frozen and loaded directly from safetensors on rollout).
        """
        unwrapped = model
        while isinstance(getattr(unwrapped, "module", None), torch.nn.Module):
            next_model = unwrapped.module
            if next_model is unwrapped:
                break
            unwrapped = next_model

        skip_names: set[str] = set()
        if skip_frozen_engram:
            for pname, param in unwrapped.named_parameters():
                if pname.startswith(self._ngram_prefix) and not param.requires_grad:
                    skip_names.add(pname)
            for bname, _ in unwrapped.named_buffers():
                if bname.startswith(self._ngram_prefix):
                    skip_names.add(bname)

        config = getattr(unwrapped, "root_config", getattr(unwrapped, "config", self.config))
        has_quant, fp8_block_size, scale_fmt, expert_dtype = _extract_v41_quant_config(config)
        if has_quant:
            from ..deepseek_v4.export_quant import fp4_act_quant, fp8_weight_quant

        reverse_dense_map: dict[str, str] = {
            target: released for released, target in self._exact_map.items() if not released.endswith(".scale")
        }
        reverse_ngram_scale_map: dict[str, tuple[str, str]] = {
            hf_layout.module_scale_name(target): (released, hf_layout.released_scale_name(released))
            for released, target in self._exact_map.items()
            if not released.endswith(".scale") and target.startswith(self._ngram_prefix)
        }
        reverse_expert_prefixes = tuple((dst, src) for src, dst in self._expert_prefixes)
        ngram_keep: dict[str, bool] = {}
        pending_ngram_scales: dict[str, tuple[str, torch.Tensor]] = {}

        for name, param in _export_weights(model, skip_names=skip_names or None):
            if name.startswith(self._ngram_prefix):
                param = self.crop_hf_export_tensor(name, param)

            # 1. Vision tower keys (BF16, unquantized)
            if name.startswith(self._vision_prefix):
                origin = name[len(self._vision_prefix) :]
                if should_quantize is not None and not should_quantize(origin):
                    continue
                if param.dtype == torch.float32:
                    param = param.to(torch.bfloat16)
                yield origin, param
                continue

            # Stored quantized Engram n-gram table scales (paired with their base weight).
            ngram_scale_entry = reverse_ngram_scale_map.get(name)
            if ngram_scale_entry is not None:
                base_origin, scale_origin = ngram_scale_entry
                if base_origin in ngram_keep:
                    if ngram_keep.pop(base_origin):
                        yield scale_origin, param
                else:
                    pending_ngram_scales[base_origin] = (scale_origin, param)
                continue

            # 2. Dense LLM & per-layer Engram connection keys (plus n-gram table weights when not skipped)
            origin = reverse_dense_map.get(name)
            if origin is not None:
                keep = should_quantize is None or should_quantize(origin)
                pending_scale: tuple[str, torch.Tensor] | None = None
                if name.startswith(self._ngram_prefix):
                    pending_scale = pending_ngram_scales.pop(origin, None)
                    if pending_scale is None:
                        ngram_keep[origin] = keep
                if not keep:
                    continue
                if has_quant and origin.endswith(_RELEASE_FP8_DENSE_SUFFIXES):
                    scale_name = hf_layout.released_scale_name(origin)
                    weight, scale = fp8_weight_quant(
                        param,
                        block_size=fp8_block_size,
                        scale_fmt=scale_fmt,
                        scale_dtype=torch.float8_e8m0fnu,
                    )
                    yield origin, weight
                    yield scale_name, scale
                else:
                    if param.dtype == torch.float32 and not origin.endswith(_RELEASE_FP32_SUFFIXES):
                        param = param.to(torch.bfloat16)
                    yield origin, param
                    if pending_scale is not None:
                        yield pending_scale
                continue

            # 3. Routed MoE expert keys (already split per-expert by _export_weights)
            expert_origin: str | None = None
            for dst_prefix, src_prefix in reverse_expert_prefixes:
                if name.startswith(dst_prefix):
                    rest = name[len(dst_prefix) :]
                    fields = rest.split(".")
                    if len(fields) >= 2 and fields[-2] in _EXPERT_PROJ_TO_W:
                        fields[-2] = _EXPERT_PROJ_TO_W[fields[-2]]
                        expert_origin = src_prefix + ".".join(fields)
                    break

            if expert_origin is not None:
                if should_quantize is not None and not should_quantize(expert_origin):
                    continue
                if has_quant and expert_dtype == "fp4":
                    scale_name = hf_layout.released_scale_name(expert_origin)
                    weight, scale = fp4_act_quant(param, block_size=32)
                    weight = weight.view(torch.int8)
                    yield expert_origin, weight
                    yield scale_name, scale
                elif has_quant:
                    scale_name = hf_layout.released_scale_name(expert_origin)
                    weight, scale = fp8_weight_quant(
                        param,
                        block_size=fp8_block_size,
                        scale_fmt=scale_fmt,
                        scale_dtype=torch.float8_e8m0fnu,
                    )
                    yield expert_origin, weight
                    yield scale_name, scale
                else:
                    # Clone out of _export_weights' reused EP broadcast buffer.
                    out = param.to(torch.bfloat16) if param.dtype == torch.float32 else param
                    yield expert_origin, out.contiguous().clone()
                continue

            logger.warning_rank0(f"Skipping DeepSeek-V4.1 exported tensor with no release mapping: {name}")

        for base_origin, (scale_origin, scale_param) in pending_ngram_scales.items():
            if should_quantize is None or should_quantize(base_origin):
                yield scale_origin, scale_param


def create_deepseek_v41_checkpoint_tensor_converter(model) -> DeepseekV41ReleaseSourceConverter:
    """Factory registered on ``DeepseekV41ForCausalLM`` / ``DeepseekV41Model``."""
    root_config = getattr(model, "root_config", model.config)
    text_config = getattr(root_config, "text_config", root_config)
    bare_backbone = not hasattr(model, "model")
    llm_converter = DeepseekV41LlmConverter(text_config, dequantize=True)
    backbone = getattr(model, "model", model)
    ngram_module = getattr(backbone, "ngram", None)
    ngram_converter = create_ngram_table_converter(ngram_module) if ngram_module is not None else None
    inner = _DeepseekV41CompositeInnerConverter(
        llm_converter,
        ngram_converter=ngram_converter,
        bare_backbone=bare_backbone,
    )
    return DeepseekV41ReleaseSourceConverter(root_config, inner, bare_backbone=bare_backbone)


def convert_deepseek_v41_fqn_to_index_mapping(
    fqn_to_index_mapping: dict[str, int],
    model=None,
) -> dict[str, int]:
    """Translate release or saved safetensors index keys onto the selected model's FQNs."""
    if not fqn_to_index_mapping or model is None:
        return dict(fqn_to_index_mapping)

    converter = create_deepseek_v41_checkpoint_tensor_converter(model)
    inner = converter.inner
    llm_converter = inner.llm_converter
    ngram_prefix = converter._ngram_prefix
    if converter.bare_backbone and any(_is_bare_normalized_key(k) for k in fqn_to_index_mapping):
        converter._saw_bare_normalized = True

    converted: dict[str, int] = {}
    ngram_shard: int | None = None

    for raw_key, shard_idx in fqn_to_index_mapping.items():
        if converter._is_normalized_input(raw_key):
            target = converter.module_key(raw_key)
            if target is None:
                continue
            converted[target] = shard_idx
            if target.startswith(ngram_prefix) and ngram_shard is None:
                ngram_shard = shard_idx
            continue

        expert_target = converter.fused_expert_target(raw_key)
        if expert_target is not None:
            converted.setdefault(expert_target[0], shard_idx)
            continue

        target = converter.module_key(raw_key)
        if target is None:
            continue
        if target.startswith(ngram_prefix):
            converted.setdefault(target, shard_idx)
            if ngram_shard is None:
                ngram_shard = shard_idx
            continue

        rewritten = llm_converter._rewrite(inner._to_llm_key(target))
        if rewritten is not None:
            converted.setdefault(inner._from_llm_key(rewritten), shard_idx)

    if (
        getattr(converter.config, "enable_engram", False)
        and getattr(converter.config, "ngram_config", None) is not None
    ):
        converted.setdefault(f"{ngram_prefix}token_map", ngram_shard if ngram_shard is not None else 1)

    return converted


__all__ = [
    "DeepseekV41ReleaseSourceConverter",
    "convert_deepseek_v41_fqn_to_index_mapping",
    "create_deepseek_v41_checkpoint_tensor_converter",
]
