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

"""Direct HuggingFace checkpoint layout for Qwen4 under SeedOmni.

Registered under both ``OMNI_HF_LAYOUT_REGISTRY["qwen4_moe"]`` (the upstream
``Qwen4-35B-A3B`` checkpoint ``model_type``) and ``OMNI_HF_LAYOUT_REGISTRY["qwen4_exp"]``.

Five-module split::

    qwen4_vision        # model.visual.*
    qwen4_text_encoder  # model.language_model.embed_tokens.* + lm_head.* + tokenizer
    qwen4_ple           # model.language_model.layers.{i}.ple.ple_embedding.* (128 shards)
    qwen4_llm           # the rest of model.language_model.* (40 layers + layer-1 PLE fusion)
    qwen4_mtp           # mtp.* (1-layer QSA + 256-expert MoE + mHC)

Every prefix mapping is bijective and longest-prefix-first, so direct loading
from and HF export back to ``Qwen4-35B-A3B`` preserves every key verbatim.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

from ...utils.hf_layout import OMNI_HF_LAYOUT_REGISTRY, OmniHFLayout, OmniHFModuleLayout
from .llm.configuration import Qwen4LLMConfig
from .mtp.configuration import Qwen4MTPConfig
from .ple.configuration import Qwen4PLEConfig
from .text_encoder.configuration import Qwen4TextEncoderConfig
from .text_encoder.processing import build_qwen4_tokenizer
from .vision.configuration import Qwen4VisionEncoderConfig
from .vision.processing import Qwen4VisionImageProcessor, Qwen4VisionVideoProcessor


class _RawQwen4HFConfig(SimpleNamespace):
    """Lightweight config view loaded directly from ``config.json`` (works for ``qwen4_moe`` & ``qwen4_exp``)."""

    def to_dict(self) -> Dict[str, Any]:
        return dict(self._raw)


def _load_qwen4_hf_config(source_path: str) -> Any:
    """Read ``config.json`` directly so ``qwen4_moe`` loads cleanly on transformers 5.24+."""
    cfg_path = os.path.join(source_path, "config.json")
    with open(cfg_path, encoding="utf-8") as f:
        raw = json.load(f)
    return _RawQwen4HFConfig(_raw=raw, **raw)


def _get_dict(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    val = getattr(obj, key, default)
    if hasattr(val, "to_dict"):
        return val.to_dict()
    return val


def _read_ple_layer_ids(source_path: str | None) -> List[int]:
    """Read 1-indexed ``ple_layer_ids`` from ``source_path/config.json`` (default ``[2]``)."""
    if not source_path:
        return [2]
    cfg_path = os.path.join(source_path, "config.json")
    if not os.path.isfile(cfg_path):
        return [2]
    with open(cfg_path, encoding="utf-8") as f:
        raw = json.load(f)
    tc = raw.get("text_config", raw)
    return [int(i) for i in tc.get("ple_layer_ids", [2])]


def _vision_config(hf_config: Any) -> Qwen4VisionEncoderConfig:
    vc = _get_dict(hf_config, "vision_config", {})
    return Qwen4VisionEncoderConfig(vision_config=dict(vc))


def _text_encoder_config(hf_config: Any) -> Qwen4TextEncoderConfig:
    tc = _get_dict(hf_config, "text_config", {})
    outer_tie = _get_dict(hf_config, "tie_word_embeddings", None)
    tie = bool(outer_tie) if outer_tie is not None else bool(tc.get("tie_word_embeddings", False))
    return Qwen4TextEncoderConfig(
        vocab_size=int(tc.get("vocab_size", 248320)),
        hidden_size=int(tc.get("hidden_size", 2048)),
        tie_word_embeddings=tie,
        lm_head_bias=False,
    )


def _ple_config(hf_config: Any) -> Qwen4PLEConfig:
    tc = _get_dict(hf_config, "text_config", {})
    return Qwen4PLEConfig(
        vocab_size=int(tc.get("vocab_size", 248320)),
        hidden_size=int(tc.get("hidden_size", 2048)),
        ple_embed_dim=int(tc.get("ple_embed_dim", tc.get("hidden_size", 2048))),
        ple_layer_ids=[int(i) for i in tc.get("ple_layer_ids", [2])],
        ngram_size=int(tc.get("ngram_size", 3)),
        heads_per_ngram=int(tc.get("heads_per_ngram", 8)),
        ngram_vocab_size_base=int(tc.get("ngram_vocab_size_base", 10000000)),
        make_ngram_vocab_size_divisible_by=int(tc.get("make_ngram_vocab_size_divisible_by", 512)),
        split_ngram_parts=int(tc.get("split_ngram_parts", 128)),
        seed=int(tc.get("seed", 42)),
        eos_token_id=tc.get("eos_token_id", 248044),
        image_token_id=int(_get_dict(hf_config, "image_token_id", 248056)),
        video_token_id=int(_get_dict(hf_config, "video_token_id", 248057)),
    )


def _llm_config(hf_config: Any) -> Qwen4LLMConfig:
    tc = _get_dict(hf_config, "text_config", {})
    vc = _get_dict(hf_config, "vision_config", {})
    return Qwen4LLMConfig(
        text_config=dict(tc),
        spatial_merge_size=int(vc.get("spatial_merge_size", 2)),
        return_pre_mixer_hidden_states=bool(tc.get("mtp") or tc.get("mtp_num_hidden_layers")),
    )


def _mtp_config(hf_config: Any) -> Qwen4MTPConfig:
    tc = _get_dict(hf_config, "text_config", {})
    mtp_cfg = tc.get("mtp") or {
        "num_hidden_layers": int(tc.get("mtp_num_hidden_layers", 1)),
        "layer_types": ["full_attention"],
    }
    return Qwen4MTPConfig(
        text_config=dict(tc),
        mtp_config=dict(mtp_cfg),
    )


def _tokenizer_assets(model_path: str) -> dict[str, Any]:
    if any(
        os.path.isfile(os.path.join(model_path, fname))
        for fname in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
    ) or os.path.isdir(os.path.join(model_path, "tokenizer-compat")):
        return {"tokenizer": build_qwen4_tokenizer(model_path)}
    return {}


def _export_ple_state(model: Any, state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Crop padded dim-0 rows of ``qwen4_ple`` shards back to checkpoint-native logical rows."""
    from veomni.models.transformers.qwen4_exp.checkpoint_tensor_converter import _ple_rows_from_model

    rows_by_name = _ple_rows_from_model(model)
    exported: Dict[str, Any] = {}
    for key, tensor in state_dict.items():
        if key in rows_by_name:
            logical_rows, _padded_rows = rows_by_name[key]
            exported[key] = tensor[:logical_rows].contiguous()
        else:
            exported[key] = tensor
    return exported


def _vision_assets(model_path: str) -> dict[str, Any]:
    assets: dict[str, Any] = {}
    if os.path.isfile(os.path.join(model_path, "preprocessor_config.json")):
        assets["image_processor"] = Qwen4VisionImageProcessor.from_pretrained(model_path)
    if os.path.isfile(os.path.join(model_path, "video_preprocessor_config.json")):
        assets["video_processor"] = Qwen4VisionVideoProcessor.from_pretrained(model_path)
    return assets


def build_qwen4_hf_layout(source_path: str | None = None) -> OmniHFLayout:
    """Build the 5-module Qwen4 ``OmniHFLayout`` tailored to ``source_path``'s ``ple_layer_ids``."""
    ple_layer_ids = _read_ple_layer_ids(source_path)
    ple_prefixes: Tuple[Tuple[str, str], ...] = tuple(
        (
            f"model.language_model.layers.{layer_idx - 1}.ple.ple_embedding.",
            f"ple_embeddings.{layer_idx - 1}.",
        )
        for layer_idx in ple_layer_ids
    )

    modules: Dict[str, OmniHFModuleLayout] = {
        "qwen4_vision": OmniHFModuleLayout(
            key_prefixes=(("model.visual.", "visual."),),
            build_config=_vision_config,
            build_assets=_vision_assets,
        ),
        "qwen4_text_encoder": OmniHFModuleLayout(
            key_prefixes=(
                ("model.language_model.embed_tokens.", "embed_tokens."),
                ("lm_head.", "lm_head."),
            ),
            build_config=_text_encoder_config,
            build_assets=_tokenizer_assets,
        ),
        "qwen4_ple": OmniHFModuleLayout(
            key_prefixes=ple_prefixes,
            build_config=_ple_config,
            export_state=_export_ple_state,
        ),
        "qwen4_llm": OmniHFModuleLayout(
            key_prefixes=(("model.language_model.", "model."),),
            build_config=_llm_config,
        ),
        "qwen4_mtp": OmniHFModuleLayout(
            key_prefixes=(("mtp.", ""),),
            build_config=_mtp_config,
        ),
    }

    return OmniHFLayout(
        modules=modules,
        graph_dir="configs/seed_omni/Qwen/qwen4",
        training_graphs="train/graph_train.yaml",
        generation_graphs={
            "vision_understanding": "infer/graph_infer.yaml",
            "vision_understanding_mtp": "infer/graph_infer_mtp.yaml",
        },
        infer_type="vision_understanding",
        load_hf_config=_load_qwen4_hf_config,
    )


@OMNI_HF_LAYOUT_REGISTRY.register("qwen4_moe")
def _register_qwen4_moe_hf_layout(source_path: str | None = None) -> OmniHFLayout:
    return build_qwen4_hf_layout(source_path)


@OMNI_HF_LAYOUT_REGISTRY.register("qwen4_exp")
def _register_qwen4_exp_hf_layout(source_path: str | None = None) -> OmniHFLayout:
    return build_qwen4_hf_layout(source_path)


__all__ = ["build_qwen4_hf_layout"]
