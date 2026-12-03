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

"""``OmniHFLayout`` for LLaDA-V (native ``llava_llada`` and VeOmni ``llada_v``).

Splits a LLaDA-V HuggingFace checkpoint directly in place across three SeedOmni
modules without requiring an offline rewrite:

* ``llada_v_vision``       — SigLIP tower + ``mlp2x_gelu`` projector + ``image_newline``
* ``llada_v_text_encoder`` — ``model.embed_tokens.*`` (+ ``lm_head.*`` when untied) + tokenizer + image_processor
* ``llada_v_llm``          — the rest of ``model.*`` (LLaDA-8B decoder layers + final norm)

Native upstream checkpoints (``model_type: llava_llada``) omit ``vision_config``
and ``preprocessor_config.json``, store only the 26 truncated SigLIP layers
while keeping ``mm_vision_select_layer: -2`` (relative to 27 layers), and ship
an out-of-vocabulary ``bos_token_id: 128000``. Normalization of those fields is
kept private to this module so the global ``hf_layout`` machinery stays generic.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from typing import Any

from ....transformers.llada_v.configuration_llada_v import LLaDAVConfig
from ...utils.hf_layout import (
    OMNI_HF_LAYOUT_REGISTRY,
    OmniHFLayout,
    OmniHFModuleLayout,
    read_source_weight_files,
)
from .llm.configuration import LladaVLlmConfig
from .text_encoder.configuration import LladaVTextEncoderConfig


_DEFAULT_MASK_TOKEN_ID = 126336
_MASK_TOKEN_NAMES = ("<|mdm_mask|>", "<|mask|>")
_VISION_LAYER_PREFIX = "model.vision_tower.vision_tower.vision_model.encoder.layers."
_SO400M_VISION = {
    "model_type": "siglip_vision_model",
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "num_attention_heads": 16,
    "num_hidden_layers": 27,
    "image_size": 384,
    "patch_size": 14,
    "hidden_act": "gelu_pytorch_tanh",
    "layer_norm_eps": 1e-6,
    "vision_use_head": False,
}
_REQUIRED_SOURCE_VALUES = {
    "mm_projector_type": "mlp2x_gelu",
    "mm_vision_select_feature": "patch",
    "mm_newline_position": "grid",
    "mm_use_im_start_end": False,
}


def _added_tokens(model_path: str) -> dict[str, int]:
    path = os.path.join(model_path, "tokenizer.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {token["content"]: int(token["id"]) for token in json.load(f).get("added_tokens", [])}


def _resolve_mask_token_id(model_path: str) -> int:
    added = _added_tokens(model_path)
    return next((added[name] for name in _MASK_TOKEN_NAMES if name in added), _DEFAULT_MASK_TOKEN_ID)


def _resolve_bos_token_id(model_path: str) -> int | None:
    """Resolve BOS from the tokenizer; upstream ``config.json`` sets 128000 (> vocab_size)."""
    path = os.path.join(model_path, "tokenizer_config.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        bos = json.load(f).get("bos_token")
    if isinstance(bos, dict):
        bos = bos.get("content")
    return _added_tokens(model_path).get(bos) if isinstance(bos, str) else None


def _count_vision_layers(weight_names: Iterable[str]) -> int:
    layers = {
        int(name[len(_VISION_LAYER_PREFIX) :].split(".")[0])
        for name in weight_names
        if name.startswith(_VISION_LAYER_PREFIX)
    }
    if not layers:
        raise ValueError(f"No `{_VISION_LAYER_PREFIX}*` weights: this is not a LLaDA-V checkpoint.")
    return max(layers) + 1


def convert_llava_llada_config(
    src_cfg: dict[str, Any],
    num_vision_layers: int,
    mask_token_id: int,
    bos_token_id: int | None = None,
) -> dict[str, Any]:
    """Normalize a native ``llava_llada`` config dict into a ``llada_v`` config dict."""
    for field, expected in _REQUIRED_SOURCE_VALUES.items():
        if src_cfg.get(field, expected) != expected:
            raise ValueError(f"`{field}: {src_cfg[field]!r}` is not supported (expected {expected!r}).")
    if src_cfg.get("mm_hidden_size", _SO400M_VISION["hidden_size"]) != _SO400M_VISION["hidden_size"]:
        raise ValueError(
            f"Expected the SigLIP so400m tower (width 1152), got mm_hidden_size={src_cfg['mm_hidden_size']}."
        )
    if src_cfg.get("rope_scaling") is not None:
        raise ValueError(f"`rope_scaling: {src_cfg['rope_scaling']}` is not supported.")

    select_layer = src_cfg.get("mm_vision_select_layer", -2) + (
        _SO400M_VISION["num_hidden_layers"] - num_vision_layers
    )
    if not -num_vision_layers <= select_layer < 0:
        raise ValueError(
            f"`mm_vision_select_layer: {src_cfg.get('mm_vision_select_layer')}` does not address one of the "
            f"{num_vision_layers} stored vision layers."
        )
    n_heads = src_cfg["num_attention_heads"]
    out: dict[str, Any] = {
        "model_type": "llada_v",
        "architectures": ["LLaDAVForConditionalGeneration"],
        "hidden_size": src_cfg["hidden_size"],
        "intermediate_size": src_cfg["intermediate_size"],
        "num_hidden_layers": src_cfg["num_hidden_layers"],
        "num_attention_heads": n_heads,
        "num_key_value_heads": src_cfg.get("num_key_value_heads") or n_heads,
        "head_dim": src_cfg["hidden_size"] // n_heads,
        "hidden_act": src_cfg.get("hidden_act", "silu"),
        "vocab_size": src_cfg["vocab_size"],
        "max_position_embeddings": src_cfg.get("max_position_embeddings", 4096),
        "rms_norm_eps": src_cfg.get("rms_norm_eps", 1e-5),
        "rope_theta": src_cfg.get("rope_theta", 500000.0),
        "tie_word_embeddings": bool(src_cfg.get("tie_word_embeddings", False)),
        "attention_bias": bool(src_cfg.get("attention_bias", False)),
        "mlp_bias": False,
        "attention_dropout": src_cfg.get("attention_dropout", 0.0),
        "mask_token_id": mask_token_id,
        "eos_token_id": src_cfg.get("eos_token_id", 126081),
        "pad_token_id": src_cfg.get("pad_token_id", src_cfg.get("eos_token_id", 126081)),
        "mm_hidden_size": _SO400M_VISION["hidden_size"],
        "mm_vision_select_layer": select_layer,
        "vision_config": {**_SO400M_VISION, "num_hidden_layers": num_vision_layers},
        "dtype": "bfloat16",
    }
    if bos_token_id is not None:
        out["bos_token_id"] = bos_token_id
    elif src_cfg.get("bos_token_id") is not None and src_cfg["bos_token_id"] < src_cfg["vocab_size"]:
        out["bos_token_id"] = src_cfg["bos_token_id"]
    return out


def _load_llada_v_config(model_path: str) -> LLaDAVConfig:
    """Read the checkpoint's ``config.json`` (normalizing native ``llava_llada`` in memory)."""
    config_path = os.path.join(model_path, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            raw_cfg = json.load(f)
        if raw_cfg.get("model_type") == "llava_llada":
            normalized = convert_llava_llada_config(
                raw_cfg,
                _count_vision_layers(read_source_weight_files(model_path).keys()),
                _resolve_mask_token_id(model_path),
                _resolve_bos_token_id(model_path),
            )
            cfg = LLaDAVConfig.from_dict(normalized)
            cfg._name_or_path = str(model_path)
            return cfg

    cfg = LLaDAVConfig.from_pretrained(model_path)
    cfg._name_or_path = str(model_path)
    return cfg


def _load_assets(model_path: str) -> dict[str, Any]:
    from transformers import AutoImageProcessor, AutoTokenizer, SiglipImageProcessor

    cfg = _load_llada_v_config(model_path)
    if os.path.exists(os.path.join(model_path, "preprocessor_config.json")):
        image_processor = AutoImageProcessor.from_pretrained(model_path)
    else:
        vision_cfg = getattr(cfg, "vision_config", None)
        if isinstance(vision_cfg, dict):
            size = int(vision_cfg.get("image_size", _SO400M_VISION["image_size"]))
        else:
            size = int(getattr(vision_cfg, "image_size", _SO400M_VISION["image_size"]))
        image_processor = SiglipImageProcessor(
            size={"height": size, "width": size},
            image_mean=[0.5] * 3,
            image_std=[0.5] * 3,
        )
    return {
        "tokenizer": AutoTokenizer.from_pretrained(model_path, config=cfg),
        "image_processor": image_processor,
    }


def _build_vision_config(hf: Any) -> Any:
    from .vision.configuration import LladaVVisionConfig

    dtype = getattr(hf, "dtype", None) or getattr(hf, "torch_dtype", None)
    kwargs: dict[str, Any] = {}
    if dtype is not None:
        kwargs["dtype"] = dtype
    return LladaVVisionConfig(
        vision_config=hf.vision_config.to_dict() if hasattr(hf.vision_config, "to_dict") else dict(hf.vision_config),
        mm_hidden_size=hf.mm_hidden_size,
        hidden_size=hf.hidden_size,
        mm_vision_select_layer=hf.mm_vision_select_layer,
        **kwargs,
    )


def _build_text_encoder_config(hf: Any) -> LladaVTextEncoderConfig:
    dtype = getattr(hf, "dtype", None) or getattr(hf, "torch_dtype", None)
    kwargs: dict[str, Any] = {}
    if dtype is not None:
        kwargs["dtype"] = dtype
    vision_cfg = hf.vision_config
    if isinstance(vision_cfg, dict):
        side = int(vision_cfg["image_size"]) // int(vision_cfg["patch_size"])
    else:
        side = int(vision_cfg.image_size) // int(vision_cfg.patch_size)
    image_seq_len = side * (side + 1)
    return LladaVTextEncoderConfig(
        vocab_size=hf.vocab_size,
        hidden_size=hf.hidden_size,
        tie_word_embeddings=bool(getattr(hf, "tie_word_embeddings", False)),
        lm_head_bias=False,
        pad_token_id=getattr(hf, "pad_token_id", None),
        mask_token_id=getattr(hf, "mask_token_id", _DEFAULT_MASK_TOKEN_ID),
        image_seq_len=image_seq_len,
        **kwargs,
    )


def _build_llm_config(hf: Any) -> LladaVLlmConfig:
    dtype = getattr(hf, "dtype", None) or getattr(hf, "torch_dtype", None)
    kwargs: dict[str, Any] = {}
    if dtype is not None:
        kwargs["dtype"] = dtype
    return LladaVLlmConfig(text_config=hf.to_dict(), **kwargs)


LLADA_V_HF_LAYOUT = OmniHFLayout(
    modules={
        "llada_v_vision": OmniHFModuleLayout(
            key_prefixes=(
                ("model.vision_tower.vision_tower.vision_model.", "vision_model."),
                ("model.mm_projector.", "mm_projector."),
                ("model.image_newline", "image_newline"),
            ),
            build_config=_build_vision_config,
        ),
        "llada_v_text_encoder": OmniHFModuleLayout(
            key_prefixes=(
                ("model.embed_tokens.", "embed_tokens."),
                ("lm_head.", "lm_head."),
            ),
            build_config=_build_text_encoder_config,
            build_assets=_load_assets,
        ),
        "llada_v_llm": OmniHFModuleLayout(
            key_prefixes=(("model.", "language_model."),),
            build_config=_build_llm_config,
        ),
    },
    tied_source_keys={"lm_head.weight": "model.embed_tokens.weight"},
    graph_dir="configs/seed_omni/Llada_v/llada_v_8b",
    training_graphs="train/graph_train.yaml",
    generation_graphs="infer/graph_infer_gen.yaml",
    load_hf_config=_load_llada_v_config,
)


@OMNI_HF_LAYOUT_REGISTRY.register("llada_v")
@OMNI_HF_LAYOUT_REGISTRY.register("llava_llada")
def _register_llada_v_hf_layout() -> OmniHFLayout:
    """Both native (``llava_llada``) and converted (``llada_v``) checkpoints resolve here."""
    return LLADA_V_HF_LAYOUT


__all__ = ["LLADA_V_HF_LAYOUT", "convert_llava_llada_config"]
