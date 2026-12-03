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

Lets ``OmniTrainer`` / ``OmniModel.from_pretrained`` (and ``convert_model.py``)
read a LLaDA-V HuggingFace checkpoint directly in place, splitting it into:

* ``llada_v_vision`` — the SigLIP tower, ``mlp2x_gelu`` projector and
  ``image_newline`` (``model.vision_tower.vision_tower.vision_model.*``,
  ``model.mm_projector.*``, ``model.image_newline``);
* ``llada_v_omni`` — the LLaDA-8B mask predictor backbone, embeddings and
  ``lm_head`` (all remaining keys).

Native upstream checkpoints (``model_type: llava_llada``) omit ``vision_config``
and ``preprocessor_config.json``, store only the 26 truncated SigLIP layers
while keeping ``mm_vision_select_layer: -2`` (relative to 27 layers), and ship
an out-of-vocabulary ``bos_token_id: 128000``. Normalization of those fields is
kept private to this module so the global ``hf_layout`` machinery stays generic
and no offline checkpoint rewrite is required.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from typing import Any

from ...utils.hf_layout import (
    OMNI_HF_LAYOUT_REGISTRY,
    OmniHFLayout,
    OmniHFModuleLayout,
    read_source_weight_files,
)
from .configuration import LladaVOmniConfig


_DEFAULT_MASK_TOKEN_ID = 126336
_MASK_TOKEN_NAMES = ("<|mdm_mask|>", "<|mask|>")
_VISION_LAYER_PREFIX = "model.vision_tower.vision_tower.vision_model.encoder.layers."
# google/siglip2-so400m-patch14-384; its full depth is what upstream `mm_vision_select_layer` counts from.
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
# Upstream fields whose other values select code paths this port does not implement.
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
    """Normalize a native ``llava_llada`` config dict into a ``llada_v`` config dict.

    Upstream LLaVA deletes the SigLIP layers after ``mm_vision_select_layer``
    before saving (leaving 26 layers ``0..25``) while leaving the raw ``-2``
    index (measured against 27 layers) in ``config.json``. Shift the index by
    the number of omitted layers so the 26-layer tower reads layer 25
    (``hidden_states[-1]``), matching upstream LLaDA-V.
    """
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
        "model_type": LladaVOmniConfig.model_type,
        "architectures": ["LladaVOmni"],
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


def _load_tokenizer(model_path: str) -> dict[str, Any]:
    from transformers import AutoImageProcessor, AutoTokenizer, SiglipImageProcessor

    cfg = _load_llada_v_config(model_path)
    if os.path.exists(os.path.join(model_path, "preprocessor_config.json")):
        image_processor = AutoImageProcessor.from_pretrained(model_path)
    else:
        # Upstream LLaDA-V omits preprocessor_config.json; synthesize the matching SigLIP processor.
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


def _build_llada_v_config(hf: Any) -> LladaVOmniConfig:
    """Turn the loaded HF config into the backbone module's config.

    ``LLaDAVConfig`` is a ``@strict`` dataclass, so ``from_dict`` materialises every
    key in the source dict as an *instance* attribute -- including
    ``model_type: "llada_v"``, which then shadows the class attribute
    ``"llada_v_omni"`` the SeedOmni registries key on. Restoring the registry
    key ensures ``convert_model.py`` and ``OmniModel`` resolve ``LladaVOmni``.
    """
    config = LladaVOmniConfig.from_dict(hf.to_dict())
    config.model_type = LladaVOmniConfig.model_type
    return config


def _load_llada_v_config(model_path: str) -> LladaVOmniConfig:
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
            cfg = LladaVOmniConfig.from_dict(normalized)
            cfg.model_type = LladaVOmniConfig.model_type
            cfg._name_or_path = str(model_path)
            return cfg

    cfg = LladaVOmniConfig.from_pretrained(model_path)
    cfg.model_type = LladaVOmniConfig.model_type
    cfg._name_or_path = str(model_path)
    return cfg


def _build_vision_config(hf: Any) -> Any:
    """The tower's half of the upstream config, plus the two projector widths.

    ``mm_hidden_size`` is the tower's output width and ``hidden_size`` the
    backbone's; the projector maps between them, so both have to reach the
    vision node even though only one of them is a ``vision_config`` field.
    """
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


LLADA_V_HF_LAYOUT = OmniHFLayout(
    modules={
        "llada_v_vision": OmniHFModuleLayout(
            # The tower and the projector it feeds. `key_prefixes` stays a slice of
            # the same checkpoint, so no offline split step is needed: the router
            # hands these 426 tensors to this module and the rest to the backbone.
            key_prefixes=(
                # The vendored `LLaDAVVisionTower` rebuilds a `vision_model` level
                # that transformers v5 dropped, so the source nests it three deep.
                # Mapping the whole prefix (rather than `model.vision_tower.`) is
                # what makes the module's own keys start at `vision_model.`, which
                # is where `SiglipVisionModel` reads them.
                ("model.vision_tower.vision_tower.vision_model.", "vision_model."),
                ("model.mm_projector.", "mm_projector."),
                ("model.image_newline", "image_newline"),
            ),
            build_config=_build_vision_config,
        ),
        "llada_v_omni": OmniHFModuleLayout(
            # Everything else: the mask predictor, its embedding and its head. The
            # empty source prefix is the fallback -- the router sorts longest-first,
            # so the tower's prefixes win for the keys they name.
            key_prefixes=(("", ""),),
            build_config=_build_llada_v_config,
            build_assets=_load_tokenizer,
        ),
    },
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
