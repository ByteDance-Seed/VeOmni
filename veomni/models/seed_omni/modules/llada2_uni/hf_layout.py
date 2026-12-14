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

"""``OmniHFLayout`` for LLaDA2.0-Uni (``llada2_uni`` and raw upstream ``llada2_moe``).

Supports both raw upstream ``inclusionAI/LLaDA2.0-Uni`` checkpoints
(``model_type: llada2_moe``, with vision/VQ weights in
``image_tokenizer/model.safetensors``) and unified ``model_type: llada2_uni``
checkpoints, allowing ``OmniTrainer``, ``OmniInferencer``,
``OmniModel.from_pretrained``, and ``scripts/seed_omni/convert_model.py`` to
read directly without a standalone converter.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from typing import Any

from safetensors import safe_open

from ...utils.hf_layout import (
    OMNI_HF_LAYOUT_REGISTRY,
    OmniHFLayout,
    OmniHFModuleLayout,
    copy_source_non_weight_files,
    read_source_weight_files,
)
from .decoder.configuration import LladaUniDecoderConfig
from .image_tokenizer.configuration import LladaUniImageTokenizerConfig
from .image_tokenizer.processing import LladaUniImageProcessor
from .llm.configuration import LLaDA2UniConfig, LladaUniLlmConfig
from .text_encoder.configuration import LladaUniTextEncoderConfig


_MASK_TOKEN = "<|mask|>"
_IMAGE_TOKENIZER_REL_WEIGHTS = "image_tokenizer/model.safetensors"
_IMAGE_TOKENIZER_STAGED_ALIAS = "image_tokenizer.safetensors"
_STAGED_WEIGHTS_CACHE: dict[str, str] = {}

_BACKBONE_FIELDS = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "hidden_act",
    "use_qkv_bias",
    "use_qk_norm",
    "use_bias",
    "rms_norm_eps",
    "attention_dropout",
    "initializer_range",
    "max_position_embeddings",
    "tie_word_embeddings",
    "pad_token_id",
    "num_experts",
    "num_shared_experts",
    "num_experts_per_tok",
    "n_group",
    "topk_group",
    "routed_scaling_factor",
    "moe_intermediate_size",
    "first_k_dense_replace",
    "image_token_offset",
)


def _resolve_mask_token_id(src: str) -> int:
    with open(os.path.join(src, "tokenizer.json"), encoding="utf-8") as f:
        added = {token["content"]: int(token["id"]) for token in json.load(f).get("added_tokens", [])}
    if _MASK_TOKEN not in added:
        raise ValueError(f"The tokenizer has no `{_MASK_TOKEN}` token to use as the diffusion mask.")
    return added[_MASK_TOKEN]


def _normalize_llada2_uni_config(
    src_cfg: Mapping[str, Any],
    image_tokenizer_cfg: Mapping[str, Any],
    mask_token_id: int,
) -> dict[str, Any]:
    if src_cfg.get("model_type") != "llada2_moe":
        raise ValueError(f"Expected a `llada2_moe` backbone, got `{src_cfg.get('model_type')}`.")
    if image_tokenizer_cfg.get("model_type") != "glm_image":
        raise ValueError(f"Expected a `glm_image` image tokenizer, got `{image_tokenizer_cfg.get('model_type')}`.")
    rope = src_cfg.get("rope_parameters") or {
        "rope_type": "default",
        "rope_theta": src_cfg.get("rope_theta", 10000.0),
        "partial_rotary_factor": src_cfg.get("partial_rotary_factor", 0.5),
    }
    if rope.get("rope_type", "default") != "default" or src_cfg.get("rope_scaling") is not None:
        raise ValueError(f"Only the default RoPE is ported, got {rope} / rope_scaling={src_cfg.get('rope_scaling')}.")
    if src_cfg.get("num_shared_experts") is None:
        raise ValueError("The port assumes a shared expert; `num_shared_experts` is null.")
    merged = {"tie_word_embeddings": False, **src_cfg}
    missing = [field for field in _BACKBONE_FIELDS if field not in merged]
    if missing:
        raise ValueError(f"The source config lacks {missing}.")
    out: dict[str, Any] = {
        "model_type": "llada2_uni",
        "architectures": ["LLaDA2UniForConditionalGeneration"],
        **{field: merged[field] for field in _BACKBONE_FIELDS},
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": float(rope["rope_theta"]),
            "partial_rotary_factor": float(
                rope.get("partial_rotary_factor", src_cfg.get("partial_rotary_factor", 0.5))
            ),
        },
        "eos_token_id": merged.get("eos_token_id", merged["pad_token_id"]),
        "mask_token_id": mask_token_id,
        "vision_config": image_tokenizer_cfg["vision_config"],
        "vq_config": image_tokenizer_cfg["vq_config"],
        "torch_dtype": merged.get("torch_dtype", "bfloat16"),
    }
    if merged.get("transformers_version"):
        out["transformers_version"] = merged["transformers_version"]
    return out


def _load_llada2_uni_config(model_path: str) -> LLaDA2UniConfig:
    with open(os.path.join(model_path, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    if raw.get("model_type") == "llada2_moe":
        with open(os.path.join(model_path, "image_tokenizer", "config.json"), encoding="utf-8") as f:
            image_tokenizer_cfg = json.load(f)
        normalized = _normalize_llada2_uni_config(raw, image_tokenizer_cfg, _resolve_mask_token_id(model_path))
        cfg = LLaDA2UniConfig.from_dict(normalized)
    else:
        cfg = LLaDA2UniConfig.from_pretrained(model_path)
    cfg._name_or_path = os.path.abspath(model_path)
    return cfg


def _load_tokenizer(model_path: str) -> dict[str, Any]:
    from transformers import AutoTokenizer

    cfg = _load_llada2_uni_config(model_path)
    return {"tokenizer": AutoTokenizer.from_pretrained(model_path, config=cfg)}


def _load_image_processor(model_path: str) -> dict[str, Any]:
    root_cfg = os.path.join(model_path, "preprocessor_config.json")
    if os.path.isfile(root_cfg):
        return {"image_processor": LladaUniImageProcessor.from_pretrained(model_path)}
    sub_cfg = os.path.join(model_path, "image_tokenizer", "preprocessor_config.json")
    with open(sub_cfg, encoding="utf-8") as f:
        cfg = {k: v for k, v in json.load(f).items() if k != "processor_class"}
    return {"image_processor": LladaUniImageProcessor.from_dict(cfg)}


class _Llada2UniOmniHFLayout(OmniHFLayout):
    def source_weight_files(self, source_path: str) -> dict[str, str]:
        weight_map = dict(read_source_weight_files(source_path))
        image_tok_path = os.path.join(source_path, _IMAGE_TOKENIZER_REL_WEIGHTS)
        if not os.path.isfile(image_tok_path):
            return weight_map
        if any(k.startswith(("model.visual.", "model.vqmodel.")) for k in weight_map):
            return weight_map

        with safe_open(image_tok_path, framework="pt", device="cpu") as f:
            image_tok_keys = list(f.keys())
        clashes = [k for k in image_tok_keys if k in weight_map]
        if clashes:
            raise ValueError(f"The image tokenizer and the backbone both store {clashes[:5]}.")
        unexpected = [k for k in image_tok_keys if not k.startswith(("model.visual.", "model.vqmodel."))]
        if unexpected:
            raise ValueError(
                f"The image tokenizer stores weights outside `model.visual` / `model.vqmodel`: {unexpected[:5]}."
            )
        weight_map.update(dict.fromkeys(image_tok_keys, _IMAGE_TOKENIZER_REL_WEIGHTS))
        return weight_map

    def resolve_weights_path(self, source_path: str) -> str:
        key = os.path.realpath(source_path)
        weight_map = self.source_weight_files(key)
        if _IMAGE_TOKENIZER_REL_WEIGHTS not in weight_map.values():
            return source_path

        staged = _STAGED_WEIGHTS_CACHE.get(key)
        if staged is None or not os.path.isdir(staged):
            staged = tempfile.mkdtemp(prefix="veomni_llada2_uni_weights_")
            atexit.register(shutil.rmtree, staged, True)
            _STAGED_WEIGHTS_CACHE[key] = staged

        aliases: dict[str, str] = {}
        for rel_path in sorted(set(weight_map.values())):
            if rel_path == _IMAGE_TOKENIZER_REL_WEIGHTS:
                alias = _IMAGE_TOKENIZER_STAGED_ALIAS
            elif rel_path == "model.safetensors":
                # Avoid shadowing the synthesized index: ``_resolve_state_dict_iterators``
                # checks ``model.safetensors`` before ``model.safetensors.index.json``.
                alias = "backbone.safetensors"
            else:
                alias = rel_path
            aliases[rel_path] = alias
            link_path = os.path.join(staged, alias)
            if os.path.lexists(link_path):
                os.remove(link_path)
            os.symlink(os.path.join(key, rel_path), link_path)

        # Clean up any stale single-file symlink if this cached dir was populated earlier.
        stale_single = os.path.join(staged, "model.safetensors")
        if os.path.lexists(stale_single) and "model.safetensors" not in aliases.values():
            os.remove(stale_single)

        index = {"metadata": {}, "weight_map": {k: aliases[v] for k, v in weight_map.items()}}
        with open(os.path.join(staged, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2)
            f.write("\n")
        return staged

    def extract_module_save_state(self, module_name: str, model: Any, parallel_state: Any = None) -> Any:
        if next(model.parameters(), None) is None and next(model.buffers(), None) is None:
            return {}
        return super().extract_module_save_state(module_name, model, parallel_state=parallel_state)

    def build_fqn_to_index_mapping(self, weight_files: Mapping[str, str]) -> dict[str, int]:
        if _IMAGE_TOKENIZER_REL_WEIGHTS not in weight_files.values():
            return super().build_fqn_to_index_mapping(weight_files)
        files = sorted(f for f in set(weight_files.values()) if f != _IMAGE_TOKENIZER_REL_WEIGHTS)
        files.append(_IMAGE_TOKENIZER_REL_WEIGHTS)
        index_by_file = {name: idx for idx, name in enumerate(files, start=1)}
        return {key: index_by_file[filename] for key, filename in weight_files.items()}

    def finalize_exported_shards(
        self,
        source_path: str,
        save_path: str,
        weight_files: Mapping[str, str],
    ) -> None:
        if _IMAGE_TOKENIZER_REL_WEIGHTS not in weight_files.values():
            super().finalize_exported_shards(source_path, save_path, weight_files)
            self._copy_image_tokenizer_assets(source_path, save_path)
            self._copy_decoder_assets(source_path, save_path)
            return
        files = sorted(f for f in set(weight_files.values()) if f != _IMAGE_TOKENIZER_REL_WEIGHTS)
        files.append(_IMAGE_TOKENIZER_REL_WEIGHTS)
        total = len(files)
        for idx, rel_path in enumerate(files, start=1):
            generated = os.path.join(save_path, f"model-{idx:05d}-of-{total:05d}.safetensors")
            target = os.path.join(save_path, rel_path)
            os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
            os.replace(generated, target)

        save_index = os.path.join(save_path, "model.safetensors.index.json")
        if os.path.isfile(save_index):
            os.remove(save_index)
        src_index = os.path.join(source_path, "model.safetensors.index.json")
        if os.path.isfile(src_index):
            shutil.copyfile(src_index, save_index)
        copy_source_non_weight_files(source_path, save_path)
        self._copy_image_tokenizer_assets(source_path, save_path)
        self._copy_decoder_assets(source_path, save_path)

    @staticmethod
    def _copy_image_tokenizer_assets(source_path: str, save_path: str) -> None:
        src_img_tok = os.path.join(source_path, "image_tokenizer")
        if os.path.isdir(src_img_tok):
            dst_img_tok = os.path.join(save_path, "image_tokenizer")
            os.makedirs(dst_img_tok, exist_ok=True)
            copy_source_non_weight_files(src_img_tok, dst_img_tok)
            src_sigvq = os.path.join(src_img_tok, "sigvq_embedding.pt")
            if os.path.isfile(src_sigvq):
                shutil.copyfile(src_sigvq, os.path.join(dst_img_tok, "sigvq_embedding.pt"))

    @staticmethod
    def _copy_decoder_assets(source_path: str, save_path: str) -> None:
        for sub in ("decoder", "decoder-turbo", "vae"):
            src_sub = os.path.join(source_path, sub)
            if os.path.isdir(src_sub):
                shutil.copytree(src_sub, os.path.join(save_path, sub), dirs_exist_ok=True)


LLADA2_UNI_HF_LAYOUT = _Llada2UniOmniHFLayout(
    modules={
        "llada2_uni_image_tokenizer": OmniHFModuleLayout(
            key_prefixes=(
                ("model.visual.", "visual."),
                ("model.vqmodel.", "vqmodel."),
            ),
            build_config=lambda hf: LladaUniImageTokenizerConfig(
                vision_config=hf.vision_config,
                vq_config=hf.vq_config,
                image_token_offset=hf.image_token_offset,
            ),
            build_assets=_load_image_processor,
        ),
        "llada2_uni_text_encoder": OmniHFModuleLayout(
            key_prefixes=(
                ("model.word_embeddings.", "embed_tokens."),
                ("lm_head.", "lm_head."),
            ),
            build_config=lambda hf: LladaUniTextEncoderConfig(
                vocab_size=hf.vocab_size,
                hidden_size=hf.hidden_size,
                tie_word_embeddings=hf.tie_word_embeddings,
                lm_head_bias=False,
                pad_token_id=hf.pad_token_id,
                mask_token_id=hf.mask_token_id,
                image_token_offset=hf.image_token_offset,
            ),
            build_assets=_load_tokenizer,
        ),
        "llada2_uni_llm": OmniHFModuleLayout(
            key_prefixes=(("model.", "language_model."),),
            build_config=lambda hf: LladaUniLlmConfig(text_config=hf.to_dict()),
        ),
        "llada2_uni_decoder": OmniHFModuleLayout(
            key_prefixes=(),
            build_config=lambda hf: LladaUniDecoderConfig(
                image_token_offset=hf.image_token_offset,
                asset_dir=getattr(hf, "_name_or_path", None) or None,
            ),
        ),
    },
    graph_dir="configs/seed_omni/Llada2_uni/llada2_uni_16b",
    training_graphs="graph_train.yaml",
    generation_graphs="graph_infer.yaml",
    infer_type="infer_und",
    load_hf_config=_load_llada2_uni_config,
)


@OMNI_HF_LAYOUT_REGISTRY.register("llada2_uni")
def _register_llada2_uni_hf_layout() -> OmniHFLayout:
    return LLADA2_UNI_HF_LAYOUT


@OMNI_HF_LAYOUT_REGISTRY.register("llada2_moe")
def _register_llada2_moe_hf_layout() -> OmniHFLayout:
    return LLADA2_UNI_HF_LAYOUT


__all__ = ["LLADA2_UNI_HF_LAYOUT"]
