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

"""``OmniHFLayout`` for DiffusionGemma (``model_type: diffusion_gemma``).

Splits an upstream ``diffusiongemma-26B-A4B-it`` checkpoint directly in place
across three SeedOmni modules without an offline rewrite:

* ``diffusion_gemma_vision``       — ``model.encoder.vision_tower.*`` + ``model.encoder.embed_vision.*``
  (empty no-op module on text-only checkpoints with ``vision_config=None``)
* ``diffusion_gemma_text_encoder`` — ``model.decoder.embed_tokens.*`` (+ ``lm_head.*`` when untied) + tokenizer
* ``diffusion_gemma_llm``          — single shared transformer stack ``decoder.*``
  (from ``model.decoder.*``) plus per-layer 1-float ``encoder_layers.*.layer_scalar``
  buffers (from ``model.encoder.language_model.layers.*.layer_scalar``).
"""

from __future__ import annotations

from typing import Any

from ...utils.hf_layout import OMNI_HF_LAYOUT_REGISTRY, OmniHFLayout, OmniHFModuleLayout
from .llm.configuration import DiffusionGemmaConfig, DiffusionGemmaLlmConfig
from .text_encoder.configuration import DiffusionGemmaTextEncoderConfig
from .vision.configuration import DiffusionGemmaVisionConfig


def _load_diffusion_gemma_config(model_path: str) -> DiffusionGemmaConfig:
    cfg = DiffusionGemmaConfig.from_pretrained(model_path)
    cfg._name_or_path = str(model_path)
    return cfg


def _load_text_encoder_assets(model_path: str) -> dict[str, Any]:
    import os

    from transformers import AutoProcessor, AutoTokenizer

    if os.path.isfile(os.path.join(model_path, "processor_config.json")):
        processor = AutoProcessor.from_pretrained(model_path)
        return {"processor": processor, "tokenizer": processor.tokenizer}
    cfg = _load_diffusion_gemma_config(model_path)
    return {"tokenizer": AutoTokenizer.from_pretrained(model_path, config=cfg)}


def _build_vision_config(hf: Any) -> DiffusionGemmaVisionConfig:
    dtype = getattr(hf, "dtype", None) or getattr(hf, "torch_dtype", None)
    kwargs: dict[str, Any] = {}
    if dtype is not None:
        kwargs["dtype"] = dtype
    vision_cfg = getattr(hf, "vision_config", None)
    if hasattr(vision_cfg, "to_dict"):
        vision_cfg = vision_cfg.to_dict()
    text_cfg = hf.text_config
    text_hidden = text_cfg["hidden_size"] if isinstance(text_cfg, dict) else text_cfg.hidden_size
    return DiffusionGemmaVisionConfig(
        vision_config=vision_cfg,
        text_hidden_size=int(text_hidden),
        **kwargs,
    )


def _build_text_encoder_config(hf: Any) -> DiffusionGemmaTextEncoderConfig:
    if not bool(getattr(hf, "tie_word_embeddings", True)):
        raise ValueError(
            "DIFFUSION_GEMMA_HF_LAYOUT requires `tie_word_embeddings=True`: the 3-module split "
            "houses a single shared `embed_tokens` table in `diffusion_gemma_text_encoder` and "
            "cannot preserve an independent `model.encoder.language_model.embed_tokens.weight`."
        )
    dtype = getattr(hf, "dtype", None) or getattr(hf, "torch_dtype", None)
    kwargs: dict[str, Any] = {}
    if dtype is not None:
        kwargs["dtype"] = dtype
    text_cfg = hf.text_config
    get_t = (
        (lambda k, d=None: text_cfg.get(k, d))
        if isinstance(text_cfg, dict)
        else (lambda k, d=None: getattr(text_cfg, k, d))
    )
    return DiffusionGemmaTextEncoderConfig(
        vocab_size=int(get_t("vocab_size", 262144)),
        hidden_size=int(get_t("hidden_size", 3840)),
        pad_token_id=int(get_t("pad_token_id", 0) or 0),
        eos_token_id=get_t("eos_token_id", 1),
        image_token_id=int(getattr(hf, "image_token_id", 258880)),
        tie_word_embeddings=bool(getattr(hf, "tie_word_embeddings", True)),
        final_logit_softcapping=get_t("final_logit_softcapping", 30.0),
        canvas_length=int(getattr(hf, "canvas_length", 256)),
        max_canvases=int(getattr(hf, "max_canvases", 8)),
        canvas_start=int(getattr(hf, "canvas_start", 0)),
        canvas_batching=str(getattr(hf, "canvas_batching", "flat_seq")),
        compute_all_canvas_df_loss=bool(getattr(hf, "compute_all_canvas_df_loss", False)),
        self_conditioning_prob=float(getattr(hf, "self_conditioning_prob", 0.0)),
        encoder_ar_loss=bool(getattr(hf, "encoder_ar_loss", True)),
        mask_prompt_ar_loss=bool(getattr(hf, "mask_prompt_ar_loss", False)),
        mask_other_tail_eos=bool(getattr(hf, "mask_other_tail_eos", False)),
        noise_eps=float(getattr(hf, "training_noise_eps", 1e-3)),
        **kwargs,
    )


def _build_llm_config(hf: Any) -> DiffusionGemmaLlmConfig:
    dtype = getattr(hf, "dtype", None) or getattr(hf, "torch_dtype", None)
    kwargs: dict[str, Any] = {}
    if dtype is not None:
        kwargs["dtype"] = dtype
    cfg_dict = hf.to_dict()
    cfg_dict["vision_config"] = None
    return DiffusionGemmaLlmConfig(backbone_config=cfg_dict, **kwargs)


class _DiffusionGemmaOmniHFLayout(OmniHFLayout):
    def extract_module_save_state(self, module_name: str, model: Any, parallel_state: Any = None) -> Any:
        if next(model.parameters(), None) is None and next(model.buffers(), None) is None:
            return {}
        return super().extract_module_save_state(module_name, model, parallel_state=parallel_state)


DIFFUSION_GEMMA_HF_LAYOUT = _DiffusionGemmaOmniHFLayout(
    modules={
        "diffusion_gemma_vision": OmniHFModuleLayout(
            key_prefixes=(
                ("model.encoder.vision_tower.", "vision_tower."),
                ("model.encoder.embed_vision.", "embed_vision."),
            ),
            build_config=_build_vision_config,
        ),
        "diffusion_gemma_text_encoder": OmniHFModuleLayout(
            key_prefixes=(
                ("model.decoder.embed_tokens.", "embed_tokens."),
                ("lm_head.", "lm_head."),
            ),
            build_config=_build_text_encoder_config,
            build_assets=_load_text_encoder_assets,
        ),
        "diffusion_gemma_llm": OmniHFModuleLayout(
            key_prefixes=(
                ("model.decoder.", "decoder."),
                ("model.encoder.language_model.layers.", "encoder_layers."),
            ),
            build_config=_build_llm_config,
        ),
    },
    tied_source_keys={
        "lm_head.weight": "model.decoder.embed_tokens.weight",
        "model.encoder.language_model.embed_tokens.weight": "model.decoder.embed_tokens.weight",
    },
    graph_dir="configs/seed_omni/DiffusionGemma/diffusion_gemma_26b",
    training_graphs="train/graph_train.yaml",
    generation_graphs="infer/graph_infer_gen.yaml",
    load_hf_config=_load_diffusion_gemma_config,
)


@OMNI_HF_LAYOUT_REGISTRY.register("diffusion_gemma")
def _register_diffusion_gemma_hf_layout() -> OmniHFLayout:
    return DIFFUSION_GEMMA_HF_LAYOUT


__all__ = ["DIFFUSION_GEMMA_HF_LAYOUT"]
