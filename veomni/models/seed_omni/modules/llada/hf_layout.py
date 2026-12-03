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

"""``OmniHFLayout`` for LLaDA (``model_type: llada``).

Splits an upstream ``LLaDA-8B-Instruct-veomni`` checkpoint in place across two
SeedOmni modules without requiring an offline split:

* ``llada_text_encoder`` — ``model.embed_tokens.*`` (+ ``lm_head.*`` when untied) + tokenizer
* ``llada_llm``          — the rest of ``model.*`` (decoder layers + final norm)
"""

from __future__ import annotations

from typing import Any

from ....transformers.llada.configuration_llada import LLaDAConfig
from ...utils.hf_layout import OMNI_HF_LAYOUT_REGISTRY, OmniHFLayout, OmniHFModuleLayout
from .llm.configuration import LladaLlmConfig
from .text_encoder.configuration import LladaTextEncoderConfig


def _load_tokenizer(model_path: str) -> dict[str, Any]:
    from transformers import AutoTokenizer

    return {"tokenizer": AutoTokenizer.from_pretrained(model_path)}


def _load_llada_config(model_path: str) -> LLaDAConfig:
    cfg = LLaDAConfig.from_pretrained(model_path)
    cfg._name_or_path = str(model_path)
    return cfg


def _text_encoder_config(hf: Any) -> LladaTextEncoderConfig:
    dtype = getattr(hf, "dtype", None) or getattr(hf, "torch_dtype", None)
    kwargs: dict[str, Any] = {}
    if dtype is not None:
        kwargs["dtype"] = dtype
    return LladaTextEncoderConfig(
        vocab_size=hf.vocab_size,
        hidden_size=hf.hidden_size,
        tie_word_embeddings=bool(getattr(hf, "tie_word_embeddings", False)),
        lm_head_bias=False,
        pad_token_id=getattr(hf, "pad_token_id", None),
        mask_token_id=getattr(hf, "mask_token_id", 126336),
        **kwargs,
    )


def _llm_config(hf: Any) -> LladaLlmConfig:
    dtype = getattr(hf, "dtype", None) or getattr(hf, "torch_dtype", None)
    kwargs: dict[str, Any] = {}
    if dtype is not None:
        kwargs["dtype"] = dtype
    return LladaLlmConfig(text_config=hf.to_dict(), **kwargs)


LLADA_HF_LAYOUT = OmniHFLayout(
    modules={
        "llada_text_encoder": OmniHFModuleLayout(
            key_prefixes=(
                ("model.embed_tokens.", "embed_tokens."),
                ("lm_head.", "lm_head."),
            ),
            build_config=_text_encoder_config,
            build_assets=_load_tokenizer,
        ),
        "llada_llm": OmniHFModuleLayout(
            key_prefixes=(("model.", "language_model."),),
            build_config=_llm_config,
        ),
    },
    tied_source_keys={"lm_head.weight": "model.embed_tokens.weight"},
    graph_dir="configs/seed_omni/Llada/llada_8b",
    training_graphs="train/graph_train.yaml",
    generation_graphs="infer/graph_infer_gen.yaml",
    load_hf_config=_load_llada_config,
)


@OMNI_HF_LAYOUT_REGISTRY.register("llada")
def _register_llada_hf_layout() -> OmniHFLayout:
    return LLADA_HF_LAYOUT


__all__ = ["LLADA_HF_LAYOUT"]
