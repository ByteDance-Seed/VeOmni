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

"""``OmniHFLayout`` for LLaDA-MoE (``model_type: llada_moe``).

Splits an upstream ``LLaDA-MoE-7B-A1B-Instruct-VeOmni`` checkpoint across two
SeedOmni modules, reusing the dense ``llada_text_encoder`` for the vocabulary
boundary (same reuse pattern as ``qwen3_moe`` reusing ``qwen3_text_encoder``):

* ``llada_text_encoder`` — ``model.embed_tokens.*`` (+ ``lm_head.*`` when untied) + tokenizer
* ``llada_moe_llm``      — the rest of ``model.*`` (decoder layers + fused experts + final norm)

Upstream checkpoints store per-expert weights
(``model.layers.N.mlp.experts.{j}.{gate,up,down}_proj.weight``); loading fuses
them via ``LladaMoeLlm._create_checkpoint_tensor_converter``, and
:class:`LladaMoeHFLayout.extract_module_save_state` splits fused tensors back on
export.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import torch

from ....transformers.llada_moe.configuration_llada_moe import LLaDAMoEConfig
from ...utils.hf_layout import OMNI_HF_LAYOUT_REGISTRY, OmniHFLayout, OmniHFModuleLayout
from ..llada.text_encoder.configuration import LladaTextEncoderConfig
from .llm.configuration import LladaMoeLlmConfig


def _load_tokenizer(model_path: str) -> dict[str, Any]:
    from transformers import AutoTokenizer

    return {"tokenizer": AutoTokenizer.from_pretrained(model_path)}


def _load_llada_moe_config(model_path: str) -> LLaDAMoEConfig:
    cfg = LLaDAMoEConfig.from_pretrained(model_path)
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
        mask_token_id=getattr(hf, "mask_token_id", 156895),
        **kwargs,
    )


def _llm_config(hf: Any) -> LladaMoeLlmConfig:
    dtype = getattr(hf, "dtype", None) or getattr(hf, "torch_dtype", None)
    kwargs: dict[str, Any] = {}
    if dtype is not None:
        kwargs["dtype"] = dtype
    return LladaMoeLlmConfig(text_config=hf.to_dict(), **kwargs)


def _split_fused_experts(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """``experts.{gate_up,down}_proj`` -> ``experts.{j}.{gate,up,down}_proj.weight``."""
    out: dict[str, torch.Tensor] = {}
    fused_pattern = re.compile(r"^(?P<prefix>.+\.mlp)\.experts\.(?P<proj>gate_up_proj|down_proj)$")
    for name, tensor in state.items():
        match = fused_pattern.match(name)
        if match is None:
            out[name] = tensor
            continue
        prefix, proj = match.group("prefix"), match.group("proj")
        num_experts = tensor.shape[0]
        if proj == "down_proj":
            for expert in range(num_experts):
                out[f"{prefix}.experts.{expert}.down_proj.weight"] = tensor[expert].clone()
            continue
        gate, up = tensor.chunk(2, dim=1)
        for expert in range(num_experts):
            out[f"{prefix}.experts.{expert}.gate_proj.weight"] = gate[expert].clone()
            out[f"{prefix}.experts.{expert}.up_proj.weight"] = up[expert].clone()
    return out


class LladaMoeHFLayout(OmniHFLayout):
    """LLaDA-MoE layout with fused -> per-expert splitting on export."""

    def extract_module_save_state(
        self,
        module_name: str,
        model: torch.nn.Module,
        parallel_state: Any = None,
    ) -> Mapping[str, torch.Tensor]:
        state = super().extract_module_save_state(module_name, model, parallel_state)
        if module_name != "llada_moe_llm":
            return state
        return _split_fused_experts(state)


LLADA_MOE_HF_LAYOUT = LladaMoeHFLayout(
    modules={
        "llada_text_encoder": OmniHFModuleLayout(
            key_prefixes=(
                ("model.embed_tokens.", "embed_tokens."),
                ("lm_head.", "lm_head."),
            ),
            build_config=_text_encoder_config,
            build_assets=_load_tokenizer,
        ),
        "llada_moe_llm": OmniHFModuleLayout(
            key_prefixes=(("model.", "language_model."),),
            build_config=_llm_config,
        ),
    },
    tied_source_keys={"lm_head.weight": "model.embed_tokens.weight"},
    graph_dir="configs/seed_omni/Llada_moe/llada_moe_7b",
    training_graphs="train/graph_train.yaml",
    generation_graphs="infer/graph_infer_gen.yaml",
    load_hf_config=_load_llada_moe_config,
)


@OMNI_HF_LAYOUT_REGISTRY.register("llada_moe")
def _register_llada_moe_hf_layout() -> OmniHFLayout:
    return LLADA_MOE_HF_LAYOUT


__all__ = ["LLADA_MOE_HF_LAYOUT", "LladaMoeHFLayout"]
