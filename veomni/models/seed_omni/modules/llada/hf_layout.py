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

"""``OmniHFLayout`` for LLaDA (``model_type: llada``), dense or sparse.

Upstream publishes LLaDA-8B (dense) and LLaDA-MoE (sparse) under the same
``model_type``, distinguished only by ``num_experts`` in the config. This one
layout therefore serves both and decides the backbone module name from that
field: ``llada_llm`` when dense, ``llada_moe_llm`` when sparse. The graphs come
from the matching recipe directory, so a checkpoint needs no other hint about
which variant it is.

Split, for either variant:

* ``llada_text_encoder`` — ``model.embed_tokens.*`` (+ ``lm_head.*`` when untied) + tokenizer
* ``llada_llm`` / ``llada_moe_llm`` — the rest of ``model.*`` (decoder layers + final norm)
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import torch

from ...utils.hf_layout import OMNI_HF_LAYOUT_REGISTRY, OmniHFLayout, OmniHFModuleLayout
from .llm.configuration import LLaDAConfig, LladaLlmConfig
from .text_encoder.configuration import LladaTextEncoderConfig


#: The sparse backbone's module name. Graphs and recipe overrides spell it out.
SPARSE_LLM_MODULE = "llada_moe_llm"
DENSE_LLM_MODULE = "llada_llm"


def _load_tokenizer(model_path: str) -> dict[str, Any]:
    from transformers import AutoTokenizer

    cfg = _load_llada_config(model_path)
    return {"tokenizer": AutoTokenizer.from_pretrained(model_path, config=cfg)}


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
    """The backbone module's config, sparse or dense.

    The module name -- and therefore ``model_type`` -- follows the variant,
    because the registry resolves the module class from it: ``llada_moe_llm``
    builds the sparse backbone, ``llada_llm`` the dense one. Imported lazily:
    ``llada_moe`` imports this module, so a top-level import would be a cycle.
    """
    from ..llada_moe.llm.configuration import LladaMoeLlmConfig

    dtype = getattr(hf, "dtype", None) or getattr(hf, "torch_dtype", None)
    kwargs: dict[str, Any] = {}
    if dtype is not None:
        kwargs["dtype"] = dtype
    config_cls = LladaMoeLlmConfig if getattr(hf, "is_moe", False) else LladaLlmConfig
    return config_cls(text_config=hf.to_dict(), **kwargs)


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


class LladaHFLayout(OmniHFLayout):
    """LLaDA layout; the sparse backbone splits fused experts on export."""

    def extract_module_save_state(
        self,
        module_name: str,
        model: torch.nn.Module,
        parallel_state: Any = None,
    ) -> Mapping[str, torch.Tensor]:
        state = super().extract_module_save_state(module_name, model, parallel_state)
        if module_name != SPARSE_LLM_MODULE:
            return state
        return _split_fused_experts(state)


def build_llada_layout(source_path: str | None = None, *, sparse: bool | None = None) -> OmniHFLayout:
    """The layout for the checkpoint at ``source_path``, dense or sparse.

    Reads ``num_experts`` because upstream uses one ``model_type`` for both
    variants. ``sparse`` forces the answer for callers that already know it --
    a registry lookup with no path to read assumes dense, which is what
    ``model_type: llada`` meant before the sparse variant existed.
    """
    is_moe = False
    if sparse is not None:
        is_moe = sparse
    elif source_path is not None:
        try:
            is_moe = bool(_load_llada_config(source_path).is_moe)
        except (OSError, ValueError):
            is_moe = False

    llm_module = SPARSE_LLM_MODULE if is_moe else DENSE_LLM_MODULE
    graph_dir = "configs/seed_omni/Llada_moe/llada_moe_7b" if is_moe else "configs/seed_omni/Llada/llada_8b"
    return LladaHFLayout(
        modules={
            "llada_text_encoder": OmniHFModuleLayout(
                key_prefixes=(
                    ("model.embed_tokens.", "embed_tokens."),
                    ("lm_head.", "lm_head."),
                ),
                build_config=_text_encoder_config,
                build_assets=_load_tokenizer,
            ),
            llm_module: OmniHFModuleLayout(
                key_prefixes=(("model.", "language_model."),),
                build_config=_llm_config,
            ),
        },
        tied_source_keys={"lm_head.weight": "model.embed_tokens.weight"},
        graph_dir=graph_dir,
        training_graphs="train/graph_train.yaml",
        generation_graphs="infer/graph_infer_gen.yaml",
        load_hf_config=_load_llada_config,
    )


@OMNI_HF_LAYOUT_REGISTRY.register("llada")
def _register_llada_hf_layout(source_path: str | None = None) -> OmniHFLayout:
    return build_llada_layout(source_path)


#: The dense layout with no checkpoint attached. Callers that have a checkpoint go
#: through the registry factory above, which reads ``num_experts`` off it.
LLADA_HF_LAYOUT = build_llada_layout(sparse=False)


__all__ = [
    "DENSE_LLM_MODULE",
    "LLADA_HF_LAYOUT",
    "LladaHFLayout",
    "SPARSE_LLM_MODULE",
    "build_llada_layout",
]
