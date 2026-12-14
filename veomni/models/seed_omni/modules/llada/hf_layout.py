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
layout serves both raw upstream checkpoints and VeOmni-schema checkpoints:

* **Dense** (``GSAI-ML/LLaDA-8B-*``) ships OLMo config fields (``d_model``,
  ``n_layers``, ``mlp_hidden_size``) and OLMo weight keys
  (``[model.]transformer.blocks.*``). Both are normalized in-memory by this
  layout, so ``model.model_path`` and ``scripts/seed_omni/convert_model.py``
  work directly on raw upstream checkpoints without a separate converter.
* **Sparse** (``inclusionAI/LLaDA-MoE-7B-A1B-Instruct``) already stores Llama
  / per-expert weight keys (``model.layers.N.mlp.experts.{j}.*``); only its
  upstream config fields (``expert_intermediate_size`` etc.) are normalized.

Split, for either variant:

* ``llada_text_encoder`` — embeddings (+ ``lm_head`` when untied) + tokenizer
* ``llada_llm`` / ``llada_moe_llm`` — decoder layers + final norm
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from typing import Any

import torch

from ...utils.hf_layout import OMNI_HF_LAYOUT_REGISTRY, OmniHFLayout, OmniHFModuleLayout, read_source_weight_files
from .llm.configuration import LLaDAConfig, LladaLlmConfig
from .text_encoder.configuration import LladaTextEncoderConfig


#: The sparse backbone's module name. Graphs and recipe overrides spell it out.
SPARSE_LLM_MODULE = "llada_moe_llm"
DENSE_LLM_MODULE = "llada_llm"

_DENSE_RAW_MARKERS = ("d_model", "n_layers", "mlp_hidden_size")
_SPARSE_RAW_MARKERS = ("expert_intermediate_size", "dense_intermediate_size")

_OLMO_BLOCK_SUFFIX_MAP = {
    "attn_norm.weight": "input_layernorm.weight",
    "ff_norm.weight": "post_attention_layernorm.weight",
    "q_proj.weight": "self_attn.q_proj.weight",
    "q_proj.bias": "self_attn.q_proj.bias",
    "k_proj.weight": "self_attn.k_proj.weight",
    "k_proj.bias": "self_attn.k_proj.bias",
    "v_proj.weight": "self_attn.v_proj.weight",
    "v_proj.bias": "self_attn.v_proj.bias",
    "attn_out.weight": "self_attn.o_proj.weight",
    "attn_out.bias": "self_attn.o_proj.bias",
    "ff_proj.weight": "mlp.gate_proj.weight",
    "ff_proj.bias": "mlp.gate_proj.bias",
    "up_proj.weight": "mlp.up_proj.weight",
    "up_proj.bias": "mlp.up_proj.bias",
    "ff_out.weight": "mlp.down_proj.weight",
    "ff_out.bias": "mlp.down_proj.bias",
}

#: Values the sparse block implements only at these exact settings.
_SPARSE_REQUIRED_VALUES = {
    "qk_layernorm": True,
    "clip_qkv": None,
    "moe_router_enable_expert_bias": False,
    "moe_router_score_function": "softmax",
    "routed_scaling_factor": 1,
    "partial_rotary_factor": 1,
    "rope_scaling": None,
}

#: ``[MASK]`` id the dLLM forward masks with when omitted from upstream sparse ``config.json``.
_DEFAULT_SPARSE_MASK_TOKEN_ID = 156895


def _is_raw_dense_config(src_cfg: Mapping[str, Any]) -> bool:
    return any(k in src_cfg for k in _DENSE_RAW_MARKERS)


def _is_raw_sparse_config(src_cfg: Mapping[str, Any]) -> bool:
    return any(k in src_cfg for k in _SPARSE_RAW_MARKERS)


def _normalize_dense_config(src_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """OLMo-shaped dense upstream config -> ``LLaDAConfig`` fields."""
    d_model = src_cfg["d_model"]
    n_heads = src_cfg["n_heads"]
    n_kv_heads = src_cfg.get("n_kv_heads") or n_heads
    out: dict[str, Any] = {
        "model_type": "llada",
        "architectures": ["LLaDAForCausalLM"],
        "hidden_size": d_model,
        "intermediate_size": src_cfg["mlp_hidden_size"],
        "num_hidden_layers": src_cfg["n_layers"],
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": d_model // n_heads,
        "hidden_act": "silu",
        "vocab_size": src_cfg.get("embedding_size") or src_cfg["vocab_size"],
        "max_position_embeddings": src_cfg.get("max_sequence_length", 4096),
        "rms_norm_eps": src_cfg.get("rms_norm_eps", 1e-5),
        "rope_theta": src_cfg.get("rope_theta", 500000.0),
        "tie_word_embeddings": bool(src_cfg.get("weight_tying", False)),
        "attention_bias": bool(src_cfg.get("include_bias", False) or src_cfg.get("include_qkv_bias", False)),
        "mlp_bias": bool(src_cfg.get("include_bias", False)),
        "attention_dropout": src_cfg.get("attention_dropout", 0.0),
        "mask_token_id": src_cfg.get("mask_token_id", 126336),
        "eos_token_id": src_cfg.get("eos_token_id", 126081),
        "pad_token_id": src_cfg.get("pad_token_id", 126081),
        "torch_dtype": src_cfg.get("torch_dtype", "bfloat16"),
    }
    if src_cfg.get("bos_token_id") is not None:
        out["bos_token_id"] = src_cfg["bos_token_id"]
    return out


def _normalize_sparse_config(src_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Sparse upstream config -> ``LLaDAConfig`` fields."""
    unsupported = {
        key: src_cfg[key]
        for key, expected in _SPARSE_REQUIRED_VALUES.items()
        if key in src_cfg and src_cfg[key] != expected
    }
    if unsupported:
        raise ValueError(f"LLaDA-MoE config fields outside what the sparse block implements: {unsupported}")

    hidden_size = src_cfg["hidden_size"]
    n_heads = src_cfg["num_attention_heads"]
    out: dict[str, Any] = {
        "model_type": "llada",
        "architectures": ["LLaDAMoEForCausalLM"],
        "hidden_size": hidden_size,
        "intermediate_size": src_cfg.get("dense_intermediate_size", 4 * hidden_size),
        "moe_intermediate_size": src_cfg["expert_intermediate_size"],
        "num_hidden_layers": src_cfg["num_hidden_layers"],
        "num_attention_heads": n_heads,
        "num_key_value_heads": src_cfg.get("num_key_value_heads", n_heads),
        "head_dim": src_cfg.get("head_dim") or hidden_size // n_heads,
        "num_experts": src_cfg["num_experts"],
        "num_experts_per_tok": src_cfg["num_experts_per_tok"],
        "norm_topk_prob": False,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "hidden_act": src_cfg.get("hidden_act", "silu"),
        "vocab_size": src_cfg["vocab_size"],
        "max_position_embeddings": src_cfg.get("max_position_embeddings", 8192),
        "rms_norm_eps": src_cfg.get("rms_norm_eps", 1e-5),
        "rope_theta": src_cfg.get("rope_theta", 50000),
        "attention_bias": bool(src_cfg.get("attention_bias", False)),
        "attention_dropout": src_cfg.get("attention_dropout", 0.0),
        "tie_word_embeddings": bool(src_cfg.get("tie_word_embeddings", False)),
        "router_aux_loss_coef": src_cfg.get("router_aux_loss_coef", 0.001),
        "output_router_logits": bool(src_cfg.get("output_router_logits", False)),
        "sliding_window": None,
        "torch_dtype": src_cfg.get("torch_dtype", "bfloat16"),
        "mask_token_id": src_cfg.get("mask_token_id", _DEFAULT_SPARSE_MASK_TOKEN_ID),
        "eos_token_id": src_cfg.get("eos_token_id", 156892),
        "pad_token_id": src_cfg.get("pad_token_id", 156892),
    }
    if src_cfg.get("bos_token_id") is not None:
        out["bos_token_id"] = src_cfg["bos_token_id"]
    return out


def _read_raw_config_dict(model_path: str) -> dict[str, Any]:
    with open(os.path.join(model_path, "config.json"), encoding="utf-8") as f:
        return json.load(f)


def _load_llada_config(model_path: str) -> LLaDAConfig:
    raw = _read_raw_config_dict(model_path)
    if _is_raw_dense_config(raw):
        cfg = LLaDAConfig.from_dict(_normalize_dense_config(raw))
    elif _is_raw_sparse_config(raw):
        cfg = LLaDAConfig.from_dict(_normalize_sparse_config(raw))
    else:
        cfg = LLaDAConfig.from_pretrained(model_path)
    cfg._name_or_path = str(model_path)
    return cfg


def _uses_olmo_weight_keys(source_path: str, raw_cfg: Mapping[str, Any] | None = None) -> bool:
    if raw_cfg is not None and _is_raw_dense_config(raw_cfg):
        return True
    try:
        weight_files = read_source_weight_files(source_path)
    except OSError:
        return False
    return any(k.startswith(("transformer.", "model.transformer.")) for k in weight_files)


def _olmo_key_prefixes(num_hidden_layers: int) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
    text_encoder_prefixes = (
        ("transformer.wte.weight", "embed_tokens.weight"),
        ("model.transformer.wte.weight", "embed_tokens.weight"),
        ("transformer.ff_out.weight", "lm_head.weight"),
        ("model.transformer.ff_out.weight", "lm_head.weight"),
    )
    llm_prefixes = [
        ("transformer.ln_f.weight", "language_model.norm.weight"),
        ("model.transformer.ln_f.weight", "language_model.norm.weight"),
    ]
    for layer_idx in range(num_hidden_layers):
        for prefix in ("", "model."):
            for olmo_sfx, llama_sfx in _OLMO_BLOCK_SUFFIX_MAP.items():
                llm_prefixes.append(
                    (
                        f"{prefix}transformer.blocks.{layer_idx}.{olmo_sfx}",
                        f"language_model.layers.{layer_idx}.{llama_sfx}",
                    )
                )
    return text_encoder_prefixes, tuple(llm_prefixes)


def _load_tokenizer(model_path: str) -> dict[str, Any]:
    from transformers import AutoTokenizer

    cfg = _load_llada_config(model_path)
    return {"tokenizer": AutoTokenizer.from_pretrained(model_path, config=cfg)}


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
        chat_template="llada_moe" if getattr(hf, "is_moe", False) else "llada",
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


def _replicate_expert_axis(tensor: torch.Tensor) -> torch.Tensor:
    """Redistribute any ``Shard(0)`` (expert axis) placement to ``Replicate`` once before slicing."""
    from torch.distributed.tensor import DTensor, Replicate, Shard

    if not isinstance(tensor, DTensor):
        return tensor
    placements = tuple(Replicate() if (isinstance(p, Shard) and p.dim == 0) else p for p in tensor.placements)
    if placements == tensor.placements:
        return tensor
    return tensor.redistribute(tensor.device_mesh, placements)


def _split_fused_experts(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """``experts.{gate_up,down}_proj`` -> ``experts.{j}.{gate,up,down}_proj.weight``."""
    out: dict[str, torch.Tensor] = {}
    fused_pattern = re.compile(r"^(?P<prefix>.+\.mlp)\.experts\.(?P<proj>gate_up_proj|down_proj)$")
    for name, tensor in state.items():
        match = fused_pattern.match(name)
        if match is None:
            out[name] = tensor
            continue
        tensor = _replicate_expert_axis(tensor)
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
    variants. When ``source_path`` is a raw dense OLMo-keyed checkpoint
    (``GSAI-ML/LLaDA-8B-*``), builds the exact per-layer OLMo -> Llama key map
    directly in ``key_prefixes`` so no intermediate weight rewrite is needed.
    """
    is_moe = False
    raw_cfg: dict[str, Any] | None = None
    cfg: LLaDAConfig | None = None
    if source_path is not None:
        try:
            raw_cfg = _read_raw_config_dict(source_path)
            cfg = _load_llada_config(source_path)
            is_moe = bool(cfg.is_moe)
        except OSError:
            raw_cfg = None
            cfg = None
    if sparse is not None:
        is_moe = sparse

    use_olmo = (not is_moe) and source_path is not None and _uses_olmo_weight_keys(source_path, raw_cfg)
    if use_olmo:
        num_layers = int(cfg.num_hidden_layers) if cfg is not None else 32
        te_prefixes, llm_prefixes = _olmo_key_prefixes(num_layers)
        tied_source_keys = {
            "transformer.ff_out.weight": "transformer.wte.weight",
            "model.transformer.ff_out.weight": "model.transformer.wte.weight",
        }
    else:
        te_prefixes = (
            ("model.embed_tokens.", "embed_tokens."),
            ("lm_head.", "lm_head."),
        )
        llm_prefixes = (("model.", "language_model."),)
        tied_source_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    llm_module = SPARSE_LLM_MODULE if is_moe else DENSE_LLM_MODULE
    graph_dir = "configs/seed_omni/Llada_moe/llada_moe_7b" if is_moe else "configs/seed_omni/Llada/llada_8b"
    return LladaHFLayout(
        modules={
            "llada_text_encoder": OmniHFModuleLayout(
                key_prefixes=te_prefixes,
                build_config=_text_encoder_config,
                build_assets=_load_tokenizer,
            ),
            llm_module: OmniHFModuleLayout(
                key_prefixes=llm_prefixes,
                build_config=_llm_config,
            ),
        },
        tied_source_keys=tied_source_keys,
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
