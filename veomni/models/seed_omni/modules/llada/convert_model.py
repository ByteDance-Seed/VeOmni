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

"""Raw upstream LLaDA checkpoint -> SeedOmni modules.

Both upstream variants declare ``model_type="llada"``, so one converter serves
both and tells them apart the same way upstream does: ``num_experts`` in the
config. The two need different amounts of work, because their weight layouts
differ:

* **Dense** (``GSAI-ML/LLaDA-8B-*``) ships OLMo key names
  (``transformer.blocks.*``), so weights are renamed into the Llama layout the
  modeling reuses. RoPE and RMSNorm match Llama exactly, so this is a pure key
  rename -- no permutation, no value transform.
* **Sparse** (``inclusionAI/LLaDA-MoE-7B-A1B-Instruct``) already stores keys in
  the layout the sparse block reads (``model.layers.N.mlp.experts.{j}.*``), so
  only the config is rewritten. The shards are symlinked rather than copied.

Either way the result is a VeOmni checkpoint in the family's own schema, which
is then split across modules through the registered HF layout. Graphs come from
the layout's ``graph_dir`` for whichever variant was detected.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from typing import Any

from .....utils import logging
from ...utils.convert_registry import OMNI_CONVERT_REGISTRY
from ...utils.hf_layout import convert_with_hf_layout


logger = logging.get_logger(__name__)


# --- dense (OLMo) weight keys ------------------------------------------------

_BLOCK_SUFFIX_MAP = {
    "attn_norm.weight": "input_layernorm.weight",
    "ff_norm.weight": "post_attention_layernorm.weight",
    "q_proj.weight": "self_attn.q_proj.weight",
    "k_proj.weight": "self_attn.k_proj.weight",
    "v_proj.weight": "self_attn.v_proj.weight",
    "attn_out.weight": "self_attn.o_proj.weight",
    "ff_proj.weight": "mlp.gate_proj.weight",
    "up_proj.weight": "mlp.up_proj.weight",
    "ff_out.weight": "mlp.down_proj.weight",
}

_TOP_LEVEL_MAP = {
    "transformer.wte.weight": "model.embed_tokens.weight",
    "transformer.ln_f.weight": "model.norm.weight",
    "transformer.ff_out.weight": "lm_head.weight",
}

_BLOCK_RE = re.compile(r"^transformer\.blocks\.(\d+)\.(.+)$")

#: Keys Llama recomputes at runtime (rotary tables, masks), so they are dropped.
_DROPPED_SUFFIXES = ("inv_freq", "rope_pos_sin", "rope_pos_cos", "causal_attention_bias")


# --- sparse source config the sparse block implements ------------------------

#: Values the sparse block implements only at exactly these settings. Anything
#: else is a different architecture and would convert to something that runs and
#: computes the wrong thing, so it is refused instead.
_SPARSE_REQUIRED_VALUES = {
    "qk_layernorm": True,
    "clip_qkv": None,
    "moe_router_enable_expert_bias": False,
    "moe_router_score_function": "softmax",
    "routed_scaling_factor": 1,
    "partial_rotary_factor": 1,
    "rope_scaling": None,
}

#: ``[MASK]`` id the dLLM forward masks with. The upstream sparse ``config.json``
#: omits it; this matches the official reference and the ``<|mdm_mask|>`` token.
_DEFAULT_SPARSE_MASK_TOKEN_ID = 156895


def is_sparse_config(src_cfg: dict) -> bool:
    """Whether an upstream ``model_type: llada`` config describes the sparse variant."""
    return int(src_cfg.get("num_experts") or 0) > 0


def convert_key(key: str) -> str | None:
    """Map one dense upstream weight key to its Llama equivalent.

    Returns ``None`` for the non-persistent buffers the modeling recomputes.
    """
    # Some exports wrap the OLMo stack under a top-level ``model.``
    # (``LLaDAModelLM`` holds ``self.model = LLaDAModel(...)``), so keys can read
    # ``model.transformer.blocks.{i}.*``. Strip it so both spellings map.
    if key.startswith("model."):
        key = key[len("model.") :]

    # Checked first: rotary tables live under a ``transformer.blocks.{i}.`` prefix.
    if "rotary" in key or key.endswith(_DROPPED_SUFFIXES):
        return None

    if key in _TOP_LEVEL_MAP:
        return _TOP_LEVEL_MAP[key]

    match = _BLOCK_RE.match(key)
    if match:
        layer_idx, suffix = match.group(1), match.group(2)
        if suffix in _BLOCK_SUFFIX_MAP:
            return f"model.layers.{layer_idx}.{_BLOCK_SUFFIX_MAP[suffix]}"
        raise KeyError(f"Unknown per-block weight suffix: {suffix!r} (full key: {key!r})")

    raise KeyError(f"Unrecognized LLaDA weight key: {key!r}")


def convert_dense_config(src_cfg: dict) -> dict[str, Any]:
    """OLMo-shaped dense config -> the ``llada`` schema the modeling reads."""
    d_model = src_cfg["d_model"]
    n_heads = src_cfg["n_heads"]
    n_kv_heads = src_cfg.get("n_kv_heads") or n_heads
    return {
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
        # LLaDA has no biases anywhere (include_bias / include_qkv_bias = False).
        "attention_bias": bool(src_cfg.get("include_bias", False) or src_cfg.get("include_qkv_bias", False)),
        "mlp_bias": bool(src_cfg.get("include_bias", False)),
        "attention_dropout": src_cfg.get("attention_dropout", 0.0),
        "mask_token_id": src_cfg.get("mask_token_id", 126336),
        "eos_token_id": src_cfg.get("eos_token_id", 126081),
        "pad_token_id": src_cfg.get("pad_token_id", 126081),
        "torch_dtype": "bfloat16",
        **({"bos_token_id": src_cfg["bos_token_id"]} if src_cfg.get("bos_token_id") is not None else {}),
    }


def convert_sparse_config(src_cfg: dict) -> dict[str, Any]:
    """Sparse upstream config -> the sparse ``llada`` schema the modeling reads."""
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
        # Upstream's own type: num_experts is what makes it sparse.
        "model_type": "llada",
        "architectures": ["LLaDAMoEForCausalLM"],
        "hidden_size": hidden_size,
        # Dense ``intermediate_size`` is unused (every layer is sparse) but kept
        # because the shared schema states it.
        "intermediate_size": src_cfg.get("dense_intermediate_size", 4 * hidden_size),
        "moe_intermediate_size": src_cfg["expert_intermediate_size"],
        "num_hidden_layers": src_cfg["num_hidden_layers"],
        "num_attention_heads": n_heads,
        "num_key_value_heads": src_cfg.get("num_key_value_heads", n_heads),
        "head_dim": src_cfg.get("head_dim") or hidden_size // n_heads,
        "num_experts": src_cfg["num_experts"],
        "num_experts_per_tok": src_cfg["num_experts_per_tok"],
        # The upstream router hardcodes ``norm_topk_prob=False``.
        "norm_topk_prob": False,
        # Every layer is sparse: no dense-only layers.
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
        "output_router_logits": False,
        "sliding_window": None,
        "torch_dtype": src_cfg.get("torch_dtype", "bfloat16"),
        "mask_token_id": src_cfg.get("mask_token_id", _DEFAULT_SPARSE_MASK_TOKEN_ID),
        "eos_token_id": src_cfg.get("eos_token_id", 156892),
        "pad_token_id": src_cfg.get("pad_token_id", 156892),
    }
    if src_cfg.get("bos_token_id") is not None:
        out["bos_token_id"] = src_cfg["bos_token_id"]
    return out


def _copy_aux_files(src: str, dst: str) -> None:
    """Copy the tokenizer / generation sidecars a module binds at load time."""
    for name in os.listdir(src):
        if not name.startswith(
            ("tokenizer", "special_tokens", "generation_config", "vocab", "merges", "chat_template")
        ):
            continue
        src_entry = os.path.join(src, name)
        dst_entry = os.path.join(dst, name)
        if os.path.isdir(src_entry):
            shutil.copytree(src_entry, dst_entry, dirs_exist_ok=True)
        else:
            shutil.copy2(src_entry, dst_entry)


def _convert_dense(src: str, dst: str) -> None:
    """Rename OLMo weight keys into the Llama layout, preserving shard boundaries."""
    from safetensors.torch import load_file, save_file

    shards = sorted(f for f in os.listdir(src) if f.endswith(".safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found under {src}")

    weight_map: dict[str, str] = {}
    total_params = 0
    for shard in shards:
        state = load_file(os.path.join(src, shard))
        renamed = {}
        for key, tensor in state.items():
            new_key = convert_key(key)
            if new_key is None:
                continue
            renamed[new_key] = tensor
            weight_map[new_key] = shard
            total_params += tensor.numel()
        save_file(renamed, os.path.join(dst, shard), metadata={"format": "pt"})

    if len(shards) > 1 or os.path.exists(os.path.join(src, "model.safetensors.index.json")):
        index = {"metadata": {"total_parameters": total_params}, "weight_map": weight_map}
        with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
            json.dump(index, f, indent=2)


def _convert_sparse(src: str, dst: str) -> None:
    """Symlink the shards unchanged; only the config differs from upstream."""
    for shard in sorted(f for f in os.listdir(src) if f.endswith(".safetensors")):
        link = os.path.join(dst, shard)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.abspath(os.path.join(src, shard)), link)
    src_index = os.path.join(src, "model.safetensors.index.json")
    if os.path.exists(src_index):
        shutil.copy2(src_index, os.path.join(dst, "model.safetensors.index.json"))


def is_raw_config(src_cfg: dict) -> bool:
    """Whether the config is still upstream, i.e. needs the schema rewrite.

    Both upstream variants are recognised by fields VeOmni's schema never writes:
    the dense export uses OLMo's ``d_model`` / ``n_layers`` / ``mlp_hidden_size``,
    and the sparse one ``expert_intermediate_size`` / ``dense_intermediate_size``.
    The sparse config otherwise looks deceptively like ours -- it already spells
    ``hidden_size`` and ``num_hidden_layers`` -- so a shape check alone would
    mistake it for a converted checkpoint and skip the rewrite.
    """
    dense_markers = ("d_model", "n_layers", "mlp_hidden_size")
    sparse_markers = ("expert_intermediate_size", "dense_intermediate_size")
    return any(k in src_cfg for k in dense_markers + sparse_markers)


def convert_from_raw(model_path: str, **kwargs: Any) -> dict[str, Any]:
    """Rewrite a raw upstream LLaDA checkpoint into VeOmni's schema, then split it.

    Picks the dense or sparse rewrite from ``num_experts``, because both
    upstream variants ship ``model_type: llada`` and the config field is the only
    thing that separates them. A checkpoint already in VeOmni's schema -- the
    output of a previous run, or one published converted -- skips the rewrite and
    is only split.
    """
    with open(os.path.join(model_path, "config.json")) as f:
        src_cfg = json.load(f)

    if not is_raw_config(src_cfg):
        logger.info_rank0(f"LLaDA convert: {model_path} is already in VeOmni's schema; splitting only")
        return convert_with_hf_layout(model_path, **kwargs)

    with tempfile.TemporaryDirectory(prefix="llada_veomni_") as veomni_dir:
        dense = not is_sparse_config(src_cfg)
        out_cfg = convert_dense_config(src_cfg) if dense else convert_sparse_config(src_cfg)
        with open(os.path.join(veomni_dir, "config.json"), "w") as f:
            json.dump(out_cfg, f, indent=2)
        logger.info_rank0(
            f"LLaDA convert: {'dense' if dense else 'sparse'} source "
            f"({out_cfg['num_hidden_layers']} layers) -> model_type={out_cfg['model_type']}"
        )

        if dense:
            _convert_dense(model_path, veomni_dir)
        else:
            _convert_sparse(model_path, veomni_dir)
        _copy_aux_files(model_path, veomni_dir)

        return convert_with_hf_layout(veomni_dir, **kwargs)


@OMNI_CONVERT_REGISTRY.register("llada")
def _register_llada_convert():
    return convert_from_raw


__all__ = [
    "convert_dense_config",
    "convert_from_raw",
    "convert_key",
    "convert_sparse_config",
    "is_raw_config",
    "is_sparse_config",
]
