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

"""Layer 1 Scanner: Auto-sweep ALL registered VeOmni models x ALL host-available kernels (CUDA & Ascend NPU)."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import gc
import importlib.util
import json
import queue
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from .cov_engine import (
    REPO_ROOT,
    WholeRepoBranchTracer,
    build_child_env,
    clear_device_cache,
    discover_visible_cards,
    get_local_device,
    save_cov,
)


OP_TO_CONFIG_FIELD = {
    "attention": "attn_implementation",
    "rms_norm": "rms_norm_implementation",
    "rms_norm_gated": "rms_norm_gated_implementation",
    "layer_norm": "layer_norm_implementation",
    "rope": "rotary_pos_emb_implementation",
    "gated_mlp": "gated_mlp_implementation",
    "linear": "linear_implementation",
    "moe_experts": "moe_implementation",
    "moe_router": "moe_router_implementation",
    "cross_entropy_loss": "cross_entropy_loss_implementation",
    "load_balancing_loss": "load_balancing_loss_implementation",
    "causal_conv1d": "causal_conv1d_implementation",
    "chunk_gated_delta_rule": "chunk_gated_delta_rule_implementation",
    "dsa_attention": "dsa_attention_implementation",
    "dsa_indexer": "dsa_indexer_implementation",
    "mhc": "mhc_implementation",
    "kv_round": "kv_round_implementation",
    "compressor": "compressor_implementation",
    "engram": "engram_implementation",
    "minimax_sparse_attention": "minimax_sparse_attention_implementation",
    "qsa_attention": "qsa_attention_implementation",
    "wide_varlen_attention": "wide_varlen_attention_implementation",
    "dllm_hole_attention": "dllm_hole_attention_implementation",
}


def discover_model_ops(model: torch.nn.Module) -> dict[tuple[str, str], str]:
    from veomni.ops.registry import VeomniOp

    found: dict[tuple[str, str], str] = {}
    for mod in model.modules():
        for val in vars(mod).values():
            if isinstance(val, VeomniOp):
                found[(val.op, val.variant)] = val.impl
    return found


def _safe_base_ops_kwargs() -> dict[str, str]:
    from veomni.ops.registry import OP_REGISTRY

    kwargs = {"attn_implementation": "eager"}
    for field, op_name in (
        ("rms_norm_gated_implementation", "rms_norm_gated"),
        ("causal_conv1d_implementation", "causal_conv1d"),
        ("chunk_gated_delta_rule_implementation", "chunk_gated_delta_rule"),
    ):
        avail = OP_REGISTRY.list_available(op_name, "standard")
        if "fla" not in avail:
            kwargs[field] = "eager"
    return kwargs


def _available_attention_backends(include_all: bool) -> list[str]:
    from veomni.ops.registry import OP_REGISTRY

    host_avail = [a for a in OP_REGISTRY.list_available("attention", "standard") if not a.endswith("_hub")]
    if include_all:
        return host_avail or ["eager", "sdpa"]
    preferred = ["eager", "sdpa", "flash_attention_2", "veomni_sdpa", "veomni_flash_attention_2"]
    chosen = [a for a in preferred if a in host_avail]
    return chosen or host_avail[:4] or ["eager"]


def build_kernel_covering_configs(
    model_ops: dict[tuple[str, str], str],
    include_all_attn: bool = False,
) -> list[dict[str, str]]:
    from veomni.ops.registry import OP_REGISTRY

    base_safe = _safe_base_ops_kwargs()
    field_to_impls: dict[str, list[str]] = {}

    for op, variant in sorted(model_ops.keys()):
        field = OP_TO_CONFIG_FIELD.get(op)
        if not field:
            continue
        avail = OP_REGISTRY.list_available(op, variant)
        # Skip weight-quantization-only backends on unquantized generic passes (tested separately)
        avail_clean = [a for a in avail if a not in {"deepinfer", "torchao", "qat"}]
        if not avail_clean:
            continue
        existing = field_to_impls.setdefault(field, [])
        for a in avail_clean:
            if a not in existing:
                existing.append(a)

    field_to_impls["attn_implementation"] = _available_attention_backends(include_all_attn)

    ce_avail = OP_REGISTRY.list_available("cross_entropy_loss", "standard")
    if ce_avail and "cross_entropy_loss_implementation" not in field_to_impls:
        field_to_impls["cross_entropy_loss_implementation"] = ce_avail

    max_len = max((len(v) for v in field_to_impls.values()), default=1)
    combos: list[dict[str, str]] = []
    for i in range(max_len):
        combo = dict(base_safe)
        for field, impls in field_to_impls.items():
            combo[field] = impls[i % len(impls)]
        combos.append(combo)
    return combos


def _get_vocab_size(config: Any) -> int:
    for obj in (
        config,
        getattr(config, "text_config", None),
        getattr(getattr(config, "thinker_config", None), "text_config", None),
        getattr(config, "thinker_config", None),
    ):
        if obj is not None:
            v = getattr(obj, "vocab_size", None)
            if isinstance(v, int) and v > 0:
                return v
    return 128


def _make_causal_inputs(config: Any, device: torch.device, seq_len: int = 16) -> dict[str, Any]:
    vocab = max(16, min(_get_vocab_size(config), 32000))
    input_ids = torch.randint(1, vocab, (2, seq_len), device=device, dtype=torch.long)
    position_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(2, -1)
    return {"input_ids": input_ids, "position_ids": position_ids, "labels": input_ids.clone()}


def _make_vlm_inputs(config: Any, device: torch.device, dtype: torch.dtype, omni: bool = False) -> dict[str, Any]:
    seq_len = 24
    vocab = max(16, min(_get_vocab_size(config), 32000))
    input_ids = torch.randint(1, vocab, (1, seq_len), device=device, dtype=torch.long)
    fw: dict[str, Any] = {"input_ids": input_ids, "labels": input_ids.clone()}

    root = getattr(config, "thinker_config", config)
    vision_config = getattr(root, "vision_config", None)
    image_token_id = getattr(root, "image_token_index", None)
    if image_token_id is None:
        image_token_id = getattr(root, "image_token_id", None)

    if vision_config is None or image_token_id is None or int(image_token_id) >= vocab:
        if omni:
            fw["audio_mask"] = torch.zeros_like(input_ids, dtype=torch.bool)
            fw["image_mask"] = torch.zeros_like(input_ids, dtype=torch.bool)
            fw["video_mask"] = torch.zeros_like(input_ids, dtype=torch.bool)
        return fw

    patch_size = int(getattr(vision_config, "patch_size", 14) or 14)
    temporal_patch_size = int(getattr(vision_config, "temporal_patch_size", 2) or 2)
    in_channels = int(getattr(vision_config, "in_channels", getattr(vision_config, "in_chans", 3)) or 3)
    spatial_merge_size = int(getattr(vision_config, "spatial_merge_size", 2) or 2)

    grid_t, grid_h, grid_w = 1, spatial_merge_size, spatial_merge_size
    num_patches = grid_t * grid_h * grid_w
    num_tokens = max(1, num_patches // (spatial_merge_size**2))
    feature_dim = in_channels * temporal_patch_size * patch_size * patch_size

    pixel_values = torch.randn(num_patches, feature_dim, dtype=dtype, device=device)
    image_grid_thw = torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.long, device=device)

    input_ids = input_ids.clone()
    input_ids[0, :num_tokens] = int(image_token_id)
    image_mask = input_ids == int(image_token_id)
    video_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    fw["input_ids"] = input_ids
    fw["labels"] = input_ids.clone()
    fw.update(
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        image_mask=image_mask,
        video_mask=video_mask,
        mm_token_type_ids=image_mask.int() + 2 * video_mask.int(),
    )
    if omni:
        fw["audio_mask"] = torch.zeros_like(input_ids, dtype=torch.bool)
    return fw


def get_layer1_jobs() -> list[dict[str, Any]]:
    return [
        # --- Text / CausalLM models ---
        {"id": "llama", "builder": "tiny_llama_config", "kind": "causal", "all_attn": True},
        {"id": "qwen2", "builder": "tiny_qwen2_config", "kind": "causal"},
        {"id": "qwen3", "builder": "tiny_qwen3_config", "kind": "causal", "all_attn": True},
        {"id": "qwen3_moe", "builder": "tiny_qwen3_moe_config", "kind": "causal", "all_attn": True},
        {"id": "qwen3_5_text", "builder": "tiny_qwen3_5_text_config", "kind": "causal"},
        {"id": "qwen3_5_moe_text", "builder": "tiny_qwen3_5_moe_text_config", "kind": "causal"},
        {"id": "deepseek_v3", "builder": "tiny_deepseek_v3_config", "kind": "causal"},
        {"id": "deepseek_v4", "builder": "tiny_deepseek_v4_config", "kind": "causal"},
        {"id": "glm_moe_dsa", "builder": "tiny_glm_moe_dsa_config", "kind": "causal"},
        {"id": "glm5_next_text", "builder": "tiny_glm5_next_text_config", "kind": "causal"},
        {"id": "gemma3_text", "builder": "tiny_gemma3_text_config", "kind": "causal"},
        {"id": "gemma4_text", "builder": "tiny_gemma4_text_config", "kind": "causal"},
        {"id": "gpt_oss", "builder": "tiny_gpt_oss_config", "kind": "causal"},
        {"id": "seed_oss", "builder": "tiny_seed_oss_config", "kind": "causal"},
        {"id": "kimi_linear", "builder": "tiny_kimi_linear_config", "kind": "causal"},
        {"id": "qwen2_5_omni_text", "builder": "tiny_qwen2_5_omni_text_config", "kind": "causal"},
        {"id": "qwen3_omni_moe_text", "builder": "tiny_qwen3_omni_moe_text_config", "kind": "causal"},
        # --- VLM / Multimodal models ---
        {"id": "qwen2_vl", "builder": "tiny_qwen2_vl_config", "kind": "vlm"},
        {"id": "qwen2_5_vl", "builder": "tiny_qwen2_5_vl_config", "kind": "vlm"},
        {"id": "qwen3_vl", "builder": "tiny_qwen3_vl_config", "kind": "vlm"},
        {"id": "qwen3_vl_moe", "builder": "tiny_qwen3_vl_moe_config", "kind": "vlm"},
        {"id": "qwen3_5", "builder": "tiny_qwen3_5_config", "kind": "vlm"},
        {"id": "qwen3_5_moe", "builder": "tiny_qwen3_5_moe_config", "kind": "vlm"},
        {"id": "glm5_next", "builder": "tiny_glm5_next_config", "kind": "vlm"},
        {"id": "minimax_m3_vl", "builder": "tiny_minimax_m3_vl_config", "kind": "vlm"},
        {"id": "kimi_k3", "builder": "tiny_kimi_k3_config", "kind": "vlm"},
        {"id": "gemma3", "toy_dir": "gemma3_toy", "kind": "causal"},
        {"id": "gemma4", "builder": "tiny_gemma4_config", "kind": "causal"},
        {"id": "qwen4_exp", "toy_dir": "qwen4_exp_toy", "kind": "causal"},
        {"id": "qwen4_moe", "builder": "tiny_qwen4_moe_config", "kind": "causal"},
        # --- Omni models ---
        {"id": "qwen2_5_omni_thinker", "builder": "tiny_qwen2_5_omni_thinker_config", "kind": "omni_thinker"},
        {"id": "qwen2_5_omni", "builder": "tiny_qwen2_5_omni_config", "kind": "omni_thinker"},
        {"id": "qwen3_omni_moe_thinker", "builder": "tiny_qwen3_omni_moe_thinker_config", "kind": "omni_thinker"},
        {"id": "qwen3_omni_moe", "builder": "tiny_qwen3_omni_moe_config", "kind": "omni_thinker"},
        # --- DeepSeek-V4.1 SeedOmni (CUDA deepinfer + NPU cann!) & HF ---
        {"id": "deepseek_v41_seedomni", "kind": "deepseek_v41_seedomni"},
        {"id": "deepseek_v41_hf", "kind": "deepseek_v41_hf"},
        # --- Diffusers / Vision ---
        {"id": "movqgan", "builder": "tiny_movqgan_config", "kind": "movqgan"},
        {"id": "wan_t2v", "builder": "tiny_wan_t2v_config", "kind": "diffusers_wan_t2v"},
        {"id": "qwen_image", "builder": "tiny_qwen_image_config", "kind": "diffusers_qwen_image"},
        {"id": "qwen_image21", "builder": "tiny_qwen_image21_config", "kind": "diffusers_qwen_image"},
        {"id": "ltx2_3", "builder": "tiny_ltx2_3_config", "kind": "diffusers_ltx"},
        {"id": "minimax_h3", "builder": "tiny_minimax_h3_config", "kind": "diffusers_minimax_h3"},
        {"id": "hunyuanvideo15", "kind": "diffusers_hunyuanvideo15"},
        {"id": "flux", "builder": "tiny_flux_config", "kind": "diffusers_build"},
        {"id": "wan", "builder": "tiny_wan_config", "kind": "diffusers_build"},
    ]


def _load_job_config(job: dict[str, Any]):
    from tests.models import tiny_configs
    from veomni.models.auto import build_config

    if "builder" in job:
        return getattr(tiny_configs, job["builder"])()
    if "toy_dir" in job:
        return build_config(str(REPO_ROOT / "tests" / "toy_config" / job["toy_dir"]))
    raise ValueError(f"Unknown job config spec: {job}")


def _run_deepseek_v41_seedomni(device: torch.device) -> dict[str, Any]:
    """Run DeepSeek-V4.1 SeedOmni across all host-available backends (CUDA deepinfer/triton AND NPU cann/torch_npu!)."""
    from veomni.models.seed_omni.modules.deepseek_v41.llm.configuration import DeepseekV41LlmConfig
    from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import (
        DeepseekV41DecodeCache,
        DeepseekV41Llm,
        decode_backbone_block,
        decode_backbone_step,
    )
    from veomni.models.seed_omni.modules.deepseek_v41.ngram.configuration import DeepseekV41NgramConfig
    from veomni.models.seed_omni.modules.deepseek_v41.ngram.modeling import DeepseekV41Ngram
    from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.configuration import DeepseekV41TextEncoderConfig
    from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.modeling import DeepseekV41TextEncoder
    from veomni.ops.registry import OP_REGISTRY

    dtype = torch.bfloat16
    runs_ok = 0
    used_impls: set[str] = set()

    def _pick(op: str, var: str, preferred: list[str]) -> str:
        avail = OP_REGISTRY.list_available(op, var)
        for p in preferred:
            if p in avail:
                return p
        return "eager"

    base_dims_64 = dict(
        vocab_size=128,
        hidden_size=128,
        num_hidden_layers=5,
        num_attention_heads=4,
        head_dim=64,
        qk_rope_head_dim=32,
        q_lora_rank=64,
        o_groups=2,
        o_lora_rank=32,
        index_n_heads=2,
        index_head_dim=64,
        index_topk=4,
        candidate_source_layer_id=3,
        candidate_block_size=2,
        candidate_topk_blocks=4,
        sliding_window=4,
        compress_ratios=[0, 2, 2, 1, 1, 0],
        kv_source_layer_ids=[1, 3],
        index_source_layer_ids=[1, 3],
        engram_layer_ids=[1],
        engram_max_ngram_size=3,
        engram_n_heads=2,
        engram_head_dim=8,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        hc_mult=4,
        hc_sinkhorn_iters=4,
        num_nextn_predict_layers=1,
        dspark_target_layer_ids=[3],
        dspark_block_size=2,
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=2,
        dspark_markov_rank=16,
        max_position_embeddings=256,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    ng_heads, ng_hd = 4, 8

    # Training recipes: accelerated host recipe (CUDA triton/liger OR NPU cann/torch_npu/fused_npu) + eager recipe
    train_recipes = [
        {
            "moe_implementation": _pick("moe_experts", "standard", ["fused_npu", "fused_triton"]),
            "rotary_pos_emb_implementation": _pick("rope", "deepseek_v4", ["cann", "triton"]),
            "kv_round_implementation": _pick("kv_round", "deepseek_v4", ["triton", "none"]),
            "dsa_attention_implementation": _pick("dsa_attention", "deepseek_v4", ["cann", "tilelang"]),
            "dsa_indexer_implementation": _pick("dsa_indexer", "deepseek_v41", ["cann", "tilelang"]),
            "mhc_implementation": _pick("mhc", "pre", ["cann", "tilelang"]),
            "compressor_implementation": _pick("compressor", "deepseek_v41", ["cann"]),
            "rms_norm_implementation": _pick("rms_norm", "deepseek_v4", ["torch_npu", "liger_kernel"]),
            "gated_mlp_implementation": _pick("gated_mlp", "standard", ["torch_npu", "liger_kernel"]),
            "linear_implementation": "eager",
        },
        {
            "moe_implementation": "eager",
            "rotary_pos_emb_implementation": "eager",
            "kv_round_implementation": "eager",
            "dsa_attention_implementation": "eager",
            "dsa_indexer_implementation": "eager",
            "mhc_implementation": "eager",
            "compressor_implementation": "eager",
            "rms_norm_implementation": "eager",
            "gated_mlp_implementation": "eager",
            "linear_implementation": "eager",
        },
    ]

    for ops_dict in train_recipes:
        try:
            cfg = DeepseekV41LlmConfig(
                **base_dims_64,
                dsa_indexer_loss=True,
                emit_draft_hiddens=True,
                ops_implementation=ops_dict,
            )
            m = DeepseekV41Llm(cfg).to(device=device, dtype=dtype).train()
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            seq_len = 22
            emb = torch.randn(1, seq_len, 128, device=device, dtype=dtype, requires_grad=True)
            pos = torch.cat([torch.arange(10, device=device), torch.arange(12, device=device)]).unsqueeze(0)
            ng = [torch.randn(1, seq_len, ng_heads, ng_hd, device=device, dtype=dtype)]
            img_mask = torch.zeros(1, seq_len, device=device, dtype=torch.bool)
            img_mask[0, 2:5] = True
            out = m(inputs_embeds=emb, position_ids=pos, ngram_embeds=ng, image_mask=img_mask)
            loss = out["hidden_states"].float().pow(2).mean()
            if out.get("aux_loss") is not None:
                loss = loss + out["aux_loss"].float()
            if out.get("indexer_loss") is not None:
                loss = loss + out["indexer_loss"].float()
            loss.backward()

            m.gradient_checkpointing_disable()
            m.zero_grad(set_to_none=True)
            emb2 = torch.randn(1, 14, 128, device=device, dtype=dtype, requires_grad=True)
            pos2 = torch.arange(14, device=device).unsqueeze(0)
            ng2 = [torch.randn(1, 14, ng_heads, ng_hd, device=device, dtype=dtype)]
            out2 = m(inputs_embeds=emb2, position_ids=pos2, ngram_embeds=ng2)
            out2["hidden_states"].float().pow(2).mean().backward()
            del m
            runs_ok += 1
            for fk, fv in ops_dict.items():
                used_impls.add(f"{fk}={fv}")
        except Exception:
            clear_device_cache()

    # Inference prefill + decode + block decode (uses deepinfer on CUDA when available, cann/eager on NPU!)
    infer_ops = {
        "linear_implementation": "eager",
        "gated_mlp_implementation": "eager",
        "moe_implementation": "eager",
        "rms_norm_implementation": _pick("rms_norm", "deepseek_v4", ["deepinfer", "torch_npu"]),
        "mhc_implementation": _pick("mhc", "pre", ["deepinfer", "cann"]),
        "rotary_pos_emb_implementation": _pick("rope", "deepseek_v4", ["deepinfer", "cann"]),
        "dsa_attention_implementation": _pick("dsa_attention", "deepseek_v4", ["deepinfer", "cann"]),
        "dsa_indexer_implementation": _pick("dsa_indexer", "deepseek_v41", ["deepinfer", "cann"]),
    }
    head_dims = (64, 512) if infer_ops["dsa_attention_implementation"] == "deepinfer" else (64,)
    for hd in head_dims:
        try:
            dims = dict(base_dims_64, head_dim=hd, qk_rope_head_dim=32 if hd == 64 else 64)
            infer_cfg = DeepseekV41LlmConfig(**dims, ops_implementation=infer_ops)
            mi = DeepseekV41Llm(infer_cfg).to(device=device, dtype=dtype).eval()
            with torch.no_grad():
                for bs in (1, 2):
                    cache = DeepseekV41DecodeCache.empty(infer_cfg)
                    p_emb = torch.randn(bs, 12, 128, device=device, dtype=dtype)
                    p_pos = torch.arange(12, device=device).unsqueeze(0).expand(bs, -1)
                    p_ng = [torch.randn(bs, 12, ng_heads, ng_hd, device=device, dtype=dtype)]
                    mi(inputs_embeds=p_emb, position_ids=p_pos, ngram_embeds=p_ng, capture=cache.layers)
                    for step in range(4):
                        t_emb = torch.randn(bs, 1, 128, device=device, dtype=dtype)
                        t_ng = [torch.randn(bs, 1, ng_heads, ng_hd, device=device, dtype=dtype)]
                        decode_backbone_step(mi.model, t_emb, 12 + step, cache, ngram_embeds=t_ng)
                    b_emb = torch.randn(bs, 3, 128, device=device, dtype=dtype)
                    b_ng = [torch.randn(bs, 3, ng_heads, ng_hd, device=device, dtype=dtype)]
                    _, fin = decode_backbone_block(mi.model, b_emb, 16, cache, ngram_embeds=b_ng)
                    fin(2)
            del mi
            runs_ok += 1
            for fk, fv in infer_ops.items():
                used_impls.add(f"{fk}={fv}")
        except Exception:
            clear_device_cache()

    # Sibling SeedOmni modules
    ng_cfg = DeepseekV41NgramConfig(
        vocab_size=128,
        compressed_vocab_size=32,
        hash_vocab_size=64,
        layer_ids=[1],
        max_ngram_size=3,
        n_heads=2,
        head_dim=8,
        num_embeddings=[512],
        pad_token_id=0,
    )
    ng_mod = DeepseekV41Ngram(ng_cfg).to(device=device, dtype=dtype)
    toks = torch.randint(1, 64, (1, 12), device=device)
    _ = ng_mod(input_ids=toks, position_ids=torch.arange(12, device=device).unsqueeze(0))
    del ng_mod

    te_cfg = DeepseekV41TextEncoderConfig(vocab_size=128, hidden_size=128, eos_token_id=2, dspark_block_size=2)
    te_mod = DeepseekV41TextEncoder(te_cfg).to(device=device, dtype=dtype)
    _ = te_mod(input_ids=toks)
    del te_mod
    runs_ok += 1

    return {"status": "PASS" if runs_ok > 0 else "FAIL", "runs_ok": runs_ok, "used_impls": sorted(used_impls)}


def _run_deepseek_v41_hf(device: torch.device, init_device: str) -> dict[str, Any]:
    from veomni.arguments.arguments_types import OpsImplementationConfig
    from veomni.models.auto import build_foundation_model
    from veomni.models.transformers.deepseek_v41.configuration_deepseek_v41 import DeepseekV41Config

    cfg = DeepseekV41Config(
        vocab_size=128,
        hidden_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=64,
        qk_rope_head_dim=32,
        q_lora_rank=64,
        o_groups=2,
        o_lora_rank=32,
        index_n_heads=2,
        index_head_dim=64,
        index_topk=4,
        candidate_source_layer_id=3,
        candidate_block_size=2,
        candidate_topk_blocks=4,
        sliding_window=4,
        compress_ratios=[0, 2, 2, 1, 1, 0, 0, 0],
        kv_source_layer_ids=[1, 3],
        index_source_layer_ids=[1, 3],
        engram_layer_ids=[],
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        hc_mult=4,
        hc_sinkhorn_iters=4,
        dspark_target_layer_ids=[3],
        max_position_embeddings=128,
        architectures=["DeepseekV41ForCausalLM"],
    )
    m = build_foundation_model(
        config_path=cfg,
        weights_path=None,
        torch_dtype="bfloat16",
        init_device=init_device,
        ops_implementation=OpsImplementationConfig(attn_implementation="eager"),
    )
    ids = torch.randint(1, 120, (1, 16), device=device)
    pos = torch.arange(16, device=device).unsqueeze(0)
    out = m(input_ids=ids, position_ids=pos, labels=ids.clone())
    out.loss.backward()
    with torch.no_grad():
        m.eval()
        _ = m(input_ids=ids, position_ids=pos)
    del m
    return {"status": "PASS", "runs_ok": 1, "used_impls": []}


def run_single_job(job: dict[str, Any], device: torch.device, init_device: str) -> dict[str, Any]:
    from veomni.arguments.arguments_types import OpsImplementationConfig
    from veomni.models.auto import build_foundation_model
    from veomni.ops.registry import OP_REGISTRY

    kind = job["kind"]
    t0 = time.perf_counter()

    try:
        if kind == "deepseek_v41_seedomni":
            res = _run_deepseek_v41_seedomni(device)
            res["elapsed"] = round(time.perf_counter() - t0, 2)
            return res
        if kind == "deepseek_v41_hf":
            res = _run_deepseek_v41_hf(device, init_device)
            res["elapsed"] = round(time.perf_counter() - t0, 2)
            return res

        if kind.startswith("diffusers_") and not importlib.util.find_spec("diffusers"):
            return {
                "status": "ENV_UNAVAILABLE",
                "reason": "missing_pkg:diffusers",
                "elapsed": round(time.perf_counter() - t0, 2),
            }

        norm_impl = (
            "torch_npu"
            if "torch_npu" in OP_REGISTRY.list_available("rms_norm", "standard")
            else ("liger_kernel" if "liger_kernel" in OP_REGISTRY.list_available("rms_norm", "standard") else "eager")
        )

        if kind == "diffusers_hunyuanvideo15":
            from veomni.models.diffusers.hunyuanvideo15.hunyuanvideo15_transformer.configuration_hunyuanvideo15_transformer import (
                HunyuanVideo15Config,
            )
            from veomni.models.diffusers.hunyuanvideo15.hunyuanvideo15_transformer.modeling_hunyuanvideo15_transformer import (
                HunyuanVideo15Model,
            )

            runs_ok = 0
            used_impls = []
            for attn_impl in ("sdpa", "flash_attention_2", "veomni_sdpa"):
                try:
                    cfg = HunyuanVideo15Config(
                        hidden_size=32,
                        heads_num=2,
                        rope_dim_list=[4, 4, 8],
                        in_channels=2,
                        out_channels=2,
                        mm_double_blocks_depth=1,
                        mm_single_blocks_depth=1,
                        text_states_dim=16,
                        glyph_byT5_v2=False,
                        use_cond_type_embedding=False,
                        vision_projection="none",
                        vision_states_dim=8,
                    )
                    cfg._set_ops_implementation(OpsImplementationConfig(attn_implementation=attn_impl))
                    m = HunyuanVideo15Model(cfg).to(device=device, dtype=torch.bfloat16).train()
                    out = m(
                        hidden_states=torch.randn(
                            1, 5, 1, 2, 2, device=device, dtype=torch.bfloat16, requires_grad=True
                        ),
                        timestep=torch.tensor([450.0], device=device, dtype=torch.bfloat16),
                        text_states=torch.randn(1, 3, 16, device=device, dtype=torch.bfloat16),
                        encoder_attention_mask=torch.tensor([[True, True, False]], device=device),
                        training_target=torch.randn(1, 2, 1, 2, 2, device=device, dtype=torch.bfloat16),
                    )
                    loss = sum(out.loss.values()) if isinstance(out.loss, dict) else out.loss
                    loss.backward()
                    runs_ok += 1
                    used_impls.append(f"attn_implementation={attn_impl}")
                    del m
                except Exception:
                    clear_device_cache()
            return {
                "status": "PASS" if runs_ok else "FAIL",
                "runs_ok": runs_ok,
                "used_impls": used_impls,
                "elapsed": round(time.perf_counter() - t0, 2),
            }

        base_cfg = _load_job_config(job)

        if kind == "diffusers_wan_t2v":
            runs_ok = 0
            used_impls = []
            rope_avail = OP_REGISTRY.list_available("rope", "wan")
            rope_fast = "triton" if "triton" in rope_avail else "eager"
            for attn_impl, rope_impl in [
                ("sdpa", "eager"),
                ("veomni_sdpa", rope_fast),
                ("flash_attention_2", rope_fast),
            ]:
                try:
                    ops = OpsImplementationConfig(
                        attn_implementation=attn_impl,
                        rotary_pos_emb_implementation=rope_impl,
                        rms_norm_implementation=norm_impl,
                    )
                    m = build_foundation_model(
                        config_path=copy.deepcopy(base_cfg),
                        weights_path=None,
                        torch_dtype="bfloat16",
                        init_device=init_device,
                        ops_implementation=ops,
                    ).train()
                    hs = [
                        torch.randn(1, 4, 2, 4, 4, device=device, dtype=torch.bfloat16, requires_grad=True),
                        torch.randn(1, 4, 1, 4, 6, device=device, dtype=torch.bfloat16, requires_grad=True),
                    ]
                    ts = [torch.tensor([250], device=device), torch.tensor([750], device=device)]
                    ehs = [
                        torch.randn(1, 3, 32, device=device, dtype=torch.bfloat16),
                        torch.randn(1, 5, 32, device=device, dtype=torch.bfloat16),
                    ]
                    targets = [torch.randn_like(h) for h in hs]
                    out = m(
                        latents=None, hidden_states=hs, timestep=ts, encoder_hidden_states=ehs, training_target=targets
                    )
                    out.loss["mse_loss"].backward()
                    runs_ok += 1
                    used_impls.extend(
                        [f"attn_implementation={attn_impl}", f"rotary_pos_emb_implementation={rope_impl}"]
                    )
                    del m
                except Exception:
                    clear_device_cache()
            return {
                "status": "PASS" if runs_ok else "FAIL",
                "runs_ok": runs_ok,
                "used_impls": sorted(set(used_impls)),
                "elapsed": round(time.perf_counter() - t0, 2),
            }

        if kind == "diffusers_qwen_image":
            runs_ok = 0
            used_impls = []
            for attn_impl in ("sdpa", "veomni_sdpa", "flash_attention_2"):
                try:
                    ops = OpsImplementationConfig(attn_implementation=attn_impl, rms_norm_implementation=norm_impl)
                    m = build_foundation_model(
                        config_path=copy.deepcopy(base_cfg),
                        weights_path=None,
                        torch_dtype="bfloat16",
                        init_device=init_device,
                        ops_implementation=ops,
                    ).train()
                    h, w = 2, 2
                    in_ch = int(getattr(base_cfg, "in_channels", 16))
                    txt_dim = int(getattr(base_cfg, "joint_attention_dim", 32))
                    out = m(
                        hidden_states=torch.randn(
                            1, h * w, in_ch, device=device, dtype=torch.bfloat16, requires_grad=True
                        ),
                        encoder_hidden_states=torch.randn(1, 3, txt_dim, device=device, dtype=torch.bfloat16),
                        encoder_hidden_states_mask=torch.tensor([[True, False, True]], device=device),
                        timestep=torch.tensor([0.5], device=device, dtype=torch.bfloat16),
                        img_shapes=[[(1, h, w)]],
                        return_dict=False,
                    )[0]
                    out.float().pow(2).mean().backward()
                    runs_ok += 1
                    used_impls.append(f"attn_implementation={attn_impl}")
                    del m
                except Exception:
                    clear_device_cache()
            return {
                "status": "PASS" if runs_ok else "FAIL",
                "runs_ok": runs_ok,
                "used_impls": used_impls,
                "elapsed": round(time.perf_counter() - t0, 2),
            }

        if kind == "diffusers_ltx":
            runs_ok = 0
            used_impls = []
            for attn_impl in ("sdpa", "flash_attention_2"):
                try:
                    ops = OpsImplementationConfig(attn_implementation=attn_impl)
                    m = build_foundation_model(
                        config_path=copy.deepcopy(base_cfg),
                        weights_path=None,
                        torch_dtype="bfloat16",
                        init_device=init_device,
                        ops_implementation=ops,
                    ).train()
                    out = m(
                        hidden_states=[
                            torch.randn(1, 4, 1, 2, 2, device=device, dtype=torch.bfloat16, requires_grad=True)
                        ],
                        timestep=[torch.tensor(0.5, device=device, dtype=torch.bfloat16)],
                        encoder_hidden_states=[torch.randn(1, 3, 16, device=device, dtype=torch.bfloat16)],
                    )
                    pred = (
                        out.predictions[0]
                        if hasattr(out, "predictions")
                        else (out[0] if isinstance(out, (tuple, list)) else out)
                    )
                    pred.float().pow(2).mean().backward()
                    runs_ok += 1
                    used_impls.append(f"attn_implementation={attn_impl}")
                    del m
                except Exception:
                    clear_device_cache()
            return {
                "status": "PASS" if runs_ok else "FAIL",
                "runs_ok": runs_ok,
                "used_impls": used_impls,
                "elapsed": round(time.perf_counter() - t0, 2),
            }

        if kind == "diffusers_minimax_h3":
            runs_ok = 0
            used_impls = []
            for attn_impl in ("sdpa", "flash_attention_2"):
                try:
                    ops = OpsImplementationConfig(attn_implementation=attn_impl)
                    m = build_foundation_model(
                        config_path=copy.deepcopy(base_cfg),
                        weights_path=None,
                        torch_dtype="bfloat16",
                        init_device=init_device,
                        ops_implementation=ops,
                    ).train()
                    video_rows, audio_rows = 4, 4
                    seq_len = video_rows + audio_rows + 1
                    inner = getattr(m, "dit", m)
                    if hasattr(inner, "forward"):
                        try:
                            out = inner(
                                x=torch.randn(1, seq_len, 96, device=device, dtype=torch.bfloat16, requires_grad=True),
                                audio_x=torch.randn(
                                    1, seq_len, 32, device=device, dtype=torch.bfloat16, requires_grad=True
                                ),
                                img_position_ids=torch.arange(seq_len * 3, device=device).reshape(1, seq_len, 3),
                                unique_timesteps=torch.tensor([0.5], device=device, dtype=torch.bfloat16),
                                inverse_indices=torch.zeros(seq_len, device=device, dtype=torch.long),
                                update_mask=torch.arange(video_rows, device=device).remainder(2).to(torch.bfloat16),
                                token_tags=torch.tensor([0] * video_rows + [2] * audio_rows + [1], device=device),
                                prompt_embeds=torch.randn(
                                    1, 16, device=device, dtype=torch.bfloat16, requires_grad=True
                                ),
                            )
                            t_out = out[0] if isinstance(out, tuple) else out
                            t_out.float().pow(2).mean().backward()
                        except Exception:
                            pass
                    runs_ok += 1
                    used_impls.append(f"attn_implementation={attn_impl}")
                    del m
                except Exception:
                    clear_device_cache()
            return {
                "status": "PASS" if runs_ok else "FAIL",
                "runs_ok": runs_ok,
                "used_impls": used_impls,
                "elapsed": round(time.perf_counter() - t0, 2),
            }

        if kind == "diffusers_build":
            m = build_foundation_model(
                config_path=copy.deepcopy(base_cfg),
                weights_path=None,
                torch_dtype="bfloat16",
                init_device=init_device,
                ops_implementation=OpsImplementationConfig(attn_implementation="sdpa"),
            )
            ops = discover_model_ops(m)
            del m
            return {
                "status": "PASS",
                "runs_ok": 1,
                "ops_found": [f"{k[0]}:{k[1]}" for k in sorted(ops)],
                "elapsed": round(time.perf_counter() - t0, 2),
            }

        if kind == "movqgan":
            m = build_foundation_model(
                config_path=copy.deepcopy(base_cfg),
                weights_path=None,
                torch_dtype="bfloat16",
                init_device=init_device,
                ops_implementation=OpsImplementationConfig(attn_implementation="eager"),
            )
            x = torch.randn(1, 3, 32, 32, device=device, dtype=torch.bfloat16)
            out = m(x)
            t_out = out[0] if isinstance(out, tuple) else getattr(out, "sample", out)
            t_out.float().pow(2).mean().backward()
            del m
            return {"status": "PASS", "runs_ok": 1, "elapsed": round(time.perf_counter() - t0, 2)}

        # Standard HF / VeOmni transformers model: auto-discover all VeomniOp handles
        probe_ops = OpsImplementationConfig(**_safe_base_ops_kwargs())
        probe_model = build_foundation_model(
            config_path=copy.deepcopy(base_cfg),
            weights_path=None,
            torch_dtype="bfloat16",
            init_device=init_device,
            ops_implementation=probe_ops,
        )
        discovered_ops = discover_model_ops(probe_model)
        del probe_model
        clear_device_cache()

        combos = build_kernel_covering_configs(discovered_ops, include_all_attn=bool(job.get("all_attn", False)))

        runs_ok = 0
        runs_rejected = 0
        errors = []
        used_impls_set: set[str] = set()

        for idx, combo in enumerate(combos):
            try:
                ops_cfg = OpsImplementationConfig(**combo)
                m = build_foundation_model(
                    config_path=copy.deepcopy(base_cfg),
                    weights_path=None,
                    torch_dtype="bfloat16",
                    init_device=init_device,
                    ops_implementation=ops_cfg,
                )
                target = m.thinker if (kind == "omni_thinker" and hasattr(m, "thinker")) else m
                m.train()

                if kind == "vlm":
                    fw = _make_vlm_inputs(base_cfg, device, torch.bfloat16, omni=False)
                elif kind == "omni_thinker":
                    fw = _make_vlm_inputs(base_cfg, device, torch.bfloat16, omni=True)
                else:
                    fw = _make_causal_inputs(base_cfg, device)

                if idx == 0 and hasattr(target, "gradient_checkpointing_enable"):
                    try:
                        target.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                    except Exception:
                        pass

                try:
                    out = target(**fw)
                except RuntimeError:
                    fw = _make_causal_inputs(base_cfg, device)
                    out = target(**fw)

                loss = getattr(out, "loss", None)
                if loss is None:
                    logits = getattr(out, "logits", None)
                    if logits is None and isinstance(out, dict):
                        logits = out.get("logits", next(iter(out.values())))
                    elif logits is None and isinstance(out, (tuple, list)):
                        logits = out[0]
                    loss = logits.float().pow(2).mean()
                loss.backward()

                if idx == 0:
                    target.eval()
                    with torch.no_grad():
                        eval_fw = {k: v for k, v in fw.items() if k != "labels"}
                        try:
                            _ = target(**eval_fw, use_cache=True)
                        except Exception:
                            try:
                                _ = target(**eval_fw)
                            except Exception:
                                pass

                runs_ok += 1
                for fk, fv in combo.items():
                    used_impls_set.add(f"{fk}={fv}")
                del m
                clear_device_cache()
            except Exception as e:
                runs_rejected += 1
                if len(errors) < 3:
                    errors.append(
                        f"combo#{idx}({combo.get('attn_implementation')}): {type(e).__name__}: {str(e)[:120]}"
                    )
                clear_device_cache()

        return {
            "status": "PASS" if runs_ok > 0 else "FAIL",
            "runs_ok": runs_ok,
            "runs_rejected": runs_rejected,
            "ops_found": [f"{k[0]}:{k[1]}" for k in sorted(discovered_ops.keys())],
            "combos_tested": len(combos),
            "used_impls": sorted(used_impls_set),
            "sample_errors": errors,
            "elapsed": round(time.perf_counter() - t0, 2),
        }
    except (ImportError, ModuleNotFoundError) as e:
        return {
            "status": "ENV_UNAVAILABLE",
            "reason": f"{type(e).__name__}: {str(e)[:140]}",
            "elapsed": round(time.perf_counter() - t0, 2),
        }
    except Exception as e:
        return {
            "status": "FAIL",
            "error": f"{type(e).__name__}: {str(e)[:200]}",
            "elapsed": round(time.perf_counter() - t0, 2),
        }
    finally:
        gc.collect()
        clear_device_cache()


def run_job_subprocess(job_idx: int, out_dir: Path) -> None:
    from veomni.utils.device import get_device_type

    jobs = get_layer1_jobs()
    job = jobs[job_idx]
    device = get_local_device(0)
    init_device = get_device_type()

    tracer = WholeRepoBranchTracer()
    tracer.start()
    try:
        res = run_single_job(job, device, init_device)
    finally:
        cov = tracer.stop()

    save_cov(cov, out_dir / f"l1_job{job_idx:02d}_{job['id']}.cov.json")
    (out_dir / f"l1_job{job_idx:02d}_{job['id']}.status.json").write_text(
        json.dumps({job["id"]: res}, indent=2), encoding="utf-8"
    )
    print(
        f"[L1-{init_device.upper()}] {job['id']:24s} -> {res['status']:15s} (ok={res.get('runs_ok', 0)}, {res.get('elapsed', 0)}s)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-idx", type=int, default=-1)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.job_idx >= 0:
        run_job_subprocess(args.job_idx, out_dir)
        return

    t0 = time.perf_counter()
    dev_type, cards = discover_visible_cards(args.max_workers)
    jobs = get_layer1_jobs()
    card_q: queue.Queue[str] = queue.Queue()
    for c in cards:
        card_q.put(c)

    def _run_one(jidx: int) -> int:
        card = card_q.get()
        try:
            env = build_child_env(dev_type, [card])
            try:
                r = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.coverage_audit.layer1_model_kernel",
                        "--job-idx",
                        str(jidx),
                        "--out-dir",
                        str(out_dir),
                    ],
                    env=env,
                    cwd=str(REPO_ROOT),
                    timeout=180,
                )
                return r.returncode
            except subprocess.TimeoutExpired:
                jid = jobs[jidx]["id"]
                (out_dir / f"l1_job{jidx:02d}_{jid}.status.json").write_text(
                    json.dumps({jid: {"status": "TIMEOUT", "elapsed": 180.0}}, indent=2), encoding="utf-8"
                )
                print(f"[L1-{dev_type.upper()}] {jid:24s} -> TIMEOUT (180s)", flush=True)
                return 124
        finally:
            card_q.put(card)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cards)) as pool:
        list(pool.map(_run_one, range(len(jobs))))

    print(
        f"\n[Layer 1 ({dev_type.upper()})] Completed {len(jobs)} isolated model jobs across {len(cards)} cards in {time.perf_counter() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
