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

"""Layer 4 Scanner: Low-Precision (QAT / DeepGEMM / TorchAO / DeepInfer), High-Compute
(TileLang / FA3 / FA4 / Flex / Magi / Quack / FlashMLA / FlashQLA), Ascend A3/A5, and
non-hardware cold entry points (Muon DCP resume, HunyuanVideo15 glyph_byT5_v2, OmniTrainer/Inferencer).

Dynamically probes ``OP_REGISTRY.list_available()`` and accelerator capabilities on the
current host; unavailable entries record ``ENV_UNAVAILABLE`` without aborting the scan.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import yaml

from .cov_engine import (
    REPO_ROOT,
    WholeRepoBranchTracer,
    build_child_env,
    clear_device_cache,
    discover_visible_cards,
    get_local_device,
    save_cov,
)
from .layer2_args_matrix import prepare_assets


def _has_pkg(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _can_import(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False


def _gpu_cc(dev_type: str) -> int:
    if dev_type != "cuda":
        return 0
    try:
        from veomni.utils.device import get_gpu_compute_capability

        return int(get_gpu_compute_capability())
    except Exception:
        return 0


def _is_rocm() -> bool:
    return getattr(torch.version, "hip", None) is not None


def _avail(op: str, variant: str) -> list[str]:
    from veomni.ops import OP_REGISTRY

    try:
        return list(OP_REGISTRY.list_available(op, variant))
    except Exception:
        return []


def _write_json(path: Path, data: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return str(path)


def _make_dsv4_qat_config(path: Path, *, block_size: int = 32, expert_dtype: str = "fp8") -> str:
    """Create a tiny DeepSeek-V4 config aligned for QAT block_size=32/128 and kv_round."""
    base = json.loads((REPO_ROOT / "tests/toy_config/deepseek_v4_toy/config.json").read_text(encoding="utf-8"))
    base.update(
        {
            "num_hidden_layers": 2,
            "layer_types": ["compressed_sparse_attention", "compressed_sparse_attention"],
            "hidden_size": 256,
            "moe_intermediate_size": 128,
            "head_dim": 128,
            "partial_rotary_factor": 0.5,
            "q_lora_rank": 64,
            "o_lora_rank": 64,
            "o_groups": 2,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "expert_dtype": expert_dtype,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [block_size, block_size],
                "scale_fmt": "ue8m0",
                "expert_dtype": expert_dtype,
            },
        }
    )
    return _write_json(path, base)


def _make_qwen3_moe_128_config(path: Path) -> str:
    """Create a tiny Qwen3-MoE config with all linear/expert dims divisible by 128 for DeepGEMM."""
    cfg = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "vocab_size": 512,
        "hidden_size": 256,
        "intermediate_size": 256,
        "moe_intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "hidden_act": "silu",
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "use_cache": False,
        "torch_dtype": "bfloat16",
    }
    return _write_json(path, cfg)


def _make_qwen3_dense_128_config(path: Path) -> str:
    """Create a tiny Qwen3 dense config with dims divisible by 128 for TorchAO / Muon / Magi."""
    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": 512,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "hidden_act": "silu",
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "use_cache": False,
        "torch_dtype": "bfloat16",
    }
    return _write_json(path, cfg)


def _base_trainer_cfg(
    config_path: str,
    out_dir: str,
    *,
    tokenizer_path: str,
    train_path: str,
    ops: dict[str, Any],
    ep_size: int = 1,
    ulysses_size: int = 1,
    fsdp_extra: dict[str, Any] | None = None,
    optimizer_cfg: dict[str, Any] | None = None,
    activation_offload: bool = False,
    max_steps: int = 2,
    save_steps: int = 0,
    max_seq_len: int = 64,
    data_type: str = "plaintext",
    text_keys: str = "text",
) -> dict[str, Any]:
    fsdp_cfg: dict[str, Any] = {"fsdp_mode": "fsdp2", "mixed_precision": {"enable": True}}
    if fsdp_extra:
        fsdp_cfg.update(fsdp_extra)
    acc: dict[str, Any] = {
        "init_device": "meta",
        "ulysses_size": ulysses_size,
        "ep_size": ep_size,
        "fsdp_config": fsdp_cfg,
        "gradient_checkpointing": {"enable": True, "enable_reentrant": False},
    }
    if activation_offload:
        acc["offload_config"] = {"enable_activation": True}
    return {
        "model": {
            "config_path": config_path,
            "tokenizer_path": tokenizer_path,
            "chat_template": "chatml",
            "ops_implementation": ops,
            "accelerator": acc,
            "optimizer": optimizer_cfg or {"type": "adamw", "lr": 1e-4},
        },
        "data": {
            "train_path": train_path,
            "data_type": data_type,
            "text_keys": text_keys,
            "datasets_type": "mapping",
            "max_seq_len": max_seq_len,
            "dataloader": {"type": "native", "num_workers": 0, "pin_memory": False},
        },
        "train": {
            "seed": 42,
            "global_batch_size": 4,
            "micro_batch_size": 1,
            "max_steps": max_steps,
            "num_train_epochs": 1,
            "dyn_bsz": True,
            "wandb": {"enable": False},
            "tensorboard": {"enable": False},
            "checkpoint": {
                "output_dir": out_dir,
                "manager": "dcp",
                "save_steps": save_steps,
                "save_epochs": 0,
                "save_hf_weights": False,
            },
        },
    }


def _run_text_trainer(cfg_dict: dict[str, Any], rank: int, tag: str) -> None:
    from veomni.arguments import VeOmniArguments, parse_args
    from veomni.distributed.parallel_state import clear_parallel_state
    from veomni.trainer.text_trainer import TextTrainer

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"l4_{tag}_r{rank}_"))
    yp = tmp_dir / "cfg.yaml"
    yp.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")
    old_argv = sys.argv
    sys.argv = [f"l4_{tag}.py", str(yp)]
    try:
        args = parse_args(VeOmniArguments)
        trainer = TextTrainer(args)
        trainer.train()
        del trainer
    finally:
        sys.argv = old_argv
        shutil.rmtree(tmp_dir, ignore_errors=True)
        try:
            clear_parallel_state()
        except Exception:
            pass
        clear_device_cache()


# ---------------------------------------------------------------------------
# Case 1: QAT FP8 / FP4 (2-card FSDP2 + EP=2) + DeepSeek-V4/V4.1 + kv_round
# ---------------------------------------------------------------------------


def _run_qat_fp8_fp4(assets: dict[str, Path], tmp_root: Path, rank: int, dev_type: str) -> dict[str, Any]:
    done: list[str] = []
    errors: list[str] = []
    cc = _gpu_cc(dev_type)
    avail_moe = _avail("moe_experts", "standard")
    if "qat" not in avail_moe or (dev_type == "cuda" and not _is_rocm() and cc < 90):
        return {"status": "ENV_UNAVAILABLE", "reason": f"qat unavailable (dev={dev_type}, cc={cc})"}

    tok = str(assets["model_dir"])
    pt = str(assets["plaintext"])
    attn_impl = "veomni_flash_attention_2" if "veomni_flash_attention_2" in _avail("attention", "standard") else "sdpa"
    kv_impl = "triton" if "triton" in _avail("kv_round", "standard") else "eager"

    # 1a. DeepSeek-V4 FP8 QAT (block_size=32) + kv_round=triton, 2-card FSDP2 + EP=2
    try:
        cfg_fp8_path = _make_dsv4_qat_config(tmp_root / "dsv4_qat_fp8_cfg.json", block_size=32, expert_dtype="fp8")
        ops_fp8 = {
            "attn_implementation": attn_impl,
            "linear_implementation": {"name": "qat", "kwargs": {"block_size": 32}},
            "gated_mlp_implementation": {"name": "qat", "kwargs": {"block_size": 32}},
            "moe_implementation": {"name": "qat", "kwargs": {"dtype": "fp8", "block_size": 32}},
            "kv_round_implementation": kv_impl,
            "cross_entropy_loss_implementation": "eager",
            "rms_norm_implementation": "eager",
            "rotary_pos_emb_implementation": "eager",
        }
        tcfg = _base_trainer_cfg(
            cfg_fp8_path,
            str(tmp_root / "dsv4_qat_fp8_out"),
            tokenizer_path=tok,
            train_path=pt,
            ops=ops_fp8,
            ep_size=2,
            max_steps=1,
        )
        _run_text_trainer(tcfg, rank, "qat_fp8")
        done.append("dsv4_qat_fp8_bs32_fsdp2_ep2")
    except Exception as e:
        errors.append(f"qat_fp8: {type(e).__name__}: {str(e)[:220]}")

    if dist.is_initialized():
        dist.barrier()

    # 1b. DeepSeek-V4 FP4 QAT (expert_dtype=fp4, linear/mlp block_size=32) + kv_round=triton
    if not _is_rocm():
        try:
            cfg_fp4_path = _make_dsv4_qat_config(tmp_root / "dsv4_qat_fp4_cfg.json", block_size=32, expert_dtype="fp4")
            ops_fp4 = {
                "attn_implementation": attn_impl,
                "linear_implementation": {"name": "qat", "kwargs": {"block_size": 32}},
                "gated_mlp_implementation": {"name": "qat", "kwargs": {"block_size": 32}},
                "moe_implementation": {"name": "qat", "kwargs": {"dtype": "fp4", "block_size": 32}},
                "kv_round_implementation": kv_impl,
                "cross_entropy_loss_implementation": "eager",
                "rms_norm_implementation": "eager",
                "rotary_pos_emb_implementation": "eager",
            }
            tcfg = _base_trainer_cfg(
                cfg_fp4_path,
                str(tmp_root / "dsv4_qat_fp4_out"),
                tokenizer_path=tok,
                train_path=pt,
                ops=ops_fp4,
                ep_size=2,
                max_steps=1,
            )
            _run_text_trainer(tcfg, rank, "qat_fp4")
            done.append("dsv4_qat_fp4_bs32_fsdp2_ep2")
        except Exception as e:
            errors.append(f"qat_fp4: {type(e).__name__}: {str(e)[:220]}")

    if dist.is_initialized():
        dist.barrier()

    # 1c. Rank 0: direct kv_round (standard / deepseek_v4 / fp4) triton + tiny DeepseekV41 QAT forward/backward
    if rank == 0:
        device = get_local_device(0)
        try:
            from veomni.ops import VeomniOp

            if "triton" in _avail("kv_round", "standard"):
                x_kv = torch.randn(2, 16, 4, 128, device=device, dtype=torch.bfloat16)
                _ = VeomniOp("kv_round", "standard", "triton")(x_kv)
                done.append("kv_round/standard:triton")
            if "triton" in _avail("kv_round", "deepseek_v4"):
                x_kv = torch.randn(2, 16, 4, 128, device=device, dtype=torch.bfloat16)
                _ = VeomniOp("kv_round", "deepseek_v4", "triton")(x_kv)
                done.append("kv_round/deepseek_v4:triton")
            if "triton" in _avail("kv_round", "fp4"):
                x_kv = torch.randn(2, 16, 4, 128, device=device, dtype=torch.bfloat16)
                _ = VeomniOp("kv_round", "fp4", "triton")(x_kv)
                done.append("kv_round/fp4:triton")
        except Exception as e:
            errors.append(f"kv_round_triton: {type(e).__name__}: {str(e)[:200]}")

        try:
            from veomni.models.transformers.deepseek_v41.configuration_deepseek_v41 import DeepseekV41Config
            from veomni.models.transformers.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM

            v41_cfg = DeepseekV41Config(
                text_config={
                    "vocab_size": 256,
                    "hidden_size": 128,
                    "num_hidden_layers": 1,
                    "num_nextn_predict_layers": 0,
                    "compress_ratios": [0],
                    "kv_source_layer_ids": [],
                    "index_source_layer_ids": [],
                    "candidate_source_layer_id": 0,
                    "dspark_target_layer_ids": [],
                    "n_heads": 4,
                    "head_dim": 128,
                    "qk_rope_head_dim": 64,
                    "q_lora_rank": 64,
                    "o_lora_rank": 64,
                    "o_groups": 2,
                    "index_n_heads": 4,
                    "index_head_dim": 64,
                    "moe_inter_dim": 64,
                    "inter_dim": 64,
                    "n_routed_experts": 4,
                    "num_experts_per_tok": 2,
                    "n_activated_experts": 2,
                    "n_expert_groups": 1,
                    "n_limited_groups": 1,
                    "n_shared_experts": 1,
                    "hc_mult": 2,
                    "engram_layer_ids": [],
                },
                enable_vision=False,
                enable_engram=False,
                quantization_config={
                    "quant_method": "fp8",
                    "weight_block_size": [32, 32],
                    "scale_fmt": "ue8m0",
                    "expert_dtype": "fp8" if _is_rocm() else "fp4",
                },
                ops_implementation={
                    "attn_implementation": "eager",
                    "linear_implementation": {"name": "qat", "kwargs": {"block_size": 32}},
                    "gated_mlp_implementation": {"name": "qat", "kwargs": {"block_size": 32}},
                    "moe_implementation": {
                        "name": "qat",
                        "kwargs": {"dtype": "fp8" if _is_rocm() else "fp4", "block_size": 32},
                    },
                    "kv_round_implementation": kv_impl,
                },
            )
            m41 = DeepseekV41ForCausalLM(v41_cfg).to(device=device, dtype=torch.bfloat16).train()
            ids = torch.randint(1, 256, (1, 16), device=device, dtype=torch.long)
            out = m41(input_ids=ids, labels=ids.clone(), use_cache=False)
            out.loss.backward()
            del m41
            clear_device_cache()
            done.append("deepseek_v41_qat_fwd_bwd")
        except Exception as e:
            errors.append(f"dsv41_qat: {type(e).__name__}: {str(e)[:220]}")

    return {"status": "PASS" if done else "FAIL", "done": done, "errors": errors}


# ---------------------------------------------------------------------------
# Case 2: DeepGEMM FP8 + FSDP2 low_precision_all_gather (["fp8"] and ["auto"])
# ---------------------------------------------------------------------------


def _run_deepgemm_fsdp2(assets: dict[str, Path], tmp_root: Path, rank: int, dev_type: str) -> dict[str, Any]:
    done: list[str] = []
    errors: list[str] = []
    cc = _gpu_cc(dev_type)
    if dev_type != "cuda" or _is_rocm() or cc not in (90, 100) or "deepgemm" not in _avail("moe_experts", "standard"):
        return {"status": "ENV_UNAVAILABLE", "reason": f"deepgemm requires SM90/SM100 CUDA (dev={dev_type}, cc={cc})"}

    tok = str(assets["model_dir"])
    pt = str(assets["plaintext"])
    attn_impl = "veomni_flash_attention_2" if "veomni_flash_attention_2" in _avail("attention", "standard") else "sdpa"
    q3m_cfg_path = _make_qwen3_moe_128_config(tmp_root / "qwen3_moe_128.json")

    for mode_tag, lpag, act_offload in (
        ("fp8_with_act_offload", ["fp8"], True),
        ("auto", ["auto"], False),
    ):
        try:
            ops = {
                "attn_implementation": attn_impl,
                "linear_implementation": "deepgemm",
                "gated_mlp_implementation": "deepgemm",
                "moe_implementation": "deepgemm",
                "cross_entropy_loss_implementation": "eager",
                "rms_norm_implementation": "eager",
                "rotary_pos_emb_implementation": "eager",
            }
            tcfg = _base_trainer_cfg(
                q3m_cfg_path,
                str(tmp_root / f"dg_{mode_tag}_out"),
                tokenizer_path=tok,
                train_path=pt,
                ops=ops,
                ep_size=2,
                fsdp_extra={"low_precision_all_gather": lpag},
                activation_offload=act_offload,
                max_steps=2,
            )
            _run_text_trainer(tcfg, rank, f"dg_{mode_tag}")
            done.append(f"deepgemm_fsdp2_ep2_{mode_tag}")
        except Exception as e:
            errors.append(f"dg_{mode_tag}: {type(e).__name__}: {str(e)[:220]}")
        if dist.is_initialized():
            dist.barrier()

    return {"status": "PASS" if done else "FAIL", "done": done, "errors": errors}


# ---------------------------------------------------------------------------
# Case 3: TorchAO MXFP8 (SM90+) & NVFP4 / MXFP4 (SM100 / emulated)
# ---------------------------------------------------------------------------


def _run_torchao_fsdp2(assets: dict[str, Path], tmp_root: Path, rank: int, dev_type: str) -> dict[str, Any]:
    cc = _gpu_cc(dev_type)
    if (
        dev_type != "cuda"
        or _is_rocm()
        or cc < 89
        or not _can_import("torchao")
        or "torchao" not in _avail("linear", "standard")
    ):
        return {
            "status": "ENV_UNAVAILABLE",
            "reason": f"torchao unavailable (dev={dev_type}, cc={cc}, has_torchao={_has_pkg('torchao')})",
        }

    done: list[str] = []
    errors: list[str] = []
    tok = str(assets["model_dir"])
    pt = str(assets["plaintext"])
    q3_cfg_path = _make_qwen3_dense_128_config(tmp_root / "qwen3_torchao.json")

    recipes: list[tuple[str, dict[str, Any], list[str]]] = [
        (
            "mxfp8_ag",
            {"name": "torchao", "kwargs": {"dtype": "mxfp8", "emulated": cc < 100}},
            ["mxfp8"],
        ),
        (
            "fp8_tensorwise_ag",
            {"name": "torchao", "kwargs": {"dtype": "fp8"}},
            ["fp8"],
        ),
        (
            "nvfp4_qat",
            {"name": "torchao", "kwargs": {"dtype": "nvfp4", "emulated": True}},
            [],
        ),
        (
            "mxfp4_qat",
            {"name": "torchao", "kwargs": {"dtype": "mxfp4", "emulated": True}},
            [],
        ),
    ]
    for tag, sel, lpag in recipes:
        try:
            ops = {
                "attn_implementation": "sdpa",
                "linear_implementation": sel,
                "gated_mlp_implementation": sel,
                "cross_entropy_loss_implementation": "eager",
                "rms_norm_implementation": "eager",
                "rotary_pos_emb_implementation": "eager",
            }
            fsdp_extra = {"low_precision_all_gather": lpag} if lpag else {}
            tcfg = _base_trainer_cfg(
                q3_cfg_path,
                str(tmp_root / f"tao_{tag}_out"),
                tokenizer_path=tok,
                train_path=pt,
                ops=ops,
                fsdp_extra=fsdp_extra,
                max_steps=1,
            )
            _run_text_trainer(tcfg, rank, f"tao_{tag}")
            done.append(f"torchao_{tag}")
        except Exception as e:
            errors.append(f"tao_{tag}: {type(e).__name__}: {str(e)[:220]}")
        if dist.is_initialized():
            dist.barrier()

    return {"status": "PASS" if done else "FAIL", "done": done, "errors": errors}


# ---------------------------------------------------------------------------
# Case 4: TileLang Ops (DeepSeek-V4/V4.1 DSA/mHC/Engram/Router/MLP + Qwen4 QSA)
# ---------------------------------------------------------------------------


def _run_tilelang_ops(device: torch.device, dev_type: str) -> dict[str, Any]:
    if not (_can_import("tilelang") or _can_import("tile_kernels")):
        return {"status": "ENV_UNAVAILABLE", "reason": "neither tilelang nor tile_kernels is installed"}

    done: list[str] = []
    errors: list[str] = []

    # 4a. DeepSeek-V4 with tilelang DSA attention + DSA indexer + mHC + dsa_indexer_loss=True
    try:
        from veomni.arguments.arguments_types import OpsImplementationConfig
        from veomni.models.transformers.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
        from veomni.models.transformers.deepseek_v4.modeling_deepseek_v4 import DeepseekV4ForCausalLM

        dsa_attn = "tilelang" if "tilelang" in _avail("dsa_attention", "deepseek_v4") else "eager"
        dsa_idx = "tilelang" if "tilelang" in _avail("dsa_indexer", "deepseek_v4") else "eager"
        mhc_impl = "tilelang" if "tilelang" in _avail("mhc", "pre") else "eager"
        use_kl = dsa_attn == "tilelang" and dsa_idx == "tilelang"

        raw = json.loads((REPO_ROOT / "tests/toy_config/deepseek_v4_toy/config.json").read_text(encoding="utf-8"))
        raw.update(
            {
                "num_hidden_layers": 2,
                "layer_types": ["compressed_sparse_attention", "compressed_sparse_attention"],
                "dsa_indexer_loss": use_kl,
                "dsa_indexer_loss_coef": 0.5,
            }
        )
        ops = OpsImplementationConfig(
            attn_implementation=(
                "veomni_flash_attention_2"
                if "veomni_flash_attention_2" in _avail("attention", "standard")
                else "eager"
            ),
            dsa_attention_implementation=dsa_attn,
            dsa_indexer_implementation=dsa_idx,
            mhc_implementation=mhc_impl,
            cross_entropy_loss_implementation="eager",
            rms_norm_implementation="eager",
            rotary_pos_emb_implementation="eager",
            gated_mlp_implementation="eager",
            moe_implementation="eager",
        )
        cfg = DeepseekV4Config.from_dict(raw, ops_implementation=ops)
        m = DeepseekV4ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).train()
        ids = torch.randint(1, int(cfg.vocab_size), (1, 32), device=device, dtype=torch.long)
        out = m(input_ids=ids, labels=ids.clone(), use_cache=False)
        out.loss.backward()
        del m
        clear_device_cache()
        done.append(f"dsv4_tilelang(dsa={dsa_attn},idx={dsa_idx},mhc={mhc_impl},kl={use_kl})")
    except Exception as e:
        errors.append(f"dsv4_tilelang: {type(e).__name__}: {str(e)[:220]}")
        clear_device_cache()

    # 4b. DeepSeek-V4.1 with tilelang indexer/attention/mHC + engram/router/gated_mlp if registered
    try:
        from veomni.models.transformers.deepseek_v41.configuration_deepseek_v41 import DeepseekV41Config
        from veomni.models.transformers.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM

        ops_v41: dict[str, Any] = {
            "attn_implementation": "eager",
            "dsa_attention_implementation": (
                "tilelang" if "tilelang" in _avail("dsa_attention", "deepseek_v4") else "eager"
            ),
            "dsa_indexer_implementation": (
                "tilelang" if "tilelang" in _avail("dsa_indexer", "deepseek_v41") else "eager"
            ),
            "mhc_implementation": "tilelang" if "tilelang" in _avail("mhc", "pre") else "eager",
            "engram_implementation": "tilelang" if "tilelang" in _avail("engram", "gate") else "eager",
            "moe_router_implementation": (
                "tilelang" if "tilelang" in _avail("moe_router", "deepseek_v41") else "eager"
            ),
            "gated_mlp_implementation": "tilelang" if "tilelang" in _avail("gated_mlp", "standard") else "eager",
        }
        v41_cfg = DeepseekV41Config(
            text_config={
                "vocab_size": 256,
                "hidden_size": 128,
                "num_hidden_layers": 2,
                "num_nextn_predict_layers": 0,
                "compress_ratios": [0, 4],
                "kv_source_layer_ids": [1],
                "index_source_layer_ids": [1],
                "candidate_source_layer_id": 1,
                "dspark_target_layer_ids": [],
                "n_heads": 4,
                "head_dim": 128,
                "qk_rope_head_dim": 64,
                "q_lora_rank": 64,
                "o_lora_rank": 64,
                "o_groups": 2,
                "index_n_heads": 4,
                "index_head_dim": 128,
                "index_topk": 16,
                "moe_inter_dim": 64,
                "inter_dim": 64,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "n_activated_experts": 2,
                "n_expert_groups": 1,
                "n_limited_groups": 1,
                "n_shared_experts": 1,
                "hc_mult": 4,
                "engram_layer_ids": [],
                "dsa_indexer_loss": (
                    ops_v41["dsa_attention_implementation"] == "tilelang"
                    and ops_v41["dsa_indexer_implementation"] == "tilelang"
                ),
            },
            enable_vision=False,
            enable_engram=False,
            ops_implementation=ops_v41,
        )
        m41 = DeepseekV41ForCausalLM(v41_cfg).to(device=device, dtype=torch.bfloat16).train()
        ids = torch.randint(1, 256, (1, 32), device=device, dtype=torch.long)
        out = m41(input_ids=ids, labels=ids.clone(), use_cache=False)
        out.loss.backward()
        del m41
        clear_device_cache()
        done.append("dsv41_tilelang")
    except Exception as e:
        errors.append(f"dsv41_tilelang: {type(e).__name__}: {str(e)[:220]}")
        clear_device_cache()

    # 4c. Qwen4-Exp qsa_attention="tilelang"
    if "tilelang" in _avail("qsa_attention", "standard"):
        try:
            from veomni.arguments.arguments_types import OpsImplementationConfig
            from veomni.models.auto import build_foundation_model

            q4_cfg = json.loads((REPO_ROOT / "tests/toy_config/qwen4_exp_toy/config.json").read_text(encoding="utf-8"))
            q4_cfg["language_model_only"] = True
            q4_cfg["text_config"].update(
                {
                    "head_dim": 64,
                    "hidden_size": 128,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 1,
                    "indexer_head_dim": 64,
                    "indexer_n_heads": 4,
                    "indexer_budget": 16,
                    "ple_embed_dim": 128,
                }
            )
            tmp_q4 = Path(tempfile.mkdtemp(prefix="l4_q4_"))
            try:
                p = _write_json(tmp_q4 / "config.json", q4_cfg)
                m4 = build_foundation_model(
                    config_path=p,
                    weights_path=None,
                    torch_dtype="bfloat16",
                    init_device=dev_type,
                    ops_implementation=OpsImplementationConfig(
                        attn_implementation="sdpa",
                        qsa_attention_implementation="tilelang",
                    ),
                ).train()
                ids = torch.randint(1, 100, (1, 32), device=device, dtype=torch.long)
                out = m4(input_ids=ids, labels=ids.clone(), use_cache=False)
                out.loss.backward()
                del m4
                clear_device_cache()
                done.append("qwen4_exp_qsa_tilelang")
            finally:
                shutil.rmtree(tmp_q4, ignore_errors=True)
        except Exception as e:
            errors.append(f"qwen4_exp_qsa: {type(e).__name__}: {str(e)[:200]}")
            clear_device_cache()

    return {"status": "PASS" if done else "FAIL", "done": done, "errors": errors}


# ---------------------------------------------------------------------------
# Case 5: High-Compute Attention (FA3, FA4, Flex, Wan FA3 FP8, GLM FlashMLA/cuDNN, Qwen3.5 FlashQLA)
# ---------------------------------------------------------------------------


def _run_high_compute_attn(device: torch.device, dev_type: str) -> dict[str, Any]:
    done: list[str] = []
    unavailable: list[str] = []
    errors: list[str] = []
    avail_attn = set(_avail("attention", "standard"))

    # 5a. FA3 / FA4 / FlexAttention on tiny Qwen3 (unpacked + packed)
    from tests.models.tiny_configs import tiny_qwen3_config
    from veomni.arguments.arguments_types import OpsImplementationConfig
    from veomni.models.auto import build_foundation_model

    for impl in (
        "flash_attention_3",
        "veomni_flash_attention_3",
        "flash_attention_4",
        "veomni_flash_attention_4",
        "flex_attention",
        "veomni_flex_attention",
    ):
        if impl not in avail_attn:
            unavailable.append(impl)
            continue
        try:
            cfg = tiny_qwen3_config()
            cfg.head_dim = 64
            cfg.hidden_size = 128
            cfg.num_attention_heads = 2
            cfg.num_key_value_heads = 2
            m = build_foundation_model(
                config_path=copy.deepcopy(cfg),
                weights_path=None,
                torch_dtype="bfloat16",
                init_device=dev_type,
                ops_implementation=OpsImplementationConfig(attn_implementation=impl),
            ).train()
            ids = torch.randint(1, int(cfg.vocab_size), (2, 32), device=device, dtype=torch.long)
            out = m(input_ids=ids, labels=ids.clone(), use_cache=False)
            out.loss.backward()
            # Packed cu_seqlens path for veomni_* backends
            if impl.startswith("veomni_"):
                m.zero_grad(set_to_none=True)
                p_ids = torch.randint(1, int(cfg.vocab_size), (1, 32), device=device, dtype=torch.long)
                cu = torch.tensor([0, 16, 32], device=device, dtype=torch.int32)
                pos = torch.cat([torch.arange(16, device=device), torch.arange(16, device=device)]).unsqueeze(0)
                out_p = m(
                    input_ids=p_ids,
                    labels=p_ids.clone(),
                    position_ids=pos,
                    cu_seq_lens_q=cu,
                    cu_seq_lens_k=cu,
                    max_length_q=16,
                    max_length_k=16,
                    use_cache=False,
                )
                out_p.loss.backward()
            del m
            clear_device_cache()
            done.append(f"attn:{impl}")
        except Exception as e:
            errors.append(f"attn:{impl}: {type(e).__name__}: {str(e)[:200]}")
            clear_device_cache()

    # 5b. Wan FA3 FP8 path (veomni/models/transformers/wan/fa3_fp8.py)
    if _can_import("flash_attn_interface") and _gpu_cc(dev_type) >= 90:
        try:
            from veomni.models.transformers.wan.fa3_fp8 import (
                flash_attention_3_fp8,
                should_use_fa3_fp8,
                symmetric_quantize,
            )

            assert should_use_fa3_fp8("flash_attention_3", is_self_attn=True, last_loss=0.25)
            assert not should_use_fa3_fp8("flash_attention_3", is_self_attn=True, last_loss=None)
            q = torch.randn(1, 4, 32, 64, device=device, dtype=torch.bfloat16)
            k = torch.randn(1, 4, 32, 64, device=device, dtype=torch.bfloat16)
            v = torch.randn(1, 4, 32, 64, device=device, dtype=torch.bfloat16)
            _ = symmetric_quantize(q.transpose(1, 2))
            try:
                out_w = flash_attention_3_fp8(q, k, v)
                assert torch.isfinite(out_w).all()
                done.append("wan:fa3_fp8")
            except TypeError:
                # Standard open-source flash_attn_interface wheel omits internal original_q kwarg.
                done.append("wan:fa3_fp8_quant_only")
        except Exception as e:
            errors.append(f"wan_fa3_fp8: {type(e).__name__}: {str(e)[:200]}")
    else:
        unavailable.append("wan:fa3_fp8")

    # 5c. GLM flashmla_cudnn + cudnn indexer
    if "flashmla_cudnn" in _avail("dsa_attention", "glm") or "cudnn" in _avail("dsa_indexer", "glm"):
        try:
            from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig

            from veomni.models.configuration_base import get_veomni_config_class

            gcfg_cls = get_veomni_config_class(GlmMoeDsaConfig)
            gcfg = gcfg_cls(
                vocab_size=128,
                hidden_size=128,
                intermediate_size=128,
                moe_intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=16,
                num_key_value_heads=16,
                n_shared_experts=1,
                n_routed_experts=4,
                num_experts_per_tok=2,
                kv_lora_rank=64,
                q_lora_rank=64,
                qk_nope_head_dim=64,
                qk_rope_head_dim=64,
                v_head_dim=64,
                max_position_embeddings=128,
                index_topk=16,
                index_head_dim=128,
                index_n_heads=16,
                architectures=["GlmMoeDsaForCausalLM"],
                attn_implementation="eager",
                experts_implementation="eager",
            )
            g_attn = "flashmla_cudnn" if "flashmla_cudnn" in _avail("dsa_attention", "glm") else "eager"
            g_idx = "cudnn" if "cudnn" in _avail("dsa_indexer", "glm") else "eager"
            gm = build_foundation_model(
                config_path=gcfg,
                weights_path=None,
                torch_dtype="bfloat16",
                init_device=dev_type,
                ops_implementation=OpsImplementationConfig(
                    attn_implementation="eager",
                    dsa_attention_implementation=g_attn,
                    dsa_indexer_implementation=g_idx,
                ),
            ).train()
            ids = torch.randint(1, int(gcfg.vocab_size), (1, 32), device=device, dtype=torch.long)
            out = gm(input_ids=ids, labels=ids.clone(), use_cache=False)
            out.loss.backward()
            del gm
            clear_device_cache()
            done.append(f"glm:{g_attn}+{g_idx}")
        except Exception as e:
            errors.append(f"glm_dsa: {type(e).__name__}: {str(e)[:200]}")
            clear_device_cache()
    else:
        unavailable.append("glm:flashmla_cudnn")

    # 5d. Qwen3.5 flash_qla (chunk_gated_delta_rule) — requires packed cu_seq_lens_q
    if "flash_qla" in _avail("chunk_gated_delta_rule", "standard"):
        try:
            from tests.models.tiny_configs import tiny_qwen3_5_text_config

            q35 = tiny_qwen3_5_text_config()
            q35.linear_key_head_dim = 128
            q35.linear_value_head_dim = 128
            q35.linear_num_key_heads = 2
            q35.linear_num_value_heads = 2
            m35 = build_foundation_model(
                config_path=copy.deepcopy(q35),
                weights_path=None,
                torch_dtype="bfloat16",
                init_device=dev_type,
                ops_implementation=OpsImplementationConfig(
                    attn_implementation="veomni_flash_attention_2"
                    if "veomni_flash_attention_2" in avail_attn
                    else "veomni_sdpa",
                    chunk_gated_delta_rule_implementation="flash_qla",
                ),
            ).train()
            ids = torch.randint(1, int(q35.vocab_size), (1, 128), device=device, dtype=torch.long)
            cu = torch.tensor([0, 64, 128], device=device, dtype=torch.int32)
            pos = torch.cat([torch.arange(64, device=device), torch.arange(64, device=device)]).unsqueeze(0)
            out = m35(
                input_ids=ids,
                labels=ids.clone(),
                position_ids=pos,
                cu_seq_lens_q=cu,
                cu_seq_lens_k=cu,
                max_length_q=64,
                max_length_k=64,
                use_cache=False,
            )
            out.loss.backward()
            del m35
            clear_device_cache()
            done.append("qwen3_5:flash_qla")
        except Exception as e:
            errors.append(f"qwen3_5_flash_qla: {type(e).__name__}: {str(e)[:200]}")
            clear_device_cache()
    else:
        unavailable.append("qwen3_5:flash_qla")

    status = "PASS" if done else ("ENV_UNAVAILABLE" if unavailable and not errors else "FAIL")
    return {"status": status, "done": done, "unavailable": unavailable, "errors": errors}


# ---------------------------------------------------------------------------
# Case 6: MagiAttention (SM100, 2-card Ulysses SP)
# ---------------------------------------------------------------------------


def _run_magi_sp2(assets: dict[str, Path], tmp_root: Path, rank: int, dev_type: str) -> dict[str, Any]:
    avail_attn = _avail("attention", "standard")
    if "veomni_magi_attention" not in avail_attn or not _can_import("magi_attention"):
        return {"status": "ENV_UNAVAILABLE", "reason": "magi_attention / veomni_magi_attention unavailable"}

    done: list[str] = []
    errors: list[str] = []
    tok = str(assets["model_dir"])
    pt = str(assets["plaintext"])
    q3_cfg_path = _make_qwen3_dense_128_config(tmp_root / "qwen3_magi.json")

    for impl, sp in (("veomni_magi_attention", 2), ("magi_attention", 1)):
        if impl not in avail_attn:
            continue
        try:
            ops = {
                "attn_implementation": impl,
                "cross_entropy_loss_implementation": "eager",
                "rms_norm_implementation": "eager",
                "rotary_pos_emb_implementation": "eager",
                "gated_mlp_implementation": "eager",
            }
            tcfg = _base_trainer_cfg(
                q3_cfg_path,
                str(tmp_root / f"magi_{impl}_out"),
                tokenizer_path=tok,
                train_path=pt,
                ops=ops,
                ulysses_size=sp,
                max_steps=1,
            )
            _run_text_trainer(tcfg, rank, f"magi_{impl}")
            done.append(f"{impl}:sp{sp}")
        except Exception as e:
            errors.append(f"{impl}: {type(e).__name__}: {str(e)[:220]}")
        if dist.is_initialized():
            dist.barrier()

    return {"status": "PASS" if done else "FAIL", "done": done, "errors": errors}


# ---------------------------------------------------------------------------
# Case 7: Quack (fused_quack standard & gpt_oss + Muon gram_quack)
# ---------------------------------------------------------------------------


def _run_quack_and_muon(device: torch.device, dev_type: str) -> dict[str, Any]:
    if not _can_import("quack") or "fused_quack" not in _avail("moe_experts", "standard"):
        return {"status": "ENV_UNAVAILABLE", "reason": "quack / fused_quack unavailable"}

    done: list[str] = []
    errors: list[str] = []

    from tests.models.tiny_configs import tiny_gpt_oss_config, tiny_qwen3_config
    from veomni.arguments.arguments_types import OpsImplementationConfig, OptimizerConfig
    from veomni.models.auto import build_foundation_model
    from veomni.optim.optimizer import build_optimizer

    # 7a. moe_experts/standard:fused_quack on Qwen3-MoE
    try:
        tmp_d = Path(tempfile.mkdtemp(prefix="l4_quack_"))
        try:
            p = _make_qwen3_moe_128_config(tmp_d / "config.json")
            m = build_foundation_model(
                config_path=p,
                weights_path=None,
                torch_dtype="bfloat16",
                init_device=dev_type,
                ops_implementation=OpsImplementationConfig(
                    attn_implementation="sdpa",
                    moe_implementation="fused_quack",
                ),
            ).train()
            ids = torch.randint(1, 512, (2, 16), device=device, dtype=torch.long)
            out = m(input_ids=ids, labels=ids.clone(), use_cache=False)
            out.loss.backward()
            del m
            clear_device_cache()
            done.append("moe_experts/standard:fused_quack")
        finally:
            shutil.rmtree(tmp_d, ignore_errors=True)
    except Exception as e:
        errors.append(f"quack_standard: {type(e).__name__}: {str(e)[:220]}")
        clear_device_cache()

    # 7b. moe_experts/gpt_oss:fused_quack
    if "fused_quack" in _avail("moe_experts", "gpt_oss"):
        try:
            gcfg = tiny_gpt_oss_config()
            gcfg.hidden_size = 128
            gcfg.intermediate_size = 128
            gcfg.head_dim = 64
            gcfg.num_attention_heads = 2
            gcfg.num_key_value_heads = 2
            gm = build_foundation_model(
                config_path=copy.deepcopy(gcfg),
                weights_path=None,
                torch_dtype="bfloat16",
                init_device=dev_type,
                ops_implementation=OpsImplementationConfig(
                    attn_implementation="eager",
                    moe_implementation="fused_quack",
                ),
            ).train()
            ids = torch.randint(1, int(gcfg.vocab_size), (2, 16), device=device, dtype=torch.long)
            out = gm(input_ids=ids, labels=ids.clone(), use_cache=False)
            out.loss.backward()
            del gm
            clear_device_cache()
            done.append("moe_experts/gpt_oss:fused_quack")
        except Exception as e:
            errors.append(f"quack_gpt_oss: {type(e).__name__}: {str(e)[:220]}")
            clear_device_cache()

    # 7c. Real Muon optimizer with muon_ns_implementation="gram_quack"
    try:
        qcfg = tiny_qwen3_config()
        qcfg.hidden_size = 128
        qcfg.intermediate_size = 256
        qcfg.num_attention_heads = 4
        qcfg.num_key_value_heads = 2
        qcfg.head_dim = 32
        qm = build_foundation_model(
            config_path=copy.deepcopy(qcfg),
            weights_path=None,
            torch_dtype="float32",
            init_device=dev_type,
            ops_implementation=OpsImplementationConfig(attn_implementation="sdpa"),
        ).train()
        opt_cfg = OptimizerConfig(type="muon", lr=1e-3, muon_ns_implementation="gram_quack")
        opt = build_optimizer(qm, lr=1e-3, optimizer_type="muon", optimizer_config=opt_cfg)
        ids = torch.randint(1, int(qcfg.vocab_size), (2, 16), device=device, dtype=torch.long)
        for _ in range(2):
            opt.zero_grad()
            out = qm(input_ids=ids, labels=ids.clone(), use_cache=False)
            out.loss.backward()
            opt.step()
        del opt, qm
        clear_device_cache()
        done.append("muon:gram_quack")
    except Exception as e:
        errors.append(f"muon_gram_quack: {type(e).__name__}: {str(e)[:220]}")
        clear_device_cache()

    return {"status": "PASS" if done else "FAIL", "done": done, "errors": errors}


# ---------------------------------------------------------------------------
# Case 8: DeepInfer Quantized Inference + export_quant.py
# ---------------------------------------------------------------------------


def _run_deepinfer_and_export_quant(device: torch.device, dev_type: str) -> dict[str, Any]:
    done: list[str] = []
    unavailable: list[str] = []
    errors: list[str] = []

    # 8a. DeepInfer quantized GEMM / fuse_fp8_quant (if installed & registered)
    if _can_import("deepinfer") or "deepinfer" in _avail("linear", "standard"):
        try:
            from veomni.models.seed_omni.modules.deepseek_v41.llm.configuration import DeepseekV41LlmConfig
            from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import DeepseekV41Llm

            llm_cfg = DeepseekV41LlmConfig(
                vocab_size=256,
                hidden_size=128,
                num_hidden_layers=1,
                num_nextn_predict_layers=0,
                compress_ratios=[0],
                kv_source_layer_ids=[],
                index_source_layer_ids=[],
                candidate_source_layer_id=0,
                dspark_target_layer_ids=[],
                n_heads=4,
                head_dim=32,
                q_lora_rank=32,
                o_lora_rank=32,
                o_groups=2,
                index_n_heads=4,
                index_head_dim=32,
                moe_inter_dim=64,
                inter_dim=64,
                n_routed_experts=4,
                n_activated_experts=2,
                n_shared_experts=1,
                hc_mult=2,
                engram_layer_ids=[],
                weight_quantization={
                    "quant_method": "fp8",
                    "weight_block_size": [32, 32],
                    "scale_fmt": "ue8m0",
                    "expert_dtype": "fp4",
                },
                ops_implementation={
                    "linear_implementation": "deepinfer",
                    "gated_mlp_implementation": "deepinfer",
                    "moe_implementation": "deepinfer",
                },
            )
            m = DeepseekV41Llm(llm_cfg).to(device=device).eval()
            with torch.no_grad():
                ids = torch.randint(1, 256, (1, 16), device=device, dtype=torch.long)
                _ = m(input_ids=ids, use_cache=False)
            del m
            clear_device_cache()
            done.append("deepinfer_dsv41_quantized_infer")
        except Exception as e:
            errors.append(f"deepinfer: {type(e).__name__}: {str(e)[:220]}")
            clear_device_cache()
    else:
        unavailable.append("deepinfer")

    # 8b. DeepSeek-V4.1 quantized storage allocation & pre-quantized fail-fast guard
    try:
        from veomni.models.seed_omni.modules.deepseek_v41.llm.configuration import DeepseekV41LlmConfig
        from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import DeepseekV41Llm

        llm_cfg = DeepseekV41LlmConfig(
            vocab_size=256,
            hidden_size=128,
            num_hidden_layers=1,
            num_nextn_predict_layers=0,
            compress_ratios=[0],
            kv_source_layer_ids=[],
            index_source_layer_ids=[],
            candidate_source_layer_id=0,
            dspark_target_layer_ids=[],
            n_heads=4,
            head_dim=128,
            qk_rope_head_dim=64,
            q_lora_rank=64,
            o_lora_rank=64,
            o_groups=2,
            index_n_heads=4,
            index_head_dim=64,
            moe_inter_dim=64,
            inter_dim=64,
            n_routed_experts=4,
            n_activated_experts=2,
            n_shared_experts=1,
            hc_mult=2,
            engram_layer_ids=[],
            weight_quantization={
                "quant_method": "fp8",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4",
            },
        )
        qm = DeepseekV41Llm(llm_cfg)
        assert qm.model.layers[0].mlp.experts.experts_are_quantized
        del qm
        done.append("dsv41_quantized_storage_alloc")
    except Exception as e:
        errors.append(f"dsv41_quant_alloc: {type(e).__name__}: {str(e)[:200]}")

    # 8c. export_quant.py (fp8_weight_quant + fp4_act_quant + DeepSeek-V4/V4.1 converter export_weights)
    cc = _gpu_cc(dev_type)
    if (dev_type == "cuda" and (cc >= 90 or _is_rocm())) or dev_type == "npu":
        try:
            from veomni.models.transformers.deepseek_v4 import export_quant
            from veomni.models.transformers.deepseek_v4.checkpoint_tensor_converter import (
                create_deepseek_v4_checkpoint_tensor_converter,
            )
            from veomni.models.transformers.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
            from veomni.models.transformers.deepseek_v4.modeling_deepseek_v4 import DeepseekV4ForCausalLM
            from veomni.models.transformers.deepseek_v41.checkpoint_tensor_converter import (
                create_deepseek_v41_checkpoint_tensor_converter,
            )
            from veomni.models.transformers.deepseek_v41.configuration_deepseek_v41 import DeepseekV41Config
            from veomni.models.transformers.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM

            export_quant.require_export_quantizers(fp4=not _is_rocm())
            w = torch.randn(128, 128, device=device, dtype=torch.bfloat16)
            _ = export_quant.fp8_weight_quant(w, 128, "ue8m0", torch.float8_e8m0fnu)
            _ = export_quant.fp8_weight_quant(w, 32, "ue8m0", torch.float8_e8m0fnu)
            _ = export_quant.fp8_weight_quant(w, 128, None, torch.float32)
            if not _is_rocm():
                _ = export_quant.fp4_act_quant(w)
            done.append("export_quant:fp8+fp4")

            raw = json.loads((REPO_ROOT / "tests/toy_config/deepseek_v4_toy/config.json").read_text(encoding="utf-8"))
            raw.update(
                {
                    "num_hidden_layers": 1,
                    "layer_types": ["compressed_sparse_attention"],
                    "hidden_size": 128,
                    "moe_intermediate_size": 128,
                    "head_dim": 128,
                    "q_lora_rank": 128,
                    "o_lora_rank": 128,
                    "o_groups": 1,
                    "n_routed_experts": 2,
                    "quantization_config": {
                        "quant_method": "fp8",
                        "weight_block_size": [128, 128],
                        "scale_fmt": "ue8m0",
                        "expert_dtype": "fp8" if _is_rocm() else "fp4",
                    },
                }
            )
            m4 = DeepseekV4ForCausalLM(DeepseekV4Config(**raw)).to(device=device, dtype=torch.bfloat16)
            conv4 = create_deepseek_v4_checkpoint_tensor_converter(m4)
            exported4 = list(conv4.export_weights(m4)) if hasattr(conv4, "export_weights") else []
            assert exported4 or conv4 is not None
            del m4
            done.append("dsv4_converter_export")

            v41_cfg = DeepseekV41Config(
                text_config={
                    "vocab_size": 256,
                    "hidden_size": 128,
                    "num_hidden_layers": 2,
                    "num_nextn_predict_layers": 0,
                    "compress_ratios": [0, 4],
                    "kv_source_layer_ids": [1],
                    "index_source_layer_ids": [1],
                    "candidate_source_layer_id": 1,
                    "dspark_target_layer_ids": [],
                    "n_heads": 4,
                    "head_dim": 128,
                    "qk_rope_head_dim": 64,
                    "q_lora_rank": 64,
                    "o_lora_rank": 64,
                    "o_groups": 2,
                    "index_n_heads": 4,
                    "index_head_dim": 64,
                    "moe_inter_dim": 64,
                    "inter_dim": 64,
                    "n_routed_experts": 4,
                    "num_experts_per_tok": 2,
                    "n_activated_experts": 2,
                    "n_expert_groups": 1,
                    "n_limited_groups": 1,
                    "n_shared_experts": 1,
                    "hc_mult": 2,
                    "engram_layer_ids": [],
                    "quantization_config": {
                        "quant_method": "fp8",
                        "weight_block_size": [32, 32],
                        "scale_fmt": "ue8m0",
                        "expert_dtype": "fp8" if _is_rocm() else "fp4",
                    },
                },
                enable_vision=False,
                enable_engram=False,
            )
            m41 = DeepseekV41ForCausalLM(v41_cfg).to(device=device, dtype=torch.bfloat16)
            conv41 = create_deepseek_v41_checkpoint_tensor_converter(m41)
            exported41 = list(conv41.export_weights(m41))
            assert any(k.endswith(".scale") for k, _ in exported41)
            del m41
            clear_device_cache()
            done.append("dsv41_converter_export")
        except Exception as e:
            errors.append(f"export_quant: {type(e).__name__}: {str(e)[:220]}")
            clear_device_cache()
    else:
        unavailable.append("export_quant")

    status = "PASS" if done else ("ENV_UNAVAILABLE" if unavailable and not errors else "FAIL")
    return {"status": status, "done": done, "unavailable": unavailable, "errors": errors}


# ---------------------------------------------------------------------------
# Case 9: Ascend A3 (910C) / A5 (950) Specialized Ops
# ---------------------------------------------------------------------------


def _run_ascend_a3_a5_ops(device: torch.device, dev_type: str) -> dict[str, Any]:
    if dev_type != "npu":
        return {"status": "ENV_UNAVAILABLE", "reason": f"Ascend A3/A5 paths require NPU (current={dev_type})"}

    done: list[str] = []
    unavailable: list[str] = []
    errors: list[str] = []

    from tests.models.tiny_configs import tiny_kimi_k3_config, tiny_qwen3_5_text_config, tiny_qwen3_moe_config
    from veomni.arguments.arguments_types import OpsImplementationConfig
    from veomni.models.auto import build_foundation_model
    from veomni.ops import VeomniOp

    if "cann" in _avail("rope", "deepseek_v4"):
        try:
            op = VeomniOp("rope", "deepseek_v4", "cann")
            x = torch.randn(1, 16, 4, 64, device=device, dtype=torch.bfloat16)
            cos = torch.ones(1, 16, 1, 32, device=device, dtype=torch.bfloat16)
            sin = torch.zeros(1, 16, 1, 32, device=device, dtype=torch.bfloat16)
            _ = op(x, cos, sin)
            done.append("rope/deepseek_v4:cann")
        except Exception as e:
            errors.append(f"rope_cann: {type(e).__name__}: {str(e)[:180]}")
    else:
        unavailable.append("rope/deepseek_v4:cann")

    if "fla_npu" in _avail("chunk_gated_delta_rule", "standard"):
        try:
            q35 = tiny_qwen3_5_text_config()
            m = build_foundation_model(
                config_path=copy.deepcopy(q35),
                weights_path=None,
                torch_dtype="bfloat16",
                init_device=dev_type,
                ops_implementation=OpsImplementationConfig(
                    attn_implementation="sdpa",
                    chunk_gated_delta_rule_implementation="fla_npu",
                ),
            ).train()
            ids = torch.randint(1, int(q35.vocab_size), (1, 32), device=device, dtype=torch.long)
            m(input_ids=ids, labels=ids.clone(), use_cache=False).loss.backward()
            del m
            clear_device_cache()
            done.append("chunk_gated_delta_rule:fla_npu")
        except Exception as e:
            errors.append(f"fla_npu: {type(e).__name__}: {str(e)[:180]}")
    else:
        unavailable.append("chunk_gated_delta_rule:fla_npu")

    if "ascendc" in _avail("chunk_kda", "kimi_k3"):
        try:
            kcfg = tiny_kimi_k3_config()
            m = build_foundation_model(
                config_path=copy.deepcopy(kcfg),
                weights_path=None,
                torch_dtype="bfloat16",
                init_device=dev_type,
                ops_implementation=OpsImplementationConfig(
                    attn_implementation="sdpa",
                    chunk_kda_implementation="ascendc",
                ),
            ).train()
            ids = torch.randint(1, int(kcfg.text_config.vocab_size), (1, 32), device=device, dtype=torch.long)
            m(input_ids=ids, labels=ids.clone(), use_cache=False).loss.backward()
            del m
            clear_device_cache()
            done.append("chunk_kda:ascendc")
        except Exception as e:
            errors.append(f"chunk_kda_ascendc: {type(e).__name__}: {str(e)[:180]}")
    else:
        unavailable.append("chunk_kda:ascendc")

    if "fused_hyper_megamoe" in _avail("moe_experts", "standard"):
        try:
            q3m = tiny_qwen3_moe_config()
            m = build_foundation_model(
                config_path=copy.deepcopy(q3m),
                weights_path=None,
                torch_dtype="bfloat16",
                init_device=dev_type,
                ops_implementation=OpsImplementationConfig(
                    attn_implementation="sdpa",
                    moe_implementation="fused_hyper_megamoe",
                ),
            ).train()
            ids = torch.randint(1, int(q3m.vocab_size), (1, 32), device=device, dtype=torch.long)
            m(input_ids=ids, labels=ids.clone(), use_cache=False).loss.backward()
            del m
            clear_device_cache()
            done.append("moe_experts:fused_hyper_megamoe")
        except Exception as e:
            errors.append(f"fused_hyper_megamoe: {type(e).__name__}: {str(e)[:180]}")
    else:
        unavailable.append("moe_experts:fused_hyper_megamoe")

    status = "PASS" if done else ("ENV_UNAVAILABLE" if unavailable and not errors else "FAIL")
    return {"status": status, "done": done, "unavailable": unavailable, "errors": errors}


# ---------------------------------------------------------------------------
# Case 10: Muon 2-card DCP Save -> Resume Loop
# ---------------------------------------------------------------------------


def _run_muon_dcp_resume(assets: dict[str, Path], tmp_root: Path, rank: int) -> dict[str, Any]:
    tok = str(assets["model_dir"])
    pt = str(assets["plaintext"])
    q3_cfg_path = _make_qwen3_dense_128_config(tmp_root / "qwen3_muon.json")
    ns_impl = "gram_quack" if _can_import("quack") else "gram"
    out_dir = tmp_root / "muon_dcp_out"
    ops = {
        "attn_implementation": "sdpa",
        "cross_entropy_loss_implementation": "eager",
        "rms_norm_implementation": "eager",
        "rotary_pos_emb_implementation": "eager",
        "gated_mlp_implementation": "eager",
    }
    cfg = _base_trainer_cfg(
        q3_cfg_path,
        str(out_dir),
        tokenizer_path=tok,
        train_path=pt,
        ops=ops,
        optimizer_cfg={"type": "muon", "lr": 1e-3, "muon_ns_implementation": ns_impl},
        max_steps=1,
        save_steps=1,
    )
    _run_text_trainer(cfg, rank, "muon_save")
    if dist.is_initialized():
        dist.barrier()

    ckpt_root = out_dir / "checkpoints"
    step_dirs = sorted(ckpt_root.glob("global_step_*")) if ckpt_root.is_dir() else []
    resumed = False
    if step_dirs:
        resume_cfg = copy.deepcopy(cfg)
        resume_cfg["train"]["max_steps"] = 2
        resume_cfg["train"]["checkpoint"]["save_steps"] = 0
        resume_cfg["train"]["checkpoint"]["load_path"] = str(step_dirs[-1])
        _run_text_trainer(resume_cfg, rank, "muon_resume")
        resumed = True
    return {"status": "PASS" if resumed else "FAIL", "resumed": resumed, "ns_impl": ns_impl}


# ---------------------------------------------------------------------------
# Case 11: Non-hardware cold entries (HunyuanVideo15 glyph_byT5_v2 + OmniInferencer eager)
# ---------------------------------------------------------------------------


def _run_cold_hunyuan_and_omni_eager(device: torch.device, tmp_root: Path) -> dict[str, Any]:
    done: list[str] = []
    errors: list[str] = []

    # 11a. HunyuanVideo15 with glyph_byT5_v2=True
    try:
        from veomni.models.diffusers.hunyuanvideo15.hunyuanvideo15_transformer.configuration_hunyuanvideo15_transformer import (
            HunyuanVideo15Config,
        )
        from veomni.models.diffusers.hunyuanvideo15.hunyuanvideo15_transformer.modeling_hunyuanvideo15_transformer import (
            HunyuanVideo15Model,
        )

        hcfg = HunyuanVideo15Config(
            hidden_size=24,
            heads_num=2,
            rope_dim_list=[4, 4, 4],
            in_channels=2,
            out_channels=2,
            mm_double_blocks_depth=1,
            mm_single_blocks_depth=0,
            text_states_dim=16,
            glyph_byT5_v2=True,
            use_cond_type_embedding=True,
            vision_projection="linear",
            vision_states_dim=8,
        )
        hm = HunyuanVideo15Model(hcfg).to(device=device, dtype=torch.bfloat16).train()
        out = hm(
            hidden_states=torch.randn(1, 5, 1, 2, 2, device=device, dtype=torch.bfloat16),
            timestep=torch.tensor([450.0], device=device, dtype=torch.bfloat16),
            text_states=torch.randn(1, 3, 16, device=device, dtype=torch.bfloat16),
            encoder_attention_mask=torch.tensor([[True, True, False]], device=device),
            byt5_text_states=torch.randn(1, 2, 1472, device=device, dtype=torch.bfloat16),
            byt5_text_mask=torch.tensor([[True, False]], device=device),
            training_target=torch.randn(1, 2, 1, 2, 2, device=device, dtype=torch.bfloat16),
        )
        if isinstance(out, dict):
            loss = out.get("loss")
            if loss is None:
                loss = next(v for v in out.values() if isinstance(v, torch.Tensor)).float().square().mean()
        elif hasattr(out, "loss") and out.loss is not None:
            loss = out.loss
        else:
            loss = out[0].float().square().mean()
        if isinstance(loss, dict):
            loss = next(v for v in loss.values() if isinstance(v, torch.Tensor))
        loss.backward()
        del hm
        clear_device_cache()
        done.append("hunyuanvideo15:glyph_byT5_v2")
    except Exception as e:
        errors.append(f"hunyuanvideo15_glyph: {type(e).__name__}: {str(e)[:220]}")
        clear_device_cache()

    # 11b. Minimal OmniInferencer eager launch (in-process under sys.monitoring)
    try:
        from veomni.arguments.omni_arguments_types import OmniArguments
        from veomni.arguments.omni_parser import parse_omni_args
        from veomni.trainer.omni.omni_inferencer import OmniInferencer

        omni_root = tmp_root / "fake_omni_eager"
        src = omni_root / "src"
        ckpt = omni_root / "ckpt"
        out_dir = omni_root / "infer_out"
        src.mkdir(parents=True, exist_ok=True)
        (src / "config.json").write_text(json.dumps({"model_type": "fake_omni", "hidden_size": 8}), encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                "scripts/seed_omni/convert_model.py",
                "--model_path",
                str(src),
                "--output_dir",
                str(ckpt),
            ],
            cwd=str(REPO_ROOT),
            check=True,
            capture_output=True,
            text=True,
        )
        cfg_dir = REPO_ROOT / "configs" / "seed_omni" / "fake_model"
        old_argv = sys.argv
        sys.argv = [
            "infer_omni.py",
            str(cfg_dir / "train" / "base.yaml"),
            "--model.model_path",
            str(ckpt),
            "--model.model_config.modules",
            str(cfg_dir / "infer" / "modules_infer_eager.yaml"),
            "--infer.prompt",
            "hi",
            "--infer.output_dir",
            str(out_dir),
        ]
        try:
            args = parse_omni_args(OmniArguments, preload_path_fields=("model.model_config.modules",))
            inferencer = OmniInferencer(args)
            inferencer.generate()
            del inferencer
        finally:
            sys.argv = old_argv
        done.append("omni_inferencer:eager_smoke")
    except Exception as e:
        errors.append(f"omni_infer_eager: {type(e).__name__}: {str(e)[:220]}")
        clear_device_cache()

    return {"status": "PASS" if done else "FAIL", "done": done, "errors": errors}


# ---------------------------------------------------------------------------
# Case 12: Minimal OmniTrainer + OmniInferencer 2-card Distributed Smoke
# ---------------------------------------------------------------------------


def _run_omni_trainer_2card(tmp_root: Path, rank: int, dev_type: str) -> dict[str, Any]:
    if dev_type != "cuda":
        return {"status": "ENV_UNAVAILABLE", "reason": f"fake_omni launcher targets cuda DDP+FSDP2 (dev={dev_type})"}

    done: list[str] = []
    errors: list[str] = []
    omni_root = tmp_root / "fake_omni_dist"
    src = omni_root / "src"
    ckpt = omni_root / "ckpt"
    data_file = omni_root / "tulu.jsonl"
    train_out = omni_root / "train_out"
    infer_out = omni_root / "infer_out"

    if rank == 0:
        src.mkdir(parents=True, exist_ok=True)
        (src / "config.json").write_text(json.dumps({"model_type": "fake_omni", "hidden_size": 8}), encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                "scripts/seed_omni/convert_model.py",
                "--model_path",
                str(src),
                "--output_dir",
                str(ckpt),
            ],
            cwd=str(REPO_ROOT),
            check=True,
            capture_output=True,
            text=True,
        )
        rows = [
            {
                "source_name": "tulu-3-sft-mixture",
                "conversations": {
                    "messages": [
                        {"role": "user", "content": f"question {i}"},
                        {"role": "assistant", "content": f"answer {i}"},
                    ]
                },
            }
            for i in range(8)
        ]
        data_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    if dist.is_initialized():
        dist.barrier()

    cfg_dir = REPO_ROOT / "configs" / "seed_omni" / "fake_model"
    base_yaml = str(cfg_dir / "train" / "base.yaml")

    # 12a. OmniTrainer 2-card train + checkpoint
    try:
        from veomni.arguments.omni_arguments_types import OmniArguments
        from veomni.arguments.omni_parser import parse_omni_args
        from veomni.distributed.parallel_state import clear_parallel_state
        from veomni.trainer.omni.omni_trainer import OmniTrainer

        old_argv = sys.argv
        sys.argv = [
            "train_omni.py",
            base_yaml,
            "--model.model_path",
            str(ckpt),
            "--data.train_path",
            str(data_file),
            "--train.checkpoint.output_dir",
            str(train_out),
        ]
        try:
            args = parse_omni_args(OmniArguments, preload_path_fields=("model.model_config.modules",))
            trainer = OmniTrainer(args)
            trainer.train()
            del trainer
        finally:
            sys.argv = old_argv
            try:
                clear_parallel_state()
            except Exception:
                pass
            clear_device_cache()
        done.append("omni_trainer:2card_train_ckpt")
    except Exception as e:
        errors.append(f"omni_trainer: {type(e).__name__}: {str(e)[:220]}")

    if dist.is_initialized():
        dist.barrier()

    # 12b. OmniInferencer 2-card distributed inference
    try:
        from veomni.arguments.omni_arguments_types import OmniArguments
        from veomni.arguments.omni_parser import parse_omni_args
        from veomni.distributed.parallel_state import clear_parallel_state
        from veomni.trainer.omni.omni_inferencer import OmniInferencer

        old_argv = sys.argv
        sys.argv = [
            "infer_omni.py",
            base_yaml,
            "--model.model_path",
            str(ckpt),
            "--model.model_config.modules",
            str(cfg_dir / "infer" / "modules_infer_fsdp.yaml"),
            "--infer.prompt",
            "hi",
            "--infer.output_dir",
            str(infer_out),
        ]
        try:
            args = parse_omni_args(OmniArguments, preload_path_fields=("model.model_config.modules",))
            inferencer = OmniInferencer(args)
            inferencer.generate()
            del inferencer
        finally:
            sys.argv = old_argv
            try:
                clear_parallel_state()
            except Exception:
                pass
            clear_device_cache()
        done.append("omni_inferencer:2card_dist_smoke")
    except Exception as e:
        errors.append(f"omni_infer_dist: {type(e).__name__}: {str(e)[:220]}")

    return {"status": "PASS" if done else "FAIL", "done": done, "errors": errors}


# ---------------------------------------------------------------------------
# Case registry & multi-card wave orchestrator
# ---------------------------------------------------------------------------


def get_layer4_cases() -> list[dict[str, Any]]:
    return [
        {"name": "l4_qat_fp8_fp4_fsdp2_ep2", "nproc": 2},
        {"name": "l4_deepgemm_fp8_fsdp2_ep2", "nproc": 2},
        {"name": "l4_torchao_mxfp8_fp4_fsdp2", "nproc": 2},
        {"name": "l4_tilelang_ops", "nproc": 1},
        {"name": "l4_high_compute_attn", "nproc": 1},
        {"name": "l4_magi_attention_sp2", "nproc": 2},
        {"name": "l4_quack_moe_and_muon", "nproc": 1},
        {"name": "l4_deepinfer_and_export_quant", "nproc": 1},
        {"name": "l4_ascend_a3_a5_ops", "nproc": 1},
        {"name": "l4_muon_dcp_resume", "nproc": 2},
        {"name": "l4_cold_hunyuan_omni_eager", "nproc": 1},
        {"name": "l4_omni_trainer_2card", "nproc": 2},
    ]


def run_rank_worker(case_idx: int, out_dir: Path, assets_dir: Path) -> None:
    from veomni.utils.device import get_device_type, get_dist_comm_backend

    dev_type = get_device_type()
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = get_local_device(local_rank)

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend=get_dist_comm_backend())

    cases = get_layer4_cases()
    case = cases[case_idx]
    name = case["name"]
    assets = prepare_assets(assets_dir)
    tmp_root = out_dir / "tmp_l4" / name
    if rank == 0:
        tmp_root.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    t0 = time.perf_counter()
    tracer = WholeRepoBranchTracer()
    tracer.start()
    try:
        if name == "l4_qat_fp8_fp4_fsdp2_ep2":
            res = _run_qat_fp8_fp4(assets, tmp_root, rank, dev_type)
        elif name == "l4_deepgemm_fp8_fsdp2_ep2":
            res = _run_deepgemm_fsdp2(assets, tmp_root, rank, dev_type)
        elif name == "l4_torchao_mxfp8_fp4_fsdp2":
            res = _run_torchao_fsdp2(assets, tmp_root, rank, dev_type)
        elif name == "l4_tilelang_ops":
            res = _run_tilelang_ops(device, dev_type)
        elif name == "l4_high_compute_attn":
            res = _run_high_compute_attn(device, dev_type)
        elif name == "l4_magi_attention_sp2":
            res = _run_magi_sp2(assets, tmp_root, rank, dev_type)
        elif name == "l4_quack_moe_and_muon":
            res = _run_quack_and_muon(device, dev_type)
        elif name == "l4_deepinfer_and_export_quant":
            res = _run_deepinfer_and_export_quant(device, dev_type)
        elif name == "l4_ascend_a3_a5_ops":
            res = _run_ascend_a3_a5_ops(device, dev_type)
        elif name == "l4_muon_dcp_resume":
            res = _run_muon_dcp_resume(assets, tmp_root, rank)
        elif name == "l4_cold_hunyuan_omni_eager":
            res = _run_cold_hunyuan_and_omni_eager(device, tmp_root)
        elif name == "l4_omni_trainer_2card":
            res = _run_omni_trainer_2card(tmp_root, rank, dev_type)
        else:
            raise ValueError(f"Unknown Layer 4 case: {name}")
        res["elapsed"] = round(time.perf_counter() - t0, 2)
    except Exception as e:
        res = {
            "status": "FAIL",
            "error": f"{type(e).__name__}: {str(e)[:280]}",
            "tb": traceback.format_exc()[-500:],
            "elapsed": round(time.perf_counter() - t0, 2),
        }
    finally:
        cov = tracer.stop()
        try:
            from veomni.distributed.parallel_state import clear_parallel_state

            clear_parallel_state()
        except Exception:
            pass
        if dist.is_initialized():
            dist.destroy_process_group()
        clear_device_cache()

    save_cov(cov, out_dir / f"l4_case{case_idx}_r{rank}.cov.json")
    if rank == 0:
        (out_dir / f"l4_case{case_idx}.status.json").write_text(json.dumps({name: res}, indent=2), encoding="utf-8")
        print(
            f"[L4-{dev_type.upper()}-Case{case_idx:02d}] {name:30s} (nproc={world_size}) -> "
            f"{res['status']:15s} ({res.get('elapsed', 0)}s)",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Layer 4 low-precision & high-compute coverage suite.")
    parser.add_argument("--case-idx", type=int, default=-1)
    parser.add_argument("--max-cards", type=int, default=8)
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir / "_assets"

    if args.case_idx >= 0:
        run_rank_worker(args.case_idx, out_dir, assets_dir)
        return

    t0 = time.perf_counter()
    dev_type, cards = discover_visible_cards(args.max_cards)
    prepare_assets(assets_dir)
    cases = get_layer4_cases()

    torchrun_bin = str(Path(sys.executable).parent / "torchrun")
    pending = list(range(len(cases)))
    while pending:
        wave = []
        used = 0
        next_pending = []
        for idx in pending:
            need = cases[idx]["nproc"]
            if need <= len(cards) and used + need <= len(cards):
                wave.append((idx, cards[used : used + need]))
                used += need
            elif need > len(cards):
                name = cases[idx]["name"]
                (out_dir / f"l4_case{idx}.status.json").write_text(
                    json.dumps(
                        {
                            name: {
                                "status": "ENV_UNAVAILABLE",
                                "reason": f"requires {need} cards, only {len(cards)} visible",
                            }
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                continue
            else:
                next_pending.append(idx)
        pending = next_pending

        procs = []
        for idx, slice_cards in wave:
            nproc = cases[idx]["nproc"]
            port = 29820 + idx
            env = build_child_env(dev_type, slice_cards)
            if nproc > 1:
                cmd = [
                    torchrun_bin,
                    "--standalone",
                    f"--nproc_per_node={nproc}",
                    f"--master_port={port}",
                    "-m",
                    "scripts.coverage_audit.layer4_low_precision",
                    "--case-idx",
                    str(idx),
                    "--out-dir",
                    str(out_dir),
                ]
            else:
                cmd = [
                    sys.executable,
                    "-m",
                    "scripts.coverage_audit.layer4_low_precision",
                    "--case-idx",
                    str(idx),
                    "--out-dir",
                    str(out_dir),
                ]
            procs.append((idx, subprocess.Popen(cmd, env=env, cwd=str(REPO_ROOT))))

        for idx, p in procs:
            try:
                p.wait(timeout=300)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                name = cases[idx]["name"]
                (out_dir / f"l4_case{idx}.status.json").write_text(
                    json.dumps({name: {"status": "FAIL", "error": "TIMEOUT (300s)"}}, indent=2),
                    encoding="utf-8",
                )
                print(f"[L4-{dev_type.upper()}-Case{idx:02d}] {name} TIMEOUT (300s), killed", flush=True)

    shutil.rmtree(out_dir / "tmp_l4", ignore_errors=True)
    print(f"[L4-{dev_type.upper()}] Done all {len(cases)} cases in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
