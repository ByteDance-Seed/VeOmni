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

"""Layer 3 Scanner: Multi-Card Distributed Topologies (Ulysses SP, CP, EP, 4-Card Hybrid, Extra-Parallel),
LoRA (dense/MoE indep/MoE shared/rsLoRA/adapter reload), DCP Resume, VLMTrainer, QAT (on NPU / SM90+), and Iterable Dataset.
"""

from __future__ import annotations

import argparse
import copy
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


def _base_dist_cfg(
    config_path: str,
    out_dir: str,
    *,
    tokenizer_path: str,
    train_path: str,
    data_type: str = "conversation",
    text_keys: str = "messages",
    datasets_type: str = "mapping",
    attn_impl: str = "veomni_flash_attention_2",
    moe_impl: str = "eager",
    ulysses_size: int = 1,
    cp_size: int = 1,
    ep_size: int = 1,
    global_bsz: int = 4,
    micro_bsz: int = 1,
    max_steps: int = 2,
    max_seq_len: int = 64,
    save_steps: int = 0,
    hf_save_steps: int = 0,
    save_hf_weights: bool = False,
    eval_path: str | None = None,
    eval_steps: int = 0,
    lora_config: dict | None = None,
    extra_ops: dict | None = None,
) -> dict[str, Any]:
    ops: dict[str, Any] = {
        "attn_implementation": attn_impl,
        "moe_implementation": moe_impl,
        "cross_entropy_loss_implementation": "eager",
        "rms_norm_implementation": "eager",
        "gated_mlp_implementation": "eager",
        "rotary_pos_emb_implementation": "eager",
    }
    if extra_ops:
        ops.update(extra_ops)

    model_blk: dict[str, Any] = {
        "config_path": config_path,
        "tokenizer_path": tokenizer_path,
        "chat_template": "chatml",
        "ops_implementation": ops,
        "accelerator": {
            "init_device": "meta",
            "ulysses_size": ulysses_size,
            "cp_size": cp_size,
            "ep_size": ep_size,
            "fsdp_config": {"fsdp_mode": "fsdp2", "mixed_precision": {"enable": True}},
            "gradient_checkpointing": {"enable": True, "enable_reentrant": False},
        },
        "optimizer": {"type": "adamw", "lr": 1e-4},
    }
    if lora_config is not None:
        model_blk["lora_config"] = lora_config

    data_blk: dict[str, Any] = {
        "train_path": train_path,
        "data_type": data_type,
        "text_keys": text_keys,
        "datasets_type": datasets_type,
        "max_seq_len": max_seq_len,
        "dataloader": {"type": "native", "num_workers": 0, "pin_memory": False},
    }
    if eval_path is not None:
        data_blk["eval_path"] = eval_path

    train_blk: dict[str, Any] = {
        "seed": 42,
        "global_batch_size": global_bsz,
        "micro_batch_size": micro_bsz,
        "max_steps": max_steps,
        "num_train_epochs": 1,
        "dyn_bsz": True,
        "wandb": {"enable": False},
        "tensorboard": {"enable": False},
        "checkpoint": {
            "output_dir": out_dir,
            "manager": "dcp",
            "save_steps": save_steps,
            "hf_save_steps": hf_save_steps,
            "save_epochs": 0,
            "save_hf_weights": save_hf_weights,
        },
    }
    if eval_steps > 0:
        train_blk["eval_steps"] = eval_steps

    return {"model": model_blk, "data": data_blk, "train": train_blk}


def _prepare_extra_datasets(assets: dict[str, Path]) -> tuple[Path, Path]:
    base_dir = assets["plaintext"].parent
    cp_jsonl = base_dir / "cp_long.jsonl"
    if not cp_jsonl.is_file():
        lines = [json.dumps({"text": " ".join(f"tok{8 + (i * 7 + j) % 200}" for j in range(100))}) for i in range(16)]
        cp_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

    vlm_jsonl = base_dir / "vlm_dummy.jsonl"
    if not vlm_jsonl.is_file():
        lines = []
        for i in range(16):
            ids = [10 + (i * 5 + j) % 180 for j in range(24)]
            lines.append(json.dumps({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": ids}))
        vlm_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cp_jsonl, vlm_jsonl


def get_layer3_cases(assets: dict[str, Path], tmp_root: Path, dev_type: str) -> list[dict[str, Any]]:
    from veomni.ops.registry import OP_REGISTRY

    qwen3_toy = str(REPO_ROOT / "tests/toy_config/qwen3_toy/config.json")
    qwen3_moe_toy = str(REPO_ROOT / "tests/toy_config/qwen3_moe_toy/config.json")
    qwen3_vl_moe_toy = str(REPO_ROOT / "tests/toy_config/qwen3vlmoe_toy/config.json")
    dsv4_toy = str(REPO_ROOT / "tests/toy_config/deepseek_v4_toy/config.json")
    tiny_q3 = str(assets["model_dir"])
    conv_jsonl = str(assets["conversation"])
    pt_jsonl = str(assets["plaintext"])
    cp_jsonl, vlm_jsonl = _prepare_extra_datasets(assets)

    avail_moe = OP_REGISTRY.list_available("moe_experts", "standard")
    moe_fast = (
        "fused_npu" if "fused_npu" in avail_moe else ("fused_triton" if "fused_triton" in avail_moe else "eager")
    )
    avail_lbl = OP_REGISTRY.list_available("load_balancing_loss", "standard")
    lbl_fast = "triton" if "triton" in avail_lbl else "eager"
    avail_attn = set(OP_REGISTRY.list_available("attention", "standard"))
    dsa_fast = "cann" if "cann" in OP_REGISTRY.list_available("dsa_attention", "deepseek_v4") else "eager"
    dsa_idx_fast = "cann" if "cann" in OP_REGISTRY.list_available("dsa_indexer", "deepseek_v4") else "eager"

    cases: list[dict[str, Any]] = [
        {
            "name": "l3_ulysses2_fa2",
            "nproc": 2,
            "kind": "text",
            "cfg": _base_dist_cfg(
                qwen3_toy,
                str(tmp_root / "u2_fa2"),
                tokenizer_path=tiny_q3,
                train_path=conv_jsonl,
                attn_impl="veomni_flash_attention_2",
                ulysses_size=2,
            ),
        },
        {
            "name": "l3_ulysses2_sdpa",
            "nproc": 2,
            "kind": "text",
            "cfg": _base_dist_cfg(
                qwen3_toy,
                str(tmp_root / "u2_sdpa"),
                tokenizer_path=tiny_q3,
                train_path=conv_jsonl,
                attn_impl="veomni_sdpa",
                ulysses_size=2,
            ),
        },
        {
            "name": "l3_ep2_moe_fast",
            "nproc": 2,
            "kind": "text",
            "cfg": _base_dist_cfg(
                qwen3_moe_toy,
                str(tmp_root / "ep2_moe"),
                tokenizer_path=tiny_q3,
                train_path=conv_jsonl,
                attn_impl="flash_attention_2",
                moe_impl=moe_fast,
                ep_size=2,
                extra_ops={"load_balancing_loss_implementation": lbl_fast},
            ),
        },
        {
            "name": "l3_cp2_dsv4",
            "nproc": 2,
            "kind": "text",
            "cfg": _base_dist_cfg(
                dsv4_toy,
                str(tmp_root / "cp2_dsv4"),
                tokenizer_path=tiny_q3,
                train_path=str(cp_jsonl),
                data_type="plaintext",
                text_keys="text",
                attn_impl="eager",
                moe_impl="eager",
                cp_size=2,
                max_seq_len=128,
                extra_ops={
                    "dsa_attention_implementation": dsa_fast,
                    "dsa_indexer_implementation": dsa_idx_fast,
                    "kv_round_implementation": "none",
                },
            ),
        },
        {
            "name": "l3_4card_sp2_ep2",
            "nproc": 4,
            "kind": "text",
            "cfg": _base_dist_cfg(
                qwen3_moe_toy,
                str(tmp_root / "sp2_ep2"),
                tokenizer_path=tiny_q3,
                train_path=conv_jsonl,
                attn_impl="veomni_flash_attention_2",
                moe_impl=moe_fast,
                ulysses_size=2,
                ep_size=2,
            ),
        },
        {
            "name": "l3_lora_moe_indep_ep2_resume",
            "nproc": 2,
            "kind": "text_save_resume",
            "cfg": _base_dist_cfg(
                qwen3_moe_toy,
                str(tmp_root / "lora_indep"),
                tokenizer_path=tiny_q3,
                train_path=conv_jsonl,
                attn_impl="flash_attention_2",
                moe_impl=moe_fast if "fused_triton" in avail_moe else "eager",
                ep_size=2,
                max_steps=2,
                save_steps=2,
                save_hf_weights=True,
                lora_config={
                    "rank": 8,
                    "alpha": 16,
                    "use_rslora": False,
                    "lora_modules": ["q_proj", "v_proj"],
                    "target_parameters": [
                        "model.layers.*.mlp.experts.gate_up_proj",
                        "model.layers.*.mlp.experts.down_proj",
                    ],
                    "share_expert_lora": False,
                },
            ),
        },
        {
            "name": "l3_lora_moe_shared_rslora",
            "nproc": 2,
            "kind": "text",
            "cfg": _base_dist_cfg(
                qwen3_moe_toy,
                str(tmp_root / "lora_shared"),
                tokenizer_path=tiny_q3,
                train_path=conv_jsonl,
                attn_impl="flash_attention_2",
                moe_impl="eager",
                max_steps=2,
                save_steps=2,
                save_hf_weights=True,
                lora_config={
                    "rank": 8,
                    "alpha": 16,
                    "use_rslora": True,
                    "lora_modules": ["q_proj", "v_proj"],
                    "target_parameters": [
                        "model.layers.*.mlp.experts.gate_up_proj",
                        "model.layers.*.mlp.experts.down_proj",
                    ],
                    "share_expert_lora": True,
                },
            ),
        },
        {
            "name": "l3_lora_adapter_reload",
            "nproc": 2,
            "kind": "lora_reload",
            "cfg": _base_dist_cfg(
                qwen3_toy,
                str(tmp_root / "lora_reload"),
                tokenizer_path=tiny_q3,
                train_path=conv_jsonl,
                attn_impl="sdpa",
                max_steps=1,
                save_steps=1,
                hf_save_steps=1,
                save_hf_weights=True,
                lora_config={"rank": 8, "alpha": 16, "lora_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
            ),
        },
        {
            "name": "l3_dcp_resume_and_eval",
            "nproc": 2,
            "kind": "text_save_resume",
            "cfg": _base_dist_cfg(
                tiny_q3,
                str(tmp_root / "dcp_resume"),
                tokenizer_path=tiny_q3,
                train_path=conv_jsonl,
                eval_path=conv_jsonl,
                attn_impl="sdpa",
                max_steps=1,
                save_steps=1,
                eval_steps=1,
                save_hf_weights=True,
            ),
        },
        {
            "name": "l3_iterable_and_extrapar",
            "nproc": 2,
            "kind": "iterable_and_extra",
            "cfg": _base_dist_cfg(
                tiny_q3,
                str(tmp_root / "iter_ep"),
                tokenizer_path=tiny_q3,
                train_path=pt_jsonl,
                data_type="plaintext",
                text_keys="text",
                datasets_type="iterable",
                attn_impl="sdpa",
                max_steps=2,
            ),
        },
        {
            "name": "l3_vlm_trainer_2card",
            "nproc": 2,
            "kind": "vlm_trainer",
            "cfg": {
                "model": {
                    "config_path": qwen3_vl_moe_toy,
                    "tokenizer_path": tiny_q3,
                    "encoder_data_balance": True,
                    "ops_implementation": {
                        "attn_implementation": "sdpa",
                        "moe_implementation": moe_fast,
                        "cross_entropy_loss_implementation": "eager",
                        "rms_norm_implementation": "eager",
                        "gated_mlp_implementation": "eager",
                        "rotary_pos_emb_implementation": "eager",
                    },
                    "accelerator": {
                        "init_device": "meta",
                        "fsdp_config": {"fsdp_mode": "fsdp2", "mixed_precision": {"enable": True}},
                        "gradient_checkpointing": {"enable": True, "enable_reentrant": False},
                    },
                    "optimizer": {"type": "adamw", "lr": 1e-4},
                },
                "data": {
                    "train_path": str(vlm_jsonl),
                    "data_type": "conversation",
                    "max_seq_len": 64,
                    "dataloader": {"type": "native", "num_workers": 0, "pin_memory": False},
                },
                "train": {
                    "seed": 42,
                    "global_batch_size": 4,
                    "micro_batch_size": 1,
                    "max_steps": 2,
                    "num_train_epochs": 1,
                    "dyn_bsz": True,
                    "freeze_vit": True,
                    "wandb": {"enable": False},
                    "tensorboard": {"enable": False},
                    "checkpoint": {"output_dir": str(tmp_root / "vlm_ckpt"), "manager": "dcp", "save_steps": 0},
                },
            },
        },
        {
            "name": "l3_omni_parser_and_misc",
            "nproc": 1,
            "kind": "misc_1card",
            "cfg": {},
        },
    ]

    if "veomni_flex_attention" in avail_attn:
        cases.append(
            {
                "name": "l3_ulysses2_flex",
                "nproc": 2,
                "kind": "text",
                "cfg": _base_dist_cfg(
                    qwen3_toy,
                    str(tmp_root / "u2_flex"),
                    tokenizer_path=tiny_q3,
                    train_path=conv_jsonl,
                    attn_impl="veomni_flex_attention",
                    ulysses_size=2,
                ),
            }
        )

    # Real 2-card QAT when supported on host (Ascend NPU or SM90+ CUDA!)
    if "qat" in OP_REGISTRY.list_available("linear", "standard"):
        cases.append(
            {
                "name": "l3_qat_2card",
                "nproc": 2,
                "kind": "text",
                "cfg": _base_dist_cfg(
                    qwen3_moe_toy,
                    str(tmp_root / "qat_2c"),
                    tokenizer_path=tiny_q3,
                    train_path=conv_jsonl,
                    attn_impl="sdpa",
                    moe_impl="qat" if "qat" in avail_moe else "eager",
                    ep_size=2,
                    extra_ops={
                        "linear_implementation": {"name": "qat", "kwargs": {"block_size": 32}},
                        "gated_mlp_implementation": {"name": "qat", "kwargs": {"block_size": 32}},
                    },
                ),
            }
        )

    return cases


def _run_text_trainer(cfg_dict: dict[str, Any], rank: int, suffix: str) -> None:
    from veomni.arguments import VeOmniArguments, parse_args
    from veomni.distributed.parallel_state import clear_parallel_state
    from veomni.trainer.text_trainer import TextTrainer

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"l3_{suffix}_r{rank}_"))
    tmp_yaml = tmp_dir / "cfg.yaml"
    tmp_yaml.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")
    old_argv = sys.argv
    sys.argv = ["layer3_scan.py", str(tmp_yaml)]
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


def _run_misc_1card(tmp_root: Path, device: torch.device) -> dict[str, Any]:
    done = []
    # 1. omni_parser on production SeedOmni YAMLs
    try:
        from veomni.arguments.omni_arguments_types import OmniArguments
        from veomni.arguments.omni_parser import parse_omni_args

        old = sys.argv
        for yrel in (
            "configs/seed_omni/Llada/llada_8b/train/base.yaml",
            "configs/seed_omni/DiffusionGemma/diffusion_gemma_26b/train/base.yaml",
        ):
            yp = REPO_ROOT / yrel
            if yp.is_file():
                sys.argv = ["train_omni.py", str(yp)]
                try:
                    _ = parse_omni_args(OmniArguments, preload_path_fields=("model.model_config.modules",))
                    done.append(f"omni_parser:{yp.parents[1].name}")
                except Exception:
                    pass
        sys.argv = old
    except Exception:
        pass

    # 2. Multimodal image_utils & dit preprocess
    try:
        from PIL import Image

        from veomni.data.multimodal.dit.preprocess import qwen_image_edit_preprocess, qwen_image_preprocess
        from veomni.data.multimodal.image_utils import fetch_images

        img_dir = tmp_root / "mm_imgs"
        img_dir.mkdir(parents=True, exist_ok=True)
        p1, p2 = img_dir / "a.png", img_dir / "b.png"
        Image.new("RGB", (32, 32), color="red").save(p1)
        Image.new("RGB", (32, 32), color="blue").save(p2)
        _ = fetch_images([str(p1)])
        _ = qwen_image_preprocess({"prompt": "test", "image": "a.png"}, data_dir=str(img_dir))
        _ = qwen_image_edit_preprocess(
            {"prompt": "edit", "source_image": "a.png", "target_image": "b.png"}, data_dir=str(img_dir)
        )
        done.append("multimodal")
    except Exception:
        pass

    # 3. token_logprobs & QAT fake-quant ops when available
    try:
        from veomni.ops import VeomniOp
        from veomni.ops.registry import OP_REGISTRY

        logits = torch.randn(2, 16, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        labels = torch.randint(0, 64, (2, 16), device=device)
        for impl in OP_REGISTRY.list_available("token_logprobs", "standard"):
            try:
                op = VeomniOp("token_logprobs", "standard", impl)
                op(logits, labels).float().mean().backward()
                done.append(f"token_logprobs:{impl}")
            except Exception:
                pass
    except Exception:
        pass

    return {"status": "PASS", "done": done}


def run_rank_worker(case_idx: int, out_dir: Path, assets_dir: Path) -> None:
    import torch.distributed as dist

    from veomni.utils.device import get_device_type

    dev_type = get_device_type()
    assets = prepare_assets(assets_dir)
    cases = get_layer3_cases(assets, out_dir / "tmp_l3_ckpts", dev_type)
    case = cases[case_idx]
    name = case["name"]
    kind = case["kind"]
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    t0 = time.perf_counter()
    tracer = WholeRepoBranchTracer()
    tracer.start()

    res: dict[str, Any]
    try:
        device = get_local_device(local_rank)

        if kind == "text":
            _run_text_trainer(case["cfg"], rank, name)
            res = {"status": "PASS", "elapsed": round(time.perf_counter() - t0, 2)}

        elif kind == "text_save_resume":
            _run_text_trainer(case["cfg"], rank, f"{name}_save")
            if dist.is_initialized():
                dist.barrier()
            ckpt_root = Path(case["cfg"]["train"]["checkpoint"]["output_dir"]) / "checkpoints"
            step_dirs = sorted(ckpt_root.glob("global_step_*")) if ckpt_root.is_dir() else []
            resumed = False
            if step_dirs:
                resume_cfg = copy.deepcopy(case["cfg"])
                resume_cfg["train"]["max_steps"] = int(case["cfg"]["train"]["max_steps"]) + 1
                resume_cfg["train"]["checkpoint"]["save_steps"] = 0
                resume_cfg["train"]["checkpoint"]["load_path"] = str(step_dirs[-1])
                _run_text_trainer(resume_cfg, rank, f"{name}_resume")
                resumed = True
            res = {"status": "PASS", "resumed": resumed, "elapsed": round(time.perf_counter() - t0, 2)}

        elif kind == "lora_reload":
            _run_text_trainer(case["cfg"], rank, f"{name}_save")
            if dist.is_initialized():
                dist.barrier()
            ckpt_root = Path(case["cfg"]["train"]["checkpoint"]["output_dir"]) / "checkpoints"
            adapters = list(ckpt_root.rglob("adapter_config.json")) if ckpt_root.is_dir() else []
            reloaded = False
            if adapters:
                r_cfg = copy.deepcopy(case["cfg"])
                r_cfg["model"]["lora_config"]["adapter_path"] = str(adapters[0].parent)
                r_cfg["train"]["checkpoint"].update({"save_steps": 0, "hf_save_steps": 0, "save_hf_weights": False})
                _run_text_trainer(r_cfg, rank, f"{name}_reload")
                reloaded = True
            res = {"status": "PASS", "adapter_reloaded": reloaded, "elapsed": round(time.perf_counter() - t0, 2)}

        elif kind == "iterable_and_extra":
            _run_text_trainer(case["cfg"], rank, f"{name}_iter")
            if dist.is_initialized():
                dist.barrier()
            from veomni.arguments.arguments_types import AcceleratorConfig, FSDPConfig
            from veomni.distributed.parallel_state import clear_parallel_state, init_parallel_state_from_config

            acc_cfg = AcceleratorConfig(
                fsdp_config=FSDPConfig(fsdp_mode="fsdp2"),
                extra_parallel_names=["emb"],
                extra_parallel_sizes=[world_size],
                extra_parallel_placement_innermost=[False],
            )
            init_parallel_state_from_config(acc_cfg, name="extrapar_test")
            clear_parallel_state()
            res = {"status": "PASS", "elapsed": round(time.perf_counter() - t0, 2)}

        elif kind == "vlm_trainer":
            from veomni.arguments import parse_args
            from veomni.trainer.vlm_trainer import VeOmniVLMArguments, VLMTrainer

            class _ScanVLMTrainer(VLMTrainer):
                def _build_data_transform(self):
                    def _tf(ex, **kwargs):
                        return [{k: torch.tensor(v) for k, v in ex.items()}]

                    self.base.data_transform = _tf

            tmp_dir = Path(tempfile.mkdtemp(prefix=f"l3_vlm_r{rank}_"))
            yp = tmp_dir / "cfg.yaml"
            yp.write_text(yaml.safe_dump(case["cfg"]), encoding="utf-8")
            old = sys.argv
            sys.argv = ["l3_vlm.py", str(yp)]
            try:
                args = parse_args(VeOmniVLMArguments)
                trainer = _ScanVLMTrainer(args)
                trainer.train()
                del trainer
            finally:
                sys.argv = old
                shutil.rmtree(tmp_dir, ignore_errors=True)
            res = {"status": "PASS", "elapsed": round(time.perf_counter() - t0, 2)}

        elif kind == "misc_1card":
            res = _run_misc_1card(out_dir / "tmp_l3_ckpts", device)
            res["elapsed"] = round(time.perf_counter() - t0, 2)

        else:
            raise ValueError(f"Unknown Layer 3 kind: {kind}")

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

    save_cov(cov, out_dir / f"l3_case{case_idx}_r{rank}.cov.json")
    if rank == 0:
        (out_dir / f"l3_case{case_idx}.status.json").write_text(json.dumps({name: res}, indent=2), encoding="utf-8")
        print(
            f"[L3-{dev_type.upper()}-Case{case_idx:02d}] {name:30s} (nproc={world_size}) -> {res['status']:6s} ({res.get('elapsed', 0)}s)",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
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
    assets = prepare_assets(assets_dir)
    cases = get_layer3_cases(assets, out_dir / "tmp_l3_ckpts", dev_type)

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
                continue
            else:
                next_pending.append(idx)
        pending = next_pending

        procs = []
        for idx, slice_cards in wave:
            nproc = cases[idx]["nproc"]
            port = 29720 + idx
            env = build_child_env(dev_type, slice_cards)
            if nproc > 1:
                cmd = [
                    torchrun_bin,
                    "--standalone",
                    f"--nproc_per_node={nproc}",
                    f"--master_port={port}",
                    "-m",
                    "scripts.coverage_audit.layer3_distributed",
                    "--case-idx",
                    str(idx),
                    "--out-dir",
                    str(out_dir),
                ]
            else:
                cmd = [
                    sys.executable,
                    "-m",
                    "scripts.coverage_audit.layer3_distributed",
                    "--case-idx",
                    str(idx),
                    "--out-dir",
                    str(out_dir),
                ]
            procs.append((idx, subprocess.Popen(cmd, env=env, cwd=str(REPO_ROOT))))

        for idx, p in procs:
            try:
                p.wait(timeout=180)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                print(f"[L3-{dev_type.upper()}-Case{idx:02d}] TIMEOUT (180s), killed", flush=True)

    shutil.rmtree(out_dir / "tmp_l3_ckpts", ignore_errors=True)
    print(
        f"\n[Layer 3 ({dev_type.upper()})] Completed {len(cases)} distributed cases in {time.perf_counter() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
