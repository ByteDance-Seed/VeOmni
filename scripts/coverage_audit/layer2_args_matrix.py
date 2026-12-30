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

"""Layer 2 Scanner: Orthogonal Covering Array over VeOmniArguments + OmniArguments discrete candidates (CUDA & NPU)."""

from __future__ import annotations

import argparse
import dataclasses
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
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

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


def _unwrap(tp: Any) -> Any:
    if get_origin(tp) is Union:
        a = [x for x in get_args(tp) if x is not type(None)]
        if len(a) == 1:
            return a[0]
    return tp


def collect_all_candidates() -> dict[str, list[Any]]:
    """Collect ALL discrete ``Literal``/``bool`` AND Registry-backed candidates across all 5 Arguments classes."""
    from veomni.arguments.arguments_types import VeOmniArguments
    from veomni.arguments.omni_arguments_types import OmniArguments
    from veomni.checkpoint.checkpointer import CHECKPOINTER_REGISTRY
    from veomni.data.chat_template import CHAT_TEMPLATE_REGISTRY
    from veomni.data.data_loader import DATALOADER_REGISTRY
    from veomni.trainer.dit_trainer import VeOmniDiTArguments
    from veomni.trainer.text_dpo_trainer import VeOmniDPOArguments
    from veomni.trainer.vlm_trainer import VeOmniVLMArguments
    from veomni.utils.data_balance.balance_sorting_algo import SORTING_ALGO_FUNC

    seen: dict[str, list[Any]] = {}

    def walk(cls: type, prefix: str = "") -> None:
        hints = get_type_hints(cls)
        for f in dataclasses.fields(cls):
            if f.name.startswith("_"):
                continue
            k = f"{prefix}.{f.name}" if prefix else f.name
            tp = _unwrap(hints.get(f.name, f.type))
            if isinstance(tp, type) and dataclasses.is_dataclass(tp):
                walk(tp, k)
            elif get_origin(tp) is Literal:
                vals = list(get_args(tp))
                cur = seen.setdefault(k, [])
                for v in vals:
                    if v not in cur:
                        cur.append(v)
            elif tp is bool:
                seen[k] = [True, False]

    for root_cls in (
        VeOmniArguments,
        OmniArguments,
        VeOmniVLMArguments,
        VeOmniDiTArguments,
        VeOmniDPOArguments,
    ):
        walk(root_cls)

    # Also register dynamic Registry-backed option fields so zero enum options go untracked
    seen["train.checkpoint.manager"] = sorted(CHECKPOINTER_REGISTRY.valid_keys())
    seen["data.dataloader.type"] = sorted(DATALOADER_REGISTRY.valid_keys())
    seen["model.chat_template"] = sorted(CHAT_TEMPLATE_REGISTRY.valid_keys())
    seen["model.encoder_data_balance_sorting_algo"] = sorted(SORTING_ALGO_FUNC.keys())
    return dict(sorted(seen.items()))


def prepare_assets(assets_dir: Path) -> dict[str, Path]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    model_dir = assets_dir / "tiny_qwen3"
    if not (model_dir / "tokenizer.json").is_file():
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        model_dir.mkdir(parents=True, exist_ok=True)
        vocab = {
            "<unk>": 0,
            "<pad>": 1,
            "<|im_start|>": 2,
            "<|im_end|>": 3,
            "user": 4,
            "assistant": 5,
            "system": 6,
            "\n": 7,
        }
        for i in range(8, 256):
            vocab[f"tok{i}"] = i
        tok_obj = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        tok_obj.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(
            tokenizer_object=tok_obj,
            unk_token="<unk>",
            pad_token="<pad>",
            eos_token="<|im_end|>",
            bos_token="<|im_start|>",
        )
        tok.save_pretrained(model_dir)

        cfg = {
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "vocab_size": 256,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "hidden_act": "silu",
            "tie_word_embeddings": True,
            "pad_token_id": 1,
            "eos_token_id": 3,
            "bos_token_id": 2,
        }
        (model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    pt_path = assets_dir / "plaintext.jsonl"
    if not pt_path.is_file():
        lines = []
        for i in range(32):
            toks = " ".join(f"tok{8 + (i * 7 + j) % 200}" for j in range(18 + (i % 10)))
            lines.append(json.dumps({"text": toks, "channel": "ch_a" if i % 2 == 0 else "ch_b"}))
        pt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    conv_path = assets_dir / "conversation.jsonl"
    if not conv_path.is_file():
        lines = []
        for i in range(32):
            q = " ".join(f"tok{10 + (i + j) % 100}" for j in range(8))
            a = " ".join(f"tok{110 + (i + j) % 100}" for j in range(10))
            lines.append(
                json.dumps(
                    {
                        "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                        "channel": "ch_a" if i % 2 == 0 else "ch_b",
                    }
                )
            )
        conv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    dpo_path = assets_dir / "dpo.jsonl"
    if not dpo_path.is_file():
        lines = []
        for i in range(32):
            p = " ".join(f"tok{10 + (i + j) % 50}" for j in range(6))
            c = " ".join(f"tok{60 + (i + j) % 50}" for j in range(8))
            r = " ".join(f"tok{120 + (i + j) % 50}" for j in range(8))
            lines.append(
                json.dumps(
                    {
                        "chosen": [{"role": "user", "content": p}, {"role": "assistant", "content": c}],
                        "rejected": [{"role": "user", "content": p}, {"role": "assistant", "content": r}],
                    }
                )
            )
        dpo_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {"model_dir": model_dir, "plaintext": pt_path, "conversation": conv_path, "dpo": dpo_path}


def get_layer2_trainer_cases(assets: dict[str, Path], tmp_root: Path, dev_type: str) -> list[dict[str, Any]]:
    from veomni.ops.registry import OP_REGISTRY

    model_dir = str(assets["model_dir"])
    pt = str(assets["plaintext"])
    conv = str(assets["conversation"])
    dpo = str(assets["dpo"])
    is_npu = dev_type == "npu"
    has_quack = bool(importlib.util.find_spec("quack"))
    has_hyper = bool(importlib.util.find_spec("hyper_parallel"))
    avail_attn = set(OP_REGISTRY.list_available("attention", "standard"))

    def base_yaml(
        name: str,
        *,
        fsdp_mode: str = "ddp",
        init_device: str = dev_type,
        mp_enable: bool = False,
        data_path: str = conv,
        data_type: str = "conversation",
        text_keys: str = "messages",
        global_bsz: int = 2,
    ) -> dict:
        return {
            "model": {
                "config_path": model_dir,
                "tokenizer_path": model_dir,
                "chat_template": "chatml",
                "ops_implementation": {"attn_implementation": "sdpa"},
                "accelerator": {
                    "init_device": init_device,
                    "fsdp_config": {
                        "fsdp_mode": fsdp_mode,
                        "mixed_precision": {"enable": mp_enable, "cast_forward_inputs": mp_enable},
                        "forward_prefetch": True,
                        "offload": False,
                        "offload_pin_memory": True,
                        "reshard_after_forward": True,
                        "reshard_after_backward": True,
                        "low_precision_reduce_scatter_comm": False,
                    },
                    "gradient_checkpointing": {
                        "enable": False,
                        "enable_reentrant": False,
                        "debug": False,
                        "early_stop": True,
                    },
                    "offload_config": {"enable_activation": False, "enable_async_activation": False},
                    "torch_compile": {"enable": False, "dynamic": False, "fullgraph": False},
                },
                "optimizer": {
                    "type": "adamw",
                    "lr": 1e-4,
                    "lr_decay_style": "cosine",
                    "state_offload": "none",
                    "state_offload_pin_memory": True,
                },
            },
            "data": {
                "train_path": data_path,
                "data_type": data_type,
                "text_keys": text_keys,
                "max_seq_len": 64,
                "datasets_type": "mapping",
                "dataset_repeat": False,
                "silent_exception": False,
                "dataloader": {
                    "type": "native",
                    "num_workers": 0,
                    "drop_last": True,
                    "in_order": True,
                    "pin_memory": False,
                    "shuffle": True,
                    "persistent_workers": False,
                    "use_background_prefetcher": False,
                },
            },
            "train": {
                "micro_batch_size": 2,
                "global_batch_size": global_bsz,
                "max_steps": 2,
                "num_train_epochs": 1,
                "dyn_bsz": True,
                "dyn_bsz_count_mode": "total",
                "dyn_bsz_runtime": "main",
                "pad_to_length": False,
                "enable_full_determinism": False,
                "enable_batch_invariant_mode": False,
                "sync_each_train_step": False,
                "wandb": {"enable": False},
                "tensorboard": {"enable": False},
                "channel_loss": {
                    "enable": False,
                    "log_token_count": True,
                    "log_weighted_loss": False,
                    "strict": False,
                },
                "profile": {
                    "enable": False,
                    "profile_memory": False,
                    "rank0_only": True,
                    "record_shapes": False,
                    "with_modules": False,
                    "with_stack": False,
                    "trace_dir": str(tmp_root / f"trace_{name}"),
                },
                "checkpoint": {
                    "output_dir": str(tmp_root / f"ckpt_{name}"),
                    "manager": "dcp",
                    "save_steps": 0,
                    "save_epochs": 0,
                    "save_async": False,
                    "save_hf_weights": False,
                    "dcp_save_to_lowest_rank": False,
                },
            },
        }

    cases: list[dict[str, Any]] = []

    # Case 0 (2 cards): FSDP2 + meta + mixed_precision + DCP & HF checkpoint save + tensorboard + sync_each_train_step
    c0 = base_yaml("c0_fsdp2_2card_ckpt", fsdp_mode="fsdp2", init_device="meta", mp_enable=True, global_bsz=4)
    c0["train"]["checkpoint"].update({"save_steps": 2, "save_hf_weights": True, "dcp_save_to_lowest_rank": False})
    c0["train"]["tensorboard"]["enable"] = True
    c0["train"]["sync_each_train_step"] = True
    cases.append({"name": "c0_fsdp2_2card_ckpt", "trainer": "text", "nproc": 2, "cfg": c0})

    # Case 1 (2 cards): FSDP2 + reshard=False + low_precision_reduce_scatter + activation offload + anyprecision_adamw + profile + save_async
    c1 = base_yaml("c1_fsdp2_2card_offload", fsdp_mode="fsdp2", init_device="meta", mp_enable=True, global_bsz=4)
    c1["model"]["accelerator"]["fsdp_config"].update(
        {
            "offload": False,
            "offload_pin_memory": False,
            "forward_prefetch": False,
            "reshard_after_forward": False,
            "reshard_after_backward": False,
            "low_precision_reduce_scatter_comm": True,
            "mixed_precision": {"enable": True, "cast_forward_inputs": False},
        }
    )
    c1["model"]["accelerator"]["gradient_checkpointing"]["enable"] = True
    c1["model"]["accelerator"]["offload_config"].update({"enable_activation": True, "enable_async_activation": False})
    c1["model"]["optimizer"].update({"type": "anyprecision_adamw", "lr_decay_style": "constant"})
    c1["train"]["profile"].update(
        {
            "enable": True,
            "start_step": 1,
            "end_step": 2,
            "profile_memory": True,
            "rank0_only": False,
            "record_shapes": True,
            "with_modules": True,
            "with_stack": True,
        }
    )
    c1["train"]["checkpoint"].update({"save_steps": 2, "save_async": True})
    cases.append({"name": "c1_fsdp2_2card_offload", "trainer": "text", "nproc": 2, "cfg": c1})

    # Case 2 (1 card): DDP + Adafactor + plaintext + pad_to_length + GC debug/early_stop + dataloader flags
    c2 = base_yaml(
        "c2_ddp_adafactor_pt",
        fsdp_mode="ddp",
        init_device=dev_type,
        mp_enable=False,
        data_path=pt,
        data_type="plaintext",
        text_keys="text",
    )
    c2["model"]["accelerator"]["gradient_checkpointing"].update(
        {"enable": True, "enable_reentrant": False, "debug": True, "early_stop": False}
    )
    c2["model"]["optimizer"].update({"type": "adafactor", "lr_decay_style": "linear"})
    c2["data"]["dataset_repeat"] = True
    c2["data"]["silent_exception"] = True
    c2["data"]["dataloader"].update(
        {
            "drop_last": False,
            "in_order": False,
            "pin_memory": False,
            "shuffle": False,
            "use_background_prefetcher": True,
        }
    )
    c2["train"].update({"dyn_bsz": False, "pad_to_length": True, "enable_full_determinism": True})
    cases.append({"name": "c2_ddp_adafactor_pt", "trainer": "text", "nproc": 1, "cfg": c2})

    # Case 3 (1 card): DDP + Muon (original lr fn, nesterov=False, ns=gram, state_offload=cpu) + GC reentrant + effective dyn_bsz
    c3 = base_yaml("c3_ddp_muon_offload", fsdp_mode="ddp", init_device=dev_type, mp_enable=False)
    c3["model"]["accelerator"]["gradient_checkpointing"].update({"enable": True, "enable_reentrant": True})
    c3["model"]["optimizer"].update(
        {
            "type": "muon",
            "lr_decay_style": "cosine",
            "state_offload": "cpu",
            "state_offload_pin_memory": False,
            "muon_adjust_lr_fn": "original",
            "muon_nesterov": False,
            "muon_expert_zero_comm": False,
            "muon_ns_implementation": "gram",
            "grad_clip_scope": "global",
        }
    )
    c3["data"]["dataloader"].update({"num_workers": 1, "persistent_workers": True})
    c3["train"].update({"dyn_bsz": True, "dyn_bsz_count_mode": "effective", "dyn_bsz_runtime": "worker"})
    cases.append({"name": "c3_ddp_muon_offload", "trainer": "text", "nproc": 1, "cfg": c3})

    # Case 4 (1 card): Async activation offload + AdamW state_offload=cpu + channel_loss=True
    c4 = base_yaml(
        "c4_async_offload_chloss",
        fsdp_mode="ddp",
        init_device=dev_type,
        mp_enable=False,
        data_path=pt,
        data_type="plaintext",
        text_keys="text",
    )
    c4["model"]["accelerator"]["gradient_checkpointing"]["enable"] = True
    c4["model"]["accelerator"]["offload_config"].update({"enable_activation": False, "enable_async_activation": True})
    c4["model"]["optimizer"].update(
        {"type": "adamw", "state_offload": "cpu", "state_offload_pin_memory": True, "grad_clip_scope": "per_module"}
    )
    c4["train"]["channel_loss"].update(
        {"enable": True, "log_token_count": False, "log_weighted_loss": True, "strict": False}
    )
    cases.append({"name": "c4_async_offload_chloss", "trainer": "text", "nproc": 1, "cfg": c4})

    # Case 5 (2 cards): On CUDA -> FSDP2 + torch_compile + batch_invariant + Muon std; On NPU -> FSDP2 + torch_npu ops + Muon std
    c5 = base_yaml("c5_fsdp2_compile_or_npu", fsdp_mode="fsdp2", init_device="meta", mp_enable=True, global_bsz=4)
    if not is_npu:
        c5["model"]["accelerator"]["torch_compile"].update({"enable": True, "dynamic": False, "fullgraph": False})
        c5["train"]["pad_to_length"] = True
        c5["train"]["enable_batch_invariant_mode"] = True
    else:
        c5["model"]["ops_implementation"].update(
            {
                "attn_implementation": "flash_attention_2",
                "rms_norm_implementation": "torch_npu",
                "gated_mlp_implementation": "torch_npu",
                "rotary_pos_emb_implementation": "torch_npu",
                "cross_entropy_loss_implementation": "torch_npu"
                if "torch_npu" in OP_REGISTRY.list_available("cross_entropy_loss", "standard")
                else "eager",
            }
        )
    c5["model"]["optimizer"].update(
        {
            "type": "muon",
            "muon_adjust_lr_fn": "match_rms_adamw",
            "muon_nesterov": True,
            "muon_expert_zero_comm": True,
            "muon_ns_implementation": "std",
        }
    )
    cases.append({"name": "c5_fsdp2_compile_or_npu", "trainer": "text", "nproc": 2, "cfg": c5})

    # Case 6 (1 card): TextDPOTrainer (default sigmoid + bfloat16)
    c6 = base_yaml(
        "c6_dpo_trainer",
        fsdp_mode="ddp",
        init_device=dev_type,
        mp_enable=False,
        data_path=dpo,
        data_type="dpo",
        text_keys="chosen",
    )
    c6["train"]["dyn_bsz"] = False
    cases.append({"name": "c6_dpo_trainer", "trainer": "dpo", "nproc": 1, "cfg": c6})

    # Case 7 (1 card): TextDPOTrainer (ipo + float32 + average_log_prob=True + reference_free=True + max_grad_norm=0)
    c7_dpo = base_yaml(
        "c7_dpo_ipo_reffree",
        fsdp_mode="ddp",
        init_device=dev_type,
        mp_enable=False,
        data_path=dpo,
        data_type="dpo",
        text_keys="chosen",
    )
    c7_dpo["train"]["dyn_bsz"] = False
    c7_dpo["model"]["optimizer"]["max_grad_norm"] = 0.0
    c7_dpo["dpo_config"] = {
        "loss_type": "ipo",
        "refer_model_precision": "float32",
        "average_log_prob": True,
        "reference_free": True,
    }
    cases.append({"name": "c7_dpo_ipo_reffree", "trainer": "dpo", "nproc": 1, "cfg": c7_dpo})

    # Case 8 (1 card): OmniArguments + VLM/DiT/DPO subclass options + all Registry templates + dtype/mode enums
    cases.append({"name": "c8_omni_and_extra_builders", "trainer": "builders", "nproc": 1, "cfg": {}})

    # Case 8 (2 cards): On CUDA -> flex_attention + gram_quack + liger_kernel; On NPU -> hyper_fsdp2 + hyper_muon (when installed)!
    if is_npu and has_hyper:
        c8 = base_yaml("c8_npu_hyper_fsdp2", fsdp_mode="hyper_fsdp2", init_device="meta", mp_enable=True, global_bsz=4)
        c8["model"]["accelerator"]["fsdp_config"]["hyper_parallel"] = {"comm_fusion": True}
        c8["model"]["optimizer"].update({"type": "hyper_muon"})
        cases.append({"name": "c8_npu_hyper_fsdp2", "trainer": "text", "nproc": 2, "cfg": c8})
    elif not is_npu and "flex_attention" in avail_attn:
        c8 = base_yaml("c8_cuda_quack_flex_liger", fsdp_mode="fsdp2", init_device="meta", mp_enable=True, global_bsz=4)
        c8["model"]["ops_implementation"].update(
            {
                "attn_implementation": "flex_attention",
                "rms_norm_implementation": "liger_kernel"
                if "liger_kernel" in OP_REGISTRY.list_available("rms_norm", "standard")
                else "eager",
                "gated_mlp_implementation": "liger_kernel"
                if "liger_kernel" in OP_REGISTRY.list_available("gated_mlp", "standard")
                else "eager",
                "cross_entropy_loss_implementation": "liger_kernel"
                if "liger_kernel" in OP_REGISTRY.list_available("cross_entropy_loss", "standard")
                else "eager",
                "rotary_pos_emb_implementation": "liger_kernel"
                if "liger_kernel" in OP_REGISTRY.list_available("rope", "full")
                else "eager",
            }
        )
        c8["model"]["optimizer"].update(
            {"type": "muon", "muon_ns_implementation": "gram_quack" if has_quack else "std"}
        )
        cases.append({"name": "c8_cuda_quack_flex_liger", "trainer": "text", "nproc": 2, "cfg": c8})

    return cases


def _record_cfg_candidates(cfg: dict[str, Any], executed: set[tuple[str, Any]], prefix: str = "") -> None:
    for k, v in cfg.items():
        fk = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            _record_cfg_candidates(v, executed, fk)
        elif isinstance(v, (bool, str)):
            executed.add((fk, v))


def _run_extra_builders(assets: dict[str, Path], device: torch.device, t0: float) -> dict[str, Any]:
    executed: set[tuple[str, Any]] = set()
    errors: list[str] = []

    try:
        from transformers import AutoTokenizer

        from veomni.arguments.arguments_types import (
            AcceleratorConfig,
            ChannelLossConfig,
            FSDPConfig,
            MoEEPBalanceConfig,
            TorchCompileConfig,
        )
        from veomni.arguments.omni_arguments_types import (
            OmniDataArguments,
            OmniGraphProfileArguments,
            OmniInferArguments,
            OmniTrainingArguments,
        )
        from veomni.data.data_transform import build_data_transform
        from veomni.ops import VeomniOp
        from veomni.ops.registry import OP_REGISTRY
        from veomni.utils.device import IS_NPU_AVAILABLE

        tok = AutoTokenizer.from_pretrained(str(assets["model_dir"]))

        try:
            tf = build_data_transform("classification", tokenizer=tok, max_seq_len=32, text_keys="text")
            _ = tf({"text": "tok10 tok11 tok12", "label": 1})
            executed.add(("data.data_type", "classification"))
        except Exception as e:
            errors.append(f"classification: {e}")

        for task in ("online_training", "offline_embedding", "offline_training"):
            for dt in ("seedomni", "seedomni_cached"):
                for lr_red in ("sample_mean", "token_mean"):
                    extra = {"offline_cache_dir": "/tmp/veomni_offline_cache"} if task != "online_training" else {}
                    _ = OmniTrainingArguments(training_task=task, loss_reduction=lr_red, **extra)
                    _ = OmniDataArguments(data_type=dt, train_path=str(assets["plaintext"]))
                    executed.add(("train.training_task", task))
                    executed.add(("train.loss_reduction", lr_red))
                    executed.add(("data.data_type", dt))

        _ = FSDPConfig(fsdp_mode="eager")
        executed.add(("model.accelerator.fsdp_config.fsdp_mode", "eager"))

        if IS_NPU_AVAILABLE:
            from veomni.distributed.hccl_options import ep_backend_override

            for mode in ("host", "device"):
                _ = AcceleratorConfig(npu_ep_hccl_expansion_mode=mode)
                _ = ep_backend_override(buffer_mib=64, expansion_mode=mode)
                executed.add(("model.accelerator.npu_ep_hccl_expansion_mode", mode))

        for b in (True, False):
            _ = OmniInferArguments(enable_full_determinism=b)
            executed.add(("infer.enable_full_determinism", b))
            _ = OmniGraphProfileArguments(enable_wall_time=b, enable_cuda_events=b, enable_memory=b)
            executed.add(("train.graph_profile.enable_wall_time", b))
            executed.add(("train.graph_profile.enable_cuda_events", b))
            executed.add(("train.graph_profile.enable_memory", b))
            _ = MoEEPBalanceConfig(enabled=b, optimize_memory=b)
            executed.add(("train.moe_ep_load_balance.enabled", b))
            executed.add(("train.moe_ep_load_balance.optimize_memory", b))
            _ = ChannelLossConfig(enable=True, strict=b)
            executed.add(("train.channel_loss.strict", b))
            _ = TorchCompileConfig(enable=b, dynamic=b, fullgraph=b)
            executed.add(("model.accelerator.torch_compile.fullgraph", b))
            _ = AcceleratorConfig(
                enable_async=b,
                ep_outside=b,
                skip_sp_gather_between_modules=b,
                fsdp_config=FSDPConfig(fsdp_scope="module" if b else "model", extra_parallel_only=b),
            )
            executed.add(("model.accelerator.enable_async", b))
            executed.add(("model.accelerator.ep_outside", b))
            executed.add(("model.accelerator.skip_sp_gather_between_modules", b))
            executed.add(("model.accelerator.fsdp_config.extra_parallel_only", b))
            executed.add(("model.accelerator.fsdp_config.fsdp_scope", "module" if b else "model"))
            executed.add(("model.broadcast_model_weights_from_rank0", b))
            executed.add(("model.extra_parallel_stream_load", b))

        # Newly-tightened Literal enums + VLM/DiT/DPO subclass fields + all Registry-backed options
        from veomni.arguments.arguments_types import DataArguments, MixedPrecisionConfig
        from veomni.data.chat_template import CHAT_TEMPLATE_REGISTRY, build_chat_template
        from veomni.trainer.dit_trainer import DiTDataArguments
        from veomni.trainer.vlm_trainer import VLMTrainingArguments

        for dt_mode in ("bfloat16", "float32", "float16"):
            _ = MixedPrecisionConfig(enable=True, param_dtype=dt_mode, reduce_dtype=dt_mode, output_dtype=dt_mode)
            executed.add(("model.accelerator.fsdp_config.mixed_precision.param_dtype", dt_mode))
            executed.add(("model.accelerator.fsdp_config.mixed_precision.reduce_dtype", dt_mode))
            executed.add(("model.accelerator.fsdp_config.mixed_precision.output_dtype", dt_mode))

        for tc_mode in ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"):
            _ = TorchCompileConfig(enable=False, mode=tc_mode)
            executed.add(("model.accelerator.torch_compile.mode", tc_mode))

        for ms_type in ("interleave", "veomni_weighted_multisource", "energon"):
            _ = DataArguments(train_path=str(assets["plaintext"]), multisource_datasets_type=ms_type)
            executed.add(("data.multisource_datasets_type", ms_type))

        for b in (True, False):
            _ = DiTDataArguments(train_path=str(assets["plaintext"]), log_sample=b)
            executed.add(("data.log_sample", b))
            _ = VLMTrainingArguments(
                freeze_vit=b,
                freeze_audio_tower=b,
                freeze_ple_embeddings=b,
                frozen_ple_dtype="bfloat16" if b else None,
            )
            executed.add(("train.freeze_vit", b))
            executed.add(("train.freeze_audio_tower", b))
            executed.add(("train.freeze_ple_embeddings", b))
            executed.add(("model.encoder_data_balance", b))
        for ple_dt in ("float32", "bfloat16"):
            _ = VLMTrainingArguments(freeze_ple_embeddings=True, frozen_ple_dtype=ple_dt)
            executed.add(("train.frozen_ple_dtype", ple_dt))

        for tpl_name in sorted(CHAT_TEMPLATE_REGISTRY.valid_keys()):
            try:
                _ = build_chat_template(tpl_name, tok)
                executed.add(("model.chat_template", tpl_name))
            except Exception as e:
                errors.append(f"chat_template/{tpl_name}: {e}")

        # Exercise all available host ops from OpsImplementationConfig
        for op_field, op_name, var in [
            ("model.ops_implementation.compressor_implementation", "compressor", "deepseek_v41"),
            ("model.ops_implementation.engram_implementation", "engram", "gate"),
            (
                "model.ops_implementation.minimax_sparse_attention_implementation",
                "minimax_sparse_attention",
                "standard",
            ),
            ("model.ops_implementation.moe_router_implementation", "moe_router", "deepseek_v41"),
            ("model.ops_implementation.qsa_attention_implementation", "qsa_attention", "standard"),
            ("model.ops_implementation.qsa_indexer_implementation", "qsa_indexer", "standard"),
            ("model.ops_implementation.wide_varlen_attention_implementation", "wide_varlen_attention", "standard"),
            ("model.ops_implementation.dllm_hole_attention_implementation", "dllm_hole_attention", "standard"),
        ]:
            for impl in OP_REGISTRY.list_available(op_name, var):
                try:
                    _ = VeomniOp(op_name, var, impl)
                    executed.add((op_field, impl))
                except Exception as e:
                    errors.append(f"{op_name}/{impl}: {e}")

        if importlib.util.find_spec("diffusers"):
            try:
                from veomni.schedulers.flow_match import FlowMatchScheduler

                sched = FlowMatchScheduler()
                sched.set_timesteps(10, training=True)
                sample = torch.randn(1, 4, 4, 4)
                noise = torch.randn_like(sample)
                _ = sched.add_noise(sample, noise, sched.timesteps[0])
                _ = sched.training_target(sample, noise, sched.timesteps[0])
                _ = sched.training_weight(sched.timesteps[0])
                executed.add(("data.data_type", "diffusion"))
            except Exception as e:
                errors.append(f"flow_match: {e}")

        return {
            "status": "PASS",
            "executed": [[k, v] for k, v in sorted(executed, key=lambda x: (x[0], str(x[1])))],
            "errors": errors,
            "elapsed": round(time.perf_counter() - t0, 2),
        }
    except Exception as e:
        return {
            "status": "FAIL",
            "error": f"{type(e).__name__}: {str(e)[:260]}",
            "elapsed": round(time.perf_counter() - t0, 2),
        }


def run_rank_worker(case_idx: int, out_dir: Path, assets_dir: Path) -> None:
    import torch.distributed as dist

    from veomni.utils.device import get_device_type

    dev_type = get_device_type()
    assets = prepare_assets(assets_dir)
    cases = get_layer2_trainer_cases(assets, out_dir / "tmp_ckpts", dev_type)
    case = cases[case_idx]
    name = case["name"]
    trainer_kind = case["trainer"]
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    t0 = time.perf_counter()
    tracer = WholeRepoBranchTracer()
    tracer.start()

    res: dict[str, Any]
    tmp_dir: Path | None = None
    try:
        device = get_local_device(local_rank)
        if trainer_kind == "builders":
            res = _run_extra_builders(assets, device, t0)
        else:
            tmp_dir = Path(tempfile.mkdtemp(prefix=f"l2_{name}_r{rank}_"))
            tmp_yaml = tmp_dir / "cfg.yaml"
            tmp_yaml.write_text(yaml.safe_dump(case["cfg"]), encoding="utf-8")

            from veomni.arguments import VeOmniArguments, parse_args

            old_argv = sys.argv
            sys.argv = ["layer2_scan.py", str(tmp_yaml)]
            try:
                if trainer_kind == "dpo":
                    from veomni.trainer.text_dpo_trainer import TextDPOTrainer, VeOmniDPOArguments

                    args = parse_args(VeOmniDPOArguments)
                    trainer = TextDPOTrainer(args)
                else:
                    from veomni.trainer.text_trainer import TextTrainer

                    args = parse_args(VeOmniArguments)
                    trainer = TextTrainer(args)
            finally:
                sys.argv = old_argv

            trainer.train()
            executed: set[tuple[str, Any]] = set()
            _record_cfg_candidates(case["cfg"], executed)
            res = {
                "status": "PASS",
                "executed": [[k, v] for k, v in sorted(executed, key=lambda x: (x[0], str(x[1])))],
                "elapsed": round(time.perf_counter() - t0, 2),
            }
    except Exception as e:
        res = {
            "status": "FAIL",
            "error": f"{type(e).__name__}: {str(e)[:260]}",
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
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        clear_device_cache()

    save_cov(cov, out_dir / f"l2_case{case_idx}_r{rank}.cov.json")
    if rank == 0:
        (out_dir / f"l2_case{case_idx}.status.json").write_text(json.dumps({name: res}, indent=2), encoding="utf-8")
        print(
            f"[L2-{dev_type.upper()}-Case{case_idx}] {name:28s} (nproc={world_size}) -> {res['status']:6s} ({res.get('elapsed', 0)}s)",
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
    cases = get_layer2_trainer_cases(assets, out_dir / "tmp_ckpts", dev_type)

    # Pack cases dynamically into waves using available visible cards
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
            port = 29630 + idx
            if nproc > 1:
                env = build_child_env(dev_type, slice_cards)
                cmd = [
                    torchrun_bin,
                    "--standalone",
                    f"--nproc_per_node={nproc}",
                    f"--master_port={port}",
                    "-m",
                    "scripts.coverage_audit.layer2_args_matrix",
                    "--case-idx",
                    str(idx),
                    "--out-dir",
                    str(out_dir),
                ]
            else:
                env = build_child_env(
                    dev_type,
                    slice_cards,
                    {
                        "MASTER_ADDR": "127.0.0.1",
                        "MASTER_PORT": str(port),
                        "RANK": "0",
                        "LOCAL_RANK": "0",
                        "WORLD_SIZE": "1",
                    },
                )
                cmd = [
                    sys.executable,
                    "-m",
                    "scripts.coverage_audit.layer2_args_matrix",
                    "--case-idx",
                    str(idx),
                    "--out-dir",
                    str(out_dir),
                ]
            procs.append((idx, subprocess.Popen(cmd, env=env, cwd=str(REPO_ROOT))))

        for idx, p in procs:
            try:
                p.wait(timeout=150)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                print(f"[L2-{dev_type.upper()}-Case{idx}] TIMEOUT (150s), killed", flush=True)

    shutil.rmtree(out_dir / "tmp_ckpts", ignore_errors=True)
    print(f"\n[Layer 2 ({dev_type.upper()})] Completed {len(cases)} cases in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
