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
"""2-rank FSDP2 parity for LLaDA-MoE's two-module SeedOmni graph (``llada_text_encoder`` + ``llada_moe_llm``)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_device_count
from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state, use_parallel_state
from veomni.models.seed_omni import OMNI_ACCELERATED_MODEL_REGISTRY
from veomni.models.seed_omni.accelerated.utils.executor import TrainNodeRunner
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.llada_moe.hf_layout import LLADA_MOE_HF_LAYOUT
from veomni.models.seed_omni.modules.llada_moe.llm.configuration import LLaDAMoEConfig
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.utils.device import (
    IS_CUDA_AVAILABLE,
    IS_NPU_AVAILABLE,
    get_device_type,
    get_dist_comm_backend,
    get_torch_device,
)


_CI_CPU_2 = LaunchSpec(nproc=2, device="cpu")
_CI_ACCELERATOR_2 = LaunchSpec(nproc=2, device="accelerator")

TEXT_ENCODER = "llada_text_encoder"
MOE_LLM = "llada_moe_llm"

_TRAIN_GRAPH = [
    {"from": f"{TEXT_ENCODER}.encode", "to": MOE_LLM},
    {"from": MOE_LLM, "to": f"{TEXT_ENCODER}.decode"},
    {"from": f"{TEXT_ENCODER}.decode", "to": "end"},
]


def _tiny_llada_moe_config(tied: bool, attn_implementation: str) -> LLaDAMoEConfig:
    cfg = LLaDAMoEConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        mask_token_id=63,
        tie_word_embeddings=tied,
        output_router_logits=True,
        router_aux_loss_coef=0.05,
        attn_implementation=attn_implementation,
    )
    cfg._attn_implementation = attn_implementation
    return cfg


def _align_samples() -> list[dict[str, torch.Tensor]]:
    return [
        {
            "input_ids": torch.tensor([5, 6, 63, 8, 63, 10], dtype=torch.long),
            "attention_mask": torch.ones(6, dtype=torch.long),
            "labels": torch.tensor([-100, -100, 11, -100, 12, -100], dtype=torch.long),
            "loss_weight": torch.tensor([0.0, 0.0, 0.5, 0.0, 0.5, 0.0], dtype=torch.float32),
            "answer_mask": torch.tensor([0, 0, 1, 1, 1, 1], dtype=torch.bool),
        },
        {
            "input_ids": torch.tensor([14, 15, 16, 63, 63, 19, 63, 21], dtype=torch.long),
            "attention_mask": torch.ones(8, dtype=torch.long),
            "labels": torch.tensor([-100, -100, -100, 22, 23, -100, 24, -100], dtype=torch.long),
            "loss_weight": torch.tensor([0.0, 0.0, 0.0, 0.25, 0.25, 0.0, 0.25, 0.0], dtype=torch.float32),
            "answer_mask": torch.tensor([0, 0, 0, 1, 1, 1, 1, 1], dtype=torch.bool),
        },
    ]


def _build_split(
    tied: bool,
    *,
    attn_implementation: str,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.nn.Module, torch.nn.Module]:
    hf_cfg = _tiny_llada_moe_config(tied=tied, attn_implementation=attn_implementation)
    te_cls = OMNI_ACCELERATED_MODEL_REGISTRY[TEXT_ENCODER]()
    llm_cls = OMNI_ACCELERATED_MODEL_REGISTRY[MOE_LLM]()
    te_cfg = LLADA_MOE_HF_LAYOUT.modules[TEXT_ENCODER].config_for(hf_cfg)
    llm_cfg = LLADA_MOE_HF_LAYOUT.modules[MOE_LLM].config_for(hf_cfg)
    llm_cfg._attn_implementation = attn_implementation
    llm_cfg.text_config._attn_implementation = attn_implementation

    torch.manual_seed(2026)
    te = te_cls(te_cfg).to(device=device, dtype=dtype)
    llm = llm_cls(llm_cfg).to(device=device, dtype=dtype)
    return te, llm


def _make_omni(te: torch.nn.Module, llm: torch.nn.Module) -> OmniModel:
    omni_cfg = OmniConfig(
        _module_entries={
            TEXT_ENCODER: {"model_path": TEXT_ENCODER},
            MOE_LLM: {"model_path": MOE_LLM},
        },
        training_graphs={"default": _TRAIN_GRAPH},
        generation_graphs={},
    )
    return OmniModel(omni_cfg, {TEXT_ENCODER: te, MOE_LLM: llm})


def _collect_dict(te: torch.nn.Module, llm: torch.nn.Module, *, grads: bool) -> dict[str, torch.Tensor]:
    def _full(t: torch.Tensor) -> torch.Tensor:
        return t.full_tensor().detach().clone() if isinstance(t, DTensor) else t.detach().clone()

    out: dict[str, torch.Tensor] = {}
    for mod_name, mod in ((TEXT_ENCODER, te), (MOE_LLM, llm)):
        for name, param in mod.named_parameters():
            target = param.grad if grads else param
            assert target is not None, (mod_name, name)
            out[f"{mod_name}.{name}"] = _full(target)
    return out


def _run_alignment_matrix(
    *,
    rank: int,
    world: int,
    device_type: str,
    device: torch.device,
    dtype: torch.dtype,
    attn_impls: tuple[str, ...],
    mp_policy: MixedPrecisionPolicy | None,
    loss_tol: tuple[float, float],
    grad_tol: tuple[float, float],
    step_tol: tuple[float, float],
) -> dict[str, dict]:
    fsdp_ps = _init_parallel_state(
        dp_size=world,
        dp_shard_size=world,
        ulysses_size=1,
        dp_mode="fsdp2",
        device_type=device_type,
        name="fsdp_dp2",
    )
    _init_parallel_state(dp_size=world, ulysses_size=1, dp_mode="ddp", device_type=device_type, name="ref_single")

    shard_extra = {"mp_policy": mp_policy} if mp_policy is not None else {}
    loss_atol, loss_rtol = loss_tol
    grad_atol, grad_rtol = grad_tol
    step_atol, step_rtol = step_tol

    samples = _align_samples()
    reports: dict[str, dict] = {}
    for attn_impl in attn_impls:
        for tied in (True, False):
            # Reference: 2 micro-batches (1 sample each) accumulated on 1 rank -> matches 2-rank DP aux_loss & CE mean
            ref_te, ref_llm = _build_split(tied=tied, attn_implementation=attn_impl, device=device, dtype=dtype)
            with use_parallel_state("ref_single"):
                ref_omni = _make_omni(ref_te, ref_llm)
                micro_batches = [
                    {
                        "conversation_list": [
                            [ConversationItem(type="text", value={k: v.clone() for k, v in s.items()})]
                        ]
                    }
                    for s in samples
                ]
                ref_te.on_micro_batches_ready(micro_batches)
                ref_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
                for mb in micro_batches:
                    l_mb = ref_omni.forward(mb, node_runner=TrainNodeRunner())["loss"]
                    l_mb.backward()
                    ref_loss = ref_loss + l_mb.detach().float()
                ref_grads = _collect_dict(ref_te, ref_llm, grads=True)
                torch.optim.AdamW(ref_te.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01, foreach=False).step()
                torch.optim.AdamW(ref_llm.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01, foreach=False).step()
                ref_stepped = _collect_dict(ref_te, ref_llm, grads=False)

            # Candidate: 2-rank FSDP2 over world=2
            te, llm = _build_split(tied=tied, attn_implementation=attn_impl, device=device, dtype=dtype)
            with use_parallel_state("fsdp_dp2"):
                fully_shard(te, mesh=fsdp_ps.fsdp_mesh, **shard_extra)
                for layer in llm.language_model.layers:
                    fully_shard(layer, mesh=fsdp_ps.fsdp_mesh, reshard_after_forward=True, **shard_extra)
                fully_shard(llm, mesh=fsdp_ps.fsdp_mesh, **shard_extra)

                omni = _make_omni(te, llm)
                local_conv = [[ConversationItem(type="text", value={k: v.clone() for k, v in samples[rank].items()})]]
                te.on_micro_batches_ready([{"conversation_list": local_conv}])
                loss = omni.forward({"conversation_list": local_conv}, node_runner=TrainNodeRunner())["loss"]
                loss.backward()

                global_loss = loss.detach().float().clone()
                dist.all_reduce(global_loss, op=dist.ReduceOp.SUM)
                global_loss = global_loss / world

                omni_grads = _collect_dict(te, llm, grads=True)
                torch.optim.AdamW(te.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01, foreach=False).step()
                torch.optim.AdamW(llm.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01, foreach=False).step()
                omni_stepped = _collect_dict(te, llm, grads=False)

            loss_match = torch.allclose(global_loss, ref_loss, atol=loss_atol, rtol=loss_rtol)
            grad_mismatches = [
                key
                for key, ref_g in ref_grads.items()
                if not torch.allclose(omni_grads[key].float(), ref_g.float(), atol=grad_atol, rtol=grad_rtol)
            ]
            step_mismatches = [
                key
                for key, ref_w in ref_stepped.items()
                if not torch.allclose(omni_stepped[key].float(), ref_w.float(), atol=step_atol, rtol=step_rtol)
            ]
            reports[f"{attn_impl}_{'tied' if tied else 'untied'}"] = {
                "loss_match": loss_match,
                "loss": float(global_loss),
                "ref_loss": float(ref_loss),
                "grad_mismatches": grad_mismatches,
                "step_mismatches": step_mismatches,
            }
    return reports


def _fsdp2_align_cpu_worker(rank: int, rendezvous: str, out_dir: str) -> None:
    world = 2
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", world_size=world, rank=rank)
    try:
        reports = _run_alignment_matrix(
            rank=rank,
            world=world,
            device_type="cpu",
            device=torch.device("cpu"),
            dtype=torch.float32,
            attn_impls=("eager", "sdpa"),
            mp_policy=None,
            loss_tol=(1e-5, 1e-5),
            grad_tol=(1e-4, 1e-4),
            step_tol=(1e-4, 1e-4),
        )
        Path(out_dir, f"rank{rank}.json").write_text(json.dumps(reports), encoding="utf-8")
    finally:
        clear_parallel_state()
        dist.destroy_process_group()


def _fsdp2_align_accelerator_worker(rank: int, rendezvous: str, out_dir: str) -> None:
    world = 2
    device_type = get_device_type()
    get_torch_device().set_device(rank)
    device = torch.device(f"{device_type}:{rank}")
    dist.init_process_group(get_dist_comm_backend(), init_method=f"file://{rendezvous}", world_size=world, rank=rank)
    try:
        has_fa2 = IS_NPU_AVAILABLE or importlib.util.find_spec("flash_attn") is not None
        attn_impls = ("flash_attention_2", "sdpa") if has_fa2 else ("sdpa",)
        mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        reports = _run_alignment_matrix(
            rank=rank,
            world=world,
            device_type=device_type,
            device=device,
            dtype=torch.bfloat16,
            attn_impls=attn_impls,
            mp_policy=mp_policy,
            loss_tol=(5e-3, 5e-3),
            grad_tol=(2e-2, 2e-2),
            step_tol=(1e-2, 1e-2),
        )
        Path(out_dir, f"rank{rank}.json").write_text(json.dumps(reports), encoding="utf-8")
    finally:
        clear_parallel_state()
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=_CI_CPU_2)
def test_llada_moe_omni_fsdp2_cpu_parity(tmp_path: Path):
    out_dir = tmp_path / "llada_moe_align_cpu"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp.spawn(_fsdp2_align_cpu_worker, args=(str(out_dir / "rendezvous"), str(out_dir)), nprocs=2, join=True)
    for rank in range(2):
        reports = json.loads((out_dir / f"rank{rank}.json").read_text(encoding="utf-8"))
        assert set(reports) == {"eager_tied", "eager_untied", "sdpa_tied", "sdpa_untied"}
        for mode, report in reports.items():
            assert report["loss_match"], (rank, mode, report)
            assert not report["grad_mismatches"], (rank, mode, report)
            assert not report["step_mismatches"], (rank, mode, report)


@pytest.mark.launch_plan(provider=_CI_ACCELERATOR_2)
@pytest.mark.skipif(
    not (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE) or runner_device_count() < 2,
    reason="requires >=2 CUDA or NPU devices",
)
def test_llada_moe_omni_fsdp2_accelerator_parity(tmp_path: Path):
    out_dir = tmp_path / "llada_moe_align_acc"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp.spawn(_fsdp2_align_accelerator_worker, args=(str(out_dir / "rendezvous"), str(out_dir)), nprocs=2, join=True)
    for rank in range(2):
        reports = json.loads((out_dir / f"rank{rank}.json").read_text(encoding="utf-8"))
        assert reports
        for mode, report in reports.items():
            assert report["loss_match"], (rank, mode, report)
            assert not report["grad_mismatches"], (rank, mode, report)
            assert not report["step_mismatches"], (rank, mode, report)
