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
"""2-rank FSDP2 parity for LLaDA-V's three-module SeedOmni graph (``llada_v_vision`` + ``llada_text_encoder`` + ``llada_v_llm``)."""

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
from veomni.models.seed_omni.modules.llada_v.hf_layout import LLADA_V_HF_LAYOUT
from veomni.models.seed_omni.modules.llada_v.llm.configuration import LLaDAVConfig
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

VISION = "llada_v_vision"
TEXT_ENCODER = "llada_text_encoder"
LLM = "llada_v_llm"

_TRAIN_GRAPH = [
    {"from": VISION, "to": LLM},
    {"from": f"{TEXT_ENCODER}.encode", "to": LLM},
    {"from": LLM, "to": f"{TEXT_ENCODER}.decode"},
    {"from": f"{TEXT_ENCODER}.decode", "to": "end"},
]


def _tiny_llada_v_config(attn_implementation: str) -> LLaDAVConfig:
    cfg = LLaDAVConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        mask_token_id=31,
        eos_token_id=3,
        pad_token_id=1,
        mm_hidden_size=16,
        mm_vision_select_layer=-1,
        vision_config={
            "model_type": "siglip_vision_model",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "image_size": 8,
            "patch_size": 4,
            "vision_use_head": False,
        },
    )
    cfg._attn_implementation = attn_implementation
    if getattr(cfg, "vision_config", None) is not None:
        cfg.vision_config._attn_implementation = attn_implementation
    return cfg


def _align_conversations(image_seq_len: int) -> list[list[ConversationItem]]:
    g = torch.Generator().manual_seed(1234)
    img0 = torch.randn(3, 8, 8, generator=g)
    img1 = torch.randn(3, 8, 8, generator=g)
    del image_seq_len

    def _mk_text(ids, labels, weights, ans):
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "loss_weight": torch.tensor(weights, dtype=torch.float32),
            "answer_mask": torch.tensor(ans, dtype=torch.bool),
        }

    return [
        [
            ConversationItem(type="text", value=_mk_text([2], [-100], [0.0], [False]), role="user"),
            ConversationItem(type="image", value=img0, role="user"),
            ConversationItem(
                type="text",
                value=_mk_text([5, 31, 31], [-100, 6, 7], [0.0, 0.5, 0.5], [True, True, True]),
                role="assistant",
            ),
        ],
        [
            ConversationItem(type="text", value=_mk_text([2], [-100], [0.0], [False]), role="user"),
            ConversationItem(type="image", value=img1, role="user"),
            ConversationItem(
                type="text",
                value=_mk_text(
                    [8, 12, 31, 31, 31],
                    [-100, -100, 9, 10, 11],
                    [0.0, 0.0, 1 / 3, 1 / 3, 1 / 3],
                    [False, True, True, True, True],
                ),
                role="assistant",
            ),
        ],
    ]


def _clone_conv(conv: list[list[ConversationItem]]) -> list[list[ConversationItem]]:
    out = []
    for sample in conv:
        cloned = []
        for it in sample:
            val = {k: v.clone() for k, v in it.value.items()} if isinstance(it.value, dict) else it.value.clone()
            cloned.append(ConversationItem(type=it.type, value=val, role=it.role, meta=dict(it.meta)))
        out.append(cloned)
    return out


def _build_split(
    *,
    attn_implementation: str,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module]:
    hf_cfg = _tiny_llada_v_config(attn_implementation=attn_implementation)
    vis_cls = OMNI_ACCELERATED_MODEL_REGISTRY[VISION]()
    te_cls = OMNI_ACCELERATED_MODEL_REGISTRY[TEXT_ENCODER]()
    llm_cls = OMNI_ACCELERATED_MODEL_REGISTRY[LLM]()

    vis_cfg = LLADA_V_HF_LAYOUT.modules[VISION].config_for(hf_cfg)
    vis_cfg._attn_implementation = attn_implementation
    if isinstance(getattr(vis_cfg, "vision_config", None), dict):
        vis_cfg.vision_config["attn_implementation"] = attn_implementation
    elif getattr(vis_cfg, "vision_config", None) is not None:
        vis_cfg.vision_config._attn_implementation = attn_implementation
    te_cfg = LLADA_V_HF_LAYOUT.modules[TEXT_ENCODER].config_for(hf_cfg)
    llm_cfg = LLADA_V_HF_LAYOUT.modules[LLM].config_for(hf_cfg)
    llm_cfg._attn_implementation = attn_implementation
    llm_cfg.text_config._attn_implementation = attn_implementation

    torch.manual_seed(2026)
    vision = vis_cls(vis_cfg).to(device=device, dtype=dtype)
    te = te_cls(te_cfg).to(device=device, dtype=dtype)
    llm = llm_cls(llm_cfg).to(device=device, dtype=dtype)
    return vision, te, llm


def _make_omni(vision: torch.nn.Module, te: torch.nn.Module, llm: torch.nn.Module) -> OmniModel:
    omni_cfg = OmniConfig(
        _module_entries={
            VISION: {"model_path": VISION},
            TEXT_ENCODER: {"model_path": TEXT_ENCODER},
            LLM: {"model_path": LLM},
        },
        training_graphs={"default": _TRAIN_GRAPH},
        generation_graphs={},
    )
    return OmniModel(omni_cfg, {VISION: vision, TEXT_ENCODER: te, LLM: llm})


def _collect_dict(
    vision: torch.nn.Module, te: torch.nn.Module, llm: torch.nn.Module, *, grads: bool
) -> dict[str, torch.Tensor]:
    def _full(t: torch.Tensor) -> torch.Tensor:
        return t.full_tensor().detach().clone() if isinstance(t, DTensor) else t.detach().clone()

    out: dict[str, torch.Tensor] = {}
    for mod_name, mod in ((VISION, vision), (TEXT_ENCODER, te), (LLM, llm)):
        for name, param in mod.named_parameters():
            target = param.grad if grads else param
            if target is None:
                continue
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

    reports: dict[str, dict] = {}
    for attn_impl in attn_impls:
        ref_vis, ref_te, ref_llm = _build_split(attn_implementation=attn_impl, device=device, dtype=dtype)
        convs = _align_conversations(image_seq_len=ref_vis.image_seq_len)

        with use_parallel_state("ref_single"):
            ref_omni = _make_omni(ref_vis, ref_te, ref_llm)
            all_conv = _clone_conv(convs)
            ref_te.on_micro_batches_ready([{"conversation_list": all_conv}])
            ref_loss = ref_omni.forward({"conversation_list": all_conv}, node_runner=TrainNodeRunner())["loss"]
            ref_loss.backward()
            ref_grads = _collect_dict(ref_vis, ref_te, ref_llm, grads=True)
            for mod in (ref_vis, ref_te, ref_llm):
                torch.optim.AdamW(mod.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01, foreach=False).step()
            ref_stepped = _collect_dict(ref_vis, ref_te, ref_llm, grads=False)

        vision, te, llm = _build_split(attn_implementation=attn_impl, device=device, dtype=dtype)
        with use_parallel_state("fsdp_dp2"):
            for layer in vision.vision_model.encoder.layers:
                fully_shard(layer, mesh=fsdp_ps.fsdp_mesh, reshard_after_forward=True, **shard_extra)
            fully_shard(vision, mesh=fsdp_ps.fsdp_mesh, **shard_extra)
            fully_shard(te, mesh=fsdp_ps.fsdp_mesh, **shard_extra)
            for layer in llm.language_model.layers:
                fully_shard(layer, mesh=fsdp_ps.fsdp_mesh, reshard_after_forward=True, **shard_extra)
            fully_shard(llm, mesh=fsdp_ps.fsdp_mesh, **shard_extra)

            omni = _make_omni(vision, te, llm)
            local_conv = _clone_conv([convs[rank]])
            te.on_micro_batches_ready([{"conversation_list": local_conv}])
            loss = omni.forward({"conversation_list": local_conv}, node_runner=TrainNodeRunner())["loss"]
            loss.backward()

            global_loss = loss.detach().float().clone()
            dist.all_reduce(global_loss, op=dist.ReduceOp.SUM)
            global_loss = global_loss / world

            omni_grads = _collect_dict(vision, te, llm, grads=True)
            for mod in (vision, te, llm):
                torch.optim.AdamW(mod.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01, foreach=False).step()
            omni_stepped = _collect_dict(vision, te, llm, grads=False)

        loss_match = torch.allclose(global_loss, ref_loss.detach().float(), atol=loss_atol, rtol=loss_rtol)
        grad_mismatches = [
            key
            for key, ref_g in ref_grads.items()
            if key not in omni_grads
            or not torch.allclose(omni_grads[key].float(), ref_g.float(), atol=grad_atol, rtol=grad_rtol)
        ]
        step_mismatches = [
            key
            for key, ref_w in ref_stepped.items()
            if not torch.allclose(omni_stepped[key].float(), ref_w.float(), atol=step_atol, rtol=step_rtol)
        ]
        reports[attn_impl] = {
            "loss_match": loss_match,
            "loss": float(global_loss),
            "ref_loss": float(ref_loss.detach().float()),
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
            grad_tol=(8e-2, 3e-2),
            step_tol=(1e-2, 1e-2),
        )
        Path(out_dir, f"rank{rank}.json").write_text(json.dumps(reports), encoding="utf-8")
    finally:
        clear_parallel_state()
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=_CI_CPU_2)
def test_llada_v_omni_fsdp2_cpu_parity(tmp_path: Path):
    out_dir = tmp_path / "llada_v_align_cpu"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp.spawn(_fsdp2_align_cpu_worker, args=(str(out_dir / "rendezvous"), str(out_dir)), nprocs=2, join=True)
    for rank in range(2):
        reports = json.loads((out_dir / f"rank{rank}.json").read_text(encoding="utf-8"))
        assert set(reports) == {"eager", "sdpa"}
        for mode, report in reports.items():
            assert report["loss_match"], (rank, mode, report)
            assert not report["grad_mismatches"], (rank, mode, report)
            assert not report["step_mismatches"], (rank, mode, report)


@pytest.mark.launch_plan(provider=_CI_ACCELERATOR_2)
@pytest.mark.skipif(
    not (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE) or runner_device_count() < 2,
    reason="requires >=2 CUDA or NPU devices",
)
def test_llada_v_omni_fsdp2_accelerator_parity(tmp_path: Path):
    out_dir = tmp_path / "llada_v_align_acc"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp.spawn(_fsdp2_align_accelerator_worker, args=(str(out_dir / "rendezvous"), str(out_dir)), nprocs=2, join=True)
    for rank in range(2):
        reports = json.loads((out_dir / f"rank{rank}.json").read_text(encoding="utf-8"))
        assert reports
        for mode, report in reports.items():
            assert report["loss_match"], (rank, mode, report)
            assert not report["grad_mismatches"], (rank, mode, report)
            assert not report["step_mismatches"], (rank, mode, report)
