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
"""2-rank FSDP2 parity for DiffusionGemma's 3-module 6-edge SeedOmni graph."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_device_count
from tests.tools.training_utils import make_eager_ops_config
from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state, use_parallel_state
from veomni.models.seed_omni import OMNI_ACCELERATED_MODEL_REGISTRY
from veomni.models.seed_omni.accelerated.utils.executor import TrainNodeRunner
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.diffusion_gemma.hf_layout import DIFFUSION_GEMMA_HF_LAYOUT
from veomni.models.seed_omni.modules.diffusion_gemma.llm.configuration import (
    DiffusionGemmaConfig,
    DiffusionGemmaTextConfig,
)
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

VISION = "diffusion_gemma_vision"
TEXT_ENCODER = "diffusion_gemma_text_encoder"
LLM = "diffusion_gemma_llm"

_TRAIN_GRAPH = [
    {"from": f"{TEXT_ENCODER}.encode", "to": VISION},
    {"from": VISION, "to": f"{LLM}.self_cond"},
    {"from": f"{LLM}.self_cond", "to": f"{TEXT_ENCODER}.soft_embed"},
    {"from": f"{TEXT_ENCODER}.soft_embed", "to": f"{LLM}.forward"},
    {"from": f"{LLM}.forward", "to": f"{TEXT_ENCODER}.decode"},
    {"from": f"{TEXT_ENCODER}.decode", "to": "end"},
]


def _tiny_dg_config(
    *,
    attn_implementation: str,
    self_conditioning_prob: float,
    with_vision: bool,
) -> DiffusionGemmaConfig:
    ops = make_eager_ops_config(attn_implementation=attn_implementation)
    canvas_batching = "serial" if with_vision else "flat_seq_pack"
    text_cfg = DiffusionGemmaTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=8,
        global_head_dim=8,
        max_position_embeddings=64,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=16,
        use_bidirectional_attention="vision",
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=1,
        tie_word_embeddings=True,
        self_conditioning_prob=self_conditioning_prob,
        canvas_batching=canvas_batching,
        canvas_length=4,
        encoder_ar_loss=True,
        ops_implementation=ops,
    )
    text_cfg._attn_implementation = attn_implementation
    vision_cfg = (
        {
            "model_type": "gemma4_vision",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "head_dim": 8,
            "patch_size": 4,
            "pooling_kernel_size": 2,
            "position_embedding_size": 16,
            "standardize": False,
        }
        if with_vision
        else None
    )
    cfg = DiffusionGemmaConfig(
        text_config=text_cfg,
        vision_config=vision_cfg,
        image_token_id=50,
        tie_word_embeddings=True,
        mask_token_id=63,
        canvas_length=4,
        canvas_batching=canvas_batching,
        self_conditioning_prob=self_conditioning_prob,
        encoder_ar_loss=True,
        ops_implementation=ops,
    )
    cfg._attn_implementation = attn_implementation
    if cfg.vision_config is not None:
        cfg.vision_config._attn_implementation = attn_implementation
    return cfg


def _align_raw_features(cfg: DiffusionGemmaConfig, *, with_vision: bool) -> list[dict[str, torch.Tensor]]:
    g = torch.Generator().manual_seed(567)
    if with_vision:
        img_tok = cfg.image_token_id
        grid = 4
        coords = torch.stack(torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij"), dim=-1)
        pos_grid = coords.reshape(1, grid * grid, 2).contiguous()
        patch_dim = cfg.vision_config.patch_size**2 * 3
        pv0 = torch.randn(1, grid * grid, patch_dim, generator=g)
        pv1 = torch.randn(1, grid * grid, patch_dim, generator=g)
        s0 = {
            "input_ids": torch.tensor([2, img_tok, img_tok, img_tok, img_tok, 10, 11, 12, 13], dtype=torch.long),
            "attention_mask": torch.ones(9, dtype=torch.long),
            "encoder_prompt_mask": torch.tensor([1, 1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.bool),
            "mm_token_type_ids": torch.tensor([0, 1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.long),
            "pixel_values": pv0,
            "image_position_ids": pos_grid.clone(),
            "decoder_input_ids": torch.tensor([[63, 11, 63, 13]], dtype=torch.long),
            "labels": torch.tensor([[10, -100, 12, -100]], dtype=torch.long),
            "loss_weight": torch.tensor([[0.5, 0.0, 0.5, 0.0]], dtype=torch.float32),
            "decoder_context_mask": torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.bool),
        }
        s1 = {
            "input_ids": torch.tensor([2, img_tok, img_tok, img_tok, img_tok, 20, 21, 22, 23, 24], dtype=torch.long),
            "attention_mask": torch.ones(10, dtype=torch.long),
            "encoder_prompt_mask": torch.tensor([1, 1, 1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.bool),
            "mm_token_type_ids": torch.tensor([0, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=torch.long),
            "pixel_values": pv1,
            "image_position_ids": pos_grid.clone(),
            "decoder_input_ids": torch.tensor([[21, 63, 63, 24]], dtype=torch.long),
            "labels": torch.tensor([[-100, 22, 23, -100]], dtype=torch.long),
            "loss_weight": torch.tensor([[0.0, 0.5, 0.5, 0.0]], dtype=torch.float32),
            "decoder_context_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.bool),
        }
    else:
        s0 = {
            "input_ids": torch.tensor([2, 10, 11, 12, 13, 14, 15, 16], dtype=torch.long),
            "attention_mask": torch.ones(8, dtype=torch.long),
            "encoder_prompt_mask": torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.bool),
            "decoder_input_ids": torch.tensor([[63, 14, 63, 16]], dtype=torch.long),
            "labels": torch.tensor([[13, -100, 15, -100]], dtype=torch.long),
            "loss_weight": torch.tensor([[0.5, 0.0, 0.5, 0.0]], dtype=torch.float32),
            "decoder_context_mask": torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.bool),
        }
        s1 = {
            "input_ids": torch.tensor([2, 20, 21, 22, 23, 24, 25, 26, 27], dtype=torch.long),
            "attention_mask": torch.ones(9, dtype=torch.long),
            "encoder_prompt_mask": torch.tensor([1, 1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.bool),
            "decoder_input_ids": torch.tensor([[24, 63, 63, 27]], dtype=torch.long),
            "labels": torch.tensor([[-100, 25, 26, -100]], dtype=torch.long),
            "loss_weight": torch.tensor([[0.0, 0.5, 0.5, 0.0]], dtype=torch.float32),
            "decoder_context_mask": torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.bool),
        }
    return [s0, s1]


def _build_split(
    *,
    attn_implementation: str,
    self_conditioning_prob: float,
    with_vision: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[DiffusionGemmaConfig, torch.nn.Module, torch.nn.Module, torch.nn.Module]:
    hf_cfg = _tiny_dg_config(
        attn_implementation=attn_implementation,
        self_conditioning_prob=self_conditioning_prob,
        with_vision=with_vision,
    )
    vis_cls = OMNI_ACCELERATED_MODEL_REGISTRY[VISION]()
    te_cls = OMNI_ACCELERATED_MODEL_REGISTRY[TEXT_ENCODER]()
    llm_cls = OMNI_ACCELERATED_MODEL_REGISTRY[LLM]()

    vis_cfg = DIFFUSION_GEMMA_HF_LAYOUT.modules[VISION].config_for(hf_cfg)
    vis_cfg._attn_implementation = attn_implementation
    if vis_cfg.vision_config is not None:
        vis_cfg.vision_config._attn_implementation = attn_implementation
    te_cfg = DIFFUSION_GEMMA_HF_LAYOUT.modules[TEXT_ENCODER].config_for(hf_cfg)
    llm_cfg = DIFFUSION_GEMMA_HF_LAYOUT.modules[LLM].config_for(hf_cfg)
    llm_cfg._attn_implementation = attn_implementation
    llm_cfg.backbone_config._attn_implementation = attn_implementation
    llm_cfg.backbone_config.text_config._attn_implementation = attn_implementation

    torch.manual_seed(2026)
    vision = vis_cls(vis_cfg).to(device=device, dtype=dtype)
    te = te_cls(te_cfg).to(device=device, dtype=dtype)
    llm = llm_cls(llm_cfg).to(device=device, dtype=dtype)
    return hf_cfg, vision, te, llm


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
    attn_implementation: str,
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
    for with_vision in (False, True):
        for sc_prob in (0.0, 1.0):
            hf_cfg, ref_vis, ref_te, ref_llm = _build_split(
                attn_implementation=attn_implementation,
                self_conditioning_prob=sc_prob,
                with_vision=with_vision,
                device=device,
                dtype=dtype,
            )
            raw_samples = _align_raw_features(hf_cfg, with_vision=with_vision)

            # Reference: 2 micro-batches on 1 unsharded rank
            with use_parallel_state("ref_single"):
                ref_omni = _make_omni(ref_vis, ref_te, ref_llm)
                micro_batches = []
                for s in raw_samples:
                    s_copy = {k: v.clone() for k, v in s.items()}
                    if "pixel_values" in s_copy:
                        s_copy["pixel_values"] = s_copy["pixel_values"].to(dtype=dtype)
                    micro_batches.append({"conversation_list": [[ConversationItem(type="text", value=s_copy)]]})
                ref_te.on_step_context(seed=7, global_step=1)
                ref_te.on_micro_batches_ready(micro_batches)
                ref_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
                for mb in micro_batches:
                    l_mb = ref_omni.forward(mb, node_runner=TrainNodeRunner())["loss"]
                    l_mb.backward()
                    ref_loss = ref_loss + l_mb.detach().float()
                ref_grads = _collect_dict(ref_vis, ref_te, ref_llm, grads=True)
                for mod in (ref_vis, ref_te, ref_llm):
                    if any(True for _ in mod.parameters()):
                        torch.optim.AdamW(mod.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01, foreach=False).step()
                ref_stepped = _collect_dict(ref_vis, ref_te, ref_llm, grads=False)

            # Candidate: 2-rank FSDP2 over world=2
            _, vision, te, llm = _build_split(
                attn_implementation=attn_implementation,
                self_conditioning_prob=sc_prob,
                with_vision=with_vision,
                device=device,
                dtype=dtype,
            )
            with use_parallel_state("fsdp_dp2"):
                if with_vision and vision.vision_tower is not None:
                    for layer in vision.vision_tower.encoder.layers:
                        fully_shard(layer, mesh=fsdp_ps.fsdp_mesh, reshard_after_forward=True, **shard_extra)
                    fully_shard(vision, mesh=fsdp_ps.fsdp_mesh, **shard_extra)
                fully_shard(te, mesh=fsdp_ps.fsdp_mesh, **shard_extra)
                for layer in llm.decoder.layers:
                    fully_shard(layer, mesh=fsdp_ps.fsdp_mesh, reshard_after_forward=True, **shard_extra)
                fully_shard(llm, mesh=fsdp_ps.fsdp_mesh, **shard_extra)

                omni = _make_omni(vision, te, llm)
                local_sample = {k: v.clone() for k, v in raw_samples[rank].items()}
                if "pixel_values" in local_sample:
                    local_sample["pixel_values"] = local_sample["pixel_values"].to(dtype=dtype)
                local_conv = [[ConversationItem(type="text", value=local_sample)]]
                te.on_step_context(seed=7, global_step=1)
                te.on_micro_batches_ready([{"conversation_list": local_conv}])
                loss = omni.forward({"conversation_list": local_conv}, node_runner=TrainNodeRunner())["loss"]
                loss.backward()

                global_loss = loss.detach().float().clone()
                dist.all_reduce(global_loss, op=dist.ReduceOp.SUM)
                global_loss = global_loss / world

                omni_grads = _collect_dict(vision, te, llm, grads=True)
                for mod in (vision, te, llm):
                    if any(True for _ in mod.parameters()):
                        torch.optim.AdamW(mod.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01, foreach=False).step()
                omni_stepped = _collect_dict(vision, te, llm, grads=False)

            loss_match = torch.allclose(global_loss, ref_loss, atol=loss_atol, rtol=loss_rtol)
            grad_mismatches = [
                key
                for key, ref_g in ref_grads.items()
                if key not in omni_grads
                or not torch.allclose(omni_grads[key].float(), ref_g.float(), atol=grad_atol, rtol=grad_rtol)
            ]
            step_mismatches = [
                key
                for key, ref_w in ref_stepped.items()
                if key in omni_stepped
                and not torch.allclose(omni_stepped[key].float(), ref_w.float(), atol=step_atol, rtol=step_rtol)
            ]
            reports[f"{'vlm' if with_vision else 'text'}_sc{int(sc_prob)}"] = {
                "loss_match": loss_match,
                "loss": float(global_loss),
                "ref_loss": float(ref_loss),
                "grad_mismatches": grad_mismatches,
                "step_mismatches": step_mismatches,
                "checked_grads": len(ref_grads),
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
            attn_implementation="sdpa",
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
        mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        reports = _run_alignment_matrix(
            rank=rank,
            world=world,
            device_type=device_type,
            device=device,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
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
def test_diffusion_gemma_omni_fsdp2_cpu_parity(tmp_path: Path):
    out_dir = tmp_path / "dg_align_cpu"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp.spawn(_fsdp2_align_cpu_worker, args=(str(out_dir / "rendezvous"), str(out_dir)), nprocs=2, join=True)
    for rank in range(2):
        reports = json.loads((out_dir / f"rank{rank}.json").read_text(encoding="utf-8"))
        assert set(reports) == {"text_sc0", "text_sc1", "vlm_sc0", "vlm_sc1"}
        for mode, report in reports.items():
            assert report["loss_match"], (rank, mode, report)
            assert not report["grad_mismatches"], (rank, mode, report)
            assert not report["step_mismatches"], (rank, mode, report)
            assert report["checked_grads"] > 0


@pytest.mark.launch_plan(provider=_CI_ACCELERATOR_2)
@pytest.mark.skipif(
    not (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE) or runner_device_count() < 2,
    reason="requires >=2 CUDA or NPU devices",
)
def test_diffusion_gemma_omni_fsdp2_accelerator_parity(tmp_path: Path):
    out_dir = tmp_path / "dg_align_acc"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp.spawn(_fsdp2_align_accelerator_worker, args=(str(out_dir / "rendezvous"), str(out_dir)), nprocs=2, join=True)
    for rank in range(2):
        reports = json.loads((out_dir / f"rank{rank}.json").read_text(encoding="utf-8"))
        assert set(reports) == {"text_sc0", "text_sc1", "vlm_sc0", "vlm_sc1"}
        for mode, report in reports.items():
            assert report["loss_match"], (rank, mode, report)
            assert not report["grad_mismatches"], (rank, mode, report)
            assert not report["step_mismatches"], (rank, mode, report)
            assert report["checked_grads"] > 0
