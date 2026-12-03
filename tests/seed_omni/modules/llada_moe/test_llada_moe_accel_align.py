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
"""Full LLaDA-MoE SeedOmni parity against monolithic ``LLaDAMoEForCausalLM``.

Checks that the two-module SeedOmni graph
(``llada_text_encoder.encode -> llada_moe_llm -> llada_text_encoder.decode``)
with fused MoE expert weights under 2-rank FSDP2 matches the monolithic
``LLaDAMoEForCausalLM`` reference (with ``output_router_logits=True`` and
``router_aux_loss_coef > 0``) on:

- global total loss (masked-diffusion CE + ``router_aux_loss_coef * aux_loss``),
- every parameter gradient (including splitting fused ``gate_up_proj`` and
  ``down_proj`` gradients back to per-expert monolithic keys),
- AdamW parameter updates,

for both tied and untied output heads, on CPU/Gloo (FP32) and 2-device
accelerator NCCL/HCCL (BF16 with SDPA and FlashAttention-2 when installed), plus
exact token-for-token greedy low-confidence denoising generation parity.
"""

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
from veomni.data.data_collator import add_flash_attention_kwargs_from_position_ids
from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state, use_parallel_state
from veomni.models.seed_omni import OMNI_ACCELERATED_MODEL_REGISTRY
from veomni.models.seed_omni.accelerated.utils.executor import TrainNodeRunner
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.llada_moe.hf_layout import LLADA_MOE_HF_LAYOUT
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.models.transformers.llada_moe.configuration_llada_moe import LLaDAMoEConfig
from veomni.models.transformers.llada_moe.modeling_llada_moe import LLaDAMoEForCausalLM
from veomni.utils.device import (
    IS_CUDA_AVAILABLE,
    IS_NPU_AVAILABLE,
    get_device_type,
    get_dist_comm_backend,
    get_torch_device,
)


_CI_CPU_1 = LaunchSpec(nproc=1, device="cpu")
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


def _pack_ref_batch(samples: list[dict[str, torch.Tensor]], device: torch.device) -> dict[str, torch.Tensor]:
    ids = [s["input_ids"].to(device) for s in samples]
    attn = [s["attention_mask"].to(device) for s in samples]
    labels = [s["labels"].to(device) for s in samples]
    weights = [s["loss_weight"].to(device) for s in samples]
    pos = [torch.arange(int(x.numel()), device=device, dtype=torch.long) for x in ids]
    packed: dict[str, torch.Tensor] = {
        "input_ids": torch.cat(ids).unsqueeze(0),
        "attention_mask": torch.cat(attn).unsqueeze(0),
        "labels": torch.cat(labels).unsqueeze(0),
        "loss_weight": torch.cat(weights).unsqueeze(0),
        "position_ids": torch.cat(pos).unsqueeze(0),
    }
    add_flash_attention_kwargs_from_position_ids(packed)
    return packed


def _build_monolithic_and_split(
    tied: bool,
    *,
    attn_implementation: str,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[LLaDAMoEForCausalLM, torch.nn.Module, torch.nn.Module]:
    hf_cfg = _tiny_llada_moe_config(tied=tied, attn_implementation=attn_implementation)
    torch.manual_seed(2026)
    monolithic = LLaDAMoEForCausalLM(hf_cfg).to(device=device, dtype=dtype)

    te_cls = OMNI_ACCELERATED_MODEL_REGISTRY[TEXT_ENCODER]()
    llm_cls = OMNI_ACCELERATED_MODEL_REGISTRY[MOE_LLM]()

    te_cfg = LLADA_MOE_HF_LAYOUT.modules[TEXT_ENCODER].config_for(hf_cfg)
    llm_cfg = LLADA_MOE_HF_LAYOUT.modules[MOE_LLM].config_for(hf_cfg)
    llm_cfg._attn_implementation = attn_implementation
    llm_cfg.text_config._attn_implementation = attn_implementation

    text_encoder = te_cls(te_cfg).to(device=device, dtype=dtype)
    llm = llm_cls(llm_cfg).to(device=device, dtype=dtype)

    te_sd: dict[str, torch.Tensor] = {}
    llm_sd: dict[str, torch.Tensor] = {}
    for key, val in monolithic.state_dict().items():
        routed = LLADA_MOE_HF_LAYOUT.route(key)
        assert routed is not None, f"Unrouted HF key: {key}"
        mod_name, mod_key = routed
        if mod_name == TEXT_ENCODER:
            if tied and mod_key == "lm_head.weight":
                continue
            te_sd[mod_key] = val.detach().clone()
        elif mod_name == MOE_LLM:
            llm_sd[mod_key] = val.detach().clone()

    text_encoder.load_state_dict(te_sd, strict=True)
    llm.load_state_dict(llm_sd, strict=True)
    return monolithic, text_encoder, llm


def _collect_omni_as_source_dict(
    text_encoder: torch.nn.Module,
    llm: torch.nn.Module,
    hf_cfg: LLaDAMoEConfig,
    *,
    grads: bool,
) -> dict[str, torch.Tensor]:
    """Gather all parameters or gradients and map keys back to monolithic ``LLaDAMoEForCausalLM``."""
    del hf_cfg

    def _full(t: torch.Tensor) -> torch.Tensor:
        return t.full_tensor().detach().clone() if isinstance(t, DTensor) else t.detach().clone()

    out: dict[str, torch.Tensor] = {}
    for mod_name, mod in ((TEXT_ENCODER, text_encoder), (MOE_LLM, llm)):
        for name, param in mod.named_parameters():
            src_key = LLADA_MOE_HF_LAYOUT.source_key(mod_name, name)
            assert src_key is not None, (mod_name, name)
            target = param.grad if grads else param
            assert target is not None, (mod_name, name)
            out[src_key] = _full(target)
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
            monolithic_ref, te, llm = _build_monolithic_and_split(
                tied=tied,
                attn_implementation=attn_impl,
                device=device,
                dtype=dtype,
            )
            hf_cfg = monolithic_ref.config

            # Reference: match 2-rank DP semantics (each rank computes local CE / global_B +
            # coef * local_aux_loss, then DP averages gradients across the 2 ranks).
            with use_parallel_state("ref_single"):
                monolithic_ref.zero_grad()
                ref_losses: list[torch.Tensor] = []
                for sample in samples:
                    ref_batch = _pack_ref_batch([sample], device=device)
                    ref_out = monolithic_ref(
                        input_ids=ref_batch["input_ids"],
                        attention_mask=ref_batch["attention_mask"],
                        position_ids=ref_batch["position_ids"],
                        cu_seq_lens_q=ref_batch["cu_seq_lens_q"],
                        cu_seq_lens_k=ref_batch["cu_seq_lens_k"],
                        max_length_q=ref_batch["max_length_q"],
                        max_length_k=ref_batch["max_length_k"],
                        labels=ref_batch["labels"],
                        loss_weight=ref_batch["loss_weight"],
                        output_router_logits=True,
                        use_cache=False,
                    )
                    assert ref_out.aux_loss is not None
                    # Contribution to the DP-averaged step objective:
                    # (CE_r / global_B * world + coef * aux_r) / world = CE_r / global_B + coef * aux_r / world
                    step_contrib = ref_out.loss / len(samples) + hf_cfg.router_aux_loss_coef * ref_out.aux_loss / world
                    step_contrib.backward()
                    ref_losses.append(step_contrib.detach().float())
                ref_loss = sum(ref_losses)
                ref_grads = {
                    name: param.grad.detach().clone()
                    for name, param in monolithic_ref.named_parameters()
                    if param.grad is not None
                }
                ref_opt = torch.optim.AdamW(
                    monolithic_ref.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01, foreach=False
                )
                ref_opt.step()
                ref_stepped = {name: param.detach().clone() for name, param in monolithic_ref.named_parameters()}

            # Candidate: 2-module SeedOmni graph wrapped with FSDP2 over world=2.
            with use_parallel_state("fsdp_dp2"):
                fully_shard(te, mesh=fsdp_ps.fsdp_mesh, **shard_extra)
                for layer in llm.language_model.layers:
                    fully_shard(layer, mesh=fsdp_ps.fsdp_mesh, reshard_after_forward=True, **shard_extra)
                fully_shard(llm, mesh=fsdp_ps.fsdp_mesh, **shard_extra)

                omni_cfg = OmniConfig(
                    _module_entries={
                        TEXT_ENCODER: {"model_path": TEXT_ENCODER},
                        MOE_LLM: {"model_path": MOE_LLM},
                    },
                    training_graphs={"default": _TRAIN_GRAPH},
                    generation_graphs={},
                )
                omni = OmniModel(omni_cfg, {TEXT_ENCODER: te, MOE_LLM: llm})

                local_conv = [[ConversationItem(type="text", value={k: v.clone() for k, v in samples[rank].items()})]]
                te.on_micro_batches_ready([{"conversation_list": local_conv}])
                loss = omni.forward({"conversation_list": local_conv}, node_runner=TrainNodeRunner())["loss"]
                loss.backward()

                global_loss = loss.detach().float().clone()
                dist.all_reduce(global_loss, op=dist.ReduceOp.SUM)
                global_loss = global_loss / world

                omni_grads = _collect_omni_as_source_dict(te, llm, hf_cfg, grads=True)
                te_opt = torch.optim.AdamW(te.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01, foreach=False)
                llm_opt = torch.optim.AdamW(llm.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01, foreach=False)
                te_opt.step()
                llm_opt.step()
                omni_stepped = _collect_omni_as_source_dict(te, llm, hf_cfg, grads=False)

            loss_match = torch.allclose(global_loss, ref_loss.float(), atol=loss_atol, rtol=loss_rtol)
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
            mode_key = f"{attn_impl}_{'tied' if tied else 'untied'}"
            reports[mode_key] = {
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
def test_llada_moe_omni_graph_matches_monolithic_under_fsdp2_cpu(tmp_path: Path):
    """2-module LLaDA-MoE graph (with fused experts + router aux loss) under 2-rank CPU FSDP2
    matches monolithic LLaDAMoEForCausalLM on loss, every parameter gradient, and AdamW updates."""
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
def test_llada_moe_omni_graph_matches_monolithic_under_fsdp2_accelerator(tmp_path: Path):
    """2-module LLaDA-MoE graph under 2-rank GPU/NPU FSDP2 (BF16, SDPA + FA2) matches monolithic."""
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


def _monolithic_llada_moe_denoise(
    model: LLaDAMoEForCausalLM,
    prompt_ids: torch.Tensor,
    *,
    gen_length: int,
    steps: int,
    mask_id: int,
    eos_id: int,
) -> list[int]:
    prompt_len = int(prompt_ids.numel())
    x = torch.full((prompt_len + gen_length,), mask_id, dtype=torch.long)
    x[:prompt_len] = prompt_ids
    base, rem = divmod(gen_length, steps)
    schedule = [base + 1 if i < rem else base for i in range(steps)]
    with torch.no_grad():
        for step_idx in range(steps):
            logits = model(input_ids=x.unsqueeze(0), attention_mask=torch.ones(1, x.numel(), dtype=torch.long)).logits[
                0
            ]
            span = logits[prompt_len:].float()
            xb = x[prompt_len:]
            active = xb == mask_id
            x0 = span.argmax(dim=-1)
            conf = torch.softmax(span, dim=-1).gather(-1, x0.unsqueeze(-1)).squeeze(-1)
            conf = torch.where(active, conf, torch.full_like(conf, torch.finfo(conf.dtype).min))
            kk = min(schedule[step_idx], int(active.sum().item()))
            if kk > 0:
                chosen = torch.topk(conf, kk).indices
                xb = xb.clone()
                xb[chosen] = x0[chosen]
                x[prompt_len:] = xb
            if not bool((x[prompt_len:] == mask_id).any()):
                break
            eos_hits = (x[prompt_len:] == eos_id).nonzero(as_tuple=True)[0]
            if len(eos_hits) > 0 and bool((x[prompt_len : prompt_len + int(eos_hits[0])] != mask_id).all()):
                break
    gen_ids = x[prompt_len:].tolist()
    if mask_id in gen_ids:
        gen_ids = gen_ids[: gen_ids.index(mask_id)]
    if eos_id in gen_ids:
        gen_ids = gen_ids[: gen_ids.index(eos_id)]
    return gen_ids


@pytest.mark.launch_plan(provider=_CI_CPU_1)
@pytest.mark.parametrize("tied", [True, False])
def test_llada_moe_two_module_generation_matches_monolithic_token_for_token(tied: bool):
    """2-module ``OmniModel.generate`` produces the exact same token sequence as monolithic LLaDA-MoE."""
    monolithic, te, llm = _build_monolithic_and_split(
        tied=tied,
        attn_implementation="eager",
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    monolithic.eval()
    te.eval()
    llm.eval()

    prompt_ids = torch.tensor([5, 11, 17, 23, 29], dtype=torch.long)
    ref_ids = _monolithic_llada_moe_denoise(
        monolithic,
        prompt_ids,
        gen_length=8,
        steps=4,
        mask_id=monolithic.config.mask_token_id,
        eos_id=monolithic.config.eos_token_id,
    )

    gen_graph = {
        "initial": "diffuse",
        "states": {
            "diffuse": {
                "body": [
                    {"from": TEXT_ENCODER, "to": MOE_LLM},
                    {"from": MOE_LLM, "to": "end"},
                ],
                "transitions": [
                    {"condition": {"type": "module_signal", "key": "text_done"}, "next_state": "done"},
                    {"condition": {"type": "default"}, "next_state": "diffuse"},
                ],
            },
        },
    }
    omni_cfg = OmniConfig(
        _module_entries={
            TEXT_ENCODER: {"model_path": TEXT_ENCODER},
            MOE_LLM: {"model_path": MOE_LLM},
        },
        training_graphs={},
        generation_graphs={"default": gen_graph},
    )
    omni = OmniModel(omni_cfg, {TEXT_ENCODER: te, MOE_LLM: llm})
    conv = [[ConversationItem(type="text", value={"input_ids": prompt_ids.clone()})]]
    with torch.no_grad():
        artefacts = omni.generate(
            request={"conversation_list": conv},
            generation_kwargs={"gen_length": 8, "diffusion_steps": 4, "max_new_tokens": 16},
        )
    got_ids = artefacts[0]["meta"]["token_ids"]
    assert got_ids == ref_ids
