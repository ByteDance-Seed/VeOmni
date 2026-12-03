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
"""Full LLaDA-V SeedOmni parity against monolithic ``LLaDAVForConditionalGeneration``.

Checks that the three-module SeedOmni graph
(``{llada_v_vision, llada_text_encoder.encode} -> llada_v_llm ->
llada_text_encoder.decode``) under 2-rank FSDP2 matches the monolithic
``LLaDAVForConditionalGeneration`` reference on:

- global per-sample mean masked-diffusion loss,
- every parameter gradient across all three modules (``vision_tower``,
  ``mm_projector``, ``image_newline``, ``embed_tokens``, ``transformer``,
  ``lm_head``),
- AdamW parameter updates,

on CPU/Gloo (FP32) and 2-device accelerator NCCL/HCCL (BF16 with SDPA and
FlashAttention-2 when installed), plus exact token-for-token multimodal
denoising generation parity (verifying that ``llada_v_llm`` splices image
features from ``llada_v_vision`` into ``llada_text_encoder``'s pure-text stream
on every denoising pass).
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
from veomni.models.seed_omni.modules.llada_v.hf_layout import LLADA_V_HF_LAYOUT
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.models.transformers.llada_v.configuration_llada_v import LLaDAVConfig
from veomni.models.transformers.llada_v.modeling_llada_v import LLaDAVForConditionalGeneration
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


def _align_samples(image_seq_len: int) -> list[dict[str, torch.Tensor]]:
    """Two distinct multimodal samples with different images, lengths, and mask weights."""
    g = torch.Generator().manual_seed(1234)
    img0 = torch.randn(1, 3, 8, 8, generator=g)
    img1 = torch.randn(1, 3, 8, 8, generator=g)

    len0 = image_seq_len + 4
    mask0 = torch.zeros(len0, dtype=torch.bool)
    mask0[1 : 1 + image_seq_len] = True
    labels0 = torch.full((len0,), -100, dtype=torch.long)
    labels0[-2:] = torch.tensor([6, 7])
    weights0 = torch.zeros(len0, dtype=torch.float32)
    weights0[-2:] = 0.5
    ans0 = torch.zeros(len0, dtype=torch.bool)
    ans0[-3:] = True

    len1 = image_seq_len + 6
    mask1 = torch.zeros(len1, dtype=torch.bool)
    mask1[1 : 1 + image_seq_len] = True
    labels1 = torch.full((len1,), -100, dtype=torch.long)
    labels1[-3:] = torch.tensor([9, 10, 11])
    weights1 = torch.zeros(len1, dtype=torch.float32)
    weights1[-3:] = 1.0 / 3.0
    ans1 = torch.zeros(len1, dtype=torch.bool)
    ans1[-4:] = True

    return [
        {
            "input_ids": torch.tensor([2, *[4] * image_seq_len, 5, 31, 31], dtype=torch.long),
            "attention_mask": torch.ones(len0, dtype=torch.long),
            "labels": labels0,
            "loss_weight": weights0,
            "answer_mask": ans0,
            "pixel_values": img0,
            "image_mask": mask0,
            "prefix_len": 1,
            "image_seq_len": image_seq_len,
        },
        {
            "input_ids": torch.tensor([2, *[4] * image_seq_len, 8, 12, 31, 31, 31], dtype=torch.long),
            "attention_mask": torch.ones(len1, dtype=torch.long),
            "labels": labels1,
            "loss_weight": weights1,
            "answer_mask": ans1,
            "pixel_values": img1,
            "image_mask": mask1,
            "prefix_len": 1,
            "image_seq_len": image_seq_len,
        },
    ]


def _sample_to_conversation(sample: dict[str, torch.Tensor]) -> list[ConversationItem]:
    """Split a monolithic sample into separate ``text`` / ``image`` / ``text`` carrier items."""
    p = int(sample["prefix_len"])
    m = int(sample["image_seq_len"])
    prefix_item = ConversationItem(
        type="text",
        value={
            "input_ids": sample["input_ids"][:p].clone(),
            "attention_mask": sample["attention_mask"][:p].clone(),
            "labels": sample["labels"][:p].clone(),
            "loss_weight": sample["loss_weight"][:p].clone(),
            "answer_mask": sample["answer_mask"][:p].clone(),
        },
        role="user",
    )
    image_item = ConversationItem(
        type="image",
        value=sample["pixel_values"].squeeze(0).clone(),
        role="user",
    )
    suffix_item = ConversationItem(
        type="text",
        value={
            "input_ids": sample["input_ids"][p + m :].clone(),
            "attention_mask": sample["attention_mask"][p + m :].clone(),
            "labels": sample["labels"][p + m :].clone(),
            "loss_weight": sample["loss_weight"][p + m :].clone(),
            "answer_mask": sample["answer_mask"][p + m :].clone(),
        },
        role="assistant",
    )
    return [prefix_item, image_item, suffix_item]


def _pack_ref_batch(
    samples: list[dict[str, torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    ids = [s["input_ids"].to(device) for s in samples]
    attn = [s["attention_mask"].to(device) for s in samples]
    labels = [s["labels"].to(device) for s in samples]
    weights = [s["loss_weight"].to(device) for s in samples]
    img_masks = [s["image_mask"].to(device) for s in samples]
    pixels = [s["pixel_values"].to(device=device, dtype=dtype) for s in samples]
    pos = [torch.arange(int(x.numel()), device=device, dtype=torch.long) for x in ids]
    packed: dict[str, torch.Tensor] = {
        "input_ids": torch.cat(ids).unsqueeze(0),
        "attention_mask": torch.cat(attn).unsqueeze(0),
        "labels": torch.cat(labels).unsqueeze(0),
        "loss_weight": torch.cat(weights).unsqueeze(0),
        "image_mask": torch.cat(img_masks).unsqueeze(0),
        "pixel_values": torch.cat(pixels, dim=0),
        "position_ids": torch.cat(pos).unsqueeze(0),
    }
    add_flash_attention_kwargs_from_position_ids(packed)
    return packed


def _build_monolithic_and_split(
    *,
    attn_implementation: str,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[LLaDAVForConditionalGeneration, torch.nn.Module, torch.nn.Module, torch.nn.Module]:
    hf_cfg = _tiny_llada_v_config(attn_implementation=attn_implementation)
    torch.manual_seed(2026)
    monolithic = LLaDAVForConditionalGeneration(hf_cfg).to(device=device, dtype=dtype)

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

    vision = vis_cls(vis_cfg).to(device=device, dtype=dtype)
    text_encoder = te_cls(te_cfg).to(device=device, dtype=dtype)
    llm = llm_cls(llm_cfg).to(device=device, dtype=dtype)

    vis_sd: dict[str, torch.Tensor] = {}
    te_sd: dict[str, torch.Tensor] = {}
    llm_sd: dict[str, torch.Tensor] = {}
    for key, val in monolithic.state_dict().items():
        routed = LLADA_V_HF_LAYOUT.route(key)
        assert routed is not None, f"Unrouted HF key: {key}"
        mod_name, mod_key = routed
        if mod_name == VISION:
            vis_sd[mod_key] = val.detach().clone()
        elif mod_name == TEXT_ENCODER:
            te_sd[mod_key] = val.detach().clone()
        elif mod_name == LLM:
            llm_sd[mod_key] = val.detach().clone()
    vision.load_state_dict(vis_sd, strict=True)
    text_encoder.load_state_dict(te_sd, strict=True)
    llm.load_state_dict(llm_sd, strict=True)
    return monolithic, vision, text_encoder, llm


def _collect_omni_as_source_dict(
    vision: torch.nn.Module,
    text_encoder: torch.nn.Module,
    llm: torch.nn.Module,
    *,
    grads: bool,
) -> dict[str, torch.Tensor]:
    def _full(t: torch.Tensor) -> torch.Tensor:
        return t.full_tensor().detach().clone() if isinstance(t, DTensor) else t.detach().clone()

    out: dict[str, torch.Tensor] = {}
    for mod_name, mod in ((VISION, vision), (TEXT_ENCODER, text_encoder), (LLM, llm)):
        for name, param in mod.named_parameters():
            src_key = LLADA_V_HF_LAYOUT.source_key(mod_name, name)
            assert src_key is not None, (mod_name, name)
            target = param.grad if grads else param
            if target is None:
                continue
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

    reports: dict[str, dict] = {}
    for attn_impl in attn_impls:
        monolithic_ref, vision, te, llm = _build_monolithic_and_split(
            attn_implementation=attn_impl,
            device=device,
            dtype=dtype,
        )
        samples = _align_samples(image_seq_len=vision.image_seq_len)

        # Reference: full 2-sample packed multimodal forward + backward + AdamW.
        with use_parallel_state("ref_single"):
            ref_batch = _pack_ref_batch(samples, device=device, dtype=dtype)
            ref_out = monolithic_ref(
                input_ids=ref_batch["input_ids"],
                attention_mask=ref_batch["attention_mask"],
                position_ids=ref_batch["position_ids"],
                cu_seq_lens_q=ref_batch["cu_seq_lens_q"],
                cu_seq_lens_k=ref_batch["cu_seq_lens_k"],
                max_length_q=ref_batch["max_length_q"],
                max_length_k=ref_batch["max_length_k"],
                pixel_values=ref_batch["pixel_values"],
                image_mask=ref_batch["image_mask"],
                labels=ref_batch["labels"],
                loss_weight=ref_batch["loss_weight"],
                use_cache=False,
            )
            ref_loss = (ref_out.loss / len(samples)).detach().clone()
            (ref_out.loss / len(samples)).backward()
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

        # Candidate: 3-module SeedOmni graph wrapped with FSDP2 over world=2.
        with use_parallel_state("fsdp_dp2"):
            for layer in vision.vision_model.encoder.layers:
                fully_shard(layer, mesh=fsdp_ps.fsdp_mesh, reshard_after_forward=True, **shard_extra)
            fully_shard(vision, mesh=fsdp_ps.fsdp_mesh, **shard_extra)
            fully_shard(te, mesh=fsdp_ps.fsdp_mesh, **shard_extra)
            for layer in llm.language_model.layers:
                fully_shard(layer, mesh=fsdp_ps.fsdp_mesh, reshard_after_forward=True, **shard_extra)
            fully_shard(llm, mesh=fsdp_ps.fsdp_mesh, **shard_extra)

            omni_cfg = OmniConfig(
                _module_entries={
                    VISION: {"model_path": VISION},
                    TEXT_ENCODER: {"model_path": TEXT_ENCODER},
                    LLM: {"model_path": LLM},
                },
                training_graphs={"default": _TRAIN_GRAPH},
                generation_graphs={},
            )
            omni = OmniModel(omni_cfg, {VISION: vision, TEXT_ENCODER: te, LLM: llm})

            local_conv = [_sample_to_conversation(samples[rank])]
            te.on_micro_batches_ready([{"conversation_list": local_conv}])
            loss = omni.forward({"conversation_list": local_conv}, node_runner=TrainNodeRunner())["loss"]
            loss.backward()

            global_loss = loss.detach().float().clone()
            dist.all_reduce(global_loss, op=dist.ReduceOp.SUM)
            global_loss = global_loss / world

            omni_grads = _collect_omni_as_source_dict(vision, te, llm, grads=True)
            vis_opt = torch.optim.AdamW(vision.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01, foreach=False)
            te_opt = torch.optim.AdamW(te.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01, foreach=False)
            llm_opt = torch.optim.AdamW(llm.parameters(), lr=1e-3, eps=1e-4, weight_decay=0.01, foreach=False)
            vis_opt.step()
            te_opt.step()
            llm_opt.step()
            omni_stepped = _collect_omni_as_source_dict(vision, te, llm, grads=False)

        loss_match = torch.allclose(global_loss, ref_loss.float(), atol=loss_atol, rtol=loss_rtol)
        grad_mismatches = [
            (
                key,
                float((omni_grads[key].float() - ref_g.float()).abs().max()),
                float(ref_g.float().abs().max()),
            )
            for key, ref_g in ref_grads.items()
            if key not in omni_grads
            or not torch.allclose(omni_grads[key].float(), ref_g.float(), atol=grad_atol, rtol=grad_rtol)
        ] + [f"extra:{key}" for key in omni_grads if key not in ref_grads]
        step_mismatches = [
            key
            for key, ref_w in ref_stepped.items()
            if not torch.allclose(omni_stepped[key].float(), ref_w.float(), atol=step_atol, rtol=step_rtol)
        ]
        reports[attn_impl] = {
            "loss_match": loss_match,
            "loss": float(global_loss),
            "ref_loss": float(ref_loss),
            "grad_mismatches": grad_mismatches,
            "step_mismatches": step_mismatches,
            "num_checked_params": len(ref_grads),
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
            # `image_newline` gradients reach ~11 in BF16 (1 ULP = 0.0625) and FSDP2
            # reduces in FP32 while the unsharded BF16 reference accumulates in BF16.
            grad_tol=(8e-2, 3e-2),
            step_tol=(1e-2, 1e-2),
        )
        Path(out_dir, f"rank{rank}.json").write_text(json.dumps(reports), encoding="utf-8")
    finally:
        clear_parallel_state()
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=_CI_CPU_2)
def test_llada_v_omni_graph_matches_monolithic_under_fsdp2_cpu(tmp_path: Path):
    """3-module LLaDA-V multimodal graph under 2-rank CPU FSDP2 matches monolithic
    LLaDAVForConditionalGeneration on loss, every parameter gradient, and AdamW updates."""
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
def test_llada_v_omni_graph_matches_monolithic_under_fsdp2_accelerator(tmp_path: Path):
    """3-module LLaDA-V multimodal graph under 2-rank GPU/NPU FSDP2 (BF16, SDPA + FA2) matches monolithic."""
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


def _monolithic_llada_v_denoise(
    model: LLaDAVForConditionalGeneration,
    prompt_ids: torch.Tensor,
    pixel_values: torch.Tensor,
    prompt_image_mask: torch.Tensor,
    *,
    gen_length: int,
    steps: int,
    mask_id: int,
    eos_id: int,
) -> list[int]:
    prompt_len = int(prompt_ids.numel())
    x = torch.full((prompt_len + gen_length,), mask_id, dtype=torch.long)
    x[:prompt_len] = prompt_ids
    full_image_mask = torch.cat(
        [prompt_image_mask.reshape(-1), torch.zeros(gen_length, dtype=prompt_image_mask.dtype)]
    ).unsqueeze(0)
    base, rem = divmod(gen_length, steps)
    schedule = [base + 1 if i < rem else base for i in range(steps)]
    with torch.no_grad():
        for step_idx in range(steps):
            logits = model(
                input_ids=x.unsqueeze(0),
                attention_mask=torch.ones(1, x.numel(), dtype=torch.long),
                pixel_values=pixel_values,
                image_mask=full_image_mask,
            ).logits[0]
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
def test_llada_v_three_module_multimodal_generation_matches_monolithic_token_for_token():
    """3-module ``OmniModel.generate`` (``prompt_encode -> diffuse``) produces the exact same
    token sequence as monolithic ``LLaDAVForConditionalGeneration`` while keeping
    ``llada_text_encoder`` strictly pure-text."""
    monolithic, vision, te, llm = _build_monolithic_and_split(
        attn_implementation="eager",
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    monolithic.eval()
    vision.eval()
    te.eval()
    llm.eval()

    img_len = vision.image_seq_len
    prompt_ids = torch.tensor([2, *[4] * img_len, 5, 6], dtype=torch.long)
    prompt_image_mask = torch.zeros(prompt_ids.numel(), dtype=torch.bool)
    prompt_image_mask[1 : 1 + img_len] = True
    torch.manual_seed(99)
    pixel_values = torch.randn(1, 3, 8, 8) * 5.0

    ref_ids = _monolithic_llada_v_denoise(
        monolithic,
        prompt_ids,
        pixel_values,
        prompt_image_mask,
        gen_length=6,
        steps=3,
        mask_id=monolithic.config.mask_token_id,
        eos_id=monolithic.config.eos_token_id,
    )

    gen_graph = {
        "initial": "prompt_encode",
        "states": {
            "prompt_encode": {
                "body": [{"from": VISION, "to": "end"}],
                "transitions": [{"condition": {"type": "default"}, "next_state": "diffuse"}],
            },
            "diffuse": {
                "body": [
                    {"from": TEXT_ENCODER, "to": LLM},
                    {"from": LLM, "to": "end"},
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
            VISION: {"model_path": VISION},
            TEXT_ENCODER: {"model_path": TEXT_ENCODER},
            LLM: {"model_path": LLM},
        },
        training_graphs={},
        generation_graphs={"default": gen_graph},
    )
    omni = OmniModel(omni_cfg, {VISION: vision, TEXT_ENCODER: te, LLM: llm})
    conv = [
        [
            ConversationItem(type="text", value={"input_ids": torch.tensor([2], dtype=torch.long)}, role="user"),
            ConversationItem(type="image", value=pixel_values.squeeze(0).clone(), role="user"),
            ConversationItem(type="text", value={"input_ids": torch.tensor([5, 6], dtype=torch.long)}, role="user"),
        ]
    ]
    with torch.no_grad():
        artefacts = omni.generate(
            request={"conversation_list": conv},
            generation_kwargs={"gen_length": 6, "diffusion_steps": 3, "max_new_tokens": 16},
        )
    got_ids = artefacts[0]["meta"]["token_ids"]
    assert got_ids == ref_ids

    # `llada_v_llm` owns splicing the cached image embeddings; `llada_text_encoder` stays pure-text.
    assert llm._infer_segments is not None and any(kind == "image" for kind, _ in llm._infer_segments)
    assert not hasattr(te, "_infer_image_embeds")
