# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Unit and 2-GPU FSDP2 tests for zero-BF16 FP32-direct QAT MXFP4/MXFP8 training and export."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_device_count
from tests.tools.launch_utils import torchrun
from veomni.distributed.fsdp2.low_precision_all_gather import (
    reattach_low_precision_all_gather,
    register_low_precision_all_gather,
    resolve_low_precision_all_gather,
)
from veomni.distributed.fsdp2.low_precision_weight import FP32QatWeight, PreQuantizedQatWeight
from veomni.models.seed_omni.modules.deepseek_v41.checkpoint_tensor_converter import (
    dequant_fp4_blockwise,
    dequant_fp8_blockwise,
    quant_fp4_blockwise,
    quant_fp8_blockwise,
)
from veomni.ops import VeomniOp
from veomni.ops.qat import (
    FP4_BLOCK_SIZE,
    FP4_SHIFTED_SCALE_DIVISOR,
    FP8_SHIFTED_SCALE_DIVISOR,
    fp4_act_quant,
    fp4_dequant_weight,
    fp4_fake_quant_weight,
    fp8_fake_quant_weight,
    fp8_weight_quant,
)
from veomni.ops.qat._hardware import quantizer_backend
from veomni.utils.device import IS_CUDA_AVAILABLE, get_device_type, get_torch_device
from veomni.utils.import_utils import is_package_available


_LAUNCH = LaunchSpec(nproc=2)
_HAS_SM90_QAT = (
    IS_CUDA_AVAILABLE
    and quantizer_backend() == "tilelang"
    and is_package_available("tilelang")
    and is_package_available("triton")
)


@pytest.mark.skipif(not _HAS_SM90_QAT, reason="Requires NVIDIA SM90+ CUDA GPU with TileLang")
def test_fp32_direct_mxfp4_and_mxfp8_training_export_bit_parity():
    """Training QAT kernels and DeepSeek-V4.1 checkpoint export match bit-for-bit on FP32 weights."""
    device = torch.device(get_device_type())
    torch.manual_seed(42)

    # 1. MXFP4 (1x32)
    w4 = torch.randn(4, 128, 256, device=device, dtype=torch.float32)
    q4_fused = fp4_fake_quant_weight(w4)
    p4_tl, s4_tl = fp4_act_quant(w4, block_size=FP4_BLOCK_SIZE, dequant=False, scale_divisor=FP4_SHIFTED_SCALE_DIVISOR)
    q4_triton = fp4_dequant_weight(p4_tl, s4_tl)
    p4_exp, s4_exp = quant_fp4_blockwise(w4.reshape(-1, 256), block=FP4_BLOCK_SIZE)
    q4_exp = dequant_fp4_blockwise(p4_exp, s4_exp, out_dtype=torch.bfloat16).view_as(w4)

    assert torch.equal(p4_tl.view(torch.uint8).reshape(-1, 128), p4_exp.view(torch.uint8))
    assert torch.equal(s4_tl.view(torch.uint8).reshape(-1, 8), s4_exp.view(torch.uint8))
    assert torch.equal(q4_fused, q4_triton)
    assert torch.equal(q4_fused, q4_exp)

    # 2. MXFP8 (128x128)
    w8 = torch.randn(256, 256, device=device, dtype=torch.float32)
    q8_fused = fp8_fake_quant_weight(w8, block_size=128)
    p8_tl, s8_tl = fp8_weight_quant(
        w8,
        block_size=128,
        scale_fmt="ue8m0",
        scale_dtype=torch.float8_e8m0fnu,
        scale_divisor=FP8_SHIFTED_SCALE_DIVISOR,
    )
    p8_exp, s8_exp = quant_fp8_blockwise(w8, (128, 128))
    q8_exp = dequant_fp8_blockwise(p8_exp, s8_exp, out_dtype=torch.bfloat16)

    assert torch.equal(p8_tl.view(torch.uint8), p8_exp.view(torch.uint8))
    assert torch.equal(s8_tl.view(torch.uint8), s8_exp.view(torch.uint8))
    assert torch.equal(q8_fused, q8_exp)


@pytest.mark.skipif(not _HAS_SM90_QAT, reason="Requires NVIDIA SM90+ CUDA GPU with TileLang")
def test_shifted_ue8m0_divisor_step0_lossless_and_zero_scale_flip_under_small_updates():
    """Shifted UE8M0 divisors keep Step-0 checkpoints bit-identical and prevent +/-2e-6..1e-4 scale cliffs."""
    device = torch.device(get_device_type())
    torch.manual_seed(7)

    # Construct blocks sitting exactly on 6.0*2^k and 4.0*2^k (the DSv4.1-Flash checkpoint distribution).
    w = torch.zeros(128, 64, device=device, dtype=torch.float32)
    scale_pow = torch.tensor([2.0**-5, 2.0**-6], device=device, dtype=torch.float32)
    w[:64, 0] = 6.0 * scale_pow[0]
    w[:64, 1] = 4.0 * scale_pow[0]
    w[64:, 0] = 4.0 * scale_pow[0]
    w[:, 32] = 6.0 * scale_pow[1]

    p0_ref, s0_ref = quant_fp4_blockwise(w.bfloat16(), block=32)  # exact legacy divisor 6.0
    p0_fp32, s0_fp32 = quant_fp4_blockwise(w, block=32)  # shifted divisor 6.5
    assert torch.equal(p0_ref.view(torch.uint8), p0_fp32.view(torch.uint8))
    assert torch.equal(s0_ref.view(torch.uint8), s0_fp32.view(torch.uint8))

    for eps in (2e-6, 1e-4):
        sign = torch.randint(0, 2, w.shape, device=device, dtype=torch.int8).float() * 2.0 - 1.0
        _, s_step = quant_fp4_blockwise(w + sign * eps, block=32)
        assert torch.equal(s_step.view(torch.uint8), s0_fp32.view(torch.uint8)), f"Scale flipped at eps={eps}"

    # Verify zero BF16 deadband: a +2e-6 FP32 step across the 1.25 midpoint changes FP4 immediately.
    anchor = torch.full((32, 32), 1.0, device=device, dtype=torch.float32)
    anchor[:, 0] = 6.0  # fix scale = 1.0
    anchor[:, 1] = 1.25 - 1e-6
    q_before = fp4_fake_quant_weight(anchor)
    q_after = fp4_fake_quant_weight(anchor + 2e-6)
    assert float(q_before[0, 1]) == 1.0 and float(q_after[0, 1]) == 1.5
    # Under BF16 truncation, both round to 1.25 -> frozen!
    assert torch.equal(fp4_fake_quant_weight(anchor.bfloat16()), fp4_fake_quant_weight((anchor + 2e-6).bfloat16()))


class _TinySharedMlp(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)
        self.veomni_gated_mlp = VeomniOp("gated_mlp", "standard", "qat")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.veomni_gated_mlp(self, x, activation="silu")


class _TinyExperts(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int):
        super().__init__()
        self.expert_dtype = "fp4"
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * inter, hidden))
        self.down_proj = nn.Parameter(torch.empty(num_experts, hidden, inter))
        self.veomni_moe = VeomniOp("moe_experts", "standard", "qat")

    def forward(self, h: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        unused = self.gate_up_proj.new_empty(0)
        return self.veomni_moe(
            h.reshape(-1, h.shape[-1]),
            top_k_weights.reshape(-1, top_k_weights.shape[-1]),
            top_k_index.reshape(-1, top_k_index.shape[-1]),
            unused,
            unused,
            self.down_proj,
            self.gate_up_proj,
            num_experts=self.down_proj.shape[0],
            dtype="fp4",
            activation="silu",
        ).view_as(h)


class _TinyZeroBF16QatModel(nn.Module):
    """Minimal model exercising MXFP4 QAT experts (Order A), dense QAT (Order B), and plain BF16 layers."""

    def __init__(self, hidden: int = 128, inter: int = 128, num_experts: int = 4):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.veomni_proj = VeomniOp("linear", "standard", "qat")
        self.shared_mlp = _TinySharedMlp(hidden, inter)
        self.experts = _TinyExperts(hidden, inter, num_experts)
        self.plain_out = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        h = self.veomni_proj(self.proj, x)
        s = self.shared_mlp(h)
        e = self.experts(h, top_k_index, top_k_weights)
        return self.plain_out(s + e)


def _worker_two_gpu_fsdp2():
    from veomni.distributed.parallel_state import ParallelState, clear_parallel_state, set_parallel_state

    local_rank = dist.get_rank()
    world_size = dist.get_world_size()
    device_type = get_device_type()
    device = torch.device(f"{device_type}:{local_rank}")
    set_parallel_state(ParallelState(dp_size=world_size, dp_shard_size=world_size))
    try:
        mesh = init_device_mesh(device_type, (world_size,))

        torch.manual_seed(123)
        ref = _TinyZeroBF16QatModel().to(device=device, dtype=torch.float32)
        with torch.no_grad():
            for p in ref.parameters():
                p.normal_(0.0, 0.05)

        model = _TinyZeroBF16QatModel().to(device=device, dtype=torch.float32)
        model.load_state_dict(ref.state_dict())

        from veomni.arguments import MixedPrecisionConfig

        active = resolve_low_precision_all_gather(
            model, ["auto"], MixedPrecisionConfig(param_dtype="bfloat16", reduce_dtype="float32")
        )
        assert active == ("mxfp4", "qat_fp32"), f"Unexpected active modes: {active}"

        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        fully_shard(model.experts, mesh=mesh, mp_policy=mp, reshard_after_forward=True)
        fully_shard(model.shared_mlp, mesh=mesh, mp_policy=mp, reshard_after_forward=True)
        fully_shard(model, mesh=mesh, mp_policy=mp, reshard_after_forward=True)

        counts = register_low_precision_all_gather(model, ["auto"])
        assert counts == {"mxfp4": 2, "qat_fp32": 4}, f"Unexpected hook counts: {counts}"

        observed: dict[str, tuple[type, torch.dtype]] = {}

        def _obs_experts(m, _a):
            observed["experts"] = (type(m.gate_up_proj.data), m.gate_up_proj.dtype)

        def _obs_root(m, _a):
            observed["proj"] = (type(m.proj.weight.data), m.proj.weight.dtype)
            observed["plain"] = (type(m.plain_out.weight.data), m.plain_out.weight.dtype)

        handles = [
            model.experts.register_forward_pre_hook(_obs_experts),
            model.register_forward_pre_hook(_obs_root),
        ]

        torch.manual_seed(999 + local_rank)
        x = torch.randn(2, 16, 128, device=device, dtype=torch.bfloat16)
        top_k_index = torch.randint(0, 4, (2, 16, 2), device=device)
        top_k_weights = torch.softmax(torch.randn(2, 16, 2, device=device, dtype=torch.bfloat16), dim=-1)

        # Reference: non-QAT plain_out uses BF16 weight, QAT layers quantize directly from FP32!
        ref_plain_orig = ref.plain_out.weight.data.clone()
        ref.plain_out.weight.data = ref.plain_out.weight.data.bfloat16()
        y_ref = ref(x, top_k_index, top_k_weights)
        (y_ref.float().pow(2).mean()).backward()
        ref.plain_out.weight.data = ref_plain_orig

        # Step 1: FSDP2 Order A (mxfp4) + Order B (qat_fp32)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
        y = model(x, top_k_index, top_k_weights)
        assert observed["experts"][0] is PreQuantizedQatWeight
        assert observed["proj"][0] is FP32QatWeight
        assert observed["plain"][0] is torch.Tensor and observed["plain"][1] == torch.bfloat16
        assert torch.equal(y, y_ref), f"Step 1 forward mismatch! max_diff={(y - y_ref).abs().max()}"

        (y.float().pow(2).mean()).backward()
        opt.step()
        opt.zero_grad()

        # Step 2: Simulate verl RL CPU offload -> GPU reload + hook re-attach!
        # Also verify 100% of model sharded GPU bytes are freed on model.cpu() without gc.collect().
        observed.clear()
        del y, y_ref
        model.reshard()
        expected_freed = sum(p.to_local().numel() * p.to_local().element_size() for p in model.parameters())
        before_offload = get_torch_device().memory_allocated(device)
        model.cpu()
        get_torch_device().empty_cache()
        after_offload = get_torch_device().memory_allocated(device)
        assert before_offload - after_offload >= expected_freed, (
            f"Leaked GPU memory after model.cpu(): freed {before_offload - after_offload}, expected >= {expected_freed}"
        )
        model.to(device)
        n_reattached = reattach_low_precision_all_gather(model)
        assert n_reattached == 6, f"Expected 6 reattached hooks after CPU->GPU reload, got {n_reattached}"

        y2 = model(x, top_k_index, top_k_weights)
        assert observed["experts"][0] is PreQuantizedQatWeight, "MXFP4 hook lost after reload!"
        assert observed["proj"][0] is FP32QatWeight, "QAT FP32 hook lost after reload!"
        assert observed["plain"][0] is torch.Tensor and observed["plain"][1] == torch.bfloat16
        (y2.float().pow(2).mean()).backward()
        opt.step()
        opt.zero_grad()
        for h in handles:
            h.remove()
    finally:
        clear_parallel_state()


@pytest.mark.launch_plan(provider=_LAUNCH)
@pytest.mark.skipif(
    not _HAS_SM90_QAT or runner_device_count() < 2,
    reason="Requires >=2 NVIDIA SM90+ CUDA GPUs with TileLang and Triton",
)
def test_zero_bf16_qat_two_gpu_fsdp2_and_rl_reload():
    """2-GPU FSDP2 verifies Order A MXFP4 AG, Order B QAT FP32 AG, STE updates, and CPU->GPU reload survival."""
    torchrun(_worker_two_gpu_fsdp2, world_size=_LAUNCH.nproc)
