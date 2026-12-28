# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Unit and 2-GPU FSDP2 tests for zero-BF16 FP32-direct QAT MXFP4/MXFP8 training and export."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import Shard

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_device_count
from tests.tools.launch_utils import torchrun
from veomni.distributed.fsdp2.low_precision_all_gather import (
    reattach_low_precision_all_gather,
    register_low_precision_all_gather,
    resolve_low_precision_all_gather,
)
from veomni.distributed.fsdp2.low_precision_weight import (
    FP32QatWeight,
    PreQuantizedQatWeight,
    is_low_precision_gathered_weight,
)
from veomni.models.seed_omni.modules.deepseek_v41.checkpoint_tensor_converter import (
    dequant_fp4_blockwise,
    dequant_fp8_blockwise,
    quant_fp4_blockwise,
    quant_fp8_blockwise,
)
from veomni.models.transformers.deepseek_v4.modeling_deepseek_v4 import DeepseekV4GroupedLinear
from veomni.ops import VeomniOp
from veomni.ops.qat import (
    FP4_BLOCK_SIZE,
    FP4_SHIFTED_SCALE_DIVISOR,
    FP8_SHIFTED_SCALE_DIVISOR,
    fp4_act_quant,
    fp4_dequant_weight,
    fp4_fake_quant_weight,
    fp4_unpack_nibbles,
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
    """Training QAT kernels and DeepSeek-V4/V4.1 checkpoint export match bit-for-bit on FP32 weights."""
    device = torch.device(get_device_type())
    torch.manual_seed(42)

    assert FP4_SHIFTED_SCALE_DIVISOR == 7.0
    assert FP8_SHIFTED_SCALE_DIVISOR == 464.0

    # 1. MXFP4 (1x32): packed and unpacked Option-B Triton dequant, default divisor resolution, and export parity.
    w4 = torch.randn(4, 128, 256, device=device, dtype=torch.float32)
    w4[0, 0, :32] = 0.0  # all-zero block must produce normal finite scale (no subnormal/NaN)
    q4_fused = fp4_fake_quant_weight(w4)
    p4_tl, s4_tl = fp4_act_quant(w4, block_size=FP4_BLOCK_SIZE, dequant=False)
    q4_triton_packed = fp4_dequant_weight(p4_tl, s4_tl)
    u4_codes = fp4_unpack_nibbles(p4_tl)
    q4_triton_unpacked = fp4_dequant_weight(u4_codes, s4_tl, unpacked=True)
    p4_exp, s4_exp = quant_fp4_blockwise(w4.reshape(-1, 256), block=FP4_BLOCK_SIZE)
    q4_exp = dequant_fp4_blockwise(p4_exp, s4_exp, out_dtype=torch.bfloat16).view_as(w4)

    assert torch.equal(p4_tl.view(torch.uint8).reshape(-1, 128), p4_exp.view(torch.uint8))
    assert torch.equal(s4_tl.view(torch.uint8).reshape(-1, 8), s4_exp.view(torch.uint8))
    assert torch.equal(q4_fused, q4_triton_packed)
    assert torch.equal(q4_fused, q4_triton_unpacked)
    assert torch.equal(q4_fused, q4_exp)
    assert torch.isfinite(q4_fused).all()
    assert torch.all(q4_fused[0, 0, :32] == 0.0)

    # Validate strict dtype rejection on fp4_dequant_weight.
    with pytest.raises(TypeError, match="fp4_dequant_weight expects"):
        fp4_dequant_weight(torch.zeros(4, 16, device=device, dtype=torch.int32), s4_tl[0, :4, :1])
    with pytest.raises(TypeError, match="float8_e8m0fnu or uint8 scale"):
        fp4_dequant_weight(p4_tl[0, :4, :16], torch.ones(4, 1, device=device, dtype=torch.float32))

    # 2. MXFP8 (both 32x32 for DeepSeek-V4.1 and 128x128 for DeepSeek-V4) with default divisor resolution.
    for block_size in (32, 128):
        w8 = torch.randn(256, 256, device=device, dtype=torch.float32)
        q8_fused = fp8_fake_quant_weight(w8, block_size=block_size)
        p8_tl, s8_tl = fp8_weight_quant(
            w8,
            block_size=block_size,
            scale_fmt="ue8m0",
            scale_dtype=torch.float8_e8m0fnu,
        )
        p8_exp, s8_exp = quant_fp8_blockwise(w8, (block_size, block_size))
        q8_exp = dequant_fp8_blockwise(p8_exp, s8_exp, out_dtype=torch.bfloat16)

        assert torch.equal(p8_tl.view(torch.uint8), p8_exp.view(torch.uint8))
        assert torch.equal(s8_tl.view(torch.uint8), s8_exp.view(torch.uint8))
        assert torch.equal(q8_fused, q8_exp)


@pytest.mark.skipif(not _HAS_SM90_QAT, reason="Requires NVIDIA SM90+ CUDA GPU with TileLang")
def test_shifted_ue8m0_divisor_step0_lossless_pareto_even_and_zero_deadband():
    """Even/RTNE UE8M0 divisor (7.0) keeps Step-0 bit-identical, prevents cliffs, and dominates 6.5 on (6.5, 7.0]."""
    device = torch.device(get_device_type())
    torch.manual_seed(7)

    # Construct blocks sitting on 6.0*2^k, 4.0*2^k, and 3.0*2^k.
    w = torch.zeros(128, 64, device=device, dtype=torch.float32)
    scale_pow = torch.tensor([2.0**-5, 2.0**-6], device=device, dtype=torch.float32)
    w[:64, 0] = 6.0 * scale_pow[0]
    w[:64, 1] = 4.0 * scale_pow[0]
    w[64:96, 0] = 4.0 * scale_pow[0]
    w[96:, 0] = 3.0 * scale_pow[0]
    w[:, 32] = 6.0 * scale_pow[1]

    p0_ref, s0_ref = quant_fp4_blockwise(w.bfloat16(), block=32)  # exact legacy divisor 6.0
    p0_fp32, s0_fp32 = quant_fp4_blockwise(w, block=32)  # Even/RTNE divisor 7.0
    assert torch.equal(p0_ref.view(torch.uint8), p0_fp32.view(torch.uint8))
    assert torch.equal(s0_ref.view(torch.uint8), s0_fp32.view(torch.uint8))

    for eps in (2e-6, 1e-4):
        sign = torch.randint(0, 2, w.shape, device=device, dtype=torch.int8).float() * 2.0 - 1.0
        _, s_step = quant_fp4_blockwise(w + sign * eps, block=32)
        # Rows 0..95 sit on 6.0*2^k or 4.0*2^k (the released DSv4.1 distribution) and must not flip.
        assert torch.equal(s_step[:96].view(torch.uint8), s0_fp32[:96].view(torch.uint8)), (
            f"Scale flipped at eps={eps}"
        )

    # Verify Pareto dominance of 7.0 over 6.5 on (6.5, 7.0]: peak 6.8 still quantizes to 6.0 under both,
    # while 7.0 keeps scale=1 and preserves exact 0.5 / 1.5 on sibling elements.
    blk = torch.zeros(32, 32, device=device, dtype=torch.float32)
    blk[:, 0] = 6.8
    blk[:, 1] = 0.5
    blk[:, 2] = 1.5
    q_70 = fp4_fake_quant_weight(blk)
    q_65 = fp4_fake_quant_weight(blk, scale_divisor=6.5)
    assert float(q_70[0, 0]) == 6.0 and float(q_65[0, 0]) == 6.0
    assert float(q_70[0, 1]) == 0.5 and float(q_70[0, 2]) == 1.5
    # Under D=6.5, scale doubles to 2.0: 0.5/2=0.25 -> 0.0 (even), 1.5/2=0.75 -> 1.0 (even) -> 2.0.
    assert float(q_65[0, 1]) == 0.0 and float(q_65[0, 2]) == 2.0

    # Verify explicit legacy scale_divisor=6.0 / 448.0 on FP32 is honored (never silently overwritten to 7.0 / 464.0).
    edge4 = torch.zeros(32, 32, device=device, dtype=torch.float32)
    edge4[:, 0] = 6.0 + 1e-3
    edge4[:, 1] = 0.5
    q4_explicit_6 = fp4_fake_quant_weight(edge4, scale_divisor=6.0)
    q4_default_7 = fp4_fake_quant_weight(edge4)
    assert float(q4_explicit_6[0, 1]) == 0.0 and float(q4_default_7[0, 1]) == 0.5

    edge8 = torch.zeros(32, 32, device=device, dtype=torch.float32)
    edge8[0, 0] = 448.0 + 1.0
    _, s8_explicit_448 = fp8_weight_quant(
        edge8, block_size=32, scale_fmt="ue8m0", scale_dtype=torch.float8_e8m0fnu, scale_divisor=448.0
    )
    _, s8_default_464 = fp8_weight_quant(edge8, block_size=32, scale_fmt="ue8m0", scale_dtype=torch.float8_e8m0fnu)
    assert int(s8_explicit_448.view(torch.uint8).item()) == 128  # scale = 2.0
    assert int(s8_default_464.view(torch.uint8).item()) == 127  # scale = 1.0

    # Verify zero BF16 deadband: a +2e-6 FP32 step across the 1.25 midpoint changes FP4 immediately.
    anchor = torch.full((32, 32), 1.0, device=device, dtype=torch.float32)
    anchor[:, 0] = 6.0  # fix scale = 1.0
    anchor[:, 1] = 1.25 - 1e-6
    q_before = fp4_fake_quant_weight(anchor)
    q_after = fp4_fake_quant_weight(anchor + 2e-6)
    assert float(q_before[0, 1]) == 1.0 and float(q_after[0, 1]) == 1.5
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
    def __init__(self, hidden: int, inter: int, num_experts: int, *, expert_dtype: str = "fp4"):
        super().__init__()
        self.expert_dtype = expert_dtype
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
            dtype=self.expert_dtype,
            activation="silu",
        ).view_as(h)


class _TinyZeroBF16QatModel(nn.Module):
    """Model exercising MXFP4 experts, FP8 experts, standard/grouped QAT linears, gated MLP, and plain BF16."""

    def __init__(self, hidden: int = 128, inter: int = 128, num_experts: int = 4):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.veomni_proj = VeomniOp("linear", "standard", "qat")
        self.grouped_proj = DeepseekV4GroupedLinear(
            in_features_per_group=128, out_features=256, n_groups=2, bias=False
        )
        self.veomni_grouped_proj = VeomniOp("linear", "grouped", "qat")
        self.shared_mlp = _TinySharedMlp(hidden, inter)
        self.experts_fp4 = _TinyExperts(hidden, inter, num_experts, expert_dtype="fp4")
        self.experts_fp8 = _TinyExperts(hidden, inter, num_experts, expert_dtype="fp8")
        self.plain_out = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        h = self.veomni_proj(self.proj, x)
        # Also exercise empty-token unwrap paths on both standard and grouped QAT linears.
        empty_std = self.veomni_proj(self.proj, x[:, :0, :])
        empty_grp = self.veomni_grouped_proj(self.grouped_proj, x.new_empty(x.shape[0], 0, 2, 128))
        assert empty_std.numel() == 0 and empty_grp.numel() == 0
        g_in = torch.stack([h, h], dim=-2)  # [B, S, 2, 128]
        g_out = self.veomni_grouped_proj(self.grouped_proj, g_in).mean(dim=-2)
        s = self.shared_mlp(h)
        e4 = self.experts_fp4(h, top_k_index, top_k_weights)
        e8 = self.experts_fp8(h, top_k_index, top_k_weights)
        return self.plain_out(s + g_out + e4 + e8)


def _worker_two_gpu_fsdp2(expert_shard_dim: int):
    from veomni.arguments import MixedPrecisionConfig
    from veomni.distributed.offloading import build_activation_offloading_context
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

        active = resolve_low_precision_all_gather(
            model, ["auto"], MixedPrecisionConfig(param_dtype="bfloat16", reduce_dtype="float32")
        )
        assert active == ("mxfp4", "qat_fp32"), f"Unexpected active modes: {active}"

        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        fully_shard(
            model.experts_fp4,
            mesh=mesh,
            mp_policy=mp,
            reshard_after_forward=True,
            shard_placement_fn=lambda _p: Shard(expert_shard_dim),
        )
        fully_shard(
            model.experts_fp8,
            mesh=mesh,
            mp_policy=mp,
            reshard_after_forward=True,
            shard_placement_fn=lambda _p: Shard(expert_shard_dim),
        )
        fully_shard(model.shared_mlp, mesh=mesh, mp_policy=mp, reshard_after_forward=True)
        fully_shard(model, mesh=mesh, mp_policy=mp, reshard_after_forward=True)

        counts = register_low_precision_all_gather(model, ["auto"])
        assert counts == {"mxfp4": 2, "qat_fp32": 7}, f"Unexpected hook counts: {counts}"

        observed: dict[str, tuple[type, torch.dtype]] = {}

        def _obs_fp4(m, _a):
            observed["experts_fp4"] = (type(m.gate_up_proj.data), m.gate_up_proj.dtype)

        def _obs_fp8(m, _a):
            observed["experts_fp8"] = (type(m.gate_up_proj.data), m.gate_up_proj.dtype)

        def _obs_root(m, _a):
            observed["proj"] = (type(m.proj.weight.data), m.proj.weight.dtype)
            observed["grouped"] = (type(m.grouped_proj.weight.data), m.grouped_proj.weight.dtype)
            observed["plain"] = (type(m.plain_out.weight.data), m.plain_out.weight.dtype)

        handles = [
            model.experts_fp4.register_forward_pre_hook(_obs_fp4),
            model.experts_fp8.register_forward_pre_hook(_obs_fp8),
            model.register_forward_pre_hook(_obs_root),
        ]

        # Build identical per-rank batches and gather all-rank average gradients on ref for exact grad comparison.
        torch.manual_seed(999 + local_rank)
        x = torch.randn(2, 16, 128, device=device, dtype=torch.bfloat16)
        top_k_index = torch.randint(0, 4, (2, 16, 2), device=device)
        top_k_weights = torch.softmax(torch.randn(2, 16, 2, device=device, dtype=torch.bfloat16), dim=-1)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
        ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-3, foreach=False)

        def _run_ref_step():
            ref_plain_orig = ref.plain_out.weight.data.clone()
            ref.plain_out.weight.data = ref.plain_out.weight.data.bfloat16()
            y_r = ref(x, top_k_index, top_k_weights)
            (y_r.float().pow(2).mean()).backward()
            ref.plain_out.weight.data = ref_plain_orig
            # FSDP2 reduces BF16 parameter gradients in FP32 across DP ranks and averages them.
            for p in ref.parameters():
                g = p.grad.to(torch.bfloat16).float()
                dist.all_reduce(g, op=dist.ReduceOp.AVG)
                p.grad = g
            return y_r

        # Step 1: exercise sync activation offload alongside FSDP2 Order A + Order B.
        fwd_ctx, bwd_ctx = build_activation_offloading_context(
            enable_activation=True, enable_gradient_checkpointing=False
        )
        y_ref = _run_ref_step()
        with fwd_ctx:
            y = model(x, top_k_index, top_k_weights)
        assert observed["experts_fp4"][0] is PreQuantizedQatWeight
        assert observed["experts_fp8"][0] is FP32QatWeight
        assert observed["proj"][0] is FP32QatWeight
        assert observed["grouped"][0] is FP32QatWeight
        assert observed["plain"][0] is torch.Tensor and observed["plain"][1] == torch.bfloat16
        assert torch.equal(y, y_ref), f"Step 1 forward mismatch (shard_dim={expert_shard_dim})!"

        with bwd_ctx:
            (y.float().pow(2).mean()).backward()

        for (name, p), (_, ref_p) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
            actual_grad = p.grad.full_tensor()
            torch.testing.assert_close(
                actual_grad,
                ref_p.grad,
                rtol=1e-5,
                atol=1e-6,
                msg=f"Step 1 gradient mismatch on {name} (shard_dim={expert_shard_dim})",
            )

        opt.step()
        ref_opt.step()
        opt.zero_grad()
        ref_opt.zero_grad()

        for (name, p), (_, ref_p) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
            torch.testing.assert_close(
                p.full_tensor(),
                ref_p.data,
                rtol=1e-5,
                atol=1e-6,
                msg=f"Step 1 post-AdamW weight mismatch on {name} (shard_dim={expert_shard_dim})",
            )

        # Step 2: Simulate verl RL CPU offload -> GPU reload + hook re-attach!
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
        from veomni.distributed.offloading import load_model_to_gpu

        # Calling reattach while still on CPU must fail fast instead of attaching CUDA hooks to CPU shards.
        with pytest.raises(ValueError, match="accelerator-resident parameters"):
            reattach_low_precision_all_gather(model)

        # VeOmni's own load_model_to_gpu() must automatically reattach all low-precision all-gather hooks.
        load_model_to_gpu(model, device)
        assert reattach_low_precision_all_gather(model) == 0, "load_model_to_gpu should have reattached all hooks"

        y_ref2 = _run_ref_step()
        y2 = model(x, top_k_index, top_k_weights)
        assert observed["experts_fp4"][0] is PreQuantizedQatWeight, "MXFP4 hook lost after reload!"
        assert observed["experts_fp8"][0] is FP32QatWeight, "FP8 expert hook lost after reload!"
        assert observed["proj"][0] is FP32QatWeight, "QAT FP32 hook lost after reload!"
        assert observed["grouped"][0] is FP32QatWeight, "Grouped QAT FP32 hook lost after reload!"
        assert observed["plain"][0] is torch.Tensor and observed["plain"][1] == torch.bfloat16
        assert torch.equal(y2, y_ref2), f"Step 2 post-reload forward mismatch (shard_dim={expert_shard_dim})!"

        (y2.float().pow(2).mean()).backward()
        for (name, p), (_, ref_p) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
            torch.testing.assert_close(
                p.grad.full_tensor(),
                ref_p.grad,
                rtol=1e-5,
                atol=1e-6,
                msg=f"Step 2 post-reload gradient mismatch on {name} (shard_dim={expert_shard_dim})",
            )
        opt.step()
        opt.zero_grad()
        for h in handles:
            h.remove()
    finally:
        clear_parallel_state()


def _worker_two_gpu_fsdp2_cpu_offload(expert_shard_dim: int = 1):
    """2-GPU FSDP2 worker verifying CPUOffloadPolicy + MXFP4 + QAT FP32 across 2 steps, clip_grad_norm, AdamW, and export."""
    from veomni.arguments import MixedPrecisionConfig
    from veomni.distributed.parallel_state import ParallelState, clear_parallel_state, set_parallel_state

    local_rank = dist.get_rank()
    world_size = dist.get_world_size()
    device_type = get_device_type()
    device = torch.device(f"{device_type}:{local_rank}")
    set_parallel_state(ParallelState(dp_size=world_size, dp_shard_size=world_size))

    try:
        mesh = init_device_mesh(device_type, (world_size,))

        torch.manual_seed(1234)
        ref = _TinyZeroBF16QatModel().to(device=device, dtype=torch.float32)
        with torch.no_grad():
            for p in ref.parameters():
                p.normal_(0.0, 0.05)
        model = _TinyZeroBF16QatModel().to(device="cpu", dtype=torch.float32)
        model.load_state_dict({k: v.cpu() for k, v in ref.state_dict().items()})

        active = resolve_low_precision_all_gather(
            model,
            ["auto"],
            MixedPrecisionConfig(param_dtype="bfloat16", reduce_dtype="float32"),
            offload=True,
        )
        assert active == ("mxfp4", "qat_fp32"), f"Unexpected active modes under CPU offload: {active}"

        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        offload_policy = CPUOffloadPolicy(pin_memory=False)
        fully_shard(
            model.experts_fp4,
            mesh=mesh,
            mp_policy=mp,
            offload_policy=offload_policy,
            reshard_after_forward=True,
            shard_placement_fn=lambda _p: Shard(expert_shard_dim),
        )
        fully_shard(
            model.experts_fp8,
            mesh=mesh,
            mp_policy=mp,
            offload_policy=offload_policy,
            reshard_after_forward=True,
            shard_placement_fn=lambda _p: Shard(expert_shard_dim),
        )
        fully_shard(
            model.shared_mlp,
            mesh=mesh,
            mp_policy=mp,
            offload_policy=offload_policy,
            reshard_after_forward=True,
        )
        fully_shard(
            model,
            mesh=mesh,
            mp_policy=mp,
            offload_policy=offload_policy,
            reshard_after_forward=True,
        )

        counts = register_low_precision_all_gather(model, ["auto"])
        assert counts == {"mxfp4": 2, "qat_fp32": 7}, f"Unexpected hook counts: {counts}"
        for name, p in model.named_parameters():
            assert p.to_local().device.type == "cpu", f"Expected CPU shard for {name}, got {p.to_local().device}"

        observed: dict[str, tuple[type, torch.dtype]] = {}

        def _obs_fp4(m, _a):
            observed["experts_fp4"] = (type(m.gate_up_proj.data), m.gate_up_proj.dtype)

        def _obs_fp8(m, _a):
            observed["experts_fp8"] = (type(m.gate_up_proj.data), m.gate_up_proj.dtype)

        def _obs_root(m, _a):
            observed["proj"] = (type(m.proj.weight.data), m.proj.weight.dtype)
            observed["grouped"] = (type(m.grouped_proj.weight.data), m.grouped_proj.weight.dtype)
            observed["plain"] = (type(m.plain_out.weight.data), m.plain_out.weight.dtype)

        handles = [
            model.experts_fp4.register_forward_pre_hook(_obs_fp4),
            model.experts_fp8.register_forward_pre_hook(_obs_fp8),
            model.register_forward_pre_hook(_obs_root),
        ]

        torch.manual_seed(999 + local_rank)
        x = torch.randn(2, 16, 128, device=device, dtype=torch.bfloat16)
        top_k_index = torch.randint(0, 4, (2, 16, 2), device=device)
        top_k_weights = torch.softmax(torch.randn(2, 16, 2, device=device, dtype=torch.bfloat16), dim=-1)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
        ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-3, foreach=False)

        def _run_ref_step():
            ref_plain_orig = ref.plain_out.weight.data.clone()
            ref.plain_out.weight.data = ref.plain_out.weight.data.bfloat16()
            y_r = ref(x, top_k_index, top_k_weights)
            (y_r.float().pow(2).mean()).backward()
            ref.plain_out.weight.data = ref_plain_orig
            for p in ref.parameters():
                g = p.grad.to(torch.bfloat16).float()
                dist.all_reduce(g, op=dist.ReduceOp.AVG)
                p.grad = g
            return y_r

        for step in (1, 2):
            observed.clear()
            y_ref = _run_ref_step()
            y = model(x, top_k_index, top_k_weights)
            assert observed["experts_fp4"][0] is PreQuantizedQatWeight
            assert observed["experts_fp8"][0] is FP32QatWeight
            assert observed["proj"][0] is FP32QatWeight
            assert observed["grouped"][0] is FP32QatWeight
            assert observed["plain"][0] is torch.Tensor and observed["plain"][1] == torch.bfloat16
            assert torch.equal(y, y_ref), f"CPU-offload Step {step} forward mismatch (shard_dim={expert_shard_dim})!"

            (y.float().pow(2).mean()).backward()
            for (name, p), (_, ref_p) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
                assert p.grad.to_local().device.type == "cpu", f"Expected CPU grad for {name}"
                actual_grad = p.grad.to(device).full_tensor()
                torch.testing.assert_close(
                    actual_grad,
                    ref_p.grad,
                    rtol=1e-5,
                    atol=1e-6,
                    msg=f"CPU-offload Step {step} grad mismatch on {name}",
                )

            from veomni.distributed.fsdp2.clip_grad_norm import _cpu_offload_fsdp2_clip_grad_norm

            grad_norm = _cpu_offload_fsdp2_clip_grad_norm(model, 10.0)
            assert torch.isfinite(torch.as_tensor(grad_norm))
            torch.nn.utils.clip_grad_norm_(ref.parameters(), 10.0)

            opt.step()
            ref_opt.step()
            opt.zero_grad()
            ref_opt.zero_grad()

            # Verify streaming per-parameter export (p.to(device).full_tensor()) returns plain Tensor & matches ref.
            for (name, p), (_, ref_p) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
                assert p.to_local().device.type == "cpu"
                exported = p.to(device).full_tensor()
                assert type(exported) is torch.Tensor, f"Exported weight leaked subclass: {type(exported)}"
                torch.testing.assert_close(
                    exported,
                    ref_p.data,
                    rtol=1e-5,
                    atol=1e-6,
                    msg=f"CPU-offload Step {step} post-AdamW export mismatch on {name}",
                )

        # Verify reattach is a safe no-op for CPU-offloaded parameters.
        assert reattach_low_precision_all_gather(model) == 0
        for h in handles:
            h.remove()
    finally:
        clear_parallel_state()


@pytest.mark.launch_plan(provider=_LAUNCH)
@pytest.mark.parametrize("expert_shard_dim", [0, 1], ids=["shard0_packed", "shard1_unpacked"])
@pytest.mark.skipif(
    not _HAS_SM90_QAT or runner_device_count() < 2,
    reason="Requires >=2 NVIDIA SM90+ CUDA GPUs with TileLang and Triton",
)
def test_zero_bf16_qat_two_gpu_fsdp2_and_rl_reload(expert_shard_dim):
    """2-GPU FSDP2 verifies Shard(0) packed & Shard(1) unpacked MXFP4, FP8 experts, grouped linear, grads & reload."""
    torchrun(_worker_two_gpu_fsdp2, _LAUNCH.nproc, expert_shard_dim)


@pytest.mark.launch_plan(provider=_LAUNCH)
@pytest.mark.parametrize("expert_shard_dim", [0, 1], ids=["shard0_packed", "shard1_unpacked"])
@pytest.mark.skipif(
    not _HAS_SM90_QAT or runner_device_count() < 2,
    reason="Requires >=2 NVIDIA SM90+ CUDA GPUs with TileLang and Triton",
)
def test_zero_bf16_qat_two_gpu_fsdp2_cpu_offload_policy(expert_shard_dim):
    """2-GPU FSDP2 CPUOffloadPolicy verifies Zero-BF16 MXFP4 & QAT FP32 all-gather, AdamW, clip_grad, and export."""
    torchrun(_worker_two_gpu_fsdp2_cpu_offload, _LAUNCH.nproc, expert_shard_dim)


@pytest.mark.skipif(not _HAS_SM90_QAT, reason="Requires NVIDIA SM90+ CUDA GPU with TileLang")
def test_unwrap_prequantized_weight_exempted_from_activation_offload():
    """Unwrapped PreQuantizedQatWeight views saved by autograd are recognized as FSDP-owned gathered weights."""
    from veomni.distributed.fsdp2.low_precision_weight import unwrap_prequantized_qat_weight

    device = torch.device(get_device_type())
    raw = torch.randn(4, 32, 32, device=device, dtype=torch.bfloat16)
    wrapped = nn.Parameter(PreQuantizedQatWeight(raw, fmt="mxfp4"), requires_grad=True)
    unwrapped = unwrap_prequantized_qat_weight(wrapped)
    assert unwrapped.data_ptr() == raw.data_ptr()
    assert is_low_precision_gathered_weight(wrapped)
    assert is_low_precision_gathered_weight(unwrapped)
