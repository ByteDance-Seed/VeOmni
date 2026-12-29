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
    GatheredWeight,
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

    # Verify Even/RTNE divisor 7.0 on (6.0, 7.0]: peak 6.8 keeps scale=1 and preserves exact 0.5 / 1.5
    # on sibling elements without triggering a scale-doubling cliff.
    blk = torch.zeros(32, 32, device=device, dtype=torch.float32)
    blk[:, 0] = 6.8
    blk[:, 1] = 0.5
    blk[:, 2] = 1.5
    q_fp32 = fp4_fake_quant_weight(blk)
    assert float(q_fp32[0, 0]) == 6.0
    assert float(q_fp32[0, 1]) == 0.5 and float(q_fp32[0, 2]) == 1.5

    # Verify FP8 UE8M0 anti-cliff divisor 464.0 keeps scale=1.0 on 448.0 + 1.0.
    edge8 = torch.zeros(32, 32, device=device, dtype=torch.float32)
    edge8[0, 0] = 448.0 + 1.0
    _, s8_fp32 = fp8_weight_quant(edge8, block_size=32, scale_fmt="ue8m0", scale_dtype=torch.float8_e8m0fnu)
    assert int(s8_fp32.view(torch.uint8).item()) == 127  # scale = 1.0

    # Verify zero BF16 deadband: a +2e-6 FP32 step across the 1.25 midpoint changes FP4 immediately.
    anchor = torch.full((32, 32), 1.0, device=device, dtype=torch.float32)
    anchor[:, 0] = 6.0  # fix scale = 1.0
    anchor[:, 1] = 1.25 - 1e-6
    q_before = fp4_fake_quant_weight(anchor)
    q_after = fp4_fake_quant_weight(anchor + 2e-6)
    assert float(q_before[0, 1]) == 1.0 and float(q_after[0, 1]) == 1.5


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


def _worker_two_gpu_fsdp2(expert_shard_dim: int, cpu_offload: bool = False):
    from contextlib import nullcontext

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

        model_device = "cpu" if cpu_offload else device
        model = _TinyZeroBF16QatModel().to(device=model_device, dtype=torch.float32)
        model.load_state_dict({k: v.to(model_device) for k, v in ref.state_dict().items()})

        active = resolve_low_precision_all_gather(
            model, MixedPrecisionConfig(param_dtype="bfloat16", reduce_dtype="float32")
        )
        assert active == ("fp32", "mxfp4"), f"Unexpected active modes: {active}"

        fsdp_kwargs = {
            "mesh": mesh,
            "mp_policy": MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
            "reshard_after_forward": True,
        }
        if cpu_offload:
            fsdp_kwargs["offload_policy"] = CPUOffloadPolicy(pin_memory=False)
        for mod in (model.experts_fp4, model.experts_fp8):
            fully_shard(mod, **fsdp_kwargs, shard_placement_fn=lambda _p: Shard(expert_shard_dim))
        fully_shard(model.shared_mlp, **fsdp_kwargs)
        fully_shard(model, **fsdp_kwargs)

        counts = register_low_precision_all_gather(model)
        assert counts == {"mxfp4": 2, "fp32": 7}, f"Unexpected hook counts: {counts}"
        if cpu_offload:
            for name, p in model.named_parameters():
                assert p.to_local().device.type == "cpu", f"Expected CPU shard for {name}"

        observed: dict[str, tuple[type, str | None, torch.dtype]] = {}

        def _snap(p):
            d = p.data
            return (type(d), getattr(d, "fmt", None), p.dtype)

        handles = [
            model.experts_fp4.register_forward_pre_hook(
                lambda m, _a: observed.__setitem__("experts_fp4", _snap(m.gate_up_proj))
            ),
            model.experts_fp8.register_forward_pre_hook(
                lambda m, _a: observed.__setitem__("experts_fp8", _snap(m.gate_up_proj))
            ),
            model.register_forward_pre_hook(
                lambda m, _a: observed.update(
                    {
                        "proj": _snap(m.proj.weight),
                        "grouped": _snap(m.grouped_proj.weight),
                        "plain": _snap(m.plain_out.weight),
                    }
                )
            ),
        ]

        def _assert_observed():
            assert observed["experts_fp4"] == (GatheredWeight, "mxfp4", torch.bfloat16)
            assert observed["experts_fp8"] == (GatheredWeight, "fp32", torch.bfloat16)
            assert observed["proj"] == (GatheredWeight, "fp32", torch.bfloat16)
            assert observed["grouped"] == (GatheredWeight, "fp32", torch.bfloat16)
            assert observed["plain"] == (torch.Tensor, None, torch.bfloat16)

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

        def _run_step(step: int, *, use_act_offload: bool = False):
            observed.clear()
            if use_act_offload:
                fwd_ctx, bwd_ctx = build_activation_offloading_context(
                    enable_activation=True, enable_gradient_checkpointing=False
                )
            else:
                fwd_ctx, bwd_ctx = nullcontext(), nullcontext()

            y_ref = _run_ref_step()
            with fwd_ctx:
                y = model(x, top_k_index, top_k_weights)
            _assert_observed()
            assert torch.equal(y, y_ref), (
                f"Step {step} forward mismatch (shard={expert_shard_dim}, offload={cpu_offload})"
            )

            with bwd_ctx:
                (y.float().pow(2).mean()).backward()
            for (name, p), (_, ref_p) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
                if cpu_offload:
                    assert p.grad.to_local().device.type == "cpu", f"Expected CPU grad for {name}"
                actual_grad = p.grad.to(device).full_tensor() if cpu_offload else p.grad.full_tensor()
                torch.testing.assert_close(
                    actual_grad, ref_p.grad, rtol=1e-5, atol=1e-6, msg=f"Step {step} grad {name}"
                )

            if cpu_offload:
                from veomni.distributed.fsdp2.clip_grad_norm import _cpu_offload_fsdp2_clip_grad_norm

                assert torch.isfinite(torch.as_tensor(_cpu_offload_fsdp2_clip_grad_norm(model, 10.0)))
                torch.nn.utils.clip_grad_norm_(ref.parameters(), 10.0)

            opt.step()
            ref_opt.step()
            opt.zero_grad()
            ref_opt.zero_grad()

            for (name, p), (_, ref_p) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
                exported = p.to(device).full_tensor() if cpu_offload else p.full_tensor()
                assert type(exported) is torch.Tensor, f"Exported weight leaked subclass: {type(exported)}"
                torch.testing.assert_close(
                    exported, ref_p.data, rtol=1e-5, atol=1e-6, msg=f"Step {step} weight {name}"
                )

        _run_step(1, use_act_offload=not cpu_offload)

        if not cpu_offload:
            # Simulate verl RL CPU offload -> GPU reload + automatic hook re-attach.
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

            load_model_to_gpu(model, device)
            assert reattach_low_precision_all_gather(model) == 0

        _run_step(2)
        if cpu_offload:
            assert reattach_low_precision_all_gather(model) == 0
        for h in handles:
            h.remove()
    finally:
        clear_parallel_state()


@pytest.mark.launch_plan(provider=_LAUNCH)
@pytest.mark.parametrize(
    ("expert_shard_dim", "cpu_offload"),
    [(0, False), (1, False), (1, True)],
    ids=["shard0_packed", "shard1_unpacked", "shard1_cpu_offload"],
)
@pytest.mark.skipif(
    not _HAS_SM90_QAT or runner_device_count() < 2,
    reason="Requires >=2 NVIDIA SM90+ CUDA GPUs with TileLang and Triton",
)
def test_zero_bf16_qat_two_gpu_fsdp2(expert_shard_dim, cpu_offload):
    """2-GPU FSDP2 verifies MXFP4 (Shard(0)/Shard(1)), FP32 QAT, CPUOffloadPolicy, grads, AdamW & RL reload."""
    torchrun(_worker_two_gpu_fsdp2, _LAUNCH.nproc, expert_shard_dim, cpu_offload)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_unwrap_gathered_weight_exempted_from_activation_offload():
    """Unwrapped GatheredWeight views saved by autograd are recognized as FSDP-owned gathered weights."""
    from veomni.distributed.fsdp2.low_precision_weight import unwrap_gathered_weight

    raw = torch.randn(4, 32, 32, dtype=torch.bfloat16)
    wrapped = nn.Parameter(GatheredWeight(raw, fmt="mxfp4"), requires_grad=True)
    unwrapped = unwrap_gathered_weight(wrapped)
    assert unwrapped.data_ptr() == raw.data_ptr()
    assert is_low_precision_gathered_weight(wrapped)
    assert is_low_precision_gathered_weight(unwrapped)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_gathered_weight_and_qat_custom_ops_compile_fullgraph(monkeypatch):
    """GatheredWeight (__tensor_flatten__) and QAT custom_ops trace under torch.compile(fullgraph=True)."""
    from veomni.distributed.fsdp2.low_precision_weight import unwrap_gathered_weight
    from veomni.ops.qat import fp8_blockwise

    monkeypatch.setattr(fp8_blockwise, "fp8_quantizer_backend", lambda device=None: "reference")
    monkeypatch.setattr(
        fp8_blockwise,
        "_act_quant_impl",
        lambda x, block_size, scale_fmt, scale_dtype=torch.float32, dequant=False, backend=None: x.to(
            torch.bfloat16
        ).clone(),
    )
    monkeypatch.setattr(
        fp8_blockwise,
        "_weight_quant_impl",
        lambda x, block_size, scale_fmt, scale_dtype=torch.float32, dequant=False, backend=None: x.to(
            torch.bfloat16
        ).clone(),
    )

    def fn(x, w_fp32, w_preq):
        xq = fp8_blockwise.fp8_fake_quant_act(x, block_size=128)
        wq = fp8_blockwise.fp8_fake_quant_weight(w_fp32, block_size=128)
        h = torch.nn.functional.linear(xq, wq)
        return torch.nn.functional.linear(h, unwrap_gathered_weight(w_preq))

    compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)
    x = torch.randn(2, 128, dtype=torch.bfloat16, requires_grad=True)
    w_fp32 = nn.Parameter(GatheredWeight(torch.randn(128, 128, dtype=torch.float32), fmt="fp32"), requires_grad=True)
    w_preq = nn.Parameter(GatheredWeight(torch.randn(128, 128, dtype=torch.bfloat16), fmt="mxfp4"), requires_grad=True)

    y_ref = fn(x, w_fp32, w_preq)
    g_ref = torch.autograd.grad(y_ref.float().square().mean(), (x, w_fp32, w_preq))
    y_cmp = compiled(x, w_fp32, w_preq)
    g_cmp = torch.autograd.grad(y_cmp.float().square().mean(), (x, w_fp32, w_preq))

    torch.testing.assert_close(y_cmp, y_ref, rtol=0, atol=0)
    for actual, expected in zip(g_cmp, g_ref, strict=True):
        assert actual.dtype == torch.bfloat16
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
