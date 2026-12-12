# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Low-precision FSDP2 all-gather transport, selection, and lifecycle tests."""

from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.ops.linear.test_linear import _mxfp8_reference, _mxfp8_roundtrip
from veomni.distributed.fsdp2.low_precision_all_gather import (
    register_mxfp8_all_gather,
)
from veomni.distributed.fsdp2.low_precision_weight import MXFP8AllGather, MXFP8GatheredWeight
from veomni.ops import OpsSelection, VeomniOp
from veomni.ops.torchao import torchao_mxfp8_linear
from veomni.utils import device


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.fixture
def mesh(tmp_path):
    if not dist.is_gloo_available():
        pytest.skip("CPU FSDP test requires Gloo.")
    dist.init_process_group("gloo", init_method=(tmp_path / "rdzv").as_uri(), rank=0, world_size=1)
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


def _gather_inputs(hooks, master, world):
    mesh = Mock()
    mesh.size.return_value = world
    inputs = []
    for shard in master.chunk(world):
        payload, metadata = hooks.pre(shard, mesh, master.shape, master.stride(), None, None)
        assert metadata is (world == 1)
        if world == 1:
            assert len(payload) == 1 and payload[0].dtype == torch.bfloat16
        else:
            assert len(payload) == 4
            assert all(p.dtype == torch.uint8 and p.is_contiguous() for p in payload)
            assert sum(p.nbytes for p in payload) == 2 * (shard.numel() + shard.numel() // 32)
        inputs.append(payload)
    # Native FSDP2 concatenates rank inputs for each output and restores its logical shape.
    return tuple(torch.cat(parts) for parts in zip(*inputs, strict=True)), metadata


@pytest.mark.parametrize(("world", "master_dtype"), [(1, torch.bfloat16), (2, torch.float32)])
def test_gathered_mxfp8_layout_and_storage_reuse(world, master_dtype):
    pytest.importorskip("torchao")
    generator = torch.Generator().manual_seed(472)
    hooks = MXFP8AllGather(emulated=True)
    master = torch.randn(128, 96, generator=generator, dtype=master_dtype)
    outputs, metadata = _gather_inputs(hooks, master, world)
    weight, inner_tensors = hooks.post(master, outputs, metadata, torch.bfloat16)
    assert weight.dtype == torch.bfloat16 and weight.shape == master.shape
    assert tuple(t.shape for t in weight.payload) == ((128, 96), (128, 3), (128, 96), (4, 96))
    if world == 1:
        assert all(a is b for a, b in zip(weight.payload, inner_tensors, strict=True))
    else:
        assert not inner_tensors
        assert all(a.data_ptr() == b.data_ptr() for a, b in zip(weight.payload, outputs, strict=True))

    def check_values():
        for transposed in (False, True):
            mx = weight.mx(transposed=transposed, emulated=True)
            operand = master.T if transposed else master
            torch.testing.assert_close(mx.dequantize(), _mxfp8_roundtrip(operand.bfloat16()), rtol=0, atol=0)

    check_values()
    # Reshard frees the native gather outputs and any extra storage returned by post().
    # The same parameter and its aliases must see the next optimizer update on unshard.
    param = torch.nn.Parameter(torch.as_strided(weight, master.shape, master.stride(), 0))
    managed = (*outputs, *inner_tensors)
    for tensor in managed:
        tensor.untyped_storage().resize_(0)
    assert all(t.untyped_storage().nbytes() == 0 for t in param.payload)
    master.normal_(generator=generator)
    new_outputs, metadata = _gather_inputs(hooks, master, world)
    for tensor in managed:
        tensor.untyped_storage().resize_(tensor.nbytes)
    for dest, src in zip(outputs, new_outputs, strict=True):
        dest.copy_(src)
    assert hooks.post(master, outputs, metadata, torch.bfloat16, out=param) is None
    check_values()


@pytest.mark.parametrize("tokens", [0, 37])
def test_gathered_mxfp8_forward_and_gradients(tokens):
    pytest.importorskip("torchao")
    generator = torch.Generator().manual_seed(138)
    master = torch.randn(128, 96, generator=generator)
    hooks = MXFP8AllGather(emulated=True)
    outputs, metadata = _gather_inputs(hooks, master, 2)
    weight, _ = hooks.post(master, outputs, metadata, torch.bfloat16)
    weight = torch.nn.Parameter(weight)
    x = torch.randn(2, tokens, 96, generator=generator, requires_grad=True)
    bias = torch.randn(128, generator=generator, requires_grad=True)
    dy = torch.randn(2, tokens, 128, generator=generator, dtype=torch.bfloat16)
    output = torchao_mxfp8_linear(x, weight, bias, emulated=True)
    output.backward(dy)
    if tokens:
        reference = _mxfp8_reference(x.detach(), master.bfloat16(), bias.detach(), dy)
    else:
        reference = (dy, torch.zeros_like(x), torch.zeros_like(master, dtype=weight.dtype), torch.zeros_like(bias))
    for actual, expected in zip((output, x.grad, weight.grad, bias.grad), reference, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_activation_offload_leaves_gathered_buffers_owned_by_fsdp():
    from veomni.distributed.async_offload import async_save_on_cpu
    from veomni.distributed.offloading import OffloadPolicy, custom_save_on_cpu
    from veomni.ops.kernels.moe_experts.shared.fp8_weight import FP8ExpertWeight

    def payload(rows, cols):
        return torch.empty((rows, cols), device="meta", dtype=torch.uint8)

    mxfp8_weight = MXFP8GatheredWeight(payload(64, 96), payload(64, 3), payload(64, 96), payload(2, 96))
    fp8_weight = FP8ExpertWeight(
        torch.empty((2, 128, 128), device="meta", dtype=torch.float8_e4m3fn),
        torch.empty((2, 1, 1), device="meta", dtype=torch.float32),
    )
    seen = []

    def record_check(tensor):
        seen.append(tensor)
        return tensor.data_ptr() != 0

    sync = custom_save_on_cpu(pin_memory=True)
    offload = async_save_on_cpu(0, 2, manager=None, custom_check_fn=record_check)
    for weight in (mxfp8_weight, fp8_weight):
        packed = sync.pack_hook(weight)
        assert packed[0] is OffloadPolicy.IGNORE
        assert sync.unpack_hook(packed) is weight
        assert offload.unpack_hook(offload.pack_hook(weight)) is weight
    assert seen == []


def _linear_target(name, *, emulated=True):
    owner = nn.Module()
    setattr(owner, name, nn.Linear(64, 64, bias=False))
    row = OpsSelection(name="torchao", kwargs={"dtype": "mxfp8", "emulated": emulated})
    setattr(owner, f"veomni_{name}", VeomniOp("linear", "standard", row))
    return owner


@pytest.mark.parametrize("shared", ["same_row", "native_row", "unselected"])
def test_shared_weight_consumers(mesh, shared):
    pytest.importorskip("torchao")
    # DeepSeek V4's indexer_q_b_proj site consumes its owner's q_b_proj.
    model = nn.Sequential(_linear_target("q_b_proj"), _linear_target("kv_proj", emulated=shared != "native_row"))
    model[1].kv_proj.weight = model[0].q_b_proj.weight
    if shared == "unselected":
        model[1].veomni_kv_proj = VeomniOp("linear", "standard", "eager")
    fully_shard(model, mesh=mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16))

    if shared == "same_row":
        assert register_mxfp8_all_gather(model) == 1
    else:
        with pytest.raises(ValueError, match="conflicting all-gather configs|also used by"):
            register_mxfp8_all_gather(model)
        assert not hasattr(model[0].q_b_proj.weight._local_tensor, "fsdp_pre_all_gather")


def test_invalid_shard_leaves_all_hooks_uninstalled(mesh):
    pytest.importorskip("torchao")
    model = nn.Sequential(_linear_target("q_proj"), _linear_target("k_proj"))
    model[1].k_proj = nn.Linear(64, 48, bias=False)
    fully_shard(model, mesh=mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16))
    with pytest.raises(ValueError, match=r"32-element blocks: 1\.k_proj\.weight"):
        register_mxfp8_all_gather(model)
    assert all(not hasattr(p._local_tensor, "fsdp_pre_all_gather") for p in model.parameters())


def test_misnamed_or_missing_projection_raises_clear_error():
    pytest.importorskip("torchao")
    row = OpsSelection(name="torchao", kwargs={"dtype": "mxfp8", "emulated": True})

    misnamed = nn.Module()
    misnamed.q_proj = nn.Linear(64, 64, bias=False)
    misnamed.custom_q_proj = VeomniOp("linear", "standard", row)
    with pytest.raises(ValueError, match=r"custom_q_proj.*veomni_<child_attr>"):
        register_mxfp8_all_gather(misnamed)

    missing = nn.Module()
    missing.veomni_q_proj = VeomniOp("linear", "standard", row)
    with pytest.raises(ValueError, match=r"could not find child projection module at 'q_proj'"):
        register_mxfp8_all_gather(missing)

    wrong_type = nn.Module()
    wrong_type.q_proj = nn.Identity()
    wrong_type.veomni_q_proj = VeomniOp("linear", "standard", row)
    with pytest.raises(ValueError, match=r"plain nn\.Linear at q_proj\.weight, got Identity"):
        register_mxfp8_all_gather(wrong_type)


def test_non_checkpointing_fsdp2_reshard_and_unshard_lifecycle(mesh):
    """Saved MXFP8GatheredWeight survives post-forward reshard and in-place re-unshard before backward."""
    pytest.importorskip("torchao")

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(64, 64, bias=False)
            row = OpsSelection(name="torchao", kwargs={"dtype": "mxfp8", "emulated": True})
            self.veomni_proj = VeomniOp("linear", "standard", row)

        def forward(self, x):
            return self.veomni_proj(self.proj, x)

    def build_model(state_dict, *, gather):
        model = nn.Sequential(_Block(), _Block())
        model.load_state_dict(state_dict)
        mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        for block in model:
            fully_shard(block, mesh=mesh, reshard_after_forward=True, mp_policy=mp_policy)
        fully_shard(model, mesh=mesh, reshard_after_forward=True, mp_policy=mp_policy)
        if gather:
            assert register_mxfp8_all_gather(model) == 2
        return model, torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)

    torch.manual_seed(7)
    base = nn.Sequential(_Block(), _Block())
    state_dict = {k: v.detach().clone() for k, v in base.state_dict().items()}
    gathered, opt_gathered = build_model(state_dict, gather=True)
    ordinary, opt_ordinary = build_model(state_dict, gather=False)

    for step in range(2):
        gen = torch.Generator().manual_seed(900 + step)
        x = torch.randn(2, 32, 64, generator=gen, dtype=torch.bfloat16)
        loss_g = gathered(x).float().square().mean()
        # Reshard after forward must have freed every gathered payload buffer before backward.
        for block in gathered:
            assert isinstance(block, FSDPModule)
            for fsdp_param in block._get_fsdp_state()._fsdp_param_group.fsdp_params:
                assert isinstance(fsdp_param._unsharded_param, MXFP8GatheredWeight)
                assert all(t.untyped_storage().nbytes() == 0 for t in fsdp_param._unsharded_param.payload)
        loss_g.backward()

        loss_o = ordinary(x).float().square().mean()
        loss_o.backward()

        torch.testing.assert_close(loss_g, loss_o, rtol=0, atol=0)
        for (_, pg), (_, po) in zip(gathered.named_parameters(), ordinary.named_parameters(), strict=True):
            torch.testing.assert_close(pg.grad.to_local(), po.grad.to_local(), rtol=0, atol=0)
        opt_gathered.step()
        opt_ordinary.step()
        opt_gathered.zero_grad(set_to_none=True)
        opt_ordinary.zero_grad(set_to_none=True)
        for (_, pg), (_, po) in zip(gathered.named_parameters(), ordinary.named_parameters(), strict=True):
            torch.testing.assert_close(pg.to_local(), po.to_local(), rtol=0, atol=0)


def _fake_fsdp_param(*, dtensor=False, local_shape=(64, 96), orig_shape=(128, 96), world=2, **overrides):
    """Minimal stand-in for ``FSDPParam`` so each layout rejection is reachable on CPU."""
    from types import SimpleNamespace

    local = torch.empty(local_shape, dtype=torch.float32)
    defaults = dict(
        is_dtensor=dtensor,
        fsdp_placement=SimpleNamespace(dim=0),
        _orig_size=torch.Size(orig_shape),
        _sharded_local_tensor=local,
        shard_mesh_from_root=SimpleNamespace(size=lambda: world),
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_tensor_parallel_shards_get_their_own_rejection_message():
    """A TP + FSDP2 wrap must not be reported as a 32-element-block problem.

    ``is_dtensor`` is true whenever the wrap carries a TP spec, and folding it
    into the shard-shape checks used to send readers looking at divisibility.
    """
    pytest.importorskip("torchao")
    from veomni.distributed.fsdp2.low_precision_all_gather import _validate_mxfp8_param

    with pytest.raises(ValueError, match=r"does not support tensor parallel; .*q_proj\.weight"):
        _validate_mxfp8_param(_fake_fsdp_param(dtensor=True), "q_proj.weight")

    # The shard-shape rejection still applies when TP is not involved.
    with pytest.raises(ValueError, match="32-element blocks"):
        _validate_mxfp8_param(_fake_fsdp_param(local_shape=(64, 48)), "q_proj.weight")


def test_gathered_weight_repr_and_unsupported_op_messages():
    """``print(model)`` must work, and unsupported ops must point at the master weights."""
    pytest.importorskip("torchao")
    payload = (torch.zeros(8, 4), torch.zeros(8, 1), torch.zeros(8, 4), torch.zeros(1, 4))
    weight = MXFP8GatheredWeight(*payload)

    text = repr(weight)
    assert "MXFP8GatheredWeight" in text and "row=(8, 4)" in text and "col=(8, 4)" in text
    assert "row=(8, 4)" in str(weight)

    with pytest.raises(NotImplementedError, match="read the FP32 master parameter"):
        weight.clone()


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_native_mxfp8_pack_matches_torchao(dtype):
    if not device.IS_CUDA_AVAILABLE or torch.version.hip is not None or device.get_gpu_compute_capability() < 100:
        pytest.skip("Requires native MXFP8 on NVIDIA SM100+.")
    pytest.importorskip("torchao")
    target = device.get_device_type()
    # Exercise every BF16 bit pattern as a block maximum, including exact
    # power-of-two scale boundaries, signed zeros, subnormals, Inf and NaN.
    values = torch.arange(65536, device=target).short().view(torch.bfloat16)
    blocks = values[:, None].expand(-1, 32).contiguous()
    shard = torch.randn(96, 160, device=target, dtype=dtype)
    for local in (shard, blocks.to(dtype), blocks.t().contiguous().to(dtype)):
        expected = MXFP8AllGather(emulated=True)._payload(local)
        actual = MXFP8AllGather(emulated=False)._payload(local)
        for result, reference in zip(actual, expected, strict=True):
            assert result.is_contiguous()
            torch.testing.assert_close(result, reference, rtol=0, atol=0)
