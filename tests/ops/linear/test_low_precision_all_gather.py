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
    _validate_dense_param,
    register_low_precision_all_gather,
    register_mxfp8_all_gather,
)
from veomni.distributed.fsdp2.low_precision_weight import GatheredWeight, MXFP8AllGather
from veomni.ops import OpsSelection, VeomniOp
from veomni.ops.torchao import torchao_fp8_linear, torchao_mxfp8_linear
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
            assert len(payload) == 1 and payload[0].dtype == master.dtype
        else:
            assert len(payload) == 4
            assert all(p.dtype == torch.uint8 and p.is_contiguous() for p in payload)
            assert sum(p.nbytes for p in payload) == 2 * (shard.numel() + shard.numel() // 32)
        inputs.append(payload)
    # Native FSDP2 concatenates rank inputs for each output and restores its logical shape.
    return tuple(torch.cat(parts) for parts in zip(*inputs, strict=True)), metadata


@pytest.mark.parametrize(("world", "master_dtype"), [(1, torch.float32), (2, torch.float32)])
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
            torch.testing.assert_close(mx.dequantize(), _mxfp8_roundtrip(operand), rtol=0, atol=0)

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
        reference = _mxfp8_reference(x.detach(), master, bias.detach(), dy)
        reference = (reference[0], reference[1], reference[2].to(weight.dtype), reference[3])
    else:
        reference = (dy, torch.zeros_like(x), torch.zeros_like(master, dtype=weight.dtype), torch.zeros_like(bias))
    for actual, expected in zip((output, x.grad, weight.grad, bias.grad), reference, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [0, 17])
def test_tensorwise_payload_and_gradients(mesh, tokens):
    pytest.importorskip("torchao")
    from veomni.distributed.fsdp2.low_precision_all_gather import TensorwiseFP8AllGather
    from veomni.ops.torchao import _float8_linear_configs

    gen = torch.Generator().manual_seed(138)
    master = torch.randn(48, 96, generator=gen)
    _, mm_config = _float8_linear_configs("tensorwise", True)
    hook = TensorwiseFP8AllGather(mm_config)
    outputs, scale = hook.pre(master, mesh, master.shape, master.stride(), None, None)
    assert len(outputs) == 1 and outputs[0].dtype == torch.uint8 and outputs[0].nbytes == master.numel()
    assert scale.numel() == 1 and scale.dtype == torch.float32
    weight, _ = hook.post(master, outputs, scale, torch.bfloat16)
    _check_activation_offload(weight.t())
    x = torch.randn(2, tokens, 96, generator=gen, dtype=torch.bfloat16, requires_grad=True)
    bias = torch.randn(48, generator=gen, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(2, tokens, 48, generator=gen, dtype=torch.bfloat16)

    def run(w):
        w = nn.Parameter(w)
        y = torchao_fp8_linear(x, w, bias, recipe="tensorwise", emulated=True)
        dx, dw, db = torch.autograd.grad(y, (x, w, bias), dy)
        return y, dx, dw.to(weight.dtype), db

    torch.testing.assert_close(run(weight), run(master), rtol=0, atol=0)


def test_tensorwise_empty_input_never_materializes_the_weight(mesh):
    """No GEMM runs, and the only weight-sized high-precision tensor is the zero ``grad_weight``."""
    pytest.importorskip("torchao")
    from torch.utils._python_dispatch import TorchDispatchMode

    from veomni.distributed.fsdp2.low_precision_all_gather import TensorwiseFP8AllGather
    from veomni.ops.torchao import _float8_linear_configs

    gen = torch.Generator().manual_seed(138)
    master = torch.randn(48, 96, generator=gen)
    _, mm_config = _float8_linear_configs("tensorwise", True)
    hook = TensorwiseFP8AllGather(mm_config)
    outputs, scale = hook.pre(master, mesh, master.shape, master.stride(), None, None)
    weight = nn.Parameter(hook.post(master, outputs, scale, torch.bfloat16)[0])
    x = torch.randn(2, 0, 96, generator=gen, dtype=torch.bfloat16, requires_grad=True)
    bias = torch.randn(48, generator=gen, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(2, 0, 48, generator=gen, dtype=torch.bfloat16)

    class _Trace(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.gemms, self.weight_sized = [], []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            del types
            out = func(*args, **(kwargs or {}))
            name = str(func)
            if name.startswith(("aten.linear.", "aten.mm.", "aten.addmm.")):
                self.gemms.append(name)
            self.weight_sized += [
                (name, t)
                for t in (out if isinstance(out, (tuple, list)) else (out,))
                if isinstance(t, torch.Tensor) and t.numel() == master.numel() and t.dtype != torch.float8_e4m3fn
            ]
            return out

    trace = _Trace()
    with trace:
        output = torchao_fp8_linear(x, weight, bias, recipe="tensorwise", emulated=True)
        torch.autograd.grad(output, (x, weight, bias), dy)

    assert not trace.gemms, trace.gemms
    # Count storages, not operator outputs: a later view of one storage is not another copy.
    copies = {t.data_ptr() for _, t in trace.weight_sized}
    assert len(copies) == 1 and trace.weight_sized[-1][1].count_nonzero() == 0, trace.weight_sized


def test_tensorwise_empty_input_rejects_mismatched_operands(mesh):
    """An empty input still has to match the weight and the bias, and all operands have to share one device."""
    pytest.importorskip("torchao")
    from torchao.float8.float8_training_tensor import Float8TrainingTensor, GemmInputRole

    from veomni.distributed.fsdp2.low_precision_all_gather import TensorwiseFP8AllGather
    from veomni.ops.torchao import _float8_linear_configs

    master = torch.randn(48, 96)
    _, mm_config = _float8_linear_configs("tensorwise", True)
    hook = TensorwiseFP8AllGather(mm_config)
    outputs, scale = hook.pre(master, mesh, master.shape, master.stride(), None, None)
    weight = hook.post(master, outputs, scale, torch.bfloat16)[0]
    # A second device without a second accelerator: the wrapper only records it.
    meta_weight = Float8TrainingTensor(
        torch.empty(48, 96, device="meta", dtype=torch.float8_e4m3fn),
        torch.empty((), device="meta"),
        torch.bfloat16,
        mm_config,
        GemmInputRole.WEIGHT,
    )

    with pytest.raises(ValueError, match="Expected 96 input features"):
        torchao_fp8_linear(
            torch.empty(2, 0, 95, dtype=torch.bfloat16), weight, None, recipe="tensorwise", emulated=True
        )

    with pytest.raises(ValueError, match="Expected bias of shape"):
        torchao_fp8_linear(
            torch.empty(2, 0, 96, dtype=torch.bfloat16),
            weight,
            torch.empty(47, dtype=torch.bfloat16),
            recipe="tensorwise",
            emulated=True,
        )

    with pytest.raises(ValueError, match="same device"):
        torchao_fp8_linear(
            torch.empty(2, 0, 96, dtype=torch.bfloat16), meta_weight, None, recipe="tensorwise", emulated=True
        )

    with pytest.raises(ValueError, match="same device"):
        torchao_fp8_linear(
            torch.empty(2, 0, 96, dtype=torch.bfloat16),
            weight,
            torch.empty(48, dtype=torch.bfloat16, device="meta"),
            recipe="tensorwise",
            emulated=True,
        )


def test_activation_offload_leaves_gathered_buffers_owned_by_fsdp():
    def payload(rows, cols):
        return torch.empty((rows, cols), device="meta", dtype=torch.uint8)

    mxfp8_payload = (payload(64, 96), payload(64, 3), payload(64, 96), payload(2, 96))
    mxfp8_weight = GatheredWeight(mxfp8_payload[0], fmt="mxfp8", payload=mxfp8_payload)
    fp8_q = torch.empty((2, 128, 128), device="meta", dtype=torch.float8_e4m3fn)
    fp8_s = torch.empty((2, 1, 1), device="meta", dtype=torch.float32)
    fp8_weight = GatheredWeight(fp8_q, fmt="fp8", payload=(fp8_q, fp8_s))
    _check_activation_offload(mxfp8_weight, fp8_weight)


def _check_activation_offload(*weights):
    from veomni.distributed.async_offload import async_save_on_cpu
    from veomni.distributed.offloading import OffloadPolicy, custom_save_on_cpu

    seen = []

    def record_check(tensor):
        seen.append(tensor)
        return tensor.data_ptr() != 0

    sync = custom_save_on_cpu(pin_memory=True)
    offload = async_save_on_cpu(0, 2, manager=None, custom_check_fn=record_check)
    for weight in weights:
        packed = sync.pack_hook(weight)
        assert packed[0] is OffloadPolicy.IGNORE
        assert sync.unpack_hook(packed) is weight
        assert offload.unpack_hook(offload.pack_hook(weight)) is weight
    assert seen == []


def _linear_target(name, **kwargs):
    owner = nn.Module()
    setattr(owner, name, nn.Linear(64, 64, bias=False))
    row = OpsSelection(name="torchao", kwargs={"dtype": "mxfp8", "emulated": True, **kwargs})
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


@pytest.mark.parametrize(
    ("other", "error"),
    [
        ({"dtype": "fp8", "recipe": "rowwise"}, "conflicting all-gather configs"),
        ({"dtype": "mxfp8"}, "conflicting all-gather configs"),
    ],
)
def test_shared_tensorwise_weight_rejects_incompatible_consumers(other, error):
    pytest.importorskip("torchao")
    model = nn.Sequential(_linear_target("q_proj", dtype="fp8"), _linear_target("k_proj", **other))
    model[1].k_proj.weight = model[0].q_proj.weight
    with pytest.raises(ValueError, match=error):
        register_low_precision_all_gather(model)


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
    """Saved weights survive post-forward reshard and in-place re-unshard before backward."""
    pytest.importorskip("torchao")
    _check_lifecycle(mesh, "mxfp8")
    _check_lifecycle(mesh, "fp8")


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="cpu"))
def test_tensorwise_fp8_two_rank_fsdp(tmp_path):
    pytest.importorskip("torchao")
    if not dist.is_gloo_available():
        pytest.skip("CPU FSDP test requires Gloo.")
    torch.multiprocessing.spawn(_tensorwise_worker, args=((tmp_path / "rdzv").as_uri(),), nprocs=2)


def _tensorwise_worker(rank, url):
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2)
    try:
        _check_lifecycle(init_device_mesh("cpu", (2,)), "fp8")
    finally:
        dist.destroy_process_group()


def _check_lifecycle(mesh, dtype):
    from torchao.float8.float8_training_tensor import Float8TrainingTensor

    # Tensorwise GEMMs require aligned full weights, but each of two shards may have 24 rows.
    width = 48 if dtype == "fp8" else 64
    kwargs = {"dtype": dtype, "emulated": True}
    weight_type = Float8TrainingTensor if dtype == "fp8" else GatheredWeight

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(width, width, bias=False)
            row = OpsSelection(name="torchao", kwargs=kwargs)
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
            assert register_low_precision_all_gather(model, [dtype]) == {dtype: 2}
        return model, torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)

    torch.manual_seed(7)
    base = nn.Sequential(_Block(), _Block())
    if dtype == "fp8":
        # Force the two shards to disagree on the tensor scales.
        for block in base:
            with torch.no_grad():
                block.proj.weight[width // 2 :].mul_(8)
    state_dict = {k: v.detach().clone() for k, v in base.state_dict().items()}
    gathered, opt_gathered = build_model(state_dict, gather=True)
    # Reference runs directly on unsharded FP32 master weights (matching FP32-direct quantization
    # without BF16 weight truncation) and reduces BF16 parameter gradients in FP32 like FSDP2.
    ref = nn.Sequential(_Block(), _Block())
    ref.load_state_dict(state_dict)
    opt_ref = torch.optim.AdamW(ref.parameters(), lr=1e-3, foreach=False)

    for step in range(2):
        gen = torch.Generator().manual_seed(900 + step)
        x = torch.randn(2, 32, width, generator=gen, dtype=torch.bfloat16)
        loss_g = gathered(x).float().square().mean()
        # Reshard after forward must have freed every gathered payload buffer before backward.
        for block in gathered:
            assert isinstance(block, FSDPModule)
            for fsdp_param in block._get_fsdp_state()._fsdp_param_group.fsdp_params:
                assert isinstance(fsdp_param._unsharded_param, weight_type)
                weight = fsdp_param._unsharded_param
                payload = (weight._data, weight._scale) if dtype == "fp8" else weight.payload
                assert all(t.untyped_storage().nbytes() == 0 for t in payload)
        loss_g.backward()

        loss_r = ref(x).float().square().mean()
        loss_r.backward()
        for pr in ref.parameters():
            grad = pr.grad.to(torch.bfloat16).float()
            if mesh.size() > 1:
                dist.all_reduce(grad, group=mesh.get_group(), op=dist.ReduceOp.AVG)
            pr.grad = grad

        torch.testing.assert_close(loss_g, loss_r, rtol=0, atol=0)
        for (_, pg), (_, pr) in zip(gathered.named_parameters(), ref.named_parameters(), strict=True):
            torch.testing.assert_close(pg.grad.full_tensor(), pr.grad, rtol=0, atol=0)
        opt_gathered.step()
        opt_ref.step()
        opt_gathered.zero_grad(set_to_none=True)
        opt_ref.zero_grad(set_to_none=True)
        for (_, pg), (_, pr) in zip(gathered.named_parameters(), ref.named_parameters(), strict=True):
            torch.testing.assert_close(pg.full_tensor(), pr.data, rtol=0, atol=0)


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
    for tensorwise in (False, True):
        with pytest.raises(ValueError, match=r"does not support tensor parallel; .*q_proj\.weight"):
            _validate_dense_param(_fake_fsdp_param(dtensor=True), "q_proj.weight", tensorwise=tensorwise)

    # The shard-shape rejection still applies when TP is not involved.
    with pytest.raises(ValueError, match="32-element blocks"):
        _validate_dense_param(_fake_fsdp_param(local_shape=(64, 48)), "q_proj.weight", tensorwise=False)


@pytest.mark.parametrize("shape", [(40, 64), (64, 40)])
def test_tensorwise_requires_aligned_global_dimensions(shape):
    param = _fake_fsdp_param(orig_shape=shape, local_shape=(shape[0] // 2, shape[1]))
    with pytest.raises(ValueError, match="global dimensions divisible by 16"):
        _validate_dense_param(param, "q_proj.weight", tensorwise=True)


def test_gathered_weight_repr_and_unsupported_op_messages():
    """``print(model)`` must work, and unsupported ops must point at the master weights."""
    pytest.importorskip("torchao")
    payload = (torch.zeros(8, 4), torch.zeros(8, 1), torch.zeros(8, 4), torch.zeros(1, 4))
    weight = GatheredWeight(payload[0], fmt="mxfp8", payload=payload)

    text = repr(weight)
    assert "GatheredWeight" in text and "row=(8, 4)" in text and "col=(8, 4)" in text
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
