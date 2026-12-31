"""Independent HC injection references, registry contracts and NPU gradients."""

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.ops.utils import require_triton_ascend
from veomni.ops import OP_REGISTRY, VeomniOp
from veomni.ops.kernels.qhc_inject import eager, triton_forward
from veomni.utils.device import IS_NPU_AVAILABLE


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _require_hc_triton() -> None:
    if not IS_NPU_AVAILABLE or not torch.npu.is_available():
        pytest.skip("Ascend device unavailable")
    require_triton_ascend()


def reference(residual, hidden, weights):
    """Independent grouped expression with the eager broadcast reduction graph."""
    grouped = residual.unflatten(-1, (weights.shape[-1], hidden.shape[-1]))
    return (grouped + hidden.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


def operands(device="cpu", dtype=torch.float32, hidden=13, groups=4, rows=3, strided=False):
    """Build independent leaf operands, optionally with noncontiguous strides."""
    torch.manual_seed(71)
    result = []
    for width in (groups * hidden, hidden, groups):
        value = torch.randn(2, rows, width * (2 if strided else 1), device=device, dtype=dtype)
        if strided:
            value = value[..., ::2]
        result.append(value.detach().requires_grad_())
    return result


@pytest.mark.parametrize("rows", [0, 3])
@pytest.mark.parametrize("strided", [False, True])
def test_eager_matches_independent_reference(rows, strided):
    args = operands(rows=rows, strided=strided)
    actual, expected = eager(*args), reference(*args)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    gradient = torch.randn_like(actual)
    ga = torch.autograd.grad(actual, args, gradient, retain_graph=True)
    ge = torch.autograd.grad(expected, args, gradient)
    for a, e in zip(ga, ge):
        torch.testing.assert_close(a, e)


def test_registry_and_explicit_npu_requirement():
    assert {"eager", "triton"} <= set(OP_REGISTRY.list_registered("qhc_inject", "standard"))
    with pytest.raises(ValueError, match="Ascend NPU"):
        triton_forward(*operands())
    with pytest.raises((ValueError, KeyError, RuntimeError)):
        VeomniOp("qhc_inject", "standard", "unknown")


@pytest.mark.parametrize("error", ["dtype", "leading", "width"])
def test_contract_rejects_incompatible_inputs(error):
    args = operands()
    if error == "dtype":
        args[2] = args[2].double()
    elif error == "leading":
        args[2] = args[2][:, :1]
    else:
        args[0] = args[0][..., :-1]
    with pytest.raises(ValueError):
        triton_forward(*args)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("hidden,groups,rows,strided", [(13, 2, 3, False), (2560, 4, 7, False), (13, 4, 3, True)])
def test_triton_forward_backward(dtype, hidden, groups, rows, strided):
    _require_hc_triton()
    args = operands("npu", dtype, hidden, groups, rows, strided)
    actual = VeomniOp("qhc_inject", "standard", "triton")(*args)
    expected = reference(*args)
    torch.testing.assert_close(
        actual, expected, atol=1e-6 if dtype == torch.float32 else 0, rtol=1e-6 if dtype == torch.float32 else 0
    )
    gradient = torch.randn_like(actual)
    ga = torch.autograd.grad(actual, args, gradient, retain_graph=True)
    ge = torch.autograd.grad(expected, args, gradient)
    torch.testing.assert_close(ga[0], gradient, atol=0, rtol=0)
    for a, e in zip(ga[1:], ge[1:]):
        torch.testing.assert_close(
            a, e, atol=3e-5 if dtype == torch.float32 else 0.03, rtol=3e-5 if dtype == torch.float32 else 0.02
        )


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.parametrize("needs", [(True, False, False), (False, True, False), (False, False, True)])
def test_triton_partial_gradients(needs):
    _require_hc_triton()
    args = [arg.requires_grad_(need) for arg, need in zip(operands("npu"), needs)]
    actual, expected = VeomniOp("qhc_inject", "standard", "triton")(*args), reference(*args)
    selected = [arg for arg in args if arg.requires_grad]
    gradient = torch.randn_like(actual)
    ga = torch.autograd.grad(actual, selected, gradient, retain_graph=True)
    ge = torch.autograd.grad(expected, selected, gradient)
    torch.testing.assert_close(ga[0], ge[0], atol=3e-5, rtol=3e-5)


def test_eager_preserves_mixed_dtype_promotion():
    args = operands()
    args[1:] = [x.detach().to(torch.bfloat16).requires_grad_() for x in args[1:]]
    actual, expected = eager(*args), reference(*args)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    gradient = torch.randn_like(actual)
    ga = torch.autograd.grad(actual, args, gradient, retain_graph=True)
    ge = torch.autograd.grad(expected, args, gradient)
    for a, e in zip(ga, ge):
        torch.testing.assert_close(a, e, atol=0, rtol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.parametrize("checkpointed", [False, True])
def test_triton_saved_tensor_hooks_and_recompute(checkpointed):
    _require_hc_triton()
    from torch.utils.checkpoint import checkpoint

    args = operands("npu", torch.bfloat16, hidden=2560, groups=4, rows=2)
    op = VeomniOp("qhc_inject", "standard", "triton")
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (t.device, t.cpu()), lambda saved: saved[1].to(saved[0])):
        actual = checkpoint(op, *args, use_reentrant=False) if checkpointed else op(*args)
    expected = reference(*args)
    grad = torch.randn_like(actual)
    ga = torch.autograd.grad(actual, args, grad, retain_graph=True)
    ge = torch.autograd.grad(expected, args, grad)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for a, e in zip(ga, ge):
        torch.testing.assert_close(a, e, atol=0.03, rtol=0.02)


@pytest.mark.parametrize(
    "name, a3", [("Ascend910_9382", True), ("Ascend910C", True), ("Ascend950", False), ("Ascend910B", False)]
)
def test_triton_device_and_shape_selection(monkeypatch, name, a3):
    from unittest.mock import Mock

    from veomni.ops.kernels import qhc_inject

    device = Mock(index=0)
    backend = Mock()
    backend.get_device_name.return_value = name
    monkeypatch.setattr(qhc_inject, "get_torch_device", lambda: backend)
    select = qhc_inject._use_a3_tiles
    assert select(device, torch.bfloat16, 2560, 4) is a3
    assert not select(device, torch.float32, 2560, 4)
    assert not select(device, torch.bfloat16, 2560, 17)
    if a3:
        assert select(device, torch.float16, 4097, 16)
    else:
        with pytest.raises(ValueError, match="FP16"):
            select(device, torch.float16, 2560, 4)
        with pytest.raises(ValueError, match="4096"):
            select(device, torch.bfloat16, 4097, 4)
    with pytest.raises(ValueError, match="4096"):
        select(device, torch.float32, 4097, 4)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.parametrize(
    "dtype,hidden,groups,needs",
    [
        (torch.float16, 2560, 4, (True, True, True)),
        (torch.bfloat16, 4097, 4, (True, True, True)),
        (torch.bfloat16, 513, 13, (True, True, True)),
        (torch.bfloat16, 2560, 8, (False, True, False)),
        (torch.bfloat16, 2560, 8, (False, False, True)),
    ],
)
def test_a3_row_and_column_tails(dtype, hidden, groups, needs):
    from veomni.ops.kernels.qhc_inject import _is_a3

    _require_hc_triton()
    if not _is_a3(torch.device("npu")):
        pytest.skip("requires Ascend A3")
    args = [
        t[0].detach().requires_grad_(need)
        for t, need in zip(operands("npu", dtype, hidden, groups, rows=5, strided=True), needs)
    ]
    op = VeomniOp("qhc_inject", "standard", "triton")
    actual, expected = op(*args), reference(*args)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    grad = torch.randn(5, 2 * groups * hidden, dtype=dtype, device="npu")[:, ::2]
    selected = [t for t in args if t.requires_grad]
    ga = torch.autograd.grad(actual, selected, grad)
    ge = torch.autograd.grad(expected, selected, grad)
    for a, e in zip(ga, ge):
        torch.testing.assert_close(a, e, atol=0.03, rtol=0.02)
