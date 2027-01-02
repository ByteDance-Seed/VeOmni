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

"""Cross-entropy eager vs HF ``fixed_cross_entropy``, and fused impls vs eager."""

from __future__ import annotations

import subprocess
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from threading import Barrier

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils._python_dispatch import TorchDispatchMode
from transformers.loss.loss_utils import fixed_cross_entropy

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.ops.tol import (
    CE_FUSED_ATOL,
    CE_FUSED_GRAD_ATOL,
    CE_FUSED_GRAD_RTOL,
    CE_FUSED_RTOL,
    EAGER_ATOL,
    EAGER_GRAD_ATOL,
    EAGER_GRAD_RTOL,
    EAGER_RTOL,
)
from tests.ops.utils import make_grad_leaf, require_triton_ascend
from veomni.ops import resolve_op
from veomni.ops.kernels.loss.cross_entropy_loss.standard import chunk_loss as chunk_loss_impl
from veomni.ops.kernels.loss.cross_entropy_loss.standard import npu
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_chunk_loss_standalone_does_not_import_trainer():
    program = """
import sys
import torch
from veomni.ops import resolve_op

callback = 'veomni.trainer.callbacks.channel_loss_callback'
assert callback not in sys.modules
hidden = torch.randn(2, 4, requires_grad=True)
weight = torch.randn(7, 4, requires_grad=True)
loss = resolve_op('cross_entropy_loss', 'standard', 'chunk_loss').wrapper(
    hidden, torch.tensor([1, 2]), weight, chunk_size=1
)
loss.backward()
assert callback not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@contextmanager
def _capture_chunk_tokens(target):
    capture = {}
    token = chunk_loss_impl._CAPTURE.set(capture)
    try:
        yield
        assert "error" not in capture, capture.get("error")
        assert isinstance(capture.get("per_token"), torch.Tensor)
        target.append(capture["per_token"])
    finally:
        chunk_loss_impl._CAPTURE.reset(token)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_chunk_capture_is_nested_and_thread_local():
    barrier = Barrier(2)

    def worker(seed):
        outer, inner = {}, {}
        outer_token = chunk_loss_impl._CAPTURE.set(outer)
        try:
            inner_token = chunk_loss_impl._CAPTURE.set(inner)
            try:
                barrier.wait(timeout=10)
                hidden = torch.arange(12, dtype=torch.float32).reshape(3, 4) + seed
                weight = torch.arange(20, dtype=torch.float32).reshape(5, 4) / 11
                labels = torch.tensor([0, 1, 2])
                resolve_op("cross_entropy_loss", "standard", "chunk_loss").wrapper(
                    hidden, labels, weight, chunk_size=2
                )
                expected = F.cross_entropy(F.linear(hidden, weight), labels, reduction="none")
                torch.testing.assert_close(inner["per_token"], expected)
                assert "per_token" not in outer
            finally:
                chunk_loss_impl._CAPTURE.reset(inner_token)
            assert chunk_loss_impl._CAPTURE.get() is outer
        finally:
            chunk_loss_impl._CAPTURE.reset(outer_token)
        assert chunk_loss_impl._CAPTURE.get() is None

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker, [0, 1]))
    assert chunk_loss_impl._CAPTURE.get() is None


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_chunk_observer_failure_does_not_change_main_loss_or_gradients(monkeypatch):
    hidden = torch.randn(5, 4, requires_grad=True)
    weight = torch.randn(7, 4, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 3, -100])
    reference_hidden = hidden.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    op = resolve_op("cross_entropy_loss", "standard", "chunk_loss").wrapper
    reference = op(reference_hidden, labels, reference_weight, chunk_size=2)
    reference.backward()

    def fail_observer(*args, **kwargs):
        raise RuntimeError("injected observer failure")

    monkeypatch.setattr(chunk_loss_impl, "_append_per_token_loss", fail_observer)
    capture = {}
    token = chunk_loss_impl._CAPTURE.set(capture)
    try:
        actual = op(hidden, labels, weight, chunk_size=2)
    finally:
        chunk_loss_impl._CAPTURE.reset(token)
    actual.backward()
    assert "injected observer failure" in capture["error"]
    assert "per_token" not in capture
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, rtol=0, atol=0)
    torch.testing.assert_close(weight.grad, reference_weight.grad, rtol=0, atol=0)
    with pytest.raises(AssertionError, match="injected observer failure"), _capture_chunk_tokens([]):
        op(hidden.detach(), labels, weight.detach(), chunk_size=2)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("bias_kind", ["full", "factored"])
@pytest.mark.parametrize("trainable", ["all", "bias_only", "none"])
@pytest.mark.parametrize("all_ignored", [False, True])
def test_chunk_observer_preserves_logits_bias_and_gradients(bias_kind, trainable, all_ignored):
    """Observation must preserve both bias forms, including bias-only gradients."""
    from torch.autograd.graph import saved_tensors_hooks

    torch.manual_seed(712)
    hidden = torch.randn(2, 7, 8)
    weight = torch.randn(19, 8)
    bias = torch.randn(2, 7, 4 if bias_kind == "factored" else 19)
    tensors = [hidden, weight, bias]
    if bias_kind == "factored":
        tensors.append(torch.randn(19, 4))
    labels = torch.randint(0, 19, (2, 7))
    labels[:, 1:3] = -100
    if all_ignored:
        labels.fill_(-100)

    results, captured = [], []
    for observe in (False, True):
        args = [
            tensor.detach().clone().requires_grad_(trainable == "all" or (trainable == "bias_only" and i >= 2))
            for i, tensor in enumerate(tensors)
        ]
        context = _capture_chunk_tokens(captured) if observe else nullcontext()
        with context, saved_tensors_hooks(lambda tensor: tensor.detach().clone(), lambda tensor: tensor):
            loss = resolve_op("cross_entropy_loss", "standard", "chunk_loss").wrapper(
                args[0], labels, args[1], *args[2:], chunk_size=3
            )
            if loss.requires_grad:
                loss.backward()
        results.append((loss.detach(), *(arg.grad for arg in args)))

    for actual, expected in zip(results[1], results[0], strict=True):
        if expected is None:
            assert actual is None
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    logits = F.linear(hidden, weight)
    logits = logits + (F.linear(bias, tensors[3]) if bias_kind == "factored" else bias)
    expected_tokens = F.cross_entropy(logits.reshape(-1, 19), labels.reshape(-1), reduction="none").reshape_as(labels)
    assert len(captured) == 1
    assert not captured[0].requires_grad
    assert not torch._C._functorch.is_functorch_wrapped_tensor(captured[0])
    torch.testing.assert_close(captured[0], expected_tokens)


class _FullWeightAddCounter(TorchDispatchMode):
    def __init__(self, weight_shape):
        super().__init__()
        self.weight_shape = weight_shape
        self.out_of_place_adds = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        del types
        output = func(*args, **(kwargs or {}))
        if func == torch.ops.aten.add.Tensor and isinstance(output, Tensor) and output.shape == self.weight_shape:
            self.out_of_place_adds += 1
        return output


def _empty_weight(device: torch.device | str) -> Tensor:
    return torch.empty(0, device=device)


@pytest.mark.parametrize(
    ("seed", "num_tokens", "num_classes", "ignore_first", "num_items_in_batch"),
    (
        (0, 8, 16, True, None),
        (2, 10, 7, False, 6),
    ),
    ids=("mean-reduction", "explicit-item-count"),
)
def test_eager_logits_match_hf(seed, num_tokens, num_classes, ignore_first, num_items_in_batch):
    torch.manual_seed(seed)
    logits = torch.randn(num_tokens, num_classes, dtype=torch.float32)
    labels = torch.randint(0, num_classes, (num_tokens,))
    if ignore_first:
        labels[0] = -100

    logits_h = make_grad_leaf(logits)
    out_h = fixed_cross_entropy(logits_h, labels, num_items_in_batch=num_items_in_batch)

    logits_e = make_grad_leaf(logits)
    out_e = resolve_op("cross_entropy_loss", "standard", "eager").wrapper(
        logits_e,
        labels,
        _empty_weight(logits.device),
        num_items_in_batch=num_items_in_batch,
    )
    assert torch.allclose(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    out_h.backward()
    out_e.backward()
    assert torch.allclose(logits_e.grad, logits_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.parametrize(
    ("hidden_requires_grad", "weight_requires_grad", "expected_argnums"),
    (
        (True, True, (0, 1)),
        (True, False, (0,)),
        (False, True, (1,)),
        (False, False, None),
    ),
    ids=("all-gradients", "frozen-weight", "frozen-hidden", "inference"),
)
def test_eager_hidden_skips_unneeded_grad_and_value(
    monkeypatch: pytest.MonkeyPatch,
    hidden_requires_grad: bool,
    weight_requires_grad: bool,
    expected_argnums: tuple[int, ...] | None,
):
    """Function.forward disables grad, so unused V×H grads must use requires_grad."""
    calls: list[object] = []
    real = torch.func.grad_and_value

    def wrapped(fn, *args, **kwargs):
        calls.append(kwargs.get("argnums", args[1] if len(args) > 1 else None))
        return real(fn, *args, **kwargs)

    monkeypatch.setattr(torch.func, "grad_and_value", wrapped)
    torch.manual_seed(4)
    hidden = torch.randn(2, 4, 8, requires_grad=hidden_requires_grad)
    weight = torch.randn(6, 8, requires_grad=weight_requires_grad)
    labels = torch.randint(0, 6, (2, 4))
    loss = resolve_op("cross_entropy_loss", "standard", "eager").wrapper(hidden, labels, weight)
    assert calls == ([] if expected_argnums is None else [expected_argnums])
    assert torch.isfinite(loss).all()
    if hidden_requires_grad or weight_requires_grad:
        loss.backward()
    if hidden_requires_grad:
        assert hidden.grad is not None
    else:
        assert hidden.grad is None
    if weight_requires_grad:
        assert weight.grad is not None
    else:
        assert weight.grad is None


@pytest.mark.parametrize(
    "impl",
    (
        pytest.param("chunk_loss", id="chunk-loss"),
        pytest.param(
            "liger_kernel",
            marks=pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger fused CE needs a GPU"),
            id="liger-kernel",
        ),
    ),
)
@pytest.mark.parametrize(
    ("hidden_requires_grad", "weight_requires_grad", "expected_argnums"),
    (
        (True, True, (0, 1)),
        (True, False, (0,)),
        (False, True, (1,)),
        (False, False, None),
    ),
    ids=("all-gradients", "frozen-weight", "frozen-hidden", "inference"),
)
def test_ce_rows_skip_unneeded_grads(
    monkeypatch: pytest.MonkeyPatch,
    impl: str,
    hidden_requires_grad: bool,
    weight_requires_grad: bool,
    expected_argnums: tuple[int, ...] | None,
):
    """Every CE row honors caller mode and per-input requires_grad."""
    if impl == "liger_kernel":
        pytest.importorskip("liger_kernel")
    calls: list[object] = []
    real = torch.func.grad_and_value

    def wrapped(fn, *args, **kwargs):
        calls.append(kwargs.get("argnums", args[1] if len(args) > 1 else None))
        return real(fn, *args, **kwargs)

    monkeypatch.setattr(torch.func, "grad_and_value", wrapped)
    torch.manual_seed(4)
    device = "cuda" if impl == "liger_kernel" else "cpu"
    dtype = torch.bfloat16 if impl == "liger_kernel" else torch.float32
    hidden = torch.randn(2, 4, 8, device=device, dtype=dtype, requires_grad=hidden_requires_grad)
    weight = torch.randn(6, 8, device=device, dtype=dtype, requires_grad=weight_requires_grad)
    labels = torch.randint(0, 6, (2, 4), device=device)
    loss = resolve_op("cross_entropy_loss", "standard", impl).wrapper(hidden, labels, weight)
    assert calls == []
    assert loss.requires_grad is (hidden_requires_grad or weight_requires_grad)
    if hidden_requires_grad or weight_requires_grad:
        loss.backward()
    if hidden_requires_grad:
        assert hidden.grad is not None
    else:
        assert hidden.grad is None
    if weight_requires_grad:
        assert weight.grad is not None
    else:
        assert weight.grad is None


@pytest.mark.parametrize(
    "impl",
    (
        pytest.param("eager", id="eager"),
        pytest.param("chunk_loss", id="chunk-loss"),
        pytest.param(
            "liger_kernel",
            marks=pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger fused CE needs a GPU"),
            id="liger-kernel",
        ),
    ),
)
def test_ce_rows_skip_grads_under_no_grad(monkeypatch: pytest.MonkeyPatch, impl: str):
    """Trainable leaves under a real no_grad must not build unused grad buffers."""
    if impl == "liger_kernel":
        pytest.importorskip("liger_kernel")
    calls: list[object] = []
    real = torch.func.grad_and_value

    def wrapped(fn, *args, **kwargs):
        calls.append(kwargs.get("argnums", args[1] if len(args) > 1 else None))
        return real(fn, *args, **kwargs)

    monkeypatch.setattr(torch.func, "grad_and_value", wrapped)
    torch.manual_seed(5)
    device = "cuda" if impl == "liger_kernel" else "cpu"
    dtype = torch.bfloat16 if impl == "liger_kernel" else torch.float32
    hidden = torch.randn(2, 4, 8, device=device, dtype=dtype, requires_grad=True)
    weight = torch.randn(6, 8, device=device, dtype=dtype, requires_grad=True)
    labels = torch.randint(0, 6, (2, 4), device=device)
    with torch.no_grad():
        loss = resolve_op("cross_entropy_loss", "standard", impl).wrapper(hidden, labels, weight)
    if impl != "liger_kernel":
        assert calls == []
    assert loss.requires_grad is False
    assert torch.isfinite(loss).all()


@pytest.mark.parametrize("impl", ("eager", "chunk_loss"))
@pytest.mark.parametrize(
    ("hidden_requires_grad", "weight_requires_grad"),
    ((True, True), (True, False), (False, True)),
    ids=("all-gradients", "frozen-weight", "frozen-hidden"),
)
def test_ce_matches_without_hooks_under_activation_offload(
    impl: str, hidden_requires_grad: bool, weight_requires_grad: bool
):
    """Sync activation offload keeps saved-tensor hooks installed around forward."""
    from veomni.distributed.offloading import build_activation_offloading_context

    torch.manual_seed(6)
    hidden = torch.randn(2, 4, 8, requires_grad=hidden_requires_grad)
    weight = torch.randn(6, 8, requires_grad=weight_requires_grad)
    labels = torch.randint(0, 6, (2, 4))
    fn = resolve_op("cross_entropy_loss", "standard", impl).wrapper
    fwd_context, _ = build_activation_offloading_context(enable_activation=True)

    with fwd_context:
        loss = fn(hidden, labels, weight)
    if hidden_requires_grad or weight_requires_grad:
        loss.backward()

    hidden_ref = hidden.detach().clone().requires_grad_(hidden_requires_grad)
    weight_ref = weight.detach().clone().requires_grad_(weight_requires_grad)
    loss_ref = fn(hidden_ref, labels, weight_ref)
    if hidden_requires_grad or weight_requires_grad:
        loss_ref.backward()

    torch.testing.assert_close(loss, loss_ref)
    if hidden_requires_grad:
        torch.testing.assert_close(hidden.grad, hidden_ref.grad)
    else:
        assert hidden.grad is None
    if weight_requires_grad:
        torch.testing.assert_close(weight.grad, weight_ref.grad)
    else:
        assert weight.grad is None


def test_eager_offload_saves_precomputed_grads_not_logits():
    """The hooked save is the reduced grad, not the ``[tokens, vocab]`` logits."""
    from torch.autograd.graph import saved_tensors_hooks

    packed: list[tuple[int, ...]] = []

    def pack(tensor: Tensor) -> Tensor:
        packed.append(tuple(tensor.shape))
        return tensor.detach()

    def unpack(tensor: Tensor) -> Tensor:
        return tensor

    torch.manual_seed(7)
    hidden = torch.randn(2, 4, 8, requires_grad=True)
    weight = torch.randn(6, 8, requires_grad=True)
    labels = torch.randint(0, 6, (2, 4))
    fn = resolve_op("cross_entropy_loss", "standard", "eager").wrapper
    with saved_tensors_hooks(pack, unpack):
        loss = fn(hidden, labels, weight)
    assert packed == [(2, 4, 8), (6, 8)]
    loss.backward()
    assert hidden.grad is not None and weight.grad is not None


def test_liger_adapter_detaches_vendor_inputs_when_grad_disabled(monkeypatch: pytest.MonkeyPatch):
    """Adapter contract: vendor sees detached inputs when the caller disables grads."""
    liger_ce = pytest.importorskip("liger_kernel.ops.fused_linear_cross_entropy")
    from veomni.ops.kernels.loss.cross_entropy_loss.standard import liger_kernel as liger_row

    captured: dict[str, object] = {}

    def spy(_input, weight, target, **kwargs):
        captured["input_requires_grad"] = _input.requires_grad
        captured["weight_requires_grad"] = weight.requires_grad
        captured["grad_weight"] = None
        return _input.new_zeros(()), None, None, None, None, None

    monkeypatch.setattr(liger_ce, "fused_linear_cross_entropy_forward", spy)
    hidden = torch.randn(2, 4, 8, requires_grad=True)
    weight = torch.randn(6, 8, requires_grad=True)
    labels = torch.randint(0, 6, (2, 4))
    loss, _saved = liger_row.forward(hidden, labels, weight, grad_enabled=False)
    assert captured["input_requires_grad"] is False
    assert captured["weight_requires_grad"] is False
    assert captured["grad_weight"] is None
    assert loss.requires_grad is False


def _install_fake_liger_ce_forward(monkeypatch: pytest.MonkeyPatch, forward_fn) -> None:
    """Stub ``liger_kernel.ops.fused_linear_cross_entropy.fused_linear_cross_entropy_forward``."""
    liger_pkg = types.ModuleType("liger_kernel")
    liger_ops_pkg = types.ModuleType("liger_kernel.ops")
    liger_ce_mod = types.ModuleType("liger_kernel.ops.fused_linear_cross_entropy")
    liger_ce_mod.fused_linear_cross_entropy_forward = forward_fn
    liger_ops_pkg.fused_linear_cross_entropy = liger_ce_mod
    liger_pkg.ops = liger_ops_pkg

    monkeypatch.setitem(sys.modules, "liger_kernel", liger_pkg)
    monkeypatch.setitem(sys.modules, "liger_kernel.ops", liger_ops_pkg)
    monkeypatch.setitem(sys.modules, "liger_kernel.ops.fused_linear_cross_entropy", liger_ce_mod)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("return_len", [6, 7])
def test_liger_adapter_unpacks_6_and_7_tuple_forward_outputs(
    monkeypatch: pytest.MonkeyPatch,
    return_len: int,
):
    """Adapter handles both liger <0.8.0 (6-tuple) and >=0.8.0 (7-tuple with predicted_tokens)."""
    from veomni.ops.kernels.loss.cross_entropy_loss.standard import liger_kernel as liger_row

    expected_loss = torch.tensor(2.4)
    expected_grad_hidden = torch.randn(8, 8)
    expected_grad_weight = torch.randn(6, 8)
    predicted_tokens_sentinel = torch.zeros(8, dtype=torch.long)

    def spy(_input, weight, target, **kwargs):
        if return_len == 6:
            return expected_loss, None, None, expected_grad_hidden, expected_grad_weight, None
        return (
            expected_loss,
            None,
            None,
            predicted_tokens_sentinel,
            expected_grad_hidden,
            expected_grad_weight,
            None,
        )

    _install_fake_liger_ce_forward(monkeypatch, spy)

    hidden = torch.randn(2, 4, 8, requires_grad=True)
    weight = torch.randn(6, 8, requires_grad=True)
    labels = torch.randint(0, 6, (2, 4))
    loss, saved = liger_row.forward(hidden, labels, weight, num_items_in_batch=4, grad_enabled=True)

    torch.testing.assert_close(loss, expected_loss / 4.0)
    torch.testing.assert_close(saved.tensors[1], expected_grad_hidden / 4.0)
    torch.testing.assert_close(saved.tensors[2], expected_grad_weight / 4.0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("return_len", [5, 8])
def test_liger_adapter_rejects_unexpected_forward_tuple_length(
    monkeypatch: pytest.MonkeyPatch,
    return_len: int,
):
    """Adapter raises a clear RuntimeError on unsupported Liger return tuple lengths."""
    from veomni.ops.kernels.loss.cross_entropy_loss.standard import liger_kernel as liger_row

    def bad_spy(_input, weight, target, **kwargs):
        return (torch.tensor(2.4),) + (None,) * (return_len - 1)

    _install_fake_liger_ce_forward(monkeypatch, bad_spy)

    hidden = torch.randn(2, 4, 8, requires_grad=True)
    weight = torch.randn(6, 8, requires_grad=True)
    labels = torch.randint(0, 6, (2, 4))
    with pytest.raises(RuntimeError, match=f"Unexpected return tuple length {return_len}"):
        liger_row.forward(hidden, labels, weight, grad_enabled=True)


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger fused CE needs a GPU")
def test_liger_skips_vendor_weight_grad_buffer_under_no_grad(monkeypatch: pytest.MonkeyPatch):
    """Detach vendor inputs so Liger does not allocate the ``V×H`` weight buffer."""
    pytest.importorskip("liger_kernel")
    from liger_kernel.ops import fused_linear_cross_entropy as liger_ce

    captured: dict[str, object] = {}
    real = liger_ce.fused_linear_cross_entropy_forward

    def spy(*args, **kwargs):
        hidden = args[0] if args else kwargs["_input"]
        weight = args[1] if len(args) > 1 else kwargs["weight"]
        result = real(*args, **kwargs)
        captured["input_requires_grad"] = hidden.requires_grad
        captured["weight_requires_grad"] = weight.requires_grad
        captured["grad_hidden"] = result[-3]
        captured["grad_weight"] = result[-2]
        return result

    monkeypatch.setattr(liger_ce, "fused_linear_cross_entropy_forward", spy)
    torch.manual_seed(6)
    hidden = torch.randn(2, 4, 8, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(6, 8, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, 6, (2, 4), device="cuda")
    with torch.no_grad():
        loss = resolve_op("cross_entropy_loss", "standard", "liger_kernel").wrapper(hidden, labels, weight)
    assert captured["input_requires_grad"] is False
    assert captured["weight_requires_grad"] is False
    assert captured["grad_weight"] is None
    assert loss.requires_grad is False
    assert torch.isfinite(loss).all()


def test_eager_fp16_logits_do_not_overflow_outside_cross_entropy():
    logits = torch.ones(128, 1024, dtype=torch.float16)
    labels = torch.zeros(128, dtype=torch.long)

    logits_h = make_grad_leaf(logits)
    out_h = F.cross_entropy(logits_h.float(), labels)
    logits_e = make_grad_leaf(logits)
    out_e = resolve_op("cross_entropy_loss", "standard", "eager").wrapper(
        logits_e, labels, _empty_weight(logits.device)
    )

    torch.testing.assert_close(out_e, out_h)
    out_h.backward()
    out_e.backward()
    torch.testing.assert_close(logits_e.grad, logits_h.grad)


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
def test_eager_logits_allow_infinite_mask_values(dtype):
    logits = torch.tensor([[0.0, -torch.inf, 1.0]], dtype=dtype)
    labels = torch.tensor([2])

    logits_h = make_grad_leaf(logits)
    out_h = F.cross_entropy(logits_h.float(), labels)
    logits_e = make_grad_leaf(logits)
    out_e = resolve_op("cross_entropy_loss", "standard", "eager").wrapper(
        logits_e, labels, _empty_weight(logits.device)
    )

    torch.testing.assert_close(out_e, out_h)
    out_h.backward()
    out_e.backward()
    torch.testing.assert_close(logits_e.grad, logits_h.grad)


@pytest.mark.parametrize(
    ("num_tokens", "num_items_in_batch"),
    (
        pytest.param(0, None, id="empty"),
        pytest.param(3, None, id="all-ignored"),
        pytest.param(3, 0, id="all-ignored-zero-items"),
        pytest.param(3, torch.tensor(0), id="all-ignored-zero-items-tensor"),
    ),
)
def test_eager_empty_or_all_ignored_returns_connected_zero(num_tokens: int, num_items_in_batch: int | Tensor | None):
    logits = torch.randn(num_tokens, 4, requires_grad=True)
    labels = torch.full((num_tokens,), -100, dtype=torch.long)

    loss = resolve_op("cross_entropy_loss", "standard", "eager").wrapper(
        logits,
        labels,
        _empty_weight(logits.device),
        num_items_in_batch=num_items_in_batch,
    )

    assert loss.item() == 0.0
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


@pytest.mark.parametrize(
    ("impl", "device"),
    (
        pytest.param("chunk_loss", "cpu", id="chunk-loss"),
        pytest.param(
            "liger_kernel",
            "cuda",
            marks=pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger fused CE needs a GPU"),
            id="liger-kernel",
        ),
    ),
)
@pytest.mark.parametrize("tensor_count", (False, True), ids=("integer-count", "tensor-count"))
def test_fused_all_ignored_zero_items_returns_connected_zero(impl: str, device: str, tensor_count: bool):
    """Fused CE rows preserve the eager contract for an explicit zero count."""
    if impl == "liger_kernel":
        pytest.importorskip("liger_kernel")
    hidden = torch.randn(3, 4, device=device, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(8, 4, device=device, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.full((3,), -100, device=device, dtype=torch.long)
    num_items_in_batch = torch.tensor(0, device=device) if tensor_count else 0

    loss = resolve_op("cross_entropy_loss", "standard", impl).wrapper(
        hidden,
        labels,
        weight,
        num_items_in_batch=num_items_in_batch,
    )

    assert loss.item() == 0.0
    loss.backward()
    torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden))
    torch.testing.assert_close(weight.grad, torch.zeros_like(weight))


def test_eager_matches_hf_hidden_weight():
    torch.manual_seed(1)
    hidden = torch.randn(4, 8, 32, dtype=torch.float32)
    weight = torch.randn(16, 32, dtype=torch.float32)
    labels = torch.randint(0, 16, (4, 8))
    labels[:, 0] = -100

    hidden_h, weight_h = make_grad_leaf(hidden), make_grad_leaf(weight)
    out_h = fixed_cross_entropy(F.linear(hidden_h.reshape(-1, 32), weight_h), labels.reshape(-1))

    hidden_e, weight_e = make_grad_leaf(hidden), make_grad_leaf(weight)
    out_e = resolve_op("cross_entropy_loss", "standard", "eager").wrapper(hidden_e, labels, weight_e)
    assert torch.allclose(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    out_h.backward()
    out_e.backward()
    assert torch.allclose(hidden_e.grad, hidden_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(weight_e.grad, weight_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_chunk_loss_matches_eager_with_uneven_valid_tokens():
    eager = resolve_op("cross_entropy_loss", "standard", "eager").wrapper
    other = resolve_op("cross_entropy_loss", "standard", "chunk_loss").wrapper
    torch.manual_seed(0)
    hidden = torch.randn(2, 20, 16, dtype=torch.float32)
    weight = torch.randn(8, 16, dtype=torch.float32)
    labels = torch.randint(0, 8, (2, 20))
    labels.reshape(-1)[[0, 1, 2, 7, 8, 20, 27, 28, 29, 30]] = -100

    hidden_e, weight_e = make_grad_leaf(hidden), make_grad_leaf(weight)
    hidden_o, weight_o = make_grad_leaf(hidden), make_grad_leaf(weight)
    out_e = eager(hidden_e, labels, weight_e)
    counter = _FullWeightAddCounter(weight.shape)
    with counter:
        out_o = other(hidden_o, labels, weight_o, chunk_size=7)
    assert counter.out_of_place_adds == 0
    assert torch.allclose(out_e, out_o, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    out_e.backward()
    out_o.backward()
    assert torch.allclose(hidden_e.grad, hidden_o.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(weight_e.grad, weight_o.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="requires native NPU")
@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(13, 8), (2, 13, 8)])
@pytest.mark.parametrize("frozen", [None, "hidden", "weight", "both"])
@pytest.mark.parametrize("ignore_index", [-100, 2, 999])
def test_npu_chunk_parity(monkeypatch, dtype, shape, frozen, ignore_index):
    """Compare eager loss and gradients across dtypes, shapes and frozen inputs."""
    torch.manual_seed(127)
    hidden = torch.randn(shape, device="npu", dtype=dtype).requires_grad_(frozen not in ("hidden", "both"))
    weight = torch.randn(19, 8, device="npu", dtype=dtype).requires_grad_(frozen not in ("weight", "both"))
    labels = torch.randint(0, 19, shape[:-1], device="npu")
    labels[..., :5] = ignore_index
    logits = F.linear(hidden, weight).float()
    reference = (
        F.cross_entropy(logits.reshape(-1, 19), labels.reshape(-1), ignore_index=ignore_index, reduction="sum") / 31
    )
    native_forward = npu.torch_npu.npu_cross_entropy_loss
    native_rows = []

    def record_native_rows(logits, *args, **kwargs):
        """Record the compacted row count passed to the real Ascend kernel."""
        native_rows.append(logits.shape[0])
        return native_forward(logits, *args, **kwargs)

    monkeypatch.setattr(npu.torch_npu, "npu_cross_entropy_loss", record_native_rows)
    op = resolve_op("cross_entropy_loss", "standard", "chunk_loss").wrapper
    actual = op(hidden, labels, weight, ignore_index=ignore_index, num_items_in_batch=torch.tensor(31), chunk_size=4)
    valid_rows = [(chunk != ignore_index).sum().item() for chunk in labels.cpu().split(4, dim=-1)]
    assert native_rows
    assert native_rows == [rows for rows in valid_rows if rows]
    torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)
    inputs = tuple(value for value in (hidden, weight) if value.requires_grad)
    if inputs:
        expected = torch.autograd.grad(reference * 2.75, inputs)
        grads = torch.autograd.grad(actual * 2.75, inputs)
        for value, target in zip(grads, expected, strict=True):
            torch.testing.assert_close(value, target, atol=2e-2 if dtype != torch.float32 else 2e-6, rtol=2e-2)


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="requires native NPU")
@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.parametrize("count", [None, 0, 37, torch.tensor(0), torch.tensor(37)])
def test_npu_all_ignore_compacts_before_projection(monkeypatch, count):
    """Verify ignored chunks project zero rows and produce zero loss and gradients."""
    hidden = torch.randn(2, 9, 7, device="npu", requires_grad=True)
    weight = torch.randn(19, 7, device="npu", requires_grad=True)
    labels = torch.full((2, 9), -100, device="npu")
    original = F.linear
    rows = []

    def record(input, weight, bias=None):
        """Record the compacted row count before forwarding to the real Linear."""
        rows.append(input.shape[0])
        return original(input, weight, bias)

    monkeypatch.setattr(npu.F, "linear", record)
    loss = resolve_op("cross_entropy_loss", "standard", "chunk_loss").wrapper(
        hidden, labels, weight, chunk_size=4, num_items_in_batch=count
    )
    grads = torch.autograd.grad(loss, (hidden, weight))
    assert rows == [0, 0, 0]
    assert loss == 0
    assert all(torch.count_nonzero(grad) == 0 for grad in grads)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("mode", ["bias", "factored_bias", "observer"])
def test_special_arguments_bypass_native_ce(monkeypatch, mode):
    """Keep full/factored bias and token observation on the eager CE path."""
    hidden, weight = torch.randn(3, 4), torch.randn(7, 4)
    labels = torch.tensor([0, 1, 2])
    monkeypatch.setattr(chunk_loss_impl, "can_use_fused_ce", lambda *args: True)

    def fail(*args):
        """Fail if a special-argument call reaches native CE."""
        raise AssertionError("native CE must not consume bias or observer calls")

    monkeypatch.setattr(chunk_loss_impl, "fused_linear_ce", fail)
    kwargs = {}
    if mode == "observer":
        observed = []
        kwargs["observe"] = lambda logits, labels: observed.append(logits.shape)
    else:
        kwargs["logits_bias"] = torch.randn(3, 2 if mode == "factored_bias" else 7)
        if mode == "factored_bias":
            kwargs["logits_bias_weight"] = torch.randn(7, 2)
    loss = chunk_loss_impl._ce_loss_func(hidden, weight, labels, 3, -100, **kwargs)
    assert torch.isfinite(loss)
    if mode == "observer":
        assert observed == [torch.Size([3, 7])]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_native_guard_rejects_cpu():
    """Reject CPU tensors even when the optional native NPU backend is installed."""
    assert not npu.can_use_fused_ce(torch.randn(3, 4), torch.randn(7, 4), torch.tensor([0, 1, 2]))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("ignore_index", [2, 999, -1])
def test_custom_ignore_rejects_remaining_native_sentinel(ignore_index):
    """Reject an unmasked native sentinel when the caller selects another ignore index."""
    with pytest.raises(IndexError, match="out of bounds"):
        npu.fused_linear_ce(
            torch.randn(3, 4), torch.randn(7, 4), torch.tensor([0, -100, ignore_index]), 2, ignore_index
        )


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="requires native NPU")
@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
def test_native_guard_rejects_unsupported_inputs(monkeypatch):
    """Reject unsupported labels, devices, dtypes, row counts and compilation."""
    hidden = torch.randn(3, 4, device="npu")
    weight = torch.randn(7, 4, device="npu")
    labels = torch.tensor([0, 1, 2], device="npu")
    assert npu.can_use_fused_ce(hidden, weight, labels)
    assert not npu.can_use_fused_ce(hidden, weight, labels.to(torch.int32))
    assert not npu.can_use_fused_ce(hidden, weight.cpu(), labels)
    assert not npu.can_use_fused_ce(hidden.to(torch.bfloat16), weight, labels)
    assert npu.can_use_fused_ce(hidden[:1].expand(200_000, -1), weight, labels[:1].expand(200_000))
    assert not npu.can_use_fused_ce(hidden[:1].expand(200_001, -1), weight, labels[:1].expand(200_001))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert not npu.can_use_fused_ce(hidden, weight, labels)


def test_chunk_loss_does_not_copy_full_noncontiguous_hidden():
    from veomni.ops.kernels.loss.cross_entropy_loss.standard import chunk_loss

    hidden_shape = (2, 7, 4)

    class FullHiddenCloneCounter(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.full_hidden_clones = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            del types
            output = func(*args, **(kwargs or {}))
            if func == torch.ops.aten.clone.default and isinstance(output, Tensor) and output.shape == hidden_shape:
                self.full_hidden_clones += 1
            return output

    torch.manual_seed(9)
    hidden = torch.randn(7, 2, hidden_shape[-1]).transpose(0, 1)
    assert hidden.shape == hidden_shape
    assert not hidden.is_contiguous()
    labels = torch.randint(0, 16, hidden_shape[:-1])
    weight = torch.randn(16, hidden_shape[-1])
    counter = FullHiddenCloneCounter()

    with counter:
        chunk_loss.forward(hidden, labels, weight, chunk_size=2)

    assert counter.full_hidden_clones == 0


@pytest.mark.parametrize(
    ("hidden_shape", "labels_shape"),
    (
        ((2, 3, 4), (2, 0)),
        ((2, 0, 4), (2, 3)),
    ),
)
def test_chunk_loss_rejects_mismatched_empty_token_counts(hidden_shape, labels_shape):
    hidden = torch.randn(hidden_shape)
    labels = torch.zeros(labels_shape, dtype=torch.long)
    weight = torch.randn(8, hidden_shape[-1])

    with pytest.raises(ValueError, match="token count"):
        resolve_op("cross_entropy_loss", "standard", "chunk_loss").wrapper(hidden, labels, weight)


@pytest.mark.parametrize("impl", ["eager", "chunk_loss"])
def test_chunk_loss_empty_returns_connected_zero(impl):
    hidden = torch.empty(2, 0, 4, requires_grad=True)
    labels = torch.empty(2, 0, dtype=torch.long)
    weight = torch.randn(8, 4, requires_grad=True)

    loss = resolve_op("cross_entropy_loss", "standard", impl).wrapper(hidden, labels, weight)

    assert loss.item() == 0.0
    loss.backward()
    torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden))
    torch.testing.assert_close(weight.grad, torch.zeros_like(weight))


def test_liger_empty_backward_returns_three_grads():
    from veomni.ops.kernels.loss.cross_entropy_loss.standard import liger_kernel as liger_row

    hidden = torch.empty(2, 0, 4, requires_grad=True)
    labels = torch.empty(2, 0, dtype=torch.long)
    weight = torch.randn(8, 4, requires_grad=True)

    loss, saved = liger_row.forward(hidden, labels, weight, grad_enabled=True)
    assert loss.item() == 0.0
    grads = liger_row.backward(torch.ones_like(loss), saved)
    assert len(grads) == 3
    assert grads[0] is not None and grads[0].shape == hidden.shape
    assert grads[1] is None
    assert grads[2] is not None and grads[2].shape == weight.shape


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger fused CE needs a GPU")
@pytest.mark.parametrize(
    ("seed", "hidden_requires_grad", "weight_requires_grad", "num_items_in_batch", "noncontiguous"),
    (
        pytest.param(0, True, True, None, False, id="all-gradients"),
        pytest.param(5, True, False, None, False, id="frozen-weight"),
        pytest.param(6, False, True, None, False, id="frozen-hidden"),
        pytest.param(3, True, True, 12, False, id="num-items"),
        pytest.param(1, True, True, None, True, id="noncontiguous-hidden"),
    ),
)
def test_liger_matches_eager(
    seed: int,
    hidden_requires_grad: bool,
    weight_requires_grad: bool,
    num_items_in_batch: int | None,
    noncontiguous: bool,
):
    pytest.importorskip("liger_kernel")
    eager = resolve_op("cross_entropy_loss", "standard", "eager").wrapper
    other = resolve_op("cross_entropy_loss", "standard", "liger_kernel").wrapper
    torch.manual_seed(seed)
    batch_size = 4 if noncontiguous else 2
    hidden = torch.randn(batch_size, 16, 32, device="cuda", dtype=torch.bfloat16)
    if noncontiguous:
        hidden = hidden.transpose(0, 1).contiguous().transpose(0, 1)
        assert not hidden.is_contiguous()
    weight = torch.randn(64, 32, device="cuda", dtype=torch.bfloat16)
    labels = torch.randint(0, 64, (batch_size, 16), device="cuda")
    labels[:, 0] = -100

    hidden_e = hidden.detach().requires_grad_(hidden_requires_grad)
    hidden_o = hidden.detach().requires_grad_(hidden_requires_grad)
    weight_e = weight.detach().requires_grad_(weight_requires_grad)
    weight_o = weight.detach().requires_grad_(weight_requires_grad)
    kwargs = {} if num_items_in_batch is None else {"num_items_in_batch": num_items_in_batch}
    out_e = eager(hidden_e, labels, weight_e, **kwargs)
    out_o = other(hidden_o, labels, weight_o, **kwargs)
    assert torch.allclose(out_e.float(), out_o.float(), atol=CE_FUSED_ATOL, rtol=CE_FUSED_RTOL)

    out_e.backward()
    out_o.backward()
    for eager_input, other_input, requires_grad in (
        (hidden_e, hidden_o, hidden_requires_grad),
        (weight_e, weight_o, weight_requires_grad),
    ):
        if requires_grad:
            assert torch.allclose(
                eager_input.grad.float(),
                other_input.grad.float(),
                atol=CE_FUSED_GRAD_ATOL,
                rtol=CE_FUSED_GRAD_RTOL,
            )
        else:
            assert eager_input.grad is None
            assert other_input.grad is None


def test_for_causal_lm_loss_forwards_chunk_size_only_to_chunk_loss():
    from veomni.models.loss_utils.cross_entropy_loss import ForCausalLMLoss

    seen: dict[str, object] = {}

    def token_op(hidden, labels, weight, *, ignore_index, num_items_in_batch=None, chunk_size=1024):
        seen["chunk_size"] = chunk_size
        seen["keys"] = "chunk_size"
        return hidden.sum() * 0

    token_op.impl = "chunk_loss"
    hidden = torch.randn(2, 4, 8)
    labels = torch.zeros(2, 4, dtype=torch.long)
    weight = torch.randn(6, 8)
    ForCausalLMLoss(hidden_states=hidden, labels=labels, weights=weight, op=token_op, chunk_size=3)
    assert seen["chunk_size"] == 3

    def eager_op(hidden, labels, weight, *, ignore_index, num_items_in_batch=None):
        seen["eager"] = True
        return hidden.sum() * 0

    eager_op.impl = "eager"
    ForCausalLMLoss(hidden_states=hidden, labels=labels, weights=weight, op=eager_op, chunk_size=3)
    assert seen["eager"] is True


@pytest.mark.parametrize(
    ("impl", "device"),
    (
        pytest.param(
            "cce",
            "npu",
            marks=[
                pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="CCE requires native NPU"),
                pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator")),
            ],
            id="cce",
        ),
        pytest.param("chunk_loss", "cpu", id="chunk-loss"),
        pytest.param(
            "liger_kernel",
            "cuda",
            marks=pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger fused CE needs a GPU"),
            id="liger",
        ),
    ),
)
def test_hidden_state_implementations_require_weight(impl: str, device: str):
    if impl == "cce":
        require_triton_ascend()
    if impl == "liger_kernel":
        pytest.importorskip("liger_kernel")
    with pytest.raises(RuntimeError, match="nonempty ``weight``"):
        resolve_op("cross_entropy_loss", "standard", impl).wrapper(
            torch.randn(4, 8, device=device),
            torch.zeros(4, dtype=torch.long, device=device),
            _empty_weight(device),
        )


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="CCE requires native NPU")
@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
def test_npu_cce_scales_fp32_hidden_gradient_before_cast():
    """Uniform logits make the unscaled gradient exactly halfway between BF16 values."""
    require_triton_ascend()
    hidden = torch.zeros(1, 128, device="npu", dtype=torch.bfloat16, requires_grad=True)
    weight = hidden.new_zeros((256, 128))
    weight[0] = 1
    weight[1] = 1 / 256
    labels = torch.tensor([255], device="npu")
    impl = resolve_op("cross_entropy_loss", "standard", "cce").wrapper
    loss = impl(hidden, labels, weight, num_items_in_batch=4)
    (grad,) = torch.autograd.grad(3 * loss, hidden)
    expected = (weight.float().mean(dim=0, keepdim=True) * 0.75).bfloat16()
    torch.testing.assert_close(grad, expected, rtol=0, atol=0)


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="CCE requires native NPU")
@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.parametrize("case", ["train_both", "all_ignored", "frozen_head", "frozen_hidden"])
def test_npu_cce_sparse_labels_and_partial_vocab_tile(case):
    """Check partial vocabulary tiles, sparse labels and selective gradient allocation."""
    require_triton_ascend()
    torch.manual_seed(371)
    hidden = torch.randn(73, 128, dtype=torch.bfloat16, device="npu", requires_grad=case != "frozen_hidden")
    # The fourth full tile reuses the first buffer before the final partial tile.
    tile = 8192
    vocab = 4 * tile + 256
    weight = (torch.randn(vocab, 128, dtype=torch.bfloat16, device="npu") * 0.04).requires_grad_(case != "frozen_head")
    labels = torch.randint(vocab, (73,), device="npu")
    labels[:10:2] = torch.tensor([tile - 1, tile, 2 * tile, 3 * tile, vocab - 1], device="npu")
    labels[1::2] = -100
    if case == "all_ignored":
        labels.fill_(-100)
    impl = resolve_op("cross_entropy_loss", "standard", "cce").wrapper
    loss = impl(hidden, labels, weight, num_items_in_batch=43)
    ref = F.cross_entropy((hidden @ weight.t()).float(), labels, ignore_index=-100, reduction="sum") / 43
    torch.testing.assert_close(loss, ref, atol=0.002, rtol=0.002)

    # A discarded gradient is invisible to autograd.grad, so also check backward allocations.
    allocations = set()
    tile_outputs = []

    class TrackGradBuffers(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            output = func(*args, **(kwargs or {}))
            if func in (torch.ops.aten.empty.memory_format, torch.ops.aten.zeros.default):
                allocations.add(output.shape)
            if func == torch.ops.aten.mm.out and output.shape[1] in (tile, 256):
                assert output.is_contiguous()
                tile_outputs.append(output.data_ptr())
            return output

    inputs = tuple(t for t in (hidden, weight) if t.requires_grad)
    with TrackGradBuffers():
        actual = torch.autograd.grad(loss, inputs)
    if case != "all_ignored":
        # The two final recomputations must reuse the first two buffers, including the tail.
        assert len(tile_outputs) == 5 and tile_outputs[3:] == tile_outputs[:2]
    if not weight.requires_grad:
        assert weight.shape not in allocations
    if not hidden.requires_grad:
        assert hidden[::2].shape not in allocations  # Only even rows are supervised.
    expected = torch.autograd.grad(ref, inputs)
    for grad, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(grad.float(), reference.float(), atol=0.0015, rtol=0.03)


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="CCE requires native NPU")
@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
def test_npu_cce_checks_bounds_after_ignore_mask():
    """Keep custom ignore values distinct from invalid labels, even in a mixed batch."""
    require_triton_ascend()
    impl = resolve_op("cross_entropy_loss", "standard", "cce").wrapper
    hidden = torch.zeros(3, 128, device="npu", dtype=torch.bfloat16)
    weight = torch.zeros(256, 128, device="npu", dtype=torch.bfloat16)
    labels = torch.tensor([0, 256, 255], device="npu")

    class NoDeviceScalar(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten._local_scalar_dense.default and args[0].device.type == "npu":
                raise AssertionError("CCE read a device scalar for valid labels")
            return func(*args, **(kwargs or {}))

    with NoDeviceScalar():
        loss = impl(hidden, labels, weight, ignore_index=256)
    expected = F.cross_entropy((hidden @ weight.t()).float(), labels, ignore_index=256)
    torch.testing.assert_close(loss, expected)
    for targets in ([0, 256, -100], [0, 256, 257]):
        with pytest.raises(IndexError, match="out of bounds"):
            impl(hidden, torch.tensor(targets, device="npu"), weight, ignore_index=256)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bias_kind", [None, "full", "factored"])
def test_standard_chunk_loss_analytical_avoids_vh_temporaries_and_matches_eager(dtype, bias_kind):
    """Analytical standard chunk_loss matches eager and avoids materializing [V, H] mm temporaries."""
    torch.manual_seed(29)
    hidden = torch.randn(2, 9, 16, dtype=dtype)
    weight = torch.randn(37, 16, dtype=dtype)
    labels = torch.randint(0, 37, (2, 9))
    labels[:, :2] = -100
    bias_args = []
    if bias_kind == "full":
        bias_args = [torch.randn(2, 9, 37, dtype=dtype)]
    elif bias_kind == "factored":
        bias_args = [torch.randn(2, 9, 4, dtype=dtype), torch.randn(37, 4, dtype=dtype)]

    eager_inputs = [t.detach().clone().requires_grad_(True) for t in (hidden, weight, *bias_args)]
    chunk_inputs = [t.detach().clone().requires_grad_(True) for t in (hidden, weight, *bias_args)]

    loss_e = resolve_op("cross_entropy_loss", "standard", "eager").wrapper(
        eager_inputs[0], labels, eager_inputs[1], *eager_inputs[2:]
    )
    loss_e.backward()

    vh_mm_count = 0

    class _WeightGradTempCounter(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            nonlocal vh_mm_count
            out = func(*args, **(kwargs or {}))
            if func == torch.ops.aten.mm.default and isinstance(out, Tensor) and out.shape == weight.shape:
                vh_mm_count += 1
            return out

    with _WeightGradTempCounter():
        loss_c = resolve_op("cross_entropy_loss", "standard", "chunk_loss").wrapper(
            chunk_inputs[0], labels, chunk_inputs[1], *chunk_inputs[2:], chunk_size=4
        )
        loss_c.backward()

    assert vh_mm_count == 0
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(loss_c, loss_e, rtol=tol, atol=tol)
    for got_t, ref_t in zip(chunk_inputs, eager_inputs, strict=True):
        torch.testing.assert_close(got_t.grad, ref_t.grad, rtol=tol, atol=tol)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("softcapping", [None, 30.0])
@pytest.mark.parametrize("frozen", [None, "hidden", "weight"])
def test_weighted_chunk_loss_analytical_matches_eager_and_avoids_fp32_vh_temps(dtype, softcapping, frozen):
    """Analytical weighted chunk_loss matches weighted eager across dtypes, softcapping, and frozen inputs."""
    torch.manual_seed(31)
    hidden = torch.randn(2, 11, 16, dtype=dtype)
    weight = torch.randn(41, 16, dtype=dtype)
    labels = torch.randint(0, 41, (2, 11))
    labels[:, :3] = -100
    loss_weight = torch.rand(2, 11, dtype=torch.float32) + 0.2

    h_e = hidden.detach().clone().requires_grad_(frozen != "hidden")
    w_e = weight.detach().clone().requires_grad_(frozen != "weight")
    h_c = hidden.detach().clone().requires_grad_(frozen != "hidden")
    w_c = weight.detach().clone().requires_grad_(frozen != "weight")

    loss_e = resolve_op("cross_entropy_loss", "weighted", "eager").wrapper(
        h_e, labels, w_e, loss_weight, softcapping=softcapping, num_samples=3
    )
    loss_e.backward()

    vh_mm_count = 0

    class _WeightGradTempCounter(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            nonlocal vh_mm_count
            out = func(*args, **(kwargs or {}))
            if func == torch.ops.aten.mm.default and isinstance(out, Tensor) and out.shape == weight.shape:
                vh_mm_count += 1
            return out

    with _WeightGradTempCounter():
        loss_c = resolve_op("cross_entropy_loss", "weighted", "chunk_loss").wrapper(
            h_c, labels, w_c, loss_weight, softcapping=softcapping, num_samples=3, chunk_size=4
        )
        loss_c.backward()

    if dtype == torch.float32:
        assert vh_mm_count == 0
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(loss_c, loss_e, rtol=tol, atol=tol)
    if frozen != "hidden":
        torch.testing.assert_close(h_c.grad, h_e.grad, rtol=tol, atol=tol)
    else:
        assert h_c.grad is None
    if frozen != "weight":
        torch.testing.assert_close(w_c.grad, w_e.grad, rtol=tol, atol=tol)
    else:
        assert w_c.grad is None
