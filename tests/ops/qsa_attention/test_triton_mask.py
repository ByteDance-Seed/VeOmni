# Copyright 2026 Bytedance Ltd. and/or its affiliates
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


"""Configuration and numerical checks for Ascend QSA mask preparation."""

import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments import OpsImplementationConfig
from veomni.arguments.parser import _instantiate_recursive
from veomni.ops import VeomniOp
from veomni.ops.kernels.qsa_attention.standard import torch_npu as qsa
from veomni.utils.device import IS_NPU_AVAILABLE


_FLAG = "VEOMNI_QSA_TRITON_MASK"


def _config(value):
    selection = "torch_npu" if value is None else f"{{name: torch_npu, kwargs: {{use_triton_mask: {value}}}}}"
    data = yaml.safe_load(f"qsa_attention_implementation: {selection}")
    return _instantiate_recursive(OpsImplementationConfig, data)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    "value,env,expected",
    [(None, None, False), (None, "0", False), (None, "1", True), ("false", "1", False), ("true", "0", True)],
)
def test_triton_mask_precedence_and_roundtrip(monkeypatch, value, env, expected):
    """Explicit booleans survive serialization and override the environment per handle."""
    monkeypatch.setitem(sys.modules, "triton._C", SimpleNamespace(libtriton=SimpleNamespace(ascend=True)))
    if env is None:
        monkeypatch.delenv(_FLAG, raising=False)
    else:
        monkeypatch.setenv(_FLAG, env)
    selection = OpsImplementationConfig(**_config(value).to_dict()).qsa_attention_implementation
    if value is None:
        assert selection == "torch_npu"
        option = None
    else:
        name, kwargs = selection.resolve()
        assert name == "torch_npu"
        option = kwargs["use_triton_mask"]
    assert qsa._resolve_triton_mask(option) is expected


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("value", ['"false"', "1", "null"])
def test_triton_mask_rejects_non_boolean_yaml(value):
    """Strings and numeric flags must not silently enable the optimization."""
    with pytest.raises(ValueError, match="use_triton_mask"):
        _config(value)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    "selection",
    [
        {"name": "torch_npu", "use_triton_mask": True},
        {"name": "torch_npu", "kwargs": {"use_triton_masks": True}},
        {"name": "eager", "kwargs": {"use_triton_mask": True}},
    ],
)
def test_triton_mask_rejects_misplaced_options(selection):
    """Reject unsupported backends and misspelled settings instead of ignoring them."""
    with pytest.raises(ValueError, match="QSA|qsa_attention_implementation"):
        OpsImplementationConfig(qsa_attention_implementation=selection)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_triton_mask_requires_ascend_only_when_enabled(monkeypatch):
    """Keep the default path usable without Triton-Ascend."""
    monkeypatch.setitem(sys.modules, "triton._C", SimpleNamespace(libtriton=SimpleNamespace()))
    monkeypatch.setenv(_FLAG, "1")
    assert not qsa._resolve_triton_mask(False)
    with pytest.raises(RuntimeError, match="Triton Ascend"):
        qsa._resolve_triton_mask(None)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_noncontiguous_rows_use_native_mask():
    """An unsupported stride uses the native mask even when the flag is on."""
    indices = torch.tensor([[[128, 0, 131, 0], [-1, 0, -1, 0]]])[..., ::2]
    expected = qsa._blocked_mask(indices - 128, 4)
    assert torch.equal(qsa._chunk_mask(indices, 128, 132, True), expected)


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=1))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="requires Ascend NPU")
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_native_triton_qsa_mask_and_gradients(monkeypatch, dtype):
    """Check packed offsets, batch strides, padding, duplicate slots and backward dispatch."""
    if not hasattr(pytest.importorskip("triton._C").libtriton, "ascend"):
        pytest.skip("requires Triton-Ascend")

    torch.manual_seed(71)
    indices = torch.randint(128, 256, (2, 80, 16), dtype=dtype)
    indices[:, 0] = -1
    indices[:, 1, 1:] = -1
    indices[:, 2, 1] = indices[:, 2, 0]
    indices = indices.to("npu")[:, :64]
    expected = qsa._blocked_mask(indices - 128, 128)
    calls = []
    prepare = qsa._blocked_mask_triton

    def checked_mask(ids, lower, upper):
        mask = prepare(ids, lower, upper)
        assert mask.dtype == torch.bool and mask.is_contiguous()
        assert torch.equal(mask, expected)
        calls.append((lower, upper))
        return mask

    monkeypatch.setattr(qsa, "_blocked_mask_triton", checked_mask)
    q = torch.randn(2, 4, 64, 64, device="npu", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 2, 256, 64, device="npu", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    grad = torch.randn_like(q.transpose(1, 2))

    def run(value, env):
        monkeypatch.setenv(_FLAG, env)
        handle = VeomniOp("qsa_attention", "standard", _config(value).qsa_attention_implementation)
        result, _ = handle(q, k, v, indices, scaling=0.125)
        monkeypatch.setenv(_FLAG, "0")
        return result.detach(), *torch.autograd.grad(result, (q, k, v), grad)

    native = run("false", "1")
    assert not calls
    for value, env in (("true", "0"), (None, "1")):
        calls.clear()
        actual = run(value, env)
        assert calls == [(128, 256), (128, 256)]
        for candidate, reference in zip(actual, native, strict=True):
            torch.testing.assert_close(candidate, reference, rtol=0.03, atol=0.02)
