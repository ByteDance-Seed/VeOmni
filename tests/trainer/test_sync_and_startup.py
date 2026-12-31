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

"""Core correctness and zero-host-sync invariants for deferred step syncs and FSDP2 grad clipping."""

from __future__ import annotations

import importlib
import logging
import math
import os
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn


os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import veomni.utils.loss_utils as loss_utils
from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.distributed.clip_grad_norm import _omni_model_clip_grad_norm_with_details
from veomni.trainer.base import _accumulate_step_scalar, _materialize_step_metrics


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

cgn_mod = importlib.import_module("veomni.distributed.fsdp2.clip_grad_norm")


def test_materialize_step_metrics_batches_tensors_into_single_transfer(monkeypatch):
    """All 0-D tensor scalars across loss, loss_dict, and aux_metrics transfer in one `.cpu().tolist()`."""
    cpu_calls = 0
    real_cpu = torch.Tensor.cpu

    def _spy_cpu(self_t, *args, **kwargs):
        nonlocal cpu_calls
        cpu_calls += 1
        return real_cpu(self_t, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", _spy_cpu)

    # First detached FP32 contribution must clone so mutating the producer buffer cannot corrupt acc.
    reused = torch.tensor(2.0, dtype=torch.float32)
    acc = _accumulate_step_scalar(None, reused)
    reused.fill_(99.0)
    acc = _accumulate_step_scalar(acc, torch.tensor(1.5, dtype=torch.float32))

    total, loss_dict, aux_dict = _materialize_step_metrics(
        acc,
        {"ce_loss": torch.tensor(3.0), "aux_loss": torch.tensor(0.5)},
        {"router_cv": torch.tensor(0.25), "plain_float": 1.25},
    )

    assert cpu_calls == 1
    assert total == pytest.approx(3.5)
    assert loss_dict == {"ce_loss": pytest.approx(3.0), "aux_loss": pytest.approx(0.5)}
    assert aux_dict == {"router_cv": pytest.approx(0.25), "plain_float": pytest.approx(1.25)}


def test_mean_global_loss_sp_device_tensor_avoids_item_sync(monkeypatch):
    """When distributed is active, SP token reduction stays as a device tensor with zero `.item()` sync."""
    monkeypatch.setattr(loss_utils.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(loss_utils, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(
        loss_utils,
        "get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=True, sp_group="sp_grp", sp_size=2, fsdp_size=4),
    )

    all_reduce_calls = []

    def _fake_dist_all_reduce(tensor, op=None, group=None):
        all_reduce_calls.append((tensor.shape, group))
        tensor.add_(tensor.clone())

    monkeypatch.setattr(loss_utils.dist, "all_reduce", _fake_dist_all_reduce)

    real_item = torch.Tensor.item

    def _forbid_item(self_t):
        raise AssertionError("Unexpected Tensor.item() host sync inside loss_utils")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)

    global_tokens = loss_utils.reduce_global_loss_token({"foundation_tokens": torch.tensor(5)})
    assert isinstance(global_tokens["foundation_tokens"], torch.Tensor)

    local_tok = torch.tensor(2)
    loss = torch.tensor(6.0, requires_grad=True)
    out = loss_utils.mean_global_loss(
        {"foundation_loss": loss},
        {"foundation_tokens": local_tok},
        {"foundation_tokens": torch.tensor(5)},
        global_tokens,
    )
    out["foundation_loss"].backward()

    # Valid all-padding zero-token batch returns 0 without setting an error flag or syncing.
    zero_flags: dict[str, torch.Tensor] = {}
    loss_zero = torch.tensor(0.0, requires_grad=True)
    out_zero = loss_utils.mean_global_loss(
        {"foundation_loss": loss_zero},
        {"foundation_tokens": torch.tensor(0)},
        {"foundation_tokens": torch.tensor(0)},
        {"foundation_tokens": torch.tensor(0.0)},
        zero_token_error_flags=zero_flags,
    )
    out_zero["foundation_loss"].backward()

    # Non-zero loss with zero global tokens records a deferred error flag with zero `.item()` sync.
    bad_flags: dict[str, torch.Tensor] = {}
    loss_bad = torch.tensor(3.0, requires_grad=True)
    loss_utils.mean_global_loss(
        {"foundation_loss": loss_bad},
        {"foundation_tokens": torch.tensor(0)},
        {"foundation_tokens": torch.tensor(0)},
        {"foundation_tokens": torch.tensor(0.0)},
        zero_token_error_flags=bad_flags,
    )

    monkeypatch.setattr(torch.Tensor, "item", real_item)
    # In-place all_reduce must not mutate the caller's local token tensor.
    assert local_tok.item() == 2
    # cur_token_len = 2 * 2 = 4, global = 5 * 2 = 10, fsdp = 4, sp = 2 -> 6 * 4 / 10 * 4 / 2 = 4.8
    assert out["foundation_loss"].item() == pytest.approx(4.8)
    assert loss.grad.item() == pytest.approx(0.8)
    assert len(all_reduce_calls) == 4
    assert out_zero["foundation_loss"].item() == 0.0
    assert loss_zero.grad.item() == 0.0
    assert _materialize_step_metrics(out_zero["foundation_loss"], {}, zero_token_error_flags=zero_flags)[0] == 0.0
    with pytest.raises(ValueError, match="foundation_tokens is 0"):
        _materialize_step_metrics(loss_bad, {}, zero_token_error_flags=bad_flags)


@dataclass
class _StubParallelState:
    extra_parallel_names: list[str] = field(default_factory=lambda: ["ep"])
    fsdp_group: object | None = None
    extra_parallel_fsdp_device_mesh: dict[str, object | None] = field(default_factory=lambda: {"ep": None})
    dp_mode: str = "none"

    def extra_parallel_enabled(self, _name: str) -> bool:
        return False

    def extra_parallel_group(self, _name: str) -> object | None:
        return None

    def extra_parallel_flat_group(self, _name: str) -> object | None:
        return None


def test_fsdp2_clip_grad_norm_avoids_eager_debug_format_and_nonfinite_item_sync(monkeypatch):
    """At INFO level with error_if_nonfinite=False, clip_grad_norm performs zero `.item()` / `__format__` syncs."""
    cgn_mod.logger.setLevel(logging.INFO)

    p_non = nn.Parameter(torch.zeros(2))
    p_non.grad = torch.tensor([3.0, 4.0])
    p_ep = nn.Parameter(torch.zeros(2))
    p_ep.grad = torch.tensor([0.0, 12.0])

    model = nn.Module()
    model._extra_parallel_param_groups = {"non_extra_parallel": [p_non], "ep": [p_ep]}
    model._ep_replicated_lora_param_ids = set()
    model._persistent_extra_parallel_param_ids = set()

    item_calls = 0
    format_calls = 0
    real_item = torch.Tensor.item
    real_format = torch.Tensor.__format__

    def _spy_item(self_t):
        nonlocal item_calls
        item_calls += 1
        return real_item(self_t)

    def _spy_format(self_t, spec):
        nonlocal format_calls
        format_calls += 1
        return real_format(self_t, spec)

    monkeypatch.setattr(torch.Tensor, "item", _spy_item)
    monkeypatch.setattr(torch.Tensor, "__format__", _spy_format)

    with (
        mock.patch.object(cgn_mod, "get_parallel_state", return_value=_StubParallelState()),
        mock.patch.object(cgn_mod, "get_device_type", return_value="cpu"),
    ):
        total = cgn_mod.extra_parallel_fsdp2_clip_grad_norm(
            model, max_norm=1.0, norm_type=2.0, error_if_nonfinite=False, foreach=False
        )

    assert item_calls == 0
    assert format_calls == 0
    assert real_item(total) == pytest.approx(13.0)
    assert torch.allclose(p_non.grad, torch.tensor([3.0, 4.0]) / (13.0 + 1e-6), atol=1e-5)


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
@pytest.mark.parametrize("max_norm", [1.0, 0.0])
def test_fsdp2_clip_grad_norm_nonfinite_leaves_finite_grads_unchanged(monkeypatch, bad_val, max_norm):
    """Non-finite total_norm with error_if_nonfinite=False never broadcasts NaN or 0.0 into finite grads."""
    cgn_mod.logger.setLevel(logging.INFO)
    p_good = nn.Parameter(torch.zeros(2))
    p_good.grad = torch.tensor([2.5, -1.5])
    p_bad = nn.Parameter(torch.zeros(1))
    p_bad.grad = torch.tensor([bad_val])

    model = nn.Module()
    model._extra_parallel_param_groups = {"non_extra_parallel": [p_good], "ep": [p_bad]}
    model._ep_replicated_lora_param_ids = set()
    model._persistent_extra_parallel_param_ids = set()

    item_calls = 0
    real_item = torch.Tensor.item

    def _spy_item(self_t):
        nonlocal item_calls
        item_calls += 1
        return real_item(self_t)

    monkeypatch.setattr(torch.Tensor, "item", _spy_item)

    with (
        mock.patch.object(cgn_mod, "get_parallel_state", return_value=_StubParallelState()),
        mock.patch.object(cgn_mod, "get_device_type", return_value="cpu"),
    ):
        total = cgn_mod.extra_parallel_fsdp2_clip_grad_norm(
            model, max_norm=max_norm, norm_type=2.0, error_if_nonfinite=False, foreach=False
        )

    assert item_calls == 0
    assert not torch.isfinite(total)
    assert torch.equal(p_good.grad, torch.tensor([2.5, -1.5]))

    # With error_if_nonfinite=True, RuntimeError must still be raised.
    monkeypatch.setattr(torch.Tensor, "item", real_item)
    with (
        mock.patch.object(cgn_mod, "get_parallel_state", return_value=_StubParallelState()),
        mock.patch.object(cgn_mod, "get_device_type", return_value="cpu"),
        pytest.raises(RuntimeError, match="non-finite"),
    ):
        cgn_mod.extra_parallel_fsdp2_clip_grad_norm(
            model, max_norm=max_norm, norm_type=2.0, error_if_nonfinite=True, foreach=False
        )


def test_cpu_offload_overflow_norm_zeros_grads_and_zero_threshold_marks_clipped():
    # CPU-offload path: overflowed FP32 norm (1e30 -> inf) scales grads to 0 via clip_grads_with_norm_.
    p = nn.Parameter(torch.zeros(2))
    p.grad = torch.tensor([1e30, -1e30], dtype=torch.float32)
    model = nn.Module()
    model.p = p
    with (
        mock.patch.object(cgn_mod, "get_parallel_state", return_value=_StubParallelState()),
        mock.patch.object(cgn_mod, "get_device_type", return_value="cpu"),
    ):
        total = cgn_mod._cpu_offload_fsdp2_clip_grad_norm(model, max_norm=1.0, norm_type=2.0, foreach=False)
    assert math.isinf(float(total))
    assert torch.equal(p.grad, torch.zeros_like(p.grad))

    # Per-module disabled clipping (max_grad_norm <= 0) reports clipped=False,
    # while a positive threshold exceeded by the norm reports clipped=True.
    rt_disabled = SimpleNamespace(
        args=SimpleNamespace(optimizer=SimpleNamespace(max_grad_norm=0.0)),
        clip_grad_norm=lambda _max: 0.0,
    )
    _, module_norms, clipped = _omni_model_clip_grad_norm_with_details({"llm": rt_disabled}, max_grad_norm=1.0)
    assert module_norms == {"llm": 0.0}
    assert clipped is False

    rt_active = SimpleNamespace(
        args=SimpleNamespace(optimizer=SimpleNamespace(max_grad_norm=1.0)),
        clip_grad_norm=lambda _max: 2.5,
    )
    _, module_norms, clipped = _omni_model_clip_grad_norm_with_details({"llm": rt_active}, max_grad_norm=1.0)
    assert module_norms == {"llm": 2.5}
    assert clipped is True
