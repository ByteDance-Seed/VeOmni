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

"""Unit tests for deferred post-optimizer materialization, host-sync elimination, StartupTimer, and stage annotations."""

from __future__ import annotations

import importlib
import logging
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn


os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import veomni.trainer.base as base_trainer_module
import veomni.trainer.dit_trainer as dit_trainer_module
import veomni.trainer.text_dpo_trainer as dpo_trainer_module
import veomni.trainer.text_trainer as text_trainer_module
import veomni.trainer.vlm_trainer as vlm_trainer_module
import veomni.utils.loss_utils as loss_utils
from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments.arguments_types import OffloadConfig
from veomni.models.model_runtime import VeOmniModelRuntime
from veomni.models.seed_omni.omni_model_runtime import OmniModelRuntime
from veomni.trainer.base import BaseTrainer, _materialize_step_metrics
from veomni.trainer.callbacks.base import TrainerState
from veomni.trainer.callbacks.checkpoint_callback import CheckpointCallback
from veomni.trainer.callbacks.global_state_callback import GlobalStateCallback
from veomni.trainer.dit_trainer import DiTTrainer
from veomni.trainer.text_dpo_trainer import TextDPOTrainer
from veomni.trainer.text_trainer import TextTrainer
from veomni.trainer.vlm_trainer import VLMTrainer
from veomni.utils.startup_timer import (
    StartupTimer,
    begin_startup_timer,
    get_active_startup_timer,
    track_active_dataloader_init,
    track_active_model_build,
)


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

    total, loss_dict, aux_dict = _materialize_step_metrics(
        torch.tensor(3.5),
        {"ce_loss": torch.tensor(3.0), "aux_loss": torch.tensor(0.5)},
        {"router_cv": torch.tensor(0.25), "plain_float": 1.25},
    )

    assert cpu_calls == 1
    assert total == pytest.approx(3.5)
    assert loss_dict == {"ce_loss": pytest.approx(3.0), "aux_loss": pytest.approx(0.5)}
    assert aux_dict == {"router_cv": pytest.approx(0.25), "plain_float": pytest.approx(1.25)}


@pytest.mark.parametrize("trainer_kind", ["base", "text", "vlm", "dit", "dpo"])
def test_train_step_defers_scalar_materialization_until_after_zero_grad(monkeypatch, trainer_kind):
    """Scalar materialization runs AFTER clip_grad_norm, optimizer.step, lr_scheduler.step, and zero_grad."""
    events: list[str] = []

    def _spy_materialize(total_loss_acc, total_loss_dict_acc, total_aux_acc=None):
        events.append("materialize_metrics")
        return _materialize_step_metrics(total_loss_acc, total_loss_dict_acc, total_aux_acc)

    for mod in (base_trainer_module, text_trainer_module, vlm_trainer_module, dit_trainer_module, dpo_trainer_module):
        monkeypatch.setattr(mod, "_materialize_step_metrics", _spy_materialize, raising=False)
        monkeypatch.setattr(mod, "synchronize", lambda: None, raising=False)
        monkeypatch.setattr(mod, "use_parallel_state", lambda _ps: nullcontext(), raising=False)
        monkeypatch.setattr(mod, "reduce_global_loss_token", lambda _d: {}, raising=False)
        monkeypatch.setattr(mod, "count_loss_token", lambda _b: {}, raising=False)
        monkeypatch.setattr(mod, "mark_compile_step_begin", lambda *_a, **_kw: None, raising=False)

    monkeypatch.setattr(dit_trainer_module, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))

    base = object.__new__(BaseTrainer)
    base.state = TrainerState(global_step=0)
    model_args = SimpleNamespace(
        optimizer=SimpleNamespace(max_grad_norm=1.0),
        accelerator=SimpleNamespace(
            dp_replicate_size=1,
            fsdp_config=SimpleNamespace(fsdp_mode="fsdp2", reshard_after_backward=True),
            offload_config=OffloadConfig(),
        ),
    )
    model = SimpleNamespace(
        parallel_state=SimpleNamespace(sp_enabled=False),
        clip_grad_norm=lambda: (events.append("clip_grad_norm") or torch.tensor(0.5)),
        optimizer=SimpleNamespace(
            step=lambda: events.append("optimizer_step"),
            zero_grad=lambda: events.append("zero_grad"),
        ),
        lr_scheduler=SimpleNamespace(step=lambda: events.append("lr_step")),
        args=model_args,
    )
    base.model = model
    base.args = SimpleNamespace(train=SimpleNamespace(sync_each_train_step=False), model=model_args)
    base._callbacks = []

    recorded: dict[str, object] = {}
    base.on_step_end = lambda **kw: (events.append("on_step_end"), recorded.update(kw))

    def _fake_base_fwd_bwd(mb):
        events.append(f"fwd_bwd_{mb['idx'][0]}")
        return torch.tensor(2.0), {"ce_loss": torch.tensor(2.0)}, {"metric_a": torch.tensor(4.0)}

    base.forward_backward_step = _fake_base_fwd_bwd
    micro_batches = [{"idx": [0]}, {"idx": [1]}]

    if trainer_kind == "base":
        driver = base
    elif trainer_kind == "text":
        driver = object.__new__(TextTrainer)
        driver.base = base
    elif trainer_kind == "vlm":
        driver = object.__new__(VLMTrainer)
        driver.base = base
    elif trainer_kind == "dit":
        driver = object.__new__(DiTTrainer)
        driver.base = base
        driver.training_task = "online_training"
        driver.forward_backward_step = lambda mb: (
            events.append(f"fwd_bwd_{mb['idx'][0]}"),
            (torch.tensor(2.0), {"dit_loss": torch.tensor(2.0)}),
        )[1]
    else:
        driver = object.__new__(TextDPOTrainer)
        driver.base = base
        driver.policy_model = model
        driver.forward_backward_step = lambda mb: (
            events.append(f"fwd_bwd_{mb['idx'][0]}"),
            (torch.tensor(2.0), {"dpo_loss": torch.tensor(2.0)}),
        )[1]

    type(driver).train_step(driver, iter([micro_batches]))

    assert events == [
        "fwd_bwd_0",
        "fwd_bwd_1",
        "clip_grad_norm",
        "optimizer_step",
        "lr_step",
        "zero_grad",
        "materialize_metrics",
        "on_step_end",
    ]
    timing = base.state.step_timing
    assert timing["step_compute_s"] == pytest.approx(timing["data_wait_s"] + timing["fwd_bwd_s"] + timing["optim_s"])
    if trainer_kind == "dpo":
        assert recorded["loss"] == pytest.approx(2.0)
        assert recorded["loss_dict"]["dpo_loss"] == pytest.approx(2.0)
    else:
        assert recorded["loss"] == pytest.approx(4.0)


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

    loss = torch.tensor(6.0, requires_grad=True)
    out = loss_utils.mean_global_loss(
        {"foundation_loss": loss},
        {"foundation_tokens": torch.tensor(2)},
        {"foundation_tokens": torch.tensor(5)},
        global_tokens,
    )
    out["foundation_loss"].backward()

    monkeypatch.setattr(torch.Tensor, "item", real_item)
    # cur_token_len = 2 * 2 = 4, global = 5 * 2 = 10, fsdp = 4, sp = 2 -> 6 * 4 / 10 * 4 / 2 = 4.8
    assert out["foundation_loss"].item() == pytest.approx(4.8)
    assert loss.grad.item() == pytest.approx(0.8)
    assert len(all_reduce_calls) == 2

    # Zero global token denominator must return 0 without NaN in forward or backward.
    loss_zero = torch.tensor(3.0, requires_grad=True)
    out_zero = loss_utils.mean_global_loss(
        {"foundation_loss": loss_zero},
        {"foundation_tokens": torch.tensor(0)},
        {"foundation_tokens": torch.tensor(0)},
        {"foundation_tokens": torch.tensor(0.0)},
    )
    out_zero["foundation_loss"].backward()
    assert out_zero["foundation_loss"].item() == 0.0
    assert loss_zero.grad.item() == 0.0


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


def test_omni_model_runtime_records_last_grad_clipped_and_module_norms():
    """``OmniModelRuntime.clip_grad_norm`` tracks exact per-module & global clip flags with zero syncs."""

    class _StubModuleRuntime:
        def __init__(self, norm: float, max_grad_norm: float, grad_val: float = 1.0):
            self.norm = norm
            self.args = SimpleNamespace(optimizer=SimpleNamespace(max_grad_norm=max_grad_norm))
            self.p = nn.Parameter(torch.zeros(2))
            self.p.grad = torch.full((2,), grad_val)
            self.model = SimpleNamespace(parameters=lambda: [self.p])

        def _scoped(self):
            return nullcontext()

        def clip_grad_norm(self, _max_norm: float) -> float:
            return self.norm

    # Case 1 (false-positive trap): both modules below 1.0, combined sqrt(0.8^2 + 0.8^2) = 1.131 > 1.0.
    rt_no_clip = OmniModelRuntime(
        SimpleNamespace(),
        module_runtimes={"vision": _StubModuleRuntime(0.8, 1.0), "llm": _StubModuleRuntime(0.8, 1.0)},
        omni_model_runtime_args=SimpleNamespace(
            optimizer=SimpleNamespace(max_grad_norm=1.0, grad_clip_scope="per_module")
        ),
    )
    total = rt_no_clip.clip_grad_norm()
    assert total == pytest.approx((0.64 + 0.64) ** 0.5)
    assert rt_no_clip.last_grad_clipped is False
    assert rt_no_clip.last_module_grad_norms == {"vision": 0.8, "llm": 0.8}

    # Case 2 (false-negative trap): vision clipped (0.6 > 0.5), combined 0.671 < top-level 1.0.
    rt_one_clipped = OmniModelRuntime(
        SimpleNamespace(),
        module_runtimes={"vision": _StubModuleRuntime(0.6, 0.5), "llm": _StubModuleRuntime(0.3, 1.0)},
        omni_model_runtime_args=SimpleNamespace(
            optimizer=SimpleNamespace(max_grad_norm=1.0, grad_clip_scope="per_module")
        ),
    )
    rt_one_clipped.clip_grad_norm()
    assert rt_one_clipped.last_grad_clipped is True
    assert rt_one_clipped.last_module_grad_norms == {"vision": 0.6, "llm": 0.3}

    # Case 3: global scope clips all module grads when combined norm exceeds global threshold.
    v_rt = _StubModuleRuntime(3.0, 10.0, grad_val=2.0)
    l_rt = _StubModuleRuntime(4.0, 10.0, grad_val=4.0)
    rt_global = OmniModelRuntime(
        SimpleNamespace(),
        module_runtimes={"vision": v_rt, "llm": l_rt},
        omni_model_runtime_args=SimpleNamespace(
            optimizer=SimpleNamespace(max_grad_norm=2.5, grad_clip_scope="global")
        ),
    )
    assert rt_global.clip_grad_norm() == pytest.approx(5.0)
    assert rt_global.last_grad_clipped is True
    assert rt_global.last_module_grad_norms == {"vision": 3.0, "llm": 4.0}
    assert torch.allclose(v_rt.p.grad, torch.full((2,), 2.0 * (2.5 / (5.0 + 1e-6))))


def test_veomni_model_runtime_captures_pre_clip_modality_grad_norms_only_when_armed(monkeypatch):
    """``capture_modality_grad_norms_sq`` runs before clipping only when ``_capture_modality_grads_next`` is set."""
    import veomni.models.model_runtime as mr_mod

    class _ToyMultimodalModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = nn.Linear(2, 2, bias=False)
            self.visual.merger = nn.Linear(2, 2, bias=False)
            self.audio_tower = nn.Linear(2, 2, bias=False)
            self.language_model = nn.Linear(2, 2, bias=False)

    model = _ToyMultimodalModel()
    model.visual.weight.grad = torch.tensor([[3.0, 0.0], [0.0, 4.0]])  # sq = 25
    model.visual.merger.weight.grad = torch.tensor([[1.0, 1.0], [1.0, 1.0]])  # sq = 4
    model.audio_tower.weight.grad = torch.tensor([[2.0, 0.0], [0.0, 0.0]])  # sq = 4
    model.language_model.weight.grad = torch.tensor([[0.0, 6.0], [0.0, 8.0]])  # sq = 100

    runtime = object.__new__(VeOmniModelRuntime)
    runtime.model = model
    runtime.model_name = "base"
    runtime.args = SimpleNamespace(optimizer=SimpleNamespace(max_grad_norm=1.0))
    runtime._capture_modality_grads_next = False
    runtime.last_modality_grad_sq = None

    monkeypatch.setattr(mr_mod, "use_parallel_state", lambda _name: nullcontext())
    monkeypatch.setattr(
        mr_mod, "get_parallel_state_by_name", lambda _name: SimpleNamespace(dp_enabled=False, ep_enabled=False)
    )

    def _fake_clip(m, max_norm, pre_clip_hook=None):
        if pre_clip_hook is not None:
            pre_clip_hook()
        return torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm)

    monkeypatch.setattr(mr_mod, "veomni_clip_grad_norm", _fake_clip)

    # Not armed -> must stay None.
    runtime.clip_grad_norm()
    assert runtime.last_modality_grad_sq is None

    # Restore fresh pre-clip grads, arm once -> captures pre-clip squared norms and resets flag.
    model.visual.weight.grad = torch.tensor([[3.0, 0.0], [0.0, 4.0]])
    model.visual.merger.weight.grad = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    model.audio_tower.weight.grad = torch.tensor([[2.0, 0.0], [0.0, 0.0]])
    model.language_model.weight.grad = torch.tensor([[0.0, 6.0], [0.0, 8.0]])
    runtime._capture_modality_grads_next = True

    runtime.clip_grad_norm()
    assert runtime._capture_modality_grads_next is False
    captured = runtime.last_modality_grad_sq
    assert captured is not None
    assert captured["vision"].item() == pytest.approx(25.0)
    assert captured["connector"].item() == pytest.approx(4.0)
    assert captured["audio"].item() == pytest.approx(4.0)
    assert captured["language"].item() == pytest.approx(100.0)


def test_startup_timer_nested_build_and_checkpoint_callbacks(monkeypatch):
    """StartupTimer avoids nested double-counting and works cleanly when callbacks see startup_timing=None."""
    import veomni.utils.startup_timer as st_mod

    monkeypatch.setattr(st_mod, "_ACTIVE_STARTUP_TIMER", None)
    assert get_active_startup_timer() is None

    timer = begin_startup_timer()
    assert get_active_startup_timer() is timer
    timer.dist_setup_s = 0.5

    # Nested track_model_build (e.g. OmniModuleRuntime inside build_omni_model_runtime) must not double-count.
    with track_active_model_build():
        time.sleep(0.01)
        with track_active_model_build():
            time.sleep(0.01)
    assert 0.018 <= timer.model_build_s < 0.15

    # Nested track_dataloader_init also must not double-count.
    with track_active_dataloader_init():
        with track_active_dataloader_init():
            time.sleep(0.01)
    assert 0.008 <= timer.dataloader_init_s < 0.15

    # CheckpointCallback & GlobalStateCallback record ckpt_load_s when load_path is set.
    ckpt_cb = object.__new__(CheckpointCallback)
    ckpt_cb.trainer = SimpleNamespace(
        args=SimpleNamespace(train=SimpleNamespace(checkpoint=SimpleNamespace(load_path="/fake/ckpt"))),
        save_model_assets=lambda: None,
        load=lambda: time.sleep(0.01),
    )
    gs_cb = object.__new__(GlobalStateCallback)
    gs_cb.trainer = SimpleNamespace(
        args=SimpleNamespace(train=SimpleNamespace(checkpoint=SimpleNamespace(load_path="/fake/ckpt"))),
    )
    gs_cb.load_global_state = lambda: time.sleep(0.01)

    state = TrainerState()
    state.startup_timing = timer
    ckpt_cb.on_train_begin(state)
    gs_cb.on_train_begin(state)
    assert timer.ckpt_load_s >= 0.015

    # Fresh run (load_path=None) leaves ckpt_load_s at 0.0.
    fresh_timer = StartupTimer(setup_start_perf=time.perf_counter())
    fresh_state = TrainerState()
    fresh_state.startup_timing = fresh_timer
    ckpt_cb.trainer.args.train.checkpoint.load_path = None
    gs_cb.trainer.args.train.checkpoint.load_path = None
    ckpt_cb.on_train_begin(fresh_state)
    gs_cb.on_train_begin(fresh_state)
    assert fresh_timer.ckpt_load_s == 0.0

    # Mock trainer with startup_timing=None must never raise.
    mock_state = TrainerState()
    ckpt_cb.trainer.args.train.checkpoint.load_path = "/fake/ckpt"
    gs_cb.trainer.args.train.checkpoint.load_path = "/fake/ckpt"
    ckpt_cb.on_train_begin(mock_state)
    gs_cb.on_train_begin(mock_state)

    timer.record_first_step_done(train_start_perf=timer.setup_start_perf)
    d_no_first = timer.to_dict(include_first_step=False)
    assert set(d_no_first.keys()) == {"dist_setup_s", "model_build_s", "dataloader_init_s", "ckpt_load_s"}
    d_full = timer.to_dict(include_first_step=True)
    assert "first_step_warmup_s" in d_full and "total_time_to_first_step_s" in d_full
    assert d_full["first_step_warmup_s"] >= 0.0


def test_base_trainer_emits_record_function_stage_annotations_into_chrome_trace(monkeypatch, tmp_path: Path):
    """End-to-end CPU profiler check that ``veomni/*`` record_function stages appear in ``stage_breakdown``."""
    monkeypatch.setattr(base_trainer_module, "synchronize", lambda: None)
    monkeypatch.setattr(base_trainer_module, "use_parallel_state", lambda _ps: nullcontext())
    monkeypatch.setattr(base_trainer_module, "reduce_global_loss_token", lambda _d: {"foundation_tokens": 2})
    monkeypatch.setattr(base_trainer_module, "count_loss_token", lambda _b: {"foundation_tokens": torch.tensor(2)})
    monkeypatch.setattr(base_trainer_module, "mean_global_loss", lambda losses, *_a: {"foundation_loss": losses})
    monkeypatch.setattr(base_trainer_module, "mark_compile_step_begin", lambda *_a, **_kw: None)
    monkeypatch.setattr(base_trainer_module, "set_batch_invariant_mode", lambda _en: nullcontext())

    p = nn.Parameter(torch.ones(4, 4))

    def _model_forward(**_mb):
        return SimpleNamespace(loss=(p * p).sum())

    model_args = SimpleNamespace(
        optimizer=SimpleNamespace(max_grad_norm=1.0),
        accelerator=SimpleNamespace(
            dp_replicate_size=1,
            fsdp_config=SimpleNamespace(fsdp_mode="fsdp2", reshard_after_backward=True),
            offload_config=OffloadConfig(),
        ),
    )
    trainer = object.__new__(BaseTrainer)
    trainer.device = torch.device("cpu")
    trainer.state = TrainerState(global_step=0)
    trainer.LOG_SAMPLE = False
    trainer.model_fwd_context = nullcontext()
    trainer.model_bwd_context = nullcontext()
    trainer.args = SimpleNamespace(
        train=SimpleNamespace(
            sync_each_train_step=False,
            enable_batch_invariant_mode=False,
            local_rank=0,
        ),
        model=model_args,
    )

    class _CallableModel:
        parallel_state = SimpleNamespace(sp_enabled=False, fsdp_size=1)
        optimizer = SimpleNamespace(step=lambda: None, zero_grad=lambda: setattr(p, "grad", None))
        lr_scheduler = SimpleNamespace(step=lambda: None)
        args = model_args

        def __call__(self, **_mb):
            return _model_forward(**_mb)

        def clip_grad_norm(self):
            return torch.nn.utils.clip_grad_norm_([p], 1.0)

    trainer.model = _CallableModel()
    trainer._callbacks = []

    trace_path = tmp_path / "cpu_stages.json"
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        trainer.train_step(iter([[{"labels": torch.tensor([[1, 2]])}]]))
    prof.export_chrome_trace(str(trace_path))

    import json

    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    events = trace.get("traceEvents", [])
    stage_events: dict[str, list[float]] = {}
    for ev in events:
        name = ev.get("name", "")
        if ev.get("ph") == "X" and name.startswith("veomni/"):
            stage_events.setdefault(name.split("/", 1)[1], []).append(float(ev.get("dur", 0.0)))
    for required in ("data_wait", "forward_backward", "forward_mb", "backward_mb", "clip_grad_norm", "optimizer_step"):
        assert required in stage_events, f"Missing stage {required!r} in {list(stage_events)}"
        assert len(stage_events[required]) == 1
        assert stage_events[required][0] > 0.0


def test_omni_trainer_defers_accumulator_finalize_metrics_until_after_zero_grad(monkeypatch):
    """OmniTrainer runs ``finalize_grad_scale`` before optimizer and ``finalize_metrics`` after ``zero_grad``."""
    import veomni.trainer.omni.omni_trainer as omni_trainer_module
    from veomni.trainer.omni.omni_trainer import OmniTrainer

    events: list[str] = []

    monkeypatch.setattr(omni_trainer_module, "synchronize", lambda: None)

    orig_finalize_grad_scale = loss_utils.OmniLossAccumulator.finalize_grad_scale
    orig_finalize_metrics = loss_utils.OmniLossAccumulator.finalize_metrics

    def _spy_grad_scale(self_acc):
        events.append("finalize_grad_scale")
        return orig_finalize_grad_scale(self_acc)

    def _spy_metrics(self_acc):
        events.append("finalize_metrics")
        return orig_finalize_metrics(self_acc)

    monkeypatch.setattr(loss_utils.OmniLossAccumulator, "finalize_grad_scale", _spy_grad_scale)
    monkeypatch.setattr(loss_utils.OmniLossAccumulator, "finalize_metrics", _spy_metrics)

    trainer = object.__new__(OmniTrainer)
    trainer.state = TrainerState(global_step=0)
    trainer._callbacks = []
    trainer.args = SimpleNamespace(
        train=SimpleNamespace(sync_each_train_step=False, loss_reduction="sample_mean"),
        model=SimpleNamespace(optimizer=SimpleNamespace(max_grad_norm=1.0)),
    )
    trainer.model = SimpleNamespace(
        module_runtimes={},
        optimizer=SimpleNamespace(
            step=lambda: events.append("optimizer_step"),
            zero_grad=lambda: events.append("zero_grad"),
        ),
        lr_scheduler=SimpleNamespace(step=lambda: events.append("lr_step")),
        clip_grad_norm=lambda: (events.append("clip_grad_norm") or 0.5),
    )
    trainer.preforward = lambda mb: mb
    trainer.forward_backward_step = lambda mb, **_kw: (
        events.append("fwd_bwd"),
        (torch.tensor(2.0), {"foundation_loss": torch.tensor(2.0)}, None),
    )[1]
    recorded: dict[str, object] = {}
    trainer.on_step_end = lambda **kw: (events.append("on_step_end"), recorded.update(kw))

    trainer.train_step(iter([[{"labels": torch.tensor([[1]])}]]))

    assert events == [
        "fwd_bwd",
        "finalize_grad_scale",
        "clip_grad_norm",
        "optimizer_step",
        "lr_step",
        "zero_grad",
        "finalize_metrics",
        "on_step_end",
    ]
    assert recorded["loss"] == pytest.approx(2.0)
    assert recorded["loss_dict"]["foundation_loss"] == pytest.approx(2.0)


def test_meter_batches_mixed_scalar_inputs(monkeypatch):
    from veomni.trainer.callbacks import trace_callback
    from veomni.utils.device import get_device_type

    calls = []

    def reduce(values, group):
        assert values.device.type == get_device_type()
        assert not values.requires_grad
        calls.append(group)
        return values.cpu().tolist()

    monkeypatch.setattr(trace_callback, "all_reduce", reduce)
    callback = object.__new__(trace_callback.EnvironMeterCallback)
    callback.start_time = 0
    callback.lora_config = callback.freeze_vit = None
    callback.trainer = SimpleNamespace(
        model=SimpleNamespace(lr_scheduler=None), environ_meter=SimpleNamespace(step=lambda *a, **kw: {})
    )
    callback.parallel_state = SimpleNamespace(fsdp_group="test")
    loss = torch.tensor(3.0, device=get_device_type(), requires_grad=True)
    callback.on_step_end(
        SimpleNamespace(global_step=1),
        loss=loss,
        loss_dict={"token_loss": 2.0},
        grad_norm=loss * 2,
        aux_metrics={"indexer_kl": torch.tensor(0.5)},
    )
    assert calls == ["test"]
    assert callback.trainer.step_train_metrics == {
        "training/total_loss": 3.0,
        "training/token_loss": 2.0,
        "training/grad_norm": 6.0,
        "training/indexer_kl": 0.5,
    }


def test_cpu_offload_overflow_norm_zeros_grads_and_zero_threshold_marks_clipped():
    import math

    from veomni.distributed.clip_grad_norm import _omni_model_clip_grad_norm_with_details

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

    # Per-module zero-threshold clipping scales positive finite norms to 0 and reports clipped=True.
    rt = SimpleNamespace(
        args=SimpleNamespace(optimizer=SimpleNamespace(max_grad_norm=0.0)),
        clip_grad_norm=lambda _max: 2.5,
    )
    _, module_norms, clipped = _omni_model_clip_grad_norm_with_details({"llm": rt}, max_grad_norm=1.0)
    assert module_norms == {"llm": 2.5}
    assert clipped is True


def test_trainers_record_first_step_done_on_startup_timer():
    from veomni.trainer.omni.omni_trainer import OmniTrainer

    for cls in (BaseTrainer, OmniTrainer):
        trainer = object.__new__(cls)
        timer = begin_startup_timer()
        trainer.state = TrainerState(global_step=1)
        trainer.state.startup_timing = timer
        trainer._callbacks = []
        trainer.on_train_begin()
        trainer.on_step_end(loss=1.0, loss_dict={}, grad_norm=0.5)
        first = timer.first_step_warmup_s
        total = timer.total_time_to_first_step_s
        assert first is not None and first >= 0.0
        assert total is not None and total >= first
        # Subsequent steps must not overwrite the recorded first-step timings.
        trainer.on_step_end(loss=1.0, loss_dict={}, grad_norm=0.5)
        assert timer.first_step_warmup_s == first
        assert timer.total_time_to_first_step_s == total
