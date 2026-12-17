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

"""CPU unit tests for MetricsLogCallback, write_crash_snapshot, phase timing, and micro-step sync elimination."""

from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

import veomni.trainer.base as base_trainer_module
import veomni.trainer.callbacks.metrics_callback as metrics_cb_module
from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments.arguments_types import CommAuditConfig, MetricsConfig, OffloadConfig, TrainingArguments
from veomni.arguments.omni_arguments_types import OmniTrainingArguments
from veomni.data.data_collator import MainCollator
from veomni.ops.registry import VeomniOp
from veomni.trainer.base import BaseTrainer
from veomni.trainer.base_rl_trainer import BaseRLTrainer
from veomni.trainer.callbacks import (
    CheckpointCallback,
    MetricsLogCallback,
    MoERouterMonitorCallback,
    ProfileTraceCallback,
    TrainerState,
    write_crash_snapshot,
)
from veomni.trainer.text_trainer import TextTrainer


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _BlockWithOps(nn.Module):
    def __init__(self, norm_op: VeomniOp, attn_op: VeomniOp, dim: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm_op = norm_op
        self.attn_op = attn_op


class _ToyModelWithOps(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        norm_eager = object.__new__(VeomniOp)
        norm_eager.op = "rms_norm"
        norm_eager.variant = "standard"
        norm_eager.impl = "liger_kernel"
        norm_eager.backend = "liger_kernel"

        attn_fast = object.__new__(VeomniOp)
        attn_fast.op = "attention"
        attn_fast.variant = "causal"
        attn_fast.impl = "flash_attention_2"
        attn_fast.backend = "flash_attn"

        attn_fallback = object.__new__(VeomniOp)
        attn_fallback.op = "attention"
        attn_fallback.variant = "causal"
        attn_fallback.impl = "sdpa"
        attn_fallback.backend = "torch"

        # Two layers share identical ops (must deduplicate), vision block overrides attention to sdpa
        self.layer0 = _BlockWithOps(norm_eager, attn_fast, dim=8)
        self.layer1 = _BlockWithOps(norm_eager, attn_fast, dim=8)
        self.vision_block = _BlockWithOps(norm_eager, attn_fallback, dim=4)
        self.vision_block.proj.requires_grad_(False)


def _build_mock_trainer(output_dir: str, warmup_steps: int = 2, sync_steady_window: bool = False):
    toy_model = _ToyModelWithOps()
    model_cfg = SimpleNamespace(model_type="qwen3")
    accel = SimpleNamespace(
        dp_size=2,
        dp_replicate_size=1,
        dp_shard_size=2,
        tp_size=1,
        ep_size=1,
        pp_size=1,
        cp_size=1,
        ulysses_size=2,
        fsdp_config=SimpleNamespace(fsdp_mode="fsdp2", offload=False),
        gradient_checkpointing=SimpleNamespace(enable=True),
        offload_config=SimpleNamespace(enable_activation=False, enable_async_activation=True),
        compile_config=SimpleNamespace(enable=True),
    )
    args = SimpleNamespace(
        train_steps=6,
        train=SimpleNamespace(
            global_rank=0,
            local_rank=0,
            world_size=4,
            num_gpus_per_node=4,
            num_train_epochs=1,
            global_batch_size=16,
            micro_batch_size=2,
            gradient_accumulation_steps=4,
            dyn_bsz=True,
            dyn_bsz_count_mode="effective",
            seed=42,
            metrics=MetricsConfig(
                enable=True,
                steady_warmup_steps=warmup_steps,
                sync_steady_window=sync_steady_window,
            ),
            profile=SimpleNamespace(enable=True, start_step=4, end_step=4),
            checkpoint=SimpleNamespace(output_dir=output_dir),
        ),
        data=SimpleNamespace(max_seq_len=4096),
        model=SimpleNamespace(accelerator=accel),
    )
    runtime = SimpleNamespace(
        model=toy_model,
        model_config=model_cfg,
        parallel_state=SimpleNamespace(
            dp_size=2,
            dp_replicate_size=1,
            dp_shard_size=2,
            dp_mode="fsdp2",
            tp_size=1,
            ep_size=1,
            pp_size=1,
            cp_size=1,
            ulysses_size=2,
        ),
    )
    trainer = SimpleNamespace(
        args=args,
        model=runtime,
        environ_meter=SimpleNamespace(consume_tokens=0),
        step_train_metrics={},
        step_env_metrics={},
        state=TrainerState(),
        _owner_trainer_class="TextTrainer",
    )
    return trainer


def test_metrics_config_defaults_and_validation():
    train_args = TrainingArguments()
    assert train_args.metrics.enable is True
    assert train_args.metrics.steady_warmup_steps == 3
    assert train_args.metrics.sync_steady_window is False
    assert train_args.metrics.diagnostic_interval == 0
    assert train_args.comm_audit.enable is False
    assert train_args.comm_audit.start_step == 2
    assert train_args.comm_audit.end_step == 5

    omni_train_args = OmniTrainingArguments(moe_load_balance_monitor_interval=10)
    assert omni_train_args.metrics.enable is True
    assert omni_train_args.metrics.steady_warmup_steps == 3
    assert omni_train_args.metrics.sync_steady_window is False
    assert omni_train_args.metrics.diagnostic_interval == 0
    assert omni_train_args.comm_audit.enable is False
    assert omni_train_args.moe_load_balance_monitor_interval == 10

    with pytest.raises(ValueError, match="steady_warmup_steps"):
        MetricsConfig(steady_warmup_steps=-1)
    with pytest.raises(ValueError, match="diagnostic_interval"):
        MetricsConfig(diagnostic_interval=-2)

    # CommAuditConfig validates end_step > start_step >= 1 when enabled
    valid_audit = CommAuditConfig(enable=True, start_step=1, end_step=4)
    assert valid_audit.start_step == 1
    assert valid_audit.end_step == 4
    with pytest.raises(ValueError, match="comm_audit"):
        CommAuditConfig(enable=True, start_step=0, end_step=3)
    with pytest.raises(ValueError, match="comm_audit"):
        CommAuditConfig(enable=True, start_step=3, end_step=3)
    with pytest.raises(ValueError, match="comm_audit"):
        CommAuditConfig(enable=True, start_step=5, end_step=2)


def test_metrics_log_callback_end_to_end_lifecycle(tmp_path, monkeypatch):
    output_dir = str(tmp_path / "telemetry")
    trainer = _build_mock_trainer(output_dir=output_dir, warmup_steps=2)
    cb = MetricsLogCallback(trainer)

    fake_frames = {"ok": 10}
    monkeypatch.setattr(metrics_cb_module, "_read_dynamo_frames_ok", lambda: fake_frames["ok"])
    monkeypatch.setattr(metrics_cb_module.count_flops, "is_device_flops_known", lambda: True)
    monkeypatch.setattr(metrics_cb_module.count_flops, "get_device_flops", lambda unit="T": 989.0)

    cb.on_train_begin(trainer.state)

    manifest_path = tmp_path / "telemetry" / "run_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["trainer_class"] == "TextTrainer"
    assert manifest["hardware"]["world_size"] == 4
    assert manifest["hardware"]["peak_tflops_per_gpu"] == pytest.approx(989.0)
    assert manifest["hardware"]["flops_known"] is True
    assert manifest["hardware"]["flops_estimator_supported"] is True
    assert manifest["parallel"]["fsdp_mode"] == "fsdp2"
    assert manifest["parallel"]["ulysses_size"] == 2
    assert manifest["memory_saving"] == {
        "gradient_checkpointing": True,
        "activation_offload": True,
        "optimizer_state_offload": False,
        "torch_compile": True,
    }
    # 2x (8*8) trainable + 1x (4*4) frozen => total=144, trainable=128
    assert manifest["model"]["total_params"] == 144
    assert manifest["model"]["trainable_params"] == 128
    ops_bound = manifest["model"]["ops_bound"]
    assert ops_bound["rms_norm.standard"] == {"impl": "liger_kernel", "backend": "liger_kernel"}
    assert ops_bound["attention.causal"] == {"impl": "flash_attention_2", "backend": "flash_attn"}
    assert ops_bound["vision_block.attn_op"] == {"impl": "sdpa", "backend": "torch"}

    # Simulate 6 steps:
    # Steps 1..2: warmup (high step_time, 5 retries, +3 dynamo frames)
    # Step 3: steady (step_time=0.50)
    # Step 4: profiler active (step_time=2.50, must be excluded from steady_state!)
    # Step 5: steady with NaN grad_norm + 2 retries + 1 recompile (step_time=0.60)
    # Step 6: steady (step_time=0.40)
    step_specs = [
        # (step, loss, grad_norm, step_time, mfu_pct, tflops, cum_tok_m, cum_retries, dynamo_inc, prof_active, straggler)
        (1, 3.2, 1.8, 1.50, 20.0, 197.8, 0.064, 3, 2, False, 1.05),
        (2, 2.9, 1.5, 1.20, 25.0, 247.2, 0.128, 5, 1, False, 1.04),
        (3, 2.5, 1.2, 0.50, 50.0, 494.5, 0.192, 5, 0, False, 1.12),
        (4, 2.3, 1.1, 2.50, 10.0, 98.9, 0.256, 9, 0, True, 1.50),
        (5, 2.1, float("nan"), 0.60, 45.0, 445.0, 0.320, 7, 1, False, 1.20),
        (6, 1.9, 0.9, 0.40, 55.0, 544.0, 0.384, 7, 0, False, 1.08),
    ]
    # Monotonic cumulative retries across steps: 3, 5, 5, 6, 8, 8 (so step 4 has +1, step 5 has +2)
    monotonic_retries = [3, 5, 5, 6, 8, 8]

    for idx, (
        step,
        loss_val,
        gnorm,
        st_s,
        mfu_pct,
        tflops,
        cum_tok_m,
        _unused,
        dyn_inc,
        prof_active,
        strag,
    ) in enumerate(step_specs):
        fake_frames["ok"] += dyn_inc
        trainer.state = TrainerState(
            global_step=step,
            epoch=0,
            step_timing={
                "data_wait_s": 0.02,
                "fwd_bwd_s": st_s - 0.07,
                "optim_s": 0.05,
                "step_compute_s": st_s,
                "ckpt_s": 0.30 if step == 6 else 0.0,
                "profile_s": 0.80 if prof_active else 0.0,
                "profiler_active": 1.0 if prof_active else 0.0,
            },
        )
        trainer.step_train_metrics = {
            "training/total_loss": loss_val,
            "training/grad_norm": gnorm,
            "training/lr": 1e-4,
            "training/ce_loss": loss_val - 0.1,
            "training/router_aux": 0.1,
        }
        trainer.step_env_metrics = {
            "training/step_time(s)": st_s,
            "training/mfu": mfu_pct / 100.0,
            "training/mfu(%)": mfu_pct,
            "training/flops_achieved(T)": tflops * 4.0,
            "training/tflops_per_gpu": tflops,
            "training/avg_effective_len": 2048.0,
            "training/avg_sample_seq_len": 2048.0,
            "consume_tokens(M)": cum_tok_m,
            "token_accounting/effective_ratio": 0.95,
            "max_memory_allocated(GB)": 40.0 + idx,
            "max_memory_reserved(GB)": 44.0 + idx,
            "memory/vram_total(GB)": 80.0,
            "max_num_alloc_retries": monotonic_retries[idx],
            "timing/straggler_ratio": strag,
            "moe/max_vio/max": 0.25,
        }
        cb.on_step_end(trainer.state, loss=loss_val, loss_dict={"ce_loss": loss_val - 0.1}, grad_norm=gnorm)

    # Verify metrics.jsonl was flushed on every step even before on_train_end
    jsonl_path = tmp_path / "telemetry" / "metrics.jsonl"
    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 6
    parsed_records = [json.loads(line) for line in lines]
    assert [r["step"] for r in parsed_records] == [1, 2, 3, 4, 5, 6]
    assert parsed_records[3]["profiler_active"] is True
    assert parsed_records[4]["loss_is_finite"] is True
    assert parsed_records[4]["grad_norm_is_finite"] is False
    assert parsed_records[4]["grad_norm"] is None  # Strict RFC 8259 JSON (no bare NaN)
    assert parsed_records[0]["throughput"]["token_accounting"]["effective_ratio"] == pytest.approx(0.95)
    assert parsed_records[0]["router"]["max_vio/max"] == pytest.approx(0.25)
    assert parsed_records[2]["throughput"]["tokens_per_s"] == pytest.approx(64_000 / 0.50)

    cb.on_train_end(trainer.state)
    assert cb._jsonl_file is None

    summary_path = tmp_path / "telemetry" / "run_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["total_steps"] == 6
    assert summary["warmup_step_count"] == 2
    assert summary["profiler_step_count"] == 1
    assert summary["steady_step_count"] == 3  # Steps 3, 5, 6 only!
    assert summary["steady_fallback_used"] is False

    # Steady step_time_s over [0.40, 0.50, 0.60] -> min=0.40, p50=0.50, mean=0.50, max=0.60
    st_stats = summary["steady_state"]["step_time_s"]
    assert st_stats["min"] == pytest.approx(0.40)
    assert st_stats["p50"] == pytest.approx(0.50)
    assert st_stats["mean"] == pytest.approx(0.50)
    assert st_stats["max"] == pytest.approx(0.60)

    # Steady mfu_pct over [45.0, 50.0, 55.0] -> mean=50.0 (warmup 20/25 and profiler 10 excluded!)
    assert summary["steady_state"]["mfu_pct"]["mean"] == pytest.approx(50.0)
    assert summary["nan_or_inf_steps"] == 1
    assert summary["min_loss"] == pytest.approx(1.9)
    assert summary["loss_first_5"] == pytest.approx([3.2, 2.9, 2.5, 2.3, 2.1])
    assert summary["loss_last_5"] == pytest.approx([2.9, 2.5, 2.3, 2.1, 1.9])
    # Steady retries: step 3 (+0), step 5 (+2), step 6 (+0) => 2 (warmup +5 and profiler +1 excluded!)
    assert summary["steady_alloc_retries_total"] == 2
    # Steady recompiles: step 3 (+0), step 5 (+1), step 6 (+0) => 1 (warmup +3 excluded!)
    assert summary["steady_recompiles_total"] == 1
    assert summary["lifetime_max_allocated_gb"] == pytest.approx(45.0)
    assert summary["lifetime_max_reserved_gb"] == pytest.approx(49.0)
    assert summary["memory_headroom_min_gb"] == pytest.approx(80.0 - 49.0)
    assert summary["max_straggler_ratio"] == pytest.approx(1.20)


def test_metrics_log_callback_fallback_and_sync_steady_window(tmp_path, monkeypatch):
    output_dir = str(tmp_path / "short_run")
    trainer = _build_mock_trainer(output_dir=output_dir, warmup_steps=3, sync_steady_window=True)
    trainer.args.train_steps = 2
    trainer.args.train.profile.enable = False

    sync_calls = []
    monkeypatch.setattr(metrics_cb_module, "synchronize", lambda: sync_calls.append(1))

    # First verify fallback when total_steps (2) <= warmup_steps (3)
    cb = MetricsLogCallback(trainer)
    cb.on_train_begin(trainer.state)
    for step in (1, 2):
        trainer.state = TrainerState(global_step=step, step_timing={"step_compute_s": 0.25})
        trainer.step_train_metrics = {"training/total_loss": 2.0, "training/grad_norm": 1.0, "training/lr": 1e-4}
        trainer.step_env_metrics = {"training/step_time(s)": 0.25, "training/mfu(%)": 40.0}
        cb.on_step_end(trainer.state, loss=2.0, loss_dict={}, grad_norm=1.0)
    cb.on_train_end(trainer.state)

    summary = json.loads((tmp_path / "short_run" / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["steady_fallback_used"] is True
    assert summary["steady_step_count"] == 2

    # Now verify sync_steady_window triggers synchronize() at warmup end (step 1) and run end (step 3)
    output_dir_sync = str(tmp_path / "sync_run")
    trainer_sync = _build_mock_trainer(output_dir=output_dir_sync, warmup_steps=1, sync_steady_window=True)
    trainer_sync.args.train_steps = 3
    trainer_sync.args.train.profile.enable = False
    sync_calls.clear()

    cb_sync = MetricsLogCallback(trainer_sync)
    cb_sync.on_train_begin(trainer_sync.state)
    for step in (1, 2, 3):
        trainer_sync.state = TrainerState(global_step=step, step_timing={"step_compute_s": 0.20})
        trainer_sync.step_train_metrics = {"training/total_loss": 1.5, "training/grad_norm": 0.8, "training/lr": 1e-4}
        trainer_sync.step_env_metrics = {"training/step_time(s)": 0.20, "training/mfu(%)": 48.0}
        cb_sync.on_step_end(trainer_sync.state, loss=1.5, loss_dict={}, grad_norm=0.8)
    cb_sync.on_train_end(trainer_sync.state)

    assert len(sync_calls) == 2
    summary_sync = json.loads((tmp_path / "sync_run" / "run_summary.json").read_text(encoding="utf-8"))
    assert summary_sync["steady_sync_wall_time_s"] is not None
    assert summary_sync["steady_sync_wall_time_s"] >= 0.0


def test_write_crash_snapshot_zero_collectives_and_reraises(tmp_path, monkeypatch):
    output_dir = str(tmp_path / "crash_out")
    trainer = _build_mock_trainer(output_dir=output_dir)
    trainer.args.train.global_rank = 2
    trainer.args.train.local_rank = 2
    trainer.args.train.world_size = 8
    trainer.state = TrainerState(global_step=17, epoch=1, phase="fwd_bwd")
    trainer._active_micro_batch = {
        "input_ids": torch.zeros((1, 512), dtype=torch.long),
        "labels": torch.zeros((1, 512), dtype=torch.long),
        "cu_seq_lens_q": torch.tensor([0, 128, 512], dtype=torch.int32),
    }

    # Forbid any collective or device synchronize inside write_crash_snapshot
    def _forbidden(*_a, **_kw):
        raise AssertionError("Collective or synchronize must NEVER run inside write_crash_snapshot!")

    monkeypatch.setattr(dist, "all_reduce", _forbidden)
    monkeypatch.setattr(dist, "barrier", _forbidden)
    monkeypatch.setattr(metrics_cb_module, "synchronize", _forbidden)

    try:
        raise RuntimeError("Allocator out of memory while trying to allocate 4.00 GiB")
    except RuntimeError as exc:
        written = write_crash_snapshot(trainer, exc)
        assert written is not None

    crash_file = tmp_path / "crash_out" / "crash_rank_2.json"
    assert crash_file.is_file()
    payload = json.loads(crash_file.read_text(encoding="utf-8"))
    assert payload["rank"] == 2
    assert payload["local_rank"] == 2
    assert payload["world_size"] == 8
    assert payload["global_step"] == 17
    assert payload["epoch"] == 1
    assert payload["phase"] == "fwd_bwd"
    assert payload["exception_type"] == "RuntimeError"
    assert payload["is_oom"] is True
    assert len(payload["traceback"]) >= 1
    assert payload["micro_batch"]["tensors"]["input_ids"]["shape"] == [1, 512]
    assert payload["micro_batch"]["cu_seq_lens_summary"]["num_sequences"] == 2
    assert payload["micro_batch"]["cu_seq_lens_summary"]["max_seq_len"] == 384
    assert payload["host_memory"]["total_gb"] > 0
    assert getattr(trainer, "_active_micro_batch", None) is None


def test_trainer_train_loop_writes_crash_snapshot_and_reraises(tmp_path):
    """BaseTrainer.train() captures crash_rank_<r>.json on step exception and re-raises unchanged."""
    output_dir = str(tmp_path / "train_loop_crash")
    base = object.__new__(BaseTrainer)
    base.args = SimpleNamespace(
        train_steps=3,
        train=SimpleNamespace(
            global_rank=1,
            local_rank=1,
            world_size=2,
            num_train_epochs=1,
            metrics=MetricsConfig(enable=True),
            checkpoint=SimpleNamespace(output_dir=output_dir),
        ),
        data=SimpleNamespace(dataloader=SimpleNamespace(use_background_prefetcher=False, drop_last=True)),
    )
    base.state = TrainerState()
    base.start_epoch = 0
    base.start_step = 0
    base.train_dataloader = [[{"input_ids": torch.ones((1, 16), dtype=torch.long)}]]
    base._callbacks = []

    def _boom(_data_iter):
        base.state.global_step = 4
        base.state.phase = "fwd_bwd"
        base._active_micro_batch = {"input_ids": torch.ones((1, 64), dtype=torch.long)}
        raise RuntimeError("Device out of memory in attention backward")

    base.train_step = _boom

    with pytest.raises(RuntimeError, match="out of memory"):
        base.train()

    crash_data = json.loads((tmp_path / "train_loop_crash" / "crash_rank_1.json").read_text(encoding="utf-8"))
    assert crash_data["rank"] == 1
    assert crash_data["global_step"] == 4
    assert crash_data["phase"] == "fwd_bwd"
    assert crash_data["is_oom"] is True
    assert crash_data["micro_batch"]["tensors"]["input_ids"]["shape"] == [1, 64]


def test_train_step_eliminates_per_micro_step_item_sync_and_records_phase_timing(monkeypatch):
    """Verify `.item()` is not called mid-accumulation loop and `state.step_timing` is populated."""
    monkeypatch.setattr(base_trainer_module, "use_parallel_state", lambda _ps: nullcontext(), raising=False)
    monkeypatch.setattr(
        base_trainer_module,
        "reduce_global_loss_token",
        lambda token_len: {k: v.item() for k, v in token_len.items()},
    )
    monkeypatch.setattr(base_trainer_module, "mark_compile_step_begin", lambda *_a, **_kw: None, raising=False)

    events = []

    class _TrackedScalar:
        """Tensor-like wrapper? No, wrap forward_backward_step to record exact order relative to .item()."""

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
    base.model = SimpleNamespace(
        clip_grad_norm=lambda: (events.append("clip_grad_norm") or 0.5),
        optimizer=SimpleNamespace(step=lambda: events.append("optim_step"), zero_grad=lambda: None),
        lr_scheduler=SimpleNamespace(step=lambda: None),
        args=model_args,
    )
    base.args = SimpleNamespace(train=SimpleNamespace(sync_each_train_step=False), model=model_args)
    base._callbacks = []

    real_item = torch.Tensor.item

    def _spy_item(self_tensor):
        if getattr(self_tensor, "_track_sync", False):
            events.append("tensor_item_sync")
        return real_item(self_tensor)

    monkeypatch.setattr(torch.Tensor, "item", _spy_item)

    def _fake_fwd_bwd(mb):
        idx = int(mb["step_idx"])
        events.append(f"fwd_bwd_{idx}")
        loss = torch.tensor(float(idx + 1))
        loss._track_sync = True
        ce = torch.tensor(float(idx + 1))
        ce._track_sync = True
        return loss, {"ce_loss": ce}, {}

    base.forward_backward_step = _fake_fwd_bwd
    recorded_end = {}
    base.on_step_end = lambda **kw: recorded_end.update(kw)

    driver = object.__new__(TextTrainer)
    driver.base = base
    monkeypatch.setattr("veomni.trainer.text_trainer.reduce_global_loss_token", lambda d: {})
    monkeypatch.setattr("veomni.trainer.text_trainer.count_loss_token", lambda _b: {})

    micro_batches = [{"step_idx": 0}, {"step_idx": 1}, {"step_idx": 2}]
    driver.train_step(iter([micro_batches]))

    # All 3 forward_backward_step calls MUST happen BEFORE any tracked tensor `.item()` sync!
    assert events[:3] == ["fwd_bwd_0", "fwd_bwd_1", "fwd_bwd_2"]
    assert "clip_grad_norm" in events
    assert recorded_end["loss"] == pytest.approx(6.0)
    assert recorded_end["loss_dict"]["ce_loss"] == pytest.approx(6.0)

    timing = base.state.step_timing
    for key in ("data_wait_s", "fwd_bwd_s", "optim_s", "step_compute_s"):
        assert key in timing
        assert timing[key] >= 0.0
    assert timing["step_compute_s"] == pytest.approx(timing["data_wait_s"] + timing["fwd_bwd_s"] + timing["optim_s"])


def test_base_rl_trainer_preforward_backfills_packed_seqlens_without_double_counting(monkeypatch):
    """RL samples lacking pre-collation `attention_mask` get metered after `MainCollator` packs them."""
    import veomni.data.data_collator as collator_mod

    monkeypatch.setattr(collator_mod, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))

    rl_trainer = object.__new__(BaseRLTrainer)
    rl_trainer.device = torch.device("cpu")
    rl_trainer.args = SimpleNamespace(train=SimpleNamespace(local_rank=0))
    rl_trainer.LOG_SAMPLE = False
    rl_trainer.pre_forward = MainCollator()
    rl_trainer.environ_meter = SimpleNamespace(
        batch_seqlens=[0, 0],  # Zeros pushed by EnvironMeter.add on unpacked RL samples without attention_mask
        _batch_token_stats=[],
        _batch_token_stats_complete=False,
    )

    raw_samples = [
        {
            "input_ids": torch.tensor([10, 11, 12], dtype=torch.long),
            "position_ids": torch.tensor([0, 1, 2], dtype=torch.long),
            "labels": torch.tensor([10, 11, 12], dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([20, 21, 22, 23, 24], dtype=torch.long),
            "position_ids": torch.tensor([0, 1, 2, 3, 4], dtype=torch.long),
            "labels": torch.tensor([20, 21, 22, 23, 24], dtype=torch.long),
        },
    ]
    packed = rl_trainer.preforward(raw_samples)
    assert "cu_seq_lens_q" in packed
    assert rl_trainer.environ_meter.batch_seqlens == [3, 5]

    # When raw samples ALREADY carried `attention_mask`, `on_step_begin` already counted [3, 5]:
    # `preforward` must NOT double-count them!
    rl_trainer.environ_meter.batch_seqlens = [3, 5]
    counted_samples = [
        {**raw_samples[0], "attention_mask": torch.ones(3, dtype=torch.long)},
        {**raw_samples[1], "attention_mask": torch.ones(5, dtype=torch.long)},
    ]
    rl_trainer.preforward(counted_samples)
    assert rl_trainer.environ_meter.batch_seqlens == [3, 5]


def test_checkpoint_profile_and_moe_callbacks_populate_telemetry_without_wandb():
    # 1. CheckpointCallback records ckpt_s and preserves phase="checkpoint" on save failure
    ckpt_trainer = SimpleNamespace(
        args=SimpleNamespace(
            train=SimpleNamespace(
                checkpoint=SimpleNamespace(
                    save_steps=5,
                    save_epochs=0,
                    save_hf_weights=False,
                    hf_save_steps=0,
                    hf_save_epochs=0,
                )
            )
        ),
        save_dcp=MagicMock(),
    )
    ckpt_cb = object.__new__(CheckpointCallback)
    ckpt_cb.trainer = ckpt_trainer
    ckpt_cb.dcp_every_n_steps = 5
    ckpt_cb.dcp_every_n_epochs = 0
    ckpt_cb.save_hf_weights = False
    ckpt_cb.hf_every_n_steps = 0
    ckpt_cb.hf_every_n_epochs = 0
    ckpt_cb._last_dcp_step = -1
    ckpt_cb._last_hf_step = -1

    st = TrainerState(global_step=5, phase="step_end")
    ckpt_cb.on_step_end(st)
    assert st.step_timing["ckpt_s"] >= 0.0
    assert st.phase == "step_end"

    ckpt_trainer.save_dcp.side_effect = RuntimeError("disk full")
    st_fail = TrainerState(global_step=10, phase="step_end")
    with pytest.raises(RuntimeError, match="disk full"):
        ckpt_cb.on_step_end(st_fail)
    assert st_fail.phase == "checkpoint"
    assert st_fail.step_timing["ckpt_s"] >= 0.0

    # 2. ProfileTraceCallback records profile_s and profiler_active
    prof_cb = object.__new__(ProfileTraceCallback)
    prof_cb.profiler = MagicMock()
    prof_cb.trainer = SimpleNamespace(
        args=SimpleNamespace(
            train=SimpleNamespace(profile=SimpleNamespace(enable=True, start_step=2, end_step=3, this_rank=True))
        )
    )
    st_prof = TrainerState(global_step=2)
    prof_cb.on_step_end(st_prof)
    assert st_prof.step_timing["profiler_active"] == 1.0
    assert st_prof.step_timing["profile_s"] >= 0.0
    prof_cb.profiler.step.assert_called_once()

    # 3. MoERouterMonitorCallback writes scalar moe/* stats to step_env_metrics when wandb is disabled
    moe_cb = object.__new__(MoERouterMonitorCallback)
    moe_cb.monitor = SimpleNamespace(
        _last_step_range=(1, 2),
        compute_metrics=lambda current_step, format_only_on=None, **kwargs: (
            {
                "moe/expert_load_heatmap": object(),
                "moe/max_vio/max": 0.42,
                "moe/max_vio/avg": 0.15,
                "moe/min_vio/max": -0.05,
                "moe/min_vio/avg": -0.20,
                "moe/avg_vio/max": 0.18,
                "moe/avg_vio/avg": 0.09,
            }
            if format_only_on
            else {}
        ),
    )
    moe_cb.trainer = SimpleNamespace(
        args=SimpleNamespace(
            train=SimpleNamespace(
                global_rank=0,
                moe_load_balance_monitor_interval=2,
                wandb=SimpleNamespace(enable=False),
                metrics=MetricsConfig(enable=True),
            )
        ),
        step_env_metrics={},
    )
    moe_cb.on_step_end(TrainerState(global_step=2))
    assert moe_cb.trainer.step_env_metrics["moe/max_vio/max"] == pytest.approx(0.42)
    assert "moe/expert_load_heatmap" not in moe_cb.trainer.step_env_metrics


def test_environ_meter_to_metrics_log_callback_key_contract(tmp_path, monkeypatch):
    """Verify real EnvironMeter + compute_device_memory_metrics keys flow into MetricsLogCallback."""
    from veomni.utils import helper

    helper._reset_memory_meter_state()
    fake_device = SimpleNamespace(
        max_memory_allocated=lambda: 20 * 1024**3,
        max_memory_reserved=lambda: 24 * 1024**3,
        memory_allocated=lambda: 16 * 1024**3,
        memory_stats=lambda: {"num_alloc_retries": 2},
        reset_peak_memory_stats=lambda: None,
        current_device=lambda: 0,
        get_device_properties=lambda _idx: SimpleNamespace(total_memory=96 * 1024**3),
    )
    monkeypatch.setattr(helper, "get_torch_device", lambda: fake_device)
    monkeypatch.setattr(helper, "all_reduce", lambda values, **kwargs: values)
    monkeypatch.setattr(helper.dist, "get_world_size", lambda: 4)

    mem_and_timing = helper.compute_device_memory_metrics(step_compute_s=4.5, data_wait_s=0.12)
    env_metrics = {
        **mem_and_timing,
        "consume_tokens(M)": 0.065536,
        "training/step_time(s)": 4.5,
        "training/mfu(%)": 55.8,
        "training/flops_achieved(T)": 330.2,
        "training/tflops_per_gpu": 82.55,
        "environ/padding_micro_batches": 1,
        "environ/lr_group_0": 1e-4,
        "environ/lr_group_1": 2e-5,
    }
    trainer = SimpleNamespace(
        args=SimpleNamespace(
            train=SimpleNamespace(
                global_rank=0,
                world_size=4,
                num_gpus_per_node=4,
                global_batch_size=8,
                micro_batch_size=1,
                gradient_accumulation_steps=2,
                dyn_bsz=True,
                dyn_bsz_count_mode="total",
                seed=42,
                checkpoint=SimpleNamespace(output_dir=str(tmp_path)),
                metrics=MetricsConfig(enable=True, steady_warmup_steps=0),
                profile=SimpleNamespace(enable=False, start_step=0, end_step=-1),
            ),
            model=SimpleNamespace(
                accelerator=SimpleNamespace(
                    dp_size=4,
                    dp_replicate_size=1,
                    dp_shard_size=4,
                    fsdp_config=SimpleNamespace(fsdp_mode="fsdp2", offload=False),
                    gradient_checkpointing=SimpleNamespace(enable=True),
                    offload_config=SimpleNamespace(enable_activation=False, enable_async_activation=False),
                    torch_compile=SimpleNamespace(enable=True),
                ),
                optimizer=SimpleNamespace(state_offload="cpu"),
            ),
            data=SimpleNamespace(max_seq_len=4096),
        ),
        model=None,
        step_train_metrics={"training/total_loss": 1.25, "training/grad_norm": 2.5, "training/lr": 1e-4},
        step_env_metrics=env_metrics,
    )

    cb = MetricsLogCallback(trainer)
    state = TrainerState(
        global_step=1,
        epoch=0,
        step_timing={"data_wait_s": 0.12, "fwd_bwd_s": 4.10, "optim_s": 0.28, "step_compute_s": 4.5},
    )
    cb.on_train_begin(state)
    cb.on_step_end(state, loss=1.25, loss_dict={}, grad_norm=2.5)
    cb.on_train_end(state)

    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["memory_saving"]["torch_compile"] is True
    assert manifest["memory_saving"]["optimizer_state_offload"] is True

    rec = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8").strip())
    assert rec["memory"]["step_peak_allocated_gb"] == pytest.approx(20.0)
    assert rec["memory"]["rank_min_peak_allocated_gb"] == pytest.approx(20.0)
    assert rec["memory"]["step_peak_reserved_gb"] == pytest.approx(24.0)
    assert rec["memory"]["active_allocated_gb"] == pytest.approx(16.0)
    assert rec["memory"]["vram_total_gb"] == pytest.approx(96.0)
    assert rec["memory"]["headroom_gb"] == pytest.approx(72.0)
    assert rec["memory"]["step_alloc_retries"] == 2
    assert rec["timing"]["max_rank_step_s"] == pytest.approx(4.5)
    assert rec["timing"]["min_rank_step_s"] == pytest.approx(4.5)
    assert rec["timing"]["straggler_ratio"] == pytest.approx(1.0)
    assert rec["timing"]["max_rank_data_wait_s"] == pytest.approx(0.12)
    assert rec["throughput"]["padding_micro_batches"] == 1
    assert rec["lr_groups"] == {"lr_group_0": pytest.approx(1e-4), "lr_group_1": pytest.approx(2e-5)}


def test_adaptive_robust_spike_detector_h20_baseline_and_negative_rl_losses():
    # Exact 10-step 4x H20 Qwen3-8B baseline grad_norm sequence: Step 5 (34.95) must be the ONLY spike.
    gn_detector = metrics_cb_module.AdaptiveRobustSpikeDetector(mode="log")
    h20_grad_norms = [6.05, 11.48, 20.09, 5.46, 34.95, 7.15, 4.34, 1.93, 1.78, 1.69]
    flagged_steps = []
    for step, gn in enumerate(h20_grad_norms, start=1):
        is_spike, _ = gn_detector.update(step, gn)
        if is_spike:
            flagged_steps.append(step)
    assert flagged_steps == [5]

    # Non-finite input must NOT wipe detector history, and Winsorization prevents a 1000x spike from blinding step+1.
    det2 = metrics_cb_module.AdaptiveRobustSpikeDetector(mode="log")
    for s in range(1, 6):
        assert det2.update(s, 1.0)[0] is False
    assert det2.update(6, float("nan")) == (False, None)
    assert det2.update(7, 1000.0)[0] is True
    assert det2.update(8, 20.0)[0] is True
    # 3+ consecutive spikes escape Winsorization so genuine regime shifts adapt instead of locking forever.
    assert det2.update(9, 20.0)[0] is True
    for s in range(10, 18):
        det2.update(s, 20.0)
    assert det2.update(18, 20.0)[0] is False

    # Loss detector (linear_rel): handles negative RL losses, catches upward jumps, ignores downward convergence.
    rl_det = metrics_cb_module.AdaptiveRobustSpikeDetector(mode="linear_rel")
    for step, loss_val in enumerate([-2.0, -2.1, -1.9, -2.05], start=1):
        assert rl_det.update(step, loss_val)[0] is False
    assert rl_det.update(5, -0.5)[0] is True  # Upward jump (+75% of |median|) -> spike
    assert rl_det.update(6, -5.0)[0] is False  # Downward drop (improving RL loss) -> never a spike

    # Positive baseline_after loss trajectory -> zero false positives.
    pos_det = metrics_cb_module.AdaptiveRobustSpikeDetector(mode="linear_rel")
    h20_losses = [1.223, 1.458, 1.814, 1.494, 1.459, 1.326, 1.234, 1.256, 1.311, 1.107]
    assert [s for s, lv in enumerate(h20_losses, start=1) if pos_det.update(s, lv)[0]] == []


def test_git_provenance_dirty_sha1_and_env_secret_redaction(tmp_path):
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)

    git("init")
    git("config", "user.email", "ci@example.com")
    git("config", "user.name", "CI")
    (repo / "tracked.py").write_text("x = 1\n", encoding="utf-8")
    git("add", "tracked.py")
    git("commit", "-m", "initial")

    clean_prov = metrics_cb_module._detect_git_provenance(repo_root=repo)
    assert clean_prov["git_commit"] is not None and len(clean_prov["git_commit"]) == 40
    assert clean_prov["git_dirty"] is False
    assert clean_prov["git_dirty_count"] == 0
    assert clean_prov["git_dirty_files"] == []
    assert clean_prov["git_diff_sha1"] is None

    # Dirty tracked file + new untracked source file
    (repo / "tracked.py").write_text("x = 2\n", encoding="utf-8")
    (repo / "new_kernel.py").write_text("def k(): return 1\n", encoding="utf-8")
    dirty1 = metrics_cb_module._detect_git_provenance(repo_root=repo)
    assert dirty1["git_dirty"] is True
    assert dirty1["git_dirty_count"] == 2
    assert set(dirty1["git_dirty_files"]) == {"tracked.py", "new_kernel.py"}
    assert dirty1["git_diff_sha1"] is not None and len(dirty1["git_diff_sha1"]) == 12

    # Changing untracked file content produces a distinct diff SHA-1
    (repo / "new_kernel.py").write_text("def k(): return 2\n", encoding="utf-8")
    dirty2 = metrics_cb_module._detect_git_provenance(repo_root=repo)
    assert dirty2["git_diff_sha1"] != dirty1["git_diff_sha1"]

    # Env snapshot keeps allowlisted perf/allocator keys and strips all credential-like names
    env_snap = metrics_cb_module._collect_env_snapshot(
        {
            "PYTORCH_ALLOC_CONF": "expandable_segments:True",
            "NCCL_DEBUG": "WARN",
            "VEOMNI_CUSTOM_FLAG": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "VEOMNI_API_TOKEN": "super-secret-tok",
            "VEOMNI_SECRET_KEY": "dont-log-me",
            "TRITON_CACHE_PASSWORD": "pw",
            "NCCL_AUTH_COOKIE": "cookie",
            "VEOMNI_WEBHOOK_URL": "https://hooks.example.com/abc",
            "UNRELATED_VAR": "ignored",
        }
    )
    assert env_snap == {
        "NCCL_DEBUG": "WARN",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "TOKENIZERS_PARALLELISM": "false",
        "VEOMNI_CUSTOM_FLAG": "1",
    }


def test_profiler_straddle_leak_exclusion_and_enriched_summary_blocks(tmp_path):
    output_dir = str(tmp_path / "enriched_run")
    trainer = _build_mock_trainer(output_dir=output_dir, warmup_steps=3)
    trainer.args.train.empty_cache_steps = 9
    trainer.args.train.profile = SimpleNamespace(enable=True, start_step=5, end_step=7)
    trainer.args.model.optimizer = SimpleNamespace(max_grad_norm=1.0)
    trainer.state.startup_timing = {
        "dist_setup_s": 1.2,
        "model_build_s": 5.4,
        "dataloader_init_s": 0.3,
        "ckpt_load_s": 0.0,
    }

    cb = MetricsLogCallback(trainer)
    cb.on_train_begin(trainer.state)

    manifest = json.loads((tmp_path / "enriched_run" / "run_manifest.json").read_text(encoding="utf-8"))
    assert "git_dirty" in manifest and "allocator" in manifest and "env" in manifest
    assert manifest["startup_timing"]["model_build_s"] == pytest.approx(5.4)

    # Mirror the exact baseline_after pattern:
    # Steps 1-3 warmup; Step 4 steady; Steps 5-7 profiler_active (big +0.384 GiB RSS & +0.50 GiB non_pytorch jump);
    # Steps 8-10 steady (flat: +0.00001 GiB RSS, +0.0005 GiB/step non_pytorch).
    h20_gn = [6.05, 11.48, 20.09, 5.46, 34.95, 7.15, 4.34, 1.93, 1.78, 1.69]
    rss_seq = [2.122, 2.124, 2.126, 2.1333, 2.158, 2.516, 2.5169, 2.516930, 2.516933, 2.516941]
    non_pt_seq = [3.00, 3.05, 3.08, 3.10, 3.30, 3.55, 3.60, 3.6000, 3.6005, 3.6010]

    for idx in range(10):
        step = idx + 1
        prof = 5 <= step <= 7
        trainer.state = TrainerState(
            global_step=step,
            epoch=0,
            step_timing={
                "data_wait_s": 0.01,
                "fwd_bwd_s": 4.40,
                "optim_s": 0.25,
                "step_compute_s": 4.66 + 0.02 * (idx % 3),
                "profiler_active": 1.0 if prof else 0.0,
            },
        )
        trainer.step_train_metrics = {
            "training/total_loss": 1.5 - 0.03 * idx,
            "training/grad_norm": h20_gn[idx],
            "training/lr": 1e-4,
        }
        trainer.step_env_metrics = {
            "training/step_time(s)": 4.66 + 0.02 * (idx % 3),
            "training/mfu(%)": 54.5,
            "training/tflops_per_gpu": 81.0,
            "consume_tokens(M)": 0.032 * step,
            "max_memory_allocated(GB)": 39.15,
            "max_memory_reserved(GB)": 48.37,
            "memory/step_peak_allocated(GB)": 39.15,
            "memory/step_peak_reserved(GB)": 48.37,
            "memory/vram_total(GB)": 95.0,
            "memory/device_used(GB)": 48.37 + non_pt_seq[idx],
            "memory/peak_device_used(GB)": 48.37 + non_pt_seq[idx],
            "memory/non_pytorch(GB)": non_pt_seq[idx],
            "memory/inactive_split_peak(GB)": 0.25,
            "memory/step_device_allocs": 4 if step == 9 else 1,  # step 9 is empty_cache_steps -> excluded!
            "memory/step_device_frees": 4 if step == 9 else 0,
            "memory/step_ooms": 0,
            "memory/proc_rss(GB)": rss_seq[idx],
            "cpu_used_memory(GB)": 48.0,
            "cpu_available_memory(GB)": 900.0,
            "cpu_memory_usage(%)": 5.1,
            "compile/triton_compiles_delta": 2 if step == 1 else 0,
            "compile/triton_cache_hits_delta": 1 if step == 8 else 0,
            "compile/triton_loads_delta": 1 if step == 8 else 0,
            "compile/triton_load_ms": 3.5 if step == 8 else 0.0,
            "timing/max_rank_step_time(s)": 4.70,
            "timing/min_rank_step_time(s)": 4.65,
            "timing/mean_rank_step_time(s)": 4.68,
            "timing/straggler_ratio": 1.0108,
            "timing/straggler_imbalance_ratio": 1.0043,
            "multimodal/vision_tokens_sum": 1024.0,
            "multimodal/vision_tokens_max_over_mean": 1.15,
            "multimodal/flops_max_over_mean": 1.08,
            "tokens/max_over_mean": 1.04,
            "tokens/seqlen_sq_max_over_mean": 1.22,
        }
        cb.on_step_end(trainer.state, loss=1.5 - 0.03 * idx, grad_norm=h20_gn[idx])

    cb.on_train_end(trainer.state)

    records = [
        json.loads(line)
        for line in (tmp_path / "enriched_run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert records[4]["grad_norm_spike"] is True
    assert records[0]["grad_clipped"] is True
    assert records[7]["compile"]["triton_cache_hits_delta"] == 1
    assert records[7]["timing"]["straggler_imbalance_ratio"] == pytest.approx(1.0043)
    assert records[7]["multimodal"]["vision_tokens_max_over_mean"] == pytest.approx(1.15)
    assert records[7]["multimodal"]["seqlen_sq_max_over_mean"] == pytest.approx(1.22)

    summary = json.loads((tmp_path / "enriched_run" / "run_summary.json").read_text(encoding="utf-8"))
    assert "p95" in summary["steady_state"]["step_time_s"]
    assert summary["steady_state"]["grad_norm"]["max"] == pytest.approx(5.46)

    # Clean steady pairs are ONLY (8, 9) and (9, 10); (4, 8) straddles profiler steps 5..7 and MUST be excluded!
    assert summary["outside_allocator_leak_mb_per_step"] == pytest.approx(0.0005 * 1024.0, abs=1e-3)
    assert summary["vram"]["outside_allocator_leak_mb_per_step"] == pytest.approx(0.512, abs=1e-3)
    assert summary["host_rss_growth_gb"] == pytest.approx(2.516941 - 2.516930, abs=1e-6)
    assert summary["host_memory"]["proc_rss_growth_gb"] == pytest.approx(2.516941 - 2.516930, abs=1e-6)
    assert summary["host_memory"]["system_used_max_pct"] == pytest.approx(5.1)

    # Step 9 is empty_cache_steps -> steady_device_allocs_total sums only steps 4, 8, 10 => 3 (not 7!)
    assert summary["steady_device_allocs_total"] == 3
    assert summary["steady_triton_compiles_total"] == 0
    assert summary["steady_triton_cache_hits_total"] == 1
    assert summary["stability"]["grad_clip_steps"] == 10
    assert summary["stability"]["grad_clip_rate"] == pytest.approx(1.0)
    assert summary["stability"]["grad_norm_spike_steps"] == [5]
    assert summary["stability"]["loss_spike_count"] == 0
    assert summary["startup_timing"]["first_step_warmup_s"] is not None
    assert summary["startup_timing"]["total_time_to_first_step_s"] >= 6.9


def test_grad_clipped_omni_override_and_offline_embedding_exclusion(tmp_path):
    # Case 1: OmniModelRuntime explicit per-module last_grad_clipped overrides naive global norm check
    out_omni = str(tmp_path / "omni_clip")
    trainer = _build_mock_trainer(output_dir=out_omni, warmup_steps=0)
    trainer.args.train.profile = SimpleNamespace(enable=False, start_step=0, end_step=-1)
    trainer.args.model.optimizer = SimpleNamespace(max_grad_norm=1.0)
    trainer.model.last_grad_clipped = False  # Neither module clipped even though combined norm 1.13 > 1.0
    cb = MetricsLogCallback(trainer)
    cb.on_train_begin(trainer.state)
    trainer.state = TrainerState(global_step=1)
    trainer.step_train_metrics = {"training/total_loss": 1.0, "training/grad_norm": 1.13, "training/lr": 1e-4}
    cb.on_step_end(trainer.state, loss=1.0, grad_norm=1.13)

    trainer.model.last_grad_clipped = True  # Vision module clipped at 0.5 even though combined norm 0.67 < 1.0
    trainer.state = TrainerState(global_step=2)
    trainer.step_train_metrics = {"training/total_loss": 1.0, "training/grad_norm": 0.67, "training/lr": 1e-4}
    cb.on_step_end(trainer.state, loss=1.0, grad_norm=0.67)
    cb.on_train_end(trainer.state)

    recs = [
        json.loads(ln) for ln in (tmp_path / "omni_clip" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert recs[0]["grad_clipped"] is False
    assert recs[1]["grad_clipped"] is True

    # Case 2: offline_embedding ignores synthetic 0.0 grad_norm & loss
    out_off = str(tmp_path / "offline_emb")
    tr_off = _build_mock_trainer(output_dir=out_off, warmup_steps=0)
    tr_off.args.train.profile = SimpleNamespace(enable=False, start_step=0, end_step=-1)
    tr_off.args.train.training_task = "offline_embedding"
    tr_off.args.model.optimizer = SimpleNamespace(max_grad_norm=1.0)
    cb_off = MetricsLogCallback(tr_off)
    cb_off.on_train_begin(tr_off.state)
    for s in (1, 2):
        tr_off.state = TrainerState(global_step=s)
        tr_off.step_train_metrics = {"training/total_loss": 0.0, "training/grad_norm": 0.0, "training/lr": 0.0}
        cb_off.on_step_end(tr_off.state, loss=0.0, grad_norm=0.0)
    cb_off.on_train_end(tr_off.state)
    summary_off = json.loads((tmp_path / "offline_emb" / "run_summary.json").read_text(encoding="utf-8"))
    assert summary_off["stability"]["grad_clip_rate"] is None
    assert summary_off["steady_state"]["grad_norm"] is None


def test_diagnostic_interval_adam_underflow_dtensor_swap_adamw_and_nested_multi_optimizer(tmp_path, monkeypatch):
    """Verify placement deduplication (DTensor/HSDP/EP-LoRA/extra_parallel_only), SwapAdamW, and nested MultiOptimizer."""
    from torch.distributed.tensor import Replicate, Shard

    import veomni.models.model_runtime as model_runtime_module

    # 1. Placement deduplication unit checks (HSDP [Replicate, Shard], EP replicated LoRA, and extra_parallel_only)
    class _StubMesh:
        def __init__(self, ranks: list[int]) -> None:
            self._ranks = ranks
            self.ndim = len(ranks)

        def get_local_rank(self, dim: int) -> int:
            return self._ranks[dim]

    class _StubDTensor:
        def __init__(self, local: torch.Tensor, placements, mesh) -> None:
            self._local = local
            self.placements = placements
            self.device_mesh = mesh
            self.is_meta = False
            self.requires_grad = True

    monkeypatch.setattr(model_runtime_module, "DTensor", _StubDTensor)
    ps_ep1 = SimpleNamespace(
        extra_parallel_sizes={"ep": 2}, extra_parallel_rank=lambda name: 1, dp_enabled=True, dp_rank=0
    )
    hsdp_owner = _StubDTensor(torch.ones(4), [Replicate(), Shard(0)], _StubMesh([0, 1]))
    hsdp_dup = _StubDTensor(torch.ones(4), [Replicate(), Shard(0)], _StubMesh([1, 0]))
    assert metrics_cb_module._rank_owns_unique_shard(hsdp_owner, None, ps_ep1) is True
    assert metrics_cb_module._rank_owns_unique_shard(hsdp_dup, None, ps_ep1) is False

    lora_owner_model = SimpleNamespace(_ep_replicated_lora_param_ids={id(hsdp_owner)})
    assert metrics_cb_module._rank_owns_unique_shard(hsdp_owner, lora_owner_model, ps_ep1) is False
    ps_ep0 = SimpleNamespace(
        extra_parallel_sizes={"ep": 2}, extra_parallel_rank=lambda name: 0, dp_enabled=True, dp_rank=0
    )
    assert metrics_cb_module._rank_owns_unique_shard(hsdp_owner, lora_owner_model, ps_ep0) is True

    # Under extra_parallel_only=True, all ep_size shards (dp_rank=0..3) own unique shards; only replica axes deduplicate.
    ep_only_param = nn.Parameter(torch.ones(4))
    ep_only_param.spec_info = SimpleNamespace(placement=Shard(0), para_fsdp_mesh=_StubMesh([0, 2]))
    ps_ep_only = SimpleNamespace(
        extra_parallel_sizes={"ep": 4}, dp_enabled=True, dp_rank=2, dp_replicate_enabled=False
    )
    assert metrics_cb_module._rank_owns_unique_shard(ep_only_param, None, ps_ep_only) is True
    ep_only_param.spec_info = SimpleNamespace(placement=Shard(0), para_fsdp_mesh=_StubMesh([1, 2]))
    assert metrics_cb_module._rank_owns_unique_shard(ep_only_param, None, ps_ep_only) is False
    monkeypatch.setattr(model_runtime_module, "DTensor", metrics_cb_module._DTensor)

    # 2. Full MetricsLogCallback diagnostic_interval=2 with SwapAdamW._host_states + nested MultiOptimizer
    class _MultiModalToy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = nn.Module()
            self.visual.weight = nn.Parameter(torch.full((4,), 2.0))
            self.merger = nn.Module()
            self.merger.weight = nn.Parameter(torch.full((4,), 3.0))
            self.language_model = nn.Module()
            self.language_model.weight = nn.Parameter(torch.full((4,), 4.0))

    mm_model = _MultiModalToy()

    # Leaf opt A: SwapAdamW-style host offload (zero-byte placeholder in .state, live moments in ._host_states)
    zero_shell_m = torch.empty(4)
    zero_shell_m.untyped_storage().resize_(0)
    zero_shell_v = torch.empty(4)
    zero_shell_v.untyped_storage().resize_(0)

    # For visual.weight (4 elements, eps=1e-8):
    # - 2 elements have v=0 -> sqrt(v)=0 < eps (underflow_cnt += 2), m=0 -> ratio=0
    # - 1 element has m=20.0, v=1.0 -> |ratio| = 20/(1+1e-8) > 10 (extreme_cnt += 1)
    # - 1 element has m=1.0, v=1.0 -> |ratio| ~= 1.0
    swap_opt = SimpleNamespace(
        state_offload=True,
        param_groups=[{"params": [mm_model.visual.weight], "eps": 1e-8}],
        state={mm_model.visual.weight: {"exp_avg": zero_shell_m, "exp_avg_sq": zero_shell_v}},
        _host_states={
            mm_model.visual.weight: {
                "exp_avg": torch.tensor([0.0, 0.0, 20.0, 1.0]),
                "exp_avg_sq": torch.tensor([0.0, 0.0, 1.0, 1.0]),
            }
        },
    )

    # Leaf opt B: standard AdamW state for merger + language_model (8 elements, all healthy ratio=0.5, no underflow)
    std_opt = SimpleNamespace(
        param_groups=[{"params": [mm_model.merger.weight, mm_model.language_model.weight], "eps": 1e-8}],
        state={
            mm_model.merger.weight: {
                "exp_avg": torch.full((4,), 0.5),
                "exp_avg_sq": torch.ones(4),
            },
            mm_model.language_model.weight: {
                "exp_avg": torch.full((4,), -0.5),
                "exp_avg_sq": torch.ones(4),
            },
        },
    )

    # Nested MultiOptimizer: outer Omni-style `.optimizers` wrapping inner veomni `.optimizers_dict`
    inner_multi = SimpleNamespace(optimizers_dict={"swap_part": swap_opt, "std_part": std_opt})
    outer_multi = SimpleNamespace(optimizers={"root": inner_multi})

    output_dir = str(tmp_path / "diag_run")
    trainer = _build_mock_trainer(output_dir=output_dir, warmup_steps=0)
    trainer.args.train.profile = SimpleNamespace(enable=False, start_step=0, end_step=-1)
    trainer.args.train.metrics = MetricsConfig(enable=True, steady_warmup_steps=0, diagnostic_interval=2)
    trainer.model = SimpleNamespace(
        model=mm_model,
        model_config=SimpleNamespace(model_type="qwen3_vl"),
        optimizer=outer_multi,
        parallel_state=SimpleNamespace(extra_parallel_sizes={"emb": 2}, dp_enabled=False, dp_rank=0),
        _capture_modality_grads_next=False,
        last_modality_grad_sq=None,
    )

    cb = MetricsLogCallback(trainer)
    cb.on_train_begin(trainer.state)

    # Step 1: trainers increment global_step BEFORE on_step_begin -> should NOT arm on step 1
    trainer.state = TrainerState(global_step=1)
    cb.on_step_begin(trainer.state)
    assert trainer.model._capture_modality_grads_next is False
    trainer.step_train_metrics = {"training/total_loss": 1.2, "training/grad_norm": 1.0, "training/lr": 1e-4}
    cb.on_step_end(trainer.state, loss=1.2, grad_norm=1.0)

    # Step 2: on_step_begin arms _capture_modality_grads_next -> runtime populates last_modality_grad_sq
    trainer.state = TrainerState(global_step=2)
    cb.on_step_begin(trainer.state)
    assert trainer.model._capture_modality_grads_next is True
    trainer.model.last_modality_grad_sq = {
        "vision": torch.tensor(9.0, dtype=torch.float64),
        "connector": torch.tensor(4.0, dtype=torch.float64),
        "language": torch.tensor(16.0, dtype=torch.float64),
    }
    cb.on_step_end(trainer.state, loss=1.1, grad_norm=1.0)
    cb.on_train_end(trainer.state)

    recs = [
        json.loads(ln) for ln in (tmp_path / "diag_run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert "diagnostics" not in recs[0]
    diag = recs[1]["diagnostics"]
    # Total 12 elements: 2 underflow => 2/12; 1 extreme (|ratio|=20 > 10)
    assert diag["adam_underflow_ratio"] == pytest.approx(2.0 / 12.0)
    assert diag["adam_extreme_ratio_count"] == 1
    assert diag["adam_max_update_ratio"] == pytest.approx(20.0, rel=1e-5)
    assert diag["modality_weight_rms"]["vision"] == pytest.approx(2.0)
    assert diag["modality_weight_rms"]["connector"] == pytest.approx(3.0)
    assert diag["modality_weight_rms"]["language"] == pytest.approx(4.0)
    assert diag["modality_grad_norm"] == {
        "vision": pytest.approx(3.0),
        "connector": pytest.approx(2.0),
        "language": pytest.approx(4.0),
    }

    summary = json.loads((tmp_path / "diag_run" / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["stability"]["adam_underflow_ratio_last"] == pytest.approx(2.0 / 12.0)
    assert summary["stability"]["adam_extreme_ratio_count_max"] == 1
    assert summary["stability"]["adam_max_update_ratio_max"] == pytest.approx(20.0, rel=1e-5)


def test_local_device_memory_snapshot_enriched_fields(monkeypatch):
    fake_dev = SimpleNamespace(
        is_available=lambda: True,
        memory_allocated=lambda: 10 * 1024**3,
        memory_reserved=lambda: 12 * 1024**3,
        max_memory_allocated=lambda: 11 * 1024**3,
        mem_get_info=lambda: (80 * 1024**3, 96 * 1024**3),
        memory_stats=lambda: {
            "num_alloc_retries": 3,
            "inactive_split_bytes.all.current": 512 * 1024**2,
            "inactive_split_bytes.all.peak": 1 * 1024**3,
            "reserved_bytes.large_pool.current": 10 * 1024**3,
            "reserved_bytes.small_pool.current": 2 * 1024**3,
            "num_ooms": 1,
        },
    )
    monkeypatch.setattr(metrics_cb_module, "get_device_type", lambda: "accelerator")
    monkeypatch.setattr(metrics_cb_module, "get_torch_device", lambda: fake_dev)

    snap = metrics_cb_module._collect_local_device_memory_snapshot()
    assert snap["device_used_gb"] == pytest.approx(16.0)
    assert snap["driver_free_gb"] == pytest.approx(80.0)
    assert snap["non_pytorch_gb"] == pytest.approx(4.0)
    assert snap["inactive_split_peak_gb"] == pytest.approx(1.0)
    assert snap["large_pool_reserved_gb"] == pytest.approx(10.0)
    assert snap["small_pool_reserved_gb"] == pytest.approx(2.0)
    assert snap["num_ooms"] == 1
    assert isinstance(snap["allocator_conf"], dict)


def test_metrics_callback_diagnostics_hccl_avoids_float64_and_preserves_int64_counts(tmp_path, monkeypatch):
    import math

    param = nn.Parameter(torch.full((4,), 2.0, dtype=torch.float32))
    model = nn.Module()
    model.register_parameter("weight", param)
    opt = SimpleNamespace(
        param_groups=[{"eps": 1e-8, "params": [param]}],
        state={
            param: {
                "exp_avg": torch.tensor([1e-9, 20.0, 1.0, 2.0], dtype=torch.float32),
                "exp_avg_sq": torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=torch.float32),
            }
        },
    )
    trainer = _build_mock_trainer(output_dir=str(tmp_path / "hccl_diag"), warmup_steps=0)
    trainer.args.train.metrics = MetricsConfig(enable=True, steady_warmup_steps=0, diagnostic_interval=1)
    trainer.model = SimpleNamespace(
        model=model,
        model_config=SimpleNamespace(model_type="qwen3"),
        optimizer=opt,
        parallel_state=SimpleNamespace(dp_enabled=False, dp_rank=0),
        _capture_modality_grads_next=False,
        last_modality_grad_sq={"language": torch.tensor(12.25, dtype=torch.float64)},
    )

    seen_dtypes: list[torch.dtype] = []

    def fake_all_reduce(tensor, op=None, group=None):
        seen_dtypes.append(tensor.dtype)
        if tensor.dtype == torch.int64:
            # Simulate large peer rank counts (> 2^24) to verify exact int64 reduction.
            tensor[0] += 1 << 26
        elif op == metrics_cb_module.dist.ReduceOp.SUM:
            tensor.mul_(2.0)

    monkeypatch.setattr(metrics_cb_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(metrics_cb_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(metrics_cb_module.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(metrics_cb_module.dist, "get_backend", lambda: "hccl")
    monkeypatch.setattr(metrics_cb_module, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(metrics_cb_module.dist, "all_reduce", fake_all_reduce)

    cb = MetricsLogCallback(trainer)
    diag = cb._collect_optimizer_and_modality_diagnostics()
    assert torch.float64 not in seen_dtypes
    assert torch.int64 in seen_dtypes
    assert torch.float32 in seen_dtypes
    # Exact int64 count: 4 + (1 << 26), underflow count = 1.
    assert diag["adam_underflow_ratio"] == pytest.approx(1.0 / (4 + (1 << 26)), rel=1e-12)
    assert diag["adam_extreme_ratio_count"] == 1
    assert diag["modality_grad_norm"]["language"] == pytest.approx(math.sqrt(24.5), rel=1e-6)


def test_metrics_callback_attempt_isolation_resume_dedup_and_io_resilience(tmp_path):
    run_dir = tmp_path / "attempt_run"
    trainer = _build_mock_trainer(output_dir=str(run_dir), warmup_steps=0)
    cb1 = MetricsLogCallback(trainer)
    cb1.on_train_begin(TrainerState(global_step=0))
    for s in (1, 2, 3):
        trainer.step_train_metrics = {
            "training/total_loss": 2.0 - 0.1 * s,
            "training/grad_norm": 1.0,
            "training/lr": 1e-4,
        }
        cb1.on_step_end(TrainerState(global_step=s), loss=2.0 - 0.1 * s, grad_norm=1.0)
    cb1.on_train_end(TrainerState(global_step=3))

    manifest1 = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    summary1 = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert manifest1["attempt_id"] == summary1["attempt_id"]
    assert summary1["artifacts_incomplete"] is False

    # Fresh rerun into the same directory invalidates stale run_summary.json and truncates metrics.jsonl.
    cb2 = MetricsLogCallback(trainer)
    cb2.on_train_begin(TrainerState(global_step=0))
    assert not (run_dir / "run_summary.json").exists()
    manifest2 = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest2["attempt_id"] != manifest1["attempt_id"]
    for s in (1, 2, 3):
        cb2.on_step_end(TrainerState(global_step=s), loss=1.5 - 0.1 * s, grad_norm=1.0)
    cb2.on_train_end(TrainerState(global_step=3))
    recs2 = [json.loads(ln) for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in recs2] == [1, 2, 3]
    assert all(r["attempt_id"] == manifest2["attempt_id"] for r in recs2)

    # Resume from step 2 retains steps <= 2 and replaces step 3 without duplicating step 3.
    cb3 = MetricsLogCallback(trainer)
    cb3.on_train_begin(TrainerState(global_step=2))
    trainer.step_train_metrics = {"training/total_loss": 1.11, "training/grad_norm": 0.9, "training/lr": 1e-4}
    cb3.on_step_end(TrainerState(global_step=3), loss=1.11, grad_norm=0.9)
    cb3.on_train_end(TrainerState(global_step=3))
    recs3 = [json.loads(ln) for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in recs3] == [1, 2, 3]
    assert recs3[-1]["loss"] == pytest.approx(1.11)

    # I/O failure (metrics.jsonl is a directory) must not crash training and marks artifacts_incomplete.
    broken_dir = tmp_path / "broken_io"
    (broken_dir / "metrics.jsonl").mkdir(parents=True)
    trainer_broken = _build_mock_trainer(output_dir=str(broken_dir), warmup_steps=0)
    cb_broken = MetricsLogCallback(trainer_broken)
    cb_broken.on_train_begin(TrainerState(global_step=0))
    cb_broken.on_step_end(TrainerState(global_step=1), loss=1.0, grad_norm=0.5)
    cb_broken.on_train_end(TrainerState(global_step=1))
    broken_summary = json.loads((broken_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert broken_summary["artifacts_incomplete"] is True
