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
from veomni.arguments.arguments_types import MetricsConfig, OffloadConfig, TrainingArguments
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

    omni_train_args = OmniTrainingArguments()
    assert omni_train_args.metrics.enable is True
    assert omni_train_args.metrics.steady_warmup_steps == 3
    assert omni_train_args.metrics.sync_steady_window is False

    with pytest.raises(ValueError, match="steady_warmup_steps"):
        MetricsConfig(steady_warmup_steps=-1)


def test_metrics_log_callback_end_to_end_lifecycle(tmp_path, monkeypatch):
    output_dir = str(tmp_path / "telemetry")
    trainer = _build_mock_trainer(output_dir=output_dir, warmup_steps=2)
    cb = MetricsLogCallback(trainer)

    fake_frames = {"ok": 10}
    monkeypatch.setattr(metrics_cb_module, "_read_dynamo_frames_ok", lambda: fake_frames["ok"])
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
            curr_step=step - 1,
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
            "vram_total_gb": 80.0,
            "num_alloc_retries": monotonic_retries[idx],
            "straggler_ratio": strag,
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
    trainer.state = TrainerState(global_step=17, epoch=1, curr_step=5, phase="fwd_bwd")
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
        compute_metrics=lambda current_step, format_only_on=None: (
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
