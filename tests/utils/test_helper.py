import contextlib
import os
import random
import subprocess
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
from transformers import Qwen2Config

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments import DataArguments, ModelArguments, TrainingArguments, VeOmniArguments, parse_args
from veomni.distributed.parallel_state import _init_parallel_state
from veomni.lora import VeOmniLoraConfig
from veomni.utils import helper
from veomni.utils.device import (
    get_device_rng_state,
    get_device_type,
    get_dist_comm_backend,
    get_torch_device,
    set_device_rng_state,
)


logger = helper.create_logger(__name__)


def test_compute_gemma3_image_seqlens_from_pixel_values():
    config = SimpleNamespace(model_type="gemma3", vision_config=SimpleNamespace(patch_size=14))
    micro_batch = {"pixel_values": torch.empty(2, 3, 896, 896)}

    assert helper._compute_image_seqlens(micro_batch, config) == [4096, 4096]


def test_compute_image_seqlens_prefers_grid_metadata():
    config = SimpleNamespace(model_type="gemma3", vision_config=SimpleNamespace(patch_size=14))
    micro_batch = {
        "image_grid_thw": torch.tensor([[1, 12, 10], [2, 8, 8]]),
        "pixel_values": torch.empty(2, 3, 896, 896),
    }

    assert helper._compute_image_seqlens(micro_batch, config) == [120, 64, 64]


def test_environ_meter_passes_supported_lora_config(monkeypatch):
    calls = []

    class FakeFlopsCounter:
        supports_lora = True

        def __init__(self, config):
            self.config = config

        def estimate_flops(self, batch_seqlens, delta_time, **kwargs):
            calls.append((batch_seqlens, delta_time, kwargs))
            return 1.0, 2.0

    fake_device = SimpleNamespace(
        max_memory_allocated=lambda: 0,
        max_memory_reserved=lambda: 0,
        memory_stats=lambda: {"num_alloc_retries": 0},
    )
    fake_memory = SimpleNamespace(used=0, available=0, percent=0)
    monkeypatch.setattr(helper, "VeomniFlopsCounter", FakeFlopsCounter)
    monkeypatch.setattr(helper.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(helper, "all_reduce", lambda values, **kwargs: values)
    monkeypatch.setattr(helper, "get_torch_device", lambda: fake_device)
    monkeypatch.setattr(helper.psutil, "virtual_memory", lambda: fake_memory)

    meter = helper.EnvironMeter(
        config=SimpleNamespace(model_type="qwen3"),
        global_batch_size=1,
        empty_cache_steps=0,
        parallel_state=SimpleNamespace(dp_group=None),
    )
    meter.batch_seqlens = [12, 5]
    meter.images_seqlens = [16]
    lora_config = VeOmniLoraConfig(r=8, target_modules=["q_proj"])

    meter.step(
        delta_time=0.5,
        global_step=1,
        lora_config=lora_config,
        freeze_vit=True,
    )

    assert calls == [
        (
            [12, 5],
            0.5,
            {
                "images_seqlens": [16],
                "lora_config": lora_config,
                "freeze_vit": True,
            },
        )
    ]

    calls.clear()
    meter.supports_lora_flops = False
    meter.batch_seqlens = [7]
    with patch("veomni.utils.helper.logger.warning_rank0") as warning:
        metrics = meter.step(delta_time=0.25, global_step=2, lora_config=lora_config, freeze_vit=True)

        meter.batch_seqlens = [8]
        meter.step(delta_time=0.25, global_step=3, lora_config=lora_config)

    assert calls == [([7], 0.25, {}), ([8], 0.25, {})]
    assert metrics["flops_achieved(T)"] == 0
    assert metrics["mfu"] == 0
    warning.assert_called_once()


@dataclass
class Arguments(VeOmniArguments):
    model: "ModelArguments" = field(default_factory=ModelArguments)
    data: "DataArguments" = field(default_factory=DataArguments)
    train: "TrainingArguments" = field(default_factory=TrainingArguments)


def run_environ_meter(args):
    world_size = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    get_torch_device().set_device(f"{get_device_type()}:{args.train.local_rank}")
    dist.init_process_group(backend=get_dist_comm_backend(), world_size=world_size, rank=rank)

    config = Qwen2Config()
    extra_parallel_names, extra_parallel_sizes, extra_parallel_placement_innermost = (
        args.model.accelerator.resolved_extra_parallel
    )
    _init_parallel_state(
        dp_size=args.model.accelerator.dp_size,
        dp_replicate_size=args.model.accelerator.dp_replicate_size,
        dp_shard_size=args.model.accelerator.dp_shard_size,
        tp_size=args.model.accelerator.tp_size,
        pp_size=args.model.accelerator.pp_size,
        cp_size=args.model.accelerator.cp_size,
        ulysses_size=args.model.accelerator.ulysses_size,
        extra_parallel_sizes=extra_parallel_sizes,
        extra_parallel_placement_innermost=extra_parallel_placement_innermost,
        extra_parallel_names=extra_parallel_names,
        dp_mode=args.model.accelerator.fsdp_config.fsdp_mode,
        async_enabled=args.model.accelerator.enable_async,
    )

    # Test update()
    micro_batch = {"attention_mask": torch.ones((1, 512), dtype=torch.int64)}

    cu_seqlens = torch.tensor([0, 67, 275, 382, 512])
    seqlens = cu_seqlens.diff()
    position_ids = torch.cat(
        [torch.arange(length, dtype=torch.long, device=cu_seqlens.device) for length in seqlens]
    ).unsqueeze(0)
    micro_batch["cu_seqlens"] = cu_seqlens
    micro_batch["position_ids"] = position_ids

    train_meter = helper.EnvironMeter(
        config=config,
        global_batch_size=args.train.global_batch_size,
    )

    micro_batches = [micro_batch] * 10

    for micro_batch in micro_batches:
        train_meter.add(micro_batch)

    delta_time = 0.1
    train_metrics = train_meter.step(delta_time, global_step=1, step_compute_s=float(rank + 1))
    assert train_metrics["tokens/max_over_mean"] == pytest.approx(1)
    assert train_metrics["tokens/seqlen_sq_max_over_mean"] == pytest.approx(1)
    assert train_metrics["timing/straggler_imbalance_ratio"] == pytest.approx(2 * world_size / (world_size + 1))
    if "memory/peak_device_used(GB)" in train_metrics:
        assert train_metrics["memory/headroom(GB)"] + train_metrics["memory/peak_device_used(GB)"] == pytest.approx(
            train_metrics["memory/vram_total(GB)"]
        )
    print(train_metrics)
    dist.destroy_process_group()


def test_environ_meter():
    nproc = min(8, _usable_devices())
    if nproc < 2:
        pytest.skip("requires at least two usable accelerators for cross-rank telemetry")
    port = 12345 + random.randint(0, 100)

    command = [
        "torchrun",
        f"--nproc_per_node={nproc}",
        f"--master_port={port}",
        "tests/utils/test_helper.py",
        "--model.config_path=test",
        "--data.train_path=tests",
        "--train.checkpoint.output_dir=.tests/cache",
    ]

    result = subprocess.run(command, check=True)
    assert result.returncode == 0


_DETERMINISM_ENV = (
    "PYTHONHASHSEED",
    "CUBLAS_WORKSPACE_CONFIG",
    "NCCL_DETERMINISTIC",
    "FLASH_ATTENTION_DETERMINISTIC",
    "CLOSE_MATMUL_K_SHIFT",
    "VEOMNI_DETERMINISM_STRICT",
)


@contextlib.contextmanager
def save_determinism_state():
    """Snapshot and restore everything ``enable_full_determinism`` touches.

    It writes six environment variables and flips ``torch.use_deterministic_*``
    plus three ``torch.backends.cudnn`` flags. It also reseeds four kinds of RNG
    state -- Python's, NumPy's global one, Torch's CPU one, and *every*
    accelerator device's -- so any of them left behind changes what a later test
    in the same process draws.

    ``monkeypatch`` is not used for the environment because the function under
    test writes ``os.environ`` directly; the snapshot is restored in a
    ``finally`` so a failing assertion cannot leak either.
    """
    env_before = {name: os.environ.get(name) for name in _DETERMINISM_ENV}
    deterministic_before = torch.are_deterministic_algorithms_enabled()
    warn_only_before = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn_before = (
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.enabled,
    )
    py_rng_before = random.getstate()
    np_rng_before = np.random.get_state()
    torch_rng_before = torch.get_rng_state()
    # `enable_full_determinism` calls `manual_seed_all`, so it reseeds *every*
    # device, not just the current one; restoring only the current one would
    # leave the others carrying the seed it planted. The device module comes
    # from `veomni.utils.device` (never a literal accelerator namespace), and
    # the `_all` accessors are probed because `torch.cpu` -- what a CPU-only host
    # resolves to -- exposes neither.
    device_module = get_torch_device()
    get_all = getattr(device_module, "get_rng_state_all", None)
    set_all = getattr(device_module, "set_rng_state_all", None)
    device_rng_before = get_all() if get_all is not None else get_device_rng_state()
    try:
        yield
    finally:
        for name, value in env_before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        torch.use_deterministic_algorithms(deterministic_before, warn_only=warn_only_before)
        (
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.enabled,
        ) = cudnn_before
        random.setstate(py_rng_before)
        np.random.set_state(np_rng_before)
        torch.set_rng_state(torch_rng_before)
        if get_all is not None and set_all is not None and device_rng_before is not None:
            set_all(device_rng_before)
        else:
            set_device_rng_state(device_rng_before)


@pytest.fixture(autouse=True)
def _restore_determinism_state():
    """Apply :func:`save_determinism_state` and reset memory watermarks around every test."""
    helper._reset_memory_meter_state()
    with save_determinism_state():
        try:
            yield
        finally:
            helper._reset_memory_meter_state()


def test_full_determinism_strict_controls_warn_only(monkeypatch):
    """``strict`` is the only mode that reproduces: ``warn_only`` just warns.

    ``are_deterministic_algorithms_enabled()`` is True in *both* modes, so
    asserting it alone passes for an implementation that ignores ``strict``.
    The ``warn_only`` argument is what distinguishes them, and an explicit
    keyword must beat the environment variable.
    """
    calls = []
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda *a, **k: calls.append(k))

    # The environment says one thing, the explicit keyword the other: the keyword wins.
    monkeypatch.setenv("VEOMNI_DETERMINISM_STRICT", "0")
    helper.enable_full_determinism(0, strict=True)
    assert calls[-1]["warn_only"] is False

    monkeypatch.setenv("VEOMNI_DETERMINISM_STRICT", "1")
    helper.enable_full_determinism(0, strict=False)
    assert calls[-1]["warn_only"] is True


def test_full_determinism_strict_from_env(monkeypatch):
    """A launcher can opt in without a config field."""
    calls = []
    # Only this one hook is stubbed: everything else runs for real, and the
    # accelerator seed calls are no-ops without a device. Stubbing them too would
    # put an accelerator-specific reference in this file, which
    # `tests/special_sanity/check_device_api_usage.py` rejects.
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda *a, **k: calls.append(k))

    monkeypatch.setenv("VEOMNI_DETERMINISM_STRICT", "1")
    helper.enable_full_determinism(0)
    assert calls[-1]["warn_only"] is False

    monkeypatch.setenv("VEOMNI_DETERMINISM_STRICT", "0")
    helper.enable_full_determinism(0)
    assert calls[-1]["warn_only"] is True

    monkeypatch.delenv("VEOMNI_DETERMINISM_STRICT")
    helper.enable_full_determinism(0)
    assert calls[-1]["warn_only"] is True


def test_the_flash_adapter_honours_a_callers_deterministic_kwarg():
    """Wan resolves the flag itself and passes it in ``kwargs``.

    The adapter used to add its own ``deterministic=`` beside ``**kwargs``, so
    that call raised ``TypeError: got multiple values for keyword argument``.
    """
    from veomni.ops.kernels.attention.standard.flash import _flash_deterministic

    kwargs = {"deterministic": True, "isSelfAttn": True}
    assert _flash_deterministic(kwargs) is True
    # popped, so the value cannot arrive twice at the kernel call
    assert "deterministic" not in kwargs
    assert kwargs == {"isSelfAttn": True}


def test_the_flash_adapter_reads_the_env_var_leniently(monkeypatch):
    """Transformers compares with ``== "1"``; ``"true"`` is what Ascend sets."""
    from veomni.ops.kernels.attention.standard.flash import _flash_deterministic

    for value, expected in [
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("yes", True),
        ("0", False),
        ("false", False),
        ("no", False),
        ("", False),
    ]:
        monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", value)
        assert _flash_deterministic({}) is expected, value

    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC")
    assert _flash_deterministic({}) is None


def _usable_devices() -> int:
    """How many accelerator devices this process can actually use.

    ``is_available()`` is not enough: a host with a driver too old for the
    installed torch still reports the devices while every allocation fails.
    A one-element tensor is the cheapest way to tell the two apart.

    This runs at collection time, when ``skipif`` evaluates its condition, so it
    puts the current device back before returning -- leaving device 0 selected
    would silently change what every later test in the session allocates on.
    """
    device_module = get_torch_device()
    count = getattr(device_module, "device_count", lambda: 0)()
    if not device_module.is_available() or count < 2:
        return 0
    previous = device_module.current_device()
    try:
        device_module.set_device(0)
        torch.zeros(1, device=torch.device(device_module.current_device()))
    except Exception:  # noqa: BLE001 - any failure means "not usable here"
        return 0
    finally:
        device_module.set_device(previous)
    return count


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="accelerator"))
@pytest.mark.skipif(
    _usable_devices() < 2,
    reason="requires >= 2 usable accelerator devices to observe a per-device reseed",
)
def test_the_fixture_restores_every_device_not_just_the_current_one():
    """``enable_full_determinism`` reseeds all devices; the restore must too.

    ``manual_seed_all`` touches every device, so a restore that snapshots only
    the current one leaves the others carrying the seed the function planted.
    Two devices are needed to see the difference: with one, "all" and "current"
    are the same state.
    """
    device_module = get_torch_device()
    get_all = getattr(device_module, "get_rng_state_all", None)
    set_all = getattr(device_module, "set_rng_state_all", None)
    if get_all is None or set_all is None:
        pytest.skip(f"{device_module.__name__} exposes no all-device RNG accessor")

    # The loop below selects each device in turn; put the caller's back so this
    # test does not change what a later one allocates on.
    previous_device = device_module.current_device()
    count = device_module.device_count()
    try:
        # Seed ONCE, outside the loop: `torch.manual_seed()` seeds every device,
        # so calling it per device would reset the streams of the devices already
        # visited and leave them identical again -- with three or more devices the
        # last call collapses all of them. Different draw counts then separate the
        # streams, which is what makes a single-device restore distinguishable
        # from an all-device one.
        torch.manual_seed(1000)
        for index in range(count):
            device_module.set_device(index)
            for _ in range(index + 1):
                torch.rand(1, device=torch.device(device_module.current_device()))
        before = get_all()
        assert not any(torch.equal(before[i], before[j]) for i in range(count) for j in range(i + 1, count)), (
            "devices hold identical RNG states; the comparison below would be vacuous"
        )

        with save_determinism_state():
            helper.enable_full_determinism(9999)

        after = get_all()
        for index in range(count):
            assert torch.equal(before[index], after[index]), f"device {index} RNG state was not restored"
    finally:
        device_module.set_device(previous_device)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_device_peak_is_paired_before_max_and_shares_compile_reduction(monkeypatch):
    gib = 1024**3
    events = []
    dev = SimpleNamespace(
        max_memory_allocated=lambda: 18 * gib,
        max_memory_reserved=lambda: 24 * gib,
        memory_reserved=lambda: events.append("reserved") or 16 * gib,
        mem_get_info=lambda: events.append("driver") or (62 * gib, 80 * gib),
        memory_stats=lambda: {"inactive_split_bytes.all.peak": gib // 2},
        reset_peak_memory_stats=lambda: events.append("reset"),
    )
    monkeypatch.setattr(helper, "get_torch_device", lambda: dev)

    def reduce(values, op):
        assert op == "max"
        events.append("max")
        assert values[9:14] == (18, 26, 2, 0.25, 0.5)
        # A peer has more outside-allocator memory but a smaller paired peak,
        # and reports a per-step retry delta of 3 while its cumulative retries are 0.
        peer = [*values[:9], 20, 23, 8, 0.1, 0, 3, 2, 1, 2, 3, 4, 5.5, 3, 10, 1]
        return [max(a, b) for a, b in zip(values, peer, strict=True)]

    monkeypatch.setattr(helper, "all_reduce", reduce)
    metrics = helper.compute_device_memory_metrics(extra_max_scalars=[4, 8])
    assert events == ["reserved", "driver", "reset", "max"]
    assert metrics["memory/step_alloc_retries"] == 3
    assert metrics["memory/device_used(GB)"] == 20
    assert metrics["memory/peak_device_used(GB)"] == 26
    assert metrics["memory/non_pytorch(GB)"] == 8
    assert metrics["memory/headroom(GB)"] == 54
    assert metrics["memory/allocator_headroom(GB)"] == 56
    assert metrics["memory/frag_ratio"] == 0.25
    assert metrics["memory/inactive_split_peak(GB)"] == 0.5
    assert metrics["memory/step_device_allocs"] == 3
    assert metrics["memory/step_device_frees"] == 2
    assert metrics["memory/step_ooms"] == 1
    assert metrics["compile/triton_compiles_delta"] == 2
    assert metrics["compile/triton_cache_hits_delta"] == 3
    assert metrics["compile/triton_loads_delta"] == 4
    assert metrics["compile/triton_load_ms"] == 5.5
    assert metrics["_extra_max_reduced"] == [10, 8]


if __name__ == "__main__":
    args = parse_args(Arguments)
    run_environ_meter(args)
