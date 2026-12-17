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
from veomni.utils import device, helper, omni_helper
from veomni.utils.device import (
    get_device_rng_state,
    get_device_total_memory_bytes,
    get_device_type,
    get_dist_comm_backend,
    get_torch_device,
    reset_peak_memory_stats,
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
def test_device_memory_helpers_handle_cpu_and_mocks(monkeypatch):
    monkeypatch.setattr(device, "get_device_type", lambda: "cpu")
    assert device.get_device_mem_info() is None
    bare_device = SimpleNamespace()
    assert device.get_device_mem_info(bare_device) is None
    assert device.get_device_mem_info(SimpleNamespace(mem_get_info=lambda: (1, 0))) is None
    assert device.get_device_mem_info(SimpleNamespace(mem_get_info=lambda: (0, 80))) == (0, 80)
    reset_peak_memory_stats(bare_device)
    assert get_device_total_memory_bytes(bare_device) == 0

    events = []
    mock_device = SimpleNamespace(
        current_device=lambda: 2,
        get_device_properties=lambda idx: SimpleNamespace(total_memory=(80 if idx == 2 else 0) * 1024**3),
        reset_peak_memory_stats=lambda: events.append("reset"),
    )
    assert get_device_total_memory_bytes(mock_device) == 80 * 1024**3
    reset_peak_memory_stats(mock_device)
    assert events == ["reset"]

    broken_device = SimpleNamespace(
        mem_get_info=lambda: (_ for _ in ()).throw(RuntimeError("driver unavailable")),
        get_device_properties=lambda idx: (_ for _ in ()).throw(RuntimeError("driver unavailable")),
        reset_peak_memory_stats=lambda: (_ for _ in ()).throw(RuntimeError("not initialized")),
    )
    assert get_device_total_memory_bytes(broken_device) == 0
    assert device.get_device_mem_info(broken_device) is None
    reset_peak_memory_stats(broken_device)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("backend", ["CUDA", "NPU", "MLU", "XPU", "CPU"])
def test_allocator_config_precedence(monkeypatch, backend):
    monkeypatch.setattr(device, "get_device_type", lambda: backend.lower())
    monkeypatch.setattr(device, "is_caching_allocator_active", lambda: False)
    for name in (
        "PYTORCH_CUDA_ALLOC_CONF",
        "PYTORCH_NPU_ALLOC_CONF",
        "PYTORCH_ALLOC_CONF",
        f"PYTORCH_{backend}_ALLOC_CONF",
    ):
        monkeypatch.delenv(name, raising=False)
    assert device.get_allocator_config_info() == {
        "env_var": None,
        "raw": None,
        "expandable_segments": False,
        "caching_active": backend != "CUDA",
    }
    specific = f"PYTORCH_{backend}_ALLOC_CONF" if backend != "CPU" else "PYTORCH_CUDA_ALLOC_CONF"
    monkeypatch.setenv(specific, "max_split_size_mb:32, expandable_segments: True")
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:False")
    config = device.get_allocator_config_info()
    assert config["env_var"] == ("PYTORCH_ALLOC_CONF" if backend == "CPU" else specific)
    assert config["raw"] == os.environ[config["env_var"]]
    assert config["expandable_segments"] is (backend != "CPU")
    monkeypatch.setenv(specific, " ")
    assert device.get_allocator_config_info()["env_var"] == "PYTORCH_ALLOC_CONF"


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


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("driver_counters", [True, False])
def test_allocator_churn_is_local_step_delta(monkeypatch, driver_counters):
    stats = {"segment.all.allocated": 50, "segment.all.freed": 41, "num_ooms": 4}
    if driver_counters:
        stats.update(num_device_alloc=100, num_device_free=90)
    monkeypatch.setattr(helper, "get_torch_device", lambda: SimpleNamespace(memory_stats=lambda: stats))
    monkeypatch.setattr(helper, "all_reduce", lambda values, **kwargs: values)

    def deltas():
        metrics = helper.compute_device_memory_metrics()
        assert "memory/device_used(GB)" not in metrics
        assert metrics["memory/frag_ratio"] == 0
        return tuple(metrics[f"memory/step_{key}"] for key in ("device_allocs", "device_frees", "ooms"))

    assert deltas() == (0, 0, 0)
    stats.update({"segment.all.allocated": 52, "segment.all.freed": 42, "num_ooms": 5})
    if driver_counters:
        stats.update(num_device_alloc=107, num_device_free=93)
    assert deltas() == ((7, 3, 1) if driver_counters else (2, 1, 1))
    stats.clear()
    assert deltas() == (0, 0, 0)
    stats.update(num_device_alloc=99, num_device_free=5, num_ooms=2)
    helper._reset_memory_meter_state()
    assert deltas() == (0, 0, 0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_compute_device_memory_metrics_watermarks_retries_headroom_and_timing(monkeypatch):
    helper._reset_memory_meter_state()
    state = {
        "peak_alloc_gb": 20.0,
        "peak_res_gb": 24.0,
        "active_gb": 12.0,
        "retries": 2,
        "reset_calls": 0,
        "peak_read_before_reset": [],
    }

    def max_alloc():
        return int(state["peak_alloc_gb"] * 1024**3)

    def max_res():
        return int(state["peak_res_gb"] * 1024**3)

    def reset_peak():
        state["peak_read_before_reset"].append((state["peak_alloc_gb"], state["peak_res_gb"]))
        state["reset_calls"] += 1
        state["peak_alloc_gb"] = state["active_gb"]
        state["peak_res_gb"] = state["active_gb"] + 2.0

    fake_device = SimpleNamespace(
        max_memory_allocated=max_alloc,
        max_memory_reserved=max_res,
        memory_allocated=lambda: int(state["active_gb"] * 1024**3),
        memory_stats=lambda: {"num_alloc_retries": state["retries"]},
        reset_peak_memory_stats=reset_peak,
        current_device=lambda: 0,
        get_device_properties=lambda idx: SimpleNamespace(total_memory=80 * 1024**3),
    )

    all_reduce_calls = []
    # Peer rank has lower peak allocated (14 GB), lower step time (1.0 s), and higher data wait (0.4 s).
    peer_rank = [
        14 * 1024**3,  # raw_peak_allocated
        20 * 1024**3,  # raw_peak_reserved
        1.0,  # retries
        2 * 1024**3,  # cpu_used
        25.0,  # cpu_percent
        -6 * 1024**3,  # -cpu_avail
        -14.0,  # -step_peak_allocated -> min peak is 14 GB
        10.0,  # active_allocated
        1.5,  # proc_rss_gb
        1.0,  # step_compute_s
        -1.0,  # -step_compute_s -> min step time is 1.0 s
        0.4,  # data_wait_s
    ]

    def fake_all_reduce(values, op="max"):
        assert op == "max"
        all_reduce_calls.append(list(values))
        return [max(a, b) for a, b in zip(values, peer_rank[: len(values)])]

    monkeypatch.setattr(helper, "get_torch_device", lambda: fake_device)
    monkeypatch.setattr(helper, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(
        helper.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(used=1 * 1024**3, available=7 * 1024**3, percent=12.5),
    )
    monkeypatch.setattr(helper, "_get_process_rss_gb", lambda: 0.75)

    # Step 1: peak 20 GB allocated, 24 GB reserved, 2 retries, 2.5s compute vs 1.0s peer -> 2.5x straggler.
    m1 = helper.compute_device_memory_metrics(step_compute_s=2.5, data_wait_s=0.1)
    assert len(all_reduce_calls) == 1, "memory + timing reduction must use a single collective"
    assert state["reset_calls"] == 1
    assert state["peak_read_before_reset"] == [(20.0, 24.0)]
    assert m1["max_memory_allocated(GB)"] == pytest.approx(20.0)
    assert m1["max_memory_reserved(GB)"] == pytest.approx(24.0)
    assert m1["memory/step_peak_allocated(GB)"] == pytest.approx(20.0)
    assert m1["memory/rank_min_peak_allocated(GB)"] == pytest.approx(14.0)
    assert m1["memory/step_peak_reserved(GB)"] == pytest.approx(24.0)
    assert m1["memory/active_allocated(GB)"] == pytest.approx(12.0)
    assert m1["memory/vram_total(GB)"] == pytest.approx(80.0)
    assert m1["memory/headroom(GB)"] == pytest.approx(56.0)
    assert m1["memory/allocator_headroom(GB)"] == pytest.approx(56.0)
    assert "memory/peak_device_used(GB)" not in m1
    assert m1["memory/step_alloc_retries"] == 2
    assert m1["max_num_alloc_retries"] == 2
    assert m1["memory/proc_rss(GB)"] == pytest.approx(1.5)
    assert m1["timing/max_rank_step_time(s)"] == pytest.approx(2.5)
    assert m1["timing/min_rank_step_time(s)"] == pytest.approx(1.0)
    assert m1["timing/straggler_ratio"] == pytest.approx(2.5)
    assert m1["timing/max_rank_data_wait_time(s)"] == pytest.approx(0.4)

    # Step 2: peak dropped to 15 GB allocated / 18 GB reserved on rank 0 (peer 14 GB / 20 GB),
    # retries unchanged at 2 -> lifetime watermark stays 20/24 while step peak drops to 15/20!
    state["peak_alloc_gb"] = 15.0
    state["peak_res_gb"] = 18.0
    m2 = helper.compute_device_memory_metrics(reset_step_peak=False)
    assert len(all_reduce_calls) == 2
    assert state["reset_calls"] == 1
    assert m2["max_memory_allocated(GB)"] == pytest.approx(20.0)
    assert m2["max_memory_reserved(GB)"] == pytest.approx(24.0)
    assert m2["memory/step_peak_allocated(GB)"] == pytest.approx(15.0)
    assert m2["memory/rank_min_peak_allocated(GB)"] == pytest.approx(14.0)
    assert m2["memory/step_peak_reserved(GB)"] == pytest.approx(20.0)
    assert m2["memory/headroom(GB)"] == pytest.approx(60.0)
    assert m2["memory/step_alloc_retries"] == 0
    assert "timing/straggler_ratio" not in m2

    # Step 3: retries jump from 2 to 5 -> step delta is 3.
    state["retries"] = 5
    m3 = helper.compute_device_memory_metrics()
    assert m3["memory/step_alloc_retries"] == 3
    assert m3["max_num_alloc_retries"] == 5


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_padding_guard_and_step_timing_in_meter(monkeypatch):
    # Verify padding guard on bare object.__new__(EnvironMeter) without __init__.
    bare = object.__new__(helper.EnvironMeter)
    assert bare.supports_step_timing is True
    bare.add({"padding_flag": True, "attention_mask": torch.ones(1, 16)})
    assert bare._padding_micro_batches == 1

    monkeypatch.setattr(helper.dist, "get_world_size", lambda *args, **kwargs: 1)
    monkeypatch.setattr(helper, "all_reduce", lambda values, **kwargs: values)
    monkeypatch.setattr(helper, "get_device_type", lambda: "cpu")

    seen_timing = []

    def fake_mem_metrics(*, step_compute_s=None, data_wait_s=None, **kwargs):
        seen_timing.append((step_compute_s, data_wait_s))
        return {"timing/straggler_ratio": 1.25}

    monkeypatch.setattr(helper, "compute_device_memory_metrics", fake_mem_metrics)
    meter = helper.EnvironMeter(
        config=SimpleNamespace(model_type="qwen3"),
        global_batch_size=2,
        empty_cache_steps=0,
        parallel_state=SimpleNamespace(dp_group=None, sp_enabled=False),
    )
    meter.estimate_flops = lambda seqlens, dt, **kw: (float(sum(seqlens)), 100.0)

    meter.add({"attention_mask": torch.ones(1, 10, dtype=torch.long)})
    meter.add({"attention_mask": torch.ones(1, 999, dtype=torch.long), "padding_flag": True})
    assert meter.batch_seqlens == [10]

    metrics = meter.step(delta_time=1.0, global_step=1, step_compute_s=0.8, data_wait_s=0.05)
    assert seen_timing == [(0.8, 0.05)]
    assert metrics["consume_tokens(M)"] == pytest.approx(10 / 1e6)
    assert metrics["flops_achieved(T)"] == pytest.approx(10.0)
    assert metrics["environ/padding_micro_batches"] == 1
    assert metrics["timing/straggler_ratio"] == pytest.approx(1.25)
    assert not any(
        k.startswith("training/") and k not in {"training/avg_effective_len", "training/avg_sample_seq_len"}
        for k in metrics
    )

    # Zero-arg monkeypatched compute_device_memory_metrics must still work when timing kwargs are passed.
    monkeypatch.setattr(helper, "compute_device_memory_metrics", lambda: {"stubbed": 1})
    meter.add({"attention_mask": torch.ones(1, 6, dtype=torch.long)})
    fallback_metrics = meter.step(delta_time=1.0, global_step=2, step_compute_s=0.5, data_wait_s=0.01)
    assert fallback_metrics["stubbed"] == 1
    assert "environ/padding_micro_batches" not in fallback_metrics


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_omni_meter_padding_dummy_items_and_timing_fallback(monkeypatch):
    monkeypatch.setattr(omni_helper.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(omni_helper, "all_reduce", lambda values, **kwargs: list(values))
    monkeypatch.setattr(omni_helper, "get_device_flops", lambda: 100.0)
    monkeypatch.setattr(omni_helper, "get_parallel_state", lambda: SimpleNamespace(dp_group=None))

    # Zero-arg lambda monkeypatch (matching test_step_metrics_callback.py) must survive timing kwargs.
    monkeypatch.setattr(omni_helper, "compute_device_memory_metrics", lambda: {})

    meter = omni_helper.OmniEnvironMeter(global_batch_size=2, empty_cache_steps=0)
    assert meter.supports_step_timing is True

    real_item = SimpleNamespace(is_dummy=False)
    dummy_item = SimpleNamespace(is_dummy=True)
    meter.add({"conversation_list": [[real_item, dummy_item], [{"is_dummy": True}]]})
    meter.add({"conversation_list": [[real_item]], "padding_flag": True})

    assert meter.batch_count == 2
    assert meter._padding_micro_batches == 1
    assert meter._dummy_items == 2

    metrics = meter.step(
        delta_time=1.0,
        global_step=1,
        module_metrics={"backbone": (20.0, [10, 10])},
        step_compute_s=0.9,
        data_wait_s=0.1,
    )
    assert metrics["consumed_chunk_num"] == 2
    assert metrics["environ/padding_micro_batches"] == 1
    assert metrics["omni/dummy_items"] == 2
    assert not any(k.startswith("training/") for k in metrics)
    assert meter._padding_micro_batches == 0
    assert meter._dummy_items == 0


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("omni", [False, True])
def test_skew_uses_only_existing_reductions(monkeypatch, omni):
    calls = []
    dp = object()
    state = SimpleNamespace(dp_group=dp, sp_enabled=False)
    monkeypatch.setattr(helper.dist, "get_world_size", lambda group=None: 2 if group is dp else 4)
    monkeypatch.setattr(helper, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(helper, "get_torch_device", SimpleNamespace)
    monkeypatch.setattr(omni_helper, "get_device_flops", lambda: 100.0)

    def reduce(values, op, group=None):
        calls.append(op)
        if op == "max":
            assert group is None
            assert values[9:12] == (1, -1, 0.2)
            assert values[25:] == ((10, 8, 6, 34, 36) if omni else (8, 34, 6, 12, 2, 10))
            peer_max = [30, 4, 0, 16, 0] if omni else [4, 16, 0, 4, 6, 30]
            peer = [*values[:9], 3, -3, 0, *values[12:25], *peer_max]
            return [max(a, b) for a, b in zip(values, peer, strict=True)]
        assert group is dp
        if isinstance(values, torch.Tensor):
            return values
        peer = [30, 1, 1, 4, 0, 0, 0, 0, 0, 3, 16, 0] if omni else [30, 4, 1, 0, 4, 6, 16, 3]
        return [a + b for a, b in zip(values, peer, strict=True)]

    monkeypatch.setattr(helper, "all_reduce", reduce)
    monkeypatch.setattr(omni_helper, "all_reduce", reduce)
    kwargs = dict(global_batch_size=2, empty_cache_steps=0, parallel_state=state)
    timing = dict(step_compute_s=1, data_wait_s=0.2)
    if omni:
        meter = omni_helper.OmniEnvironMeter(**kwargs)
        modules = {"vision": (4.0, [6]), "backbone": (6.0, [3, 5])}
        metrics = meter.step(1, 1, modules, **timing)
        assert calls == ["sum", "max"]
        assert metrics["omni/flops_max_over_mean"] == 1.5
        assert metrics["trace/vision/tokens_max_over_mean"] == 2
        assert metrics["trace/vision/seqlen_sq_max_over_mean"] == 2
        assert metrics["trace/backbone/tokens_max_over_mean"] == pytest.approx(8 / 6)
        assert metrics["trace/backbone/seqlen_sq_max_over_mean"] == pytest.approx(34 / 25)
    else:
        meter = helper.EnvironMeter(config=SimpleNamespace(model_type="qwen3"), **kwargs)
        meter.estimate_flops = lambda *a, **kw: (10.0, 100.0)
        meter.add(
            [
                {
                    "cu_seq_lens_q": torch.tensor([0, 3, 8]),
                    "image_grid_thw": torch.tensor([[1, 2, 3]]),
                    "video_grid_thw": torch.tensor([[2, 2, 3]]),
                    "audio_grid_thw": torch.tensor([[1, 1, 2]]),
                    "pixel_values": torch.empty(100, 3),
                },
                {"padding_flag": True, "pixel_values": torch.empty(100, 3)},
            ]
        )
        metrics = meter.step(1, 1, **timing)
        assert calls == ["sum", "max", "sum"]
        assert metrics["tokens/max_over_mean"] == pytest.approx(8 / 6)
        assert metrics["tokens/seqlen_sq_max_over_mean"] == pytest.approx(34 / 25)
        assert metrics["multimodal/flops_max_over_mean"] == 1.5
        for modality, total, ratio in [("vision", 6, 2), ("video", 16, 1.5), ("audio", 8, 1.5)]:
            assert metrics[f"multimodal/{modality}_tokens_sum"] == total
            assert metrics[f"multimodal/{modality}_tokens_max_over_mean"] == ratio
        monkeypatch.setattr(helper, "all_reduce", lambda values, **kwargs: values)
        meter.add({"attention_mask": torch.ones(2, 3), "pixel_values": torch.empty(7, 3)})
        assert meter._seqlen_sq == 18
        next_metrics = meter.step(1, 2)
        assert next_metrics["multimodal/vision_tokens_sum"] == 7
        assert "multimodal/video_tokens_sum" not in next_metrics
        assert "multimodal/audio_tokens_sum" not in next_metrics
        assert "timing/straggler_imbalance_ratio" not in next_metrics
        meter.add({"cu_seqlens": torch.tensor([0, 3, 4]), "attention_mask": torch.ones(1, 4)})
        assert meter._seqlen_sq == 10
        assert meter.batch_seqlens == [4]
    assert metrics["timing/mean_rank_step_time(s)"] == 2
    assert metrics["timing/straggler_imbalance_ratio"] == 1.5
    assert metrics["timing/straggler_ratio"] == 3
    assert "_extra_max_reduced" not in metrics


if __name__ == "__main__":
    args = parse_args(Arguments)
    run_environ_meter(args)
