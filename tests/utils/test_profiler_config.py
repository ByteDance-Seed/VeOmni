from types import SimpleNamespace

import pytest
import torch

from veomni.arguments.arguments_types import ProfileConfig
from veomni.trainer.callbacks import trace_callback
from veomni.trainer.callbacks.base import TrainerState
from veomni.utils import helper


@pytest.fixture(autouse=True)
def _isolate_merlin_profile_auto_upload(monkeypatch):
    monkeypatch.delenv("VEOMNI_UPLOAD_CMD", raising=False)
    monkeypatch.delenv("RH2_JOB_RUN_ID", raising=False)
    monkeypatch.delenv("MERLIN_JOB_ID", raising=False)
    monkeypatch.delenv("ARNOLD_TRIAL_ID", raising=False)
    monkeypatch.delenv("ARNOLD_RUN_ID", raising=False)


class _FakeNpuProfiler:
    class ProfilerActivity:
        CPU = "cpu"
        NPU = "npu"

    class AiCMetrics:
        PipeUtilization = "pipe_utilization"

    class ProfilerLevel:
        Level1 = "level1"

    def __init__(self):
        self.trace_handler_calls = []
        self.profile_calls = []

    def tensorboard_trace_handler(self, trace_dir, **kwargs):
        self.trace_handler_calls.append((trace_dir, kwargs))
        return lambda profiler: None

    def _ExperimentalConfig(self, **kwargs):
        return kwargs

    def schedule(self, **kwargs):
        return kwargs

    def profile(self, **kwargs):
        self.profile_calls.append(kwargs)
        return SimpleNamespace(**kwargs)


@pytest.mark.parametrize(
    ("analysis_mode", "expected_kwargs"),
    [
        ("offline", {"analyse_flag": False}),
        ("async", {"analyse_flag": True, "async_mode": True}),
    ],
)
def test_npu_analysis_mode_controls_trace_handler(monkeypatch, tmp_path, analysis_mode, expected_kwargs):
    fake_profiler = _FakeNpuProfiler()
    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", False)
    monkeypatch.setattr(helper, "torch_npu", SimpleNamespace(profiler=fake_profiler), raising=False)

    helper.create_profiler(
        start_step=1,
        end_step=2,
        trace_dir=str(tmp_path),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        global_rank=0,
        npu_analysis_mode=analysis_mode,
    )

    assert fake_profiler.trace_handler_calls == [(str(tmp_path), expected_kwargs)]


def test_npu_analysis_mode_defaults_to_offline():
    assert ProfileConfig().npu_analysis_mode == "offline"


def test_npu_analysis_mode_rejects_invalid_yaml_value():
    with pytest.raises(ValueError, match="npu_analysis_mode"):
        ProfileConfig(npu_analysis_mode="sync")


def test_npu_async_hdfs_validation_runs_on_unprofiled_rank(monkeypatch):
    profile_config = SimpleNamespace(
        enable=True,
        start_step=5,
        end_step=6,
        trace_dir="hdfs://haruna/profile",
        npu_analysis_mode="async",
        this_rank=False,
    )
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(args=SimpleNamespace(train=SimpleNamespace(profile=profile_config)))
    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(helper, "create_profiler", lambda **kwargs: pytest.fail("must not create a profiler"))

    with pytest.raises(ValueError, match="pod-local trace_dir"):
        callback.on_train_begin(TrainerState(global_step=0))


def test_profile_config_exposes_typed_sidecar_controls():
    config = ProfileConfig(npu_postprocess=False, npu_upload=False, npu_sidecar_wait_timeout=0.0)

    assert config.npu_postprocess is False
    assert config.npu_upload is False
    assert config.npu_sidecar_wait_timeout == 0.0

    for invalid_timeout in (-1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="npu_sidecar_wait_timeout"):
            ProfileConfig(npu_sidecar_wait_timeout=invalid_timeout)


@pytest.mark.parametrize("analysis_mode", ["offline", "async"])
def test_npu_analysis_does_not_record_unused_memory_history(monkeypatch, tmp_path, analysis_mode):
    fake_profiler = _FakeNpuProfiler()
    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", False)
    monkeypatch.setattr(helper, "torch_npu", SimpleNamespace(profiler=fake_profiler), raising=False)

    profiler = helper.create_profiler(
        start_step=1,
        end_step=2,
        trace_dir=str(tmp_path),
        record_shapes=False,
        profile_memory=True,
        with_stack=False,
        with_modules=False,
        global_rank=0,
        npu_analysis_mode=analysis_mode,
    )

    assert not isinstance(profiler, helper.ProfilerWithMem)
    assert fake_profiler.profile_calls[0]["profile_memory"] is True


def test_npu_offline_spawns_async_upload_sidecar(monkeypatch, tmp_path):
    fake_profiler = _FakeNpuProfiler()
    sidecar_calls = []
    raw_dir = tmp_path / "rank0_ascend_pt"
    raw_dir.mkdir()

    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", False)
    monkeypatch.setattr(helper, "VEOMNI_UPLOAD_CMD", "upload-trace")
    monkeypatch.setattr(helper, "torch_npu", SimpleNamespace(profiler=fake_profiler), raising=False)
    monkeypatch.setattr(helper, "get_torch_device", lambda: pytest.fail("offline mode must not dump memory snapshots"))
    monkeypatch.setattr(
        helper,
        "spawn_npu_offline_sidecar",
        lambda *args, **kwargs: (sidecar_calls.append((args, kwargs)), SimpleNamespace(pid=123))[1],
    )
    monkeypatch.setattr(helper.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not sync-upload"))

    profiler = helper.create_profiler(
        start_step=1,
        end_step=2,
        trace_dir=str(tmp_path),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        global_rank=0,
        npu_analysis_mode="offline",
    )
    profiler.on_trace_ready(SimpleNamespace(prof_if=SimpleNamespace(prof_path=str(raw_dir))))

    assert sidecar_calls == [
        (
            (str(raw_dir),),
            {"copy_to": None, "analyse": True, "upload_cmd": "upload-trace", "merlin_upload": False},
        )
    ]
    assert [sidecar.pid for sidecar in profiler._veomni_npu_sidecars] == [123]


def test_npu_sidecar_log_setup_failure_is_nonfatal(monkeypatch, tmp_path):
    warnings = []
    monkeypatch.setattr(helper.os, "makedirs", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")))
    monkeypatch.setattr(helper.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("must not spawn"))
    monkeypatch.setattr(helper.logger, "warning", warnings.append)

    proc = helper.spawn_npu_offline_sidecar(str(tmp_path / "rank0_ascend_pt"), analyse=True)

    assert proc is None
    assert any("disk full" in warning for warning in warnings)


def test_npu_sidecar_platform_upload_prefers_trial_in_child_env(monkeypatch, tmp_path):
    raw_dir = tmp_path / "rank0_ascend_pt"
    raw_dir.mkdir()
    popen_calls = []

    monkeypatch.setenv("RH2_JOB_RUN_ID", "job-123")
    monkeypatch.setenv("MERLIN_JOB_ID", "stale-job")
    monkeypatch.setenv("ARNOLD_TRIAL_ID", "trial-456")
    monkeypatch.setenv("ARNOLD_RUN_ID", "run-789")
    monkeypatch.setattr(
        helper.subprocess,
        "Popen",
        lambda *args, **kwargs: (popen_calls.append((args, kwargs)), SimpleNamespace(pid=123))[1],
    )

    proc = helper.spawn_npu_offline_sidecar(
        str(raw_dir),
        analyse=True,
        upload_cmd="upload-trace",
        platform_associated_upload=True,
    )

    assert proc.pid == 123
    child_env = popen_calls[0][1]["env"]
    assert child_env["ARNOLD_TRIAL_ID"] == "trial-456"
    assert "ARNOLD_RUN_ID" not in child_env
    assert "RH2_JOB_RUN_ID" not in child_env
    assert "MERLIN_JOB_ID" not in child_env
    assert helper.os.environ["RH2_JOB_RUN_ID"] == "job-123"
    assert helper.os.environ["MERLIN_JOB_ID"] == "stale-job"
    assert helper.os.environ["ARNOLD_TRIAL_ID"] == "trial-456"
    assert helper.os.environ["ARNOLD_RUN_ID"] == "run-789"


def test_npu_sidecar_platform_upload_falls_back_to_job_in_child_env(monkeypatch, tmp_path):
    raw_dir = tmp_path / "rank0_ascend_pt"
    raw_dir.mkdir()
    popen_calls = []

    monkeypatch.setenv("RH2_JOB_RUN_ID", "job-123")
    monkeypatch.delenv("MERLIN_JOB_ID", raising=False)
    monkeypatch.delenv("ARNOLD_TRIAL_ID", raising=False)
    monkeypatch.delenv("ARNOLD_RUN_ID", raising=False)
    monkeypatch.setattr(
        helper.subprocess,
        "Popen",
        lambda *args, **kwargs: (popen_calls.append((args, kwargs)), SimpleNamespace(pid=123))[1],
    )

    proc = helper.spawn_npu_offline_sidecar(
        str(raw_dir),
        analyse=True,
        upload_cmd="upload-trace",
        platform_associated_upload=True,
    )

    assert proc.pid == 123
    child_env = popen_calls[0][1]["env"]
    assert child_env["MERLIN_JOB_ID"] == "job-123"


def test_npu_sidecar_preserves_job_associated_upload_compatibility(monkeypatch, tmp_path):
    raw_dir = tmp_path / "rank0_ascend_pt"
    raw_dir.mkdir()
    popen_calls = []

    monkeypatch.setenv("RH2_JOB_RUN_ID", "job-123")
    monkeypatch.setenv("ARNOLD_TRIAL_ID", "trial-456")
    monkeypatch.setenv("ARNOLD_RUN_ID", "run-789")
    monkeypatch.setattr(
        helper.subprocess,
        "Popen",
        lambda *args, **kwargs: (popen_calls.append((args, kwargs)), SimpleNamespace(pid=123))[1],
    )

    proc = helper.spawn_npu_offline_sidecar(
        str(raw_dir),
        analyse=True,
        upload_cmd="upload-trace",
        job_associated_upload=True,
    )

    assert proc.pid == 123
    child_env = popen_calls[0][1]["env"]
    assert child_env["MERLIN_JOB_ID"] == "job-123"
    assert "ARNOLD_TRIAL_ID" not in child_env
    assert "ARNOLD_RUN_ID" not in child_env


def test_wait_npu_profile_sidecars_reports_completion_and_timeout(monkeypatch):
    logs = []
    warnings = []

    class _Completed:
        pid = 101

        def wait(self, timeout):
            return 0

    class _Pending:
        pid = 102

        def wait(self, timeout):
            raise helper.subprocess.TimeoutExpired(cmd="sidecar", timeout=timeout)

    profiler = SimpleNamespace(_veomni_npu_sidecars=[_Completed(), _Pending()])
    monkeypatch.setattr(helper.logger, "info", logs.append)
    monkeypatch.setattr(helper.logger, "warning", warnings.append)

    helper.wait_npu_profile_sidecars(profiler, timeout_seconds=0.01)

    assert any("total timeout=" in message for message in logs)
    assert any("pid=101 status=completed" in message for message in logs)
    assert any("pid=102" in warning and "total wait budget" in warning for warning in warnings)


def test_npu_offline_defers_hdfs_copy_to_sidecar(monkeypatch, tmp_path):
    fake_profiler = _FakeNpuProfiler()
    sidecar_calls = []
    copies = []
    trace_dir = "hdfs://haruna/profile"
    raw_dir = tmp_path / "rank0_ascend_pt"
    raw_dir.mkdir()

    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", False)
    monkeypatch.setattr(helper, "VEOMNI_UPLOAD_CMD", None)
    monkeypatch.setattr(helper, "CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(helper, "torch_npu", SimpleNamespace(profiler=fake_profiler), raising=False)
    monkeypatch.setattr(helper.hdfs_io, "makedirs", lambda *args, **kwargs: None)
    monkeypatch.setattr(helper, "copy", lambda source, target: (copies.append((source, target)), True)[1])
    monkeypatch.setattr(helper, "get_torch_device", lambda: pytest.fail("offline mode must not dump memory snapshots"))
    monkeypatch.setattr(
        helper,
        "spawn_npu_offline_sidecar",
        lambda *args, **kwargs: (sidecar_calls.append((args, kwargs)), SimpleNamespace(pid=123))[1],
    )

    profiler = helper.create_profiler(
        start_step=1,
        end_step=2,
        trace_dir=trace_dir,
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        global_rank=0,
        npu_analysis_mode="offline",
    )
    profiler.on_trace_ready(SimpleNamespace(prof_if=SimpleNamespace(prof_path=str(raw_dir))))

    assert copies == []
    assert sidecar_calls == [
        (
            (str(raw_dir),),
            {"copy_to": trace_dir, "analyse": True, "upload_cmd": None, "merlin_upload": False},
        )
    ]


def test_npu_offline_sidecar_opt_out_never_falls_back_to_sync_hdfs_copy(monkeypatch, tmp_path):
    fake_profiler = _FakeNpuProfiler()
    warnings = []
    sidecar_calls = []
    copies = []
    trace_dir = "hdfs://haruna/profile"
    raw_dir = tmp_path / "rank0_ascend_pt"
    raw_dir.mkdir()

    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", False)
    monkeypatch.setattr(helper, "VEOMNI_UPLOAD_CMD", None)
    monkeypatch.setattr(helper, "CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(helper, "torch_npu", SimpleNamespace(profiler=fake_profiler), raising=False)
    monkeypatch.setattr(helper.hdfs_io, "makedirs", lambda *args, **kwargs: None)
    monkeypatch.setattr(helper, "copy", lambda source, target: (copies.append((source, target)), True)[1])
    monkeypatch.setattr(helper, "get_torch_device", lambda: pytest.fail("offline mode must not dump memory snapshots"))
    monkeypatch.setattr(helper.logger, "warning", warnings.append)
    monkeypatch.setattr(
        helper,
        "spawn_npu_offline_sidecar",
        lambda *args, **kwargs: sidecar_calls.append((args, kwargs)),
    )

    profiler = helper.create_profiler(
        start_step=1,
        end_step=2,
        trace_dir=trace_dir,
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        global_rank=0,
        npu_analysis_mode="offline",
        npu_postprocess=False,
    )
    profiler.on_trace_ready(SimpleNamespace(prof_if=SimpleNamespace(prof_path=str(raw_dir))))

    assert sidecar_calls == []
    assert copies == []
    assert any("raw capture remains" in warning for warning in warnings)


def test_npu_offline_spawns_merlin_upload_sidecar(monkeypatch, tmp_path):
    fake_profiler = _FakeNpuProfiler()
    sidecar_calls = []
    raw_dir = tmp_path / "rank0_ascend_pt"
    raw_dir.mkdir()

    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", False)
    monkeypatch.setattr(helper, "VEOMNI_UPLOAD_CMD", None)
    monkeypatch.setenv("MERLIN_JOB_ID", "job-123")
    monkeypatch.setattr(helper, "torch_npu", SimpleNamespace(profiler=fake_profiler), raising=False)
    monkeypatch.setattr(helper, "get_torch_device", lambda: pytest.fail("offline mode must not dump memory snapshots"))
    monkeypatch.setattr(
        helper,
        "spawn_npu_offline_sidecar",
        lambda *args, **kwargs: (sidecar_calls.append((args, kwargs)), SimpleNamespace(pid=123))[1],
    )

    profiler = helper.create_profiler(
        start_step=1,
        end_step=2,
        trace_dir=str(tmp_path),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        global_rank=0,
        npu_analysis_mode="offline",
    )
    profiler.on_trace_ready(SimpleNamespace(prof_if=SimpleNamespace(prof_path=str(raw_dir))))

    assert sidecar_calls == [
        (
            (str(raw_dir),),
            {"copy_to": None, "analyse": True, "upload_cmd": None, "merlin_upload": True},
        )
    ]


def test_npu_offline_auto_uploads_in_merlin(monkeypatch, tmp_path):
    fake_profiler = _FakeNpuProfiler()
    sidecar_calls = []
    raw_dir = tmp_path / "rank0_ascend_pt"
    raw_dir.mkdir()

    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", False)
    monkeypatch.setattr(helper, "VEOMNI_UPLOAD_CMD", None)
    monkeypatch.setenv("MERLIN_JOB_ID", "job-123")
    monkeypatch.setattr(helper, "torch_npu", SimpleNamespace(profiler=fake_profiler), raising=False)
    monkeypatch.setattr(
        helper,
        "spawn_npu_offline_sidecar",
        lambda *args, **kwargs: (sidecar_calls.append((args, kwargs)), SimpleNamespace(pid=123))[1],
    )

    profiler = helper.create_profiler(
        start_step=1,
        end_step=2,
        trace_dir=str(tmp_path),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        global_rank=0,
        npu_analysis_mode="offline",
    )
    profiler.on_trace_ready(SimpleNamespace(prof_if=SimpleNamespace(prof_path=str(raw_dir))))

    assert sidecar_calls == [
        (
            (str(raw_dir),),
            {"copy_to": None, "analyse": True, "upload_cmd": None, "merlin_upload": True},
        )
    ]


@pytest.mark.parametrize(
    ("explicit_upload_cmd", "expected_upload_cmd", "expected_merlin_upload", "expected_platform_associated_upload"),
    [
        (None, "/opt/platform/default-standalone-upload", False, True),
        ("custom-upload", "custom-upload", False, False),
    ],
)
def test_npu_offline_merlin_upload_precedence(
    monkeypatch,
    tmp_path,
    explicit_upload_cmd,
    expected_upload_cmd,
    expected_merlin_upload,
    expected_platform_associated_upload,
):
    fake_profiler = _FakeNpuProfiler()
    sidecar_calls = []
    raw_dir = tmp_path / "rank0_ascend_pt"
    raw_dir.mkdir()

    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", False)
    monkeypatch.setattr(helper, "VEOMNI_UPLOAD_CMD", "/opt/platform/default-standalone-upload")
    monkeypatch.setenv("MERLIN_JOB_ID", "job-123")
    if explicit_upload_cmd is not None:
        monkeypatch.setenv("VEOMNI_UPLOAD_CMD", explicit_upload_cmd)
    monkeypatch.setattr(helper, "torch_npu", SimpleNamespace(profiler=fake_profiler), raising=False)
    monkeypatch.setattr(
        helper,
        "spawn_npu_offline_sidecar",
        lambda *args, **kwargs: (sidecar_calls.append((args, kwargs)), SimpleNamespace(pid=123))[1],
    )

    profiler = helper.create_profiler(
        start_step=1,
        end_step=2,
        trace_dir=str(tmp_path),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        global_rank=0,
        npu_analysis_mode="offline",
    )
    profiler.on_trace_ready(SimpleNamespace(prof_if=SimpleNamespace(prof_path=str(raw_dir))))

    expected_kwargs = {
        "copy_to": None,
        "analyse": True,
        "upload_cmd": expected_upload_cmd,
        "merlin_upload": expected_merlin_upload,
    }
    if expected_platform_associated_upload:
        expected_kwargs["platform_associated_upload"] = True
    assert sidecar_calls == [((str(raw_dir),), expected_kwargs)]


def test_npu_offline_merlin_upload_opt_out_disables_platform_default(monkeypatch, tmp_path):
    fake_profiler = _FakeNpuProfiler()
    sidecar_calls = []
    raw_dir = tmp_path / "rank0_ascend_pt"
    raw_dir.mkdir()

    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", False)
    monkeypatch.setattr(helper, "VEOMNI_UPLOAD_CMD", "/opt/platform/default-standalone-upload")
    monkeypatch.setenv("MERLIN_JOB_ID", "job-123")
    monkeypatch.setattr(helper, "torch_npu", SimpleNamespace(profiler=fake_profiler), raising=False)
    monkeypatch.setattr(
        helper,
        "spawn_npu_offline_sidecar",
        lambda *args, **kwargs: sidecar_calls.append((args, kwargs)),
    )

    profiler = helper.create_profiler(
        start_step=1,
        end_step=2,
        trace_dir=str(tmp_path),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        global_rank=0,
        npu_analysis_mode="offline",
        npu_upload=False,
    )
    profiler.on_trace_ready(SimpleNamespace(prof_if=SimpleNamespace(prof_path=str(raw_dir))))

    assert sidecar_calls == [
        (
            (str(raw_dir),),
            {"copy_to": None, "analyse": True, "upload_cmd": None, "merlin_upload": False},
        )
    ]


def test_npu_offline_auto_upload_uses_sidecar_without_merlin_cli(monkeypatch, tmp_path):
    fake_profiler = _FakeNpuProfiler()
    sidecar_calls = []
    raw_dir = tmp_path / "rank0_ascend_pt"
    raw_dir.mkdir()

    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", False)
    monkeypatch.setattr(helper, "VEOMNI_UPLOAD_CMD", None)
    monkeypatch.setenv("MERLIN_JOB_ID", "job-123")
    monkeypatch.setattr(helper, "torch_npu", SimpleNamespace(profiler=fake_profiler), raising=False)
    monkeypatch.setattr(
        helper,
        "spawn_npu_offline_sidecar",
        lambda *args, **kwargs: (sidecar_calls.append((args, kwargs)), SimpleNamespace(pid=123))[1],
    )

    profiler = helper.create_profiler(
        start_step=1,
        end_step=2,
        trace_dir=str(tmp_path),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        global_rank=0,
        npu_analysis_mode="offline",
    )
    profiler.on_trace_ready(SimpleNamespace(prof_if=SimpleNamespace(prof_path=str(raw_dir))))

    assert sidecar_calls == [
        (
            (str(raw_dir),),
            {"copy_to": None, "analyse": True, "upload_cmd": None, "merlin_upload": True},
        )
    ]
    assert [sidecar.pid for sidecar in profiler._veomni_npu_sidecars] == [123]


def test_npu_offline_sidecar_failure_preserves_raw_without_sync_fallback(monkeypatch, tmp_path):
    fake_profiler = _FakeNpuProfiler()
    raw_dir = tmp_path / "rank0_ascend_pt"
    raw_dir.mkdir()
    warnings = []

    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", False)
    monkeypatch.setattr(helper, "VEOMNI_UPLOAD_CMD", "upload-trace")
    monkeypatch.setattr(helper, "torch_npu", SimpleNamespace(profiler=fake_profiler), raising=False)
    monkeypatch.setattr(helper, "spawn_npu_offline_sidecar", lambda *args, **kwargs: None)
    monkeypatch.setattr(helper, "copy", lambda *args, **kwargs: pytest.fail("must not sync-copy"))
    monkeypatch.setattr(helper.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not sync-upload"))
    monkeypatch.setattr(helper.logger, "warning", warnings.append)

    profiler = helper.create_profiler(
        start_step=1,
        end_step=2,
        trace_dir=str(tmp_path),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        global_rank=0,
        npu_analysis_mode="offline",
    )
    profiler.on_trace_ready(SimpleNamespace(prof_if=SimpleNamespace(prof_path=str(raw_dir))))

    assert raw_dir.is_dir()
    assert any(str(raw_dir) in warning and "no synchronous fallback" in warning for warning in warnings)


def test_npu_async_rejects_hdfs_trace_dir(monkeypatch):
    fake_profiler = _FakeNpuProfiler()
    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", False)
    monkeypatch.setattr(helper, "torch_npu", SimpleNamespace(profiler=fake_profiler), raising=False)

    with pytest.raises(ValueError, match="pod-local"):
        helper.create_profiler(
            start_step=1,
            end_step=2,
            trace_dir="hdfs://haruna/profile",
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            with_modules=False,
            global_rank=0,
            npu_analysis_mode="async",
        )


def test_npu_async_does_not_race_background_analysis_with_upload(monkeypatch, tmp_path):
    fake_profiler = _FakeNpuProfiler()
    raw_dir = tmp_path / "rank0_ascend_pt"
    raw_dir.mkdir()
    sidecar_calls = []
    warnings = []

    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", False)
    monkeypatch.setattr(helper, "VEOMNI_UPLOAD_CMD", "upload-trace")
    monkeypatch.setattr(helper, "torch_npu", SimpleNamespace(profiler=fake_profiler), raising=False)
    monkeypatch.setattr(
        helper, "spawn_npu_offline_sidecar", lambda *args, **kwargs: sidecar_calls.append((args, kwargs))
    )
    monkeypatch.setattr(helper, "copy", lambda *args, **kwargs: pytest.fail("must not copy before async analysis"))
    monkeypatch.setattr(helper.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not upload early"))
    monkeypatch.setattr(helper.logger, "warning", warnings.append)

    profiler = helper.create_profiler(
        start_step=1,
        end_step=2,
        trace_dir=str(tmp_path),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        global_rank=0,
        npu_analysis_mode="async",
    )
    profiler.on_trace_ready(SimpleNamespace(prof_if=SimpleNamespace(prof_path=str(raw_dir))))

    assert sidecar_calls == []
    assert any("async analysis" in warning for warning in warnings)


def test_npu_async_submission_failure_preserves_raw_and_does_not_fail_training(monkeypatch, tmp_path):
    class _FailingAsyncNpuProfiler(_FakeNpuProfiler):
        def tensorboard_trace_handler(self, trace_dir, **kwargs):
            self.trace_handler_calls.append((trace_dir, kwargs))

            def handler(profiler):
                raise RuntimeError("process pool unavailable")

            return handler

    fake_profiler = _FailingAsyncNpuProfiler()
    raw_dir = tmp_path / "rank0_ascend_pt"
    raw_dir.mkdir()
    warnings = []
    logs = []
    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", False)
    monkeypatch.setattr(helper, "VEOMNI_UPLOAD_CMD", None)
    monkeypatch.setattr(helper, "torch_npu", SimpleNamespace(profiler=fake_profiler), raising=False)
    monkeypatch.setattr(helper.logger, "warning", warnings.append)
    monkeypatch.setattr(helper.logger, "info", logs.append)

    profiler = helper.create_profiler(
        start_step=1,
        end_step=2,
        trace_dir=str(tmp_path),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        global_rank=0,
        npu_analysis_mode="async",
    )
    profiler.on_trace_ready(SimpleNamespace(prof_if=SimpleNamespace(prof_path=str(raw_dir))))

    assert raw_dir.is_dir()
    assert any("training will continue" in warning and str(raw_dir) in warning for warning in warnings)
    assert any("status=analysis_submit_failed" in message for message in logs)


def test_npu_async_falls_back_to_offline_in_daemon_process(monkeypatch, tmp_path):
    fake_profiler = _FakeNpuProfiler()
    warnings = []
    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", False)
    monkeypatch.setattr(helper, "torch_npu", SimpleNamespace(profiler=fake_profiler), raising=False)
    monkeypatch.setattr(helper.multiprocessing, "current_process", lambda: SimpleNamespace(daemon=True))
    monkeypatch.setattr(helper.logger, "warning", warnings.append)

    profiler = helper.create_profiler(
        start_step=1,
        end_step=2,
        trace_dir=str(tmp_path),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        global_rank=0,
        npu_analysis_mode="async",
    )

    assert fake_profiler.trace_handler_calls == [(str(tmp_path), {"analyse_flag": False})]
    assert profiler._veomni_npu_analysis_mode == "offline"
    assert any("daemon" in warning for warning in warnings)


def test_npu_async_falls_back_when_torch_npu_does_not_support_it(monkeypatch, tmp_path):
    class _LegacyNpuProfiler(_FakeNpuProfiler):
        def tensorboard_trace_handler(self, trace_dir, analyse_flag=True):
            self.trace_handler_calls.append((trace_dir, {"analyse_flag": analyse_flag}))
            return lambda profiler: None

    fake_profiler = _LegacyNpuProfiler()
    warnings = []
    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", False)
    monkeypatch.setattr(helper, "torch_npu", SimpleNamespace(profiler=fake_profiler), raising=False)
    monkeypatch.setattr(helper.logger, "warning", warnings.append)

    profiler = helper.create_profiler(
        start_step=1,
        end_step=2,
        trace_dir=str(tmp_path),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        global_rank=0,
        npu_analysis_mode="async",
    )

    assert fake_profiler.trace_handler_calls == [(str(tmp_path), {"analyse_flag": False})]
    assert profiler._veomni_npu_analysis_mode == "offline"
    assert any("does not support" in warning for warning in warnings)


@pytest.mark.parametrize("npu_analysis_mode", ["offline", "async"])
@pytest.mark.parametrize(
    ("this_rank", "expected_events"),
    [
        (True, ["barrier", "step", "barrier"]),
        (False, ["barrier", "barrier"]),
    ],
)
def test_npu_profile_synchronizes_finalization(monkeypatch, npu_analysis_mode, this_rank, expected_events):
    events = []
    profile_config = SimpleNamespace(
        enable=True,
        npu_analysis_mode=npu_analysis_mode,
        end_step=6,
        this_rank=this_rank,
    )
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(args=SimpleNamespace(train=SimpleNamespace(profile=profile_config)))
    callback._profile_active = True
    callback.profiler = (
        SimpleNamespace(
            step=lambda: events.append("step"),
            stop=lambda: events.append("stop"),
        )
        if this_rank
        else None
    )

    monkeypatch.setattr(trace_callback.helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(trace_callback.dist, "is_available", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "barrier", lambda: events.append("barrier"))

    callback.on_step_end(TrainerState(global_step=5))

    assert events == expected_events


@pytest.mark.parametrize("this_rank", [True, False])
def test_profile_finalization_tracks_successful_steps_after_iterator_exhaustion(monkeypatch, this_rank):
    events = []
    profile = SimpleNamespace(enable=True, npu_analysis_mode="offline", end_step=6, this_rank=this_rank)
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(args=SimpleNamespace(train=SimpleNamespace(profile=profile)))
    callback._profile_active = True
    callback._profile_next_step = 1
    callback.profiler = (
        SimpleNamespace(step=lambda: events.append("step"), stop=lambda: events.append("stop")) if this_rank else None
    )
    monkeypatch.setattr(trace_callback.helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(trace_callback.dist, "is_available", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "barrier", lambda: events.append("barrier"))

    # Global step 4 was consumed by a failed fetch; no step-end callback ran.
    for global_step in (1, 2, 3, 5):
        callback.on_step_end(TrainerState(global_step=global_step))
    events.clear()
    callback.on_step_end(TrainerState(global_step=6))

    assert events == (["barrier", "step", "barrier"] if this_rank else ["barrier", "barrier"])
    assert callback._profile_next_step == 6


def test_real_profiler_trace_is_inside_barriers_after_iterator_exhaustion(monkeypatch):
    events = []
    actual_step = [0]
    profiler = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        schedule=torch.profiler.schedule(wait=3, warmup=1, active=1, repeat=1),
        on_trace_ready=lambda _: events.append(("trace", actual_step[0])),
    )
    profile = SimpleNamespace(enable=True, npu_analysis_mode="offline", end_step=6, this_rank=True)
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(args=SimpleNamespace(train=SimpleNamespace(profile=profile)))
    callback._profile_active = True
    callback._profile_next_step = 1
    callback.profiler = profiler
    monkeypatch.setattr(trace_callback.helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(
        trace_callback,
        "dist",
        SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            barrier=lambda: events.append(("barrier", actual_step[0])),
        ),
    )

    profiler.start()
    try:
        for actual_step[0] in (1, 2, 3, 5, 6):
            callback.on_step_end(TrainerState(global_step=actual_step[0]))
    finally:
        profiler.stop()

    assert events == [("barrier", 6), ("trace", 6), ("barrier", 6)]


def test_npu_profile_finalize_error_still_releases_post_barrier(monkeypatch):
    events = []
    warnings = []
    profile_config = SimpleNamespace(enable=True, npu_analysis_mode="offline", end_step=6, this_rank=True)
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(args=SimpleNamespace(train=SimpleNamespace(profile=profile_config)))
    callback._profile_active = True
    callback._profile_cleanup_barrier_required = True
    callback._profiler_stopped = False

    def fail_step():
        events.append("step")
        raise RuntimeError("raw dump failed")

    callback.profiler = SimpleNamespace(
        _veomni_npu_analysis_mode="offline",
        step=fail_step,
        stop=lambda: events.append("stop"),
    )
    monkeypatch.setattr(trace_callback.helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(
        trace_callback.helper, "wait_npu_profile_sidecars", lambda profiler, **kwargs: events.append("wait")
    )
    monkeypatch.setattr(trace_callback.dist, "is_available", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(trace_callback.logger, "warning", warnings.append)
    monkeypatch.setattr(trace_callback.logger, "info_rank0", lambda message: None)

    callback.on_step_end(TrainerState(global_step=5))

    assert events == ["barrier", "step", "barrier"]
    assert callback._profiler_failed is True
    assert callback._profiler_stopped is False
    assert any("training will continue" in warning and "raw dump failed" in warning for warning in warnings)

    # A failed step disables further sampling, but teardown still attempts one
    # synchronized best-effort stop instead of treating the profiler as closed.
    callback.on_step_end(TrainerState(global_step=6))
    callback.on_train_end(TrainerState(global_step=30))

    assert events == ["barrier", "step", "barrier", "barrier", "stop", "barrier", "wait", "barrier"]
    assert callback._profiler_stopped is True


def test_npu_profile_scheduled_stop_error_is_retried_at_train_end(monkeypatch):
    events = []
    warnings = []
    stop_attempts = 0
    profile_config = SimpleNamespace(enable=True, npu_analysis_mode="offline", end_step=6, this_rank=True)
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(args=SimpleNamespace(train=SimpleNamespace(profile=profile_config)))
    callback._profile_active = True
    callback._profile_cleanup_barrier_required = True
    callback._profiler_failed = False
    callback._profiler_stopped = False

    def stop_profiler():
        nonlocal stop_attempts
        stop_attempts += 1
        events.append("stop")
        if stop_attempts == 1:
            raise RuntimeError("scheduled stop failed")

    callback.profiler = SimpleNamespace(
        _veomni_npu_analysis_mode="offline",
        step=lambda: events.append("step"),
        stop=stop_profiler,
    )
    monkeypatch.setattr(trace_callback.helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(
        trace_callback.helper, "wait_npu_profile_sidecars", lambda profiler, **kwargs: events.append("wait")
    )
    monkeypatch.setattr(trace_callback.dist, "is_available", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(trace_callback.logger, "warning", warnings.append)
    monkeypatch.setattr(trace_callback.logger, "info_rank0", lambda message: None)

    callback.on_step_end(TrainerState(global_step=6))

    assert events == ["step", "stop"]
    assert callback._profiler_failed is True
    assert callback._profiler_stopped is False

    callback.on_train_end(TrainerState(global_step=30))

    assert events == ["step", "stop", "barrier", "stop", "barrier", "wait", "barrier"]
    assert stop_attempts == 2
    assert callback._profiler_stopped is True
    assert any("scheduled stop failed" in warning for warning in warnings)


def test_npu_profile_initialization_error_is_nonfatal(monkeypatch, tmp_path):
    warnings = []
    profile_config = SimpleNamespace(
        enable=True,
        start_step=5,
        end_step=6,
        trace_dir=str(tmp_path),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        npu_analysis_mode="offline",
        this_rank=True,
    )
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(
        args=SimpleNamespace(train=SimpleNamespace(profile=profile_config, global_rank=0))
    )
    monkeypatch.setattr(trace_callback.helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(
        trace_callback.helper,
        "create_profiler",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("profiler start failed")),
    )
    monkeypatch.setattr(trace_callback.logger, "warning", warnings.append)

    callback.on_train_begin(TrainerState(global_step=0))

    assert callback.profiler is None
    assert callback._profile_active is True
    assert callback._profiler_failed is True
    assert callback._profiler_stopped is True
    assert any("training will continue" in warning and "profiler start failed" in warning for warning in warnings)


def test_npu_profile_logs_full_step_and_finalize_breakdown(monkeypatch):
    events = []
    logs = []
    profile_config = SimpleNamespace(
        enable=True,
        npu_analysis_mode="async",
        end_step=6,
        this_rank=True,
    )
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(
        args=SimpleNamespace(train=SimpleNamespace(profile=profile_config, global_rank=0))
    )
    callback._profile_active = True
    callback._profile_timing_start_step = 5
    callback.profiler = SimpleNamespace(
        _veomni_npu_analysis_mode="async",
        step=lambda: events.append("step"),
        stop=lambda: events.append("stop"),
    )
    clock = iter([1.0, 2.0, 2.1, 3.0, 3.2, 4.0, 4.3, 5.0])

    monkeypatch.setattr(trace_callback.helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(trace_callback.dist, "is_available", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(trace_callback.time, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(trace_callback.logger, "info", logs.append)
    monkeypatch.setattr(trace_callback.logger, "info_rank0", logs.append)

    callback.on_step_begin(TrainerState(global_step=5))
    callback.on_step_end(TrainerState(global_step=5))

    assert events == ["barrier", "step", "barrier"]
    assert len(logs) == 1
    assert "mode=async" in logs[0]
    assert "total_seconds=4.000000" in logs[0]
    assert "pre_barrier_seconds=0.100000" in logs[0]
    assert "profiler_step_seconds=0.200000" in logs[0]
    assert "post_barrier_seconds=0.300000" in logs[0]


def test_npu_profile_timing_skips_steps_outside_profile_window(monkeypatch):
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(
        args=SimpleNamespace(
            train=SimpleNamespace(
                profile=SimpleNamespace(enable=True, npu_analysis_mode="offline", end_step=6),
                global_rank=0,
            )
        )
    )
    callback.profiler = None
    callback._profile_active = True
    callback._profile_timing_start_step = 4
    callback._step_started_at = None
    monkeypatch.setattr(trace_callback.helper, "IS_NPU_AVAILABLE", True)

    callback.on_step_begin(TrainerState(global_step=3))
    assert callback._step_started_at is None

    callback.on_step_begin(TrainerState(global_step=4))
    assert callback._step_started_at is not None

    callback._step_started_at = None
    callback.on_step_begin(TrainerState(global_step=7))
    assert callback._step_started_at is None


def test_npu_profile_stops_without_finalize_barrier_at_end_step(monkeypatch):
    events = []
    profile_config = SimpleNamespace(enable=True, npu_analysis_mode="async", end_step=6, this_rank=True)
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(args=SimpleNamespace(train=SimpleNamespace(profile=profile_config)))
    callback._profile_active = True
    callback.profiler = SimpleNamespace(step=lambda: events.append("step"), stop=lambda: events.append("stop"))

    monkeypatch.setattr(trace_callback.helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(trace_callback.dist, "is_available", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "barrier", lambda: events.append("barrier"))

    callback.on_step_end(TrainerState(global_step=6))

    assert events == ["step", "stop"]


def test_npu_profile_does_not_synchronize_before_finalize_step(monkeypatch):
    events = []
    profile_config = SimpleNamespace(enable=True, npu_analysis_mode="offline", end_step=6, this_rank=True)
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(args=SimpleNamespace(train=SimpleNamespace(profile=profile_config)))
    callback._profile_active = True
    callback.profiler = SimpleNamespace(step=lambda: events.append("step"), stop=lambda: events.append("stop"))

    monkeypatch.setattr(trace_callback.helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(trace_callback.dist, "is_available", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "barrier", lambda: events.append("barrier"))

    callback.on_step_end(TrainerState(global_step=4))

    assert events == ["step"]


def test_cuda_profile_does_not_use_npu_finalize_barrier(monkeypatch):
    events = []
    profile_config = SimpleNamespace(enable=True, npu_analysis_mode="async", end_step=6, this_rank=True)
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(args=SimpleNamespace(train=SimpleNamespace(profile=profile_config)))
    callback._profile_active = True
    callback.profiler = SimpleNamespace(step=lambda: events.append("step"), stop=lambda: events.append("stop"))

    monkeypatch.setattr(trace_callback.helper, "IS_NPU_AVAILABLE", False)
    monkeypatch.setattr(trace_callback.dist, "is_available", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "barrier", lambda: events.append("barrier"))

    callback.on_step_end(TrainerState(global_step=5))

    assert events == ["step"]


def test_npu_profile_train_end_stops_early_window_and_waits_for_sidecar(monkeypatch):
    events = []
    logs = []
    profile_config = SimpleNamespace(enable=True, npu_analysis_mode="offline", end_step=20, this_rank=True)
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(
        args=SimpleNamespace(train=SimpleNamespace(profile=profile_config, global_rank=0))
    )
    callback._profile_active = True
    callback._profiler_stopped = False
    callback.profiler = SimpleNamespace(
        _veomni_npu_analysis_mode="offline",
        stop=lambda: events.append("stop"),
    )
    monkeypatch.setattr(trace_callback.helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(
        trace_callback.helper, "wait_npu_profile_sidecars", lambda profiler, **kwargs: events.append("wait")
    )
    monkeypatch.setattr(trace_callback.dist, "is_available", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(trace_callback.logger, "info_rank0", logs.append)

    callback.on_train_end(TrainerState(global_step=10))

    assert events == ["barrier", "stop", "barrier", "wait", "barrier"]
    assert callback._profiler_stopped is True
    assert callback._profile_active is False
    assert any("NPU_PROFILE_TRAIN_END mode=offline step=10" in message for message in logs)


def test_npu_profile_train_end_synchronizes_unprofiled_rank(monkeypatch):
    events = []
    profile_config = SimpleNamespace(enable=True, npu_analysis_mode="offline", end_step=20, this_rank=False)
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(
        args=SimpleNamespace(train=SimpleNamespace(profile=profile_config, global_rank=1))
    )
    callback._profile_active = True
    callback._profile_cleanup_barrier_required = True
    callback._profiler_stopped = True
    callback.profiler = None

    monkeypatch.setattr(trace_callback.helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(trace_callback.dist, "is_available", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(trace_callback.logger, "info_rank0", lambda message: None)

    callback.on_train_end(TrainerState(global_step=10))

    assert events == ["barrier", "barrier", "barrier"]


def test_npu_profile_train_end_does_not_stop_twice(monkeypatch):
    events = []
    profile_config = SimpleNamespace(enable=True, npu_analysis_mode="async", end_step=6, this_rank=True)
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(
        args=SimpleNamespace(train=SimpleNamespace(profile=profile_config, global_rank=0))
    )
    callback._profile_active = False
    callback._profiler_stopped = True
    callback.profiler = SimpleNamespace(
        _veomni_npu_analysis_mode="async",
        stop=lambda: pytest.fail("profiler already stopped"),
    )
    monkeypatch.setattr(trace_callback.helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(
        trace_callback.helper, "wait_npu_profile_sidecars", lambda profiler, **kwargs: events.append("wait")
    )
    monkeypatch.setattr(trace_callback.logger, "info_rank0", lambda message: None)

    callback.on_train_end(TrainerState(global_step=30))

    assert events == ["wait"]


def test_npu_profile_train_end_keeps_cleanup_barrier_after_profile_window(monkeypatch):
    events = []
    profile_config = SimpleNamespace(enable=True, npu_analysis_mode="offline", end_step=6, this_rank=True)
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(
        args=SimpleNamespace(train=SimpleNamespace(profile=profile_config, global_rank=0))
    )
    callback._profile_active = False
    callback._profile_cleanup_barrier_required = True
    callback._profiler_stopped = True
    callback.profiler = SimpleNamespace(_veomni_npu_analysis_mode="offline")
    monkeypatch.setattr(trace_callback.helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(
        trace_callback.helper, "wait_npu_profile_sidecars", lambda profiler, **kwargs: events.append("wait")
    )
    monkeypatch.setattr(trace_callback.dist, "is_available", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(trace_callback.logger, "info_rank0", lambda message: None)

    callback.on_train_end(TrainerState(global_step=30))

    assert events == ["barrier", "barrier", "wait", "barrier"]
    assert callback._profile_cleanup_barrier_required is False


def test_npu_profile_train_end_sidecar_error_still_releases_barrier(monkeypatch):
    events = []
    warnings = []
    profile_config = SimpleNamespace(enable=True, npu_analysis_mode="offline", end_step=20, this_rank=True)
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(
        args=SimpleNamespace(train=SimpleNamespace(profile=profile_config, global_rank=0))
    )
    callback._profile_active = True
    callback._profile_cleanup_barrier_required = True
    callback._profiler_stopped = True
    callback.profiler = SimpleNamespace(_veomni_npu_analysis_mode="offline")

    def fail_wait(*args, **kwargs):
        events.append("wait")
        raise RuntimeError("sidecar wait failed")

    monkeypatch.setattr(trace_callback.helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(trace_callback.helper, "wait_npu_profile_sidecars", fail_wait)
    monkeypatch.setattr(trace_callback.dist, "is_available", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(trace_callback.logger, "warning", warnings.append)
    monkeypatch.setattr(trace_callback.logger, "info_rank0", lambda message: None)

    callback.on_train_end(TrainerState(global_step=10))

    assert events == ["barrier", "barrier", "wait", "barrier"]
    assert callback._profile_cleanup_barrier_required is False
    assert callback._profiler_failed is True
    assert any("sidecar wait failed" in warning for warning in warnings)


def test_npu_profile_train_end_stop_error_is_nonfatal_and_releases_barrier(monkeypatch):
    events = []
    warnings = []
    profile_config = SimpleNamespace(enable=True, npu_analysis_mode="offline", end_step=20, this_rank=True)
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(
        args=SimpleNamespace(train=SimpleNamespace(profile=profile_config, global_rank=0))
    )
    callback._profile_active = True
    callback._profiler_stopped = False
    callback._profiler_failed = False

    def fail_stop():
        events.append("stop")
        raise RuntimeError("profiler cleanup failed")

    callback.profiler = SimpleNamespace(_veomni_npu_analysis_mode="offline", stop=fail_stop)
    monkeypatch.setattr(trace_callback.helper, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(
        trace_callback.helper, "wait_npu_profile_sidecars", lambda profiler, **kwargs: events.append("wait")
    )
    monkeypatch.setattr(trace_callback.dist, "is_available", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(trace_callback.dist, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(trace_callback.logger, "warning", warnings.append)
    monkeypatch.setattr(trace_callback.logger, "info_rank0", lambda message: None)

    callback.on_train_end(TrainerState(global_step=10))

    assert events == ["barrier", "stop", "barrier", "wait", "barrier"]
    assert callback._profile_active is False
    assert callback._profiler_failed is True
    assert callback._profiler_stopped is True
    assert any("training completion will continue" in warning for warning in warnings)


def test_profile_schedule_finalizes_at_end_step_minus_one():
    handler_steps = []
    current_global_step = [0]
    profiler = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        schedule=torch.profiler.schedule(wait=3, warmup=1, active=1, repeat=1),
        on_trace_ready=lambda _: handler_steps.append(current_global_step[0]),
        acc_events=True,
    )
    profiler.start()
    for step in range(1, 6):
        current_global_step[0] = step
        profiler.step()
    profiler.stop()

    # create_profiler(start_step=5, end_step=6) builds wait=3,
    # warmup=1, active=1. Exiting RECORD_AND_SAVE invokes the handler in
    # profiler.step() at global step 5, i.e. end_step - 1.
    assert handler_steps == [5]


def test_profile_callback_rebases_absolute_steps_after_resume(monkeypatch, tmp_path):
    create_calls = []
    profiler = SimpleNamespace(start=lambda: None)
    profile_config = SimpleNamespace(
        enable=True,
        start_step=5,
        end_step=6,
        trace_dir=str(tmp_path),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        npu_analysis_mode="offline",
        this_rank=True,
    )
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(
        args=SimpleNamespace(train=SimpleNamespace(profile=profile_config, global_rank=0))
    )

    monkeypatch.setattr(
        trace_callback.helper,
        "create_profiler",
        lambda **kwargs: (create_calls.append(kwargs), profiler)[1],
    )

    callback.on_train_begin(TrainerState(global_step=4))

    assert callback._profile_active is True
    assert create_calls[0]["start_step"] == 1
    assert create_calls[0]["end_step"] == 2


def test_base_trainer_preserves_declared_callback_order_for_profile_resume(monkeypatch):
    from veomni.trainer import base as base_mod
    from veomni.trainer.base import BaseTrainer

    events = []

    class _StubFactory:
        def __init__(self, name):
            self.name = name

        def __call__(self, trainer):
            callback = SimpleNamespace(name=self.name)

            def on_train_begin(state, _name=self.name):
                events.append((_name, state.global_step))
                if _name == "global_state":
                    state.global_step = 4

            callback.on_train_begin = on_train_begin
            return callback

    for class_name, hook_name in (
        ("EnvironMeterCallback", "environ"),
        ("TqdmCallback", "tqdm"),
        ("WandbTraceCallback", "wandb"),
        ("ProfileTraceCallback", "profile"),
        ("CheckpointCallback", "checkpoint"),
        ("GlobalStateCallback", "global_state"),
        ("EvaluateCallback", "evaluate"),
        ("MoERouterMonitorCallback", "moe"),
        ("ChannelLossCallback", "channel"),
    ):
        monkeypatch.setattr(base_mod, class_name, _StubFactory(hook_name))

    trainer = object.__new__(BaseTrainer)
    trainer.args = SimpleNamespace(model=SimpleNamespace(lora_config=None))
    trainer._init_callbacks()

    assert trainer._callbacks.index(trainer.profile_callback) > trainer._callbacks.index(trainer.global_state_callback)
    assert trainer._callbacks[-1] is trainer.profile_callback

    trainer.on_train_begin()

    names = [name for name, _ in events]
    assert names.index("profile") > names.index("global_state")
    assert events[names.index("profile")][1] == 4


def test_omni_trainer_restores_cursor_before_profile_initialization(monkeypatch, tmp_path):
    from veomni.trainer.omni import omni_trainer as omni_mod

    events = []
    profiler_args = []

    def stub_factory(name):
        def create(trainer):
            def on_train_begin(state):
                events.append((name, state.global_step))
                if name == "global_state":
                    state.global_step = 4

            return SimpleNamespace(on_train_begin=on_train_begin)

        return create

    for class_name, name in (
        ("OmniStepMetricsCallback", "metrics"),
        ("TqdmCallback", "tqdm"),
        ("WandbTraceCallback", "wandb"),
        ("GraphProfileCallback", "graph"),
        ("CheckpointCallback", "checkpoint"),
        ("GlobalStateCallback", "global_state"),
        ("EvaluateCallback", "evaluate"),
    ):
        monkeypatch.setattr(omni_mod, class_name, stub_factory(name))

    # Exercise the real profile lifecycle without initializing a device mesh.
    def profile_factory(trainer):
        callback = object.__new__(trace_callback.ProfileTraceCallback)
        callback.trainer = trainer
        return callback

    monkeypatch.setattr(omni_mod, "ProfileTraceCallback", profile_factory)
    monkeypatch.setattr(
        trace_callback.helper,
        "create_profiler",
        lambda **kwargs: profiler_args.append(kwargs) or SimpleNamespace(start=lambda: None),
    )
    trainer = object.__new__(omni_mod.OmniTrainer)
    profile = ProfileConfig(enable=True, start_step=5, end_step=6, trace_dir=str(tmp_path))
    profile.this_rank = True
    trainer.args = SimpleNamespace(train=SimpleNamespace(profile=profile, global_rank=0))
    trainer._init_callbacks()
    assert trainer._callbacks[-1] is trainer.profile_callback
    trainer.on_train_begin()
    assert events.index(("checkpoint", 0)) < events.index(("global_state", 0))
    assert trainer.state.global_step == 4
    assert profiler_args[0]["start_step"] == 1
    assert profiler_args[0]["end_step"] == 2


def test_profile_callback_skips_elapsed_window(monkeypatch):
    warnings = []
    profile_config = SimpleNamespace(enable=True, start_step=5, end_step=6, this_rank=True)
    callback = object.__new__(trace_callback.ProfileTraceCallback)
    callback.trainer = SimpleNamespace(args=SimpleNamespace(train=SimpleNamespace(profile=profile_config)))

    monkeypatch.setattr(trace_callback.logger, "warning_rank0", warnings.append)
    monkeypatch.setattr(trace_callback.helper, "create_profiler", lambda **kwargs: pytest.fail("window elapsed"))

    callback.on_train_begin(TrainerState(global_step=5))

    assert callback._profile_active is False
    assert callback.profiler is None
    assert warnings == ["Profiling window [5, 6) has no remaining steps after global step 5; profiling is skipped."]


@pytest.mark.parametrize("backend", ["cuda", "mlu"])
def test_non_npu_trace_upload_timeout_is_nonfatal(monkeypatch, tmp_path, backend):
    warnings, commands = [], []
    fake_profiler = SimpleNamespace(
        ProfilerActivity=SimpleNamespace(CPU="cpu", CUDA="cuda", MLU="mlu"),
        schedule=lambda **kwargs: kwargs,
        profile=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", False)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", backend == "cuda")
    monkeypatch.setattr(helper, "IS_MLU_AVAILABLE", backend == "mlu")
    monkeypatch.setattr(helper, "VEOMNI_UPLOAD_CMD", "upload-trace {trace}")
    monkeypatch.setattr(helper.torch, "profiler", fake_profiler)
    monkeypatch.setattr(
        helper, "get_torch_device", lambda: SimpleNamespace(memory=SimpleNamespace(_dump_snapshot=lambda _: None))
    )
    monkeypatch.setattr(helper.logger, "warning", warnings.append)

    def timeout(command, **kwargs):
        commands.append((command, kwargs))
        raise helper.subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(helper.subprocess, "run", timeout)
    profiler = helper.create_profiler(1, 2, str(tmp_path), False, False, False, False, 0)
    profiler.on_trace_ready(SimpleNamespace(export_chrome_trace=lambda _: None))
    assert len(commands) == 1
    assert commands[0][1] == {"check": True, "timeout": 300}
    assert commands[0][0][0] == "upload-trace"
    assert any("failed to upload trace file" in warning for warning in warnings)


@pytest.mark.parametrize("backend", ["cuda", "mlu"])
@pytest.mark.parametrize("profile_memory", [False, True])
def test_non_npu_profiler_records_allocator_history(monkeypatch, tmp_path, backend, profile_memory):
    events = []
    inner = SimpleNamespace(start=lambda: events.append("start"), stop=lambda: events.append("stop"))
    fake_profiler = SimpleNamespace(
        ProfilerActivity=SimpleNamespace(CPU="cpu", CUDA="cuda", MLU="mlu"),
        schedule=lambda **kwargs: kwargs,
        profile=lambda **kwargs: inner,
    )
    monkeypatch.setattr(helper, "IS_NPU_AVAILABLE", False)
    monkeypatch.setattr(helper, "IS_CUDA_AVAILABLE", backend == "cuda")
    monkeypatch.setattr(helper, "IS_MLU_AVAILABLE", backend == "mlu")
    monkeypatch.setattr(helper, "get_device_type", lambda: backend)
    monkeypatch.setattr(helper.torch, "profiler", fake_profiler)
    monkeypatch.setattr(
        helper,
        "get_torch_device",
        lambda: SimpleNamespace(memory=SimpleNamespace(_record_memory_history=lambda **kw: events.append(kw))),
    )
    profiler = helper.create_profiler(
        start_step=1,
        end_step=2,
        trace_dir=str(tmp_path),
        record_shapes=False,
        profile_memory=profile_memory,
        with_stack=False,
        with_modules=False,
        global_rank=0,
    )
    profiler.start()
    profiler.stop()
    history_kwargs = {"enabled": "all", "context": "state"} if backend == "cuda" else {"enabled": "all"}
    assert events == (["start", history_kwargs, "stop", {"enabled": None}] if profile_memory else ["start", "stop"])
