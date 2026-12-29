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

"""``OmniModuleRuntime`` is a ``VeOmniModelRuntime``.

What is tested here is the seam, not the build: that the omni runtime reuses the
base build sequence, and that the handful of places a *module* legitimately
differs from a standalone model are the places that override it.
"""

from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace

import pytest
import torch.nn as nn
from torch.utils.checkpoint import noop_context_fn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments import GradientCheckpointingConfig, MixedPrecisionConfig
from veomni.distributed import parallel_state
from veomni.distributed.parallel_state import ParallelState, use_parallel_state
from veomni.models.model_runtime import VeOmniModelRuntime
from veomni.models.seed_omni import omni_module_runtime
from veomni.models.seed_omni.mixins.offline_encoding_mixin import OfflineEncodingMixin
from veomni.models.seed_omni.omni_module_runtime import OmniModuleRuntime
from veomni.utils import recompute_utils


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _fsdp(
    scope: str, mode: str = "fsdp2", *, compile_enable: bool = False, compile_dynamic: bool = False
) -> SimpleNamespace:
    """A minimal ``AcceleratorConfig`` stand-in.

    ``torch_compile`` defaults to disabled: these tests are about the wrap and
    the per-module steps, and leaving compile off keeps
    ``_build_parallelized_model`` from reaching for the compiler.
    """
    return SimpleNamespace(
        fsdp_config=SimpleNamespace(
            fsdp_scope=scope,
            fsdp_mode=mode,
            reshard_after_forward=True,
            mixed_precision=MixedPrecisionConfig(enable=False),
        ),
        torch_compile=SimpleNamespace(
            enable=compile_enable, backend="inductor", mode=None, fullgraph=True, dynamic=compile_dynamic
        ),
    )


def _unbuilt(model: nn.Module | None = None, **args_fields) -> OmniModuleRuntime:
    """A OmniModuleRuntime with its fields set but no build run."""
    args_fields.setdefault("accelerator", _fsdp("module"))
    args_fields.setdefault("basic_modules", [])
    runtime = OmniModuleRuntime.__new__(OmniModuleRuntime)
    runtime._global_accelerator = _fsdp("module")
    runtime.model = model
    runtime.model_name = "vision_encoder"
    runtime.args = SimpleNamespace(model_path="/tmp/hf-model", lora_config=None, **args_fields)
    runtime.train_args = None
    return runtime


def test_module_runtime_is_a_model_runtime():
    assert issubclass(OmniModuleRuntime, VeOmniModelRuntime)


@pytest.mark.parametrize(
    "enabled,persistent_dim,expected", [(False, None, False), (True, None, True), (True, 1, False)]
)
def test_module_scope_applies_canonical_checkpoint_plan_after_wrap(monkeypatch, enabled, persistent_dim, expected):
    from torch.distributed.tensor import Shard

    spec = SimpleNamespace(placement=Shard(0), persistent_fsdp_shard_dim=persistent_dim, checkpoint_layout_v2=False)
    model = nn.Linear(2, 2)
    model._fqn2spec_info = {"weight": spec}
    for step in (
        "setup",
        "_build_model_assets",
        "_freeze_model_module",
        "_build_parallelized_model",
        "build_checkpoint",
    ):
        monkeypatch.setattr(OmniModuleRuntime, step, lambda self, *a, **k: None)
    monkeypatch.setattr(OmniModuleRuntime, "_build_model", lambda self: setattr(self, "model", model))
    monkeypatch.setattr(OmniModuleRuntime, "_build_optimizer_checked", lambda self: None)
    monkeypatch.setattr(OmniModuleRuntime, "_scoped", lambda self: nullcontext())
    monkeypatch.setattr(
        "veomni.models.model_runtime.get_parallel_state_by_name",
        lambda name: SimpleNamespace(any_extra_parallel_enabled=True),
    )
    train = SimpleNamespace(
        training_task="online_training",
        checkpoint=SimpleNamespace(load_path=None, extra_parallel_canonical_layout=enabled),
    )
    OmniModuleRuntime(
        SimpleNamespace(accelerator=_fsdp("module")),
        "vision_encoder",
        module_config=SimpleNamespace(),
        global_accelerator=_fsdp("module"),
        train_args=train,
    )
    assert spec.checkpoint_layout_v2 is expected


def test_canonical_checkpoint_layout_rejects_missing_required_plan():
    from veomni.models.model_runtime import _configure_extra_parallel_checkpoint_layout

    checkpoint = SimpleNamespace(extra_parallel_canonical_layout=True)
    with pytest.raises(RuntimeError, match="requires an ExtraParallel model plan"):
        _configure_extra_parallel_checkpoint_layout(nn.Linear(2, 2), checkpoint, require_plan=True)
    _configure_extra_parallel_checkpoint_layout(nn.Linear(2, 2), checkpoint, require_plan=False)


def test_module_scope_active_plan_without_wrapped_specs_fails_before_optimizer(monkeypatch):
    from torch.distributed.tensor import Shard

    from veomni.distributed.parallel_plan import ParallelPlan

    model = nn.Linear(2, 2)
    model.get_parallel_plan = lambda: ParallelPlan(extra_parallel_plan={"ep": {"weight": Shard(0)}})
    for step in (
        "setup",
        "_build_model_assets",
        "_freeze_model_module",
        "_build_parallelized_model",
        "build_checkpoint",
    ):
        monkeypatch.setattr(OmniModuleRuntime, step, lambda self, *a, **k: None)
    monkeypatch.setattr(OmniModuleRuntime, "_build_model", lambda self: setattr(self, "model", model))
    called = []
    monkeypatch.setattr(OmniModuleRuntime, "_build_optimizer_checked", lambda self: called.append(True))
    monkeypatch.setattr(OmniModuleRuntime, "_scoped", lambda self: nullcontext())
    state = SimpleNamespace(
        any_extra_parallel_enabled=True,
        extra_parallel_sizes=("ep",),
        extra_parallel_enabled=lambda name: name == "ep",
    )
    monkeypatch.setattr("veomni.models.model_runtime.get_parallel_state_by_name", lambda _name: state)
    monkeypatch.setattr("veomni.distributed.torch_parallelize.get_parallel_state", lambda: state)
    train = SimpleNamespace(
        training_task="online_training",
        checkpoint=SimpleNamespace(load_path=None, extra_parallel_canonical_layout=True),
    )
    with pytest.raises(RuntimeError, match="requires an ExtraParallel model plan"):
        OmniModuleRuntime(
            SimpleNamespace(accelerator=_fsdp("module")),
            "vision_encoder",
            module_config=SimpleNamespace(),
            global_accelerator=_fsdp("module"),
            train_args=train,
        )
    assert not called


def test_omni_runtime_arguments_are_model_arguments():
    from veomni.arguments import ModelArguments
    from veomni.arguments.omni_arguments_types import OmniModelRuntimeArguments, OmniModuleRuntimeArguments

    assert issubclass(OmniModuleRuntimeArguments, ModelArguments)
    assert issubclass(OmniModelRuntimeArguments, ModelArguments)


def test_generic_module_extra_state_hooks_are_saved_and_loaded(monkeypatch):
    class ModuleWithExtraState(nn.Linear):
        def __init__(self):
            super().__init__(2, 2)
            self.saved = None

        def extra_state_dict(self):
            return {"value": 7}

        def load_extra_state_dict(self, state):
            self.saved = state

    module = ModuleWithExtraState()
    runtime = _unbuilt(module)
    monkeypatch.setattr(OmniModuleRuntime, "_scoped", lambda self: nullcontext())
    assert runtime.extra_state() == {"module_extra_state": {"value": 7}}
    runtime.load_extra_state({"module_extra_state": {"value": 9}})
    assert module.saved == {"value": 9}


def test_missing_rng_load_hook_does_not_raise(monkeypatch):
    module = nn.Linear(2, 2)
    runtime = _unbuilt(module)
    monkeypatch.setattr(OmniModuleRuntime, "_scoped", lambda self: nullcontext())
    runtime.load_extra_state({"module_rng_state": {"generator": "state"}})


def test_module_checkpoint_manager_is_a_model_checkpoint_manager():
    from veomni.models.checkpoint import ModelCheckpointManager
    from veomni.models.seed_omni.utils.checkpoint import OmniModuleCheckpointManager

    assert issubclass(OmniModuleCheckpointManager, ModelCheckpointManager)


def test_module_name_is_the_base_model_name():
    """One identity: the ParallelState registry key, the checkpoint subdir, the graph node."""
    runtime = _unbuilt()
    assert runtime.module_name == runtime.model_name == "vision_encoder"


def test_module_name_is_read_only_so_the_two_names_cannot_diverge():
    with pytest.raises(AttributeError):
        _unbuilt().module_name = "something_else"


def test_parallel_state_prefix_isolates_name_and_rejects_colon():
    runtime = _unbuilt()
    assert runtime.parallel_state_name == "vision_encoder"
    runtime._parallel_state_prefix = "ref"
    assert runtime.parallel_state_name == "ref:vision_encoder"

    for bad_prefix, bad_name in [("a:b", "c"), ("a", "b:c"), ("", "a:b")]:
        with pytest.raises(ValueError, match="must not contain ':'"):
            OmniModuleRuntime(
                args=SimpleNamespace(),
                module_name=bad_name,
                module_config=SimpleNamespace(),
                global_accelerator=SimpleNamespace(),
                parallel_state_prefix=bad_prefix,
            )


@pytest.mark.parametrize(
    "member",
    [
        "setup",  # a module's mesh is built from its accelerator like any model's
        "_setup_lora",
        "parallel_state",
    ],
)
def test_shared_build_steps_are_not_reimplemented(member):
    assert member not in vars(OmniModuleRuntime), f"{member} should be inherited, not duplicated"


@pytest.mark.parametrize(
    "method",
    [
        "_build_model",  # config lives beside the module's weights, not at the omni root
        "_build_model_assets",  # bound onto the model, because the graph calls the module
        "_freeze_model_module",  # the report has to name which module it describes
        "_build_parallelized_model",  # a custom runtime may own the wrap
        "_build_optimizer",  # frozen modules get none; scoped to the module's mesh
        "_build_lr_scheduler",
        "build_checkpoint",  # per-module manager, absent when frozen
        "clip_grad_norm",  # returns this module's norm; the orchestrator combines
        "skip_hf_weight_load",
        "on_lora_matched_nothing",  # a module the config skipped is not an error
        "save_model_assets",  # the composed root's sidecars are not a module's job
        "__call__",  # a direct forward still has to enter the module's mesh
    ],
)
def test_module_specific_steps_are_overridden(method):
    assert method in vars(OmniModuleRuntime), f"{method} must state how a module differs"


def test_build_model_uses_the_config_the_omni_config_loaded(monkeypatch):
    """A module never reads its own ``config.json``: the composed OmniConfig loaded
    it and hands it in. ``model_path`` is only where the weights live."""
    captured = {}

    def fake_build_foundation_model(**kwargs):
        captured.update(kwargs)
        model = nn.Linear(2, 2)
        model.config = SimpleNamespace()
        return model

    monkeypatch.setattr("veomni.models.build_foundation_model", fake_build_foundation_model)

    runtime = _unbuilt(
        config_path="/tmp/omni-checkpoint-root",
        model_config=None,
        ops_implementation=None,
        accelerator=SimpleNamespace(
            init_device="meta",
            fsdp_config=SimpleNamespace(
                fsdp_mode="fsdp2", fsdp_scope="module", mixed_precision=MixedPrecisionConfig(enable=False)
            ),
        ),
    )
    runtime.module_config = SimpleNamespace(model_type="fake", ops_config=None)
    runtime._build_model()

    assert captured["config_path"] is runtime.module_config
    assert captured["weights_path"] == "/tmp/hf-model"


class _CacheableModule(OfflineEncodingMixin, nn.Linear):
    pass


@pytest.mark.parametrize(
    ("training_task", "model_cls", "on_meta"),
    [
        ("offline_training", _CacheableModule, True),
        ("offline_training", nn.Linear, False),
        ("offline_embedding", _CacheableModule, False),
        ("online_training", _CacheableModule, False),
        (None, _CacheableModule, False),
    ],
)
def test_only_a_cacheable_module_is_built_on_meta_for_offline_training(monkeypatch, training_task, model_cls, on_meta):
    """``offline_training`` reads every module that mixes in ``OfflineEncodingMixin`` from the cache,
    whichever of its methods the graph names; no other module and no other task does.

    ``None`` stands for an inference build, which has no train args.
    """
    captured = {}

    def fake_build_foundation_model(**kwargs):
        captured.update(kwargs)
        model = nn.Linear(2, 2)
        model.config = SimpleNamespace()
        return model

    monkeypatch.setattr("veomni.models.build_foundation_model", fake_build_foundation_model)
    monkeypatch.setattr("veomni.models.loader.get_model_class", lambda config: model_cls)
    runtime = _offline_cache_runtime(training_task)

    assert runtime.reads_offline_cache is on_meta
    runtime._build_model()

    assert captured["init_device"] == ("meta" if on_meta else "cpu")


@pytest.mark.parametrize(("module_cls", "on_meta"), [(_CacheableModule, True), (None, False)])
def test_the_class_the_omni_registry_builds_decides_the_meta_build(monkeypatch, module_cls, on_meta):
    """The class the registry resolves (as BAGEL's VAE does) decides the meta build."""
    from veomni.models.seed_omni import OMNI_MODEL_REGISTRY

    monkeypatch.delenv("MODELING_BACKEND", raising=False)
    model_type = "offline_cache_marker_test"
    OMNI_MODEL_REGISTRY[model_type] = (lambda: module_cls) if module_cls is not None else (lambda: nn.Linear)
    try:
        runtime = _offline_cache_runtime("offline_training")
        runtime.module_config = SimpleNamespace(model_type=model_type, architectures=None)
        assert runtime.reads_offline_cache is on_meta
    finally:
        del OMNI_MODEL_REGISTRY[model_type]


def test_a_cache_reading_module_is_frozen_and_never_wrapped_trained_or_saved(monkeypatch):
    calls = []
    for step in (
        "setup",
        "_freeze_model_module",
        "_build_parallelized_model",
        "_build_optimizer",
        "build_checkpoint",
    ):
        monkeypatch.setattr(OmniModuleRuntime, step, lambda self, *a, _step=step, **k: calls.append(_step))
    monkeypatch.setattr(OmniModuleRuntime, "_build_model_assets", lambda self: None)
    monkeypatch.setattr(OmniModuleRuntime, "_scoped", lambda self: nullcontext())

    def fake_build_model(self):
        self.model = nn.Linear(2, 2)

    monkeypatch.setattr(OmniModuleRuntime, "_build_model", fake_build_model)
    monkeypatch.setattr("veomni.models.loader.get_model_class", lambda config: _CacheableModule)
    train = SimpleNamespace(training_task="offline_training", checkpoint=SimpleNamespace(load_path=None))

    runtime = OmniModuleRuntime(
        SimpleNamespace(accelerator=_fsdp("module")),
        "vae",
        module_config=SimpleNamespace(),
        global_accelerator=_fsdp("module"),
        train_args=train,
    )

    assert calls == ["setup"]
    assert not any(p.requires_grad for p in runtime.model.parameters())


def test_an_offline_embedding_run_loads_and_wraps_every_module_but_freezes_it(monkeypatch):
    """It trains nothing, so the frozen module gets no optimizer and no checkpoint manager."""
    calls = []
    for step in ("setup", "_freeze_model_module", "_build_parallelized_model"):
        monkeypatch.setattr(OmniModuleRuntime, step, lambda self, *a, _step=step, **k: calls.append(_step))
    monkeypatch.setattr(OmniModuleRuntime, "_build_model_assets", lambda self: None)
    monkeypatch.setattr(OmniModuleRuntime, "_scoped", lambda self: nullcontext())
    monkeypatch.setattr(OmniModuleRuntime, "_build_model", lambda self: setattr(self, "model", nn.Linear(2, 2)))
    train = SimpleNamespace(training_task="offline_embedding", checkpoint=SimpleNamespace(load_path=None))

    runtime = OmniModuleRuntime(
        SimpleNamespace(accelerator=_fsdp("module")),
        "llm",
        module_config=SimpleNamespace(),
        global_accelerator=_fsdp("module"),
        train_args=train,
    )

    assert calls == [
        "setup",
        "_freeze_model_module",
        "_build_parallelized_model",
    ]
    assert not runtime.has_trainable_parameters
    assert runtime.optimizer is None
    assert getattr(runtime, "checkpoint", None) is None


def _offline_cache_runtime(training_task):
    runtime = _unbuilt(
        model_config=None,
        ops_implementation=None,
        accelerator=SimpleNamespace(
            init_device="cpu",
            fsdp_config=SimpleNamespace(
                fsdp_mode="fsdp2", fsdp_scope="module", mixed_precision=MixedPrecisionConfig(enable=False)
            ),
        ),
    )
    runtime.module_config = SimpleNamespace(model_type="fake", ops_config=None)
    if training_task is not None:
        runtime.train_args = SimpleNamespace(training_task=training_task)
    return runtime


# The base declares these as class attributes defaulting to ``None``, so a test
# asserting ``is None`` after the call would pass even if the builder did nothing.
# Seeding a sentinel makes the assertion carry the signal.
_UNSET = object()


def test_a_frozen_module_builds_no_optimizer():
    runtime = _unbuilt(nn.Linear(2, 2).requires_grad_(False))
    runtime.optimizer = _UNSET

    runtime._build_optimizer()

    assert runtime.optimizer is _UNSET, "the builder must return before touching the optimizer"


def test_a_frozen_module_builds_no_lr_scheduler():
    runtime = _unbuilt(nn.Linear(2, 2).requires_grad_(False))
    runtime.lr_scheduler = _UNSET

    runtime._build_lr_scheduler(total_steps=100)

    assert runtime.lr_scheduler is _UNSET


def test_a_frozen_module_gets_no_checkpoint_manager():
    runtime = _unbuilt(nn.Linear(2, 2).requires_grad_(False))
    runtime.checkpoint = _UNSET

    runtime.build_checkpoint()

    assert runtime.checkpoint is None
    assert runtime.has_trainable_parameters is False


def test_a_trainable_module_does_get_a_checkpoint_manager(monkeypatch):
    """The frozen carve-out must be a carve-out, not the only path."""
    built = []
    monkeypatch.setattr(
        "veomni.models.seed_omni.omni_module_runtime.OmniModuleCheckpointManager",
        lambda runtime: built.append(runtime) or "manager",
    )

    runtime = _unbuilt(nn.Linear(2, 2))
    runtime.build_checkpoint()

    assert runtime.checkpoint == "manager"
    assert built == [runtime]


def test_the_real_checkpoint_manager_reads_the_modules_train_args():
    """The base manager reads ``runtime.train_args``; a module that stored its
    training args under another name would resolve it on the wrapped model."""
    from veomni.models.seed_omni.utils.checkpoint import OmniModuleCheckpointManager

    runtime = _unbuilt(nn.Linear(2, 2), accelerator=_fsdp("module"))
    checkpoint = SimpleNamespace(manager="dcp", load_path=None)
    runtime.train_args = SimpleNamespace(checkpoint=checkpoint)

    manager = OmniModuleCheckpointManager(runtime)

    assert manager.config is checkpoint
    assert manager.module_name == "vision_encoder"


def test_the_module_checkpoint_manager_nests_every_artifact_under_the_module(monkeypatch):
    """The base stops at the step directory; only the module manager adds a level."""
    from veomni.models.seed_omni.utils.checkpoint import OmniModuleCheckpointManager
    from veomni.trainer.callbacks import TrainerState

    runtime = _unbuilt(nn.Linear(2, 2), accelerator=_fsdp("module"))
    checkpoint = SimpleNamespace(manager="dcp", load_path=None, save_path="/run", model_assets_dir="/out/model_assets")
    runtime.train_args = SimpleNamespace(checkpoint=checkpoint)
    runtime.args.lora_config = None
    monkeypatch.setattr(OmniModuleRuntime, "parallel_state", property(lambda self: "vision_ps"))

    manager = OmniModuleCheckpointManager(runtime)
    state = TrainerState(global_step=3)

    assert manager.save_dir(state) == "/run/global_step_3/model/vision_encoder"
    assert manager.weights_dir(state) == "/run/global_step_3/model/vision_encoder/ckpt"
    assert manager.hf_export_dir(state) == "/run/global_step_3/hf_ckpt/vision_encoder"
    assert manager.lora_export_dir(state) == "/run/global_step_3/lora_ckpt/vision_encoder"
    assert manager.assets_dir() == "/out/model_assets/vision_encoder"
    assert manager._checkpointer_kwargs() == {
        "trainable_only": False,
        "parallel_state": "vision_ps",
        "module": "vision_encoder",
    }


def test_the_constructor_stores_training_args_where_the_base_reads_them(monkeypatch):
    for step in (
        "setup",
        "_build_model",
        "_build_model_assets",
        "_freeze_model_module",
        "_build_parallelized_model",
        "_build_optimizer",
        "build_checkpoint",
    ):
        monkeypatch.setattr(OmniModuleRuntime, step, lambda self, *a, **k: None)
    monkeypatch.setattr(OmniModuleRuntime, "_scoped", lambda self: nullcontext())
    train = SimpleNamespace(training_task="online_training", checkpoint=SimpleNamespace(load_path=None))
    args = SimpleNamespace(accelerator=_fsdp("module"))

    runtime = OmniModuleRuntime(
        args, "vision_encoder", module_config=SimpleNamespace(), global_accelerator=_fsdp("module"), train_args=train
    )

    assert vars(runtime)["train_args"] is train


@pytest.mark.parametrize(
    ("top_level", "overlay", "wraps_omni_model"), [("model", "module", True), ("module", "model", False)]
)
def test_only_the_top_level_scope_decides_wrap_omni_model(monkeypatch, top_level, overlay, wraps_omni_model):
    """The composed wrap reads the top-level scope, so a module reading its own
    overlay would be wrapped twice, or left on meta with nothing to wrap it."""
    for step in (
        "setup",
        "_build_model",
        "_build_model_assets",
        "_freeze_model_module",
        "_build_parallelized_model",
        "_build_optimizer",
        "build_checkpoint",
    ):
        monkeypatch.setattr(OmniModuleRuntime, step, lambda self, *a, **k: None)
    monkeypatch.setattr(OmniModuleRuntime, "_scoped", lambda self: nullcontext())
    args = SimpleNamespace(accelerator=_fsdp(overlay))

    runtime = OmniModuleRuntime(
        args, "vision_encoder", module_config=SimpleNamespace(), global_accelerator=_fsdp(top_level)
    )

    assert runtime.wrap_omni_model is wraps_omni_model


def test_a_module_under_the_omni_model_wrap_applies_async_activation_offload_first(monkeypatch):
    """The patching must precede ``fully_shard``, which under ``fsdp_scope='model'`` the
    composed OmniModel runs later; the module's own parallelize step is the last chance."""
    applied = []
    monkeypatch.setattr(OmniModuleRuntime, "_apply_async_activation_offload", lambda self: applied.append(self))
    runtime = _unbuilt(nn.Linear(2, 2))
    runtime._global_accelerator = _fsdp("model")

    runtime._build_parallelized_model()

    assert applied == [runtime]


class _CheckpointableLinear(nn.Linear):
    """An HF-style model: it owns the ``gradient_checkpointing_enable`` entry point."""

    def __init__(self, log=None):
        super().__init__(2, 2)
        self.log = [] if log is None else log

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.log.append(("enable", gradient_checkpointing_kwargs))


class _RecordingParallelState:
    """Stands in for ``use_parallel_state(name)``, recording where it was entered."""

    def __init__(self, name, log):
        self.name = name
        self.log = log

    def __enter__(self):
        self.log.append(self.name)
        return self

    def __exit__(self, *exc_info):
        return False


def _recompute_accelerator(**gc_fields):
    return SimpleNamespace(
        gradient_checkpointing=GradientCheckpointingConfig(**gc_fields),
        offload_config=SimpleNamespace(enable_activation=False, enable_async_activation=False),
        # `_build_recompute_policy` asks the resolved compile config, not the raw
        # switch, so the fixture carries the fields that resolution reads.
        torch_compile=SimpleNamespace(enable=False, backend="inductor", mode=None, fullgraph=True, dynamic=None),
        fsdp_config=SimpleNamespace(fsdp_mode="fsdp2"),
    )


def test_the_recompute_apply_enables_first_then_applies_the_policy(monkeypatch):
    """The module's ParallelState is folded into the policy, never armed as a second enable.

    Enabling again *after* the apply rewrites every block's entry point, which is
    how the composed path used to lose both the layer filter and SAC.
    """
    calls = []
    model = _CheckpointableLinear(calls)
    monkeypatch.setattr(
        recompute_utils,
        "apply_recompute_policy",
        lambda wrapped, policy, **kwargs: calls.append(("apply", wrapped, policy)),
    )
    accelerator = _recompute_accelerator(enable=True, recompute_layers=1, selective_recompute_layers=1)

    _unbuilt(model, accelerator=accelerator)._apply_recompute_policy()

    assert [call[0] for call in calls] == ["enable", "apply"]
    enable_kwargs = calls[0][1]
    assert enable_kwargs["use_reentrant"] is False and enable_kwargs["early_stop"] is True

    _, wrapped, policy = calls[1]
    assert wrapped is model
    assert (policy.recompute_layers, policy.selective_recompute_layers) == (1, 1)
    assert isinstance(policy.recompute_context, partial)
    assert policy.recompute_context.func is use_parallel_state
    assert policy.recompute_context.args == ("vision_encoder",)


def test_the_enable_scopes_recompute_to_the_modules_parallel_state(monkeypatch):
    """Blocks the policy does not bind keep HF's function, so the enable must carry
    the module's ParallelState itself — the default config binds nothing."""
    entered = []
    model = _CheckpointableLinear()
    monkeypatch.setattr(omni_module_runtime, "use_parallel_state", lambda name: _RecordingParallelState(name, entered))
    accelerator = _recompute_accelerator(enable=True)  # the defaults: nothing is bound selectively

    _unbuilt(model, accelerator=accelerator)._apply_recompute_policy()

    context_fn = model.log[0][1]["context_fn"]
    assert context_fn is not noop_context_fn
    forward_ctx, recompute_ctx = context_fn()
    with forward_ctx:
        assert entered == []
    with recompute_ctx:
        assert entered == ["vision_encoder"]


def test_the_enable_keeps_torchs_default_without_a_parallel_state(monkeypatch):
    """A module with no state of its own has nothing to fold in."""
    model = _CheckpointableLinear()
    monkeypatch.setattr(OmniModuleRuntime, "_recompute_context", lambda self: None)
    accelerator = _recompute_accelerator(enable=True)

    _unbuilt(model, accelerator=accelerator)._apply_recompute_policy()

    assert model.log[0][1]["context_fn"] is noop_context_fn


def test_a_module_that_resolves_to_eager_does_not_claim_compile_to_the_policy(monkeypatch):
    """The policy reads the resolved config, not the launcher switch.

    A module whose own wrap is DDP resolves to ``enable=False`` even when the
    launcher asked for compile, because ``module_compile_config`` falls back to
    eager. Its recompute policy has to see that — otherwise it warns about SAC
    with torch.compile for a module that never compiles.
    """
    seen = {}
    model = _CheckpointableLinear()
    accelerator = _recompute_accelerator(enable=True)
    accelerator.torch_compile.enable = True
    accelerator.fsdp_config = SimpleNamespace(fsdp_mode="ddp")

    real_build = recompute_utils.build_policy

    def spy(**kwargs):
        seen.update(kwargs)
        return real_build(**kwargs)

    monkeypatch.setattr(recompute_utils, "build_policy", spy)
    monkeypatch.setattr(OmniModuleRuntime, "_recompute_context", lambda self: None)

    _unbuilt(model, accelerator=accelerator)._apply_recompute_policy()

    assert seen["compile_enabled"] is False


def test_a_module_that_resolves_to_compile_tells_the_policy_so(monkeypatch):
    """The same read, in the direction that keeps the warning working."""
    seen = {}
    model = _CheckpointableLinear()
    accelerator = _recompute_accelerator(enable=True)
    accelerator.torch_compile.enable = True

    real_build = recompute_utils.build_policy

    def spy(**kwargs):
        seen.update(kwargs)
        return real_build(**kwargs)

    monkeypatch.setattr(recompute_utils, "build_policy", spy)
    monkeypatch.setattr(OmniModuleRuntime, "_recompute_context", lambda self: None)

    _unbuilt(model, accelerator=accelerator)._apply_recompute_policy()

    assert seen["compile_enabled"] is True


def test_the_recompute_apply_ranks_the_stacks_by_the_modules_basic_modules(monkeypatch):
    """Ranking the block stacks is what ``basic_modules`` is for, and the composed scope
    has to rank them like the ``fsdp_scope='module'`` wrap does, or one configuration
    would bind different stacks in the two scopes."""
    seen = []
    model = _CheckpointableLinear()
    monkeypatch.setattr(
        recompute_utils,
        "apply_recompute_policy",
        lambda wrapped, policy, **kwargs: seen.append(kwargs),
    )
    accelerator = _recompute_accelerator(enable=True)

    _unbuilt(model, accelerator=accelerator, basic_modules=["BlockA"])._apply_recompute_policy()

    assert seen == [{"basic_modules": ["BlockA"]}]


def test_reentrant_checkpointing_is_rejected_for_a_scoped_module(monkeypatch):
    """Reentrant checkpointing takes no ``context_fn``, so a module that must recompute
    inside its ParallelState cannot use it: the run would recompute with the wrong state
    current. Rejected, not silently scoped out."""
    model = _CheckpointableLinear()
    accelerator = _recompute_accelerator(enable=True, enable_reentrant=True)

    with pytest.raises(ValueError, match="enable_reentrant"):
        _unbuilt(model, accelerator=accelerator)._apply_recompute_policy()

    assert model.log == []


def test_reentrant_checkpointing_is_only_rejected_while_checkpointing_is_on():
    """``enable_reentrant`` says nothing with checkpointing off: no reentrant
    checkpoint call happens, so the policy is built instead of failing the run."""
    accelerator = _recompute_accelerator(enable=False, enable_reentrant=True)

    policy = _unbuilt(accelerator=accelerator)._build_recompute_policy()

    assert policy.use_reentrant is True


def test_the_recompute_apply_is_a_no_op_when_checkpointing_is_off(monkeypatch):
    calls = []
    model = _CheckpointableLinear(calls)
    monkeypatch.setattr(recompute_utils, "apply_recompute_policy", lambda *args, **kwargs: calls.append(("apply",)))
    accelerator = SimpleNamespace(gradient_checkpointing=GradientCheckpointingConfig(enable=False))

    _unbuilt(model, accelerator=accelerator)._apply_recompute_policy()

    assert calls == []


def test_distributed_inference_prepares_precision_and_lora_before_loading_weights(monkeypatch):
    """With ``lora_config`` set the loader maps base keys onto ``base_model.model.*``;
    an unwrapped model has no such names, so its base weights would never load."""
    calls = []

    def parallelize(runtime):
        fsdp = runtime.args.accelerator.fsdp_config
        assert fsdp.mixed_precision.enable is False
        assert fsdp.low_precision_all_gather == []
        calls.append("_build_parallelized_model")

    monkeypatch.setattr(OmniModuleRuntime, "_build_parallelized_model", parallelize)
    for step in ("setup", "_build_model_assets", "_setup_lora"):
        monkeypatch.setattr(OmniModuleRuntime, step, lambda self, *a, _step=step, **k: calls.append(_step))
    monkeypatch.setattr(OmniModuleRuntime, "_build_model", lambda self: setattr(self, "model", nn.Linear(2, 2)))
    monkeypatch.setattr(OmniModuleRuntime, "_scoped", lambda self: nullcontext())
    accelerator = _fsdp("module")
    accelerator.fsdp_config.mixed_precision = MixedPrecisionConfig(enable=True)
    accelerator.fsdp_config.low_precision_all_gather = ["fp8", "mxfp8"]

    OmniModuleRuntime(
        SimpleNamespace(accelerator=accelerator),
        "llm",
        module_config=SimpleNamespace(),
        global_accelerator=accelerator,
        for_inference=True,
    )

    assert calls.index("_setup_lora") < calls.index("_build_parallelized_model")
    assert accelerator.fsdp_config.mixed_precision.enable is True
    assert accelerator.fsdp_config.low_precision_all_gather == ["fp8", "mxfp8"]


def test_a_module_the_lora_config_missed_stays_frozen_instead_of_failing():
    """A composed ``lora_config`` reaches every module, so "no targets here" is
    how it says which model to adapt — only the composer can call it an error."""
    runtime = _unbuilt(nn.Linear(2, 2))

    runtime.on_lora_matched_nothing()  # must not raise


def test_a_module_does_not_write_the_jobs_model_assets():
    with pytest.raises(NotImplementedError, match="OmniModelRuntime.save_model_assets"):
        _unbuilt(nn.Linear(2, 2)).save_model_assets()


def test_model_assets_are_read_off_the_live_model():
    """A module's sidecars are bound onto the model, so an asset bound after the
    build still reaches the HF export."""
    model = nn.Linear(2, 2)
    model.config = SimpleNamespace()
    runtime = _unbuilt(model)
    model._tokenizer = SimpleNamespace()

    assert runtime.model_assets == [model.config, model._tokenizer]


class _RecordAmbientState(nn.Module):
    """Records whichever ParallelState was current when its forward ran."""

    def __init__(self) -> None:
        super().__init__()
        self.seen = "never called"

    def forward(self, value):
        self.seen = parallel_state._PARALLEL_STATE
        return value


@pytest.fixture
def registered_state():
    """Register a distinguishable ParallelState under the runtime's module name."""
    state = ParallelState()
    parallel_state._PARALLEL_STATE_REGISTRY["vision_encoder"] = state
    try:
        yield state
    finally:
        parallel_state._PARALLEL_STATE_REGISTRY.pop("vision_encoder", None)
        parallel_state.set_parallel_state(None)


def test_a_direct_forward_runs_inside_the_modules_own_parallel_state(registered_state):
    """Attention resolves its all-to-all group from the *current* state, so an
    unscoped forward under Ulysses SP would communicate over the wrong ranks —
    silent corruption, not an error."""
    model = _RecordAmbientState()
    runtime = _unbuilt(model)
    orchestrator_state = ParallelState()
    parallel_state.set_parallel_state(orchestrator_state)

    assert runtime(7) == 7
    assert model.seen is registered_state
    assert parallel_state._PARALLEL_STATE is orchestrator_state, "the ambient state must be restored"


def test_an_eager_inference_module_forwards_without_a_parallel_state(monkeypatch):
    """An eager-inference module never runs ``setup``, so it has no state to
    enter; its scope is a no-op rather than a registry lookup that would fail."""
    model = _RecordAmbientState()
    monkeypatch.setattr(OmniModuleRuntime, "_init_eager_inference", lambda self: setattr(self, "model", model))
    args = SimpleNamespace(
        accelerator=SimpleNamespace(
            fsdp_config=SimpleNamespace(fsdp_mode="eager", mixed_precision=MixedPrecisionConfig(enable=False))
        )
    )

    runtime = OmniModuleRuntime(
        args, "vision_encoder", module_config=SimpleNamespace(), global_accelerator=_fsdp("module"), for_inference=True
    )

    assert "vision_encoder" not in parallel_state._PARALLEL_STATE_REGISTRY
    assert runtime(7) == 7
    assert model.seen != "never called"


def test_a_frozen_module_has_no_async_save_to_drain():
    runtime = OmniModuleRuntime.__new__(OmniModuleRuntime)
    runtime.checkpoint = None

    runtime.wait_for_pending_save()


# ---------------------------------------------------------------- compile gate
#
# `module_compile_config` reads the accelerator only: the run switch, the wrap
# mode, and (under `fsdp_scope='model'`) the launcher's mode. There is no
# per-model capability flag — what compiles is decided by the config.


def _compile_accelerator(*, enable=True, dynamic=False, fsdp_mode="fsdp2", mode=None):
    return SimpleNamespace(
        torch_compile=SimpleNamespace(enable=enable, backend="inductor", mode=mode, fullgraph=True, dynamic=dynamic),
        fsdp_config=SimpleNamespace(fsdp_mode=fsdp_mode),
    )


@pytest.mark.parametrize(
    ("run_enable", "dynamic", "fsdp_mode", "expected"),
    [
        (True, False, "fsdp2", (True, False)),
        (True, True, "fsdp2", (True, True)),
        # Unset is the default: torch picks, so it must reach `torch.compile` as
        # None rather than being normalized to a bool.
        (True, None, "fsdp2", (True, None)),
        (False, True, "fsdp2", (False, False)),
        (False, None, "fsdp2", (False, False)),
        # ddp cannot compile: `compile_decoder_blocks` only runs under FSDP2
        (True, True, "ddp", (False, False)),
        (True, None, "ddp", (False, False)),
    ],
)
def test_module_compile_config_reads_the_accelerator(run_enable, dynamic, fsdp_mode, expected):
    """The module's config comes from its resolved accelerator, nothing else."""
    from veomni.models.seed_omni.omni_module_runtime import module_compile_config

    config = module_compile_config(_compile_accelerator(enable=run_enable, dynamic=dynamic, fsdp_mode=fsdp_mode))

    assert (config.enable, config.dynamic) == expected


def test_a_module_under_ddp_stays_eager_rather_than_failing_its_wrap():
    """The shipped Janus launcher puts ``janus_siglip`` on DDP."""
    from veomni.models.seed_omni.omni_module_runtime import module_compile_config

    config = module_compile_config(_compile_accelerator(enable=True, dynamic=True, fsdp_mode="ddp"))
    assert config.enable is False


def test_the_launcher_gate_applies_only_when_the_composed_model_owns_the_wrap():
    """A `fsdp2` module under a `ddp` launcher compiles when it owns its own wrap.

    Under `fsdp_scope='module'` the module's own overlay *is* its wrap, so the
    launcher's `fsdp_mode` is irrelevant. Under `fsdp_scope='model'` the composed
    `OmniModel` wraps and validates the top-level accelerator, so it decides.
    """
    from veomni.models.seed_omni.omni_module_runtime import module_compile_config

    module_acc = _compile_accelerator(enable=True)
    ddp_launcher = SimpleNamespace(fsdp_config=SimpleNamespace(fsdp_scope="module", fsdp_mode="ddp"))

    assert module_compile_config(module_acc).enable is True
    assert module_compile_config(module_acc, global_accelerator=ddp_launcher).enable is False


def test_a_composed_wrap_module_leaves_the_wrap_to_the_composed_model(monkeypatch):
    """Under `fsdp_scope='model'` the module applies what precedes the wrap and returns.

    The base build both compiles and wraps in one go, so calling it here would
    wrap the module twice. Nothing is compiled on this path: the launcher rejects
    `torch_compile` under this scope at parse time (`_validate_composed_wrap`), so
    the module must not reach for the compiler either.
    """
    import torch.nn as nn

    from veomni.distributed import torch_compile as tc_mod

    calls = []
    monkeypatch.setattr(tc_mod, "validate_compile_runtime", lambda *a, **k: None)
    monkeypatch.setattr(tc_mod, "compile_decoder_blocks", lambda model, config, **k: (calls.append("compiled"), 1)[1])

    class Block(nn.Module):
        def forward(self, x):
            return x

    class Mod(nn.Module):
        _no_split_modules = ["Block"]

        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Block()])

    runtime = _unbuilt(Mod())
    runtime._global_accelerator = _fsdp("model", compile_enable=True)
    runtime.args.accelerator = _fsdp("model", compile_enable=True)
    runtime._apply_async_activation_offload = lambda: calls.append("offload")

    def base(*a, **k):
        calls.append("base-build")
        raise AssertionError("the composed path must not call the base build")

    monkeypatch.setattr(type(runtime).__mro__[1], "_build_parallelized_model", base)

    runtime._build_parallelized_model()

    assert calls == ["offload"], calls


def test_composed_wrap_inference_disables_mixed_precision_on_global_accelerator(monkeypatch):
    """Under ``fsdp_scope='model'`` + ``for_inference=True``, ``mesh_accelerator`` disables mixed precision.

    The override must reach the parent wrap (``mesh_accelerator``) without being
    written back into the caller's module config: the same ``args`` object is
    reused for the training build, so mutating it would leave mixed precision
    off for a run that only asked for an inference build.
    """
    observed: dict = {}

    def fake_build_model(self):
        observed["mesh_acc"] = self.mesh_accelerator
        observed["mixed_precision_enable"] = self.mesh_accelerator.fsdp_config.mixed_precision.enable
        self.model = nn.Linear(2, 2)

    monkeypatch.setattr(OmniModuleRuntime, "setup", lambda self: None)
    monkeypatch.setattr(OmniModuleRuntime, "_scoped", lambda self: nullcontext())
    monkeypatch.setattr(OmniModuleRuntime, "_build_model", fake_build_model)
    monkeypatch.setattr(OmniModuleRuntime, "_build_model_assets", lambda self: None)
    monkeypatch.setattr(OmniModuleRuntime, "_setup_lora", lambda self: None)
    monkeypatch.setattr(OmniModuleRuntime, "_build_parallelized_model", lambda self: None)

    module_acc = SimpleNamespace(
        fsdp_config=SimpleNamespace(
            fsdp_scope="module",
            fsdp_mode="fsdp2",
            mixed_precision=SimpleNamespace(enable=True),
        )
    )
    global_acc = SimpleNamespace(
        fsdp_config=SimpleNamespace(
            fsdp_scope="model",
            fsdp_mode="fsdp2",
            mixed_precision=SimpleNamespace(enable=True),
        )
    )
    args = SimpleNamespace(accelerator=module_acc)

    OmniModuleRuntime(
        args,
        module_name="llm",
        module_config=SimpleNamespace(),
        global_accelerator=global_acc,
        for_inference=True,
    )

    assert observed["mesh_acc"] is global_acc
    assert observed["mixed_precision_enable"] is False
    # The override is applied to this module's own copy of the arguments, so the
    # caller's shared ``args`` (also used for the training build) keeps mixed
    # precision on, while the parent wrap it actually builds under is updated.
    assert module_acc.fsdp_config.mixed_precision.enable is True
    assert global_acc.fsdp_config.mixed_precision.enable is False
