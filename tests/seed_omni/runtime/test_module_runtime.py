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

"""``PretrainedOmniModule`` owns its per-module VeOmni runtime via ``VeOmniRuntimeMixin``.

Tests the behavioral seams of a SeedOmni module runtime: meta-init, offline
cache freeze, per-module checkpointing, ``extra_state`` hooks, recompute policy,
compile gate, composed-wrap deferral, ParallelState scoping, and ``_engine``
wrapper isolation from ``nn.Module._modules``.
"""

import typing
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace

import pytest
import torch.nn as nn
from torch.utils.checkpoint import noop_context_fn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments import GradientCheckpointingConfig
from veomni.distributed import parallel_state
from veomni.distributed.parallel_state import ParallelState, use_parallel_state
from veomni.models.model_runtime import VeOmniRuntimeMixin
from veomni.models.seed_omni.mixins.offline_encoding_mixin import OfflineEncodingMixin
from veomni.models.seed_omni.modules import module_modeling_base
from veomni.models.seed_omni.modules.module_configuration_base import OmniModuleConfig
from veomni.models.seed_omni.modules.module_modeling_base import (
    PretrainedOmniModule,
    module_compile_config,
)
from veomni.utils import recompute_utils


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _fsdp(
    scope: str, mode: str = "fsdp2", *, compile_enable: bool = False, compile_dynamic: bool = False
) -> SimpleNamespace:
    """A minimal ``AcceleratorConfig`` stand-in."""
    return SimpleNamespace(
        fsdp_config=SimpleNamespace(fsdp_scope=scope, fsdp_mode=mode, reshard_after_forward=True),
        torch_compile=SimpleNamespace(
            enable=compile_enable, backend="inductor", mode=None, fullgraph=True, dynamic=compile_dynamic
        ),
    )


class _StubModule(PretrainedOmniModule):
    """Minimal concrete ``PretrainedOmniModule`` with a linear layer and optional GC hook."""

    config_class = OmniModuleConfig

    def __init__(self, *, log: list | None = None, with_linear: bool = True):
        super().__init__(OmniModuleConfig(attn_implementation="eager"))
        if with_linear:
            self.proj = nn.Linear(2, 2)
        self.log = [] if log is None else log

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.log.append(("enable", gradient_checkpointing_kwargs))


def _unbuilt(inner: nn.Module | None = None, **args_fields) -> PretrainedOmniModule:
    """A ``PretrainedOmniModule`` with runtime fields populated (no build run)."""
    args_fields.setdefault("accelerator", _fsdp("module"))
    args_fields.setdefault("basic_modules", [])
    if isinstance(inner, PretrainedOmniModule):
        module = inner
    else:
        module = _StubModule(with_linear=inner is None)
        if inner is not None:
            module.set_runtime_model(inner)
    module._global_accelerator = _fsdp("module")
    module.model_name = "vision_encoder"
    module.args = SimpleNamespace(model_path="/tmp/hf-model", lora_config=None, **args_fields)
    module.train_args = None
    module._has_trainable_parameters = None
    return module


def test_pretrained_omni_module_uses_veomni_runtime_mixin():
    assert issubclass(PretrainedOmniModule, VeOmniRuntimeMixin)


def test_pretrained_omni_module_subclasses_resolve_type_hints():
    """Transformers v5 ``PreTrainedModel.__init_subclass__`` evaluates base annotations."""
    hints = typing.get_type_hints(_StubModule)
    assert isinstance(hints, dict)


def test_engine_slot_keeps_modules_and_state_dict_clean():
    """Storing a DDP/LoRA wrapper via ``set_runtime_model`` must not pollute ``_modules`` or ``state_dict``."""
    mod = _StubModule()
    assert list(mod._modules) == ["proj"]
    sd_before = set(mod.state_dict().keys())

    wrapper = nn.Sequential(mod)
    mod.set_runtime_model(wrapper)

    assert mod.runtime_model is wrapper
    assert mod.omni_module is mod
    assert list(mod._modules) == ["proj"]
    assert set(mod.state_dict().keys()) == sd_before

    mod.set_runtime_model(mod)
    assert mod._engine is None
    assert mod.runtime_model is mod


def test_omni_runtime_arguments_are_model_arguments():
    from veomni.arguments import ModelArguments
    from veomni.arguments.omni_arguments_types import OmniModelRuntimeArguments, OmniModuleRuntimeArguments

    assert issubclass(OmniModuleRuntimeArguments, ModelArguments)
    assert issubclass(OmniModelRuntimeArguments, ModelArguments)


def test_generic_module_extra_state_hooks_are_saved_and_loaded(monkeypatch):
    class ModuleWithExtraState(_StubModule):
        def __init__(self):
            super().__init__()
            self.saved = None

        def extra_state_dict(self):
            return {"value": 7}

        def load_extra_state_dict(self, state):
            self.saved = state

    module = _unbuilt(ModuleWithExtraState())
    monkeypatch.setattr(PretrainedOmniModule, "_scoped", lambda self: nullcontext())
    assert module.extra_state() == {"module_extra_state": {"value": 7}}
    module.load_extra_state({"module_extra_state": {"value": 9}})
    assert module.saved == {"value": 9}


def test_missing_rng_load_hook_does_not_raise(monkeypatch):
    module = _unbuilt()
    monkeypatch.setattr(PretrainedOmniModule, "_scoped", lambda self: nullcontext())
    module.load_extra_state({"module_rng_state": {"generator": "state"}})


def test_module_checkpoint_manager_is_a_model_checkpoint_manager():
    from veomni.models.checkpoint import ModelCheckpointManager
    from veomni.models.seed_omni.utils.checkpoint import OmniModuleCheckpointManager

    assert issubclass(OmniModuleCheckpointManager, ModelCheckpointManager)


def test_module_name_is_the_base_model_name():
    """One identity: the ParallelState registry key, the checkpoint subdir, the graph node."""
    module = _unbuilt()
    assert module.module_name == module.model_name == "vision_encoder"


def test_module_name_is_read_only_so_the_two_names_cannot_diverge():
    with pytest.raises(AttributeError):
        _unbuilt().module_name = "something_else"


def test_build_foundation_module_uses_the_config_the_omni_config_loaded(monkeypatch):
    """A module never reads its own ``config.json``: the composed OmniConfig loaded
    it and hands it in. ``model_path`` is only where the weights live."""
    captured = {}

    def fake_build_foundation_model(**kwargs):
        captured.update(kwargs)
        return _StubModule()

    monkeypatch.setattr("veomni.models.build_foundation_model", fake_build_foundation_model)

    acc = SimpleNamespace(
        init_device="meta",
        fsdp_config=SimpleNamespace(
            fsdp_mode="fsdp2", fsdp_scope="module", mixed_precision=SimpleNamespace(enable=False)
        ),
    )
    args = SimpleNamespace(model_path="/tmp/hf-model", accelerator=acc)
    module_config = SimpleNamespace(model_type="fake", ops_config=None)

    PretrainedOmniModule._build_foundation_module(
        args,
        "vision_encoder",
        module_config=module_config,
        mesh_accelerator=acc,
        reads_offline_cache=False,
    )

    assert captured["config_path"] is module_config
    assert captured["weights_path"] == "/tmp/hf-model"


class _CacheableModule(OfflineEncodingMixin, _StubModule):
    pass


def _offline_cache_module(training_task):
    module = _unbuilt(
        model_config=None,
        ops_implementation=None,
        accelerator=SimpleNamespace(
            init_device="cpu",
            fsdp_config=SimpleNamespace(
                fsdp_mode="fsdp2", fsdp_scope="module", mixed_precision=SimpleNamespace(enable=False)
            ),
        ),
    )
    module.module_config = SimpleNamespace(model_type="fake", ops_config=None)
    if training_task is not None:
        module.train_args = SimpleNamespace(training_task=training_task)
    return module


@pytest.mark.parametrize(
    ("training_task", "model_cls", "on_meta"),
    [
        ("offline_training", _CacheableModule, True),
        ("offline_training", _StubModule, False),
        ("offline_embedding", _CacheableModule, False),
        ("online_training", _CacheableModule, False),
        (None, _CacheableModule, False),
    ],
)
def test_only_a_cacheable_module_is_built_on_meta_for_offline_training(monkeypatch, training_task, model_cls, on_meta):
    """``offline_training`` reads every module that mixes in ``OfflineEncodingMixin`` from the cache."""
    captured = {}

    def fake_build_foundation_model(**kwargs):
        captured.update(kwargs)
        return _StubModule()

    monkeypatch.setattr("veomni.models.build_foundation_model", fake_build_foundation_model)
    monkeypatch.setattr("veomni.models.loader.get_model_class", lambda config: model_cls)
    module = _offline_cache_module(training_task)

    assert module.reads_offline_cache is on_meta
    PretrainedOmniModule._build_foundation_module(
        module.args,
        "vision_encoder",
        module_config=module.module_config,
        mesh_accelerator=module.mesh_accelerator,
        reads_offline_cache=module.reads_offline_cache,
    )

    assert captured["init_device"] == ("meta" if on_meta else "cpu")


@pytest.mark.parametrize(("module_cls", "on_meta"), [(_CacheableModule, True), (None, False)])
def test_the_class_the_omni_registry_builds_decides_the_meta_build(monkeypatch, module_cls, on_meta):
    """The class the registry resolves (as BAGEL's VAE does) decides the meta build."""
    from veomni.models.seed_omni import OMNI_MODEL_REGISTRY

    monkeypatch.delenv("MODELING_BACKEND", raising=False)
    model_type = "offline_cache_marker_test"
    OMNI_MODEL_REGISTRY[model_type] = (lambda: module_cls) if module_cls is not None else (lambda: _StubModule)
    try:
        module = _offline_cache_module("offline_training")
        module.module_config = SimpleNamespace(model_type=model_type, architectures=None)
        assert module.reads_offline_cache is on_meta
    finally:
        del OMNI_MODEL_REGISTRY[model_type]


def test_a_cache_reading_module_is_frozen_and_never_wrapped_trained_or_saved(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "veomni.distributed.parallel_state.init_parallel_state_from_config",
        lambda acc, name: calls.append("setup"),
    )
    monkeypatch.setattr(module_modeling_base, "use_parallel_state", lambda name: nullcontext())
    for step in (
        "_freeze_model_module",
        "_build_parallelized_model",
        "_build_optimizer",
        "build_checkpoint",
    ):
        monkeypatch.setattr(PretrainedOmniModule, step, lambda self, *a, _step=step, **k: calls.append(_step))
    monkeypatch.setattr(PretrainedOmniModule, "_build_model_assets", lambda self: None)
    monkeypatch.setattr(
        PretrainedOmniModule,
        "_build_foundation_module",
        classmethod(lambda cls, *a, **k: _StubModule()),
    )
    monkeypatch.setattr("veomni.models.loader.get_model_class", lambda config: _CacheableModule)
    train = SimpleNamespace(training_task="offline_training", checkpoint=SimpleNamespace(load_path=None))

    module = PretrainedOmniModule.build(
        SimpleNamespace(accelerator=_fsdp("module")),
        "vae",
        module_config=SimpleNamespace(),
        global_accelerator=_fsdp("module"),
        train_args=train,
    )

    assert calls == ["setup"]
    assert not any(p.requires_grad for p in module.parameters())


def test_an_offline_embedding_run_loads_and_wraps_every_module_but_freezes_it(monkeypatch):
    """It trains nothing, so the frozen module gets no optimizer and no checkpoint manager."""
    calls = []
    monkeypatch.setattr(
        "veomni.distributed.parallel_state.init_parallel_state_from_config",
        lambda acc, name: calls.append("setup"),
    )
    monkeypatch.setattr(module_modeling_base, "use_parallel_state", lambda name: nullcontext())
    for step in ("_freeze_model_module", "_build_parallelized_model"):
        monkeypatch.setattr(PretrainedOmniModule, step, lambda self, *a, _step=step, **k: calls.append(_step))
    monkeypatch.setattr(PretrainedOmniModule, "_build_model_assets", lambda self: None)
    monkeypatch.setattr(
        PretrainedOmniModule,
        "_build_foundation_module",
        classmethod(lambda cls, *a, **k: _StubModule()),
    )
    train = SimpleNamespace(training_task="offline_embedding", checkpoint=SimpleNamespace(load_path=None))

    module = PretrainedOmniModule.build(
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
    assert not module.has_trainable_parameters
    assert module.optimizer is None
    assert module.checkpoint is None


_UNSET = object()


def test_a_frozen_module_builds_no_optimizer():
    module = _unbuilt(nn.Linear(2, 2).requires_grad_(False))
    module.optimizer = _UNSET

    module._build_optimizer()

    assert module.optimizer is _UNSET, "the builder must return before touching the optimizer"


def test_a_frozen_module_builds_no_lr_scheduler():
    module = _unbuilt(nn.Linear(2, 2).requires_grad_(False))
    module.lr_scheduler = _UNSET

    module._build_lr_scheduler(total_steps=100)

    assert module.lr_scheduler is _UNSET


def test_a_frozen_module_gets_no_checkpoint_manager():
    module = _unbuilt(nn.Linear(2, 2).requires_grad_(False))
    module.checkpoint = _UNSET

    module.build_checkpoint()

    assert module.checkpoint is None
    assert module.has_trainable_parameters is False


def test_a_trainable_module_does_get_a_checkpoint_manager(monkeypatch):
    """The frozen carve-out must be a carve-out, not the only path."""
    built = []
    monkeypatch.setattr(
        module_modeling_base,
        "OmniModuleCheckpointManager",
        lambda runtime: built.append(runtime) or "manager",
    )

    module = _unbuilt()
    module.build_checkpoint()

    assert module.checkpoint == "manager"
    assert built == [module]


def test_the_real_checkpoint_manager_reads_the_modules_train_args():
    """The base manager reads ``runtime.train_args`` directly on the module."""
    from veomni.models.seed_omni.utils.checkpoint import OmniModuleCheckpointManager

    module = _unbuilt(accelerator=_fsdp("module"))
    checkpoint = SimpleNamespace(manager="dcp", load_path=None)
    module.train_args = SimpleNamespace(checkpoint=checkpoint)

    manager = OmniModuleCheckpointManager(module)

    assert manager.config is checkpoint
    assert manager.module_name == "vision_encoder"


def test_the_module_checkpoint_manager_nests_every_artifact_under_the_module(monkeypatch):
    """The base stops at the step directory; only the module manager adds a level."""
    from veomni.models.seed_omni.utils.checkpoint import OmniModuleCheckpointManager
    from veomni.trainer.callbacks import TrainerState

    module = _unbuilt(accelerator=_fsdp("module"))
    checkpoint = SimpleNamespace(manager="dcp", load_path=None, save_path="/run", model_assets_dir="/out/model_assets")
    module.train_args = SimpleNamespace(checkpoint=checkpoint)
    module.args.lora_config = None
    monkeypatch.setattr(PretrainedOmniModule, "parallel_state", property(lambda self: "vision_ps"))

    manager = OmniModuleCheckpointManager(module)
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


def test_build_stores_training_args_on_the_module(monkeypatch):
    monkeypatch.setattr("veomni.distributed.parallel_state.init_parallel_state_from_config", lambda acc, name: None)
    monkeypatch.setattr(module_modeling_base, "use_parallel_state", lambda name: nullcontext())
    for step in (
        "_build_model_assets",
        "_freeze_model_module",
        "_build_parallelized_model",
        "_build_optimizer",
        "build_checkpoint",
    ):
        monkeypatch.setattr(PretrainedOmniModule, step, lambda self, *a, **k: None)
    monkeypatch.setattr(
        PretrainedOmniModule,
        "_build_foundation_module",
        classmethod(lambda cls, *a, **k: _StubModule()),
    )
    train = SimpleNamespace(training_task="online_training", checkpoint=SimpleNamespace(load_path=None))
    args = SimpleNamespace(accelerator=_fsdp("module"))

    module = PretrainedOmniModule.build(
        args, "vision_encoder", module_config=SimpleNamespace(), global_accelerator=_fsdp("module"), train_args=train
    )

    assert module.train_args is train


@pytest.mark.parametrize(
    ("top_level", "overlay", "wraps_omni_model"), [("model", "module", True), ("module", "model", False)]
)
def test_only_the_top_level_scope_decides_wrap_omni_model(monkeypatch, top_level, overlay, wraps_omni_model):
    """The composed wrap reads the top-level scope, so a module reading its own
    overlay would be wrapped twice, or left on meta with nothing to wrap it."""
    monkeypatch.setattr("veomni.distributed.parallel_state.init_parallel_state_from_config", lambda acc, name: None)
    monkeypatch.setattr(module_modeling_base, "use_parallel_state", lambda name: nullcontext())
    for step in (
        "_build_model_assets",
        "_freeze_model_module",
        "_build_parallelized_model",
        "_build_optimizer",
        "build_checkpoint",
    ):
        monkeypatch.setattr(PretrainedOmniModule, step, lambda self, *a, **k: None)
    monkeypatch.setattr(
        PretrainedOmniModule,
        "_build_foundation_module",
        classmethod(lambda cls, *a, **k: _StubModule()),
    )
    args = SimpleNamespace(accelerator=_fsdp(overlay))

    module = PretrainedOmniModule.build(
        args, "vision_encoder", module_config=SimpleNamespace(), global_accelerator=_fsdp(top_level)
    )

    assert module.wrap_omni_model is wraps_omni_model


def test_a_module_under_the_omni_model_wrap_applies_async_activation_offload_first(monkeypatch):
    """The patching must precede ``fully_shard``, which under ``fsdp_scope='model'`` the
    composed OmniModel runs later; the module's own parallelize step is the last chance."""
    applied = []
    monkeypatch.setattr(PretrainedOmniModule, "_apply_async_activation_offload", lambda self: applied.append(self))
    module = _unbuilt()
    module._global_accelerator = _fsdp("model")

    module._build_parallelized_model()

    assert applied == [module]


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
        torch_compile=SimpleNamespace(enable=False, backend="inductor", mode=None, fullgraph=True, dynamic=None),
        fsdp_config=SimpleNamespace(fsdp_mode="fsdp2"),
    )


def test_the_recompute_apply_enables_first_then_applies_the_policy(monkeypatch):
    """The module's ParallelState is folded into the policy, never armed as a second enable."""
    calls = []
    model = _StubModule(log=calls)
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
    model = _StubModule()
    monkeypatch.setattr(
        module_modeling_base, "use_parallel_state", lambda name: _RecordingParallelState(name, entered)
    )
    accelerator = _recompute_accelerator(enable=True)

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
    model = _StubModule()
    monkeypatch.setattr(PretrainedOmniModule, "_recompute_context", lambda self: None)
    accelerator = _recompute_accelerator(enable=True)

    _unbuilt(model, accelerator=accelerator)._apply_recompute_policy()

    assert model.log[0][1]["context_fn"] is noop_context_fn


def test_a_module_that_resolves_to_eager_does_not_claim_compile_to_the_policy(monkeypatch):
    """The policy reads the resolved config, not the launcher switch."""
    seen = {}
    model = _StubModule()
    accelerator = _recompute_accelerator(enable=True)
    accelerator.torch_compile.enable = True
    accelerator.fsdp_config = SimpleNamespace(fsdp_mode="ddp")

    real_build = recompute_utils.build_policy

    def spy(**kwargs):
        seen.update(kwargs)
        return real_build(**kwargs)

    monkeypatch.setattr(recompute_utils, "build_policy", spy)
    monkeypatch.setattr(PretrainedOmniModule, "_recompute_context", lambda self: None)

    _unbuilt(model, accelerator=accelerator)._apply_recompute_policy()

    assert seen["compile_enabled"] is False


def test_a_module_that_resolves_to_compile_tells_the_policy_so(monkeypatch):
    """The same read, in the direction that keeps the warning working."""
    seen = {}
    model = _StubModule()
    accelerator = _recompute_accelerator(enable=True)
    accelerator.torch_compile.enable = True

    real_build = recompute_utils.build_policy

    def spy(**kwargs):
        seen.update(kwargs)
        return real_build(**kwargs)

    monkeypatch.setattr(recompute_utils, "build_policy", spy)
    monkeypatch.setattr(PretrainedOmniModule, "_recompute_context", lambda self: None)

    _unbuilt(model, accelerator=accelerator)._apply_recompute_policy()

    assert seen["compile_enabled"] is True


def test_the_recompute_apply_ranks_the_stacks_by_the_modules_basic_modules(monkeypatch):
    """Ranking the block stacks is what ``basic_modules`` is for."""
    seen = []
    model = _StubModule()
    monkeypatch.setattr(
        recompute_utils,
        "apply_recompute_policy",
        lambda wrapped, policy, **kwargs: seen.append(kwargs),
    )
    accelerator = _recompute_accelerator(enable=True)

    _unbuilt(model, accelerator=accelerator, basic_modules=["BlockA"])._apply_recompute_policy()

    assert seen == [{"basic_modules": ["BlockA"]}]


def test_reentrant_checkpointing_is_rejected_for_a_scoped_module():
    """Reentrant checkpointing takes no ``context_fn``."""
    model = _StubModule()
    accelerator = _recompute_accelerator(enable=True, enable_reentrant=True)

    with pytest.raises(ValueError, match="enable_reentrant"):
        _unbuilt(model, accelerator=accelerator)._apply_recompute_policy()

    assert model.log == []


def test_reentrant_checkpointing_is_only_rejected_while_checkpointing_is_on():
    accelerator = _recompute_accelerator(enable=False, enable_reentrant=True)

    policy = _unbuilt(accelerator=accelerator)._build_recompute_policy()

    assert policy.use_reentrant is True


def test_the_recompute_apply_is_a_no_op_when_checkpointing_is_off(monkeypatch):
    calls = []
    model = _StubModule(log=calls)
    monkeypatch.setattr(recompute_utils, "apply_recompute_policy", lambda *args, **kwargs: calls.append(("apply",)))
    accelerator = SimpleNamespace(gradient_checkpointing=GradientCheckpointingConfig(enable=False))

    _unbuilt(model, accelerator=accelerator)._apply_recompute_policy()

    assert calls == []


def test_distributed_inference_wraps_lora_before_loading_weights(monkeypatch):
    """With ``lora_config`` set the loader maps base keys onto ``base_model.model.*``."""
    calls = []
    monkeypatch.setattr(
        "veomni.distributed.parallel_state.init_parallel_state_from_config",
        lambda acc, name: calls.append("setup"),
    )
    monkeypatch.setattr(module_modeling_base, "use_parallel_state", lambda name: nullcontext())
    for step in ("_build_model_assets", "_setup_lora", "_build_parallelized_model"):
        monkeypatch.setattr(PretrainedOmniModule, step, lambda self, *a, _step=step, **k: calls.append(_step))
    monkeypatch.setattr(
        PretrainedOmniModule,
        "_build_foundation_module",
        classmethod(lambda cls, *a, **k: _StubModule()),
    )
    accelerator = _fsdp("module")
    accelerator.fsdp_config.mixed_precision = SimpleNamespace(enable=True)

    PretrainedOmniModule.build(
        SimpleNamespace(accelerator=accelerator),
        "llm",
        module_config=SimpleNamespace(),
        global_accelerator=_fsdp("module"),
        for_inference=True,
    )

    assert calls.index("_setup_lora") < calls.index("_build_parallelized_model")


def test_a_module_the_lora_config_missed_stays_frozen_instead_of_failing():
    """A composed ``lora_config`` reaches every module, so "no targets here" is not an error."""
    module = _unbuilt()

    module.on_lora_matched_nothing()  # must not raise


def test_a_module_does_not_write_the_jobs_model_assets():
    with pytest.raises(NotImplementedError, match="OmniModel.save_model_assets"):
        _unbuilt().save_model_assets()


def test_model_assets_are_read_off_the_live_model():
    """A module's sidecars are bound onto ``self``, so an asset bound after the build reaches export."""
    module = _unbuilt()
    module._tokenizer = SimpleNamespace()

    assert module.model_assets == [module.config, module._tokenizer]


@pytest.fixture
def registered_state():
    """Register a distinguishable ParallelState under the module's name."""
    state = ParallelState()
    parallel_state._PARALLEL_STATE_REGISTRY["vision_encoder"] = state
    try:
        yield state
    finally:
        parallel_state._PARALLEL_STATE_REGISTRY.pop("vision_encoder", None)
        parallel_state.set_parallel_state(None)


def test_scoped_enters_the_modules_own_parallel_state(registered_state):
    """``module._scoped()`` activates this module's ParallelState and restores the ambient one."""
    module = _unbuilt()
    orchestrator_state = ParallelState()
    parallel_state.set_parallel_state(orchestrator_state)

    with module._scoped():
        assert parallel_state._PARALLEL_STATE is registered_state
    assert parallel_state._PARALLEL_STATE is orchestrator_state, "the ambient state must be restored"


def test_an_eager_inference_module_scopes_without_a_parallel_state(monkeypatch):
    """An eager-inference module never runs ``setup``, so its scope is a no-op."""
    built = _StubModule()
    monkeypatch.setattr(
        PretrainedOmniModule,
        "_build_eager_inference",
        classmethod(lambda cls, args, module_name, **k: built._bind_runtime(args, module_name, **k)),
    )
    args = SimpleNamespace(accelerator=SimpleNamespace(fsdp_config=SimpleNamespace(fsdp_mode="eager")))

    module = PretrainedOmniModule.build(
        args, "vision_encoder", module_config=SimpleNamespace(), global_accelerator=_fsdp("module"), for_inference=True
    )

    assert "vision_encoder" not in parallel_state._PARALLEL_STATE_REGISTRY
    assert isinstance(module._scoped(), nullcontext)


def test_a_frozen_module_has_no_async_save_to_drain():
    module = _StubModule()
    module.checkpoint = None

    module.wait_for_pending_save()


# ---------------------------------------------------------------- compile gate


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
        (True, None, "fsdp2", (True, None)),
        (False, True, "fsdp2", (False, False)),
        (False, None, "fsdp2", (False, False)),
        (True, True, "ddp", (False, False)),
        (True, None, "ddp", (False, False)),
    ],
)
def test_module_compile_config_reads_the_accelerator(run_enable, dynamic, fsdp_mode, expected):
    """The module's config comes from its resolved accelerator, nothing else."""
    config = module_compile_config(_compile_accelerator(enable=run_enable, dynamic=dynamic, fsdp_mode=fsdp_mode))

    assert (config.enable, config.dynamic) == expected


def test_a_module_under_ddp_stays_eager_rather_than_failing_its_wrap():
    """The shipped Janus launcher puts ``janus_siglip`` on DDP."""
    config = module_compile_config(_compile_accelerator(enable=True, dynamic=True, fsdp_mode="ddp"))
    assert config.enable is False


def test_the_launcher_gate_applies_only_when_the_composed_model_owns_the_wrap():
    module_acc = _compile_accelerator(enable=True)
    ddp_launcher = SimpleNamespace(fsdp_config=SimpleNamespace(fsdp_scope="module", fsdp_mode="ddp"))

    assert module_compile_config(module_acc).enable is True
    assert module_compile_config(module_acc, global_accelerator=ddp_launcher).enable is False


def test_a_composed_wrap_module_leaves_the_wrap_to_the_composed_model(monkeypatch):
    """Under ``fsdp_scope='model'`` the module applies what precedes the wrap and returns."""
    from veomni.distributed import torch_compile as tc_mod

    calls = []
    monkeypatch.setattr(tc_mod, "validate_compile_runtime", lambda *a, **k: None)
    monkeypatch.setattr(tc_mod, "compile_decoder_blocks", lambda model, config, **k: (calls.append("compiled"), 1)[1])

    module = _unbuilt()
    module._global_accelerator = _fsdp("model", compile_enable=True)
    module.args.accelerator = _fsdp("model", compile_enable=True)
    module._apply_async_activation_offload = lambda: calls.append("offload")

    def base(*a, **k):
        calls.append("base-build")
        raise AssertionError("the composed path must not call the base build")

    monkeypatch.setattr(VeOmniRuntimeMixin, "_build_parallelized_model", base)

    module._build_parallelized_model()

    assert calls == ["offload"], calls


def test_composed_wrap_inference_disables_mixed_precision_on_global_accelerator(monkeypatch):
    """Under ``fsdp_scope='model'`` + ``for_inference=True``, ``mesh_acc`` disables mixed precision."""
    from veomni.distributed import parallel_state as ps_mod
    from veomni.models.seed_omni.modules import module_modeling_base as base_mod

    observed: dict = {}

    def fake_build_foundation(cls, args, *, module_name, module_config, mesh_accelerator, **kwargs):
        observed["mesh_acc"] = mesh_accelerator
        observed["mixed_precision_enable"] = mesh_accelerator.fsdp_config.mixed_precision.enable
        return _unbuilt(module_name=module_name)

    monkeypatch.setattr(ps_mod, "init_parallel_state_from_config", lambda acc, name: None)
    monkeypatch.setattr(PretrainedOmniModule, "_build_foundation_module", classmethod(fake_build_foundation))
    monkeypatch.setattr(base_mod, "use_parallel_state", lambda name: nullcontext())
    monkeypatch.setattr(PretrainedOmniModule, "_build_model_assets", lambda self: None)
    monkeypatch.setattr(PretrainedOmniModule, "_setup_lora", lambda self: None)
    monkeypatch.setattr(PretrainedOmniModule, "_build_parallelized_model", lambda self: None)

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

    PretrainedOmniModule.build(
        args,
        module_name="llm",
        module_config={},
        for_inference=True,
        global_accelerator=global_acc,
    )

    assert observed["mesh_acc"] is global_acc
    assert observed["mixed_precision_enable"] is False
    assert module_acc.fsdp_config.mixed_precision.enable is False
    assert global_acc.fsdp_config.mixed_precision.enable is False
