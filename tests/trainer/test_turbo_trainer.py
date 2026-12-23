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

"""CPU tests for direct Turbo feature application on VeOmni's training runtime."""

from contextlib import nullcontext
from functools import partial
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments import ModelArguments
from veomni.arguments.parser import _instantiate_recursive
from veomni.models import model_runtime
from veomni.trainer import text_dpo_trainer, text_trainer, turbo_trainer
from veomni.trainer.base import BaseTrainer, create_base_trainer
from veomni.trainer.dit_trainer import DiTModelRuntime, DiTTrainer
from veomni.trainer.text_dpo_trainer import TextDPOTrainer
from veomni.trainer.vlm_trainer import VLMModelRuntime, VLMTrainer


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _args(**features):
    model = _instantiate_recursive(ModelArguments, {"model_path": "unused", "fsdp_turbo": features})
    return SimpleNamespace(model=model, train=SimpleNamespace())


def _memory(*, swap_inputs=False):
    return {
        "recompute": True,
        "recompute_plan": {"apply_modules": ["block"], "early_stop": False, "swap_inputs": swap_inputs},
        "op_replay_scopes": [{"apply_modules": ["block.proj"], "cache_ops": ["aten.mm.default"]}],
        "swap_plan": {"capacity_mb": 0, "pin_memory": False, "cpu_arena_slab_size_mb": None},
    }


def _quant(target="linear", **options):
    return {
        "quantization_plan": {
            "quant_recipe": "mxfp8",
            "quant_format": "E4M3",
            "converters": [f"quantize.{target}.mx"],
            "enable_fsdp_low_precision_all_gather": False,
            **options,
        }
    }


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.out = nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return self.out(self.proj(x).sin()).cos()


def _model():
    model = nn.Module()
    model.block = Block()
    return model


def test_optional_backend_default():
    base = create_base_trainer(_args())
    assert type(base) is BaseTrainer
    assert not hasattr(base, "_model")


@pytest.fixture
def runtime(monkeypatch):
    pytest.importorskip("fsdp_turbo")
    monkeypatch.setattr(model_runtime, "use_parallel_state", lambda *_: nullcontext())
    monkeypatch.setattr(model_runtime, "get_parallel_state_by_name", lambda _: None)
    events = []

    class Runtime(model_runtime.VeOmniModelRuntime):
        def setup(self):
            pass

        def _build_model(self):
            self.model = _model()

        def _freeze_model_module(self):
            events.append("freeze")

        def _build_parallelized_model(self):
            events.append("shard")

        def _build_optimizer(self):
            events.append("optimizer")

        def _build_model_assets(self):
            pass

        def build_checkpoint(self):
            pass

    return Runtime, events


@pytest.fixture
def cpu(monkeypatch):
    pytest.importorskip("fsdp_turbo")
    from fsdp_turbo.utils import device

    previous = torch.accelerator
    backend = ModuleType("cpu_test_streams")
    backend.is_available = lambda: True
    backend.Stream = Mock
    backend.Event = Mock
    backend.stream = nullcontext
    backend.current_stream = Mock()
    monkeypatch.setattr(device, "_explicit_backend", lambda module: "test")
    monkeypatch.setattr(turbo_trainer, "get_torch_device", lambda: backend)
    yield
    assert torch.accelerator is previous


@pytest.mark.parametrize(
    "trainer_cls, native_cls",
    [
        (text_trainer.TextTrainer, model_runtime.VeOmniModelRuntime),
        (VLMTrainer, VLMModelRuntime),
        (DiTTrainer, DiTModelRuntime),
    ],
)
@pytest.mark.parametrize("enabled", [False, True])
def test_runtime_wraps_only_the_native_parallelization_step(monkeypatch, trainer_cls, native_cls, enabled):
    if enabled:
        pytest.importorskip("fsdp_turbo")
    args = _args(memory={"recompute": True, "recompute_plan": ["block"]}) if enabled else _args()
    args.train.training_task = "online_training"
    job = trainer_cls.__new__(trainer_cls)
    job.base = create_base_trainer(args)
    events = []
    original, wrapped = _model(), _model()
    state = object()

    def parallelize(runtime):
        assert runtime.model is original
        events.append("shard")
        runtime.model = wrapped

    def pre_shard(self, model):
        assert self is job.base and model is original
        events.append("pre")
        return state

    def post_shard(self, model, result):
        assert self is job.base and model is wrapped
        assert result is state
        events.append("post")

    monkeypatch.setattr(model_runtime, "use_parallel_state", lambda *_: nullcontext())
    monkeypatch.setattr(native_cls, "setup", lambda self: None)
    monkeypatch.setattr(native_cls, "_build_model", lambda self: setattr(self, "model", original))
    monkeypatch.setattr(native_cls, "_freeze_model_module", lambda self: events.append("freeze"))
    monkeypatch.setattr(model_runtime.VeOmniModelRuntime, "_build_parallelized_model", parallelize)
    monkeypatch.setattr(native_cls, "_build_optimizer", lambda self: events.append("optimizer"))
    monkeypatch.setattr(native_cls, "_build_model_assets", lambda self: None)
    monkeypatch.setattr(native_cls, "build_checkpoint", lambda self: None)
    monkeypatch.setattr(turbo_trainer.TurboBaseTrainer, "pre_shard", pre_shard)
    monkeypatch.setattr(turbo_trainer.TurboBaseTrainer, "post_shard", post_shard)
    builder = job.base if trainer_cls is text_trainer.TextTrainer else job
    built = builder._build_model_runtime()
    assert isinstance(built, native_cls)
    if enabled:
        assert type(built).__bases__ == (native_cls,)
        assert "_trainer" not in vars(built)
        assert events == ["freeze", "pre", "shard", "post", "optimizer"]
        job.base.close()
    else:
        assert type(built) is native_cls
        assert events == ["freeze", "shard", "optimizer"]


def test_dit_offline_embedding_skips_turbo(runtime, monkeypatch):
    args = _args(memory=_memory())
    args.train.training_task = "offline_embedding"
    job = DiTTrainer.__new__(DiTTrainer)
    job.base = create_base_trainer(args)

    def build_condition_only(runtime):
        runtime.condition_model = nn.Linear(4, 4)
        runtime.model = None

    monkeypatch.setattr(DiTModelRuntime, "setup", lambda self: None)
    monkeypatch.setattr(DiTModelRuntime, "_build_model", build_condition_only)
    monkeypatch.setattr(DiTModelRuntime, "build_checkpoint", lambda self: None)
    monkeypatch.setattr(turbo_trainer.TurboBaseTrainer, "pre_shard", Mock(side_effect=AssertionError))
    monkeypatch.setattr(turbo_trainer.TurboBaseTrainer, "post_shard", Mock(side_effect=AssertionError))
    built = job._build_model_runtime()
    assert built.model is None and not built.condition_model.weight.requires_grad
    assert job.base.swap_manager is None
    job.base.close()


def test_linear_only_retains_native_checkpointing(runtime, monkeypatch):
    from fsdp_turbo import quantization

    cls, events = runtime
    args = _args(quantization=_quant())
    args.model.accelerator.gradient_checkpointing.enable = True
    base = create_base_trainer(args)
    assert isinstance(base, turbo_trainer.TurboBaseTrainer)

    def convert(model, plan, **kwargs):
        assert plan.quant_recipe == "mxfp8"
        assert not plan.enable_fsdp_low_precision_all_gather
        assert kwargs == {"efsdp_size": 1, "weight_quant_fn": None}
        model.block.proj._quant_config = plan
        events.append("quantize")

    monkeypatch.setattr(quantization, "apply_quantization_plan", convert)
    built = base._build_model_runtime(runtime_cls=cls)
    assert built.args.accelerator.gradient_checkpointing.enable
    assert events == ["freeze", "quantize", "shard", "optimizer"]
    assert base.swap_manager is None
    base.close()


def test_checkpoint_only_no_swap_and_policy_isolation(runtime, monkeypatch):
    cls, _ = runtime
    args = _args(memory={"recompute": True, "recompute_plan": ["block.proj"]})
    gc = args.model.accelerator.gradient_checkpointing
    gc.enable = gc.debug = True
    base = create_base_trainer(args)
    job = TextDPOTrainer.__new__(TextDPOTrainer)
    job.base = base
    original = base._build_model_runtime
    base._build_model_runtime = partial(original, runtime_cls=cls)
    policy = job._build_policy_model_runtime()
    assert policy.model_name == "policy"
    assert type(policy).__bases__ == (cls,)
    args.dpo_config = SimpleNamespace(refer_model_precision="bfloat16")
    ref_cls = text_dpo_trainer.DPOReferenceModelRuntime
    monkeypatch.setattr(text_dpo_trainer, "use_parallel_state", lambda _: nullcontext())
    monkeypatch.setattr(ref_cls, "setup", lambda self: None)
    monkeypatch.setattr(ref_cls, "_build_model", lambda self: setattr(self, "model", _model()))
    monkeypatch.setattr(ref_cls, "_build_parallelized_model", lambda self: None)
    reference = job._build_reference_model_runtime()
    assert type(reference) is ref_cls
    assert "forward" not in vars(reference.model.block.proj)
    assert not reference.model.training
    assert not policy.args.accelerator.gradient_checkpointing.enable
    assert gc.enable and gc.debug
    assert base.swap_manager is None
    checkpoint = policy.model.block.proj.forward
    assert "forward" in vars(policy.model.block.proj)
    base.close()
    assert policy.model.block.proj.forward is checkpoint


@pytest.mark.parametrize("swap_inputs", [False, True])
def test_swap_and_replay_gradients_and_step_boundary(cpu, runtime, monkeypatch, swap_inputs):
    from fsdp_turbo.memory.act_stash import act_stash

    monkeypatch.setattr(act_stash, "_stashable", lambda t: type(t) is torch.Tensor and t.numel() > 0)
    cls, _ = runtime
    base = create_base_trainer(_args(memory=_memory(swap_inputs=swap_inputs)))
    model = base._build_model_runtime(runtime_cls=cls).model
    cache = base.swap_manager.get_cache("op_replay")
    clear = Mock(wraps=cache.clear)
    monkeypatch.setattr(cache, "clear", clear)
    base._callbacks, base.state = [Mock()], object()
    try:
        if swap_inputs:
            assert base.swap_manager.get_cache("act_stash") is cache
        ref = _model()
        ref.load_state_dict(model.state_dict())
        for _ in range(2):
            x = torch.randn(3, 4, requires_grad=True)
            actual = model.block(x)
            expected = ref.block(x)
            torch.testing.assert_close(actual, expected)
            grads = torch.autograd.grad(actual.sum(), (x, *model.parameters()))
            reference = torch.autograd.grad(expected.sum(), (x, *ref.parameters()))
            for a, b in zip(grads, reference, strict=True):
                torch.testing.assert_close(a, b)
        clear.assert_not_called()
        base.on_step_end()
        clear.assert_called_once_with()
        base._callbacks[0].on_step_end.assert_called_once()
        assert cache.stats["put_cnt"] == cache.stats["pop_cnt"] == (4 if swap_inputs else 2)
    finally:
        base.close()
    clear.assert_called_once_with()


@pytest.mark.parametrize("ep_enabled", [False, True])
def test_quantized_expert_replay_wraps_final_forward(cpu, runtime, monkeypatch, ep_enabled):
    from fsdp_turbo import quantization
    from fsdp_turbo.distributed.expert_parallel import expert_parallel
    from fsdp_turbo.memory.op_replay.op_replay import OpReplayPatcher

    cls, events = runtime
    state = SimpleNamespace(ep_enabled=ep_enabled, ep_group=object())
    monkeypatch.setattr(turbo_trainer, "get_parallel_state", lambda: state)

    def convert(model, plan, **kwargs):
        events.append("convert")
        module = model.block.proj
        module._quant_config = object()
        module.experts_forward = Mock()
        module.activation = "silu"
        module.gate_up_proj = torch.empty(2, 8, 4)
        module.down_proj = torch.empty(2, 4, 4)

    def install(experts, *, ep_group, **kwargs):
        assert ep_group is (state.ep_group if ep_enabled else None)
        events.append("bind")
        (expert,) = experts
        assert "forward" not in vars(expert)
        expert.forward = lambda x: torch.mm(x, expert.weight.t()) * 2

    monkeypatch.setattr(quantization, "apply_quantization_plan", convert)
    monkeypatch.setattr(expert_parallel, "install_ep_forwards", install)
    base = create_base_trainer(_args(memory=_memory(), quantization=_quant("moe")))
    base._callbacks = []
    model = base._build_model_runtime(runtime_cls=cls).model
    try:
        assert events == ["freeze", "convert", "shard", "bind", "optimizer"]
        assert isinstance(model.block.proj.forward, OpReplayPatcher)
        x = torch.randn(3, 4, requires_grad=True)
        actual = model.block(x)
        expected = model.block.out((torch.mm(x, model.block.proj.weight.t()) * 2).sin()).cos()
        torch.testing.assert_close(actual, expected)
        params = (x, *model.parameters())
        for a, b in zip(
            torch.autograd.grad(actual.sum(), params), torch.autograd.grad(expected.sum(), params), strict=True
        ):
            torch.testing.assert_close(a, b)
        base.on_step_end()
        stats = base.swap_manager.get_cache("op_replay").stats
        assert stats["put_cnt"] == stats["pop_cnt"] == 1
    finally:
        base.close()


def test_failed_builder_closes_swap_manager_and_restores_device(cpu, runtime, monkeypatch):
    cls, _ = runtime
    previous = torch.accelerator

    class Broken(cls):
        def _build_parallelized_model(self):
            cache = base.swap_manager.get_cache("op_replay")
            monkeypatch.setattr(cache, "release_empty_slabs", Mock(side_effect=RuntimeError("close failed")))
            raise RuntimeError("shard failed")

    base = create_base_trainer(_args(memory=_memory()))
    with pytest.raises(RuntimeError, match="shard failed"):
        base._build_model_runtime(runtime_cls=Broken)
    assert base.swap_manager is None
    assert torch.accelerator is previous
    base.close()


@pytest.mark.parametrize("target,expected", [("block.proj", 1), ("block.out", 0), ("block.missing", 0)])
def test_replay_only_caches_ops_executed_inside_checkpoint(cpu, runtime, target, expected):
    cls, _ = runtime
    config = _memory()
    config["recompute_plan"]["apply_modules"] = ["block.proj"]
    config["op_replay_scopes"][0]["apply_modules"] = [target]
    base = create_base_trainer(_args(memory=config))
    try:
        model = base._build_model_runtime(runtime_cls=cls).model
        model.block(torch.randn(3, 4, requires_grad=True)).sum().backward()
        cache = base.swap_manager.get_cache("op_replay")
        base.swap_manager.step_end()
        assert cache.stats["put_cnt"] == cache.stats["pop_cnt"] == expected
    finally:
        base.close()


def test_trainer_uses_turbo_feature_config(runtime, monkeypatch):
    from fsdp_turbo import fsdp_turbo_config

    loader = Mock(wraps=fsdp_turbo_config.load_feature_config)
    monkeypatch.setattr(fsdp_turbo_config, "load_feature_config", loader)
    args = _args(memory={"recompute": True, "recompute_plan": ["block"]}, quantization=_quant(block_size="32"))
    base = create_base_trainer(args)
    loader.assert_called_once_with(args.model.fsdp_turbo)
    assert base.memory.recompute_plan.apply_modules == ["block"]
    assert base.quantization_plan.block_size == 32


def test_disabled_features_preserve_native_checkpointing(runtime):
    args = _args(memory={"recompute": False, "recompute_plan": ["block"]}, quantization=_quant(quant_recipe=None))
    args.model.accelerator.gradient_checkpointing.enable = True
    base = create_base_trainer(args)
    assert base._model_args is args.model
    assert base.quantization_plan.quant_recipe is None


def test_activation_offload_conflict_only_applies_to_enabled_turbo_memory(runtime):
    args = _args(quantization=_quant())
    args.model.accelerator.offload_config.enable_activation = True
    assert isinstance(create_base_trainer(args), turbo_trainer.TurboBaseTrainer)
    args.model.fsdp_turbo["memory"] = _memory()
    with pytest.raises(ValueError, match="activation offload"):
        create_base_trainer(args)


@pytest.mark.parametrize("trainer_cls", [text_trainer.TextTrainer, VLMTrainer, TextDPOTrainer])
def test_incompatible_backend_fails_before_setup(runtime, trainer_cls):
    args = _args(memory=_memory())
    args.model.accelerator.fsdp_config.fsdp_mode = "hyper_fsdp2"
    with pytest.raises(ValueError, match="cannot be combined with HyperParallel"):
        trainer_cls(args)


def test_turbo_moe_conflict_depends_on_the_enabled_recipe(runtime):
    args = _args(quantization=_quant("moe"))
    args.train.moe_ep_load_balance = SimpleNamespace(enabled=True)
    with pytest.raises(ValueError, match="moe_ep_load_balance"):
        create_base_trainer(args)
    args.model.fsdp_turbo["quantization"] = _quant("moe", quant_recipe=None)
    assert create_base_trainer(args).quantization_plan.quant_recipe is None


@pytest.mark.parametrize(
    "raw,error",
    [
        ({"memory": {"recompute_plan": ["block"]}}, "recompute=true"),
        ({"memory": {"swap_activation": True, "swap_activation_plan": {"apply_modules": ["block"]}}}, "impl=stash"),
        ({"memory": {"chunk_loss": True}}, "local SwapCore"),
        ({"quant_recipe": "mxfp8"}, "quantization.quantization_plan"),
        (_quant(), "quantization.quantization_plan"),
        ({"quantization": _quant(fsdp_world_size=8)}, "sharding overrides"),
        ({"quantization": _quant(unknown_field=True)}, "unknown_field"),
        (
            {"quantization": {"quantization_plan": {"quant_recipe": "mxfp8", "converters": ["quantize.linear.mx"]}}},
            "enable_fsdp_low_precision_all_gather=false",
        ),
    ],
)
def test_invalid_config(runtime, raw, error):
    with pytest.raises(ValueError, match=error):
        create_base_trainer(_args(**raw))


@pytest.mark.parametrize("with_replay", [False, True])
def test_module_stash_shares_cache(cpu, runtime, monkeypatch, with_replay):
    from fsdp_turbo.memory.act_stash import act_stash

    monkeypatch.setattr(act_stash, "_stashable", lambda t: type(t) is torch.Tensor and t.numel() > 0)
    cls, _ = runtime
    memory = _memory() if with_replay else {"swap_plan": _memory()["swap_plan"]}
    memory["swap_activation"] = True
    memory["swap_activation_plan"] = {"impl": "stash", "apply_modules": ["block"]}
    args = _args(memory=memory)
    args.model.accelerator.gradient_checkpointing.enable = True
    base = create_base_trainer(args)
    built = base._build_model_runtime(runtime_cls=cls)
    try:
        assert built.args.accelerator.gradient_checkpointing.enable == (not with_replay)
        inputs = torch.randn(2, 4, requires_grad=True)
        ref = _model()
        ref.load_state_dict(built.model.state_dict())
        actual = built.model.block(inputs)
        expected = ref.block(inputs)
        torch.testing.assert_close(actual, expected)
        for a, b in zip(
            torch.autograd.grad(actual.sum(), (inputs, *built.model.parameters())),
            torch.autograd.grad(expected.sum(), (inputs, *ref.parameters())),
            strict=True,
        ):
            torch.testing.assert_close(a, b)
        cache = base.swap_manager.get_cache("act_stash")
        if with_replay:
            assert cache is base.swap_manager.get_cache("op_replay")
        base._callbacks = []
        base.on_step_end()
        assert cache.stats["put_cnt"] > int(with_replay)
    finally:
        base.close()


@pytest.mark.parametrize("activation,width,error", [("gelu", 8, "SwiGLU"), ("silu", 4, "gate_up_proj")])
def test_unsupported_experts_fail_before_sharding(runtime, monkeypatch, activation, width, error):
    from fsdp_turbo import quantization

    cls, events = runtime

    def convert(model, plan, **kwargs):
        proj = model.block.proj
        proj._quant_config = object()
        proj.experts_forward = Mock()
        proj.activation = activation
        proj.gate_up_proj = torch.empty(2, width, 4)
        proj.down_proj = torch.empty(2, 4, 4)

    monkeypatch.setattr(quantization, "apply_quantization_plan", convert)
    base = create_base_trainer(_args(quantization=_quant("moe")))
    with pytest.raises(ValueError, match=error):
        base._build_model_runtime(runtime_cls=cls)
    assert "shard" not in events


def test_local_expert_dispatch_with_replay(cpu, runtime, monkeypatch):
    from fsdp_turbo import quantization

    cls, _ = runtime

    class RoutedBlock(Block):
        def forward(self, x):
            indices = x.new_tensor([[1, 0], [0, 1], [1, 0]], dtype=torch.long)
            weights = x.new_tensor([[0.5, 0.5], [0.75, 0.25], [0.125, 0.875]])
            return self.out(self.proj(x, indices, weights).sin()).cos()

    class LocalRuntime(cls):
        def _build_model(self):
            self.model = nn.Module()
            self.model.block = RoutedBlock()

    def convert(model, plan, **kwargs):
        proj = model.block.proj
        proj._quant_config = object()
        proj.activation = "silu"
        proj.gate_up_proj = torch.empty(2, 8, 4)
        proj.down_proj = torch.empty(2, 4, 4)

        def experts_forward(tokens, counts, **kwargs):
            scales = tokens.new_tensor([1.0, 3.0]).repeat_interleave(counts)
            return torch.mm(tokens, proj.weight.t()) * scales[:, None]

        proj.experts_forward = experts_forward

    monkeypatch.setattr(quantization, "apply_quantization_plan", convert)
    monkeypatch.setattr(turbo_trainer, "get_parallel_state", lambda: SimpleNamespace(ep_enabled=False))
    base = create_base_trainer(_args(memory=_memory(), quantization=_quant("moe")))
    model = base._build_model_runtime(runtime_cls=LocalRuntime).model
    try:
        x = torch.randn(3, 4, requires_grad=True)
        actual = model.block(x)
        scaled = torch.mm(x, model.block.proj.weight.t()) * x.new_tensor([[2.0], [1.5], [1.25]])
        expected = model.block.out(scaled.sin()).cos()
        torch.testing.assert_close(actual, expected)
        params = (x, *model.parameters())
        for a, b in zip(
            torch.autograd.grad(actual.sum(), params), torch.autograd.grad(expected.sum(), params), strict=True
        ):
            torch.testing.assert_close(a, b)
        base._callbacks = []
        base.on_step_end()
        stats = base.swap_manager.get_cache("op_replay").stats
        assert stats["put_cnt"] == stats["pop_cnt"] == 1
    finally:
        base.close()


@pytest.mark.parametrize("phase", ["setup", "train", "save"])
def test_outer_trainer_failure_releases_cache_and_device(cpu, runtime, monkeypatch, phase):
    from veomni.checkpoint.dcp_checkpointer import DistributedCheckpointer

    cls, _ = runtime
    args = _args(memory=_memory())
    previous = torch.accelerator
    base = create_base_trainer(args)
    built = base._build_model_runtime(runtime_cls=cls)
    cache = base.swap_manager.get_cache("op_replay")
    barrier = Mock()
    monkeypatch.setattr(BaseTrainer, "destroy_distributed", barrier)

    def fail(*args):
        raise RuntimeError("job failed")

    with pytest.raises(RuntimeError, match="job failed"):
        if phase == "setup":
            monkeypatch.setattr(text_trainer, "create_base_trainer", lambda args: base)
            monkeypatch.setattr(base, "_setup", lambda args: torch.device("cpu"))
            monkeypatch.setattr(base, "_build_model_runtime", lambda: built)
            monkeypatch.setattr(text_trainer, "use_parallel_state", lambda _: nullcontext())
            monkeypatch.setattr(text_trainer.TextTrainer, "_build_data_transform", fail)
            text_trainer.TextTrainer(args)
        elif phase == "train":
            job = text_trainer.TextTrainer.__new__(text_trainer.TextTrainer)
            job.base = base

            def interrupted_step():
                built.model.block(torch.randn(2, 4, requires_grad=True))
                assert cache.handles
                fail()

            job.on_train_begin = interrupted_step
            job.train()
        else:
            monkeypatch.setattr(DistributedCheckpointer, "wait_for_pending_save", fail)
            base.destroy_distributed()
    assert base.swap_manager is None
    assert not cache.handles
    assert torch.accelerator is previous
    barrier.assert_not_called()


def test_successful_job_closes_cache_before_distributed_teardown(cpu, runtime, monkeypatch):
    from veomni.checkpoint.dcp_checkpointer import DistributedCheckpointer

    cls, _ = runtime
    previous = torch.accelerator
    events = []

    args = _args(memory=_memory())
    args.train = SimpleNamespace(local_rank=0, num_train_epochs=0)
    args.train_steps = 0
    args.data = SimpleNamespace(dataloader=SimpleNamespace(use_background_prefetcher=False))
    job = TextDPOTrainer.__new__(TextDPOTrainer)
    job.base = create_base_trainer(args)
    job.policy_model = job.base._build_model_runtime("policy", runtime_cls=cls)
    job.start_epoch = job.start_step = 0
    job.on_train_begin = lambda: events.append("begin")
    job.on_train_end = lambda: events.append("end")

    def wait_for_save():
        assert job.base.swap_manager is not None
        events.append("save")

    def teardown(base):
        assert torch.accelerator is previous
        assert base.swap_manager is None
        events.append("destroy")

    monkeypatch.setattr(text_dpo_trainer, "synchronize", lambda: None)
    monkeypatch.setattr(DistributedCheckpointer, "wait_for_pending_save", wait_for_save)
    monkeypatch.setattr(BaseTrainer, "destroy_distributed", teardown)
    assert torch.accelerator is not previous
    job.train()
    assert events == ["begin", "end", "save", "destroy"]


def test_cleanup_failure_preserves_training_error_and_restores_device(cpu, runtime, monkeypatch):
    cls, _ = runtime
    previous = torch.accelerator
    job = text_trainer.TextTrainer.__new__(text_trainer.TextTrainer)
    job.base = create_base_trainer(_args(memory=_memory()))
    job.base._build_model_runtime(runtime_cls=cls)
    cache = job.base.swap_manager.get_cache("op_replay")
    monkeypatch.setattr(cache, "release_empty_slabs", Mock(side_effect=RuntimeError("close failed")))
    monkeypatch.setattr(job, "on_train_begin", Mock(side_effect=ValueError("train failed")))
    with pytest.raises(ValueError, match="train failed"):
        job.train()
    cache.release_empty_slabs.assert_called_once_with()
    assert job.base.swap_manager is None
    assert torch.accelerator is previous


def test_mx_linear_rejects_empty_match(runtime, monkeypatch):
    from fsdp_turbo import quantization

    cls, _ = runtime
    monkeypatch.setattr(quantization, "apply_quantization_plan", Mock())
    base = create_base_trainer(_args(quantization=_quant()))
    with pytest.raises(ValueError, match="matched no projections"):
        base._build_model_runtime(runtime_cls=cls)


def test_meta_model_converts_before_native_parallelization(cpu, runtime, monkeypatch):
    from fsdp_turbo import quantization

    from veomni.distributed import torch_parallelize
    from veomni.ops.kernels.gated_mlp._module import plain_projections

    cls, events = runtime

    class MetaRuntime(cls):
        _build_parallelized_model = model_runtime.VeOmniModelRuntime._build_parallelized_model

        def _build_model(self):
            with torch.device("meta"):
                self.model = _model()
                self.model.block.gate_proj = nn.Linear(4, 4)
                self.model.block.up_proj = nn.Linear(4, 4)
                self.model.block.down_proj = nn.Linear(4, 4)

    def convert(model, config, filter_fn):
        assert config.quant_mode == "jit_quant"
        assert config.weight_quant_fn is None
        assert not config.enable_fsdp_low_precision_all_gather
        assert model.block.gate_proj.weight.is_meta
        assert plain_projections(model.block)
        model.block.gate_proj._quant_config = config
        model.block.gate_proj.forward = lambda x: x
        events.append("convert")

    def parallelize(model, **kwargs):
        assert kwargs["init_device"] == "meta"
        assert not kwargs["enable_gradient_checkpointing"]
        assert not kwargs["recompute_policy"].enabled
        assert not plain_projections(model.block)
        assert "forward" in vars(model.block)
        events.append("native")
        return model

    monkeypatch.setattr(quantization, "_TORCHAO_AVAILABLE", True)
    monkeypatch.setattr(quantization, "MXFP8LinearConfig", SimpleNamespace)
    monkeypatch.setattr(quantization, "mxfp8_module_filter_fn", lambda config: Mock())
    monkeypatch.setattr(quantization, "quantize_", convert)
    monkeypatch.setattr(torch_parallelize, "build_parallelize_model", parallelize)
    args = _args(quantization=_quant(), memory=_memory())
    args.train.checkpoint = SimpleNamespace(load_path=None)
    args.model.accelerator.gradient_checkpointing.enable = True
    base = create_base_trainer(args)
    try:
        base._build_model_runtime(runtime_cls=MetaRuntime)
        assert events == ["freeze", "convert", "native", "optimizer"]
    finally:
        base.close()
