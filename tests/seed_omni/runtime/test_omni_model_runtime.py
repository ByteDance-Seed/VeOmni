"""``OmniModel`` runtime mode runs graph nodes the way eager :class:`OmniModel` does.

Training and inference in runtime mode must see the same hooks and keep the same
artefacts as the bare HF model, while supplying wrapper dispatch (DDP/LoRA via
``_engine``), ParallelState scoping, graph profiling, composed FSDP wrapping,
metric metering, and checkpoint fan-out.
"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni import modeling_omni
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.mixins.base_mixin import BaseMixin
from veomni.models.seed_omni.mixins.inference_module_mixin import InferenceModuleMixin, post_generate, pre_generate
from veomni.models.seed_omni.mixins.metric_meter_mixin import MetricMeterMixin
from veomni.models.seed_omni.mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from veomni.models.seed_omni.modeling_omni import MultiLRScheduler, OmniModel
from veomni.models.seed_omni.modules.module_configuration_base import OmniModuleConfig
from veomni.models.seed_omni.modules.module_modeling_base import PretrainedOmniModule
from veomni.models.seed_omni.utils import executor


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _StubConfig(OmniModuleConfig):
    model_type = "stub_omni_runtime_module"

    def __init__(self, **kwargs):
        kwargs.setdefault("ops_implementation", {"attn_implementation": "eager"})
        super().__init__(**kwargs)


class _Module(PretrainedOmniModule, TrainingModuleMixin, InferenceModuleMixin, BaseMixin):
    """Emits one artefact per ``generate`` and traces the generation hooks."""

    config_class = _StubConfig

    def __init__(self, name: str):
        super().__init__(_StubConfig())
        self.name = name
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, **kwargs):
        return {f"{self.name}_out": self.weight * 2}

    @pre_generate("generate")
    def generate_pre(self, **kwargs):
        return {**kwargs, "trace": [*kwargs.get("trace", []), f"{self.name}:pre"]}

    def generate(self, generation_kwargs=None, **kwargs):
        del generation_kwargs
        return {
            "trace": [*kwargs.get("trace", []), f"{self.name}:generate"],
            "generated": {"type": "text", "value": self.name},
        }

    @post_generate("generate")
    def generate_post(self, **outputs):
        return {**outputs, "trace": [*outputs.get("trace", []), f"{self.name}:post"]}


_BODY = [{"from": "module_a", "to": "module_b"}, {"from": "module_b", "to": "end"}]


def _model(*, runtime: bool = False) -> OmniModel:
    config = OmniConfig(
        _module_entries={"module_a": {"model_path": "module_a"}, "module_b": {"model_path": "module_b"}},
        training_graphs={"default": _BODY},
        generation_graphs={
            "infer_gen": {
                "initial": "run",
                "states": {
                    "run": {
                        "body": _BODY,
                        "transitions": [{"condition": {"type": "default"}, "next_state": "done"}],
                    }
                },
            }
        },
    )
    model = OmniModel(config, {"module_a": _Module("module_a"), "module_b": _Module("module_b")})
    if runtime:
        model._bind_runtime()
    return model


def test_training_forward_runs_every_node_through_the_runtime_runner(monkeypatch):
    """Runtime-bound ``OmniModel`` runs every node through ``execute_train_node``."""
    seen = []
    run_node = executor.execute_train_node

    def spy(wrapped, node, batch, **kwargs):
        seen.append(node.module)
        return run_node(wrapped, node, batch, **kwargs)

    monkeypatch.setattr(executor, "execute_train_node", spy)
    model = _model(runtime=True)

    model({})

    assert seen == ["module_a", "module_b"]


def test_runtime_generation_matches_eager_generation():
    eager = _model(runtime=False)
    eager.reset()
    eager_ctx: dict = {}
    eager_generated = eager.generate(eager_ctx)

    runtime = _model(runtime=True)
    runtime.reset()
    runtime_ctx: dict = {}
    runtime_generated = runtime.generate(runtime_ctx)

    assert (
        runtime_ctx["trace"]
        == eager_ctx["trace"]
        == [
            "module_a:pre",
            "module_a:generate",
            "module_a:post",
            "module_b:pre",
            "module_b:generate",
            "module_b:post",
        ]
    )
    assert [item["value"] for item in runtime_generated] == [item["value"] for item in eager_generated]
    assert [item["value"] for item in runtime_generated] == ["module_a", "module_b"]


class _NativeModule(PretrainedOmniModule):
    """A module with no graph mixins, as an unregistered ``model_type`` resolves to."""

    config_class = _StubConfig

    def __init__(self):
        super().__init__(_StubConfig())
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.resets = 0

    def forward(self, **kwargs):
        return {"native_out": self.weight * 3}

    def reset_global_inference_state(self) -> None:
        self.resets += 1


def test_runtime_runs_and_resets_a_module_without_graph_mixins():
    """The eager model treats ``pre_forward`` / ``post_forward`` as optional and
    resets every participant; served under VeOmni the module must behave the same."""
    model = _model(runtime=True)
    native = _NativeModule()
    model.module_b = native
    batch: dict = {}

    model(batch)
    model.reset()

    assert torch.equal(batch["native_out"], torch.tensor([3.0]))
    assert dict(model.named_omni_modules())["module_b"] is native
    assert native.resets == 1


class _DdpStyleWrapper(torch.nn.Module):
    """DDP-shaped: the module lives on ``.module``; counts the calls it receives."""

    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.module = inner
        self.calls = 0

    def forward(self, *args, **kwargs):
        self.calls += 1
        return self.module(*args, **kwargs)


class _Exportable(torch.nn.Module):
    """Records the directories its ``save_pretrained`` was asked to write."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)
        self.saved_to = []

    def save_pretrained(self, save_directory, **kwargs):
        self.saved_to.append(save_directory)


def test_weight_export_reaches_a_ddp_wrapped_module(tmp_path):
    """DDP does not forward ``save_pretrained``, so exporting a DDP module strips DDP first."""
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    from veomni.models.seed_omni.utils.modules import save_module_subdirectory

    dist.init_process_group(backend="gloo", init_method=f"file://{tmp_path / 'rendezvous'}", world_size=1, rank=0)
    try:
        inner = _Exportable()
        save_module_subdirectory(
            "module_a", DistributedDataParallel(inner), str(tmp_path), assets=[], save_module_weights=True
        )
    finally:
        dist.destroy_process_group()

    assert inner.saved_to == [str(tmp_path / "module_a")]


class _Asset:
    """A sidecar that records where it was written."""

    def __init__(self):
        self.saved_to = []

    def save_pretrained(self, save_directory):
        self.saved_to.append(save_directory)


def test_save_pretrained_writes_each_modules_runtime_assets_into_its_subfolder(tmp_path):
    model = _model(runtime=True)
    assets = {name: _Asset() for name in ("module_a", "module_b")}
    for name, asset in assets.items():
        model.get_module(name)._tokenizer = asset

    model.save_pretrained(tmp_path, save_module_weights=False)

    assert {name: asset.saved_to for name, asset in assets.items()} == {
        "module_a": [str(tmp_path / "module_a")],
        "module_b": [str(tmp_path / "module_b")],
    }


def test_runtime_calls_a_wrapped_module_through_its_engine():
    """OmniModel holds the bare module; DDP syncs gradients only if its ``_engine`` wrapper runs."""
    model = _model(runtime=True)
    bare_a = model.get_module("module_a")
    wrapped = _DdpStyleWrapper(bare_a)
    bare_a.set_runtime_model(wrapped)

    model({})
    assert wrapped.calls == 1

    model.reset()
    ctx: dict = {}
    model.generate(ctx)
    assert wrapped.calls == 2
    assert ctx["trace"][:3] == ["module_a:pre", "module_a:generate", "module_a:post"]
    assert dict(model.named_omni_modules())["module_a"] is bare_a
    # Wrapper stored in ``_engine`` must not pollute ``_modules`` or ``state_dict``.
    assert "_engine" not in bare_a._modules


def _double_every_item(conversation_list):
    for sample in conversation_list:
        for item in sample:
            item.value = item.value * 2


class _EncodingModule(PretrainedOmniModule, TrainingModuleMixin):
    """Encodes every item in its method body (in place or returned) or in ``post_forward``."""

    config_class = _StubConfig

    def __init__(self, edits: str):
        super().__init__(_StubConfig())
        self.edits = edits
        self._carrier = None

    @pre_forward("forward")
    def forward_pre(self, conversation_list=None, **kwargs):
        if self.edits != "post_forward":
            return {**kwargs, "conversation_list": conversation_list}
        self._carrier = conversation_list
        return kwargs

    def forward(self, conversation_list=None, **kwargs):
        del kwargs
        if self.edits == "post_forward":
            return {}
        _double_every_item(conversation_list)
        return {"conversation_list": conversation_list} if self.edits == "body_returns_the_list" else {}

    @post_forward("forward")
    def forward_post(self, **outputs):
        if self.edits != "post_forward":
            return outputs
        conversation, self._carrier = self._carrier, None
        _double_every_item(conversation)
        return {**outputs, "conversation_list": conversation}


@pytest.mark.parametrize(
    ("edits", "encoded"),
    [("body_in_place", False), ("body_returns_the_list", True), ("post_forward", True)],
)
def test_a_node_s_item_edits_reach_the_batch_only_through_its_hooks_or_its_return(edits, encoded):
    """Every FSDP2 wrap unit casts its inputs with ``dataclasses.replace`` under mixed precision, so a method
    body that edits the items it was handed edits copies. The cache gets what the node leaves in the batch."""
    from torch.distributed.utils import _apply_to_tensors

    from veomni.models.seed_omni.utils.conversation import ConversationItem

    module = _EncodingModule(edits)

    def cast_inputs(_module, args, kwargs):
        to_bf16 = lambda t: t.to(torch.bfloat16)  # noqa: E731
        return _apply_to_tensors(to_bf16, args), _apply_to_tensors(to_bf16, kwargs)

    module.register_forward_pre_hook(cast_inputs, with_kwargs=True)
    config = OmniConfig(
        _module_entries={"module_a": {"model_path": "module_a"}},
        training_graphs={"default": [{"from": "module_a", "to": "end"}]},
        generation_graphs={},
    )
    model = OmniModel(config, {"module_a": module})._bind_runtime()

    out = model({"conversation_list": [[ConversationItem(type="image", value=torch.ones(2), role="user")]]})

    value = out["conversation_list"][0][0].value.float()
    assert torch.equal(value, torch.full((2,), 2.0 if encoded else 1.0))


def test_each_module_clips_at_its_own_threshold_and_the_norms_combine():
    model = _model(runtime=True)
    clipped: dict[str, list[float]] = {"module_a": [], "module_b": []}

    for name, norm, max_norm in (("module_a", 3.0, 1.0), ("module_b", 4.0, 2.0)):
        mod = model.get_module(name)
        mod.args = SimpleNamespace(optimizer=SimpleNamespace(max_grad_norm=max_norm))
        mod.clip_grad_norm = lambda mn, _name=name, _norm=norm: (clipped[_name].append(mn), _norm)[1]

    model.omni_model_runtime_args = SimpleNamespace(
        optimizer=SimpleNamespace(max_grad_norm=9.0, grad_clip_scope="per_module")
    )

    assert model.clip_grad_norm() == 5.0
    assert clipped == {"module_a": [1.0], "module_b": [2.0]}


def test_a_runtime_without_modules_reports_a_zero_norm():
    model = OmniModel.__new__(OmniModel)
    torch.nn.Module.__init__(model)
    model._module_names = []
    assert model.clip_grad_norm() == 0.0


def test_multi_lr_scheduler_without_schedulers_reports_zero_lr():
    assert MultiLRScheduler({}).get_last_lr() == [0.0]


def test_an_all_frozen_model_runtime_has_no_optimizer_or_lr_scheduler():
    model = _model(runtime=True)
    for _, mod in model.named_omni_modules():
        mod.optimizer = None
        mod.lr_scheduler = None
        mod._build_lr_scheduler = MagicMock()

    model._build_optimizer()
    model._build_lr_scheduler(total_steps=10)

    assert model.optimizer is None and model.lr_scheduler is None


@pytest.mark.parametrize(("global_rank", "writes"), [(0, True), (1, False)])
def test_model_runtime_writes_root_assets_without_weights_on_rank_zero(global_rank, writes):
    train_args = SimpleNamespace(global_rank=global_rank, checkpoint=SimpleNamespace(model_assets_dir="/out/assets"))
    model = _model(runtime=True)
    model.train_args = train_args
    model.save_pretrained = MagicMock()

    model.save_model_assets()

    if writes:
        model.save_pretrained.assert_called_once_with("/out/assets", save_module_weights=False)
    else:
        model.save_pretrained.assert_not_called()


def test_model_runtime_steps_only_the_trainable_modules():
    model = _model(runtime=True)
    trainable = model.get_module("module_a")
    trainable.optimizer = MagicMock()
    trainable.lr_scheduler = None
    trainable._build_lr_scheduler = lambda total_steps: setattr(trainable, "lr_scheduler", MagicMock())
    frozen = model.get_module("module_b")
    frozen.optimizer = None
    frozen.lr_scheduler = None
    frozen._build_lr_scheduler = MagicMock()

    assert model.optimizer is None and model.lr_scheduler is None

    model._build_optimizer()
    model._build_lr_scheduler(total_steps=10)

    assert list(model.optimizer.optimizers) == ["module_a"]
    assert list(model.lr_scheduler.schedulers) == ["module_a"]
    frozen._build_lr_scheduler.assert_called_once_with(10)


def test_metric_meter_collect_drains_only_the_metered_modules():
    class _MeteredModule(PretrainedOmniModule, MetricMeterMixin):
        config_class = _StubConfig

        def __init__(self):
            super().__init__(_StubConfig())

        def estimate_flops(self, seqlens):
            return float(sum(seqlens))

    metered = _MeteredModule()
    metered.metric_meter_set_seqlens("encode", [3, 4])
    metered.metric_meter_add("encode")

    model = _model(runtime=True)
    model.module_a = metered

    assert model.metric_meter_collect() == {"module_a": (7.0, [3, 4])}
    assert model.metric_meter_collect() == {"module_a": (0.0, [])}


def test_composed_wrap_leaves_cache_reader_modules_on_meta(monkeypatch):
    """Under ``fsdp_scope='model'``, cache readers must not go through weight materialisation."""
    model = _model(runtime=True)
    meta_module = _NativeModule().to("meta")
    model.module_a = meta_module

    module_accelerator = SimpleNamespace(
        torch_compile=SimpleNamespace(enable=False),
        fsdp_config=SimpleNamespace(fsdp_mode="fsdp2"),
    )
    meta_module.args = SimpleNamespace(model_path="vae", lora_config=None, accelerator=module_accelerator)
    meta_module.build_after_omni_model_wrap = MagicMock()
    monkeypatch.setattr(type(meta_module), "reads_offline_cache", property(lambda self: self is meta_module))

    llm = model.get_module("module_b")
    llm.args = SimpleNamespace(model_path="llm", lora_config=None, accelerator=module_accelerator)
    llm.build_after_omni_model_wrap = MagicMock()
    monkeypatch.setattr(type(llm), "reads_offline_cache", property(lambda self: False))
    monkeypatch.setattr(type(llm), "skip_hf_weight_load", property(lambda self: False))

    model.omni_model_runtime_args = SimpleNamespace(
        accelerator=SimpleNamespace(
            fsdp_config=SimpleNamespace(
                fsdp_scope="model",
                fsdp_mode="fsdp2",
                reshard_after_forward=True,
                mixed_precision=SimpleNamespace(enable=False),
                forward_prefetch=False,
                offload=False,
                offload_pin_memory=False,
                max_load_broadcast_size=20.0,
                expert_weight_fp8_all_gather=True,
                expert_fsdp_shard_dim=0,
            ),
            torch_compile=SimpleNamespace(
                enable=False,
                backend="inductor",
                mode=None,
                dynamic=None,
                fullgraph=False,
                compile_full_model=False,
            ),
            gradient_checkpointing=SimpleNamespace(enable_reentrant=False, early_stop=False),
            init_device="cpu",
        ),
        optimizer=None,
        broadcast_model_weights_from_rank0=False,
        extra_parallel_stream_load=False,
    )

    captured = {}

    def fake_parallelize(m, **kwargs):
        captured["expert_weight_fp8_all_gather"] = kwargs["expert_weight_fp8_all_gather"]
        captured["expert_fsdp_shard_dim"] = kwargs["expert_fsdp_shard_dim"]
        captured["weights_path"] = kwargs["weights_path"]
        captured["children"] = list(dict(m.named_children()))
        captured["compile_config"] = kwargs.get("compile_config")
        return m

    monkeypatch.setattr("veomni.distributed.torch_parallelize.build_parallelize_model", fake_parallelize)
    monkeypatch.setattr(modeling_omni, "use_parallel_state", lambda name: nullcontext())
    monkeypatch.setattr(modeling_omni, "composed_model_owns_wrap", lambda acc: True)
    monkeypatch.setattr(modeling_omni, "_scoped_no_split_modules", lambda modules: [])

    model._parallelize_composed_model()

    assert captured["expert_weight_fp8_all_gather"] is True
    assert captured["expert_fsdp_shard_dim"] == 0
    assert list(captured["weights_path"]) == ["module_b"]
    assert "module_a" not in captured["children"]
    assert model.get_module("module_a") is meta_module
    assert all(p.is_meta for p in meta_module.parameters())
    llm.build_after_omni_model_wrap.assert_called_once()
    meta_module.build_after_omni_model_wrap.assert_not_called()
    assert captured["compile_config"] is not None
    assert captured["compile_config"].enable is False


def test_an_hf_source_run_exports_trained_modules_as_one_source_layout_checkpoint(monkeypatch):
    from veomni.models.seed_omni.utils.hf_layout import HFSource

    config = OmniConfig(
        _module_entries={
            "full": {"model_path": "full"},
            "lora": {"model_path": "lora"},
            "frozen": {"model_path": "frozen"},
        },
        training_graphs={},
        generation_graphs={},
    )
    full = _NativeModule()
    full.checkpoint = MagicMock(trainable_only=False)
    full.checkpoint.step_dir.return_value = "/run/checkpoints/global_step_4"
    full.save_hf_or_lora = MagicMock()

    lora = _NativeModule()
    lora.checkpoint = MagicMock(trainable_only=True)
    lora.save_hf_or_lora = MagicMock()

    frozen = _NativeModule()
    frozen.checkpoint = None
    frozen.save_hf_or_lora = MagicMock()

    saved = MagicMock()
    monkeypatch.setattr(modeling_omni, "save_hf_source_checkpoint", saved)
    source = HFSource(path="/hf/Qwen3", model_type="qwen3")
    model = OmniModel(config, {"full": full, "lora": lora, "frozen": frozen})._bind_runtime(hf_source=source)
    state = SimpleNamespace(global_step=4)

    model.save_hf_or_lora(state, stage="train_end")

    lora.checkpoint.save_lora.assert_called_once_with(state, stage="train_end")
    full.checkpoint.prepare_export.assert_called_once_with(state, "train_end")
    full.checkpoint.save_hf_or_lora.assert_not_called()
    saved.assert_called_once_with(
        source,
        {"full": (full.runtime_model, full.checkpoint.parallel_state)},
        "/run/checkpoints/global_step_4/hf_ckpt",
    )
    for mod in (full, lora, frozen):
        mod.save_hf_or_lora.assert_not_called()


def test_a_split_run_exports_every_module_on_its_own():
    model = _model(runtime=True)
    for _, mod in model.named_omni_modules():
        mod.save_hf_or_lora = MagicMock()
    state = SimpleNamespace(global_step=2)

    model.save_hf_or_lora(state, stage="step_end")

    for _, mod in model.named_omni_modules():
        mod.save_hf_or_lora.assert_called_once_with(state, stage="step_end")


def test_composed_wrapper_engine_is_invoked_by_trainer_and_keeps_modules_clean(monkeypatch):
    """A non-in-place composed wrapper (e.g. DDP under ``fsdp_scope='model'``) lives in ``_engine``."""
    from veomni.trainer.omni.omni_trainer import OmniTrainer

    class _ComposedWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module):
            super().__init__()
            self.module = inner
            self.calls: list[dict] = []

        def forward(self, batch):
            self.calls.append(dict(batch))
            return {"loss": torch.tensor(1.0, requires_grad=True), "losses": {}, "loss_tokens": {}}

    model = _model(runtime=True)
    module_accelerator = SimpleNamespace(
        torch_compile=SimpleNamespace(enable=False),
        fsdp_config=SimpleNamespace(fsdp_mode="ddp"),
    )
    for mod_name, mod in model.named_omni_modules():
        mod.args = SimpleNamespace(
            model_path=mod_name, lora_config=None, basic_modules=[], accelerator=module_accelerator
        )
        mod.build_after_omni_model_wrap = MagicMock()
        monkeypatch.setattr(type(mod), "reads_offline_cache", property(lambda self: False))
        monkeypatch.setattr(type(mod), "skip_hf_weight_load", property(lambda self: False))

    model.omni_model_runtime_args = SimpleNamespace(
        accelerator=SimpleNamespace(
            init_device="meta",
            fsdp_config=SimpleNamespace(
                fsdp_scope="model",
                fsdp_mode="ddp",
                reshard_after_forward=True,
                mixed_precision=SimpleNamespace(enable=False),
                forward_prefetch=False,
                offload=False,
                offload_pin_memory=False,
                max_load_broadcast_size=20.0,
                expert_weight_fp8_all_gather=False,
                expert_fsdp_shard_dim=None,
            ),
            gradient_checkpointing=SimpleNamespace(enable_reentrant=False, early_stop=False),
            torch_compile=SimpleNamespace(enable=False),
        ),
        optimizer=SimpleNamespace(type="adamw", muon_expert_zero_comm=False),
        broadcast_model_weights_from_rank0=True,
        extra_parallel_stream_load=False,
        modules={},
    )

    monkeypatch.setattr(modeling_omni, "use_parallel_state", lambda name: nullcontext())
    monkeypatch.setattr(
        "veomni.distributed.torch_parallelize.build_parallelize_model",
        lambda m, **kw: _ComposedWrapper(m),
    )

    model._parallelize_composed_model(for_inference=False)

    assert isinstance(model.runtime_model, _ComposedWrapper)
    assert model.runtime_model.module is model
    assert "_engine" not in model._modules

    model.eval()
    assert model.training is False and model.runtime_model.training is False
    model.train()
    assert model.training is True and model.runtime_model.training is True

    trainer = OmniTrainer.__new__(OmniTrainer)
    trainer.args = SimpleNamespace(
        train=SimpleNamespace(loss_reduction="sample_mean", enable_batch_invariant_mode=False)
    )
    trainer.model = model
    trainer.model_fwd_context = nullcontext()
    trainer.model_bwd_context = nullcontext()
    trainer.preforward = lambda mb: mb

    trainer.forward_backward_step({"conversation_list": []})
    assert len(model.runtime_model.calls) == 1


def test_runtime_save_pretrained_forwards_explicit_kwargs_and_allows_narrow_lora_signature(tmp_path):
    """Runtime ``save_pretrained`` forwards explicit kwargs without breaking narrow LoRA ``save_pretrained``."""
    calls: list[tuple[str, dict]] = []

    class _NarrowLora(torch.nn.Module):
        def save_pretrained(self, save_directory: str, safe_serialization: bool = True) -> None:
            calls.append((save_directory, {"safe_serialization": safe_serialization}))

    class _FullMod(_NativeModule):
        def save_pretrained(self, save_directory, **kwargs):
            calls.append((save_directory, dict(kwargs)))

    lora_mod = _NativeModule()
    lora_mod.set_runtime_model(_NarrowLora())
    cfg_a = OmniConfig(_module_entries={"a": {"model_path": "a"}}, training_graphs={}, generation_graphs={})
    model_lora = OmniModel(cfg_a, {"a": lora_mod})._bind_runtime()
    model_lora.save_pretrained(tmp_path / "lora_out", save_module_weights=True)
    assert calls == [(str(tmp_path / "lora_out" / "a"), {"safe_serialization": True})]

    calls.clear()
    full_mod = _FullMod()
    cfg_b = OmniConfig(_module_entries={"b": {"model_path": "b"}}, training_graphs={}, generation_graphs={})
    model_full = OmniModel(cfg_b, {"b": full_mod})._bind_runtime()
    model_full.save_pretrained(tmp_path / "full_out", variant="fp16", token="tok", save_module_weights=True)
    assert calls == [(str(tmp_path / "full_out" / "b"), {"variant": "fp16", "token": "tok"})]


def test_composed_wrap_exposes_lora_engine_for_peft_weight_loading_and_restores_modules(monkeypatch):
    """Under ``fsdp_scope='model'`` + LoRA, ``_materialize_and_load_weights`` must see ``VeOmniLoraModel``."""
    from veomni.lora import VeOmniLoraConfig, VeOmniLoraModel
    from veomni.lora.weight_loading import make_peft_key_mapper

    class _LinearMod(_NativeModule):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 4, bias=False)
            self.norm = torch.nn.LayerNorm(4)

    lora_mod = _LinearMod()
    lora_wrapper = VeOmniLoraModel(lora_mod, VeOmniLoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"]))
    lora_mod.set_runtime_model(lora_wrapper)

    # Sibling had global lora_config that matched nothing, so its _engine stays None.
    unmatched_mod = _NativeModule()

    cfg = OmniConfig(
        _module_entries={"llm": {"model_path": "llm"}, "other": {"model_path": "other"}},
        training_graphs={},
        generation_graphs={},
    )
    model = OmniModel(cfg, {"llm": lora_mod, "other": unmatched_mod})._bind_runtime()
    module_accelerator = SimpleNamespace(
        torch_compile=SimpleNamespace(enable=False),
        fsdp_config=SimpleNamespace(fsdp_mode="fsdp2"),
    )
    lora_mod.args = SimpleNamespace(
        model_path="llm",
        lora_config={"target_modules": ["q_proj"], "lora_adapter": "/tmp/adapter"},
        basic_modules=[],
        accelerator=module_accelerator,
    )
    unmatched_mod.args = SimpleNamespace(
        model_path="other",
        lora_config={"target_modules": ["q_proj"]},
        basic_modules=[],
        accelerator=module_accelerator,
    )
    for mod in (lora_mod, unmatched_mod):
        mod.build_after_omni_model_wrap = MagicMock()
        monkeypatch.setattr(type(mod), "reads_offline_cache", property(lambda self: False))
        monkeypatch.setattr(type(mod), "skip_hf_weight_load", property(lambda self: False))

    model.omni_model_runtime_args = SimpleNamespace(
        accelerator=SimpleNamespace(
            init_device="meta",
            fsdp_config=SimpleNamespace(
                fsdp_scope="model",
                fsdp_mode="fsdp2",
                reshard_after_forward=True,
                mixed_precision=SimpleNamespace(enable=False),
                forward_prefetch=False,
                offload=False,
                offload_pin_memory=False,
                max_load_broadcast_size=20.0,
                expert_weight_fp8_all_gather=False,
                expert_fsdp_shard_dim=None,
            ),
            gradient_checkpointing=SimpleNamespace(enable_reentrant=False, early_stop=False),
            torch_compile=SimpleNamespace(enable=False),
        ),
        optimizer=SimpleNamespace(type="adamw", muon_expert_zero_comm=False),
        broadcast_model_weights_from_rank0=True,
        extra_parallel_stream_load=False,
        modules={},
    )

    observed: dict = {}

    def fake_build_parallelize(m, **kw):
        children = dict(m.named_children())
        observed["llm_child"] = children["llm"]
        observed["other_child"] = children["other"]
        observed["module_is_peft_model"] = kw["module_is_peft_model"]
        observed["module_adapter_path"] = kw["module_adapter_path"]
        mapper = make_peft_key_mapper(children["llm"], is_peft_model=kw["module_is_peft_model"]["llm"])
        sd_keys = set(children["llm"].state_dict().keys())
        observed["q_proj_mapped_exists"] = mapper("q_proj.weight") in sd_keys
        observed["norm_mapped_exists"] = mapper("norm.weight") in sd_keys
        return m

    monkeypatch.setattr(modeling_omni, "use_parallel_state", lambda name: nullcontext())
    monkeypatch.setattr("veomni.distributed.torch_parallelize.build_parallelize_model", fake_build_parallelize)

    model._parallelize_composed_model(for_inference=False)

    assert observed["llm_child"] is lora_wrapper
    assert observed["other_child"] is unmatched_mod
    assert observed["module_is_peft_model"] == {"llm": True, "other": False}
    assert observed["module_adapter_path"] == {"llm": "/tmp/adapter", "other": None}
    assert observed["q_proj_mapped_exists"] is True
    assert observed["norm_mapped_exists"] is True
    # Restored to PretrainedOmniModule after wrap, while runtime_model stays VeOmniLoraModel.
    assert model._modules["llm"] is lora_mod
    assert lora_mod.runtime_model is lora_wrapper
    # train()/eval() syncs child _engine too.
    lora_mod.eval()
    assert lora_wrapper.training is False
    lora_mod.train()
    assert lora_wrapper.training is True


def test_composed_wrap_for_inference_disables_mixed_precision(monkeypatch):
    """``_parallelize_composed_model(for_inference=True)`` disables mixed precision before wrapping."""
    mod = _NativeModule()
    mod.build_after_omni_model_wrap = MagicMock()
    mod.args = SimpleNamespace(
        model_path="llm",
        lora_config=None,
        basic_modules=[],
        accelerator=SimpleNamespace(
            gradient_checkpointing=SimpleNamespace(enable=False),
            torch_compile=SimpleNamespace(enable=False),
            fsdp_config=SimpleNamespace(fsdp_mode="fsdp2"),
        ),
    )
    monkeypatch.setattr(type(mod), "reads_offline_cache", property(lambda self: False))
    monkeypatch.setattr(type(mod), "skip_hf_weight_load", property(lambda self: False))
    cfg = OmniConfig(
        _module_entries={"llm": {"model_path": "llm"}},
        training_graphs={},
        generation_graphs={},
    )
    model = OmniModel(cfg, {"llm": mod})._bind_runtime()
    model.omni_model_runtime_args = SimpleNamespace(
        accelerator=SimpleNamespace(
            init_device="meta",
            fsdp_config=SimpleNamespace(
                fsdp_scope="model",
                fsdp_mode="fsdp2",
                reshard_after_forward=True,
                mixed_precision=SimpleNamespace(enable=True),
                forward_prefetch=False,
                offload=False,
                offload_pin_memory=False,
                max_load_broadcast_size=20.0,
                expert_weight_fp8_all_gather=False,
                expert_fsdp_shard_dim=None,
            ),
            gradient_checkpointing=SimpleNamespace(enable_reentrant=False, early_stop=False),
            torch_compile=SimpleNamespace(enable=False),
        ),
        optimizer=SimpleNamespace(type="adamw", muon_expert_zero_comm=False),
        broadcast_model_weights_from_rank0=True,
        extra_parallel_stream_load=False,
        modules={},
    )

    observed: dict = {}

    def fake_build_parallelize(m, **kw):
        observed["mixed_precision_enable"] = kw["mixed_precision"].enable
        return m

    monkeypatch.setattr(modeling_omni, "use_parallel_state", lambda name: nullcontext())
    monkeypatch.setattr("veomni.distributed.torch_parallelize.build_parallelize_model", fake_build_parallelize)

    model._parallelize_composed_model(for_inference=True)

    assert observed["mixed_precision_enable"] is False
    assert model.omni_model_runtime_args.accelerator.fsdp_config.mixed_precision.enable is False
