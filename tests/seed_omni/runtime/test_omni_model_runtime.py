"""``OmniModelRuntime`` runs graph nodes the way the eager :class:`OmniModel` does.

Training goes through ``OmniModel.forward`` with the runtime's node runner;
inference loops the FSM itself. Either path must see the same hooks and keep the
same artefacts as the eager model, so a module does not behave differently
once it is served under VeOmni.
"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.mixins.base_mixin import BaseMixin
from veomni.models.seed_omni.mixins.inference_module_mixin import InferenceModuleMixin, post_generate, pre_generate
from veomni.models.seed_omni.mixins.metric_meter_mixin import MetricMeterMixin
from veomni.models.seed_omni.mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.module_configuration_base import OmniModuleConfig
from veomni.models.seed_omni.modules.module_modeling_base import PretrainedOmniModule
from veomni.models.seed_omni.omni_model_runtime import (
    MultiLRScheduler,
    OmniModelRuntime,
)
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


def _model() -> OmniModel:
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
    return OmniModel(config, {"module_a": _Module("module_a"), "module_b": _Module("module_b")})


def test_training_forward_runs_every_node_through_the_runtime_runner(monkeypatch):
    """``OmniModel.forward`` must use the runner it is handed, not its own eager node call."""
    seen = []
    run_node = executor.execute_train_node

    def spy(wrapped, node, batch, **kwargs):
        seen.append(node.module)
        return run_node(wrapped, node, batch, **kwargs)

    monkeypatch.setattr(executor, "execute_train_node", spy)
    runtime = OmniModelRuntime(_model())

    runtime.forward({})

    assert seen == ["module_a", "module_b"]


def test_runtime_generation_matches_eager_generation():
    eager = _model()
    eager.reset()
    eager_ctx: dict = {}
    eager_generated = eager.generate(eager_ctx)

    runtime = OmniModelRuntime(_model())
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
    model = _model()
    native = _NativeModule()
    model.module_b = native
    runtime = OmniModelRuntime(model)
    batch: dict = {}

    runtime.forward(batch)
    runtime.reset()

    assert torch.equal(batch["native_out"], torch.tensor([3.0]))
    assert dict(runtime.named_omni_modules())["module_b"] is native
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
    """DDP does not forward ``save_pretrained``, so exporting a DDP module raised."""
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
    model = _model()
    assets = {name: _Asset() for name in ("module_a", "module_b")}
    runtimes = {
        name: SimpleNamespace(model=model.modules_dict[name], model_assets=[asset]) for name, asset in assets.items()
    }

    OmniModelRuntime(model, module_runtimes=runtimes).save_pretrained(tmp_path, save_module_weights=False)

    assert {name: asset.saved_to for name, asset in assets.items()} == {
        "module_a": [str(tmp_path / "module_a")],
        "module_b": [str(tmp_path / "module_b")],
    }


def test_runtime_calls_a_wrapped_module_through_its_runtime():
    """OmniModel holds the bare module; DDP syncs gradients only if its own forward runs."""
    model = _model()
    wrapped = _DdpStyleWrapper(model.modules_dict["module_a"])
    module_runtime = SimpleNamespace(model=wrapped, _scoped=nullcontext)
    runtime = OmniModelRuntime(model, module_runtimes={"module_a": module_runtime})

    runtime.forward({})
    assert wrapped.calls == 1

    runtime.reset()
    ctx: dict = {}
    runtime.generate(ctx)
    assert wrapped.calls == 2
    assert ctx["trace"][:3] == ["module_a:pre", "module_a:generate", "module_a:post"]
    assert dict(runtime.named_omni_modules())["module_a"] is model.modules_dict["module_a"]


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
    runtime = OmniModelRuntime(OmniModel(config, {"module_a": module}))

    out = runtime.forward({"conversation_list": [[ConversationItem(type="image", value=torch.ones(2), role="user")]]})

    value = out["conversation_list"][0][0].value.float()
    assert torch.equal(value, torch.full((2,), 2.0 if encoded else 1.0))


class _ClippingRuntime:
    def __init__(self, norm: float, max_grad_norm: float):
        self.norm = norm
        self.args = SimpleNamespace(optimizer=SimpleNamespace(max_grad_norm=max_grad_norm))
        self.clipped_at: list[float] = []

    def clip_grad_norm(self, max_norm: float) -> float:
        self.clipped_at.append(max_norm)
        return self.norm


def test_each_module_clips_at_its_own_threshold_and_the_norms_combine():
    runtimes = {"module_a": _ClippingRuntime(3.0, max_grad_norm=1.0), "module_b": _ClippingRuntime(4.0, 2.0)}
    args = SimpleNamespace(optimizer=SimpleNamespace(max_grad_norm=9.0, grad_clip_scope="per_module"))
    runtime = OmniModelRuntime(_model(), module_runtimes=runtimes, omni_model_runtime_args=args)

    assert runtime.clip_grad_norm() == 5.0
    assert runtimes["module_a"].clipped_at == [1.0]
    assert runtimes["module_b"].clipped_at == [2.0]


def test_a_runtime_without_modules_reports_a_zero_norm():
    assert OmniModelRuntime(_model()).clip_grad_norm() == 0.0


def test_multi_lr_scheduler_without_schedulers_reports_zero_lr():
    assert MultiLRScheduler({}).get_last_lr() == [0.0]


def test_an_all_frozen_model_runtime_has_no_optimizer_or_lr_scheduler():
    frozen = SimpleNamespace(optimizer=None, lr_scheduler=None, _build_lr_scheduler=MagicMock())
    runtime = OmniModelRuntime(MagicMock(), module_runtimes={"frozen": frozen})

    runtime._build_optimizer()
    runtime._build_lr_scheduler(total_steps=10)

    assert runtime.optimizer is None and runtime.lr_scheduler is None


@pytest.mark.parametrize(("global_rank", "writes"), [(0, True), (1, False)])
def test_model_runtime_writes_root_assets_without_weights_on_rank_zero(global_rank, writes):
    train_args = SimpleNamespace(global_rank=global_rank, checkpoint=SimpleNamespace(model_assets_dir="/out/assets"))
    runtime = OmniModelRuntime(MagicMock(), train_args=train_args)
    runtime.save_pretrained = MagicMock()

    runtime.save_model_assets()

    if writes:
        runtime.save_pretrained.assert_called_once_with("/out/assets", save_module_weights=False)
    else:
        runtime.save_pretrained.assert_not_called()


def test_model_runtime_steps_only_the_trainable_modules():
    trainable = SimpleNamespace(optimizer=MagicMock(), lr_scheduler=None)
    trainable._build_lr_scheduler = lambda total_steps: setattr(trainable, "lr_scheduler", MagicMock())
    frozen = SimpleNamespace(optimizer=None, lr_scheduler=None, _build_lr_scheduler=MagicMock())
    runtime = OmniModelRuntime(MagicMock(), module_runtimes={"trainable": trainable, "frozen": frozen})
    assert runtime.optimizer is None and runtime.lr_scheduler is None

    runtime._build_optimizer()
    runtime._build_lr_scheduler(total_steps=10)

    assert list(runtime.optimizer.optimizers) == ["trainable"]
    assert list(runtime.lr_scheduler.schedulers) == ["trainable"]
    frozen._build_lr_scheduler.assert_called_once_with(10)


def test_metric_meter_collect_drains_only_the_metered_modules():
    class _MeteredModule(MetricMeterMixin):
        def estimate_flops(self, seqlens):
            return float(sum(seqlens))

    metered = _MeteredModule()
    metered.metric_meter_set_seqlens("encode", [3, 4])
    metered.metric_meter_add("encode")
    runtimes = {
        "metered": SimpleNamespace(omni_module=metered),
        "plain": SimpleNamespace(omni_module=torch.nn.Linear(1, 1)),
    }
    runtime = OmniModelRuntime(MagicMock(), module_runtimes=runtimes)

    assert runtime.metric_meter_collect() == {"metered": (7.0, [3, 4])}
    assert runtime.metric_meter_collect() == {"metered": (0.0, [])}


def test_composed_wrap_leaves_cache_reader_modules_on_meta(monkeypatch):
    """Under ``fsdp_scope='model'``, cache readers must not go through weight materialisation."""
    model = _model()
    meta_module = torch.nn.Linear(2, 2, device="meta")
    model.module_a = meta_module
    runtime = OmniModelRuntime(model)

    vae = MagicMock()
    vae.reads_offline_cache = True
    vae.model = meta_module
    # `module_compile_config` reads each module's own resolved accelerator.
    module_accelerator = SimpleNamespace(
        torch_compile=SimpleNamespace(enable=False),
        fsdp_config=SimpleNamespace(fsdp_mode="fsdp2"),
    )
    vae.args = SimpleNamespace(model_path="vae", lora_config=None, accelerator=module_accelerator)
    vae.weights_path = "vae"
    vae.build_after_omni_model_wrap = MagicMock()

    llm = MagicMock()
    llm.reads_offline_cache = False
    llm.model = model.module_b
    llm.args = SimpleNamespace(model_path="llm", lora_config=None, accelerator=module_accelerator)
    llm.weights_path = "llm"
    llm.skip_hf_weight_load = False
    llm.build_after_omni_model_wrap = MagicMock()

    runtime.module_runtimes = {"module_a": vae, "module_b": llm}
    runtime.omni_model_runtime_args = SimpleNamespace(
        accelerator=SimpleNamespace(
            fsdp_config=SimpleNamespace(
                fsdp_scope="model",
                # The composed wrap follows the top-level fsdp_mode; `fsdp2` keeps
                # the compile path reachable (a `ddp` wrap would select no child).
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

    def fake_parallelize(model, **kwargs):
        captured["expert_weight_fp8_all_gather"] = kwargs["expert_weight_fp8_all_gather"]
        captured["expert_fsdp_shard_dim"] = kwargs["expert_fsdp_shard_dim"]
        captured["weights_path"] = kwargs["weights_path"]
        captured["children"] = list(dict(model.named_children()))
        captured["compile_config"] = kwargs.get("compile_config")
        return model

    monkeypatch.setattr(
        "veomni.distributed.torch_parallelize.build_parallelize_model",
        fake_parallelize,
    )
    monkeypatch.setattr(
        "veomni.models.seed_omni.omni_model_runtime.use_parallel_state",
        lambda name: nullcontext(),
    )
    monkeypatch.setattr(
        "veomni.models.seed_omni.omni_module_runtime.composed_model_owns_wrap",
        lambda acc: True,
    )
    monkeypatch.setattr(
        "veomni.models.seed_omni.omni_model_runtime._scoped_no_split_modules",
        lambda modules: [],
    )

    runtime._parallelize_composed_model()

    assert captured["expert_weight_fp8_all_gather"] is True
    assert captured["expert_fsdp_shard_dim"] == 0
    assert list(captured["weights_path"]) == ["module_b"]
    assert "module_a" not in captured["children"]
    assert runtime.model.get_module("module_a") is meta_module
    assert all(p.is_meta for p in meta_module.parameters())
    assert vae.model is meta_module
    llm.build_after_omni_model_wrap.assert_called_once()
    vae.build_after_omni_model_wrap.assert_not_called()

    # The composed wrap must not compile: every module compiled itself before
    # handing the wrap over (see `OmniModuleRuntime._build_parallelized_model`).
    # Asserting the forwarded config here is what catches a launcher-level enable
    # being reintroduced in this caller — the per-module helper test cannot.
    assert captured["compile_config"] is not None
    assert captured["compile_config"].enable is False


def _exporting_runtime(checkpoint):
    return SimpleNamespace(model=MagicMock(name="model"), checkpoint=checkpoint, save_hf_or_lora=MagicMock())


def test_an_hf_source_run_exports_trained_modules_as_one_source_layout_checkpoint(monkeypatch):
    from veomni.models.seed_omni import omni_model_runtime
    from veomni.models.seed_omni.utils.hf_layout import HFSource

    full = _exporting_runtime(MagicMock(trainable_only=False))
    full.checkpoint.step_dir.return_value = "/run/checkpoints/global_step_4"
    lora = _exporting_runtime(MagicMock(trainable_only=True))
    frozen = _exporting_runtime(None)
    saved = MagicMock()
    monkeypatch.setattr(omni_model_runtime, "save_hf_source_checkpoint", saved)
    source = HFSource(path="/hf/Qwen3", model_type="qwen3")
    runtime = OmniModelRuntime(
        MagicMock(), module_runtimes={"full": full, "lora": lora, "frozen": frozen}, hf_source=source
    )
    state = SimpleNamespace(global_step=4)

    runtime.save_hf_or_lora(state, stage="train_end")

    lora.checkpoint.save_lora.assert_called_once_with(state, stage="train_end")
    full.checkpoint.prepare_export.assert_called_once_with(state, "train_end")
    full.checkpoint.save_hf_or_lora.assert_not_called()
    saved.assert_called_once_with(
        source, {"full": (full.model, full.checkpoint.parallel_state)}, "/run/checkpoints/global_step_4/hf_ckpt"
    )
    for module in (full, lora, frozen):
        module.save_hf_or_lora.assert_not_called()


def test_a_split_run_exports_every_module_on_its_own():
    modules = {name: _exporting_runtime(MagicMock()) for name in ("a", "b")}
    runtime = OmniModelRuntime(MagicMock(), module_runtimes=modules)
    state = SimpleNamespace(global_step=2)

    runtime.save_hf_or_lora(state, stage="step_end")

    for module in modules.values():
        module.save_hf_or_lora.assert_called_once_with(state, stage="step_end")


def test_composed_wrap_exposes_lora_wrapper_for_peft_weight_loading_and_restores_modules(monkeypatch):
    """Under ``fsdp_scope='model'``, child ``VeOmniLoraModel`` wrappers are exposed during wrap and restored."""
    from veomni.lora import VeOmniLoraConfig, VeOmniLoraModel
    from veomni.lora.weight_loading import make_peft_key_mapper
    from veomni.models.seed_omni import omni_model_runtime

    class _LinearMod(_NativeModule):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 4, bias=False)
            self.norm = torch.nn.LayerNorm(4)

    lora_mod = _LinearMod()
    lora_wrapper = VeOmniLoraModel(lora_mod, VeOmniLoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"]))
    # Sibling had global lora_config that matched nothing, so its runtime.model stays bare.
    unmatched_mod = _NativeModule()

    cfg = OmniConfig(
        _module_entries={"llm": {"model_path": "llm"}, "other": {"model_path": "other"}},
        training_graphs={},
        generation_graphs={},
    )
    omni_model = OmniModel(cfg, {"llm": lora_mod, "other": unmatched_mod})

    llm_rt = SimpleNamespace(
        model=lora_wrapper,
        omni_module=lora_mod,
        weights_path="llm",
        reads_offline_cache=False,
        skip_hf_weight_load=False,
        build_after_omni_model_wrap=MagicMock(),
        args=SimpleNamespace(
            lora_config={"target_modules": ["q_proj"], "lora_adapter": "/tmp/adapter"}, basic_modules=[]
        ),
    )
    other_rt = SimpleNamespace(
        model=unmatched_mod,
        omni_module=unmatched_mod,
        weights_path="other",
        reads_offline_cache=False,
        skip_hf_weight_load=False,
        build_after_omni_model_wrap=MagicMock(),
        args=SimpleNamespace(lora_config={"target_modules": ["q_proj"]}, basic_modules=[]),
    )

    runtime = OmniModelRuntime(
        omni_model,
        module_runtimes={"llm": llm_rt, "other": other_rt},
        omni_model_runtime_args=SimpleNamespace(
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
        ),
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

    monkeypatch.setattr(omni_model_runtime, "use_parallel_state", lambda name: nullcontext())
    monkeypatch.setattr("veomni.distributed.torch_parallelize.build_parallelize_model", fake_build_parallelize)

    runtime._parallelize_composed_model(for_inference=False)

    assert observed["llm_child"] is lora_wrapper
    assert observed["other_child"] is unmatched_mod
    assert observed["module_is_peft_model"] == {"llm": True, "other": False}
    assert observed["module_adapter_path"] == {"llm": "/tmp/adapter", "other": None}
    assert observed["q_proj_mapped_exists"] is True
    assert observed["norm_mapped_exists"] is True
    assert omni_model._modules["llm"] is lora_mod
    assert llm_rt.model is lora_wrapper


def test_composed_wrap_for_inference_disables_mixed_precision(monkeypatch):
    """``_parallelize_composed_model(for_inference=True)`` disables mixed precision before wrapping."""
    from veomni.models.seed_omni import omni_model_runtime

    mod = _NativeModule()
    cfg = OmniConfig(_module_entries={"llm": {"model_path": "llm"}}, training_graphs={}, generation_graphs={})
    omni_model = OmniModel(cfg, {"llm": mod})
    llm_rt = SimpleNamespace(
        model=mod,
        omni_module=mod,
        weights_path="llm",
        reads_offline_cache=False,
        skip_hf_weight_load=False,
        build_after_omni_model_wrap=MagicMock(),
        args=SimpleNamespace(lora_config=None, basic_modules=[]),
    )
    runtime = OmniModelRuntime(
        omni_model,
        module_runtimes={"llm": llm_rt},
        omni_model_runtime_args=SimpleNamespace(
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
        ),
    )

    observed: dict = {}

    def fake_build_parallelize(m, **kw):
        observed["mixed_precision_enable"] = kw["mixed_precision"].enable
        return m

    monkeypatch.setattr(omni_model_runtime, "use_parallel_state", lambda name: nullcontext())
    monkeypatch.setattr("veomni.distributed.torch_parallelize.build_parallelize_model", fake_build_parallelize)

    runtime._parallelize_composed_model(for_inference=True)

    assert observed["mixed_precision_enable"] is False
    assert runtime.omni_model_runtime_args.accelerator.fsdp_config.mixed_precision.enable is False
