"""Tests for the runtime config / OmniConfig split and per-module runtime args.

The in-tree fake model and shipped DeepSeek recipes exercise argument
resolution without loading model weights.
"""

from __future__ import annotations

import inspect
import json
import os
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch import nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments.omni_arguments_types import (
    OmniArguments,
    OmniDataArguments,
    OmniInferArguments,
    OmniModelRuntimeArguments,
    build_omni_model_runtime_args,
    build_omni_module_runtime_args,
)
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.ops import OpsSelection, SiteOverride, VeomniOp


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


MODULE_A = "fake_module_a"
MODULE_B = "fake_module_b"


def _cfg_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "configs" / "seed_omni" / "fake_model"


def _omni_args(*, model_path: str = "/tmp/fake_omni", **launcher_config) -> OmniArguments:
    cfg_dir = _cfg_dir()
    return OmniArguments(
        model=OmniModelRuntimeArguments(
            model_path=model_path,
            model_config={
                "modules": str(cfg_dir / "train/modules_train.yaml"),
                "train_graph": str(cfg_dir / "train/graph_train.yaml"),
                "infer_graph": {"infer_gen": str(cfg_dir / "infer/graph_infer_gen.yaml")},
                **launcher_config,
            },
        ),
        data=OmniDataArguments(train_path=""),
        infer=OmniInferArguments(),
    )


def _with_module_configs(cfg: OmniConfig) -> OmniConfig:
    """Attach the module configs an ``OmniModel`` would have taken off live modules.

    ``OmniConfig.save_pretrained`` writes each module's own ``config.json`` into
    its subfolder, and only ``OmniModel.__init__`` (from the modules it is given)
    or ``OmniConfig.from_pretrained`` (from disk) fill ``_module_configs``. A
    config projected straight from launcher arguments has never seen a module,
    so a test that saves one has to stand in for that step.
    """
    from veomni.models.seed_omni.modules.fake_model.fake_module_a.configuration import FakeModuleAConfig
    from veomni.models.seed_omni.modules.fake_model.fake_module_b.configuration import FakeModuleBConfig

    config_classes = {MODULE_A: FakeModuleAConfig, MODULE_B: FakeModuleBConfig}
    for name in cfg.module_names:
        cfg._module_configs[name] = config_classes[name]()
    return cfg


def _model_runtime(**kwargs) -> OmniModelRuntimeArguments:
    return build_omni_model_runtime_args(_omni_args(**kwargs))


def test_runtime_config_keeps_the_full_launcher_view():
    """The builder returns the runtime view — nothing from the YAML is dropped."""
    runtime_cfg = _model_runtime()

    assert isinstance(runtime_cfg, OmniModelRuntimeArguments)
    assert runtime_cfg.model_path == "/tmp/fake_omni"
    assert runtime_cfg.seed_omni_model_path == "/tmp/fake_omni"
    assert runtime_cfg.resolved_model_path == "/tmp/fake_omni"
    module_a = runtime_cfg.modules[MODULE_A]
    assert module_a.accelerator.fsdp_config.fsdp_mode == "ddp"
    assert module_a.model_path.startswith("/tmp/fake_omni")


def test_to_hf_config_projects_onto_the_checkpoint_view():
    """Each module becomes one flat checkpoint entry, kernels included."""
    runtime_cfg = _model_runtime()
    cfg = runtime_cfg.to_hf_config()

    assert isinstance(cfg, OmniConfig)
    assert set(cfg.module_names) == {MODULE_A, MODULE_B}
    entry = cfg._module_entries[MODULE_A]
    for launcher_only in ("accelerator", "optimizer", "train", "data"):
        assert launcher_only not in entry
    # The resolved absolute `model_path` IS carried into this in-memory runtime
    # view (needed so `OmniModel.from_pretrained` / `OmniProcessor.from_config`
    # resolve a module living outside the composed checkpoint root — e.g. a ViT
    # sourced from a different HF model — instead of silently re-deriving the
    # wrong `checkpoint_root/module_name` path). It still never reaches an
    # actually persisted checkpoint: `OmniConfig.to_dict` renames every entry
    # back to its own subfolder. Kernels are carried so the checkpoint
    # remembers what each module was trained with.
    assert entry["model_path"] == runtime_cfg.modules[MODULE_A].model_path
    for name in (MODULE_A, MODULE_B):
        runtime_ops = runtime_cfg.modules[name].ops_implementation
        assert runtime_ops.attn_implementation is not None
        assert cfg._module_entries[name]["ops_implementation"]["attn_implementation"] == (
            runtime_ops.attn_implementation
        )


def test_hf_export_strips_model_path_from_the_persisted_checkpoint():
    """`model_path` is an in-memory load path; a persisted entry names its own subfolder."""
    runtime_cfg = _model_runtime()
    cfg = runtime_cfg.to_hf_config()
    # sanity: in-memory it is wherever the launcher resolved the module to
    assert cfg._module_entries[MODULE_A]["model_path"] != MODULE_A

    exported = cfg.copy_for_hf_export()
    assert exported._module_entries[MODULE_A]["model_path"] == MODULE_A


def test_to_hf_config_carries_graphs_and_scenario_selection():
    runtime_cfg = _model_runtime()
    cfg = runtime_cfg.to_hf_config()

    assert cfg.training_graph == runtime_cfg.training_graph
    assert cfg.infer_types == runtime_cfg.infer_types
    assert cfg.generation_graph == runtime_cfg.generation_graph


def test_to_hf_config_does_not_alias_runtime_graphs():
    """Mutating the exported config must not reach back into the runtime config."""
    runtime_cfg = _model_runtime()
    cfg = runtime_cfg.to_hf_config()

    cfg.training_graph.append({"from": "bogus", "to": "end"})
    assert {"from": "bogus", "to": "end"} not in runtime_cfg.training_graph


def test_to_hf_config_does_not_alias_nested_model_config():
    """`model_config` reaches config.json, so a nested alias could poison a checkpoint."""
    runtime_cfg = _model_runtime()
    runtime_cfg.modules[MODULE_B].model_config = {"freeze": True}
    cfg = runtime_cfg.to_hf_config()

    cfg._module_entries[MODULE_B]["model_config"]["freeze"] = False
    assert runtime_cfg.modules[MODULE_B].model_config.get("freeze") is not False


def test_build_omni_module_runtime_args_resolves_relative_model_paths():
    args = _omni_args(model_path="/tmp/fake_omni")
    modules = build_omni_module_runtime_args(
        args._to_module_global_args(),
        "/tmp/fake_omni",
        str(_cfg_dir() / "train/modules_train.yaml"),
    )
    assert modules[MODULE_A].model_path.startswith("/tmp/fake_omni")


def test_build_omni_module_runtime_args_merges_module_optimizer():
    """Global ``model.optimizer`` is the base; per-module YAML can override."""
    from veomni.arguments import OptimizerConfig
    from veomni.arguments.omni_arguments_types import OmniModuleRuntimeArguments

    global_args = OmniModuleRuntimeArguments(
        model_path="/tmp/fake_omni",
        optimizer=OptimizerConfig(lr=1e-4, weight_decay=0.01),
    )
    modules = build_omni_module_runtime_args(
        global_args,
        "/tmp/fake_omni",
        {
            MODULE_B: {"optimizer": {"lr": 2e-5, "weight_decay": 0.0}},
            MODULE_A: {"model_path": MODULE_A},
        },
    )
    assert modules[MODULE_B].optimizer.lr == 2e-5
    assert modules[MODULE_B].optimizer.weight_decay == 0.0
    assert modules[MODULE_A].optimizer.lr == 1e-4
    assert modules[MODULE_A].optimizer.weight_decay == 0.01


def test_omni_arguments_build_model_runtime_args_modules_match_builder():
    args = _omni_args()
    modules_yaml = str(_cfg_dir() / "infer/modules_infer_fsdp.yaml")
    args.model.model_config["modules"] = modules_yaml
    built = build_omni_model_runtime_args(args, for_inference=True).modules
    direct = build_omni_module_runtime_args(
        args._to_module_global_args(),
        args.model.model_path,
        modules_yaml,
        for_inference=True,
    )
    assert set(built) == set(direct)
    assert built[MODULE_A].accelerator.fsdp_config.fsdp_mode == direct[MODULE_A].accelerator.fsdp_config.fsdp_mode


def test_omni_arguments_build_model_runtime_args_returns_the_runtime_view():
    args = _omni_args()
    runtime_cfg = build_omni_model_runtime_args(args)
    assert isinstance(runtime_cfg, OmniModelRuntimeArguments)
    assert runtime_cfg.modules[MODULE_B].model_path.startswith("/tmp/fake_omni")


def test_build_model_runtime_args_carries_every_infer_graph_scenario():
    args = _omni_args()
    cfg_dir = _cfg_dir()
    args.model.model_config["infer_graph"] = {
        "infer_gen": str(cfg_dir / "infer/graph_infer_gen.yaml"),
        "infer_und": str(cfg_dir / "infer/graph_infer_und.yaml"),
    }
    args.model.set_launcher_config("infer_type", "infer_und")

    cfg = build_omni_model_runtime_args(args)
    assert set(cfg.infer_types) == {"infer_gen", "infer_und"}
    assert cfg.infer_type == "infer_und"
    assert cfg.generation_graphs["infer_und"] is not None


def test_build_model_runtime_args_defaults_infer_type_to_first_scenario():
    args = _omni_args()
    cfg_dir = _cfg_dir()
    args.model.model_config["infer_graph"] = {
        "infer_gen": str(cfg_dir / "infer/graph_infer_gen.yaml"),
        "infer_und": str(cfg_dir / "infer/graph_infer_und.yaml"),
    }
    args.model.model_config.pop("infer_type", None)

    cfg = build_omni_model_runtime_args(args)
    assert cfg.infer_type == "infer_gen"
    assert args.model.launcher_config("infer_type") == "infer_gen"


def test_build_model_runtime_args_rejects_unknown_infer_type():
    args = _omni_args()
    args.model.set_launcher_config("infer_type", "does_not_exist")
    with pytest.raises(KeyError, match="infer_type"):
        build_omni_model_runtime_args(args)


def test_build_model_runtime_args_carries_every_train_graph_scenario():
    args = _omni_args()
    train_graph = str(_cfg_dir() / "train/graph_train.yaml")
    args.model.model_config["train_graph"] = {"train": train_graph, "alt": train_graph}
    args.model.set_launcher_config("train_type", "train")

    cfg = build_omni_model_runtime_args(args)
    assert set(cfg.train_types) == {"train", "alt"}
    assert cfg.train_type == "train"


def test_build_model_runtime_args_defaults_train_type_for_single_path():
    args = _omni_args()
    args.model.model_config.pop("train_type", None)

    cfg = build_omni_model_runtime_args(args)
    assert cfg.train_type == "default"
    assert args.model.launcher_config("train_type") == "default"


def test_build_model_runtime_args_rejects_unknown_train_type():
    args = _omni_args()
    train_graph = str(_cfg_dir() / "train/graph_train.yaml")
    args.model.model_config["train_graph"] = {"train": train_graph, "alt": train_graph}
    args.model.set_launcher_config("train_type", "does_not_exist")
    with pytest.raises(KeyError, match="train_type"):
        build_omni_model_runtime_args(args)


def test_infer_module_overrides_apply_eager_defaults():
    args = _omni_args()
    train_args = build_omni_model_runtime_args(args).modules
    assert train_args[MODULE_B].accelerator.fsdp_config.fsdp_mode == "fsdp2"

    args.model.model_config["modules"] = str(_cfg_dir() / "infer/modules_infer_eager.yaml")
    infer_args = build_omni_model_runtime_args(args, for_inference=True).modules
    assert infer_args[MODULE_B].accelerator.fsdp_config.fsdp_mode == "eager"


def test_a_model_scope_wrap_rejects_eager_modules_before_loading_them():
    """Inference defaults modules to eager but not the top level, so a
    ``fsdp_scope='model'`` run would otherwise load all weights, then fail at wrap time."""
    args = _omni_args()
    args.model.accelerator.fsdp_config.fsdp_scope = "model"
    assert build_omni_model_runtime_args(args).modules[MODULE_B].accelerator.fsdp_config.fsdp_mode == "fsdp2"

    args.model.model_config["modules"] = str(_cfg_dir() / "infer/modules_infer_eager.yaml")
    with pytest.raises(ValueError, match=rf"fsdp_mode='eager': \['{MODULE_A}', '{MODULE_B}'\]"):
        build_omni_model_runtime_args(args, for_inference=True)


def test_training_keeps_module_fsdp_modes():
    args = _omni_args()
    runtime_args = build_omni_model_runtime_args(args).modules
    assert runtime_args[MODULE_A].accelerator.fsdp_config.fsdp_mode == "ddp"
    assert runtime_args[MODULE_B].accelerator.fsdp_config.fsdp_mode == "fsdp2"


def test_runtime_to_hf_config_roundtrips_through_checkpoint(tmp_path):
    """Graphs survive an export round-trip; module identity re-anchors under the new root.

    ``hf_cfg`` (pre-export, in-memory) carries each module's resolved absolute
    ``model_path`` (see ``test_to_hf_config_projects_onto_the_checkpoint_view``).
    Saving re-roots them: the persisted config only ever names each module by
    its subfolder *relative to wherever it is reloaded from*, so a
    self-contained checkpoint re-anchors every module under itself rather than
    the original (possibly foreign) launcher path.
    """
    runtime_cfg = _model_runtime(model_path=str(tmp_path))
    export_root = tmp_path / "exported"
    hf_cfg = _with_module_configs(runtime_cfg.to_hf_config())
    # Read before saving: `to_dict` rewrites these onto the module names.
    loaded_from = {name: hf_cfg._module_entries[name]["model_path"] for name in hf_cfg.module_names}
    hf_cfg.save_pretrained(export_root)

    reloaded = OmniConfig.from_pretrained(export_root)
    assert reloaded.infer_types == hf_cfg.infer_types
    assert reloaded.training_graph == hf_cfg.training_graph
    assert set(reloaded.module_names) == set(hf_cfg.module_names)
    for name in hf_cfg.module_names:
        assert reloaded._module_entries[name]["model_path"] == name
        assert os.path.basename(loaded_from[name]) == name
        assert (
            reloaded._module_entries[name]["ops_implementation"]["attn_implementation"]
            == runtime_cfg.modules[name].ops_implementation.attn_implementation
        )


def _exported_root(tmp_path) -> Path:
    exported = tmp_path / "exported"
    _with_module_configs(_model_runtime(model_path=str(tmp_path)).to_hf_config()).save_pretrained(exported)
    return exported


def _exported_attn(exported: Path, name: str) -> str:
    return OmniConfig.from_pretrained(exported)._module_entries[name]["ops_implementation"]["attn_implementation"]


def _args_over(exported: Path, modules: dict | str | None = None) -> OmniArguments:
    model_config = {} if modules is None else {"modules": modules}
    return OmniArguments(
        model=OmniModelRuntimeArguments(model_path=str(exported), model_config=model_config),
        data=OmniDataArguments(train_path=""),
        infer=OmniInferArguments(),
    )


def _with_checkpoint_accelerator(exported: Path, **by_module: str) -> None:
    """Hand-write an ``accelerator`` onto checkpoint entries.

    Export never writes one — ``to_hf_config`` projects the model fields only —
    so a hand-written ``config.json`` is the only way this layer carries one.
    """
    config_file = exported / "config.json"
    payload = json.loads(config_file.read_text(encoding="utf-8"))
    for name, mode in by_module.items():
        payload["_module_entries"][name]["accelerator"] = {"fsdp_config": {"fsdp_mode": mode}}
    config_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_launcher_module_args_win_over_the_persisted_kernels(tmp_path):
    """Persisting kernels does not freeze them into the checkpoint.

    The eager-inference path (``OmniInferencer``) hands
    ``OmniModel.from_pretrained`` a ``config=`` projected from the launcher's
    per-module args, so a relaunch that changes a kernel must see its own value.
    """
    exported = _exported_root(tmp_path)
    assert _exported_attn(exported, MODULE_B) not in (None, "sdpa")

    relaunched = _model_runtime(model_path=str(tmp_path))
    relaunched.modules[MODULE_B].ops_implementation.attn_implementation = "sdpa"

    from_launcher = relaunched.to_hf_config()
    assert from_launcher._module_entries[MODULE_B]["ops_implementation"]["attn_implementation"] == "sdpa"


def test_the_checkpoint_fills_in_what_the_launcher_yaml_leaves_out(tmp_path):
    """A launcher YAML does not shut the checkpoint's own values out.

    ``modules_train.yaml`` pins each module's attention and no infer YAML repeats
    it, so without the checkpoint layer an inference run would silently drop to
    the global value.
    """
    from veomni.arguments import OpsImplementationConfig

    exported = _exported_root(tmp_path)
    # `fake_module_a` is pinned to eager attention, unlike the global default:
    # a module whose exported value matched the global would pass whether or
    # not the checkpoint was consulted.
    trained_attn = _exported_attn(exported, MODULE_A)
    assert trained_attn != OpsImplementationConfig().attn_implementation

    modules = build_omni_model_runtime_args(
        _args_over(exported, str(_cfg_dir() / "infer/modules_infer_eager.yaml")), for_inference=True
    ).modules

    # The infer YAML names no kernels, so the exported ones stand...
    assert modules[MODULE_A].ops_implementation.attn_implementation == trained_attn
    # ...and it does name parallelism, which the checkpoint must not undo.
    assert modules[MODULE_A].accelerator.fsdp_config.fsdp_mode == "eager"


def test_a_launcher_yaml_still_wins_where_it_names_the_same_field(tmp_path):
    """The checkpoint is a default, not a freeze; deep-merged per field."""
    from veomni.arguments import OpsImplementationConfig

    exported = _exported_root(tmp_path)
    modules_yaml = {MODULE_A: {}, MODULE_B: {"ops_implementation": {"attn_implementation": "sdpa"}}}

    modules = build_omni_model_runtime_args(_args_over(exported, modules_yaml)).modules

    assert (
        modules[MODULE_B].ops_implementation.attn_implementation
        == OpsImplementationConfig(attn_implementation="sdpa").attn_implementation
    )
    # Untouched by the YAML, so still the exported value rather than the global.
    assert modules[MODULE_A].ops_implementation.attn_implementation == _exported_attn(exported, MODULE_A)


@pytest.fixture
def cpu_module_args(monkeypatch):
    # Parse GPU recipes on CPU even when the host has an NPU or MLU package installed.
    monkeypatch.setattr("veomni.utils.device.IS_NPU_AVAILABLE", False)
    monkeypatch.setattr("veomni.utils.import_utils.is_torch_mlu_available", lambda: False)
    return _omni_args()._to_module_global_args()


def test_deepseek_v41_deepgemm_replaces_checkpoint_qat(cpu_module_args, monkeypatch):
    from veomni.ops.kernels.moe_experts.standard import deepgemm

    monkeypatch.setenv("WORLD_SIZE", "128")
    recipes = _cfg_dir().parent / "DeepSeek/deepseek_v41_flash"
    root = cpu_module_args.model_path
    qat = build_omni_module_runtime_args(cpu_module_args, root, recipes / "qat/modules_train.yaml")
    checkpoint = OmniModelRuntimeArguments(model_path=root, modules=qat).to_hf_config()._module_entries
    modules = build_omni_module_runtime_args(
        cpu_module_args, root, recipes / "deepgemm/modules_train.yaml", checkpoint_modules=checkpoint
    )

    for name in ("deepseek_v41_llm", "deepseek_v41_mtp"):
        assert checkpoint[name]["ops_implementation"]["moe_implementation"]["kwargs"]["block_size"] == 32
        ops = modules[name].ops_implementation
        assert ops.linear_implementation == ops.gated_mlp_implementation == "deepgemm"
        assert ops.moe_implementation == OpsSelection(name="deepgemm", kwargs={"dtype": "fp8"})
        # Check the actual wrapper's keyword contract without requiring a GPU.
        inspect.signature(deepgemm.wrapper).bind_partial(**ops.moe_implementation.kwargs)


def _module_ops(**selections):
    return {MODULE_A: {"ops_implementation": selections}}


def _merge_qat_linear(global_args, override):
    qat = {
        "name": "qat",
        "kwargs": {"dtype": "fp8", "block_size": 32},
        "overrides": [{"site": "lm_head", "name": "eager"}],
    }
    modules = build_omni_module_runtime_args(
        global_args,
        global_args.model_path,
        _module_ops(linear_implementation=override),
        checkpoint_modules=_module_ops(linear_implementation=qat),
    )
    return modules[MODULE_A].ops_implementation.linear_implementation


def test_eager_linear_drops_checkpoint_kwargs_and_overrides(cpu_module_args):
    selection = _merge_qat_linear(cpu_module_args, {"name": "eager"})
    assert selection == OpsSelection(name="eager")
    linear, x = nn.Linear(4, 4), torch.randn(2, 4)
    torch.testing.assert_close(VeomniOp("linear", "standard", selection)(linear, x), linear(x))


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        (
            {"name": "qat", "kwargs": {"block_size": 64}},
            OpsSelection(
                name="qat", kwargs={"dtype": "fp8", "block_size": 64}, overrides=[SiteOverride("lm_head", "eager")]
            ),
        ),
        ({"name": "torchao", "kwargs": {"dtype": "fp8"}}, OpsSelection(name="torchao", kwargs={"dtype": "fp8"})),
        ({"overrides": []}, OpsSelection(name="qat", kwargs={"dtype": "fp8", "block_size": 32})),
        ({"kwargs": None}, OpsSelection(name="qat", overrides=[SiteOverride("lm_head", "eager")])),
        ({"name": None}, OpsSelection()),
        (None, None),
        ("qat", "qat"),
    ],
    ids=["same-name", "switch", "clear-overrides", "clear-kwargs", "default-name", "clear-site", "bare-name"],
)
def test_linear_selection_layering(cpu_module_args, override, expected):
    assert _merge_qat_linear(cpu_module_args, override) == expected


def test_partial_selections_keep_backend_names_without_mutating_inputs(cpu_module_args):
    cpu_module_args.ops_implementation.kv_round_implementation = OpsSelection(
        name="triton", overrides=[SiteOverride("window_kv", "eager")]
    )
    site = "layers.0.q_a_proj"
    checkpoint = _module_ops(
        gated_mlp_implementation="qat",
        moe_implementation={"name": "qat", "kwargs": {"dtype": "fp8"}},
        linear_implementation={"overrides": [{"site": site, "name": "qat", "kwargs": {"dtype": "fp8"}}]},
        kv_round_implementation={"name": "none"},
    )
    launcher = _module_ops(
        gated_mlp_implementation={"kwargs": {"block_size": 64}},
        moe_implementation={"kwargs": {"block_size": 64}},
        linear_implementation={"name": "eager"},
    )
    before = deepcopy((cpu_module_args, checkpoint, launcher))
    modules = build_omni_module_runtime_args(
        cpu_module_args, cpu_module_args.model_path, launcher, checkpoint_modules=checkpoint
    )
    ops = modules[MODULE_A].ops_implementation
    assert ops.gated_mlp_implementation == OpsSelection(name="qat", kwargs={"block_size": 64})
    assert ops.moe_implementation == OpsSelection(name="qat", kwargs={"dtype": "fp8", "block_size": 64})
    assert ops.linear_implementation.resolve(site) == ("qat", {"dtype": "fp8"})
    assert ops.linear_implementation.resolve("lm_head") == ("eager", {})
    assert ops.kv_round_implementation == OpsSelection(name="none")
    assert (cpu_module_args, checkpoint, launcher) == before


@pytest.mark.parametrize(
    ("checkpoint_name", "launcher_name", "expected_name", "keeps_override"),
    [
        ("fused_triton", "fused_mlu_triton", "fused_triton", True),
        ("fused_mlu_triton", "fused_triton", "fused_triton", True),
        ("fused_quack", "fused", "fused_quack", True),
        ("fused_triton", "fused", "fused_quack", False),
    ],
    ids=["to-alias", "from-alias", "same-host-fused", "different-host-fused"],
)
def test_moe_alias_layering_compares_canonical_backend_names(
    cpu_module_args, checkpoint_name, launcher_name, expected_name, keeps_override
):
    override = SiteOverride("layers.0.mlp", "eager")
    checkpoint = _module_ops(
        moe_implementation={"name": checkpoint_name, "overrides": [{"site": override.site, "name": override.name}]}
    )
    launcher = _module_ops(moe_implementation={"name": launcher_name})
    modules = build_omni_module_runtime_args(
        cpu_module_args, cpu_module_args.model_path, launcher, checkpoint_modules=checkpoint
    )
    expected = OpsSelection(name=expected_name, overrides=[override] if keeps_override else [])
    assert modules[MODULE_A].ops_implementation.moe_implementation == expected


def test_kv_round_inheritance_follows_the_consuming_variant(cpu_module_args, monkeypatch):
    from veomni.ops import OP_REGISTRY
    from veomni.ops.platform import GpuKernelRequirement

    # ROCm with Triton defaults to Triton for FP8 but eager for FP4.
    monkeypatch.setattr("veomni.ops.registry.get_device_type", lambda: GpuKernelRequirement.device)
    monkeypatch.setattr("veomni.ops.platform.gpu.IS_CUDA_AVAILABLE", True)
    monkeypatch.setattr(torch.version, "hip", "6.4")
    monkeypatch.setattr("veomni.ops.registry.is_package_available", lambda package: package == "triton")
    assert [OP_REGISTRY.default_impl("kv_round", v) for v in ("standard", "fp4")] == ["triton", "eager"]

    def load(checkpoint, **selection):
        return build_omni_module_runtime_args(
            cpu_module_args,
            cpu_module_args.model_path,
            _module_ops(kv_round_implementation=selection),
            checkpoint_modules=checkpoint,
        )[MODULE_A]

    rule = {"site": r"layers\.0\.(window_kv|compress_kv|indexer)", "name": "none"}
    checkpoint = _module_ops(kv_round_implementation={"name": None, "overrides": [rule]})
    module = load(checkpoint, name="eager")
    saved = {MODULE_A: json.loads(json.dumps(module.to_hf_config()))}
    for runtime in (module, load(saved)):
        selection = runtime.ops_implementation.kv_round_implementation
        site = "layers.0.compress_kv"  # The same site constructs both handles.
        assert VeomniOp("kv_round", "standard", selection, site=site).impl == "eager"
        assert VeomniOp("kv_round", "fp4", selection, site=site).impl == "none"
    assert load(saved, overrides=[]).ops_implementation.kv_round_implementation == OpsSelection(name="eager")


def test_a_checkpoint_accelerator_overlay_reaches_training(tmp_path):
    """Parallelism layers like everything else, and the YAML still wins."""
    exported = _exported_root(tmp_path)
    _with_checkpoint_accelerator(exported, **{MODULE_A: "ddp", MODULE_B: "ddp"})

    modules = build_omni_model_runtime_args(
        _args_over(exported, {MODULE_A: {}, MODULE_B: {"accelerator": {"fsdp_config": {"fsdp_mode": "fsdp2"}}}})
    ).modules

    assert modules[MODULE_A].accelerator.fsdp_config.fsdp_mode == "ddp"
    assert modules[MODULE_B].accelerator.fsdp_config.fsdp_mode == "fsdp2"


def test_inference_stays_eager_over_a_checkpoint_accelerator(tmp_path):
    """A checkpoint must not make an inference run distributed on its own."""
    exported = _exported_root(tmp_path)
    _with_checkpoint_accelerator(exported, **{MODULE_A: "fsdp2", MODULE_B: "fsdp2"})

    modules = build_omni_model_runtime_args(
        _args_over(exported, {MODULE_A: {}, MODULE_B: {"accelerator": {"fsdp_config": {"fsdp_mode": "ddp"}}}}),
        for_inference=True,
    ).modules

    # `{}` names the module without saying anything about it, so the layers beneath it stand.
    assert modules[MODULE_A].accelerator.fsdp_config.fsdp_mode == "eager"
    # Still overridable by the run's own YAML, which is the layer above.
    assert modules[MODULE_B].accelerator.fsdp_config.fsdp_mode == "ddp"


def test_a_launcher_less_inference_run_is_eager_and_keeps_the_exported_kernels(tmp_path):
    """No ``modules:`` YAML at all: the checkpoint decides the module set."""
    exported = _exported_root(tmp_path)
    _with_checkpoint_accelerator(exported, **{MODULE_A: "fsdp2"})
    trained_attn = _exported_attn(exported, MODULE_A)

    modules = build_omni_model_runtime_args(_args_over(exported), for_inference=True).modules

    assert set(modules) == {MODULE_A, MODULE_B}
    assert modules[MODULE_A].accelerator.fsdp_config.fsdp_mode == "eager"
    assert not modules[MODULE_A].broadcast_model_weights_from_rank0
    # The eager default masks parallelism only — the exported kernels still land.
    assert modules[MODULE_A].ops_implementation.attn_implementation == trained_attn
    assert Path(modules[MODULE_A].model_path) == exported / MODULE_A


def test_build_model_runtime_args_reads_graphs_from_omni_checkpoint(tmp_path):
    """A self-contained omni checkpoint supplies graphs — no launcher YAML refs needed."""
    runtime_cfg = _model_runtime(model_path=str(tmp_path))
    export_root = tmp_path / "exported"
    _with_module_configs(runtime_cfg.to_hf_config()).save_pretrained(export_root)

    args = OmniArguments(
        model=OmniModelRuntimeArguments(model_path=str(export_root)),
        data=OmniDataArguments(train_path=""),
        infer=OmniInferArguments(),
    )
    cfg = build_omni_model_runtime_args(args)
    assert cfg.training_graph == runtime_cfg.training_graph
    assert cfg.infer_types == runtime_cfg.infer_types


def test_a_launcher_infer_graph_does_not_inherit_the_checkpoint_infer_type(tmp_path):
    """The checkpoint's ``infer_type`` names one of its own scenarios, not the launcher's."""
    infer_dir = _cfg_dir() / "infer"
    runtime_cfg = _model_runtime(
        model_path=str(tmp_path),
        infer_graph={"infer_und": str(infer_dir / "graph_infer_und.yaml")},
        infer_type="infer_und",
    )
    export_root = tmp_path / "exported"
    _with_module_configs(runtime_cfg.to_hf_config()).save_pretrained(export_root)
    assert OmniConfig.from_pretrained(export_root).infer_type == "infer_und"

    args = OmniArguments(
        model=OmniModelRuntimeArguments(
            model_path=str(export_root),
            model_config={"infer_graph": {"understanding": str(infer_dir / "graph_infer_und.yaml")}},
        ),
        data=OmniDataArguments(train_path=""),
        infer=OmniInferArguments(),
    )
    assert build_omni_model_runtime_args(args, for_inference=True).infer_type == "understanding"


def test_build_model_runtime_args_merges_checkpoint_generation_kwargs(tmp_path):
    """Checkpoint ``generation_kwargs`` supply the defaults and ``infer.generation_kwargs`` overrides per key,
    even when the launcher YAML also declares ``model.model_config.infer_graph``."""
    infer_dir = _cfg_dir() / "infer"
    runtime_cfg = _model_runtime(
        model_path=str(tmp_path),
        infer_graph={"infer_und": str(infer_dir / "graph_infer_und.yaml")},
        infer_type="infer_und",
    )
    runtime_cfg.generation_kwargs = {"num_timesteps": 50, "timestep_shift": 3.0}
    export_root = tmp_path / "exported"
    _with_module_configs(runtime_cfg.to_hf_config()).save_pretrained(export_root)

    args = OmniArguments(
        model=OmniModelRuntimeArguments(model_path=str(export_root)),
        data=OmniDataArguments(train_path=""),
        infer=OmniInferArguments(generation_kwargs={"num_timesteps": 10}),
    )
    resolved = build_omni_model_runtime_args(args, for_inference=True)
    assert resolved.generation_kwargs == {"num_timesteps": 10, "timestep_shift": 3.0}

    args_with_launcher_graph = OmniArguments(
        model=OmniModelRuntimeArguments(
            model_path=str(export_root),
            model_config={"infer_graph": {"understanding": str(infer_dir / "graph_infer_und.yaml")}},
        ),
        data=OmniDataArguments(train_path=""),
        infer=OmniInferArguments(generation_kwargs={"num_timesteps": 10}),
    )
    resolved_with_launcher_graph = build_omni_model_runtime_args(args_with_launcher_graph, for_inference=True)
    assert resolved_with_launcher_graph.generation_kwargs == {"num_timesteps": 10, "timestep_shift": 3.0}


def test_build_model_runtime_args_keeps_every_training_scenario_from_omni_checkpoint(tmp_path):
    """The checkpoint stores the whole ``training_graphs`` map and its ``train_type``;
    reading back only the active graph would rename it ``default`` and drop the rest."""
    graph = str(_cfg_dir() / "train/graph_train.yaml")
    runtime_cfg = _model_runtime(
        model_path=str(tmp_path), train_graph={"train": graph, "alt": graph}, train_type="alt"
    )
    export_root = tmp_path / "exported"
    _with_module_configs(runtime_cfg.to_hf_config()).save_pretrained(export_root)

    args = OmniArguments(
        model=OmniModelRuntimeArguments(model_path=str(export_root)),
        data=OmniDataArguments(train_path=""),
        infer=OmniInferArguments(),
    )
    cfg = build_omni_model_runtime_args(args)
    assert list(cfg.training_graphs) == ["train", "alt"]
    assert cfg.train_type == "alt"


def test_build_omni_model_runtime_projects_onto_hf_config(tmp_path):
    """build_omni_model_runtime builds OmniModel from ``to_hf_config()``; each OmniModuleRuntime
    gets the module config that OmniConfig loaded, and OmniModel gets the bare module."""
    from unittest.mock import MagicMock, patch

    from veomni.models.seed_omni.omni_model_runtime import build_omni_model_runtime

    for name, config in _with_module_configs(_model_runtime().to_hf_config())._module_configs.items():
        config.save_pretrained(tmp_path / name)
    runtime_cfg = _model_runtime(model_path=str(tmp_path))
    with patch("veomni.models.seed_omni.omni_module_runtime.OmniModuleRuntime") as mock_rt_cls:
        mock_rt_cls.side_effect = lambda *a, **k: MagicMock(model=MagicMock(), omni_module=MagicMock())
        with patch("veomni.models.seed_omni.omni_model_runtime.OmniModel") as mock_omni_model:
            runtime = build_omni_model_runtime(runtime_cfg)
            omni_config, modules = mock_omni_model.call_args[0]
            assert isinstance(omni_config, OmniConfig)
            assert set(omni_config.module_names) == set(runtime_cfg.module_names)

    for call in mock_rt_cls.call_args_list:
        name = call.kwargs["module_name"]
        assert call.kwargs["module_config"] is omni_config._module_configs[name]
    for name, module_runtime in runtime.module_runtimes.items():
        assert modules[name] is module_runtime.omni_module


def test_omni_module_config_owns_descriptor_conversion():
    """Per-module path / export logic lives on OmniModuleConfig, not OmniConfig."""
    from veomni.models.seed_omni.modules.fake_model.fake_module_a.configuration import FakeModuleAConfig
    from veomni.models.seed_omni.modules.module_configuration_base import OmniModuleConfig

    # An entry pointing outside the composed root keeps its own path; one
    # without a path is the module's subfolder under that root.
    external = f"/tmp/elsewhere/{MODULE_A}"
    assert OmniModuleConfig.resolve_path("/tmp/fake_omni", MODULE_A, external) == external
    assert OmniModuleConfig.resolve_path("/tmp/fake_omni", MODULE_A, None) == f"/tmp/fake_omni/{MODULE_A}"

    cfg = FakeModuleAConfig()
    cfg._apply_composed_overwrites(
        model_config={"freeze": True},
        processor_config={"image_size": 224},
        ops_implementation=None,
        base_ops_implementation=None,
    )
    assert cfg.freeze is True
    assert cfg.processor_config == {"image_size": 224}

    # A module's own config.json states what the module is, not where the
    # composed model loaded it from nor the blocks it never set.
    exported = cfg.to_diff_dict()
    assert exported["processor_config"] == {"image_size": 224}
    assert "model_path" not in exported
    assert "ops_implementation" not in exported


def test_a_training_run_needs_no_infer_graph():
    """A training-only model (no sampler yet) declares no generation graph."""
    args = _omni_args()
    args.model.model_config.pop("infer_graph")
    cfg = build_omni_model_runtime_args(args)
    assert cfg.generation_graphs == {}
    assert cfg.infer_type is None
    assert cfg.to_hf_config().generation_graphs == {}


def test_inference_still_needs_an_infer_graph():
    args = _omni_args()
    args.model.model_config.pop("infer_graph")
    with pytest.raises(ValueError, match="infer_graph` is required for inference"):
        build_omni_model_runtime_args(args, for_inference=True)


def test_an_infer_type_without_an_infer_graph_is_refused():
    args = _omni_args(infer_type="infer_gen")
    args.model.model_config.pop("infer_graph")
    with pytest.raises(ValueError, match="no `infer_graph` is declared"):
        build_omni_model_runtime_args(args)


def _steps_for(
    training_task: str,
    dataset_length: float,
    *,
    drop_last: bool = False,
    accumulation: int = 1,
    max_steps: int | None = None,
) -> int:
    args = _omni_args()
    args.train.training_task = training_task
    args.train.dyn_bsz = False
    args.train.max_steps = max_steps
    args.train.gradient_accumulation_steps = accumulation
    args.train.dataloader_batch_size = 1
    args.data.datasets_type = "mapping"
    args.data.dataloader.drop_last = drop_last
    args.compute_train_steps(dataset_length)
    return args.train_steps


def test_encode_only_mapping_run_reaches_every_row():
    """18 rows on 4 dp ranks: the sampler pads each rank to 5, and all 5 steps run (training would floor to 4)."""
    assert _steps_for("offline_embedding", 18 / 4) == 5
    assert _steps_for("online_training", 18 / 4) == 4


def test_encode_only_mapping_run_refuses_settings_that_drop_rows():
    with pytest.raises(ValueError, match="drop_last=false"):
        _steps_for("offline_embedding", 18 / 4, drop_last=True)
    with pytest.raises(ValueError, match="no gradient accumulation"):
        _steps_for("offline_embedding", 18 / 4, accumulation=4)


def test_encode_only_mapping_run_refuses_a_truncating_max_steps():
    with pytest.raises(ValueError, match="would truncate the offline_embedding dataset"):
        _steps_for("offline_embedding", 18 / 4, max_steps=4)


def test_encode_only_mapping_run_allows_a_non_truncating_max_steps():
    assert _steps_for("offline_embedding", 18 / 4, max_steps=5) == 5
    assert _steps_for("offline_embedding", 18 / 4, max_steps=6) == 5


def test_training_max_steps_remains_a_debug_cap():
    assert _steps_for("online_training", 18 / 4, max_steps=3) == 3


def test_root_load_keys_filtered_from_root_defaults_but_preserved_per_module():
    from veomni.arguments.omni_arguments_types import _to_module_global_args
    from veomni.arguments.omni_model_arguments import OmniModelRuntimeArguments, OmniModuleRuntimeArguments

    root = OmniModelRuntimeArguments(
        model_path="/fake/root",
        model_config={"device_map": "cuda:0", "torch_dtype": "bfloat16", "dtype": "bfloat16", "max_seq_len": 1024},
    )
    global_defaults = _to_module_global_args(root)
    assert global_defaults.model_config == {"dtype": "bfloat16", "max_seq_len": 1024}

    mod = OmniModuleRuntimeArguments(
        model_path="/fake/root/mod_a",
        model_config={"torch_dtype": "float32", "device_map": "cpu", "dtype": "float32"},
    )
    hf_entry = mod.to_hf_config()
    assert hf_entry["model_config"] == {"torch_dtype": "float32", "device_map": "cpu", "dtype": "float32"}
