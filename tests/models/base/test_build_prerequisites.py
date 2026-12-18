# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Build-time refusals that ``build_foundation_model`` must raise before any weight is read."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import veomni.models.auto as auto
from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import eager_ops_config
from veomni.arguments.arguments_types import OpsImplementationConfig
from veomni.models.configuration_base import VeOmniPretrainedConfig as PretrainedConfig
from veomni.models.configuration_base import as_veomni_config


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


_TOY_CONFIG_DIR = Path(__file__).resolve().parents[2] / "toy_config"
_HUB_FLASH_IMPLEMENTATIONS = (
    "flash_attention_2_hub",
    "flash_attention_3_hub",
    "veomni_flash_attention_2_hub",
    "veomni_flash_attention_3_hub",
)
_AITER_IMPLEMENTATIONS = (
    "aiter",
    "veomni_flash_attention_aiter",
    "veomni_flash_attention_aiter_with_sp",
)


def _normalized_hub_name(implementation: str) -> str:
    return implementation if implementation.startswith("veomni_") else f"veomni_{implementation}"


def _forbid_config_load(monkeypatch: pytest.MonkeyPatch) -> Mock:
    build_config = Mock(side_effect=AssertionError("model config loading must not start"))
    monkeypatch.setattr(auto, "build_config", build_config)
    return build_config


def _stub_loader(monkeypatch: pytest.MonkeyPatch) -> Mock:
    load_model = Mock(return_value=torch.nn.Identity())
    monkeypatch.setattr(auto, "get_loader", lambda config: SimpleNamespace(load_model=load_model))
    return load_model


def _host(monkeypatch: pytest.MonkeyPatch, *, on_npu: bool, modeling_backend: str) -> None:
    monkeypatch.setenv("MODELING_BACKEND", modeling_backend)
    monkeypatch.setattr("veomni.utils.device.IS_NPU_AVAILABLE", on_npu)
    monkeypatch.setattr("veomni.utils.import_utils.is_torch_mlu_available", lambda: False)


# --- MagiAttention context parallelism ---------------------------------------------


@pytest.mark.parametrize("entry", ("ops", "config_ops", "override"))
@pytest.mark.parametrize("attn_implementation", ("magi_attention", "veomni_magi_attention"))
def test_magi_context_parallelism_is_refused_before_config_load(
    monkeypatch: pytest.MonkeyPatch, entry: str, attn_implementation: str
):
    monkeypatch.setattr(auto, "get_parallel_state", lambda: SimpleNamespace(cp_size=2))
    build_config = _forbid_config_load(monkeypatch)
    installed = eager_ops_config()
    if entry == "config_ops":
        installed.attn_implementation = attn_implementation

    with pytest.raises(ValueError, match=r"MagiAttention.*cp_size == 1.*cp_size=2"):
        if entry == "ops":
            auto.build_foundation_model(
                config_path="unused",
                ops_implementation=SimpleNamespace(attn_implementation=attn_implementation),
            )
        elif entry == "override":
            auto.build_foundation_model(
                config_path="unused",
                ops_implementation=installed,
                attn_implementation=attn_implementation,
            )
        else:
            cfg = PretrainedConfig(ops_implementation=installed)
            auto.build_foundation_model(config_path=cfg)

    build_config.assert_not_called()


# --- Hub FlashAttention ------------------------------------------------------------


@pytest.mark.parametrize("implementation", _HUB_FLASH_IMPLEMENTATIONS)
def test_hub_flash_config_maps_to_veomni_backend(monkeypatch: pytest.MonkeyPatch, implementation: str):
    _host(monkeypatch, on_npu=False, modeling_backend="veomni")

    config = OpsImplementationConfig(attn_implementation=implementation)

    assert config.attn_implementation == _normalized_hub_name(implementation)


@pytest.mark.parametrize("implementation", _HUB_FLASH_IMPLEMENTATIONS)
def test_hub_flash_config_rejects_huggingface_modeling_backend(monkeypatch: pytest.MonkeyPatch, implementation: str):
    _host(monkeypatch, on_npu=False, modeling_backend="hf")

    with pytest.raises(ValueError, match="requires MODELING_BACKEND=veomni"):
        OpsImplementationConfig(attn_implementation=implementation)


@pytest.mark.parametrize("implementation", _HUB_FLASH_IMPLEMENTATIONS)
def test_hub_flash_config_rejects_npu(monkeypatch: pytest.MonkeyPatch, implementation: str):
    _host(monkeypatch, on_npu=True, modeling_backend="veomni")

    with pytest.raises(ValueError, match="not supported on Ascend NPU"):
        OpsImplementationConfig(attn_implementation=implementation)


@pytest.mark.parametrize("on_npu", (False, True))
@pytest.mark.parametrize("version", (2, 3))
def test_local_flash_config_is_not_treated_as_hub(monkeypatch: pytest.MonkeyPatch, on_npu: bool, version: int):
    _host(monkeypatch, on_npu=on_npu, modeling_backend="veomni")

    config = OpsImplementationConfig(attn_implementation=f"flash_attention_{version}")

    assert config.attn_implementation == f"veomni_flash_attention_{version}"


@pytest.mark.parametrize("implementation", _HUB_FLASH_IMPLEMENTATIONS)
@pytest.mark.parametrize(
    ("on_npu", "modeling_backend", "error"),
    ((True, "veomni", "Ascend NPU"), (False, "hf", "MODELING_BACKEND")),
)
def test_hub_flash_override_is_refused_before_config_load(
    monkeypatch: pytest.MonkeyPatch, implementation: str, on_npu: bool, modeling_backend: str, error: str
):
    _host(monkeypatch, on_npu=on_npu, modeling_backend=modeling_backend)
    build_config = _forbid_config_load(monkeypatch)
    preload = Mock(side_effect=AssertionError("HF flash-attention preloading must not start"))
    hub_load = Mock(side_effect=AssertionError("Hub kernel loading must not start"))
    monkeypatch.setattr("transformers.modeling_utils.lazy_import_flash_attention", preload)
    monkeypatch.setattr("transformers.integrations.hub_kernels.load_and_register_attn_kernel", hub_load)
    installed = eager_ops_config()

    with pytest.raises(ValueError, match=error):
        auto.build_foundation_model("unused", ops_implementation=installed, attn_implementation=implementation)

    build_config.assert_not_called()
    preload.assert_not_called()
    hub_load.assert_not_called()


@pytest.mark.parametrize("implementation", _HUB_FLASH_IMPLEMENTATIONS)
@pytest.mark.parametrize("entry", ("ops", "override", "config_ops"))
def test_hub_flash_build_passes_normalized_name_to_loader(
    monkeypatch: pytest.MonkeyPatch, implementation: str, entry: str
):
    _host(monkeypatch, on_npu=False, modeling_backend="veomni")
    monkeypatch.setattr(auto, "get_parallel_state", lambda: SimpleNamespace(cp_enabled=False, global_rank=0))
    load_model = _stub_loader(monkeypatch)
    config = PretrainedConfig()
    kwargs = {}
    if entry == "ops":
        kwargs["ops_implementation"] = OpsImplementationConfig(attn_implementation=implementation)
    elif entry == "override":
        kwargs["ops_implementation"] = eager_ops_config()
        kwargs["attn_implementation"] = implementation
    else:
        as_veomni_config(config, validate=False)._set_ops_implementation(
            OpsImplementationConfig(attn_implementation=implementation)
        )

    auto.build_foundation_model(config, init_device="cpu", **kwargs)

    init_kwargs = load_model.call_args.kwargs["init_kwargs"]
    assert init_kwargs["config"]._attn_implementation == _normalized_hub_name(implementation)
    assert init_kwargs["config"].ops_config.attn_implementation == _normalized_hub_name(implementation)
    if entry == "override":
        assert init_kwargs["attn_implementation"] == _normalized_hub_name(implementation)
    else:
        assert "attn_implementation" not in init_kwargs


def test_aiter_config_maps_to_veomni_backend(monkeypatch: pytest.MonkeyPatch):
    _host(monkeypatch, on_npu=False, modeling_backend="veomni")

    config = OpsImplementationConfig(attn_implementation="aiter")

    assert config.attn_implementation == "veomni_flash_attention_aiter"


def test_aiter_legacy_with_sp_name_is_rejected_on_gpu(monkeypatch: pytest.MonkeyPatch):
    _host(monkeypatch, on_npu=False, modeling_backend="veomni")

    with pytest.raises(ValueError, match="veomni_flash_attention_aiter_with_sp is not a supported"):
        OpsImplementationConfig(attn_implementation="veomni_flash_attention_aiter_with_sp")


@pytest.mark.parametrize("implementation", ("aiter", "veomni_flash_attention_aiter"))
@pytest.mark.parametrize("entry", ("ops", "override", "config_ops"))
def test_aiter_build_passes_normalized_name_to_loader(
    monkeypatch: pytest.MonkeyPatch, implementation: str, entry: str
):
    _host(monkeypatch, on_npu=False, modeling_backend="veomni")
    monkeypatch.setattr(auto, "get_parallel_state", lambda: SimpleNamespace(cp_enabled=False, global_rank=0))
    load_model = _stub_loader(monkeypatch)
    config = PretrainedConfig()
    kwargs = {}
    if entry == "ops":
        kwargs["ops_implementation"] = OpsImplementationConfig(attn_implementation=implementation)
    elif entry == "override":
        kwargs["ops_implementation"] = eager_ops_config()
        kwargs["attn_implementation"] = implementation
    else:
        as_veomni_config(config, validate=False)._set_ops_implementation(
            OpsImplementationConfig(attn_implementation=implementation)
        )

    auto.build_foundation_model(config, init_device="cpu", **kwargs)

    init_kwargs = load_model.call_args.kwargs["init_kwargs"]
    assert init_kwargs["config"]._attn_implementation == "veomni_flash_attention_aiter"
    assert init_kwargs["config"].ops_config.attn_implementation == "veomni_flash_attention_aiter"
    if entry == "override":
        assert init_kwargs["attn_implementation"] == "veomni_flash_attention_aiter"
    else:
        assert "attn_implementation" not in init_kwargs


@pytest.mark.parametrize("implementation", _AITER_IMPLEMENTATIONS)
def test_aiter_config_rejects_npu(monkeypatch: pytest.MonkeyPatch, implementation: str):
    _host(monkeypatch, on_npu=True, modeling_backend="veomni")

    with pytest.raises(ValueError, match="AMD ROCm-only"):
        OpsImplementationConfig(attn_implementation=implementation)


@pytest.mark.parametrize("implementation", _AITER_IMPLEMENTATIONS)
def test_aiter_config_rejects_huggingface_modeling_backend(monkeypatch: pytest.MonkeyPatch, implementation: str):
    _host(monkeypatch, on_npu=False, modeling_backend="hf")

    with pytest.raises(ValueError, match="requires MODELING_BACKEND=veomni"):
        OpsImplementationConfig(attn_implementation=implementation)


@pytest.mark.parametrize("implementation", _AITER_IMPLEMENTATIONS)
@pytest.mark.parametrize(
    ("on_npu", "modeling_backend", "error"),
    ((True, "veomni", "AMD ROCm-only"), (False, "hf", "MODELING_BACKEND")),
)
def test_aiter_override_is_refused_before_config_load(
    monkeypatch: pytest.MonkeyPatch,
    implementation: str,
    on_npu: bool,
    modeling_backend: str,
    error: str,
):
    _host(monkeypatch, on_npu=on_npu, modeling_backend=modeling_backend)
    build_config = _forbid_config_load(monkeypatch)
    installed = eager_ops_config()

    with pytest.raises(ValueError, match=error):
        auto.build_foundation_model("unused", ops_implementation=installed, attn_implementation=implementation)

    build_config.assert_not_called()


# --- Model-declared prerequisites ----------------------------------------------------


class _StubLoader:
    """Counts constructions so the prerequisite gate is the only thing under test."""

    def __init__(self) -> None:
        self.calls = 0

    def load_model(self, **kwargs) -> torch.nn.Module:
        self.calls += 1
        return torch.nn.Identity()


def _build_with_indexer_objective(
    monkeypatch: pytest.MonkeyPatch,
    toy: str,
    loader: _StubLoader,
    *,
    indexer_loss: bool = True,
    coef: float = 1.0,
    implementation: str = "tilelang",
    attention_implementation: str | None = None,
) -> int:
    """Run ``build_foundation_model`` with the KL objective on the config and its kernels on the ops config."""
    monkeypatch.setattr(
        auto, "get_parallel_state", lambda: SimpleNamespace(cp_enabled=False, sp_enabled=False, global_rank=0)
    )
    monkeypatch.setattr(auto, "get_loader", lambda config: loader)
    ops = eager_ops_config()
    ops.dsa_indexer_implementation = implementation
    ops.dsa_attention_implementation = implementation if attention_implementation is None else attention_implementation
    config = auto.build_config(str(_TOY_CONFIG_DIR / toy), dsa_indexer_loss=indexer_loss, dsa_indexer_loss_coef=coef)

    auto.build_foundation_model(config_path=config, init_device="meta", ops_implementation=ops)
    return loader.calls


def test_unsupported_indexer_objective_is_refused_before_the_model_is_built(monkeypatch: pytest.MonkeyPatch):
    loader = _StubLoader()
    with pytest.raises(ValueError, match="dsa_indexer_loss requires"):
        _build_with_indexer_objective(monkeypatch, "deepseek_v4_toy", loader, implementation="eager")
    assert loader.calls == 0, "the refusal must come before the model is constructed"


@pytest.mark.parametrize("implementation", ("tilelang", "triton"))
def test_supported_indexer_objective_builds(monkeypatch: pytest.MonkeyPatch, implementation: str):
    assert (
        _build_with_indexer_objective(monkeypatch, "deepseek_v4_toy", _StubLoader(), implementation=implementation)
        == 1
    )


@pytest.mark.parametrize(("indexer", "attention"), (("tilelang", "triton"), ("triton", "tilelang")))
def test_mixed_indexer_objective_backends_are_refused_before_model_build(
    monkeypatch: pytest.MonkeyPatch, indexer: str, attention: str
):
    loader = _StubLoader()
    with pytest.raises(ValueError, match="matched DSA backend pair"):
        _build_with_indexer_objective(
            monkeypatch,
            "deepseek_v4_toy",
            loader,
            implementation=indexer,
            attention_implementation=attention,
        )
    assert loader.calls == 0


def test_disabled_indexer_objective_admits_eager_kernels(monkeypatch: pytest.MonkeyPatch):
    calls = _build_with_indexer_objective(
        monkeypatch, "deepseek_v4_toy", _StubLoader(), indexer_loss=False, implementation="eager"
    )
    assert calls == 1


def test_zero_coefficient_admits_eager_kernels(monkeypatch: pytest.MonkeyPatch):
    calls = _build_with_indexer_objective(
        monkeypatch, "deepseek_v4_toy", _StubLoader(), coef=0.0, implementation="eager"
    )
    assert calls == 1


def test_model_without_the_hook_is_not_refused(monkeypatch: pytest.MonkeyPatch):
    calls = _build_with_indexer_objective(
        monkeypatch, "glm_moe_dsa_toy", _StubLoader(), indexer_loss=False, implementation="eager"
    )
    assert calls == 1


def test_indexer_objective_validates_ops_selection_and_per_site_overrides(monkeypatch: pytest.MonkeyPatch):
    from veomni.ops.registry import OpsSelection, SiteOverride

    assert (
        _build_with_indexer_objective(
            monkeypatch,
            "deepseek_v4_toy",
            _StubLoader(),
            implementation=OpsSelection(name="tilelang"),
            attention_implementation=OpsSelection(name="tilelang"),
        )
        == 1
    )

    loader = _StubLoader()
    with pytest.raises(ValueError, match="dsa_indexer_loss requires"):
        _build_with_indexer_objective(
            monkeypatch,
            "deepseek_v4_toy",
            loader,
            implementation=OpsSelection(name="tilelang"),
            attention_implementation=OpsSelection(
                name="tilelang", overrides=[SiteOverride(site=r"layers\.\d+\.attn", name="eager")]
            ),
        )
    assert loader.calls == 0

    with pytest.raises(ValueError, match="matched DSA backend pair"):
        _build_with_indexer_objective(
            monkeypatch,
            "deepseek_v4_toy",
            loader,
            implementation=OpsSelection(name="tilelang"),
            attention_implementation=OpsSelection(
                name="tilelang", overrides=[SiteOverride(site=r"layers\.\d+\.attn", name="triton")]
            ),
        )
    assert loader.calls == 0

    # Non-CSA layers (e.g. sliding_attention at layer 0) must also reject eager attention.
    toy_cfg = auto.build_config(str(_TOY_CONFIG_DIR / "deepseek_v4_toy"))
    csa_pattern = "|".join(
        str(idx) for idx, lt in enumerate(toy_cfg.layer_types) if lt == "compressed_sparse_attention"
    )
    with pytest.raises(ValueError, match="dsa_indexer_loss requires dsa_attention_implementation"):
        _build_with_indexer_objective(
            monkeypatch,
            "deepseek_v4_toy",
            loader,
            implementation=OpsSelection(name="tilelang"),
            attention_implementation=OpsSelection(
                name="eager", overrides=[SiteOverride(site=rf"layers\.({csa_pattern})\.attn", name="tilelang")]
            ),
        )
    assert loader.calls == 0


def test_ascend_cp_platform_support_accepts_and_validates_dsa_ops_selection(monkeypatch: pytest.MonkeyPatch):
    import veomni.distributed.context_parallel.support as cp_support
    from veomni.arguments import OpsImplementationConfig
    from veomni.ops.registry import OpsSelection, SiteOverride

    monkeypatch.setattr(cp_support, "IS_NPU_AVAILABLE", True)

    default_cfg = SimpleNamespace(
        model_type="deepseek_v4",
        ops_config=OpsImplementationConfig(
            dsa_indexer_implementation=OpsSelection(),
            dsa_attention_implementation=OpsSelection(),
        ),
    )
    cp_support.check_cp_platform_support(default_cfg)

    valid_cfg = SimpleNamespace(
        model_type="deepseek_v4",
        ops_config=OpsImplementationConfig(
            dsa_indexer_implementation=OpsSelection(name="cann"),
            dsa_attention_implementation=OpsSelection(
                name="cann", overrides=[SiteOverride(site=r"layers\.0\.attn", name="eager")]
            ),
        ),
    )
    cp_support.check_cp_platform_support(valid_cfg)

    bad_cfg = SimpleNamespace(
        model_type="deepseek_v4",
        ops_config=OpsImplementationConfig(
            dsa_indexer_implementation=OpsSelection(name="cann"),
            dsa_attention_implementation=OpsSelection(
                name="cann", overrides=[SiteOverride(site=r"layers\.0\.attn", name="tilelang")]
            ),
        ),
    )
    with pytest.raises(NotImplementedError, match="dsa_attention_implementation"):
        cp_support.check_cp_platform_support(bad_cfg)


def test_deepseek_v4_passes_layer_sites_to_dsa_ops(monkeypatch: pytest.MonkeyPatch):
    from veomni.models.transformers.deepseek_v4.modeling_deepseek_v4 import (
        DeepseekV4Attention,
        DeepseekV4Indexer,
    )
    from veomni.ops import VeomniOp

    recorded: list[tuple[str, str | None]] = []
    orig_init = VeomniOp.__init__

    def _spy_init(self, op, variant, selection=None, *, site=None):
        if op in ("dsa_indexer", "dsa_attention"):
            recorded.append((op, site))
        orig_init(self, op, variant, selection, site=site)

    monkeypatch.setattr(VeomniOp, "__init__", _spy_init)
    config = auto.build_config(str(_TOY_CONFIG_DIR / "deepseek_v4_toy"))
    sparse_idx = next(
        idx for idx, layer_type in enumerate(config.layer_types) if layer_type == "compressed_sparse_attention"
    )
    DeepseekV4Indexer(config, sparse_idx)
    DeepseekV4Attention(config, sparse_idx)
    assert ("dsa_indexer", f"layers.{sparse_idx}.indexer") in recorded
    assert ("dsa_attention", f"layers.{sparse_idx}.attn") in recorded


def test_glm_moe_dsa_passes_layer_sites_to_dsa_ops(monkeypatch: pytest.MonkeyPatch):
    from veomni.models.transformers.glm_moe_dsa.modeling_glm_moe_dsa import (
        GlmMoeDsaAttention,
        GlmMoeDsaIndexer,
    )
    from veomni.ops import VeomniOp

    recorded: list[tuple[str, str | None]] = []
    orig_init = VeomniOp.__init__

    def _spy_init(self, op, variant, selection=None, *, site=None):
        if op in ("dsa_indexer", "dsa_attention"):
            recorded.append((op, site))
        orig_init(self, op, variant, selection, site=site)

    monkeypatch.setattr(VeomniOp, "__init__", _spy_init)
    config = auto.build_config(str(_TOY_CONFIG_DIR / "glm_moe_dsa_toy"))
    config.ops_implementation["attn_implementation"] = "eager"
    GlmMoeDsaIndexer(config, 0)
    GlmMoeDsaAttention(config, 0)
    assert ("dsa_indexer", "layers.0.indexer") in recorded
    assert ("dsa_attention", "layers.0.attn") in recorded
