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
"""CPU single-process tests for the VeOmni-native dense LoRA stack (Phase 1).

No distributed / GPU / HF-model build required — a tiny ``nn.Module`` exercises:

* ``VeOmniLoraConfig`` YAML <-> config <-> ``adapter_config.json`` round-trips.
* Dense injection: PEFT-identical FQNs, trainable-only-LoRA, no-op-at-init.
* ``get_lora_state_dict`` PEFT on-disk key format.
* ``save_pretrained`` -> ``from_pretrained`` + native weight load round-trip.
* ``merge_and_unload`` numerical equivalence.
* rank/alpha patterns, exclude_modules, rslora scaling.

``test_peft_bidirectional_interop`` additionally asserts cross-compatibility
with stock ``peft`` when it is installed (dev/test-only dependency).
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools.training_utils import unbuilt_runtime
from veomni.lora import VeOmniLoraConfig, VeOmniLoraModel
from veomni.lora.layers import LoraLinear
from veomni.lora.state_dict import get_lora_state_dict, load_adapter_state_dict, save_adapter_file
from veomni.lora.weight_loading import (
    init_lora_parameter,
    load_lora_weights,
    rank0_load_and_broadcast_lora_weights,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


torch.manual_seed(0)


class Toy(nn.Module):
    """Tiny 3-linear MLP; ``lin1`` / ``lin2`` are LoRA targets, ``lin3`` is not."""

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.lin1 = nn.Linear(dim, dim, bias=False)
        self.lin2 = nn.Linear(dim, dim, bias=False)
        self.lin3 = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin3(torch.relu(self.lin2(torch.relu(self.lin1(x)))))


def _base_config(**overrides) -> VeOmniLoraConfig:
    kwargs = dict(r=8, lora_alpha=16, target_modules=["lin1", "lin2"])
    kwargs.update(overrides)
    return VeOmniLoraConfig(**kwargs)


def _randomize_lora_b(model: VeOmniLoraModel) -> None:
    """Simulate a trained adapter: make B non-zero so the delta is observable."""
    with torch.no_grad():
        for _, module in model.named_modules():
            if isinstance(module, LoraLinear):
                for lin in module.lora_B.values():
                    lin.weight.normal_(0.0, 0.02)


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------


def test_config_yaml_roundtrip():
    cfg = VeOmniLoraConfig.from_yaml(
        {"rank": 8, "alpha": 16, "lora_modules": ["q_proj", "v_proj"], "lora_dropout": 0.05, "use_rslora": True}
    )
    assert cfg.r == 8 and cfg.lora_alpha == 16
    assert cfg.target_modules == ["q_proj", "v_proj"]
    assert cfg.lora_dropout == 0.05 and cfg.use_rslora is True
    assert cfg.moe_mode is None and cfg.has_moe is False


def test_config_yaml_moe_mode():
    indep = VeOmniLoraConfig.from_yaml({"rank": 4, "alpha": 8, "target_parameters": ["m.experts.gate_up_proj"]})
    assert indep.moe_mode == "independent" and indep.has_moe
    shared = VeOmniLoraConfig.from_yaml(
        {"rank": 4, "alpha": 8, "target_parameters": ["m.experts.gate_up_proj"], "share_expert_lora": True}
    )
    assert shared.moe_mode == "shared"


def test_adapter_config_json_roundtrip(tmp_path):
    cfg = _base_config(lora_dropout=0.1, use_rslora=True, rank_pattern={r".*lin2": 16})
    cfg.save_pretrained(str(tmp_path))
    loaded = VeOmniLoraConfig.from_pretrained(str(tmp_path))
    assert loaded.r == cfg.r
    assert loaded.lora_alpha == cfg.lora_alpha
    assert loaded.target_modules == cfg.target_modules
    assert loaded.lora_dropout == cfg.lora_dropout
    assert loaded.use_rslora == cfg.use_rslora
    assert loaded.rank_pattern == cfg.rank_pattern

    import json

    with open(tmp_path / "adapter_config.json") as f:
        raw = json.load(f)
    assert raw["peft_type"] == "LORA"
    assert "veomni_lora" in raw


# ----------------------------------------------------------------------------
# Injection
# ----------------------------------------------------------------------------


def test_dense_injection_structure():
    model = VeOmniLoraModel(Toy(), _base_config())
    names = [n for n, _ in model.named_parameters()]

    assert all(n.startswith("base_model.model.") for n in names)
    assert "base_model.model.lin1.base_layer.weight" in names
    assert "base_model.model.lin1.lora_A.default.weight" in names
    assert "base_model.model.lin1.lora_B.default.weight" in names
    # lin3 is not a target -> plain weight, no base_layer/lora.
    assert "base_model.model.lin3.weight" in names
    assert not any("lin3.lora_A" in n for n in names)


def test_only_lora_trainable():
    model = VeOmniLoraModel(Toy(), _base_config())
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable, "expected some trainable params"
    assert all(".lora_A." in n or ".lora_B." in n for n in trainable)


def test_model_runtime_rejects_lora_without_trainable_adapters():
    runtime = unbuilt_runtime(SimpleNamespace(lora_config={"rank": 8, "alpha": 16, "lora_modules": ["missing"]}))
    runtime.model = Toy()

    with pytest.raises(ValueError, match="no trainable adapters"):
        runtime._setup_lora()


@pytest.mark.parametrize("is_trainable", [True, False])
def test_model_runtime_validates_resumed_adapter(tmp_path, is_trainable):
    VeOmniLoraModel(Toy(), _base_config()).save_pretrained(str(tmp_path))
    runtime = unbuilt_runtime(
        SimpleNamespace(lora_config={"lora_adapter": str(tmp_path), "is_trainable": is_trainable})
    )
    runtime.model = Toy()

    if is_trainable:
        runtime._setup_lora()
        assert any(param.requires_grad for param in runtime.parameters())
    else:
        with pytest.raises(ValueError, match="no trainable adapters"):
            runtime._setup_lora()


def test_init_is_noop():
    torch.manual_seed(1)
    base = Toy()
    x = torch.randn(4, 32)
    expected = base(x)
    model = VeOmniLoraModel(copy.deepcopy(base), _base_config())
    got = model(x)
    torch.testing.assert_close(got, expected)


def test_exclude_modules():
    cfg = _base_config(target_modules=["lin1", "lin2"], exclude_modules=["lin2"])
    model = VeOmniLoraModel(Toy(), cfg)
    names = [n for n, _ in model.named_parameters()]
    assert any("lin1.lora_A" in n for n in names)
    assert not any("lin2.lora_A" in n for n in names)


def test_rank_alpha_pattern():
    cfg = _base_config(rank_pattern={r".*lin2$": 16}, alpha_pattern={r".*lin2$": 64})
    model = VeOmniLoraModel(Toy(), cfg)
    base = model.base_model.model
    lin1: LoraLinear = base.get_submodule("lin1")
    lin2: LoraLinear = base.get_submodule("lin2")
    assert lin1.r["default"] == 8 and lin2.r["default"] == 16
    assert lin2.lora_alpha["default"] == 64


def test_rslora_scaling():
    import math

    plain = LoraLinear(nn.Linear(8, 8, bias=False), "default", r=16, lora_alpha=32, use_rslora=False)
    rs = LoraLinear(nn.Linear(8, 8, bias=False), "default", r=16, lora_alpha=32, use_rslora=True)
    assert plain.scaling["default"] == 32 / 16
    assert rs.scaling["default"] == 32 / math.sqrt(16)


# ----------------------------------------------------------------------------
# State dict / save / load
# ----------------------------------------------------------------------------


def test_state_dict_peft_key_format():
    model = VeOmniLoraModel(Toy(), _base_config())
    sd = get_lora_state_dict(model, config=model.get_lora_config())
    assert sd, "empty adapter state dict"
    for k in sd:
        assert k.startswith("base_model.model.")
        assert ".default." not in k
        assert ".lora_A." in k or ".lora_B." in k
    assert "base_model.model.lin1.lora_A.weight" in sd


def test_save_and_reload_roundtrip(tmp_path):
    torch.manual_seed(2)
    base = Toy()
    model = VeOmniLoraModel(copy.deepcopy(base), _base_config())
    _randomize_lora_b(model)

    x = torch.randn(4, 32)
    trained_out = model(x)

    model.save_pretrained(str(tmp_path), safe_serialization=True)

    # Fresh materialized base + from_pretrained loads weights directly.
    reloaded = VeOmniLoraModel.from_pretrained(copy.deepcopy(base), str(tmp_path))

    torch.testing.assert_close(reloaded(x), trained_out)


@pytest.mark.parametrize("is_trainable", [True, False])
@pytest.mark.parametrize("safe_serialization", [True, False], ids=["safetensors", "bin"])
def test_from_pretrained_loads_materialized_weights_and_merges(tmp_path, is_trainable, safe_serialization):
    torch.manual_seed(11)
    base = Toy().to(dtype=torch.bfloat16)
    trained = VeOmniLoraModel(copy.deepcopy(base), _base_config())
    _randomize_lora_b(trained)

    x = torch.randn(4, 32, dtype=torch.bfloat16)
    trained_out = trained(x)
    trained.save_pretrained(str(tmp_path), safe_serialization=safe_serialization)

    reloaded = VeOmniLoraModel.from_pretrained(copy.deepcopy(base), str(tmp_path), is_trainable=is_trainable)
    assert any(p.requires_grad for p in reloaded.parameters()) is is_trainable
    for name, param in reloaded.named_parameters():
        if ".lora_" in name:
            assert param.dtype == torch.bfloat16
    torch.testing.assert_close(reloaded(x), trained_out)

    merged = reloaded.merge_and_unload()
    torch.testing.assert_close(merged(x), trained_out, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("bias", ["lora_only", "all"])
def test_from_pretrained_loads_custom_adapter_name_and_bias_roundtrip(tmp_path, bias):
    class BiasedToy(nn.Module):
        def __init__(self, dim: int = 16) -> None:
            super().__init__()
            self.lin1 = nn.Linear(dim, dim, bias=True)
            self.lin2 = nn.Linear(dim, dim, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin2(torch.relu(self.lin1(x)))

    torch.manual_seed(12)
    base = BiasedToy()
    cfg = VeOmniLoraConfig(r=4, lora_alpha=8, target_modules=["lin1"], bias=bias)
    trained = VeOmniLoraModel(copy.deepcopy(base), cfg, adapter_name="alt")
    _randomize_lora_b(trained)
    with torch.no_grad():
        trained.base_model.model.lin1.base_layer.bias.add_(0.5)
        if bias == "all":
            trained.base_model.model.lin2.bias.add_(-0.25)

    x = torch.randn(3, 16)
    expected = trained(x)
    first_dir = tmp_path / "first"
    trained.save_pretrained(str(first_dir), safe_serialization=True)

    reloaded = VeOmniLoraModel.from_pretrained(
        copy.deepcopy(base), str(first_dir), adapter_name="alt", is_trainable=False
    )
    assert not any(p.requires_grad for p in reloaded.parameters())
    torch.testing.assert_close(reloaded(x), expected)

    # Re-exporting a frozen adapter must preserve configured biases and reload cleanly.
    resaved_dir = tmp_path / "resaved"
    reloaded.save_pretrained(str(resaved_dir), safe_serialization=True)
    reloaded2 = VeOmniLoraModel.from_pretrained(
        copy.deepcopy(base), str(resaved_dir), adapter_name="alt", is_trainable=False
    )
    torch.testing.assert_close(reloaded2(x), expected)

    # Re-calling load_lora_weights on a frozen adapter remains idempotent.
    load_lora_weights(reloaded2, str(resaved_dir), init_device="cpu", adapter_name="alt")
    torch.testing.assert_close(reloaded2(x), expected)


def test_from_pretrained_preserves_eval_mode_for_lora_dropout(tmp_path):
    torch.manual_seed(15)
    base = Toy()
    trained = VeOmniLoraModel(copy.deepcopy(base), _base_config(lora_dropout=0.5))
    _randomize_lora_b(trained)
    trained.save_pretrained(str(tmp_path), safe_serialization=True)

    eval_base = copy.deepcopy(base).eval()
    reloaded = VeOmniLoraModel.from_pretrained(eval_base, str(tmp_path), is_trainable=False)
    x = torch.randn(4, 32)
    out1 = reloaded(x)
    out2 = reloaded(x)
    torch.testing.assert_close(out1, out2)


def test_from_pretrained_rejects_partially_meta_model(tmp_path):
    trained = VeOmniLoraModel(Toy(), _base_config())
    _randomize_lora_b(trained)
    trained.save_pretrained(str(tmp_path), safe_serialization=True)

    mixed = Toy()
    mixed.lin2 = mixed.lin2.to("meta")
    with pytest.raises(ValueError, match="partially materialized"):
        VeOmniLoraModel.from_pretrained(mixed, str(tmp_path))
    # Caller's model must not be mutated with injected LoRA wrappers on rejection.
    assert isinstance(mixed.lin1, nn.Linear) and not isinstance(mixed.lin1, LoraLinear)


def test_load_lora_weights_rejects_malformed_bin_atomically(tmp_path):
    base = Toy()
    trained = VeOmniLoraModel(copy.deepcopy(base), _base_config())
    _randomize_lora_b(trained)
    trained.save_pretrained(str(tmp_path), safe_serialization=False)

    sd = load_adapter_state_dict(str(tmp_path), device="cpu")
    bad_key = sorted(sd)[-1]
    sd[bad_key] = tuple(sd[bad_key].shape)
    torch.save(sd, tmp_path / "adapter_model.bin")

    existing = VeOmniLoraModel(copy.deepcopy(base), _base_config())
    with torch.no_grad():
        for name, param in existing.named_parameters():
            if ".lora_" in name:
                param.fill_(0.25)
    before = {n: p.detach().clone() for n, p in existing.named_parameters() if ".lora_" in n}

    with pytest.raises(ValueError, match="materialized tensor"):
        load_lora_weights(existing, str(tmp_path), init_device="cpu")
    for name, prev in before.items():
        torch.testing.assert_close(dict(existing.named_parameters())[name], prev)


def test_model_runtime_setup_lora_loads_weights_on_materialized_model(tmp_path):
    """Single-GPU / non-meta resume path must load adapter weights during _setup_lora."""
    torch.manual_seed(13)
    base = Toy()
    trained = VeOmniLoraModel(copy.deepcopy(base), _base_config())
    _randomize_lora_b(trained)
    x = torch.randn(4, 32)
    expected = trained(x)
    trained.save_pretrained(str(tmp_path), safe_serialization=True)

    runtime = unbuilt_runtime(SimpleNamespace(lora_config={"lora_adapter": str(tmp_path), "is_trainable": True}))
    runtime.model = copy.deepcopy(base)
    runtime._setup_lora()

    assert any(p.requires_grad for p in runtime.parameters())
    torch.testing.assert_close(runtime.model(x), expected)


def test_from_pretrained_defers_loading_on_meta_device(tmp_path):
    """Meta-device init keeps deferred weight streaming (no adapter weights file needed)."""
    _base_config().save_pretrained(str(tmp_path))
    with torch.device("meta"):
        meta_base = Toy()

    wrapped = VeOmniLoraModel.from_pretrained(meta_base, str(tmp_path), is_trainable=True)
    assert all(p.is_meta for p in wrapped.parameters())
    assert any(p.requires_grad for p in wrapped.parameters())


@pytest.mark.parametrize("corruption", ["missing", "unexpected", "shape_mismatch"])
def test_load_lora_weights_rejects_corrupt_adapter_atomically(tmp_path, corruption):
    torch.manual_seed(14)
    base = Toy()
    trained = VeOmniLoraModel(copy.deepcopy(base), _base_config())
    _randomize_lora_b(trained)
    trained.save_pretrained(str(tmp_path), safe_serialization=True)

    sd = load_adapter_state_dict(str(tmp_path), device="cpu")
    keys = sorted(sd)
    if corruption == "missing":
        sd.pop(keys[0])
    elif corruption == "unexpected":
        sd["base_model.model.lin3.lora_A.weight"] = torch.zeros(8, 32)
    else:
        sd[keys[0]] = torch.zeros(sd[keys[0]].shape[0] + 1, sd[keys[0]].shape[1])
    save_adapter_file(sd, str(tmp_path), safe_serialization=True)

    with pytest.raises(ValueError):
        VeOmniLoraModel.from_pretrained(copy.deepcopy(base), str(tmp_path))

    # Direct load_lora_weights must also fail atomically without mutating existing weights.
    existing = VeOmniLoraModel(copy.deepcopy(base), _base_config())
    with torch.no_grad():
        for name, param in existing.named_parameters():
            if ".lora_" in name:
                param.fill_(0.25)
    before = {n: p.detach().clone() for n, p in existing.named_parameters() if ".lora_" in n}

    with pytest.raises(ValueError):
        load_lora_weights(existing, str(tmp_path), init_device="cpu")

    for name, prev in before.items():
        torch.testing.assert_close(dict(existing.named_parameters())[name], prev)


def test_init_lora_parameter_dense_wrapper_guards():
    """Dense LoraLinear matches MoE wrapper-granularity fail-closed init semantics."""
    model = VeOmniLoraModel(Toy(), _base_config())
    lin1: LoraLinear = model.base_model.model.lin1
    a_name = "base_model.model.lin1.lora_A.default.weight"
    b_name = "base_model.model.lin1.lora_B.default.weight"

    # (1) Already loaded -> empty missing set -> no reset.
    with torch.no_grad():
        lin1.lora_A["default"].weight.fill_(0.125)
        lin1.lora_B["default"].weight.fill_(0.25)
    with mock.patch.object(lin1, "reset_lora_parameters", wraps=lin1.reset_lora_parameters) as reset_spy:
        init_lora_parameter(model, a_name, parameter_names_left=set())
        init_lora_parameter(model, b_name, parameter_names_left=set())
        reset_spy.assert_not_called()
    assert torch.all(lin1.lora_B["default"].weight == 0.25)

    # (2) Partial missing (only A missing, or only B missing) -> fail closed, never clobber.
    for missing_name in (a_name, b_name):
        with pytest.raises(RuntimeError, match="only partially loaded"):
            init_lora_parameter(model, missing_name, parameter_names_left={missing_name})
    assert torch.all(lin1.lora_A["default"].weight == 0.125)
    assert torch.all(lin1.lora_B["default"].weight == 0.25)

    # (3) Both missing -> reset once (kaiming A, zero B), even across repeated resets.
    with torch.no_grad():
        lin1.lora_A["default"].weight.fill_(float("nan"))
        lin1.lora_B["default"].weight.fill_(float("nan"))
    with mock.patch.object(lin1, "reset_lora_parameters", wraps=lin1.reset_lora_parameters) as reset_spy:
        init_lora_parameter(model, a_name, parameter_names_left={a_name, b_name})
        init_lora_parameter(model, b_name, parameter_names_left={a_name, b_name})
        assert reset_spy.call_count == 1
    assert torch.isfinite(lin1.lora_A["default"].weight).all()
    assert torch.count_nonzero(lin1.lora_B["default"].weight).item() == 0

    # (4) Stateless: a subsequent partial-missing check still raises, and another full missing still resets.
    with pytest.raises(RuntimeError, match="only partially loaded"):
        init_lora_parameter(model, a_name, parameter_names_left={a_name})
    with torch.no_grad():
        lin1.lora_A["default"].weight.fill_(float("nan"))
        lin1.lora_B["default"].weight.fill_(float("nan"))
    init_lora_parameter(model, b_name, parameter_names_left={a_name, b_name})
    init_lora_parameter(model, a_name, parameter_names_left={a_name, b_name})
    assert torch.isfinite(lin1.lora_A["default"].weight).all()
    assert torch.count_nonzero(lin1.lora_B["default"].weight).item() == 0


def test_rank0_broadcast_validates_before_tensor_broadcast(tmp_path, monkeypatch):
    """Distributed rank0 broadcast must reject empty/corrupt adapters before broadcasting tensors."""
    import torch.distributed as dist

    base = Toy()
    trained = VeOmniLoraModel(copy.deepcopy(base), _base_config())
    _randomize_lora_b(trained)
    trained.save_pretrained(str(tmp_path), safe_serialization=True)

    # Empty adapter file on disk -> must raise on every rank before dist.broadcast(tensor).
    save_adapter_file({}, str(tmp_path), safe_serialization=True)

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    broadcast_calls = []
    monkeypatch.setattr(dist, "broadcast_object_list", lambda obj_list, src=0: None)
    monkeypatch.setattr(dist, "broadcast", lambda *a, **kw: broadcast_calls.append((a, kw)))

    target = VeOmniLoraModel(copy.deepcopy(base), _base_config())
    with pytest.raises(ValueError, match="missing"):
        rank0_load_and_broadcast_lora_weights(target, str(tmp_path), init_device="cpu")
    assert broadcast_calls == []

    # Missing adapter file on rank 0 must broadcast the error rather than stranding peer ranks.
    obj_broadcasts = []

    def _record_obj_broadcast(box, src=0):
        obj_broadcasts.append(box[0])

    monkeypatch.setattr(dist, "broadcast_object_list", _record_obj_broadcast)
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        rank0_load_and_broadcast_lora_weights(target, str(missing_dir), init_device="cpu")
    assert len(obj_broadcasts) == 1
    assert obj_broadcasts[0][1] is not None and obj_broadcasts[0][1][0] == "FileNotFoundError"
    assert broadcast_calls == []

    # Peer rank receiving rank 0's error payload must raise RuntimeError without broadcasting tensors.
    recorded_payload = obj_broadcasts[0]
    monkeypatch.setattr(dist, "get_rank", lambda: 1)

    def _replay_obj_broadcast(box, src=0):
        box[0] = recorded_payload

    monkeypatch.setattr(dist, "broadcast_object_list", _replay_obj_broadcast)
    with pytest.raises(RuntimeError, match="FileNotFoundError"):
        rank0_load_and_broadcast_lora_weights(target, str(missing_dir), init_device="cpu")
    assert broadcast_calls == []


def test_peft_saved_head_base_layer_weights_validation_and_loading(tmp_path):
    """PEFT-saved wrapped head ``base_layer`` weights are accepted and shape-checked across load paths."""
    from veomni.distributed.parallel_plan import ParallelPlan
    from veomni.models.checkpoint.weights import _stream_lora_adapter_ep_sharded

    class ToyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin1 = nn.Linear(16, 16, bias=False)
            self.lm_head = nn.Linear(16, 12, bias=False)

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

    torch.manual_seed(7)
    base = ToyLM()
    cfg = _base_config(r=4, lora_alpha=8, target_modules=["lin1", "lm_head"])
    trained = VeOmniLoraModel(copy.deepcopy(base), cfg)
    _randomize_lora_b(trained)
    adapter_dir = tmp_path / "peft_head"
    trained.save_pretrained(str(adapter_dir), safe_serialization=True)

    # Emulate PEFT auto-saving ``lm_head.base_layer.weight`` with a distinct value so silent ignore fails.
    perturbed_head = base.lm_head.weight.detach().clone() + 0.5
    sd = load_adapter_state_dict(str(adapter_dir), device="cpu")
    sd["base_model.model.lm_head.base_layer.weight"] = perturbed_head
    save_adapter_file(sd, str(adapter_dir), safe_serialization=True)

    # 1) Local eager load via from_pretrained loads the perturbed head weight.
    loaded_local = VeOmniLoraModel.from_pretrained(copy.deepcopy(base), str(adapter_dir))
    torch.testing.assert_close(loaded_local.base_model.model.lm_head.base_layer.weight, perturbed_head)

    # 2) Rank-0 broadcast (single-rank non-dist) and EP safetensors streaming both accept & load it.
    loaded_bcast = VeOmniLoraModel(copy.deepcopy(base), cfg)
    rank0_load_and_broadcast_lora_weights(loaded_bcast, str(adapter_dir), init_device="cpu")
    torch.testing.assert_close(loaded_bcast.base_model.model.lm_head.base_layer.weight, perturbed_head)

    loaded_ep = VeOmniLoraModel(copy.deepcopy(base), cfg)
    _stream_lora_adapter_ep_sharded(
        loaded_ep,
        str(adapter_dir),
        init_device="cpu",
        dtensor_factory=None,
        dtensor_to_cpu=False,
        parameter_names_to_load={n for n, _ in loaded_ep.named_parameters() if ".lora_" in n},
        parallel_plan=ParallelPlan({"ep": {}}),
        parallel_state=None,
        param_shapes={n: p.shape for n, p in loaded_ep.named_parameters()},
    )
    torch.testing.assert_close(loaded_ep.base_model.model.lm_head.base_layer.weight, perturbed_head)

    # 3) Shape mismatch on optional head key and unrelated non-head base_layer key are still rejected.
    bad_shape_dir = tmp_path / "bad_head_shape"
    save_adapter_file(
        {**sd, "base_model.model.lm_head.base_layer.weight": torch.zeros(4, 16)},
        str(bad_shape_dir),
        safe_serialization=True,
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        VeOmniLoraModel.from_pretrained(copy.deepcopy(base), str(bad_shape_dir), config=cfg)

    unrelated_dir = tmp_path / "unrelated_base"
    save_adapter_file(
        {**sd, "base_model.model.lin1.base_layer.weight": base.lin1.weight.detach().clone()},
        str(unrelated_dir),
        safe_serialization=True,
    )
    with pytest.raises(ValueError, match="unexpected"):
        VeOmniLoraModel.from_pretrained(copy.deepcopy(base), str(unrelated_dir), config=cfg)


def test_saved_state_matches_live(tmp_path):
    model = VeOmniLoraModel(Toy(), _base_config())
    _randomize_lora_b(model)
    model.save_pretrained(str(tmp_path))

    on_disk = load_adapter_state_dict(str(tmp_path), device="cpu")
    live = get_lora_state_dict(model, config=model.get_lora_config())
    assert set(on_disk) == set(live)
    for k in live:
        torch.testing.assert_close(on_disk[k], live[k].detach())


def test_merge_and_unload():
    torch.manual_seed(3)
    model = VeOmniLoraModel(Toy(), _base_config())
    _randomize_lora_b(model)

    x = torch.randn(4, 32)
    lora_out = model(x)

    merged = model.merge_and_unload()
    # No LoRA layers remain; plain Linears only.
    assert not any(isinstance(m, LoraLinear) for m in merged.modules())
    torch.testing.assert_close(merged(x), lora_out)


# ----------------------------------------------------------------------------
# PEFT bidirectional interop (dev/test-only dependency)
# ----------------------------------------------------------------------------


def test_peft_bidirectional_interop(tmp_path):
    peft = pytest.importorskip("peft")

    torch.manual_seed(4)
    base = Toy()
    x = torch.randn(4, 32)

    # (1) PEFT trains + saves; VeOmni loads and matches.
    peft_cfg = peft.LoraConfig(r=8, lora_alpha=16, target_modules=["lin1", "lin2"])
    peft_model = peft.get_peft_model(copy.deepcopy(base), peft_cfg)
    with torch.no_grad():
        for n, p in peft_model.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, 0.02)
    peft_out = peft_model(x)

    peft_dir = tmp_path / "from_peft"
    peft_model.save_pretrained(str(peft_dir))

    veomni_model = VeOmniLoraModel.from_pretrained(copy.deepcopy(base), str(peft_dir))
    torch.testing.assert_close(veomni_model(x), peft_out, rtol=1e-4, atol=1e-4)

    # (2) VeOmni trains + saves; PEFT loads and matches.
    veomni_dir = tmp_path / "from_veomni"
    veomni_train = VeOmniLoraModel(copy.deepcopy(base), _base_config(r=8, lora_alpha=16))
    _randomize_lora_b(veomni_train)
    veomni_out = veomni_train(x)
    veomni_train.save_pretrained(str(veomni_dir), safe_serialization=True)

    peft_reload = peft.PeftModel.from_pretrained(copy.deepcopy(base), str(veomni_dir))
    torch.testing.assert_close(peft_reload(x), veomni_out, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
