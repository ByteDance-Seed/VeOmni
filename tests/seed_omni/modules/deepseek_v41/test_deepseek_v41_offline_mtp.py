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

"""Unit tests for standalone DeepSeek-V4.1 DSpark / MTP offline cache and offline training."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import yaml
from datasets import Dataset

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.seed_omni.modules.deepseek_v41.test_deepseek_v41_modules import (
    CONFIG_ROOT,
    LLM,
    MTP,
    NGRAM,
    TEXT,
    VISION,
    build_toy_modules,
    build_toy_omni,
    toy_conversation,
)
from veomni.data.seed_omni.seedomni_transform import process_seedomni_cached_example
from veomni.models.seed_omni import OfflineEncodingMixin
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import (
    DSPARK_DRAFT_HIDDENS_KEY,
    DeepseekV41Llm,
)
from veomni.models.seed_omni.modules.deepseek_v41.mtp.modeling import DeepseekV41Mtp
from veomni.models.seed_omni.modules.deepseek_v41.ngram.modeling import DeepseekV41Ngram
from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.modeling import DeepseekV41TextEncoder
from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.processing import _is_tokenized
from veomni.models.seed_omni.modules.deepseek_v41.vision.modeling import DeepseekV41VisionEncoder
from veomni.models.seed_omni.modules.deepseek_v41.vision.processing import _is_offline_cached_sample
from veomni.models.seed_omni.utils.offline_cache import SeedOmniOfflineCacheWriter


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

OFFLINE_CACHE_GRAPH = CONFIG_ROOT / "offline_cache/graph_train.yaml"
OFFLINE_TRAINING_GRAPH = CONFIG_ROOT / "offline_training/graph_train.yaml"

_DUMMY_GENERATION = {
    "infer_und": {
        "initial": "step",
        "states": {
            "step": {
                "body": [{"from": TEXT, "to": "end"}],
                "transitions": [{"condition": {"type": "default"}, "next_state": "done"}],
            }
        },
    }
}


def _build_omni_with_graph(modules: dict, graph_path: Path) -> OmniModel:
    edges = yaml.safe_load(graph_path.read_text())
    config = OmniConfig(
        _module_entries={name: {"model_path": name} for name in modules},
        training_graphs={"default": edges},
        generation_graphs=_DUMMY_GENERATION,
        infer_type="infer_und",
    )
    return OmniModel(config, modules)


def test_offline_encoding_mixin_boundaries() -> None:
    """Target modules stay on meta under offline_training; draft + text_encoder load weights."""
    assert issubclass(DeepseekV41VisionEncoder, OfflineEncodingMixin)
    assert issubclass(DeepseekV41Ngram, OfflineEncodingMixin)
    assert issubclass(DeepseekV41Llm, OfflineEncodingMixin)
    assert not issubclass(DeepseekV41Mtp, OfflineEncodingMixin)
    assert not issubclass(DeepseekV41TextEncoder, OfflineEncodingMixin)


@pytest.mark.parametrize("multimodal", [False, True])
def test_offline_cache_roundtrip_and_loss_equivalence(tmp_path: Path, multimodal: bool) -> None:
    """Stage 1 offline_encode -> parquet -> Stage 2 offline_training matches online frozen-target MTP."""
    torch.manual_seed(42)
    online_modules = build_toy_modules(with_ngram=True, dspark=True)
    online_modules[TEXT].config.freeze = True
    online_modules[TEXT].freeze_model()
    online_modules[MTP].config.detach_backbone = True

    # Clone identical weights for the two-stage offline run.
    stage1_modules = {name: copy.deepcopy(online_modules[name]) for name in (VISION, NGRAM, TEXT, LLM)}
    stage2_modules = {
        MTP: copy.deepcopy(online_modules[MTP]),
        TEXT: copy.deepcopy(online_modules[TEXT]),
    }

    def _make_batch():
        user, assistant, img = toy_conversation()[0]
        if multimodal:
            img.is_dummy = False
            return [[img, user, assistant]]
        return [[user, assistant, img]]

    # --- Online baseline (frozen target + trainable MTP) ---
    online_model = build_toy_omni(online_modules)
    online_model.train()
    online_out = online_model({"conversation_list": _make_batch()})
    online_mtp_loss = online_out["losses"][f"{TEXT}.decode.mtp_loss"]
    online_mtp_loss.backward()
    online_grads = {
        name: param.grad.detach().clone()
        for name, param in online_modules[MTP].named_parameters()
        if param.grad is not None
    }
    assert online_grads, "Expected non-empty gradients on deepseek_v41_mtp."

    # --- Stage 1: offline_encode + SeedOmniOfflineCacheWriter ---
    stage1_model = _build_omni_with_graph(stage1_modules, OFFLINE_CACHE_GRAPH)
    stage1_model.eval()
    for mod in stage1_modules.values():
        mod.requires_grad_(False)
    with torch.no_grad():
        stage1_out = stage1_model({"conversation_list": _make_batch()})

    cached_conv = stage1_out["conversation_list"]
    assert len(cached_conv) == 1
    assert all(not part.is_dummy for part in cached_conv[0])
    assert all(DSPARK_DRAFT_HIDDENS_KEY in part.meta for part in cached_conv[0])
    assert _is_offline_cached_sample(cached_conv[0])
    assert _is_tokenized(cached_conv[0])

    cache_dir = tmp_path / "dspark_cache"
    writer = SeedOmniOfflineCacheWriter(str(cache_dir))
    writer.open()
    writer.save_conversation_list(cached_conv)
    writer.finalize()

    shards = sorted(cache_dir.glob("shard_*.parquet"))
    assert len(shards) == 1
    ds = Dataset.from_parquet(str(shards[0]))
    replayed = process_seedomni_cached_example(ds[0])
    assert len(replayed) == 1

    # --- Stage 2: standalone MTP + frozen text_encoder (no vision/ngram/llm loaded) ---
    stage2_model = _build_omni_with_graph(stage2_modules, OFFLINE_TRAINING_GRAPH)
    stage2_model.train()
    stage2_out = stage2_model({"conversation_list": [replayed[0]["conversation_list"]]})

    assert set(stage2_out["losses"].keys()) == {f"{TEXT}.decode.mtp_loss"}
    offline_mtp_loss = stage2_out["losses"][f"{TEXT}.decode.mtp_loss"]
    offline_mtp_loss.backward()

    torch.testing.assert_close(offline_mtp_loss.detach(), online_mtp_loss.detach(), rtol=1e-5, atol=1e-5)

    offline_grads = {
        name: param.grad.detach().clone()
        for name, param in stage2_modules[MTP].named_parameters()
        if param.grad is not None
    }
    assert set(offline_grads.keys()) == set(online_grads.keys())
    for name in online_grads:
        torch.testing.assert_close(offline_grads[name], online_grads[name], rtol=1e-5, atol=1e-5)
    assert stage2_modules[TEXT].lm_head.weight.grad is None


def test_offline_configs_parse_and_match_contract() -> None:
    cache_cfg = yaml.safe_load((CONFIG_ROOT / "offline_cache/base.yaml").read_text())
    train_cfg = yaml.safe_load((CONFIG_ROOT / "offline_training/base.yaml").read_text())
    cache_edges = yaml.safe_load(OFFLINE_CACHE_GRAPH.read_text())
    train_edges = yaml.safe_load(OFFLINE_TRAINING_GRAPH.read_text())

    assert cache_cfg["train"]["training_task"] == "offline_embedding"
    assert cache_cfg["data"]["data_type"] == "seedomni"
    assert cache_cfg["train"]["offline_cache_dir"]
    assert any(edge["to"] == f"{LLM}.offline_encode" for edge in cache_edges)

    assert train_cfg["train"]["training_task"] == "offline_training"
    assert train_cfg["data"]["data_type"] == "seedomni_cached"
    assert train_edges == [
        {"from": MTP, "to": f"{TEXT}.decode"},
        {"from": f"{TEXT}.decode", "to": "end"},
    ]


def test_omni_module_runtime_keeps_target_modules_on_meta_for_offline_training() -> None:
    """Under ``offline_training``, ``OmniModuleRuntime.reads_offline_cache`` leaves vision/ngram/llm on meta."""
    from types import SimpleNamespace

    import veomni.models.seed_omni.modules  # noqa: F401
    from veomni.models.seed_omni.omni_module_runtime import OmniModuleRuntime

    modules = build_toy_modules(with_ngram=True, dspark=True)
    expected_on_meta = {
        VISION: True,
        NGRAM: True,
        LLM: True,
        MTP: False,
        TEXT: False,
    }
    for name, expected in expected_on_meta.items():
        rt = object.__new__(OmniModuleRuntime)
        rt.train_args = SimpleNamespace(training_task="offline_training")
        rt.module_config = modules[name].config
        assert rt.reads_offline_cache is expected, f"{name}: expected reads_offline_cache={expected}"

        rt.train_args = SimpleNamespace(training_task="offline_embedding")
        assert rt.reads_offline_cache is False, f"{name}: offline_embedding must load weights"


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
def test_offline_mtp_fsdp2_checkpoint_save_resume(tmp_path: Path) -> None:
    """1-GPU FSDP2 Stage-2 offline training: DCP save after step 1 -> reload -> identical step 2."""
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor

    from veomni.distributed.utils import sort_fqn_by_submodule_first
    from veomni.utils.device import (
        IS_CUDA_AVAILABLE,
        IS_NPU_AVAILABLE,
        get_device_type,
        get_dist_comm_backend,
        get_torch_device,
    )

    if not (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE) or not get_torch_device().is_available():
        pytest.skip("needs a visible accelerator for FSDP2 DCP save/resume")

    get_torch_device().set_device(0)
    backend = f"cpu:gloo,{get_device_type()}:{get_dist_comm_backend()}"
    dist.init_process_group(
        backend=backend,
        init_method=f"file://{tmp_path / 'rendezvous'}",
        world_size=1,
        rank=0,
    )
    try:
        device = f"{get_device_type()}:0"
        mesh = init_device_mesh(get_device_type(), (1,))

        torch.manual_seed(123)
        all_modules = build_toy_modules(with_ngram=True, dspark=True)
        all_modules[TEXT].config.freeze = True
        all_modules[TEXT].freeze_model()
        all_modules[MTP].config.detach_backbone = True

        # Stage 1: produce a multimodal offline cache parquet shard on accelerator.
        stage1_modules = {name: copy.deepcopy(all_modules[name]).to(device) for name in (VISION, NGRAM, TEXT, LLM)}
        stage1_model = _build_omni_with_graph(stage1_modules, OFFLINE_CACHE_GRAPH)
        stage1_model.eval()
        for mod in stage1_modules.values():
            mod.requires_grad_(False)
        user, assistant, img = toy_conversation()[0]
        img.is_dummy = False
        with torch.no_grad():
            stage1_out = stage1_model({"conversation_list": [[img, user, assistant]]})

        cache_dir = tmp_path / "dspark_cache"
        writer = SeedOmniOfflineCacheWriter(str(cache_dir))
        writer.open()
        writer.save_conversation_list(stage1_out["conversation_list"])
        writer.finalize()
        ds = Dataset.from_parquet(str(sorted(cache_dir.glob("shard_*.parquet"))[0]))

        def _wrap_fsdp2(mod: torch.nn.Module) -> torch.nn.Module:
            wrap_targets = set(mod._no_split_modules)
            by_fqn = {fqn: sub for fqn, sub in mod.named_modules() if type(sub).__name__ in wrap_targets}
            for fqn in sort_fqn_by_submodule_first(list(by_fqn)):
                fully_shard(by_fqn[fqn], mesh=mesh)
            fully_shard(mod, mesh=mesh)
            assert any(isinstance(p, DTensor) for p in mod.parameters())
            return mod

        def _build_stage2(init_mtp: torch.nn.Module, init_text: torch.nn.Module):
            mtp = _wrap_fsdp2(copy.deepcopy(init_mtp).to(device))
            text = copy.deepcopy(init_text).to(device)
            text.requires_grad_(False)
            model = _build_omni_with_graph({MTP: mtp, TEXT: text}, OFFLINE_TRAINING_GRAPH)
            model.train()
            optimizer = torch.optim.AdamW(mtp.parameters(), lr=1e-3)
            return model, mtp, optimizer

        def _step(model: OmniModel, optimizer: torch.optim.Optimizer) -> torch.Tensor:
            replayed = process_seedomni_cached_example(ds[0])
            optimizer.zero_grad()
            out = model({"conversation_list": [replayed[0]["conversation_list"]]})
            loss = out["losses"][f"{TEXT}.decode.mtp_loss"]
            loss.backward()
            optimizer.step()
            return loss.detach().clone()

        # Run 2 steps on reference FSDP2 model, saving DCP checkpoint after step 1.
        ref_model, ref_mtp, ref_opt = _build_stage2(all_modules[MTP], all_modules[TEXT])
        _step(ref_model, ref_opt)

        ckpt_dir = tmp_path / "dcp_step1"
        model_sd, optim_sd = get_state_dict(ref_mtp, ref_opt)
        dcp.save({"model": model_sd, "optimizer": optim_sd}, checkpoint_id=str(ckpt_dir))

        ref_step2_loss = _step(ref_model, ref_opt)
        ref_final_params = {
            k: (v.full_tensor() if isinstance(v, DTensor) else v).detach().cpu()
            for k, v in ref_mtp.state_dict().items()
        }

        # Resume from step-1 DCP into a freshly initialized FSDP2 model + optimizer.
        torch.manual_seed(999)
        fresh_modules = build_toy_modules(with_ngram=True, dspark=True)
        fresh_modules[MTP].config.detach_backbone = True
        res_model, res_mtp, res_opt = _build_stage2(fresh_modules[MTP], all_modules[TEXT])

        model_sd, optim_sd = get_state_dict(res_mtp, res_opt)
        state = {"model": model_sd, "optimizer": optim_sd}
        dcp.load(state, checkpoint_id=str(ckpt_dir), planner=dcp.DefaultLoadPlanner(allow_partial_load=True))
        set_state_dict(res_mtp, res_opt, model_state_dict=state["model"], optim_state_dict=state["optimizer"])

        res_step2_loss = _step(res_model, res_opt)
        res_final_params = {
            k: (v.full_tensor() if isinstance(v, DTensor) else v).detach().cpu()
            for k, v in res_mtp.state_dict().items()
        }

        torch.testing.assert_close(res_step2_loss, ref_step2_loss, rtol=1e-5, atol=1e-5)
        for key in ref_final_params:
            torch.testing.assert_close(res_final_params[key], ref_final_params[key], rtol=1e-5, atol=1e-5)
    finally:
        get_torch_device().synchronize()
        dist.destroy_process_group()
