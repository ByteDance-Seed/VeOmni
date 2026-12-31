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

"""Accelerated runtime hooks, parallel plans, shipped YAML recipes, and FSM execution for Qwen4."""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import yaml

import veomni.models.seed_omni.modules  # noqa: F401
from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.seed_omni.modules.qwen4.test_qwen4_modules import (
    CONFIG_DIR,
    QWEN4_LLM,
    QWEN4_MTP,
    QWEN4_PLE,
    QWEN4_TEXT_ENCODER,
    QWEN4_VISION,
    build_tiny_qwen4_suite,
)
from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state, get_parallel_state
from veomni.distributed.sequence_parallel.ulysses import gather_heads_scatter_seq, gather_seq_scatter_heads
from veomni.models.model_runtime import VeOmniModelRuntime
from veomni.models.seed_omni.graphs.generation_graph import GenerationGraph
from veomni.models.seed_omni.graphs.training_graph import TrainingGraph
from veomni.models.seed_omni.modules import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY
from veomni.models.seed_omni.modules.qwen4.vision.processing import _OMNI_GRID
from veomni.models.seed_omni.omni_module_runtime import OmniModuleRuntime
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.models.seed_omni.utils.convert_registry import OMNI_CONVERT_REGISTRY
from veomni.models.seed_omni.utils.hf_layout import OMNI_HF_LAYOUT_REGISTRY


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
_CI_CPU_2 = LaunchSpec(nproc=2, device="cpu")


def test_qwen4_registries_and_shipped_yaml_recipes():
    for name in (QWEN4_VISION, QWEN4_TEXT_ENCODER, QWEN4_PLE, QWEN4_LLM, QWEN4_MTP):
        assert name in OMNI_CONFIG_REGISTRY.valid_keys()
        assert name in OMNI_MODEL_REGISTRY.valid_keys()
    for hf_type in ("qwen4_moe", "qwen4_exp"):
        assert hf_type in OMNI_HF_LAYOUT_REGISTRY.valid_keys()
        assert hf_type not in OMNI_CONVERT_REGISTRY.valid_keys()

    for fname in ("train/graph_train.yaml", "train/graph_train_no_mtp.yaml"):
        dag = TrainingGraph(yaml.safe_load((CONFIG_DIR / fname).read_text(encoding="utf-8")))
        assert len(list(dag.iter_nodes())) >= 4

    for fname in ("infer/graph_infer.yaml", "infer/graph_infer_mtp.yaml"):
        fsm = GenerationGraph(yaml.safe_load((CONFIG_DIR / fname).read_text(encoding="utf-8")))
        fsm.reset()
        assert not fsm.is_done()

    data_cfg = yaml.safe_load((CONFIG_DIR / "data.yaml").read_text(encoding="utf-8"))
    assert isinstance(data_cfg["sources"], list) and all(isinstance(s, str) for s in data_cfg["sources"])
    assert isinstance(data_cfg["names"], list) and len(data_cfg["names"]) == len(data_cfg["sources"])
    assert isinstance(data_cfg["schedule"], list) and data_cfg["schedule"][0]["schedule_type"] == "const"


def test_parallel_plans_ple_converter_and_no_duplicate_weights():
    modules = build_tiny_qwen4_suite()
    ple = modules[QWEN4_PLE]
    llm = modules[QWEN4_LLM]
    mtp = modules[QWEN4_MTP]

    # Backbone must not duplicate embed_tokens or ple_embedding tables; keeps lightweight PLE fusion projs.
    llm_param_names = set(dict(llm.named_parameters()).keys())
    assert not any("embed_tokens" in k for k in llm_param_names)
    assert not any("ple_embedding" in k for k in llm_param_names)
    assert any("layers.1.ple.key_proj.weight" in k for k in llm_param_names)

    # PLE persistent 2D parallel plan + pad/crop checkpoint converter.
    ple_plan = ple.get_parallel_plan()
    assert "ple" in ple_plan.extra_parallel_plan
    assert "ple" in ple_plan.extra_parallel_persistent_modules

    conv = ple._create_checkpoint_tensor_converter(ple)
    row_counts = conv.checkpoint_row_counts()
    key0 = "ple_embeddings.1.ngram_embedding.shard_0.weight"
    assert key0 in row_counts and "ple_embeddings.1.ngram_embedding.shard_1.weight" in row_counts
    logical, padded = row_counts[key0]
    assert padded >= logical
    raw_shard = torch.randn(logical, 8)
    converted = conv.convert(key0, raw_shard)
    assert converted is not None and converted.tensor.shape[0] == padded
    assert torch.equal(conv.crop_hf_export_tensor(key0, converted.tensor), raw_shard)

    # LLM and MTP expose EP plans.
    assert "ep" in llm.get_parallel_plan().extra_parallel_plan
    assert "ep" in mtp.get_parallel_plan().extra_parallel_plan


def test_runtime_freeze_model_hook_independently_freezes_ple_and_mtp():
    """VeOmniModelRuntime._freeze_model_module freezes PLE and MTP purely from module model_config,
    and OmniModuleRuntime._post_parallelize_model preserves frozen_dtype after mixed-precision FP32 upcast."""
    modules = build_tiny_qwen4_suite(freeze_ple=True, frozen_ple_dtype="bfloat16", freeze_mtp=True)
    for mod_name in (QWEN4_PLE, QWEN4_MTP):
        mod = modules[mod_name]
        VeOmniModelRuntime._freeze_model_module(SimpleNamespace(model=mod, _setup_lora=lambda: None))
        assert all(not p.requires_grad for p in mod.parameters())
    ple = modules[QWEN4_PLE]
    assert all(p.dtype == torch.bfloat16 for p in ple.parameters())
    assert any(p.requires_grad for p in modules[QWEN4_LLM].parameters())

    # Simulate build_parallelize_model(..., mixed_precision.enable=True) calling model.float()
    # after _freeze_model_module(), then verify OmniModuleRuntime._post_parallelize_model restores BF16.
    ple.float()
    assert all(p.dtype == torch.float32 for p in ple.parameters())
    OmniModuleRuntime._post_parallelize_model(SimpleNamespace(model=ple))
    assert all(p.dtype == torch.bfloat16 and not p.requires_grad for p in ple.parameters())


def test_generation_graph_fsm_executes_shipped_ar_and_mtp_yaml_with_parity():
    modules = build_tiny_qwen4_suite(seed=123)
    for m in modules.values():
        m.eval()

    prompt_ids = torch.tensor([5, 6, 7, 8, 9, 10], dtype=torch.long)

    def _run_fsm(yaml_rel: str, *, max_iters: int = 16, max_new_tokens: int | None = None) -> tuple[list[int], bool]:
        spec = yaml.safe_load((CONFIG_DIR / yaml_rel).read_text(encoding="utf-8"))
        fsm = GenerationGraph(spec)
        fsm.reset()
        for m in modules.values():
            m.reset_global_inference_state()
        gen_kwargs: dict[str, object] = {"do_sample": False}
        if max_new_tokens is not None:
            gen_kwargs["max_new_tokens"] = max_new_tokens
        ctx = {
            "conversation_list": [ConversationItem(type="text", value=prompt_ids.clone(), role="user")],
            "generation_kwargs": gen_kwargs,
        }
        with torch.no_grad():
            for _ in range(max_iters):
                if fsm.is_done():
                    break
                for node in fsm.iter_nodes(ctx):
                    out = getattr(modules[node.module], node.method)(**ctx)
                    if isinstance(out, dict):
                        ctx.update(out)
                fsm.maybe_transition(ctx)
        tokens = (
            list(ctx["generated"]["meta"]["token_ids"])
            if "generated" in ctx
            else list(modules[QWEN4_TEXT_ENCODER]._text_token_cache)
        )
        return tokens, fsm.is_done()

    # Fixed output-token budget > 3 verifies full-sequence parity without requiring equal iteration counts
    # and rejects any premature truncation in MTP generation.
    target_tokens = 6
    ar_tokens, ar_done = _run_fsm("infer/graph_infer.yaml", max_iters=16, max_new_tokens=target_tokens)
    mtp_tokens, mtp_done = _run_fsm("infer/graph_infer_mtp.yaml", max_iters=16, max_new_tokens=target_tokens)
    assert ar_done and mtp_done
    assert len(ar_tokens) == target_tokens
    assert mtp_tokens == ar_tokens

    for budget in (1, 2, 3):
        emitted, done = _run_fsm("infer/graph_infer_mtp.yaml", max_iters=10, max_new_tokens=budget)
        assert done
        assert emitted == ar_tokens[:budget]


def _cpu_ulysses_varlen_attn(
    module,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    *,
    cu_seq_lens_q: torch.Tensor,
    scaling: float,
    **kwargs,
):
    del module, kwargs
    ps = get_parallel_state()
    if ps.sp_enabled:
        query_states = gather_seq_scatter_heads(query_states, seq_dim=2, head_dim=1, group=ps.sp_group)
        key_states = gather_seq_scatter_heads(key_states, seq_dim=2, head_dim=1, group=ps.sp_group)
        value_states = gather_seq_scatter_heads(value_states, seq_dim=2, head_dim=1, group=ps.sp_group)

    cu = cu_seq_lens_q.tolist()
    chunks = [
        F.scaled_dot_product_attention(
            query_states[:, :, s:e],
            key_states[:, :, s:e],
            value_states[:, :, s:e],
            scale=scaling,
            is_causal=False,
        )
        for s, e in zip(cu[:-1], cu[1:])
    ]
    out = torch.cat(chunks, dim=2)
    if ps.sp_enabled:
        out = gather_heads_scatter_seq(out, head_dim=1, seq_dim=2, group=ps.sp_group)
    return out.transpose(1, 2).contiguous(), None


def _vision_generate_sp_worker(rank: int, world_size: int, init_file: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        modules = build_tiny_qwen4_suite(seed=7)
        vision = modules[QWEN4_VISION].float().eval()
        # Qwen4ExpVisionAttention guards SP behind is_flash_attention_requested(); substitute a
        # CPU Ulysses varlen SDPA op so the full Qwen4VisionEncoder.generate() -> forward() SP path
        # (including pos_embeds/RoPE/cu_seqlens padding, all-to-all, gather_outputs, and narrow) runs on Gloo.
        vision.visual.config._attn_implementation = "veomni_flash_attention_2"
        for blk in vision.visual.blocks:
            blk.attn.config._attn_implementation = "veomni_flash_attention_2"
            blk.attn.veomni_attn = _cpu_ulysses_varlen_attn

        cfg = vision.config.vision_config
        patch_dim = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size**2
        gen = torch.Generator().manual_seed(11)

        # Test both an unpadded grid ([1, 4, 4] -> 16 patches, multiple of sp_size * merge_area = 8)
        # and a padded grid ([1, 2, 2] -> 4 patches, padded to 8 then narrowed back to 1 merged token).
        for grid in ([1, 4, 4], [1, 2, 2]):
            num_patches = grid[0] * grid[1] * grid[2]
            pixels = torch.randn(num_patches, patch_dim, generator=gen)

            _init_parallel_state(dp_size=world_size, ulysses_size=1, device_type="cpu", name=None)
            ref_item = ConversationItem(type="image", value=pixels.clone(), role="user", meta={_OMNI_GRID: grid})
            with torch.no_grad():
                vision.generate(conversation_list=[ref_item])
            ref_embeds = ref_item.value.clone()
            clear_parallel_state()

            _init_parallel_state(dp_size=1, ulysses_size=world_size, device_type="cpu", name=None)
            sp_item = ConversationItem(type="image", value=pixels.clone(), role="user", meta={_OMNI_GRID: grid})
            with torch.no_grad():
                vision.generate(conversation_list=[sp_item])
            sp_embeds = sp_item.value.clone()
            clear_parallel_state()

            assert sp_embeds.shape == ref_embeds.shape
            torch.testing.assert_close(sp_embeds, ref_embeds, rtol=1e-5, atol=1e-5)
    finally:
        clear_parallel_state()
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=_CI_CPU_2)
@pytest.mark.skipif(not dist.is_gloo_available(), reason="gloo required")
def test_vision_generate_ulysses_sp_matches_single_rank() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(_vision_generate_sp_worker, args=(2, os.path.join(tmp, "init")), nprocs=_CI_CPU_2.nproc, join=True)
