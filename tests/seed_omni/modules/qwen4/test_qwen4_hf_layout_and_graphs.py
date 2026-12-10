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

"""End-to-end tests for Qwen4 HF layout, key bijectivity, GenerationGraph FSMs, and TrainingGraph DAGs."""

from __future__ import annotations

import json
import os

import yaml

import veomni.models.seed_omni.modules  # noqa: F401
from veomni.models.seed_omni.graphs.generation_graph import GenerationGraph
from veomni.models.seed_omni.graphs.training_graph import TrainingGraph
from veomni.models.seed_omni.modules import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY
from veomni.models.seed_omni.utils.convert_registry import OMNI_CONVERT_REGISTRY
from veomni.models.seed_omni.utils.hf_layout import OMNI_HF_LAYOUT_REGISTRY, get_hf_layout


_REAL_CKPT = "/mnt/hdfs/veomni/models/Qwen/Qwen4-35B-A3B"
_CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../configs/seed_omni/Qwen/qwen4"))


def test_qwen4_registries_and_yaml_graphs_parse_cleanly():
    for name in ("qwen4_vision", "qwen4_text_encoder", "qwen4_ple", "qwen4_llm", "qwen4_mtp"):
        assert name in OMNI_CONFIG_REGISTRY.valid_keys()
        assert name in OMNI_MODEL_REGISTRY.valid_keys()
    for hf_type in ("qwen4_moe", "qwen4_exp"):
        assert hf_type in OMNI_HF_LAYOUT_REGISTRY.valid_keys()
        assert hf_type in OMNI_CONVERT_REGISTRY.valid_keys()

    # Validate both training DAGs
    for fname in ("train/graph_train.yaml", "train/graph_train_no_mtp.yaml"):
        with open(os.path.join(_CONFIG_DIR, fname), encoding="utf-8") as f:
            edges = yaml.safe_load(f)
        dag = TrainingGraph(edges)
        assert len(list(dag.iter_nodes())) >= 4

    # Validate both inference FSMs (standard AR + MTP spec decode)
    for fname in ("infer/graph_infer.yaml", "infer/graph_infer_mtp.yaml"):
        with open(os.path.join(_CONFIG_DIR, fname), encoding="utf-8") as f:
            spec = yaml.safe_load(f)
        fsm = GenerationGraph(spec)
        fsm.reset()
        assert not fsm.is_done()


def test_hf_layout_bijective_routing_on_all_real_qwen4_35b_keys():
    """Every single one of the 1,466 keys in Qwen4-35B-A3B must route cleanly and reverse identically."""
    index_path = os.path.join(_REAL_CKPT, "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        # Synthetic fallback covering all 5 modules when HDFS checkpoint is absent.
        sample_keys = [
            "model.visual.blocks.0.attn.qkv.weight",
            "model.language_model.embed_tokens.weight",
            "lm_head.weight",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            "model.language_model.layers.1.ple.key_proj.weight",
            "model.language_model.layers.0.linear_attn.A_log",
            "model.language_model.hyper_connection_mixer.hc_norm.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.layers.0.mlp.experts.gate_up_proj",
        ]
        layout = get_hf_layout("qwen4_moe", None)
    else:
        with open(index_path, encoding="utf-8") as f:
            sample_keys = sorted(json.load(f)["weight_map"].keys())
        layout = get_hf_layout("qwen4_moe", _REAL_CKPT)

    routed_by_module: dict[str, set[str]] = {}
    for src_key in sample_keys:
        routed = layout.route(src_key)
        assert routed is not None, f"Unclaimed HF checkpoint key: {src_key}"
        mod, mod_key = routed
        routed_by_module.setdefault(mod, set()).add(mod_key)
        # Reversibility check: export back to exact source key
        reversed_key = layout.source_key(mod, mod_key, available=sample_keys)
        assert reversed_key == src_key, f"Non-reversible key: {src_key} -> ({mod}, {mod_key}) -> {reversed_key}"

    assert set(routed_by_module.keys()) == {
        "qwen4_vision",
        "qwen4_text_encoder",
        "qwen4_ple",
        "qwen4_llm",
        "qwen4_mtp",
    }

    if os.path.isfile(index_path):
        # 128 shard weights + 3 persistent buffers (layer_multipliers, ngram_heads_vocab_sizes, ngram_heads_offsets)
        assert len(routed_by_module["qwen4_ple"]) == 131
        assert len(routed_by_module["qwen4_mtp"]) == 31
        assert len(routed_by_module["qwen4_text_encoder"]) == 2
        # Build all 5 module configs directly from the real HF config.json
        cfgs = layout.build_module_configs(_REAL_CKPT)
        assert set(cfgs.keys()) == {
            "qwen4_vision",
            "qwen4_text_encoder",
            "qwen4_ple",
            "qwen4_llm",
            "qwen4_mtp",
        }
        assert cfgs["qwen4_ple"].split_ngram_parts == 128
        assert cfgs["qwen4_llm"].text_config.num_hidden_layers == 40
        assert cfgs["qwen4_mtp"].text_config.num_hidden_layers == 1


def test_generation_graph_fsm_executes_both_ar_and_mtp_yaml_with_parity():
    """Drive both YAML FSMs via GenerationGraph and verify identical greedy token outputs."""
    import torch

    from tests.seed_omni.modules.qwen4.test_qwen4_llm_and_mtp import _build_tiny_stack
    from veomni.models.seed_omni.utils.conversation import ConversationItem

    torch.manual_seed(123)
    text_encoder, ple, llm, mtp = _build_tiny_stack()
    for m in (text_encoder, ple, llm, mtp):
        m.eval()

    class _NoOpVision:
        def generate(self, conversation_list=None, **kwargs):
            del kwargs
            return {"conversation_list": conversation_list}

        def reset_global_inference_state(self):
            pass

    modules = {
        "qwen4_vision": _NoOpVision(),
        "qwen4_text_encoder": text_encoder,
        "qwen4_ple": ple,
        "qwen4_llm": llm,
        "qwen4_mtp": mtp,
    }

    prompt_ids = torch.tensor([5, 6, 7, 8, 9, 10], dtype=torch.long)

    def _run_fsm(yaml_rel: str, max_iters: int = 8) -> list[int]:
        with open(os.path.join(_CONFIG_DIR, yaml_rel), encoding="utf-8") as f:
            spec = yaml.safe_load(f)
        fsm = GenerationGraph(spec)
        fsm.reset()
        for m in modules.values():
            m.reset_global_inference_state()
        ctx = {
            "conversation_list": [ConversationItem(type="text", value=prompt_ids.clone(), role="user")],
            "generation_kwargs": {"do_sample": False},
        }
        with torch.no_grad():
            for _ in range(max_iters):
                if fsm.is_done():
                    break
                for node in fsm.iter_nodes(ctx):
                    fn = getattr(modules[node.module], node.method)
                    out = fn(**ctx)
                    if isinstance(out, dict):
                        ctx.update(out)
                fsm.maybe_transition(ctx)
        if "generated" in ctx:
            return list(ctx["generated"]["meta"]["token_ids"])
        return list(text_encoder._text_token_cache)

    ar_tokens = _run_fsm("infer/graph_infer.yaml", max_iters=7)
    mtp_tokens = _run_fsm("infer/graph_infer_mtp.yaml", max_iters=7)
    n = min(len(ar_tokens), len(mtp_tokens))
    assert n >= 4
    assert ar_tokens[:n] == mtp_tokens[:n], f"FSM AR vs MTP diverged: {ar_tokens[:n]} != {mtp_tokens[:n]}"

    # Verify MTP enforces max_new_tokens strictly on emitted tokens (including prefill token).
    for budget in (1, 2, 3):
        with open(os.path.join(_CONFIG_DIR, "infer/graph_infer_mtp.yaml"), encoding="utf-8") as f:
            spec = yaml.safe_load(f)
        fsm = GenerationGraph(spec)
        fsm.reset()
        for m in modules.values():
            m.reset_global_inference_state()
        ctx = {
            "conversation_list": [ConversationItem(type="text", value=prompt_ids.clone(), role="user")],
            "generation_kwargs": {"do_sample": False, "max_new_tokens": budget},
        }
        with torch.no_grad():
            for _ in range(10):
                if fsm.is_done():
                    break
                for node in fsm.iter_nodes(ctx):
                    fn = getattr(modules[node.module], node.method)
                    out = fn(**ctx)
                    if isinstance(out, dict):
                        ctx.update(out)
                fsm.maybe_transition(ctx)
        assert fsm.is_done(), f"MTP FSM did not finish within max_new_tokens={budget}"
        emitted = list(ctx["generated"]["meta"]["token_ids"])
        assert len(emitted) == budget, f"Expected {budget} emitted tokens, got {len(emitted)}: {emitted}"
        assert emitted == ar_tokens[:budget]


def test_review_guards_layout_ple_config_vision_dummy_and_data_yaml():
    import torch

    from veomni.models.seed_omni.modules.qwen4.hf_layout import build_qwen4_hf_layout
    from veomni.models.seed_omni.modules.qwen4.ple.configuration import Qwen4PLEConfig
    from veomni.models.seed_omni.modules.qwen4.vision.configuration import Qwen4VisionEncoderConfig
    from veomni.models.seed_omni.modules.qwen4.vision.processing import Qwen4VisionPreprocessor

    # Tied LM-head source alias declared on layout
    layout = build_qwen4_hf_layout()
    assert layout.tied_source_keys.get("lm_head.weight") == "model.language_model.embed_tokens.weight"

    # Canonical sorted unique ple_layer_ids
    ple_cfg = Qwen4PLEConfig(ple_layer_ids=[3, 2, 3])
    assert ple_cfg.ple_layer_ids == [2, 3]
    assert ple_cfg.zero_indexed_ple_layer_ids == [1, 2]

    # bind_dummy_inputs matches custom patch_size from vision_config
    vis_cfg = Qwen4VisionEncoderConfig(
        vision_config={"patch_size": 4, "temporal_patch_size": 2, "in_channels": 3, "spatial_merge_size": 2}
    )
    proc = Qwen4VisionPreprocessor(image_processor=None, video_processor=None)
    proc.bind_dummy_inputs(vis_cfg, dtype=torch.float32)
    dummy = proc._make_dummy_image_item()
    assert dummy.value.shape == (16, 3 * 2 * 4 * 4)
    assert dummy.value.dtype == torch.float32

    # data.yaml matches veomni_weighted_multisource schema
    with open(os.path.join(_CONFIG_DIR, "data.yaml"), encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    assert isinstance(data_cfg["sources"], list) and all(isinstance(s, str) for s in data_cfg["sources"])
    assert isinstance(data_cfg["names"], list) and len(data_cfg["names"]) == len(data_cfg["sources"])
    assert isinstance(data_cfg["schedule"], list) and data_cfg["schedule"][0]["schedule_type"] == "const"
