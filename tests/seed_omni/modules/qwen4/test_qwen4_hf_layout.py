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

"""HF layout bijective routing, in-place load/export round-trip, and offline split tests for Qwen4."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

import pytest
import torch
from safetensors.torch import load_file, save_file

import veomni.models.seed_omni.modules  # noqa: F401
from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.seed_omni.modules.qwen4.test_qwen4_modules import (
    QWEN4_LLM,
    QWEN4_MTP,
    QWEN4_PLE,
    QWEN4_TEXT_ENCODER,
    QWEN4_VISION,
    build_tiny_qwen4_suite,
)
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.qwen4.hf_layout import build_qwen4_hf_layout
from veomni.models.seed_omni.utils.convert_registry import convert_checkpoint
from veomni.models.seed_omni.utils.hf_layout import get_hf_layout, read_hf_source, save_hf_source_checkpoint


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

_REAL_CKPT = "/mnt/hdfs/veomni/models/Qwen/Qwen4-35B-A3B"
_ALL_MODULES = {QWEN4_VISION, QWEN4_TEXT_ENCODER, QWEN4_PLE, QWEN4_LLM, QWEN4_MTP}


def _save_synthetic_assets(root: Path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast, Qwen2VLImageProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    vocab = {"<unk>": 0, "<|im_end|>": 1, "<|im_start|>": 2, "<|vision_start|>": 3, "<|vision_end|>": 4, "a": 5}
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>")),
        unk_token="<unk>",
        pad_token="<unk>",
        bos_token="<|im_start|>",
        eos_token="<|im_end|>",
    ).save_pretrained(root)
    Qwen2VLImageProcessor(
        patch_size=4,
        temporal_patch_size=2,
        merge_size=2,
        min_pixels=4 * 4 * 4,
        max_pixels=4 * 4 * 64,
        size={"shortest_edge": 16, "longest_edge": 32},
    ).save_pretrained(root)
    Qwen3VLVideoProcessor(
        patch_size=4,
        temporal_patch_size=2,
        merge_size=2,
        min_pixels=4 * 4 * 4,
        max_pixels=4 * 4 * 64,
    ).save_pretrained(root)


def _write_synthetic_qwen4_hf_checkpoint(root: Path) -> Dict[str, torch.Tensor]:
    """Create a tiny valid HF qwen4_moe checkpoint on disk (including unpadded PLE shards + MTP)."""
    root.mkdir(parents=True, exist_ok=True)
    # Use make_ngram_vocab_size_divisible_by=16 with split_ngram_parts=2 so
    # padded_rows_per_shard (96) strictly exceeds rows_per_checkpoint_shard (88),
    # guaranteeing that both load-time padding and export-time cropping run.
    modules = build_tiny_qwen4_suite(text_overrides={"make_ngram_vocab_size_divisible_by": 16})
    text_cfg = modules[QWEN4_LLM].config.text_config
    vis_cfg = modules[QWEN4_VISION].config.vision_config
    ple_table = modules[QWEN4_PLE].ple_embeddings["1"]
    assert ple_table.padded_rows_per_shard > ple_table.rows_per_checkpoint_shard

    hf_cfg = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "image_token_id": 91,
        "video_token_id": 92,
        "vision_start_token_id": 93,
        "vision_end_token_id": 94,
        "tie_word_embeddings": False,
        "text_config": text_cfg.to_dict(),
        "vision_config": vis_cfg.to_dict(),
    }
    hf_cfg["text_config"]["model_type"] = "qwen4_moe_text"
    hf_cfg["text_config"]["num_mtp_layers"] = 1
    hf_cfg["text_config"]["mtp_layer_types"] = ["indexed_attention"]
    hf_cfg["text_config"]["mtp"] = {
        "num_hidden_layers": 1,
        "layer_types": ["indexed_attention"],
        "rope_theta": 10000000,
    }
    (root / "config.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")
    _save_synthetic_assets(root)

    hf_tensors: Dict[str, torch.Tensor] = {}
    for k, v in modules[QWEN4_VISION].state_dict().items():
        hf_tensors[f"model.{k}"] = v.detach().to(torch.bfloat16).clone()
    for k, v in modules[QWEN4_TEXT_ENCODER].state_dict().items():
        if k.startswith("embed_tokens."):
            hf_tensors[f"model.language_model.{k}"] = v.detach().to(torch.bfloat16).clone()
        else:
            hf_tensors[k] = v.detach().to(torch.bfloat16).clone()
    # Construct unpadded PLE checkpoint rows directly (independent of _export_ple_state).
    logical_rows = ple_table.rows_per_checkpoint_shard
    for k, v in modules[QWEN4_PLE].state_dict().items():
        parts = k.split(".", 2)
        src_key = f"model.language_model.layers.{parts[1]}.ple.ple_embedding.{parts[2]}"
        t = v.detach().clone()
        if ".ngram_embedding.shard_" in src_key and src_key.endswith(".weight"):
            t = t[:logical_rows].contiguous()
        if t.is_floating_point():
            t = t.to(torch.bfloat16)
        hf_tensors[src_key] = t
    for k, v in modules[QWEN4_LLM].state_dict().items():
        assert k.startswith("language_model.")
        hf_tensors[f"model.{k}"] = (
            v.detach().to(torch.bfloat16).clone() if v.is_floating_point() else v.detach().clone()
        )
    mtp_reverse_prefixes = (
        ("layers.0.enorm.", "mtp.pre_fc_norm_embedding."),
        ("layers.0.hnorm.", "mtp.pre_fc_norm_hidden."),
        ("layers.0.e_proj.", "mtp.fc_embedding."),
        ("layers.0.h_proj.", "mtp.fc_hidden."),
        ("layers.0.hyper_connection_mixer.", "mtp.hyper_connection_mixer."),
        ("layers.0.mtp_block.", "mtp.layers.0."),
    )
    for k, v in modules[QWEN4_MTP].state_dict().items():
        src_key = next(
            (dst_p + k[len(src_p) :] for src_p, dst_p in mtp_reverse_prefixes if k.startswith(src_p)),
            None,
        )
        assert src_key is not None, f"Unexpected Qwen4MTP FQN: {k}"
        hf_tensors[src_key] = v.detach().to(torch.bfloat16).clone() if v.is_floating_point() else v.detach().clone()

    save_file(hf_tensors, str(root / "model.safetensors"))
    return hf_tensors


def test_hf_layout_bijective_routing_on_all_qwen4_keys():
    """Every key in Qwen4-35B-A3B (or synthetic fallback) must route bijectively."""
    assert build_qwen4_hf_layout().tied_source_keys.get("lm_head.weight") == "model.language_model.embed_tokens.weight"

    index_path = os.path.join(_REAL_CKPT, "model.safetensors.index.json")
    if not os.path.isfile(index_path):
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
        reversed_key = layout.source_key(mod, mod_key, available=sample_keys)
        assert reversed_key == src_key, f"Non-reversible key: {src_key} -> ({mod}, {mod_key}) -> {reversed_key}"

    assert set(routed_by_module.keys()) == _ALL_MODULES

    if os.path.isfile(index_path):
        assert len(routed_by_module[QWEN4_PLE]) == 131
        assert len(routed_by_module[QWEN4_MTP]) == 31
        assert len(routed_by_module[QWEN4_TEXT_ENCODER]) == 2
        cfgs = layout.build_module_configs(_REAL_CKPT)
        assert set(cfgs.keys()) == _ALL_MODULES
        assert cfgs[QWEN4_PLE].split_ngram_parts == 128
        assert cfgs[QWEN4_LLM].text_config.num_hidden_layers == 40
        assert cfgs[QWEN4_MTP].text_config.num_hidden_layers == 1


def test_hf_load_export_and_offline_convert_roundtrip(tmp_path):
    hf_dir = tmp_path / "hf_qwen4"
    orig_tensors = _write_synthetic_qwen4_hf_checkpoint(hf_dir)

    layout = build_qwen4_hf_layout(str(hf_dir))
    for k in orig_tensors:
        mod_name, _ = layout.route(k)
        assert mod_name in _ALL_MODULES

    model = OmniModel.from_pretrained(
        str(hf_dir),
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        attn_implementation="eager",
    )
    assert set(model.modules_dict.keys()) == _ALL_MODULES

    ple = model.modules_dict[QWEN4_PLE]
    mtp = model.modules_dict[QWEN4_MTP]
    mutated_ple_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    # Verify load-time padding actually enlarged the PLE shard beyond the unpadded HF checkpoint rows.
    assert ple.ple_embeddings["1"].ngram_embedding.shard_0.weight.shape[0] > orig_tensors[mutated_ple_key].shape[0]
    with torch.no_grad():
        ple.ple_embeddings["1"].ngram_embedding.shard_0.weight.add_(0.25)
        mtp.layers[0].h_proj.weight.add_(0.5)

    export_dir = tmp_path / "exported_hf"
    save_hf_source_checkpoint(
        model.config._hf_source,
        {name: (model.modules_dict[name], None) for name in _ALL_MODULES},
        str(export_dir),
    )

    exported = {}
    for sf in sorted(export_dir.glob("*.safetensors")):
        exported.update(load_file(str(sf)))

    assert set(exported.keys()) == set(orig_tensors.keys())
    mutated_mtp_key = "mtp.fc_hidden.weight"
    for k, orig in orig_tensors.items():
        assert exported[k].shape == orig.shape
        assert exported[k].dtype == orig.dtype
        if k == mutated_ple_key:
            assert torch.equal(exported[k], orig + 0.25)
        elif k == mutated_mtp_key:
            assert torch.equal(exported[k], orig + 0.5)
        else:
            assert torch.equal(exported[k], orig)

    # Offline convert_checkpoint -> OmniModel split format -> reload matches in-place HF load.
    split_dir = tmp_path / "split_omni"
    convert_checkpoint(str(hf_dir), str(split_dir), attn_implementation="eager")
    assert json.loads((split_dir / "config.json").read_text(encoding="utf-8"))["model_type"] == "omni"
    assert read_hf_source(split_dir) is None

    reloaded = OmniModel.from_pretrained(str(split_dir), torch_dtype=torch.bfloat16, attn_implementation="eager")
    runtime_orig = OmniModel.from_pretrained(str(hf_dir), torch_dtype=torch.bfloat16, attn_implementation="eager")
    for mod_name in _ALL_MODULES:
        sd_split = reloaded.modules_dict[mod_name].state_dict()
        sd_rt = runtime_orig.modules_dict[mod_name].state_dict()
        assert set(sd_split.keys()) == set(sd_rt.keys())
        for k in sd_rt:
            assert torch.equal(sd_split[k], sd_rt[k]), f"{mod_name}.{k} mismatch after convert_checkpoint"


def test_qwen4_seed_omni_fqns_match_transformers_modeling():
    """Verify Qwen4 SeedOmni module FQNs match transformers 5.27 Qwen4MoeForConditionalGeneration + MtpLayerHC."""
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

    modules = build_tiny_qwen4_suite()
    text_cfg = modules[QWEN4_LLM].config.text_config
    vis_cfg = modules[QWEN4_VISION].config.vision_config
    with torch.device("meta"):
        ref = Qwen4MoeForConditionalGeneration(
            Qwen4MoeConfig(text_config=text_cfg.to_dict(), vision_config=vis_cfg.to_dict())
        )

    # Compare every non-PLE-shard FQN against upstream Qwen4MoeForConditionalGeneration verbatim.
    ref_keys = {k for k in ref.state_dict() if not k.endswith(".ngram_embedding.weight")}
    omni_keys: set[str] = set()
    for k in modules[QWEN4_VISION].state_dict():
        assert k.startswith("visual.")
        omni_keys.add(f"model.{k}")
    for k in modules[QWEN4_TEXT_ENCODER].state_dict():
        omni_keys.add(f"model.language_model.{k}" if k.startswith("embed_tokens.") else k)
    for k in modules[QWEN4_LLM].state_dict():
        assert k.startswith("language_model.")
        omni_keys.add(f"model.{k}")
    for k in modules[QWEN4_PLE].state_dict():
        if ".ngram_embedding.shard_" in k:
            continue
        parts = k.split(".", 2)
        omni_keys.add(f"model.language_model.layers.{parts[1]}.ple.ple_embedding.{parts[2]}")

    assert omni_keys == ref_keys

    # Verify Qwen4MTP uses transformers MtpLayerHC canonical FQNs.
    mtp_keys = set(modules[QWEN4_MTP].state_dict().keys())
    for expected in (
        "layers.0.enorm.weight",
        "layers.0.hnorm.weight",
        "layers.0.e_proj.weight",
        "layers.0.h_proj.weight",
        "layers.0.hyper_connection_mixer.hc_norm.weight",
        "layers.0.mtp_block.mlp.experts.gate_up_proj",
        "layers.0.mtp_block.self_attn.indexer.index_qk_proj.weight",
    ):
        assert expected in mtp_keys
