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

"""Unit tests for the LLaDA2.0-Uni SeedOmni modules, HF layout, training DAG, and inference FSM."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools.training_utils import make_eager_ops_config
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules import (
    OMNI_CONFIG_REGISTRY,
    OMNI_MODEL_REGISTRY,
    OMNI_PROCESSOR_REGISTRY,
)
from veomni.models.seed_omni.modules.llada2_uni.hf_layout import LLADA2_UNI_HF_LAYOUT
from veomni.models.seed_omni.modules.llada2_uni.image_tokenizer.processing import (
    LladaUniImageProcessor,
    LladaUniImageTokenizerPreprocessor,
)
from veomni.models.seed_omni.modules.llada2_uni.llm.configuration import LLaDA2UniConfig
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.models.seed_omni.utils.executor import TrainNodeRunner


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _tiny_llada2_uni_config() -> LLaDA2UniConfig:
    return LLaDA2UniConfig(
        vocab_size=157250,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=8,
        num_experts_per_tok=2,
        num_shared_experts=1,
        n_group=4,
        topk_group=2,
        routed_scaling_factor=2.5,
        first_k_dense_replace=1,
        max_position_embeddings=8192,
        pad_token_id=156892,
        eos_token_id=156892,
        mask_token_id=156895,
        image_token_offset=157184,
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "patch_size": 16,
            "image_size": 2048,
            "in_channels": 3,
            "attention_bias": True,
            "spatial_merge_size": 1,
        },
        vq_config={
            "embed_dim": 16,
            "latent_channels": 32,
            "num_embeddings": 32,
            "in_channels": 3,
        },
        ops_implementation=make_eager_ops_config(),
    )


class _DummyTokenizer:
    eos_token_id = 156892
    pad_token_id = 156892

    def __call__(self, text: str, add_special_tokens: bool = False):
        del add_special_tokens
        if text == "<|image|>":
            return {"input_ids": [156901]}
        if text == "<|/image|>":
            return {"input_ids": [156902]}
        if text == "<boi>":
            return {"input_ids": [156904]}
        if text.startswith("<|reserved_token_") and text.endswith("|>"):
            n = int(text[len("<|reserved_token_") : -2])
            return {"input_ids": [156895 + n]}
        ids = [10 + (ord(c) % 80) for c in text] or [10]
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens: bool = True):
        del skip_special_tokens
        if len(ids) == 1 and 156895 <= int(ids[0]) < 157184:
            return f"<|reserved_token_{int(ids[0]) - 156895}|>"
        return "".join(chr(65 + (int(i) % 26)) for i in ids)


def test_llada2_uni_registry_hf_layout_and_image_preprocessor():
    for model_type in (
        "llada2_uni_image_tokenizer",
        "llada2_uni_text_encoder",
        "llada2_uni_llm",
        "llada2_uni_decoder",
    ):
        assert model_type in OMNI_CONFIG_REGISTRY.valid_keys()
        assert model_type in OMNI_MODEL_REGISTRY.valid_keys()
    assert "llada2_uni_image_tokenizer" in OMNI_PROCESSOR_REGISTRY.valid_keys()

    hf_cfg = _tiny_llada2_uni_config()
    for mod_name in ("llada2_uni_image_tokenizer", "llada2_uni_text_encoder", "llada2_uni_llm"):
        cfg = LLADA2_UNI_HF_LAYOUT.modules[mod_name].build_config(hf_cfg)
        cfg._set_ops_implementation(make_eager_ops_config())
        mod = OMNI_MODEL_REGISTRY[mod_name]()(cfg)
        for mod_key in mod.state_dict():
            src_key = LLADA2_UNI_HF_LAYOUT.source_key(mod_name, mod_key)
            assert src_key is not None, (mod_name, mod_key)
            assert LLADA2_UNI_HF_LAYOUT.route(src_key) == (mod_name, mod_key)

    proc = LladaUniImageProcessor(
        size={"shortest_edge": 32 * 32, "longest_edge": 64 * 64}, patch_size=16, merge_size=1
    )
    assert proc.temporal_patch_size == 1
    with pytest.raises(ValueError, match="temporal_patch_size=1"):
        LladaUniImageProcessor(temporal_patch_size=2)
    preprocessor = LladaUniImageTokenizerPreprocessor(proc, dtype=torch.float32)
    img = Image.new("RGB", (48, 48), color=(128, 64, 32))
    item = ConversationItem(type="image", value=img, role="user")
    preprocessor(
        {"conversation_list": [[item, ConversationItem(type="text", value="what is this?", role="user")]]},
        inference=False,
    )
    grid = item.meta["_omni_grid"]
    assert grid[0] == 1 and grid[1] % 2 == 0 and grid[2] % 2 == 0
    assert item.value.shape[0] == grid[0] * grid[1] * grid[2]
    it_cfg = LLADA2_UNI_HF_LAYOUT.modules["llada2_uni_image_tokenizer"].build_config(hf_cfg)
    it_cfg._set_ops_implementation(make_eager_ops_config())
    it_mod = OMNI_MODEL_REGISTRY["llada2_uni_image_tokenizer"]()(it_cfg)
    enc_out = it_mod.encode(pixel_values=item.value, image_grid_thw=torch.tensor([grid], dtype=torch.long))
    assert len(enc_out["vq_token_ids"]) == 1 and enc_out["vq_token_ids"][0].numel() == grid[1] * grid[2]


def test_llada2_uni_training_dag_and_generation_fsm():
    hf_cfg = _tiny_llada2_uni_config()
    it_cfg = LLADA2_UNI_HF_LAYOUT.modules["llada2_uni_image_tokenizer"].build_config(hf_cfg)
    te_cfg = LLADA2_UNI_HF_LAYOUT.modules["llada2_uni_text_encoder"].build_config(hf_cfg)
    llm_cfg = LLADA2_UNI_HF_LAYOUT.modules["llada2_uni_llm"].build_config(hf_cfg)
    for cfg in (it_cfg, te_cfg, llm_cfg):
        cfg._set_ops_implementation(make_eager_ops_config())

    it_mod = OMNI_MODEL_REGISTRY["llada2_uni_image_tokenizer"]()(it_cfg)
    te_mod = OMNI_MODEL_REGISTRY["llada2_uni_text_encoder"]()(te_cfg)
    te_mod.tokenizer = _DummyTokenizer()
    llm_mod = OMNI_MODEL_REGISTRY["llada2_uni_llm"]()(llm_cfg)

    training_graphs, generation_graphs = LLADA2_UNI_HF_LAYOUT.load_graphs()
    omni_cfg = OmniConfig(
        _module_entries={
            "llada2_uni_image_tokenizer": {"model_path": "llada2_uni_image_tokenizer"},
            "llada2_uni_text_encoder": {"model_path": "llada2_uni_text_encoder"},
            "llada2_uni_llm": {"model_path": "llada2_uni_llm"},
        },
        training_graphs=training_graphs,
        generation_graphs=generation_graphs,
        infer_type="infer_und",
    )
    omni = OmniModel(
        omni_cfg,
        {
            "llada2_uni_image_tokenizer": it_mod,
            "llada2_uni_text_encoder": te_mod,
            "llada2_uni_llm": llm_mod,
        },
    )

    patch_dim = hf_cfg.vision_config.in_channels * (hf_cfg.vision_config.patch_size**2)
    img_item = ConversationItem(
        type="image",
        value=torch.zeros(4, patch_dim, dtype=torch.float32),
        role="user",
        meta={"_omni_grid": [1, 2, 2], "llada2_uni_image_tokenizer_pixels": True},
    )
    batch = {
        "conversation_list": [
            [
                img_item,
                ConversationItem(type="text", value="describe", role="user"),
                ConversationItem(type="text", value="a cat on a mat", role="assistant"),
            ]
        ]
    }
    result = omni(batch, node_runner=TrainNodeRunner())
    assert "loss" in result and result["loss"] is not None
    result["loss"].backward()
    assert te_mod.embed_tokens.weight.grad is not None
    assert te_mod.lm_head.weight.grad is not None
    assert any(p.grad is not None for p in llm_mod.parameters())
    assert all(p.grad is None for p in it_mod.parameters())

    # Inference FSM (i2t)
    omni.eval()
    img_infer = ConversationItem(
        type="image",
        value=torch.zeros(4, patch_dim, dtype=torch.float32),
        role="user",
        meta={"_omni_grid": [1, 2, 2], "llada2_uni_image_tokenizer_pixels": True},
    )
    omni.reset()
    generated = omni.generate(
        {"conversation_list": [img_infer, ConversationItem(type="text", value="hi", role="user")]},
        generation_kwargs={"block_length": 4, "gen_length": 4, "diffusion_steps": 2, "max_new_tokens": 10},
    )
    assert len(generated) == 1 and generated[0]["type"] == "text"


def test_llada2_uni_decoder_reload_convert_and_processor_fixes(tmp_path):
    import json

    from PIL import Image
    from safetensors.torch import save_file

    from veomni.models.seed_omni.modules.llada2_uni.decoder.configuration import LladaUniDecoderConfig
    from veomni.models.seed_omni.modules.llada2_uni.decoder.modeling import LladaUniDecoder
    from veomni.models.seed_omni.modules.llada2_uni.hf_layout import (
        LLADA2_UNI_HF_LAYOUT,
        _load_image_processor,
        _load_llada2_uni_config,
        _normalize_llada2_uni_config,
    )
    from veomni.models.seed_omni.modules.llada2_uni.image_tokenizer.processing import (
        LladaUniImageProcessor,
        LladaUniImageTokenizerPreprocessor,
    )
    from veomni.models.seed_omni.modules.llada2_uni.text_encoder.processing import LladaUniTextEncoderPreprocessor
    from veomni.models.seed_omni.utils.convert_registry import OMNI_CONVERT_REGISTRY
    from veomni.models.seed_omni.utils.hf_layout import OMNI_HF_LAYOUT_REGISTRY
    from veomni.utils.loss_utils import scale_omni_micro_batch_loss

    # 1. Parameterless LladaUniDecoder save_pretrained -> from_pretrained roundtrip (config-only)
    dec_dir = tmp_path / "dec"
    dec = LladaUniDecoder(
        LladaUniDecoderConfig(image_token_offset=100, asset_dir="/tmp/assets", attn_implementation="eager")
    )
    dec.save_pretrained(dec_dir)
    assert not any(dec_dir.glob("*.safetensors"))
    reloaded = LladaUniDecoder.from_pretrained(dec_dir, attn_implementation="eager")
    assert reloaded.config.image_token_offset == 100 and reloaded.config.asset_dir == "/tmp/assets"

    # 2. Raw upstream llada2_moe goes straight through LLADA2_UNI_HF_LAYOUT (no separate convert_model)
    assert "llada2_moe" not in OMNI_CONVERT_REGISTRY.valid_keys()
    assert OMNI_HF_LAYOUT_REGISTRY["llada2_moe"]() is LLADA2_UNI_HF_LAYOUT

    raw_src = tmp_path / "raw_llada2_moe"
    (raw_src / "image_tokenizer").mkdir(parents=True)
    raw_backbone_cfg = {
        "model_type": "llada2_moe",
        "vocab_size": 128,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "hidden_act": "silu",
        "use_qkv_bias": False,
        "use_qk_norm": True,
        "use_bias": False,
        "rms_norm_eps": 1e-6,
        "attention_dropout": 0.0,
        "initializer_range": 0.02,
        "max_position_embeddings": 128,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        "pad_token_id": 0,
        "num_experts": 4,
        "num_shared_experts": 1,
        "num_experts_per_tok": 2,
        "n_group": 2,
        "topk_group": 1,
        "routed_scaling_factor": 1.0,
        "moe_intermediate_size": 16,
        "first_k_dense_replace": 1,
        "image_token_offset": 100,
    }
    raw_img_tok_cfg = {
        "model_type": "glm_image",
        "vision_config": {"depth": 1, "hidden_size": 16, "num_heads": 2},
        "vq_config": {"num_embeddings": 16, "embed_dim": 16, "latent_channels": 16},
    }
    (raw_src / "config.json").write_text(json.dumps(raw_backbone_cfg))
    (raw_src / "image_tokenizer" / "config.json").write_text(json.dumps(raw_img_tok_cfg))
    (raw_src / "tokenizer.json").write_text(json.dumps({"added_tokens": [{"id": 99, "content": "<|mask|>"}]}))
    (raw_src / "image_tokenizer" / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "image_processor_type": "GlmImageImageProcessor",
                "processor_class": "GlmImageProcessor",
                "size": {"shortest_edge": 64 * 64, "longest_edge": 128 * 128},
                "patch_size": 16,
                "merge_size": 1,
            }
        )
    )
    save_file({"lm_head.weight": torch.zeros(128, 32)}, raw_src / "model.safetensors")
    save_file(
        {"model.visual.x": torch.zeros(2, 2), "model.vqmodel.y": torch.zeros(2, 2)},
        raw_src / "image_tokenizer" / "model.safetensors",
    )

    loaded_cfg = _load_llada2_uni_config(str(raw_src))
    assert loaded_cfg.model_type == "llada2_uni" and loaded_cfg.mask_token_id == 99
    dec_cfg = LLADA2_UNI_HF_LAYOUT.modules["llada2_uni_decoder"].config_for(loaded_cfg, str(raw_src))
    assert dec_cfg.asset_dir == str(raw_src.resolve())

    for bad in ({"rope_parameters": {"rope_type": "yarn", "rope_theta": 1.0}}, {"num_shared_experts": None}):
        with pytest.raises(ValueError):
            _normalize_llada2_uni_config({**raw_backbone_cfg, **bad}, raw_img_tok_cfg, 99)

    wmap = LLADA2_UNI_HF_LAYOUT.source_weight_files(str(raw_src))
    assert wmap["lm_head.weight"] == "model.safetensors"
    assert wmap["model.visual.x"] == "image_tokenizer/model.safetensors"
    staged_dir = LLADA2_UNI_HF_LAYOUT.resolve_weights_path(str(raw_src))
    staged_index = json.loads((Path(staged_dir) / "model.safetensors.index.json").read_text())
    assert staged_index["weight_map"]["lm_head.weight"] == "backbone.safetensors"
    assert staged_index["weight_map"]["model.visual.x"] == "image_tokenizer.safetensors"
    assert not (Path(staged_dir) / "model.safetensors").exists()
    assert (Path(staged_dir) / "backbone.safetensors").is_file()
    assert (Path(staged_dir) / "image_tokenizer.safetensors").is_file()
    from veomni.models.checkpoint.weights import _resolve_state_dict_iterators

    resolved_shards = {Path(it.filepath).name for it in _resolve_state_dict_iterators(staged_dir)}
    assert resolved_shards == {"backbone.safetensors", "image_tokenizer.safetensors"}

    # Export preserves image_tokenizer/sigvq_embedding.pt alongside renamed shards
    (raw_src / "image_tokenizer" / "sigvq_embedding.pt").write_bytes(b"sigvq-stub")
    export_dir = tmp_path / "exported_llada2_uni"
    export_dir.mkdir()
    for shard_idx in (1, 2):
        (export_dir / f"model-{shard_idx:05d}-of-00002.safetensors").write_bytes(b"stub")
    LLADA2_UNI_HF_LAYOUT.finalize_exported_shards(str(raw_src), str(export_dir), wmap)
    assert (export_dir / "image_tokenizer" / "sigvq_embedding.pt").read_bytes() == b"sigvq-stub"
    # Unified-checkpoint export branch also preserves image_tokenizer/sigvq_embedding.pt
    unified_export_dir = tmp_path / "exported_llada2_uni_unified"
    unified_export_dir.mkdir()
    (unified_export_dir / "model-00001-of-00001.safetensors").write_bytes(b"stub")
    LLADA2_UNI_HF_LAYOUT.finalize_exported_shards(
        str(raw_src), str(unified_export_dir), {"lm_head.weight": "model-00001-of-00001.safetensors"}
    )
    assert (unified_export_dir / "image_tokenizer" / "sigvq_embedding.pt").read_bytes() == b"sigvq-stub"
    loaded_proc = _load_image_processor(str(raw_src))["image_processor"]
    assert isinstance(loaded_proc, LladaUniImageProcessor) and loaded_proc.patch_size == 16

    # 3. Preprocessor preserves processor_config kwargs (filters HF load keys) & sets _omni_token_len
    proc_dir = tmp_path / "img_proc"
    proc_dir.mkdir()
    LladaUniImageProcessor(
        size={"shortest_edge": 64 * 64, "longest_edge": 128 * 128}, patch_size=16, merge_size=1
    ).save_pretrained(proc_dir)
    preproc = LladaUniImageTokenizerPreprocessor.from_pretrained(
        str(proc_dir),
        size={"shortest_edge": 32 * 32, "longest_edge": 64 * 64},
        torch_dtype=torch.bfloat16,
    )
    assert preproc._image_processor.size == {"shortest_edge": 32 * 32, "longest_edge": 64 * 64}
    img = Image.new("RGB", (64, 64), color=(128, 64, 32))
    conv = [[ConversationItem(type="image", value=img, role="user", meta={})]]
    preproc.preprocess_conversations(conv)
    grid = conv[0][0].meta["_omni_grid"]
    assert conv[0][0].meta["_omni_token_len"] == grid[0] * grid[1] * grid[2] + 5

    # Text preprocessor also populates _omni_token_len without mutating string values
    class _Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": list(range(len(text.split())))}

        def decode(self, ids, skip_special_tokens=True):
            del skip_special_tokens
            return " ".join(str(i) for i in ids)

    te_preproc = LladaUniTextEncoderPreprocessor(_Tok())
    tconv = [[ConversationItem(type="text", value="hello world", role="user", meta={})]]
    te_preproc.preprocess_conversations(tconv)
    assert tconv[0][0].value == "hello world"
    assert tconv[0][0].meta["_omni_token_len"] > 0

    # 4. Under token_mean, 1-sample and 3-sample microbatches weight samples equally across accumulation
    l1, _ = scale_omni_micro_batch_loss(
        torch.tensor(2.0),
        {"te": torch.tensor(2.0)},
        {"te": torch.tensor(1)},
        loss_reduction="token_mean",
        num_micro_steps=2,
    )
    l3, _ = scale_omni_micro_batch_loss(
        torch.tensor(4.0),
        {"te": torch.tensor(4.0)},
        {"te": torch.tensor(3)},
        loss_reduction="token_mean",
        num_micro_steps=2,
    )
    assert float((l1 + l3) / 4.0) == pytest.approx((2.0 * 1 + 4.0 * 3) / 4.0)

    # 5. source_weight_files rejects key clashes and out-of-scope image_tokenizer keys
    bad_clash = tmp_path / "bad_clash"
    (bad_clash / "image_tokenizer").mkdir(parents=True)
    save_file({"lm_head.weight": torch.zeros(1)}, bad_clash / "model.safetensors")
    save_file({"lm_head.weight": torch.zeros(1)}, bad_clash / "image_tokenizer" / "model.safetensors")
    with pytest.raises(ValueError, match="both store"):
        LLADA2_UNI_HF_LAYOUT.source_weight_files(str(bad_clash))

    bad_prefix = tmp_path / "bad_prefix"
    (bad_prefix / "image_tokenizer").mkdir(parents=True)
    save_file({"lm_head.weight": torch.zeros(1)}, bad_prefix / "model.safetensors")
    save_file({"model.language_model.z": torch.zeros(1)}, bad_prefix / "image_tokenizer" / "model.safetensors")
    with pytest.raises(ValueError, match="outside `model.visual` / `model.vqmodel`"):
        LLADA2_UNI_HF_LAYOUT.source_weight_files(str(bad_prefix))

    # 6. Wrapped lm_head (e.g. LoraLinear without .weight/.bias) routes through _project + eager CE
    from veomni.models.seed_omni.modules.llada2_uni.text_encoder.configuration import LladaUniTextEncoderConfig
    from veomni.models.seed_omni.modules.llada2_uni.text_encoder.modeling import LladaUniTextEncoder

    class _WrappedHead(torch.nn.Module):
        def __init__(self, base: torch.nn.Linear):
            super().__init__()
            self.base_layer = base

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base_layer(x)

    uni_te = LladaUniTextEncoder(
        LladaUniTextEncoderConfig(vocab_size=64, hidden_size=16, pad_token_id=0, tie_word_embeddings=False)
    )
    uni_te.lm_head = _WrappedHead(uni_te.lm_head)
    wrapped_res = uni_te.decode(
        hidden_states=torch.randn(4, 16),
        labels=torch.tensor([-100, 3, -100, 5], dtype=torch.long),
        loss_weight=torch.tensor([0.0, 0.5, 0.0, 0.5], dtype=torch.float32),
        num_samples=1,
    )
    assert torch.isfinite(wrapped_res["loss"])

    # 7. hf_layout preserves top-level partial_rotary_factor when rope_parameters omits it
    src_backbone = {
        **raw_backbone_cfg,
        "partial_rotary_factor": 0.25,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    }
    built_cfg = _normalize_llada2_uni_config(src_backbone, raw_img_tok_cfg, mask_token_id=63)
    assert built_cfg["rope_parameters"]["partial_rotary_factor"] == pytest.approx(0.25)

    # 8. TextEncoderPreprocessor counts only supervised (loss_mask!=0) tokens on assistant items
    tconv_roles = [
        [
            ConversationItem(type="text", value="question", role="user", meta={}),
            ConversationItem(type="text", value="answer tokens", role="assistant", meta={}),
        ]
    ]
    te_preproc.preprocess_conversations(tconv_roles)
    assert tconv_roles[0][0].meta["_omni_token_len"] > 0
    assert tconv_roles[0][1].meta["_omni_token_len"] > 0

    tconv_masked = [
        [
            ConversationItem(type="text", value="question", role="user", meta={}),
            ConversationItem(
                type="text",
                value="long masked assistant turn with many tokens",
                role="assistant",
                meta={"loss_mask": 0},
            ),
        ]
    ]
    te_preproc.preprocess_conversations(tconv_masked)
    # Only the separate EOS token has loss_mask=1; the masked body stays in physical-length accounting
    assert tconv_masked[0][1].meta["_omni_token_len"] == 1
    assert tconv_masked[0][0].meta["_omni_token_len"] > tconv_roles[0][0].meta["_omni_token_len"]

    # 9. Mixed raw + pre-patchified image items preserve order without double-patchifying
    from veomni.models.seed_omni.modules.llada2_uni.image_tokenizer.modeling import extract_image_tokenizer_inputs
    from veomni.models.seed_omni.modules.llada2_uni.image_tokenizer.processing import (
        _OMNI_GRID,
        _OMNI_PIXELS,
        LladaUniImageProcessor,
    )

    img_proc = LladaUniImageProcessor(patch_size=16, temporal_patch_size=1)
    pre_item = ConversationItem(
        type="image",
        value=torch.zeros(4, 3 * 16 * 16, dtype=torch.float32),
        role="user",
        meta={_OMNI_PIXELS: True, _OMNI_GRID: [1, 2, 2]},
    )
    raw_item = ConversationItem(type="image", value=Image.new("RGB", (32, 32)), role="user", meta={})
    pv, grid_thw, items_out, host_grids = extract_image_tokenizer_inputs(
        [[pre_item, raw_item]], image_processor=img_proc, device=torch.device("cpu"), dtype=torch.float32
    )
    assert pv is not None and grid_thw is not None and len(items_out) == 2
    assert host_grids[0] == [1, 2, 2]
    assert host_grids[1] == [1, 2, 2]

    # 10. Multi-turn _build_prompt_ids, prompt mask protection, gen_length truncation, T2I grid check, VQ upper bound
    uni_te_inf = LladaUniTextEncoder(
        LladaUniTextEncoderConfig(
            vocab_size=160,
            hidden_size=16,
            pad_token_id=0,
            mask_token_id=63,
            image_token_offset=100,
            tie_word_embeddings=False,
        )
    )
    uni_te_inf.config.codebook_size = 32
    uni_te_inf._tokenizer = _Tok()

    prompt_ids = uni_te_inf._build_prompt_ids(
        [
            ConversationItem(type="text", value="Be short.", role="system", meta={}),
            ConversationItem(type="text", value="Hi", role="user", meta={}),
            ConversationItem(type="text", value="Hello", role="assistant", meta={}),
            ConversationItem(type="text", value="Next?", role="user", meta={}),
        ]
    )
    assert prompt_ids.numel() > 0

    with pytest.raises(ValueError, match="divisible by 32"):
        uni_te_inf._t2i_prompts([], {"image_h": 500, "image_w": 512})

    vq_logits = uni_te_inf._vq_image_logits(torch.zeros(2, 160))
    assert torch.isneginf(vq_logits[:, :100]).all()
    assert torch.isfinite(vq_logits[:, 100:132]).all()
    assert torch.isneginf(vq_logits[:, 132:]).all()

    # Prompt containing mask_token_id must not be overwritten, mask_token_id cannot be predicted, gen_length respected
    uni_te_inf._diff_x = torch.tensor([63, 5, 63, 63, 63, 63, 63, 63], dtype=torch.long)
    uni_te_inf._diff_prompt_len = 2
    uni_te_inf._diff_gen_len = 6
    uni_te_inf._diff_requested_gen_len = 3
    uni_te_inf._diff_block_length = 4
    uni_te_inf._diff_num_blocks = 2
    uni_te_inf._diff_total_length = 8
    uni_te_inf._diff_steps_per_block = 1
    uni_te_inf._diff_block_idx = 0
    uni_te_inf._diff_step_in_block = 0
    uni_te_inf._diff_num_transfer = [4]
    uni_te_inf._diff_attn = uni_te_inf._build_block_causal_mask(8, 4)
    uni_te_inf._diff_done = False
    uni_te_inf._think_active = False
    uni_te_inf._eos_token_id = 0
    with torch.no_grad():
        uni_te_inf.lm_head.weight.zero_()
        uni_te_inf.lm_head.weight[63].fill_(100.0)
        uni_te_inf.lm_head.weight[7].fill_(10.0)
    uni_te_inf._diffusion_step(torch.ones(1, 4, 16), {"threshold": 0.0})
    assert int(uni_te_inf._diff_x[0].item()) == 63  # prompt mask token untouched
    assert int(uni_te_inf._diff_x[2].item()) == 7  # mask_token_id suppressed, picks 7
    assert int(uni_te_inf._diff_x[3].item()) == 7
    fin = uni_te_inf._finish_diffusion()
    assert len(fin["generated"]["meta"]["token_ids"]) == 3
