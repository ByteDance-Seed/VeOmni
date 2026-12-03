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

import pytest
import torch
from PIL import Image

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools.training_utils import make_eager_ops_config
from veomni.models.seed_omni.accelerated.utils.executor import TrainNodeRunner
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules import (
    OMNI_ACCELERATED_MODEL_REGISTRY,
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
        assert model_type in OMNI_ACCELERATED_MODEL_REGISTRY.valid_keys()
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


def test_llada2_uni_training_dag_and_generation_fsm():
    hf_cfg = _tiny_llada2_uni_config()
    it_cfg = LLADA2_UNI_HF_LAYOUT.modules["llada2_uni_image_tokenizer"].build_config(hf_cfg)
    te_cfg = LLADA2_UNI_HF_LAYOUT.modules["llada2_uni_text_encoder"].build_config(hf_cfg)
    llm_cfg = LLADA2_UNI_HF_LAYOUT.modules["llada2_uni_llm"].build_config(hf_cfg)
    for cfg in (it_cfg, te_cfg, llm_cfg):
        cfg._set_ops_implementation(make_eager_ops_config())

    it_mod = OMNI_ACCELERATED_MODEL_REGISTRY["llada2_uni_image_tokenizer"]()(it_cfg)
    te_mod = OMNI_ACCELERATED_MODEL_REGISTRY["llada2_uni_text_encoder"]()(te_cfg)
    te_mod.tokenizer = _DummyTokenizer()
    llm_mod = OMNI_ACCELERATED_MODEL_REGISTRY["llada2_uni_llm"]()(llm_cfg)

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
