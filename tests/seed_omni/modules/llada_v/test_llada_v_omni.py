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

"""Unit & end-to-end CPU tests for LLaDA-V's three-module SeedOmni split (``llada_v_vision`` + ``llada_text_encoder`` + ``llada_v_llm``)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import SiglipImageProcessor

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.llada.text_encoder.configuration import LladaTextEncoderConfig
from veomni.models.seed_omni.modules.llada.text_encoder.modeling import LladaTextEncoder
from veomni.models.seed_omni.modules.llada.text_encoder.processing import LladaTemplate, LladaTextEncoderPreprocessor
from veomni.models.seed_omni.modules.llada_v.hf_layout import LLADA_V_HF_LAYOUT
from veomni.models.seed_omni.modules.llada_v.llm.configuration import LLaDAVConfig, LladaVLlmConfig
from veomni.models.seed_omni.modules.llada_v.llm.modeling import LladaVLlm
from veomni.models.seed_omni.modules.llada_v.vision.configuration import LladaVVisionConfig
from veomni.models.seed_omni.modules.llada_v.vision.modeling import LladaVVision
from veomni.models.seed_omni.modules.llada_v.vision.processing import LladaVVisionPreprocessor
from veomni.models.seed_omni.processing_omni import OmniProcessor
from veomni.models.seed_omni.utils.conversation import _OMNI_TOKEN_LEN, ConversationItem
from veomni.models.seed_omni.utils.convert_registry import convert_checkpoint
from veomni.models.seed_omni.utils.hf_layout import (
    has_hf_layout,
    read_hf_source,
    resolve_omni_checkpoint_root,
    save_hf_source_checkpoint,
)


VISION = "llada_v_vision"
TEXT_ENC = "llada_text_encoder"
LLM = "llada_v_llm"

pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _tiny_llada_v_config() -> LLaDAVConfig:
    cfg = LLaDAVConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        mask_token_id=31,
        eos_token_id=3,
        pad_token_id=1,
        mm_hidden_size=16,
        mm_vision_select_layer=-1,
        vision_config={
            "model_type": "siglip_vision_model",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "image_size": 8,
            "patch_size": 4,
            "vision_use_head": False,
        },
        dtype="float32",
    )
    cfg._attn_implementation = "eager"
    return cfg


def _tiny_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast

    vocab = {
        "<unk>": 0,
        "<pad>": 1,
        "<s>": 2,
        "</s>": 3,
        "<|start_header_id|>": 4,
        "<|end_header_id|>": 5,
        "<|eot_id|>": 6,
        "user": 7,
        "assistant": 8,
        "\n": 9,
        "Describe": 10,
        "cat": 11,
        "<|mdm_mask|>": 31,
    }
    for i in range(12, 31):
        vocab[f"tok{i}"] = i
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>")),
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
    )
    tok.add_special_tokens(
        {"additional_special_tokens": ["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|mdm_mask|>"]}
    )
    return tok


def _write_llada_v_checkpoint(root: Path) -> tuple[LLaDAVConfig, dict[str, torch.Tensor]]:
    cfg = _tiny_llada_v_config()
    root.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(root)
    _tiny_tokenizer().save_pretrained(root)

    torch.manual_seed(0)
    vis_cfg = LLADA_V_HF_LAYOUT.modules[VISION].config_for(cfg)
    vis_cfg._attn_implementation = "eager"
    te_cfg = LLADA_V_HF_LAYOUT.modules[TEXT_ENC].config_for(cfg)
    llm_cfg = LLADA_V_HF_LAYOUT.modules[LLM].config_for(cfg)
    llm_cfg._attn_implementation = "eager"
    llm_cfg.text_config._attn_implementation = "eager"

    vis = LladaVVision(vis_cfg).eval()
    te = LladaTextEncoder(te_cfg).eval()
    llm = LladaVLlm(llm_cfg).eval()

    tensors: dict[str, torch.Tensor] = {}
    for mod_name, mod in ((VISION, vis), (TEXT_ENC, te), (LLM, llm)):
        for key, val in mod.state_dict().items():
            src_key = LLADA_V_HF_LAYOUT.source_key(mod_name, key)
            assert src_key is not None, (mod_name, key)
            tensors[src_key] = val.detach().clone().contiguous()

    save_file(tensors, root / "model.safetensors", metadata={"format": "pt"})
    return cfg, tensors


def _read_safetensors(root: Path) -> dict[str, torch.Tensor]:
    index = root / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    else:
        with safe_open(root / "model.safetensors", framework="pt") as f:
            weight_map = dict.fromkeys(f.keys(), "model.safetensors")
    tensors = {}
    for filename in sorted(set(weight_map.values())):
        with safe_open(root / filename, framework="pt") as f:
            tensors.update({key: f.get_tensor(key) for key in f.keys()})
    return tensors


def test_llada_v_hf_layout_roundtrip_and_two_state_generate(tmp_path: Path):
    assert has_hf_layout("llada_v") and has_hf_layout("llava_llada")
    root = tmp_path / "LLaDA-V-tiny"
    cfg, tensors = _write_llada_v_checkpoint(root)

    # Native llava_llada view normalization
    native = tmp_path / "LLaDA-V-native"
    native.mkdir()
    _tiny_tokenizer().save_pretrained(native)
    (native / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llava_llada",
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "vocab_size": 32,
                "eos_token_id": 3,
                "mm_vision_select_layer": -2,
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            f"model.vision_tower.vision_tower.vision_model.encoder.layers.{i}.layer_norm1.weight": torch.zeros(1)
            for i in range(26)
        },
        native / "model.safetensors",
        metadata={"format": "pt"},
    )
    view = resolve_omni_checkpoint_root(native)
    assert read_hf_source(view).model_type == "llava_llada" and read_hf_source(view).path == os.path.realpath(native)
    assert set(OmniConfig.from_pretrained(str(native)).module_names) == {VISION, TEXT_ENC, LLM}
    assert (Path(view, VISION, "preprocessor_config.json")).is_file()
    assert not (Path(view, TEXT_ENC, "preprocessor_config.json")).exists()

    # Direct OmniModel.from_pretrained + OmniProcessor + offline convert + export round-trip
    omni = OmniModel.from_pretrained(
        str(root), torch_dtype=torch.float32, device_map="cpu", attn_implementation="eager"
    )
    processor = OmniProcessor.from_pretrained(str(root))
    assert set(processor._preprocessors) == {VISION, TEXT_ENC}
    assert processor._preprocessors[VISION]._image_seq_len == (8 // 4) * (8 // 4 + 1)

    split_dir = tmp_path / "split"
    convert_checkpoint(str(root), str(split_dir), attn_implementation="eager")
    assert read_hf_source(split_dir) is None

    vision = omni.modules_dict[VISION]
    with torch.no_grad():
        vision.mm_projector[0].weight.add_(1.0)
    export_dir = tmp_path / "export"
    save_hf_source_checkpoint(omni.config._hf_source, {VISION: (vision, None)}, str(export_dir))
    exported = _read_safetensors(export_dir)
    assert set(exported) == set(tensors)
    assert torch.equal(exported["model.mm_projector.0.weight"], tensors["model.mm_projector.0.weight"] + 1.0)

    # Two-state generation FSM (`prompt_encode` -> `diffuse`)
    omni.eval()
    pixels = torch.randn(1, 3, 8, 8)
    image_item = ConversationItem(type="image", value=pixels.squeeze(0), role="user")
    request = {
        "conversation_list": [
            ConversationItem(type="text", value={"input_ids": torch.tensor([4], dtype=torch.long)}, role="user"),
            image_item,
            ConversationItem(type="text", value={"input_ids": torch.tensor([5, 6, 7], dtype=torch.long)}, role="user"),
        ]
    }
    artefacts = omni.generate(
        request=request,
        generation_kwargs={"max_new_tokens": 8, "gen_length": 4, "block_length": 4, "diffusion_steps": 2},
    )
    assert image_item.value.shape == (vision.image_seq_len, cfg.hidden_size)
    assert artefacts and artefacts[0]["type"] == "text"


@pytest.mark.parametrize("with_image", [True, False])
def test_llada_v_preprocessors_meta_init_and_three_module_train_backward(with_image: bool, monkeypatch):
    # Preprocessors stay strictly modality-isolated and order-independent
    img_proc = SiglipImageProcessor(size={"height": 8, "width": 8}, image_mean=[0.5] * 3, image_std=[0.5] * 3)
    vis_prep = LladaVVisionPreprocessor(img_proc, image_seq_len=6)
    txt_prep = LladaTextEncoderPreprocessor(LladaTemplate(_tiny_tokenizer()), mask_token_id=31, max_seq_len=128)
    conv_prep = [
        [
            ConversationItem(type="image", value=Image.new("RGB", (8, 8)), role="user", meta={}),
            ConversationItem(type="text", value="Describe", role="user", meta={}),
            ConversationItem(type="text", value="cat", role="assistant", meta={}),
        ]
    ]
    vis_prep.preprocess_conversations(conv_prep, inference=False)
    txt_prep.preprocess_conversations(conv_prep, inference=False)
    assert [it.type for it in conv_prep[0]] == ["text", "image", "text"]
    assert conv_prep[0][1].meta[_OMNI_TOKEN_LEN] == 6

    # Meta init initializes projector and zeroes image_newline
    vis_cfg = LladaVVisionConfig(
        vision_config={
            "model_type": "siglip_vision_model",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "image_size": 8,
            "patch_size": 4,
            "vision_use_head": False,
        },
        mm_hidden_size=16,
        hidden_size=12,
        mm_vision_select_layer=-1,
    )
    with torch.device("meta"):
        meta_vis = LladaVVision(vis_cfg)
    meta_vis.to_empty(device="cpu")
    meta_vis.init_weights()
    assert float(meta_vis.image_newline.detach().abs().max()) == 0.0

    # 3-module forward + backward (with & without images -> dummy anchor path)
    vision = LladaVVision(vis_cfg)
    text_enc = LladaTextEncoder(
        LladaTextEncoderConfig(
            vocab_size=32, hidden_size=12, tie_word_embeddings=False, pad_token_id=1, mask_token_id=31
        )
    )
    llm_cfg = LladaVLlmConfig(
        text_config={
            "vocab_size": 32,
            "hidden_size": 12,
            "intermediate_size": 24,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 6,
            "max_position_embeddings": 32,
            "mask_token_id": 31,
            "eos_token_id": 3,
            "pad_token_id": 1,
            "mm_hidden_size": 16,
            "mm_vision_select_layer": -1,
            "vision_config": vis_cfg.vision_config,
        },
        attn_implementation="eager",
    )
    llm = LladaVLlm(llm_cfg)

    prefix = ConversationItem(
        type="text",
        value={
            "input_ids": torch.tensor([2], dtype=torch.long),
            "attention_mask": torch.ones(1, dtype=torch.long),
            "labels": torch.tensor([-100], dtype=torch.long),
            "loss_weight": torch.zeros(1, dtype=torch.float32),
            "answer_mask": torch.zeros(1, dtype=torch.long),
        },
        role="user",
        meta={},
    )
    suffix = ConversationItem(
        type="text",
        value={
            "input_ids": torch.tensor([4, 31, 31], dtype=torch.long),
            "attention_mask": torch.ones(3, dtype=torch.long),
            "labels": torch.tensor([-100, 5, 6], dtype=torch.long),
            "loss_weight": torch.tensor([0.0, 0.5, 0.5], dtype=torch.float32),
            "answer_mask": torch.tensor([0, 1, 1], dtype=torch.long),
        },
        role="assistant",
        meta={},
    )
    img_item = ConversationItem(
        type="image", value=torch.randn(3, 8, 8), role="user", meta={_OMNI_TOKEN_LEN: vision.image_seq_len}
    )
    conv = [[prefix, img_item, suffix]] if with_image else [[prefix, suffix]]

    vis_post = vision.forward_post(**vision(**vision.forward_pre(conversation_list=conv)))
    enc_post = text_enc.encode_post(**text_enc.encode(**text_enc.encode_pre(conversation_list=conv)))
    batch = {"conversation_list": conv, **vis_post, **enc_post}
    llm_post = llm.forward_post(**llm(**llm.forward_pre(**batch)))
    dec_post = text_enc.decode_post(**text_enc.decode(**text_enc.decode_pre(**{**batch, **llm_post})))

    loss = dec_post["_loss"]
    assert torch.isfinite(loss)
    loss.backward()
    assert text_enc.embed_tokens.weight.grad is not None and text_enc.lm_head.weight.grad is not None
    assert vision.mm_projector[0].weight.grad is not None
    unused_trainable = [n for n, p in vision.named_parameters() if p.requires_grad and p.grad is None]
    assert unused_trainable == [], f"unfrozen vision has unused trainable params under DDP: {unused_trainable}"
    if with_image:
        assert float(vision.mm_projector[0].weight.grad.abs().max()) > 0.0
    else:
        assert float(vision.image_newline.grad.abs().max()) == 0.0


def test_llada_v_vision_preprocessor_normalizes_uint8_tensor():
    """SeedOmni fetch_images produces (3, H, W) uint8 tensors; vision preprocessor must resize & normalize them."""
    from transformers import SiglipImageProcessor

    from veomni.models.seed_omni.modules.llada_v.vision.processing import LladaVVisionPreprocessor

    img_proc = SiglipImageProcessor(size={"height": 28, "width": 28}, image_mean=[0.5] * 3, image_std=[0.5] * 3)
    preproc = LladaVVisionPreprocessor(img_proc, image_seq_len=6)

    raw_uint8 = torch.randint(0, 256, (3, 64, 48), dtype=torch.uint8)
    already_float = torch.randn(3, 28, 28, dtype=torch.float32)
    conv = [
        [
            ConversationItem(type="image", value=raw_uint8, role="user", meta={}),
            ConversationItem(type="image", value=already_float, role="user", meta={}),
        ]
    ]
    preproc.preprocess_conversations(conv, inference=True)
    processed_raw, processed_float = conv[0]
    assert processed_raw.value.dtype == torch.float32
    assert tuple(processed_raw.value.shape) == (3, 28, 28)
    assert processed_raw.meta[_OMNI_TOKEN_LEN] == 6
    assert torch.equal(processed_float.value, already_float)
    assert processed_float.meta[_OMNI_TOKEN_LEN] == 6


def test_llada_v_vision_preprocessor_4d_dummy_and_config_overrides(tmp_path):
    """Verify partial vision_config + config_overrides, 4D batch length, and training dummy injection."""
    import json

    from transformers import SiglipImageProcessor

    from veomni.models.seed_omni.modules.llada_v.vision.processing import LladaVVisionPreprocessor

    (tmp_path / "config.json").write_text(
        json.dumps({"vision_config": {"image_size": 28, "patch_size": 14}}), encoding="utf-8"
    )
    SiglipImageProcessor(size={"height": 28, "width": 28}, image_mean=[0.5] * 3, image_std=[0.5] * 3).save_pretrained(
        tmp_path
    )

    preproc = LladaVVisionPreprocessor.from_pretrained(
        str(tmp_path), config_overrides={"vision_config": {"image_size": 56}}
    )
    assert preproc._image_seq_len == 20  # 4 * (4 + 1) with per-row newline, keeping patch_size=14

    from veomni.models.seed_omni.modules.llada_v.vision.configuration import LladaVVisionConfig
    from veomni.models.seed_omni.modules.llada_v.vision.modeling import _siglip_config

    live_cfg = LladaVVisionConfig.from_pretrained(str(tmp_path))
    live_cfg.update({"vision_config": {"image_size": 56}})
    live_siglip = _siglip_config(live_cfg)
    assert live_siglip.image_size == 56 and live_siglip.patch_size == 14
    live_side = live_siglip.image_size // live_siglip.patch_size
    assert live_side * (live_side + 1) == preproc._image_seq_len

    batch_4d = torch.randn(3, 3, 56, 56, dtype=torch.float32)
    dummy_existing = ConversationItem(type="image", value=torch.zeros(3, 56, 56), role="user", is_dummy=True, meta={})
    conv = [
        [ConversationItem(type="image", value=batch_4d, role="user", meta={}), dummy_existing],
        [ConversationItem(type="text", value="text only", role="user", meta={})],
    ]
    preproc.preprocess_conversations(conv, inference=False)
    assert conv[0][0].meta[_OMNI_TOKEN_LEN] == 60
    assert conv[0][1].meta[_OMNI_TOKEN_LEN] == 0
    assert any(it.type == "image" and it.is_dummy and it.meta[_OMNI_TOKEN_LEN] == 0 for it in conv[1])
