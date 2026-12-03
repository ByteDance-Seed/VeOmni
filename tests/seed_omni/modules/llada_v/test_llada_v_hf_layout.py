"""Running the three-module ``llada_v`` SeedOmni family straight off an upstream HF checkpoint.

A tiny ``llada_v`` checkpoint stands in for the upstream one, alongside a native
``llava_llada`` config/key fixture. The tests check that:

* ``LLADA_V_HF_LAYOUT`` is registered for both ``llada_v`` and ``llava_llada``,
  routes every key onto ``llada_v_vision``, ``llada_text_encoder``, or
  ``llada_v_llm``, and maps keys back symmetrically;
* ``OmniModel.from_pretrained`` reads the HF root directly, synthesizes a
  ``SiglipImageProcessor`` on ``llada_v_vision`` (NOT on ``llada_text_encoder``)
  matching ``vision_config.image_size`` when ``preprocessor_config.json`` is
  absent, and matches offline ``convert_checkpoint``;
* ``save_hf_source_checkpoint`` writes back the source's own keys;
* three-module forward logits match monolithic ``LLaDAVForConditionalGeneration``
  and two-state ``OmniModel.generate`` (``prompt_encode -> diffuse``) runs
  end to end with cleanly separated ``image`` and ``text`` conversation items.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.llada_v.hf_layout import LLADA_V_HF_LAYOUT
from veomni.models.seed_omni.processing_omni import OmniProcessor
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.models.seed_omni.utils.convert_registry import convert_checkpoint
from veomni.models.seed_omni.utils.hf_layout import (
    has_hf_layout,
    read_hf_source,
    resolve_omni_checkpoint_root,
    save_hf_source_checkpoint,
)
from veomni.models.transformers.llada_v.configuration_llada_v import LLaDAVConfig
from veomni.models.transformers.llada_v.modeling_llada_v import LLaDAVForConditionalGeneration


VISION = "llada_v_vision"
TEXT_ENC = "llada_text_encoder"
LLM = "llada_v_llm"

pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _tiny_llada_v_config() -> LLaDAVConfig:
    config = LLaDAVConfig(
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
    config._attn_implementation = "eager"
    return config


def _save_tokenizer(root: Path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast

    vocab = {"<unk>": 0, "<pad>": 1, "<s>": 2, "</s>": 3, "<|mdm_mask|>": 31}
    for i in range(4, 31):
        vocab[f"tok{i}"] = i
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>")),
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
    ).save_pretrained(root)


def _write_llada_v_checkpoint(root: Path) -> tuple[LLaDAVConfig, dict[str, torch.Tensor]]:
    config = _tiny_llada_v_config()
    root.mkdir(parents=True)
    config.save_pretrained(root)
    _save_tokenizer(root)

    torch.manual_seed(0)
    model = LLaDAVForConditionalGeneration(config).to(torch.float32)
    tensors = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, root / "model.safetensors", metadata={"format": "pt"})
    return config, tensors


@pytest.fixture
def hf_root(tmp_path: Path) -> tuple[Path, LLaDAVConfig, dict[str, torch.Tensor]]:
    root = tmp_path / "LLaDA-V-tiny"
    config, tensors = _write_llada_v_checkpoint(root)
    return root, config, tensors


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


def test_llada_v_registers_layout_for_both_converted_and_native_model_types():
    assert has_hf_layout("llada_v")
    assert has_hf_layout("llava_llada")


def test_layout_routes_vision_text_encoder_and_llm_keys_symmetrically():
    layout = LLADA_V_HF_LAYOUT
    vision_key = "model.vision_tower.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight"
    assert layout.route(vision_key) == (VISION, "vision_model.encoder.layers.0.self_attn.q_proj.weight")
    assert layout.route("model.mm_projector.0.weight") == (VISION, "mm_projector.0.weight")
    assert layout.route("model.image_newline") == (VISION, "image_newline")
    assert layout.route("model.embed_tokens.weight") == (TEXT_ENC, "embed_tokens.weight")
    assert layout.route("lm_head.weight") == (TEXT_ENC, "lm_head.weight")
    assert layout.route("model.layers.0.self_attn.q_proj.weight") == (
        LLM,
        "language_model.layers.0.self_attn.q_proj.weight",
    )
    assert layout.route("model.norm.weight") == (LLM, "language_model.norm.weight")

    assert layout.source_key(VISION, "vision_model.encoder.layers.0.self_attn.q_proj.weight") == vision_key
    assert layout.source_key(VISION, "mm_projector.0.weight") == "model.mm_projector.0.weight"
    assert layout.source_key(VISION, "image_newline") == "model.image_newline"
    assert layout.source_key(TEXT_ENC, "embed_tokens.weight") == "model.embed_tokens.weight"
    assert layout.source_key(TEXT_ENC, "lm_head.weight") == "lm_head.weight"
    assert (
        layout.source_key(LLM, "language_model.layers.0.self_attn.q_proj.weight")
        == "model.layers.0.self_attn.q_proj.weight"
    )
    # Vision & embedding keys belong to sibling modules, so `llada_v_llm` must not claim them.
    assert layout.source_key(LLM, "language_model.embed_tokens.weight") is None
    assert layout.source_key(LLM, "language_model.mm_projector.0.weight") is None


def test_native_llava_llada_root_normalizes_view_configs(tmp_path: Path):
    root = tmp_path / "LLaDA-V-native"
    root.mkdir()
    _save_tokenizer(root)
    raw_cfg = {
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
    (root / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
    dummy_weights = {
        f"model.vision_tower.vision_tower.vision_model.encoder.layers.{i}.layer_norm1.weight": torch.zeros(1)
        for i in range(26)
    }
    save_file(dummy_weights, root / "model.safetensors", metadata={"format": "pt"})

    view = resolve_omni_checkpoint_root(root)
    source = read_hf_source(view)
    assert source.model_type == "llava_llada" and source.path == os.path.realpath(root)
    assert set(OmniConfig.from_pretrained(str(root)).module_names) == {VISION, TEXT_ENC, LLM}

    vision_cfg = json.loads(Path(view, VISION, "config.json").read_text(encoding="utf-8"))
    assert vision_cfg["vision_config"]["num_hidden_layers"] == 26
    assert vision_cfg["mm_vision_select_layer"] == -1
    assert (Path(view, VISION, "preprocessor_config.json")).is_file()
    # `llada_text_encoder` is pure text — no image processor config on its folder.
    assert not (Path(view, TEXT_ENC, "preprocessor_config.json")).exists()


def test_omni_model_loads_every_weight_and_synthesizes_matching_image_processor(hf_root):
    root, config, tensors = hf_root
    model = OmniModel.from_pretrained(
        str(root), torch_dtype=torch.float32, device_map="cpu", attn_implementation="eager"
    )
    layout = model.config._hf_source.layout

    compared = set()
    for name, module in model.modules_dict.items():
        for key, value in module.state_dict().items():
            source_key = layout.source_key(name, key)
            assert source_key in tensors, (name, key)
            assert torch.equal(value, tensors[source_key]), (name, key)
            compared.add(source_key)
    assert compared == set(tensors)

    processor = OmniProcessor.from_pretrained(str(root))
    assert set(processor._preprocessors) == {VISION, TEXT_ENC}
    assert processor._preprocessors[VISION]._image_processor.size == {"height": 8, "width": 8}
    assert processor._preprocessors[VISION]._image_seq_len == (8 // 4) * (8 // 4 + 1)

    text_enc = model.modules_dict[TEXT_ENC]
    assert text_enc._tokenizer is not None
    assert getattr(text_enc, "_image_processor", None) is None
    assert model.modules_dict[VISION].image_seq_len == (8 // 4) * (8 // 4 + 1)
    assert "default" in model.config.generation_graphs


def test_offline_convert_and_export_round_trip(hf_root, tmp_path: Path):
    root, _, tensors = hf_root
    split_dir = tmp_path / "split"
    convert_checkpoint(str(root), str(split_dir), attn_implementation="eager")
    assert json.loads((split_dir / "config.json").read_text(encoding="utf-8"))["model_type"] == "omni"
    assert read_hf_source(split_dir) is None

    split = OmniModel.from_pretrained(
        str(split_dir), torch_dtype=torch.float32, device_map="cpu", attn_implementation="eager"
    )
    runtime = OmniModel.from_pretrained(
        str(root), torch_dtype=torch.float32, device_map="cpu", attn_implementation="eager"
    )
    for name in (VISION, TEXT_ENC, LLM):
        expected = runtime.modules_dict[name].state_dict()
        actual = split.modules_dict[name].state_dict()
        assert expected.keys() == actual.keys()
        for key in expected:
            assert torch.equal(expected[key], actual[key]), (name, key)

    vision = runtime.modules_dict[VISION]
    with torch.no_grad():
        vision.mm_projector[0].weight.add_(1.0)
    export_dir = tmp_path / "export"
    save_hf_source_checkpoint(runtime.config._hf_source, {VISION: (vision, None)}, str(export_dir))

    exported = _read_safetensors(export_dir)
    assert set(exported) == set(tensors)
    trained = "model.mm_projector.0.weight"
    assert torch.equal(exported[trained], tensors[trained] + 1.0)
    for key, value in tensors.items():
        if key != trained:
            assert torch.equal(exported[key], value), key


def test_three_module_logits_match_monolithic_model_and_two_state_generate_runs(hf_root):
    root, config, tensors = hf_root
    omni = OmniModel.from_pretrained(
        str(root), torch_dtype=torch.float32, device_map="cpu", attn_implementation="eager"
    ).eval()
    mono = LLaDAVForConditionalGeneration(config)
    mono.config._attn_implementation = "eager"
    mono.load_state_dict(tensors, strict=True)
    mono.eval()

    vision = omni.modules_dict[VISION]
    text_enc = omni.modules_dict[TEXT_ENC]
    llm = omni.modules_dict[LLM]
    img_len = vision.image_seq_len

    torch.manual_seed(7)
    pixels = torch.randn(1, 3, 8, 8)
    input_ids = torch.tensor([[4, 0, 0, 0, 0, 0, 0, 5, 6, 7]], dtype=torch.long)
    image_mask = torch.tensor([[False] + [True] * img_len + [False, False, False]], dtype=torch.bool)
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        mono_logits = mono(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixels,
            image_mask=image_mask,
            use_cache=False,
        ).logits
        img_embeds = vision(pixel_values=pixels)["image_embeds"]
        prefix_embeds = text_enc.encode(input_ids=torch.tensor([[4]], dtype=torch.long))["inputs_embeds"]
        suffix_embeds = text_enc.encode(input_ids=torch.tensor([[5, 6, 7]], dtype=torch.long))["inputs_embeds"]
        merged = torch.cat([prefix_embeds, img_embeds.unsqueeze(0), suffix_embeds], dim=1)
        hidden = llm.forward(inputs_embeds=merged, attention_mask=attention_mask)["hidden_states"]
        split_logits = text_enc._project(hidden)

    torch.testing.assert_close(split_logits, mono_logits, atol=1e-5, rtol=1e-5)

    # Two-state FSM: `prompt_encode` (`llada_v_vision`) -> `diffuse` (`llada_text_encoder -> llada_v_llm`).
    prefix_item = ConversationItem(type="text", value={"input_ids": torch.tensor([4], dtype=torch.long)}, role="user")
    image_item = ConversationItem(type="image", value=pixels.squeeze(0), role="user")
    suffix_item = ConversationItem(
        type="text", value={"input_ids": torch.tensor([5, 6, 7], dtype=torch.long)}, role="user"
    )
    request = {"conversation_list": [prefix_item, image_item, suffix_item]}
    artefacts = omni.generate(
        request=request,
        generation_kwargs={
            "max_new_tokens": 8,
            "gen_length": 4,
            "block_length": 4,
            "diffusion_steps": 2,
        },
    )
    assert isinstance(image_item.value, torch.Tensor)
    assert image_item.value.shape == (img_len, config.hidden_size)
    assert artefacts and artefacts[0]["type"] == "text"
    assert isinstance(artefacts[0]["value"], str)
