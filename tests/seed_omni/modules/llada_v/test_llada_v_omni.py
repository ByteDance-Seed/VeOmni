"""Unit tests for the three-module LLaDA-V Omni family (``llada_v_vision`` + ``llada_text_encoder`` + ``llada_v_llm``).

Clean modality ownership:

* ``llada_v_vision`` owns ALL image preprocessing (``LladaVVisionPreprocessor``)
  and SigLIP + projector encoding — it reads and writes ONLY ``type == "image"``
  items on ``conversation_list`` (or emits ``_vision_dummy_anchor`` when a
  micro-batch has zero images so FSDP collectives stay symmetric);
* ``llada_text_encoder`` (reused verbatim from ``llada``) owns ONLY
  ``type == "text"`` items — zero image awareness;
* ``llada_v_llm`` owns merging ``type == "text"`` embeddings and
  ``type == "image"`` embeddings in conversation order for both training and
  inference.
"""

from __future__ import annotations

import pytest
import torch
from PIL import Image
from transformers import SiglipImageProcessor

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.chat_template import LladaTemplate
from veomni.models.seed_omni.modules.llada.text_encoder.accelerated.accelerated import (
    LladaTextEncoderAccelerated,
)
from veomni.models.seed_omni.modules.llada.text_encoder.configuration import LladaTextEncoderConfig
from veomni.models.seed_omni.modules.llada.text_encoder.processing import LladaTextEncoderPreprocessor
from veomni.models.seed_omni.modules.llada_v.llm.accelerated.accelerated import (
    LladaVLlmAccelerated,
)
from veomni.models.seed_omni.modules.llada_v.llm.accelerated.accelerated import (
    TrainingMixin as LlmTrainingMixin,
)
from veomni.models.seed_omni.modules.llada_v.llm.configuration import LladaVLlmConfig
from veomni.models.seed_omni.modules.llada_v.vision.accelerated.accelerated import (
    LladaVVisionAccelerated,
)
from veomni.models.seed_omni.modules.llada_v.vision.configuration import LladaVVisionConfig
from veomni.models.seed_omni.modules.llada_v.vision.modeling import LladaVVision
from veomni.models.seed_omni.modules.llada_v.vision.processing import LladaVVisionPreprocessor
from veomni.models.seed_omni.utils.conversation import _OMNI_TOKEN_LEN, ConversationItem


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _text_item(length: int, *, hidden: int = 8, with_embeds: bool = False) -> ConversationItem:
    """One processed ``type == "text"`` carrier item (zero image keys)."""
    value: dict[str, torch.Tensor] = {
        "input_ids": torch.arange(length),
        "attention_mask": torch.ones(length, dtype=torch.long),
        "labels": torch.full((length,), -100, dtype=torch.long),
        "loss_weight": torch.zeros(length, dtype=torch.float32),
        "answer_mask": torch.zeros(length, dtype=torch.long),
    }
    if with_embeds:
        value["inputs_embeds"] = torch.ones(length, hidden, dtype=torch.float32)
    return ConversationItem(type="text", value=value, role="user", meta={})


def _image_item(image_seq_len: int = 6, *, hidden: int = 8, as_pixels: bool = False) -> ConversationItem:
    """One ``type == "image"`` carrier item holding pixels or projected embeddings."""
    val = torch.randn(3, 8, 8) if as_pixels else torch.full((image_seq_len, hidden), 2.0, dtype=torch.float32)
    return ConversationItem(type="image", value=val, role="user", meta={_OMNI_TOKEN_LEN: image_seq_len})


def _toy_vision_config() -> LladaVVisionConfig:
    return LladaVVisionConfig(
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


def _toy_vision() -> LladaVVision:
    return LladaVVision(_toy_vision_config())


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
        "<|mdm_mask|>": 31,
        "user": 7,
        "assistant": 8,
        "\n": 9,
        "Describe": 10,
        "cat": 11,
    }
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


@pytest.mark.parametrize("vision_first", [True, False])
def test_vision_and_text_preprocessors_only_touch_their_own_modality_and_are_order_independent(vision_first: bool):
    img_proc = SiglipImageProcessor(size={"height": 8, "width": 8}, image_mean=[0.5] * 3, image_std=[0.5] * 3)
    vis_prep = LladaVVisionPreprocessor(img_proc, image_seq_len=6)
    tok = _tiny_tokenizer()
    txt_prep = LladaTextEncoderPreprocessor(
        LladaTemplate(tok),
        mask_token_id=31,
        max_seq_len=128,
        mask_seed=7,
    )

    pil = Image.new("RGB", (8, 8), color=(128, 64, 32))
    sample = [
        ConversationItem(type="image", value=pil, role="user", meta={}),
        ConversationItem(type="text", value="Describe", role="user", meta={}),
        ConversationItem(type="text", value="cat", role="assistant", meta={}),
    ]
    conv = [sample]
    if vision_first:
        vis_prep.preprocess_conversations(conv, inference=False)
        txt_prep.preprocess_conversations(conv, inference=False)
    else:
        txt_prep.preprocess_conversations(conv, inference=False)
        vis_prep.preprocess_conversations(conv, inference=False)

    types = [it.type for it in conv[0]]
    # Text header precedes the image, then text suffix + assistant turn follows it.
    assert types == ["text", "image", "text"]
    img_item = conv[0][1]
    assert isinstance(img_item.value, torch.Tensor)
    assert img_item.value.shape == (3, 8, 8)
    assert img_item.meta[_OMNI_TOKEN_LEN] == 6
    for txt_item in (conv[0][0], conv[0][2]):
        assert isinstance(txt_item.value, dict) and "input_ids" in txt_item.value
        assert "pixel_values" not in txt_item.value
        assert "image_mask" not in txt_item.value


def test_llm_merges_text_and_image_items_in_conversation_order():
    llm_mixin = LlmTrainingMixin()
    conv = [
        [
            _text_item(2, hidden=8, with_embeds=True),
            _image_item(4, hidden=8),
            _text_item(3, hidden=8, with_embeds=True),
        ]
    ]
    batch = llm_mixin.forward_pre(conversation_list=conv)

    assert batch["inputs_embeds"].shape == (1, 9, 8)
    # Text rows are 1.0, image rows are 2.0 at positions [2:6].
    assert torch.all(batch["inputs_embeds"][0, :2] == 1.0)
    assert torch.all(batch["inputs_embeds"][0, 2:6] == 2.0)
    assert torch.all(batch["inputs_embeds"][0, 6:] == 1.0)
    assert batch["position_ids"].tolist() == [[0, 1, 2, 3, 4, 5, 6, 7, 8]]


def test_llm_packs_mixed_multimodal_and_text_only_samples():
    llm_mixin = LlmTrainingMixin()
    conv = [
        [_text_item(2, hidden=8, with_embeds=True), _image_item(4, hidden=8)],
        [_text_item(5, hidden=8, with_embeds=True)],
    ]
    batch = llm_mixin.forward_pre(conversation_list=conv)

    assert batch["inputs_embeds"].shape == (1, 11, 8)
    assert batch["cu_seq_lens_q"].tolist() == [0, 6, 11]


def test_llm_forwards_dummy_anchor_when_no_image_items_present():
    llm_mixin = LlmTrainingMixin()
    anchor = torch.tensor(0.0, requires_grad=True)
    batch = llm_mixin.forward_pre(
        conversation_list=[[_text_item(5, hidden=8, with_embeds=True)]],
        _vision_dummy_anchor=anchor,
    )

    assert batch["inputs_embeds"].shape == (1, 5, 8)
    assert batch["vision_dummy_anchor"] is anchor


def test_vision_module_forward_and_dummy_tile():
    vision = _toy_vision()
    assert vision.config._attn_implementation == "sdpa"
    assert vision.image_seq_len == 6

    out = vision(pixel_values=torch.randn(2, 3, 8, 8))
    assert out["image_embeds"].shape == (12, 12)

    dummy_out = vision(pixel_values=None)
    assert dummy_out["image_embeds"].shape == (6, 12)
    assert float(dummy_out["image_embeds"].detach().abs().max()) == 0.0
    assert dummy_out["image_embeds"].requires_grad


def test_vision_module_generate_only_touches_image_items():
    vision = _toy_vision().eval()
    txt = _text_item(4)
    img = _image_item(6, as_pixels=True)
    result = vision.generate(conversation_list=[[txt, img]])

    assert result["conversation_list"] == [[txt, img]]
    assert isinstance(img.value, torch.Tensor) and img.value.shape == (6, 12)
    assert "image_embeds" not in txt.value


def test_vision_hooks_encode_multiple_image_items_independently_of_text_items():
    vision = LladaVVisionAccelerated(_toy_vision_config())
    assert vision.emits_loss is False
    assert LladaVLlmAccelerated.emits_loss is False
    assert LladaTextEncoderAccelerated.loss_is_step_mean is True

    img_a = _image_item(6, as_pixels=True)
    img_b = _image_item(6, as_pixels=True)
    img_c = _image_item(6, as_pixels=True)
    conv = [
        [img_a, _text_item(4), img_b],
        [_text_item(3), img_c],
    ]

    pre = vision.forward_pre(conversation_list=conv)
    assert pre["pixel_values"].shape == (3, 3, 8, 8)

    out = vision(**pre)
    post = vision.forward_post(**out)
    assert post == {}
    assert img_a.value.shape == (6, 12)
    assert img_b.value.shape == (6, 12)
    assert img_c.value.shape == (6, 12)


def test_vision_meta_init_initializes_projector_and_zeroes_newline():
    with torch.device("meta"):
        vision = _toy_vision()
    vision.to_empty(device="cpu")
    with torch.no_grad():
        for p in vision.parameters():
            p.fill_(float("nan"))
    vision.init_weights()

    for name, p in vision.named_parameters():
        assert torch.isfinite(p).all(), f"uninitialized parameter after meta init_weights: {name}"
    assert float(vision.image_newline.detach().abs().max()) == 0.0
    assert float(vision.mm_projector[0].bias.detach().abs().max()) == 0.0
    assert float(vision.mm_projector[2].bias.detach().abs().max()) == 0.0


def test_vision_validate_checkpoint_missing_parameters():
    vision = _toy_vision()
    vision._validate_checkpoint_missing_parameters(set())
    vision._validate_checkpoint_missing_parameters({"mm_projector.0.lora_A.weight"})
    with pytest.raises(ValueError, match="image_newline"):
        vision._validate_checkpoint_missing_parameters({"image_newline"})


def _toy_text_encoder_and_llm() -> tuple[LladaTextEncoderAccelerated, LladaVLlmAccelerated]:
    text_enc = LladaTextEncoderAccelerated(
        LladaTextEncoderConfig(
            vocab_size=32,
            hidden_size=12,
            tie_word_embeddings=False,
            pad_token_id=1,
            mask_token_id=31,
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
            "vision_config": _toy_vision_config().vision_config,
        },
        attn_implementation="eager",
    )
    llm = LladaVLlmAccelerated(llm_cfg)
    return text_enc, llm


@pytest.mark.parametrize("with_image", [True, False])
def test_three_module_training_forward_backward_reaches_vision_and_text_parameters(with_image: bool, monkeypatch):
    """Both image-bearing and image-free micro-batches propagate finite gradients
    from ``llada_text_encoder.decode`` back through ``llada_v_llm``,
    ``llada_text_encoder.encode``, and ``llada_v_vision``."""
    from veomni.models.seed_omni.modules.llada.text_encoder.accelerated import accelerated as llada_te_acc

    monkeypatch.setattr(llada_te_acc, "dllm_mean_global_loss", lambda loss, n, **_kw: loss / max(n, 1))

    vision = LladaVVisionAccelerated(_toy_vision_config())
    text_enc, llm = _toy_text_encoder_and_llm()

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
    sample = [prefix, _image_item(vision.image_seq_len, as_pixels=True), suffix] if with_image else [prefix, suffix]
    conv = [sample]

    text_enc.on_micro_batches_ready([{"conversation_list": conv}])

    # 1. llada_v_vision
    vis_pre = vision.forward_pre(conversation_list=conv)
    vis_out = vision(**vis_pre)
    vis_post = vision.forward_post(**vis_out)

    # 2. llada_text_encoder.encode
    enc_pre = text_enc.encode_pre(conversation_list=conv)
    enc_out = text_enc.encode(**enc_pre)
    enc_post = text_enc.encode_post(**enc_out)

    # 3. llada_v_llm (merges text + image embeddings and emits merged labels/loss_weight)
    batch = {"conversation_list": conv, **vis_post, **enc_post}
    llm_pre = llm.forward_pre(**batch)
    llm_out = llm(**llm_pre)
    llm_post = llm.forward_post(**llm_out)

    # 4. llada_text_encoder.decode
    dec_pre = text_enc.decode_pre(**{**batch, **llm_post})
    dec_out = text_enc.decode(**dec_pre)
    dec_post = text_enc.decode_post(**dec_out)

    loss = dec_post["_loss"]
    assert torch.isfinite(loss)
    loss.backward()

    assert text_enc.embed_tokens.weight.grad is not None
    assert text_enc.lm_head.weight.grad is not None
    assert vision.image_newline.grad is not None
    assert vision.mm_projector[0].weight.grad is not None
    assert torch.isfinite(vision.image_newline.grad).all()
    assert torch.isfinite(vision.mm_projector[0].weight.grad).all()
    if with_image:
        assert float(vision.mm_projector[0].weight.grad.abs().max()) > 0.0
    else:
        assert float(vision.image_newline.grad.abs().max()) == 0.0
