"""Unit tests for the three-module LLaDA-V Omni family (``llada_v_vision`` + ``llada_v_text_encoder`` + ``llada_v_llm``).

The text packing, sample counting, and step-mean declaration are inherited from
``llada_text_encoder`` and covered by
``tests/seed_omni/modules/llada/test_llada_omni_batching.py``. What is specific
to this family is the image handoff across ``llada_v_vision``,
``llada_v_text_encoder``, and ``llada_v_llm``:

* the carrier holds pixels as a ``(C, H, W)`` uint8 tensor while the shared
  transform speaks PIL;
* ``llada_v_vision`` encodes ``pixel_values`` into ``image_embeds`` on the
  carrier — including multi-image samples — or runs a zero tile and emits
  ``_vision_dummy_anchor`` when a micro-batch has no image so FSDP
  forward/backward collectives stay symmetric;
* ``llada_v_llm.forward_pre`` runs after both ``llada_v_vision`` and
  ``llada_v_text_encoder.encode``, concatenates per-sample ``image_embeds``
  along row dim 0, packs ``image_mask`` across mixed batches, and forwards
  ``vision_dummy_anchor`` on image-free batches.
"""

from __future__ import annotations

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.modules.llada_v.llm.accelerated.accelerated import (
    LladaVLlmAccelerated,
)
from veomni.models.seed_omni.modules.llada_v.llm.accelerated.accelerated import (
    TrainingMixin as LlmTrainingMixin,
)
from veomni.models.seed_omni.modules.llada_v.llm.configuration import LladaVLlmConfig
from veomni.models.seed_omni.modules.llada_v.text_encoder.accelerated.accelerated import (
    LladaVTextEncoderAccelerated,
)
from veomni.models.seed_omni.modules.llada_v.text_encoder.configuration import LladaVTextEncoderConfig
from veomni.models.seed_omni.modules.llada_v.text_encoder.processing import _to_pil
from veomni.models.seed_omni.modules.llada_v.vision.accelerated.accelerated import (
    LladaVVisionAccelerated,
)
from veomni.models.seed_omni.modules.llada_v.vision.configuration import LladaVVisionConfig
from veomni.models.seed_omni.modules.llada_v.vision.modeling import LladaVVision
from veomni.models.seed_omni.utils.conversation import ConversationItem


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _text_item(length: int, image_seq_len: int = 0, hidden: int = 8) -> ConversationItem:
    """One processed carrier item, matching what ``LladaVTextEncoderPreprocessor`` emits."""
    value = {
        "input_ids": torch.arange(length),
        "attention_mask": torch.ones(length, dtype=torch.long),
        "labels": torch.full((length,), -100, dtype=torch.long),
        "loss_weight": torch.zeros(length, dtype=torch.float32),
        "answer_mask": torch.zeros(length, dtype=torch.long),
    }
    if image_seq_len:
        value["pixel_values"] = torch.zeros(1, 3, 4, 4, dtype=torch.float32)
        value["image_embeds"] = torch.ones(image_seq_len, hidden, dtype=torch.float32)
        mask = torch.zeros(length, dtype=torch.bool)
        mask[:image_seq_len] = True
        value["image_mask"] = mask
    return ConversationItem(type="text", value=value, role="assistant", meta={})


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


def test_the_carrier_tensor_becomes_the_pil_image_the_transform_reads():
    pil = _to_pil(torch.zeros(3, 5, 7, dtype=torch.uint8))
    assert pil.mode == "RGB"
    assert pil.size == (7, 5)


def test_a_payload_the_transform_already_accepts_passes_through():
    assert _to_pil("some/path.png") == "some/path.png"


def test_the_image_embeds_of_a_micro_batch_are_concatenated_not_stacked():
    llm_mixin = LlmTrainingMixin()
    batch = llm_mixin.forward_pre(
        conversation_list=[[_text_item(6, image_seq_len=4, hidden=8)]],
        inputs_embeds=torch.zeros(1, 6, 8),
    )

    assert batch["image_embeds"].shape == (4, 8)
    assert batch["image_mask"].shape == (1, 6)
    assert bool(batch["image_mask"].any())


def test_a_mixed_batch_keeps_every_sample_s_image_mask():
    llm_mixin = LlmTrainingMixin()
    batch = llm_mixin.forward_pre(
        conversation_list=[[_text_item(6, image_seq_len=4, hidden=8)], [_text_item(5)]],
        inputs_embeds=torch.zeros(1, 11, 8),
    )

    assert batch["image_mask"].shape == (1, 11)
    assert int(batch["image_mask"].sum()) == 4
    assert batch["image_embeds"].shape == (4, 8)


def test_a_batch_without_images_omits_image_keys_and_forwards_dummy_anchor():
    llm_mixin = LlmTrainingMixin()
    anchor = torch.tensor(0.0, requires_grad=True)
    batch = llm_mixin.forward_pre(
        conversation_list=[[_text_item(5)]],
        inputs_embeds=torch.zeros(1, 5, 8),
        _vision_dummy_anchor=anchor,
    )

    assert "image_embeds" not in batch
    assert "image_mask" not in batch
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


def test_vision_module_generate_writes_image_embeds_onto_carrier():
    vision = _toy_vision().eval()
    item = _text_item(10, image_seq_len=0)
    item.value["pixel_values"] = torch.randn(1, 3, 8, 8)
    result = vision.generate(conversation_list=[item])

    assert result["conversation_list"] == [item]
    assert item.value["image_embeds"].shape == (6, 12)


def test_vision_hooks_slice_multi_image_samples_by_per_sample_image_count():
    vision = LladaVVisionAccelerated(_toy_vision_config())
    assert vision.emits_loss is False
    assert LladaVLlmAccelerated.emits_loss is False
    assert LladaVTextEncoderAccelerated.loss_is_step_mean is True

    item_two = _text_item(20, image_seq_len=0)
    item_two.value["pixel_values"] = torch.randn(2, 3, 8, 8)
    item_one = _text_item(10, image_seq_len=0)
    item_one.value["pixel_values"] = torch.randn(1, 3, 8, 8)

    pre = vision.forward_pre(conversation_list=[[item_two], [item_one]])
    assert pre["pixel_values"].shape == (3, 3, 8, 8)

    out = vision(**pre)
    post = vision.forward_post(**out)
    assert post == {}
    assert item_two.value["image_embeds"].shape == (12, 12)
    assert item_one.value["image_embeds"].shape == (6, 12)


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


def _toy_text_encoder_and_llm() -> tuple[LladaVTextEncoderAccelerated, LladaVLlmAccelerated]:
    text_enc = LladaVTextEncoderAccelerated(
        LladaVTextEncoderConfig(
            vocab_size=32,
            hidden_size=12,
            tie_word_embeddings=False,
            pad_token_id=1,
            mask_token_id=31,
            image_seq_len=6,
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
    from ``llada_v_text_encoder.decode`` back through ``llada_v_llm``,
    ``llada_v_text_encoder.encode``, and ``llada_v_vision``."""
    from veomni.models.seed_omni.modules.llada.text_encoder.accelerated import accelerated as llada_te_acc

    monkeypatch.setattr(llada_te_acc, "dllm_mean_global_loss", lambda loss, n, **_kw: loss / max(n, 1))

    vision = LladaVVisionAccelerated(_toy_vision_config())
    text_enc, llm = _toy_text_encoder_and_llm()
    img_len = vision.image_seq_len

    length = img_len + 4
    labels = torch.full((length,), -100, dtype=torch.long)
    labels[-2:] = torch.tensor([5, 6])
    loss_weight = torch.zeros(length, dtype=torch.float32)
    loss_weight[-2:] = 0.5
    answer_mask = torch.zeros(length, dtype=torch.long)
    answer_mask[-2:] = 1
    value = {
        "input_ids": torch.arange(length, dtype=torch.long),
        "attention_mask": torch.ones(length, dtype=torch.long),
        "labels": labels,
        "loss_weight": loss_weight,
        "answer_mask": answer_mask,
    }
    if with_image:
        value["pixel_values"] = torch.randn(1, 3, 8, 8)
        mask = torch.zeros(length, dtype=torch.bool)
        mask[:img_len] = True
        value["image_mask"] = mask
    conv = [[ConversationItem(type="text", value=value, role="assistant", meta={})]]

    text_enc.on_micro_batches_ready([{"conversation_list": conv}])

    # 1. llada_v_vision
    vis_pre = vision.forward_pre(conversation_list=conv)
    vis_out = vision(**vis_pre)
    vis_post = vision.forward_post(**vis_out)

    # 2. llada_v_text_encoder.encode
    enc_pre = text_enc.encode_pre(conversation_list=conv)
    enc_out = text_enc.encode(**enc_pre)
    enc_post = text_enc.encode_post(**enc_out)

    # 3. llada_v_llm
    batch = {"conversation_list": conv, **vis_post, **enc_post}
    llm_pre = llm.forward_pre(**batch)
    llm_out = llm(**llm_pre)

    # 4. llada_v_text_encoder.decode
    dec_pre = text_enc.decode_pre(**batch, **llm_out)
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
