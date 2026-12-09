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

"""Unit tests for Qwen4VisionEncoder and Qwen4TextEncoder SeedOmni modules."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tests.models.compare import eager_ops_config
from veomni.models.configuration_base import as_veomni_config
from veomni.models.seed_omni.modules.qwen4.carrier import (
    OMNI_GRID,
    QWEN4_INPUT_IDS,
    QWEN4_MTP_DETACH_LM_HEAD,
    QWEN4_MTP_HIDDEN,
    get_training_meta_anchor,
)
from veomni.models.seed_omni.modules.qwen4.text_encoder import (
    Qwen4TextEncoder,
    Qwen4TextEncoderConfig,
)
from veomni.models.seed_omni.modules.qwen4.text_encoder.modeling import _build_mtp_shift_labels
from veomni.models.seed_omni.modules.qwen4.vision import (
    Qwen4VisionEncoder,
    Qwen4VisionEncoderConfig,
)
from veomni.models.seed_omni.utils.conversation import _OMNI_TOKEN_LEN, ConversationItem
from veomni.utils.constants import IGNORE_INDEX


def _make_tiny_vision_encoder() -> Qwen4VisionEncoder:
    cfg = Qwen4VisionEncoderConfig(
        vision_config={
            "model_type": "qwen4_moe_vision",
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": 4,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "out_hidden_size": 64,
            "num_position_embeddings": 64,
            "deepstack_visual_indexes": [],
        }
    )
    as_veomni_config(cfg, validate=False)._set_ops_implementation(eager_ops_config())
    model = Qwen4VisionEncoder(cfg)
    model.eval()
    return model


class _TinyTokenizer:
    bos_token = None
    bos_token_id = None
    eos_token = "<|endoftext|>"
    eos_token_id = 0
    pad_token_id = 0

    def convert_tokens_to_ids(self, tok: str) -> int:
        return {"<|im_end|>": 1, "<|endoftext|>": 0}.get(tok, 2)


def _make_tiny_text_encoder(vocab_size: int = 128, hidden_size: int = 64) -> Qwen4TextEncoder:
    cfg = Qwen4TextEncoderConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        tie_word_embeddings=False,
        mtp_loss_weight=0.2,
    )
    as_veomni_config(cfg, validate=False)._set_ops_implementation(eager_ops_config())
    model = Qwen4TextEncoder(cfg)
    model.tokenizer = _TinyTokenizer()
    return model


def test_qwen4_vision_encoder_training_and_inference_parity():
    torch.manual_seed(0)
    enc = _make_tiny_vision_encoder()
    cfg = enc.config.vision_config
    grid = [1, 4, 4]  # 16 patches -> 4 merged tokens
    pixel_row = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size
    pv = torch.randn(16, pixel_row)

    # Training pre -> forward -> post
    train_item = ConversationItem(
        type="image", value=pv.clone(), role="user", meta={OMNI_GRID: grid, _OMNI_TOKEN_LEN: 4}
    )
    conv_train = [[train_item]]
    fwd_kwargs = enc.forward_pre(conversation_list=conv_train)
    fwd_out = enc.forward(**fwd_kwargs)
    enc.forward_post(**fwd_out)
    assert train_item.value.shape == (4, 64)
    assert train_item.meta["grid_thw"].tolist() == grid

    # Inference generate
    infer_item = ConversationItem(
        type="image", value=pv.clone(), role="user", meta={OMNI_GRID: grid, _OMNI_TOKEN_LEN: 4}
    )
    enc.generate(conversation_list=[infer_item])
    assert torch.equal(train_item.value, infer_item.value)


def test_qwen4_text_encoder_preserves_input_ids_and_computes_mtp_loss():
    torch.manual_seed(1)
    enc = _make_tiny_text_encoder(vocab_size=64, hidden_size=32)

    # Sample 1: text(4) + image(2) + text(5) -> total 11 tokens
    # Sample 2: text(5) -> total 5 tokens
    s1_t1 = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    s1_t2 = torch.tensor([5, 6, 7, 8, 9], dtype=torch.long)
    s2_t1 = torch.tensor([10, 11, 12, 13, 14], dtype=torch.long)

    s1_l1 = torch.tensor([IGNORE_INDEX] * 4, dtype=torch.long)
    s1_l2 = torch.tensor([5, 6, 7, 8, 9], dtype=torch.long)
    s2_l1 = torch.tensor([IGNORE_INDEX, 11, 12, 13, 14], dtype=torch.long)

    conv = [
        [
            ConversationItem(type="text", value=s1_t1.clone(), role="user", meta={"labels": s1_l1}),
            ConversationItem(type="image", value=torch.randn(2, 32), role="user", meta={_OMNI_TOKEN_LEN: 2}),
            ConversationItem(type="text", value=s1_t2.clone(), role="assistant", meta={"labels": s1_l2}),
        ],
        [
            ConversationItem(type="text", value=s2_t1.clone(), role="assistant", meta={"labels": s2_l1}),
        ],
    ]

    # 1. encode_pre preserves raw input_ids on QWEN4_INPUT_IDS
    enc_kwargs = enc.encode_pre(conversation_list=conv)
    enc_out = enc.encode(**enc_kwargs)
    enc.encode_post(**enc_out)

    assert torch.equal(conv[0][0].meta[QWEN4_INPUT_IDS], s1_t1)
    assert torch.equal(conv[0][2].meta[QWEN4_INPUT_IDS], s1_t2)
    assert torch.equal(conv[1][0].meta[QWEN4_INPUT_IDS], s2_t1)
    assert conv[0][0].value.shape == (4, 32)

    # 2. Verify shift-by-2 MTP labels respect sample boundaries and media spans
    mtp_labels = _build_mtp_shift_labels(conv)
    # Sample 1 full labels: [-100,-100,-100,-100, -100,-100, 5,6,7,8,9] (len 11)
    # Shifted by 2:         [-100,-100,-100,-100,    5,   6, 7,8,9,-100,-100]
    # Sample 2 full labels: [-100, 11, 12, 13, 14] (len 5)
    # Shifted by 2:         [  12, 13, 14, -100, -100]
    expected_mtp_labels = torch.tensor(
        [
            IGNORE_INDEX,
            IGNORE_INDEX,
            IGNORE_INDEX,
            IGNORE_INDEX,
            5,
            6,
            7,
            8,
            9,
            IGNORE_INDEX,
            IGNORE_INDEX,
            12,
            13,
            14,
            IGNORE_INDEX,
            IGNORE_INDEX,
        ],
        dtype=torch.long,
    )
    assert torch.equal(mtp_labels, expected_mtp_labels)

    # 3. Verify decode_pre -> decode -> decode_post computes both ce_loss and weighted mtp_loss
    mtp_hidden = torch.randn(16, 32, requires_grad=True)
    anchor = get_training_meta_anchor(conv)
    anchor[QWEN4_MTP_HIDDEN] = mtp_hidden
    anchor[QWEN4_MTP_DETACH_LM_HEAD] = True

    dec_kwargs = enc.decode_pre(conversation_list=conv)
    dec_out = enc.decode(**dec_kwargs)
    post = enc.decode_post(**dec_out)

    assert "_loss" in post and isinstance(post["_loss"], dict)
    assert "ce_loss" in post["_loss"] and "mtp_loss" in post["_loss"]

    # Check exact numerical value of mtp_loss vs reference F.cross_entropy * mtp_loss_weight
    valid_mask = expected_mtp_labels != IGNORE_INDEX
    ref_logits = F.linear(mtp_hidden[valid_mask], enc.lm_head.weight.detach())
    ref_mtp_loss = F.cross_entropy(ref_logits.float(), expected_mtp_labels[valid_mask]) * 0.2
    torch.testing.assert_close(post["_loss"]["mtp_loss"], ref_mtp_loss, atol=1e-5, rtol=1e-5)

    # Verify detach_lm_head=True does not backprop mtp_loss into lm_head.weight
    enc.zero_grad()
    post["_loss"]["mtp_loss"].backward()
    assert enc.lm_head.weight.grad is None
    assert mtp_hidden.grad is not None and mtp_hidden.grad.abs().sum() > 0
