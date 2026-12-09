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

"""Unit tests for Qwen4PLEModule (lookup parity, packed boundaries, streaming + rollback, converter)."""

from __future__ import annotations

import torch

from veomni.models.seed_omni.modules.qwen4.carrier import (
    QWEN4_INPUT_IDS,
    QWEN4_PLE_EMBEDS,
    get_infer_state,
    get_training_meta_anchor,
)
from veomni.models.seed_omni.modules.qwen4.ple import Qwen4PLEConfig, Qwen4PLEModule
from veomni.models.seed_omni.utils.conversation import _OMNI_TOKEN_LEN, ConversationItem


def _make_tiny_ple(freeze: bool = False) -> Qwen4PLEModule:
    cfg = Qwen4PLEConfig(
        vocab_size=128,
        hidden_size=32,
        ple_embed_dim=32,
        ple_layer_ids=[2],
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=2,
        eos_token_id=0,
        image_token_id=120,
        video_token_id=121,
        freeze=freeze,
    )
    return Qwen4PLEModule(cfg)


def test_ple_packed_multi_sample_boundary_isolation():
    torch.manual_seed(0)
    ple = _make_tiny_ple()
    s1 = torch.tensor([5, 6, 7, 8, 9], dtype=torch.long)
    s2 = torch.tensor([10, 11, 12, 13], dtype=torch.long)

    # Run individually
    conv1 = [[ConversationItem(type="text", value=torch.zeros(5, 32), role="user", meta={QWEN4_INPUT_IDS: s1})]]
    out1 = ple.forward(**ple.forward_pre(conversation_list=conv1))["ple_embeddings_by_layer"][1]

    conv2 = [[ConversationItem(type="text", value=torch.zeros(4, 32), role="user", meta={QWEN4_INPUT_IDS: s2})]]
    out2 = ple.forward(**ple.forward_pre(conversation_list=conv2))["ple_embeddings_by_layer"][1]

    # Run packed together (with an image span inside sample 1 also tested below)
    conv_packed = [
        [ConversationItem(type="text", value=torch.zeros(5, 32), role="user", meta={QWEN4_INPUT_IDS: s1})],
        [ConversationItem(type="text", value=torch.zeros(4, 32), role="user", meta={QWEN4_INPUT_IDS: s2})],
    ]
    fwd_out = ple.forward(**ple.forward_pre(conversation_list=conv_packed))
    ple.forward_post(**fwd_out)
    packed_out = get_training_meta_anchor(conv_packed)[QWEN4_PLE_EMBEDS][1]

    assert torch.equal(packed_out[:, :5, :], out1)
    assert torch.equal(packed_out[:, 5:, :], out2)


def test_ple_streaming_prefill_decode_and_rollback_exact_parity():
    torch.manual_seed(7)
    ple = _make_tiny_ple()

    # Full prompt [3, 4, 120, 120, 5] (3 text + 2 image tokens) followed by generated tokens [6, 7, 8]
    full_ids = torch.tensor([[3, 4, 120, 120, 5, 6, 7, 8]], dtype=torch.long)
    full_ref = ple.forward(input_ids=full_ids, output_dtype=torch.float32)["ple_embeddings_by_layer"][1]

    # Streaming: prefill (text(2) + image(2) + text(1)), then 2-token speculative [6, 99],
    # rollback 1 (reject 99!), then 2-token speculative [7, 8] (accept both!).
    ple.reset_global_inference_state()
    conv = [
        ConversationItem(
            type="text", value=torch.zeros(2, 32), role="user", meta={QWEN4_INPUT_IDS: torch.tensor([3, 4])}
        ),
        ConversationItem(type="image", value=torch.zeros(2, 32), role="user", meta={_OMNI_TOKEN_LEN: 2}),
        ConversationItem(
            type="text", value=torch.zeros(1, 32), role="user", meta={QWEN4_INPUT_IDS: torch.tensor([5])}
        ),
    ]
    ple.generate(conversation_list=conv)
    state = get_infer_state(conv)
    prefill_ple = state["ple_embeddings_by_layer"][1]
    assert torch.equal(prefill_ple, full_ref[:, :5, :])

    # Speculative verify [6, 99] (draft 99 will be rejected)
    state["pending_token_ids"] = [6, 99]
    ple.generate(conversation_list=conv)
    verify1_ple = state["ple_embeddings_by_layer"][1]
    assert torch.equal(verify1_ple[:, :1, :], full_ref[:, 5:6, :])

    # Rollback 1 token (pop 99)
    state["rollback_tokens"] = 1
    ple.rollback(conversation_list=conv)
    assert ple._token_history == [3, 4, 120, 120, 5, 6]

    # Next verify [7, 8] (both accepted)
    state["rollback_tokens"] = 0
    state["pending_token_ids"] = [7, 8]
    ple.generate(conversation_list=conv)
    verify2_ple = state["ple_embeddings_by_layer"][1]
    assert torch.equal(verify2_ple, full_ref[:, 6:8, :])


def test_ple_freeze_and_checkpoint_converter_and_parallel_plan():
    ple = _make_tiny_ple(freeze=True)
    ple.freeze_model()
    assert all(not p.requires_grad for p in ple.parameters())

    plan = ple.get_parallel_plan()
    assert "ple" in plan.extra_parallel_plan
    assert "ple" in plan.extra_parallel_persistent_modules

    conv = ple._create_checkpoint_tensor_converter(ple)
    row_counts = conv.checkpoint_row_counts()
    assert "ple_embeddings.1.ngram_embedding.shard_0.weight" in row_counts
    assert "ple_embeddings.1.ngram_embedding.shard_1.weight" in row_counts
    logical, padded = row_counts["ple_embeddings.1.ngram_embedding.shard_0.weight"]
    assert padded >= logical
    # Simulate converting an unpadded checkpoint shard and cropping back on export
    raw_shard = torch.randn(logical, 8)
    converted = conv.convert("ple_embeddings.1.ngram_embedding.shard_0.weight", raw_shard)
    assert converted is not None and converted.tensor.shape[0] == padded
    cropped = conv.crop_hf_export_tensor("ple_embeddings.1.ngram_embedding.shard_0.weight", converted.tensor)
    assert torch.equal(cropped, raw_shard)
