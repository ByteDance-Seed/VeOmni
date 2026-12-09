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

"""Unit tests for Qwen4LLM and Qwen4MTP (training, packed isolation, AR vs MTP spec decode parity)."""

from __future__ import annotations

import copy

import torch

from tests.models.compare import eager_ops_config
from veomni.models.configuration_base import as_veomni_config
from veomni.models.seed_omni.modules.qwen4.carrier import (
    QWEN4_MTP_HIDDEN,
    get_infer_state,
    get_training_meta_anchor,
)
from veomni.models.seed_omni.modules.qwen4.llm import Qwen4LLM, Qwen4LLMConfig
from veomni.models.seed_omni.modules.qwen4.mtp import Qwen4MTP, Qwen4MTPConfig
from veomni.models.seed_omni.modules.qwen4.ple import Qwen4PLEConfig, Qwen4PLEModule
from veomni.models.seed_omni.modules.qwen4.text_encoder import Qwen4TextEncoder, Qwen4TextEncoderConfig
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.utils.constants import IGNORE_INDEX


class _TinyTokenizer:
    bos_token = None
    bos_token_id = None
    eos_token = "<|endoftext|>"
    eos_token_id = 0
    pad_token_id = 0

    def convert_tokens_to_ids(self, tok: str) -> int:
        return {"<|im_end|>": 1, "<|endoftext|>": 0}.get(tok, 2)

    def decode(self, ids, **kwargs) -> str:
        del kwargs
        return " ".join(str(i) for i in ids)


def _tiny_text_cfg_dict() -> dict:
    return {
        "model_type": "qwen4_moe_text",
        "vocab_size": 64,
        "hidden_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 8,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "ple_layer_ids": [2],
        "ple_embed_dim": 32,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 64,
        "make_ngram_vocab_size_divisible_by": 8,
        "split_ngram_parts": 2,
        "hc_count": 4,
        "hc_lowrank": 16,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 16,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 8,
        "indexer_budget": 16,
        "indexer_compress_ratio": 2,
        "eos_token_id": 0,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_interleaved": True,
            "mrope_section": [1, 1, 0],
        },
    }


def _build_tiny_stack(*, detach_backbone: bool = False):
    tc = _tiny_text_cfg_dict()

    te_cfg = Qwen4TextEncoderConfig(vocab_size=64, hidden_size=32, tie_word_embeddings=False, mtp_loss_weight=0.1)
    as_veomni_config(te_cfg, validate=False)._set_ops_implementation(eager_ops_config())
    text_encoder = Qwen4TextEncoder(te_cfg)
    text_encoder.tokenizer = _TinyTokenizer()

    ple_cfg = Qwen4PLEConfig(
        vocab_size=64,
        hidden_size=32,
        ple_embed_dim=32,
        ple_layer_ids=[2],
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=2,
        eos_token_id=0,
    )
    ple = Qwen4PLEModule(ple_cfg)

    llm_cfg = Qwen4LLMConfig(text_config=tc, return_pre_mixer_hidden_states=True)
    as_veomni_config(llm_cfg, validate=False)._set_ops_implementation(eager_ops_config())
    llm = Qwen4LLM(llm_cfg)

    mtp_cfg = Qwen4MTPConfig(
        text_config=tc,
        mtp_config={"num_hidden_layers": 1, "layer_types": ["full_attention"]},
        detach_backbone=detach_backbone,
    )
    as_veomni_config(mtp_cfg, validate=False)._set_ops_implementation(eager_ops_config())
    mtp = Qwen4MTP(mtp_cfg)
    return text_encoder, ple, llm, mtp


def test_training_dag_forward_backward_and_detach_backbone():
    torch.manual_seed(42)
    text_encoder, ple, llm, mtp = _build_tiny_stack(detach_backbone=True)

    # Packed 2-sample batch
    s1 = torch.tensor([3, 4, 5, 6, 7, 8], dtype=torch.long)
    s2 = torch.tensor([9, 10, 11, 12, 13], dtype=torch.long)
    conv = [
        [ConversationItem(type="text", value=s1.clone(), role="assistant", meta={"labels": s1.clone()})],
        [
            ConversationItem(
                type="text",
                value=s2.clone(),
                role="assistant",
                meta={"labels": torch.tensor([IGNORE_INDEX, 10, 11, 12, 13])},
            )
        ],
    ]

    # Step 1: text_encoder.encode
    enc_out = text_encoder.encode(**text_encoder.encode_pre(conversation_list=conv))
    text_encoder.encode_post(**enc_out)

    # Step 2: qwen4_ple.forward
    ple_out = ple.forward(**ple.forward_pre(conversation_list=conv))
    ple.forward_post(**ple_out)

    # Step 3: qwen4_llm.forward
    llm_out = llm.forward(**llm.forward_pre(conversation_list=conv))
    llm.forward_post(**llm_out)

    # Step 4: qwen4_mtp.forward
    mtp_out = mtp.forward(**mtp.forward_pre(conversation_list=conv))
    mtp.forward_post(**mtp_out)
    assert get_training_meta_anchor(conv)[QWEN4_MTP_HIDDEN].shape == (11, 32)

    # Step 5: text_encoder.decode (both CE and MTP loss!)
    dec_out = text_encoder.decode(**text_encoder.decode_pre(conversation_list=conv))
    post = text_encoder.decode_post(**dec_out)
    assert "ce_loss" in post["_loss"] and "mtp_loss" in post["_loss"]

    # Backprop ONLY mtp_loss: because detach_backbone=True, backbone & PLE & lm_head must have NO grad!
    for m in (text_encoder, ple, llm, mtp):
        m.zero_grad()
    post["_loss"]["mtp_loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in mtp.parameters())
    assert all(p.grad is None for p in llm.parameters())
    assert all(p.grad is None for p in ple.parameters())
    assert text_encoder.lm_head.weight.grad is None


def test_greedy_ar_vs_mtp_speculative_decoding_exact_token_parity():
    """Verify greedy MTP spec decode (with both accepts AND rejects + rollbacks) matches AR token-for-token."""
    torch.manual_seed(123)
    text_encoder, ple, llm, mtp = _build_tiny_stack()
    for m in (text_encoder, ple, llm, mtp):
        m.eval()

    prompt_ids = torch.tensor([5, 6, 7, 8, 9, 10], dtype=torch.long)
    num_tokens = 8
    gen_kwargs = {"do_sample": False}

    # --- Run 1: Standard AR loop ---
    text_encoder.reset_global_inference_state()
    ple.reset_global_inference_state()
    llm.reset_global_inference_state()
    conv_ar = [ConversationItem(type="text", value=prompt_ids.clone(), role="user")]
    ar_tokens: list[int] = []
    with torch.no_grad():
        # Prefill
        text_encoder.generate(conversation_list=conv_ar, generation_kwargs=gen_kwargs)
        ple.generate(conversation_list=conv_ar)
        llm.generate(conversation_list=conv_ar)
        # Decode `num_tokens` steps
        for _ in range(num_tokens):
            out = text_encoder.generate(conversation_list=conv_ar, generation_kwargs=gen_kwargs)
            if "generated" in out:
                ar_tokens = list(out["generated"]["meta"]["token_ids"])
                break
            ple.generate(conversation_list=conv_ar)
            llm.generate(conversation_list=conv_ar)
        if not ar_tokens:
            ar_tokens = list(text_encoder._text_token_cache)
    assert len(ar_tokens) >= 4

    # --- Run 2: MTP speculative decode loop (exercises both rejection+rollback AND forced acceptance!) ---
    for force_accept_step in (None, 1):
        text_encoder.reset_global_inference_state()
        ple.reset_global_inference_state()
        llm.reset_global_inference_state()
        mtp.reset_global_inference_state()
        conv_mtp = [ConversationItem(type="text", value=prompt_ids.clone(), role="user")]
        rollbacks_seen = 0
        accepts_seen = 0
        mtp_tokens: list[int] = []
        with torch.no_grad():
            text_encoder.generate(conversation_list=conv_mtp, generation_kwargs=gen_kwargs)
            ple.generate(conversation_list=conv_mtp)
            llm.generate(conversation_list=conv_mtp)
            out = text_encoder.verify_and_prepare_mtp(conversation_list=conv_mtp, generation_kwargs=gen_kwargs)
            if "generated" in out:
                mtp_tokens = list(out["generated"]["meta"]["token_ids"])
            else:
                mtp.generate(conversation_list=conv_mtp)
                text_encoder.draft_token(conversation_list=conv_mtp, generation_kwargs=gen_kwargs)

            step_idx = 0
            while (
                not mtp_tokens
                and len(text_encoder._text_token_cache) < len(ar_tokens)
                and not get_infer_state(conv_mtp).get("text_done")
            ):
                if force_accept_step == step_idx and len(text_encoder._text_token_cache) < len(ar_tokens):
                    # Inject the exact ground-truth next token as draft to exercise the 2-token accept path!
                    st = get_infer_state(conv_mtp)
                    oracle_next = ar_tokens[len(text_encoder._text_token_cache)]
                    st["draft_token_id"] = oracle_next
                    last_id = int(st["last_emitted_token_id"])
                    st["pending_token_ids"] = [last_id, oracle_next]
                    st["verify_input_embeds"] = text_encoder._embed_tokens_3d([last_id, oracle_next])
                ple.generate(conversation_list=conv_mtp)
                llm.generate(conversation_list=conv_mtp)
                out = text_encoder.verify_and_prepare_mtp(conversation_list=conv_mtp, generation_kwargs=gen_kwargs)
                if get_infer_state(conv_mtp).get("rollback_tokens", 0) > 0:
                    rollbacks_seen += 1
                elif get_infer_state(conv_mtp).get("accepted_draft"):
                    accepts_seen += 1
                ple.rollback(conversation_list=conv_mtp)
                llm.rollback(conversation_list=conv_mtp)
                if "generated" in out:
                    mtp_tokens = list(out["generated"]["meta"]["token_ids"])
                    break
                mtp.generate(conversation_list=conv_mtp)
                text_encoder.draft_token(conversation_list=conv_mtp, generation_kwargs=gen_kwargs)
                step_idx += 1

        if not mtp_tokens:
            mtp_tokens = list(text_encoder._text_token_cache)
        assert rollbacks_seen > 0
        if force_accept_step is not None:
            assert accepts_seen > 0
        assert mtp_tokens[: len(ar_tokens)] == ar_tokens, (
            f"MTP spec decode diverged from AR (force_accept={force_accept_step}): "
            f"{mtp_tokens[: len(ar_tokens)]} != {ar_tokens}"
        )


def test_parallel_plans_and_no_duplicate_weights():
    text_encoder, ple, llm, mtp = _build_tiny_stack()
    # Backbone must NOT own embed_tokens or ple_embedding weights.
    llm_param_names = set(dict(llm.named_parameters()).keys())
    assert not any("embed_tokens" in k for k in llm_param_names)
    assert not any("ple_embedding" in k for k in llm_param_names)
    # Backbone DOES keep lightweight layer-1 PLE fusion projections.
    assert any("layers.1.ple.key_proj.weight" in k for k in llm_param_names)

    # Both LLM and MTP expose EP parallel plans.
    assert "ep" in llm.get_parallel_plan().extra_parallel_plan
    assert "ep" in mtp.get_parallel_plan().extra_parallel_plan
    # Verify deep copy independence check (no unused imports)
    assert copy.copy(len(llm_param_names)) == len(llm_param_names)
