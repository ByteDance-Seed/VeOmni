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

"""Lightweight CPU unit tests for monolithic DeepSeek-V4.1 config, model, and converter."""

from __future__ import annotations

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.modules.deepseek_v41.llm import modeling as dsv41_llm_modeling
from veomni.models.seed_omni.modules.deepseek_v41.llm.configuration import shrink_layer_schedule
from veomni.models.transformers.deepseek_v41.checkpoint_tensor_converter import (
    convert_deepseek_v41_fqn_to_index_mapping,
    create_deepseek_v41_checkpoint_tensor_converter,
)
from veomni.models.transformers.deepseek_v41.configuration_deepseek_v41 import DeepseekV41Config
from veomni.models.transformers.deepseek_v41.modeling_deepseek_v41 import (
    DeepseekV41ForCausalLM,
    DeepseekV41Model,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _tiny_v41_config(*, enable_vision: bool = False, enable_engram: bool = False) -> DeepseekV41Config:
    schedule = shrink_layer_schedule(2, n_draft=0)
    schedule.pop("kept_layer_ids", None)
    ops_impl = {
        "attn_implementation": "eager",
        "mhc_implementation": "eager",
        "moe_implementation": "eager",
        "rms_norm_implementation": "eager",
        "gated_mlp_implementation": "eager",
        "linear_implementation": "eager",
        "kv_round_implementation": "none",
        "dsa_indexer_implementation": "eager",
        "dsa_attention_implementation": "eager",
        "cross_entropy_loss_implementation": "eager",
        "rotary_pos_emb_implementation": "eager",
        "rotary_pos_emb_vision_implementation": "eager",
    }
    text_cfg = dict(
        vocab_size=64,
        hidden_size=64,
        num_attention_heads=4,
        head_dim=32,
        qk_rope_head_dim=8,
        q_lora_rank=48,
        o_lora_rank=16,
        o_groups=2,
        sliding_window=6,
        index_n_heads=8,
        index_head_dim=32,
        index_topk=4,
        rms_norm_eps=1e-6,
        hc_mult=4,
        hc_sinkhorn_iters=4,
        candidate_topk_blocks=2,
        candidate_block_size=2,
        max_position_embeddings=128,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        n_shared_experts=1,
        dspark_block_size=0,
        dsa_indexer_loss=True,
        dsa_indexer_loss_coef=0.1,
        weight_quantization=None,
        image_token_id=4,
        ops_implementation=ops_impl,
        **schedule,
    )
    cfg = DeepseekV41Config(
        text_config=text_cfg,
        enable_vision=enable_vision,
        enable_engram=enable_engram,
        ops_implementation=ops_impl,
    )
    cfg._attn_implementation = "eager"
    return cfg


def test_deepseek_v41_config_overrides_and_roundtrip():
    cfg = _tiny_v41_config()
    assert cfg.model_type == "deepseek_v41"
    assert cfg.text_config.num_hidden_layers == 2
    assert cfg.text_config.hidden_size == 64
    assert cfg.enable_vision is False
    assert cfg.enable_engram is False

    rebuilt = DeepseekV41Config.from_dict(cfg.to_dict())
    assert rebuilt.text_config.num_hidden_layers == 2
    assert rebuilt.text_config.vocab_size == 64
    assert rebuilt.text_config.compress_ratios == cfg.text_config.compress_ratios


def test_deepseek_v41_causal_lm_forward_loss_and_return_log_probs():
    torch.manual_seed(0)
    cfg = _tiny_v41_config()
    model = DeepseekV41ForCausalLM(cfg)
    model.eval()

    input_ids = torch.randint(5, 60, (1, 8))
    labels = input_ids.clone()

    out_logits = model(input_ids=input_ids)
    assert out_logits.loss is None
    assert out_logits.logits.shape == (1, 8, cfg.text_config.vocab_size)

    out_loss = model(input_ids=input_ids, labels=labels)
    assert out_loss.loss is not None and torch.isfinite(out_loss.loss)
    out_loss.loss.backward()
    assert model.lm_head.weight.grad is not None

    model.zero_grad(set_to_none=True)
    out_lp = model(input_ids=input_ids, labels=labels, return_log_probs=True)
    assert out_lp.fused_linear_aux is not None
    assert out_lp.fused_linear_aux.log_probs is not None
    assert out_lp.fused_linear_aux.log_probs.shape == (1, 8)
    assert torch.isfinite(out_lp.fused_linear_aux.log_probs).all()


def test_deepseek_v41_model_stamps_unit_stride_slices_for_cann_indexer(monkeypatch: pytest.MonkeyPatch):
    """Both packed-slice and unit-stride ``position_ids`` stamp ``_unit_stride_slices`` for CANN indexer."""
    torch.manual_seed(0)
    cfg = _tiny_v41_config()
    model = DeepseekV41Model(cfg)
    model.eval()

    captured_plans: list[dict] = []
    real_build_plans = dsv41_llm_modeling.build_compression_plans

    def _spy_build_plans(config, position_ids, sequence_slices=None):
        plans = real_build_plans(config, position_ids, sequence_slices=sequence_slices)
        captured_plans.append(plans)
        return plans

    monkeypatch.setattr(dsv41_llm_modeling, "build_compression_plans", _spy_build_plans)

    input_ids = torch.randint(5, 60, (1, 8))
    packed_pos = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]], dtype=torch.long)

    # 1. Explicit ``packed_sequence_slices`` (VeOmni collator un-sharded path).
    with torch.no_grad():
        model(input_ids=input_ids, position_ids=packed_pos.clone(), packed_sequence_slices=[(0, 4), (4, 8)])
    assert captured_plans and captured_plans[-1]
    for plan in captured_plans[-1].values():
        assert getattr(plan.range_starts, "_cann_causal_runs", None) is not None

    # 2. Unit-stride packed ``position_ids`` without ``packed_sequence_slices`` (verl path).
    with torch.no_grad():
        model(input_ids=input_ids, position_ids=packed_pos.clone())
    for plan in captured_plans[-1].values():
        assert getattr(plan.range_starts, "_cann_causal_runs", None) is not None

    # 3. Non-unit-stride ``position_ids`` must NOT attach ``_cann_causal_runs``.
    non_unit_pos = torch.tensor([[0, 2, 4, 6, 0, 1, 2, 3]], dtype=torch.long)
    with torch.no_grad():
        model(input_ids=input_ids, position_ids=non_unit_pos)
    for plan in captured_plans[-1].values():
        assert getattr(plan.range_starts, "_cann_causal_runs", None) is None


def test_deepseek_v41_release_source_converter_keys_and_passthrough():
    cfg = _tiny_v41_config(enable_vision=True, enable_engram=False)

    causal_lm = DeepseekV41ForCausalLM(cfg)
    lm_conv = create_deepseek_v41_checkpoint_tensor_converter(causal_lm)
    assert lm_conv.module_key("embed.weight") == "model.embed_tokens.weight"
    assert lm_conv.module_key("head.weight") == "lm_head.weight"
    assert lm_conv.module_key("norm.weight") == "model.norm.weight"
    assert lm_conv.module_key("vision.patch_embed.weight") == "model.visual.vision.patch_embed.weight"
    # Already-normalized CausalLM keys pass through unchanged.
    assert lm_conv.module_key("model.embed_tokens.weight") == "model.embed_tokens.weight"
    assert lm_conv.module_key("lm_head.weight") == "lm_head.weight"
    emb = torch.randn(4, 4)
    res = lm_conv.convert("embed.weight", emb)
    assert res is not None and res.name == "model.embed_tokens.weight" and torch.equal(res.tensor, emb)

    idx_map = convert_deepseek_v41_fqn_to_index_mapping(
        {"embed.weight": 1, "head.weight": 2, "norm.weight": 3, "vision.patch_embed.weight": 4},
        model=causal_lm,
    )
    assert idx_map == {
        "model.embed_tokens.weight": 1,
        "lm_head.weight": 2,
        "model.norm.weight": 3,
        "model.visual.vision.patch_embed.weight": 4,
    }

    # Bare backbone strips ``model.`` and skips ``head.weight`` / ``lm_head.weight``.
    bare = DeepseekV41Model(cfg)
    bare_conv = create_deepseek_v41_checkpoint_tensor_converter(bare)
    assert bare_conv.module_key("embed.weight") == "embed_tokens.weight"
    assert bare_conv.module_key("head.weight") is None
    assert bare_conv.module_key("lm_head.weight") is None
    assert bare_conv.module_key("model.embed_tokens.weight") == "embed_tokens.weight"
    assert bare_conv.module_key("layers.0.self_attn.q_a_proj.weight") == "layers.0.self_attn.q_a_proj.weight"
