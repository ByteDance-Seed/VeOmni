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
from veomni.checkpoint.row_crop import checkpoint_row_counts
from veomni.models.seed_omni.modules.deepseek_v41.llm import modeling as dsv41_llm_modeling
from veomni.models.seed_omni.modules.deepseek_v41.llm.configuration import shrink_layer_schedule
from veomni.models.transformers.deepseek_v41 import register_deepseek_v41_modeling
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


def _quantized_engram_config(divisor):
    cfg = _tiny_v41_config(enable_vision=False, enable_engram=True)
    cfg.text_config.engram_layer_ids = [0]
    cfg.text_config.engram_head_dim = 32
    cfg.text_config.engram_n_heads = 1
    cfg.ngram_config.layer_ids = [0]
    cfg.ngram_config.vocab_size = 64
    cfg.ngram_config.hash_vocab_size = 8
    cfg.ngram_config.compressed_vocab_size = 64
    cfg.ngram_config.head_dim = 32
    cfg.ngram_config.n_heads = 1
    cfg.ngram_config.max_ngram_size = 2
    cfg.ngram_config.num_embeddings = [11]
    cfg.ngram_config.make_table_rows_divisible_by = divisor
    cfg.ngram_config.weight_quantization = {
        "quant_method": "fp8",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
    }
    return cfg


@pytest.mark.parametrize("model_cls", [DeepseekV41ForCausalLM, DeepseekV41Model])
def test_deepseek_v41_export_crops_engram_without_registration(monkeypatch, model_cls):
    monkeypatch.delattr(model_cls, "_create_checkpoint_tensor_converter", raising=False)
    model = model_cls(_quantized_engram_config(divisor=8))
    conv = create_deepseek_v41_checkpoint_tensor_converter(model)
    table = getattr(model, "model", model).ngram.tables[0]
    assert table.weight.shape[0] == table.weight_scale.shape[0] == 16
    exported = dict(conv.export_weights(model, skip_frozen_engram=False))
    assert exported["layers.0.engram.embed.weight"].shape == table.weight[:11].shape
    assert exported["layers.0.engram.embed.scale"].shape == table.weight_scale[:11].shape


@pytest.mark.parametrize(
    ("architecture", "prefix", "divisor"),
    [
        ("DeepseekV41ForCausalLM", "model.ngram.", 8),
        ("DeepseekV41Model", "ngram.", 8),
        ("DeepseekV41Model", "ngram.", 1),
    ],
)
def test_deepseek_v41_export_weights_hf_save_flag_and_quantized_engram_scales(architecture, prefix, divisor):
    cfg = _quantized_engram_config(divisor)
    model_cls = register_deepseek_v41_modeling(architecture)
    model = model_cls(cfg)
    conv = create_deepseek_v41_checkpoint_tensor_converter(model)
    counts = {f"{prefix}tables.0.weight": (11, 16), f"{prefix}tables.0.weight_scale": (11, 16)}
    assert checkpoint_row_counts(model) == (counts if divisor == 8 else {})
    params = dict(model.named_parameters())
    # Distinct row bytes let us compare both FP8 formats exactly on CPU.
    for name in counts:
        rows = params[name].view(torch.uint8)
        rows.copy_(torch.arange(rows.size(0), dtype=torch.uint8)[:, None])

    # HF saves must keep native normalized FQNs rather than invoking rollout-only export_weights.
    assert conv.use_export_weights_for_hf_save is False

    # Default rollout export skips frozen Engram tables and their scales.
    skipped_keys = {k for k, _ in conv.export_weights(model)}
    assert "layers.0.engram.embed.weight" not in skipped_keys
    assert "layers.0.engram.embed.scale" not in skipped_keys

    # With skip_frozen_engram=False, quantized Engram weight and weight_scale export together.
    exported = dict(conv.export_weights(model, skip_frozen_engram=False))
    for local, released in (("weight", "weight"), ("weight_scale", "scale")):
        param = params[f"{prefix}tables.0.{local}"]
        actual = exported[f"layers.0.engram.embed.{released}"]
        assert actual.shape == (11, param.shape[1])
        assert actual.dtype == param.dtype
        assert torch.equal(actual.view(torch.uint8), param[:11].view(torch.uint8))
        assert conv.crop_hf_export_tensor(f"{prefix}tables.0.{local}", actual) is actual
    other = params[f"{prefix}tables.0.weight"]
    assert conv.crop_hf_export_tensor("norm.weight", other) is other

    # should_quantize filters the n-gram weight and its scale together without dropping one half.
    filtered = dict(
        conv.export_weights(
            model,
            skip_frozen_engram=False,
            should_quantize=lambda name: name != "layers.0.engram.embed.weight",
        )
    )
    assert "layers.0.engram.embed.weight" not in filtered
    assert "layers.0.engram.embed.scale" not in filtered


def test_deepseek_v41_export_weights_quantizes_fp32_directly(monkeypatch):
    from veomni.models.transformers.deepseek_v4 import export_quant

    cfg = _tiny_v41_config(enable_vision=False, enable_engram=False)
    cfg.text_config.quantization_config = {
        "quant_method": "fp8",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    }
    model = DeepseekV41ForCausalLM(cfg).float()
    conv = create_deepseek_v41_checkpoint_tensor_converter(model)

    fp4_dtypes: list[torch.dtype] = []
    fp8_dtypes: list[torch.dtype] = []

    def fake_fp4_act_quant(x, block_size=32, dequant=False):
        fp4_dtypes.append(x.dtype)
        return (
            torch.zeros((x.shape[0], x.shape[1] // 2), dtype=torch.uint8),
            torch.ones((x.shape[0], x.shape[1] // block_size), dtype=torch.float8_e8m0fnu),
        )

    def fake_fp8_weight_quant(x, block_size, scale_fmt, scale_dtype):
        fp8_dtypes.append(x.dtype)
        return (
            torch.zeros_like(x, dtype=torch.float8_e4m3fn),
            torch.ones((x.shape[0] // block_size, x.shape[1] // block_size), dtype=scale_dtype),
        )

    monkeypatch.setattr(export_quant, "fp4_act_quant", fake_fp4_act_quant)
    monkeypatch.setattr(export_quant, "fp8_weight_quant", fake_fp8_weight_quant)

    exported = dict(conv.export_weights(model))
    assert fp4_dtypes and all(d == torch.float32 for d in fp4_dtypes)
    assert fp8_dtypes and all(d == torch.float32 for d in fp8_dtypes)
    assert any(k.endswith(".scale") for k in exported)


def test_deepseek_v41_monolithic_and_seed_omni_inherit_ckpt_quant_defaults():
    from veomni.models.seed_omni.modules.deepseek_v41.llm.configuration import DeepseekV41LlmConfig

    base = _tiny_v41_config(enable_vision=True, enable_engram=False).to_dict()
    base["quantization_config"] = {
        "quant_method": "fp8",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    }
    monolithic = DeepseekV41Config.from_dict(
        base,
        ops_implementation={
            "linear_implementation": "qat",
            "gated_mlp_implementation": "qat",
            "moe_implementation": "qat",
        },
    )
    assert monolithic.text_config.ops_config.linear_implementation.kwargs == {
        "block_size": 32,
        "scale_fmt": "ue8m0",
    }
    assert monolithic.text_config.ops_config.gated_mlp_implementation.kwargs == {
        "block_size": 32,
        "scale_fmt": "ue8m0",
    }
    assert monolithic.text_config.ops_config.moe_implementation.kwargs == {
        "block_size": 32,
        "scale_fmt": "ue8m0",
        "dtype": "fp4",
    }
    # Vision sub-config is unquantized and must not inherit text quantization metadata.
    assert not hasattr(monolithic.vision_config, "_checkpoint_weight_quantization")
    assert monolithic.vision_config.ops_config.linear_implementation == "qat"

    # SeedOmni LLM config preserves checkpoint defaults even when training clears weight_quantization=None.
    text_kwargs = dict(base["text_config"])
    text_kwargs["weight_quantization"] = dict(base["quantization_config"])
    llm_cfg = DeepseekV41LlmConfig(**text_kwargs)
    llm_cfg._apply_composed_overwrites(
        model_config={"weight_quantization": None},
        processor_config=None,
        ops_implementation={"linear_implementation": "qat", "moe_implementation": "qat"},
        base_ops_implementation=None,
    )
    assert llm_cfg.weight_quantization is None
    assert llm_cfg.ops_config.linear_implementation.kwargs == {"block_size": 32, "scale_fmt": "ue8m0"}
    assert llm_cfg.ops_config.moe_implementation.kwargs == {
        "block_size": 32,
        "scale_fmt": "ue8m0",
        "dtype": "fp4",
    }


def test_moe_qat_supports_w4a16_and_independent_act_block_size(monkeypatch):
    from veomni.ops.kernels.moe_experts.standard import qat as moe_qat

    seen: list[tuple[str, int]] = []
    monkeypatch.setattr(
        moe_qat,
        "fp8_fake_quant_act",
        lambda x, *, block_size, scale_fmt: (seen.append(("act", block_size)) or x),
    )
    monkeypatch.setattr(
        moe_qat,
        "fp4_fake_quant_weight",
        lambda w, *, block_size: (seen.append(("w4", block_size)) or w),
    )

    x = torch.randn(4, 128, dtype=torch.bfloat16)
    empty = x.new_empty(0)
    w = torch.randn(2, 64, 128, dtype=torch.bfloat16)

    # W4A16 (act_dtype=None): skip activation fake-quantization completely.
    hq, *_ = moe_qat.quantize_expert_operands(x, empty, empty, w, w, dtype="fp4", block_size=32, act_dtype=None)
    assert hq is x
    assert seen == [("w4", 32), ("w4", 32)]

    # Independent activation block size (1x128 FP8 act x 1x32 FP4 weight).
    seen.clear()
    moe_qat.quantize_expert_operands(x, empty, empty, w, w, dtype="fp4", block_size=32, act_block_size=128)
    assert seen == [("act", 128), ("w4", 32), ("w4", 32)]
