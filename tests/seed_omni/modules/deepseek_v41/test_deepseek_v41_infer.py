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

"""Focused inference, decode-cache, CUDAGraph, and DeepInfer tests for DeepSeek-V4.1-Flash."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from veomni.models.seed_omni.graphs.generation_graph import GenerationGraph
from veomni.models.seed_omni.modules.deepseek_v41.checkpoint_tensor_converter import (
    _llm_uses_bf16_gemm_ops,
    quantized_storage_dtype,
)
from veomni.models.seed_omni.modules.deepseek_v41.llm.configuration import DeepseekV41LlmConfig
from veomni.models.seed_omni.modules.deepseek_v41.llm.decode import (
    CUDAGraphDecodeRunner,
    CUDAGraphSpecRunner,
    DeepseekV41DecodeCache,
    decode_backbone_block,
    decode_backbone_step,
)
from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import (
    DeepseekV41AttentionCache,
    DeepseekV41Llm,
)
from veomni.models.seed_omni.modules.deepseek_v41.mtp.configuration import DeepseekV41MtpConfig
from veomni.models.seed_omni.modules.deepseek_v41.mtp.modeling import DeepseekV41Mtp
from veomni.models.seed_omni.modules.deepseek_v41.ngram.configuration import DeepseekV41NgramConfig
from veomni.models.seed_omni.modules.deepseek_v41.ngram.modeling import (
    DeepseekV41Ngram,
    DeepseekV41NgramCache,
    ngram_lookup_step,
)
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.utils.device import IS_CUDA_AVAILABLE, get_device_type


REPO_ROOT = Path(__file__).resolve().parents[4]
INFER_CONFIG_DIR = REPO_ROOT / "configs/seed_omni/DeepSeek/deepseek_v41_flash/infer"

_EAGER_CPU_OPS = {
    "rms_norm_implementation": "eager",
    "mhc_implementation": "eager",
    "dsa_attention_implementation": "eager",
    "dsa_indexer_implementation": "eager",
    "kv_round_implementation": "eager",
    "gated_mlp_implementation": "eager",
    "moe_implementation": "eager",
}


def _tiny_llm_config(**overrides) -> DeepseekV41LlmConfig:
    defaults = dict(
        vocab_size=64,
        hidden_size=128,
        num_hidden_layers=5,
        num_attention_heads=4,
        head_dim=32,
        qk_rope_head_dim=16,
        q_lora_rank=32,
        o_groups=2,
        o_lora_rank=16,
        index_n_heads=2,
        index_head_dim=32,
        index_topk=4,
        candidate_source_layer_id=3,
        candidate_block_size=2,
        candidate_topk_blocks=4,
        sliding_window=4,
        compress_ratios=[0, 2, 2, 1, 1, 0],
        kv_source_layer_ids=[1, 3],
        index_source_layer_ids=[1, 3],
        engram_layer_ids=[1],
        engram_max_ngram_size=3,
        engram_n_heads=2,
        engram_head_dim=8,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        hc_mult=4,
        hc_sinkhorn_iters=4,
        num_nextn_predict_layers=1,
        dspark_target_layer_ids=[3],
        dspark_block_size=2,
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=2,
        dspark_markov_rank=16,
        max_position_embeddings=256,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        ops_implementation=dict(_EAGER_CPU_OPS),
    )
    defaults.update(overrides)
    return DeepseekV41LlmConfig(**defaults)


def _tiny_ngram_config(**overrides) -> DeepseekV41NgramConfig:
    defaults = dict(
        vocab_size=64,
        compressed_vocab_size=32,
        hash_vocab_size=64,
        layer_ids=[1],
        max_ngram_size=3,
        n_heads=2,
        head_dim=8,
        num_embeddings=[512],
        pad_token_id=0,
    )
    defaults.update(overrides)
    return DeepseekV41NgramConfig(**defaults)


class TestInferGraphAndConfigs:
    def test_graph_infer_yaml_loads_and_orders_nodes(self):
        spec = yaml.safe_load((INFER_CONFIG_DIR / "graph_infer.yaml").read_text())
        graph = GenerationGraph(spec)
        assert graph.initial_state == "prompt_encode"
        assert set(graph.state_names) == {"prompt_encode", "text_ar", "done"}

        assert [n.name for n in graph.iter_nodes({})] == [
            "deepseek_v41_vision.generate",
            "deepseek_v41_ngram.generate",
            "deepseek_v41_text_encoder.generate",
            "deepseek_v41_llm.generate",
            "deepseek_v41_mtp.generate",
        ]
        assert graph.state_node_sequence("text_ar") == [
            "deepseek_v41_text_encoder.generate",
            "deepseek_v41_ngram.generate",
            "deepseek_v41_llm.generate",
            "deepseek_v41_mtp.generate",
            "deepseek_v41_text_encoder.draft",
        ]

    @pytest.mark.parametrize("overlay", ["modules_infer_eager.yaml", "modules_infer_fsdp.yaml"])
    def test_infer_yaml_configs_exist_and_parse(self, overlay: str):
        base = yaml.safe_load((INFER_CONFIG_DIR / "base.yaml").read_text())
        assert base["model"]["model_config"]["infer_type"] == "vision_understanding"
        mods = yaml.safe_load((INFER_CONFIG_DIR / overlay).read_text())
        for key in ("deepseek_v41_llm", "deepseek_v41_mtp"):
            assert mods[key]["ops_implementation"]["linear_implementation"] == "deepinfer"
            assert mods[key]["ops_implementation"]["gated_mlp_implementation"] == "deepinfer"
            assert mods[key]["ops_implementation"]["moe_implementation"] == "deepinfer"


class TestNgramDecodeCache:
    def test_incremental_lookup_matches_whole_and_rollback(self):
        torch.manual_seed(0)
        cfg = _tiny_ngram_config()
        ngram = DeepseekV41Ngram(cfg).eval()
        ngram.token_map.copy_(torch.arange(cfg.vocab_size) % cfg.compressed_vocab_size)

        input_ids = torch.randint(1, cfg.vocab_size, (1, 10))
        mask = torch.ones_like(input_ids, dtype=torch.bool)
        mask[0, 3:5] = False  # simulate an image span

        with torch.no_grad():
            whole = ngram(input_ids, token_mask=mask)["ngram_embeds"][0]

            cache = DeepseekV41NgramCache.from_config(cfg)
            parts = []
            parts.append(ngram_lookup_step(ngram, input_ids[:, :6], cache, mask[:, :6])["ngram_embeds"][0])
            snap = cache.snapshot()
            _ = ngram_lookup_step(ngram, torch.tensor([[cfg.vocab_size - 1]]), cache)
            cache.restore(snap)
            for pos in range(6, 10):
                out = ngram_lookup_step(ngram, input_ids[:, pos : pos + 1], cache, mask[:, pos : pos + 1])
                parts.append(out["ngram_embeds"][0])
                assert cache.history.shape[1] <= cfg.max_ngram_size - 1

            inc = torch.cat(parts, dim=1)
        assert torch.equal(whole, inc)


class TestDecodeCacheAndGenerate:
    def test_backbone_decode_step_and_block_rollback_match_prefill(self):
        torch.manual_seed(1)
        cfg = _tiny_llm_config()
        backbone = DeepseekV41Llm(cfg).eval().model
        engram_dim = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads * cfg.engram_head_dim

        seq_len = 10
        hidden = torch.randn(1, seq_len, cfg.hidden_size)
        pos = torch.arange(seq_len).unsqueeze(0)
        ngram = [torch.randn(1, seq_len, 1, engram_dim)]

        with torch.no_grad():
            full_out = backbone(hidden, pos, ngram_embeds=ngram)["hidden_states"]

            # Prefill first 6 tokens, decode remaining 4 one-by-one
            cache_step = DeepseekV41DecodeCache.empty(cfg)
            prefill_h = backbone(hidden[:, :6], pos[:, :6], ngram_embeds=[ngram[0][:, :6]], capture=cache_step.layers)[
                "hidden_states"
            ]
            step_outs = [prefill_h]
            for t in range(6, seq_len):
                h_t = decode_backbone_step(
                    backbone, hidden[:, t : t + 1], t, cache_step, ngram_embeds=[ngram[0][:, t : t + 1]]
                )
                step_outs.append(h_t)
            decoded_step = torch.cat(step_outs, dim=1)
            torch.testing.assert_close(decoded_step, full_out, atol=1e-4, rtol=1e-4)

            # Block decode remaining 4 tokens, roll back to 2 accepted, then decode last 2
            cache_blk = DeepseekV41DecodeCache.empty(cfg)
            backbone(hidden[:, :6], pos[:, :6], ngram_embeds=[ngram[0][:, :6]], capture=cache_blk.layers)
            blk_h, finalize = decode_backbone_block(
                backbone, hidden[:, 6:10], 6, cache_blk, ngram_embeds=[ngram[0][:, 6:10]]
            )
            torch.testing.assert_close(blk_h, full_out[:, 6:10], atol=1e-4, rtol=1e-4)
            finalize(2)
            tail_h, finalize2 = decode_backbone_block(
                backbone, hidden[:, 8:10], 8, cache_blk, ngram_embeds=[ngram[0][:, 8:10]]
            )
            finalize2(2)
            torch.testing.assert_close(tail_h, full_out[:, 8:10], atol=1e-4, rtol=1e-4)

    def test_llm_generate_prefill_and_step_reset_state(self):
        torch.manual_seed(2)
        cfg = _tiny_llm_config()
        llm = DeepseekV41Llm(cfg).eval()
        engram_dim = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads * cfg.engram_head_dim

        prompt_embeds = torch.randn(6, cfg.hidden_size)
        step_embed = torch.randn(1, cfg.hidden_size)
        conv = [ConversationItem(type="text", value=prompt_embeds, role="user")]

        with torch.no_grad():
            res_prefill = llm.generate(conv, ngram_embeds=[torch.randn(1, 6, 1, engram_dim)])
            assert res_prefill["conversation_list"][-1].type == "output"
            assert llm._next_position == 6

            res_prefill["conversation_list"][-1].value = step_embed
            res_prefill["conversation_list"][-1].meta["input_ids"] = torch.tensor([5])
            res_step = llm.generate(res_prefill["conversation_list"], ngram_embeds=[torch.randn(1, 1, 1, engram_dim)])
            assert llm._next_position == 7
            assert res_step["conversation_list"][-1].value.shape == (1, cfg.hidden_size)

            llm.reset_global_inference_state()
            assert llm._decode_cache is None
            assert llm._next_position == 0

    def test_cudagraph_runners_refuse_non_cuda_host(self, monkeypatch):
        import veomni.models.seed_omni.modules.deepseek_v41.llm.decode as decode_mod

        monkeypatch.setattr(decode_mod, "IS_CUDA_AVAILABLE", False)
        with pytest.raises(RuntimeError, match="CUDAGraphDecodeRunner requires an NVIDIA CUDA device"):
            CUDAGraphDecodeRunner(backbone=None)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="CUDAGraphSpecRunner requires an NVIDIA CUDA device"):
            CUDAGraphSpecRunner(backbone=None)

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="CUDA required for CUDAGraph capture/replay")
    def test_cudagraph_decode_and_mtp_spec_match_eager_on_cuda(self):
        torch.manual_seed(3)
        device = torch.device(get_device_type())
        dtype = torch.bfloat16
        cfg = _tiny_llm_config(ops_implementation={"moe_implementation": "fused_triton"})
        backbone = DeepseekV41Llm(cfg).to(device=device, dtype=dtype).eval().model
        engram_dim = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads * cfg.engram_head_dim

        seq_len = 8
        hidden = torch.randn(1, seq_len, cfg.hidden_size, device=device, dtype=dtype)
        pos = torch.arange(seq_len, device=device).unsqueeze(0)
        ng_prefill = [torch.randn(1, seq_len, 1, engram_dim, device=device, dtype=dtype)]

        with torch.inference_mode():
            dcache_e = DeepseekV41DecodeCache.empty(cfg)
            dcache_g = DeepseekV41DecodeCache.empty(cfg)
            h_prefill = backbone(hidden, pos, ngram_embeds=ng_prefill, capture=dcache_e.layers)["hidden_states"]
            backbone(hidden, pos, ngram_embeds=ng_prefill, capture=dcache_g.layers)

            step_h = torch.randn(1, 2, cfg.hidden_size, device=device, dtype=dtype)
            ng_step = [torch.randn(1, 2, 1, engram_dim, device=device, dtype=dtype)]
            eager_blk, _ = decode_backbone_block(backbone, step_h, seq_len, dcache_e, ngram_embeds=ng_step)
            runner = CUDAGraphDecodeRunner(backbone)
            graph_blk, finalize = runner.step_backbone(step_h, seq_len, dcache_g, ngram_embeds=ng_step)
            finalize(1)
            torch.testing.assert_close(graph_blk, eager_blk, atol=1e-2, rtol=1e-2)

            mtp_kwargs = cfg.to_dict()
            mtp_kwargs.pop("model_type", None)
            mtp_kwargs["ops_implementation"] = {"moe_implementation": "fused_triton"}
            mtp_cfg = DeepseekV41MtpConfig(**mtp_kwargs)
            mtp = DeepseekV41Mtp(mtp_cfg).to(device=device, dtype=dtype).eval()
            c_e = [DeepseekV41AttentionCache(sliding_window=mtp_cfg.sliding_window) for _ in mtp.model.mtp]
            c_g = [DeepseekV41AttentionCache(sliding_window=mtp_cfg.sliding_window) for _ in mtp.model.mtp]
            mtp.model.seed_windows([h_prefill] * len(mtp.model.mtp), pos, c_e)
            mtp.model.seed_windows([h_prefill] * len(mtp.model.mtp), pos, c_g)

            spec_in = torch.randn(1, mtp_cfg.dspark_block_size, cfg.hidden_size, device=device, dtype=dtype)
            dspark_main = h_prefill[:, -1:, :]
            eager_spec = mtp.model.forward_spec(spec_in, seq_len - 1, c_e, dspark_main)
            spec_runner = CUDAGraphSpecRunner(mtp.model)
            graph_spec = spec_runner.step_spec(spec_in, seq_len - 1, c_g, dspark_main)
            torch.testing.assert_close(graph_spec, eager_spec, atol=1e-2, rtol=1e-2)


class TestDeepInferStoragePolicy:
    def test_deepinfer_preserves_quantized_storage_and_training_ops_dequantize(self):
        quant_scheme = {"weight_block_size": [32, 32], "scale_fmt": "ue8m0", "dtype": "fp8_e4m3"}
        cfg_infer = _tiny_llm_config(
            weight_quantization=quant_scheme,
            ops_implementation={
                "linear_implementation": "deepinfer",
                "gated_mlp_implementation": "deepinfer",
                "moe_implementation": "deepinfer",
            },
        )
        assert not _llm_uses_bf16_gemm_ops(cfg_infer)
        assert quantized_storage_dtype(cfg_infer) == torch.float8_e4m3fn

        cfg_eager = _tiny_llm_config(
            weight_quantization=quant_scheme,
            ops_implementation={"linear_implementation": "eager"},
        )
        assert _llm_uses_bf16_gemm_ops(cfg_eager)
        assert quantized_storage_dtype(cfg_eager) is None
