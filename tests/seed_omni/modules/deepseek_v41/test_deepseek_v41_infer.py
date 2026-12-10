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

"""Focused inference, decode-cache, and DeepInfer tests for DeepSeek-V4.1-Flash."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from veomni.models.seed_omni.graphs.generation_graph import FSM_SIGNAL_KEY, GenerationGraph
from veomni.models.seed_omni.modules.deepseek_v41.checkpoint_tensor_converter import (
    _llm_uses_bf16_gemm_ops,
    quantized_storage_dtype,
)
from veomni.models.seed_omni.modules.deepseek_v41.llm.configuration import DeepseekV41LlmConfig
from veomni.models.seed_omni.modules.deepseek_v41.llm.decode import (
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
        for mod_name, mod_cfg in mods.items():
            fsdp_cfg = mod_cfg.get("accelerator", {}).get("fsdp_config", {})
            if fsdp_cfg.get("extra_parallel_only"):
                assert not fsdp_cfg.get("offload", False), f"{mod_name}: offload conflicts with extra_parallel_only"
                assert not mod_cfg.get("model_config", {}).get("cpu_offload", False), (
                    f"{mod_name}: cpu_offload conflicts with extra_parallel_only"
                )
                assert fsdp_cfg.get("mixed_precision", {}).get("enable") is False, (
                    f"{mod_name}: mixed_precision.enable must be False with extra_parallel_only"
                )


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

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="CUDA required for fused Triton decode and MTP spec path")
    def test_cuda_decode_block_and_mtp_spec_match_prefill(self):
        torch.manual_seed(3)
        device = torch.device(get_device_type())
        dtype = torch.bfloat16
        cfg = _tiny_llm_config(ops_implementation={"moe_implementation": "fused_triton"})
        backbone = DeepseekV41Llm(cfg).to(device=device, dtype=dtype).eval().model
        engram_dim = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads * cfg.engram_head_dim

        prefill_len = 8
        total_len = 11
        hidden = torch.randn(1, total_len, cfg.hidden_size, device=device, dtype=dtype)
        pos = torch.arange(total_len, device=device).unsqueeze(0)
        ng_all = [torch.randn(1, total_len, 1, engram_dim, device=device, dtype=dtype)]

        with torch.inference_mode():
            full_out = backbone(hidden, pos, ngram_embeds=ng_all)["hidden_states"]

            dcache = DeepseekV41DecodeCache.empty(cfg)
            h_prefill = backbone(
                hidden[:, :prefill_len],
                pos[:, :prefill_len],
                ngram_embeds=[ng_all[0][:, :prefill_len]],
                capture=dcache.layers,
            )["hidden_states"]

            # Block decode positions 8..9, roll back to 1 accepted (pos 8), then decode 9..10 (accept 2).
            blk1, fin1 = decode_backbone_block(
                backbone,
                hidden[:, prefill_len : prefill_len + 2],
                prefill_len,
                dcache,
                ngram_embeds=[ng_all[0][:, prefill_len : prefill_len + 2]],
            )
            torch.testing.assert_close(blk1, full_out[:, prefill_len : prefill_len + 2], atol=5e-2, rtol=5e-2)
            fin1(1)

            blk2, fin2 = decode_backbone_block(
                backbone,
                hidden[:, prefill_len + 1 : total_len],
                prefill_len + 1,
                dcache,
                ngram_embeds=[ng_all[0][:, prefill_len + 1 : total_len]],
            )
            fin2(2)
            torch.testing.assert_close(blk2, full_out[:, prefill_len + 1 : total_len], atol=5e-2, rtol=5e-2)

            mtp_kwargs = cfg.to_dict()
            mtp_kwargs.pop("model_type", None)
            mtp_kwargs["ops_implementation"] = {"moe_implementation": "fused_triton"}
            mtp_cfg = DeepseekV41MtpConfig(**mtp_kwargs)
            mtp = DeepseekV41Mtp(mtp_cfg).to(device=device, dtype=dtype).eval()
            dspark_caches = [DeepseekV41AttentionCache(sliding_window=mtp_cfg.sliding_window) for _ in mtp.model.mtp]
            mtp.model.seed_windows([h_prefill] * len(mtp.model.mtp), pos[:, :prefill_len], dspark_caches)
            base_window_ends = [c._window_end for c in dspark_caches]

            spec_in = torch.randn(1, mtp_cfg.dspark_block_size, cfg.hidden_size, device=device, dtype=dtype)
            dspark_main = h_prefill[:, -1:, :]
            for step_idx in range(2):
                spec_out = mtp.model.forward_spec(spec_in, prefill_len - 1 + step_idx, dspark_caches, dspark_main)
                assert spec_out.shape == spec_in.shape
                assert torch.isfinite(spec_out).all()
                for c, base_end in zip(dspark_caches, base_window_ends):
                    assert c._window_end == base_end + step_idx + 1

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="CUDA required for Triton sparse-MQA decode rollback test")
    def test_cuda_decode_block_triton_sparse_mqa_head_dim_64(self, monkeypatch):
        from veomni.models.seed_omni.modules.deepseek_v41.llm import modeling as llm_modeling
        from veomni.ops.kernels.linear.shared.deepinfer import has_triton

        if not has_triton():
            pytest.skip("Triton required for _triton_sparse_mqa_fwd_kernel")

        torch.manual_seed(4)
        device = torch.device(get_device_type())
        dtype = torch.bfloat16
        # head_dim=64 exercises dense_sparse_attn's Triton fast path (head_dim in {64, 128, 256, 512}).
        cfg = _tiny_llm_config(
            hidden_size=256,
            head_dim=64,
            qk_rope_head_dim=32,
            index_head_dim=64,
            ops_implementation={"moe_implementation": "fused_triton"},
        )
        backbone = DeepseekV41Llm(cfg).to(device=device, dtype=dtype).eval().model
        engram_dim = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads * cfg.engram_head_dim

        prefill_len = 8
        total_len = 11
        hidden = torch.randn(1, total_len, cfg.hidden_size, device=device, dtype=dtype)
        pos = torch.arange(total_len, device=device).unsqueeze(0)
        ng_all = [torch.randn(1, total_len, 1, engram_dim, device=device, dtype=dtype)]

        orig_kernel = llm_modeling._triton_sparse_mqa_fwd_kernel
        triton_launches = 0

        class _KernelSpy:
            def __getitem__(self, grid):
                nonlocal triton_launches
                triton_launches += 1
                return orig_kernel[grid]

        monkeypatch.setattr(llm_modeling, "_triton_sparse_mqa_fwd_kernel", _KernelSpy())

        with torch.inference_mode():
            full_out = backbone(hidden, pos, ngram_embeds=ng_all)["hidden_states"]

            dcache = DeepseekV41DecodeCache.empty(cfg)
            backbone(
                hidden[:, :prefill_len],
                pos[:, :prefill_len],
                ngram_embeds=[ng_all[0][:, :prefill_len]],
                capture=dcache.layers,
            )

            triton_launches = 0
            blk1, fin1 = decode_backbone_block(
                backbone,
                hidden[:, prefill_len : prefill_len + 2],
                prefill_len,
                dcache,
                ngram_embeds=[ng_all[0][:, prefill_len : prefill_len + 2]],
            )
            assert triton_launches > 0, "Expected _triton_sparse_mqa_fwd_kernel to run for head_dim=64"
            torch.testing.assert_close(blk1, full_out[:, prefill_len : prefill_len + 2], atol=5e-2, rtol=5e-2)
            fin1(1)

            blk2, fin2 = decode_backbone_block(
                backbone,
                hidden[:, prefill_len + 1 : total_len],
                prefill_len + 1,
                dcache,
                ngram_embeds=[ng_all[0][:, prefill_len + 1 : total_len]],
            )
            fin2(2)
            torch.testing.assert_close(blk2, full_out[:, prefill_len + 1 : total_len], atol=5e-2, rtol=5e-2)

    def test_decode_topk_masks_excluded_candidates_to_minus_one(self):
        from veomni.models.seed_omni.modules.deepseek_v41.llm.decode import _decode_topk
        from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import SharedAttentionState

        torch.manual_seed(4)
        cfg = _tiny_llm_config(
            kv_source_layer_ids=[1, 3, 4],
            index_source_layer_ids=[1, 3, 4],
            candidate_source_layer_id=3,
            index_topk=4,
        )
        llm = DeepseekV41Llm(cfg).eval()
        attn = llm.model.layers[4].self_attn
        assert attn.indexer is not None and attn.indexer.uses_candidates

        hidden = torch.randn(1, 2, cfg.hidden_size)
        q_res = torch.randn(1, 2, cfg.q_lora_rank)
        index_k = torch.randn(1, 6, cfg.index_head_dim)
        cos = torch.ones(1, 2, cfg.qk_rope_head_dim // 2)
        sin = torch.zeros(1, 2, cfg.qk_rope_head_dim // 2)
        shared = SharedAttentionState()
        # Only 1 candidate slot (index 2) is eligible out of 6, while index_topk=4.
        shared.candidates = torch.zeros(1, 2, 6, dtype=torch.bool)
        shared.candidates[:, :, 2] = True

        with torch.no_grad():
            idxs_full = _decode_topk(attn, hidden, q_res, index_k, shared, cos, sin, visible_counts=[6, 6])
            assert idxs_full.shape == (1, 2, 4)
            assert (idxs_full == 2).sum().item() == 2
            assert (idxs_full == -1).sum().item() == 6

            idxs_vis = _decode_topk(
                attn,
                hidden,
                q_res,
                index_k,
                shared,
                cos,
                sin,
                visible_counts=[3, 4],
                prev_compress_len=2,
                prev_pending_len=0,
            )
            assert idxs_vis.shape == (1, 2, 4)
            assert (idxs_vis == 2).sum().item() == 2
            assert (idxs_vis == -1).sum().item() == 6

    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="CUDA required for Triton indexer kernel")
    def test_decode_topk_triton_masks_excluded_candidates_to_minus_one(self, monkeypatch):
        import veomni.models.seed_omni.modules.deepseek_v41.llm.decode as decode_mod
        from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import SharedAttentionState

        if not decode_mod._HAS_TRITON:
            pytest.skip("Triton required for Triton indexer kernel")

        torch.manual_seed(4)
        device = torch.device(get_device_type())
        dtype = torch.bfloat16
        cfg = _tiny_llm_config(
            kv_source_layer_ids=[1, 3, 4],
            index_source_layer_ids=[1, 3, 4],
            candidate_source_layer_id=3,
            index_n_heads=16,
            index_head_dim=64,
            index_topk=4,
            ops_implementation={"moe_implementation": "fused_triton"},
        )
        llm = DeepseekV41Llm(cfg).to(device=device, dtype=dtype).eval()
        attn = llm.model.layers[4].self_attn
        assert attn.indexer is not None and attn.indexer.uses_candidates

        hidden = torch.randn(1, 2, cfg.hidden_size, device=device, dtype=dtype)
        q_res = torch.randn(1, 2, cfg.q_lora_rank, device=device, dtype=dtype)
        index_k = torch.randn(1, 6, cfg.index_head_dim, device=device, dtype=dtype)
        cos = torch.ones(1, 2, cfg.qk_rope_head_dim // 2, device=device, dtype=dtype)
        sin = torch.zeros(1, 2, cfg.qk_rope_head_dim // 2, device=device, dtype=dtype)
        shared = SharedAttentionState()
        shared.candidates = torch.zeros(1, 2, 6, dtype=torch.bool, device=device)
        shared.candidates[:, :, 2] = True

        orig_kernel = decode_mod._triton_indexer_score_kernel
        launches = 0

        class _KernelSpy:
            def __getitem__(self, grid):
                nonlocal launches
                launches += 1
                return orig_kernel[grid]

        monkeypatch.setattr(decode_mod, "_triton_indexer_score_kernel", _KernelSpy())

        with torch.inference_mode():
            triton_full = decode_mod._decode_topk(
                attn, hidden, q_res, index_k, shared, cos, sin, visible_counts=[6, 6]
            )
            triton_vis = decode_mod._decode_topk(
                attn,
                hidden,
                q_res,
                index_k,
                shared,
                cos,
                sin,
                visible_counts=[3, 4],
                prev_compress_len=2,
                prev_pending_len=0,
            )
            assert launches == 2
            monkeypatch.setattr(decode_mod, "_HAS_TRITON", False)
            eager_full = decode_mod._decode_topk(attn, hidden, q_res, index_k, shared, cos, sin, visible_counts=[6, 6])
            eager_vis = decode_mod._decode_topk(
                attn,
                hidden,
                q_res,
                index_k,
                shared,
                cos,
                sin,
                visible_counts=[3, 4],
                prev_compress_len=2,
                prev_pending_len=0,
            )

        assert torch.equal(triton_full, eager_full)
        assert torch.equal(triton_vis, eager_vis)
        assert (triton_full == 2).sum().item() == 2 and (triton_full == -1).sum().item() == 6
        assert (triton_vis == 2).sum().item() == 2 and (triton_vis == -1).sum().item() == 6

    def test_ced_prefill_falls_back_when_later_kv_source_follows_split(self):
        torch.manual_seed(5)
        cfg = _tiny_llm_config(
            kv_source_layer_ids=[1, 3, 4],
            index_source_layer_ids=[1, 3, 4],
            candidate_source_layer_id=3,
            sliding_window=4,
        )
        llm = DeepseekV41Llm(cfg).eval()
        engram_dim = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads * cfg.engram_head_dim

        conv = [ConversationItem(type="text", value=torch.randn(6, cfg.hidden_size), role="user")]
        ng = [torch.randn(1, 6, 1, engram_dim)]
        with torch.no_grad():
            res = llm.generate(conv, ngram_embeds=ng)
            assert res["conversation_list"][-1].value.shape == (1, cfg.hidden_size)
            with pytest.raises(ValueError, match="kv_source_layer_ids"):
                llm.model.forward_ced_prefill(
                    torch.randn(1, 6, cfg.hidden_size),
                    torch.arange(6).unsqueeze(0),
                    ngram_embeds=ng,
                    capture=DeepseekV41DecodeCache.empty(cfg).layers,
                )

        # Also fall back / reject when the split layer itself carries an Engram connection.
        cfg_engram_split = _tiny_llm_config(
            engram_layer_ids=[3],
            candidate_source_layer_id=3,
            sliding_window=4,
        )
        llm_es = DeepseekV41Llm(cfg_engram_split).eval()
        with torch.no_grad():
            res_es = llm_es.generate(
                [ConversationItem(type="text", value=torch.randn(6, cfg_engram_split.hidden_size), role="user")],
                ngram_embeds=ng,
            )
            assert res_es["conversation_list"][-1].value.shape == (1, cfg_engram_split.hidden_size)
            with pytest.raises(ValueError, match="Engram"):
                llm_es.model.forward_ced_prefill(
                    torch.randn(1, 6, cfg_engram_split.hidden_size),
                    torch.arange(6).unsqueeze(0),
                    ngram_embeds=ng,
                    capture=DeepseekV41DecodeCache.empty(cfg_engram_split).layers,
                )

    def test_speculative_verification_respects_max_new_tokens_budget(self):
        from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.configuration import (
            DeepseekV41TextEncoderConfig,
        )
        from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.modeling import (
            SIGNAL_TEXT_DONE,
            DeepseekV41TextEncoder,
        )

        torch.manual_seed(6)
        te_cfg = DeepseekV41TextEncoderConfig(
            vocab_size=32,
            hidden_size=16,
            eos_token_id=2,
            dspark_block_size=3,
            dspark_noise_token_id=31,
        )
        te = DeepseekV41TextEncoder(te_cfg).eval()
        te._tokenizer = type(
            "_StubTokenizer",
            (),
            {"decode": staticmethod(lambda ids, skip_special_tokens=True: " ".join(str(i) for i in ids))},
        )()
        te._prompt_encoded = True
        te._text_token_cache = [5, 6]  # 2 tokens already emitted out of max_new_tokens=3
        te._dspark_queue = [7, 8, 9]

        conv = [ConversationItem(type="output", value=torch.randn(1, 16), role="assistant")]
        conv[-1].meta["dspark_sampled_id"] = 7
        gen_out = te.generate(conv, generation_kwargs={"max_new_tokens": 3, "do_sample": False})
        # Budget reached at token 3 -> no spec_rest appended and SIGNAL_TEXT_DONE emitted immediately.
        assert "dspark_spec_ids" not in conv[-1].meta
        assert gen_out[FSM_SIGNAL_KEY] == SIGNAL_TEXT_DONE
        assert gen_out["generated"]["meta"]["token_ids"] == [5, 6, 7]

        # When 1 token remains in budget after output_token_id, trim spec_rest to length 1 and stop on accept.
        te.reset_global_inference_state()
        te._prompt_encoded = True
        te._text_token_cache = [5]  # 1 already emitted out of max_new_tokens=3
        te._dspark_queue = [7, 8, 9]
        conv2 = [ConversationItem(type="output", value=torch.randn(1, 16), role="assistant")]
        conv2[-1].meta["dspark_sampled_id"] = 7
        gen_out2 = te.generate(conv2, generation_kwargs={"max_new_tokens": 3, "do_sample": False})
        assert FSM_SIGNAL_KEY not in gen_out2
        assert conv2[-1].meta["dspark_spec_ids"].tolist() == [8]
        draft_out = te.draft(
            conv2,
            generation_kwargs={"max_new_tokens": 3, "do_sample": False},
            dspark_accepted_ids=torch.tensor([8, 9]),
        )
        assert draft_out[FSM_SIGNAL_KEY] == SIGNAL_TEXT_DONE
        assert draft_out["generated"]["meta"]["token_ids"] == [5, 7, 8]

        # When max_new_tokens is omitted, enforce OmniModel._generate_fsm's default cap of 2048.
        te.reset_global_inference_state()
        te._prompt_encoded = True
        te._text_token_cache = [5] * 2047
        te._dspark_queue = [7, 8, 9]
        conv3 = [ConversationItem(type="output", value=torch.randn(1, 16), role="assistant")]
        conv3[-1].meta["dspark_sampled_id"] = 7
        gen_out3 = te.generate(conv3, generation_kwargs={"do_sample": False})
        assert "dspark_spec_ids" not in conv3[-1].meta
        assert gen_out3[FSM_SIGNAL_KEY] == SIGNAL_TEXT_DONE
        assert len(gen_out3["generated"]["meta"]["token_ids"]) == 2048

    def test_mtp_draft_miss_does_not_duplicate_last_verified_kv(self):
        torch.manual_seed(7)
        cfg = _tiny_llm_config(sliding_window=8)
        mtp_kwargs = cfg.to_dict()
        mtp_kwargs.pop("model_type", None)
        mtp_cfg = DeepseekV41MtpConfig(**mtp_kwargs)
        mtp = DeepseekV41Mtp(mtp_cfg).eval()

        # Prefill 4 prompt tokens (positions 0..3).
        prefill_h = [torch.randn(1, 4, cfg.hidden_size)]
        prefill_pos = torch.arange(4).unsqueeze(0)
        conv = [ConversationItem(type="output", value=torch.randn(1, cfg.hidden_size), role="assistant")]
        conv[-1].meta["dspark_embeds"] = torch.randn(1, mtp_cfg.dspark_block_size, cfg.hidden_size)

        with torch.no_grad():
            mtp.generate(conv, dspark_prefill_hiddens=prefill_h, dspark_prefill_positions=prefill_pos)
            assert mtp._dspark_caches[0].window_len == 4
            assert mtp._dspark_last_seeded_pos == 3

            # Verified block at positions 4..5 (accepted=2) seeds pos 4 and pos 5 -> window_len == 6.
            mtp.generate(
                conv,
                dspark_step={
                    "draft_hiddens": [torch.randn(1, 2, cfg.hidden_size)],
                    "position": 4,
                    "accepted": 2,
                    "verified_block": True,
                    "dspark_start_id": torch.tensor([1]),
                    "dspark_accepted_ids": torch.tensor([2]),
                },
            )
            assert mtp._dspark_caches[0].window_len == 6
            assert mtp._dspark_last_seeded_pos == 5

            # Next AR step at position 6 misses draft (verified_block=False) -> calls _run_spec(start_pos=5).
            # Position 5 is already cached, so window_len must remain 6 (no duplicate append).
            mtp.generate(
                conv,
                dspark_step={
                    "draft_hiddens": [torch.randn(1, 1, cfg.hidden_size)],
                    "position": 6,
                    "accepted": 1,
                    "verified_block": False,
                    "dspark_start_id": torch.tensor([3]),
                    "dspark_accepted_ids": None,
                },
            )
            assert mtp._dspark_caches[0].window_len == 6
            assert mtp._dspark_last_seeded_pos == 5

            # Subsequent ordinary AR step at position 7 -> calls _run_spec(start_pos=6), which IS uncached.
            mtp.generate(
                conv,
                dspark_step={
                    "draft_hiddens": [torch.randn(1, 1, cfg.hidden_size)],
                    "position": 7,
                    "accepted": 1,
                    "verified_block": False,
                    "dspark_start_id": torch.tensor([4]),
                    "dspark_accepted_ids": None,
                },
            )
            assert mtp._dspark_caches[0].window_len == 7
            assert mtp._dspark_last_seeded_pos == 6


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
