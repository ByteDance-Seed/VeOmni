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

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.graphs.generation_graph import FSM_SIGNAL_KEY, GenerationGraph
from veomni.models.seed_omni.modules.deepseek_v41.checkpoint_tensor_converter import (
    _llm_uses_bf16_gemm_ops,
    quantized_storage_dtype,
)
from veomni.models.seed_omni.modules.deepseek_v41.llm.configuration import DeepseekV41LlmConfig
from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import (
    DeepseekV41AttentionCache,
    DeepseekV41DecodeCache,
    DeepseekV41Llm,
    decode_backbone_block,
    decode_backbone_step,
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


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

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


def _two_rank_sampling_worker(rank: int, init_file: str, results) -> None:
    import torch.distributed as dist

    from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.configuration import DeepseekV41TextEncoderConfig
    from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.modeling import DeepseekV41TextEncoder

    dist.init_process_group(backend="gloo", init_method=init_file, rank=rank, world_size=2)
    try:
        # Identical weights and inputs, deliberately divergent per-rank RNG seeds.
        torch.manual_seed(0)
        cfg = DeepseekV41TextEncoderConfig(vocab_size=32, hidden_size=16, eos_token_id=2, dspark_block_size=2)
        te = DeepseekV41TextEncoder(cfg).eval()
        hidden = torch.zeros(1, 1, 16)
        batch_hidden = torch.zeros(1, 4, 16)

        torch.manual_seed(100 + rank * 997)
        with torch.no_grad():
            tokens = [te._sample_token(hidden, temperature=1.0, top_p=1.0, do_sample=True) for _ in range(8)]
            batch_tokens = te._sample_hidden_batch(batch_hidden, {"temperature": 1.0, "top_p": 1.0, "do_sample": True})
        results[rank] = {"tokens": tokens, "batch_tokens": batch_tokens}
    finally:
        dist.destroy_process_group()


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

    @pytest.mark.parametrize("overlay", [None, "modules_infer_eager.yaml", "modules_infer_fsdp.yaml"])
    def test_infer_yaml_configs_exist_and_parse(self, monkeypatch, overlay: str | None):
        import sys

        from veomni.arguments.omni_arguments_types import (
            OmniArguments,
            _to_module_global_args,
            build_omni_module_runtime_args,
        )
        from veomni.arguments.omni_parser import parse_omni_args

        repo_root = Path(__file__).resolve().parents[4]
        monkeypatch.chdir(repo_root)
        argv = ["infer_omni.py", str(INFER_CONFIG_DIR / "base.yaml")]
        if overlay is not None:
            argv.extend(["--model.model_config.modules", str(INFER_CONFIG_DIR / overlay)])
        monkeypatch.setattr(sys, "argv", argv)

        args = parse_omni_args(OmniArguments, preload_path_fields=("model.model_config.modules",))
        assert args.model.launcher_config("infer_type") == "vision_understanding"

        parsed_mods = build_omni_module_runtime_args(
            _to_module_global_args(args.model),
            args.model.model_path,
            args.model.launcher_config("modules"),
            for_inference=True,
        )
        assert parsed_mods["deepseek_v41_vision"].ops_implementation.attn_implementation == "veomni_sdpa"
        for key in ("deepseek_v41_llm", "deepseek_v41_mtp"):
            assert parsed_mods[key].ops_implementation.linear_implementation == "deepinfer"
            assert parsed_mods[key].ops_implementation.gated_mlp_implementation == "deepinfer"
            assert parsed_mods[key].ops_implementation.moe_implementation == "deepinfer"
        for mod_name, mod_args in parsed_mods.items():
            fsdp_cfg = mod_args.accelerator.fsdp_config
            if fsdp_cfg.extra_parallel_only:
                assert not fsdp_cfg.offload, f"{mod_name}: offload conflicts with extra_parallel_only"
                assert not (mod_args.model_config or {}).get("cpu_offload", False), (
                    f"{mod_name}: cpu_offload conflicts with extra_parallel_only"
                )
                assert fsdp_cfg.mixed_precision.enable is False, (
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

    def test_packed_capture_isolates_final_sample_boundaries(self):
        """Capturing a packed prefill retains only the final sample's window and compressed KV."""
        torch.manual_seed(11)
        cfg = _tiny_llm_config(sliding_window=4)
        backbone = DeepseekV41Llm(cfg).eval().model
        engram_dim = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads * cfg.engram_head_dim

        # Packed sample A (len 6: pos 0..5) + sample B (len 3: pos 0..2).
        pos_full = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1, 2]], dtype=torch.long)
        hidden = torch.randn(1, 9, cfg.hidden_size)
        ngram = [torch.randn(1, 9, 1, engram_dim)]

        with torch.no_grad():
            full_out = backbone(hidden, pos_full, ngram_embeds=ngram)["hidden_states"]

            cache = DeepseekV41DecodeCache.empty(cfg)
            backbone(hidden[:, :8], pos_full[:, :8], ngram_embeds=[ngram[0][:, :8]], capture=cache.layers)
            # Sample B had only 2 tokens [0, 1] captured, so every layer's window holds 2 rows (not A4/A5).
            assert all(layer_cache.window_len == 2 for layer_cache in cache.layers)
            # Layer 1 (compress_ratio=2) retains only sample B's 1 compressed group (not sample A's 3).
            assert cache.layers[1].compress_kv is not None and cache.layers[1].compress_kv.shape[1] == 1
            assert cache.layers[1].index_k is not None and cache.layers[1].index_k.shape[1] == 1
            # Layer 3 (compress_ratio=1) retains only sample B's 2 compressed rows (not sample A's 6).
            assert cache.layers[3].compress_kv is not None and cache.layers[3].compress_kv.shape[1] == 2
            assert cache.layers[3].index_k is not None and cache.layers[3].index_k.shape[1] == 2

            step_h = decode_backbone_step(backbone, hidden[:, 8:9], 2, cache, ngram_embeds=[ngram[0][:, 8:9]])
            torch.testing.assert_close(step_h, full_out[:, 8:9], atol=1e-4, rtol=1e-4)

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

    @pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="CUDA required for fused Triton decode and MTP spec path")
    def test_cuda_decode_block_and_mtp_spec_match_prefill(self):
        from veomni.ops.kernels.linear.shared.deepinfer import has_triton

        if not has_triton():
            pytest.skip("Triton required for fused_triton MoE decode test")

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
            dspark_main_prefill = h_prefill[:, -1:, :]
            spec_out_0 = mtp.model.forward_spec(
                spec_in, prefill_len - 1, dspark_caches, dspark_main_prefill, seed_main=False
            )
            assert spec_out_0.shape == spec_in.shape
            assert torch.isfinite(spec_out_0).all()
            for c, base_end in zip(dspark_caches, base_window_ends):
                assert c._window_end == base_end

            dspark_main_next = mtp.model.project_main([blk1[:, :1, :]] * len(mtp.model.mtp))
            spec_out_1 = mtp.model.forward_spec(spec_in, prefill_len, dspark_caches, dspark_main_next, seed_main=True)
            assert spec_out_1.shape == spec_in.shape
            assert torch.isfinite(spec_out_1).all()
            for c, base_end in zip(dspark_caches, base_window_ends):
                assert c._window_end == base_end + 1

    @pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="CUDA required for Triton sparse-MQA decode rollback test")
    def test_cuda_decode_block_triton_sparse_mqa_head_dim_64(self, monkeypatch):
        from veomni.ops.kernels.linear.shared.deepinfer import has_triton

        if not has_triton():
            pytest.skip("Triton required for _triton_sparse_mqa_fwd_kernel")
        from veomni.ops.kernels.dsa.attention.deepseek_v4 import _deepinfer_triton as dsa_attn_triton

        torch.manual_seed(4)
        device = torch.device(get_device_type())
        dtype = torch.bfloat16
        # head_dim=64 exercises dsa_attention/deepseek_v4/deepinfer's Triton kernel (head_dim in {64, 128, 256, 512}).
        cfg_deepinfer = _tiny_llm_config(
            hidden_size=256,
            head_dim=64,
            qk_rope_head_dim=32,
            index_head_dim=64,
            ops_implementation={
                "moe_implementation": "fused_triton",
                "rms_norm_implementation": "deepinfer",
                "mhc_implementation": "deepinfer",
                "rotary_pos_emb_implementation": "deepinfer",
                "dsa_attention_implementation": "deepinfer",
                "dsa_indexer_implementation": "deepinfer",
            },
        )
        cfg_eager = _tiny_llm_config(
            hidden_size=256,
            head_dim=64,
            qk_rope_head_dim=32,
            index_head_dim=64,
            ops_implementation={
                "moe_implementation": "eager",
                "rms_norm_implementation": "eager",
                "mhc_implementation": "eager",
                "rotary_pos_emb_implementation": "eager",
                "dsa_attention_implementation": "eager",
                "dsa_indexer_implementation": "eager",
            },
        )
        backbone = DeepseekV41Llm(cfg_deepinfer).to(device=device, dtype=dtype).eval().model
        eager_backbone = DeepseekV41Llm(cfg_eager).to(device=device, dtype=dtype).eval().model
        eager_backbone.load_state_dict(backbone.state_dict())
        engram_dim = (
            (cfg_deepinfer.engram_max_ngram_size - 1) * cfg_deepinfer.engram_n_heads * cfg_deepinfer.engram_head_dim
        )

        prefill_len = 8
        total_len = 11
        hidden = torch.randn(1, total_len, cfg_deepinfer.hidden_size, device=device, dtype=dtype)
        pos = torch.arange(total_len, device=device).unsqueeze(0)
        ng_all = [torch.randn(1, total_len, 1, engram_dim, device=device, dtype=dtype)]

        orig_kernel = dsa_attn_triton._triton_sparse_mqa_fwd_kernel
        triton_launches = 0

        class _KernelSpy:
            def __getitem__(self, grid):
                nonlocal triton_launches
                triton_launches += 1
                return orig_kernel[grid]

        monkeypatch.setattr(dsa_attn_triton, "_triton_sparse_mqa_fwd_kernel", _KernelSpy())

        with torch.inference_mode():
            # Eager never triggers deepinfer's Triton sparse-MQA kernel.
            eager_full = eager_backbone(hidden, pos, ngram_embeds=ng_all)["hidden_states"]
            assert triton_launches == 0

            full_out = backbone(hidden, pos, ngram_embeds=ng_all)["hidden_states"]
            assert triton_launches > 0
            torch.testing.assert_close(full_out, eager_full, atol=5e-2, rtol=5e-2)

            dcache = DeepseekV41DecodeCache.empty(cfg_deepinfer)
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
        from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import CompressionPlan, SharedAttentionState

        torch.manual_seed(4)
        cfg = _tiny_llm_config(
            kv_source_layer_ids=[1, 3, 4],
            index_source_layer_ids=[1, 3, 4],
            candidate_source_layer_id=3,
            index_topk=4,
            ops_implementation={"dsa_indexer_implementation": "eager"},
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

        def _make_plan(ends: list[int]) -> CompressionPlan:
            return CompressionPlan(
                ratio=2,
                window_indices=torch.empty((0, 2), dtype=torch.long),
                window_positions=torch.empty((0,), dtype=torch.long),
                range_starts=torch.zeros(len(ends), dtype=torch.int32),
                range_ends=torch.tensor(ends, dtype=torch.int32),
            )

        with torch.no_grad():
            idxs_full, _ = attn.indexer(hidden, q_res, index_k, _make_plan([6, 6]), shared, cos, sin)
            assert idxs_full.shape == (1, 2, 4)
            assert (idxs_full == 2).sum().item() == 2
            assert (idxs_full == -1).sum().item() == 6

            idxs_vis, _ = attn.indexer(hidden, q_res, index_k, _make_plan([3, 4]), shared, cos, sin)
            assert idxs_vis.shape == (1, 2, 4)
            assert (idxs_vis == 2).sum().item() == 2
            assert (idxs_vis == -1).sum().item() == 6

    @pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="CUDA required for Triton indexer kernel")
    def test_decode_topk_triton_masks_excluded_candidates_to_minus_one(self, monkeypatch):
        from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import CompressionPlan, SharedAttentionState
        from veomni.ops.kernels.dsa.indexer.deepseek_v41 import deepinfer as dsa_idx_deepinfer

        if not dsa_idx_deepinfer._HAS_TRITON:
            pytest.skip("Triton required for Triton indexer kernel")
        from veomni.ops.kernels.dsa.indexer.deepseek_v41 import _deepinfer_triton as dsa_idx_triton

        torch.manual_seed(4)
        device = torch.device(get_device_type())
        dtype = torch.bfloat16
        cfg_deepinfer = _tiny_llm_config(
            kv_source_layer_ids=[1, 3, 4],
            index_source_layer_ids=[1, 3, 4],
            candidate_source_layer_id=3,
            index_n_heads=16,
            index_head_dim=64,
            index_topk=4,
            ops_implementation={"dsa_indexer_implementation": "deepinfer"},
        )
        cfg_eager = _tiny_llm_config(
            kv_source_layer_ids=[1, 3, 4],
            index_source_layer_ids=[1, 3, 4],
            candidate_source_layer_id=3,
            index_n_heads=16,
            index_head_dim=64,
            index_topk=4,
            ops_implementation={"dsa_indexer_implementation": "eager"},
        )
        llm_di = DeepseekV41Llm(cfg_deepinfer).to(device=device, dtype=dtype).eval()
        llm_eg = DeepseekV41Llm(cfg_eager).to(device=device, dtype=dtype).eval()
        llm_eg.load_state_dict(llm_di.state_dict())
        attn_di = llm_di.model.layers[4].self_attn
        attn_eg = llm_eg.model.layers[4].self_attn
        assert attn_di.indexer is not None and attn_di.indexer.uses_candidates

        hidden = torch.randn(1, 2, cfg_deepinfer.hidden_size, device=device, dtype=dtype)
        q_res = torch.randn(1, 2, cfg_deepinfer.q_lora_rank, device=device, dtype=dtype)
        index_k = torch.randn(1, 6, cfg_deepinfer.index_head_dim, device=device, dtype=dtype)
        cos = torch.ones(1, 2, cfg_deepinfer.qk_rope_head_dim // 2, device=device, dtype=dtype)
        sin = torch.zeros(1, 2, cfg_deepinfer.qk_rope_head_dim // 2, device=device, dtype=dtype)
        shared = SharedAttentionState()
        shared.candidates = torch.zeros(1, 2, 6, dtype=torch.bool, device=device)
        shared.candidates[:, :, 2] = True

        def _make_plan(ends: list[int]) -> CompressionPlan:
            return CompressionPlan(
                ratio=2,
                window_indices=torch.empty((0, 2), dtype=torch.long, device=device),
                window_positions=torch.empty((0,), dtype=torch.long, device=device),
                range_starts=torch.zeros(len(ends), dtype=torch.int32, device=device),
                range_ends=torch.tensor(ends, dtype=torch.int32, device=device),
            )

        orig_kernel = dsa_idx_triton._triton_indexer_score_kernel
        launches = 0

        class _KernelSpy:
            def __getitem__(self, grid):
                nonlocal launches
                launches += 1
                return orig_kernel[grid]

        monkeypatch.setattr(dsa_idx_triton, "_triton_indexer_score_kernel", _KernelSpy())

        with torch.inference_mode():
            triton_full, _ = attn_di.indexer(hidden, q_res, index_k, _make_plan([6, 6]), shared, cos, sin)
            triton_vis, _ = attn_di.indexer(hidden, q_res, index_k, _make_plan([3, 4]), shared, cos, sin)
            assert launches == 2
            eager_full, _ = attn_eg.indexer(hidden, q_res, index_k, _make_plan([6, 6]), shared, cos, sin)
            eager_vis, _ = attn_eg.indexer(hidden, q_res, index_k, _make_plan([3, 4]), shared, cos, sin)
            assert launches == 2

        assert torch.equal(triton_full, eager_full)
        assert torch.equal(triton_vis, eager_vis)
        assert (triton_full == 2).sum().item() == 2 and (triton_full == -1).sum().item() == 6
        assert (triton_vis == 2).sum().item() == 2 and (triton_vis == -1).sum().item() == 6

    def test_prefill_handles_later_kv_source_and_engram_on_candidate_layer(self):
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
        assert "dspark_lm_head_weight" not in gen_out3
        assert callable(gen_out3["dspark_sample_hiddens"])

    @pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="cpu"))
    def test_text_encoder_sampled_decode_broadcasts_across_two_ranks(self, tmp_path):
        """Ordinary `_sample_token` and `_sample_hidden_batch` agree across ranks despite distinct RNG seeds."""
        import torch.multiprocessing as mp

        init_file = (tmp_path / "dist_init").as_uri()
        results = mp.get_context("spawn").Manager().list([None, None])
        mp.spawn(_two_rank_sampling_worker, args=(init_file, results), nprocs=2, join=True)
        rank0, rank1 = results[0], results[1]
        assert rank0 is not None and rank1 is not None
        assert rank0["tokens"] == rank1["tokens"]
        assert rank0["batch_tokens"] == rank1["batch_tokens"]
        assert len(set(rank0["tokens"])) > 1  # non-degenerate sampling actually exercised multinomial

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
            step_out = mtp.generate(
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
            # MTP exposes an FSDP2-safe Markov callable rather than raw embed/head parameters.
            assert "dspark_markov_embed_weight" not in step_out
            assert "dspark_markov_head_weight" not in step_out
            assert callable(step_out["dspark_markov_logits"])

            stage_calls = 0
            markov_calls = 0

            def _record_stage(_mod, _inp, _out):
                nonlocal stage_calls
                stage_calls += 1

            def _record_markov(_mod, _inp, _out):
                nonlocal markov_calls
                markov_calls += 1

            stage_hook = mtp.model.mtp[-1].register_forward_hook(_record_stage)
            hook = mtp.model.mtp[-1].markov_head.register_forward_hook(_record_markov)
            try:
                from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.configuration import (
                    DeepseekV41TextEncoderConfig,
                )
                from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.modeling import DeepseekV41TextEncoder

                te_cfg = DeepseekV41TextEncoderConfig(
                    vocab_size=cfg.vocab_size,
                    hidden_size=cfg.hidden_size,
                    eos_token_id=0,
                    dspark_block_size=mtp_cfg.dspark_block_size,
                )
                te = DeepseekV41TextEncoder(te_cfg).eval()
                te.draft(
                    conv,
                    generation_kwargs={"max_new_tokens": 8, "do_sample": False},
                    dspark_hiddens=step_out["dspark_hiddens"],
                    dspark_start_id=step_out["dspark_start_id"],
                    dspark_markov_logits=step_out["dspark_markov_logits"],
                )
                assert stage_calls == markov_calls and markov_calls > 0

                # Also verify project_main, seed_windows, and forward_spec enter DeepseekV41DSparkBlock.__call__.
                before_ops = stage_calls
                fresh_caches = [DeepseekV41AttentionCache(sliding_window=cfg.sliding_window)]
                main_x = mtp.model.seed_windows(prefill_h, prefill_pos, fresh_caches)
                assert stage_calls >= before_ops + 2  # project_main + seed_window
                before_spec = stage_calls
                mtp.model.forward_spec(
                    conv[-1].meta["dspark_embeds"], position=3, caches=fresh_caches, main_x=main_x[:, -1:]
                )
                assert stage_calls == before_spec + 1
            finally:
                stage_hook.remove()
                hook.remove()

    def test_infer_base_yaml_uses_sdpa_and_isolates_packed_vision_images(self, monkeypatch):
        import sys
        from pathlib import Path

        from veomni.arguments.omni_arguments_types import (
            OmniArguments,
            _to_module_global_args,
            build_omni_module_runtime_args,
        )
        from veomni.arguments.omni_parser import parse_omni_args
        from veomni.models.seed_omni.modules.deepseek_v41.vision.configuration import (
            DeepseekV41VisionEncoderConfig,
        )
        from veomni.models.seed_omni.modules.deepseek_v41.vision.modeling import DeepseekV41VisionEncoder
        from veomni.models.seed_omni.modules.deepseek_v41.vision.processing import (
            _OMNI_TOKEN_TYPES,
            _OMNI_VIT_GRID,
            IMAGE,
            IMAGE_END,
            IMAGE_NEW_LINE,
            IMAGE_START,
        )

        repo_root = Path(__file__).resolve().parents[4]
        monkeypatch.chdir(repo_root)
        monkeypatch.setattr(sys, "argv", ["infer_omni.py", str(INFER_CONFIG_DIR / "base.yaml")])
        args = parse_omni_args(OmniArguments, preload_path_fields=("model.model_config.modules",))
        parsed_mods = build_omni_module_runtime_args(
            _to_module_global_args(args.model),
            args.model.model_path,
            args.model.launcher_config("modules"),
            for_inference=True,
        )
        attn_impl = parsed_mods["deepseek_v41_vision"].ops_implementation.attn_implementation
        assert attn_impl == "veomni_sdpa"

        torch.manual_seed(13)
        vis_cfg = DeepseekV41VisionEncoderConfig(
            num_hidden_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            intermediate_size=64,
            patch_size=4,
            downsample_ratio=2,
            out_hidden_size=16,
            ops_implementation={
                "attn_implementation": attn_impl,
                "rms_norm_implementation": "eager",
                "rotary_pos_emb_implementation": "eager",
            },
        )
        vis = DeepseekV41VisionEncoder(vis_cfg).eval()
        assert vis.vision.blocks[0].attn.veomni_attn.impl == "veomni_sdpa"

        def _make_image_item(patches: torch.Tensor) -> ConversationItem:
            # 2x2 patch grid -> downsample_ratio=2 -> 1x1 LLM token + delimiters.
            token_types = torch.tensor([IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END], dtype=torch.long)
            return ConversationItem(
                type="image",
                value=patches,
                role="user",
                meta={_OMNI_VIT_GRID: [2, 2], _OMNI_TOKEN_TYPES: token_types},
            )

        img1 = torch.randn(4, 3, 4, 4)
        img2_a = torch.randn(4, 3, 4, 4)
        img2_b = torch.randn(4, 3, 4, 4) * 5.0 + 3.0

        with torch.no_grad():
            solo_1 = [_make_image_item(img1)]
            solo_2a = [_make_image_item(img2_a)]
            vis.generate(solo_1)
            vis.generate(solo_2a)
            assert solo_1[0].value.shape == (4, vis_cfg.out_hidden_size)
            assert solo_2a[0].value.shape == (4, vis_cfg.out_hidden_size)

            conv_a = [_make_image_item(img1), _make_image_item(img2_a)]
            conv_b = [_make_image_item(img1), _make_image_item(img2_b)]
            vis.generate(conv_a)
            vis.generate(conv_b)
            assert conv_a[0].value.shape == (4, vis_cfg.out_hidden_size)
            assert conv_a[1].value.shape == (4, vis_cfg.out_hidden_size)
            torch.testing.assert_close(conv_a[0].value, solo_1[0].value, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(conv_a[1].value, solo_2a[0].value, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(conv_a[0].value, conv_b[0].value, atol=1e-6, rtol=1e-6)

            # None carrier is a no-op; disabled vision allows text-only but rejects real images.
            assert vis.generate(None) == {"conversation_list": None}
            vis_disabled = DeepseekV41VisionEncoder(
                DeepseekV41VisionEncoderConfig(
                    num_hidden_layers=1,
                    hidden_size=32,
                    num_attention_heads=4,
                    intermediate_size=64,
                    patch_size=4,
                    downsample_ratio=2,
                    out_hidden_size=16,
                    enable_vision=False,
                    ops_implementation=vis_cfg.ops_implementation,
                )
            ).eval()
            text_only = [ConversationItem(type="text", value="hello", role="user")]
            assert vis_disabled.generate(text_only) == {"conversation_list": text_only}
            with pytest.raises(ValueError, match="enable_vision=False"):
                vis_disabled.generate([_make_image_item(img1)])

        # Verify vision metadata attaches host packed slices so packed SDPA avoids per-block .tolist() syncs.
        from veomni.models.seed_omni.modules.deepseek_v41.vision.modeling import build_deepseek_v41_vit_metadata

        meta = build_deepseek_v41_vit_metadata(
            [[2, 2], [2, 3]], vis_cfg.rope_dim, vis_cfg.rope_theta, torch.device("cpu")
        )
        assert meta["cu_seqlens"]._packed_sequence_slices == ((0, 4), (4, 10))
        assert meta["cu_seqlens"]._host_cu == (0, 4, 10)

    def test_omni_fsm_one_token_request_emits_token_after_prefill(self):
        """End-to-end ``OmniModel._generate_fsm`` on ``graph_infer.yaml`` handles ``max_new_tokens=1``."""
        from veomni.models.seed_omni.configuration_omni import OmniConfig
        from veomni.models.seed_omni.modeling_omni import OmniModel
        from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.configuration import (
            DeepseekV41TextEncoderConfig,
        )
        from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.modeling import DeepseekV41TextEncoder
        from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.processing import DeepseekV41ChatTemplate
        from veomni.models.seed_omni.modules.deepseek_v41.vision.configuration import (
            DeepseekV41VisionEncoderConfig,
        )
        from veomni.models.seed_omni.modules.deepseek_v41.vision.modeling import DeepseekV41VisionEncoder

        torch.manual_seed(17)
        llm_cfg = _tiny_llm_config(sliding_window=8, engram_layer_ids=[1])
        mtp_kwargs = {k: v for k, v in llm_cfg.to_dict().items() if k != "model_type"}
        mtp_cfg = DeepseekV41MtpConfig(**mtp_kwargs)
        te_cfg = DeepseekV41TextEncoderConfig(
            vocab_size=llm_cfg.vocab_size,
            hidden_size=llm_cfg.hidden_size,
            eos_token_id=llm_cfg.vocab_size - 1,
            dspark_block_size=mtp_cfg.dspark_block_size,
            dspark_noise_token_id=llm_cfg.vocab_size - 2,
        )
        vis_cfg = DeepseekV41VisionEncoderConfig(
            num_hidden_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            intermediate_size=64,
            patch_size=4,
            downsample_ratio=2,
            out_hidden_size=llm_cfg.hidden_size,
            ops_implementation={
                "attn_implementation": "sdpa",
                "rms_norm_implementation": "eager",
                "rotary_pos_emb_implementation": "eager",
            },
        )
        ngram_cfg = _tiny_ngram_config(vocab_size=llm_cfg.vocab_size, layer_ids=list(llm_cfg.engram_layer_ids))
        from types import SimpleNamespace

        te = DeepseekV41TextEncoder(te_cfg).eval()
        te._chat_template = DeepseekV41ChatTemplate
        te._tokenizer = SimpleNamespace(decode=lambda ids, **_: ",".join(map(str, ids)))
        with torch.no_grad():
            te.lm_head.weight.zero_()
            te.lm_head.weight[5].fill_(1.0)
        ngram = DeepseekV41Ngram(ngram_cfg).eval()
        with torch.no_grad():
            ngram.token_map.copy_(torch.arange(llm_cfg.vocab_size) % ngram_cfg.compressed_vocab_size)
        modules = {
            "deepseek_v41_vision": DeepseekV41VisionEncoder(vis_cfg).eval(),
            "deepseek_v41_ngram": ngram,
            "deepseek_v41_text_encoder": te,
            "deepseek_v41_llm": DeepseekV41Llm(llm_cfg).eval(),
            "deepseek_v41_mtp": DeepseekV41Mtp(mtp_cfg).eval(),
        }
        infer_graph = yaml.safe_load((INFER_CONFIG_DIR / "graph_infer.yaml").read_text())
        omni_cfg = OmniConfig(
            _module_entries={name: {"model_path": name} for name in modules},
            training_graphs={},
            generation_graphs={"vision_understanding": infer_graph},
            infer_type="vision_understanding",
        )
        omni = OmniModel(omni_cfg, modules).eval()

        prompt_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        omni.reset()
        conv = [ConversationItem(type="text", value=prompt_ids.clone(), role="user", meta={"input_ids": prompt_ids})]
        generated = omni.generate(
            {"conversation_list": conv}, generation_kwargs={"max_new_tokens": 1, "do_sample": False}
        )
        assert len(generated) == 1
        assert generated[0]["meta"]["token_ids"] == [5]
        assert omni.generation_graph.is_done()

        omni.reset()
        conv3 = [ConversationItem(type="text", value=prompt_ids.clone(), role="user", meta={"input_ids": prompt_ids})]
        generated3 = omni.generate(
            {"conversation_list": conv3}, generation_kwargs={"max_new_tokens": 3, "do_sample": False}
        )
        assert len(generated3) == 1
        assert len(generated3[0]["meta"]["token_ids"]) == 3
        assert omni.generation_graph.is_done()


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
        cfg_infer.validate_build_prerequisites()
        assert not _llm_uses_bf16_gemm_ops(cfg_infer)
        assert quantized_storage_dtype(cfg_infer) == torch.float8_e4m3fn

        cfg_eager = _tiny_llm_config(
            weight_quantization=quant_scheme,
            ops_implementation={"linear_implementation": "eager"},
        )
        cfg_eager.validate_build_prerequisites()
        assert _llm_uses_bf16_gemm_ops(cfg_eager)
        assert quantized_storage_dtype(cfg_eager) is None

        # Unset GEMM ops with weight_quantization keeps quantized storage for conversion-only
        # callers, but executable builds reject it up front because default GEMM ops expect BF16.
        cfg_unset = _tiny_llm_config(weight_quantization=quant_scheme, ops_implementation={})
        assert not _llm_uses_bf16_gemm_ops(cfg_unset)
        assert quantized_storage_dtype(cfg_unset) == torch.float8_e4m3fn
        with pytest.raises(ValueError, match="all GEMM ops"):
            cfg_unset.validate_build_prerequisites()

    @pytest.mark.parametrize(
        "ops_implementation",
        [
            # Partial deepinfer: unset gated_mlp/moe resolve to non-deepinfer defaults.
            {"linear_implementation": "deepinfer"},
            {"linear_implementation": "deepinfer", "gated_mlp_implementation": "deepinfer"},
            # Explicit mixed deepinfer + non-deepinfer.
            {
                "linear_implementation": "deepinfer",
                "gated_mlp_implementation": "deepinfer",
                "moe_implementation": "eager",
            },
            # Per-site OpsSelection mixing deepinfer with non-deepinfer or unset default.
            {
                "linear_implementation": {
                    "name": "deepinfer",
                    "overrides": [{"site": r"layers\.0\.q_a_proj", "name": "eager"}],
                },
                "gated_mlp_implementation": "deepinfer",
                "moe_implementation": "deepinfer",
            },
            {
                "linear_implementation": {
                    "name": None,
                    "overrides": [{"site": r"layers\.0\.q_a_proj", "name": "deepinfer"}],
                },
                "gated_mlp_implementation": "deepinfer",
                "moe_implementation": "deepinfer",
            },
        ],
    )
    def test_partial_or_mixed_deepinfer_gemm_ops_rejected_up_front(self, ops_implementation):
        from veomni.models.seed_omni.modules.deepseek_v41.mtp.configuration import DeepseekV41MtpConfig

        quant_scheme = {"weight_block_size": [32, 32], "scale_fmt": "ue8m0", "dtype": "fp8_e4m3"}
        cfg_llm = _tiny_llm_config(weight_quantization=quant_scheme, ops_implementation=ops_implementation)
        with pytest.raises(ValueError, match="cannot mix 'deepinfer'"):
            cfg_llm.validate_build_prerequisites()
        with pytest.raises(ValueError, match="cannot mix 'deepinfer'"):
            quantized_storage_dtype(cfg_llm)

        cfg_mtp = DeepseekV41MtpConfig(
            hidden_size=32,
            moe_intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            head_dim=32,
            qk_rope_head_dim=16,
            q_lora_rank=16,
            o_lora_rank=16,
            o_groups=2,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            sliding_window=4,
            compress_ratios=[0, 0, 0],
            kv_source_layer_ids=[],
            index_source_layer_ids=[],
            engram_layer_ids=[],
            candidate_source_layer_id=0,
            num_nextn_predict_layers=1,
            dspark_target_layer_ids=[0],
            dspark_n_routed_experts=2,
            dspark_num_experts_per_tok=1,
            weight_quantization=quant_scheme,
            ops_implementation=ops_implementation,
        )
        with pytest.raises(ValueError, match="cannot mix 'deepinfer'"):
            cfg_mtp.validate_build_prerequisites()
        with pytest.raises(ValueError, match="cannot mix 'deepinfer'"):
            quantized_storage_dtype(cfg_mtp)

    def test_deepinfer_without_weight_quantization_rejected_up_front(self):
        cfg = _tiny_llm_config(
            weight_quantization=None,
            ops_implementation={
                "linear_implementation": "deepinfer",
                "gated_mlp_implementation": "deepinfer",
                "moe_implementation": "deepinfer",
            },
        )
        with pytest.raises(ValueError, match="weight_quantization is not set"):
            cfg.validate_build_prerequisites()
        with pytest.raises(ValueError, match="weight_quantization is not set"):
            quantized_storage_dtype(cfg)
        with pytest.raises(ValueError, match="weight_quantization is not set"):
            DeepseekV41Llm(cfg)


class TestGenerateCallsForwardAndDeepInferOps:
    def test_generate_routes_through_forward_across_modules(self, monkeypatch):
        from veomni.models.seed_omni.modules.deepseek_v41.mtp.configuration import DeepseekV41MtpConfig
        from veomni.models.seed_omni.modules.deepseek_v41.mtp.modeling import DeepseekV41Mtp
        from veomni.models.seed_omni.modules.deepseek_v41.ngram.configuration import DeepseekV41NgramConfig
        from veomni.models.seed_omni.modules.deepseek_v41.ngram.modeling import DeepseekV41Ngram
        from veomni.models.seed_omni.modules.deepseek_v41.vision.configuration import DeepseekV41VisionEncoderConfig
        from veomni.models.seed_omni.modules.deepseek_v41.vision.modeling import DeepseekV41VisionEncoder

        torch.manual_seed(11)

        # 1. Vision
        vit_cfg = DeepseekV41VisionEncoderConfig(
            hidden_size=32,
            out_hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=64,
            patch_size=4,
            downsample_ratio=2,
            ops_implementation={
                "attn_implementation": "sdpa",
                "rms_norm_implementation": "eager",
                "rotary_pos_emb_implementation": "eager",
            },
        )
        vision = DeepseekV41VisionEncoder(vit_cfg).eval()
        vision_calls = 0
        orig_vision_fwd = vision.forward

        def _spy_vision(*a, **kw):
            nonlocal vision_calls
            vision_calls += 1
            return orig_vision_fwd(*a, **kw)

        monkeypatch.setattr(vision, "forward", _spy_vision)
        # 2x2 grid -> 4 patches, 1 downsampled token.
        img_item = ConversationItem(
            type="image",
            role="user",
            value=torch.randn(4, 3, 4, 4),
            meta={"_omni_vit_grid": [2, 2], "_omni_token_types": torch.zeros(1, dtype=torch.long)},
        )
        with torch.no_grad():
            vision.generate([img_item])
        assert vision_calls == 1

        # 2. Ngram
        ngram_cfg = DeepseekV41NgramConfig(
            vocab_size=64,
            compressed_vocab_size=32,
            max_ngram_size=3,
            n_heads=2,
            head_dim=4,
            layer_ids=[1],
            hash_vocab_size=16,
            num_embeddings=[128],
            pad_token_id=0,
        )
        ngram = DeepseekV41Ngram(ngram_cfg).eval()
        ngram_calls = 0
        orig_ngram_fwd = ngram.forward

        def _spy_ngram(*a, **kw):
            nonlocal ngram_calls
            ngram_calls += 1
            return orig_ngram_fwd(*a, **kw)

        monkeypatch.setattr(ngram, "forward", _spy_ngram)
        text_item = ConversationItem(
            type="text",
            role="user",
            value=torch.randn(4, 32),
            meta={"input_ids": torch.tensor([1, 2, 3, 4])},
        )
        with torch.no_grad():
            ng_out = ngram.generate([text_item])
        assert ngram_calls == 1

        # 3. LLM (prefill + single-token step + speculative block verify)
        llm_cfg = _tiny_llm_config(
            engram_layer_ids=[1],
            engram_max_ngram_size=3,
            engram_n_heads=2,
            engram_head_dim=4,
            dspark_target_layer_ids=[1],
            dspark_block_size=2,
        )
        llm = DeepseekV41Llm(llm_cfg).eval()
        llm_calls = 0
        orig_llm_fwd = llm.forward

        def _spy_llm(*a, **kw):
            nonlocal llm_calls
            llm_calls += 1
            return orig_llm_fwd(*a, **kw)

        monkeypatch.setattr(llm, "forward", _spy_llm)
        conv = [ConversationItem(type="text", role="user", value=torch.randn(4, llm_cfg.hidden_size))]
        with torch.no_grad():
            prefill_out = llm.generate(conv, ngram_embeds=ng_out["ngram_embeds"])
            assert llm_calls == 1
            # Single-token AR step
            conv[-1].value = torch.randn(1, 1, llm_cfg.hidden_size)
            conv[-1].meta["input_ids"] = torch.tensor([[5]])
            ng_step = ngram.generate(conv)
            assert ngram_calls == 2
            llm.generate(conv, ngram_embeds=ng_step["ngram_embeds"])
            assert llm_calls == 2
            # Multi-token speculative verify block (projects via text encoder's _project, not raw weights)
            from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.configuration import (
                DeepseekV41TextEncoderConfig,
            )
            from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.modeling import DeepseekV41TextEncoder

            te = DeepseekV41TextEncoder(
                DeepseekV41TextEncoderConfig(
                    vocab_size=32,
                    hidden_size=llm_cfg.hidden_size,
                    tie_word_embeddings=True,
                )
            ).eval()
            project_calls = 0
            orig_project = te._project

            def _spy_project(h):
                nonlocal project_calls
                project_calls += 1
                return orig_project(h)

            monkeypatch.setattr(te, "_project", _spy_project)
            conv[-1].value = torch.randn(1, 3, llm_cfg.hidden_size)
            conv[-1].meta["input_ids"] = torch.tensor([[6, 7, 8]])
            conv[-1].meta["dspark_spec_ids"] = torch.tensor([7, 8])
            ng_spec = ngram.generate(conv)
            llm.generate(
                conv,
                ngram_embeds=ng_spec["ngram_embeds"],
                dspark_sample_hiddens=te._sample_hidden_batch,
                dspark_sampling={"do_sample": False},
            )
            assert llm_calls == 3
            assert project_calls == 1

        # 4. MTP (speculative forward)
        mtp_kwargs = llm_cfg.to_dict()
        mtp_kwargs.pop("model_type", None)
        mtp_cfg = DeepseekV41MtpConfig(**mtp_kwargs)
        mtp = DeepseekV41Mtp(mtp_cfg).eval()
        mtp_calls = 0
        orig_mtp_fwd = mtp.forward

        def _spy_mtp(*a, **kw):
            nonlocal mtp_calls
            mtp_calls += 1
            return orig_mtp_fwd(*a, **kw)

        monkeypatch.setattr(mtp, "forward", _spy_mtp)
        mtp_conv = [
            ConversationItem(
                type="output",
                role="assistant",
                value=torch.randn(1, mtp_cfg.hidden_size),
                meta={"dspark_embeds": torch.randn(1, 2, mtp_cfg.hidden_size)},
            )
        ]
        with torch.no_grad():
            mtp.generate(
                mtp_conv,
                dspark_prefill_hiddens=prefill_out["dspark_prefill_hiddens"],
                dspark_prefill_positions=prefill_out["dspark_prefill_positions"],
            )
            mtp.generate(
                mtp_conv,
                dspark_step={
                    "draft_hiddens": [torch.randn(1, 1, mtp_cfg.hidden_size)],
                    "position": 4,
                    "accepted": 1,
                    "verified_block": False,
                    "dspark_start_id": torch.tensor([5]),
                    "dspark_accepted_ids": None,
                },
            )
            mtp.generate(
                mtp_conv,
                dspark_step={
                    "draft_hiddens": [torch.randn(1, 1, mtp_cfg.hidden_size)],
                    "position": 5,
                    "accepted": 1,
                    "verified_block": False,
                    "dspark_start_id": torch.tensor([6]),
                    "dspark_accepted_ids": None,
                },
            )
        assert mtp_calls == 1

    @pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="CUDA required for deepinfer op parity and autograd guard tests")
    def test_new_deepinfer_ops_match_eager_and_reject_requires_grad(self):
        from veomni.ops import VeomniOp
        from veomni.ops.kernels.linear.shared.deepinfer import has_triton

        if not has_triton():
            pytest.skip("Triton required for deepinfer ops")

        torch.manual_seed(17)
        device = torch.device(get_device_type())
        dtype = torch.bfloat16

        # 1. rms_norm / deepseek_v4 & unweighted
        x = torch.randn(2, 5, 128, device=device, dtype=dtype)
        w = torch.randn(128, device=device, dtype=dtype)
        op_rn_e = VeomniOp("rms_norm", "deepseek_v4", "eager")
        op_rn_d = VeomniOp("rms_norm", "deepseek_v4", "deepinfer")
        with torch.inference_mode():
            torch.testing.assert_close(op_rn_d(x, w, eps=1e-6), op_rn_e(x, w, eps=1e-6), atol=2e-2, rtol=2e-2)
            y_fused = op_rn_d(x, w, eps=1e-6, fuse_fp8_quant=True)
            torch.testing.assert_close(y_fused, op_rn_e(x, w, eps=1e-6), atol=2e-2, rtol=2e-2)
        with pytest.raises(RuntimeError, match="inference-only"):
            op_rn_d(x.clone().requires_grad_(True), w, eps=1e-6)

        op_uw_e = VeomniOp("rms_norm", "unweighted", "eager")
        op_uw_d = VeomniOp("rms_norm", "unweighted", "deepinfer")
        with torch.inference_mode():
            torch.testing.assert_close(op_uw_d(x, eps=1e-6), op_uw_e(x, eps=1e-6), atol=2e-2, rtol=2e-2)
        with pytest.raises(RuntimeError, match="inference-only"):
            op_uw_d(x.clone().requires_grad_(True), eps=1e-6)

        # 2. mhc / pre, collapse, post
        hc = 4
        hs = torch.randn(1, 4, hc, 64, device=device, dtype=dtype)
        mix = (2 + hc) * hc
        fn = torch.randn(mix, hc * 64, device=device, dtype=dtype) * 0.02
        scale = torch.ones(3, device=device, dtype=dtype)
        base = torch.zeros(mix, device=device, dtype=dtype)
        op_pre_e, op_pre_d = VeomniOp("mhc", "pre", "eager"), VeomniOp("mhc", "pre", "deepinfer")
        op_col_e, op_col_d = VeomniOp("mhc", "collapse", "eager"), VeomniOp("mhc", "collapse", "deepinfer")
        op_pst_e, op_pst_d = VeomniOp("mhc", "post", "eager"), VeomniOp("mhc", "post", "deepinfer")
        with torch.inference_mode():
            pre_e, post_e, comb_e = op_pre_e(hs, fn, scale, base, 1e-6, hc, 5, 1e-6, collapse=False)
            pre_d, post_d, comb_d = op_pre_d(hs, fn, scale, base, 1e-6, hc, 5, 1e-6, collapse=False)
            torch.testing.assert_close(pre_d, pre_e, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(post_d, post_e, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(comb_d, comb_e, atol=1e-2, rtol=1e-2)

            post_ce, comb_ce, col_ce = op_pre_e(hs, fn, scale, base, 1e-6, hc, 5, 1e-6, collapse=True)
            post_cd, comb_cd, col_cd = op_pre_d(hs, fn, scale, base, 1e-6, hc, 5, 1e-6, collapse=True)
            torch.testing.assert_close(post_cd, post_ce, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(comb_cd, comb_ce, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(col_cd, col_ce, atol=2e-2, rtol=2e-2)

            col_e = op_col_e(hs, pre_e)
            col_d = op_col_d(hs, pre_e)
            torch.testing.assert_close(col_d, col_e, atol=2e-2, rtol=2e-2)

            sub_out = torch.randn(1, 4, 64, device=device, dtype=dtype)
            pst_e = op_pst_e(sub_out, hs, post_e, comb_e)
            pst_d = op_pst_d(sub_out, hs, post_e, comb_e)
            torch.testing.assert_close(pst_d, pst_e, atol=2e-2, rtol=2e-2)

        with pytest.raises(RuntimeError, match="inference-only"):
            op_pre_d(hs.clone().requires_grad_(True), fn, scale, base, 1e-6, hc, 5, 1e-6, collapse=False)
        with pytest.raises(RuntimeError, match="inference-only"):
            op_col_d(hs.clone().requires_grad_(True), pre_e)
        with pytest.raises(RuntimeError, match="inference-only"):
            op_pst_d(sub_out.clone().requires_grad_(True), hs, post_e, comb_e)

        # 3. rope / deepseek_v4
        q_r = torch.randn(1, 4, 8, 64, device=device, dtype=dtype)
        cos = torch.randn(1, 4, 16, device=device, dtype=dtype)
        sin = torch.randn(1, 4, 16, device=device, dtype=dtype)
        op_rope_e = VeomniOp("rope", "deepseek_v4", "eager")
        op_rope_d = VeomniOp("rope", "deepseek_v4", "deepinfer")
        with torch.inference_mode():
            ref = op_rope_e(q_r.transpose(1, 2), cos, sin, unsqueeze_dim=1).transpose(1, 2)
            got = op_rope_d(q_r, cos, sin, unsqueeze_dim=2)
            torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)
        with pytest.raises(RuntimeError, match="inference-only"):
            op_rope_d(q_r.clone().requires_grad_(True), cos, sin, unsqueeze_dim=2)

        # 4. dsa_attention / deepseek_v4
        q_a = torch.randn(1, 3, 16, 64, device=device, dtype=dtype)
        ori_kv = torch.randn(1, 5, 64, device=device, dtype=dtype)
        cmp_kv = torch.randn(1, 4, 64, device=device, dtype=dtype)
        sink = torch.randn(16, device=device, dtype=torch.float32)
        pos_ids = torch.arange(3, device=device).unsqueeze(0)
        topk_idxs = torch.tensor(
            [[[0, 1, 2, 5, 6, -1], [0, 1, 2, 3, 7, 8], [1, 2, 3, 4, 5, 8]]],
            device=device,
            dtype=torch.int32,
        )
        op_att_e = VeomniOp("dsa_attention", "deepseek_v4", "eager")
        op_att_d = VeomniOp("dsa_attention", "deepseek_v4", "deepinfer")
        with torch.inference_mode():
            out_e = op_att_e(
                q_a, ori_kv, cmp_kv, sink, pos_ids, sliding_window=4, compress_ratio=2, topk_idxs=topk_idxs
            )
            out_d = op_att_d(
                q_a, ori_kv, cmp_kv, sink, pos_ids, sliding_window=4, compress_ratio=2, topk_idxs=topk_idxs
            )
            torch.testing.assert_close(out_d, out_e, atol=2e-2, rtol=2e-2)
        with pytest.raises(RuntimeError, match="inference-only"):
            op_att_d(
                q_a.clone().requires_grad_(True),
                ori_kv,
                cmp_kv,
                sink,
                pos_ids,
                sliding_window=4,
                compress_ratio=2,
                topk_idxs=topk_idxs,
            )

        # 5. dsa_indexer / deepseek_v41
        q_i = torch.randn(1, 3, 16, 64, device=device, dtype=dtype)
        k_i = torch.randn(1, 8, 64, device=device, dtype=dtype)
        w_i = torch.randn(1, 3, 16, device=device, dtype=dtype)
        rs = torch.zeros(3, device=device, dtype=torch.int32)
        re = torch.tensor([4, 6, 8], device=device, dtype=torch.int32)
        op_idx_e = VeomniOp("dsa_indexer", "deepseek_v41", "eager")
        op_idx_d = VeomniOp("dsa_indexer", "deepseek_v41", "deepinfer")
        with torch.inference_mode():
            idx_e, _, _ = op_idx_e(q_i, k_i, w_i, rs, re, 4)
            idx_d, _, _ = op_idx_d(q_i, k_i, w_i, rs, re, 4)
            assert torch.equal(idx_d, idx_e)
        with pytest.raises(RuntimeError, match="inference-only"):
            op_idx_d(q_i.clone().requires_grad_(True), k_i, w_i, rs, re, 4)

    def test_prefill_failure_retry_and_batched_decode_parity_long_prompt(self):
        torch.manual_seed(11)
        cfg = _tiny_llm_config(
            kv_source_layer_ids=[1, 3],
            index_source_layer_ids=[1, 3],
            candidate_source_layer_id=3,
            sliding_window=4,
            engram_layer_ids=[1],
        )
        engram_dim = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads * cfg.engram_head_dim
        prompt_embeds = torch.randn(6, cfg.hidden_size)
        ng = [torch.randn(1, 6, 1, engram_dim)]

        # 1. Failed prefill (missing ngram_embeds) must not publish a stale decode cache.
        llm = DeepseekV41Llm(cfg).eval()
        conv = [ConversationItem(type="text", value=prompt_embeds, role="user")]
        with torch.no_grad():
            with pytest.raises(ValueError, match="ngram_embeds"):
                llm.generate(conv, ngram_embeds=None)
            assert llm._decode_cache is None
            res = llm.generate(conv, ngram_embeds=ng)
            assert llm._decode_cache is not None
            assert llm._next_position == 6

        # 2. Batched prefill + subsequent decode must match per-position reference prefill + decode
        #    even when orig_len (6) > sliding_window (4).
        llm_ref = DeepseekV41Llm(cfg).eval()
        llm_ref.load_state_dict(llm.state_dict())
        conv_ref = [ConversationItem(type="text", value=prompt_embeds, role="user")]
        with torch.no_grad():
            ref_pre = llm_ref._prefill_per_position(conv_ref, ngram_embeds=ng)
            torch.testing.assert_close(
                res["conversation_list"][-1].value,
                ref_pre["conversation_list"][-1].value,
                atol=1e-4,
                rtol=1e-4,
            )
            step_tok = torch.randn(1, cfg.hidden_size)
            step_ng = [torch.randn(1, 1, 1, engram_dim)]
            step_conv = [ConversationItem(type="output", value=step_tok, role="assistant")]
            step_conv_ref = [ConversationItem(type="output", value=step_tok, role="assistant")]
            batched_step = llm.generate(step_conv, ngram_embeds=step_ng)
            ref_step = llm_ref.generate(step_conv_ref, ngram_embeds=step_ng)
            torch.testing.assert_close(
                batched_step["conversation_list"][-1].value,
                ref_step["conversation_list"][-1].value,
                atol=1e-4,
                rtol=1e-4,
            )

        # 3. _ensure_window_room must grow an allocated 0-row buffer when n_new > cap.
        cache = DeepseekV41AttentionCache(sliding_window=4)
        cache.window = torch.empty((1, 0, cfg.head_dim))
        assert cache._window_buf is not None and cache._window_buf.shape[1] == 68
        cache._ensure_window_room(69, torch.empty((1, 69, cfg.head_dim)))
        assert cache._window_buf.shape[1] >= 69

    @pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="CUDA required for deepinfer op edge-case tests")
    def test_deepinfer_ops_edge_cases_cuda(self):
        from veomni.ops import VeomniOp
        from veomni.ops.kernels.linear.shared.deepinfer import act_quant_ue8m0, has_triton

        if not has_triton():
            pytest.skip("Triton required for deepinfer op edge-case tests")

        torch.manual_seed(12)
        device = torch.device(get_device_type())

        # 1. rms_norm/deepseek_v4: broadcast weight [1], empty [2, 0], FP32 fuse_fp8_quant=True
        op_rms_e = VeomniOp("rms_norm", "deepseek_v4", "eager")
        op_rms_d = VeomniOp("rms_norm", "deepseek_v4", "deepinfer")
        with torch.inference_mode():
            x_128 = torch.randn(1, 128, device=device, dtype=torch.bfloat16)
            w_1 = torch.ones(1, device=device, dtype=torch.bfloat16) * 2.0
            torch.testing.assert_close(op_rms_d(x_128, w_1, eps=1e-6), op_rms_e(x_128, w_1, eps=1e-6))

            x_empty = torch.empty(2, 0, device=device, dtype=torch.bfloat16)
            w_empty = torch.empty(0, device=device, dtype=torch.bfloat16)
            assert op_rms_d(x_empty, w_empty, eps=1e-6).shape == (2, 0)

            x_fp32 = torch.ones(1, 128, device=device, dtype=torch.float32)
            w_fp32 = torch.full((128,), 1.063, device=device, dtype=torch.float32)
            y_fp32 = op_rms_d(x_fp32, w_fp32, eps=0.0, fuse_fp8_quant=True)
            assert not hasattr(y_fp32, "_fp8_quant_cache")
            torch.testing.assert_close(y_fp32, op_rms_e(x_fp32, w_fp32, eps=0.0), atol=1e-5, rtol=1e-5)

        # 2. rms_norm/unweighted: BF16 rounding order matches eager on [1, 6], eps=0
        op_urms_e = VeomniOp("rms_norm", "unweighted", "eager")
        op_urms_d = VeomniOp("rms_norm", "unweighted", "deepinfer")
        with torch.inference_mode():
            x_pair = torch.tensor([[1.0, 6.0]], device=device, dtype=torch.bfloat16)
            assert torch.equal(op_urms_d(x_pair, eps=0.0), op_urms_e(x_pair, eps=0.0))

        # 3. rope/deepseek_v4: HF layout inplace, empty h=0, overlapping rows, non-pow2 fallback
        op_rope_e = VeomniOp("rope", "deepseek_v4", "eager")
        op_rope_d = VeomniOp("rope", "deepseek_v4", "deepinfer")
        with torch.inference_mode():
            x_hf = torch.randn(2, 4, 3, 64, device=device, dtype=torch.bfloat16)
            cos_hf = torch.randn(2, 3, 16, device=device, dtype=torch.bfloat16)
            sin_hf = torch.randn(2, 3, 16, device=device, dtype=torch.bfloat16)
            ref_hf = op_rope_e(x_hf, cos_hf, sin_hf, unsqueeze_dim=1)
            x_hf_in = x_hf.clone()
            got_hf = op_rope_d(x_hf_in, cos_hf, sin_hf, unsqueeze_dim=1, inplace=True)
            assert got_hf is x_hf_in
            torch.testing.assert_close(x_hf_in, ref_hf, atol=2e-2, rtol=2e-2)

            x_zero_h = torch.empty(1, 4, 0, 64, device=device, dtype=torch.bfloat16)
            cos_4 = torch.randn(1, 4, 16, device=device, dtype=torch.bfloat16)
            sin_4 = torch.randn(1, 4, 16, device=device, dtype=torch.bfloat16)
            assert op_rope_d(x_zero_h, cos_4, sin_4, unsqueeze_dim=2).shape == (1, 4, 0, 64)

            base_row = torch.randn(1, 64, device=device, dtype=torch.bfloat16)
            base_snap = base_row.clone()
            exp_rows = base_row.expand(2, 64)
            cos_2 = torch.randn(2, 16, device=device, dtype=torch.bfloat16)
            sin_2 = torch.randn(2, 16, device=device, dtype=torch.bfloat16)
            got_exp = op_rope_d(exp_rows, cos_2, sin_2, inplace=True)
            assert torch.equal(base_row, base_snap)  # overlapping storage was not corrupted
            ref_exp = op_rope_e(
                exp_rows.contiguous().unsqueeze(0).unsqueeze(1), cos_2.unsqueeze(0), sin_2.unsqueeze(0)
            )
            torch.testing.assert_close(got_exp, ref_exp.squeeze(0).squeeze(0), atol=2e-2, rtol=2e-2)

            x_np2 = torch.randn(1, 4, 8, 64, device=device, dtype=torch.bfloat16)
            cos_12 = torch.randn(1, 4, 12, device=device, dtype=torch.bfloat16)
            sin_12 = torch.randn(1, 4, 12, device=device, dtype=torch.bfloat16)
            ref_np2 = op_rope_e(x_np2.transpose(1, 2), cos_12, sin_12, unsqueeze_dim=1).transpose(1, 2)
            got_np2 = op_rope_d(x_np2, cos_12, sin_12, unsqueeze_dim=2)
            torch.testing.assert_close(got_np2, ref_np2, atol=2e-2, rtol=2e-2)

        # 4. dsa_attention/deepseek_v4: shared position batch expansion & transposed [2, 1, 16, 64] stride
        op_att_e = VeomniOp("dsa_attention", "deepseek_v4", "eager")
        op_att_d = VeomniOp("dsa_attention", "deepseek_v4", "deepinfer")
        with torch.inference_mode():
            q_b2 = torch.randn(2, 3, 16, 64, device=device, dtype=torch.bfloat16)
            kv_b2 = torch.randn(2, 4, 64, device=device, dtype=torch.bfloat16)
            sink_16 = torch.randn(16, device=device, dtype=torch.float32)
            pos_shared = torch.arange(3, device=device).unsqueeze(0)  # [1, 3] shared across B=2
            out_e = op_att_e(q_b2, kv_b2, None, sink_16, pos_shared, sliding_window=4, compress_ratio=2)
            out_d = op_att_d(q_b2, kv_b2, None, sink_16, pos_shared, sliding_window=4, compress_ratio=2)
            torch.testing.assert_close(out_d, out_e, atol=2e-2, rtol=2e-2)

            q_t = torch.randn(1, 2, 16, 64, device=device, dtype=torch.bfloat16).transpose(0, 1)  # [2, 1, 16, 64]
            assert q_t.is_contiguous() and q_t.stride(0) != q_t.stride(1)
            pos_t = torch.zeros(2, 1, device=device, dtype=torch.long)
            out_te = op_att_e(q_t, kv_b2, None, sink_16, pos_t, sliding_window=4, compress_ratio=2)
            out_td = op_att_d(q_t, kv_b2, None, sink_16, pos_t, sliding_window=4, compress_ratio=2)
            torch.testing.assert_close(out_td, out_te, atol=2e-2, rtol=2e-2)

            with pytest.raises(ValueError, match="topk_idxs"):
                op_att_d(
                    q_b2,
                    kv_b2,
                    None,
                    sink_16,
                    pos_shared,
                    sliding_window=4,
                    compress_ratio=2,
                    topk_idxs=torch.zeros(3, 3, 4, device=device, dtype=torch.int32),
                )

            # Fully masked row with very negative finite sink must return zero, not NaN.
            q_1 = torch.randn(1, 1, 16, 64, device=device, dtype=torch.bfloat16)
            kv_1 = torch.randn(1, 2, 64, device=device, dtype=torch.bfloat16)
            sink_neg = torch.full((16,), -2e9, device=device, dtype=torch.float32)
            out_mask = op_att_d(
                q_1,
                kv_1,
                None,
                sink_neg,
                torch.zeros(1, 1, device=device, dtype=torch.long),
                sliding_window=4,
                compress_ratio=2,
                topk_idxs=torch.full((1, 1, 1), -1, device=device, dtype=torch.int32),
            )
            assert torch.isfinite(out_mask).all() and (out_mask == 0).all()

            # Shared [1, 3] position_ids with [2, 3] compressed candidate ranges.
            from veomni.ops.kernels.dsa.sparse_indices import CompressedCandidates

            cmp_b2 = torch.randn(2, 2, 64, device=device, dtype=torch.bfloat16)
            cands = CompressedCandidates(
                range_starts=torch.zeros(2, 3, device=device, dtype=torch.int32),
                range_ends=torch.ones(2, 3, device=device, dtype=torch.int32),
            )
            out_ce = op_att_e(
                q_b2,
                kv_b2,
                cmp_b2,
                sink_16,
                pos_shared.expand(2, -1),
                sliding_window=4,
                compress_ratio=2,
                candidates=cands,
            )
            out_cd = op_att_d(
                q_b2, kv_b2, cmp_b2, sink_16, pos_shared, sliding_window=4, compress_ratio=2, candidates=cands
            )
            torch.testing.assert_close(out_cd, out_ce, atol=2e-2, rtol=2e-2)

            # Production head_dim=512 with HAS_KV2=True must fit within SM80/A100 shared memory.
            q_512 = torch.randn(1, 2, 16, 512, device=device, dtype=torch.bfloat16)
            ori_512 = torch.randn(1, 8, 512, device=device, dtype=torch.bfloat16)
            cmp_512 = torch.randn(1, 8, 512, device=device, dtype=torch.bfloat16)
            pos_512 = torch.arange(2, device=device).unsqueeze(0)
            idxs_512 = torch.arange(16, device=device, dtype=torch.int32).view(1, 1, 16).expand(1, 2, 16).contiguous()
            out_512_e = op_att_e(
                q_512, ori_512, cmp_512, sink_16, pos_512, sliding_window=8, compress_ratio=4, topk_idxs=idxs_512
            )
            out_512_d = op_att_d(
                q_512, ori_512, cmp_512, sink_16, pos_512, sliding_window=8, compress_ratio=4, topk_idxs=idxs_512
            )
            torch.testing.assert_close(out_512_d, out_512_e, atol=2e-2, rtol=2e-2)

        # 5. mhc/collapse: broadcast gate shape [1, 1, 4] for [2, 1, 4, 64]
        op_col_e = VeomniOp("mhc", "collapse", "eager")
        op_col_d = VeomniOp("mhc", "collapse", "deepinfer")
        with torch.inference_mode():
            hs_b2 = torch.randn(2, 1, 4, 64, device=device, dtype=torch.bfloat16)
            pre_b1 = torch.randn(1, 1, 4, device=device, dtype=torch.float32)
            torch.testing.assert_close(op_col_d(hs_b2, pre_b1), op_col_e(hs_b2, pre_b1), atol=1e-2, rtol=1e-2)

        # 6. rms_norm/deepseek_v4 fused FP8 quant matches standalone quantize_act_fp8_1x32 bit-for-bit
        from veomni.utils.device import get_gpu_compute_capability

        if torch.version.hip is None and get_gpu_compute_capability(device) >= 89:
            with torch.inference_mode():
                x_bf16 = torch.randn(2, 128, device=device, dtype=torch.bfloat16)
                w_bf16 = torch.randn(128, device=device, dtype=torch.bfloat16)
                w_bf16[:32] = 2.0**-20  # exercise 1e-4 amax floor parity
                y_fused = op_rms_d(x_bf16, w_bf16, eps=1e-6, fuse_fp8_quant=True)
                q_fused, s_fused = y_fused._fp8_quant_cache
                q_ref, s_ref = act_quant_ue8m0(y_fused.view(-1, 128))
                assert torch.equal(q_fused.view(torch.uint8), q_ref.view(torch.uint8))
                assert torch.equal(s_fused.view(torch.uint8), s_ref.view(torch.uint8))

        # 7. dsa_indexer/deepseek_v41 chunked prefill (> INDEXER_QUERY_CHUNK) matches eager
        from veomni.ops.kernels.dsa.indexer.deepseek_v41 import eager as idx_eager

        seq_chunked = idx_eager.INDEXER_QUERY_CHUNK + 44
        num_keys = 128
        q_big = torch.randn(1, seq_chunked, 16, 64, device=device, dtype=torch.bfloat16)
        k_big = torch.randn(1, num_keys, 64, device=device, dtype=torch.bfloat16)
        w_big = torch.randn(1, seq_chunked, 16, device=device, dtype=torch.bfloat16)
        rs_big = torch.zeros(seq_chunked, device=device, dtype=torch.int32)
        re_big = torch.linspace(16, num_keys, seq_chunked, device=device).to(torch.int32)
        op_idx_e = VeomniOp("dsa_indexer", "deepseek_v41", "eager")
        op_idx_d = VeomniOp("dsa_indexer", "deepseek_v41", "deepinfer")
        with torch.inference_mode():
            idx_e, _, emit_e = op_idx_e(
                q_big,
                k_big,
                w_big,
                rs_big,
                re_big,
                16,
                candidate_block_size=16,
                candidate_topk_blocks=4,
                is_candidate_source=True,
            )
            idx_d, _, emit_d = op_idx_d(
                q_big,
                k_big,
                w_big,
                rs_big,
                re_big,
                16,
                candidate_block_size=16,
                candidate_topk_blocks=4,
                is_candidate_source=True,
            )
            assert torch.equal(idx_d, idx_e)
            assert emit_e is not None and emit_d is not None and torch.equal(emit_d, emit_e)

            idx_ce, _, _ = op_idx_e(
                q_big,
                k_big,
                w_big,
                rs_big,
                re_big,
                16,
                candidate_block_size=16,
                candidate_topk_blocks=4,
                candidates=emit_e,
            )
            idx_cd, _, _ = op_idx_d(
                q_big,
                k_big,
                w_big,
                rs_big,
                re_big,
                16,
                candidate_block_size=16,
                candidate_topk_blocks=4,
                candidates=emit_d,
            )
            assert torch.equal(idx_cd, idx_ce)
