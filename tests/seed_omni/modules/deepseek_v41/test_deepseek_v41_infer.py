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

"""Focused SeedOmni inference FSM, decode-cache, and DeepInfer policy tests for DeepSeek-V4.1-Flash."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.seed_omni.modules.deepseek_v41.test_deepseek_v41_modules import (
    tiny_llm_config,
    tiny_ngram_config,
    tiny_vision_config,
)
from tests.tools.launch_utils import spawn_with_rendezvous
from veomni.models.seed_omni.graphs.generation_graph import FSM_SIGNAL_KEY, GenerationGraph
from veomni.models.seed_omni.modules.deepseek_v41.checkpoint_tensor_converter import (
    _llm_uses_bf16_gemm_ops,
    quantized_storage_dtype,
    shrink_layer_schedule,
)
from veomni.models.seed_omni.modules.deepseek_v41.llm.configuration import DeepseekV41LlmConfig
from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import (
    DeepseekV41DecodeCache,
    DeepseekV41Llm,
    decode_backbone_block,
    decode_backbone_step,
)
from veomni.models.seed_omni.modules.deepseek_v41.mtp.configuration import DeepseekV41MtpConfig
from veomni.models.seed_omni.modules.deepseek_v41.mtp.modeling import DeepseekV41Mtp
from veomni.models.seed_omni.modules.deepseek_v41.ngram.modeling import (
    DeepseekV41Ngram,
    DeepseekV41NgramCache,
    ngram_lookup_step,
)
from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.configuration import DeepseekV41TextEncoderConfig
from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.modeling import SIGNAL_TEXT_DONE, DeepseekV41TextEncoder
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.utils.device import IS_CUDA_AVAILABLE, get_device_type


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

REPO_ROOT = Path(__file__).resolve().parents[4]
INFER_CONFIG_DIR = REPO_ROOT / "configs/seed_omni/DeepSeek/deepseek_v41_flash/infer"
_QUANT_SCHEME = {"weight_block_size": [32, 32], "scale_fmt": "ue8m0", "dtype": "fp8_e4m3"}


def _infer_llm_config(**overrides) -> DeepseekV41LlmConfig:
    schedule = shrink_layer_schedule(4, n_draft=1)
    schedule.pop("kept_layer_ids", None)
    defaults = dict(
        dsa_indexer_loss=False,
        dspark_block_size=2,
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=2,
        dspark_markov_rank=16,
        **schedule,
    )
    defaults.update(overrides)
    return tiny_llm_config(**defaults)


def _infer_mtp_config(llm_cfg: DeepseekV41LlmConfig) -> DeepseekV41MtpConfig:
    return DeepseekV41MtpConfig(**{k: v for k, v in llm_cfg.to_dict().items() if k != "model_type"})


def _two_rank_sampling_worker(rank: int, endpoint) -> None:
    import torch.distributed as dist

    dist.init_process_group(backend="gloo", store=endpoint.connect(), rank=rank, world_size=2)
    try:
        torch.manual_seed(0)
        cfg = DeepseekV41TextEncoderConfig(vocab_size=32, hidden_size=16, eos_token_id=2, dspark_block_size=2)
        te = DeepseekV41TextEncoder(cfg).eval()
        torch.manual_seed(100 + rank * 997)
        with torch.no_grad():
            tokens = [te._sample_token(torch.zeros(1, 1, 16), do_sample=True) for _ in range(8)]
            batch = te._sample_hidden_batch(
                torch.zeros(1, 4, 16), {"temperature": 1.0, "top_p": 1.0, "do_sample": True}
            )
        gathered: list[object] = [None, None]
        dist.all_gather_object(gathered, (tokens, batch))
        assert gathered[0] == gathered[1] and len(set(tokens)) > 1
    finally:
        dist.destroy_process_group()


class TestInferGraphAndConfigs:
    def test_graph_infer_yaml_loads_and_orders_nodes(self):
        graph = GenerationGraph(yaml.safe_load((INFER_CONFIG_DIR / "graph_infer.yaml").read_text()))
        assert graph.initial_state == "prompt_encode" and set(graph.state_names) == {
            "prompt_encode",
            "text_ar",
            "done",
        }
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
        from veomni.arguments.omni_arguments_types import (
            OmniArguments,
            _to_module_global_args,
            build_omni_module_runtime_args,
        )
        from veomni.arguments.omni_parser import parse_omni_args

        monkeypatch.chdir(REPO_ROOT)
        argv = ["infer_omni.py", str(INFER_CONFIG_DIR / "base.yaml")]
        if overlay is not None:
            argv.extend(["--model.model_config.modules", str(INFER_CONFIG_DIR / overlay)])
        monkeypatch.setattr(sys, "argv", argv)

        args = parse_omni_args(OmniArguments, preload_path_fields=("model.model_config.modules",))
        assert args.model.launcher_config("infer_type") == "vision_understanding"
        mods = build_omni_module_runtime_args(
            _to_module_global_args(args.model),
            args.model.model_path,
            args.model.launcher_config("modules"),
            for_inference=True,
        )
        assert mods["deepseek_v41_vision"].ops_implementation.attn_implementation == "veomni_sdpa"
        for key in ("deepseek_v41_llm", "deepseek_v41_mtp"):
            ops = mods[key].ops_implementation
            assert (ops.linear_implementation, ops.gated_mlp_implementation, ops.moe_implementation) == (
                "deepinfer",
            ) * 3
        for mod_args in mods.values():
            fsdp = mod_args.accelerator.fsdp_config
            if fsdp.extra_parallel_only:
                assert not fsdp.offload and fsdp.mixed_precision.enable is False


class TestDecodeCacheAndGenerate:
    def test_ngram_incremental_lookup_matches_whole_and_rollback(self):
        torch.manual_seed(0)
        cfg = tiny_ngram_config([1])
        ngram = DeepseekV41Ngram(cfg).eval()
        ngram.token_map.copy_(torch.arange(cfg.vocab_size) % cfg.compressed_vocab_size)
        ids = torch.randint(1, cfg.vocab_size, (1, 10))
        mask = torch.ones_like(ids, dtype=torch.bool)
        mask[0, 3:5] = False

        with torch.no_grad():
            whole = ngram(ids, token_mask=mask)["ngram_embeds"][0]
            cache = DeepseekV41NgramCache.from_config(cfg)
            parts = [ngram_lookup_step(ngram, ids[:, :6], cache, mask[:, :6])["ngram_embeds"][0]]
            snap = cache.snapshot()
            ngram_lookup_step(ngram, torch.tensor([[cfg.vocab_size - 1]]), cache)
            cache.restore(snap)
            for pos in range(6, 10):
                parts.append(
                    ngram_lookup_step(ngram, ids[:, pos : pos + 1], cache, mask[:, pos : pos + 1])["ngram_embeds"][0]
                )
                assert cache.history.shape[1] <= cfg.max_ngram_size - 1
            assert torch.equal(whole, torch.cat(parts, dim=1))

    def test_backbone_decode_step_and_block_rollback_match_prefill(self):
        torch.manual_seed(1)
        cfg = _infer_llm_config()
        backbone = DeepseekV41Llm(cfg).eval().model
        engram_dim = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads * cfg.engram_head_dim
        hidden = torch.randn(1, 10, cfg.hidden_size)
        pos = torch.arange(10).unsqueeze(0)
        ngrams = [torch.randn(1, 10, 1, engram_dim) for _ in cfg.engram_layer_ids]

        with torch.no_grad():
            full_out = backbone(hidden, pos, ngram_embeds=ngrams)["hidden_states"]

            c_step = DeepseekV41DecodeCache.empty(cfg)
            outs = [
                backbone(hidden[:, :6], pos[:, :6], ngram_embeds=[g[:, :6] for g in ngrams], capture=c_step.layers)[
                    "hidden_states"
                ]
            ]
            for t in range(6, 10):
                outs.append(
                    decode_backbone_step(
                        backbone, hidden[:, t : t + 1], t, c_step, ngram_embeds=[g[:, t : t + 1] for g in ngrams]
                    )
                )
            torch.testing.assert_close(torch.cat(outs, dim=1), full_out, atol=1e-4, rtol=1e-4)

            c_blk = DeepseekV41DecodeCache.empty(cfg)
            backbone(hidden[:, :6], pos[:, :6], ngram_embeds=[g[:, :6] for g in ngrams], capture=c_blk.layers)
            blk_h, fin1 = decode_backbone_block(
                backbone, hidden[:, 6:10], 6, c_blk, ngram_embeds=[g[:, 6:10] for g in ngrams]
            )
            torch.testing.assert_close(blk_h, full_out[:, 6:10], atol=1e-4, rtol=1e-4)
            fin1(2)
            tail_h, fin2 = decode_backbone_block(
                backbone, hidden[:, 8:10], 8, c_blk, ngram_embeds=[g[:, 8:10] for g in ngrams]
            )
            fin2(2)
            torch.testing.assert_close(tail_h, full_out[:, 8:10], atol=1e-4, rtol=1e-4)

    def test_mtp_verified_block_matches_single_token_spec_alignment(self):
        """Verified-block drafting aligns main KV and draft rotary positions identically to AR steps."""
        torch.manual_seed(7)
        cfg = _infer_llm_config(sliding_window=8)
        mtp_cfg = _infer_mtp_config(cfg)
        mtp_ar, mtp_blk = DeepseekV41Mtp(mtp_cfg).eval(), DeepseekV41Mtp(mtp_cfg).eval()
        mtp_blk.load_state_dict(mtp_ar.state_dict())

        n_tgt = len(cfg.dspark_target_layer_ids)
        prefill_h = [torch.randn(1, 4, cfg.hidden_size) for _ in range(n_tgt)]
        prefill_pos = torch.arange(4).unsqueeze(0)
        h4, h5, h6 = [[torch.randn(1, 1, cfg.hidden_size) for _ in range(n_tgt)] for _ in range(3)]
        e4, e5, e6 = [torch.randn(1, mtp_cfg.dspark_block_size, cfg.hidden_size) for _ in range(3)]

        def _conv(embeds: torch.Tensor) -> list[ConversationItem]:
            return [
                ConversationItem(
                    type="output",
                    value=torch.zeros(1, cfg.hidden_size),
                    role="assistant",
                    meta={"dspark_embeds": embeds},
                )
            ]

        def _step(h: list[torch.Tensor], pos: int, accepted: int, verified: bool, tok: int) -> dict:
            return {
                "draft_hiddens": h,
                "position": pos,
                "accepted": accepted,
                "verified_block": verified,
                "dspark_start_id": torch.tensor([tok]),
            }

        with torch.no_grad():
            for mod in (mtp_ar, mtp_blk):
                mod.generate(_conv(e4), dspark_prefill_hiddens=prefill_h, dspark_prefill_positions=prefill_pos)
            mtp_ar.generate(_conv(e4), dspark_step=_step(h4, 4, 1, False, 1))
            out_ar5 = mtp_ar.generate(_conv(e5), dspark_step=_step(h5, 5, 1, False, 2))
            h45 = [torch.cat([a, b], dim=1) for a, b in zip(h4, h5, strict=True)]
            out_blk5 = mtp_blk.generate(_conv(e5), dspark_step=_step(h45, 4, 2, True, 2))
            torch.testing.assert_close(out_blk5["dspark_hiddens"], out_ar5["dspark_hiddens"], atol=1e-5, rtol=1e-5)

            out_ar6 = mtp_ar.generate(_conv(e6), dspark_step=_step(h6, 6, 1, False, 3))
            out_blk6 = mtp_blk.generate(_conv(e6), dspark_step=_step(h6, 6, 1, False, 3))
            torch.testing.assert_close(out_blk6["dspark_hiddens"], out_ar6["dspark_hiddens"], atol=1e-5, rtol=1e-5)
            assert callable(out_blk6["dspark_markov_logits"])

    def test_speculative_verification_respects_max_new_tokens_budget(self):
        te = DeepseekV41TextEncoder(
            DeepseekV41TextEncoderConfig(
                vocab_size=32, hidden_size=16, eos_token_id=2, dspark_block_size=3, dspark_noise_token_id=31
            )
        ).eval()
        te._tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: " ".join(map(str, ids)))
        te._prompt_encoded, te._text_token_cache, te._dspark_queue = True, [5], [7, 8, 9]
        conv = [
            ConversationItem(type="output", value=torch.randn(1, 16), role="assistant", meta={"dspark_sampled_id": 7})
        ]
        gen = te.generate(conv, generation_kwargs={"max_new_tokens": 3, "do_sample": False})
        assert FSM_SIGNAL_KEY not in gen and conv[-1].meta["dspark_spec_ids"].tolist() == [8]
        draft = te.draft(
            conv, generation_kwargs={"max_new_tokens": 3, "do_sample": False}, dspark_accepted_ids=torch.tensor([8, 9])
        )
        assert draft[FSM_SIGNAL_KEY] == SIGNAL_TEXT_DONE and draft["generated"]["meta"]["token_ids"] == [5, 7, 8]

    @pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="cpu"))
    def test_text_encoder_sampled_decode_broadcasts_across_two_ranks(self):
        """Sampled decode agrees across ranks via rank-0 broadcast using ``spawn_with_rendezvous``."""
        spawn_with_rendezvous(_two_rank_sampling_worker, nprocs=2)

    def test_omni_fsm_end_to_end_generation(self):
        """End-to-end ``OmniModel`` FSM on ``graph_infer.yaml`` handles 1-token and multi-token generation."""
        from veomni.models.seed_omni.configuration_omni import OmniConfig
        from veomni.models.seed_omni.modeling_omni import OmniModel
        from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.processing import DeepseekV41ChatTemplate
        from veomni.models.seed_omni.modules.deepseek_v41.vision.modeling import DeepseekV41VisionEncoder

        torch.manual_seed(17)
        llm_cfg = _infer_llm_config(sliding_window=8)
        mtp_cfg = _infer_mtp_config(llm_cfg)
        te_cfg = DeepseekV41TextEncoderConfig(
            vocab_size=llm_cfg.vocab_size,
            hidden_size=llm_cfg.hidden_size,
            eos_token_id=llm_cfg.vocab_size - 1,
            dspark_block_size=mtp_cfg.dspark_block_size,
            dspark_noise_token_id=llm_cfg.vocab_size - 2,
        )
        te = DeepseekV41TextEncoder(te_cfg).eval()
        te._chat_template = DeepseekV41ChatTemplate
        te._tokenizer = SimpleNamespace(decode=lambda ids, **_: ",".join(map(str, ids)))
        with torch.no_grad():
            te.lm_head.weight.zero_()
            te.lm_head.weight[5].fill_(1.0)
        ngram = DeepseekV41Ngram(tiny_ngram_config(llm_cfg.engram_layer_ids)).eval()
        with torch.no_grad():
            ngram.token_map.copy_(torch.arange(llm_cfg.vocab_size) % ngram.config.compressed_vocab_size)
        modules = {
            "deepseek_v41_vision": DeepseekV41VisionEncoder(tiny_vision_config()).eval(),
            "deepseek_v41_ngram": ngram,
            "deepseek_v41_text_encoder": te,
            "deepseek_v41_llm": DeepseekV41Llm(llm_cfg).eval(),
            "deepseek_v41_mtp": DeepseekV41Mtp(mtp_cfg).eval(),
        }
        infer_graph = yaml.safe_load((INFER_CONFIG_DIR / "graph_infer.yaml").read_text())
        omni = OmniModel(
            OmniConfig(
                _module_entries={k: {"model_path": k} for k in modules},
                training_graphs={},
                generation_graphs={"vision_understanding": infer_graph},
                infer_type="vision_understanding",
            ),
            modules,
        ).eval()
        prompt = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        for max_new in (1, 3):
            omni.reset()
            conv = [ConversationItem(type="text", value=prompt.clone(), role="user", meta={"input_ids": prompt})]
            out = omni.generate(
                {"conversation_list": conv}, generation_kwargs={"max_new_tokens": max_new, "do_sample": False}
            )
            assert len(out) == 1 and len(out[0]["meta"]["token_ids"]) == max_new and omni.generation_graph.is_done()

    @pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
    @pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="CUDA required for deepinfer decode-cache parity")
    def test_cuda_deepinfer_decode_block_matches_prefill(self):
        """End-to-end ``deepinfer`` (RMSNorm/mHC/RoPE/DSA) decode & rollback match full prefill on CUDA."""
        pytest.importorskip("triton")
        device = torch.device(get_device_type())
        torch.manual_seed(3)
        cfg = _infer_llm_config(
            head_dim=64,
            qk_rope_head_dim=16,
            index_n_heads=16,
            index_head_dim=64,
            ops_implementation={
                "rms_norm_implementation": "deepinfer",
                "mhc_implementation": "deepinfer",
                "rotary_pos_emb_implementation": "deepinfer",
                "dsa_attention_implementation": "deepinfer",
                "dsa_indexer_implementation": "deepinfer",
                "kv_round_implementation": "none",
                "gated_mlp_implementation": "eager",
                "moe_implementation": "eager",
            },
        )
        backbone = DeepseekV41Llm(cfg).to(device=device, dtype=torch.bfloat16).eval().model
        engram_dim = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads * cfg.engram_head_dim
        hidden = torch.randn(1, 12, cfg.hidden_size, device=device, dtype=torch.bfloat16)
        pos = torch.arange(12, device=device).unsqueeze(0)
        ngrams = [torch.randn(1, 12, 1, engram_dim, device=device, dtype=torch.bfloat16) for _ in cfg.engram_layer_ids]

        with torch.no_grad():
            full_out = backbone(hidden, pos, ngram_embeds=ngrams)["hidden_states"]
            cache = DeepseekV41DecodeCache.empty(cfg)
            backbone(hidden[:, :8], pos[:, :8], ngram_embeds=[g[:, :8] for g in ngrams], capture=cache.layers)
            blk_h, fin1 = decode_backbone_block(
                backbone, hidden[:, 8:12], 8, cache, ngram_embeds=[g[:, 8:12] for g in ngrams]
            )
            fin1(2)
            tail_h, fin2 = decode_backbone_block(
                backbone, hidden[:, 10:12], 10, cache, ngram_embeds=[g[:, 10:12] for g in ngrams]
            )
            fin2(2)
            torch.testing.assert_close(blk_h, full_out[:, 8:12], atol=5e-2, rtol=5e-2)
            torch.testing.assert_close(tail_h, full_out[:, 10:12], atol=5e-2, rtol=5e-2)


class TestDeepInferStoragePolicy:
    def test_deepinfer_storage_policy_and_validation(self):
        all_di = {f"{k}_implementation": "deepinfer" for k in ("linear", "gated_mlp", "moe")}
        cfg_infer = _infer_llm_config(weight_quantization=_QUANT_SCHEME, ops_implementation=all_di)
        cfg_infer.validate_build_prerequisites()
        assert not _llm_uses_bf16_gemm_ops(cfg_infer) and quantized_storage_dtype(cfg_infer) == torch.float8_e4m3fn

        cfg_eager = _infer_llm_config(
            weight_quantization=_QUANT_SCHEME, ops_implementation={"linear_implementation": "eager"}
        )
        cfg_eager.validate_build_prerequisites()
        assert _llm_uses_bf16_gemm_ops(cfg_eager) and quantized_storage_dtype(cfg_eager) is None

        cfg_unset = _infer_llm_config(weight_quantization=_QUANT_SCHEME, ops_implementation={})
        assert quantized_storage_dtype(cfg_unset) == torch.float8_e4m3fn
        with pytest.raises(ValueError, match="all GEMM ops"):
            cfg_unset.validate_build_prerequisites()
        with pytest.raises(ValueError, match="weight_quantization is not set"):
            _infer_llm_config(weight_quantization=None, ops_implementation=all_di).validate_build_prerequisites()

    @pytest.mark.parametrize(
        "ops_implementation",
        [
            {"linear_implementation": "deepinfer"},
            {
                "linear_implementation": "deepinfer",
                "gated_mlp_implementation": "deepinfer",
                "moe_implementation": "eager",
            },
            {
                "linear_implementation": {
                    "name": "deepinfer",
                    "overrides": [{"site": r"layers\.0\.q_a_proj", "name": "eager"}],
                },
                "gated_mlp_implementation": "deepinfer",
                "moe_implementation": "deepinfer",
            },
        ],
    )
    def test_partial_or_mixed_deepinfer_gemm_ops_rejected_up_front(self, ops_implementation):
        cfg_llm = _infer_llm_config(weight_quantization=_QUANT_SCHEME, ops_implementation=ops_implementation)
        for cfg in (cfg_llm, _infer_mtp_config(cfg_llm)):
            with pytest.raises(ValueError, match="cannot mix 'deepinfer'"):
                cfg.validate_build_prerequisites()
            with pytest.raises(ValueError, match="cannot mix 'deepinfer'"):
                quantized_storage_dtype(cfg)
