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

"""Core module unit tests, generate->forward contracts, and training/inference parity for Qwen4 SeedOmni."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List

import pytest
import torch
import torch.nn.functional as F
import yaml
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

import veomni.models.seed_omni.modules  # noqa: F401
from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import eager_ops_config
from veomni.models.configuration_base import as_veomni_config
from veomni.models.seed_omni.graphs.generation_graph import GenerationGraph
from veomni.models.seed_omni.graphs.training_graph import TrainingGraph
from veomni.models.seed_omni.modules.qwen4.llm import Qwen4LLM, Qwen4LLMConfig
from veomni.models.seed_omni.modules.qwen4.mtp import Qwen4MTP, Qwen4MTPConfig
from veomni.models.seed_omni.modules.qwen4.ple import Qwen4PLEConfig, Qwen4PLEModule
from veomni.models.seed_omni.modules.qwen4.text_encoder import Qwen4TextEncoder, Qwen4TextEncoderConfig
from veomni.models.seed_omni.modules.qwen4.text_encoder.modeling import _QWEN4_INPUT_IDS, _build_mtp_shift_labels
from veomni.models.seed_omni.modules.qwen4.vision import Qwen4VisionEncoder, Qwen4VisionEncoderConfig
from veomni.models.seed_omni.modules.qwen4.vision.processing import _OMNI_GRID, Qwen4VisionPreprocessor
from veomni.models.seed_omni.utils.conversation import _OMNI_TOKEN_LEN, ConversationItem
from veomni.models.transformers.qwen4_exp import modeling_qwen4_exp
from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextModel
from veomni.utils.constants import IGNORE_INDEX


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

QWEN4_VISION = "qwen4_vision"
QWEN4_TEXT_ENCODER = "qwen4_text_encoder"
QWEN4_PLE = "qwen4_ple"
QWEN4_LLM = "qwen4_llm"
QWEN4_MTP = "qwen4_mtp"

CONFIG_DIR = Path(__file__).resolve().parents[4] / "configs" / "seed_omni" / "Qwen" / "qwen4"


class FakeTokenizer:
    bos_token = None
    bos_token_id = None
    eos_token = "<|im_end|>"
    eos_token_id = 1
    pad_token_id = 0

    def convert_tokens_to_ids(self, token: str) -> int:
        return {
            "<|im_start|>": 2,
            "<|im_end|>": 1,
            "<|endoftext|>": 0,
            "<|vision_start|>": 3,
            "<|vision_end|>": 4,
        }.get(token, -1)

    def decode(self, ids, **kwargs) -> str:
        del kwargs
        return " ".join(str(i) for i in ids)


def tiny_qwen4_text_config(**overrides: Any) -> Qwen4ExpTextConfig:
    kwargs: Dict[str, Any] = dict(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=2,
        eos_token_id=1,
        output_gate_type="sigmoid",
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=2,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.5,
            "rope_theta": 10000.0,
            "rope_type": "default",
        },
        partial_rotary_factor=0.5,
        attention_dropout=0.0,
        use_cache=True,
    )
    kwargs.update(overrides)
    cfg = Qwen4ExpTextConfig(**kwargs)
    as_veomni_config(cfg, validate=False)._set_ops_implementation(eager_ops_config())
    return cfg


def tiny_vision_dict(out_hidden_size: int = 64) -> Dict[str, Any]:
    return {
        "model_type": "qwen4_moe_vision",
        "depth": 2,
        "hidden_size": 32,
        "hidden_act": "gelu_pytorch_tanh",
        "intermediate_size": 64,
        "num_heads": 4,
        "in_channels": 3,
        "patch_size": 4,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "out_hidden_size": out_hidden_size,
        "num_position_embeddings": 16,
        "deepstack_visual_indexes": [],
        "initializer_range": 0.02,
    }


def build_tiny_qwen4_suite(
    *,
    seed: int = 42,
    freeze_ple: bool = False,
    frozen_ple_dtype: str | None = None,
    freeze_mtp: bool = False,
    detach_backbone: bool = False,
    detach_lm_head: bool = False,
    mtp_loss_weight: float = 0.3,
    text_overrides: Dict[str, Any] | None = None,
) -> Dict[str, torch.nn.Module]:
    torch.manual_seed(seed)
    text_cfg = tiny_qwen4_text_config(**(text_overrides or {}))
    text_dict = text_cfg.to_dict()
    text_dict["mtp"] = {"num_hidden_layers": 1, "layer_types": ["full_attention"], "rope_theta": 10000000}
    ops = eager_ops_config()

    vis_cfg = Qwen4VisionEncoderConfig(vision_config=tiny_vision_dict(text_cfg.hidden_size))
    as_veomni_config(vis_cfg, validate=False)._set_ops_implementation(ops)
    txt_cfg = Qwen4TextEncoderConfig(
        vocab_size=text_cfg.vocab_size,
        hidden_size=text_cfg.hidden_size,
        tie_word_embeddings=False,
        eos_token_id=text_cfg.eos_token_id,
        mtp_loss_weight=mtp_loss_weight,
        detach_lm_head=detach_lm_head,
    )
    as_veomni_config(txt_cfg, validate=False)._set_ops_implementation(ops)
    ple_cfg = Qwen4PLEConfig(
        vocab_size=text_cfg.vocab_size,
        hidden_size=text_cfg.hidden_size,
        ple_embed_dim=text_cfg.ple_embed_dim,
        ple_layer_ids=list(text_cfg.ple_layer_ids),
        ngram_size=text_cfg.ngram_size,
        heads_per_ngram=text_cfg.heads_per_ngram,
        ngram_vocab_size_base=text_cfg.ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by=text_cfg.make_ngram_vocab_size_divisible_by,
        split_ngram_parts=text_cfg.split_ngram_parts,
        eos_token_id=text_cfg.eos_token_id,
        image_token_id=91,
        video_token_id=92,
        freeze=freeze_ple,
        frozen_dtype=frozen_ple_dtype,
    )
    as_veomni_config(ple_cfg, validate=False)._set_ops_implementation(ops)
    llm_cfg = Qwen4LLMConfig(
        text_config=copy.deepcopy(text_dict),
        spatial_merge_size=2,
        return_pre_mixer_hidden_states=True,
    )
    as_veomni_config(llm_cfg, validate=False)._set_ops_implementation(ops)
    mtp_cfg = Qwen4MTPConfig(
        text_config=copy.deepcopy(text_dict),
        detach_backbone=detach_backbone,
        freeze=freeze_mtp,
    )
    as_veomni_config(mtp_cfg, validate=False)._set_ops_implementation(ops)

    modules: Dict[str, torch.nn.Module] = {
        QWEN4_VISION: Qwen4VisionEncoder(vis_cfg).to(torch.float32),
        QWEN4_TEXT_ENCODER: Qwen4TextEncoder(txt_cfg).to(torch.float32),
        QWEN4_PLE: Qwen4PLEModule(ple_cfg).to(torch.float32),
        QWEN4_LLM: Qwen4LLM(llm_cfg).to(torch.float32),
        QWEN4_MTP: Qwen4MTP(mtp_cfg).to(torch.float32),
    }
    modules[QWEN4_TEXT_ENCODER].tokenizer = FakeTokenizer()
    return modules


def run_training_graph(
    modules: Dict[str, torch.nn.Module],
    yaml_rel: str,
    conversation_list: List[List[ConversationItem]],
) -> Dict[str, Any]:
    spec = yaml.safe_load((CONFIG_DIR / yaml_rel).read_text(encoding="utf-8"))
    graph = TrainingGraph(spec)
    batch: Dict[str, Any] = {"conversation_list": conversation_list}
    losses: Dict[str, torch.Tensor] = {}
    for node in graph.iter_nodes():
        mod = modules[node.module]
        method = node.method
        inputs: Dict[str, Any] = dict(batch)
        pre_fn = getattr(mod, "pre_forward", None)
        if pre_fn is not None:
            inputs = pre_fn(method=method, **inputs)
        endpoint = mod if method == "forward" else getattr(mod, method)
        out = endpoint(**inputs)
        post_fn = getattr(mod, "post_forward", None)
        if post_fn is not None:
            out = post_fn(method=method, **(out if isinstance(out, dict) else {}))
        if isinstance(out, dict):
            loss = out.pop("_loss", None)
            if isinstance(loss, dict):
                for loss_name, val in loss.items():
                    if val is not None:
                        losses[f"{node.name}.{loss_name}"] = val
            elif loss is not None:
                losses[node.name] = loss
            batch.update(out)
    return {"state": batch, "losses": losses}


def run_prefill_logits(
    modules: Dict[str, torch.nn.Module],
    sample: List[ConversationItem],
) -> torch.Tensor:
    spec = yaml.safe_load((CONFIG_DIR / "infer/graph_infer.yaml").read_text(encoding="utf-8"))
    fsm = GenerationGraph(spec)
    fsm.reset()
    for m in modules.values():
        m.reset_global_inference_state()
    ctx: Dict[str, Any] = {"conversation_list": sample, "generation_kwargs": {"do_sample": False}}
    for node in fsm.iter_nodes(ctx):
        out = getattr(modules[node.module], node.method)(**ctx)
        if isinstance(out, dict):
            ctx.update(out)
        if node.module == QWEN4_LLM:
            h = ctx["target_hidden"]
            return modules[QWEN4_TEXT_ENCODER]._project(h)
    raise AssertionError("qwen4_llm did not execute in prompt_encode")


def clone_sample(sample: List[ConversationItem]) -> List[ConversationItem]:
    cloned = []
    for it in sample:
        val = it.value.clone() if isinstance(it.value, torch.Tensor) else copy.deepcopy(it.value)
        meta = {
            k: (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)) for k, v in (it.meta or {}).items()
        }
        cloned.append(ConversationItem(type=it.type, value=val, role=it.role, meta=meta, is_dummy=it.is_dummy))
    return cloned


def _init_deterministic_exp_model(cfg: Qwen4ExpTextConfig) -> Qwen4ExpTextModel:
    torch.manual_seed(42)
    model = Qwen4ExpTextModel(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.02)
    return model


def test_qwen4_vision_encoder_parity_dummy_and_generate_calls_forward(monkeypatch):
    modules = build_tiny_qwen4_suite(seed=0)
    enc = modules[QWEN4_VISION].eval()
    cfg = enc.config.vision_config
    grid = [1, 4, 4]
    pv = torch.randn(16, cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size)

    train_item = ConversationItem(
        type="image", value=pv.clone(), role="user", meta={_OMNI_GRID: grid, _OMNI_TOKEN_LEN: 4}
    )
    fwd_out = enc.forward(**enc.forward_pre(conversation_list=[[train_item]]))
    enc.forward_post(**fwd_out)
    assert train_item.value.shape == (4, cfg.out_hidden_size)
    assert train_item.meta["grid_thw"].device.type == "cpu"
    assert train_item.meta["grid_thw"].tolist() == grid

    # Inference generate() must delegate through training's forward().
    forward_calls = 0
    orig_forward = enc.forward

    def _spy_forward(*args, **kwargs):
        nonlocal forward_calls
        forward_calls += 1
        return orig_forward(*args, **kwargs)

    monkeypatch.setattr(enc, "forward", _spy_forward)
    infer_item = ConversationItem(
        type="image", value=pv.clone(), role="user", meta={_OMNI_GRID: grid, _OMNI_TOKEN_LEN: 4}
    )
    enc.generate(conversation_list=[infer_item])
    assert forward_calls == 1
    assert torch.equal(train_item.value, infer_item.value)

    # Preprocessor bind_dummy_inputs respects vision_config patch geometry.
    proc = Qwen4VisionPreprocessor(image_processor=None, video_processor=None)
    proc.bind_dummy_inputs(enc.config, dtype=torch.float32)
    dummy = proc._make_dummy_image_item()
    assert dummy.value.shape == (16, 3 * 2 * 4 * 4)
    assert dummy.value.dtype == torch.float32


def test_qwen4_text_encoder_preserves_input_ids_and_computes_mtp_loss():
    torch.manual_seed(1)
    cfg = Qwen4TextEncoderConfig(vocab_size=64, hidden_size=32, tie_word_embeddings=False, mtp_loss_weight=0.2)
    as_veomni_config(cfg, validate=False)._set_ops_implementation(eager_ops_config())
    enc = Qwen4TextEncoder(cfg)
    enc.tokenizer = FakeTokenizer()

    s1_t1 = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    s1_t2 = torch.tensor([5, 6, 7, 8, 9], dtype=torch.long)
    s2_t1 = torch.tensor([10, 11, 12, 13, 14], dtype=torch.long)
    conv = [
        [
            ConversationItem(
                type="text", value=s1_t1.clone(), role="user", meta={"labels": torch.full((4,), IGNORE_INDEX)}
            ),
            ConversationItem(type="image", value=torch.randn(2, 32), role="user", meta={_OMNI_TOKEN_LEN: 2}),
            ConversationItem(type="text", value=s1_t2.clone(), role="assistant", meta={"labels": s1_t2.clone()}),
        ],
        [
            ConversationItem(
                type="text",
                value=s2_t1.clone(),
                role="assistant",
                meta={"labels": torch.tensor([IGNORE_INDEX, 11, 12, 13, 14])},
            ),
        ],
    ]

    enc.encode_post(**enc.encode(**enc.encode_pre(conversation_list=conv)))
    assert torch.equal(conv[0][0].meta[_QWEN4_INPUT_IDS], s1_t1)
    assert torch.equal(conv[0][2].meta[_QWEN4_INPUT_IDS], s1_t2)
    assert torch.equal(conv[1][0].meta[_QWEN4_INPUT_IDS], s2_t1)

    expected_mtp_labels = torch.tensor(
        [IGNORE_INDEX] * 4 + [5, 6, 7, 8, 9, IGNORE_INDEX, IGNORE_INDEX, 12, 13, 14, IGNORE_INDEX, IGNORE_INDEX],
        dtype=torch.long,
    )
    assert torch.equal(_build_mtp_shift_labels(conv), expected_mtp_labels)

    mtp_hidden = torch.randn(16, 32, requires_grad=True)
    post = enc.decode_post(
        **enc.decode(**enc.decode_pre(conversation_list=conv, mtp_hidden_states=mtp_hidden, mtp_detach_lm_head=True))
    )

    assert "ce_loss" in post["_loss"] and "mtp_loss" in post["_loss"]
    valid_mask = expected_mtp_labels != IGNORE_INDEX
    ref_logits = F.linear(mtp_hidden[valid_mask], enc.lm_head.weight.detach())
    ref_mtp_loss = F.cross_entropy(ref_logits.float(), expected_mtp_labels[valid_mask]) * 0.2
    torch.testing.assert_close(post["_loss"]["mtp_loss"], ref_mtp_loss, atol=1e-5, rtol=1e-5)

    enc.zero_grad()
    post["_loss"]["mtp_loss"].backward()
    assert enc.lm_head.weight.grad is None
    assert mtp_hidden.grad is not None and mtp_hidden.grad.abs().sum() > 0

    # All-ignored MTP labels take the host-selected eager fallback without NaN.
    ignored_conv = [
        [
            ConversationItem(
                type="text",
                value=torch.tensor([1, 2, 3], dtype=torch.long),
                role="user",
                meta={"labels": torch.full((3,), IGNORE_INDEX, dtype=torch.long)},
            )
        ]
    ]
    enc.encode_post(**enc.encode(**enc.encode_pre(conversation_list=ignored_conv)))
    ignored_mtp_hidden = torch.randn(3, 32, requires_grad=True)
    ignored_pre = enc.decode_pre(conversation_list=ignored_conv, mtp_hidden_states=ignored_mtp_hidden)
    assert ignored_pre["mtp_num_supervised"] == 0
    ignored_post = enc.decode_post(**enc.decode(**ignored_pre))
    assert torch.isfinite(ignored_post["_loss"]["mtp_loss"])
    assert ignored_post["_loss"]["mtp_loss"].item() == 0.0
    assert ignored_post["_loss_tokens"]["mtp_loss"].item() == 0


def test_qwen4_ple_packed_isolation_streaming_rollback_and_generate_calls_forward(monkeypatch):
    modules = build_tiny_qwen4_suite(seed=7)
    ple = modules[QWEN4_PLE]

    # Canonical sorted unique ple_layer_ids
    cfg_unsorted = Qwen4PLEConfig(ple_layer_ids=[3, 2, 3])
    assert cfg_unsorted.ple_layer_ids == [2, 3]
    assert cfg_unsorted.zero_indexed_ple_layer_ids == [1, 2]

    # 1. Packed multi-sample boundary isolation
    s1 = torch.tensor([5, 6, 7, 8, 9], dtype=torch.long)
    s2 = torch.tensor([10, 11, 12, 13], dtype=torch.long)
    conv1 = [[ConversationItem(type="text", value=torch.zeros(5, 64), role="user", meta={_QWEN4_INPUT_IDS: s1})]]
    out1 = ple.forward(**ple.forward_pre(conversation_list=conv1))["ple_embeddings_by_layer"][1]
    conv2 = [[ConversationItem(type="text", value=torch.zeros(4, 64), role="user", meta={_QWEN4_INPUT_IDS: s2})]]
    out2 = ple.forward(**ple.forward_pre(conversation_list=conv2))["ple_embeddings_by_layer"][1]

    conv_packed = [
        [ConversationItem(type="text", value=torch.zeros(5, 64), role="user", meta={_QWEN4_INPUT_IDS: s1})],
        [ConversationItem(type="text", value=torch.zeros(4, 64), role="user", meta={_QWEN4_INPUT_IDS: s2})],
    ]
    post_out = ple.forward_post(**ple.forward(**ple.forward_pre(conversation_list=conv_packed)))
    packed_out = post_out["ple_embeddings_by_layer"][1]
    assert torch.equal(packed_out[:, :5, :], out1)
    assert torch.equal(packed_out[:, 5:, :], out2)

    # 2. Streaming prefill, speculative verify, rollback, and generate() -> forward() contract
    full_ids = torch.tensor([[3, 4, 91, 91, 5, 6, 7, 8]], dtype=torch.long)
    full_ref = ple.forward(input_ids=full_ids, output_dtype=torch.float32)["ple_embeddings_by_layer"][1]

    forward_calls = 0
    orig_forward = ple.forward

    def _spy_forward(*args, **kwargs):
        nonlocal forward_calls
        forward_calls += 1
        return orig_forward(*args, **kwargs)

    monkeypatch.setattr(ple, "forward", _spy_forward)
    ple.reset_global_inference_state()
    conv = [
        ConversationItem(
            type="text", value=torch.zeros(2, 64), role="user", meta={_QWEN4_INPUT_IDS: torch.tensor([3, 4])}
        ),
        ConversationItem(type="image", value=torch.zeros(2, 64), role="user", meta={_OMNI_TOKEN_LEN: 2}),
        ConversationItem(
            type="text", value=torch.zeros(1, 64), role="user", meta={_QWEN4_INPUT_IDS: torch.tensor([5])}
        ),
    ]
    ctx: Dict[str, Any] = {"conversation_list": conv}
    ctx.update(ple.generate(**ctx))
    assert torch.equal(ctx["ple_embeddings_by_layer"][1], full_ref[:, :5, :])

    ctx["pending_token_ids"] = [6, 99]
    ctx.update(ple.generate(**ctx))
    assert torch.equal(ctx["ple_embeddings_by_layer"][1][:, :1, :], full_ref[:, 5:6, :])

    ctx["rollback_tokens"] = 1
    ctx.update(ple.rollback(**ctx))
    assert ple._token_history == [3, 4, 91, 91, 5, 6]

    ctx["rollback_tokens"] = 0
    ctx["pending_token_ids"] = [7, 8]
    ctx.update(ple.generate(**ctx))
    assert torch.equal(ctx["ple_embeddings_by_layer"][1], full_ref[:, 6:8, :])
    assert forward_calls == 3


def test_qwen4_llm_and_mtp_generate_calls_forward_and_ar_vs_mtp_parity(monkeypatch):
    modules = build_tiny_qwen4_suite(seed=123)
    text_encoder = modules[QWEN4_TEXT_ENCODER].eval()
    ple = modules[QWEN4_PLE].eval()
    llm = modules[QWEN4_LLM].eval()
    mtp = modules[QWEN4_MTP].eval()

    llm_forward_calls = 0
    mtp_forward_calls = 0
    orig_llm_fwd = llm.forward
    orig_mtp_fwd = mtp.forward

    def _spy_llm(*args, **kwargs):
        nonlocal llm_forward_calls
        llm_forward_calls += 1
        return orig_llm_fwd(*args, **kwargs)

    def _spy_mtp(*args, **kwargs):
        nonlocal mtp_forward_calls
        mtp_forward_calls += 1
        return orig_mtp_fwd(*args, **kwargs)

    monkeypatch.setattr(llm, "forward", _spy_llm)
    monkeypatch.setattr(mtp, "forward", _spy_mtp)

    prompt_ids = torch.tensor([5, 6, 7, 8, 9, 10], dtype=torch.long)
    gen_kwargs = {"do_sample": False}

    # Run 1: Standard AR
    for m in (text_encoder, ple, llm):
        m.reset_global_inference_state()
    ctx_ar: Dict[str, Any] = {
        "conversation_list": [ConversationItem(type="text", value=prompt_ids.clone(), role="user")],
        "generation_kwargs": gen_kwargs,
    }
    ar_tokens: list[int] = []
    with torch.no_grad():
        ctx_ar.update(text_encoder.generate(**ctx_ar))
        ctx_ar.update(ple.generate(**ctx_ar))
        ctx_ar.update(llm.generate(**ctx_ar))
        for _ in range(8):
            out = text_encoder.generate(**ctx_ar)
            ctx_ar.update(out)
            if "generated" in out:
                ar_tokens = list(out["generated"]["meta"]["token_ids"])
                break
            ctx_ar.update(ple.generate(**ctx_ar))
            ctx_ar.update(llm.generate(**ctx_ar))
        if not ar_tokens:
            ar_tokens = list(text_encoder._text_token_cache)
    assert len(ar_tokens) >= 4
    assert llm_forward_calls >= 4

    # Run 2: MTP speculative decode (both reject+rollback and forced 2-token accept paths)
    for force_accept_step in (None, 1):
        for m in (text_encoder, ple, llm, mtp):
            m.reset_global_inference_state()
        ctx_mtp: Dict[str, Any] = {
            "conversation_list": [ConversationItem(type="text", value=prompt_ids.clone(), role="user")],
            "generation_kwargs": gen_kwargs,
        }
        rollbacks_seen = 0
        accepts_seen = 0
        mtp_tokens: list[int] = []
        with torch.no_grad():
            ctx_mtp.update(text_encoder.generate(**ctx_mtp))
            ctx_mtp.update(ple.generate(**ctx_mtp))
            ctx_mtp.update(llm.generate(**ctx_mtp))
            out = text_encoder.verify_and_prepare_mtp(**ctx_mtp)
            ctx_mtp.update(out)
            if "generated" in out:
                mtp_tokens = list(out["generated"]["meta"]["token_ids"])
            else:
                ctx_mtp.update(mtp.generate(**ctx_mtp))
                ctx_mtp.update(text_encoder.draft_token(**ctx_mtp))

            step_idx = 0
            while (
                not mtp_tokens
                and len(text_encoder._text_token_cache) < len(ar_tokens)
                and not ctx_mtp.get("text_done")
            ):
                if force_accept_step == step_idx and len(text_encoder._text_token_cache) < len(ar_tokens):
                    oracle_next = ar_tokens[len(text_encoder._text_token_cache)]
                    last_id = int(ctx_mtp["last_emitted_token_id"])
                    ctx_mtp["draft_token_id"] = oracle_next
                    ctx_mtp["pending_token_ids"] = [last_id, oracle_next]
                    ctx_mtp["verify_input_embeds"] = text_encoder._embed_tokens_3d([last_id, oracle_next])
                ctx_mtp.update(ple.generate(**ctx_mtp))
                ctx_mtp.update(llm.generate(**ctx_mtp))
                out = text_encoder.verify_and_prepare_mtp(**ctx_mtp)
                ctx_mtp.update(out)
                if ctx_mtp.get("rollback_tokens", 0) > 0:
                    rollbacks_seen += 1
                elif ctx_mtp.get("accepted_draft"):
                    accepts_seen += 1
                ctx_mtp.update(ple.rollback(**ctx_mtp))
                ctx_mtp.update(llm.rollback(**ctx_mtp))
                if "generated" in out:
                    mtp_tokens = list(out["generated"]["meta"]["token_ids"])
                    break
                ctx_mtp.update(mtp.generate(**ctx_mtp))
                ctx_mtp.update(text_encoder.draft_token(**ctx_mtp))
                step_idx += 1

        if not mtp_tokens:
            mtp_tokens = list(text_encoder._text_token_cache)
        assert rollbacks_seen > 0
        if force_accept_step is not None:
            assert accepts_seen > 0
        assert mtp_tokens[: len(ar_tokens)] == ar_tokens
    assert mtp_forward_calls > 0


def test_training_forward_matches_inference_prefill_text_and_multimodal():
    modules = build_tiny_qwen4_suite()
    for m in modules.values():
        m.eval()

    torch.manual_seed(7)
    pv = torch.randn(16, 3 * 2 * 4 * 4)
    sample_text = [
        ConversationItem(
            type="text",
            value=torch.tensor([5, 6, 7, 8, 9, 10, 11, 12]),
            role="user",
            meta={"labels": torch.full((8,), IGNORE_INDEX)},
        ),
        ConversationItem(
            type="text",
            value=torch.tensor([13, 14, 15, 16]),
            role="assistant",
            meta={"labels": torch.tensor([13, 14, 15, 16])},
        ),
    ]
    sample_mm = [
        ConversationItem(
            type="text", value=torch.tensor([5, 6, 7]), role="user", meta={"labels": torch.full((3,), IGNORE_INDEX)}
        ),
        ConversationItem(type="image", value=pv.clone(), role="user", meta={_OMNI_GRID: [1, 4, 4]}),
        ConversationItem(
            type="text",
            value=torch.tensor([8, 9, 10, 11]),
            role="assistant",
            meta={"labels": torch.tensor([8, 9, 10, 11])},
        ),
    ]

    with torch.no_grad():
        for label, sample in [("text", sample_text), ("image+text", sample_mm)]:
            infer_logits = run_prefill_logits(modules, clone_sample(sample))
            train_sample = clone_sample(sample)
            run_training_graph(modules, "train/graph_train.yaml", [train_sample])
            train_hidden = torch.cat([it.value for it in train_sample if not it.is_dummy], dim=0).unsqueeze(0)
            train_logits = modules[QWEN4_TEXT_ENCODER]._project(train_hidden)
            assert (train_logits - infer_logits).abs().max().item() < 1e-4, f"{label} logits diverged"


def test_packed_multisample_isolation_across_ple_gdn_qsa_and_mtp():
    modules = build_tiny_qwen4_suite(mtp_loss_weight=0.5)
    for m in modules.values():
        m.eval()

    torch.manual_seed(11)
    sample_a = [
        ConversationItem(
            type="text", value=torch.tensor([5, 6, 7]), role="user", meta={"labels": torch.full((3,), IGNORE_INDEX)}
        ),
        ConversationItem(
            type="image", value=torch.randn(16, 3 * 2 * 4 * 4), role="user", meta={_OMNI_GRID: [1, 4, 4]}
        ),
        ConversationItem(
            type="text",
            value=torch.tensor([8, 9, 10, 11, 12]),
            role="assistant",
            meta={"labels": torch.tensor([8, 9, 10, 11, 12])},
        ),
    ]
    sample_b = [
        ConversationItem(
            type="text",
            value=torch.tensor([20, 21, 22, 23]),
            role="user",
            meta={"labels": torch.full((4,), IGNORE_INDEX)},
        ),
        ConversationItem(
            type="text",
            value=torch.tensor([24, 25, 26, 27, 28, 29]),
            role="assistant",
            meta={"labels": torch.tensor([24, 25, 26, 27, 28, 29])},
        ),
    ]

    with torch.no_grad():
        sa_solo, sb_solo = clone_sample(sample_a), clone_sample(sample_b)
        out_a = run_training_graph(modules, "train/graph_train.yaml", [sa_solo])
        out_b = run_training_graph(modules, "train/graph_train.yaml", [sb_solo])

        sa_pack, sb_pack = clone_sample(sample_a), clone_sample(sample_b)
        out_pack = run_training_graph(modules, "train/graph_train.yaml", [sa_pack, sb_pack])

        for solo_it, pack_it in zip(sa_solo, sa_pack, strict=True):
            assert torch.allclose(solo_it.value, pack_it.value, atol=1e-4, rtol=1e-4)
        for solo_it, pack_it in zip(sb_solo, sb_pack, strict=True):
            assert torch.allclose(solo_it.value, pack_it.value, atol=1e-4, rtol=1e-4)

        expected_lm = (
            out_a["losses"]["qwen4_text_encoder.decode.ce_loss"] * 5
            + out_b["losses"]["qwen4_text_encoder.decode.ce_loss"] * 6
        ) / 11.0
        assert torch.allclose(
            out_pack["losses"]["qwen4_text_encoder.decode.ce_loss"], expected_lm, atol=1e-4, rtol=1e-4
        )

        expected_mtp = (
            out_a["losses"]["qwen4_text_encoder.decode.mtp_loss"] * 5
            + out_b["losses"]["qwen4_text_encoder.decode.mtp_loss"] * 6
        ) / 11.0
        assert torch.allclose(
            out_pack["losses"]["qwen4_text_encoder.decode.mtp_loss"], expected_mtp, atol=1e-4, rtol=1e-4
        )


def test_training_gradients_module_freeze_mtp_detach_and_no_mtp_graph():
    def _sample():
        return [
            ConversationItem(
                type="text",
                value=torch.tensor([5, 6, 7, 8]),
                role="user",
                meta={"labels": torch.full((4,), IGNORE_INDEX)},
            ),
            ConversationItem(
                type="text",
                value=torch.tensor([9, 10, 11, 12, 13]),
                role="assistant",
                meta={"labels": torch.tensor([9, 10, 11, 12, 13])},
            ),
        ]

    # Case 1: Trainable PLE + MTP
    m1 = build_tiny_qwen4_suite(freeze_ple=False, detach_backbone=False, detach_lm_head=False, mtp_loss_weight=0.3)
    for m in m1.values():
        m.train()
    res1 = run_training_graph(m1, "train/graph_train.yaml", [_sample()])
    sum(res1["losses"].values()).backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m1[QWEN4_PLE].parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m1[QWEN4_LLM].parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m1[QWEN4_MTP].parameters())
    assert m1[QWEN4_TEXT_ENCODER].lm_head.weight.grad.abs().sum().item() > 0

    # Case 2: Module-level freeze: true (+ frozen_dtype="bfloat16" on PLE) & detach_backbone + detach_lm_head
    with pytest.raises(ValueError, match="frozen_dtype"):
        Qwen4PLEConfig(freeze=False, frozen_dtype="bfloat16")
    with pytest.raises(ValueError, match="frozen_dtype"):
        Qwen4PLEConfig(freeze=True, frozen_dtype="float16")

    m2 = build_tiny_qwen4_suite(
        freeze_ple=True,
        frozen_ple_dtype="bfloat16",
        detach_backbone=True,
        detach_lm_head=True,
        mtp_loss_weight=0.3,
    )
    for m in m2.values():
        m.train()
    m2[QWEN4_PLE].freeze_model()
    assert all(not p.requires_grad and p.dtype == torch.bfloat16 for p in m2[QWEN4_PLE].parameters())
    res2 = run_training_graph(m2, "train/graph_train.yaml", [_sample()])
    res2["losses"]["qwen4_text_encoder.decode.mtp_loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m2[QWEN4_MTP].parameters())
    assert all(p.grad is None for p in m2[QWEN4_LLM].parameters())
    assert all(p.grad is None for p in m2[QWEN4_PLE].parameters())
    assert m2[QWEN4_TEXT_ENCODER].lm_head.weight.grad is None

    # Meta-device freeze swaps dtype cleanly before materialization/weight load.
    with torch.device("meta"):
        meta_ple = Qwen4PLEModule(
            Qwen4PLEConfig(
                vocab_size=64,
                hidden_size=32,
                ple_embed_dim=32,
                ple_layer_ids=[2],
                ngram_vocab_size_base=32,
                make_ngram_vocab_size_divisible_by=4,
                split_ngram_parts=2,
                freeze=True,
                frozen_dtype="bfloat16",
            )
        )
    meta_ple.freeze_model()
    assert all(
        not p.requires_grad and p.dtype == torch.bfloat16 and p.device.type == "meta" for p in meta_ple.parameters()
    )

    # Case 3: graph_train_no_mtp.yaml matches LM loss without qwen4_mtp
    m3 = build_tiny_qwen4_suite(freeze_mtp=True, mtp_loss_weight=0.3)
    m3[QWEN4_MTP].freeze_model()
    assert all(not p.requires_grad for p in m3[QWEN4_MTP].parameters())
    for m in m3.values():
        m.eval()
    with torch.no_grad():
        r_with = run_training_graph(m3, "train/graph_train.yaml", [_sample()])
        r_without = run_training_graph(m3, "train/graph_train_no_mtp.yaml", [_sample()])
    assert "qwen4_text_encoder.decode.mtp_loss" not in r_without["losses"]
    assert torch.allclose(
        r_with["losses"]["qwen4_text_encoder.decode.ce_loss"],
        r_without["losses"]["qwen4_text_encoder.decode"],
        atol=1e-6,
    )


def test_qwen4_exp_extensions_and_veomni_ops_decode(monkeypatch):
    cfg = tiny_qwen4_text_config()
    model = _init_deterministic_exp_model(cfg)
    input_ids = torch.tensor([[11, 22, 33, 44, 55, 66, 77, 88]], dtype=torch.long)

    # 1. External PLE embeddings & pre_mixer_hidden_states parity
    with torch.no_grad():
        ref = model(input_ids=input_ids, use_cache=False, return_pre_mixer_hidden_states=True)
        assert ref.pre_mixer_hidden_states is not None
        assert torch.allclose(
            model.hyper_connection_mixer(ref.pre_mixer_hidden_states), ref.last_hidden_state, atol=0.0
        )

        embeds = model.embed_tokens(input_ids)
        ple_emb = model.layers[1].ple.ple_embedding(input_ids, None, output_dtype=embeds.dtype)
        orig_embed, orig_ple = model.embed_tokens, model.layers[1].ple.ple_embedding
        model.embed_tokens = torch.nn.Identity()
        model.layers[1].ple.ple_embedding = torch.nn.Identity()
        try:
            ext_out = model(inputs_embeds=embeds, ple_embeddings_by_layer={1: ple_emb}, use_cache=False)
        finally:
            model.embed_tokens, model.layers[1].ple.ple_embedding = orig_embed, orig_ple
        assert torch.allclose(ext_out.last_hidden_state, ref.last_hidden_state, atol=0.0, rtol=0.0)

    # 2. Decode path routes strictly through VeomniOps (never calls hub decorators) & matches uncached for B=1 and B=2.
    def _forbid(*args, **kwargs):
        raise AssertionError("HF hub wrapper must not be called; decode must route through VeomniOp")

    monkeypatch.setattr(modeling_qwen4_exp, "torch_recurrent_gated_delta_rule", _forbid)
    monkeypatch.setattr(modeling_qwen4_exp, "causal_conv1d_update", _forbid)

    input_ids_b2 = torch.tensor(
        [[11, 22, 33, 44, 55, 66, 77, 88], [15, 25, 35, 45, 55, 65, 75, 85]],
        dtype=torch.long,
    )
    with torch.no_grad():
        full_b2 = model(input_ids=input_ids_b2, use_cache=False).last_hidden_state
        cache_b2 = DynamicCache(config=cfg)
        prefill_b2 = model(input_ids=input_ids_b2[:, :6], past_key_values=cache_b2, use_cache=True).last_hidden_state
        dec1_b2 = model(input_ids=input_ids_b2[:, 6:7], past_key_values=cache_b2, use_cache=True).last_hidden_state
        dec2_b2 = model(input_ids=input_ids_b2[:, 7:8], past_key_values=cache_b2, use_cache=True).last_hidden_state
        assert torch.allclose(torch.cat([prefill_b2, dec1_b2, dec2_b2], dim=1), full_b2, atol=1e-4, rtol=1e-4)

    # 3. Non-mutating validation guards on reused caches (packed QSA + multi-PLE source switching)
    def _clone_state(obj: object) -> object:
        if isinstance(obj, torch.Tensor):
            return obj.clone()
        if isinstance(obj, list):
            return [_clone_state(x) for x in obj]
        if isinstance(obj, tuple):
            return tuple(_clone_state(x) for x in obj)
        if isinstance(obj, dict):
            return {k: _clone_state(v) for k, v in obj.items()}
        return obj

    def _snapshot(cache: DynamicCache) -> dict[str, object]:
        return {
            "seq_length": cache.get_seq_length(),
            "position_ids": _clone_state(getattr(cache, "position_ids", None)),
            "ple_sources": _clone_state(getattr(cache, "_qwen4_ple_sources", {})),
            "layers": [_clone_state(vars(layer)) for layer in cache.layers],
        }

    def _assert_equal(before: object, after: object) -> None:
        assert type(before) is type(after)
        if isinstance(before, torch.Tensor):
            assert torch.equal(before, after)
        elif isinstance(before, (list, tuple)):
            assert len(before) == len(after)
            for b, a in zip(before, after, strict=True):
                _assert_equal(b, a)
        elif isinstance(before, dict):
            assert set(before.keys()) == set(after.keys())
            for k in before:
                _assert_equal(before[k], after[k])
        else:
            assert before == after

    with torch.no_grad():
        reused_cache = DynamicCache(config=cfg)
        model(input_ids=input_ids[:, :6], past_key_values=reused_cache, use_cache=True)
        before_packed = _snapshot(reused_cache)
        with pytest.raises(NotImplementedError, match="packed multi-segment"):
            model(input_ids=input_ids[:, 6:8], past_key_values=reused_cache, use_cache=True, packed_seq_lens=[1, 1])
        _assert_equal(before_packed, _snapshot(reused_cache))
        with pytest.raises(NotImplementedError, match="packed multi-segment"):
            model(
                input_ids=input_ids[:, 6:8],
                past_key_values=reused_cache,
                use_cache=True,
                cu_seq_lens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
            )
        _assert_equal(before_packed, _snapshot(reused_cache))

    cfg_two_ple = tiny_qwen4_text_config(ple_layer_ids=[2, 3])
    model_two_ple = _init_deterministic_exp_model(cfg_two_ple)
    with torch.no_grad():
        full_two_ple = model_two_ple(input_ids=input_ids, use_cache=False).last_hidden_state
        ext_ple_all = {
            idx: model_two_ple.layers[idx].ple.ple_embedding(input_ids, None, output_dtype=full_two_ple.dtype)
            for idx in (1, 2)
        }
        embeds_all = model_two_ple.embed_tokens(input_ids)
        ple_cache = DynamicCache(config=cfg_two_ple)
        model_two_ple(
            inputs_embeds=embeds_all[:, :6],
            ple_embeddings_by_layer={idx: val[:, :6] for idx, val in ext_ple_all.items()},
            past_key_values=ple_cache,
            use_cache=True,
        )
        before_switch = _snapshot(ple_cache)
        with pytest.raises(ValueError, match="PLE layer 2 cannot switch between 'external' and 'internal'"):
            model_two_ple(
                inputs_embeds=embeds_all[:, 6:7],
                ple_input_ids=input_ids[:, 6:7],
                ple_embeddings_by_layer={1: ext_ple_all[1][:, 6:7]},
                past_key_values=ple_cache,
                use_cache=True,
            )
        _assert_equal(before_switch, _snapshot(ple_cache))

    # 4. Empty local lookup retains zero-valued autograd edge on trainable PLE table.
    model.train()
    ngram_mod = model.layers[1].ple.ple_embedding
    empty_ids = torch.empty(0, dtype=torch.long)
    out_empty = ngram_mod._lookup_local_rows(empty_ids, empty_ids)
    assert out_empty.shape == (0, ngram_mod.ngram_embedding["shard_0"].weight.shape[1])
    assert out_empty.requires_grad
