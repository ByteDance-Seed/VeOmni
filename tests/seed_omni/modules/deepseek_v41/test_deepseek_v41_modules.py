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

"""Core module unit tests and end-to-end training-graph smoke tests for DeepSeek-V4.1-Flash."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch
import yaml

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.loss_utils import ForCausalLMLoss
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.deepseek_v41.llm.configuration import DeepseekV41LlmConfig, shrink_layer_schedule
from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import (
    DeepseekV41Linear,
    DeepseekV41Llm,
    DeepseekV41QuantizedExperts,
    make_grouped_linear,
    make_linear,
)
from veomni.models.seed_omni.modules.deepseek_v41.mtp.configuration import DeepseekV41MtpConfig
from veomni.models.seed_omni.modules.deepseek_v41.mtp.modeling import DeepseekV41Mtp
from veomni.models.seed_omni.modules.deepseek_v41.ngram.configuration import DeepseekV41NgramConfig
from veomni.models.seed_omni.modules.deepseek_v41.ngram.modeling import DeepseekV41Ngram, pack_ngram_inputs
from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.chat_template import DeepseekV41ChatTemplate
from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.configuration import DeepseekV41TextEncoderConfig
from veomni.models.seed_omni.modules.deepseek_v41.text_encoder.modeling import (
    DeepseekV41TextEncoder,
)
from veomni.models.seed_omni.modules.deepseek_v41.vision.configuration import DeepseekV41VisionEncoderConfig
from veomni.models.seed_omni.modules.deepseek_v41.vision.modeling import (
    DeepseekV41VisionEncoder,
)
from veomni.models.seed_omni.modules.deepseek_v41.vision.processing import image_token_types
from veomni.models.seed_omni.utils.conversation import _OMNI_TOKEN_LEN, ConversationItem
from veomni.ops import VeomniOp
from veomni.utils.device import IS_NPU_AVAILABLE


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

CONFIG_ROOT = Path("configs/seed_omni/DeepSeek/deepseek_v41_flash")
TRAIN_GRAPH_PATH = CONFIG_ROOT / "graph_train.yaml"
TRAIN_GRAPH_NO_NGRAM_MTP_PATH = CONFIG_ROOT / "deepgemm/graph_no_ngram_mtp.yaml"

HIDDEN = 64
VOCAB = 64
PAD = 3
N_LAYERS = 2
ENGRAM_HEADS = 2
ENGRAM_HEAD_DIM = 8
MAX_NGRAM = 4
HASH_VOCAB = 64
TABLE_ROWS = 1024

VISION = "deepseek_v41_vision"
NGRAM = "deepseek_v41_ngram"
TEXT = "deepseek_v41_text_encoder"
LLM = "deepseek_v41_llm"
MTP = "deepseek_v41_mtp"

_DUMMY_GENERATION = {
    "infer_und": {
        "initial": "step",
        "states": {
            "step": {
                "body": [{"from": TEXT, "to": "end"}],
                "transitions": [{"condition": {"type": "default"}, "next_state": "done"}],
            }
        },
    }
}


def eager_sparse_mqa_target_fwd(q, kv, topk_idxs, lse, sm_scale=None):
    if sm_scale is None:
        sm_scale = q.shape[-1] ** -0.5
    kv_len = kv.shape[1]
    valid = (topk_idxs >= 0) & (topk_idxs < kv_len)
    safe = topk_idxs.clamp(0, max(kv_len - 1, 0)).long()
    gathered = kv[:, None, :, :].expand(-1, q.shape[1], -1, -1)
    gathered = gathered.gather(2, safe.unsqueeze(-1).expand(-1, -1, -1, kv.shape[-1]))
    scores = torch.einsum("bmhd,bmkd->bmhk", q.float(), gathered.float()) * sm_scale
    contrib = torch.exp2(scores * math.log2(math.e) - lse.float().unsqueeze(-1))
    contrib = contrib.masked_fill(~valid.unsqueeze(2), 0.0)
    return contrib.sum(dim=2)


def _patch_cpu_attention(monkeypatch) -> None:
    """No-op kept for compatibility: VeomniOps default to eager/sdpa on CPU."""
    del monkeypatch


def tiny_llm_config(**overrides) -> DeepseekV41LlmConfig:
    schedule = shrink_layer_schedule(N_LAYERS, n_draft=0)
    schedule.pop("kept_layer_ids", None)
    kwargs = dict(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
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
        rms_norm_eps=1e-20,
        hc_mult=4,
        hc_sinkhorn_iters=4,
        candidate_topk_blocks=2,
        candidate_block_size=2,
        max_position_embeddings=256,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        n_shared_experts=1,
        engram_max_ngram_size=MAX_NGRAM,
        engram_n_heads=ENGRAM_HEADS,
        engram_head_dim=ENGRAM_HEAD_DIM,
        dspark_block_size=0,
        dspark_noise_token_id=31,
        dsa_indexer_loss=True,
        weight_quantization=None,
        image_token_id=4,
        ops_implementation={
            "mhc_implementation": "eager",
            "moe_implementation": "eager",
            "rms_norm_implementation": "eager",
            "gated_mlp_implementation": "eager",
            "linear_implementation": "eager",
            "kv_round_implementation": "eager",
            "dsa_indexer_implementation": "eager",
        },
        rope_scaling={
            "rope_type": "yarn",
            "factor": 1.0,
            "beta_fast": 32,
            "beta_slow": 1,
            "original_max_position_embeddings": 256,
        },
        **schedule,
    )
    kwargs.update(overrides)
    return DeepseekV41LlmConfig(**kwargs)


def tiny_ngram_config(layer_ids) -> DeepseekV41NgramConfig:
    return DeepseekV41NgramConfig(
        layer_ids=list(layer_ids),
        num_embeddings=[TABLE_ROWS] * len(layer_ids),
        max_ngram_size=MAX_NGRAM,
        n_heads=ENGRAM_HEADS,
        head_dim=ENGRAM_HEAD_DIM,
        vocab_size=VOCAB,
        hash_vocab_size=HASH_VOCAB,
        compressed_vocab_size=32,
        pad_token_id=PAD,
        freeze=True,
    )


def tiny_vision_config(**overrides) -> DeepseekV41VisionEncoderConfig:
    params = dict(
        num_hidden_layers=1,
        hidden_size=16,
        num_attention_heads=2,
        intermediate_size=32,
        patch_size=4,
        downsample_ratio=1,
        max_image_tokens=16,
        min_pixels=16,
        out_hidden_size=HIDDEN,
        ops_implementation={"attn_implementation": "sdpa", "rms_norm_implementation": "eager"},
    )
    params.update(overrides)
    return DeepseekV41VisionEncoderConfig(**params)


def tiny_text_config() -> DeepseekV41TextEncoderConfig:
    return DeepseekV41TextEncoderConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        tie_word_embeddings=False,
        dspark_block_size=0,
        dspark_noise_token_id=31,
        pad_token_id=PAD,
        image_token_id=4,
        ops_implementation={"cross_entropy_loss_implementation": "chunk_loss"},
    )


def build_toy_modules(
    *,
    with_ngram: bool = True,
    dspark: bool = False,
    n_trainable_layers: int | None = None,
    freeze_mtp: bool = False,
):
    overrides: dict = {}
    if dspark:
        schedule = shrink_layer_schedule(N_LAYERS, n_draft=1)
        schedule.pop("kept_layer_ids", None)
        overrides.update(schedule)
        overrides.update(
            dspark_block_size=5,
            dspark_n_routed_experts=4,
            dspark_num_experts_per_tok=2,
            emit_draft_hiddens=True,
        )
    if not with_ngram:
        overrides["engram_layer_ids"] = []
    if n_trainable_layers is not None:
        overrides["n_trainable_layers"] = n_trainable_layers
    llm_config = tiny_llm_config(**overrides) if overrides else tiny_llm_config()
    torch.manual_seed(0)

    text = DeepseekV41TextEncoder(tiny_text_config())
    text._chat_template = DeepseekV41ChatTemplate
    text.loss_function = ForCausalLMLoss

    llm = DeepseekV41Llm(llm_config)
    llm.freeze_model()
    modules: dict = {
        VISION: DeepseekV41VisionEncoder(tiny_vision_config()),
        TEXT: text,
        LLM: llm,
    }
    if with_ngram:
        ngram = DeepseekV41Ngram(tiny_ngram_config(llm_config.engram_layer_ids))
        ngram.token_map.copy_(torch.arange(VOCAB) % ngram.config.compressed_vocab_size)
        ngram.freeze_model()
        modules[NGRAM] = ngram
    if dspark:
        mtp_cfg = DeepseekV41MtpConfig(
            **{k: v for k, v in llm_config.to_dict().items() if k != "model_type"},
            freeze=freeze_mtp,
        )
        mtp = DeepseekV41Mtp(mtp_cfg)
        mtp.freeze_model()
        modules[MTP] = mtp
    return modules


def build_toy_omni(modules) -> OmniModel:
    if MTP in modules:
        edges = yaml.safe_load(TRAIN_GRAPH_PATH.read_text())
    elif NGRAM not in modules:
        edges = yaml.safe_load(TRAIN_GRAPH_NO_NGRAM_MTP_PATH.read_text())
    else:
        edges = [e for e in yaml.safe_load(TRAIN_GRAPH_PATH.read_text()) if e["from"] != MTP and e["to"] != MTP]
        edges.insert(-1, {"from": LLM, "to": f"{TEXT}.decode"})
    config = OmniConfig(
        _module_entries={name: {"model_path": name} for name in modules},
        training_graphs={"default": edges},
        generation_graphs=_DUMMY_GENERATION,
        infer_type="infer_und",
    )
    return OmniModel(config, modules)


def toy_conversation() -> list[list[ConversationItem]]:
    user_ids = torch.tensor([7, 8, 9, 10], dtype=torch.long)
    asst_ids = torch.tensor([11, 12, 13, 14], dtype=torch.long)
    user = ConversationItem(
        type="text",
        value=user_ids,
        role="user",
        meta={"input_ids": user_ids.clone(), "labels": torch.full_like(user_ids, -100)},
    )
    assistant = ConversationItem(
        type="text",
        value=asst_ids,
        role="assistant",
        meta={"input_ids": asst_ids.clone(), "labels": asst_ids.clone()},
    )
    dummy_img = ConversationItem(
        type="image",
        value=torch.zeros(1, 3, 4, 4),
        role="user",
        is_dummy=True,
        meta={"_omni_vit_grid": [1, 1], "_omni_token_types": image_token_types(1, 1)},
    )
    return [[user, assistant, dummy_img]]


class TestEndToEndTrainGraph:
    def test_five_module_graph_runs_forward_backward_and_step(self, monkeypatch):
        """Full 5-module DAG (vision + ngram + text + llm + mtp): CE + indexer KL + MTP loss."""
        _patch_cpu_attention(monkeypatch)
        modules = build_toy_modules(with_ngram=True, dspark=True)
        model = build_toy_omni(modules)
        model.train()

        ngram_params = list(modules[NGRAM].parameters())
        assert ngram_params and all(not p.requires_grad for p in ngram_params)
        mtp_params = [p for n, p in modules[MTP].named_parameters() if n.startswith("model.mtp.")]
        assert mtp_params and all(p.requires_grad for p in mtp_params)

        trainable = [p for p in model.parameters() if p.requires_grad]
        probe = next(p for n, p in model.named_parameters() if n.startswith(f"{LLM}.") and p.requires_grad)
        before = probe.detach().clone()
        opt = torch.optim.AdamW(trainable, lr=1e-3)

        out = model({"conversation_list": toy_conversation()})
        loss = out["loss"]
        assert torch.isfinite(loss) and loss.requires_grad
        assert {f"{TEXT}.decode.ce_loss", f"{TEXT}.decode.mtp_loss", f"{LLM}.forward.indexer_kl_loss"} <= set(
            out["losses"]
        )
        assert set(out["loss_tokens"]) == set(out["losses"])
        assert all(int(v.item()) > 0 for v in out["loss_tokens"].values())
        torch.testing.assert_close(loss, sum(out["losses"].values()))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        assert all(p.grad is None for p in ngram_params)
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in mtp_params)
        opt.step()
        assert not torch.equal(probe.detach(), before)

    def test_three_module_no_ngram_mtp_graph_trains(self, monkeypatch):
        """3-module DAG (`deepgemm/graph_no_ngram_mtp.yaml`): vision + text_encoder + llm."""
        _patch_cpu_attention(monkeypatch)
        modules = build_toy_modules(with_ngram=False, dspark=False)
        model = build_toy_omni(modules)
        model.train()

        out = model({"conversation_list": toy_conversation()})
        assert torch.isfinite(out["loss"])
        assert set(out["losses"]) == {f"{TEXT}.decode.ce_loss", f"{LLM}.forward.indexer_kl_loss"}
        assert set(out["loss_tokens"]) == set(out["losses"])
        out["loss"].backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in modules[LLM].parameters())

    def test_five_module_graph_trains_with_multimodal_tool_turn(self, monkeypatch):
        """5-module DAG encodes both role='user' and role='tool' images and runs backward cleanly."""
        _patch_cpu_attention(monkeypatch)
        modules = build_toy_modules(with_ngram=True, dspark=True)
        model = build_toy_omni(modules)
        model.train()

        user_ids = torch.tensor([7, 8, 9], dtype=torch.long)
        call_ids = torch.tensor([11, 12, 13], dtype=torch.long)
        tool_text_ids = torch.tensor([15, 16], dtype=torch.long)
        ans_ids = torch.tensor([18, 19, 20, 21], dtype=torch.long)

        user_img = ConversationItem(
            type="image",
            value=torch.randn(1, 3, 4, 4),
            role="user",
            meta={"_omni_vit_grid": [1, 1], "_omni_token_types": image_token_types(1, 1), "_omni_token_len": 4},
        )
        tool_img = ConversationItem(
            type="image",
            value=torch.randn(1, 3, 4, 4),
            role="tool",
            meta={
                "tool_call_id": "call_0",
                "_omni_vit_grid": [1, 1],
                "_omni_token_types": image_token_types(1, 1),
                "_omni_token_len": 4,
            },
        )
        sample = [
            user_img,
            ConversationItem(
                type="text",
                value=user_ids,
                role="user",
                meta={"input_ids": user_ids.clone(), "labels": torch.full_like(user_ids, -100)},
            ),
            ConversationItem(
                type="text",
                value=call_ids,
                role="assistant",
                meta={"input_ids": call_ids.clone(), "labels": call_ids.clone()},
            ),
            ConversationItem(
                type="text",
                value=tool_text_ids,
                role="user",
                meta={"input_ids": tool_text_ids.clone(), "labels": torch.full_like(tool_text_ids, -100)},
            ),
            tool_img,
            ConversationItem(
                type="text",
                value=ans_ids,
                role="assistant",
                meta={"input_ids": ans_ids.clone(), "labels": ans_ids.clone()},
            ),
        ]

        out = model({"conversation_list": [sample]})
        loss = out["loss"]
        assert torch.isfinite(loss) and loss.requires_grad
        assert {f"{TEXT}.decode.ce_loss", f"{TEXT}.decode.mtp_loss", f"{LLM}.forward.indexer_kl_loss"} <= set(
            out["losses"]
        )
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in modules[VISION].parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in modules[LLM].parameters())

    def test_five_module_graph_token_mean_count_and_grad_accum_step(self, monkeypatch):
        """DeepSeek-V4.1 multi-loss (ce + mtp + indexer_kl) runs OmniTrainer token_mean across 2 unequal micro-batches."""
        from contextlib import nullcontext
        from types import SimpleNamespace

        from veomni.trainer.omni.omni_trainer import OmniTrainer

        _patch_cpu_attention(monkeypatch)
        modules = build_toy_modules(with_ngram=True, dspark=True)
        model = build_toy_omni(modules)
        model.train()

        # Micro-batch 0: short text + dummy image.
        mb0 = {"conversation_list": toy_conversation()}
        # Micro-batch 1: longer text + real non-dummy image with stamped _OMNI_TOKEN_LEN.
        user_ids = torch.tensor([5, 6, 7, 8, 9, 10], dtype=torch.long)
        asst_ids = torch.tensor([11, 12, 13, 14, 15, 16, 17, 18], dtype=torch.long)
        img_types = image_token_types(1, 1)
        mb1 = {
            "conversation_list": [
                [
                    ConversationItem(
                        type="text",
                        value=user_ids,
                        role="user",
                        meta={"input_ids": user_ids.clone(), "labels": torch.full_like(user_ids, -100)},
                    ),
                    ConversationItem(
                        type="image",
                        value=torch.randn(1, 3, 4, 4),
                        role="user",
                        meta={
                            "_omni_vit_grid": [1, 1],
                            "_omni_token_types": img_types,
                            _OMNI_TOKEN_LEN: int(img_types.numel()),
                        },
                    ),
                    ConversationItem(
                        type="text",
                        value=asst_ids,
                        role="assistant",
                        meta={"input_ids": asst_ids.clone(), "labels": asst_ids.clone()},
                    ),
                ]
            ]
        }

        # Verify pre-counted window tokens match forward-reported _loss_tokens identically for all 3 losses.
        window_counts = model.count_loss_tokens([mb0, mb1])
        expected_keys = {f"{TEXT}.decode.ce_loss", f"{TEXT}.decode.mtp_loss", f"{LLM}.forward.indexer_kl_loss"}
        assert expected_keys <= set(window_counts)

        # Clone conversations for independent forward verification before trainer clears micro_batches.
        def _clone_mb(mb):
            return {
                "conversation_list": [
                    [
                        ConversationItem(
                            type=p.type,
                            value=p.value.clone() if isinstance(p.value, torch.Tensor) else p.value,
                            role=p.role,
                            is_dummy=p.is_dummy,
                            meta={k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in p.meta.items()},
                        )
                        for p in sample
                    ]
                    for sample in mb["conversation_list"]
                ]
            }

        with torch.no_grad():
            out0 = model(_clone_mb(mb0))
            out1 = model(_clone_mb(mb1))
        for k in expected_keys:
            assert int(window_counts[k].item()) == int(out0["loss_tokens"][k].item() + out1["loss_tokens"][k].item())

        # Now execute a full OmniTrainer.train_step under loss_reduction="token_mean" with num_micro_steps=2.
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=1e-3)
        sched = SimpleNamespace(step=lambda: None)
        runtime_stub = SimpleNamespace(
            forward=model.forward,
            count_loss_tokens=model.count_loss_tokens,
            clip_grad_norm=lambda: torch.tensor(1.0),
            optimizer=opt,
            lr_scheduler=sched,
        )
        trainer = OmniTrainer.__new__(OmniTrainer)
        trainer.device = torch.device("cpu")
        trainer.state = SimpleNamespace(global_step=0)
        trainer.args = SimpleNamespace(
            train=SimpleNamespace(
                loss_reduction="token_mean",
                sync_each_train_step=False,
                enable_batch_invariant_mode=False,
            )
        )
        trainer.model = runtime_stub
        trainer.model_fwd_context = nullcontext()
        trainer.model_bwd_context = nullcontext()
        trainer._reset_async_activation_offload_if_enabled = lambda: None
        trainer.on_step_begin = lambda **kwargs: None
        trainer.sync_before_train_step = lambda: None
        trainer.model_reshard = lambda *a, **k: None
        trainer.preforward = lambda mb: mb
        captured = {}
        trainer.on_step_end = lambda **kwargs: captured.update(kwargs)

        trainer.train_step(iter([[mb0, mb1]]))
        assert set(captured["loss_dict"]) == expected_keys
        assert all(math.isfinite(v) and v > 0 for v in captured["loss_dict"].values())
        assert captured["loss"] == pytest.approx(sum(captured["loss_dict"].values()), rel=1e-6)

    def test_freeze_n_trainable_layers_and_frozen_mtp_skip(self, monkeypatch):
        _patch_cpu_attention(monkeypatch)
        modules = build_toy_modules(with_ngram=True, dspark=True, n_trainable_layers=1, freeze_mtp=True)
        called = []
        orig = modules[MTP].model.forward_train
        modules[MTP].model.forward_train = lambda *a, **kw: (called.append(True), orig(*a, **kw))[1]

        model = build_toy_omni(modules)
        model.train()
        out = model({"conversation_list": toy_conversation()})
        out["loss"].backward()

        assert called == []
        frozen = [p for n, p in modules[LLM].named_parameters() if n.startswith("model.layers.1.")]
        trained = [p for n, p in modules[LLM].named_parameters() if n.startswith("model.layers.0.")]
        assert frozen and all(p.grad is None for p in frozen)
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in trained)

    @pytest.mark.parametrize("detach_backbone", [True, False])
    def test_mtp_detach_backbone_controls_gradient_flow(self, monkeypatch, detach_backbone):
        _patch_cpu_attention(monkeypatch)
        modules = build_toy_modules(with_ngram=True, dspark=True)
        assert modules[MTP].config.detach_backbone is True
        modules[MTP].config.detach_backbone = detach_backbone
        if detach_backbone:
            modules[MTP].gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model = build_toy_omni(modules)
        model.train()
        user, assistant, img = toy_conversation()[0]
        img.is_dummy = False
        out = model({"conversation_list": [[img, user, assistant]]})
        out["losses"][f"{TEXT}.decode.mtp_loss"].backward()

        def _has_grad(mod):
            return any(p.grad is not None and p.grad.abs().sum() > 0 for p in mod.parameters())

        assert _has_grad(modules[MTP])
        if detach_backbone:
            assert not _has_grad(modules[LLM])
            assert not _has_grad(modules[VISION])
            assert modules[TEXT].embed_tokens.weight.grad is None
            assert modules[TEXT].lm_head.weight.grad is None
            # Also verify the zero-supervised-token fallback branch of _dspark_loss keeps lm_head detached.
            zero_hidden = torch.randn(1, 2, HIDDEN, requires_grad=True)
            zero_bias = torch.randn(1, 2, VOCAB, requires_grad=True)
            zero_labels = torch.full((1, 2), -100, dtype=torch.long)
            zero_loss, _ = modules[TEXT]._dspark_loss(zero_hidden, zero_bias, zero_labels, detach_lm_head=True)
            zero_loss.backward()
            assert modules[TEXT].lm_head.weight.grad is None
        else:
            assert _has_grad(modules[LLM])
            assert _has_grad(modules[VISION])
            assert modules[TEXT].embed_tokens.weight.grad is not None
            assert modules[TEXT].lm_head.weight.grad is not None

    @pytest.mark.parametrize("mode", ["eval", "frozen"])
    def test_mtp_skipped_forward_pre_returns_non_empty_kwargs_for_fsdp2(self, monkeypatch, mode):
        """Skipped MTP forward_pre must return non-empty kwargs for FSDP2 root pre-forward compatibility."""
        _patch_cpu_attention(monkeypatch)
        modules = build_toy_modules(with_ngram=True, dspark=True, freeze_mtp=(mode == "frozen"))
        mtp = modules[MTP]
        if mode == "eval":
            mtp.eval()
        conversation = toy_conversation()

        pre_out = mtp.forward_pre(conversation_list=conversation, dspark_inputs={"draft_hiddens": []})
        assert pre_out == {"draft_hiddens": None}

        fwd_out = mtp.forward(**pre_out)
        assert fwd_out == {}
        post_out = mtp.forward_post(**fwd_out)
        assert post_out == {"conversation_list": conversation, "dspark_inputs": None}

        if mode == "eval":
            model = build_toy_omni(modules)
            model.eval()
            with torch.no_grad():
                out = model({"conversation_list": toy_conversation()})
            assert torch.isfinite(out["loss"])

    @pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
    def test_mtp_skipped_forward_through_fsdp2_root_pre_forward(self, tmp_path):
        """FSDP2-wrapped MTP must pass skipped eval/frozen calls through ``_root_pre_forward``."""
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard
        from torch.distributed.tensor import DTensor

        from veomni.distributed.parallel_state import clear_parallel_state
        from veomni.distributed.utils import sort_fqn_by_submodule_first
        from veomni.models.seed_omni.utils.dispatch import call_graph_endpoint
        from veomni.utils.device import (
            IS_CUDA_AVAILABLE,
            IS_NPU_AVAILABLE,
            get_device_type,
            get_dist_comm_backend,
            get_torch_device,
        )

        if not (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE) or not get_torch_device().is_available():
            pytest.skip("needs a visible accelerator for the FSDP2 path")

        get_torch_device().set_device(0)
        dist.init_process_group(
            backend=get_dist_comm_backend(), init_method=f"file://{tmp_path / 'rendezvous'}", world_size=1, rank=0
        )
        try:
            device = f"{get_device_type()}:0"
            mesh = init_device_mesh(get_device_type(), (1,))
            for mode in ("eval", "frozen"):
                mtp = build_toy_modules(with_ngram=False, dspark=True, freeze_mtp=(mode == "frozen"))[MTP].to(device)
                if mode == "eval":
                    mtp.eval()
                else:
                    mtp.train()
                wrap_targets = set(mtp._no_split_modules)
                by_fqn = {fqn: mod for fqn, mod in mtp.named_modules() if type(mod).__name__ in wrap_targets}
                for fqn in sort_fqn_by_submodule_first(list(by_fqn)):
                    fully_shard(by_fqn[fqn], mesh=mesh)
                fully_shard(mtp, mesh=mesh)
                assert any(isinstance(p, DTensor) for p in mtp.parameters())

                conversation = toy_conversation()
                inputs = mtp.pre_forward(
                    method="forward", conversation_list=conversation, dspark_inputs={"draft_hiddens": []}
                )
                assert inputs == {"draft_hiddens": None}
                ctx = torch.no_grad() if mode == "eval" else torch.enable_grad()
                with ctx:
                    fwd_out = call_graph_endpoint(mtp, mtp, method="forward", kwargs=inputs)
                    post_out = mtp.post_forward(method="forward", **fwd_out)
                assert fwd_out == {}
                assert post_out == {"conversation_list": conversation, "dspark_inputs": None}
        finally:
            dist.destroy_process_group()
            clear_parallel_state()

    def test_parallel_plans_resolve_on_llm_mtp_and_ngram(self):
        modules = build_toy_modules(with_ngram=True, dspark=True)
        llm_names = {n for n, _ in modules[LLM].named_parameters()}
        for pattern in modules[LLM].get_parallel_plan().extra_parallel_plan["ep"]:
            if pattern.startswith("model.mtp."):
                continue
            assert pattern.replace("*", "0") in llm_names
        mtp_names = {n for n, _ in modules[MTP].named_parameters()}
        assert "model.mtp.0.mlp.experts.gate_up_proj" in mtp_names
        ngram_names = {n for n, _ in modules[NGRAM].named_parameters()}
        for pattern in modules[NGRAM].get_parallel_plan().extra_parallel_plan["emb"]:
            assert pattern in ngram_names


class TestLinearFactoryAndOpsBinding:
    def test_plain_training_linears_and_quantized_fail_fast(self):
        lin = make_linear(16, 8, bias=False, quant_dtype=None)
        assert isinstance(lin, torch.nn.Linear) and not isinstance(lin, DeepseekV41Linear)
        grouped = make_grouped_linear(16, 8, n_groups=2, quant_dtype=None)
        assert isinstance(grouped, torch.nn.Linear)

        q_lin = DeepseekV41Linear(32, 32, quant_dtype=torch.float8_e4m3fn)
        with pytest.raises(ValueError, match="pre-quantized"):
            q_lin(torch.randn(2, 32))

        q_cfg = tiny_llm_config()
        experts = DeepseekV41QuantizedExperts(q_cfg, quant_dtype=torch.int8)
        with pytest.raises(ValueError, match="pre-quantized"):
            experts(torch.randn(2, HIDDEN), torch.zeros(2, 2, dtype=torch.long), torch.ones(2, 2))

    def test_module_level_ops_implementation_binds_llm_and_vision_ops(self):
        llm_cfg = tiny_llm_config(
            ops_implementation={
                "mhc_implementation": "eager",
                "moe_implementation": "eager",
                "rms_norm_implementation": "eager",
                "gated_mlp_implementation": "eager",
                "linear_implementation": "eager",
                "kv_round_implementation": "eager",
                "dsa_attention_implementation": "eager",
                "dsa_indexer_implementation": "eager",
                "rotary_pos_emb_implementation": "eager",
            }
        )
        llm = DeepseekV41Llm(llm_cfg)
        layer0 = llm.model.layers[0]
        assert isinstance(llm.model.veomni_mhc_collapse, VeomniOp) and llm.model.veomni_mhc_collapse.impl == "eager"
        assert isinstance(layer0.attn_hc.veomni_mhc_pre, VeomniOp) and layer0.attn_hc.veomni_mhc_pre.impl == "eager"
        assert isinstance(layer0.ffn_hc.veomni_mhc_pre, VeomniOp) and layer0.ffn_hc.veomni_mhc_pre.impl == "eager"
        assert isinstance(layer0.veomni_mhc_post, VeomniOp) and layer0.veomni_mhc_post.impl == "eager"
        assert isinstance(layer0.mlp.experts.veomni_moe, VeomniOp) and layer0.mlp.experts.veomni_moe.impl == "eager"
        assert isinstance(layer0.mlp.shared_experts.veomni_gated_mlp, VeomniOp)
        assert isinstance(layer0.self_attn.veomni_wq_a, VeomniOp) and layer0.self_attn.veomni_wq_a.impl == "eager"
        assert isinstance(layer0.self_attn.veomni_rope, VeomniOp) and layer0.self_attn.veomni_rope.impl == "eager"
        assert (
            isinstance(layer0.self_attn.veomni_dsa_attention, VeomniOp)
            and layer0.self_attn.veomni_dsa_attention.impl == "eager"
        )
        assert (
            layer0.self_attn.indexer is not None
            and isinstance(layer0.self_attn.indexer.veomni_dsa_indexer, VeomniOp)
            and layer0.self_attn.indexer.veomni_dsa_indexer.impl == "eager"
        )
        assert isinstance(layer0.input_layernorm.veomni_rms_norm, VeomniOp)

        vision = DeepseekV41VisionEncoder(tiny_vision_config())
        v_block0 = vision.vision.blocks[0]
        assert isinstance(v_block0.attn.veomni_attn, VeomniOp) and v_block0.attn.veomni_attn.impl == "veomni_sdpa"
        assert isinstance(v_block0.attn.veomni_rope, VeomniOp)
        assert isinstance(v_block0.norm1.veomni_rms_norm, VeomniOp)

        text_eager_cfg = tiny_text_config()
        text_eager_cfg.ops_implementation = {"cross_entropy_loss_implementation": "eager"}
        text_eager = DeepseekV41TextEncoder(text_eager_cfg)
        assert text_eager.veomni_dspark_ce.impl == "eager"

    @pytest.mark.parametrize("attn_impl", ["eager", "veomni_eager"])
    def test_vision_attention_eager_selection_bypasses_flash_attn(self, attn_impl):
        """Explicit ``eager`` (normalized to ``veomni_eager`` under veomni backend) runs through VeomniOp."""
        cfg = tiny_vision_config(
            ops_implementation={"attn_implementation": attn_impl, "rms_norm_implementation": "eager"}
        )
        vision = DeepseekV41VisionEncoder(cfg)
        attn = vision.vision.blocks[0].attn
        assert isinstance(attn.veomni_attn, VeomniOp)
        assert attn.veomni_attn.impl == "veomni_eager"

        x = torch.randn(4, cfg.hidden_size)
        cos = torch.ones(4, 1, attn.head_dim // 2)
        sin = torch.zeros(4, 1, attn.head_dim // 2)
        cu_seqlens = torch.tensor([0, 4], dtype=torch.int32)
        out = attn(x, cos, sin, cu_seqlens, max_seqlen=4)
        assert out.shape == x.shape
        assert out.dtype == x.dtype


class TestNgramPackingAndCP:
    def test_sharded_image_span_keeps_full_length(self):
        text_a = ConversationItem(
            type="text", value=torch.tensor([5, 6]), role="user", meta={"input_ids": torch.tensor([5, 6])}
        )
        text_b = ConversationItem(
            type="text", value=torch.tensor([7]), role="user", meta={"input_ids": torch.tensor([7])}
        )
        sharded = ConversationItem(type="image", value=torch.randn(3, HIDDEN), role="user", meta={_OMNI_TOKEN_LEN: 8})
        full = ConversationItem(type="image", value=torch.randn(8, HIDDEN), role="user")

        row_sharded = pack_ngram_inputs([[text_a, sharded, text_b]], torch.device("cpu"), PAD)
        row_full = pack_ngram_inputs([[text_a, full, text_b]], torch.device("cpu"), PAD)
        for got, want in zip(row_sharded, row_full, strict=True):
            assert torch.equal(got, want)
        assert row_sharded[0].shape == (1, 11)

    def test_cp_tail_rank_beyond_valid_len_returns_exact_local_len_zeros(self):
        model = DeepseekV41Ngram(tiny_ngram_config([0]))
        input_ids = torch.tensor([[5, 6]], dtype=torch.long)
        token_mask = torch.ones_like(input_ids, dtype=torch.bool)
        # cp_size=4, valid_len=2 -> full_len=4, local_len=1; rank 3 covers [3, 4) > valid_len=2.
        out = model(input_ids=input_ids, token_mask=token_mask, cp_size=4, cp_rank=3)
        assert len(out["ngram_embeds"]) == 1
        assert out["ngram_embeds"][0].shape == (1, 1, ENGRAM_HEADS * (MAX_NGRAM - 1), ENGRAM_HEAD_DIM)
        assert torch.count_nonzero(out["ngram_embeds"][0]) == 0

    def test_cp_short_sequence_quantized_with_all_padding_tail_ranks_matches_unsharded(self):
        """Short sequences under CP leave trailing ranks with empty local slices on FP8 tables."""
        from veomni.models.seed_omni.modules.deepseek_v41.checkpoint_tensor_converter import (
            QUANT_BLOCK_SIZE,
            SCALE_FMT,
            quant_fp8_blockwise,
        )

        dim = 64
        config = DeepseekV41NgramConfig(
            layer_ids=[1, 14],
            num_embeddings=[64, 64],
            max_ngram_size=2,
            n_heads=2,
            head_dim=dim,
            vocab_size=32,
            hash_vocab_size=16,
            compressed_vocab_size=16,
            make_table_rows_divisible_by=8,
            weight_quantization={"weight_block_size": [QUANT_BLOCK_SIZE, QUANT_BLOCK_SIZE], "scale_fmt": SCALE_FMT},
        )
        model = DeepseekV41Ngram(config)
        torch.manual_seed(7)
        with torch.no_grad():
            model.token_map.copy_(torch.arange(config.vocab_size) % config.compressed_vocab_size)
            for table in model.tables:
                packed, scale = quant_fp8_blockwise(
                    torch.randn(table.weight.shape, dtype=torch.bfloat16), block=(1, QUANT_BLOCK_SIZE)
                )
                table.weight.copy_(packed)
                table.weight_scale.copy_(scale)

        # seq_len=5, cp_size=4 -> full_len=8, local_len=2: rank 2 is partial ([4, 6)), rank 3 is empty ([6, 8)).
        seq_len, cp_size = 5, 4
        input_ids = torch.randint(0, config.vocab_size, (1, seq_len))
        unsharded = model(input_ids)["ngram_embeds"]

        local_len = (seq_len + (-seq_len % cp_size)) // cp_size
        per_layer_shards = [[] for _ in config.layer_ids]
        for cp_rank in range(cp_size):
            sharded = model(input_ids, cp_size=cp_size, cp_rank=cp_rank)["ngram_embeds"]
            assert len(sharded) == len(config.layer_ids)
            for layer_idx, rows in enumerate(sharded):
                assert rows.dtype is torch.bfloat16
                assert rows.shape[1] == local_len
                per_layer_shards[layer_idx].append(rows)

        for layer_idx, shards in enumerate(per_layer_shards):
            stitched = torch.cat(shards, dim=1)
            torch.testing.assert_close(stitched[:, :seq_len], unsharded[layer_idx], rtol=0, atol=0)
            assert (stitched[:, seq_len:] == 0).all()


class TestReviewRegressions:
    def test_vision_freeze_aligner_independent_and_forward_pre_kwargs_and_dummy_filter(self):
        cfg = tiny_vision_config()
        cfg.freeze = False
        cfg.freeze_aligner = True
        cfg.enable_vision = True
        vis = DeepseekV41VisionEncoder(cfg)
        vis.freeze_model()
        assert all(p.requires_grad for p in vis.vision.parameters())
        assert not any(p.requires_grad for p in vis.aligner.parameters())
        assert (
            not vis.image_start.requires_grad
            and not vis.image_end.requires_grad
            and not vis.image_newline.requires_grad
        )

        from veomni.models.seed_omni.modules.deepseek_v41.vision.processing import _OMNI_TOKEN_TYPES, _OMNI_VIT_GRID

        grid = [2, 2]
        patches = torch.zeros(4, 3, cfg.patch_size, cfg.patch_size)
        types = image_token_types(1, 1)
        real_item = ConversationItem(
            type="image",
            value=patches,
            role="user",
            is_dummy=False,
            meta={_OMNI_VIT_GRID: grid, _OMNI_TOKEN_TYPES: types},
        )
        dummy_item = ConversationItem(
            type="image",
            value=patches,
            role="user",
            is_dummy=True,
            meta={_OMNI_VIT_GRID: grid, _OMNI_TOKEN_TYPES: types},
        )
        # Accepts extra multisource keys (ds_idx/source_name) and skips dummy items when real images exist.
        out = vis.forward_pre(
            conversation_list=[[real_item], [dummy_item]],
            ds_idx=torch.tensor([0, 1]),
            source_name="mix",
        )
        assert out["grids"] == [grid]
        assert len(vis._visual_output_slots) == 1 and vis._visual_output_slots[0].item is real_item

    def test_llm_get_decoder_exposes_backbone_layers(self):
        cfg = tiny_llm_config()
        llm = DeepseekV41Llm(cfg)
        decoder = llm.get_decoder()
        assert decoder is llm.model
        assert len(decoder.layers) == cfg.num_hidden_layers

    def test_attn_sink_follows_default_dtype(self):
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            llm = DeepseekV41Llm(tiny_llm_config())
        finally:
            torch.set_default_dtype(prev_dtype)
        for layer in llm.model.layers:
            assert layer.self_attn.attn_sink.dtype == torch.bfloat16

    def test_llm_and_mtp_inherit_base_fsdp_cpu_offload_device_resolution(self):
        from veomni.models.checkpoint.weights import init_empty_weights
        from veomni.models.modeling_base import set_fsdp_cpu_offload_device

        mtp_schedule = shrink_layer_schedule(N_LAYERS, n_draft=1)
        mtp_schedule.pop("kept_layer_ids", None)
        mtp_cfg = DeepseekV41MtpConfig(
            **(
                tiny_llm_config(
                    dspark_block_size=2,
                    dspark_markov_rank=16,
                    dspark_n_routed_experts=4,
                    dspark_num_experts_per_tok=2,
                    **mtp_schedule,
                ).to_dict()
            )
        )
        fake_dev = torch.device("privateuseone", 0)

        for cls, cfg in ((DeepseekV41Llm, tiny_llm_config()), (DeepseekV41Mtp, mtp_cfg)):
            mod = cls(cfg)
            assert mod.device == torch.device("cpu")

            set_fsdp_cpu_offload_device(mod, fake_dev)
            assert mod.device == fake_dev

            with init_empty_weights():
                empty_mod = cls(cfg)
            assert empty_mod.device.type == "meta"

            with torch.device("meta"):
                meta_mod = cls(cfg)
            assert meta_mod.device.type == "meta"

    def test_reentrant_gradient_checkpointing_rejected_on_llm_and_mtp(self):
        llm = DeepseekV41Llm(tiny_llm_config())
        with pytest.raises(ValueError, match="reentrant"):
            llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        mtp_schedule = shrink_layer_schedule(N_LAYERS, n_draft=1)
        mtp_schedule.pop("kept_layer_ids", None)
        mtp_cfg = DeepseekV41MtpConfig(
            **(
                tiny_llm_config(
                    dspark_block_size=2,
                    dspark_markov_rank=16,
                    dspark_n_routed_experts=4,
                    dspark_num_experts_per_tok=2,
                    **mtp_schedule,
                ).to_dict()
            )
        )
        mtp = DeepseekV41Mtp(mtp_cfg)
        with pytest.raises(ValueError, match="reentrant"):
            mtp.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        mtp.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def test_indexer_ops_selection_candidate_mask_zero_width_and_ratio_validation(self, monkeypatch):
        from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import (
            DeepseekV41Attention,
            DeepseekV41Indexer,
            DeepseekV41Llm,
            SharedAttentionState,
            build_compression_plans,
            resolve_module_op_impl,
        )

        # Mapping-form OpsSelection and per-site overrides resolve cleanly in both directions.
        base_ops = {
            "mhc_implementation": "eager",
            "moe_implementation": "eager",
            "rms_norm_implementation": "eager",
            "gated_mlp_implementation": "eager",
            "linear_implementation": "eager",
            "kv_round_implementation": "eager",
        }
        cfg = tiny_llm_config(ops_implementation={**base_ops, "dsa_indexer_implementation": {"name": "tilelang"}})
        assert (
            resolve_module_op_impl(cfg, "dsa_indexer_implementation").resolve(site="layers.1.indexer")[0] == "tilelang"
        )

        cfg_override_tl = tiny_llm_config(
            ops_implementation={
                **base_ops,
                "dsa_indexer_implementation": {
                    "name": "eager",
                    "overrides": [{"site": r"layers\.1\.indexer", "name": "tilelang"}],
                },
            }
        )
        sel_tl = resolve_module_op_impl(cfg_override_tl, "dsa_indexer_implementation")
        assert sel_tl.resolve(site="layers.0.indexer")[0] == "eager"
        assert sel_tl.resolve(site="layers.1.indexer")[0] == "tilelang"
        assert DeepseekV41Indexer(cfg_override_tl, layer_idx=0).veomni_dsa_indexer.impl == "eager"

        cfg_override_eager = tiny_llm_config(
            ops_implementation={
                **base_ops,
                "dsa_indexer_implementation": {
                    "name": "tilelang",
                    "overrides": [{"site": r"layers\.1\.indexer", "name": "eager"}],
                },
            }
        )
        sel_eager = resolve_module_op_impl(cfg_override_eager, "dsa_indexer_implementation")
        assert sel_eager.resolve(site="layers.0.indexer")[0] == "tilelang"
        assert sel_eager.resolve(site="layers.1.indexer")[0] == "eager"
        assert DeepseekV41Indexer(cfg_override_eager, layer_idx=1).veomni_dsa_indexer.impl == "eager"

        # Rejected non-candidate slots become -1 / -inf when fewer than topk candidates survive.
        cfg_cand = tiny_llm_config(
            num_hidden_layers=3,
            compress_ratios=[2, 1, 1],
            kv_source_layer_ids=[0, 1],
            index_source_layer_ids=[0, 1, 2],
            candidate_source_layer_id=1,
            engram_layer_ids=[0],
            dspark_target_layer_ids=[0, 1, 2],
            index_topk=4,
            candidate_block_size=1,
            candidate_topk_blocks=1,
        )
        idx_cand = DeepseekV41Indexer(cfg_cand, layer_idx=2)
        assert idx_cand.uses_candidates is True
        seq_len = 8
        pos = torch.arange(seq_len).unsqueeze(0)
        plan = build_compression_plans(cfg_cand, pos, [(0, seq_len)])[cfg_cand.compress_ratios[2]]
        shared = SharedAttentionState(candidates=torch.zeros(1, seq_len, plan.compressed_len, dtype=torch.bool))
        shared.candidates[:, :, 0] = True
        hidden = torch.randn(1, seq_len, cfg_cand.hidden_size)
        q_res = torch.randn(1, seq_len, cfg_cand.q_lora_rank)
        index_k = torch.randn(1, plan.compressed_len, cfg_cand.index_head_dim)
        cos = torch.ones(1, seq_len, cfg_cand.qk_rope_head_dim)
        sin = torch.zeros(1, seq_len, cfg_cand.qk_rope_head_dim)
        topk_idxs, student = idx_cand(hidden, q_res, index_k, plan, shared, cos, sin, return_scores=True)
        # Only slot 0 is a valid candidate; candidate 0 must survive for every query and all other slots must be -1 / -inf.
        assert ((topk_idxs == -1) | (topk_idxs == 0)).all()
        assert ((topk_idxs == 0).sum(dim=-1) == 1).all()
        assert torch.isfinite(student[topk_idxs == 0]).all()
        assert torch.isneginf(student[topk_idxs == -1]).all()

        # Eager indexer also accepts a compact block mask published by a TileLang candidate source.
        cfg_block = tiny_llm_config(
            num_hidden_layers=3,
            compress_ratios=[2, 1, 1],
            kv_source_layer_ids=[0, 1],
            index_source_layer_ids=[0, 1, 2],
            candidate_source_layer_id=1,
            engram_layer_ids=[0],
            dspark_target_layer_ids=[0, 1, 2],
            index_topk=4,
            candidate_block_size=2,
            candidate_topk_blocks=1,
        )
        idx_block = DeepseekV41Indexer(cfg_block, layer_idx=2)
        num_blocks = (plan.compressed_len + cfg_block.candidate_block_size - 1) // cfg_block.candidate_block_size
        block_mask = torch.zeros(1, seq_len, num_blocks, dtype=torch.bool)
        block_mask[:, :, 0] = True  # covers slots 0 and 1
        topk_blk, _ = idx_block(
            hidden, q_res, index_k, plan, SharedAttentionState(candidates=block_mask), cos, sin, return_scores=False
        )
        assert ((topk_blk == -1) | (topk_blk == 0) | (topk_blk == 1)).all()
        assert (topk_blk[:, 1:] == 1).any()

        # _indexer_loss handles width == 0 without negative-zero slicing.
        attn = DeepseekV41Attention(cfg_cand, layer_idx=0)
        q = torch.randn(1, 2, cfg_cand.num_attention_heads, cfg_cand.head_dim)
        kv = torch.randn(1, 2, cfg_cand.head_dim)
        lse = torch.zeros(1, 2, cfg_cand.num_attention_heads)
        terms = attn._indexer_loss(q, kv, torch.zeros(1, 2, 2, dtype=torch.int32), lse, torch.empty(1, 2, 0))
        assert terms.kl.item() == 0.0 and terms.uniform.item() == 0.0

        # Mismatched compress_ratio between consumer and KV source fails fast.
        with pytest.raises(ValueError, match="compress_ratio"):
            tiny_llm_config(
                num_hidden_layers=3,
                compress_ratios=[2, 4, 4],
                kv_source_layer_ids=[0],
                index_source_layer_ids=[0],
                candidate_source_layer_id=0,
                engram_layer_ids=[0],
                dspark_target_layer_ids=[0, 1, 2],
            )

        # Compressed consumer before the first KV or index source fails fast at config validation.
        with pytest.raises(ValueError, match="before any KV source"):
            tiny_llm_config(
                num_hidden_layers=3,
                compress_ratios=[0, 2, 2],
                kv_source_layer_ids=[2],
                index_source_layer_ids=[2],
                candidate_source_layer_id=2,
                engram_layer_ids=[0],
                dspark_target_layer_ids=[0, 1, 2],
            )
        with pytest.raises(ValueError, match="before any index source"):
            tiny_llm_config(
                num_hidden_layers=3,
                compress_ratios=[2, 2, 2],
                kv_source_layer_ids=[0],
                index_source_layer_ids=[2],
                candidate_source_layer_id=2,
                engram_layer_ids=[0],
                dspark_target_layer_ids=[0, 1, 2],
            )

        # shrink_layer_schedule produces a valid KV/index-ordered schedule for every n_layers in [2, 40]
        # and the n_layers=6, n_draft=0 schedule executes a full forward pass without missing shared.compress_kv.
        for n_layers in range(2, 41):
            sched = shrink_layer_schedule(n_layers, n_draft=0)
            sched.pop("kept_layer_ids", None)
            cfg_shrunk = tiny_llm_config(**sched)
            assert cfg_shrunk.num_hidden_layers == n_layers

        _patch_cpu_attention(monkeypatch)
        sched6 = shrink_layer_schedule(6, n_draft=0)
        sched6.pop("kept_layer_ids", None)
        cfg6 = tiny_llm_config(**sched6)
        llm6 = DeepseekV41Llm(cfg6)
        ngram6 = [
            torch.randn(1, 16, cfg6.engram_n_heads * (MAX_NGRAM - 1), cfg6.engram_head_dim)
            for _ in cfg6.engram_layer_ids
        ]
        out6 = llm6(
            inputs_embeds=torch.randn(1, 16, cfg6.hidden_size),
            position_ids=torch.arange(16).unsqueeze(0),
            ngram_embeds=ngram6,
        )
        assert torch.isfinite(out6["hidden_states"]).all()

    def test_ngram_prime_overflow_empty_dequant_fused_lookup_and_converter_guards(self):
        from veomni.models.seed_omni.modules.deepseek_v41.ngram.modeling import (
            _DEFAULT_ALL_TO_ALL_APPLY,
            AllToAllEmbedding,
            NgramTableDequant,
            NgramTablePadding,
            dequantize_rows,
        )

        # Bound method equality keeps fused lookup active when not monkeypatched.
        assert not (AllToAllEmbedding.apply != _DEFAULT_ALL_TO_ALL_APPLY)

        # Empty FP8 rows dequantize to empty BF16 without dividing by zero.
        empty_rows = torch.empty((0, 128), dtype=torch.float8_e4m3fn)
        empty_scales = torch.empty((0, 1), dtype=torch.float32)
        out = dequantize_rows(empty_rows, empty_scales)
        assert out.shape == (0, 128) and out.dtype == torch.bfloat16

        # Empty FP8 rows still reject mismatched block scale shapes or unsupported block widths.
        for bad_scale_cols in (3, 2):
            bad_scales = torch.empty((0, bad_scale_cols), dtype=torch.float32)
            with pytest.raises(ValueError, match="empty fp8 rows"):
                dequantize_rows(empty_rows, bad_scales)

        # Prime bucket sum exceeding logical num_embeddings fails fast even if floor & padded rows pass.
        small_cfg = DeepseekV41NgramConfig(
            layer_ids=[0],
            num_embeddings=[384],
            make_table_rows_divisible_by=1024,
            max_ngram_size=MAX_NGRAM,
            n_heads=ENGRAM_HEADS,
            head_dim=ENGRAM_HEAD_DIM,
            vocab_size=VOCAB,
            hash_vocab_size=HASH_VOCAB,
            compressed_vocab_size=VOCAB,
            pad_token_id=PAD,
        )
        assert small_cfg.padded_num_embeddings == [1024]
        with pytest.raises(ValueError, match="prime buckets"):
            DeepseekV41Ngram(small_cfg)

        # Truncated checkpoint (< logical_rows) is rejected.
        pad_conv = NgramTablePadding(padded_num_embeddings=[64], num_embeddings=[40])
        with pytest.raises(ValueError, match="outside the expected"):
            pad_conv.convert("tables.0.weight", torch.zeros(32, 16, dtype=torch.bfloat16))

        # Unpaired FP8 table weights are flagged by can_handle_tensor; BF16 weights are not.
        deq_conv = NgramTableDequant(padded_num_embeddings=[64], num_embeddings=[40])
        assert deq_conv.can_handle_tensor("tables.0.weight", torch.zeros(40, 128, dtype=torch.float8_e4m3fn))
        assert not deq_conv.can_handle_tensor("tables.0.weight", torch.zeros(40, 128, dtype=torch.bfloat16))

    def test_build_configs_enables_emit_draft_hiddens_when_mtp_present(self):
        from veomni.models.seed_omni.modules.deepseek_v41.hf_layout import _build_configs

        mtp_schedule = shrink_layer_schedule(N_LAYERS, n_draft=1)
        mtp_schedule.pop("kept_layer_ids", None)
        hf_cfg = {
            "text_config": tiny_llm_config(dspark_block_size=2, **mtp_schedule).to_dict()
            | {
                "engram_num_embeddings": [256],
                "engram_vocab_size": 32,
                "engram_compressed_vocab_size": 32,
                "engram_pad_token_id": 0,
            },
            "vision_config": tiny_vision_config().to_dict(),
        }
        hf_cfg["text_config"].pop("emit_draft_hiddens", None)
        _, _, _, llm_cfg, _ = _build_configs(hf_cfg)
        assert llm_cfg.emit_draft_hiddens is True

    def test_meta_materialization_initializes_all_custom_parameters(self, monkeypatch):
        """Random-init ``_materialize_and_load_weights`` restores every custom LLM, MTP, and Vision parameter."""
        from veomni.distributed import torch_parallelize
        from veomni.models.checkpoint.weights import init_empty_weights

        materialize = torch_parallelize._to_empty_preserving_nonpersistent_buffers

        def _poison_parameters(model, device, preserve_persistent_buffers=False):
            materialize(model, device, preserve_persistent_buffers=preserve_persistent_buffers)
            with torch.no_grad():
                for param in model.parameters():
                    param.fill_(float("nan"))

        monkeypatch.setattr(torch_parallelize, "_to_empty_preserving_nonpersistent_buffers", _poison_parameters)

        mtp_schedule = shrink_layer_schedule(N_LAYERS, n_draft=1)
        mtp_schedule.pop("kept_layer_ids", None)
        llm_cfg = tiny_llm_config(engram_layer_ids=[0])
        mtp_cfg = DeepseekV41MtpConfig(
            **(
                tiny_llm_config(
                    dspark_block_size=2,
                    dspark_markov_rank=16,
                    dspark_n_routed_experts=4,
                    dspark_num_experts_per_tok=2,
                    **mtp_schedule,
                ).to_dict()
            )
        )
        vision_cfg = tiny_vision_config()

        with init_empty_weights():
            llm = DeepseekV41Llm(llm_cfg)
            mtp = DeepseekV41Mtp(mtp_cfg)
            vision = DeepseekV41VisionEncoder(vision_cfg)

        for model in (llm, mtp, vision):
            assert all(param.is_meta for param in model.parameters())
            torch_parallelize._materialize_and_load_weights(
                model,
                None,
                "cpu",
                should_skip_hf_weight_load=False,
                is_peft_model=False,
                adapter_path=None,
                broadcast_from_rank0=False,
            )
            bad = [name for name, p in model.named_parameters() if p.is_meta or not torch.isfinite(p).all()]
            assert not bad, f"{type(model).__name__} left uninitialized parameters: {bad}"

        # LLM: attn_sink == 0, Engram q_weight / k_weight == 1, HyperConnection base == 0 / scale == 1.
        for layer in llm.model.layers:
            assert torch.count_nonzero(layer.self_attn.attn_sink) == 0
            assert torch.count_nonzero(layer.attn_hc.base) == 0
            assert torch.all(layer.attn_hc.scale == 1)
        engram0 = llm.model.layers[0].engram
        assert engram0 is not None
        assert torch.all(engram0.q_weight == 1)
        assert torch.all(engram0.k_weight == 1)

        # MTP: draft stage attn_sink == 0.
        for stage in mtp.model.mtp:
            assert torch.count_nonzero(stage.self_attn.attn_sink) == 0

        # Vision: span delimiters == 0, RMSNorm weights == 1.
        assert torch.count_nonzero(vision.image_start) == 0
        assert torch.count_nonzero(vision.image_end) == 0
        assert torch.count_nonzero(vision.image_newline) == 0
        assert torch.all(vision.vision.blocks[0].norm1.weight == 1)

    def test_indexer_kl_trains_indexer_without_teacher_qk_gradients(self):
        """With eager DSA attention, indexer KL trains the indexer without flowing into teacher Q/KV or backbone."""
        from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import (
            DeepseekV41Attention,
            DeepseekV41RotaryEmbedding,
            SharedAttentionState,
            build_compression_plans,
        )

        torch.manual_seed(0)
        cfg = tiny_llm_config(
            dsa_indexer_loss=True,
            dsa_indexer_loss_coef=1.0,
            ops_implementation={
                "mhc_implementation": "eager",
                "moe_implementation": "eager",
                "rms_norm_implementation": "eager",
                "gated_mlp_implementation": "eager",
                "linear_implementation": "eager",
                "kv_round_implementation": "eager",
                "dsa_attention_implementation": "eager",
                "dsa_indexer_implementation": "eager",
                "rotary_pos_emb_implementation": "eager",
            },
        )
        layer_idx = cfg.index_source_layer_ids[0]
        attn = DeepseekV41Attention(cfg, layer_idx=layer_idx).float().train()
        assert attn.indexer is not None and attn.veomni_dsa_attention.impl == "eager"

        seq_len = 12
        hidden = torch.randn(1, seq_len, cfg.hidden_size, requires_grad=True)
        pos = torch.arange(seq_len).unsqueeze(0)
        rotary = DeepseekV41RotaryEmbedding(cfg)
        plans = build_compression_plans(cfg, pos, [(0, seq_len)])
        shared = SharedAttentionState()

        _, indexer_loss = attn(hidden, pos, rotary, shared, plans)
        assert indexer_loss is not None
        assert indexer_loss.kl.requires_grad
        indexer_loss.kl.backward()

        # Indexer query/weight projections receive non-zero gradients from KL.
        assert attn.indexer.wq_b.weight.grad is not None and attn.indexer.wq_b.weight.grad.abs().sum() > 0
        assert (
            attn.indexer.weights_proj.weight.grad is not None and attn.indexer.weights_proj.weight.grad.abs().sum() > 0
        )

        # Teacher attention projections, compressor, and input hidden_states must receive zero / None gradient.
        assert hidden.grad is None
        for teacher_mod in (attn.wq_a, attn.wq_b, attn.wkv, attn.wo_a, attn.wo_b, attn.q_norm, attn.kv_norm):
            for p in teacher_mod.parameters():
                assert p.grad is None
        assert attn.attn_sink.grad is None
        if attn.compressor is not None:
            for p in attn.compressor.parameters():
                assert p.grad is None

    def test_dense_sparse_mqa_target_chunked_matches_reference_and_handles_empty_shapes(self):
        from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import dense_sparse_mqa_target

        torch.manual_seed(17)
        batch, seq_len, heads, dim, kv_len, topk = 2, 140, 4, 16, 32, 6
        q = torch.randn(batch, seq_len, heads, dim)
        kv = torch.randn(batch, kv_len, dim)
        topk_idxs = torch.randint(-2, kv_len + 2, (batch, seq_len, topk), dtype=torch.int32)
        lse = torch.randn(batch, seq_len, heads)

        actual = dense_sparse_mqa_target(q, kv, topk_idxs, lse)
        expected = eager_sparse_mqa_target_fwd(q, kv, topk_idxs, lse)
        assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)

        # Empty seq_len, kv_len, and topk dimensions all return zero tensors cleanly.
        empty_seq = dense_sparse_mqa_target(
            torch.empty(batch, 0, heads, dim),
            kv,
            torch.empty(batch, 0, topk, dtype=torch.int32),
            torch.empty(batch, 0, heads),
        )
        assert empty_seq.shape == (batch, 0, topk) and empty_seq.dtype == torch.float32

        empty_kv = dense_sparse_mqa_target(q[:, :4], torch.empty(batch, 0, dim), topk_idxs[:, :4], lse[:, :4])
        assert empty_kv.shape == (batch, 4, topk) and empty_kv.dtype == torch.float32
        assert torch.equal(empty_kv, torch.zeros_like(empty_kv))

        empty_topk = dense_sparse_mqa_target(q[:, :4], kv, torch.empty(batch, 4, 0, dtype=torch.int32), lse[:, :4])
        assert empty_topk.shape == (batch, 4, 0) and empty_topk.dtype == torch.float32

    def test_encode_ue8m0_bits_matches_native_cast(self):
        from veomni.models.seed_omni.modules.deepseek_v41.checkpoint_tensor_converter import _encode_ue8m0_bits

        vals = [2.0**e for e in range(-127, 128)] + [float("inf"), float("nan")]
        scales = torch.tensor(vals, dtype=torch.float32)
        expected = scales.to(torch.float8_e8m0fnu).view(torch.uint8)
        actual = _encode_ue8m0_bits(scales).view(torch.uint8)
        assert torch.equal(actual, expected)

    @pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
    @pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU quantized export round-trip requires Ascend NPU")
    def test_quant_blockwise_roundtrip_on_npu(self):
        from veomni.models.seed_omni.modules.deepseek_v41.checkpoint_tensor_converter import (
            dequant_fp4_blockwise,
            dequant_fp8_blockwise,
            quant_fp4_blockwise,
            quant_fp8_blockwise,
        )

        torch.manual_seed(37)
        weight_cpu = torch.randn(32, 64, dtype=torch.bfloat16)
        weight_npu = weight_cpu.to("npu")

        q8_ref, s8_ref = quant_fp8_blockwise(weight_cpu, (32, 32))
        q8_npu, s8_npu = quant_fp8_blockwise(weight_npu, (32, 32))
        assert torch.equal(q8_npu.view(torch.uint8).cpu(), q8_ref.view(torch.uint8))
        assert torch.equal(s8_npu.view(torch.uint8).cpu(), s8_ref.view(torch.uint8))
        assert torch.equal(
            dequant_fp8_blockwise(q8_npu, s8_npu).cpu(),
            dequant_fp8_blockwise(q8_ref, s8_ref),
        )

        q4_ref, s4_ref = quant_fp4_blockwise(weight_cpu, block=32)
        q4_npu, s4_npu = quant_fp4_blockwise(weight_npu, block=32)
        assert torch.equal(q4_npu.cpu(), q4_ref)
        assert torch.equal(s4_npu.view(torch.uint8).cpu(), s4_ref.view(torch.uint8))
        assert torch.equal(
            dequant_fp4_blockwise(q4_npu, s4_npu).cpu(),
            dequant_fp4_blockwise(q4_ref, s4_ref),
        )


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not IS_NPU_AVAILABLE or importlib.util.find_spec("cann_ops_transformer") is None,
    reason="requires Ascend NPU with cann_ops_transformer",
)
def test_cann_two_stage_indexer_modules_on_npu():
    """The indexer modules drive both CANN stages through ``shared.candidates`` for a packed batch."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from veomni.models.seed_omni.modules.deepseek_v41.llm import modeling as llm_modeling
    from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import (
        DeepseekV41Indexer,
        DeepseekV41Llm,
        SharedAttentionState,
        build_compression_plans,
    )
    from veomni.ops.kernels.dsa.indexer.deepseek_v41 import cann as dsv41_cann
    from veomni.ops.kernels.dsa.indexer.deepseek_v41 import eager as dsv41_eager
    from veomni.utils.device import get_device_type

    if not dsv41_cann.sparse_indexer_supported():
        pytest.skip("requires the paired two-stage Lightning Indexer kernels (CANN 9.3.0-beta.2)")
    ratio, topk, block_size, topk_blocks = 4, 512, 8, 64
    base_ops = tiny_llm_config().ops_implementation
    overrides = dict(
        num_hidden_layers=3,
        compress_ratios=[ratio] * 3,
        kv_source_layer_ids=[0],
        index_source_layer_ids=[0, 1, 2],
        candidate_source_layer_id=0,
        engram_layer_ids=[0],
        dspark_target_layer_ids=[0, 1, 2],
        index_n_heads=8,
        index_head_dim=128,
        index_topk=topk,
        candidate_block_size=block_size,
        candidate_topk_blocks=topk_blocks,
    )
    device = torch.device(get_device_type())
    lengths = [2048, 2048]
    cfg = tiny_llm_config(**overrides)
    # Take the position ids from the packed pre-forward so the CANN run mark comes from the model
    # path instead of being set by hand.
    inputs_embeds = torch.randn(1, sum(lengths), cfg.hidden_size, device=device)
    raw_pos = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0).to(device)
    with patch.object(
        llm_modeling,
        "get_parallel_state",
        lambda: SimpleNamespace(cp_size=1, cp_rank=0, cp_group=None, skip_sp_gather_between_modules=True),
    ):
        pos = (
            DeepseekV41Llm(cfg)
            .to(device)
            .packed_forward_pre(inputs_embeds=inputs_embeds, position_ids=raw_pos)["position_ids"]
        )
    slices = pos._sequence_slices
    assert getattr(pos, "_unit_stride_slices", False)
    plan = build_compression_plans(cfg, pos, slices)[ratio]
    seq_len, compressed_len = pos.numel(), plan.compressed_len
    torch.manual_seed(3)
    hidden = torch.randn(1, seq_len, cfg.hidden_size, device=device, dtype=torch.bfloat16)
    q_res = torch.randn(1, seq_len, cfg.q_lora_rank, device=device, dtype=torch.bfloat16)
    index_k = torch.randn(1, compressed_len, cfg.index_head_dim, device=device, dtype=torch.bfloat16)
    cos = torch.ones(1, seq_len, cfg.qk_rope_head_dim, device=device)
    sin = torch.zeros(1, seq_len, cfg.qk_rope_head_dim, device=device)

    def build(impl):
        config = tiny_llm_config(
            **overrides, ops_implementation={**base_ops, "dsa_indexer_implementation": {"name": impl}}
        )
        modules = [DeepseekV41Indexer(config, layer_idx=i) for i in range(3)]
        for module in modules:
            module.to(device=device, dtype=torch.bfloat16).eval()
        return modules

    def run(modules):
        shared = SharedAttentionState()
        outputs = []
        with torch.no_grad():
            for module in modules:
                topk_idxs, _ = module(hidden, q_res, index_k, plan, shared, cos, sin)
                outputs.append(topk_idxs)
        return outputs, shared

    cann_modules = build("cann")
    ops = dsv41_cann._ops()
    dsv41_cann._causal_metadata.cache_clear()
    with (
        patch.object(ops, "lightning_indexer", wraps=ops.lightning_indexer) as dense,
        patch.object(ops, "sparse_lightning_indexer", wraps=ops.sparse_lightning_indexer) as sparse,
        patch.object(dsv41_eager, "wrapper", wraps=dsv41_eager.wrapper) as eager,
    ):
        cann_out, shared = run(cann_modules)
    assert dense.call_count == 2 and sparse.call_count == 4 and eager.call_count == 0
    assert shared.candidates.shape == (1, seq_len, -(-compressed_len // block_size))
    assert [(a, b) for a, b, _ in shared.candidates._cann_native_spans] == [(0, 2048), (2048, 4096)]

    eager_modules = build("eager")
    for cann_module, eager_module in zip(cann_modules, eager_modules):
        eager_module.load_state_dict(cann_module.state_dict())
    eager_out, _ = run(eager_modules)
    # The candidate-source layer keeps its dense top-k; consumers only pick keys inside their candidates.
    for cann_idx, eager_idx in zip(cann_out, eager_out):
        assert cann_idx.shape == eager_idx.shape
    assert torch.equal(cann_out[0][0].cpu().sort(-1).values, eager_out[0][0].cpu().sort(-1).values)
    expanded = shared.candidates[0].repeat_interleave(block_size, dim=-1)[:, :compressed_len]
    for topk_idxs in cann_out[1:]:
        valid = topk_idxs[0] >= 0
        assert expanded.gather(-1, topk_idxs[0].clamp_min(0).long())[valid].all()


def test_packed_pre_forward_keeps_cann_runs_across_cp_padding(monkeypatch):
    """CP padding keeps the per-sample run flag on the padded position ids; irregular positions never get it."""
    from types import SimpleNamespace

    from veomni.models.seed_omni.modules.deepseek_v41.llm import modeling as llm_modeling

    sched = shrink_layer_schedule(2, n_draft=0)
    sched.pop("kept_layer_ids", None)
    cfg = tiny_llm_config(**sched)
    llm = DeepseekV41Llm(cfg)
    lengths = [2047, 2048]
    pos = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0)
    cu_seqlens = torch.tensor([0, 2047, 4095], dtype=torch.int32)
    monkeypatch.setattr(
        llm_modeling,
        "get_parallel_state",
        lambda: SimpleNamespace(cp_size=2, cp_rank=0, cp_group=None, skip_sp_gather_between_modules=True),
    )
    out = llm.packed_forward_pre(
        inputs_embeds=torch.randn(1, 4095, cfg.hidden_size), position_ids=pos, cu_seqlens=cu_seqlens
    )
    padded = out["sequence_shard"].position_ids
    assert padded.shape == (1, 4096) and padded[0, -1] == 0
    assert padded._sequence_slices == ((0, 2047), (2047, 4095), (4095, 4096))
    assert getattr(padded, "_unit_stride_slices", False)

    # Repeated query positions are not unit stride, so the CANN runs stay off and the eager path runs.
    irregular = torch.tensor([[0, 1, 2, 3, 3, 3, 3, 4, 5, 6, 7, 8]])
    monkeypatch.setattr(
        llm_modeling,
        "get_parallel_state",
        lambda: SimpleNamespace(cp_size=1, cp_rank=0, cp_group=None, skip_sp_gather_between_modules=True),
    )
    out = llm.packed_forward_pre(inputs_embeds=torch.randn(1, 12, cfg.hidden_size), position_ids=irregular)
    assert not getattr(out["position_ids"], "_unit_stride_slices", False)
