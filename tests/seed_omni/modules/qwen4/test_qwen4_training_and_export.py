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

"""Phase 2 & 3 tests: Qwen4 training/prefill parity, packed isolation, grad flow, and HF export round-trip."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file

import veomni.models.seed_omni.modules  # noqa: F401
from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import eager_ops_config
from tests.seed_omni.modules.qwen4.test_qwen4_exp_extensions import _tiny_qwen4_text_config
from veomni.models.configuration_base import as_veomni_config
from veomni.models.seed_omni.graphs.generation_graph import GenerationGraph
from veomni.models.seed_omni.graphs.training_graph import TrainingGraph
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.qwen4.carrier import OMNI_GRID, get_infer_state
from veomni.models.seed_omni.modules.qwen4.hf_layout import build_qwen4_hf_layout
from veomni.models.seed_omni.modules.qwen4.llm.configuration import Qwen4LLMConfig
from veomni.models.seed_omni.modules.qwen4.llm.modeling import Qwen4LLM
from veomni.models.seed_omni.modules.qwen4.mtp.configuration import Qwen4MTPConfig
from veomni.models.seed_omni.modules.qwen4.mtp.modeling import Qwen4MTP
from veomni.models.seed_omni.modules.qwen4.ple.configuration import Qwen4PLEConfig
from veomni.models.seed_omni.modules.qwen4.ple.modeling import Qwen4PLEModule
from veomni.models.seed_omni.modules.qwen4.text_encoder.configuration import Qwen4TextEncoderConfig
from veomni.models.seed_omni.modules.qwen4.text_encoder.modeling import Qwen4TextEncoder
from veomni.models.seed_omni.modules.qwen4.vision.configuration import Qwen4VisionEncoderConfig
from veomni.models.seed_omni.modules.qwen4.vision.modeling import Qwen4VisionEncoder
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.models.seed_omni.utils.convert_registry import convert_checkpoint
from veomni.models.seed_omni.utils.hf_layout import read_hf_source, save_hf_source_checkpoint
from veomni.utils.constants import IGNORE_INDEX


QWEN4_VISION = "qwen4_vision"
QWEN4_TEXT_ENCODER = "qwen4_text_encoder"
QWEN4_PLE = "qwen4_ple"
QWEN4_LLM = "qwen4_llm"
QWEN4_MTP = "qwen4_mtp"


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

_CFG_DIR = Path(__file__).resolve().parents[4] / "configs" / "seed_omni" / "Qwen" / "qwen4"


def _tiny_vision_dict(out_hidden_size: int) -> Dict[str, Any]:
    return {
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
        "initializer_range": 0.02,
    }


class _FakeTokenizer:
    eos_token = "<|im_end|>"
    eos_token_id = 1
    pad_token_id = 0

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<|im_start|>": 2, "<|im_end|>": 1, "<|vision_start|>": 3, "<|vision_end|>": 4}.get(token, -1)


def _save_synthetic_assets(root: Path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast, Qwen2VLImageProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    vocab = {"<unk>": 0, "<|im_end|>": 1, "<|im_start|>": 2, "<|vision_start|>": 3, "<|vision_end|>": 4, "a": 5}
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>")),
        unk_token="<unk>",
        pad_token="<unk>",
        bos_token="<|im_start|>",
        eos_token="<|im_end|>",
    ).save_pretrained(root)
    Qwen2VLImageProcessor(
        patch_size=4,
        temporal_patch_size=2,
        merge_size=2,
        min_pixels=4 * 4 * 4,
        max_pixels=4 * 4 * 64,
        size={"shortest_edge": 16, "longest_edge": 32},
    ).save_pretrained(root)
    Qwen3VLVideoProcessor(
        patch_size=4,
        temporal_patch_size=2,
        merge_size=2,
        min_pixels=4 * 4 * 4,
        max_pixels=4 * 4 * 64,
    ).save_pretrained(root)


def _build_tiny_suite(
    *,
    freeze_ple: bool = False,
    detach_backbone: bool = False,
    detach_lm_head: bool = False,
    mtp_loss_weight: float = 0.3,
) -> Dict[str, torch.nn.Module]:
    torch.manual_seed(42)
    text_cfg = _tiny_qwen4_text_config()
    text_dict = text_cfg.to_dict()
    text_dict["mtp"] = {"num_hidden_layers": 1, "layer_types": ["full_attention"], "rope_theta": 10000000}
    vis_dict = _tiny_vision_dict(text_cfg.hidden_size)
    ops = eager_ops_config()

    vis_cfg = Qwen4VisionEncoderConfig(vision_config=vis_dict)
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
    )
    as_veomni_config(mtp_cfg, validate=False)._set_ops_implementation(ops)

    modules = {
        QWEN4_VISION: Qwen4VisionEncoder(vis_cfg).to(torch.float32),
        QWEN4_TEXT_ENCODER: Qwen4TextEncoder(txt_cfg).to(torch.float32),
        QWEN4_PLE: Qwen4PLEModule(ple_cfg).to(torch.float32),
        QWEN4_LLM: Qwen4LLM(llm_cfg).to(torch.float32),
        QWEN4_MTP: Qwen4MTP(mtp_cfg).to(torch.float32),
    }
    modules[QWEN4_TEXT_ENCODER].tokenizer = _FakeTokenizer()
    return modules


def _run_training_graph(
    modules: Dict[str, torch.nn.Module],
    yaml_rel: str,
    conversation_list: List[List[ConversationItem]],
) -> Dict[str, Any]:
    spec = yaml.safe_load((_CFG_DIR / yaml_rel).read_text())
    graph = TrainingGraph(spec)
    batch: Dict[str, Any] = {"conversation_list": conversation_list}
    losses: Dict[str, torch.Tensor] = {}
    for node in graph.iter_nodes():
        mod = modules[node.module]
        method = node.method
        inputs: Dict[str, Any] = {"conversation_list": batch["conversation_list"]}
        pre_fn = getattr(mod, "pre_forward", None)
        if pre_fn is not None:
            inputs = pre_fn(method=method, **inputs)
        endpoint = mod if method == "forward" else getattr(mod, method)
        out = endpoint(**inputs)
        post_fn = getattr(mod, "post_forward", None)
        if post_fn is not None:
            out = post_fn(method=method, **(out if isinstance(out, dict) else {}))
        if isinstance(out, dict):
            loss = out.get("_loss")
            if isinstance(loss, dict):
                for loss_name, val in loss.items():
                    if val is not None:
                        losses[f"{node.name}.{loss_name}"] = val
            elif loss is not None:
                losses[node.name] = loss
            if "conversation_list" in out:
                batch["conversation_list"] = out["conversation_list"]
    return {"state": batch, "losses": losses}


def _run_prefill_logits(
    modules: Dict[str, torch.nn.Module],
    sample: List[ConversationItem],
) -> torch.Tensor:
    spec = yaml.safe_load((_CFG_DIR / "infer/graph_infer.yaml").read_text())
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
            h = get_infer_state(ctx["conversation_list"])["target_hidden"]
            return modules[QWEN4_TEXT_ENCODER]._project(h)
    raise AssertionError("qwen4_llm did not execute in prompt_encode")


def _clone_sample(sample: List[ConversationItem]) -> List[ConversationItem]:
    cloned = []
    for it in sample:
        val = it.value.clone() if isinstance(it.value, torch.Tensor) else copy.deepcopy(it.value)
        meta = {
            k: (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)) for k, v in (it.meta or {}).items()
        }
        cloned.append(ConversationItem(type=it.type, value=val, role=it.role, meta=meta, is_dummy=it.is_dummy))
    return cloned


def test_training_forward_matches_inference_prefill_text_and_multimodal():
    modules = _build_tiny_suite()
    for m in modules.values():
        m.eval()

    torch.manual_seed(7)
    pv = torch.randn(16, 3 * 2 * 4 * 4)

    # 1. Text-only sample
    ids_text = torch.tensor([5, 6, 7, 8, 9, 10, 11, 12], dtype=torch.long)
    sample_text = [
        ConversationItem(
            type="text", value=ids_text.clone(), role="user", meta={"labels": torch.full_like(ids_text, IGNORE_INDEX)}
        ),
        ConversationItem(
            type="text",
            value=torch.tensor([13, 14, 15, 16]),
            role="assistant",
            meta={"labels": torch.tensor([13, 14, 15, 16])},
        ),
    ]
    # 2. Image+text sample
    sample_mm = [
        ConversationItem(
            type="text", value=torch.tensor([5, 6, 7]), role="user", meta={"labels": torch.tensor([IGNORE_INDEX] * 3)}
        ),
        ConversationItem(type="image", value=pv.clone(), role="user", meta={OMNI_GRID: [1, 4, 4]}),
        ConversationItem(
            type="text",
            value=torch.tensor([8, 9, 10, 11]),
            role="assistant",
            meta={"labels": torch.tensor([8, 9, 10, 11])},
        ),
    ]

    with torch.no_grad():
        for label, sample in [("text", sample_text), ("image+text", sample_mm)]:
            infer_logits = _run_prefill_logits(modules, _clone_sample(sample))

            # Capture training logits right before loss projection by running through decode
            train_sample = _clone_sample(sample)
            _run_training_graph(modules, "train/graph_train.yaml", [train_sample])
            # Extract last hidden states from the carrier (text + image items replaced by hidden states)
            hidden_chunks = [it.value for it in train_sample if not it.is_dummy]
            train_hidden = torch.cat(hidden_chunks, dim=0).unsqueeze(0)
            train_logits = modules[QWEN4_TEXT_ENCODER]._project(train_hidden)

            max_diff = (train_logits - infer_logits).abs().max().item()
            assert max_diff < 1e-4, f"{label}: training vs inference prefill logits diff = {max_diff}"


def test_packed_multisample_isolation_across_ple_gdn_qsa_and_mtp():
    modules = _build_tiny_suite(mtp_loss_weight=0.5)
    for m in modules.values():
        m.eval()

    torch.manual_seed(11)
    pv_a = torch.randn(16, 3 * 2 * 4 * 4)
    sample_a = [
        ConversationItem(
            type="text", value=torch.tensor([5, 6, 7]), role="user", meta={"labels": torch.tensor([IGNORE_INDEX] * 3)}
        ),
        ConversationItem(type="image", value=pv_a, role="user", meta={OMNI_GRID: [1, 4, 4]}),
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
            meta={"labels": torch.tensor([IGNORE_INDEX] * 4)},
        ),
        ConversationItem(
            type="text",
            value=torch.tensor([24, 25, 26, 27, 28, 29]),
            role="assistant",
            meta={"labels": torch.tensor([24, 25, 26, 27, 28, 29])},
        ),
    ]

    with torch.no_grad():
        sa_solo = _clone_sample(sample_a)
        sb_solo = _clone_sample(sample_b)
        out_a = _run_training_graph(modules, "train/graph_train.yaml", [sa_solo])
        out_b = _run_training_graph(modules, "train/graph_train.yaml", [sb_solo])

        sa_pack = _clone_sample(sample_a)
        sb_pack = _clone_sample(sample_b)
        out_pack = _run_training_graph(modules, "train/graph_train.yaml", [sa_pack, sb_pack])

        # Every part's hidden states in packed run must match solo runs (zero leakage across PLE/GDN/QSA).
        for idx, (solo_it, pack_it) in enumerate(zip(sa_solo, sa_pack)):
            assert torch.allclose(solo_it.value, pack_it.value, atol=1e-4, rtol=1e-4), f"sample_a part {idx} leaked"
        for idx, (solo_it, pack_it) in enumerate(zip(sb_solo, sb_pack)):
            assert torch.allclose(solo_it.value, pack_it.value, atol=1e-4, rtol=1e-4), f"sample_b part {idx} leaked"

        # Packed LM loss and MTP loss must equal exact valid-token-weighted average of solo losses.
        # Sample A has 5 assistant tokens (4 shifted LM targets, 3 shifted-by-2 MTP targets);
        # Sample B has 6 assistant tokens (5 shifted LM targets, 4 shifted-by-2 MTP targets).
        # Wait: first assistant token is predicted by last user/image token -> 5 LM targets & 4 MTP targets in A, 6 LM & 5 MTP in B!
        # Let's check exact counts directly from non-IGNORE positions in shifted labels.
        loss_a_lm = out_a["losses"]["qwen4_text_encoder.decode.ce_loss"]
        loss_b_lm = out_b["losses"]["qwen4_text_encoder.decode.ce_loss"]
        loss_p_lm = out_pack["losses"]["qwen4_text_encoder.decode.ce_loss"]
        # Valid LM target counts: A has 5 (all 5 assistant tokens have a preceding token), B has 6.
        expected_lm = (loss_a_lm * 5 + loss_b_lm * 6) / 11.0
        assert torch.allclose(loss_p_lm, expected_lm, atol=1e-4, rtol=1e-4), f"LM loss {loss_p_lm} != {expected_lm}"

        loss_a_mtp = out_a["losses"]["qwen4_text_encoder.decode.mtp_loss"]
        loss_b_mtp = out_b["losses"]["qwen4_text_encoder.decode.mtp_loss"]
        loss_p_mtp = out_pack["losses"]["qwen4_text_encoder.decode.mtp_loss"]
        # Valid shift-by-2 MTP targets: A has 5 (positions 5..9 predict tokens 7..11, all assistant!), B has 6.
        expected_mtp = (loss_a_mtp * 5 + loss_b_mtp * 6) / 11.0
        assert torch.allclose(loss_p_mtp, expected_mtp, atol=1e-4, rtol=1e-4), (
            f"MTP loss {loss_p_mtp} != {expected_mtp}"
        )


def test_training_gradients_ple_freeze_mtp_detach_and_no_mtp_graph():
    def _sample():
        return [
            ConversationItem(
                type="text",
                value=torch.tensor([5, 6, 7, 8]),
                role="user",
                meta={"labels": torch.tensor([IGNORE_INDEX] * 4)},
            ),
            ConversationItem(
                type="text",
                value=torch.tensor([9, 10, 11, 12, 13]),
                role="assistant",
                meta={"labels": torch.tensor([9, 10, 11, 12, 13])},
            ),
        ]

    # Case 1: Trainable PLE + detach_backbone=False + detach_lm_head=False
    m1 = _build_tiny_suite(freeze_ple=False, detach_backbone=False, detach_lm_head=False, mtp_loss_weight=0.3)
    for m in m1.values():
        m.train()
    res1 = _run_training_graph(m1, "train/graph_train.yaml", [_sample()])
    total_loss = sum(res1["losses"].values())
    total_loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m1[QWEN4_PLE].parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m1[QWEN4_LLM].parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m1[QWEN4_MTP].parameters())
    assert m1[QWEN4_TEXT_ENCODER].lm_head.weight.grad.abs().sum().item() > 0

    # Case 2: Frozen PLE + detach_backbone=True + detach_lm_head=True -> backward ONLY mtp_loss
    m2 = _build_tiny_suite(freeze_ple=True, detach_backbone=True, detach_lm_head=True, mtp_loss_weight=0.3)
    for m in m2.values():
        m.train()
    m2[QWEN4_PLE].freeze_model()
    assert all(not p.requires_grad for p in m2[QWEN4_PLE].parameters())
    res2 = _run_training_graph(m2, "train/graph_train.yaml", [_sample()])
    res2["losses"]["qwen4_text_encoder.decode.mtp_loss"].backward()
    # MTP weights get grads, but backbone (detach_backbone=True) and lm_head (detach_lm_head=True) do NOT!
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m2[QWEN4_MTP].parameters())
    assert all(p.grad is None for p in m2[QWEN4_LLM].parameters())
    assert m2[QWEN4_TEXT_ENCODER].lm_head.weight.grad is None

    # Case 3: graph_train_no_mtp.yaml produces identical LM loss without qwen4_mtp
    m3 = _build_tiny_suite(freeze_ple=False, detach_backbone=False, detach_lm_head=False, mtp_loss_weight=0.3)
    for m in m3.values():
        m.eval()
    with torch.no_grad():
        r_with = _run_training_graph(m3, "train/graph_train.yaml", [_sample()])
        r_without = _run_training_graph(m3, "train/graph_train_no_mtp.yaml", [_sample()])
    assert "qwen4_text_encoder.decode.mtp_loss" not in r_without["losses"]
    assert torch.allclose(
        r_with["losses"]["qwen4_text_encoder.decode.ce_loss"],
        r_without["losses"]["qwen4_text_encoder.decode"],
        atol=1e-6,
    )


def _write_synthetic_qwen4_hf_checkpoint(root: Path) -> Dict[str, torch.Tensor]:
    """Create a tiny valid HF qwen4_moe checkpoint on disk (including unpadded PLE shards + MTP)."""
    root.mkdir(parents=True, exist_ok=True)
    modules = _build_tiny_suite()
    text_cfg = modules[QWEN4_LLM].config.text_config
    vis_cfg = modules[QWEN4_VISION].config.vision_config

    hf_cfg = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "image_token_id": 91,
        "video_token_id": 92,
        "vision_start_token_id": 93,
        "vision_end_token_id": 94,
        "tie_word_embeddings": False,
        "text_config": text_cfg.to_dict(),
        "vision_config": vis_cfg.to_dict(),
    }
    hf_cfg["text_config"]["model_type"] = "qwen4_moe_text"
    hf_cfg["text_config"]["mtp"] = {"num_hidden_layers": 1, "layer_types": ["full_attention"], "rope_theta": 10000000}
    (root / "config.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")
    _save_synthetic_assets(root)

    # Build synthetic HF state dict by inverting each module's state_dict through the layout rules.
    hf_tensors: Dict[str, torch.Tensor] = {}
    for k, v in modules[QWEN4_VISION].state_dict().items():
        # visual.* -> model.visual.*
        hf_tensors[f"model.{k}"] = v.detach().to(torch.bfloat16).clone()
    for k, v in modules[QWEN4_TEXT_ENCODER].state_dict().items():
        if k.startswith("embed_tokens."):
            hf_tensors[f"model.language_model.{k}"] = v.detach().to(torch.bfloat16).clone()
        else:
            hf_tensors[k] = v.detach().to(torch.bfloat16).clone()
    # PLE: crop dim-0 to logical unpadded vocab rows so pad->crop converter is exercised!
    from veomni.models.seed_omni.modules.qwen4.hf_layout import _export_ple_state

    ple_exported = _export_ple_state(modules[QWEN4_PLE], modules[QWEN4_PLE].state_dict())
    for k, v in ple_exported.items():
        # ple_embeddings.{L}.{rest} -> model.language_model.layers.{L}.ple.ple_embedding.{rest}
        parts = k.split(".", 2)
        src_key = f"model.language_model.layers.{parts[1]}.ple.ple_embedding.{parts[2]}"
        t = v.detach().clone()
        if t.is_floating_point():
            t = t.to(torch.bfloat16)
        hf_tensors[src_key] = t
    for k, v in modules[QWEN4_LLM].state_dict().items():
        # model.* -> model.language_model.*
        assert k.startswith("model.")
        hf_tensors[f"model.language_model.{k[len('model.') :]}"] = (
            v.detach().to(torch.bfloat16).clone() if v.is_floating_point() else v.detach().clone()
        )
    for k, v in modules[QWEN4_MTP].state_dict().items():
        hf_tensors[f"mtp.{k}"] = v.detach().to(torch.bfloat16).clone() if v.is_floating_point() else v.detach().clone()

    save_file(hf_tensors, str(root / "model.safetensors"))
    return hf_tensors


def test_hf_load_export_and_offline_convert_roundtrip(tmp_path):
    hf_dir = tmp_path / "hf_qwen4"
    orig_tensors = _write_synthetic_qwen4_hf_checkpoint(hf_dir)

    # 1. Runtime load directly from HF qwen4_moe directory via OmniModel.from_pretrained
    # Provide ops_config=eager_ops_config via config patch by using OmniModel.from_pretrained with attn_implementation="eager"
    layout = build_qwen4_hf_layout(str(hf_dir))
    for k in orig_tensors:
        mod_name, _ = layout.route(k)
        assert mod_name in {QWEN4_VISION, QWEN4_TEXT_ENCODER, QWEN4_PLE, QWEN4_LLM, QWEN4_MTP}

    model = OmniModel.from_pretrained(
        str(hf_dir),
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        attn_implementation="eager",
    )
    assert set(model.modules_dict.keys()) == {QWEN4_VISION, QWEN4_TEXT_ENCODER, QWEN4_PLE, QWEN4_LLM, QWEN4_MTP}

    # Mutate one parameter in PLE and one in MTP, then export via save_hf_source_checkpoint!
    ple = model.modules_dict[QWEN4_PLE]
    mtp = model.modules_dict[QWEN4_MTP]
    with torch.no_grad():
        ple.ple_embeddings["1"].ngram_embedding.shard_0.weight.add_(0.25)
        mtp.fc_hidden.weight.add_(0.5)

    export_dir = tmp_path / "exported_hf"
    save_hf_source_checkpoint(
        model.config._hf_source,
        {
            QWEN4_VISION: (model.modules_dict[QWEN4_VISION], None),
            QWEN4_TEXT_ENCODER: (model.modules_dict[QWEN4_TEXT_ENCODER], None),
            QWEN4_PLE: (ple, None),
            QWEN4_LLM: (model.modules_dict[QWEN4_LLM], None),
            QWEN4_MTP: (mtp, None),
        },
        str(export_dir),
    )

    exported = {}
    for sf in sorted(export_dir.glob("*.safetensors")):
        exported.update(load_file(str(sf)))

    assert set(exported.keys()) == set(orig_tensors.keys())
    mutated_ple_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    mutated_mtp_key = "mtp.fc_hidden.weight"
    for k, orig in orig_tensors.items():
        assert exported[k].shape == orig.shape, f"shape mismatch for {k}: {exported[k].shape} vs {orig.shape}"
        assert exported[k].dtype == orig.dtype, f"dtype mismatch for {k}"
        if k == mutated_ple_key:
            assert torch.equal(exported[k], orig + 0.25)
        elif k == mutated_mtp_key:
            assert torch.equal(exported[k], orig + 0.5)
        else:
            assert torch.equal(exported[k], orig), f"unexpected change in {k}"

    # 2. Offline convert_checkpoint -> OmniModel split format -> reload & verify exact weight parity!
    split_dir = tmp_path / "split_omni"
    convert_checkpoint(str(hf_dir), str(split_dir), attn_implementation="eager")
    assert json.loads((split_dir / "config.json").read_text(encoding="utf-8"))["model_type"] == "omni"
    assert read_hf_source(split_dir) is None

    reloaded = OmniModel.from_pretrained(
        str(split_dir),
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    runtime_orig = OmniModel.from_pretrained(
        str(hf_dir),
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    for mod_name in (QWEN4_VISION, QWEN4_TEXT_ENCODER, QWEN4_PLE, QWEN4_LLM, QWEN4_MTP):
        sd_split = reloaded.modules_dict[mod_name].state_dict()
        sd_rt = runtime_orig.modules_dict[mod_name].state_dict()
        assert set(sd_split.keys()) == set(sd_rt.keys())
        for k in sd_rt:
            assert torch.equal(sd_split[k], sd_rt[k]), f"{mod_name}.{k} mismatch after convert_checkpoint"
