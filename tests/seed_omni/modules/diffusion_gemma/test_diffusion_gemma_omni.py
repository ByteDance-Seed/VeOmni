# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

"""Unit & end-to-end CPU tests for DiffusionGemma's 3-module SeedOmni stack."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Gemma4VisionConfig

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.mixins.base_mixin import hook_name
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.diffusion_gemma.hf_layout import DIFFUSION_GEMMA_HF_LAYOUT
from veomni.models.seed_omni.modules.diffusion_gemma.llm import DiffusionGemmaLlm
from veomni.models.seed_omni.modules.diffusion_gemma.llm.accelerated import DiffusionGemmaLlmAccelerated
from veomni.models.seed_omni.modules.diffusion_gemma.llm.configuration import (
    DiffusionGemmaConfig,
    DiffusionGemmaTextConfig,
)
from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder import (
    DiffusionGemmaTextEncoder,
)
from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder import modeling as te_modeling
from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder.accelerated import (
    DiffusionGemmaTextEncoderAccelerated,
)
from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder.accelerated import accelerated as te_mod
from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder.processing import DiffusionGemmaCollator
from veomni.models.seed_omni.modules.diffusion_gemma.vision import DiffusionGemmaVision
from veomni.models.seed_omni.modules.diffusion_gemma.vision.accelerated import DiffusionGemmaVisionAccelerated
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.models.seed_omni.utils.hf_layout import (
    OMNI_HF_LAYOUT_REGISTRY,
    read_hf_source,
    resolve_omni_checkpoint_root,
    save_hf_source_checkpoint,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _tiny_dg_config(
    *,
    canvas_batching: str = "serial",
    canvas_length: int = 4,
    self_conditioning_prob: float = 0.0,
    encoder_ar_loss: bool = True,
    with_vision: bool = False,
    tie_word_embeddings: bool = True,
    attn_implementation: str = "sdpa",
) -> DiffusionGemmaConfig:
    text_cfg = DiffusionGemmaTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=8,
        global_head_dim=8,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        final_logit_softcapping=30.0,
        tie_word_embeddings=tie_word_embeddings,
    )
    vision_cfg = (
        Gemma4VisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            patch_size=4,
            pooling_kernel_size=2,
            position_embedding_size=16,
            default_output_length=4,
        )
        if with_vision
        else None
    )
    cfg = DiffusionGemmaConfig(
        text_config=text_cfg,
        vision_config=vision_cfg,
        image_token_id=60,
        canvas_length=canvas_length,
        canvas_batching=canvas_batching,
        self_conditioning_prob=self_conditioning_prob,
        encoder_ar_loss=encoder_ar_loss,
        tie_word_embeddings=tie_word_embeddings,
    )
    cfg._attn_implementation = attn_implementation
    cfg.text_config._attn_implementation = attn_implementation
    if cfg.vision_config is not None:
        cfg.vision_config._attn_implementation = attn_implementation
    return cfg


def _build_omni(cfg: DiffusionGemmaConfig, *, tokenizer=None) -> OmniModel:
    attn_impl = cfg._attn_implementation or "sdpa"
    vision_cfg = DIFFUSION_GEMMA_HF_LAYOUT.modules["diffusion_gemma_vision"].config_for(cfg)
    vision_cfg._attn_implementation = attn_impl
    if vision_cfg.vision_config is not None:
        vision_cfg.vision_config._attn_implementation = attn_impl
    te_cfg = DIFFUSION_GEMMA_HF_LAYOUT.modules["diffusion_gemma_text_encoder"].config_for(cfg)
    te_cfg._attn_implementation = attn_impl
    llm_cfg = DIFFUSION_GEMMA_HF_LAYOUT.modules["diffusion_gemma_llm"].config_for(cfg)
    llm_cfg._attn_implementation = attn_impl
    llm_cfg.backbone_config._attn_implementation = attn_impl
    llm_cfg.backbone_config.text_config._attn_implementation = attn_impl

    vision = DiffusionGemmaVision(vision_cfg)
    te = DiffusionGemmaTextEncoder(te_cfg)
    llm = DiffusionGemmaLlm(llm_cfg)
    if tokenizer is not None:
        te.tokenizer = tokenizer

    training_graphs, generation_graphs = DIFFUSION_GEMMA_HF_LAYOUT.load_graphs()
    omni_cfg = OmniConfig(
        _module_entries={
            "diffusion_gemma_vision": {"model_path": "diffusion_gemma_vision"},
            "diffusion_gemma_text_encoder": {"model_path": "diffusion_gemma_text_encoder"},
            "diffusion_gemma_llm": {"model_path": "diffusion_gemma_llm"},
        },
        training_graphs=training_graphs,
        generation_graphs=generation_graphs,
        infer_type="default",
    )
    return OmniModel(
        config=omni_cfg,
        modules={
            "diffusion_gemma_vision": vision,
            "diffusion_gemma_text_encoder": te,
            "diffusion_gemma_llm": llm,
        },
    )


def _save_tiny_dg_hf(tmp_path: Path, *, with_vision: bool = False) -> tuple[Path, dict[str, torch.Tensor]]:
    torch.manual_seed(42)
    cfg = _tiny_dg_config(with_vision=with_vision, attn_implementation="eager")
    omni = _build_omni(cfg)
    tensors: dict[str, torch.Tensor] = {}
    for mod_name, mod in omni.modules_dict.items():
        for key, val in mod.state_dict().items():
            src_key = DIFFUSION_GEMMA_HF_LAYOUT.source_key(mod_name, key)
            assert src_key is not None, (mod_name, key)
            tensors[src_key] = val.detach().clone().contiguous()

    ckpt = tmp_path / f"dg_hf_v{int(with_vision)}"
    ckpt.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(ckpt)
    save_file(tensors, ckpt / "model.safetensors", metadata={"format": "pt"})
    return ckpt, tensors


@pytest.mark.parametrize("with_vision", [False, True])
def test_diffusion_gemma_hf_layout_direct_load_and_export_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_vision: bool,
):
    assert "diffusion_gemma" in OMNI_HF_LAYOUT_REGISTRY
    untied_cfg = _tiny_dg_config(with_vision=False, tie_word_embeddings=False)
    with pytest.raises(ValueError, match="tie_word_embeddings=True"):
        DIFFUSION_GEMMA_HF_LAYOUT.modules["diffusion_gemma_text_encoder"].config_for(untied_cfg)

    ckpt, orig_sd = _save_tiny_dg_hf(tmp_path, with_vision=with_vision)
    monkeypatch.setattr(
        "veomni.models.seed_omni.modules.diffusion_gemma.hf_layout._load_tokenizer",
        lambda model_path: {},
    )

    omni = OmniModel.from_pretrained(str(ckpt), attn_implementation="eager")
    vision = omni.modules_dict["diffusion_gemma_vision"]
    te = omni.modules_dict["diffusion_gemma_text_encoder"]
    llm = omni.modules_dict["diffusion_gemma_llm"]

    assert (vision.vision_tower is not None) == with_vision
    assert te.lm_head is None
    assert all(name.startswith("decoder.") for name, _ in llm.named_parameters())

    with torch.no_grad():
        te.embed_tokens.weight.add_(0.25)
        llm.decoder.norm.weight.add_(0.5)

    source = read_hf_source(resolve_omni_checkpoint_root(str(ckpt)))
    assert source is not None
    export_dir = tmp_path / f"exported_v{int(with_vision)}"
    save_hf_source_checkpoint(
        source,
        {name: (mod, None) for name, mod in omni.modules_dict.items()},
        str(export_dir),
    )
    exported_sd = load_file(str(export_dir / "model.safetensors"))
    assert set(exported_sd.keys()) == set(orig_sd.keys())
    assert torch.allclose(exported_sd["model.decoder.embed_tokens.weight"], te.embed_tokens.weight)
    assert torch.allclose(exported_sd["model.decoder.norm.weight"], llm.decoder.norm.weight)


def test_diffusion_gemma_hooks_batching_and_self_conditioning_draw(monkeypatch):
    assert DiffusionGemmaTextEncoderAccelerated.loss_is_step_mean is True
    assert DiffusionGemmaLlmAccelerated.emits_loss is False
    assert DiffusionGemmaVisionAccelerated.emits_loss is False
    assert hook_name(DiffusionGemmaTextEncoderAccelerated, "_omni_pre_context", "encode") == "encode_pre"
    assert hook_name(DiffusionGemmaTextEncoderAccelerated, "_omni_pre_context", "soft_embed") == "soft_embed_pre"
    assert hook_name(DiffusionGemmaTextEncoderAccelerated, "_omni_pre_context", "decode") == "decode_pre"
    assert hook_name(DiffusionGemmaLlmAccelerated, "_omni_pre_context", "self_cond") == "self_cond_pre"

    keys = []
    module = te_mod.TrainingMixin()
    module.training = True
    module.config = SimpleNamespace(
        canvas_batching="flat_seq_pack", canvas_length=4, pad_token_id=0, self_conditioning_prob=0.5
    )
    module.get_input_embeddings = lambda: SimpleNamespace(weight=torch.zeros(1))
    monkeypatch.setattr(
        te_mod,
        "_self_conditioning_generator",
        lambda *, seed, global_step, micro_step: keys.append((seed, global_step, micro_step))
        or torch.Generator().manual_seed(0),
    )
    feat = {
        "input_ids": torch.arange(3),
        "encoder_prompt_mask": torch.ones(3, dtype=torch.bool),
        "decoder_input_ids": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
        "loss_weight": torch.ones(1, 4),
        "decoder_context_mask": torch.ones(1, 3, dtype=torch.bool),
    }
    item = ConversationItem(type="text", value=feat, role="assistant", meta={})
    module.on_step_context(seed=42, global_step=7)
    module.encode_pre(conversation_list=[[item]])
    assert module.encode_post()["self_conditioning_active"] is True
    module.encode_pre(conversation_list=[[item]])
    module.on_step_context(seed=42, global_step=8)
    module.encode_pre(conversation_list=[[item]])
    assert keys == [(42, 7, 0), (42, 7, 1), (42, 8, 0)]

    assert te_mod.TrainingMixin._micro_batch_sample_count({"conversation_list": [[item]]}) == 1


@pytest.mark.parametrize("canvas_batching", ["serial", "flat_batch", "flat_seq_pack"])
@pytest.mark.parametrize("self_conditioning_prob", [0.0, 1.0])
def test_diffusion_gemma_three_module_training_dag_forward_backward(
    canvas_batching: str,
    self_conditioning_prob: float,
):
    torch.manual_seed(123)
    cfg = _tiny_dg_config(
        canvas_batching=canvas_batching,
        canvas_length=4,
        self_conditioning_prob=self_conditioning_prob,
        encoder_ar_loss=True,
        with_vision=False,
    )
    omni = _build_omni(cfg).train()

    f0 = {
        "input_ids": torch.tensor([2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19], dtype=torch.long),
        "encoder_prompt_mask": torch.tensor([1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.bool),
        "decoder_input_ids": torch.tensor([[63, 13, 63, 15], [63, 63, 18, 19]], dtype=torch.long),
        "labels": torch.tensor([[12, -100, 14, -100], [16, 17, -100, -100]], dtype=torch.long),
        "loss_weight": torch.tensor([[0.25, 0.0, 0.25, 0.0], [0.25, 0.25, 0.0, 0.0]], dtype=torch.float32),
        "decoder_context_mask": torch.tensor(
            [[1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]],
            dtype=torch.bool,
        ),
    }
    f1 = {
        "input_ids": torch.tensor([2, 20, 21, 22, 23, 24, 25], dtype=torch.long),
        "encoder_prompt_mask": torch.tensor([1, 1, 1, 0, 0, 0, 0], dtype=torch.bool),
        "decoder_input_ids": torch.tensor([[63, 23, 63, 25]], dtype=torch.long),
        "labels": torch.tensor([[22, -100, 24, -100]], dtype=torch.long),
        "loss_weight": torch.tensor([[0.5, 0.0, 0.5, 0.0]], dtype=torch.float32),
        "decoder_context_mask": torch.tensor([[1, 1, 1, 0, 0, 0, 0]], dtype=torch.bool),
    }
    batch = DiffusionGemmaCollator(pad_token_id=0, pack_samples=(canvas_batching == "flat_seq_pack"), sp_size=1)(
        [f0, f1]
    )
    if self_conditioning_prob > 0.0:
        n_sc = te_mod._canvas_sample_count(batch["decoder_input_ids"], 4)
        batch["self_conditioning_mask"] = torch.ones(n_sc, dtype=torch.bool)
        batch["self_conditioning_active"] = True
    else:
        batch["self_conditioning_mask"] = None
        batch["self_conditioning_active"] = False

    loss = omni.forward(batch)["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    assert omni.modules_dict["diffusion_gemma_text_encoder"].embed_tokens.weight.grad is not None
    assert any(p.grad is not None for p in omni.modules_dict["diffusion_gemma_llm"].parameters())


def test_diffusion_gemma_generation_fsm_ep_plan_and_meta_init():
    class _DummyTokenizer:
        pad_token_id = 0
        eos_token_id = 1
        unk_token_id = 0
        eot_token_id = 62

        def convert_tokens_to_ids(self, tok: str) -> int:
            return {"<turn|>": 62, "<end_of_turn>": 61}.get(tok, 0)

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            if isinstance(ids, torch.Tensor):
                ids = ids.tolist()
            return " ".join(str(x) for x in ids)

    torch.manual_seed(77)
    cfg = _tiny_dg_config(canvas_batching="serial", canvas_length=4, with_vision=False, attn_implementation="eager")
    omni = _build_omni(cfg, tokenizer=_DummyTokenizer()).eval()
    te = omni.modules_dict["diffusion_gemma_text_encoder"]
    assert 62 in te._end_of_turn_ids() and 1 not in te._end_of_turn_ids()

    prompt_ids = torch.tensor([[2, 5, 6, 7]], dtype=torch.long)
    item = ConversationItem(
        type="text",
        role="user",
        value={"input_ids": prompt_ids, "attention_mask": torch.ones_like(prompt_ids)},
        meta={},
    )
    artefacts = omni.generate(
        request={"conversation_list": [item]},
        generation_kwargs={
            "canvas_length": 4,
            "max_blocks": 2,
            "num_steps": 3,
            "entropy_budget": 0.5,
            "stop_threshold": 0.001,
            "max_new_tokens": 20,
            "generator": torch.Generator().manual_seed(2026),
        },
    )
    assert len(artefacts) == 1 and artefacts[0]["type"] == "text"
    assert isinstance(artefacts[0]["value"], str)

    # Reset clears state; EP plan shards decoder experts; meta init initializes all weights/buffers
    te.reset_local_inference_state()
    assert te._dg_done is False and te._dg_phase == "prompt" and te._dg_canvas is None

    llm_cfg = DIFFUSION_GEMMA_HF_LAYOUT.modules["diffusion_gemma_llm"].config_for(cfg)
    llm_cfg._attn_implementation = "eager"
    llm_acc = DiffusionGemmaLlmAccelerated(llm_cfg)
    plan = llm_acc.get_parallel_plan()
    assert "decoder.layers.*.experts.gate_up_proj" in plan.extra_parallel_plan["ep"]
    assert "decoder.layers.*.experts.down_proj" in plan.extra_parallel_plan["ep"]
    assert all(name.startswith("decoder.") for name, _ in llm_acc.named_parameters())

    with torch.device("meta"):
        meta_llm = DiffusionGemmaLlm(llm_cfg)
    meta_llm.to_empty(device="cpu")
    meta_llm.init_weights()
    for i, layer in enumerate(meta_llm.decoder.layers):
        assert float(layer.layer_scalar.item()) == 1.0
        assert float(meta_llm.encoder_layers[i].layer_scalar.item()) == 1.0
    assert te_modeling.SIGNAL_TEXT_DONE == "text_done"
