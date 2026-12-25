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
from veomni.models.seed_omni.modules.diffusion_gemma.llm.configuration import (
    DiffusionGemmaConfig,
    DiffusionGemmaTextConfig,
)
from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder import (
    DiffusionGemmaTextEncoder,
)
from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder import modeling as te_modeling
from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder.processing import DiffusionGemmaCollator
from veomni.models.seed_omni.modules.diffusion_gemma.vision import DiffusionGemmaVision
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
    canvas_batching: str = "flat_seq",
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
        "veomni.models.seed_omni.modules.diffusion_gemma.hf_layout._load_text_encoder_assets",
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


def test_diffusion_gemma_hooks_batching_and_self_conditioning_draw():
    assert hook_name(DiffusionGemmaTextEncoder, "_omni_pre_context", "encode") == "encode_pre"
    assert hook_name(DiffusionGemmaTextEncoder, "_omni_pre_context", "soft_embed") == "soft_embed_pre"
    assert hook_name(DiffusionGemmaTextEncoder, "_omni_pre_context", "decode") == "decode_pre"
    assert hook_name(DiffusionGemmaLlm, "_omni_pre_context", "self_cond") == "self_cond_pre"

    module = te_modeling.TrainingMixin()
    module.training = True
    module.config = SimpleNamespace(
        canvas_batching="flat_seq_pack", canvas_length=4, pad_token_id=0, self_conditioning_prob=0.5
    )
    module.get_input_embeddings = lambda: SimpleNamespace(weight=torch.zeros(1))
    feat = {
        "input_ids": torch.arange(3),
        "encoder_prompt_mask": torch.ones(3, dtype=torch.bool),
        "decoder_input_ids": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
        "loss_weight": torch.ones(1, 4),
        "decoder_context_mask": torch.ones(1, 3, dtype=torch.bool),
    }
    item = ConversationItem(type="text", value=feat, role="assistant", meta={})
    torch.manual_seed(42)
    module.encode_pre(conversation_list=[[item]])
    out = module.encode_post()
    assert out["self_conditioning_active"] is True
    assert out["self_conditioning_mask"].shape == (1,)
    assert module._micro_batch_num_samples == 1


@pytest.mark.parametrize("canvas_batching", ["flat_batch", "flat_seq", "flat_seq_pack"])
@pytest.mark.parametrize("self_conditioning_prob", [0.0, 1.0])
def test_diffusion_gemma_three_module_training_dag_forward_backward(
    canvas_batching: str,
    self_conditioning_prob: float,
    monkeypatch,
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
    if canvas_batching == "flat_seq_pack":
        assert batch["encoder_cu_seqlens"].tolist() == [0, 11, 18]
        assert batch["encoder_max_seqlen"] == 11
        from veomni.models.seed_omni.modules.diffusion_gemma.llm import modeling as llm_modeling

        def _forbid_encoder_segments(*args, **kwargs):
            raise AssertionError("encoder_segments must not be recomputed when collator provides cu_seqlens")

        monkeypatch.setattr(llm_modeling, "encoder_segments", _forbid_encoder_segments)
        monkeypatch.setattr(te_modeling, "encoder_segments", _forbid_encoder_segments)
    if self_conditioning_prob > 0.0:
        n_sc = te_modeling._canvas_sample_count(batch["decoder_input_ids"], 4)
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
    cfg = _tiny_dg_config(canvas_batching="flat_seq", canvas_length=4, with_vision=False, attn_implementation="eager")
    omni = _build_omni(cfg, tokenizer=_DummyTokenizer()).eval()
    te = omni.modules_dict["diffusion_gemma_text_encoder"]
    assert 62 in te._end_of_turn_ids() and 1 in te._end_of_turn_ids()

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
    llm_inst = DiffusionGemmaLlm(llm_cfg)
    plan = llm_inst.get_parallel_plan()
    assert "decoder.layers.*.experts.gate_up_proj" in plan.extra_parallel_plan["ep"]
    assert "decoder.layers.*.experts.down_proj" in plan.extra_parallel_plan["ep"]
    assert all(name.startswith("decoder.") for name, _ in llm_inst.named_parameters())

    with torch.device("meta"):
        meta_llm = DiffusionGemmaLlm(llm_cfg)
    meta_llm.to_empty(device="cpu")
    meta_llm.init_weights()
    for i, layer in enumerate(meta_llm.decoder.layers):
        assert float(layer.layer_scalar.item()) == 1.0
        assert float(meta_llm.encoder_layers[i].layer_scalar.item()) == 1.0
    assert te_modeling.SIGNAL_TEXT_DONE == "text_done"


def test_diffusion_gemma_strip_thinking_channel_and_multimodal_processor():
    class _ChannelTok:
        unk_token_id = 3

        def convert_tokens_to_ids(self, tok: str) -> int:
            return {"<|channel>": 100, "<channel|>": 101}.get(tok, 3)

    strip = DiffusionGemmaTextEncoder._strip_thinking_channel_tokens
    # Complete thinking channel stripped (empty or non-empty)
    assert strip([100, 45, 107, 101, 8, 9, 10], _ChannelTok()) == [8, 9, 10]
    assert strip([100, 45, 12, 13, 101, 8, 9], _ChannelTok()) == [8, 9]
    # Unclosed channel (truncated mid-thought) preserves trailing tokens
    assert strip([100, 45, 12, 13], _ChannelTok()) == [45, 12, 13]
    # Tokenizer without channel tokens leaves ids untouched
    assert strip([100, 45, 101, 8], SimpleNamespace(unk_token_id=3, convert_tokens_to_ids=lambda _: 3)) == [
        100,
        45,
        101,
        8,
    ]

    # Preprocessor delegates inference encoding to multimodal `processor` when present
    recorded = {}

    class _FakeProcessor:
        def apply_chat_template(self, messages, **kwargs):
            recorded["messages"] = messages
            recorded["kwargs"] = kwargs
            return {
                "input_ids": torch.tensor([[2, 258880, 10, 11]], dtype=torch.long),
                "attention_mask": torch.ones((1, 4), dtype=torch.long),
                "mm_token_type_ids": torch.tensor([[0, 1, 0, 0]], dtype=torch.long),
                "pixel_values": torch.randn(1, 9, 16),
                "image_position_ids": torch.zeros((1, 9, 2), dtype=torch.long),
                "token_type_ids": torch.zeros((1, 4), dtype=torch.long),
            }

    from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder.processing import (
        DiffusionGemmaTextEncoderPreprocessor,
    )

    preproc = DiffusionGemmaTextEncoderPreprocessor(
        chat_template=SimpleNamespace(tokenizer=None),
        tokenizer=None,
        canvas_length=4,
        max_canvases=2,
        vocab_size=64,
        max_seq_len=32,
        processor=_FakeProcessor(),
    )
    raw_img = torch.randint(0, 256, (3, 16, 16), dtype=torch.uint8)
    conv = [
        [
            ConversationItem(type="image", value=raw_img, role="user", meta={}),
            ConversationItem(type="text", value="Describe this image.", role="user", meta={}),
        ]
    ]
    preproc.preprocess_conversations(conv, inference=True)
    processed = conv[0][0].value
    assert "pixel_values" in processed and "image_position_ids" in processed and "mm_token_type_ids" in processed
    assert "token_type_ids" not in processed
    assert recorded["messages"][0]["content"][0]["type"] == "image"
    assert recorded["messages"][0]["content"][1] == {"type": "text", "text": "Describe this image."}


def test_diffusion_gemma_config_update_freeze_router_sp_pad_ar_mask_vision_dummy_and_offload(monkeypatch):
    from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig

    from veomni.models.seed_omni.modules.diffusion_gemma.llm import modeling as dg_llm_mod
    from veomni.models.seed_omni.modules.diffusion_gemma.llm.configuration import (
        DiffusionGemmaConfig,
        DiffusionGemmaLlmConfig,
        DiffusionGemmaTextConfig,
    )
    from veomni.models.seed_omni.modules.diffusion_gemma.llm.modeling import DiffusionGemmaLlm
    from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder.modeling import (
        chunked_weighted_causal_loss,
        chunked_weighted_diffusion_loss,
    )
    from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder.processing import (
        DiffusionGemmaCollator,
        DiffusionGemmaTextEncoderPreprocessor,
    )
    from veomni.models.seed_omni.modules.diffusion_gemma.vision.configuration import DiffusionGemmaVisionConfig
    from veomni.models.seed_omni.modules.diffusion_gemma.vision.modeling import DiffusionGemmaVision

    # 1. Config update propagates forwarded launcher overrides into backbone_config + freeze_router
    text_cfg = DiffusionGemmaTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=16,
        global_head_dim=16,
        layer_types=["full_attention"],
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        attn_implementation="sdpa",
    )
    llm_cfg = DiffusionGemmaLlmConfig(
        backbone_config=DiffusionGemmaConfig(
            text_config=text_cfg, canvas_length=4, canvas_batching="flat_seq", attn_implementation="sdpa"
        ),
        attn_implementation="sdpa",
    )
    llm_cfg.update({"canvas_batching": "flat_seq_pack", "freeze_router": True})
    assert llm_cfg.backbone_config.canvas_batching == "flat_seq_pack"
    assert llm_cfg.backbone_config.freeze_router is True

    llm = DiffusionGemmaLlm(llm_cfg)
    assert llm._inner_config.canvas_batching == "flat_seq_pack"
    router = llm.decoder.layers[0].router
    assert router.proj.weight.requires_grad is False
    assert router.scale.requires_grad is False
    assert router.per_expert_scale.requires_grad is True

    # 2. Packed encoder accepts valid trailing SP alignment pad tail (< sp_size) and rejects bad padding
    monkeypatch.setattr(
        dg_llm_mod,
        "get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=False, sp_size=2, sp_rank=0, ulysses_group=None),
    )
    embeds = torch.randn(1, 6, 32)
    pos = torch.tensor([[0, 1, 2, 0, 1, 0]])
    valid_sp_mask = torch.tensor([[1, 1, 1, 1, 1, 0]])
    enc_out = llm._run_encoder(embeds, attention_mask=valid_sp_mask, position_ids=pos, pack_samples=True)
    assert enc_out.last_hidden_state.shape == (1, 6, 32)
    with pytest.raises(ValueError, match="cannot carry padding"):
        llm._run_encoder(
            embeds, attention_mask=torch.tensor([[1, 0, 1, 1, 1, 1]]), position_ids=pos, pack_samples=True
        )

    # 3. Collator zeroes encoder_ar_row_weight for zero-diffusion-weight examples (unpacked & packed+SP)
    def _feat(seq_len: int, valid: bool):
        return {
            "input_ids": torch.arange(1, seq_len + 1, dtype=torch.long),
            "encoder_prompt_mask": torch.zeros(seq_len, dtype=torch.bool),
            "decoder_input_ids": torch.ones((1, 4), dtype=torch.long),
            "labels": torch.ones((1, 4), dtype=torch.long),
            "loss_weight": torch.full((1, 4), 0.25 if valid else 0.0, dtype=torch.float32),
            "decoder_context_mask": torch.ones((1, seq_len), dtype=torch.bool),
        }

    unpacked = DiffusionGemmaCollator(pack_samples=False)([_feat(3, True), _feat(3, False)])
    assert unpacked["num_supervised_examples"].item() == 1
    assert unpacked["encoder_ar_row_weight"].tolist() == [1.0, 0.0]

    packed_sp = DiffusionGemmaCollator(pack_samples=True, sp_size=2)([_feat(3, True), _feat(2, False)])
    assert packed_sp["num_supervised_examples"].item() == 1
    # 2 real segments + 1 SP alignment tail pad segment -> [1.0, 0.0, 0.0]
    assert packed_sp["encoder_ar_row_weight"].tolist() == [1.0, 0.0, 0.0]

    # 4. DiffusionGemmaVision runs a zero-valued dummy pass on image-free training microbatches
    vcfg = Gemma4VisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        patch_size=4,
        pooling_kernel_size=2,
        position_embedding_size=8,
        default_output_length=4,
        attn_implementation="eager",
    )
    vis = DiffusionGemmaVision(
        DiffusionGemmaVisionConfig(vision_config=vcfg, text_hidden_size=32, attn_implementation="eager")
    )
    vis.train()
    vis_out = vis(pixel_values=None)
    assert "dummy_image_embeds" in vis_out and float(vis_out["dummy_image_embeds"].detach()) == 0.0
    vis_out["dummy_image_embeds"].backward()
    assert vis.embed_vision.embedding_projection.weight.grad is not None
    assert float(vis.embed_vision.embedding_projection.weight.grad.abs().max()) == 0.0

    # 5. ChunkLoss is compatible with torch.autograd.graph.saved_tensors_hooks (sync activation offload)
    h = torch.randn(2, 6, 16, requires_grad=True)
    w = torch.randn(32, 16, requires_grad=True)
    lbl = torch.randint(0, 32, (2, 6))
    wt = torch.ones((2, 6), dtype=torch.float32)
    packed_tensors = []
    with torch.autograd.graph.saved_tensors_hooks(lambda x: (packed_tensors.append(x.shape), x)[1], lambda x: x):
        loss_df = chunked_weighted_diffusion_loss(h, w, lbl, wt, softcapping=30.0)
        loss_ar = chunked_weighted_causal_loss(h, w, lbl, wt, softcapping=30.0)
        (loss_df + loss_ar).backward()
    assert h.grad is not None and w.grad is not None and len(packed_tensors) > 0

    # 6. DiffusionGemmaTextEncoder owns corruption RNG via rng_state_dict / load_rng_state_dict
    from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder.configuration import (
        DiffusionGemmaTextEncoderConfig,
    )

    class _FakeTemplate:
        def encode_messages(self, messages, max_seq_len: int):
            answer = [11] * 12
            return {
                "input_ids": ([7] * 4 + answer)[:max_seq_len],
                "labels": ([-100] * 4 + answer)[:max_seq_len],
            }

    preproc_dg = DiffusionGemmaTextEncoderPreprocessor(
        chat_template=_FakeTemplate(),
        tokenizer=None,
        canvas_length=4,
        max_canvases=4,
        max_seq_len=32,
    )

    def _make_dg_conv():
        conv = [[ConversationItem(type="text", value="hi", role="assistant", meta={})]]
        preproc_dg.preprocess_conversations(conv, inference=False)
        assert "decoder_input_ids" not in conv[0][0].value and "answer_ids" in conv[0][0].value
        return conv

    te_dg = DiffusionGemmaTextEncoder(
        DiffusionGemmaTextEncoderConfig(
            vocab_size=64,
            hidden_size=16,
            canvas_length=4,
            max_canvases=4,
            compute_all_canvas_df_loss=True,
            corruption_seed=42,
        )
    )
    torch.manual_seed(1234)
    global_before = torch.get_rng_state()
    out_a = te_dg.encode_pre(conversation_list=_make_dg_conv())
    rng_snap = te_dg.rng_state_dict()
    out_b = te_dg.encode_pre(conversation_list=_make_dg_conv())
    assert torch.equal(torch.get_rng_state(), global_before)
    assert not torch.equal(out_a["decoder_input_ids"], out_b["decoder_input_ids"])

    te_dg_resumed = DiffusionGemmaTextEncoder(
        DiffusionGemmaTextEncoderConfig(
            vocab_size=64,
            hidden_size=16,
            canvas_length=4,
            max_canvases=4,
            compute_all_canvas_df_loss=True,
            corruption_seed=0,
        )
    )
    te_dg_resumed.load_rng_state_dict(rng_snap)
    out_b_resumed = te_dg_resumed.encode_pre(conversation_list=_make_dg_conv())
    assert torch.equal(out_b["decoder_input_ids"], out_b_resumed["decoder_input_ids"])


def test_diffusion_gemma_custom_attention_op_selection():
    """Custom dLLM attention ops default to eager and honor explicit ops_implementation overrides."""
    from veomni.arguments import OpsImplementationConfig
    from veomni.models.seed_omni.modules.diffusion_gemma.llm.configuration import (
        DiffusionGemmaLlmConfig,
        DiffusionGemmaTextConfig,
    )
    from veomni.models.seed_omni.modules.diffusion_gemma.llm.modeling import DiffusionGemmaSharedTextAttention
    from veomni.ops import OP_REGISTRY

    defaults = OpsImplementationConfig()
    assert defaults.dllm_hole_attention_implementation == "eager"
    assert defaults.wide_varlen_attention_implementation == "eager"

    text_kwargs = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_global_key_value_heads": 2,
        "head_dim": 8,
        "global_head_dim": 8,
        "max_position_embeddings": 64,
        "sliding_window": 16,
        "layer_types": ["sliding_attention", "full_attention"],
    }
    default_llm_cfg = DiffusionGemmaLlmConfig(backbone_config={"text_config": DiffusionGemmaTextConfig(**text_kwargs)})
    default_attn = DiffusionGemmaSharedTextAttention(default_llm_cfg.backbone_config.text_config, layer_idx=0)
    assert default_attn.veomni_hole_attn.impl == "eager"
    assert default_attn.veomni_wide_varlen_attn.impl == "eager"

    if "triton" in OP_REGISTRY.list_available("dllm_hole_attention", "standard"):
        triton_llm_cfg = DiffusionGemmaLlmConfig(
            backbone_config={"text_config": DiffusionGemmaTextConfig(**text_kwargs)},
            ops_implementation={
                "dllm_hole_attention_implementation": "triton",
                "wide_varlen_attention_implementation": "triton",
            },
        )
        triton_attn = DiffusionGemmaSharedTextAttention(triton_llm_cfg.backbone_config.text_config, layer_idx=0)
        assert triton_attn.veomni_hole_attn.impl == "triton"
        assert triton_attn.veomni_wide_varlen_attn.impl == "triton"


def test_diffusion_gemma_sliding_window_roundtrip_and_eval_flat_seq_pack(tmp_path):
    """Bidirectional sliding_window does not re-halve on roundtrip, and eval() keeps full history for flat_seq_pack."""
    from veomni.models.seed_omni.modules.diffusion_gemma.llm.configuration import (
        DiffusionGemmaConfig,
        DiffusionGemmaLlmConfig,
    )
    from veomni.models.seed_omni.modules.diffusion_gemma.llm.modeling import DiffusionGemmaLlm

    raw_cfg = DiffusionGemmaConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 2,
            "head_dim": 8,
            "global_head_dim": 8,
            "max_position_embeddings": 64,
            "sliding_window": 16,
            "use_bidirectional_attention": "all",
            "layer_types": ["sliding_attention", "full_attention"],
        }
    )
    assert raw_cfg.text_config.sliding_window == 9
    llm_cfg = DiffusionGemmaLlmConfig(backbone_config=raw_cfg)
    assert llm_cfg.backbone_config.text_config.sliding_window == 9
    llm_cfg.save_pretrained(tmp_path)
    reloaded = DiffusionGemmaLlmConfig.from_pretrained(tmp_path)
    assert reloaded.backbone_config.text_config.sliding_window == 9

    # Nested sliding_window override via update() must match before and after save/reload
    llm_cfg.backbone_config.text_config.update({"sliding_window": 32})
    assert llm_cfg.backbone_config.text_config.sliding_window == 17
    nested_dir = tmp_path / "nested_override"
    llm_cfg.save_pretrained(nested_dir)
    reloaded_nested = DiffusionGemmaLlmConfig.from_pretrained(nested_dir)
    assert reloaded_nested.backbone_config.text_config.sliding_window == 17

    eval_cfg = DiffusionGemmaLlmConfig(
        backbone_config={
            "canvas_length": 4,
            "canvas_batching": "flat_seq_pack",
            "text_config": {
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_global_key_value_heads": 2,
                "head_dim": 8,
                "global_head_dim": 8,
                "max_position_embeddings": 64,
                "sliding_window": 8,
                "layer_types": ["sliding_attention", "full_attention"],
                "num_experts": 4,
                "top_k_experts": 2,
                "moe_intermediate_size": 32,
            },
        },
        ops_implementation={"attn_implementation": "eager"},
    )
    model = DiffusionGemmaLlm(eval_cfg).eval()
    enc = torch.randn(1, 8, 32)
    pos = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]], dtype=torch.long)
    dec = torch.randn(1, 2, 4, 32)
    dec_mask = torch.zeros(1, 2, 12, dtype=torch.bool)
    dec_mask[0, 0, :4] = True
    dec_mask[0, 0, 8:] = True
    dec_mask[0, 1, 4:8] = True
    dec_mask[0, 1, 8:] = True
    with torch.no_grad():
        out = model(
            encoder_inputs_embeds=enc,
            decoder_inputs_embeds=dec,
            position_ids=pos,
            decoder_attention_mask=dec_mask,
            pack_samples=True,
        )
    assert out["hidden_states"].shape == (1, 2, 4, 32)


def test_diffusion_gemma_review_regressions():
    """Cover config.update sliding_window, veomni_eager mask, text-only vision guard, and multi-turn inference."""
    from veomni.arguments.arguments_types import OpsImplementationConfig
    from veomni.models.seed_omni.modules.diffusion_gemma.llm.configuration import DiffusionGemmaTextConfig
    from veomni.models.seed_omni.modules.diffusion_gemma.llm.modeling import _create_diffusion_decoder_attention_mask
    from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder.processing import (
        DiffusionGemmaTextEncoderPreprocessor,
    )
    from veomni.models.seed_omni.modules.diffusion_gemma.vision.configuration import DiffusionGemmaVisionConfig
    from veomni.models.seed_omni.modules.diffusion_gemma.vision.modeling import DiffusionGemmaVision

    # 1. DiffusionGemmaTextConfig.update re-normalizes sliding_window / use_bidirectional_attention
    txt_cfg = DiffusionGemmaTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=8,
        global_head_dim=8,
        sliding_window=16,
        use_bidirectional_attention="all",
        layer_types=["sliding_attention", "full_attention"],
    )
    assert txt_cfg.sliding_window == 9
    assert txt_cfg.is_causal is False
    txt_cfg.update({"sliding_window": 32})
    assert txt_cfg._raw_sliding_window == 32
    assert txt_cfg.sliding_window == 17
    assert txt_cfg.is_causal is False
    txt_cfg.update({"use_bidirectional_attention": "vision"})
    assert txt_cfg.sliding_window == 32
    assert txt_cfg.is_causal is True
    txt_cfg.update({"use_bidirectional_attention": "all"})
    assert txt_cfg.sliding_window == 17
    assert txt_cfg.is_causal is False
    txt_cfg.update({"use_bidirectional_attention": "vision"})
    assert txt_cfg.sliding_window == 32
    assert txt_cfg.is_causal is True

    # 2. veomni_eager receives the explicit 4D sliding-window decoder attention mask
    from transformers.cache_utils import DynamicCache

    txt_cfg._attn_implementation = "veomni_eager"
    cache = DynamicCache()
    cache.update(torch.zeros(1, 2, 12, 8), torch.zeros(1, 2, 12, 8), layer_idx=0)
    mask_dict = _create_diffusion_decoder_attention_mask(
        txt_cfg,
        torch.zeros(1, 4, 32),
        past_key_values=cache,
        decoder_attention_mask=None,
    )
    assert mask_dict["sliding_attention"] is not None and mask_dict["sliding_attention"].dim() == 4

    # 3. Text-only vision tower rejects unexpected pixel_values instead of dropping them silently
    vis_only = DiffusionGemmaVision(
        DiffusionGemmaVisionConfig(vision_config=None, ops_implementation={"attn_implementation": "eager"})
    )
    assert vis_only.forward(pixel_values=None) == {}
    with pytest.raises(ValueError, match="no vision tower"):
        vis_only.forward(pixel_values=torch.zeros(1, 3, 8, 8))
    with pytest.raises(ValueError, match="no vision tower"):
        vis_only.generate(pixel_values=torch.zeros(1, 3, 8, 8))

    # 4. _encode_for_inference preserves multi-turn roles and image/text order
    captured: list[object] = []

    class _RecordingProcessor:
        def apply_chat_template(self, messages, **kwargs):
            del kwargs
            captured.append(messages)
            return {
                "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
                "attention_mask": torch.ones(1, 3, dtype=torch.long),
            }

    pre = DiffusionGemmaTextEncoderPreprocessor(
        chat_template=None,
        processor=_RecordingProcessor(),
        tokenizer=None,
        canvas_length=4,
        max_canvases=2,
        max_seq_len=64,
    )
    pre._encode_for_inference(
        [
            [
                ConversationItem(type="text", role="system", value="Be concise.", meta={}),
                ConversationItem(type="image", role="user", value="IMG_1", meta={}),
                ConversationItem(type="text", role="user", value="What is this?", meta={}),
                ConversationItem(type="text", role="assistant", value="A cat.", meta={}),
                ConversationItem(type="text", role="user", value="And next?", meta={}),
            ]
        ]
    )
    assert len(captured) == 1
    msgs = captured[0]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[1]["content"] == [{"type": "image", "image": "IMG_1"}, {"type": "text", "text": "What is this?"}]

    # 5. OpsImplementationConfig validates dLLM custom attention backends
    with pytest.raises(ValueError, match="dllm_hole_attention_implementation"):
        OpsImplementationConfig(dllm_hole_attention_implementation="invalid_backend")
    with pytest.raises(ValueError, match="wide_varlen_attention_implementation"):
        OpsImplementationConfig(wide_varlen_attention_implementation="invalid_backend")
