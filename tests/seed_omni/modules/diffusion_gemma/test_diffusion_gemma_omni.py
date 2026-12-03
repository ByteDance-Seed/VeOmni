"""Unit and parity tests for the 3-module DiffusionGemma SeedOmni stack.

Covers:
* ``DiffusionGemmaTextEncoderAccelerated`` batching (`DiffusionGemmaCollator`,
  cross-rank `K` alignment, SP packing, deterministic `(seed, global_step, micro_step)`
  self-conditioning draw, sample counting, hook registration).
* End-to-end 3-module multi-endpoint training DAG parity vs monolithic
  ``DiffusionGemmaForBlockDiffusion`` (with and without self-conditioning, dual-path
  Eq. 13 loss, ``serial`` / ``flat_batch`` / ``flat_seq_pack``, and multimodal vision).
* End-to-end 3-module generation FSM parity vs ``block_autoregressive_generate``.
* ``DiffusionGemmaLlmAccelerated`` Expert Parallel plan & shared-weight re-tying.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers import Gemma4VisionConfig

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.data_collator import DiffusionGemmaCollator
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.mixins.base_mixin import hook_name
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.diffusion_gemma.hf_layout import DIFFUSION_GEMMA_HF_LAYOUT
from veomni.models.seed_omni.modules.diffusion_gemma.llm import DiffusionGemmaLlm, DiffusionGemmaLlmConfig
from veomni.models.seed_omni.modules.diffusion_gemma.llm.accelerated import DiffusionGemmaLlmAccelerated
from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder import (
    DiffusionGemmaTextEncoder,
    DiffusionGemmaTextEncoderConfig,
)
from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder.accelerated import (
    DiffusionGemmaTextEncoderAccelerated,
)
from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder.accelerated import accelerated as te_mod
from veomni.models.seed_omni.modules.diffusion_gemma.vision import DiffusionGemmaVision, DiffusionGemmaVisionConfig
from veomni.models.seed_omni.modules.diffusion_gemma.vision.accelerated import DiffusionGemmaVisionAccelerated
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.models.transformers.diffusion_gemma.configuration_diffusion_gemma import (
    DiffusionGemmaConfig,
    DiffusionGemmaTextConfig,
)
from veomni.models.transformers.diffusion_gemma.generation import (
    EntropyBoundedSamplerConfig,
    block_autoregressive_generate,
)
from veomni.models.transformers.diffusion_gemma.modeling_diffusion_gemma import DiffusionGemmaForBlockDiffusion


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _feature(canvas_length: int = 4, num_canvases: int = 1, prompt: int = 3) -> dict:
    """One processed sample, as ``process_diffusion_gemma_example`` emits it."""
    return {
        "input_ids": torch.arange(prompt),
        "encoder_prompt_mask": torch.ones(prompt, dtype=torch.bool),
        "decoder_input_ids": torch.zeros(num_canvases, canvas_length, dtype=torch.long),
        "labels": torch.zeros(num_canvases, canvas_length, dtype=torch.long),
        "loss_weight": torch.ones(num_canvases, canvas_length),
        "decoder_context_mask": torch.ones(num_canvases, prompt, dtype=torch.bool),
    }


def _item(feature: dict | None = None) -> ConversationItem:
    return ConversationItem(
        type="text", value=feature if feature is not None else _feature(), role="assistant", meta={}
    )


def _te_mixin(pack: bool = False, self_conditioning_prob: float = 0.0) -> te_mod.TrainingMixin:
    module = te_mod.TrainingMixin()
    module.training = True
    module.config = SimpleNamespace(
        canvas_batching="flat_seq_pack" if pack else "serial",
        canvas_length=4,
        pad_token_id=0,
        self_conditioning_prob=self_conditioning_prob,
    )
    module.get_input_embeddings = lambda: SimpleNamespace(weight=torch.zeros(1))
    return module


def _tiny_dg_config(
    *,
    canvas_batching: str = "serial",
    canvas_length: int = 4,
    self_conditioning_prob: float = 0.0,
    encoder_ar_loss: bool = True,
    with_vision: bool = False,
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
        tie_word_embeddings=True,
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
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "sdpa"
    cfg.text_config._attn_implementation = "sdpa"
    if cfg.vision_config is not None:
        cfg.vision_config._attn_implementation = "sdpa"
    return cfg


def _build_split_omni_from_reference(
    ref_model: DiffusionGemmaForBlockDiffusion,
    *,
    tokenizer=None,
) -> OmniModel:
    """Build a 3-module ``OmniModel`` sharing the exact initial weights of ``ref_model``."""
    cfg = ref_model.config
    vision_cfg = DiffusionGemmaVisionConfig(
        vision_config=cfg.vision_config.to_dict() if cfg.vision_config is not None else None,
        text_hidden_size=cfg.text_config.hidden_size,
    )
    vision_cfg._attn_implementation = "sdpa"

    te_cfg = DiffusionGemmaTextEncoderConfig(
        vocab_size=cfg.text_config.vocab_size,
        hidden_size=cfg.text_config.hidden_size,
        pad_token_id=cfg.text_config.pad_token_id,
        eos_token_id=cfg.text_config.eos_token_id,
        image_token_id=cfg.image_token_id,
        tie_word_embeddings=cfg.tie_word_embeddings,
        final_logit_softcapping=cfg.text_config.final_logit_softcapping,
        canvas_length=cfg.canvas_length,
        canvas_batching=cfg.canvas_batching,
        self_conditioning_prob=cfg.self_conditioning_prob,
        encoder_ar_loss=cfg.encoder_ar_loss,
        mask_prompt_ar_loss=cfg.mask_prompt_ar_loss,
        mask_other_tail_eos=cfg.mask_other_tail_eos,
    )
    te_cfg._attn_implementation = "sdpa"

    llm_cfg_dict = cfg.to_dict()
    llm_cfg_dict["vision_config"] = None
    llm_cfg = DiffusionGemmaLlmConfig(backbone_config=llm_cfg_dict)
    llm_cfg._attn_implementation = "sdpa"

    vision_mod = DiffusionGemmaVision(vision_cfg)
    te_mod_inst = DiffusionGemmaTextEncoder(te_cfg)
    llm_mod = DiffusionGemmaLlm(llm_cfg)
    if tokenizer is not None:
        te_mod_inst.tokenizer = tokenizer

    # Copy exact weights from ref_model into the 3 split modules.
    ref_sd = ref_model.state_dict()
    with torch.no_grad():
        te_mod_inst.embed_tokens.weight.copy_(ref_sd["model.decoder.embed_tokens.weight"])
        if te_mod_inst.lm_head is not None and "lm_head.weight" in ref_sd:
            te_mod_inst.lm_head.weight.copy_(ref_sd["lm_head.weight"])
        if vision_mod.vision_tower is not None:
            vt_sd = {
                k.removeprefix("model.encoder.vision_tower."): v
                for k, v in ref_sd.items()
                if k.startswith("model.encoder.vision_tower.")
            }
            ev_sd = {
                k.removeprefix("model.encoder.embed_vision."): v
                for k, v in ref_sd.items()
                if k.startswith("model.encoder.embed_vision.")
            }
            vision_mod.vision_tower.load_state_dict(vt_sd, strict=True)
            vision_mod.embed_vision.load_state_dict(ev_sd, strict=True)

        llm_target_keys = set(llm_mod.state_dict().keys())
        llm_sd = {}
        for k, v in ref_sd.items():
            routed = DIFFUSION_GEMMA_HF_LAYOUT.route(k)
            if routed is not None and routed[0] == "diffusion_gemma_llm" and routed[1] in llm_target_keys:
                llm_sd[routed[1]] = v
        llm_mod.load_state_dict(llm_sd, strict=True)

    train_edges = [
        {"from": "diffusion_gemma_text_encoder.encode", "to": "diffusion_gemma_vision"},
        {"from": "diffusion_gemma_vision", "to": "diffusion_gemma_llm.self_cond"},
        {"from": "diffusion_gemma_llm.self_cond", "to": "diffusion_gemma_text_encoder.soft_embed"},
        {"from": "diffusion_gemma_text_encoder.soft_embed", "to": "diffusion_gemma_llm.forward"},
        {"from": "diffusion_gemma_llm.forward", "to": "diffusion_gemma_text_encoder.decode"},
        {"from": "diffusion_gemma_text_encoder.decode", "to": "end"},
    ]
    gen_dict = {
        "initial": "prompt_encode",
        "states": {
            "prompt_encode": {
                "body": [
                    {"from": "diffusion_gemma_text_encoder", "to": "diffusion_gemma_vision"},
                    {"from": "diffusion_gemma_vision", "to": "diffusion_gemma_llm"},
                    {"from": "diffusion_gemma_llm", "to": "end"},
                ],
                "transitions": [{"condition": {"type": "default"}, "next_state": "diffuse"}],
            },
            "diffuse": {
                "body": [
                    {"from": "diffusion_gemma_text_encoder", "to": "diffusion_gemma_llm"},
                    {"from": "diffusion_gemma_llm", "to": "end"},
                ],
                "transitions": [
                    {"condition": {"type": "module_signal", "key": "text_done"}, "next_state": "done"},
                    {"condition": {"type": "default"}, "next_state": "diffuse"},
                ],
            },
        },
    }

    omni_cfg = OmniConfig(
        _module_entries={
            "diffusion_gemma_vision": {"model_path": "diffusion_gemma_vision"},
            "diffusion_gemma_text_encoder": {"model_path": "diffusion_gemma_text_encoder"},
            "diffusion_gemma_llm": {"model_path": "diffusion_gemma_llm"},
        },
        training_graphs={"default": train_edges},
        generation_graphs={"infer_gen": gen_dict},
        infer_type="infer_gen",
    )
    return OmniModel(
        config=omni_cfg,
        modules={
            "diffusion_gemma_vision": vision_mod,
            "diffusion_gemma_text_encoder": te_mod_inst,
            "diffusion_gemma_llm": llm_mod,
        },
    )


# ---------------------------------------------------------------------------
# Collator / hook / self-conditioning draw unit tests
# ---------------------------------------------------------------------------


def test_the_batch_comes_from_the_real_collator(monkeypatch):
    seen = {}

    class FakeCollator:
        def __init__(self, **kwargs):
            seen["kwargs"] = kwargs

        def __call__(self, features):
            seen["features"] = features
            return {"input_ids": torch.zeros(1, 1, dtype=torch.long)}

    monkeypatch.setattr(te_mod, "DiffusionGemmaCollator", FakeCollator)

    batch = _te_mixin().encode_pre(conversation_list=[[_item()]])

    assert len(seen["features"]) == 1
    assert "input_ids" in batch


def test_the_collator_is_built_with_the_live_parallel_size(monkeypatch):
    seen = {}

    class Recorder:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def __call__(self, features):
            return {"input_ids": torch.zeros(1, 1, dtype=torch.long)}

    monkeypatch.setattr(te_mod, "DiffusionGemmaCollator", Recorder)
    monkeypatch.setattr(te_mod, "get_parallel_state", lambda: SimpleNamespace(sp_size=4))

    _te_mixin(pack=True).encode_pre(conversation_list=[[_item()]])

    assert seen["sp_size"] == 4
    assert seen["pack_samples"] is True


def test_packing_is_read_off_the_canvas_batching_mode(monkeypatch):
    seen = {}

    class Recorder:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def __call__(self, features, **kwargs):
            return {"input_ids": torch.zeros(1, 1, dtype=torch.long)}

    monkeypatch.setattr(te_mod, "DiffusionGemmaCollator", Recorder)
    monkeypatch.setattr(te_mod, "get_parallel_state", lambda: SimpleNamespace(sp_size=1))

    _te_mixin(pack=False).encode_pre(conversation_list=[[_item()]])

    assert seen["pack_samples"] is False


def test_the_canvas_axis_is_aligned_across_ranks_when_canvases_are_serial(monkeypatch):
    captured = {}

    class Collator:
        def __init__(self, **kwargs):
            pass

        def __call__(self, features):
            return {
                "decoder_input_ids": torch.zeros(1, 2, 4, dtype=torch.long),
                "labels": torch.zeros(1, 2, 4, dtype=torch.long),
                "loss_weight": torch.ones(1, 2, 4),
            }

    monkeypatch.setattr(te_mod, "DiffusionGemmaCollator", Collator)
    monkeypatch.setattr(te_mod, "get_parallel_state", lambda: SimpleNamespace(sp_size=1))
    monkeypatch.setattr(te_mod.dist, "is_available", lambda: True)
    monkeypatch.setattr(te_mod.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(te_mod, "all_reduce", lambda value, op: 5)
    monkeypatch.setattr(
        te_mod,
        "pad_decoder_canvases",
        lambda micro_batch, target_k: captured.update(k=micro_batch, target_k=target_k) or micro_batch,
    )

    _te_mixin(pack=False).encode_pre(conversation_list=[[_item()]])

    assert captured["target_k"] == 5
    assert captured["k"]["decoder_input_ids"].shape[1] == 2


def test_a_packed_batch_skips_the_canvas_alignment(monkeypatch):
    called = {"all_reduce": False}

    class Collator:
        def __init__(self, **kwargs):
            pass

        def __call__(self, features):
            return {"decoder_input_ids": torch.zeros(1, 2, 4, dtype=torch.long)}

    monkeypatch.setattr(te_mod, "DiffusionGemmaCollator", Collator)
    monkeypatch.setattr(te_mod, "get_parallel_state", lambda: SimpleNamespace(sp_size=1))
    monkeypatch.setattr(te_mod.dist, "is_available", lambda: True)
    monkeypatch.setattr(te_mod.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(te_mod, "all_reduce", lambda *args, **kwargs: called.update(all_reduce=True))

    _te_mixin(pack=True).encode_pre(conversation_list=[[_item()]])

    assert called["all_reduce"] is False


def test_the_draw_is_keyed_on_the_step_and_advances_per_micro_batch(monkeypatch):
    keys = []
    module = _te_mixin(pack=True, self_conditioning_prob=0.5)

    def _record_gen(*, seed, global_step, micro_step):
        keys.append((seed, global_step, micro_step))
        return torch.Generator().manual_seed(0)

    monkeypatch.setattr(te_mod, "_self_conditioning_generator", _record_gen)

    module.on_step_context(seed=42, global_step=7)
    for _ in range(2):
        module.encode_pre(conversation_list=[[_item()]])
        out = module.encode_post()
        assert out["self_conditioning_active"] is True

    assert keys == [(42, 7, 0), (42, 7, 1)]


def test_a_new_step_resets_the_micro_batch_counter(monkeypatch):
    keys = []
    module = _te_mixin(pack=True, self_conditioning_prob=0.5)

    def _record_gen(*, seed, global_step, micro_step):
        keys.append((global_step, micro_step))
        return torch.Generator().manual_seed(0)

    monkeypatch.setattr(te_mod, "_self_conditioning_generator", _record_gen)

    module.on_step_context(seed=42, global_step=7)
    module.encode_pre(conversation_list=[[_item()]])
    module.on_step_context(seed=42, global_step=8)
    module.encode_pre(conversation_list=[[_item()]])

    assert keys == [(7, 0), (8, 0)]


def test_a_sample_without_processed_tensors_is_refused():
    module = _te_mixin()

    with pytest.raises(ValueError, match="no processed item"):
        module.encode_pre(conversation_list=[[ConversationItem(type="text", value="raw", role="user", meta={})]])


def test_module_loss_flags_and_hook_registrations():
    assert DiffusionGemmaTextEncoderAccelerated.loss_is_step_mean is True
    assert DiffusionGemmaLlmAccelerated.emits_loss is False
    assert DiffusionGemmaVisionAccelerated.emits_loss is False

    assert hook_name(DiffusionGemmaTextEncoderAccelerated, "_omni_pre_context", "encode") == "encode_pre"
    assert hook_name(DiffusionGemmaTextEncoderAccelerated, "_omni_post_context", "encode") == "encode_post"
    assert hook_name(DiffusionGemmaTextEncoderAccelerated, "_omni_pre_context", "soft_embed") == "soft_embed_pre"
    assert hook_name(DiffusionGemmaTextEncoderAccelerated, "_omni_pre_context", "decode") == "decode_pre"
    assert hook_name(DiffusionGemmaTextEncoderAccelerated, "_omni_post_context", "decode") == "decode_post"
    assert hook_name(DiffusionGemmaLlmAccelerated, "_omni_pre_context", "self_cond") == "self_cond_pre"
    assert hook_name(DiffusionGemmaLlmAccelerated, "_omni_pre_context", "forward") == "forward_pre"
    assert hook_name(DiffusionGemmaVisionAccelerated, "_omni_pre_context", "forward") == "forward_pre"


def test_a_k_canvas_example_counts_once_not_k_times():
    stacked = _feature(num_canvases=3)
    stacked["loss_weight"] = torch.full((3, 4), 1.0 / 12.0)
    assert float(stacked["loss_weight"].sum()) == pytest.approx(1.0)

    count = te_mod.TrainingMixin._micro_batch_sample_count({"conversation_list": [[_item(stacked)]]})
    assert count == 1


def test_an_example_whose_draw_masked_nothing_still_counts():
    empty = _feature()
    empty["loss_weight"] = torch.zeros(1, 4)

    count = te_mod.TrainingMixin._micro_batch_sample_count(
        {"conversation_list": [[_item(empty)], [_item(_feature())]]}
    )
    assert count == 1


def test_the_batch_is_moved_onto_the_modules_device(monkeypatch):
    class Collator:
        def __init__(self, **kwargs):
            pass

        def __call__(self, features):
            return {"decoder_input_ids": torch.zeros(1, 1, 4, dtype=torch.long)}

    device = torch.device("meta")
    monkeypatch.setattr(te_mod, "DiffusionGemmaCollator", Collator)
    monkeypatch.setattr(te_mod, "get_parallel_state", lambda: SimpleNamespace(sp_size=1))

    module = _te_mixin(pack=True)
    module.get_input_embeddings = lambda: SimpleNamespace(weight=torch.zeros(1, device=device))

    out = module.encode_pre(conversation_list=[[_item()]])
    assert out["decoder_input_ids"].device == device


# ---------------------------------------------------------------------------
# End-to-end 3-module training DAG parity vs monolithic DiffusionGemmaForBlockDiffusion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("canvas_batching", ["serial", "flat_batch", "flat_seq_pack"])
@pytest.mark.parametrize("self_conditioning_prob", [0.0, 1.0])
def test_three_module_training_dag_matches_monolithic_loss_and_grads(
    canvas_batching: str,
    self_conditioning_prob: float,
):
    """Exact loss + gradient parity across serial/flat_batch/flat_seq_pack and 2-pass self-conditioning."""
    torch.manual_seed(123)
    cfg = _tiny_dg_config(
        canvas_batching=canvas_batching,
        canvas_length=4,
        self_conditioning_prob=self_conditioning_prob,
        encoder_ar_loss=True,
        with_vision=False,
    )
    ref_model = DiffusionGemmaForBlockDiffusion(cfg)
    omni_model = _build_split_omni_from_reference(ref_model)

    ref_model.train()
    omni_model.train()

    # Build two realistic multi-canvas features via the real collator.
    torch.manual_seed(999)
    f0 = {
        "input_ids": torch.tensor([2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19], dtype=torch.long),
        "encoder_prompt_mask": torch.tensor([1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.bool),
        "decoder_input_ids": torch.tensor([[63, 13, 63, 15], [63, 63, 18, 19]], dtype=torch.long),
        "labels": torch.tensor([[12, -100, 14, -100], [16, 17, -100, -100]], dtype=torch.long),
        "loss_weight": torch.tensor([[0.25, 0.0, 0.25, 0.0], [0.25, 0.25, 0.0, 0.0]], dtype=torch.float32),
        "decoder_context_mask": torch.tensor(
            [
                [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
            ],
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
    collator = DiffusionGemmaCollator(
        pad_token_id=0,
        pack_samples=(canvas_batching == "flat_seq_pack"),
        sp_size=1,
    )
    batch = collator([f0, f1])

    # Monolithic reference forward + backward (including attach_self_conditioning when prob == 1.0).
    ref_batch = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    if self_conditioning_prob > 0.0:
        ref_batch = ref_model.attach_self_conditioning(ref_batch, seed=7, global_step=1, micro_step=0)
    ref_out = ref_model(**ref_batch, return_logits=False)
    ref_loss = ref_out.loss
    ref_loss.backward()

    # 3-module OmniModel multi-endpoint DAG forward + backward.
    omni_batch = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    if self_conditioning_prob > 0.0:
        n_sc = te_mod._canvas_sample_count(batch["decoder_input_ids"], 4)
        omni_batch["self_conditioning_mask"] = torch.ones(n_sc, dtype=torch.bool)
        omni_batch["self_conditioning_active"] = True
    else:
        omni_batch["self_conditioning_mask"] = None
        omni_batch["self_conditioning_active"] = False

    omni_out = omni_model.forward(omni_batch)
    omni_loss = omni_out["loss"]
    omni_loss.backward()

    assert torch.allclose(omni_loss, ref_loss, atol=1e-5, rtol=1e-5), (
        f"loss mismatch ({canvas_batching}, sc={self_conditioning_prob}): {omni_loss.item()} vs {ref_loss.item()}"
    )

    # Check embed_tokens gradient matches monolithic decoder.embed_tokens gradient.
    te = omni_model.modules_dict["diffusion_gemma_text_encoder"]
    llm = omni_model.modules_dict["diffusion_gemma_llm"]
    assert torch.allclose(
        te.embed_tokens.weight.grad,
        ref_model.model.decoder.embed_tokens.weight.grad,
        atol=1e-4,
        rtol=1e-4,
    )
    # Check decoder + self_conditioning parameter gradients match.
    ref_params = dict(ref_model.named_parameters())
    for name, param in llm.named_parameters():
        src_name = DIFFUSION_GEMMA_HF_LAYOUT.source_key("diffusion_gemma_llm", name)
        assert src_name in ref_params, (name, src_name)
        if param.grad is None and ref_params[src_name].grad is None:
            continue
        assert param.grad is not None and ref_params[src_name].grad is not None, f"grad presence mismatch on {name}"
        assert torch.allclose(param.grad, ref_params[src_name].grad, atol=1e-4, rtol=1e-4), (
            f"grad mismatch on {name} ({canvas_batching}, sc={self_conditioning_prob})"
        )


def test_three_module_multimodal_vision_scatter_matches_monolithic():
    """``diffusion_gemma_vision`` encodes ``pixel_values`` and scatters into ``encoder_inputs_embeds`` identically."""
    torch.manual_seed(321)
    cfg = _tiny_dg_config(canvas_batching="serial", canvas_length=4, self_conditioning_prob=1.0, with_vision=True)
    ref_model = DiffusionGemmaForBlockDiffusion(cfg)
    omni_model = _build_split_omni_from_reference(ref_model)

    ref_model.train()
    omni_model.train()

    # 1 image with 4x4=16 patches (patch_size=4 -> patch_dim=48; 2x2 pooling -> 4 soft tokens).
    img_tok = cfg.image_token_id
    input_ids = torch.tensor([[2, img_tok, img_tok, img_tok, img_tok, 10, 11, 12, 13]], dtype=torch.long)
    encoder_prompt_mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.bool)
    mm_token_type_ids = (input_ids == img_tok).long()
    grid = 4
    coords = torch.stack(torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij"), dim=-1)
    pixel_values = torch.randn(1, grid * grid, cfg.vision_config.patch_size**2 * 3)
    image_position_ids = coords.reshape(1, grid * grid, 2).contiguous()
    decoder_input_ids = torch.tensor([[[63, 11, 63, 13]]], dtype=torch.long)
    labels = torch.tensor([[[10, -100, 12, -100]]], dtype=torch.long)
    loss_weight = torch.tensor([[[0.5, 0.0, 0.5, 0.0]]], dtype=torch.float32)
    decoder_context_mask = torch.tensor([[[1, 1, 1, 1, 1, 0, 0, 0, 0]]], dtype=torch.bool)

    base_batch = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "encoder_prompt_mask": encoder_prompt_mask,
        "mm_token_type_ids": mm_token_type_ids,
        "pixel_values": pixel_values,
        "image_position_ids": image_position_ids,
        "decoder_input_ids": decoder_input_ids,
        "labels": labels,
        "loss_weight": loss_weight,
        "decoder_context_mask": decoder_context_mask,
    }

    ref_batch = {k: v.clone() for k, v in base_batch.items()}
    ref_batch = ref_model.attach_self_conditioning(ref_batch, seed=5, global_step=1, micro_step=0)
    ref_loss = ref_model(**ref_batch, return_logits=False).loss
    ref_loss.backward()

    omni_batch = {k: v.clone() for k, v in base_batch.items()}
    omni_batch["self_conditioning_mask"] = torch.tensor([True], dtype=torch.bool)
    omni_batch["self_conditioning_active"] = True
    omni_loss = omni_model.forward(omni_batch)["loss"]
    omni_loss.backward()

    assert torch.allclose(omni_loss, ref_loss, atol=1e-5, rtol=1e-5)

    vision = omni_model.modules_dict["diffusion_gemma_vision"]
    assert vision.vision_tower is not None
    assert vision.embed_vision is not None
    # Verify vision tower received identical gradients.
    for name, p in vision.embed_vision.named_parameters():
        ref_p = dict(ref_model.model.encoder.embed_vision.named_parameters())[name]
        assert p.grad is not None and ref_p.grad is not None
        assert torch.allclose(p.grad, ref_p.grad, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# End-to-end 3-module generation FSM parity vs block_autoregressive_generate
# ---------------------------------------------------------------------------


def test_three_module_generation_fsm_matches_block_autoregressive_generate():
    """Token-for-token parity between 3-module FSM and ``block_autoregressive_generate``."""
    torch.manual_seed(77)
    cfg = _tiny_dg_config(canvas_batching="serial", canvas_length=4, with_vision=False)
    ref_model = DiffusionGemmaForBlockDiffusion(cfg)
    ref_model.eval()

    class _DummyTokenizer:
        pad_token_id = 0
        eos_token_id = 1
        unk_token_id = 0
        eot_token_id = 62

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 62 if tok == "<turn|>" else 0

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            if isinstance(ids, torch.Tensor):
                ids = ids.tolist()
            return " ".join(str(x) for x in ids)

    tok = _DummyTokenizer()
    omni_model = _build_split_omni_from_reference(ref_model, tokenizer=tok)
    omni_model.eval()

    prompt_ids = torch.tensor([[2, 5, 6, 7]], dtype=torch.long)
    attention_mask = torch.ones_like(prompt_ids)

    gen_ref = torch.Generator().manual_seed(2026)
    sampler_cfg = EntropyBoundedSamplerConfig(
        num_steps=3,
        entropy_budget=0.5,
        stop_threshold=0.001,
    )
    ref_generated = block_autoregressive_generate(
        ref_model,
        {"input_ids": prompt_ids, "attention_mask": attention_mask},
        eos_token_ids=(62,),
        config=sampler_cfg,
        max_blocks=2,
        generator=gen_ref,
    )

    gen_omni = torch.Generator().manual_seed(2026)
    item = ConversationItem(
        type="text",
        role="user",
        value={"input_ids": prompt_ids, "attention_mask": attention_mask},
        meta={},
    )
    artefacts = omni_model.generate(
        request={"conversation_list": [item]},
        generation_kwargs={
            "canvas_length": 4,
            "max_blocks": 2,
            "num_steps": 3,
            "entropy_budget": 0.5,
            "stop_threshold": 0.001,
            "max_new_tokens": 20,
            "generator": gen_omni,
        },
    )
    assert len(artefacts) == 1
    assert artefacts[0]["type"] == "text"
    expected_text = tok.decode(ref_generated[0])
    assert artefacts[0]["value"] == expected_text


def test_diffusion_gemma_llm_parallel_plan_and_single_shared_stack():
    cfg = _tiny_dg_config(canvas_batching="serial", canvas_length=4, with_vision=False)
    llm_cfg_dict = cfg.to_dict()
    llm_cfg_dict["vision_config"] = None
    llm_cfg = DiffusionGemmaLlmConfig(backbone_config=llm_cfg_dict)
    llm_cfg._attn_implementation = "eager"

    llm = DiffusionGemmaLlmAccelerated(llm_cfg)
    plan = llm.get_parallel_plan()
    assert "ep" in plan.extra_parallel_plan
    assert "decoder.layers.*.experts.gate_up_proj" in plan.extra_parallel_plan["ep"]
    assert "decoder.layers.*.experts.down_proj" in plan.extra_parallel_plan["ep"]
    assert not hasattr(llm, "retie_shared_weights")
    # Every parameter belongs to the single `decoder.*` stack; `encoder_layers` holds only scalar buffers.
    assert all(name.startswith("decoder.") for name, _ in llm.named_parameters())
    assert len(list(llm.encoder_layers.parameters())) == 0


def test_diffusion_gemma_llm_meta_init_initializes_all_weights_and_buffers():
    cfg = _tiny_dg_config(canvas_batching="serial", canvas_length=4, with_vision=False)
    llm_cfg_dict = cfg.to_dict()
    llm_cfg_dict["vision_config"] = None
    llm_cfg = DiffusionGemmaLlmConfig(backbone_config=llm_cfg_dict)
    llm_cfg._attn_implementation = "eager"

    with torch.device("meta"):
        llm = DiffusionGemmaLlm(llm_cfg)
    llm.to_empty(device="cpu")
    with torch.no_grad():
        for p in llm.parameters():
            p.fill_(float("nan"))
        for b in llm.buffers():
            if b.is_floating_point():
                b.fill_(float("nan"))
    llm.init_weights()

    for name, p in llm.named_parameters():
        assert torch.isfinite(p).all(), f"uninitialized parameter after meta init_weights: {name}"
    for name, b in llm.named_buffers():
        if b.is_floating_point():
            assert torch.isfinite(b).all(), f"uninitialized buffer after meta init_weights: {name}"
    for i, layer in enumerate(llm.decoder.layers):
        assert float(layer.layer_scalar.item()) == 1.0
        assert float(llm.encoder_layers[i].layer_scalar.item()) == 1.0
