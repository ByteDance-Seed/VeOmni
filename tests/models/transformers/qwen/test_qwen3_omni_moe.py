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

"""Qwen3-Omni-MoE registry, processor, parallel-plan, and parity tests.

Direct-import the generated Thinker class. Compare a toy Thinker against Hugging Face.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeConfig as HFQwen3OmniMoeConfig,
)
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeThinkerConfig,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeThinkerForConditionalGeneration as HFQwen3OmniMoeThinker,
)
from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import (
    Qwen3OmniMoeProcessor as HFQwen3OmniMoeProcessor,
)

from tests.models.compare import (
    assert_eager_matches_hf,
    eager_ops_config,
    pin_eager_attn_implementation,
    qwen_image_inputs,
)
from tests.models.tiny_configs import tiny_qwen3_omni_moe_config
from tests.models.tiny_configs import tiny_qwen3_omni_moe_thinker_config as _tiny_thinker_config
from veomni.arguments.arguments_types import OpsImplementationConfig


IMAGE_TOKEN_ID = 120
VIDEO_TOKEN_ID = 121
AUDIO_TOKEN_ID = 122


def _qwen3_omni_moe_classes():
    from veomni.models.transformers.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeForConditionalGeneration,
        Qwen3OmniMoeThinkerForConditionalGeneration,
        Qwen3OmniMoeThinkerTextModel,
    )

    return (
        Qwen3OmniMoeForConditionalGeneration,
        Qwen3OmniMoeThinkerForConditionalGeneration,
        Qwen3OmniMoeThinkerTextModel,
    )


def _qwen3_omni_moe_thinker_cls():
    return _qwen3_omni_moe_classes()[1]


def _build_ours(config: Qwen3OmniMoeThinkerConfig, ops: OpsImplementationConfig | None = None):
    config._set_ops_implementation(ops if ops is not None else eager_ops_config())
    return _qwen3_omni_moe_thinker_cls()(config)


def _mask_kwargs(input_ids: torch.Tensor) -> dict:
    zeros = torch.zeros_like(input_ids, dtype=torch.bool)
    return {
        "image_mask": zeros,
        "video_mask": zeros,
        "audio_mask": zeros,
    }


def test_qwen3_omni_moe_parallel_plans_cover_all_kernel_load_entries():
    top_cls, thinker_cls, text_cls = _qwen3_omni_moe_classes()

    top_ep_plan = top_cls.get_parallel_plan(None).extra_parallel_plan["ep"]
    thinker_ep_plan = thinker_cls.get_parallel_plan(None).extra_parallel_plan["ep"]
    text_ep_plan = text_cls.get_parallel_plan(None).extra_parallel_plan["ep"]

    # transformers 5.23.0 inserted `*ThinkerModel`, so the text backbone now lives
    # at `model.language_model.layers.*`. Assert against the real parameter names
    # rather than restating the pattern, so a future rename cannot pass silently.
    assert set(top_ep_plan) == {
        "thinker.model.language_model.layers.*.mlp.experts.gate_up_proj",
        "thinker.model.language_model.layers.*.mlp.experts.down_proj",
    }
    assert set(thinker_ep_plan) == {
        "model.language_model.layers.*.mlp.experts.gate_up_proj",
        "model.language_model.layers.*.mlp.experts.down_proj",
    }
    assert set(text_ep_plan) == {
        "layers.*.mlp.experts.gate_up_proj",
        "layers.*.mlp.experts.down_proj",
    }


@pytest.mark.parametrize("class_getter", ("top", "thinker"))
def test_qwen3_omni_moe_ep_plans_match_real_parameter_names(class_getter):
    """Every EP pattern must match at least one real parameter.

    `ParallelPlan.apply()` has no "matched nothing" guard: an expert pattern that
    no longer matches just leaves every expert `Replicate()`d while `ep_enabled`
    still drives the all-to-all, so `EPGroupGemm` receives full-size weights
    where it expects a per-rank shard. transformers 5.23.0 renamed the text
    backbone to `model.language_model.*`, which is exactly how that happened here.
    """
    import fnmatch

    from tests.models.tiny_configs import tiny_qwen3_omni_moe_config, tiny_qwen3_omni_moe_thinker_config

    top_cls, thinker_cls, _ = _qwen3_omni_moe_classes()
    if class_getter == "top":
        cls, config = top_cls, tiny_qwen3_omni_moe_config()
    else:
        cls, config = thinker_cls, tiny_qwen3_omni_moe_thinker_config()

    plan = cls.get_parallel_plan(None).extra_parallel_plan["ep"]
    assert len(plan) == 2

    model = cls(config)
    param_names = [name for name, _ in model.named_parameters() if ".experts." in name]
    assert param_names, "the tiny config produced no expert parameters"

    for pattern in plan:
        assert any(fnmatch.fnmatch(name, pattern) for name in param_names), (
            f"EP pattern {pattern!r} matches no parameter; first expert parameter is {param_names[0]!r}"
        )


def test_qwen3_omni_moe_registry_wires_kernel_and_upstream_talker_entries():
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeTalkerForConditionalGeneration,
        Qwen3OmniMoeTalkerModel,
    )

    from veomni.models import MODEL_PROCESSOR_REGISTRY
    from veomni.models.transformers.qwen3_omni_moe import (
        register_qwen3_omni_moe_modeling,
        register_qwen3_omni_moe_text_modeling,
        register_qwen3_omni_moe_thinker_modeling,
    )

    top_cls = register_qwen3_omni_moe_modeling("Qwen3OmniMoeForConditionalGeneration")
    thinker_cls = register_qwen3_omni_moe_thinker_modeling(None)
    text_cls = register_qwen3_omni_moe_text_modeling(None)

    assert top_cls.__name__ == "Qwen3OmniMoeForConditionalGeneration"
    assert thinker_cls.__name__ == "Qwen3OmniMoeThinkerForConditionalGeneration"
    assert text_cls.__name__ == "Qwen3OmniMoeThinkerTextModel"
    assert (
        register_qwen3_omni_moe_modeling("Qwen3OmniMoeTalkerForConditionalGeneration")
        is Qwen3OmniMoeTalkerForConditionalGeneration
    )
    assert register_qwen3_omni_moe_modeling("Qwen3OmniMoeTalkerModel") is Qwen3OmniMoeTalkerModel
    assert "Qwen3OmniMoeProcessor" in MODEL_PROCESSOR_REGISTRY.valid_keys()

    for model_cls in (top_cls, thinker_cls, text_cls):
        assert callable(model_cls._create_checkpoint_tensor_converter)
        assert callable(model_cls._convert_fqn_to_index_mapping)
        assert callable(model_cls._convert_lora_targets_to_parameters)


def test_qwen3_omni_moe_lora_mapping_covers_all_kernel_load_entries():
    from veomni.models.transformers.qwen3_omni_moe import (
        register_qwen3_omni_moe_modeling,
        register_qwen3_omni_moe_text_modeling,
        register_qwen3_omni_moe_thinker_modeling,
    )

    lora_modules = ["q_proj", "gate_proj", "up_proj", "down_proj"]
    cases = (
        (
            register_qwen3_omni_moe_modeling("Qwen3OmniMoeForConditionalGeneration"),
            [
                "thinker.model.language_model.layers.*.mlp.experts.gate_up_proj",
                "thinker.model.language_model.layers.*.mlp.experts.down_proj",
            ],
        ),
        (
            register_qwen3_omni_moe_thinker_modeling(None),
            [
                "model.language_model.layers.*.mlp.experts.gate_up_proj",
                "model.language_model.layers.*.mlp.experts.down_proj",
            ],
        ),
        (
            register_qwen3_omni_moe_text_modeling(None),
            ["layers.*.mlp.experts.gate_up_proj", "layers.*.mlp.experts.down_proj"],
        ),
    )

    for model_cls, expected_patterns in cases:
        modules, patterns = model_cls._convert_lora_targets_to_parameters(None, lora_modules, [])
        assert modules == ["q_proj"]
        assert patterns == expected_patterns


def test_qwen3_omni_moe_eager_matches_hf_text_only():
    torch.manual_seed(0)
    config = _tiny_thinker_config()
    hf = HFQwen3OmniMoeThinker(config)
    ours = _build_ours(config)
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, 100, (2, 8))
    assert_eager_matches_hf(
        hf,
        ours,
        input_ids=input_ids,
        ours_fwd_kwargs=_mask_kwargs(input_ids),
        logits_equal=True,
    )


def test_qwen3_omni_moe_eager_matches_hf_image_and_text():
    torch.manual_seed(0)
    config = _tiny_thinker_config()
    hf = HFQwen3OmniMoeThinker(config)
    ours = _build_ours(config)
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, 100, (2, 20))
    image = qwen_image_inputs(config, input_ids)
    ids = image.pop("input_ids")
    labels = image.pop("labels")
    ours_masks = {
        "image_mask": image.pop("image_mask"),
        "video_mask": image.pop("video_mask"),
        "audio_mask": image.pop("audio_mask"),
    }
    assert_eager_matches_hf(
        hf,
        ours,
        input_ids=ids,
        labels=labels,
        fwd_kwargs=image,
        ours_fwd_kwargs=ours_masks,
        logits_equal=True,
    )


def test_qwen3_omni_moe_vision_and_audio_attention_veomni_sdpa_matches_hf():
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeAudioAttention as HFQwen3OmniMoeAudioAttention,
    )
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeVisionAttention as HFQwen3OmniMoeVisionAttention,
    )

    from veomni.models.transformers.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeAudioAttention,
        Qwen3OmniMoeVisionAttention,
    )

    torch.manual_seed(0)
    thinker_config = _tiny_thinker_config()
    cu_seqlens = torch.tensor([0, 3, 7], dtype=torch.int32)

    vision_cfg_hf = thinker_config.vision_config
    vision_cfg_hf._attn_implementation = "sdpa"
    hf_vision_attn = HFQwen3OmniMoeVisionAttention(vision_cfg_hf).eval()

    vision_cfg_ours = _tiny_thinker_config().vision_config
    ops = eager_ops_config()
    ops.attn_implementation = "veomni_sdpa"
    vision_cfg_ours._set_ops_implementation(ops)
    ours_vision_attn = Qwen3OmniMoeVisionAttention(vision_cfg_ours).eval()
    ours_vision_attn.load_state_dict(hf_vision_attn.state_dict())

    vision_hidden = torch.randn(7, vision_cfg_hf.hidden_size)
    head_dim = vision_cfg_hf.hidden_size // vision_cfg_hf.num_heads
    pos_emb = (torch.randn(7, head_dim), torch.randn(7, head_dim))
    torch.testing.assert_close(
        ours_vision_attn(vision_hidden, cu_seqlens=cu_seqlens, position_embeddings=pos_emb),
        hf_vision_attn(vision_hidden, cu_seqlens=cu_seqlens, position_embeddings=pos_emb),
        rtol=0,
        atol=0,
    )

    audio_cfg_hf = thinker_config.audio_config
    audio_cfg_hf._attn_implementation = "sdpa"
    hf_audio_attn = HFQwen3OmniMoeAudioAttention(audio_cfg_hf).eval()

    audio_cfg_ours = _tiny_thinker_config().audio_config
    audio_cfg_ours._set_ops_implementation(ops)
    ours_audio_attn = Qwen3OmniMoeAudioAttention(audio_cfg_ours).eval()
    ours_audio_attn.load_state_dict(hf_audio_attn.state_dict())

    audio_hidden = torch.randn(7, audio_cfg_hf.d_model)
    torch.testing.assert_close(
        ours_audio_attn(audio_hidden, cu_seqlens=cu_seqlens),
        hf_audio_attn(audio_hidden, cu_seqlens=cu_seqlens),
        rtol=0,
        atol=0,
    )


def test_qwen3_omni_moe_eager_matches_hf_aux_loss():
    torch.manual_seed(0)
    config = _tiny_thinker_config()
    hf = HFQwen3OmniMoeThinker(config)
    ours = _build_ours(config)
    ours.load_state_dict(hf.state_dict())
    pin_eager_attn_implementation(hf)
    pin_eager_attn_implementation(ours)

    input_ids = torch.randint(3, 100, (2, 8))
    labels = input_ids.clone()
    masks = _mask_kwargs(input_ids)
    hf_out = hf(input_ids=input_ids, labels=labels, use_cache=False, output_router_logits=True)
    ours_out = ours(
        input_ids=input_ids,
        labels=labels,
        use_cache=False,
        output_router_logits=True,
        **masks,
    )
    assert ours_out.aux_loss is not None
    assert hf_out.aux_loss is not None
    torch.testing.assert_close(ours_out.aux_loss, hf_out.aux_loss, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ours_out.loss, hf_out.loss, atol=1e-6, rtol=1e-6)


class _StubTokenizer:
    init_kwargs: dict = {}
    image_token = "<|image|>"
    audio_token = "<|audio|>"
    video_token = "<|video|>"
    vision_bos_token = "<|vision_bos|>"
    vision_eos_token = "<|vision_eos|>"
    audio_bos_token = "<|audio_bos|>"
    audio_eos_token = "<|audio_eos|>"

    def __call__(self, text, **kwargs):
        return {"input_ids": [[1, 2, 3]]}


def _stub_qwen3_omni_moe_processor():
    from veomni.models.transformers.qwen3_omni_moe.processing_qwen3_omni_moe import (
        Qwen3OmniMoeProcessor,
    )

    processor = object.__new__(Qwen3OmniMoeProcessor)
    processor.tokenizer = _StubTokenizer()
    processor.image_processor = SimpleNamespace(merge_size=2)
    processor.video_processor = SimpleNamespace(merge_size=2, temporal_patch_size=2)
    processor.feature_extractor = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("empty VeOmni lists must not reach the feature extractor")
    )
    processor.image_token = processor.tokenizer.image_token
    processor.audio_token = processor.tokenizer.audio_token
    processor.video_token = processor.tokenizer.video_token
    processor.vision_bos_token = processor.tokenizer.vision_bos_token
    processor.vision_eos_token = processor.tokenizer.vision_eos_token
    processor.audio_bos_token = processor.tokenizer.audio_bos_token
    processor.audio_eos_token = processor.tokenizer.audio_eos_token
    return processor


def test_qwen3_omni_moe_config_forces_untied_embeddings():
    from veomni.models.transformers.qwen3_omni_moe.configuration_qwen3_omni_moe import (
        Qwen3OmniMoeConfig,
    )

    assert not hasattr(HFQwen3OmniMoeConfig(), "tie_word_embeddings")
    assert getattr(HFQwen3OmniMoeConfig(), "tie_word_embeddings", True) is True
    assert Qwen3OmniMoeConfig().tie_word_embeddings is False
    assert Qwen3OmniMoeConfig(tie_word_embeddings=True).tie_word_embeddings is False


def test_qwen3_omni_moe_processor_accepts_veomni_empty_lists():
    from veomni.models.transformers.qwen3_omni_moe.processing_qwen3_omni_moe import (
        Qwen3OmniMoeProcessor,
    )

    assert "audios" in inspect.signature(Qwen3OmniMoeProcessor.__call__).parameters
    assert "audios" not in inspect.signature(HFQwen3OmniMoeProcessor.__call__).parameters

    processor = _stub_qwen3_omni_moe_processor()
    batch = processor(text="hello", images=[], videos=[], audios=[])
    assert batch["input_ids"] == [[1, 2, 3]]


def test_qwen3_omni_moe_processor_interleaves_video_and_audio():
    processor = _stub_qwen3_omni_moe_processor()
    text = [f"{processor.vision_bos_token}{processor.video_token}{processor.vision_eos_token}"]
    grid = torch.tensor([2, 4, 4])
    processed = processor.replace_multimodal_special_tokens(
        text,
        iter([4]),
        iter([]),
        iter([grid]),
        video_second_per_grid=iter([1.0]),
        position_id_per_seconds=1,
        seconds_per_chunk=2,
    )
    sample = processed[0]
    assert processor.video_token in sample
    assert processor.audio_token in sample
    assert sample.count(processor.video_token) == int(grid.prod()) // (processor.video_processor.merge_size**2)
    assert sample.count(processor.audio_token) == 4


def test_qwen3_omni_moe_hf_export_keeps_every_released_key():
    """A released (pre-5.23) index must survive a full HF export.

    `save_hf_safetensor` resolves the index mapping through the model's
    `_convert_fqn_to_index_mapping` and then filters it against the live
    `state_dict`, logging — never raising — whatever it drops. Without the
    export-side rename the whole flat spelling is dropped and the checkpoint is
    written with a single tensor. This test counts tensors on disk, because the
    failure is silent in every other signal.
    """
    from tests.tools.hf_export_roundtrip import assert_released_checkpoint_exports_completely
    from veomni.models.transformers.qwen3_omni_moe import register_qwen3_omni_moe_modeling

    cls = register_qwen3_omni_moe_modeling("Qwen3OmniMoeForConditionalGeneration")
    config = tiny_qwen3_omni_moe_config()
    config._set_ops_implementation(None)
    model = cls(config).eval()

    assert_released_checkpoint_exports_completely(model)


def test_qwen3_omni_moe_processor_resolves_video_timing_kwarg(monkeypatch):
    """`Qwen3OmniMoeProcessor.__call__` resolves video timing from either location.

    transformers 5.23.0 deprecated the per-modality home for these two and reads
    them from the top level, but keeps `videos_kwargs` working until 5.29. The
    modeling side reads `config.position_id_per_seconds`, so resolving to the
    wrong literal (13 vs 25, depending on the family) desynchronises video
    position ids from the RoPE without failing anything.

    Call the real processor and capture what reaches
    `replace_multimodal_special_tokens`, so a regression inside `__call__`
    (such as a hard-coded fallback or forgetting to pop `videos_kwargs`) fails.
    """
    processor = _stub_qwen3_omni_moe_processor()
    seen: list[tuple[float, float]] = []

    def _capture(text, *args, position_id_per_seconds, seconds_per_chunk, **kwargs):
        seen.append((position_id_per_seconds, seconds_per_chunk))
        return text

    monkeypatch.setattr(processor, "replace_multimodal_special_tokens", _capture)

    # No override: the family's own class defaults (13.0, 2.0).
    processor(text="hello", images=[], videos=[], audios=[])
    assert seen[-1] == (13.0, 2.0)
    # Explicit top-level kwargs.
    processor(text="hello", images=[], videos=[], audios=[], position_id_per_seconds=20, seconds_per_chunk=4.0)
    assert seen[-1] == (20, 4.0)
    # Legacy per-modality location still honoured, and it wins over the defaults.
    processor(
        text="hello",
        images=[],
        videos=[],
        audios=[],
        videos_kwargs={"position_id_per_seconds": 20, "seconds_per_chunk": 4.0},
    )
    assert seen[-1] == (20, 4.0)


def test_qwen3_omni_moe_loads_a_released_flat_checkpoint():
    """A released (pre-5.23) checkpoint must load into every parameter.

    `load_model_weights` logs missing keys and initialises them rather than
    raising, so a stale `_checkpoint_conversion_mapping` produces a model whose
    towers and LLM layers are random, and nothing fails. Round-trip a
    released-format checkpoint back through the loader and compare tensors.
    """
    from tests.tools.hf_export_roundtrip import assert_released_checkpoint_loads_completely
    from veomni.models.transformers.qwen3_omni_moe import register_qwen3_omni_moe_modeling

    cls = register_qwen3_omni_moe_modeling("Qwen3OmniMoeForConditionalGeneration")

    def build():
        config = tiny_qwen3_omni_moe_config()
        config._set_ops_implementation(None)
        return cls(config).eval()

    assert_released_checkpoint_loads_completely(build(), build)


@pytest.mark.parametrize("registry", ("top", "thinker"))
def test_qwen3_omni_moe_conversion_mapping_leaves_current_keys_alone(registry):
    """A checkpoint written by *this* version must reload unchanged.

    `_convert_weight_key` applies the first matching pattern without checking
    whether the key is already in the new spelling, and the load path logs
    dropped keys instead of raising. A catch-all prefix rule that forgets to
    exclude `audio_tower` / `visual` therefore mangles a fresh checkpoint:
    `model.audio_tower.*` turns into `model.language_model.audio_tower.*` and
    the towers reload at random.
    """
    from tests.tools.hf_export_roundtrip import assert_mapping_preserves_current_spelling
    from veomni.models.transformers.qwen3_omni_moe import (
        register_qwen3_omni_moe_modeling,
        register_qwen3_omni_moe_thinker_modeling,
    )

    if registry == "top":
        cls = register_qwen3_omni_moe_modeling("Qwen3OmniMoeForConditionalGeneration")
        config = tiny_qwen3_omni_moe_config()
    else:
        cls = register_qwen3_omni_moe_thinker_modeling(None)
        config = _tiny_thinker_config()
    config._set_ops_implementation(None)

    assert_mapping_preserves_current_spelling(cls(config).eval())


def test_qwen3_omni_moe_thinker_cached_decode_without_cache_position():
    """Cached decode step without ``cache_position`` uses ``cache.get_seq_length()`` for rope deltas."""
    from veomni.models.transformers.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeThinkerForConditionalGeneration,
    )

    torch.manual_seed(0)
    config = _tiny_thinker_config()
    config._set_ops_implementation(eager_ops_config())
    model = Qwen3OmniMoeThinkerForConditionalGeneration(config).eval()
    m4 = torch.zeros(1, 4, dtype=torch.bool)
    m1 = torch.zeros(1, 1, dtype=torch.bool)
    with torch.no_grad():
        prefill = model(
            input_ids=torch.randint(3, 50, (1, 4)),
            use_cache=True,
            image_mask=m4,
            video_mask=m4,
            audio_mask=m4,
        )
        decode = model(
            input_ids=torch.randint(3, 50, (1, 1)),
            cache=prefill.cache,
            use_cache=True,
            image_mask=m1,
            video_mask=m1,
            audio_mask=m1,
        )
    assert decode.logits.shape == (1, 1, config.text_config.vocab_size)
    assert torch.isfinite(decode.logits).all()
