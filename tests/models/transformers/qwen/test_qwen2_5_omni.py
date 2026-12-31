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

"""Qwen2.5-Omni registry, processor, and Hugging Face parity tests.

Direct-import the generated Thinker class. Compare a toy Thinker against Hugging Face.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
    Qwen2_5OmniConfig as HFQwen2_5OmniConfig,
)
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
    Qwen2_5OmniThinkerConfig,
)
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
    Qwen2_5OmniThinkerForConditionalGeneration as HFQwen2_5OmniThinker,
)
from transformers.models.qwen2_5_omni.processing_qwen2_5_omni import (
    Qwen2_5OmniProcessor as HFQwen2_5OmniProcessor,
)

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import (
    assert_eager_matches_hf,
    eager_ops_config,
    qwen_image_inputs,
)
from tests.models.tiny_configs import tiny_qwen2_5_omni_thinker_config as _tiny_thinker_config


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _build_ours(config: Qwen2_5OmniThinkerConfig, ops: SimpleNamespace | None = None):
    from veomni.models.transformers.qwen2_5_omni.modeling_qwen2_5_omni import (
        Qwen2_5OmniThinkerForConditionalGeneration,
    )

    config._set_ops_implementation(ops if ops is not None else eager_ops_config())
    return Qwen2_5OmniThinkerForConditionalGeneration(config)


def _mask_kwargs(input_ids: torch.Tensor) -> dict:
    zeros = torch.zeros_like(input_ids, dtype=torch.bool)
    return {
        "image_mask": zeros,
        "video_mask": zeros,
        "audio_mask": zeros,
    }


def test_qwen2_5_omni_registry_wires_kernel_and_upstream_talker_entries():
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
        Qwen2_5OmniTalkerForConditionalGeneration,
        Qwen2_5OmniTalkerModel,
    )

    from veomni.models.transformers.qwen2_5_omni import (
        register_qwen2_5_omni_modeling,
        register_qwen2_5_omni_text_modeling,
        register_qwen2_5_omni_thinker_modeling,
    )

    assert register_qwen2_5_omni_modeling(None).__name__ == "Qwen2_5OmniForConditionalGeneration"
    assert register_qwen2_5_omni_thinker_modeling(None).__name__ == "Qwen2_5OmniThinkerForConditionalGeneration"
    assert register_qwen2_5_omni_text_modeling(None).__name__ == "Qwen2_5OmniThinkerTextModel"
    assert (
        register_qwen2_5_omni_modeling("Qwen2_5OmniTalkerForConditionalGeneration")
        is Qwen2_5OmniTalkerForConditionalGeneration
    )
    assert register_qwen2_5_omni_modeling("Qwen2_5OmniTalkerModel") is Qwen2_5OmniTalkerModel


def test_qwen2_5_omni_eager_matches_hf_text_only():
    torch.manual_seed(0)
    config = _tiny_thinker_config()
    hf = HFQwen2_5OmniThinker(config)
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


def test_qwen2_5_omni_eager_matches_hf_image_and_text():
    torch.manual_seed(0)
    config = _tiny_thinker_config()
    hf = HFQwen2_5OmniThinker(config)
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


def test_qwen2_5_omni_vision_and_audio_attention_veomni_sdpa_matches_hf(available_nvidia_ops, monkeypatch):
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
        Qwen2_5OmniAudioAttention as HFQwen2_5OmniAudioAttention,
    )
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
        Qwen2_5OmniVisionAttention as HFQwen2_5OmniVisionAttention,
    )

    from veomni.models.transformers.qwen2_5_omni.modeling_qwen2_5_omni import (
        Qwen2_5OmniAudioAttention,
        Qwen2_5OmniVisionAttention,
    )

    torch.manual_seed(0)
    thinker_config = _tiny_thinker_config()
    cu_seqlens = torch.tensor([0, 3, 7], dtype=torch.int32)

    vision_cfg_hf = thinker_config.vision_config
    vision_cfg_hf._attn_implementation = "sdpa"
    hf_vision_attn = HFQwen2_5OmniVisionAttention(vision_cfg_hf).eval()

    vision_cfg_ours = _tiny_thinker_config().vision_config
    ops = eager_ops_config()
    ops.attn_implementation = "veomni_sdpa"
    vision_cfg_ours._set_ops_implementation(ops)
    ours_vision_attn = Qwen2_5OmniVisionAttention(vision_cfg_ours).eval()
    ours_vision_attn.load_state_dict(hf_vision_attn.state_dict())

    vision_hidden = torch.randn(7, vision_cfg_hf.hidden_size)
    # transformers 5.23.0 switched the vision tower to the standard (cos, sin)
    # rotary pair, already duplicated to the full head dim.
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
    hf_audio_attn = HFQwen2_5OmniAudioAttention(audio_cfg_hf).eval()

    audio_cfg_ours = _tiny_thinker_config().audio_config
    audio_cfg_ours._set_ops_implementation(ops)
    ours_audio_attn = Qwen2_5OmniAudioAttention(audio_cfg_ours).eval()
    ours_audio_attn.load_state_dict(hf_audio_attn.state_dict())

    audio_hidden = torch.randn(7, audio_cfg_hf.d_model)
    torch.testing.assert_close(
        ours_audio_attn(audio_hidden, cu_seqlens=cu_seqlens),
        hf_audio_attn(audio_hidden, cu_seqlens=cu_seqlens),
        rtol=0,
        atol=0,
    )

    # Also verify ``veomni_sage_attention`` preserves segment isolation.
    # Stub the underlying ``sageattn`` kernel so this model-level test exercises the
    # wrapper's ``cu_seqlens`` splitting on CPU.
    from veomni.ops.kernels.attention.standard import sage as sage_backend

    def fake_sage(query, key, value, tensor_layout="HND", is_causal=False, sm_scale=None):
        scale = (query.shape[-1] ** -0.5) if sm_scale is None else sm_scale
        scores = torch.matmul(query, key.transpose(-2, -1)) * scale
        weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        return torch.matmul(weights, value)

    monkeypatch.setattr(sage_backend, "sageattn", fake_sage)
    cfg = _tiny_thinker_config().audio_config
    sage_ops = eager_ops_config()
    sage_ops.attn_implementation = "veomni_sage_attention"
    cfg._set_ops_implementation(sage_ops)
    attn = Qwen2_5OmniAudioAttention(cfg).eval()
    attn.load_state_dict(hf_audio_attn.state_dict())
    h1 = torch.randn(4, cfg.d_model)
    h2 = h1.clone()
    h2[2:] += 10.0
    with torch.no_grad():
        # Single-segment ([0, 4]) and multi-segment ([0, 2, 4]) both succeed and isolate segments.
        single_out = attn(h1, cu_seqlens=torch.tensor([0, 4], dtype=torch.int32))
        assert single_out.shape == (4, cfg.d_model)
        out1 = attn(h1, cu_seqlens=torch.tensor([0, 2, 4], dtype=torch.int32))
        out2 = attn(h2, cu_seqlens=torch.tensor([0, 2, 4], dtype=torch.int32))
        torch.testing.assert_close(out1[:2], out2[:2], rtol=1e-5, atol=1e-5)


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


def _stub_qwen2_5_omni_processor():
    from veomni.models.transformers.qwen2_5_omni.processing_qwen2_5_omni import (
        Qwen2_5OmniProcessor,
    )

    processor = object.__new__(Qwen2_5OmniProcessor)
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


def test_qwen2_5_omni_config_forces_untied_embeddings():
    from veomni.models.transformers.qwen2_5_omni.configuration_qwen2_5_omni import (
        Qwen2_5OmniConfig,
    )

    assert not hasattr(HFQwen2_5OmniConfig(), "tie_word_embeddings")
    assert getattr(HFQwen2_5OmniConfig(), "tie_word_embeddings", True) is True
    assert Qwen2_5OmniConfig().tie_word_embeddings is False
    assert Qwen2_5OmniConfig(tie_word_embeddings=True).tie_word_embeddings is False


def test_qwen2_5_omni_processor_accepts_veomni_empty_lists():
    from veomni.models.transformers.qwen2_5_omni.processing_qwen2_5_omni import (
        Qwen2_5OmniProcessor,
    )

    assert "audios" in inspect.signature(Qwen2_5OmniProcessor.__call__).parameters
    assert "audios" not in inspect.signature(HFQwen2_5OmniProcessor.__call__).parameters

    processor = _stub_qwen2_5_omni_processor()
    batch = processor(text="hello", images=[], videos=[], audios=[])
    assert batch["input_ids"] == [[1, 2, 3]]


def test_qwen2_5_omni_processor_interleaves_video_and_audio():
    processor = _stub_qwen2_5_omni_processor()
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


def test_qwen2_5_omni_processor_resolves_video_timing_kwarg(monkeypatch):
    """`Qwen2_5OmniProcessor.__call__` resolves video timing from either location."""
    processor = _stub_qwen2_5_omni_processor()
    seen: list[tuple[float, float]] = []

    def _capture(text, *args, position_id_per_seconds, seconds_per_chunk, **kwargs):
        seen.append((position_id_per_seconds, seconds_per_chunk))
        return text

    monkeypatch.setattr(processor, "replace_multimodal_special_tokens", _capture)

    # No override: the Qwen2.5-Omni family default (25.0, 2.0).
    processor(text="hello", images=[], videos=[], audios=[])
    assert seen[-1] == (25.0, 2.0)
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


def test_qwen2_5_omni_hf_export_keeps_every_released_key():
    """A released (pre-5.23) index must survive a full HF export.

    `save_hf_safetensor` filters the resolved index against the live
    `state_dict` and only logs what it drops, so a missing export-side rename
    writes a near-empty checkpoint and reports success. Count tensors on disk.
    """
    from tests.models.tiny_configs import tiny_qwen2_5_omni_config
    from tests.tools.hf_export_roundtrip import assert_released_checkpoint_exports_completely
    from veomni.models.transformers.qwen2_5_omni import register_qwen2_5_omni_modeling

    cls = register_qwen2_5_omni_modeling("Qwen2_5OmniForConditionalGeneration")
    config = tiny_qwen2_5_omni_config()
    config._set_ops_implementation(None)
    model = cls(config).eval()

    assert_released_checkpoint_exports_completely(model)


def test_qwen2_5_omni_loads_a_released_flat_checkpoint():
    """A released (pre-5.23) checkpoint must load into every parameter.

    `load_model_weights` logs missing keys and initialises them instead of
    raising, so a stale `_checkpoint_conversion_mapping` yields a model with
    random towers and LLM layers and no error. Round-trip and compare tensors.
    """
    from tests.models.tiny_configs import tiny_qwen2_5_omni_config
    from tests.tools.hf_export_roundtrip import assert_released_checkpoint_loads_completely
    from veomni.models.transformers.qwen2_5_omni import register_qwen2_5_omni_modeling

    cls = register_qwen2_5_omni_modeling("Qwen2_5OmniForConditionalGeneration")

    def build():
        config = tiny_qwen2_5_omni_config()
        config._set_ops_implementation(None)
        return cls(config).eval()

    assert_released_checkpoint_loads_completely(build(), build)


@pytest.mark.parametrize("registry", ("top", "thinker"))
def test_qwen2_5_omni_conversion_mapping_leaves_current_keys_alone(registry):
    """A checkpoint written by *this* version must reload unchanged.

    `_convert_weight_key` applies the first matching pattern without checking
    whether the key is already in the new spelling, and the load path logs
    dropped keys instead of raising. A catch-all prefix rule that forgets to
    exclude `audio_tower` / `visual` mangles a fresh checkpoint.
    """
    from tests.models.tiny_configs import tiny_qwen2_5_omni_config
    from tests.tools.hf_export_roundtrip import assert_mapping_preserves_current_spelling
    from veomni.models.transformers.qwen2_5_omni import (
        register_qwen2_5_omni_modeling,
        register_qwen2_5_omni_thinker_modeling,
    )

    if registry == "top":
        cls = register_qwen2_5_omni_modeling("Qwen2_5OmniForConditionalGeneration")
        config = tiny_qwen2_5_omni_config()
    else:
        cls = register_qwen2_5_omni_thinker_modeling(None)
        config = _tiny_thinker_config()
    config._set_ops_implementation(None)

    assert_mapping_preserves_current_spelling(cls(config).eval())


def test_qwen2_5_omni_thinker_cached_decode_without_cache_position():
    """Cached decode step without ``cache_position`` uses ``cache.get_seq_length()`` for rope deltas."""
    from veomni.models.transformers.qwen2_5_omni.modeling_qwen2_5_omni import (
        Qwen2_5OmniThinkerForConditionalGeneration,
    )

    torch.manual_seed(0)
    config = _tiny_thinker_config()
    config._set_ops_implementation(eager_ops_config())
    model = Qwen2_5OmniThinkerForConditionalGeneration(config).eval()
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


def _omni_cpu_ops():
    from veomni.arguments import OpsImplementationConfig

    return OpsImplementationConfig(
        attn_implementation="veomni_sdpa",
        rms_norm_implementation="eager",
        rotary_pos_emb_vision_implementation="eager",
        gated_mlp_implementation="eager",
        cross_entropy_loss_implementation="eager",
    )


@torch.no_grad()
def _check_omni_sp_eval(rank, endpoint):
    import torch.distributed as dist

    from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state
    from veomni.distributed.sequence_parallel.data import sp_pad_and_slice

    torch.manual_seed(0)
    config = _tiny_thinker_config()
    model = _build_ours(config, _omni_cpu_ops()).eval()
    vision = config.vision_config
    grid = torch.tensor([[1, 2, 6]])
    pixels = torch.randn(12, vision.in_channels * vision.temporal_patch_size * vision.patch_size**2)
    audio = torch.randn(8, config.audio_config.num_mel_bins)
    ids = torch.tensor(
        [[3] + [config.image_token_id] * 3 + [config.audio_token_id] * 2 + [config.video_token_id] * 3 + [4]]
    )
    positions = torch.arange(ids.size(1)).unsqueeze(0)

    def logits(local_pixels):
        # The collator shards tokens and features but keeps the placeholder masks global.
        return model(
            input_ids=sp_pad_and_slice(ids),
            position_ids=sp_pad_and_slice(positions),
            pixel_values=local_pixels,
            image_grid_thw=grid,
            pixel_values_videos=-local_pixels,
            video_grid_thw=grid,
            input_features=sp_pad_and_slice(audio, dim=0),
            audio_feature_lengths=torch.tensor([audio.size(0)]),
            image_mask=ids == config.image_token_id,
            video_mask=ids == config.video_token_id,
            audio_mask=ids == config.audio_token_id,
            use_cache=False,
        ).logits

    expected_vision = model.model.visual(pixels, grid_thw=grid).pooler_output
    expected_logits = logits(pixels)
    dist.init_process_group("gloo", store=endpoint.connect(), rank=rank, world_size=2)
    try:
        _init_parallel_state(dp_shard_size=1, ulysses_size=2, device_type="cpu")
        local_pixels = sp_pad_and_slice(pixels, dim=0, pad_scale=vision.spatial_merge_size**2)
        # Twelve patches become sixteen, leaving one zero row after 2x2 merging.
        actual_vision = model.model.visual(local_pixels, grid_thw=grid).pooler_output
        torch.testing.assert_close(
            actual_vision, torch.nn.functional.pad(expected_vision, (0, 0, 0, 1)).chunk(2)[rank]
        )
        torch.testing.assert_close(logits(local_pixels), expected_logits.chunk(2, dim=1)[rank])
    finally:
        dist.destroy_process_group()
        clear_parallel_state()


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu", nproc=2))
def test_qwen2_5_omni_ulysses_padded_vision_and_eval_logits():
    from tests.tools.launch_utils import spawn_with_rendezvous

    spawn_with_rendezvous(_check_omni_sp_eval, nprocs=2)


def test_qwen2_5_omni_vision_dummy_forward_uses_configured_patch_size():
    from veomni.models.transformers.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniVisionEncoder

    config = _tiny_thinker_config().vision_config
    config._set_ops_implementation(_omni_cpu_ops())
    output = Qwen2_5OmniVisionEncoder(config).dummy_forward()
    assert output.pooler_output.shape == (1, config.out_hidden_size)
