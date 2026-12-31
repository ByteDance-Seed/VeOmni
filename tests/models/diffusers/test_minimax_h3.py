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

"""MiniMax H3 registry, public prediction/loss, and RMSNorm numerical tests."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import assert_outputs_and_grads_match, eager_ops_config
from tests.models.tiny_configs import tiny_minimax_h3_condition_config as _tiny_condition_config
from tests.models.tiny_configs import tiny_minimax_h3_config as _tiny_config
from tests.ops.tol import EAGER_ATOL, EAGER_GRAD_ATOL, EAGER_GRAD_RTOL, EAGER_RTOL
from veomni.arguments.arguments_types import OpsImplementationConfig
from veomni.models.diffusers.minimax_h3.minimax_h3_core.minimax_h3_dit import (
    MiniMaxH3Attention,
    VeomniRMSNorm,
    _PackedBounds,
    patchify_video,
    unpatchify_video,
)
from veomni.models.diffusers.minimax_h3.minimax_h3_transformer.modeling_minimax_h3_transformer import (
    MiniMaxH3DiTModel,
)


_VEOMNI_RMS_NORM_FORWARD = VeomniRMSNorm.forward


def _torch_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def _sdpa_ops_config() -> OpsImplementationConfig:
    """Portable MiniMax H3 attention path. This family has no local eager forward."""
    ops = eager_ops_config()
    ops.attn_implementation = "sdpa"
    return ops


def _build_norm(size: int = 16):
    cfg = _tiny_config()
    cfg._set_ops_implementation(eager_ops_config())
    return VeomniRMSNorm(size, eps=1e-6, config=cfg)


def _build_model():
    # Keep the production latent channels/patch size: the public wrapper
    # unpacks 24-channel video and 32-dimensional audio tokens.
    cfg = _tiny_config(latents_dim=24, audio_latents_dim=32, patch_size=(1, 2, 2))
    cfg._set_ops_implementation(_sdpa_ops_config())
    return MiniMaxH3DiTModel(cfg)


def _minimax_h3_inputs(cond_rows: int) -> dict:
    video_rows = cond_rows + 4  # Two frames, each containing a 1x2 patch grid.
    audio_rows = 4  # Two channels, each containing two timesteps.
    seq_len = video_rows + audio_rows + 1
    return {
        "x": torch.randn(1, seq_len, 96, requires_grad=True),
        "audio_x": torch.randn(1, seq_len, 32, requires_grad=True),
        "img_position_ids": torch.arange(seq_len * 3).reshape(1, seq_len, 3),
        "unique_timesteps": torch.tensor([0.5]),
        "inverse_indices": torch.zeros(seq_len, dtype=torch.long),
        "update_mask": torch.arange(video_rows).remainder(2).float(),
        "token_tags": torch.tensor([0] * video_rows + [2] * audio_rows + [1]),
        "prompt_embeds": torch.randn(1, 16, requires_grad=True),
        "img_pos_info": {"position_ids": torch.arange(video_rows)},
        "audio_pos_info": {"position_ids": torch.arange(video_rows, video_rows + audio_rows)},
        "text_pos_info": {"position_ids": torch.tensor([seq_len - 1])},
        "img_pos_for_infer_output_info": {"position_ids": torch.arange(video_rows)},
        "packed_seq_params": {"cu_seqlens_q": torch.tensor([0, seq_len]), "max_seqlen_q": seq_len},
        "refiner_packed_seq_params": {"cu_seqlens_q": torch.tensor([0, 1]), "max_seqlen_q": 1},
    }


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_minimax_h3_patchify_matches_legacy_multiframe_layout():
    latents = torch.arange(2 * 24 * 3 * 16 * 12, dtype=torch.float32).reshape(2, 24, 3, 16, 12)
    legacy_rows = torch.einsum("nctrhpwq->nthwcrpq", latents.reshape(2, 24, 3, 1, 8, 2, 6, 2)).reshape(-1, 96)
    rows = patchify_video(latents)
    assert torch.equal(rows, legacy_rows)
    assert torch.equal(unpatchify_video(rows, 3, 16, 12), latents)


def test_minimax_h3_condition_builds_from_registered_class_without_assets():
    from veomni.models import MODELING_REGISTRY
    from veomni.models.diffusers.minimax_h3.minimax_h3_condition import modeling_minimax_h3_condition

    model_class = MODELING_REGISTRY["MiniMaxH3ConditionModel"]()
    model = model_class._from_config(_tiny_condition_config())

    assert type(model) is modeling_minimax_h3_condition.MiniMaxH3ConditionModel
    assert model.config.model_type == "MiniMaxH3ConditionModel"


@pytest.mark.parametrize(
    ("cond_rows", "skip_mask", "training", "weighted"),
    [(0, False, True, False), (1, True, True, True), (1, True, False, False)],
    ids=["masked-training", "conditioned-weighted-training", "conditioned-inference"],
)
def test_minimax_h3_public_forward_matches_token_reference(monkeypatch, cond_rows, skip_mask, training, weighted):
    """Check the wrapper against raw DiT tokens plus independent latent/loss math.

    The raw DiT is shared; this is a wrapper and norm integration reference,
    not an independent implementation of the entire MiniMax backbone.
    """
    torch.manual_seed(1)
    reference = _build_model()
    ours = _build_model()
    assert ours.dit.blocks[0].attn.veomni_attn.impl == "veomni_sdpa"
    ours.load_state_dict(reference.state_dict())
    inputs = _minimax_h3_inputs(cond_rows)
    ours_inputs = {
        key: value.detach().clone().requires_grad_(value.requires_grad) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }
    video_target = torch.randn(1, 24, 2, 2, 4) + 1
    audio_target = torch.randn(2, 32, 2) - 2
    public_kwargs = {
        "cond_rows": cond_rows,
        "skip_mask_out_condition": skip_mask,
        "video_latent_shape": (2, 1, 2),
        "audio_latent_shape": (2, 2),
    }
    if training:
        public_kwargs.update(training_target=video_target, training_target_audio=audio_target)
    if weighted:
        public_kwargs.update(
            scheduler_video=SimpleNamespace(num_train_timesteps=1000, training_weight=lambda ts: 1 + ts / 1000),
            scheduler_audio=SimpleNamespace(num_train_timesteps=100, training_weight=lambda ts: 2 + ts / 100),
            t_video=0.25,
            t_audio=0.6,
        )
    expected_predictions = []

    monkeypatch.setattr(VeomniRMSNorm, "forward", VeomniRMSNorm.forward)

    def call(model):
        VeomniRMSNorm.forward = _torch_rms_norm_forward if model is reference else _VEOMNI_RMS_NORM_FORWARD
        if model is reference:
            video_tokens, audio_tokens = model.dit(
                **dict(inputs, update_mask=None if skip_mask else inputs["update_mask"]),
                skip_mask_out_condition=skip_mask,
            )
            # Each frame has two flattened Cx2x2 patches. Fold reconstructs
            # the spatial grid independently of production unpatchify_video.
            patches = video_tokens[cond_rows:].reshape(2, 2, 96).transpose(1, 2)
            video = -F.fold(patches, output_size=(2, 4), kernel_size=2, stride=2).transpose(0, 1).unsqueeze(0)
            audio = -torch.stack([audio_tokens[:2].T, audio_tokens[2:].T])
            expected_predictions.extend([video, audio])
            if not training:
                return video, audio
            return (
                F.mse_loss(video, video_target) * (1.75 if weighted else 1),
                F.mse_loss(audio, audio_target) * (2.4 if weighted else 1),
            )
        output = model(**ours_inputs, **public_kwargs)
        assert len(output.predictions) == 2
        for actual, expected in zip(output.predictions, expected_predictions, strict=True):
            torch.testing.assert_close(actual, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)
        if not training:
            assert output.loss is None
            return tuple(output.predictions)
        assert set(output.loss) == {"mse_video", "mse_audio"}
        return output.loss["mse_video"], output.loss["mse_audio"]

    assert_outputs_and_grads_match(reference, ours, call)
    for key in ("x", "audio_x", "prompt_embeds"):
        assert inputs[key].grad is not None
        torch.testing.assert_close(ours_inputs[key].grad, inputs[key].grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def _tiny_attention():
    cfg = _tiny_config()
    cfg._set_ops_implementation(_sdpa_ops_config())
    return MiniMaxH3Attention(
        hidden_size=16, num_attention_heads=2, attention_head_dim=8, qk_norm_eps=1e-5, config=cfg
    )


def test_minimax_h3_packed_sdpa_matches_independent_segments():
    torch.manual_seed(0)
    attn = _tiny_attention()
    packed = torch.randn(6, 16)
    cu_seqlens = torch.tensor([0, 2, 6], dtype=torch.int32)
    out_packed = attn(packed, rope_cos=None, rope_sin=None, cu_seqlens=cu_seqlens, max_seqlen=4, valid_seqlen=6)
    out_a = attn(
        packed[:2],
        rope_cos=None,
        rope_sin=None,
        cu_seqlens=torch.tensor([0, 2], dtype=torch.int32),
        max_seqlen=2,
        valid_seqlen=2,
    )
    out_b = attn(
        packed[2:],
        rope_cos=None,
        rope_sin=None,
        cu_seqlens=torch.tensor([0, 4], dtype=torch.int32),
        max_seqlen=4,
        valid_seqlen=4,
    )
    torch.testing.assert_close(out_packed, torch.cat((out_a, out_b), dim=0), atol=EAGER_ATOL, rtol=EAGER_RTOL)


def test_minimax_h3_sdpa_packed_uses_host_slices_not_varlen_kwargs(monkeypatch):
    from veomni.models.diffusers.minimax_h3.minimax_h3_core import minimax_h3_dit

    attn = _tiny_attention()
    captured: dict = {}
    orig = minimax_h3_dit._sdpa_varlen_attention

    def record(q, k, v, cu_seqlens, softmax_scale, compatibility_mode=False):
        captured["cu_seqlens"] = cu_seqlens
        captured["compatibility_mode"] = compatibility_mode
        return orig(q, k, v, cu_seqlens, softmax_scale, compatibility_mode)

    monkeypatch.setattr(minimax_h3_dit, "_sdpa_varlen_attention", record)

    def boom(*args, **kwargs):
        raise AssertionError("SDPA packed must not dispatch through veomni_attn")

    attn.veomni_attn = boom
    hidden = torch.randn(6, 16)
    attn(
        hidden,
        rope_cos=None,
        rope_sin=None,
        cu_seqlens=torch.tensor([0, 2, 6], dtype=torch.int32),
        max_seqlen=4,
        valid_seqlen=6,
    )
    assert captured["cu_seqlens"].tolist() == [0, 2, 6]
    assert captured["compatibility_mode"] is False


def test_minimax_h3_flash2_bind_defers_until_packed_bounds():
    ops = eager_ops_config()
    ops.attn_implementation = "flash_attention_2"
    cfg = _tiny_config()
    cfg._set_ops_implementation(ops)
    attn = MiniMaxH3Attention(
        hidden_size=16, num_attention_heads=2, attention_head_dim=8, qk_norm_eps=1e-5, config=cfg
    )
    assert attn.veomni_attn.impl == "veomni_sdpa"
    assert attn.veomni_rope.op == "rope"
    assert attn.veomni_rope.variant == "partial"

    captured: dict = {}

    def record(_module, query, _key, _value, attention_mask=None, **kwargs):
        captured["attention_mask"] = attention_mask
        captured.update(kwargs)
        return query.transpose(1, 2), None

    attn.veomni_attn = record
    attn.config._attn_implementation = "veomni_flash_attention_2"
    hidden = torch.randn(6, 16)
    attn(
        hidden,
        rope_cos=None,
        rope_sin=None,
        cu_seqlens=_PackedBounds(torch.tensor([0, 2, 6], dtype=torch.int32), (0, 2, 6)),
        max_seqlen=4,
        valid_seqlen=6,
    )
    assert captured["attention_mask"] is None
    assert captured["max_length_q"] == 4
    assert captured["max_length_k"] == 4
    assert captured["cu_seq_lens_q"].tolist() == [0, 2, 6]
    assert captured["cu_seq_lens_k"].tolist() == [0, 2, 6]


def _sdpa_backed_flash_handle(calls: list):
    """Stand-in for a flash handle: records each call and computes it with unmasked SDPA."""

    def record(_module, query, key, value, attention_mask=None, **kwargs):
        calls.append({"length": query.shape[-2], "attention_mask": attention_mask, **kwargs})
        out = F.scaled_dot_product_attention(query, key, value, scale=kwargs["scaling"])
        return out.transpose(1, 2), None

    return record


@pytest.mark.parametrize("impl", ["veomni_flash_attention_2", "veomni_sage_attention"])
def test_minimax_h3_single_sample_runs_configured_handle_per_segment(impl: str):
    """Single-sample and Ulysses attention call the configured handle per segment, with no mask or varlen metadata."""
    torch.manual_seed(0)
    attn = _tiny_attention()
    hidden = torch.randn(6, 16)
    kwargs = dict(rope_cos=None, rope_sin=None, cu_seqlens=(0, 2, 6), max_seqlen=4, valid_seqlen=6)
    reference = attn(hidden, **kwargs)

    calls: list = []
    attn.veomni_attn = _sdpa_backed_flash_handle(calls)
    attn.config._attn_implementation = impl
    out = attn(hidden, **kwargs)

    assert [call["length"] for call in calls] == [2, 4]
    assert all(call["attention_mask"] is None and "cu_seq_lens_q" not in call for call in calls)
    torch.testing.assert_close(out, reference, atol=EAGER_ATOL, rtol=EAGER_RTOL)


def test_minimax_h3_packed_flash_zeroes_uncovered_rows():
    """Rows past ``valid_seqlen`` (Ulysses padding) must be zero, not uninitialized memory."""
    attn = _tiny_attention()
    attn.veomni_attn = _sdpa_backed_flash_handle([])
    attn.config._attn_implementation = "veomni_flash_attention_2"
    q, k, v = torch.randn(3, 6, 2, 8).unbind(0)
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)  # Fills uninitialized float memory with NaN.
    try:
        out = attn._run_packed_attention(
            q, k, v, cu_seqlens=torch.tensor([0, 4], dtype=torch.int32), max_seqlen=4, valid_seqlen=4
        )
    finally:
        torch.use_deterministic_algorithms(previous)
    assert torch.equal(out[4:], torch.zeros_like(out[4:]))


def test_minimax_h3_video_vae_attention_uses_partial_rope():
    from veomni.models.diffusers.minimax_h3.minimax_h3_core.minimax_h3_video_vae import Attention

    cfg = _tiny_config()
    cfg._set_ops_implementation(_sdpa_ops_config())
    attn = Attention(heads=2, dim_head=8, qk_norm_type=None, config=cfg)
    assert attn.veomni_rope.op == "rope"
    assert attn.veomni_rope.variant == "partial"

    torch.manual_seed(0)
    hidden = torch.randn(2, 4, 16)
    cos = torch.randn(2, 4, 6)
    sin = torch.randn(2, 4, 6)
    captured: dict = {}
    orig = attn.veomni_rope

    def record(query, key, rope_cos, rope_sin, unsqueeze_dim=1):
        captured["unsqueeze_dim"] = unsqueeze_dim
        captured["q_shape"] = tuple(query.shape)
        captured["cos_shape"] = tuple(rope_cos.shape)
        return orig(query, key, rope_cos, rope_sin, unsqueeze_dim=unsqueeze_dim)

    attn.veomni_rope = record
    out = attn(hidden, rotary_pos_emb=(cos, sin))
    assert out.shape == hidden.shape
    assert captured["unsqueeze_dim"] == 2
    assert captured["q_shape"] == (2, 4, 2, 8)
    assert captured["cos_shape"] == (2, 4, 6)


def test_minimax_h3_pipeline_constructs_without_weights():
    from veomni.models.diffusers.minimax_h3.inference import MiniMaxH3Pipeline

    pipe = MiniMaxH3Pipeline(device="cpu")
    assert pipe.dit is None
    assert pipe.units
    assert callable(pipe.model_fn)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("replace_all", [False, True], ids=["sparse", "full"])
def test_minimax_h3_pipeline_applies_cross_device_ops_before_config_validation(tmp_path, monkeypatch, replace_all):
    """Validate the final selections while preserving file < local kwargs < pipeline priority."""
    from veomni.arguments import OpsImplementationConfig
    from veomni.models.diffusers.minimax_h3 import inference

    monkeypatch.setattr("veomni.utils.device.IS_NPU_AVAILABLE", False)
    monkeypatch.setattr("veomni.utils.import_utils.is_torch_mlu_available", lambda: False)
    source_ops = {"rms_norm_implementation": "liger_kernel"}
    condition_path = tmp_path / "condition"
    transformer_path = tmp_path / "transformer"
    _tiny_condition_config(ops_implementation=source_ops).save_pretrained(condition_path)
    _tiny_config(ops_implementation=source_ops).save_pretrained(transformer_path)

    loaded_configs = []

    def load_condition(config):
        loaded_configs.append(config)
        return SimpleNamespace(
            _text_encoder=None,
            _video_vae=None,
            _audio_vae=None,
            _tokenizer=None,
            _processor=None,
            _scheduler_video=None,
            _scheduler_audio=None,
            eval=lambda: None,
        )

    class ConfigsLoaded(Exception):
        pass

    def load_transformer(config, **kwargs):
        loaded_configs.append(config)
        raise ConfigsLoaded

    monkeypatch.setattr(inference.MiniMaxH3ConditionModel, "_from_config", load_condition)
    monkeypatch.setattr(inference.MiniMaxH3DiTModel, "_from_config", load_transformer)
    monkeypatch.setattr("veomni.utils.device.IS_NPU_AVAILABLE", True)
    if hasattr(torch, "npu"):
        monkeypatch.setattr(torch.npu, "empty_cache", lambda: None)

    load_kwargs = dict(
        device="cpu",
        condition_model_path=str(condition_path),
        transformer_config_path=str(transformer_path),
        condition_model_cfg={
            "attn_implementation": "eager",
            "ops_implementation": {"rotary_pos_emb_implementation": "eager"},
        },
        transformer_config_kwargs={
            "attn_implementation": "eager",
            "ops_implementation": {"rotary_pos_emb_implementation": "eager"},
        },
    )
    with pytest.raises(ValueError, match="rms_norm_implementation='liger_kernel'"):
        inference.MiniMaxH3Pipeline.from_pretrained(**load_kwargs)
    assert loaded_configs == []

    runtime_ops = {"rms_norm_implementation": "torch_npu", "attn_implementation": "sdpa"}
    if replace_all:
        runtime_ops = OpsImplementationConfig(**runtime_ops)
    with pytest.raises(ConfigsLoaded):
        inference.MiniMaxH3Pipeline.from_pretrained(**load_kwargs, ops_implementation=runtime_ops)
    assert len(loaded_configs) == 2
    assert all(config.ops_config.rms_norm_implementation == "torch_npu" for config in loaded_configs)
    assert all(config.ops_config.attn_implementation == "veomni_sdpa" for config in loaded_configs)
    if replace_all:
        assert all("rotary_pos_emb_implementation" not in config.ops_implementation for config in loaded_configs)
    else:
        assert all(config.ops_config.rotary_pos_emb_implementation == "eager" for config in loaded_configs)


def test_minimax_h3_rms_norm_matches_official():
    torch.manual_seed(0)
    official = nn.RMSNorm(16, eps=1e-6)
    ours = _build_norm()
    ours.load_state_dict(official.state_dict())
    hidden = torch.randn(2, 8, 16)

    def call(model):
        return model(hidden)

    assert_outputs_and_grads_match(official, ours, call)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_minimax_native_text_encoder_adapts_qwen_config(monkeypatch):
    from transformers import Qwen3VLConfig

    from veomni.models import VeOmniPretrainedConfig
    from veomni.models.diffusers.minimax_h3.minimax_h3_core import minimax_h3_text_encoder as modeling

    def tiny_config(**kwargs):
        return Qwen3VLConfig(
            text_config={
                "vocab_size": 32,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [1, 1, 2]},
            },
            vision_config={
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "out_hidden_size": 16,
                "patch_size": 2,
                "temporal_patch_size": 1,
                "spatial_merge_size": 1,
                "num_position_embeddings": 4,
                "deepstack_visual_indexes": [],
            },
        )

    monkeypatch.setattr(modeling, "Qwen3VLConfig", tiny_config)
    parent = _tiny_condition_config(ops_implementation={"attn_implementation": "sdpa"})
    encoder = modeling.MiniMaxH3TextEncoder(num_retained_layers=1, config=parent)
    assert isinstance(encoder.config, VeOmniPretrainedConfig)
    assert encoder.config.text_config.ops_config.attn_implementation == "veomni_sdpa"
    assert encoder.config.vision_config.ops_config.attn_implementation == "veomni_sdpa"
    output = encoder.model(input_ids=torch.tensor([[1, 2, 3]]), use_cache=False)
    assert output.last_hidden_state.shape == (1, 3, 16)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_minimax_h3_fp32_linear_stays_fp32_after_bfloat16_conversion():
    """A dtype conversion preserves the original FP32 parameters and gradients."""
    from veomni.models.diffusers.minimax_h3.minimax_h3_core.minimax_h3_dit import MiniMaxH3FP32Linear

    linear = MiniMaxH3FP32Linear(4, 4)
    with torch.no_grad():
        linear.weight.fill_(1.0 + 2**-12)
        linear.bias.fill_(-1.0 - 2**-12)
    weight, bias = linear.weight.detach().clone(), linear.bias.detach().clone()
    assert not torch.equal(weight.to(torch.bfloat16).float(), weight)
    linear(torch.full((2, 4), 1.0 + 2**-12)).sum().backward()
    weight_grad = linear.weight.grad.clone()

    linear.to(dtype=torch.bfloat16)
    linear.bfloat16()
    assert linear.weight.dtype == torch.float32 and linear.bias.dtype == torch.float32
    torch.testing.assert_close(linear.weight, weight, rtol=0, atol=0)
    torch.testing.assert_close(linear.bias, bias, rtol=0, atol=0)
    torch.testing.assert_close(linear.weight.grad, weight_grad, rtol=0, atol=0)

    inputs = torch.randn(2, 4, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = linear(inputs)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, torch.nn.functional.linear(inputs.float(), weight, bias), rtol=0, atol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
def test_minimax_h3_fp32_linear_accelerator_autocast():
    from veomni.models.diffusers.minimax_h3.minimax_h3_core.minimax_h3_dit import MiniMaxH3FP32Linear
    from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE, get_device_type, get_torch_device

    device_api = get_torch_device()
    if not (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE) or not device_api.is_available():
        pytest.skip("An accessible CUDA GPU or NPU is required")
    device_api.set_device(0)
    device = torch.device(get_device_type())
    linear = MiniMaxH3FP32Linear(4, 3).to(device)
    with torch.no_grad():
        linear.weight.fill_(1.0 + 2**-12)
        linear.bias.fill_(-1.0 - 2**-12)
    weight = linear.weight.detach().clone()
    bias = linear.bias.detach().clone()
    inputs = torch.randn(2, 4, dtype=torch.bfloat16, device=device, requires_grad=True)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        output = linear(inputs)
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, torch.nn.functional.linear(inputs.float(), weight, bias), rtol=0, atol=0)
    torch.testing.assert_close(linear.weight, weight, rtol=0, atol=0)
    torch.testing.assert_close(linear.bias, bias, rtol=0, atol=0)
    output.square().mean().backward()
    assert linear.weight.grad is not None and torch.isfinite(linear.weight.grad).all()
    assert linear.bias.grad is not None and torch.isfinite(linear.bias.grad).all()


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("audio_enabled", [True, False])
def test_minimax_h3_save_auto_dtype_preserves_mixed_precision(tmp_path, audio_enabled):
    config = _tiny_config(audio_enabled=audio_enabled, num_pdd_heads=0 if audio_enabled else 2)
    config._set_ops_implementation(eager_ops_config())
    model = MiniMaxH3DiTModel(config).bfloat16()
    with torch.no_grad():
        model.dit.video_patch_proj.weight.fill_(1.0 + 2**-12)
    original = model.state_dict()
    model.save_pretrained(tmp_path)

    assert model.dtype == torch.bfloat16
    assert json.loads((tmp_path / "config.json").read_text())["dtype"] == "bfloat16"
    restored = MiniMaxH3DiTModel.from_pretrained(tmp_path, dtype="auto")
    assert restored.dtype == torch.bfloat16
    assert restored.dit.condition_proj.weight.dtype == torch.bfloat16
    assert restored.dit.video_patch_proj.weight.dtype == torch.float32
    for name, actual in restored.state_dict().items():
        torch.testing.assert_close(actual, original[name], rtol=0, atol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("audio_enabled", [True, False])
def test_minimax_h3_checkpoint_matches_cpu_and_meta_init(tmp_path, audio_enabled):
    from safetensors.torch import save_file

    from veomni.models.checkpoint.weights import init_empty_weights, load_model_weights

    config = _tiny_config(audio_enabled=audio_enabled, num_pdd_heads=0 if audio_enabled else 2)
    config._set_ops_implementation(eager_ops_config())
    # Match the released checkpoints, which store keys without the HF wrapper prefix.
    state = MiniMaxH3DiTModel._from_config(config, dtype=torch.bfloat16).dit.state_dict()
    for tensor in state.values():
        if tensor.dtype == torch.float32:
            tensor.fill_(1.0 + 2**-12)
    save_file(state, tmp_path / "model.safetensors")

    regular = MiniMaxH3DiTModel._from_config(config, dtype=torch.bfloat16)
    with init_empty_weights():
        empty = MiniMaxH3DiTModel._from_config(config, dtype=torch.bfloat16)
    assert all(parameter.is_meta for parameter in empty.parameters())
    for model in (regular, empty):
        load_model_weights(model, str(tmp_path), init_device="cpu")
        torch.testing.assert_close(model.dit.state_dict(), state, rtol=0, atol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_minimax_h3_backbone_dtype_with_lora():
    from veomni.lora import VeOmniLoraConfig, VeOmniLoraModel

    model = VeOmniLoraModel(
        _build_model().bfloat16(), VeOmniLoraConfig(r=4, lora_alpha=8, target_modules=["condition_proj"])
    )
    assert model.dtype == torch.bfloat16
    assert model.get_base_model().dit.video_patch_proj.weight.dtype == torch.float32
    model.float()
    assert model.dtype == torch.float32


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_minimax_h3_fp32_linear_supports_meta_forward():
    from veomni.models.diffusers.minimax_h3.minimax_h3_core.minimax_h3_dit import MiniMaxH3FP32Linear

    linear = MiniMaxH3FP32Linear(4, 3, device="meta")
    output = linear(torch.empty(2, 4, dtype=torch.bfloat16, device="meta"))
    assert output.is_meta and output.shape == (2, 3) and output.dtype == torch.float32
