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

"""Strict checkpoint and upstream numerical contracts for Qwen-Image 2.1."""

from __future__ import annotations

import json
from math import prod

import diffusers
import pytest
import torch
import torch.nn.functional as F

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import assert_outputs_and_grads_match
from tests.models.tiny_configs import tiny_qwen_image21_config
from veomni.arguments.arguments_types import OpsImplementationConfig
from veomni.distributed.async_offload import apply_async_activation_offload
from veomni.models import save_model_weights
from veomni.models.diffusers.qwen_image21.qwen_image21_transformer.modeling_qwen_image21_transformer import (
    QwenImage21Rope,
    QwenImage21Transformer2DModel,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
OfficialTransformer = getattr(diffusers, "QwenImage21Transformer2DModel", None)
requires_upstream = pytest.mark.skipif(
    OfficialTransformer is None, reason="Optional Diffusers 0.41 reference comparison"
)


@pytest.fixture(autouse=True)
def cpu_diffusers_normalization(monkeypatch):
    # Package availability must not select NPU RMSNorm for CPU references.
    monkeypatch.setattr("diffusers.models.normalization.is_torch_npu_available", lambda: False, raising=False)


def tiny_config(attention="sdpa"):
    config = tiny_qwen_image21_config()
    config._set_ops_implementation(tiny_ops(attention))
    return config


def tiny_ops(attention="sdpa"):
    return OpsImplementationConfig(
        attn_implementation=attention,
        rms_norm_implementation="eager",
        rotary_pos_emb_implementation="eager",
    )


def sample_inputs(edit=False, requires_grad=True):
    """Non-square target and two adjacent reference-image spans exercise RoPE and masks."""
    if edit:
        # The adjacent three image slots represent TWO distinct reference images.
        # Collapsing them into one image run produces the wrong causal attention.
        shapes = [(1, 2, 2), (1, 2, 4), (1, 2, 4)]
        prompt_mask = [False, True, True, True, False, False]
    else:
        shapes = [(1, 2, 4)]
        prompt_mask = [False, False, False]
    text_length = len(prompt_mask)
    target_slots = prod(shapes[-1]) // 4
    return {
        "hidden_states": torch.randn(1, sum(prod(shape) for shape in shapes), 8, requires_grad=requires_grad),
        "encoder_hidden_states": torch.randn(1, text_length, 16, requires_grad=requires_grad),
        "encoder_hidden_states_mask": torch.tensor([[True] * (text_length - 1) + [False]]),
        "timestep": torch.tensor([0.37]),
        "img_shapes": [shapes],
        "img_mask": torch.tensor([prompt_mask + [True] * target_slots]),
    }


def clone_sample(sample):
    return {
        key: value.detach().clone().requires_grad_(value.requires_grad) if torch.is_tensor(value) else value
        for key, value in sample.items()
    }


@pytest.mark.parametrize("attention", ["eager", "sdpa", "veomni_sdpa"])
@pytest.mark.parametrize("edit", [False, True], ids=["text-to-image", "two-reference-edit"])
@pytest.mark.parametrize("training", [False, True], ids=["prediction", "supervised"])
@requires_upstream
def test_upstream_predictions_input_and_parameter_gradients(attention, edit, training):
    torch.manual_seed(41)
    config = tiny_config(attention)
    official = OfficialTransformer(**config.to_diffuser_dict())
    ours = QwenImage21Transformer2DModel(config)
    original_state, candidate_state = official.state_dict(), ours.state_dict()
    assert original_state.keys() == candidate_state.keys()
    assert {key: tensor.shape for key, tensor in original_state.items()} == {
        key: tensor.shape for key, tensor in candidate_state.items()
    }
    incompatible = ours.load_state_dict(original_state, strict=True)
    assert not incompatible.missing_keys and not incompatible.unexpected_keys
    original_inputs = sample_inputs(edit)
    candidate_inputs = clone_sample(original_inputs)
    target_length = prod(original_inputs["img_shapes"][0][-1])
    target = torch.randn(1, target_length, 8)
    expected_prediction = None

    def call(model):
        nonlocal expected_prediction
        if model is official:
            # Upstream returns the joint sequence; the training adapter supervises
            # only the target image at its tail, excluding both reference images.
            expected_prediction = model(**original_inputs, return_dict=False)[0][:, -target_length:]
            return F.mse_loss(expected_prediction, target) if training else expected_prediction
        if training:
            output = model(
                **{key: [value] for key, value in candidate_inputs.items()},
                training_target=[target],
            )
            assert set(output.loss) == {"mse_loss"}
            assert len(output.predictions) == 1
            torch.testing.assert_close(output.predictions[0], expected_prediction, atol=2e-6, rtol=1e-5)
            return output.loss["mse_loss"]
        return model(**candidate_inputs, return_dict=False)[0]

    assert_outputs_and_grads_match(official, ours, call, atol=2e-6, rtol=1e-5, grad_atol=3e-6, grad_rtol=2e-5)
    for key in ("hidden_states", "encoder_hidden_states"):
        assert original_inputs[key].grad is not None
        torch.testing.assert_close(candidate_inputs[key].grad, original_inputs[key].grad, atol=3e-6, rtol=2e-5)
    # The last prompt token is padding and cannot affect the target prediction.
    assert torch.count_nonzero(candidate_inputs["encoder_hidden_states"].grad[:, -1]) == 0


def test_ragged_batch_averages_target_losses_and_gradients():
    torch.manual_seed(9)
    model = QwenImage21Transformer2DModel(tiny_config())
    samples = [sample_inputs(False), sample_inputs(True)]
    targets = [torch.randn(1, prod(sample["img_shapes"][0][-1]), 8) for sample in samples]
    reference = QwenImage21Transformer2DModel(tiny_config())
    reference.load_state_dict(model.state_dict(), strict=True)
    batch = {key: [sample[key] for sample in samples] for key in samples[0]}
    actual = model(**batch, training_target=targets)
    expected = torch.stack(
        [F.mse_loss(reference(**sample, return_dict=False)[0], target) for sample, target in zip(samples, targets)]
    ).mean()
    torch.testing.assert_close(actual.loss["mse_loss"], expected)
    actual.loss["mse_loss"].backward()
    expected.backward()
    for (name, parameter), (reference_name, reference_parameter) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == reference_name
        if reference_parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, reference_parameter.grad, msg=name)


@pytest.mark.parametrize(
    "save_options, load_options",
    [
        ({"max_shard_size": "8KB"}, {}),
        ({"variant": "ema"}, {"variant": "ema"}),
        ({"safe_serialization": False}, {"use_safetensors": False}),
        ({"variant": "ema", "max_shard_size": "8KB"}, {"variant": "ema"}),
        ({"safe_serialization": False, "max_shard_size": "8KB"}, {"use_safetensors": False}),
    ],
    ids=["sharded", "variant", "legacy-bin", "sharded-variant", "sharded-bin"],
)
def test_checkpoint_roundtrip_preserves_upstream_names_and_attention(tmp_path, save_options, load_options):
    torch.manual_seed(7)
    config = tiny_config()
    model = QwenImage21Transformer2DModel(config).eval()
    model.save_pretrained(tmp_path, **save_options)
    reloaded = QwenImage21Transformer2DModel.from_pretrained(tmp_path, ops_implementation=tiny_ops(), **load_options)
    assert reloaded.config.model_type == "QwenImage21Transformer2DModel"
    assert reloaded.config.condition_model_type == "QwenImage21ConditionModel"
    torch.testing.assert_close(reloaded.state_dict(), model.state_dict(), atol=0, rtol=0)
    if OfficialTransformer is not None:
        official = OfficialTransformer.from_pretrained(tmp_path, **load_options)
        torch.testing.assert_close(official.state_dict(), model.state_dict(), atol=0, rtol=0)
    sample = sample_inputs(True, requires_grad=False)
    with torch.no_grad():
        expected = model(**sample, return_dict=False)[0]
        actual = reloaded(**sample, return_dict=False)[0]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    cast = QwenImage21Transformer2DModel.from_pretrained(tmp_path, dtype=torch.bfloat16, **load_options)
    for name, param in cast.named_parameters():
        torch.testing.assert_close(param, model.get_parameter(name).to(torch.bfloat16), atol=0, rtol=0)
    bf16_dir = tmp_path / "bf16"
    cast.save_pretrained(bf16_dir, **save_options)
    automatic = QwenImage21Transformer2DModel.from_pretrained(bf16_dir, dtype="auto", **load_options)
    torch.testing.assert_close(automatic.state_dict(), cast.state_dict(), atol=0, rtol=0)


def test_all_checkpoint_config_inputs_validate_patch_size(tmp_path):
    model = QwenImage21Transformer2DModel(tiny_config())
    model.save_pretrained(tmp_path)
    for config in (None, model.config.to_dict(), model.config):
        with pytest.raises(ValueError, match="patch_size must be 1"):
            QwenImage21Transformer2DModel.from_pretrained(tmp_path, config=config, patch_size=2)
    assert model.config.patch_size == 1


def test_rope_checks_signed_bounds_before_lookup():
    rope = QwenImage21Rope((2, 2, 2))
    cpu = torch.device("cpu")
    frequencies = rope([(1, 2048, 2)], [True] * 4096, cpu)
    torch.testing.assert_close(frequencies[0, 1], rope.frequencies[1][-1024, 0])
    with pytest.raises(ValueError, match="RoPE"):
        rope([(1, 2050, 2)], [True] * 4100, cpu)
    frequencies = rope([(1, 2, 2)], [False] * 8191 + [True] * 4, cpu)
    torch.testing.assert_close(frequencies[-1, 0], rope.frequencies[0][8191, 0])
    with pytest.raises(ValueError, match="RoPE"):
        rope([(1, 2, 2)], [False] * 8192 + [True] * 4, cpu)


def test_async_offload_preserves_block_recomputation_and_gradients():
    torch.manual_seed(42)
    reference = QwenImage21Transformer2DModel(tiny_config()).train()
    model = QwenImage21Transformer2DModel(tiny_config()).train()
    model.load_state_dict(reference.state_dict())
    sample = sample_inputs(requires_grad=False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    apply_async_activation_offload(model, [])
    calls = []
    with model.transformer_blocks[0].attn.register_forward_pre_hook(lambda *_: calls.append(1)):
        prediction = model(**sample).sample
        assert len(calls) == 1
        prediction.square().mean().backward()
        assert len(calls) == 2
    expected = reference(**sample).sample
    expected.square().mean().backward()
    torch.testing.assert_close(prediction, expected)
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, reference.get_parameter(name).grad)


def test_masked_first_prompt_query_has_finite_native_gradients():
    torch.manual_seed(11)
    model = QwenImage21Transformer2DModel(tiny_config("eager"))
    sample = sample_inputs()
    sample["encoder_hidden_states_mask"][:, 0] = False
    prediction = model(**sample).sample
    assert torch.isfinite(prediction).all()
    prediction.square().mean().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    for key in ("hidden_states", "encoder_hidden_states"):
        assert sample[key].grad is not None and torch.isfinite(sample[key].grad).all(), key


@pytest.mark.parametrize("shard_size", [8_192, 5_000_000_000], ids=["sharded", "single-file"])
@pytest.mark.parametrize("safe_serialization", [True, False], ids=["safetensors", "pytorch-bin"])
def test_trainer_export_converts_to_diffusers(tmp_path, shard_size, safe_serialization):
    model = QwenImage21Transformer2DModel(tiny_config()).to(torch.bfloat16)
    export_dir = tmp_path / "hf_export"
    save_model_weights(
        str(export_dir),
        model.state_dict(),
        shard_size=shard_size,
        safe_serialization=safe_serialization,
        model_assets=[model.config],
    )
    loaded = QwenImage21Transformer2DModel.from_pretrained(export_dir, dtype="auto", attn_implementation="sdpa")
    component_dir = tmp_path / "transformer"
    loaded.save_pretrained(component_dir)
    # Released Diffusers configs omit VeOmni's ops selections.
    config_file = component_dir / "config.json"
    config = json.loads(config_file.read_text())
    config.pop("ops_implementation")
    config_file.write_text(json.dumps(config))
    native = QwenImage21Transformer2DModel.from_pretrained(component_dir, dtype="auto")
    torch.testing.assert_close(native.state_dict(), model.state_dict(), atol=0, rtol=0)
    if OfficialTransformer is not None:
        official = OfficialTransformer.from_pretrained(component_dir, torch_dtype=torch.bfloat16)
        torch.testing.assert_close(official.state_dict(), model.state_dict(), atol=0, rtol=0)


@requires_upstream
def test_masked_first_prompt_query_has_finite_upstream_gradients():
    torch.manual_seed(11)
    config = tiny_config("eager")
    official = OfficialTransformer(**config.to_diffuser_dict())
    ours = QwenImage21Transformer2DModel(config)
    ours.load_state_dict(official.state_dict(), strict=True)
    sample = sample_inputs(False, requires_grad=False)
    # The first causal text query has no valid keys. Its zero attention row
    # must remain finite in backward, not just be patched after softmax.
    sample["encoder_hidden_states_mask"][:, 0] = False

    def call(model):
        return model(**sample, return_dict=False)[0][:, -8:]

    assert_outputs_and_grads_match(official, ours, call, atol=2e-6, rtol=1e-5, grad_atol=3e-6, grad_rtol=2e-5)
    assert all(torch.isfinite(parameter.grad).all() for parameter in ours.parameters() if parameter.grad is not None)
