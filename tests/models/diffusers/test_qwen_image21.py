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


def tiny_config(attention="veomni_sdpa"):
    config = tiny_qwen_image21_config()
    # An explicit HF override preserves raw "sdpa" instead of normalizing it to "veomni_sdpa".
    config._apply_ops_overrides(ops_implementation=tiny_ops(), attn_implementation=attention)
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


@pytest.mark.parametrize(
    "attention, causal_condition",
    [("eager", True), ("sdpa", True), ("veomni_sdpa", True), ("veomni_sdpa", False)],
)
@pytest.mark.parametrize("edit", [False, True], ids=["text-to-image", "two-reference-edit"])
@pytest.mark.parametrize("training", [False, True], ids=["prediction", "supervised"])
@requires_upstream
def test_upstream_predictions_input_and_parameter_gradients(attention, causal_condition, edit, training):
    torch.manual_seed(41)
    config = tiny_config(attention)
    config.causal_condition = causal_condition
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


@pytest.mark.parametrize("attention", ["sdpa", "veomni_sdpa"])
def test_attention_dispatch_and_diffusers_reference(attention):
    # Diffusers 0.41.0 CPU FP32, using the same sorted weight fill and the final eight output tokens.
    model = QwenImage21Transformer2DModel(tiny_config(attention)).eval()
    assert model.transformer_blocks[0].attn.attention.impl == attention
    torch.manual_seed(21)
    with torch.no_grad():
        for _, parameter in sorted(model.named_parameters()):
            parameter.uniform_(-0.25, 0.25)
    sample = sample_inputs(edit=True)
    prediction = model(**sample).sample
    expected = torch.tensor(
        [
            [-0.22214869, -0.60401976, -0.12422271, -0.55846083, -0.12554252, 0.96973097, -1.2232115, 0.067278504],
            [0.17101926, -1.4544606, -2.099124, -2.5931978, 0.64392233, -0.26236635, 0.10028875, -0.97516304],
            [1.0327895, -1.8657262, -1.3543348, -1.5111932, -0.690588, 0.52092385, 0.30714571, -0.642492],
            [-0.043953121, -0.4677707, 0.57903916, 1.49543, -1.1769158, -0.40506399, 1.0069174, 0.67039347],
            [-0.5295307, 0.74581796, -0.37250119, 0.96786815, -0.08853814, 1.0137506, 1.7407414, 0.58508432],
            [-0.40632015, -0.59577143, 0.99996936, -0.71453488, 2.1749139, 1.8752515, -0.50554985, 0.56063497],
            [-1.0424423, -0.96536881, 2.1223938, 0.0052807331, -0.67268556, -0.95082819, 0.14930117, -0.23537111],
            [0.4400188, -0.2994625, 1.3869334, -0.45827383, -0.14331269, -0.27763301, -2.6131072, 0.06315209],
        ]
    )
    torch.testing.assert_close(prediction[0], expected, atol=2e-6, rtol=1e-5)
    prediction.square().mean().backward()
    for actual, reference in (
        (
            model.transformer_blocks[0].attn.to_q.weight.grad[0, :6],
            [0.00011102558, -0.00017308215, -4.8009915e-05, -0.00017492013, -0.00025110843, -9.2776672e-06],
        ),
        (
            sample["hidden_states"].grad[0, -1, :6],
            [-0.015226113, 0.013511425, 0.02729157, -0.047289081, 0.00069150701, -0.0027753357],
        ),
        (
            sample["encoder_hidden_states"].grad[0, 0, :6],
            [-0.00077565212, 1.1906144e-05, -0.0026364303, 0.0046568275, 0.0034051191, 0.0025869336],
        ),
    ):
        torch.testing.assert_close(actual, torch.tensor(reference), atol=3e-7, rtol=2e-5)


def test_tensor_batch_loss_weights():
    model = QwenImage21Transformer2DModel(tiny_config())
    sample = sample_inputs(requires_grad=False)
    batch = {key: torch.cat([value, value]) if torch.is_tensor(value) else value * 2 for key, value in sample.items()}
    with torch.no_grad():
        prediction = model(**batch).sample
        target = prediction - torch.tensor([1.0, 3.0]).view(2, 1, 1)
    weights = torch.tensor([[1.0], [3.0]])
    output = model(**batch, training_target=target, loss_weight=weights)
    torch.testing.assert_close(output.loss["mse_loss"], torch.tensor(14.0))
    with pytest.raises(ValueError, match="one value per sample"):
        model(**batch, training_target=target, loss_weight=weights.T)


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
    layouts = []

    def record_layout(module, args):
        _, rotary, segments = args
        layouts.append((rotary, segments[0][-1]))

    with model.transformer_blocks[0].attn.register_forward_pre_hook(record_layout):
        prediction = model(**sample).sample
        assert len(layouts) == 1
        prediction.square().mean().backward()
        assert len(layouts) == 2
        assert layouts[0][0] is layouts[1][0]
        assert layouts[0][1] is layouts[1][1]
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
    source = tmp_path / "diffusers"
    original = QwenImage21Transformer2DModel(tiny_config()).to(torch.bfloat16)
    original.save_pretrained(source, max_shard_size=shard_size)
    model, _ = QwenImage21Transformer2DModel.from_pretrained(source, dtype="auto", output_loading_info=True)
    assert not hasattr(model.config, "transformers_weights")
    export_dir = tmp_path / "hf_export"
    save_model_weights(
        str(export_dir),
        model.state_dict(),
        shard_size=shard_size,
        safe_serialization=safe_serialization,
        model_assets=[model.config],
    )
    assert "transformers_weights" not in json.loads((export_dir / "config.json").read_text())
    # Older configs can contain a Diffusers filename that would override HF discovery.
    model.config.transformers_weights = "diffusion_pytorch_model.safetensors"
    assert "transformers_weights" not in model.config.to_dict()
    reused = QwenImage21Transformer2DModel.from_pretrained(export_dir, config=model.config, dtype="auto")
    assert model.config.transformers_weights == "diffusion_pytorch_model.safetensors"
    torch.testing.assert_close(reused.state_dict(), original.state_dict(), atol=0, rtol=0)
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
