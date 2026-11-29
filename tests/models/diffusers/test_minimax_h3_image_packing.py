"""CPU equivalence checks for packed H3-Image training."""

import copy
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import DefaultDeviceType

from scripts.ci.accelerator.launch_plan import LaunchSpec
from scripts.ci.accelerator.pytest_plugin import validate_launch
from tests.models.compare import eager_ops_config
from tests.models.tiny_configs import tiny_minimax_h3_config
from tests.tools.launch_utils import spawn_with_rendezvous
from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state, use_parallel_state
from veomni.models.diffusers.minimax_h3.minimax_h3_transformer.modeling_minimax_h3_transformer import (
    MiniMaxH3DiTModel,
)
from veomni.models.diffusers.minimax_h3_image.layout import pack_image_samples
from veomni.models.diffusers.minimax_h3_image.minimax_h3_image_condition.configuration_minimax_h3_image_condition import (
    MiniMaxH3ImageConditionModelConfig,
)
from veomni.models.diffusers.minimax_h3_image.minimax_h3_image_condition.modeling_minimax_h3_image_condition import (
    MiniMaxH3ImageConditionModel,
)
from veomni.trainer.dit_trainer import DiTDataCollator


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _model(attn_implementation="eager"):
    config = tiny_minimax_h3_config(
        audio_enabled=False,
        num_pdd_heads=6,
        condition_model_type="MiniMaxH3ImageConditionModel",
        patch_size=(1, 2, 2),
        num_layers=2,
    )
    ops = eager_ops_config()
    ops.attn_implementation = attn_implementation
    config._set_ops_implementation(ops)
    model = MiniMaxH3DiTModel(config)
    model.freeze_model()
    return model


def _samples(edit_text_rows=5):
    config = MiniMaxH3ImageConditionModelConfig(skip_encoder_load=True, seed=42)
    config._set_ops_implementation(eager_ops_config())
    condition = MiniMaxH3ImageConditionModel(config)
    edit_text_tags = torch.ones(edit_text_rows, dtype=torch.long)
    edit_text_tags[1] = 0
    rows = [
        {
            "clean_latents": torch.randn(1, 2, 2, 4),
            "prompt_embeds": torch.randn(1, 3, 16),
            "text_token_tags": torch.ones(3, dtype=torch.long),
        },
        {
            "clean_latents": torch.randn(1, 2, 4, 6),
            "prompt_embeds": torch.randn(1, edit_text_rows, 16),
            "text_token_tags": edit_text_tags,
            "reference_latents": [torch.randn(1, 2, 2, 4), torch.randn(1, 2, 4, 2)],
        },
    ]
    samples = [condition.process_condition(**DiTDataCollator()([row])) for row in rows]
    for sample, head, weight in zip(samples, (0, 5), (0.25, 1.7)):
        sample["pdd_step_index"] = head
        sample["image_loss_weight"] = torch.tensor(weight)
        for key in ("x", "prompt_embeds", "unique_timesteps"):
            sample[key] = sample[key].detach().requires_grad_()
    return samples


def _batch(samples):
    return DiTDataCollator()(samples)


def _assert_sp_gradient(actual, expected, group, name):
    averaged = actual.clone()
    dist.all_reduce(averaged, group=group)
    averaged.div_(dist.get_world_size(group))
    torch.testing.assert_close(averaged, expected, rtol=2e-4, atol=2e-6, msg=name)


def _check_replicated_text_encoder(dp_state, sp_state):
    from types import SimpleNamespace
    from unittest.mock import patch

    from PIL import Image

    from tests.models.tiny_configs import tiny_qwen3_vl_config
    from veomni.distributed.parallel_state import get_parallel_state
    from veomni.models.diffusers.minimax_h3.minimax_h3_core import minimax_h3_text_encoder

    qwen_config = tiny_qwen3_vl_config()

    class Tokenizer:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1, 5, 6]}

        def convert_tokens_to_ids(self, token):
            return {"<|vision_start|>": 3, "<|image_pad|>": qwen_config.image_token_id, "<|vision_end|>": 4}[token]

    class ImageProcessor:
        merge_size = 2

        def __call__(self, images, return_tensors):
            return {"pixel_values": torch.ones(16, 384), "image_grid_thw": torch.tensor([[1, 4, 4]])}

    config = MiniMaxH3ImageConditionModelConfig(skip_encoder_load=True)
    ops = eager_ops_config()
    ops.attn_implementation = "sdpa"
    config._set_ops_implementation(ops)
    condition = MiniMaxH3ImageConditionModel(config)
    condition._tokenizer = Tokenizer()
    condition._processor = SimpleNamespace(image_processor=ImageProcessor())
    with patch.object(minimax_h3_text_encoder, "Qwen3VLConfig", return_value=qwen_config):
        condition._text_encoder = minimax_h3_text_encoder.MiniMaxH3TextEncoder(config=config).eval()
    for references in (None, [Image.new("RGB", (32, 32))]):
        with use_parallel_state(dp_state):
            expected = condition.encode_text("prompt", reference_images=references)
        with use_parallel_state(sp_state):
            actual = condition.encode_text("prompt", reference_images=references)
            assert get_parallel_state() is sp_state
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _build_sharded_model(reference, weights_path):
    from safetensors.torch import save_file
    from torch.distributed.fsdp import FSDPModule

    from tests.tools.training_utils import make_eager_ops_config
    from veomni.arguments import MixedPrecisionConfig
    from veomni.distributed.torch_parallelize import build_parallelize_model
    from veomni.models.auto import build_foundation_model

    if dist.get_rank() == 0:
        save_file(reference.dit.state_dict(), str(weights_path / "model.safetensors"))
    dist.barrier()
    model = build_foundation_model(
        copy.deepcopy(reference.config),
        init_device="meta",
        torch_dtype="float32",
        ops_implementation=make_eager_ops_config(),
    )
    model.freeze_model()
    model = build_parallelize_model(
        model,
        weights_path=str(weights_path),
        init_device="meta",
        mixed_precision=MixedPrecisionConfig(
            enable=True, param_dtype="float32", reduce_dtype="float32", cast_forward_inputs=False
        ),
    )
    assert isinstance(model.dit.final_layer.pdd_out, FSDPModule)
    return model


def _check_image_sequence_parallel(rank, cp_size, ulysses_size, weights_path, rendezvous):
    from torch.distributed.tensor import DTensor

    world_size = cp_size * ulysses_size
    torch.set_num_threads(1)
    DefaultDeviceType.set_device_type("cpu")
    dist.init_process_group(
        "gloo", store=rendezvous.connect(), rank=rank, world_size=world_size, timeout=timedelta(seconds=60)
    )
    try:
        dp_state = _init_parallel_state(dp_size=world_size, dp_shard_size=world_size, device_type="cpu", name="dp")
        sp_state = _init_parallel_state(
            dp_size=1, cp_size=cp_size, ulysses_size=ulysses_size, device_type="cpu", name="sp"
        )
        if cp_size == 1:
            _check_replicated_text_encoder(dp_state, sp_state)
        torch.manual_seed(19)
        serial_model = _model()
        with use_parallel_state(sp_state):
            serial_samples = _samples(edit_text_rows=6)
            if weights_path is None:
                sp_model = copy.deepcopy(serial_model)
                sp_model.gradient_checkpointing_enable({"use_reentrant": False})
            else:
                sp_model = _build_sharded_model(serial_model, weights_path)
        sp_samples = copy.deepcopy(serial_samples)
        short_sample = serial_samples[0]
        inference_inputs = dict(
            x=short_sample["x"],
            prompt_embeds=short_sample["prompt_embeds"],
            unique_timesteps=short_sample["unique_timesteps"],
            timestep_indices=short_sample["inverse_indices"],
            token_tags=short_sample["token_tags"],
            position_ids=short_sample["img_position_ids"].squeeze(0),
            image_indices=short_sample["img_pos_info"]["position_ids"],
            text_indices=short_sample["text_pos_info"]["position_ids"],
            pdd_step_index=short_sample["pdd_step_index"],
        )
        short_length, edit_length = [sample["img_position_ids"].shape[1] for sample in serial_samples]
        short_shard_rows = (short_length + world_size - 1) // world_size
        packed_length = short_length + edit_length
        packed_shard_rows = (packed_length + world_size - 1) // world_size
        assert short_length == 5
        assert packed_length % world_size != 0
        assert short_length < packed_shard_rows < packed_length

        with use_parallel_state(dp_state):
            with torch.no_grad():
                expected_image = serial_model(**inference_inputs)
            expected_outputs = [serial_model(**sample) for sample in serial_samples]
            expected_loss = torch.stack([output.loss["mse_image"] for output in expected_outputs]).mean()
            expected_short_loss = expected_outputs[0].loss["mse_image"]
            (expected_loss + expected_short_loss).backward()

        shard_rows, head_calls = [], []
        for index, head in enumerate(sp_model.dit.final_layer.pdd_out):
            head.register_forward_pre_hook(lambda module, args, index=index: head_calls.append(index))
        with (
            use_parallel_state(sp_state),
            sp_model.dit.blocks[0].register_forward_pre_hook(lambda module, args: shard_rows.append(args[0].shape[0])),
        ):
            with torch.no_grad():
                actual_image = sp_model(**inference_inputs)
            actual_output = sp_model(**_batch(sp_samples))
            assert shard_rows == [short_shard_rows, packed_shard_rows]
            assert head_calls == ([0, 0, 5] if rank == 0 else [0, 5])
            torch.testing.assert_close(actual_image, expected_image, rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(
                actual_output.predictions, [output.predictions[0] for output in expected_outputs], rtol=2e-5, atol=2e-6
            )
            actual_loss = actual_output.loss["mse_image"]
            torch.testing.assert_close(actual_loss, expected_loss, rtol=2e-5, atol=2e-6)
            actual_loss.backward()
            actual_short = sp_model(**sp_samples[0])
            assert shard_rows[-1] == short_shard_rows
            actual_short_loss = actual_short.loss["mse_image"]
            torch.testing.assert_close(actual_short_loss, expected_short_loss, rtol=2e-5, atol=2e-6)
            actual_short_loss.backward()

        for actual_sample, expected_sample in zip(sp_samples, serial_samples):
            for key in ("x", "prompt_embeds", "unique_timesteps"):
                _assert_sp_gradient(actual_sample[key].grad, expected_sample[key].grad, sp_state.sp_group, key)
        for (name, parameter), (_, expected_parameter) in zip(
            sp_model.named_parameters(), serial_model.named_parameters()
        ):
            if not parameter.requires_grad:
                assert parameter.grad is None and expected_parameter.grad is None, name
            elif weights_path is None:
                _assert_sp_gradient(parameter.grad, expected_parameter.grad, sp_state.sp_group, name)
            else:
                assert isinstance(parameter.grad, DTensor), name
                torch.testing.assert_close(
                    parameter.grad.full_tensor(), expected_parameter.grad, rtol=2e-4, atol=2e-6, msg=name
                )
    finally:
        dist.destroy_process_group()
        clear_parallel_state()


@pytest.mark.launch_plan(
    provider=lambda context: LaunchSpec(nproc=context.params["cp_size"] * context.params["ulysses_size"], device="cpu")
)
@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the CPU Gloo backend")
@pytest.mark.parametrize(
    "cp_size,ulysses_size,fsdp",
    [
        pytest.param(1, 2, False, id="ulysses-2"),
        pytest.param(2, 1, False, id="ring-2"),
        pytest.param(2, 2, False, id="ring-2-ulysses-2"),
        pytest.param(4, 1, False, id="ring-4"),
        pytest.param(2, 2, True, id="ring-2-ulysses-2-fsdp"),
    ],
)
def test_image_sequence_parallel_matches_serial_outputs_and_gradients(
    cp_size, ulysses_size, fsdp, tmp_path, monkeypatch
):
    world_size = cp_size * ulysses_size
    monkeypatch.setenv("MODELING_BACKEND", "veomni")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    validate_launch(world_size)
    weights_path = tmp_path if fsdp else None
    spawn_with_rendezvous(
        _check_image_sequence_parallel, args=(cp_size, ulysses_size, weights_path), nprocs=world_size
    )


@pytest.mark.parametrize("checkpointing", [False, True])
def test_image_packing_matches_serial_outputs_gradients_and_adamw(checkpointing):
    torch.manual_seed(17)
    serial_model = _model()
    packed_model = copy.deepcopy(serial_model)
    serial_samples = _samples()
    packed_samples = copy.deepcopy(serial_samples)
    if checkpointing:
        packed_model.gradient_checkpointing_enable({"use_reentrant": False})
    block_calls = []
    handles = [
        block.register_forward_pre_hook(lambda module, args: block_calls.append(module))
        for block in packed_model.dit.blocks
    ]
    serial_outputs = [serial_model(**sample) for sample in serial_samples]
    packed_output = packed_model(**_batch(packed_samples))
    assert len(block_calls) == len(packed_model.dit.blocks)
    assert [prediction.shape[0] for prediction in packed_output.predictions] == [2, 6]
    for prediction, expected in zip(packed_output.predictions, serial_outputs):
        torch.testing.assert_close(prediction, expected.predictions[0], rtol=2e-5, atol=2e-6)
    serial_loss = torch.stack([output.loss["mse_image"] for output in serial_outputs]).mean()
    torch.testing.assert_close(packed_output.loss["mse_image"], serial_loss, rtol=2e-5, atol=2e-6)
    serial_loss.backward()
    packed_output.loss["mse_image"].backward()
    assert len(block_calls) == len(packed_model.dit.blocks) * (2 if checkpointing else 1)
    for handle in handles:
        handle.remove()
    for serial_sample, packed_sample in zip(serial_samples, packed_samples):
        for key in ("x", "prompt_embeds", "unique_timesteps"):
            torch.testing.assert_close(
                packed_sample[key].grad,
                serial_sample[key].grad,
                rtol=2e-4,
                atol=2e-6,
                msg=key,
            )
    for (name, serial_param), (_, packed_param) in zip(
        serial_model.named_parameters(), packed_model.named_parameters()
    ):
        if serial_param.requires_grad:
            assert serial_param.grad is not None, name
            torch.testing.assert_close(packed_param.grad, serial_param.grad, rtol=2e-4, atol=2e-6, msg=name)
        else:
            assert serial_param.grad is None and packed_param.grad is None, name
    frozen_before = {
        name: parameter.detach().clone()
        for name, parameter in packed_model.named_parameters()
        if not parameter.requires_grad
    }
    for model in (serial_model, packed_model):
        torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=1e-5).step()
    for (name, serial_param), (_, packed_param) in zip(
        serial_model.named_parameters(), packed_model.named_parameters()
    ):
        torch.testing.assert_close(packed_param, serial_param, rtol=2e-5, atol=2e-6, msg=name)
        if name in frozen_before:
            torch.testing.assert_close(packed_param, frozen_before[name], rtol=0, atol=0, msg=name)


def test_image_packing_keeps_samples_isolated():
    torch.manual_seed(23)
    model = _model()
    samples = _samples()
    changed = copy.deepcopy(samples)
    for key in ("x", "prompt_embeds", "unique_timesteps"):
        changed[0][key] = changed[0][key].detach() + 0.7
    original = model(**_batch(samples))
    modified = model(**_batch(changed))
    torch.testing.assert_close(original.predictions[1], modified.predictions[1], rtol=0, atol=0)
    assert not torch.allclose(original.predictions[0], modified.predictions[0])
    original.predictions[1].sum().backward()
    for key in ("x", "prompt_embeds", "unique_timesteps"):
        assert torch.count_nonzero(samples[0][key].grad) == 0, key


def test_image_packing_preserves_local_positions_and_offsets_indices():
    torch.manual_seed(31)
    samples = _samples()
    packed, row_counts = pack_image_samples(samples)
    lengths = [sample["img_position_ids"].shape[1] for sample in samples]
    assert row_counts == [2, 10]
    assert packed["pdd_step_index"] == [(0, lengths[0]), (5, lengths[1])]
    assert packed["packed_seq_params"]["cu_seqlens_host"] == (0, lengths[0], sum(lengths))
    assert packed["refiner_packed_seq_params"]["cu_seqlens_host"] == (0, 3, 8)
    for key in ("packed_seq_params", "refiner_packed_seq_params"):
        torch.testing.assert_close(
            packed[key]["cu_seqlens_q"], torch.tensor(packed[key]["cu_seqlens_host"], dtype=torch.int32)
        )
    for key in ("x", "unique_timesteps", "token_tags", "prompt_embeds"):
        torch.testing.assert_close(packed[key], torch.cat([sample[key] for sample in samples]), rtol=0, atol=0)
    torch.testing.assert_close(
        packed["img_position_ids"],
        torch.cat([sample["img_position_ids"] for sample in samples], dim=1),
        rtol=0,
        atol=0,
    )
    for key in ("img_pos_info", "text_pos_info", "img_pos_for_infer_output_info"):
        torch.testing.assert_close(
            packed[key]["position_ids"],
            torch.cat([samples[0][key]["position_ids"], samples[1][key]["position_ids"] + lengths[0]]),
        )
    torch.testing.assert_close(
        packed["inverse_indices"],
        torch.cat([samples[0]["inverse_indices"], samples[1]["inverse_indices"] + 1]),
    )
    assert packed["img_position_ids"].dtype == packed["unique_timesteps"].dtype == torch.float32


def test_image_packing_requires_refiner_boundaries():
    packed, _ = pack_image_samples(_samples())
    packed.pop("refiner_packed_seq_params")
    with pytest.raises(ValueError, match="requires packed_seq_params and refiner_packed_seq_params"):
        _model().dit(**packed, packed_batch=True)


def test_image_packing_rejects_active_update_masks():
    samples = _samples()
    samples[0]["update_mask"] = torch.zeros(samples[0]["x"].shape[0])
    with pytest.raises(ValueError, match="explicit condition-row output cropping"):
        _model()(**_batch(samples))


@pytest.mark.parametrize("key", ["img_position_ids", "unique_timesteps"])
def test_image_packing_rejects_lower_precision_metadata(key):
    samples = _samples()
    samples[0][key] = samples[0][key].to(torch.bfloat16)
    with pytest.raises(ValueError, match="cast_forward_inputs"):
        pack_image_samples(samples)


def test_image_packing_dispatches_flash_segments_and_matches_eager(monkeypatch):
    from veomni.models.diffusers.minimax_h3.minimax_h3_core import minimax_h3_dit
    from veomni.models.diffusers.minimax_h3.minimax_h3_transformer import (
        modeling_minimax_h3_transformer as h3_modeling,
    )

    torch.manual_seed(37)
    eager = _model()
    samples = _samples()
    expected = eager(**_batch(samples))
    expected.loss["mse_image"].backward()
    calls = []

    def bind_name(module, *, is_causal, impl=None):
        module.is_causal = is_causal
        module.config._attn_implementation = impl

    def packed_attention(module, query, key, value, *, cu_seqlens, max_seqlen, valid_seqlen):
        bounds = tuple(cu_seqlens.tolist())
        calls.append((module, bounds))
        assert max_seqlen == max(stop - start for start, stop in zip(bounds, bounds[1:]))
        assert valid_seqlen == bounds[-1]
        return minimax_h3_dit._sdpa_varlen_attention(query, key, value, bounds, module.softmax_scale, True)

    original_attention = minimax_h3_dit.MiniMaxH3Attention._attention

    def inspect_bounds(module, query, key, value, *, cu_seqlens, max_seqlen, valid_seqlen):
        assert isinstance(cu_seqlens, minimax_h3_dit._PackedBounds)
        return original_attention(
            module,
            query,
            key,
            value,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            valid_seqlen=valid_seqlen,
        )

    monkeypatch.setattr(h3_modeling, "bind_minimax_attention", bind_name)
    monkeypatch.setattr(minimax_h3_dit.MiniMaxH3Attention, "_run_packed_attention", packed_attention)
    monkeypatch.setattr(minimax_h3_dit.MiniMaxH3Attention, "_attention", inspect_bounds)
    fused = _model("flash_attention_2")
    fused.load_state_dict(eager.state_dict())
    actual = fused(**_batch(copy.deepcopy(samples)))
    assert calls == [
        (fused.dit.token_refiner.blocks[0].attn, (0, 3)),
        (fused.dit.token_refiner.blocks[0].attn, (0, 5)),
        (fused.dit.blocks[0].attn, (0, 5, 20)),
        (fused.dit.blocks[1].attn, (0, 5, 20)),
    ]
    torch.testing.assert_close(actual.predictions, expected.predictions, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(actual.loss, expected.loss, rtol=2e-5, atol=2e-6)
    actual.loss["mse_image"].backward()
    for (name, eager_parameter), (_, fused_parameter) in zip(eager.named_parameters(), fused.named_parameters()):
        torch.testing.assert_close(fused_parameter.grad, eager_parameter.grad, rtol=2e-4, atol=2e-6, msg=name)


def test_image_packing_uses_host_bounds_without_tensor_scalar_reads(monkeypatch):
    torch.manual_seed(41)
    model = _model()
    samples = _samples()
    reads = []

    def forbidden_tolist(tensor):
        raise AssertionError(f"Packed forward must use host bounds, got tolist on {tensor.shape}.")

    class RecordScalarReads(TorchDispatchMode):
        def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
            if operation == torch.ops.aten._local_scalar_dense.default:
                reads.append(operation)
            return operation(*args, **(kwargs or {}))

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "tolist", forbidden_tolist)
        with RecordScalarReads():
            output = model(**_batch(samples))
            output.loss["mse_image"].backward()
    assert reads == []
