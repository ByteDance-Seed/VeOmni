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

"""Qwen-Image models registry, condition, and Diffusers parity tests."""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from diffusers import QwenImageTransformer2DModel as OfficialQwenImageTransformer2DModel
from torch import nn

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_device_count
from tests.models.compare import assert_outputs_and_grads_match, eager_ops_config
from tests.models.tiny_configs import tiny_qwen_image_condition_config as _tiny_condition_config
from tests.models.tiny_configs import tiny_qwen_image_config as _tiny_config
from veomni.arguments.arguments_types import OpsImplementationConfig
from veomni.utils.device import (
    IS_CUDA_AVAILABLE,
    IS_NPU_AVAILABLE,
    get_device_type,
    get_gpu_compute_capability,
    get_torch_device,
)


_OFFICIAL_FORWARD = OfficialQwenImageTransformer2DModel.forward
pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _sdpa_ops_config() -> OpsImplementationConfig:
    """Portable Qwen-Image attention path. This family has no local eager forward."""
    ops = eager_ops_config()
    ops.attn_implementation = "sdpa"
    return ops


def test_qwen_image_condition_builds_from_registered_class_without_assets(monkeypatch):
    from veomni.models import MODELING_REGISTRY
    from veomni.models.diffusers.qwen_image.qwen_image_condition import modeling_qwen_image_condition

    monkeypatch.setattr(modeling_qwen_image_condition, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(modeling_qwen_image_condition, "get_parallel_state", lambda: SimpleNamespace(dp_rank=0))
    monkeypatch.setattr(modeling_qwen_image_condition.QwenImageConditionModel, "_load_components", lambda self: None)

    model_class = MODELING_REGISTRY["QwenImageConditionModel"]()
    model = model_class._from_config(_tiny_condition_config())

    assert type(model) is modeling_qwen_image_condition.QwenImageConditionModel
    assert model.config.model_type == "QwenImageConditionModel"


@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
@pytest.mark.parametrize("mask_dtype", [pytest.param(torch.bool, id="bool"), pytest.param(torch.float32, id="float")])
def test_qwen_image_public_forward_matches_official_without_sp(monkeypatch, training, mask_dtype):
    """Compare public inference and ragged supervised batches with upstream math."""
    from veomni.models import get_model_class

    torch.manual_seed(0)
    config = _tiny_config()
    official = OfficialQwenImageTransformer2DModel(**config.to_diffuser_dict())
    monkeypatch.setattr(OfficialQwenImageTransformer2DModel, "forward", OfficialQwenImageTransformer2DModel.forward)
    config._set_ops_implementation(_sdpa_ops_config())
    ours = get_model_class(config)(config)
    processor = ours.transformer_blocks[0].attn.processor
    assert processor.veomni_attn.impl == "veomni_sdpa"
    assert processor.veomni_attn_masked is processor.veomni_attn
    ours.load_state_dict(official.state_dict())
    samples = [
        {
            "hidden_states": torch.randn(1, height * width, 16, requires_grad=True),
            "encoder_hidden_states": torch.randn(1, text_len, 32, requires_grad=True),
            "encoder_hidden_states_mask": torch.tensor([[1] * (text_len - 1) + [0]], dtype=mask_dtype),
            "timestep": torch.tensor([timestep]),
            "img_shapes": [[(1, height, width)]],
        }
        for height, width, text_len, timestep in [(2, 2, 3, 0.25), (2, 3, 5, 0.75)]
    ]
    ours_samples = [
        {
            key: value.detach().clone().requires_grad_(value.requires_grad) if torch.is_tensor(value) else value
            for key, value in sample.items()
        }
        for sample in samples
    ]
    targets = [torch.randn_like(sample["hidden_states"]) + 2 * i for i, sample in enumerate(samples)]
    expected_predictions = []

    def call(model):
        if model is official:
            expected_predictions.extend(_OFFICIAL_FORWARD(model, **sample, return_dict=False)[0] for sample in samples)
            if not training:
                return tuple(expected_predictions)
            return torch.stack(
                [
                    F.mse_loss(prediction, target)
                    for prediction, target in zip(expected_predictions, targets, strict=True)
                ]
            ).mean()
        if training:
            output = model(
                **{key: [sample[key] for sample in ours_samples] for key in samples[0]},
                training_target=targets,
            )
            assert set(output.loss) == {"mse_loss"}
            predictions = output.predictions
        else:
            predictions = [model(**sample, return_dict=False)[0] for sample in ours_samples]
        assert len(predictions) == len(samples)
        for actual, expected in zip(predictions, expected_predictions, strict=True):
            torch.testing.assert_close(actual, expected)
        return output.loss["mse_loss"] if training else tuple(predictions)

    assert_outputs_and_grads_match(official, ours, call)
    for actual, expected in zip(ours_samples, samples, strict=True):
        for key in ("hidden_states", "encoder_hidden_states"):
            assert expected[key].grad is not None
            torch.testing.assert_close(actual[key].grad, expected[key].grad)


def test_qwen_image_joint_keep_mask_omits_all_valid_tokens():
    from veomni.models.diffusers.qwen_image.qwen_image_transformer.modeling_qwen_image_transformer import (
        _joint_keep_mask,
    )

    device = torch.device("cpu")
    all_true = torch.ones(2, 4, dtype=torch.bool)
    assert (
        _joint_keep_mask(
            batch_size=2,
            image_seq_len=8,
            txt_seq_len=4,
            device=device,
            encoder_hidden_states_mask=all_true,
        )
        is None
    )
    assert (
        _joint_keep_mask(
            batch_size=2,
            image_seq_len=8,
            txt_seq_len=4,
            device=device,
            encoder_hidden_states_mask=None,
        )
        is None
    )


def test_qwen_image_joint_keep_mask_keeps_padding_and_dropped_text():
    from veomni.models.diffusers.qwen_image.qwen_image_transformer.modeling_qwen_image_transformer import (
        _joint_keep_mask,
    )

    device = torch.device("cpu")
    text_mask = torch.tensor([[True, True, False]])
    dropped = _joint_keep_mask(
        batch_size=1,
        image_seq_len=4,
        txt_seq_len=3,
        device=device,
        encoder_hidden_states_mask=text_mask,
    )
    assert dropped is not None
    assert dropped.shape == (1, 7)
    assert dropped.tolist() == [[True, True, False, True, True, True, True]]

    padded = _joint_keep_mask(
        batch_size=1,
        image_seq_len=3,
        txt_seq_len=3,
        device=device,
        encoder_hidden_states_mask=None,
        img_pad=1,
        txt_pad=1,
    )
    assert padded is not None
    assert padded.shape == (1, 8)
    assert padded.tolist() == [[True, True, True, False, True, True, True, False]]


def _tiny_joint_attn(heads: int = 2, dim_head: int = 4) -> SimpleNamespace:
    """Bias-free projections only, so a zero raw attention row stays zero after the output projection."""
    inner = heads * dim_head
    return SimpleNamespace(
        heads=heads,
        inner=inner,
        to_q=nn.Linear(inner, inner, bias=False),
        to_k=nn.Linear(inner, inner, bias=False),
        to_v=nn.Linear(inner, inner, bias=False),
        add_q_proj=nn.Linear(inner, inner, bias=False),
        add_k_proj=nn.Linear(inner, inner, bias=False),
        add_v_proj=nn.Linear(inner, inner, bias=False),
        to_out=[nn.Linear(inner, inner, bias=False)],
        to_add_out=nn.Linear(inner, inner, bias=False),
        norm_q=None,
        norm_k=None,
        norm_added_q=None,
        norm_added_k=None,
        layer_idx=0,
    )


def _segmented_flash_forward(calls: list):
    """CPU stand-in for Transformers' ``_flash_attention_forward``: ``[B, S, H, D]`` in and out."""

    def forward(query, key, value, attention_mask, query_length, is_causal, softmax_scale=None, **kwargs):
        cu_seqlens = kwargs.get("cu_seq_lens_q")
        calls.append({"attention_mask": attention_mask, "cu_seqlens": cu_seqlens, **kwargs})
        assert attention_mask is None and not is_causal
        if cu_seqlens is None:
            q, k, v = (t.transpose(1, 2) for t in (query, key, value))
            return F.scaled_dot_product_attention(q, k, v, scale=softmax_scale).transpose(1, 2)
        assert query.shape[0] == 1 and torch.equal(cu_seqlens, kwargs["cu_seq_lens_k"])
        bounds = cu_seqlens.tolist()
        q, k, v = (t[0].transpose(0, 1) for t in (query, key, value))
        segments = [
            F.scaled_dot_product_attention(
                q[:, start:stop], k[:, start:stop], v[:, start:stop], scale=softmax_scale
            ).transpose(0, 1)
            for start, stop in zip(bounds[:-1], bounds[1:])
        ]
        assert max(stop - start for start, stop in zip(bounds[:-1], bounds[1:])) == kwargs["max_length_q"]
        return torch.cat(segments).unsqueeze(0)

    return forward


def _flash_ops_config() -> OpsImplementationConfig:
    ops = _sdpa_ops_config()
    ops.attn_implementation = "veomni_flash_attention_2"
    return ops


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("checkpointing", [False, True])
def test_qwen_image_flash_keeps_configured_row_for_middle_text_padding(
    monkeypatch, available_nvidia_ops, checkpointing
):
    """A padded joint mask stays on the flash row and matches SDPA on every output and gradient.

    ``available_nvidia_ops`` passes the CUDA gates of the real registry rows; only the kernel
    below VeOmni's flash adapter is replaced by ``_segmented_flash_forward``.
    """
    from veomni.models import get_model_class
    from veomni.models.diffusers.qwen_image.qwen_image_transformer import modeling_qwen_image_transformer as modeling
    from veomni.ops.kernels.attention.standard import flash as flash_backend

    calls: list = []
    monkeypatch.setattr(flash_backend, "_flash_attention_forward", _segmented_flash_forward(calls))
    metadata_calls = []
    derive = modeling._joint_varlen_metadata
    monkeypatch.setattr(modeling, "_joint_varlen_metadata", lambda mask: metadata_calls.append(1) or derive(mask))

    torch.manual_seed(0)
    config = _tiny_config(num_layers=2)
    config._set_ops_implementation(_sdpa_ops_config())
    reference = get_model_class(config)(config)
    config._set_ops_implementation(_flash_ops_config())
    flash = get_model_class(config)(config)
    flash.load_state_dict(reference.state_dict())
    processor = flash.transformer_blocks[0].attn.processor
    assert processor.veomni_attn.impl == "veomni_flash_attention_2"
    assert processor.veomni_attn_masked is processor.veomni_attn
    if checkpointing:
        reference.gradient_checkpointing_enable()
        flash.gradient_checkpointing_enable()

    height, width, text_len = 2, 3, 5
    # Joint order is [text, image]: a dropped middle text token and trailing text padding both
    # sit in the middle of the joint sequence, not at a prefix-length boundary.
    text_mask = torch.tensor([[1, 1, 0, 1, 1], [1, 1, 1, 0, 0]])
    hidden_states = torch.randn(2, height * width, 16)
    encoder_hidden_states = torch.randn(2, text_len, 32)
    weight = torch.randn(2, height * width, 16)

    def run(model):
        model.zero_grad(set_to_none=True)
        hs = hidden_states.clone().requires_grad_()
        enc = encoder_hidden_states.clone().requires_grad_()
        out = modeling.QwenImageTransformer2DModel_forward(
            model,
            hidden_states=hs,
            encoder_hidden_states=enc,
            encoder_hidden_states_mask=text_mask,
            timestep=torch.tensor([0.25, 0.75]),
            img_shapes=[[(1, height, width)]] * 2,
            return_dict=False,
        )[0]
        (out * weight).sum().backward()
        grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
        return out, hs.grad, enc.grad, grads

    expected = run(reference)
    actual = run(flash)

    # Recomputation reuses the metadata derived once by the forward.
    assert len(calls) == config.num_layers * (1 + checkpointing)
    assert metadata_calls == [1]
    joint_len = text_len + height * width
    assert [call["cu_seqlens"].tolist() for call in calls] == [[0, joint_len - 1, 2 * joint_len - 3]] * len(calls)
    assert {call["attn_implementation"] for call in calls} == {"flash_attention_2"}
    for actual_tensor, expected_tensor in zip(actual[:3], expected[:3], strict=True):
        torch.testing.assert_close(actual_tensor, expected_tensor)
    assert actual[3].keys() == expected[3].keys()
    for name, grad in expected[3].items():
        torch.testing.assert_close(actual[3][name], grad, msg=name)

    with pytest.raises(ValueError, match="boolean or binary-integer keep-mask"):
        modeling.QwenImageTransformer2DModel_forward(
            flash,
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_mask=text_mask.float(),
            timestep=torch.tensor([0.25, 0.75]),
            img_shapes=[[(1, height, width)]] * 2,
            return_dict=False,
        )

    # A caller-supplied 4-D attention_mask must fail the shape check before varlen metadata runs.
    mask_4d = torch.ones((2, 1, joint_len, joint_len), dtype=torch.bool)
    with pytest.raises(ValueError, match="Broadcast masks are not supported"):
        modeling.QwenImageTransformer2DModel_forward(
            flash,
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_mask=None,
            timestep=torch.tensor([0.25, 0.75]),
            img_shapes=[[(1, height, width)]] * 2,
            attention_kwargs={"attention_mask": mask_4d},
            return_dict=False,
        )
    assert metadata_calls == [1]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_qwen_image_flash_processor_packs_mask_without_precomputed_metadata(monkeypatch, available_nvidia_ops):
    from veomni.models.diffusers.qwen_image.qwen_image_transformer import modeling_qwen_image_transformer as modeling
    from veomni.ops.kernels.attention.standard import flash as flash_backend

    calls: list = []
    monkeypatch.setattr(flash_backend, "_flash_attention_forward", _segmented_flash_forward(calls))
    monkeypatch.setattr(modeling, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))
    sdpa_config = _tiny_config()
    sdpa_config._set_ops_implementation(_sdpa_ops_config())
    sdpa = modeling.QwenImageSPAttnProcessor(sdpa_config)
    flash_config = _tiny_config()
    flash_config._set_ops_implementation(_flash_ops_config())
    flash = modeling.QwenImageSPAttnProcessor(flash_config)

    torch.manual_seed(0)
    attn = _tiny_joint_attn()
    hidden = torch.randn(2, 4, attn.inner)
    encoder = torch.randn(2, 3, attn.inner)
    mask = torch.tensor([[1, 0, 1, 1, 1, 1, 1], [1, 1, 0, 1, 1, 1, 1]], dtype=torch.int64)

    expected_img, expected_txt = sdpa(attn, hidden, encoder, attention_mask=mask.bool())
    actual_img, actual_txt = flash(attn, hidden, encoder, attention_mask=mask)

    assert len(calls) == 1 and calls[0]["cu_seqlens"].tolist() == [0, 6, 12]
    torch.testing.assert_close(actual_img, expected_img)
    text_keep = mask[:, :3].bool()
    torch.testing.assert_close(actual_txt[text_keep], expected_txt[text_keep])
    assert not actual_txt[~text_keep].any()

    # An all-False mask returns zeros with zero gradients without invoking the flash kernel.
    all_false = torch.zeros((2, 7), dtype=torch.bool)
    hidden_grad = hidden.clone().requires_grad_(True)
    encoder_grad = encoder.clone().requires_grad_(True)
    zero_img, zero_txt = flash(attn, hidden_grad, encoder_grad, attention_mask=all_false)
    assert not zero_img.any() and not zero_txt.any()
    (zero_img.sum() + zero_txt.sum()).backward()
    assert hidden_grad.grad is not None and not hidden_grad.grad.any()
    assert encoder_grad.grad is not None and not encoder_grad.grad.any()
    assert len(calls) == 1

    with pytest.raises(ValueError, match="Broadcast masks are not supported"):
        flash(attn, hidden, encoder, attention_mask=mask[:1])

    invalid_masks = [
        torch.where(mask.bool(), 0.0, float("-inf")),
        mask.float() * 0.5,
        mask.float(),
        mask * 2,
        mask - 1,
    ]
    for invalid in invalid_masks:
        with pytest.raises(ValueError, match="boolean or binary-integer keep-mask"):
            flash(attn, hidden, encoder, attention_mask=invalid)
    assert len(calls) == 1


@contextmanager
def _spy_flash_attn_varlen():
    """Observe real ``flash_attn.flash_attn_varlen_func`` calls without stubbing the kernel."""
    import flash_attn
    import transformers.modeling_flash_attention_utils as fa_utils

    real_varlen = flash_attn.flash_attn_varlen_func
    prev_loaded = getattr(fa_utils, "_loaded_implementation", None)
    calls: list[list[int]] = []

    @wraps(real_varlen)
    def spy(*args, **kwargs):
        cu_q = kwargs.get("cu_seqlens_q")
        if cu_q is None and len(args) > 3:
            cu_q = args[3]
        calls.append(cu_q.detach().cpu().tolist())
        return real_varlen(*args, **kwargs)

    flash_attn.flash_attn_varlen_func = spy
    fa_utils._loaded_implementation = None
    try:
        yield calls
    finally:
        flash_attn.flash_attn_varlen_func = real_varlen
        fa_utils._loaded_implementation = None
        if prev_loaded is not None:
            fa_utils.lazy_import_flash_attention(prev_loaded)


def _has_fa2_cuda_devices(count: int = 1) -> bool:
    """Return whether ``count`` visible CUDA devices satisfy the FA2 row's hardware requirement."""
    if not IS_CUDA_AVAILABLE or runner_device_count() < count:
        return False
    if torch.version.hip is not None:
        return True
    accelerator = get_torch_device()
    if accelerator.device_count() < count:
        return False
    return all(get_gpu_compute_capability(idx) >= 80 for idx in range(count))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_qwen_image_forward_with_zero_layers_skips_mask_preparation():
    """A zero-block model should skip block mask preparation instead of indexing an empty ModuleList."""
    from veomni.models import get_model_class
    from veomni.models.diffusers.qwen_image.qwen_image_transformer import modeling_qwen_image_transformer as modeling

    config = _tiny_config(num_layers=0)
    config._set_ops_implementation(_sdpa_ops_config())
    model = get_model_class(config)(config)
    height, width, text_len = 2, 2, 3
    out = modeling.QwenImageTransformer2DModel_forward(
        model,
        hidden_states=torch.randn(1, height * width, 16),
        encoder_hidden_states=torch.randn(1, text_len, 32),
        encoder_hidden_states_mask=torch.tensor([[True, False, True]]),
        timestep=torch.tensor([0.5]),
        img_shapes=[[(1, height, width)]],
        return_dict=False,
    )[0]
    assert out.shape == (1, height * width, 16)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not _has_fa2_cuda_devices(1),
    reason="Real FlashAttention-2 varlen test requires an SM80+ CUDA (or ROCm) GPU",
)
@pytest.mark.parametrize("checkpointing", [False, True])
def test_qwen_image_real_fa2_varlen_matches_sdpa_on_cuda(checkpointing):
    """Exercise the real CUDA FlashAttention-2 varlen kernel with middle text padding."""
    if not _has_fa2_cuda_devices(1):
        pytest.skip("Real FlashAttention-2 varlen test requires an SM80+ CUDA (or ROCm) GPU")
    try:
        __import__("flash_attn")
    except Exception as exc:
        pytest.skip(f"flash-attn is not available: {exc}")

    with _spy_flash_attn_varlen() as varlen_calls:
        _assert_qwen_image_real_fa2_varlen_parity(
            torch.device(get_device_type()), checkpointing=checkpointing, varlen_calls=varlen_calls
        )


def _assert_qwen_image_real_fa2_varlen_parity(device, *, checkpointing=False, varlen_calls=None):
    from veomni.models import get_model_class
    from veomni.models.diffusers.qwen_image.qwen_image_transformer import modeling_qwen_image_transformer as modeling

    dtype = torch.bfloat16
    torch.manual_seed(0)
    config = _tiny_config(
        num_layers=2,
        attention_head_dim=32,
        num_attention_heads=4,
        axes_dims_rope=(8, 12, 12),
    )
    config._set_ops_implementation(_sdpa_ops_config())
    reference = get_model_class(config)(config).to(device=device, dtype=dtype)
    config._set_ops_implementation(_flash_ops_config())
    flash_model = get_model_class(config)(config).to(device=device, dtype=dtype)
    flash_model.load_state_dict(reference.state_dict())
    processor = flash_model.transformer_blocks[0].attn.processor
    assert processor.veomni_attn.impl == "veomni_flash_attention_2"
    assert processor.veomni_attn_masked is processor.veomni_attn
    if checkpointing:
        reference.gradient_checkpointing_enable()
        flash_model.gradient_checkpointing_enable()

    height, width, text_len = 2, 3, 5
    text_mask = torch.tensor([[1, 1, 0, 1, 1], [1, 1, 1, 0, 0]], device=device, dtype=torch.int64)
    hidden_states = torch.randn(2, height * width, 16, device=device, dtype=dtype)
    encoder_hidden_states = torch.randn(2, text_len, 32, device=device, dtype=dtype)
    weight = torch.randn(2, height * width, 16, device=device, dtype=dtype)

    def run(model):
        model.zero_grad(set_to_none=True)
        hs = hidden_states.clone().requires_grad_()
        enc = encoder_hidden_states.clone().requires_grad_()
        out = modeling.QwenImageTransformer2DModel_forward(
            model,
            hidden_states=hs,
            encoder_hidden_states=enc,
            encoder_hidden_states_mask=text_mask,
            timestep=torch.tensor([0.25, 0.75], device=device, dtype=dtype),
            img_shapes=[[(1, height, width)]] * 2,
            return_dict=False,
        )[0]
        (out * weight).sum().backward()
        grads = {name: p.grad.float() for name, p in model.named_parameters() if p.grad is not None}
        return out.float(), hs.grad.float(), enc.grad.float(), grads

    expected = run(reference)
    actual = run(flash_model)

    if varlen_calls is not None:
        joint_len = text_len + height * width
        assert len(varlen_calls) == config.num_layers * (1 + checkpointing)
        assert varlen_calls == [[0, joint_len - 1, 2 * joint_len - 3]] * len(varlen_calls)
    torch.testing.assert_close(actual[0], expected[0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(actual[1], expected[1], atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(actual[2], expected[2], atol=3e-2, rtol=3e-2)
    assert actual[3].keys() == expected[3].keys()
    for name, grad in expected[3].items():
        torch.testing.assert_close(actual[3][name], grad, atol=5e-2, rtol=5e-2, msg=name)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not IS_NPU_AVAILABLE or get_device_type() != "npu",
    reason="Real FlashAttention-2 varlen parity requires the active backend to be Ascend NPU",
)
def test_qwen_image_real_fa2_varlen_matches_sdpa_on_npu():
    """Exercise the real NPU FlashAttention-2 varlen path with middle text padding."""
    _assert_qwen_image_real_fa2_varlen_parity(torch.device("npu"))


def _qwen_image_fa2_sp2_worker():
    import copy

    from veomni.arguments.arguments_types import AcceleratorConfig, FSDPConfig
    from veomni.distributed import parallel_state
    from veomni.models import get_model_class
    from veomni.models.diffusers.qwen_image.qwen_image_transformer import modeling_qwen_image_transformer as modeling

    device = torch.device(get_device_type(), get_torch_device().current_device())
    dtype = torch.bfloat16

    with _spy_flash_attn_varlen() as varlen_calls:
        parallel_state.init_parallel_state_from_config(
            AcceleratorConfig(ulysses_size=2, fsdp_config=FSDPConfig(fsdp_mode="ddp")), name=None
        )
        try:
            torch.manual_seed(7)
            config = _tiny_config(
                num_layers=2,
                attention_head_dim=32,
                num_attention_heads=4,
                axes_dims_rope=(8, 12, 12),
            )
            config._set_ops_implementation(_flash_ops_config())
            sp_model = get_model_class(config)(config).to(device=device, dtype=dtype)
            ref_model = copy.deepcopy(sp_model)

            # Both image_seq_len=9 and text_len=5 are non-divisible by sp_size=2 (img_pad=1, txt_pad=1),
            # plus middle text padding.
            height, width, text_len = 3, 3, 5
            text_mask = torch.tensor([[1, 1, 0, 1, 1], [1, 1, 1, 0, 0]], device=device, dtype=torch.int64)
            hidden_states = torch.randn(2, height * width, 16, device=device, dtype=dtype)
            encoder_hidden_states = torch.randn(2, text_len, 32, device=device, dtype=dtype)
            weight = torch.randn(2, height * width, 16, device=device, dtype=dtype)
            timestep = torch.tensor([0.25, 0.75], device=device, dtype=dtype)

            sp_model.zero_grad(set_to_none=True)
            sp_hs = hidden_states.clone().requires_grad_()
            sp_enc = encoder_hidden_states.clone().requires_grad_()
            sp_out = modeling.QwenImageTransformer2DModel_forward(
                sp_model,
                hidden_states=sp_hs,
                encoder_hidden_states=sp_enc,
                encoder_hidden_states_mask=text_mask,
                timestep=timestep,
                img_shapes=[[(1, height, width)]] * 2,
                return_dict=False,
            )[0]
            (sp_out * weight).sum().backward()
            # Kept tokens per sample: sample0 = 4 text + 9 img = 13, sample1 = 3 text + 9 img = 12 -> [0, 13, 25].
            assert varlen_calls == [[0, 13, 25], [0, 13, 25]]

            with parallel_state.use_parallel_state(
                parallel_state.ParallelState(device_type=get_device_type(), dp_size=2, dp_shard_size=2)
            ):
                ref_model.zero_grad(set_to_none=True)
                ref_hs = hidden_states.clone().requires_grad_()
                ref_enc = encoder_hidden_states.clone().requires_grad_()
                ref_out = modeling.QwenImageTransformer2DModel_forward(
                    ref_model,
                    hidden_states=ref_hs,
                    encoder_hidden_states=ref_enc,
                    encoder_hidden_states_mask=text_mask,
                    timestep=timestep,
                    img_shapes=[[(1, height, width)]] * 2,
                    return_dict=False,
                )[0]
                (ref_out * weight).sum().backward()

            torch.testing.assert_close(sp_out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
            for grad_tensor, ref_tensor, label in (
                (sp_hs.grad.float(), ref_hs.grad.float(), "hidden_states.grad"),
                (sp_enc.grad.float(), ref_enc.grad.float(), "encoder_hidden_states.grad"),
            ):
                torch.distributed.all_reduce(grad_tensor)
                grad_tensor.div_(2)
                torch.testing.assert_close(grad_tensor, ref_tensor, atol=3e-2, rtol=3e-2, msg=label)
            compared = 0
            for (name, param), (_, ref_param) in zip(
                sp_model.named_parameters(), ref_model.named_parameters(), strict=True
            ):
                assert (param.grad is None) == (ref_param.grad is None), name
                if param.grad is None:
                    continue
                compared += 1
                grad = param.grad.float()
                torch.distributed.all_reduce(grad)
                grad.div_(2)
                torch.testing.assert_close(grad, ref_param.grad.float(), atol=5e-2, rtol=5e-2, msg=name)
            assert compared > 0
        finally:
            parallel_state.clear_parallel_state()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2))
@pytest.mark.skipif(
    not _has_fa2_cuda_devices(2),
    reason="Two accessible SM80+ CUDA (or ROCm) GPUs are required",
)
def test_qwen_image_real_fa2_varlen_sp2_matches_sp1_on_cuda():
    """Verify real CUDA FA2 varlen under Ulysses SP2 with non-divisible sequence lengths."""
    if not _has_fa2_cuda_devices(2):
        pytest.skip("Two accessible SM80+ CUDA (or ROCm) GPUs are required")
    try:
        __import__("flash_attn")
    except Exception as exc:
        pytest.skip(f"flash-attn is not available: {exc}")

    from tests.tools.launch_utils import torchrun

    torchrun(_qwen_image_fa2_sp2_worker, world_size=2)


def test_qwen_image_processor_uses_primary_handle_without_mask(monkeypatch):
    from veomni.models.diffusers.qwen_image.qwen_image_transformer import modeling_qwen_image_transformer as modeling

    monkeypatch.setattr(
        modeling,
        "get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=False, ulysses_group=None),
    )
    config = _tiny_config()
    config._set_ops_implementation(_sdpa_ops_config())
    processor = modeling.QwenImageSPAttnProcessor(config)

    used: dict[str, object] = {}

    def primary(_module, query, _key, _value, attention_mask=None, **_kwargs):
        used["handle"] = "primary"
        used["mask"] = attention_mask
        return query.transpose(1, 2), None

    def masked(_module, query, _key, _value, attention_mask=None, **_kwargs):
        used["handle"] = "masked"
        used["mask"] = attention_mask
        return query.transpose(1, 2), None

    processor.veomni_attn = primary
    processor.veomni_attn_masked = masked

    attn = _tiny_attn(heads=2, dim_head=4)
    hidden = torch.randn(1, 4, 8)
    encoder = torch.randn(1, 3, 8)

    processor(attn, hidden, encoder, attention_mask=None)
    assert used["handle"] == "primary"
    assert used["mask"] is None

    processor(attn, hidden, encoder, attention_mask=torch.ones(1, 7, dtype=torch.bool))
    assert used["handle"] == "masked"
    assert used["mask"] is not None


def test_qwen_image_eager_config_runs_unmasked_attention(monkeypatch):
    from veomni.models.diffusers.qwen_image.qwen_image_transformer import modeling_qwen_image_transformer as modeling

    monkeypatch.setattr(
        modeling,
        "get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=False, ulysses_group=None),
    )
    config = _tiny_config()
    config._set_ops_implementation(eager_ops_config())
    processor = modeling.QwenImageSPAttnProcessor(config)
    assert processor.veomni_attn.impl == "veomni_eager"
    assert processor.veomni_attn_masked is processor.veomni_attn

    img_out, txt_out = processor(_tiny_attn(heads=2, dim_head=4), torch.randn(1, 4, 8), torch.randn(1, 3, 8))
    assert img_out.shape == (1, 4, 8)
    assert txt_out.shape == (1, 3, 8)


def test_qwen_image_from_pretrained_binds_config_ops_to_processor(tmp_path, monkeypatch):
    from veomni.models.diffusers.qwen_image.qwen_image_transformer.modeling_qwen_image_transformer import (
        QwenImageTransformer2DModel,
    )
    from veomni.ops import VeomniOp

    config = _tiny_config()
    model = QwenImageTransformer2DModel(config)
    assert model.config._attn_implementation == "veomni_eager"
    assert model.transformer_blocks[0].attn.processor.veomni_attn.impl == "veomni_eager"
    assert model.zero_cond_t is False
    ckpt_dir = tmp_path / "qwen_image_ckpt"
    model.save_pretrained(ckpt_dir)

    # 1. Saved attention remains canonical when no caller override is provided.
    loaded_default = QwenImageTransformer2DModel.from_pretrained(ckpt_dir)
    assert loaded_default.config._attn_implementation == "veomni_eager"
    assert loaded_default.config.ops_config.attn_implementation == "veomni_eager"
    for block in loaded_default.transformer_blocks:
        assert block.attn.processor.veomni_attn.impl == "veomni_eager"
        assert block.attn.processor.veomni_attn_masked is block.attn.processor.veomni_attn
        assert block.attn.processor.config._attn_implementation == "veomni_eager"

    # 2. Passing config=... (instance or Mapping) participates in actual model construction (e.g. zero_cond_t=True)
    # and defers validation until ops_implementation overrides are applied across devices.
    monkeypatch.setattr("veomni.utils.device.IS_NPU_AVAILABLE", False)
    monkeypatch.setattr("veomni.utils.import_utils.is_torch_mlu_available", lambda: False)
    monkeypatch.setattr("veomni.utils.device.IS_CUDA_AVAILABLE", True)
    gpu_cfg = _tiny_config(
        zero_cond_t=True,
        ops_implementation={"rms_norm_implementation": "liger_kernel", "attn_implementation": "eager"},
    )
    gpu_cfg_dict = gpu_cfg.to_dict()

    monkeypatch.setattr("veomni.utils.device.IS_NPU_AVAILABLE", True)
    monkeypatch.setattr("veomni.utils.device.IS_CUDA_AVAILABLE", False)
    for cfg_arg in (gpu_cfg, gpu_cfg_dict):
        with pytest.raises(ValueError, match="rms_norm_implementation='liger_kernel'"):
            QwenImageTransformer2DModel.from_pretrained(ckpt_dir, config=cfg_arg)

        loaded_with_cfg = QwenImageTransformer2DModel.from_pretrained(
            ckpt_dir,
            config=cfg_arg,
            ops_implementation={"rms_norm_implementation": "torch_npu"},
        )
        assert loaded_with_cfg.config.zero_cond_t is True
        assert loaded_with_cfg.zero_cond_t is True
        assert all(block.zero_cond_t is True for block in loaded_with_cfg.transformer_blocks)
        assert loaded_with_cfg.config.ops_config.rms_norm_implementation == "torch_npu"
        assert loaded_with_cfg.config.ops_config.attn_implementation == "veomni_eager"
        assert loaded_with_cfg.transformer_blocks[0].attn.processor.veomni_attn.impl == "veomni_eager"

    monkeypatch.setattr("veomni.utils.device.IS_NPU_AVAILABLE", False)
    monkeypatch.setattr("veomni.utils.device.IS_CUDA_AVAILABLE", True)

    # 3. When both ops_implementation and explicit attn_implementation are passed at load time,
    # explicit attn_implementation wins (verified BEFORE mocking FA2 so FA2 would fail on CPU).
    for cfg_arg in (None, gpu_cfg, gpu_cfg_dict):
        both_kwargs = {"config": cfg_arg} if cfg_arg is not None else {}
        loaded_both = QwenImageTransformer2DModel.from_pretrained(
            ckpt_dir,
            ops_implementation={"attn_implementation": "veomni_flash_attention_2"},
            attn_implementation="sdpa",
            **both_kwargs,
        )
        assert loaded_both.config._attn_implementation == "sdpa"
        assert loaded_both.config.ops_config.attn_implementation == "sdpa"
        for block in loaded_both.transformer_blocks:
            assert block.attn.processor.veomni_attn.impl == "sdpa"
            assert block.attn.processor.veomni_attn_masked is block.attn.processor.veomni_attn
            assert block.attn.processor.config._attn_implementation == "sdpa"

    # 4. Explicit ops_implementation / attn_implementation overrides bind to both config and processor.
    # Ensure VeomniOp can resolve veomni_flash_attention_2 even on CPU-only test runners.
    # The intern key is ``(op, variant, impl, kwargs)``; the trailing empty tuple is a
    # row with no arguments, which is what the model builds for attention.
    fa2_handle = SimpleNamespace(op="attention", variant="standard", impl="veomni_flash_attention_2")
    sdpa_handle = VeomniOp("attention", "standard", "veomni_sdpa")
    monkeypatch.setitem(VeomniOp._intern, ("attention", "standard", "veomni_flash_attention_2", ()), fa2_handle)

    loaded_fa2 = QwenImageTransformer2DModel.from_pretrained(
        ckpt_dir,
        ops_implementation={"attn_implementation": "veomni_flash_attention_2"},
    )
    assert loaded_fa2.config.ops_config.attn_implementation == "veomni_flash_attention_2"
    for block in loaded_fa2.transformer_blocks:
        assert block.attn.processor.veomni_attn.impl == "veomni_flash_attention_2"
        assert block.attn.processor.veomni_attn_masked is block.attn.processor.veomni_attn
        assert block.attn.processor.config._attn_implementation == "veomni_flash_attention_2"

    loaded_kwarg = QwenImageTransformer2DModel.from_pretrained(
        ckpt_dir,
        attn_implementation="veomni_flash_attention_2",
    )
    assert loaded_kwarg.config.ops_config.attn_implementation == "veomni_flash_attention_2"
    assert loaded_kwarg.transformer_blocks[0].attn.processor.veomni_attn.impl == "veomni_flash_attention_2"

    loaded_sdpa = QwenImageTransformer2DModel.from_pretrained(
        ckpt_dir,
        ops_implementation=_sdpa_ops_config(),
    )
    assert loaded_sdpa.config.ops_config.attn_implementation == "veomni_sdpa"
    for block in loaded_sdpa.transformer_blocks:
        assert block.attn.processor.veomni_attn.impl == "veomni_sdpa"
        assert block.attn.processor.veomni_attn_masked is block.attn.processor.veomni_attn
        assert block.attn.processor.config._attn_implementation == "veomni_sdpa"

    loaded_dict_sdpa = QwenImageTransformer2DModel.from_pretrained(
        ckpt_dir,
        ops_implementation={"attn_implementation": "sdpa"},
    )
    assert loaded_dict_sdpa.config.ops_config.attn_implementation == "veomni_sdpa"
    for block in loaded_dict_sdpa.transformer_blocks:
        assert block.attn.processor.veomni_attn is sdpa_handle
        assert block.attn.processor.veomni_attn_masked is sdpa_handle
        assert block.attn.processor.config._attn_implementation == "veomni_sdpa"


def _tiny_attn(*, heads: int, dim_head: int) -> SimpleNamespace:
    from torch import nn

    inner = heads * dim_head
    return SimpleNamespace(
        heads=heads,
        to_q=nn.Linear(inner, inner, bias=False),
        to_k=nn.Linear(inner, inner, bias=False),
        to_v=nn.Linear(inner, inner, bias=False),
        add_q_proj=nn.Linear(inner, inner, bias=False),
        add_k_proj=nn.Linear(inner, inner, bias=False),
        add_v_proj=nn.Linear(inner, inner, bias=False),
        to_out=[nn.Linear(inner, inner, bias=False)],
        to_add_out=nn.Linear(inner, inner, bias=False),
        norm_q=None,
        norm_k=None,
        norm_added_q=None,
        norm_added_k=None,
        layer_idx=0,
    )
