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

"""LTX 2.3 registry, integration, and numerical parity tests."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


# isort: off
# Import the package binder before the vendored top-level ``ltx_core`` modules.
from veomni.models.diffusers.ltx2_3.ltx_transformer import modeling_ltx2_3_transformer as ltx_modeling
from ltx_core.guidance.perturbations import BatchedPerturbationConfig
from ltx_core.model.transformer.attention import (
    Attention,
    AttentionFunction,
    MaskedAttentionFunction,
    VeomniLTXAttention,
    _hf_attention_mask,
)
from ltx_core.model.transformer.model import LTXModel
# isort: on

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import assert_outputs_and_grads_match, eager_ops_config
from tests.models.tiny_configs import tiny_ltx2_3_condition_config as _tiny_condition_config
from tests.models.tiny_configs import tiny_ltx2_3_config as _tiny_config
from tests.ops.tol import EAGER_ATOL, EAGER_GRAD_ATOL, EAGER_GRAD_RTOL, EAGER_RTOL
from veomni.ops import resolve_op
from veomni.utils.device import IS_CUDA_AVAILABLE, get_device_type


def _sdpa_ops_config() -> SimpleNamespace:
    """Portable LTX attention path. This family has no local eager forward."""
    ops = eager_ops_config()
    ops.attn_implementation = "sdpa"
    return ops


_VENDORED_ATTENTION_FORWARD = Attention.forward
_OFFICIAL_LTX_MODEL_FORWARD = LTXModel.forward
pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _official_attention_forward(self, *args, sp_valid_length=None, sp_context_length=None, **kwargs):
    # The shared transformer block always passes the Ulysses lengths. They stay None without SP.
    assert sp_valid_length is None and sp_context_length is None
    return _VENDORED_ATTENTION_FORWARD(self, *args, **kwargs)


class _MathSDPAAttention:
    """Independent SDPA reference. Does not go through ``VeomniLTXAttention``."""

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        heads: int,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, seq_q, inner = q.shape
        dim_head = inner // heads
        query = q.view(batch, seq_q, heads, dim_head).transpose(1, 2)
        key = k.view(batch, -1, heads, dim_head).transpose(1, 2)
        value = v.view(batch, -1, heads, dim_head).transpose(1, 2)
        attn_mask = None if mask is None else _hf_attention_mask(mask)
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask)
        return out.transpose(1, 2).reshape(batch, seq_q, heads * dim_head)


def _bind_math_sdpa(model: torch.nn.Module) -> None:
    math_attn = _MathSDPAAttention()
    for module in model.modules():
        if isinstance(module, Attention):
            module.attention_function = math_attn
            module.masked_attention_function = math_attn


def _call_rms(x: torch.Tensor, weight: torch.Tensor | None, ops: SimpleNamespace | None = None):
    cfg = _tiny_config()
    cfg._set_ops_implementation(ops if ops is not None else eager_ops_config())
    if weight is None:
        impl = cfg.ops_config.rms_norm_implementation
        return resolve_op("rms_norm", "unweighted", impl).wrapper(x, eps=1e-6)
    impl = cfg.ops_config.rms_norm_implementation
    return resolve_op("rms_norm", "standard", impl).wrapper(x, weight, eps=1e-6)


def _ltx_inputs() -> dict:
    return {
        "hidden_states": [torch.randn(1, 4, 1, 2, 2)],
        "timestep": [torch.tensor(0.5)],
        "encoder_hidden_states": [torch.randn(1, 3, 16)],
    }


def test_ltx2_3_condition_builds_from_registered_class_without_assets(monkeypatch):
    from veomni.models import MODELING_REGISTRY
    from veomni.models.diffusers.ltx2_3.ltx_condition import modeling_ltx2_3_condition

    monkeypatch.setattr(modeling_ltx2_3_condition.LTXVideoConditionModel, "_load_components", lambda self: None)

    model_class = MODELING_REGISTRY["LTXVideoConditionModel"]()
    model = model_class._from_config(_tiny_condition_config())

    assert type(model) is modeling_ltx2_3_condition.LTXVideoConditionModel
    assert model.config.model_type == "LTXVideoConditionModel"


def test_ltx2_3_eager_forward_and_backward_match_vendored_reference():
    torch.manual_seed(2)
    config = _tiny_config()
    config._set_ops_implementation(_sdpa_ops_config())
    official = ltx_modeling.LTXVideoTransformerModel(config)
    official.apply(official._init_weights)
    _bind_math_sdpa(official)
    ours = ltx_modeling.LTXVideoTransformerModel(config)
    ours.load_state_dict(official.state_dict())
    official_inputs = _ltx_inputs()
    ours_inputs = {key: [value.detach().clone() for value in values] for key, values in official_inputs.items()}

    previous_attention_forward = Attention.forward
    previous_ltx_model_forward = LTXModel.forward
    try:

        def call(model):
            if model is official:
                Attention.forward = _official_attention_forward
                LTXModel.forward = _OFFICIAL_LTX_MODEL_FORWARD
                inputs = official_inputs
            else:
                Attention.forward = ltx_modeling.LTXSPAttention_forward
                LTXModel.forward = ltx_modeling.LTXVideoModel_forward
                inputs = ours_inputs
            return model(**inputs).predictions[0]

        assert_outputs_and_grads_match(official, ours, call)
    finally:
        Attention.forward = previous_attention_forward
        LTXModel.forward = previous_ltx_model_forward


def test_ltx2_3_video_only_model_rejects_audio_input():
    config = _tiny_config()
    config._set_ops_implementation(_sdpa_ops_config())
    model = ltx_modeling.LTXVideoTransformerModel(config)
    with pytest.raises(ValueError, match="Audio is not enabled"):
        ltx_modeling.LTXVideoModel_forward(
            model,
            video=None,
            audio=object(),
            perturbations=BatchedPerturbationConfig.empty(1),
        )


def test_ltx2_3_rms_norm_matches_official():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 16, requires_grad=True)
    weight = torch.randn(16, requires_grad=True)
    official_x = x.detach().clone().requires_grad_(True)
    official_weight = weight.detach().clone().requires_grad_(True)

    ours = _call_rms(x, weight)
    official = F.rms_norm(official_x, (official_x.shape[-1],), weight=official_weight, eps=1e-6)
    torch.testing.assert_close(ours, official, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    ours.sum().backward()
    official.sum().backward()
    torch.testing.assert_close(x.grad, official_x.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    torch.testing.assert_close(weight.grad, official_weight.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def _explicit_unweighted_rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Unweighted RMS used by the LTX connector: ``x / sqrt(mean(x^2) + eps)``."""
    x_f = x.float()
    return x * torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps)


def test_ltx2_3_unweighted_rms_norm_matches_official():
    torch.manual_seed(1)
    x = torch.randn(2, 8, 16, requires_grad=True)
    official_x = x.detach().clone().requires_grad_(True)

    ours = _call_rms(x, None)
    official = F.rms_norm(official_x, (official_x.shape[-1],), weight=None, eps=1e-6)
    torch.testing.assert_close(ours, official, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    ours.sum().backward()
    official.sum().backward()
    torch.testing.assert_close(x.grad, official_x.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_ltx2_3_connector_forwards_use_explicit_unweighted_rms_eps():
    """Condition connector blocks must pass the required RMSNorm ``eps``.

    Zero-layer ``Embeddings1DConnector`` is only the final unweighted RMS.
    ``_BasicTransformerBlock1D`` also runs attention and FF after the same eps.
    """
    from veomni.models.diffusers.ltx2_3.ltx_core.text_encoders.gemma.embeddings_connector import (
        _UNWEIGHTED_RMS_NORM_EPS,
        Embeddings1DConnector,
        _BasicTransformerBlock1D,
    )

    assert _UNWEIGHTED_RMS_NORM_EPS == 1e-6
    # Small activations make 1e-6 and 1e-3 disagree, so the test pins eps.
    hidden = torch.full((1, 4, 8), 1e-4, dtype=torch.float32, requires_grad=True)
    expected = _explicit_unweighted_rms(hidden, _UNWEIGHTED_RMS_NORM_EPS)
    wrong_eps = _explicit_unweighted_rms(hidden, 1e-3)
    assert not torch.allclose(expected, wrong_eps, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    config = _tiny_config()
    config._set_ops_implementation(_sdpa_ops_config())
    connector = Embeddings1DConnector(
        attention_head_dim=4,
        num_attention_heads=2,
        num_layers=0,
        num_learnable_registers=None,
        config=config,
    )
    block = _BasicTransformerBlock1D(dim=8, heads=2, dim_head=4, config=config)

    connector_hidden = hidden.detach().clone().requires_grad_(True)
    connector_out, _ = connector(connector_hidden)
    torch.testing.assert_close(connector_out, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    connector_out.sum().backward()
    torch.testing.assert_close(
        connector_hidden.grad,
        torch.autograd.grad(expected.sum(), hidden)[0],
        atol=EAGER_GRAD_ATOL,
        rtol=EAGER_GRAD_RTOL,
    )

    block_hidden = hidden.detach().clone().requires_grad_(True)
    recorded_eps: list[float] = []
    bound = block.veomni_rms_norm_unweighted

    def _record_eps(x, *args, **kwargs):
        recorded_eps.append(kwargs["eps"])
        return bound(x, *args, **kwargs)

    block.veomni_rms_norm_unweighted = _record_eps
    block_out = block(block_hidden)
    assert recorded_eps == [_UNWEIGHTED_RMS_NORM_EPS, _UNWEIGHTED_RMS_NORM_EPS]
    assert torch.isfinite(block_out).all()
    block_out.sum().backward()
    assert block_hidden.grad is not None
    assert torch.isfinite(block_hidden.grad).all()


def test_ltx_automatic_to_callable_reads_ops_config():
    config = _tiny_config()
    config._set_ops_implementation(_sdpa_ops_config())
    adapter = AttentionFunction.AUTOMATIC.to_callable(config=config)
    masked = MaskedAttentionFunction.AUTOMATIC.to_callable(config=config)
    assert isinstance(adapter, VeomniLTXAttention)
    assert adapter.veomni_attn.impl == "veomni_sdpa"
    assert adapter.veomni_attn_masked is adapter.veomni_attn
    assert masked.veomni_attn.impl == "veomni_sdpa"
    assert masked.veomni_attn_masked is masked.veomni_attn


def test_ltx_sdpa_flash_to_callable_collapses_to_veomni_sdpa():
    adapter = AttentionFunction.SDPA_FLASH.to_callable()
    assert isinstance(adapter, VeomniLTXAttention)
    assert adapter.veomni_attn.impl == "veomni_sdpa"
    assert adapter.veomni_attn_masked is adapter.veomni_attn


def test_ltx_non_sdpa_masked_falls_back_to_veomni_sdpa(available_nvidia_ops):
    # This checks handle selection only; no NVIDIA kernel runs on CPU/NPU hosts.
    assert AttentionFunction.FLASH_ATTENTION_3.value == "flash_attention_3"
    adapter = VeomniLTXAttention("flex_attention")
    assert adapter.veomni_attn.impl == "flex_attention"
    assert adapter.veomni_attn_masked.impl == "veomni_sdpa"
    assert adapter.veomni_attn_masked is not adapter.veomni_attn
    assert adapter.masks_fall_back_to_sdpa
    assert not VeomniLTXAttention("sdpa").masks_fall_back_to_sdpa


def _dense_flash_forward(calls: list):
    """CPU stand-in for Transformers' ``_flash_attention_forward``: ``[B, S, H, D]`` in and out."""

    def forward(query, key, value, attention_mask, query_length, is_causal, softmax_scale=None, **kwargs):
        calls.append(kwargs["attn_implementation"])
        assert attention_mask is None and not is_causal and kwargs.get("cu_seq_lens_q") is None
        q, k, v = (t.transpose(1, 2) for t in (query, key, value))
        return F.scaled_dot_product_attention(q, k, v, scale=softmax_scale).transpose(1, 2)

    return forward


def _flash_ops_config() -> SimpleNamespace:
    ops = _sdpa_ops_config()
    ops.attn_implementation = "veomni_flash_attention_2"
    return ops


def test_ltx_flash_keeps_unmasked_calls_and_logs_the_masked_fallback(monkeypatch, available_nvidia_ops):
    """``available_nvidia_ops`` passes the registry's CUDA gates; only the kernel below the adapter is replaced."""
    import ltx_core.model.transformer.attention as ltx_attention

    from veomni.ops.kernels.attention.standard import flash as flash_backend

    flash_calls: list = []
    warnings: list = []
    monkeypatch.setattr(flash_backend, "_flash_attention_forward", _dense_flash_forward(flash_calls))
    monkeypatch.setattr(ltx_attention.logger, "warning_once", warnings.append)
    monkeypatch.setattr(Attention, "forward", ltx_modeling.LTXSPAttention_forward)
    monkeypatch.setattr(LTXModel, "forward", ltx_modeling.LTXVideoModel_forward)

    torch.manual_seed(3)
    config = _tiny_config()
    config._set_ops_implementation(_sdpa_ops_config())
    reference = ltx_modeling.LTXVideoTransformerModel(config)
    reference.apply(reference._init_weights)
    config._set_ops_implementation(_flash_ops_config())
    flash = ltx_modeling.LTXVideoTransformerModel(config)
    flash.load_state_dict(reference.state_dict())
    reference, flash = reference.bfloat16(), flash.bfloat16()

    inputs = {key: [value.bfloat16() for value in values] for key, values in _ltx_inputs().items()}
    counts = {}
    for name, context_mask in (("unmasked", None), ("partial", [torch.tensor([[1, 1, 0]])])):
        flash_calls.clear()
        warnings.clear()
        expected = reference(**inputs, context_mask=context_mask).predictions[0]
        actual = flash(**inputs, context_mask=context_mask).predictions[0]
        torch.testing.assert_close(actual, expected)
        assert set(flash_calls) == {"flash_attention_2"}
        counts[name] = len(flash_calls)
        assert bool(warnings) == (context_mask is not None)
        assert all("masked attention calls run through SDPA" in message for message in warnings)
    # Only the masked text cross-attention calls leave the flash row.
    assert 0 < counts["partial"] < counts["unmasked"]


def test_ltx_connector_registers_skip_their_all_zero_mask(monkeypatch, available_nvidia_ops):
    import ltx_core.model.transformer.attention as ltx_attention
    from ltx_core.text_encoders.gemma.embeddings_connector import Embeddings1DConnector

    from veomni.ops.kernels.attention.standard import flash as flash_backend

    flash_calls: list = []
    warnings: list = []
    monkeypatch.setattr(flash_backend, "_flash_attention_forward", _dense_flash_forward(flash_calls))
    monkeypatch.setattr(ltx_attention.logger, "warning_once", warnings.append)

    def connector(ops):
        torch.manual_seed(5)
        config = _tiny_config()
        config._set_ops_implementation(ops)
        return Embeddings1DConnector(
            attention_head_dim=4, num_attention_heads=2, num_layers=2, num_learnable_registers=2, config=config
        ).bfloat16()

    reference, flash = connector(_sdpa_ops_config()), connector(_flash_ops_config())
    hidden = torch.randn(1, 4, 8, dtype=torch.bfloat16)
    mask = torch.tensor([0.0, 0.0, 0.0, torch.finfo(torch.bfloat16).min], dtype=torch.bfloat16).view(1, 1, 1, 4)
    # Exactness premise: once the registers fill the padding, the bias the blocks would get is zero.
    _, filled = reference._replace_padded_with_learnable_registers(hidden, mask)
    assert not filled.any()

    expected, expected_mask = reference(hidden, mask)
    actual, actual_mask = flash(hidden, mask)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_mask, expected_mask)
    assert len(flash_calls) == 2 and not warnings


@pytest.mark.parametrize("registers", [2, None])
def test_ltx_condition_passes_no_context_mask_when_registers_fill_padding(monkeypatch, registers):
    from ltx_core.text_encoders.gemma.embeddings_connector import Embeddings1DConnector
    from ltx_core.text_encoders.gemma.embeddings_processor import EmbeddingsProcessor

    from veomni.models import MODELING_REGISTRY
    from veomni.models.diffusers.ltx2_3.ltx_condition import modeling_ltx2_3_condition

    monkeypatch.setattr(modeling_ltx2_3_condition.LTXVideoConditionModel, "_load_components", lambda self: None)
    config = _tiny_condition_config()
    config._set_ops_implementation(_sdpa_ops_config())
    model = MODELING_REGISTRY["LTXVideoConditionModel"]()._from_config(config)
    model.embeddings_processor = EmbeddingsProcessor(
        video_connector=Embeddings1DConnector(
            attention_head_dim=4, num_attention_heads=2, num_layers=1, num_learnable_registers=registers, config=config
        )
    )
    model.scheduler = modeling_ltx2_3_condition.LTX2Scheduler()
    out = model.process_condition(
        latents=[torch.randn(1, 4, 1, 2, 2)],
        context=[torch.randn(1, 4, 8)],
        context_mask=[torch.tensor([[1, 1, 1, 0]])],
    )
    (context_mask,) = out["context_mask"]
    if registers:
        assert context_mask is None
    else:
        # Without registers the connector's mask is passed on unchanged.
        assert torch.is_tensor(context_mask) and context_mask.shape == (1, 4)


def test_ltx_flash_rejects_full_precision_inputs_with_a_clear_error(monkeypatch, available_nvidia_ops):
    """Reject FP32 queries outside autocast, while honoring device-local autocast."""
    from transformers.integrations import flash_attention as hf_flash_backend

    query = torch.randn(1, 4, 16)
    for impl in ("flash_attention_2", "veomni_flash_attention_2"):
        adapter = VeomniLTXAttention(impl)
        with pytest.raises(ValueError, match="needs FP16/BF16 attention inputs"):
            adapter(query, query.bfloat16(), query.bfloat16(), heads=2)
        # Masked calls run through SDPA, which accepts FP32.
        assert adapter(query, query, query, heads=2, mask=torch.zeros(4, 4)).shape == (1, 4, 16)
    # Device-local autocast passes the FP32 guard.
    flash_calls: list = []
    monkeypatch.setattr(hf_flash_backend, "_flash_attention_forward", _dense_flash_forward(flash_calls))
    with torch.amp.autocast(query.device.type, dtype=torch.bfloat16):
        out = VeomniLTXAttention("flash_attention_2")(query, query, query, heads=2)
    assert out.shape == (1, 4, 16)
    assert flash_calls == ["flash_attention_2"]


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.parametrize("impl", ["flash_attention_2", "veomni_flash_attention_2"])
def test_ltx_real_local_flash_matches_sdpa(monkeypatch, impl):
    """Run real local FlashAttention-2 forward/backward on GPU against SDPA for DiT and connector."""
    if not IS_CUDA_AVAILABLE or torch.version.hip is not None or importlib.util.find_spec("flash_attn") is None:
        pytest.skip("requires NVIDIA CUDA and local flash_attn")

    import ltx_core.model.transformer.attention as ltx_attention
    from ltx_core.text_encoders.gemma.embeddings_connector import Embeddings1DConnector

    warnings: list = []
    monkeypatch.setattr(ltx_attention.logger, "warning_once", warnings.append)
    monkeypatch.setattr(Attention, "forward", ltx_modeling.LTXSPAttention_forward)
    monkeypatch.setattr(LTXModel, "forward", ltx_modeling.LTXVideoModel_forward)

    device = torch.device(get_device_type())
    dtype = torch.bfloat16
    torch.manual_seed(11)

    config = _tiny_config()
    config._set_ops_implementation(_sdpa_ops_config())
    reference = ltx_modeling.LTXVideoTransformerModel(config).to(device=device, dtype=dtype)
    reference.apply(reference._init_weights)

    flash_ops = _sdpa_ops_config()
    flash_ops.attn_implementation = impl
    config._set_ops_implementation(flash_ops)
    flash_model = ltx_modeling.LTXVideoTransformerModel(config).to(device=device, dtype=dtype)
    flash_model.load_state_dict(reference.state_dict())

    inputs = {key: [value.to(device=device, dtype=dtype) for value in values] for key, values in _ltx_inputs().items()}
    all_ones_mask = [torch.ones(1, 3, device=device, dtype=torch.long)]

    # Unmasked FA2 matches pre-PR SDPA with an all-ones context mask (forward + backward) with no warning.
    reference.zero_grad(set_to_none=True)
    flash_model.zero_grad(set_to_none=True)
    ref_out = reference(**inputs, context_mask=all_ones_mask).predictions[0]
    act_out = flash_model(**inputs, context_mask=None).predictions[0]
    torch.testing.assert_close(act_out, ref_out, atol=2e-2, rtol=2e-2)
    assert not warnings

    grad = torch.randn_like(ref_out)
    ref_out.backward(grad)
    act_out.backward(grad)
    for (name, ref_p), (_, act_p) in zip(reference.named_parameters(), flash_model.named_parameters()):
        if ref_p.grad is not None:
            torch.testing.assert_close(act_p.grad, ref_p.grad, atol=2e-2, rtol=2e-2, msg=f"grad mismatch for {name}")

    # A partial context mask falls back to SDPA and logs once.
    partial_mask = [torch.tensor([[1, 1, 0]], device=device)]
    with torch.no_grad():
        ref_partial = reference(**inputs, context_mask=partial_mask).predictions[0]
        act_partial = flash_model(**inputs, context_mask=partial_mask).predictions[0]
    torch.testing.assert_close(act_partial, ref_partial, atol=2e-2, rtol=2e-2)
    assert warnings and all("masked attention calls run through SDPA" in msg for msg in warnings)

    # Register-filled Embeddings1DConnector stays on real FA2 with no warning and matches SDPA.
    warnings.clear()
    torch.manual_seed(13)
    conn_ref_cfg = _tiny_config()
    conn_ref_cfg._set_ops_implementation(_sdpa_ops_config())
    conn_ref = Embeddings1DConnector(
        attention_head_dim=8, num_attention_heads=2, num_layers=2, num_learnable_registers=4, config=conn_ref_cfg
    ).to(device=device, dtype=dtype)

    conn_fa_cfg = _tiny_config()
    conn_fa_cfg._set_ops_implementation(flash_ops)
    conn_fa = Embeddings1DConnector(
        attention_head_dim=8, num_attention_heads=2, num_layers=2, num_learnable_registers=4, config=conn_fa_cfg
    ).to(device=device, dtype=dtype)
    conn_fa.load_state_dict(conn_ref.state_dict())

    hidden_ref = torch.randn(1, 8, 16, device=device, dtype=dtype, requires_grad=True)
    hidden_fa = hidden_ref.detach().clone().requires_grad_(True)
    add_mask = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.0, torch.finfo(dtype).min, torch.finfo(dtype).min, torch.finfo(dtype).min],
        device=device,
        dtype=dtype,
    ).view(1, 1, 1, 8)
    out_ref, mask_ref = conn_ref(hidden_ref, add_mask)
    out_fa, mask_fa = conn_fa(hidden_fa, add_mask)
    torch.testing.assert_close(out_fa, out_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(mask_fa, mask_ref)
    assert not warnings
    conn_grad = torch.randn_like(out_ref)
    out_ref.backward(conn_grad)
    out_fa.backward(conn_grad)
    torch.testing.assert_close(hidden_fa.grad, hidden_ref.grad, atol=2e-2, rtol=2e-2)


def test_ltx_automatic_eager_binds_registered_eager():
    config = _tiny_config()
    config._set_ops_implementation(eager_ops_config())
    adapter = AttentionFunction.AUTOMATIC.to_callable(config=config)
    masked = MaskedAttentionFunction.AUTOMATIC.to_callable(config=config)
    assert adapter.veomni_attn.impl == "veomni_eager"
    assert adapter.veomni_attn_masked is adapter.veomni_attn
    assert masked.veomni_attn.impl == "veomni_eager"


def test_ltx_adapter_expands_mask_and_skips_ulysses():
    adapter = VeomniLTXAttention("sdpa")
    captured: dict = {}

    def record(_module, query, _key, _value, attention_mask=None, **kwargs):
        captured["query_shape"] = tuple(query.shape)
        captured["attention_mask"] = attention_mask
        captured["skip_ulysses"] = kwargs.get("skip_ulysses")
        return query.transpose(1, 2), None

    adapter.veomni_attn = record
    adapter.veomni_attn_masked = record
    query = torch.randn(1, 4, 16)
    key = torch.randn(1, 4, 16)
    value = torch.randn(1, 4, 16)

    out = adapter(query, key, value, heads=2)
    assert out.shape == (1, 4, 16)
    assert captured["query_shape"] == (1, 2, 4, 8)
    assert captured["attention_mask"] is None
    assert captured["skip_ulysses"] is True

    mask = torch.ones(4, 4)
    out = adapter(query, key, value, heads=2, mask=mask)
    assert out.shape == (1, 4, 16)
    assert captured["attention_mask"] is not None
    assert tuple(captured["attention_mask"].shape) == (1, 1, 4, 4)
    assert captured["attention_mask"].dtype == mask.dtype
    assert captured["skip_ulysses"] is True


def test_ltx_adapter_matches_sdpa():
    adapter = VeomniLTXAttention("sdpa")
    torch.manual_seed(0)
    query = torch.randn(2, 6, 16, requires_grad=True)
    key = torch.randn(2, 6, 16, requires_grad=True)
    value = torch.randn(2, 6, 16, requires_grad=True)
    heads = 2
    dim_head = 8
    q_ref = query.detach().clone().requires_grad_(True)
    k_ref = key.detach().clone().requires_grad_(True)
    v_ref = value.detach().clone().requires_grad_(True)

    out = adapter(query, key, value, heads)
    query_h = q_ref.view(2, 6, heads, dim_head).transpose(1, 2)
    key_h = k_ref.view(2, 6, heads, dim_head).transpose(1, 2)
    value_h = v_ref.view(2, 6, heads, dim_head).transpose(1, 2)
    ref = F.scaled_dot_product_attention(query_h, key_h, value_h)
    ref = ref.transpose(1, 2).reshape(2, 6, 16)
    torch.testing.assert_close(out, ref, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    grad = torch.randn_like(out)
    out.backward(grad)
    ref.backward(grad.clone())
    torch.testing.assert_close(query.grad, q_ref.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    torch.testing.assert_close(key.grad, k_ref.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    torch.testing.assert_close(value.grad, v_ref.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_ltx_core_rebinds_away_from_another_copy(tmp_path):
    fake_root = tmp_path / "fake_ltx"
    fake_pkg = fake_root / "ltx_core"
    fake_pkg.mkdir(parents=True)
    (fake_pkg / "__init__.py").write_text("")
    (fake_pkg / "utils.py").write_text("MARKER = 'fake'\n")

    saved_path = list(sys.path)
    saved_modules = {
        name: sys.modules[name] for name in list(sys.modules) if name == "ltx_core" or name.startswith("ltx_core.")
    }
    sys.path.insert(0, str(fake_root))
    try:
        for name in list(saved_modules):
            sys.modules.pop(name, None)
        fake_utils = importlib.import_module("ltx_core.utils")
        assert fake_utils.MARKER == "fake"

        binder = importlib.import_module("veomni.models.diffusers.ltx2_3.ltx_core")
        importlib.reload(binder)
        bound_utils = importlib.import_module("ltx_core.utils")
        package_utils = importlib.import_module("veomni.models.diffusers.ltx2_3.ltx_core.utils")
        assert bound_utils.__file__ == package_utils.__file__
        assert not hasattr(bound_utils, "MARKER")
    finally:
        sys.path[:] = saved_path
        for name in list(sys.modules):
            if name == "ltx_core" or name.startswith("ltx_core."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


def test_ltx_save_preserves_module_ops(tmp_path):
    import json

    config = _tiny_config()
    config._set_ops_implementation(eager_ops_config())
    model = ltx_modeling.LTXVideoTransformerModel(config)
    model.save_pretrained(tmp_path)
    assert json.loads((tmp_path / "config.json").read_text())["ops_implementation"] == config.ops_implementation
    assert type(config).from_pretrained(tmp_path).ops_implementation == config.ops_implementation


def test_ltx2_3_interleaved_rope_sp_uses_dynamic_seq_dim(monkeypatch):
    from ltx_core.model.transformer.transformer import TransformerArgs

    recorded_slice_dims = []

    def fake_slice(tensor, dim, group):
        recorded_slice_dims.append((tuple(tensor.shape), dim))
        return tensor.narrow(dim, 0, tensor.shape[dim] // 2)

    monkeypatch.setattr(ltx_modeling, "slice_input_tensor", fake_slice)

    # 3D INTERLEAVED RoPE has shape (B, T, D); sequence axis is dim=1 (= ndim - 2).
    x = torch.randn(1, 6, 8)
    pe_3d = (torch.randn(1, 6, 8), torch.randn(1, 6, 8))
    cross_pe_3d = (torch.randn(1, 6, 8), torch.randn(1, 6, 8))
    args = TransformerArgs(
        x=x,
        context=torch.randn(1, 4, 8),
        context_mask=None,
        timesteps=torch.randn(1, 6, 8),
        embedded_timestep=torch.randn(1, 8),
        positional_embeddings=pe_3d,
        cross_positional_embeddings=cross_pe_3d,
        cross_scale_shift_timestep=None,
        cross_gate_timestep=None,
        enabled=True,
    )

    sliced = ltx_modeling._slice_transformer_args_for_sp(args, group=None)
    assert sliced.x.shape == (1, 3, 8)
    assert sliced.positional_embeddings[0].shape == (1, 3, 8)
    assert sliced.cross_positional_embeddings[0].shape == (1, 3, 8)
    assert ((1, 6, 8), 1) in recorded_slice_dims

    # Also verify cross-attention k_pe gather in LTXSPAttention_forward uses dim = t.ndim - 2.
    gather_calls = []

    def fake_gather(tensor, gather_dim, padding_dim, unpad_dim_size):
        gather_calls.append((tuple(tensor.shape), gather_dim, padding_dim, unpad_dim_size))
        return torch.cat([tensor, tensor], dim=gather_dim).narrow(gather_dim, 0, unpad_dim_size)

    monkeypatch.setattr(ltx_modeling, "gather_outputs", fake_gather)
    monkeypatch.setattr(
        ltx_modeling,
        "get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=True, ulysses_group=None, ulysses_size=2),
    )

    dummy_attn = SimpleNamespace(
        to_v=lambda t: t,
        to_q=lambda t: t,
        to_k=lambda t: t,
        preattention_function=lambda q, k, *_a: (q, k),
        attention_function=lambda q, k, v, _h: q,
        heads=2,
        dim_head=4,
        to_gate_logits=None,
        to_out=lambda t: t,
    )
    k_pe_3d = (torch.randn(1, 3, 8), torch.randn(1, 3, 8))
    out = ltx_modeling.LTXSPAttention_forward(
        dummy_attn,
        x=torch.randn(1, 3, 8),
        context=torch.randn(1, 3, 8),
        k_pe=k_pe_3d,
        sp_context_length=6,
    )
    assert out.shape == (1, 3, 8)
    assert gather_calls == [((1, 3, 8), 1, 1, 6), ((1, 3, 8), 1, 1, 6), ((1, 3, 8), 1, 1, 6)]
