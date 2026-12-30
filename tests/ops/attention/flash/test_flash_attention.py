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

"""Flash attention adapter contract."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.ops.attention.utils import UlyssesHelperRecorder
from tests.ops.tol import ATTN_ATOL, ATTN_GRAD_ATOL, ATTN_GRAD_RTOL, ATTN_RTOL
from tests.ops.utils import is_nvidia_cuda_available
from veomni.ops import OP_REGISTRY, VeomniOp, resolve_op
from veomni.ops.kernels.attention.standard import flash as flash_backend
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE, get_device_type


class _FakeAttentionModule(nn.Module):
    def __init__(self, implementation: str):
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation=implementation)
        self.is_causal = True
        self.layer_idx = 7
        self.proj = nn.Linear(4, 4)


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="FlashAttention 2 needs a CUDA GPU")
def test_registered_fa2_adapter_matches_sdpa_with_mla_value_dim_and_gradients():
    """Exercise the complete facade/adapter/FA2 path, including MLA padding."""
    try:
        __import__("flash_attn")
    except Exception as exc:
        pytest.skip(f"flash-attn is not available: {exc}")

    torch.manual_seed(17)
    batch, heads, seq_len, head_dim, value_head_dim = 2, 4, 32, 64, 32
    tensors = (
        torch.randn(batch, heads, seq_len, head_dim, device="cuda", dtype=torch.float16),
        torch.randn(batch, heads, seq_len, head_dim, device="cuda", dtype=torch.float16),
        torch.randn(batch, heads, seq_len, value_head_dim, device="cuda", dtype=torch.float16),
    )
    q_fa, k_fa, v_fa = (tensor.detach().requires_grad_(True) for tensor in tensors)
    q_ref, k_ref, v_ref = (tensor.detach().requires_grad_(True) for tensor in tensors)
    scale = 0.17

    adapter = resolve_op("attention", "standard", "veomni_flash_attention_2").wrapper
    actual, attention_weights = adapter(
        _FakeAttentionModule("veomni_flash_attention_2"),
        q_fa,
        k_fa,
        v_fa,
        None,
        dropout=0.0,
        scaling=scale,
        is_causal=True,
        skip_ulysses=True,
    )
    expected = F.scaled_dot_product_attention(
        q_ref,
        k_ref,
        v_ref,
        dropout_p=0.0,
        is_causal=True,
        scale=scale,
    ).transpose(1, 2)

    assert attention_weights is None
    assert actual.shape == (batch, seq_len, heads, value_head_dim)
    torch.testing.assert_close(actual.float(), expected.float(), atol=ATTN_ATOL, rtol=ATTN_RTOL)

    grad_output = torch.randn_like(actual)
    actual.backward(grad_output)
    expected.backward(grad_output)
    for actual_input, expected_input in zip((q_fa, k_fa, v_fa), (q_ref, k_ref, v_ref), strict=True):
        torch.testing.assert_close(
            actual_input.grad.float(),
            expected_input.grad.float(),
            atol=ATTN_GRAD_ATOL,
            rtol=ATTN_GRAD_RTOL,
        )


@pytest.mark.parametrize(
    ("implementation", "package"),
    (
        ("veomni_flash_attention_3", "flash_attn_interface"),
        ("veomni_flash_attention_4", "flash_attn.cute"),
    ),
)
def test_registered_fa3_fa4_adapters_match_sdpa_with_gqa_and_gradients(implementation, package):
    """Exercise each real SM90 backend through the registered VeOmni adapter."""
    if not is_nvidia_cuda_available(min_cc=90):
        pytest.skip("FlashAttention 3 and 4 numerical parity requires SM90 or later")
    pytest.importorskip(package)

    torch.manual_seed(23)
    batch, query_heads, kv_heads, seq_len, head_dim = 2, 4, 2, 32, 64
    tensors = (
        torch.randn(batch, query_heads, seq_len, head_dim, device="cuda", dtype=torch.bfloat16),
        torch.randn(batch, kv_heads, seq_len, head_dim, device="cuda", dtype=torch.bfloat16),
        torch.randn(batch, kv_heads, seq_len, head_dim, device="cuda", dtype=torch.bfloat16),
    )
    q_fa, k_fa, v_fa = (tensor.detach().requires_grad_(True) for tensor in tensors)
    q_ref, k_ref, v_ref = (tensor.detach().requires_grad_(True) for tensor in tensors)
    scale = 0.17

    adapter = resolve_op("attention", "standard", implementation).wrapper
    actual, attention_weights = adapter(
        _FakeAttentionModule(implementation),
        q_fa,
        k_fa,
        v_fa,
        None,
        dropout=0.0,
        scaling=scale,
        is_causal=True,
        skip_ulysses=True,
    )
    with sdpa_kernel(backends=[SDPBackend.MATH]):
        expected = F.scaled_dot_product_attention(
            q_ref,
            k_ref,
            v_ref,
            dropout_p=0.0,
            is_causal=True,
            scale=scale,
            enable_gqa=True,
        ).transpose(1, 2)

    assert attention_weights is None
    torch.testing.assert_close(actual.float(), expected.float(), atol=ATTN_ATOL, rtol=ATTN_RTOL)
    grad_output = torch.randn_like(actual)
    actual.backward(grad_output)
    expected.backward(grad_output)
    for name, actual_input, expected_input in zip(
        ("query", "key", "value"), (q_fa, k_fa, v_fa), (q_ref, k_ref, v_ref), strict=True
    ):
        torch.testing.assert_close(
            actual_input.grad.float(),
            expected_input.grad.float(),
            atol=ATTN_GRAD_ATOL,
            rtol=ATTN_GRAD_RTOL,
            msg=lambda message, tensor_name=name: f"{tensor_name}: {message}",
        )


def test_registered_fa4_adapter_matches_attention_sink_reference_and_gradients():
    """Compare FA4 sink-softmax forward and QKV grads. Sink grads are not implemented."""
    if not is_nvidia_cuda_available(min_cc=90):
        pytest.skip("FlashAttention 4 sink parity requires SM90 or later")
    pytest.importorskip("flash_attn.cute")

    torch.manual_seed(29)
    batch, heads, seq_len, head_dim = 2, 4, 32, 64
    tensors = (
        torch.randn(batch, heads, seq_len, head_dim, device="cuda", dtype=torch.bfloat16),
        torch.randn(batch, heads, seq_len, head_dim, device="cuda", dtype=torch.bfloat16),
        torch.randn(batch, heads, seq_len, head_dim, device="cuda", dtype=torch.bfloat16),
        torch.randn(heads, device="cuda", dtype=torch.bfloat16),
    )
    q_fa, k_fa, v_fa, sinks_fa = (tensor.detach().requires_grad_(True) for tensor in tensors)
    q_ref, k_ref, v_ref, sinks_ref = (tensor.detach().requires_grad_(True) for tensor in tensors)
    scale = head_dim**-0.5

    adapter = resolve_op("attention", "standard", "veomni_flash_attention_4").wrapper
    actual, _ = adapter(
        _FakeAttentionModule("veomni_flash_attention_4"),
        q_fa,
        k_fa,
        v_fa,
        None,
        dropout=0.0,
        scaling=scale,
        is_causal=True,
        s_aux=sinks_fa,
        skip_ulysses=True,
    )

    logits = torch.einsum("bhqd,bhkd->bhqk", q_ref.float(), k_ref.float()) * scale
    causal_mask = torch.ones(seq_len, seq_len, device="cuda", dtype=torch.bool).tril()
    logits = logits.masked_fill(~causal_mask, -torch.inf)
    sink_logits = sinks_ref.float().view(1, heads, 1, 1).expand(batch, heads, seq_len, 1)
    probabilities = torch.softmax(torch.cat((logits, sink_logits), dim=-1), dim=-1)[..., :-1]
    expected = torch.einsum("bhqk,bhkd->bhqd", probabilities, v_ref.float()).to(torch.bfloat16).transpose(1, 2)

    torch.testing.assert_close(actual.float(), expected.float(), atol=ATTN_ATOL, rtol=ATTN_RTOL)
    grad_output = torch.randn_like(actual)
    actual.backward(grad_output)
    expected.backward(grad_output)
    for name, actual_input, expected_input in zip(
        ("query", "key", "value"),
        (q_fa, k_fa, v_fa),
        (q_ref, k_ref, v_ref),
        strict=True,
    ):
        torch.testing.assert_close(
            actual_input.grad.float(),
            expected_input.grad.float(),
            atol=ATTN_GRAD_ATOL,
            rtol=ATTN_GRAD_RTOL,
            msg=lambda message, tensor_name=name: f"{tensor_name}: {message}",
        )
    # flash-attn 4.0.0b16 applies learnable_sink in FlashAttnFunc.forward, then
    # returns only dq, dk, dv from backward. The sink tensor is unused in
    # save_for_backward, so autograd leaves sinks.grad as None.
    assert sinks_fa.grad is None
    assert sinks_ref.grad is not None


@pytest.mark.parametrize(
    ("selected", "expected_backend"),
    (
        ("veomni_flash_attention_2", "flash_attention_2"),
        ("veomni_flash_attention_2_hub", "veomni_flash_attention_2_hub"),
        ("veomni_flash_attention_3", "flash_attention_3"),
        ("veomni_flash_attention_3_hub", "veomni_flash_attention_3_hub"),
        ("veomni_flash_attention_4", "veomni_flash_attention_4"),
        ("veomni_flash_attention_aiter", "veomni_flash_attention_aiter"),
    ),
)
def test_selected_flash_row_pins_backend_when_module_config_differs(monkeypatch, selected, expected_backend):
    """Registry/HF selection, not module config, decides the flash vendor token."""
    captured = {}

    def replacement_backend(query, key, value, attention_mask, **kwargs):
        captured["attn_implementation"] = kwargs["attn_implementation"]
        return query

    monkeypatch.setattr(flash_backend, "_flash_attention_forward", replacement_backend)
    monkeypatch.setattr(flash_backend, "should_apply_ulysses", lambda *, skip_ulysses=False: False)
    wrapper = next(
        entry.wrapper for entry in OP_REGISTRY.list_entries("attention", "standard") if entry.impl == selected
    )
    query = torch.randn(1, 2, 3, 4, dtype=torch.float16)

    wrapper(
        _FakeAttentionModule("eager"),
        query,
        query,
        query,
        None,
        skip_ulysses=True,
    )

    assert captured["attn_implementation"] == expected_backend


def test_flash_attention_preserves_layout_and_backend_contract(monkeypatch):
    captured = {}

    def replacement_backend(query, key, value, attention_mask, **kwargs):
        captured.update(query=query, key=key, value=value, attention_mask=attention_mask, kwargs=kwargs)
        return query + 1

    monkeypatch.setattr(flash_backend, "_flash_attention_forward", replacement_backend)
    monkeypatch.setattr(flash_backend, "should_apply_ulysses", lambda *, skip_ulysses=False: False)

    module = _FakeAttentionModule("veomni_flash_attention_2")
    query = torch.randn(2, 4, 3, 4, dtype=torch.float16)
    key = torch.randn(2, 2, 3, 4, dtype=torch.float16)
    value = torch.randn(2, 2, 3, 4, dtype=torch.float16)
    attention_mask = torch.ones(2, 1, 3, 3, dtype=torch.bool)
    marker = object()

    output, attention_weights = flash_backend.flash_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=0.25,
        scaling=0.5,
        sliding_window=16,
        softcap=30.0,
        is_causal=False,
        contract_marker=marker,
    )

    torch.testing.assert_close(captured["query"], query.transpose(1, 2))
    torch.testing.assert_close(captured["key"], key.transpose(1, 2))
    torch.testing.assert_close(captured["value"], value.transpose(1, 2))
    assert captured["attention_mask"] is attention_mask
    backend_kwargs = captured["kwargs"]
    assert backend_kwargs["query_length"] == query.shape[2]
    assert backend_kwargs["is_causal"] is False
    assert backend_kwargs["dropout"] == 0.25
    assert backend_kwargs["softmax_scale"] == 0.5
    assert backend_kwargs["sliding_window"] == 16
    assert backend_kwargs["softcap"] == 30.0
    assert backend_kwargs["use_top_left_mask"] is False
    assert backend_kwargs["attn_implementation"] == "flash_attention_2"
    assert backend_kwargs["layer_idx"] == module.layer_idx
    assert backend_kwargs["contract_marker"] is marker
    assert output.shape == (2, 3, 4, 4)
    torch.testing.assert_close(output, query.transpose(1, 2) + 1)
    assert attention_weights is None


@pytest.mark.parametrize("device_type", sorted({"cpu", get_device_type()}))
def test_flash_attention_fp32_query_follows_autocast_of_the_query_device(monkeypatch, device_type):
    """An fp32 query under autocast must be cast to that device's autocast dtype.

    ``torch.is_autocast_enabled()`` without a device only reflects CUDA autocast, so this
    used to fall through to the fp32 ``Linear`` weight dtype on every non-CUDA backend (XPU, NPU, CPU).
    """
    captured = {}

    def replacement_backend(query, key, value, attention_mask, **kwargs):
        captured.update(kwargs)
        return query

    monkeypatch.setattr(flash_backend, "_flash_attention_forward", replacement_backend)
    monkeypatch.setattr(flash_backend, "should_apply_ulysses", lambda *, skip_ulysses=False: False)

    module = _FakeAttentionModule("veomni_flash_attention_2")  # fp32 Linear weight: the fallback dtype
    query = torch.randn(2, 4, 3, 4, dtype=torch.float32, device=device_type)
    key, value = query.clone(), query.clone()

    flash_backend.flash_attention_forward(module, query, key, value, None)
    assert captured["target_dtype"] == torch.float32  # no autocast: weight dtype

    with torch.autocast(device_type, dtype=torch.bfloat16):
        flash_backend.flash_attention_forward(module, query, key, value, None)
    assert captured["target_dtype"] == torch.bfloat16


def test_flash_attention_delegates_active_ulysses_to_shared_helpers(monkeypatch):
    group = object()
    state = SimpleNamespace(ulysses_group=group, ulysses_size=2)
    recorder = UlyssesHelperRecorder()

    def fake_flash(query, key, value, attention_mask, **kwargs):
        recorder.calls.append(("backend", query, key, value, attention_mask, kwargs))
        return query

    monkeypatch.setattr(flash_backend, "get_parallel_state", lambda: state)
    monkeypatch.setattr(flash_backend, "should_apply_ulysses", lambda *, skip_ulysses=False: not skip_ulysses)
    monkeypatch.setattr(flash_backend, "prepare_ulysses_qkv", recorder.prepare)
    monkeypatch.setattr(flash_backend, "slice_ulysses_head_auxiliary", recorder.slice_auxiliary)
    monkeypatch.setattr(flash_backend, "restore_ulysses_output", recorder.restore)
    monkeypatch.setattr(flash_backend, "_flash_attention_forward", fake_flash)
    query = torch.randn(1, 4, 5, 8, dtype=torch.float16)
    auxiliary = torch.arange(4, dtype=torch.float16)

    output, _ = flash_backend.flash_attention_forward(
        _FakeAttentionModule("veomni_flash_attention_2"),
        query,
        query[:, :2],
        query[:, :2],
        attention_mask=None,
        s_aux=auxiliary,
    )

    assert [call[0] for call in recorder.calls] == ["prepare", "slice", "backend", "restore"]
    assert recorder.calls[0][1].shape == (1, 5, 4, 8)
    assert recorder.calls[0][4:] == (group, 2)
    torch.testing.assert_close(recorder.calls[2][-1]["s_aux"], auxiliary[:2])
    assert output.shape == (1, 5, 2, 8)


def test_flash_attention_skip_ulysses_skips_exchange_and_is_not_forwarded(monkeypatch):
    captured = {}

    def fake_flash(query, key, value, attention_mask, **kwargs):
        captured["kwargs"] = kwargs
        return query

    monkeypatch.setattr(flash_backend, "should_apply_ulysses", lambda *, skip_ulysses=False: not skip_ulysses)
    monkeypatch.setattr(
        flash_backend,
        "prepare_ulysses_qkv",
        lambda *args, **kwargs: pytest.fail("skip_ulysses must not exchange QKV"),
    )
    monkeypatch.setattr(flash_backend, "_flash_attention_forward", fake_flash)
    query = torch.randn(1, 4, 5, 8, dtype=torch.float16)

    flash_backend.flash_attention_forward(
        _FakeAttentionModule("veomni_flash_attention_2"),
        query,
        query[:, :2],
        query[:, :2],
        attention_mask=None,
        skip_ulysses=True,
        contract_marker=object(),
    )
    assert "skip_ulysses" not in captured["kwargs"]


def test_flash_attention_exchanges_when_async_enabled_unless_skipped(monkeypatch):
    """Global async must not disable vision-style sync Ulysses."""
    from veomni.ops.kernels.attention import ulysses as ulysses_backend

    group = object()
    state = SimpleNamespace(ulysses_group=group, ulysses_size=2, async_enabled=True)
    recorder = UlyssesHelperRecorder()

    def fake_flash(query, key, value, attention_mask, **kwargs):
        recorder.calls.append(("backend", query.shape))
        return query

    monkeypatch.setattr(ulysses_backend, "get_parallel_state", lambda: state)
    monkeypatch.setattr(flash_backend, "get_parallel_state", lambda: state)
    monkeypatch.setattr(flash_backend, "prepare_ulysses_qkv", recorder.prepare)
    monkeypatch.setattr(flash_backend, "restore_ulysses_output", recorder.restore)
    monkeypatch.setattr(flash_backend, "_flash_attention_forward", fake_flash)
    query = torch.randn(1, 4, 4, 16, dtype=torch.float16)

    flash_backend.flash_attention_forward(
        _FakeAttentionModule("veomni_flash_attention_2"),
        query,
        query,
        query,
        attention_mask=None,
    )
    assert [call[0] for call in recorder.calls] == ["prepare", "backend", "restore"]

    recorder.calls.clear()
    flash_backend.flash_attention_forward(
        _FakeAttentionModule("veomni_flash_attention_2"),
        query,
        query,
        query,
        attention_mask=None,
        skip_ulysses=True,
    )
    assert [call[0] for call in recorder.calls] == ["backend"]


def test_varlen_flash_attn_padded_input_matches_unpadded():
    """Pin the vendor contract used when packed inputs retain padded tails."""
    if not IS_CUDA_AVAILABLE or torch.version.hip is not None:
        pytest.skip("FlashAttention varlen requires an NVIDIA CUDA GPU")
    try:
        from flash_attn import flash_attn_varlen_func
    except Exception as exc:
        pytest.skip(f"flash-attn is not available: {exc}")

    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.float16
    seqlens = torch.tensor([5, 7], dtype=torch.int32, device=device)
    cu_seqlens = torch.nn.functional.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0), value=0)
    max_seqlen = int(seqlens.max().item())
    total_tokens = int(cu_seqlens[-1].item())
    padded_tokens = total_tokens + 4
    nheads, head_dim = 4, 8
    q = torch.randn(total_tokens, nheads, head_dim, device=device, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    padding = torch.zeros(padded_tokens - total_tokens, nheads, head_dim, device=device, dtype=dtype)

    out_unpadded = flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, dropout_p=0.0)
    out_padded = flash_attn_varlen_func(
        torch.cat((q, padding)),
        torch.cat((k, padding)),
        torch.cat((v, padding)),
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        dropout_p=0.0,
    )

    assert out_padded.shape[0] == padded_tokens
    torch.testing.assert_close(out_padded[:total_tokens], out_unpadded, rtol=0.0, atol=0.0)


def test_flash_attention_forwards_fa4_sinks_and_sliding_window(monkeypatch):
    captured = {}

    def fake_flash(query, key, value, attention_mask, **kwargs):
        captured.update(kwargs)
        return torch.zeros_like(query)

    monkeypatch.setattr(flash_backend, "should_apply_ulysses", lambda *, skip_ulysses=False: False)
    monkeypatch.setattr(flash_backend, "_flash_attention_forward", fake_flash)
    module = _FakeAttentionModule("veomni_flash_attention_4")
    query = torch.randn(1, 2, 3, 4)
    sinks = torch.randn(2)

    output, attention_weights = flash_backend.flash_attention_forward(
        module,
        query,
        query[:, :1],
        query[:, :1],
        attention_mask=None,
        scaling=0.5,
        sliding_window=8,
        s_aux=sinks,
    )

    assert output.shape == (1, 3, 2, 4)
    assert attention_weights is None
    assert captured["attn_implementation"] == "veomni_flash_attention_4"
    assert captured["sliding_window"] == 8
    assert captured["s_aux"] is sinks
    assert captured["softmax_scale"] == 0.5
    assert captured["layer_idx"] == 7


def test_flash_attention_rejects_sparse_indices(monkeypatch):
    monkeypatch.setattr(flash_backend, "should_apply_ulysses", lambda *, skip_ulysses=False: False)
    query = torch.randn(1, 2, 3, 4, dtype=torch.float16)

    with pytest.raises(ValueError, match="sparse `indices`"):
        flash_backend.flash_attention_forward(
            _FakeAttentionModule("veomni_flash_attention_2"),
            query,
            query,
            query,
            attention_mask=None,
            indices=torch.zeros(1, 1, dtype=torch.int32),
        )


def test_flash_attention_pads_and_restores_mla_value_head_dim(monkeypatch):
    captured = {}

    def fake_flash(query, key, value, attention_mask, **kwargs):
        captured["value"] = value
        return value + 1

    monkeypatch.setattr(flash_backend, "should_apply_ulysses", lambda *, skip_ulysses=False: False)
    monkeypatch.setattr(flash_backend, "_flash_attention_forward", fake_flash)
    query = torch.randn(1, 2, 3, 8, dtype=torch.float16)
    key = torch.randn(1, 2, 3, 8, dtype=torch.float16)
    value = torch.randn(1, 2, 3, 4, dtype=torch.float16)

    output, _ = flash_backend.flash_attention_forward(
        _FakeAttentionModule("veomni_flash_attention_2"),
        query,
        key,
        value,
        attention_mask=None,
    )

    assert captured["value"].shape == (1, 3, 2, 8)
    assert output.shape == (1, 3, 2, 4)
    torch.testing.assert_close(output, value.transpose(1, 2) + 1)


def test_gpt_oss_attention_passes_learnable_sinks_through_hf_dict():
    from transformers import GptOssConfig
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssAttention

    captured = {}
    backend_name = "veomni_test_gpt_oss_attention"

    def fake_attention_backend(module, query, key, value, attention_mask, **kwargs):
        captured["module"] = module
        captured["s_aux"] = kwargs["s_aux"]
        captured["sliding_window"] = kwargs["sliding_window"]
        return torch.zeros_like(query.transpose(1, 2)), None

    ALL_ATTENTION_FUNCTIONS.register(backend_name, fake_attention_backend)
    try:
        config = GptOssConfig(
            hidden_size=16,
            head_dim=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=1,
            layer_types=["sliding_attention"],
            sliding_window=8,
        )
        config._attn_implementation = backend_name
        attention = GptOssAttention(config, layer_idx=0)
        hidden_states = torch.randn(1, 3, 16)
        cos = torch.ones(1, 3, 2)
        sin = torch.zeros(1, 3, 2)

        output, attention_weights = attention(
            hidden_states,
            position_embeddings=(cos, sin),
            attention_mask=None,
        )
    finally:
        type(ALL_ATTENTION_FUNCTIONS)._global_mapping.pop(backend_name, None)

    assert output.shape == hidden_states.shape
    assert attention_weights is None
    assert captured["module"] is attention
    assert captured["s_aux"] is attention.sinks
    assert captured["sliding_window"] == 8


@pytest.fixture
def fake_hub_kernel(monkeypatch):
    """Replace ``kernels.get_kernel`` and record each ``(repository, version)`` it is asked for."""
    import sys

    from veomni.ops import install as install_backend

    calls = []
    kernel = SimpleNamespace(flash_attn_func=object(), flash_attn_varlen_func=object())

    def get_kernel(requested_repository, *, version):
        calls.append((requested_repository, version))
        return kernel

    monkeypatch.setitem(sys.modules, "kernels", SimpleNamespace(get_kernel=get_kernel))
    install_backend._load_hub_flash_kernel.cache_clear()
    yield kernel, calls
    install_backend._load_hub_flash_kernel.cache_clear()


@pytest.mark.parametrize(
    ("implementation", "repository"),
    [
        ("veomni_flash_attention_2_hub", "kernels-community/flash-attn2"),
        ("veomni_flash_attention_3_hub", "kernels-community/flash-attn3"),
    ],
)
def test_hub_flash_loader_uses_pinned_kernels_artifact(monkeypatch, fake_hub_kernel, implementation, repository):
    import transformers.integrations.hub_kernels as hub_kernels

    from veomni.ops import install as install_backend

    def unexpected(repo):
        raise AssertionError("the Transformers resolver must not decide the artifact version off XPU")

    kernel, calls = fake_hub_kernel
    monkeypatch.setattr(install_backend, "IS_XPU_AVAILABLE", False)
    monkeypatch.setattr(hub_kernels, "get_attn_kernel_version", unexpected)

    assert install_backend._load_veomni_local_flash_kernel(implementation) is kernel
    assert install_backend._load_veomni_local_flash_kernel(implementation) is kernel
    assert calls == [(repository, 1)]


def test_hub_flash_loader_requests_the_transformers_selected_version_on_xpu(monkeypatch, fake_hub_kernel):
    import transformers.integrations.hub_kernels as hub_kernels

    from veomni.ops import install as install_backend

    repository = "kernels-community/flash-attn2"
    kernel, calls = fake_hub_kernel
    monkeypatch.setattr(install_backend, "IS_XPU_AVAILABLE", True)
    monkeypatch.setattr(hub_kernels, "get_attn_kernel_version", lambda repo: 7 if repo == repository else -1)

    assert install_backend._load_veomni_local_flash_kernel("veomni_flash_attention_2_hub") is kernel
    assert calls == [(repository, 7)]


def test_hub_flash_kernel_version_defaults_to_one_on_xpu_without_a_resolved_version(monkeypatch):
    import transformers.integrations.hub_kernels as hub_kernels

    from veomni.ops import install as install_backend

    monkeypatch.setattr(install_backend, "IS_XPU_AVAILABLE", True)
    repository = "kernels-community/flash-attn2"

    monkeypatch.setattr(hub_kernels, "get_attn_kernel_version", lambda repo: None)
    assert install_backend._hub_flash_kernel_version(repository) == 1

    monkeypatch.delattr(hub_kernels, "get_attn_kernel_version")
    assert install_backend._hub_flash_kernel_version(repository) == 1


def test_hub_flash_loader_reports_missing_kernels_dependency(monkeypatch):
    import builtins
    import sys

    from veomni.ops import install as install_backend

    real_import = builtins.__import__

    def reject_kernels(name, *args, **kwargs):
        if name == "kernels":
            raise ImportError("test-only missing kernels")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "kernels", raising=False)
    monkeypatch.setattr(builtins, "__import__", reject_kernels)
    install_backend._load_hub_flash_kernel.cache_clear()
    try:
        with pytest.raises(ImportError, match="require `kernels`"):
            install_backend._load_veomni_local_flash_kernel("veomni_flash_attention_2_hub")
    finally:
        install_backend._load_hub_flash_kernel.cache_clear()


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="Fused sink attention requires Ascend")
@pytest.mark.parametrize(("q_len", "kv_len"), [(15, 15), (129, 257)])
def test_npu_bidirectional_sink_attention(q_len, kv_len):
    """Check the four gradients, including the contribution of the normalizer to dQ and dK."""
    device = get_device_type()
    generator = torch.Generator().manual_seed(187)
    inputs = [
        torch.randn(length, heads + 1, 128, generator=generator).to(device, torch.bfloat16)[:, :heads].requires_grad_()
        for length, heads in ((q_len, 64), (kv_len, 8), (kv_len, 8))
    ]
    inputs.append(torch.linspace(-2.5, 5, 64, device=device, requires_grad=True))
    attention = VeomniOp("attention", "bidirectional_sink", "torch_npu")
    with pytest.raises(ValueError, match="BF16"):
        attention(*(tensor.float() for tensor in inputs))
    actual = attention(*inputs)
    expected = VeomniOp("attention", "bidirectional_sink", "eager")(*inputs)
    torch.testing.assert_close(actual, expected, atol=ATTN_ATOL, rtol=ATTN_RTOL)
    grad = torch.randn(actual.shape, generator=generator).to(actual)
    actual_grads = torch.autograd.grad(actual, inputs, grad)
    expected_grads = torch.autograd.grad(expected, inputs, grad)
    for got, ref in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(got, ref, atol=ATTN_GRAD_ATOL, rtol=ATTN_GRAD_RTOL)
