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

"""SDPA attention adapter contract and numerical checks vs MATH SDPA."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from transformers.masking_utils import bidirectional_mask_function

from tests.ops.attention.attention_cases import clone_qkv, dense_mask, math_sdpa_reference
from tests.ops.attention.utils import UlyssesHelperRecorder
from tests.ops.tol import (
    ATTN_ATOL,
    ATTN_GRAD_ATOL,
    ATTN_GRAD_RTOL,
    ATTN_RTOL,
    EAGER_ATOL,
    EAGER_GRAD_ATOL,
    EAGER_GRAD_RTOL,
    EAGER_RTOL,
)
from tests.tools.launch_utils import musa_launch_plan, require_musa
from veomni.ops import VeomniOp
from veomni.ops.kernels.attention import ulysses as ulysses_backend
from veomni.ops.kernels.attention.mask import sdpa as sdpa_mask
from veomni.ops.kernels.attention.standard import sdpa as sdpa_backend
from veomni.ops.mask import causal_mask, packed_causal_mask, sliding_window_mask
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE, get_device_type, get_torch_device


class _FakeAttentionModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation="veomni_sdpa")
        self.is_causal = True
        self.num_key_value_groups = 1


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float | None = None,
    dropout: float = 0.0,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Module-level eager attention reference resolved for ``_FakeAttentionModule``."""
    scale = (query.shape[-1] ** -0.5) if scaling is None else scaling
    if getattr(module, "num_key_value_groups", 1) > 1:
        key = key.repeat_interleave(module.num_key_value_groups, dim=1)
        value = value.repeat_interleave(module.num_key_value_groups, dim=1)
    scores = torch.matmul(query, key.transpose(-2, -1)) * scale
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    weights = F.dropout(weights, p=dropout, training=module.training)
    return torch.matmul(weights, value).transpose(1, 2).contiguous(), weights


@pytest.mark.parametrize("impl", ("sdpa", "veomni_sdpa"))
@pytest.mark.parametrize("metadata", ({}, {"cu_seq_lens_q": None, "cu_seq_lens_k": None, "max_length_q": None}))
def test_sdpa_attention_forward_square_causal_layout(impl, metadata):
    module = _FakeAttentionModule()
    query = torch.randn(1, 2, 4, 8)
    output, lse = VeomniOp("attention", "standard", impl)(
        module, query, query, query, attention_mask=None, dropout=0.0, **metadata
    )
    assert output.shape == (1, 4, 2, 8)
    assert lse is None
    assert torch.isfinite(output).all()


_CU_SEQLENS_KEYS = ("cu_seqlens", "cu_seqlens_q", "cu_seqlens_k", "cu_seq_lens_q", "cu_seq_lens_k")
_MAX_LENGTH_KEYS = ("max_length_q", "max_length_k", "max_seqlen_q", "max_seqlen_k")


def _sdpa_forward(entrypoint):
    if entrypoint == "adapter":
        return sdpa_backend.sdpa_attention_forward
    return VeomniOp("attention", "standard", entrypoint)


@pytest.mark.parametrize(
    "entrypoint",
    ("sdpa", "veomni_sdpa", "adapter", "mask", "causal_mask", "sliding_window_mask"),
)
def test_sdpa_rejects_unisolated_packing_before_backend_or_collectives(monkeypatch, entrypoint):
    """Several segments per row without a dense mask would attend across samples."""

    def unexpected_call(*args, **kwargs):
        pytest.fail("packed metadata reached SDPA or parallel-state handling")

    monkeypatch.setattr(sdpa_backend, "get_parallel_state", unexpected_call)
    monkeypatch.setattr(sdpa_mask, "should_apply_ulysses", unexpected_call)
    monkeypatch.setattr(F, "scaled_dot_product_attention", unexpected_call)
    for name in _CU_SEQLENS_KEYS:
        if entrypoint == "sliding_window_mask" and name == "cu_seqlens":
            continue
        metadata = {name: torch.tensor([0, 2, 4]), "max_length_q": 2}
        with pytest.raises(ValueError, match=f"several segments per row \\({name}\\)"):
            if entrypoint == "mask":
                sdpa_mask.sdpa_attention_mask_builder(1, 4, 4, device="cpu", **metadata)
            elif entrypoint == "causal_mask":
                causal_mask(4, 4, impl="sdpa", device="cpu", **metadata)
            elif entrypoint == "sliding_window_mask":
                sliding_window_mask(4, 4, impl="sdpa", device="cpu", sliding_window=2, **metadata)
            else:
                query = torch.ones(1, 2, 4, 8)
                padding = torch.ones(1, 4, dtype=torch.bool)
                _sdpa_forward(entrypoint)(_FakeAttentionModule(), query, query, query, padding, **metadata)


@pytest.mark.parametrize("entrypoint", ("sdpa", "veomni_sdpa", "adapter"))
def test_sdpa_drops_single_segment_metadata(entrypoint):
    """Collator metadata for one sample per row matches the plain causal call."""
    query = torch.randn(2, 2, 4, 8)
    forward = _sdpa_forward(entrypoint)
    expected, _ = forward(_FakeAttentionModule(), query, query, query, None)
    single = torch.tensor([0, 4, 8])
    metadata = dict.fromkeys(_CU_SEQLENS_KEYS, single) | dict.fromkeys(_MAX_LENGTH_KEYS, 4)
    output, _ = forward(_FakeAttentionModule(), query, query, query, None, **metadata)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)

    built = sdpa_mask.sdpa_attention_mask_builder(2, 4, 4, device="cpu", **metadata)
    reference = sdpa_mask.sdpa_attention_mask_builder(2, 4, 4, device="cpu")
    assert (built is None) == (reference is None)
    if built is not None:
        torch.testing.assert_close(built, reference)


@pytest.mark.parametrize("entrypoint", ("sdpa", "veomni_sdpa", "adapter"))
def test_sdpa_accepts_packing_isolated_by_dense_mask(entrypoint):
    cu_seqlens = torch.tensor([0, 2, 4])
    mask = packed_causal_mask(4, 4, impl="sdpa", device="cpu", cu_seqlens=cu_seqlens)
    query = torch.randn(1, 2, 4, 8)
    forward = _sdpa_forward(entrypoint)
    expected, _ = forward(_FakeAttentionModule(), query, query, query, mask)
    output, _ = forward(
        _FakeAttentionModule(),
        query,
        query,
        query,
        mask,
        cu_seq_lens_q=cu_seqlens,
        cu_seq_lens_k=cu_seqlens,
        max_length_q=2,
        max_length_k=2,
    )
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    # The first token of the second segment only sees itself.
    torch.testing.assert_close(output[0, 2], query[0, :, 2], rtol=ATTN_RTOL, atol=ATTN_ATOL)


@pytest.mark.parametrize("entrypoint", ("sdpa", "veomni_sdpa", "adapter"))
@pytest.mark.parametrize("is_causal", (False, True))
@pytest.mark.parametrize(
    "metadata_keys",
    (
        ("cu_seq_lens_q", "cu_seq_lens_k"),
        ("cu_seqlens_q", "cu_seqlens_k"),
        ("cu_seqlens",),
    ),
)
def test_sdpa_splits_unmasked_packed_cu_seqlens(entrypoint, is_causal, metadata_keys):
    """Unmasked batch-1 multi-segment calls split Q/K/V per segment and match chunked SDPA."""
    cu_seqlens = torch.tensor([0, 3, 5, 9], dtype=torch.int32)
    lengths = [3, 2, 4]
    generator = torch.Generator().manual_seed(23)
    query = torch.randn(1, 4, 9, 8, generator=generator)
    key = torch.randn(1, 2, 9, 8, generator=generator)
    value = torch.randn(1, 2, 9, 8, generator=generator)
    grad_out = torch.randn(1, 9, 4, 8, generator=generator)
    scaling = 8**-0.5

    module = _FakeAttentionModule()
    module.is_causal = is_causal
    module.num_key_value_groups = 2
    forward = _sdpa_forward(entrypoint)
    metadata = dict.fromkeys(metadata_keys, cu_seqlens) | {"max_length_q": 4, "max_length_k": 4}

    ref_q, ref_k, ref_v = clone_qkv(query, key, value)
    q_splits = torch.split(ref_q, lengths, dim=2)
    k_splits = torch.split(ref_k, lengths, dim=2)
    v_splits = torch.split(ref_v, lengths, dim=2)
    ref_chunks = [
        sdpa_backend.hf_sdpa_attention_forward(
            module,
            q_chunk,
            k_chunk,
            v_chunk,
            None,
            dropout=0.0,
            scaling=scaling,
            is_causal=is_causal,
        )[0]
        for q_chunk, k_chunk, v_chunk in zip(q_splits, k_splits, v_splits, strict=True)
    ]
    expected = torch.cat(ref_chunks, dim=1)
    expected_grads = torch.autograd.grad(expected, (ref_q, ref_k, ref_v), grad_out)

    act_q, act_k, act_v = clone_qkv(query, key, value)
    actual, lse = forward(
        module,
        act_q,
        act_k,
        act_v,
        None,
        dropout=0.0,
        scaling=scaling,
        is_causal=is_causal,
        **metadata,
    )
    actual_grads = torch.autograd.grad(actual, (act_q, act_k, act_v), grad_out)

    assert lse is None
    torch.testing.assert_close(actual, expected, rtol=EAGER_RTOL, atol=EAGER_ATOL)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=EAGER_GRAD_RTOL, atol=EAGER_GRAD_ATOL)


_ACCELERATOR_AVAILABLE = (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE) and get_torch_device().is_available()


@pytest.mark.parametrize("entrypoint", ("sdpa", "veomni_sdpa", "adapter"))
@pytest.mark.parametrize("shared_key", (True, False))
@pytest.mark.parametrize(
    "device",
    (
        "cpu",
        pytest.param(
            get_device_type(),
            marks=pytest.mark.skipif(
                not _ACCELERATOR_AVAILABLE, reason="host slices on device tensors require a visible CUDA or NPU device"
            ),
        ),
    ),
)
def test_sdpa_splits_packed_from_host_slices_without_copy_back(monkeypatch, entrypoint, shared_key, device):
    """Collator host slices drive the split without reading device cu_seqlens back to the host."""
    device = torch.device(device)
    lengths = [3, 2, 4]
    slices = ((0, 3), (3, 5), (5, 9))
    cu_seqlens = torch.tensor([0, 3, 5, 9], dtype=torch.int32, device=device)
    generator = torch.Generator(device=device).manual_seed(29)
    query = torch.randn(1, 4, 9, 8, generator=generator, device=device)
    key = torch.randn(1, 2, 9, 8, generator=generator, device=device)
    value = torch.randn(1, 2, 9, 8, generator=generator, device=device)
    module = _FakeAttentionModule()
    module.num_key_value_groups = 2
    scaling = 8**-0.5

    ref_q, ref_k, ref_v = clone_qkv(query, key, value)
    expected = torch.cat(
        [
            sdpa_backend.hf_sdpa_attention_forward(
                module,
                q_chunk,
                k_chunk,
                v_chunk,
                None,
                dropout=0.0,
                scaling=scaling,
                is_causal=True,
            )[0]
            for q_chunk, k_chunk, v_chunk in zip(
                torch.split(ref_q, lengths, dim=2),
                torch.split(ref_k, lengths, dim=2),
                torch.split(ref_v, lengths, dim=2),
                strict=True,
            )
        ],
        dim=1,
    )

    def unexpected_tolist(self, *args, **kwargs):
        raise AssertionError("host slices must not be replaced by a cu_seqlens copy-back")

    monkeypatch.setattr(torch.Tensor, "tolist", unexpected_tolist)
    metadata = {"packed_sequence_slices": slices, "cu_seq_lens_q": cu_seqlens}
    if shared_key:
        metadata["cu_seq_lens_k"] = cu_seqlens
    else:
        metadata["cu_seq_lens_k"] = cu_seqlens.clone()
        metadata["packed_sequence_slices_k"] = slices
    output, lse = _sdpa_forward(entrypoint)(
        module,
        query,
        key,
        value,
        None,
        dropout=0.0,
        scaling=scaling,
        **metadata,
    )

    assert lse is None
    rtol, atol = (EAGER_RTOL, EAGER_ATOL) if device.type == "cpu" else (ATTN_RTOL, ATTN_ATOL)
    torch.testing.assert_close(output, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "slices, match",
    (
        (((0, 3), (3, 9)), "has 2 segments, but cu_seqlens has 3"),
        (((0, 3), (1, 6), (6, 9)), "contiguous positive slices"),
        (((1, 4), (4, 6), (6, 10)), "contiguous positive slices"),
        (((0, 3), (3, 3), (3, 9)), "contiguous positive slices"),
    ),
)
def test_sdpa_rejects_host_slices_that_disagree_with_cu_seqlens(slices, match):
    """Stale, overlapping or shifted host slices must not replace the cu_seqlens segments."""
    module = _FakeAttentionModule()
    query = torch.randn(1, 4, 9, 8)
    cu_seqlens = torch.tensor([0, 3, 5, 9], dtype=torch.int32)

    with pytest.raises(ValueError, match=match):
        _sdpa_forward("adapter")(
            module,
            query,
            query,
            query,
            None,
            dropout=0.0,
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            packed_sequence_slices=slices,
        )


def test_sdpa_splits_unmasked_packed_cu_seqlens_after_ulysses_prepare(monkeypatch):
    """Ulysses gathers local sequence shards to global length before splitting by cu_seqlens."""
    group = object()
    state = SimpleNamespace(ulysses_group=group, ulysses_size=2)
    recorder = UlyssesHelperRecorder()

    def fake_prepare(query, key, value, *, group, ulysses_size):
        recorder.calls.append(("prepare", query, key, value, group, ulysses_size))
        return (
            query.repeat(1, ulysses_size, 1, 1)[:, :, : query.shape[2] // ulysses_size],
            key.repeat(1, ulysses_size, 1, 1)[:, :, : key.shape[2] // ulysses_size],
            value.repeat(1, ulysses_size, 1, 1)[:, :, : value.shape[2] // ulysses_size],
            query.shape[2],
        )

    def fake_backend(module, query, key, value, attention_mask, **kwargs):
        recorder.calls.append(("backend", query.shape, key.shape, value.shape, attention_mask, kwargs))
        return query.transpose(1, 2), None

    def fake_restore(output, *, group):
        recorder.calls.append(("restore", output.shape, group))
        return output[:, : output.shape[1] // 2]

    monkeypatch.setattr(sdpa_backend, "get_parallel_state", lambda: state)
    monkeypatch.setattr(sdpa_backend, "should_apply_ulysses", lambda *, skip_ulysses=False: not skip_ulysses)
    monkeypatch.setattr(sdpa_backend, "prepare_ulysses_qkv", fake_prepare)
    monkeypatch.setattr(sdpa_backend, "hf_sdpa_attention_forward", fake_backend)
    monkeypatch.setattr(sdpa_backend, "restore_ulysses_output", fake_restore)

    # Local sequence length is 4; global sequence length after Ulysses gather is 8,
    # split into segments of length 3 and 5.
    query = torch.randn(1, 4, 4, 8)
    cu_seqlens = torch.tensor([0, 3, 8], dtype=torch.int32)
    output, lse = sdpa_backend.sdpa_attention_forward(
        _FakeAttentionModule(),
        query,
        query[:, :2],
        query[:, :2],
        attention_mask=None,
        cu_seq_lens_q=cu_seqlens,
        cu_seq_lens_k=cu_seqlens,
        max_length_q=5,
        max_length_k=5,
        is_causal=False,
    )

    assert lse is None
    assert [call[0] for call in recorder.calls] == ["prepare", "backend", "backend", "restore"]
    assert recorder.calls[1][1:4] == (torch.Size([1, 2, 3, 8]), torch.Size([1, 1, 3, 8]), torch.Size([1, 1, 3, 8]))
    assert recorder.calls[2][1:4] == (torch.Size([1, 2, 5, 8]), torch.Size([1, 1, 5, 8]), torch.Size([1, 1, 5, 8]))
    assert recorder.calls[3][1:] == (torch.Size([1, 8, 2, 8]), group)
    assert output.shape == (1, 4, 2, 8)


def test_sdpa_packed_varlen_rejects_invalid_metadata(monkeypatch):
    """Invalid packed varlen metadata fails closed."""
    module = _FakeAttentionModule()
    query = torch.randn(1, 2, 4, 8)

    with pytest.raises(ValueError, match="several segments per row"):
        batch2 = torch.randn(2, 2, 4, 8)
        sdpa_backend.sdpa_attention_forward(
            module,
            batch2,
            batch2,
            batch2,
            None,
            cu_seqlens=torch.tensor([0, 2, 4, 8], dtype=torch.int32),
        )

    with pytest.raises(ValueError, match="same number of query and key segments"):
        sdpa_backend.sdpa_attention_forward(
            module,
            query,
            query,
            query,
            None,
            cu_seq_lens_q=torch.tensor([0, 2, 4], dtype=torch.int32),
            cu_seq_lens_k=torch.tensor([0, 1, 2, 4], dtype=torch.int32),
        )

    with pytest.raises(ValueError, match="segment lengths must be positive"):
        sdpa_backend.sdpa_attention_forward(
            module,
            query,
            query,
            query,
            None,
            cu_seqlens=torch.tensor([0, 2, 2, 4], dtype=torch.int32),
        )

    with pytest.raises(ValueError, match="total length"):
        sdpa_backend.sdpa_attention_forward(
            module,
            query,
            query,
            query,
            None,
            cu_seqlens=torch.tensor([0, 2, 5], dtype=torch.int32),
        )

    with pytest.raises(ValueError, match="position_bias"):
        sdpa_backend.sdpa_attention_forward(
            module,
            query,
            query,
            query,
            None,
            cu_seqlens=torch.tensor([0, 2, 4], dtype=torch.int32),
            position_bias=torch.zeros(1, 2, 4, 4),
        )


def test_veomni_sdpa_pins_mask_backends_only_with_mask(monkeypatch):
    pinned = []
    real_sdpa_kernel = sdpa_backend.sdpa_kernel

    def recording_sdpa_kernel(backends):
        pinned.append(backends)
        return real_sdpa_kernel(backends)

    monkeypatch.setattr(sdpa_backend, "sdpa_kernel", recording_sdpa_kernel)
    query = torch.randn(1, 2, 4, 8)
    sdpa_backend.sdpa_attention_forward(_FakeAttentionModule(), query, query, query, None)
    assert pinned == []
    mask = torch.ones(1, 1, 4, 4, dtype=torch.bool).tril()
    sdpa_backend.sdpa_attention_forward(_FakeAttentionModule(), query, query, query, mask)
    assert pinned == [sdpa_backend._SDPA_MASK_BACKENDS]


def test_sdpa_attention_rejects_zero_dimensions():
    module = _FakeAttentionModule()
    query = torch.randn(1, 0, 4, 8)
    with pytest.raises(ValueError, match="zero dimensions"):
        sdpa_backend.sdpa_attention_forward(module, query, query, query, attention_mask=None)


def test_sdpa_attention_rejects_softcap():
    query = torch.randn(1, 2, 4, 8)
    with pytest.raises(ValueError, match="does not support softcap"):
        sdpa_backend.sdpa_attention_forward(
            _FakeAttentionModule(),
            query,
            query,
            query,
            attention_mask=None,
            softcap=0.0,
        )


@pytest.mark.parametrize("entrypoint", ("adapter", "veomni_sdpa"))
def test_sdpa_attention_delegates_active_ulysses_to_shared_helpers(monkeypatch, entrypoint):
    group = object()
    state = SimpleNamespace(ulysses_group=group, ulysses_size=2)
    recorder = UlyssesHelperRecorder()

    def fake_backend(module, query, key, value, attention_mask, **kwargs):
        recorder.calls.append(("backend", query, key, value, attention_mask, kwargs))
        return query.transpose(1, 2), None

    monkeypatch.setattr(sdpa_backend, "get_parallel_state", lambda: state)
    monkeypatch.setattr(sdpa_backend, "should_apply_ulysses", lambda *, skip_ulysses=False: not skip_ulysses)
    monkeypatch.setattr(sdpa_backend, "prepare_ulysses_qkv", recorder.prepare)
    monkeypatch.setattr(sdpa_backend, "hf_sdpa_attention_forward", fake_backend)
    monkeypatch.setattr(sdpa_backend, "restore_ulysses_output", recorder.restore)
    query = torch.randn(1, 4, 8, 8)

    output, _ = _sdpa_forward(entrypoint)(
        SimpleNamespace(is_causal=True, num_key_value_groups=2, training=False),
        query,
        query[:, :2],
        query[:, :2],
        attention_mask=None,
    )

    assert [call[0] for call in recorder.calls] == ["prepare", "backend", "restore"]
    assert recorder.calls[0][1].shape == (1, 8, 4, 8)
    assert recorder.calls[0][4:] == (group, 2)
    assert output.shape == (1, 8, 2, 8)


def test_sdpa_attention_rejects_s_aux_before_ulysses(monkeypatch):
    """Sink softmax is not implemented; fail closed before any collective."""

    def unexpected_call(*args, **kwargs):
        pytest.fail("s_aux reached SDPA Ulysses or backend handling")

    monkeypatch.setattr(sdpa_backend, "get_parallel_state", unexpected_call)
    monkeypatch.setattr(sdpa_backend, "should_apply_ulysses", unexpected_call)
    monkeypatch.setattr(sdpa_backend, "prepare_ulysses_qkv", unexpected_call)
    monkeypatch.setattr(sdpa_backend, "hf_sdpa_attention_forward", unexpected_call)
    query = torch.randn(1, 2, 4, 8)
    with pytest.raises(ValueError, match="does not implement attention sinks"):
        sdpa_backend.sdpa_attention_forward(
            _FakeAttentionModule(),
            query,
            query,
            query,
            attention_mask=None,
            s_aux=torch.arange(2),
        )


def test_sdpa_attention_skip_ulysses_skips_exchange(monkeypatch):
    monkeypatch.setattr(sdpa_backend, "should_apply_ulysses", lambda *, skip_ulysses=False: not skip_ulysses)
    monkeypatch.setattr(
        sdpa_backend,
        "prepare_ulysses_qkv",
        lambda *args, **kwargs: pytest.fail("skip_ulysses must not exchange QKV"),
    )
    captured = {}

    def fake_backend(module, query, key, value, attention_mask, **kwargs):
        captured["kwargs"] = kwargs
        return query.transpose(1, 2), None

    monkeypatch.setattr(sdpa_backend, "hf_sdpa_attention_forward", fake_backend)
    query = torch.randn(1, 4, 8, 8)
    sdpa_backend.sdpa_attention_forward(
        _FakeAttentionModule(),
        query,
        query[:, :2],
        query[:, :2],
        attention_mask=None,
        skip_ulysses=True,
    )
    assert "skip_ulysses" not in captured["kwargs"]


@pytest.mark.parametrize(
    ("query_heads", "key_value_heads", "ulysses_size", "mask_heads"),
    (
        pytest.param(8, 2, 4, 1, id="local-gqa-ratio"),
        pytest.param(4, 4, 2, 4, id="head-specific-mask"),
    ),
)
def test_sdpa_attention_uses_post_ulysses_head_layout(
    monkeypatch,
    query_heads,
    key_value_heads,
    ulysses_size,
    mask_heads,
):
    rank = 1
    group = object()
    state = SimpleNamespace(ulysses_group=group, ulysses_size=ulysses_size)

    def fake_gather_seq_scatter_heads(tensor, *, seq_dim, head_dim, group):
        del group
        full_sequence = torch.cat([tensor] * ulysses_size, dim=seq_dim)
        local_head_count = tensor.shape[head_dim] // ulysses_size
        return full_sequence.narrow(head_dim, rank * local_head_count, local_head_count).contiguous()

    monkeypatch.setattr(sdpa_backend, "get_parallel_state", lambda: state)
    monkeypatch.setattr(sdpa_backend, "should_apply_ulysses", lambda **kwargs: True)
    monkeypatch.setattr(ulysses_backend, "gather_seq_scatter_heads", fake_gather_seq_scatter_heads)
    monkeypatch.setattr(ulysses_backend, "gather_heads_scatter_seq", lambda tensor, **kwargs: tensor)
    monkeypatch.setattr(ulysses_backend.dist, "get_rank", lambda group: rank)

    local_sequence_length = 3
    full_sequence_length = local_sequence_length * ulysses_size
    batch_size = 2
    head_dim = 8
    generator = torch.Generator().manual_seed(13)
    query = torch.randn(batch_size, query_heads, local_sequence_length, head_dim, generator=generator)
    key = torch.randn(batch_size, key_value_heads, local_sequence_length, head_dim, generator=generator)
    value = torch.randn(batch_size, key_value_heads, local_sequence_length, head_dim, generator=generator)
    causal_mask = torch.tril(torch.ones(full_sequence_length, full_sequence_length, dtype=torch.bool))
    attention_mask = causal_mask[None, None].expand(batch_size, mask_heads, -1, -1).clone()
    if mask_heads > 1:
        for head in range(mask_heads):
            attention_mask[:, head, :, head::mask_heads] = False
            attention_mask[:, head].diagonal().fill_(True)

    reference_qkv = clone_qkv(query, key, value)
    local_query, local_key, local_value, global_query_heads = ulysses_backend.prepare_ulysses_qkv(
        *(tensor.transpose(1, 2) for tensor in reference_qkv),
        group=group,
        ulysses_size=ulysses_size,
    )
    local_query, local_key, local_value = (tensor.transpose(1, 2) for tensor in (local_query, local_key, local_value))
    local_key_value_groups = local_query.shape[1] // local_key.shape[1]
    local_key = torch.repeat_interleave(local_key, local_key_value_groups, dim=1)
    local_value = torch.repeat_interleave(local_value, local_key_value_groups, dim=1)
    if attention_mask.shape[1] == global_query_heads:
        local_attention_mask = attention_mask.narrow(1, rank * local_query.shape[1], local_query.shape[1])
    else:
        local_attention_mask = attention_mask

    reference_output = F.scaled_dot_product_attention(
        local_query,
        local_key,
        local_value,
        attn_mask=local_attention_mask,
    ).transpose(1, 2)
    output_gradient = torch.randn(reference_output.shape, generator=generator)
    reference_gradients = torch.autograd.grad(reference_output, reference_qkv, output_gradient)

    module = _FakeAttentionModule()
    module.num_key_value_groups = query_heads // key_value_heads
    original_key_value_groups = module.num_key_value_groups
    sdpa_qkv = clone_qkv(query, key, value)
    sdpa_output, _ = sdpa_backend.sdpa_attention_forward(
        module,
        *sdpa_qkv,
        attention_mask=attention_mask,
        dropout=0.0,
    )
    sdpa_gradients = torch.autograd.grad(sdpa_output, sdpa_qkv, output_gradient)

    assert module.num_key_value_groups == original_key_value_groups
    torch.testing.assert_close(sdpa_output, reference_output, rtol=EAGER_RTOL, atol=EAGER_ATOL)
    for gradient, reference_gradient in zip(sdpa_gradients, reference_gradients, strict=True):
        torch.testing.assert_close(gradient, reference_gradient, rtol=EAGER_GRAD_RTOL, atol=EAGER_GRAD_ATOL)


@pytest.mark.parametrize("mask_case", ("sliding", "custom", "full", "offset_causal", "cached_causal"))
@pytest.mark.parametrize("padding", ("none", "all_valid", "padded"))
@pytest.mark.parametrize("request_skips", (False, True), ids=("default_skips", "explicit_skips"))
def test_sdpa_builder_preserves_visibility_and_gradients(mask_case, padding, request_skips):
    """Builder defaults and explicit skip hints preserve the requested pattern."""
    q_length, kv_length = (2, 4) if mask_case == "cached_causal" else (4, 4)
    q_offset, kv_offset = (2, 1) if mask_case == "offset_causal" else (kv_length - q_length, 0)
    q_positions = torch.arange(q_length)[:, None] + q_offset
    k_positions = torch.arange(kv_length)[None, :] + kv_offset
    expected = q_positions >= k_positions
    kwargs = {}
    if mask_case == "sliding":
        kwargs["sliding_window"] = 2
        expected &= q_positions - k_positions < 2
    elif mask_case == "custom":
        kwargs["mask_function"] = lambda b, h, q, k: (q >= k) & ((q - k) % 2 == 0)
        expected &= (q_positions - k_positions) % 2 == 0
    elif mask_case == "full":
        kwargs["mask_function"] = bidirectional_mask_function
        expected = torch.ones(q_length, kv_length, dtype=torch.bool)
    if request_skips:
        kwargs.update(allow_is_causal_skip=True, allow_is_bidirectional_skip=True)

    padding_mask = None
    if padding != "none":
        padding_mask = torch.ones(1, kv_offset + kv_length, dtype=torch.bool)
        if padding == "padded":
            padding_mask[:, -1] = False
        expected &= padding_mask[:, kv_offset:]
    mask = sdpa_mask.sdpa_attention_mask_builder(
        1,
        q_length,
        kv_length,
        q_offset=q_offset,
        kv_offset=kv_offset,
        attention_mask=padding_mask,
        device="cpu",
        skip_ulysses=True,
        **kwargs,
    )
    if mask_case == "full" and request_skips and padding != "padded":
        assert mask is None
    else:
        assert mask is not None
        torch.testing.assert_close(mask[0, 0], expected)

    generator = torch.Generator().manual_seed(17)
    qkv = (
        torch.randn(1, 4, q_length, 8, generator=generator),
        torch.randn(1, 2, kv_length, 8, generator=generator),
        torch.randn(1, 2, kv_length, 6, generator=generator),
    )
    reference_qkv = clone_qkv(*qkv)
    reference, _ = math_sdpa_reference(*reference_qkv, expected[None, None], scaling=0.5)
    output_gradient = torch.randn(reference.shape, generator=generator)
    reference_gradients = torch.autograd.grad(reference, reference_qkv, output_gradient)

    actual_qkv = clone_qkv(*qkv)
    module = _FakeAttentionModule()
    module.num_key_value_groups = 2
    module.is_causal = mask_case != "full"
    actual, _ = sdpa_backend.sdpa_attention_forward(
        module, *actual_qkv, attention_mask=mask, scaling=0.5, skip_ulysses=True
    )
    actual_gradients = torch.autograd.grad(actual, actual_qkv, output_gradient)
    torch.testing.assert_close(actual, reference, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    for actual_gradient, reference_gradient in zip(actual_gradients, reference_gradients, strict=True):
        torch.testing.assert_close(actual_gradient, reference_gradient, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.parametrize("entrypoint", ("adapter", "veomni_sdpa"))
@pytest.mark.parametrize("mask_case", ("causal", "full", "2d_mask"))
def test_sdpa_attention_matches_math_reference(mask_case, entrypoint):
    sequence_length = 32
    query_heads, kv_heads, head_dim = 4, 2, 16
    generator = torch.Generator().manual_seed(11)
    query = torch.randn(1, query_heads, sequence_length, head_dim, generator=generator)
    key = torch.randn(1, kv_heads, sequence_length, head_dim, generator=generator)
    value = torch.randn(1, kv_heads, sequence_length, head_dim, generator=generator)
    output_gradient = torch.randn(1, sequence_length, query_heads, head_dim, generator=generator)
    scaling = head_dim**-0.5
    dense = dense_mask(mask_case, sequence_length, "cpu")

    reference_qkv = clone_qkv(query, key, value)
    reference_output, _ = math_sdpa_reference(*reference_qkv, dense, scaling=scaling)
    reference_gradients = torch.autograd.grad(reference_output, reference_qkv, output_gradient)

    module = SimpleNamespace(is_causal=True, num_key_value_groups=query_heads // kv_heads, training=False)
    sdpa_qkv = clone_qkv(query, key, value)
    sdpa_output, lse = _sdpa_forward(entrypoint)(
        module,
        *sdpa_qkv,
        attention_mask=dense,
        dropout=0.0,
        scaling=scaling,
    )
    sdpa_gradients = torch.autograd.grad(sdpa_output, sdpa_qkv, output_gradient)

    assert lse is None
    torch.testing.assert_close(sdpa_output, reference_output, rtol=EAGER_RTOL, atol=EAGER_ATOL)
    for name, gradient, reference_gradient in zip(
        ("query", "key", "value"),
        sdpa_gradients,
        reference_gradients,
        strict=True,
    ):
        torch.testing.assert_close(
            gradient,
            reference_gradient,
            rtol=EAGER_RTOL,
            atol=EAGER_ATOL,
            msg=lambda message, tensor_name=name: f"{tensor_name}: {message}",
        )


@pytest.mark.skipif(
    not ((IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE) and get_torch_device().is_available()),
    reason="SDPA numerical comparison requires a visible CUDA or NPU device",
)
@pytest.mark.parametrize("mask_case", ("causal", "2d_mask"))
def test_sdpa_attention_matches_math_reference_on_accelerator(mask_case):
    """Compare accelerator SDPA outputs and Q/K/V gradients with independent FP32 eager math."""
    device = torch.device(get_device_type())
    dtype = torch.bfloat16
    sequence_length = 64
    query_heads, kv_heads, head_dim = 4, 2, 32
    generator = torch.Generator(device=device).manual_seed(12)
    query = torch.randn(1, query_heads, sequence_length, head_dim, device=device, dtype=dtype, generator=generator)
    key = torch.randn(1, kv_heads, sequence_length, head_dim, device=device, dtype=dtype, generator=generator)
    value = torch.randn(1, kv_heads, sequence_length, head_dim, device=device, dtype=dtype, generator=generator)
    output_gradient = torch.randn(
        1, sequence_length, query_heads, head_dim, device=device, dtype=dtype, generator=generator
    )
    scaling = head_dim**-0.5
    dense = dense_mask(mask_case, sequence_length, device)

    module = _FakeAttentionModule()
    module.eval()
    module.num_key_value_groups = query_heads // kv_heads
    reference_qkv = clone_qkv(query.float(), key.float(), value.float())
    additive_mask = torch.zeros_like(dense, dtype=torch.float32).masked_fill(~dense, -torch.inf)
    reference_output, _ = eager_attention_forward(
        module, *reference_qkv, attention_mask=additive_mask, scaling=scaling
    )
    reference_gradients = torch.autograd.grad(reference_output, reference_qkv, output_gradient.float())
    sdpa_qkv = clone_qkv(query, key, value)
    sdpa_output, _ = sdpa_backend.sdpa_attention_forward(
        module,
        *sdpa_qkv,
        attention_mask=dense,
        dropout=0.0,
        scaling=scaling,
    )
    sdpa_gradients = torch.autograd.grad(sdpa_output, sdpa_qkv, output_gradient)

    torch.testing.assert_close(sdpa_output, reference_output.to(dtype), rtol=ATTN_RTOL, atol=ATTN_ATOL)
    for name, gradient, reference_gradient in zip(
        ("query", "key", "value"),
        sdpa_gradients,
        reference_gradients,
        strict=True,
    ):
        torch.testing.assert_close(
            gradient,
            reference_gradient.to(dtype),
            rtol=ATTN_GRAD_RTOL,
            atol=ATTN_GRAD_ATOL,
            msg=lambda message, tensor_name=name: f"{tensor_name}: {message}",
        )


@pytest.mark.launch_plan(provider=musa_launch_plan)
def test_musa_packed_sdpa():
    """Exercise int64 token positions against int32 boundaries on the dense BF16 path."""
    from veomni.models.utils.mask_utils import create_causal_mask

    require_musa()
    device = get_device_type()
    module = _FakeAttentionModule()
    cu = torch.tensor([0, 3, 5, 9], dtype=torch.int32, device=device)
    metadata = dict(cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=4, max_length_k=4)
    generator = torch.Generator().manual_seed(23)
    inputs = [torch.randn(1, 2, 9, 64, generator=generator).bfloat16() for _ in range(3)]
    qkv = clone_qkv(*(x.to(device) for x in inputs))
    mask = create_causal_mask(module.config, qkv[0][:, 0], None, None, allow_is_causal_skip=False, **metadata)
    assert mask is not None and mask.device.type == device
    actual, _ = _sdpa_forward("veomni_sdpa")(module, *qkv, mask, dropout=0.0, **metadata)
    assert actual.dtype == torch.bfloat16 and actual.device.type == device

    ref = clone_qkv(*(x.float() for x in inputs))
    segments = torch.repeat_interleave(torch.arange(3), torch.tensor([3, 2, 4]))
    dense = (segments[:, None] == segments[None, :]).tril()
    expected, _ = math_sdpa_reference(*ref, dense[None, None], scaling=64**-0.5)
    torch.testing.assert_close(actual.float().cpu(), expected, atol=ATTN_ATOL, rtol=ATTN_RTOL)
    grad = torch.randn(actual.shape, generator=generator).bfloat16()
    grad[:, segments != 1] = 0
    got = torch.autograd.grad(actual, qkv, grad.to(device))
    want = torch.autograd.grad(expected, ref, grad.float())
    for g, r in zip(got, want, strict=True):
        g = g.float().cpu()
        assert g[:, :, segments == 1].count_nonzero() and not g[:, :, segments != 1].count_nonzero()
        torch.testing.assert_close(g, r, atol=ATTN_GRAD_ATOL, rtol=ATTN_GRAD_RTOL)
