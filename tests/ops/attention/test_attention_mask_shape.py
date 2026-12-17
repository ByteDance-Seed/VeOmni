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

"""Shape mask APIs: ``causal_mask`` / ``sliding_window_mask`` / ``packed_causal_mask``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers.masking_utils import (
    ALL_MASK_ATTENTION_FUNCTIONS,
    and_masks,
    causal_mask_function,
    sliding_window_overlay,
)

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.ops.attention.attention_cases import flex_visible, materialize_magi_mask
from veomni.ops.install import _VEOMNI_HF_PATCHES
from veomni.ops.kernels.attention import ulysses as ulysses_mask
from veomni.ops.kernels.attention.mask import flex as flex_mask
from veomni.ops.kernels.attention.mask import magi as magi_mask
from veomni.ops.kernels.attention.mask import sdpa as sdpa_mask
from veomni.ops.kernels.attention.mask import shape as shape_mask
from veomni.ops.mask import (
    MagiAttentionMask,
    causal_mask,
    flex_attention_mask_builder,
    magi_attention_mask_builder,
    packed_causal_mask,
    sdpa_attention_mask_builder,
    sliding_window_mask,
)
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE, get_device_type


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def test_flash_shapes_are_none():
    assert causal_mask(8, 8, impl="veomni_flash_attention_2", device="cpu") is None
    assert causal_mask(8, 8, impl="veomni_sage_attention", device="cpu") is None
    assert sliding_window_mask(8, 8, impl="flash_attention_2", device="cpu", sliding_window=4) is None
    assert (
        packed_causal_mask(8, 8, impl="veomni_flash_attention_3", device="cpu", cu_seqlens=torch.tensor([0, 8]))
        is None
    )


def test_flash_like_causal_shape_preserves_padding():
    attention_2d = torch.tensor([[1, 1, 1, 0]], dtype=torch.bool)
    mask = causal_mask(4, 4, impl="flash_attention_2", device="cpu", attention_mask=attention_2d)
    torch.testing.assert_close(mask, attention_2d)


def test_sage_mask_builder_is_flash_like_for_causal_only():
    assert causal_mask(8, 8, impl="veomni_sage_attention", device="cpu") is None
    with pytest.raises(ValueError, match="does not support sliding_window_mask"):
        sliding_window_mask(8, 8, impl="veomni_sage_attention", device="cpu", sliding_window=4)
    with pytest.raises(ValueError, match="does not support packed_causal_mask"):
        packed_causal_mask(8, 8, impl="veomni_sage_attention", device="cpu", cu_seqlens=torch.tensor([0, 8]))


def test_sdpa_causal_aligns_with_hf_builder():
    built = sdpa_attention_mask_builder(1, 4, 4, device="cpu", allow_is_causal_skip=False)
    shaped = causal_mask(4, 4, impl="sdpa", device="cpu")
    torch.testing.assert_close(shaped, built)
    torch.testing.assert_close(shaped[0, 0], torch.tril(torch.ones(4, 4, dtype=torch.bool)))


def test_shape_masks_treat_veomni_prefix_as_the_stock_name():
    """Mask dispatch strips ``veomni_``; aliases must not get a second code path."""
    stock = causal_mask(4, 4, impl="sdpa", device="cpu")
    aliased = causal_mask(4, 4, impl="veomni_sdpa", device="cpu")
    torch.testing.assert_close(stock, aliased)
    torch.testing.assert_close(
        causal_mask(4, 4, impl="eager", device="cpu"),
        causal_mask(4, 4, impl="veomni_eager", device="cpu"),
    )
    torch.testing.assert_close(
        flex_visible(causal_mask(4, 4, impl="flex_attention", device="cpu"), 4, 4),
        flex_visible(causal_mask(4, 4, impl="veomni_flex_attention", device="cpu"), 4, 4),
    )


_SHAPE_APIS_REJECTED_BY_BACKEND = {
    ("veomni_magi_attention", "sliding_window_mask"),
    ("veomni_sage_attention", "packed_causal_mask"),
    ("veomni_sage_attention", "sliding_window_mask"),
}


@pytest.mark.parametrize("impl", [name for name, _, _ in _VEOMNI_HF_PATCHES])
def test_shape_masks_dispatch_every_registered_veomni_name(impl):
    """Every registered ``veomni_*`` name reaches a backend branch in each shape API."""
    calls = (
        (causal_mask, {}),
        (sliding_window_mask, {"sliding_window": 4}),
        (packed_causal_mask, {"cu_seqlens": torch.tensor([0, 3, 8], dtype=torch.int32)}),
    )
    for api, kwargs in calls:
        if (impl, api.__name__) in _SHAPE_APIS_REJECTED_BY_BACKEND:
            with pytest.raises(ValueError) as error:
                api(8, 8, impl=impl, device="cpu", **kwargs)
            assert "unsupported attention impl" not in str(error.value)
        else:
            api(8, 8, impl=impl, device="cpu", **kwargs)


def test_eager_causal_is_additive_like_hf():
    built = ALL_MASK_ATTENTION_FUNCTIONS["eager"](batch_size=1, q_length=4, kv_length=4, device="cpu")
    shaped = causal_mask(4, 4, impl="eager", device="cpu")
    torch.testing.assert_close(shaped, built)
    assert shaped.dtype == torch.float32
    keep = torch.tril(torch.ones(4, 4, dtype=torch.bool))
    torch.testing.assert_close(shaped[0, 0][keep], torch.zeros(keep.sum(), dtype=torch.float32))
    blocked = shaped[0, 0][~keep]
    torch.testing.assert_close(blocked, torch.full_like(blocked, torch.finfo(torch.float32).min))


def test_sdpa_cached_causal_aligns_with_hf_builder():
    built = sdpa_attention_mask_builder(1, 2, 4, q_offset=2, device="cpu")
    shaped = causal_mask(2, 4, impl="sdpa", device="cpu")
    assert built is not None
    torch.testing.assert_close(shaped, built)
    torch.testing.assert_close(shaped[0, 0], torch.ones(2, 4, dtype=torch.bool).tril(diagonal=2))


def test_sdpa_sliding_aligns_with_hf_builder():
    built = sdpa_attention_mask_builder(1, 4, 4, device="cpu", sliding_window=2, allow_is_causal_skip=False)
    shaped = sliding_window_mask(4, 4, impl="sdpa", device="cpu", sliding_window=2)
    torch.testing.assert_close(shaped, built)
    expected = torch.tensor(
        [
            [True, False, False, False],
            [True, True, False, False],
            [False, True, True, False],
            [False, False, True, True],
        ]
    )
    torch.testing.assert_close(shaped[0, 0], expected)


def test_eager_sliding_is_additive_like_hf():
    built = ALL_MASK_ATTENTION_FUNCTIONS["eager"](
        batch_size=1,
        q_length=4,
        kv_length=4,
        device="cpu",
        mask_function=and_masks(causal_mask_function, sliding_window_overlay(2)),
    )
    shaped = sliding_window_mask(4, 4, impl="eager", device="cpu", sliding_window=2)
    torch.testing.assert_close(shaped, built)
    assert shaped.dtype == torch.float32


def test_eager_packed_with_long_padding_mask_is_additive():
    cu_seqlens = torch.tensor([0, 2, 4])
    attention_mask = torch.ones(1, 4, dtype=torch.long)
    shaped = packed_causal_mask(
        4,
        4,
        impl="eager",
        device="cpu",
        cu_seqlens=cu_seqlens,
        attention_mask=attention_mask,
        dtype=torch.float32,
    )
    assert shaped.dtype == torch.float32
    keep = torch.zeros(4, 4, dtype=torch.bool)
    keep[:2, :2] = torch.tril(torch.ones(2, 2, dtype=torch.bool))
    keep[2:, 2:] = torch.tril(torch.ones(2, 2, dtype=torch.bool))
    torch.testing.assert_close(shaped[0, 0][keep], torch.zeros(keep.sum(), dtype=torch.float32))
    blocked = shaped[0, 0][~keep]
    torch.testing.assert_close(blocked, torch.full_like(blocked, torch.finfo(torch.float32).min))


@pytest.mark.parametrize("impl", ("sdpa", "veomni_sdpa"))
def test_sdpa_packed_shape_isolates_segments(impl):
    shaped = packed_causal_mask(4, 4, impl=impl, device="cpu", cu_seqlens=torch.tensor([0, 2, 4]))
    keep = torch.zeros(4, 4, dtype=torch.bool)
    keep[:2, :2] = torch.tril(torch.ones(2, 2, dtype=torch.bool))
    keep[2:, 2:] = torch.tril(torch.ones(2, 2, dtype=torch.bool))
    assert shaped.dtype == torch.bool
    torch.testing.assert_close(shaped[0, 0], keep)


@pytest.mark.parametrize("impl", ("eager", "sdpa", "flex_attention", "magi_attention"))
def test_packed_cached_uses_independent_query_and_key_segments(impl):
    """Cross-length packed masks align each query with its paired key segment."""
    expected = torch.tensor(
        [
            [True, True, True, False, False, False],
            [True, True, True, True, False, False],
            [False, False, False, False, True, True],
        ]
    )
    for key_lengths_name in ("cu_seqlens_k", "cu_seq_lens_k"):
        shaped = packed_causal_mask(
            3,
            6,
            impl=impl,
            device="cpu",
            cu_seqlens=torch.tensor([0, 2, 3]),
            **{key_lengths_name: torch.tensor([0, 4, 6])},
        )
        if impl == "eager":
            visible = shaped[0, 0] == 0
        elif impl == "sdpa":
            visible = shaped[0, 0]
        elif impl == "flex_attention":
            visible = flex_visible(shaped, 3, 6)
        else:
            visible = materialize_magi_mask(shaped, 3, 6)[0, 0]
        torch.testing.assert_close(visible, expected, msg=key_lengths_name)


def test_flex_causal_aligns_with_hf_builder():
    built = flex_attention_mask_builder(1, 4, 4, device="cpu")
    shaped = causal_mask(4, 4, impl="flex_attention", device="cpu")
    torch.testing.assert_close(flex_visible(shaped, 4, 4), flex_visible(built, 4, 4))


def test_flex_cached_causal_uses_query_offset():
    shaped = causal_mask(2, 4, impl="flex_attention", device="cpu")
    expected = torch.tensor(
        [
            [True, True, True, False],
            [True, True, True, True],
        ]
    )
    torch.testing.assert_close(flex_visible(shaped, 2, 4), expected)


def test_flex_shape_forwards_requested_device(monkeypatch):
    captured = {}
    sentinel = object()

    def fake_builder(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(shape_mask, "flex_attention_mask_builder", fake_builder)

    assert causal_mask(2, 4, impl="flex_attention", device="cuda:7") is sentinel
    assert captured["q_offset"] == 2
    assert captured["device"] == "cuda:7"


def test_magi_causal_aligns_with_hf_builder():
    built = magi_attention_mask_builder(1, 4, 4, device="cpu")
    shaped = causal_mask(4, 4, impl="magi_attention", device="cpu")
    torch.testing.assert_close(shaped.q_ranges, built.q_ranges)
    torch.testing.assert_close(shaped.k_ranges, built.k_ranges)
    torch.testing.assert_close(shaped.attn_type_map, built.attn_type_map)


def test_magi_cached_causal_uses_bottom_right_alignment():
    built = magi_attention_mask_builder(1, 2, 4, q_offset=2, device="cpu")
    shaped = causal_mask(2, 4, impl="magi_attention", device="cpu")
    expected = torch.tensor(
        [
            [True, True, True, False],
            [True, True, True, True],
        ]
    )
    torch.testing.assert_close(materialize_magi_mask(shaped, 2, 4), materialize_magi_mask(built, 2, 4))
    torch.testing.assert_close(materialize_magi_mask(shaped, 2, 4)[0, 0], expected)


def test_packed_self_attention_reuses_shared_cu_seqlens(monkeypatch):
    """Self-attention shares one cu_seqlens object; validate and expand it once."""
    from veomni.ops.kernels.attention.mask import packed as packed_mask

    counts = {"validated": 0, "segment_ids": 0}
    real_validated = packed_mask._validated_cu_seqlens
    real_segment_ids = packed_mask._segment_ids

    def counting_validated(cu_seqlens, length, device, batch_size=1):
        counts["validated"] += 1
        return real_validated(cu_seqlens, length, device, batch_size)

    def counting_segment_ids(cu_seqlens, positions):
        counts["segment_ids"] += 1
        return real_segment_ids(cu_seqlens, positions)

    monkeypatch.setattr(packed_mask, "_validated_cu_seqlens", counting_validated)
    monkeypatch.setattr(packed_mask, "_segment_ids", counting_segment_ids)

    shared = torch.tensor([0, 2, 4], dtype=torch.int32)
    kwargs = {
        "mask_function": lambda *args: True,
        "q_length": 4,
        "kv_length": 4,
        "q_offset": 0,
        "kv_offset": 0,
        "device": "cpu",
    }
    packed_mask.packed_mask_function(cu_seqlens=shared, cu_seqlens_k=None, **kwargs)
    assert counts == {"validated": 1, "segment_ids": 1}

    counts["validated"] = counts["segment_ids"] = 0
    packed_mask.packed_mask_function(cu_seqlens=shared, cu_seqlens_k=shared, **kwargs)
    assert counts == {"validated": 1, "segment_ids": 1}

    counts["validated"] = counts["segment_ids"] = 0
    packed_mask.packed_mask_function(cu_seqlens=shared, cu_seqlens_k=shared.clone(), **kwargs)
    assert counts == {"validated": 2, "segment_ids": 2}


def _batch_visible(shaped, impl: str, batch_size: int, length: int) -> torch.Tensor:
    if impl == "eager":
        return shaped[:, 0] == 0
    query_idx = torch.arange(length)
    key_idx = torch.arange(length)
    return torch.stack(
        [shaped.mask_mod(batch_idx, 0, query_idx[:, None], key_idx[None, :]) for batch_idx in range(batch_size)]
    )


@pytest.mark.parametrize("impl", ("eager", "flex_attention"))
def test_packed_mask_reads_batch_flattened_cu_seqlens(impl):
    """(2, 8) packing stores [0, 8, 16]; each row keeps its own segments."""
    shaped = packed_causal_mask(
        8,
        8,
        impl=impl,
        device="cpu",
        cu_seqlens=torch.tensor([0, 8, 16]),
        batch_size=2,
    )
    causal = torch.tril(torch.ones(8, 8, dtype=torch.bool))
    torch.testing.assert_close(_batch_visible(shaped, impl, 2, 8), causal.expand(2, 8, 8))

    mixed = packed_causal_mask(
        8,
        8,
        impl=impl,
        device="cpu",
        cu_seqlens=torch.tensor([0, 3, 8, 16]),
        batch_size=2,
    )
    mixed_visible = _batch_visible(mixed, impl, 2, 8)
    row0 = torch.zeros(8, 8, dtype=torch.bool)
    row0[:3, :3] = torch.tril(torch.ones(3, 3, dtype=torch.bool))
    row0[3:, 3:] = torch.tril(torch.ones(5, 5, dtype=torch.bool))
    torch.testing.assert_close(mixed_visible[0], row0)
    torch.testing.assert_close(mixed_visible[1], causal)


def _packed_cached_rows_expected(impl, flattened, device):
    q = [0, 2, 3]
    k = [0, 4, 6]
    if flattened:
        q.extend([4, 6])
        k.extend([8, 12])
    mask = packed_causal_mask(
        3, 6, impl=impl, device=device, batch_size=2, cu_seqlens=torch.tensor(q), cu_seqlens_k=torch.tensor(k)
    )
    return q, k, mask


@pytest.mark.parametrize("impl", ("eager", "flex_attention"))
@pytest.mark.parametrize("flattened", [False, True])
def test_packed_cached_rows_use_local_key_positions(impl, flattened):
    q, k, mask = _packed_cached_rows_expected(impl, flattened, "cpu")
    for row in range(2):
        offset = 2 if flattened and row else 0
        expected = packed_causal_mask(
            3,
            6,
            impl="eager",
            device="cpu",
            cu_seqlens=torch.tensor(q[offset : offset + 3]) - q[offset],
            cu_seqlens_k=torch.tensor(k[offset : offset + 3]) - k[offset],
        )
        actual = mask[row, 0] if impl == "eager" else mask.mask_mod(row, 0, torch.arange(3)[:, None], torch.arange(6))
        torch.testing.assert_close(actual, expected[0, 0] if impl == "eager" else expected[0, 0] == 0)


_ACCEL_DEVICE_PARAMS = [
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.launch_plan(provider=LaunchSpec()),
            pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="CUDA not available"),
        ],
    ),
    pytest.param(
        "npu",
        marks=[
            pytest.mark.launch_plan(provider=LaunchSpec()),
            pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU not available"),
        ],
    ),
]


@pytest.mark.parametrize("device", _ACCEL_DEVICE_PARAMS)
@pytest.mark.parametrize("flattened", [False, True])
def test_packed_cached_rows_eager_on_accelerator(device, flattened):
    if get_device_type() != device:
        pytest.skip(f"{device} is not the active accelerator")
    q, k, mask = _packed_cached_rows_expected("eager", flattened, device)
    for row in range(2):
        offset = 2 if flattened and row else 0
        expected = packed_causal_mask(
            3,
            6,
            impl="eager",
            device=device,
            cu_seqlens=torch.tensor(q[offset : offset + 3]) - q[offset],
            cu_seqlens_k=torch.tensor(k[offset : offset + 3]) - k[offset],
        )
        torch.testing.assert_close(mask[row, 0], expected[0, 0])


@pytest.mark.launch_plan(provider=LaunchSpec())
@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="compiled FlexAttention requires CUDA")
@pytest.mark.parametrize("flattened", [False, True])
def test_packed_cached_rows_compiled_flex_on_cuda(flattened):
    device = "cuda"
    q, k, mask = _packed_cached_rows_expected("flex_attention", flattened, device)
    for row in range(2):
        offset = 2 if flattened and row else 0
        expected = packed_causal_mask(
            3,
            6,
            impl="eager",
            device=device,
            cu_seqlens=torch.tensor(q[offset : offset + 3]) - q[offset],
            cu_seqlens_k=torch.tensor(k[offset : offset + 3]) - k[offset],
        )
        actual = mask.mask_mod(row, 0, torch.arange(3, device=device)[:, None], torch.arange(6, device=device))
        torch.testing.assert_close(actual, expected[0, 0] == 0)


@pytest.mark.parametrize("cu", [[1, 2, 4], [0, 2, 3], [0, 2, 5]])
def test_packed_mask_rejects_bad_endpoints(cu):
    with pytest.raises(ValueError, match="must run from"):
        packed_causal_mask(4, 4, impl="eager", device="cpu", cu_seqlens=torch.tensor(cu))


def test_packed_mask_rejects_mixed_query_key_layouts():
    with pytest.raises(ValueError, match="same number of batch rows"):
        packed_causal_mask(
            4,
            4,
            impl="eager",
            device="cpu",
            batch_size=2,
            cu_seqlens=torch.tensor([0, 2, 4]),
            cu_seqlens_k=torch.tensor([0, 4, 8]),
        )


def test_packed_mask_rejects_flattened_segments_that_cross_rows():
    with pytest.raises(ValueError, match="row boundary"):
        packed_causal_mask(
            8,
            8,
            impl="eager",
            device="cpu",
            cu_seqlens=torch.tensor([0, 12, 16]),
            batch_size=2,
        )


def test_magi_packed_aligns_with_from_cu_seqlens():
    cu_seqlens = torch.tensor([0, 2, 4])
    built = MagiAttentionMask.from_cu_seqlens(cu_seqlens)
    shaped = packed_causal_mask(4, 4, impl="magi_attention", device="cpu", cu_seqlens=cu_seqlens)
    torch.testing.assert_close(shaped.q_ranges, built.q_ranges)
    torch.testing.assert_close(shaped.k_ranges, built.k_ranges)
    torch.testing.assert_close(shaped.attn_type_map, built.attn_type_map)


@pytest.mark.parametrize("impl", ("eager", "flex_attention", "magi_attention"))
def test_packed_mask_uses_post_ulysses_lengths(monkeypatch, impl):
    state = SimpleNamespace(ulysses_size=2, async_enabled=False)
    monkeypatch.setattr(ulysses_mask, "should_apply_ulysses", lambda *, skip_ulysses=False: not skip_ulysses)
    monkeypatch.setattr(ulysses_mask, "get_parallel_state", lambda: state)
    for module in (sdpa_mask, flex_mask):
        monkeypatch.setattr(module, "should_apply_ulysses", lambda *, skip_ulysses=False: not skip_ulysses)

    shaped = packed_causal_mask(
        4,
        4,
        impl=impl,
        device="cpu",
        cu_seqlens=torch.tensor([0, 4, 8]),
    )

    if impl == "magi_attention":
        assert shaped.q_ranges.tolist() == [[0, 4], [4, 8]]
        assert shaped.k_ranges.tolist() == [[0, 4], [4, 8]]
        return
    visible = shaped[0, 0] == 0 if impl == "eager" else flex_visible(shaped, 8, 8)
    expected = torch.zeros(8, 8, dtype=torch.bool)
    expected[:4, :4] = torch.tril(torch.ones(4, 4, dtype=torch.bool))
    expected[4:, 4:] = torch.tril(torch.ones(4, 4, dtype=torch.bool))
    torch.testing.assert_close(visible, expected)


@pytest.mark.parametrize(
    ("cu_seqlens", "cu_seqlens_k", "match"),
    (
        (torch.tensor([0, 4]), None, r"cu_seqlens_q must end at the full sequence length \(8\)"),
        (
            torch.tensor([0, 8]),
            torch.tensor([0, 4]),
            r"cu_seqlens_k must end at the full sequence length \(8\)",
        ),
    ),
    ids=("query", "key"),
)
def test_magi_packed_rejects_incomplete_coverage(cu_seqlens, cu_seqlens_k, match):
    kwargs = {} if cu_seqlens_k is None else {"cu_seqlens_k": cu_seqlens_k}
    with pytest.raises(ValueError, match=match):
        packed_causal_mask(
            8,
            8,
            impl="magi_attention",
            device="cpu",
            cu_seqlens=cu_seqlens,
            **kwargs,
        )


@pytest.mark.parametrize("impl", ("eager", "magi_attention"))
@pytest.mark.parametrize(
    ("cu_seqlens", "error", "match"),
    (
        (torch.tensor([0.0, 2.0, 4.0]), TypeError, "dtype int32 or int64"),
        (torch.tensor([0, 3, 2, 4]), ValueError, "strictly increasing"),
    ),
)
def test_packed_mask_rejects_invalid_cumulative_lengths(impl, cu_seqlens, error, match):
    with pytest.raises(error, match=match):
        packed_causal_mask(4, 4, impl=impl, device="cpu", cu_seqlens=cu_seqlens)


@pytest.mark.parametrize(
    ("mask_builder", "impl", "kwargs", "custom_arg"),
    (
        pytest.param(causal_mask, "flash_attention_2", {}, "or_mask_function", id="causal-flash"),
        pytest.param(causal_mask, "magi_attention", {}, "or_mask_function", id="causal-magi"),
        pytest.param(
            packed_causal_mask,
            "flash_attention_2",
            {"cu_seqlens": torch.tensor([0, 4])},
            "and_mask_function",
            id="packed-flash",
        ),
        pytest.param(
            packed_causal_mask,
            "magi_attention",
            {"cu_seqlens": torch.tensor([0, 4])},
            "and_mask_function",
            id="packed-magi",
        ),
        pytest.param(
            sliding_window_mask,
            "flash_attention_2",
            {"sliding_window": 2},
            "or_mask_function",
            id="sliding-flash",
        ),
    ),
)
def test_shape_mask_rejects_unrepresentable_custom_visibility(mask_builder, impl, kwargs, custom_arg):
    call_kwargs = {**kwargs, custom_arg: lambda *args: torch.tensor(True)}
    with pytest.raises(ValueError, match="custom mask_function"):
        mask_builder(
            4,
            4,
            impl=impl,
            device="cpu",
            **call_kwargs,
        )


def test_magi_sliding_window_is_unsupported():
    with pytest.raises(ValueError, match="sliding windows in ranges"):
        sliding_window_mask(4, 4, impl="magi_attention", device="cpu", sliding_window=2)


@pytest.mark.parametrize(
    ("impl", "module"),
    (
        ("flex_attention", flex_mask),
        ("sdpa", sdpa_mask),
        ("magi_attention", magi_mask),
    ),
)
def test_causal_mask_forwards_skip_ulysses(monkeypatch, impl, module):
    state = SimpleNamespace(ulysses_size=2, async_enabled=False)
    monkeypatch.setattr(ulysses_mask, "should_apply_ulysses", lambda *, skip_ulysses=False: not skip_ulysses)
    monkeypatch.setattr(ulysses_mask, "get_parallel_state", lambda: state)
    if hasattr(module, "should_apply_ulysses"):
        monkeypatch.setattr(module, "should_apply_ulysses", lambda *, skip_ulysses=False: not skip_ulysses)
    if impl == "magi_attention":
        expanded = causal_mask(4, 4, impl=impl, device="cpu")
        skipped = causal_mask(4, 4, impl=impl, device="cpu", skip_ulysses=True)
        assert expanded.q_ranges.tolist() == [[0, 8]]
        assert skipped.q_ranges.tolist() == [[0, 4]]
        return
    expanded = causal_mask(4, 4, impl=impl, device="cpu", attention_mask=torch.ones(1, 8, dtype=torch.bool))
    skipped = causal_mask(
        4, 4, impl=impl, device="cpu", skip_ulysses=True, attention_mask=torch.ones(1, 4, dtype=torch.bool)
    )
    assert tuple(expanded.shape[-2:]) == (8, 8)
    assert tuple(skipped.shape[-2:]) == (4, 4)
