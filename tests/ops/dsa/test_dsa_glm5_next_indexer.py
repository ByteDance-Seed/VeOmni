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

"""``dsa_indexer`` ``glm5_next`` rows: eager reference and CANN ``pool_key_indexer``.

The fused kernel cannot express every call: it pools from token 0 and maps
query row ``i`` onto pool row ``i``, while GLM starts pooling at the first valid
token. Every out-of-contract case raises an explicit ``ValueError`` pointing at
the eager row; constructing and validating those inputs is host work that runs
without an accelerator. The parity case runs the real kernel on Ascend when the
installed CANN exposes ``pool_key_indexer``.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops import OP_REGISTRY
from veomni.ops.kernels.dsa.indexer.glm5_next import cann as cann_indexer
from veomni.ops.kernels.dsa.indexer.glm5_next import eager as eager_indexer
from veomni.utils.device import IS_NPU_AVAILABLE, get_device_type


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

_HEAD_DIM = 128


def _inputs(
    *,
    batch: int = 1,
    seq_len: int = 16,
    heads: int = 2,
    head_dim: int = _HEAD_DIM,
    index_kpool: int = 4,
    padded: bool = False,
    cache_len: int = 0,
    model_pools: bool = False,
):
    """Causal, unpadded k-pool inputs in GLM's layout."""
    dtype = torch.bfloat16
    if model_pools:
        num_pools = (seq_len + index_kpool - 1) // index_kpool
    else:
        num_pools = seq_len // index_kpool

    q = torch.randn(batch, seq_len, heads, head_dim, dtype=dtype)
    pool_keys = torch.randn(batch, num_pools, head_dim, dtype=dtype)
    offsets = torch.arange(num_pools * index_kpool).view(1, num_pools, index_kpool)
    pool_indices = offsets.expand(batch, num_pools, index_kpool).clone()
    pool_valid = torch.ones(batch, num_pools, dtype=torch.bool)
    if model_pools and seq_len % index_kpool:
        # get_pooled_states keeps a ceil() trailing partial pool and marks it
        # invalid with -1 positions beyond the sequence.
        pool_valid[:, -1] = False
        pool_indices = torch.where(
            pool_indices < seq_len,
            pool_indices,
            torch.full_like(pool_indices, -1),
        )
    weights_raw = torch.randn(batch, seq_len, heads, dtype=dtype)

    kv_len = seq_len + cache_len
    q_pos = torch.arange(seq_len).view(1, seq_len, 1) + cache_len
    kv_pos = torch.arange(kv_len).view(1, 1, kv_len)
    visible_tokens = (kv_pos <= q_pos).expand(batch, seq_len, kv_len).clone()
    valid_keys = torch.ones(batch, kv_len, dtype=torch.bool)
    attention_mask = torch.ones(batch, seq_len, dtype=torch.bool)
    if padded:
        # Drop the first two keys, so pooling in GLM would start at token 2.
        valid_keys[:, :2] = False
        visible_tokens[:, :, :2] = False
        attention_mask[:, :2] = False
    return {
        "q": q,
        "pool_keys": pool_keys,
        "pool_indices": pool_indices,
        "pool_valid": pool_valid,
        "weights_raw": weights_raw,
        "visible_tokens": visible_tokens,
        "valid_keys": valid_keys,
        "attention_mask": attention_mask,
        "index_topk": 8,
        "index_kpool": index_kpool,
        "sm_scale": head_dim**-0.5,
        "always_tail": True,
    }


def _run(wrapper, kwargs):
    return wrapper(**kwargs)


def test_row_is_registered_for_npu_only():
    entries = {entry.impl: entry for entry in OP_REGISTRY.list_entries("dsa_indexer", "glm5_next")}
    assert entries["eager"].wrapper is eager_indexer.wrapper
    assert entries["eager"].requirement is None
    assert entries["cann"].wrapper is cann_indexer.wrapper
    assert entries["cann"].requirement is not None
    assert entries["cann"].requirement.device == "npu"
    assert entries["cann"].requires == ("cann_ops_transformer",)


def test_cann_row_detects_the_optional_pool_key_indexer_op(monkeypatch):
    monkeypatch.setattr(cann_indexer, "_cann_ops", lambda: SimpleNamespace())
    monkeypatch.setattr(cann_indexer, "_OP", None)
    assert cann_indexer.is_available() is False
    with pytest.raises(ImportError, match="pool_key_indexer"):
        cann_indexer._pool_key_indexer()

    def kernel(*args, **kwargs):
        return None

    monkeypatch.setattr(cann_indexer, "_cann_ops", lambda: SimpleNamespace(pool_key_indexer=kernel))
    assert cann_indexer.is_available() is True
    assert cann_indexer._pool_key_indexer() is kernel


def test_eager_row_selects_whole_pools_and_appends_the_tail():
    kwargs = _inputs(seq_len=16, index_kpool=4)
    out = _run(eager_indexer.wrapper, kwargs)

    assert out.dtype == torch.int32
    # index_topk (8) + index_kpool - 1 (3)
    assert tuple(out.shape) == (1, 16, 11)
    # Every live entry is a real token id, and rows never see the future.
    live = out[0] >= 0
    assert bool((out[0][live] < 16).all())
    for row in range(16):
        assert bool((out[0, row][out[0, row] >= 0] <= row).all())


def _duplicate_one_pool(kwargs):
    """Give the row more pools than the sequence layout allows."""
    for key in ("pool_keys", "pool_indices", "pool_valid"):
        kwargs[key] = torch.cat([kwargs[key], kwargs[key][:, :1]], dim=1)


@pytest.mark.parametrize(
    ("overrides", "mutate", "reason"),
    [
        ({"padded": True}, None, "sequence has padding"),
        ({"cache_len": 4}, None, "indexer cache is non-empty (kv_len != q_len)"),
        ({"head_dim": 64}, None, "index_head_dim=64 is not in"),
        ({"index_kpool": 1}, None, "index_kpool must be at least 2"),
        ({"index_kpool": 3}, None, "index_topk is not a multiple of index_kpool"),
        ({}, lambda kwargs: kwargs.__setitem__("index_topk", 0), "index_topk must be positive"),
        ({}, _duplicate_one_pool, "complete pools for"),
        (
            {},
            lambda kwargs: kwargs["pool_valid"].__setitem__((0, -1), False),
            "an incomplete pool survived pooling",
        ),
        (
            {},
            lambda kwargs: kwargs["pool_indices"].__setitem__((0, 0, 0), 4),
            "pool_indices are not the contiguous 0-based layout",
        ),
        ({}, lambda kwargs: kwargs.__setitem__("always_tail", False), "index_kpool_always_select_tail is off"),
        ({}, lambda kwargs: kwargs.__setitem__("sm_scale", 0.5), "the kernel hard-codes it"),
    ],
    ids=[
        "padding",
        "cache",
        "head-dim",
        "kpool-too-small",
        "topk-multiple",
        "topk-nonpositive",
        "pool-count-mismatch",
        "incomplete-pool",
        "non-contiguous-pools",
        "tail-disabled",
        "sm-scale",
    ],
)
def test_cann_row_rejects_out_of_contract_calls(overrides, mutate, reason):
    kwargs = _inputs(**overrides)
    if mutate is not None:
        mutate(kwargs)
    if reason in (
        "an incomplete pool survived pooling",
        "pool_indices are not the contiguous 0-based layout",
    ):
        # The mask hint alone must never bypass pool layout validation for
        # callers that did not supply the model's pool_layout_is_canonical flag.
        kwargs["attention_mask_is_all_ones"] = True
    assert cann_indexer._fallback_reason(**kwargs) is not None
    with pytest.raises(ValueError, match=re.escape(reason)):
        cann_indexer.wrapper(**kwargs)


@pytest.mark.parametrize(
    ("batch", "seq_len", "index_kpool", "index_topk", "model_pools"),
    [
        (2, 10, 4, 32, True),
        (1, 8, 4, 16, False),
        (2, 2, 4, 8, True),
    ],
    ids=["partial-tail", "complete-pools", "shorter-than-one-pool"],
)
def test_cann_row_handles_short_sequences_without_kernel(
    monkeypatch, batch, seq_len, index_kpool, index_topk, model_pools
):
    kwargs = _inputs(batch=batch, seq_len=seq_len, index_kpool=index_kpool, model_pools=model_pools)
    kwargs["index_topk"] = index_topk
    assert cann_indexer._fallback_reason(**kwargs) is None

    def _unexpected_kernel():
        raise AssertionError("short-sequence path must not call pool_key_indexer")

    monkeypatch.setattr(cann_indexer, "_pool_key_indexer", _unexpected_kernel)
    expected = eager_indexer.wrapper(**kwargs)
    actual = cann_indexer.wrapper(**kwargs)
    assert actual.dtype == expected.dtype == torch.int32
    assert tuple(actual.shape) == tuple(expected.shape)
    for row_idx in range(seq_len):
        for batch_idx in range(batch):
            got = {int(token) for token in actual[batch_idx, row_idx].tolist() if token >= 0}
            want = {int(token) for token in expected[batch_idx, row_idx].tolist() if token >= 0}
            assert got == want == set(range(row_idx + 1))


def test_cann_row_accepts_the_structural_trailing_partial_pool():
    kwargs = _inputs(seq_len=10, index_kpool=4, model_pools=True)
    assert cann_indexer._fallback_reason(**kwargs) is None
    kwargs["attention_mask_is_all_ones"] = True
    assert cann_indexer._fallback_reason(**kwargs) is None


def test_cann_row_layout_flag_skips_pool_value_checks():
    kwargs = _inputs(seq_len=10, index_kpool=4, model_pools=True)
    kwargs["attention_mask_is_all_ones"] = True
    kwargs["pool_indices"][0, 0, 0] = 4
    assert cann_indexer._fallback_reason(**kwargs) == "pool_indices are not the contiguous 0-based layout"
    assert cann_indexer._fallback_reason(**kwargs, pool_layout_is_canonical=True) is None


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not IS_NPU_AVAILABLE or not cann_indexer.is_available(),
    reason="needs Ascend NPU and cann_ops_transformer.pool_key_indexer",
)
@pytest.mark.parametrize(
    "seq_len, heads, index_kpool, index_topk",
    [(16, 4, 4, 8), (12, 2, 4, 8), (10, 2, 4, 8), (32, 4, 4, 16)],
    ids=["s16", "s12", "s10-tail", "s32"],
)
def test_cann_matches_eager(seq_len, heads, index_kpool, index_topk):
    device = get_device_type()
    torch.manual_seed(0)
    batch = 1

    q = torch.randn(batch, seq_len, heads, 128, dtype=torch.bfloat16, device=device)
    # Match the model's get_pooled_states producer: ceil() pools with a trailing
    # partial pool marked invalid (and -1 beyond seq_len).
    kwargs = _inputs(seq_len=seq_len, index_kpool=index_kpool, model_pools=True)
    kwargs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in kwargs.items()}
    kwargs["q"] = q
    kwargs["pool_keys"] = torch.randn(batch, kwargs["pool_keys"].shape[1], 128, dtype=torch.bfloat16, device=device)
    kwargs["weights_raw"] = torch.randn(batch, seq_len, heads, dtype=torch.bfloat16, device=device)
    kwargs["index_topk"] = index_topk
    kwargs["attention_mask_is_all_ones"] = True
    kwargs["pool_layout_is_canonical"] = True
    assert cann_indexer._fallback_reason(**kwargs) is None, "case should exercise the fused kernel"

    expected = _run(eager_indexer.wrapper, kwargs)
    actual = _run(cann_indexer.wrapper, kwargs)
    assert tuple(actual.shape) == tuple(expected.shape)
    # The kernel accumulates the pool scores in bf16, so compare the selected
    # token *sets* per row rather than the order the ties are broken in.
    for row in range(seq_len):
        got = {int(t) for t in actual[0, row].tolist() if t >= 0}
        want = {int(t) for t in expected[0, row].tolist() if t >= 0}
        assert got == want, f"row {row}: got {sorted(got)} want {sorted(want)}"
