# Copyright 2026 ByteDance Ltd. and/or its affiliates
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

"""Qwen4-Exp ``qsa_indexer`` eager and ``npu_ascendc`` rows."""

import importlib.util
from types import SimpleNamespace

import pytest
import torch

from veomni.ops import resolve_op
from veomni.ops.kernels.qsa_indexer.standard import npu_ascendc
from veomni.utils.device import IS_NPU_AVAILABLE


def _select():
    return resolve_op("qsa_indexer", "standard", "eager").wrapper


@pytest.mark.parametrize(
    "device_type",
    ["cpu", pytest.param("npu", marks=pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="requires Ascend"))],
)
@pytest.mark.parametrize("key_length", [511, 513, 29166])
@pytest.mark.parametrize("quantized", [False, True])
def test_eager_matches_inf_reference(device_type: str, key_length: int, quantized: bool):
    """Finite -1.0 masking matches an -inf reference, including cutoff ties."""
    rows, k = 143, min(512, key_length)
    scores = torch.rand((1, rows, key_length), generator=torch.Generator().manual_seed(38))
    if quantized:
        scores = (scores * 4).floor()
    visible = torch.zeros_like(scores, dtype=torch.bool)
    for row in range(rows - 6):
        count = min((1951 + row) // 4, key_length)
        visible[0, row, key_length - count :] = True
    visible[0, -3:, -1] = True
    reference = scores.masked_fill(~visible, float("-inf")).sort(dim=-1, descending=True).values[..., :k]

    picked, valid = _select()(scores.to(device_type), visible.to(device_type), k)
    picked, valid = picked.cpu(), valid.cpu()
    values = scores.gather(-1, picked).masked_fill(~valid, float("-inf"))

    torch.testing.assert_close(values.sort(dim=-1, descending=True).values, reference, rtol=0, atol=0)
    assert torch.equal(valid.sum(dim=-1), visible.sum(dim=-1).clamp(max=k))
    assert not valid[0, -6:-3].any()


def test_cpu_validity_gather_stays_boolean(monkeypatch):
    """The int8 gather exists for NPU bool gather, so CPU must not take it."""
    scores = torch.tensor([[[0.2, 0.0, 1.0]]])
    visible = torch.tensor([[[True, False, True]]])
    original = torch.Tensor.to
    casts: list[object] = []

    def recording_to(self, *args, **kwargs):
        if args and args[0] is torch.int8:
            casts.append(self.dtype)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", recording_to)
    blocks, valid = _select()(scores, visible, 2)

    assert casts == []
    assert valid.dtype is torch.bool
    assert blocks.shape == valid.shape == (1, 1, 2)
    assert valid.all()


# --- npu_ascendc row: CPU contract checks (every rejection below fires before
# --- the row touches the CANN operator, so no accelerator is needed).


def _ascendc_inputs(batch: int, seq_len: int, blocks: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(11)
    return (
        torch.randn(batch, seq_len, 2, 128),
        torch.randn(1, blocks, 128),
    )


@pytest.mark.parametrize("give_packed", [False, True], ids=["cu_only", "packed"])
def test_ascendc_rejects_packed_layout_with_batch(give_packed: bool):
    """The packed layout requires batch_size=1, whatever the segment lengths are."""
    q, pooled_keys = _ascendc_inputs(batch=2, seq_len=8, blocks=4)

    with pytest.raises(ValueError, match="batch_size=1"):
        npu_ascendc.wrapper(
            q,
            pooled_keys,
            cu_seq_lens_q=torch.tensor([0, 8, 16], dtype=torch.int32),
            packed_seq_lens=[8, 8] if give_packed else None,
            compress_ratio=4,
            block_topk=2,
        )


def test_ascendc_rejects_packed_without_cu():
    """Packed segment lengths arrive with cumulative boundaries, never alone."""
    q, pooled_keys = _ascendc_inputs(batch=1, seq_len=30, blocks=7)

    with pytest.raises(ValueError, match="together with cu_seq_lens_q"):
        npu_ascendc.wrapper(
            q,
            pooled_keys,
            packed_seq_lens=[9, 16, 5],
            compress_ratio=4,
            block_topk=2,
        )


def test_ascendc_rejects_segment_cover_mismatch():
    """Segment lengths must cover the batch before anything else runs."""
    q, pooled_keys = _ascendc_inputs(batch=1, seq_len=12, blocks=3)

    with pytest.raises(ValueError, match="cover the batch"):
        npu_ascendc.wrapper(
            q,
            pooled_keys,
            cu_seq_lens_q=torch.tensor([0, 8], dtype=torch.int32),
            compress_ratio=4,
            block_topk=2,
        )


def test_ascendc_rejects_sequence_parallelism(monkeypatch: pytest.MonkeyPatch):
    """Ulysses/CP layouts are outside the row's contract."""
    q, pooled_keys = _ascendc_inputs(batch=1, seq_len=8, blocks=2)
    monkeypatch.setattr(
        "veomni.distributed.parallel_state.get_parallel_state",
        lambda: SimpleNamespace(ulysses_enabled=True, cp_enabled=False),
    )

    with pytest.raises(RuntimeError, match="sequence parallelism"):
        npu_ascendc.wrapper(q, pooled_keys, compress_ratio=4, block_topk=2)


def test_ascendc_rejects_non_npu_tensors():
    """A valid CPU layout is rejected loudly instead of reaching the CANN operator."""
    q, pooled_keys = _ascendc_inputs(batch=1, seq_len=8, blocks=2)

    with pytest.raises(ValueError, match="unsupported by CANN LightningIndexerV2"):
        npu_ascendc.wrapper(q, pooled_keys, compress_ratio=4, block_topk=2)


def test_ascendc_rejects_block_topk_above_2048():
    """Budgets above the contiguous CANN range reject up front, not per segment."""
    q, pooled_keys = _ascendc_inputs(batch=1, seq_len=8, blocks=2)

    with pytest.raises(ValueError, match="up to 2048"):
        npu_ascendc.wrapper(q, pooled_keys, compress_ratio=4, block_topk=3072)


# --- npu_ascendc row: Ascend parity against the eager reference.


@pytest.mark.skipif(
    not IS_NPU_AVAILABLE or importlib.util.find_spec("cann_ops_transformer") is None,
    reason="CANN Lightning Indexer requires Ascend NPU and cann_ops_transformer",
)
@pytest.mark.parametrize(
    ("segment_lengths", "batch"),
    [((24,), 2), ((9, 16, 5), 1)],
    ids=["equal-batch", "packed-varlen"],
)
def test_ascendc_matches_eager_selection(segment_lengths: tuple[int, ...], batch: int):
    """The fused selection returns the eager reference's token lanes, -1 padding included."""
    torch.manual_seed(3)
    seq_len = segment_lengths[0] if batch > 1 else sum(segment_lengths)
    compress_ratio, block_topk = 4, 3
    if batch > 1:
        total_blocks = batch * (seq_len // compress_ratio)
    else:
        total_blocks = sum(length // compress_ratio for length in segment_lengths)
    q = torch.randn(batch, seq_len, 2, 128, device="npu", dtype=torch.bfloat16)
    pooled_keys = torch.randn(1, total_blocks, 128, device="npu", dtype=torch.bfloat16)
    cu, packed = None, None
    if batch == 1:
        bounds = [0]
        for length in segment_lengths:
            bounds.append(bounds[-1] + length)
        cu = torch.tensor(bounds, dtype=torch.int32, device="npu")
        packed = list(segment_lengths)

    actual = npu_ascendc.wrapper(
        q,
        pooled_keys,
        cu_seq_lens_q=cu,
        packed_seq_lens=packed,
        compress_ratio=compress_ratio,
        block_topk=block_topk,
    )
    expected = _eager_reference(q, pooled_keys, segment_lengths, compress_ratio, block_topk)

    assert actual.dtype == torch.int32
    assert actual.shape == expected.shape
    # TopK does not specify the order of equal entries, so token lanes compare as sets per row.
    assert torch.equal(actual.sort(dim=-1).values, expected.sort(dim=-1).values)


def _eager_reference(
    q: torch.Tensor,
    pooled_keys: torch.Tensor,
    segment_lens: tuple[int, ...],
    compress_ratio: int,
    block_topk: int,
) -> torch.Tensor:
    """The model's eager selection loop as an independent reference.

    Equal-length batches number each row's blocks locally; packed batches number
    the blocks flat across segments, matching the ``npu_ascendc`` output spaces.
    """
    batch, seq_len, _heads, head_dim = q.shape
    device = q.device
    flat_keys = pooled_keys[0].float()
    total_blocks = flat_keys.shape[0]
    positions = torch.arange(seq_len, device=device)
    if batch > 1:
        per_row_blocks = seq_len // compress_ratio
        row_segment = torch.arange(batch, device=device)[:, None].expand(batch, seq_len)
        block_starts = (torch.arange(per_row_blocks, device=device) * compress_ratio).repeat(batch)
        block_segment = torch.arange(batch, device=device).repeat_interleave(per_row_blocks)
    else:
        bounds = [0]
        for length in segment_lens:
            bounds.append(bounds[-1] + length)
        row_segment = torch.bucketize(positions, torch.tensor(bounds[1:], device=device), right=True)[None, :]
        starts, segments, offset = [], [], 0
        for index, length in enumerate(segment_lens):
            for block in range(length // compress_ratio):
                starts.append(offset + block * compress_ratio)
                segments.append(index)
            offset += length
        block_starts, block_segment = torch.tensor(starts, device=device), torch.tensor(segments, device=device)
    scores = torch.relu(torch.einsum("blhd,nd->blnh", q.float(), flat_keys)).sum(dim=-1) / head_dim**0.5
    visible = (block_segment[None, None, :] == row_segment[:, :, None]) & (
        block_starts[None, None, :] + compress_ratio - 1 <= positions[None, :, None]
    )
    picked, valid = _select()(scores, visible, min(block_topk, total_blocks))
    starts = block_starts[picked]
    offsets = torch.arange(compress_ratio, device=device)
    lanes = starts[..., None] + offsets
    return lanes.masked_fill(~valid[..., None], -1).flatten(-2).to(torch.int32)
