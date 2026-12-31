# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

"""Compute-balanced distributed sampler for map-style and pre-packed datasets.

Balances per-sample quadratic attention work ``sum(L_i^2)`` across data-parallel
ranks within each window of ``num_replicas * window_steps`` samples using
deterministic wave-aligned assignment:

- Zero extra collective communication: every rank computes the identical
  assignment from ``(seed, epoch)``.
- Strict disjointness (when ``drop_last=True``) and equal per-rank sample count.
- Stateful ``state_dict()`` / ``load_state_dict()`` and ``set_epoch()``
  compatibility with ``StatefulDataLoader``.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any, Iterator

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, Sampler


def _to_numpy(val: Any) -> np.ndarray:
    return np.asarray(val.detach().cpu() if isinstance(val, torch.Tensor) else val)


def _cu_seqlens_cost(cu: Any) -> int:
    arr = _to_numpy(cu).reshape(-1).astype(np.int64, copy=False)
    if arr.size < 2:
        return 0
    a, b = arr[:-1], arr[1:]
    valid = (a >= 0) & (b > a)
    diffs = b[valid] - a[valid]
    return int((diffs * diffs).sum())


def _seq_lens_cost(seq_lens: Any) -> int:
    arr = _to_numpy(seq_lens).reshape(-1)
    pos = arr[arr > 0].astype(np.int64, copy=False)
    return int((pos * pos).sum())


def _position_ids_cost(position_ids: Any) -> int | None:
    arr = _to_numpy(position_ids)
    if arr.ndim != 1 or arr.size == 0:
        return None
    starts = np.flatnonzero(arr == 0)
    if starts.size == 0:
        return int(arr.size * arr.size)
    ends = np.append(starts[1:], arr.size)
    lens = (ends - starts).astype(np.int64, copy=False)
    return int((lens * lens).sum())


def _mask_cost(mask: Any) -> int | None:
    arr = _to_numpy(mask)
    if arr.ndim != 1:
        return None
    pos = arr[arr > 0]
    if pos.size == 0:
        return 0
    counts = np.bincount(pos.astype(np.int64, copy=False))
    return int((counts * counts).sum())


def _dict_attention_cost(sample: dict[str, Any]) -> int:
    cu = sample.get("cu_seq_lens_q")
    if cu is None:
        cu = sample.get("cu_seqlens")
    if cu is not None:
        return _cu_seqlens_cost(cu)

    seq_lens = sample.get("seq_lens")
    if seq_lens is not None:
        return _seq_lens_cost(seq_lens)

    pos_ids = sample.get("position_ids")
    if pos_ids is not None:
        cost = _position_ids_cost(pos_ids)
        if cost is not None:
            return cost

    mask = sample.get("attention_mask")
    if mask is not None:
        cost = _mask_cost(mask)
        if cost is not None:
            return cost

    ids = sample.get("input_ids")
    if ids is not None:
        n = ids.numel() if isinstance(ids, torch.Tensor) else len(ids)
        return n * n
    return 0


def _sample_attention_cost(sample: Any) -> int:
    """Estimate ``sum(L_i^2)`` for a dict or a VeOmni ``MappingDataset`` ``list[dict]`` item."""
    if isinstance(sample, dict):
        return _dict_attention_cost(sample)
    if isinstance(sample, (list, tuple)):
        return sum(_dict_attention_cost(item) for item in sample if isinstance(item, dict))
    return 0


def _compute_costs(dataset: Dataset[Any]) -> list[int]:
    column_names = getattr(dataset, "column_names", None)
    if column_names:
        for col, fn in (
            ("cu_seq_lens_q", _cu_seqlens_cost),
            ("cu_seqlens", _cu_seqlens_cost),
            ("seq_lens", _seq_lens_cost),
        ):
            if col in column_names:
                return [fn(row) for row in dataset[col]]
        for col, fn in (("position_ids", _position_ids_cost), ("attention_mask", _mask_cost)):
            if col in column_names:
                costs: list[int] = []
                for i, row in enumerate(dataset[col]):
                    c = fn(row)
                    costs.append(_sample_attention_cost(dataset[i]) if c is None else c)
                return costs
    n = len(dataset)
    return [_sample_attention_cost(dataset[i]) for i in range(n)]


class ComputeBalancedDistributedSampler(Sampler[int]):
    """Stateful DP sampler balancing ``sum(L_i^2)`` attention work across ranks."""

    def __init__(
        self,
        dataset: Dataset[Any],
        *,
        batch_size: int = 1,
        num_replicas: int | None = None,
        rank: int | None = None,
        window_steps: int = 4,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = True,
        costs: Sequence[int] | None = None,
    ) -> None:
        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else 0
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if num_replicas < 1:
            raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
        if not 0 <= rank < num_replicas:
            raise ValueError(f"rank must be in [0, {num_replicas}), got {rank}")
        if window_steps < 1:
            raise ValueError(f"window_steps must be >= 1, got {window_steps}")

        self.dataset = dataset
        self.batch_size = batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.window_steps = window_steps
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0
        self.yielded = 0
        self._next_yielded: int | None = None

        if costs is not None:
            if len(costs) != len(dataset):
                raise ValueError(f"costs length ({len(costs)}) must match dataset length ({len(dataset)})")
            self.costs = [int(c) for c in costs]
        else:
            self.costs = _compute_costs(dataset)
        n = len(self.costs)
        self._usable = (n // num_replicas) * num_replicas if drop_last else n
        self._num_samples = self._usable // num_replicas if drop_last else (n + num_replicas - 1) // num_replicas

    def set_epoch(self, epoch: int) -> None:
        if epoch != self.epoch:
            self.yielded = 0
            self._next_yielded = None
        self.epoch = epoch

    def state_dict(self) -> dict[str, int]:
        yielded = self._next_yielded if self._next_yielded is not None else self.yielded
        return {"yielded": yielded, "epoch": self.epoch}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._next_yielded = int(state_dict["yielded"])
        self.epoch = int(state_dict["epoch"])

    def _plan_rank_indices(self) -> list[int]:
        n = len(self.costs)
        if n == 0 or self._usable == 0:
            return []

        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            order = torch.randperm(n, generator=g).tolist()
        else:
            order = list(range(n))

        if self.drop_last:
            indices = order[: self._usable]
        else:
            total = self._num_samples * self.num_replicas
            indices = list(itertools.islice(itertools.cycle(order), total))

        world = self.num_replicas
        if world == 1:
            return indices

        # Reserve any trailing partial local batch from the epoch order before sorting by cost
        # so DataLoader(drop_last=True) does not systematically drop the lowest-cost samples.
        complete_per_rank = (self._num_samples // self.batch_size) * self.batch_size
        complete_total = complete_per_rank * world
        body = indices[:complete_total]
        tail = indices[complete_total:]

        win_size = world * self.window_steps
        rank_slots: list[int] = []
        costs = self.costs
        for start in range(0, len(body), win_size):
            # Stable sort preserves incoming (shuffled or source) order among equal-cost ties.
            window = sorted(body[start : start + win_size], key=lambda idx: -costs[idx])
            totals = [0] * world
            for offset in range(0, len(window), world):
                wave = window[offset : offset + world]
                rank_order = sorted(range(world), key=lambda r: (totals[r], r))
                for r, sample_idx in zip(rank_order, wave, strict=True):
                    if r == self.rank:
                        rank_slots.append(sample_idx)
                    totals[r] += costs[sample_idx]

        if tail:
            rank_slots.extend(tail[self.rank :: world])
        return rank_slots

    def __iter__(self) -> Iterator[int]:
        self.yielded = 0
        if self._next_yielded is not None:
            self.yielded = self._next_yielded
            self._next_yielded = None

        indices = self._plan_rank_indices()
        for idx in itertools.islice(indices, self.yielded, None):
            self.yielded += 1
            yield idx

    def __len__(self) -> int:
        return self._num_samples
