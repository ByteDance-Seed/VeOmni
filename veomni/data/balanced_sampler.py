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
- Strict disjointness and equal per-rank sample count.
- Stateful ``state_dict()`` / ``load_state_dict()`` and ``set_epoch()``
  compatibility with ``StatefulDataLoader``.
"""

from __future__ import annotations

import itertools
from collections import Counter
from typing import Any, Iterator

import torch
import torch.distributed as dist
from torch.utils.data import Dataset, Sampler


def _sample_attention_cost(sample: Any) -> int:
    """Estimate quadratic attention cost ``sum(L_i^2)`` for one packed or unpacked sample."""
    if not isinstance(sample, dict):
        return 0
    cu = sample.get("cu_seq_lens_q")
    if cu is None:
        cu = sample.get("cu_seqlens")
    if cu is not None:
        vals = cu.tolist() if isinstance(cu, torch.Tensor) else list(cu)
        return sum((int(b) - int(a)) ** 2 for a, b in zip(vals, vals[1:]) if int(b) > int(a))

    seq_lens = sample.get("seq_lens")
    if seq_lens is not None:
        vals = seq_lens.tolist() if isinstance(seq_lens, torch.Tensor) else seq_lens
        return sum(int(v) * int(v) for v in vals if int(v) > 0)

    mask = sample.get("attention_mask")
    if mask is not None:
        vals = mask.tolist() if isinstance(mask, torch.Tensor) else mask
        counts = Counter(int(v) for v in vals if int(v) > 0)
        if counts:
            return sum(c * c for c in counts.values())

    ids = sample.get("input_ids")
    if ids is not None:
        n = ids.numel() if isinstance(ids, torch.Tensor) else len(ids)
        return n * n
    return 0


def _compute_costs(dataset: Dataset[Any]) -> list[int]:
    n = len(dataset)  # type: ignore[arg-type]
    column_names = getattr(dataset, "column_names", None)
    if column_names and "seq_lens" in column_names:
        col = dataset["seq_lens"]  # type: ignore[index]
        return [
            sum(int(v) * int(v) for v in (row.tolist() if isinstance(row, torch.Tensor) else row) if int(v) > 0)
            for row in col
        ]
    return [_sample_attention_cost(dataset[i]) for i in range(n)]


class ComputeBalancedDistributedSampler(Sampler[int]):
    """Stateful DP sampler balancing ``sum(L_i^2)`` attention work across ranks."""

    def __init__(
        self,
        dataset: Dataset[Any],
        *,
        num_replicas: int | None = None,
        rank: int | None = None,
        window_steps: int = 4,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = True,
    ) -> None:
        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else 0
        if num_replicas < 1:
            raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
        if not 0 <= rank < num_replicas:
            raise ValueError(f"rank must be in [0, {num_replicas}), got {rank}")
        if window_steps < 1:
            raise ValueError(f"window_steps must be >= 1, got {window_steps}")

        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.window_steps = window_steps
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0
        self.yielded = 0
        self._next_yielded: int | None = None

        self.costs = _compute_costs(dataset)
        n = len(self.costs)
        self._usable = (n // num_replicas) * num_replicas if drop_last else n
        self._num_samples = self._usable // num_replicas if drop_last else (n + num_replicas - 1) // num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def state_dict(self) -> dict[str, Any]:
        return {"yielded": self.yielded, "epoch": self.epoch}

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
            pad = total - n
            indices = order + order[:pad] if pad > 0 else order

        world = self.num_replicas
        if world == 1:
            return indices

        win_size = world * self.window_steps
        rank_slots: list[int] = []
        costs = self.costs
        for start in range(0, len(indices), win_size):
            window = sorted(indices[start : start + win_size], key=lambda idx: (-costs[idx], idx))
            totals = [0] * world
            for offset in range(0, len(window), world):
                wave = window[offset : offset + world]
                rank_order = sorted(range(world), key=lambda r: (totals[r], r))
                for r, sample_idx in zip(rank_order, wave):
                    if r == self.rank:
                        rank_slots.append(sample_idx)
                    totals[r] += costs[sample_idx]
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
