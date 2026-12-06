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

"""Generic token-prefix tree for packed training.

Unlike the model-specific two-level shared-prefix fast path, this module builds
a real trie over every packed sequence in a micro-batch. A node is shared only
when its parent, token id, and every position-id axis match.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping

import torch


IGNORE_INDEX = -100


def _as_cpu_list(value: torch.Tensor | list[int] | tuple[int, ...], name: str) -> list[int]:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a tensor or a sequence of integers, got {type(value).__name__}")
    return [int(v) for v in value]


def _normalize_position_ids(
    position_ids: torch.Tensor | None,
    cu_seqlens: list[int],
    total_length: int,
    device: torch.device,
) -> torch.Tensor:
    """Return ``[P, T]`` per-sequence positions, independent of packed offsets."""
    if position_ids is None:
        pieces = [
            torch.arange(end - start, dtype=torch.long, device=device)
            for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:])
        ]
        return torch.cat(pieces).unsqueeze(0) if pieces else torch.empty(0, 0, dtype=torch.long, device=device)

    if position_ids.ndim == 1:
        position_ids = position_ids.unsqueeze(0)
    elif position_ids.ndim == 3:
        if position_ids.shape[0] == 1:
            position_ids = position_ids[0]
        elif position_ids.shape[1] == 1:
            position_ids = position_ids[:, 0, :]
        else:
            raise ValueError(
                "position_ids batch dimension must be 1 for packed prefix-tree inputs, "
                f"got shape {tuple(position_ids.shape)}"
            )
    if position_ids.shape[-1] != total_length:
        raise ValueError(f"position_ids last dimension must be {total_length}, got {position_ids.shape[-1]}")
    return position_ids.to(device=device, dtype=torch.long)


@dataclass
class PrefixTreePlan:
    """Compacted token-prefix tree and the maps between it and packed rows."""

    token_ids: torch.Tensor  # [N] compact node token ids
    position_ids: torch.Tensor  # [P, N] compact node positions
    parent: torch.Tensor  # [N], -1 for a root
    tin: torch.Tensor  # [N] DFS entry index
    tout: torch.Tensor  # [N] DFS exit index
    depth: torch.Tensor  # [N]
    compact_src: torch.Tensor  # [N] compact node -> first original packed position
    expand_index: torch.Tensor  # [T] original packed position -> node
    total_length: int
    num_sequences: int

    @property
    def node_count(self) -> int:
        return self.token_ids.numel()

    @property
    def saved_tokens(self) -> int:
        return self.total_length - self.node_count

    @property
    def compact_ratio(self) -> float:
        return self.node_count / self.total_length if self.total_length else 1.0

    def to(self, device: torch.device | str, non_blocking: bool = False) -> "PrefixTreePlan":
        for name in (
            "token_ids",
            "position_ids",
            "parent",
            "tin",
            "tout",
            "depth",
            "compact_src",
            "expand_index",
        ):
            setattr(self, name, getattr(self, name).to(device=device, non_blocking=non_blocking))
        return self

    def compact(self, tensor: torch.Tensor, dim: int = 1) -> torch.Tensor:
        """Packed ``[..., T, ...]`` -> compact ``[..., N, ...]`` along ``dim``."""
        return tensor.index_select(dim, self.compact_src.to(tensor.device))

    def expand(self, tensor: torch.Tensor, dim: int = 1) -> torch.Tensor:
        """Compact -> packed. Autograd sums gradients of every copy of a shared node."""
        return tensor.index_select(dim, self.expand_index.to(tensor.device))

    def lm_rows(self, shift_labels: torch.Tensor):
        """Return unique ``(node, label)`` LM-head rows and the packed inverse map."""
        labels = shift_labels.reshape(-1).long().to(self.expand_index.device)
        if labels.numel() != self.total_length:
            raise ValueError(f"shift_labels has {labels.numel()} tokens, the prefix tree expects {self.total_length}")
        offset = labels.min().clamp_max(0)
        span = labels.max() - offset + 1
        keys = self.expand_index * span + (labels - offset)
        unique, inverse = torch.unique(keys, return_inverse=True)
        return unique // span, unique % span + offset, inverse

    def dense_attention_mask(self, device: torch.device | str | None = None) -> torch.Tensor:
        """Dense ancestor mask for tests and small eager/SDPA runs.

        Shape ``[1, 1, N, N]``; key ``k`` is visible to query ``q`` iff ``k`` is
        an ancestor of ``q`` or ``k == q``. Production long-context paths should
        use :meth:`flex_attention_mask`.
        """
        tin = self.tin if device is None else self.tin.to(device)
        tout = self.tout if device is None else self.tout.to(device)
        q_entry = tin[:, None]
        k_entry = tin[None, :]
        mask = (k_entry <= q_entry) & (q_entry < tout[None, :])
        return mask.unsqueeze(0).unsqueeze(0)

    def attention_mask(
        self,
        device: torch.device | str | None = None,
        backend: str = "flex_attention",
    ):
        """Build the mask object expected by the selected attention backend."""
        canonical = backend.removeprefix("veomni_")
        if canonical == "flex_attention":
            return self.flex_attention_mask(device)
        if canonical in ("eager", "sdpa"):
            return self.dense_attention_mask(device)
        raise NotImplementedError(
            "Prefix-tree training requires FlexAttention, eager, or SDPA; "
            f"got attn_implementation={backend!r}. Flash varlen cannot represent an arbitrary tree."
        )

    def flex_attention_mask(self, device: torch.device | str | None = None):
        """Build a FlexAttention ``BlockMask`` for the ancestor predicate."""
        # Reuse VeOmni's cached torch.compile(create_block_mask) path so the
        # token-square visibility matrix is never materialized.
        from veomni.ops.kernels.attention.mask.flex import _create_block_mask

        target_device = self.tin.device if device is None else device
        tin = self.tin.to(target_device)
        tout = self.tout.to(target_device)

        def mask_mod(batch_idx, head_idx, q_idx, kv_idx):
            del batch_idx, head_idx
            q_entry = tin[q_idx]
            k_entry = tin[kv_idx]
            return (k_entry <= q_entry) & (q_entry < tout[kv_idx])

        return _create_block_mask(
            mask_mod,
            B=1,
            H=1,
            Q_LEN=self.node_count,
            KV_LEN=self.node_count,
            device=target_device,
        )

    def to_batch_dict(self) -> dict[str, Any]:
        """Return a tensor-only payload that ``BaseTrainer.preforward`` can move to device."""
        return {
            "token_ids": self.token_ids,
            "position_ids": self.position_ids,
            "parent": self.parent,
            "tin": self.tin,
            "tout": self.tout,
            "depth": self.depth,
            "compact_src": self.compact_src,
            "expand_index": self.expand_index,
            "total_length": self.total_length,
            "num_sequences": self.num_sequences,
        }

    @classmethod
    def from_batch_dict(cls, payload: Mapping[str, Any]) -> "PrefixTreePlan":
        return cls(
            token_ids=payload["token_ids"],
            position_ids=payload["position_ids"],
            parent=payload["parent"],
            tin=payload["tin"],
            tout=payload["tout"],
            depth=payload["depth"],
            compact_src=payload["compact_src"],
            expand_index=payload["expand_index"],
            total_length=int(payload["total_length"]),
            num_sequences=int(payload["num_sequences"]),
        )


def resolve_prefix_tree_plan(
    value: PrefixTreePlan | Mapping[str, Any] | None,
) -> PrefixTreePlan | None:
    if value is None or isinstance(value, PrefixTreePlan):
        return value
    if isinstance(value, Mapping):
        return PrefixTreePlan.from_batch_dict(value)
    raise TypeError(f"prefix_tree must be a PrefixTreePlan, mapping, or None; got {type(value).__name__}")


def build_prefix_tree_plan(
    input_ids: torch.Tensor,
    cu_seqlens: torch.Tensor | list[int] | tuple[int, ...],
    position_ids: torch.Tensor | None = None,
    *,
    max_nodes: int | None = None,
    min_saved_tokens: int = 1,
) -> PrefixTreePlan | None:
    """Build a token-prefix trie over all packed sequences in a micro-batch.

    Returns ``None`` when there is no saving, the tree exceeds ``max_nodes``, or
    the input is malformed. Packed padding must already be excluded by
    ``cu_seqlens``.
    """
    if input_ids.ndim > 2 or (input_ids.ndim == 2 and input_ids.shape[0] != 1):
        raise ValueError(f"prefix-tree packing expects a flat or [1, T] input_ids, got {tuple(input_ids.shape)}")
    ids = input_ids.detach().reshape(-1).cpu()
    cu = _as_cpu_list(cu_seqlens, "cu_seqlens")
    if len(cu) < 2:
        return None
    if cu[0] != 0 or cu[-1] != ids.numel():
        raise ValueError(f"cu_seqlens must start at 0 and end at {ids.numel()}, got {cu[0]}..{cu[-1]}")
    if any(end < start for start, end in zip(cu[:-1], cu[1:])):
        raise ValueError(f"cu_seqlens must be non-decreasing, got {cu}")

    total_length = ids.numel()
    if total_length == 0:
        return None
    device = input_ids.device
    positions = _normalize_position_ids(position_ids, cu, total_length, device).cpu()
    if positions.numel() and positions.shape[1] != total_length:
        raise ValueError(f"position_ids must cover {total_length} packed tokens, got {positions.shape[1]}")

    token_ids: list[int] = []
    parents: list[int] = []
    compact_src: list[int] = []
    expand_index = [-1] * total_length
    children: dict[int, list[int]] = defaultdict(list)
    child_by_key: dict[tuple[int, int, tuple[int, ...]], int] = {}

    for start, end in zip(cu[:-1], cu[1:]):
        parent = -1
        for pos in range(start, end):
            key = (parent, int(ids[pos]), tuple(int(v) for v in positions[:, pos].tolist()))
            node = child_by_key.get(key)
            if node is None:
                node = len(token_ids)
                child_by_key[key] = node
                token_ids.append(key[1])
                parents.append(parent)
                compact_src.append(pos)
                children[parent].append(node)
            expand_index[pos] = node
            parent = node

    node_count = len(token_ids)
    if node_count == total_length or total_length - node_count < min_saved_tokens:
        return None
    if max_nodes is not None and node_count > max_nodes:
        return None
    if any(node < 0 for node in expand_index):
        raise RuntimeError("prefix tree construction left an original token unmapped")

    tin = [0] * node_count
    tout = [0] * node_count
    depth = [0] * node_count
    timer = 0
    for root in children[-1]:
        stack: list[tuple[int, bool]] = [(root, False)]
        while stack:
            node, exiting = stack.pop()
            if exiting:
                tout[node] = timer
                continue
            tin[node] = timer
            timer += 1
            depth[node] = 0 if parents[node] < 0 else depth[parents[node]] + 1
            stack.append((node, True))
            for child in reversed(children[node]):
                stack.append((child, False))

    indices = torch.tensor(compact_src, dtype=torch.long, device=device)
    return PrefixTreePlan(
        token_ids=torch.tensor(token_ids, dtype=torch.long, device=device),
        position_ids=positions[:, compact_src].to(device=device),
        parent=torch.tensor(parents, dtype=torch.long, device=device),
        tin=torch.tensor(tin, dtype=torch.long, device=device),
        tout=torch.tensor(tout, dtype=torch.long, device=device),
        depth=torch.tensor(depth, dtype=torch.long, device=device),
        compact_src=indices,
        expand_index=torch.tensor(expand_index, dtype=torch.long, device=device),
        total_length=total_length,
        num_sequences=len(cu) - 1,
    )


class PrefixTreeCollator:
    """Build a :class:`PrefixTreePlan` after packing and before SP slicing."""

    def __init__(self, min_saved_tokens: int = 1, max_nodes: int = 262_144):
        self.min_saved_tokens = min_saved_tokens
        self.max_nodes = max_nodes

    def __call__(self, micro_batch: dict[str, Any]) -> dict[str, Any]:
        if micro_batch.get("prefix_tree") is not None:
            return micro_batch
        input_ids = micro_batch.get("input_ids")
        cu_seqlens = micro_batch.get("cu_seq_lens_q", micro_batch.get("cu_seqlens"))
        position_ids = micro_batch.get("position_ids")
        if input_ids is None or cu_seqlens is None:
            return micro_batch
        tail_padding = int(micro_batch.get("tail_padding_length", 0) or 0)
        if tail_padding:
            if tail_padding >= input_ids.shape[-1]:
                return micro_batch
            valid_end = int(cu_seqlens[-1]) - tail_padding
            cu_list = cu_seqlens.detach().cpu().tolist() if isinstance(cu_seqlens, torch.Tensor) else list(cu_seqlens)
            cu_seqlens = [boundary for boundary in cu_list if boundary <= valid_end]
            input_ids = input_ids[..., :valid_end]
            position_ids = None if position_ids is None else position_ids[..., :valid_end]
        plan = build_prefix_tree_plan(
            input_ids,
            cu_seqlens,
            position_ids=position_ids,
            max_nodes=self.max_nodes,
            min_saved_tokens=self.min_saved_tokens,
        )
        if plan is not None:
            micro_batch["prefix_tree"] = plan.to_batch_dict()
        return micro_batch
