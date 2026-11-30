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

"""Muon whose momentum buffer lives on the host and is streamed to the device.

``DistributedMuon`` is left untouched. This subclass forwards construction and
every piece of the update math (``_compute_ortho``, ``_apply_ortho``,
``_flush_fsdp_all2all_chunk``, the parameter classifier, the all-to-all submesh
selection, the head-split groups and the checkpoint key layout) and overrides
only what differs: the step loop, because it must stream state in batches.

``step`` below is the host-state version of ``DistributedMuon.step``. Its
control flow, bucket keys, flush points and hyperparameter reads are the same on
purpose; only the state lifecycle changes:

* ``_swap_batches`` streams one budget-sized batch of state at a time instead of
  keeping the whole group resident;
* ``_acquire_momentum`` waits for the parameter's copy and hands back the device
  shell;
* ``_release_momentum`` / ``_release_after_batch`` queue the copy back and free
  the device storage;
* ``_flush_and_release`` releases the state of a flushed bucket, which is only
  safe after the collective has consumed the update (with ``nesterov=False`` the
  update *is* the momentum buffer).

A batch boundary never truncates an all-to-all bucket, so the owner pairing, the
communication pattern and the numerics are identical to a resident Muon run.

**Keep in sync with ``DistributedMuon.step``.** The resident loop is the source
of truth for the math; an upstream change to it must be mirrored here, and
``tests/optim/test_swap_muon.py`` compares the two step by step.

State offload removes ``1x`` the parameter bytes (Muon keeps a single momentum
buffer, unlike AdamW's two moments). Newton-Schulz temporaries and the
all-to-all buckets are ``DistributedMuon``'s own peak, so
``device_memory_fraction`` should stay well below 1: the batch budget reserves
room for them in ``_ns_reserve_bytes``.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor

from ..utils import logging
from .host_state import _INFINITE_BUDGET, HostStateMixin, _to_local
from .muon import (
    _KIND_FSDP_GATHER_2D,
    DistributedMuon,
    _classify_param,
    _fsdp_all2all_bucket_key,
    _fsdp_all2all_submesh,
)


logger = logging.get_logger(__name__)


class SwapMuon(HostStateMixin, DistributedMuon):
    """``DistributedMuon`` whose ``momentum_buffer`` lives in host memory.

    Args:
        params: Parameters or parameter groups, as for ``DistributedMuon``.
        device_memory_fraction: Fraction of the *currently free* device memory
            used to size one streamed batch of momentum state, recomputed before
            every batch. The Newton-Schulz / all-to-all reserve is deducted from
            that budget, so one parameter's shard has to fit inside the remainder.
            The builder passes ``OptimizerConfig.state_offload_device_memory_fraction``
            here (default ``0.8``); the constructor default matches it.
        pin_memory: Pin the host-side momentum buffers. A failed pinned
            allocation falls back to pageable memory with a rank-0 warning.

    All remaining keyword arguments are forwarded to ``DistributedMuon``.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        *,
        device_memory_fraction: float = 0.8,
        pin_memory: bool = True,
        **muon_kwargs: Any,
    ) -> None:
        device_memory_fraction = float(device_memory_fraction)
        if not 0.0 < device_memory_fraction <= 1.0:
            raise ValueError(f"device_memory_fraction must be in (0, 1], got {device_memory_fraction}")

        # Muon owns exactly one state tensor per parameter. It has no step counter
        # and no second moment, which keeps the swap budget at 1x the parameters.
        self._state_keys: tuple[str, ...] = ("momentum_buffer",)
        self._setup_host_state(device_memory_fraction=device_memory_fraction, pin_memory=pin_memory)
        super().__init__(params, **muon_kwargs)
        self._init_states()

    def add_param_group(self, param_group: dict) -> None:  # type: ignore[override]
        super().add_param_group(param_group)
        self._init_states()

    # ------------------------------------------------------------- step

    def _swap_batches(self, params: List[Tensor]) -> Iterable[List[Tensor]]:
        """Yield memory-budgeted batches of ``params`` in their original order."""
        index = 0
        while index < len(params):
            end = self._swap_in_batch(params, index)
            yield params[index:end]
            index = end

    def _acquire_momentum(self, p: Tensor) -> Tensor:
        self._wait_swapped_in(p)
        # ``state[p]["momentum_buffer"]`` may have been rebound to its host buffer
        # by a previous ``state_dict()``; compute always reads the pristine shell.
        return self._device_shells[p]["momentum_buffer"]

    def _release_momentum(self, p: Tensor) -> None:
        self._swap_out_param_on_out_stream(p)

    def _release_after_batch(self) -> None:
        self._release_pending_storages()

    def _flush_and_release(
        self,
        entries: List[Tuple[Tensor, Tensor]],
        mesh: Any,
        ns_kwargs: Dict[str, Any],
        *,
        lr: float,
        weight_decay: float,
        adjust_lr_fn: Optional[str],
    ) -> None:
        """Flush one all-to-all bucket, then release its parameters' state.

        The inherited flush clears ``entries``, so the parameters are captured
        first. Releasing after the collective matters: with ``nesterov=False`` the
        bucketed ``update`` is the momentum buffer itself.
        """
        params = [p for p, _update in entries]
        self._flush_fsdp_all2all_chunk(
            entries,
            mesh,
            ns_kwargs,
            lr=lr,
            weight_decay=weight_decay,
            adjust_lr_fn=adjust_lr_fn,
        )
        for p in params:
            self._release_momentum(p)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        """``DistributedMuon.step`` with host-resident momentum.

        Keep this in sync with ``DistributedMuon.step``: the hyperparameter reads,
        the classify -> bucket -> flush structure and the all-to-all keys are
        identical on purpose.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            weight_decay = float(group["weight_decay"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_coefficients = tuple(group["ns_coefficients"])
            ns_steps = int(group["ns_steps"])
            eps = float(group["eps"])
            adjust_lr_fn = group["adjust_lr_fn"]
            ns_implementation = str(group.get("ns_implementation", "gram_quack"))
            gram_ns_reset_iterations = tuple(group.get("gram_ns_reset_iterations", (2,)))
            head_blocks = int(group.get("head_blocks", 1))
            expert_ns_max_experts = self._expert_ns_max_experts
            # Scope settings travel inside ns_kwargs so the all-to-all owner path
            # reads them from one dict.
            ns_kwargs = {
                "ns_coefficients": ns_coefficients,
                "ns_steps": ns_steps,
                "eps": eps,
                "ns_implementation": ns_implementation,
                "gram_ns_reset_iterations": gram_ns_reset_iterations,
                "head_blocks": head_blocks,
                "expert_ns_max_experts": expert_ns_max_experts,
            }

            # Keep at most one owner-assignment chunk live per mesh/dtype. This
            # bounds temporary updates and orthogonalized shards by world size
            # instead of retaining the entire optimizer group. The dict outlives a
            # swap batch on purpose: batch boundaries must not cut a bucket.
            a2a_buckets: Dict[Tuple[Any, torch.dtype], List[Tuple[Tensor, Tensor]]] = {}

            active = [p for p in group["params"] if p.grad is not None]
            # A parameter frozen at construction has no host state yet (``_init_states``
            # only allocates for ``requires_grad``), and ``_swap_in_batch`` indexes
            # ``_host_states`` directly, so create it on the first step that sees a
            # gradient -- as stock optimizers do.
            for p in active:
                self._ensure_param_state(p)
            for batch in self._swap_batches(active):
                for p in batch:
                    if torch.is_complex(p):
                        raise RuntimeError("DistributedMuon does not support complex parameters")
                    if p.grad.is_sparse:
                        raise RuntimeError("DistributedMuon does not support sparse gradients")

                    buf: Tensor = self._acquire_momentum(p)

                    grad = p.grad
                    buf.lerp_(grad, 1 - momentum)
                    update = grad.lerp(buf, momentum) if nesterov else buf

                    kind = _classify_param(p)
                    submesh = (
                        _fsdp_all2all_submesh(update)
                        if kind == _KIND_FSDP_GATHER_2D and isinstance(update, DTensor)
                        else None
                    )
                    if submesh is not None:
                        key = _fsdp_all2all_bucket_key(update, submesh)
                        entries = a2a_buckets.setdefault(key, [])
                        entries.append((p, update))
                        if len(entries) == submesh.size(0):
                            self._flush_and_release(
                                entries,
                                submesh,
                                ns_kwargs,
                                lr=lr,
                                weight_decay=weight_decay,
                                adjust_lr_fn=adjust_lr_fn,
                            )
                    else:
                        ortho = self._compute_ortho(update, kind, **ns_kwargs)
                        del update
                        self._apply_ortho(
                            p,
                            ortho,
                            is_local_shard=False,
                            lr=lr,
                            weight_decay=weight_decay,
                            adjust_lr_fn=adjust_lr_fn,
                            head_blocks=head_blocks,
                        )
                        del ortho
                        # Only this path's state is free here: a bucketed param keeps
                        # its ``update`` alive until the bucket flushes.
                        self._release_momentum(p)
                self._release_after_batch()

            for (mesh, _local_dtype), entries in a2a_buckets.items():
                self._flush_and_release(
                    entries,
                    mesh,
                    ns_kwargs,
                    lr=lr,
                    weight_decay=weight_decay,
                    adjust_lr_fn=adjust_lr_fn,
                )
            # Every bucket has flushed by now, so the group's state can be freed
            # even when it ended on a partial bucket.
            self._release_after_batch()

        return loss

    # --------------------------------------------------------- budget

    def _ns_reserve_bytes(self, params: Sequence[Tensor]) -> int:
        """Device bytes Newton-Schulz and the all-to-all bucket need, per parameter.

        The budget only accounts for momentum state; the interpreter needs room
        *on top* of it for the update tensor, the orthogonalization temporaries,
        a gathered full matrix on the fallback paths, and up to ``world - 1``
        bucketed updates. Sizing that from the largest shard in the remaining
        parameters keeps the estimate cheap and conservative.

        The factor is kind-agnostic and assumes one unchunked Newton-Schulz call,
        so a locally-sharded expert stack (``muon_expert_zero_comm``) and
        ``expert_ns_max_experts`` chunking are over-estimated on purpose:
        under-reserving here would turn a clear "budget too small" error into a
        device OOM inside Newton-Schulz.
        """
        max_shard = max((self._param_bytes.get(p, 0) for p in params), default=0)
        if max_shard == 0:
            return 0
        world = 1
        for p in params:
            mesh = p.device_mesh if isinstance(p, DTensor) else None
            if mesh is not None:
                world = max(world, max(mesh.size(d) for d in range(mesh.ndim)))
        # 4x for update + cast + Gram matrix + baddbmm workspace, then one full
        # gathered matrix (world x shard), then the bucketed updates
        # ((world - 1) x shard).
        return (4 + 2 * world) * max_shard

    def _batch_budget_bytes(self, params: Optional[Sequence[Tensor]] = None) -> int:
        if self._device_type == "cpu":
            return _INFINITE_BUDGET
        if params is None:
            return max(int(self._device_free_bytes() * self.device_memory_fraction), 0)
        return max(int(self._device_free_bytes() * self.device_memory_fraction) - self._ns_reserve_bytes(params), 0)

    # ----------------------------------------------------- checkpoint

    def state_dict(self):
        """Optimizer state with all values read from host memory.

        The momentum shells keep their mesh/placements; their local becomes the
        host buffer, so DCP never materializes state on the accelerator.
        """
        self._bind_host_states()
        return super().state_dict()

    def load_state_dict(self, state_dict) -> None:  # type: ignore[override]
        """Load values into the host buffers without materializing them on device.

        Mirrors ``SwapAdamW.load_state_dict``: the base implementation casts every
        value to ``param.device``, which would move the host buffers onto the
        accelerator. ``head_blocks`` is structural (it describes how a matrix is
        orthogonalized), so this run's configured value is restored afterwards,
        exactly as ``DistributedMuon.load_state_dict`` does.
        """
        configured = [group.get("head_blocks") for group in self.param_groups]

        groups = self.param_groups
        saved_groups = state_dict["param_groups"]
        if len(groups) != len(saved_groups):
            raise ValueError("loaded state dict has a different number of parameter groups")
        id_map = {}
        for group, saved_group in zip(groups, saved_groups):
            if len(group["params"]) != len(saved_group["params"]):
                raise ValueError(
                    "loaded state dict contains a parameter group that doesn't match the optimizer's group"
                )
            id_map.update(zip(saved_group["params"], group["params"]))
            group.update({k: v for k, v in saved_group.items() if k != "params"})

        loaded = set()
        for key, value in state_dict["state"].items():
            param = id_map.get(key)
            if param is None:
                continue
            # A parameter absent from the checkpoint still gets an entry from the
            # flattened loader carrying only empty dicts; judge presence by values.
            if any(isinstance(v, (torch.Tensor, int, float)) for v in value.values()):
                loaded.add(param)
            self._load_param_state(param, value)

        # ``torch.optim.Optimizer.load_state_dict`` installs a fresh state mapping,
        # so an unseen parameter carries no history there; reset ours to match.
        for param, host_state in self._host_states.items():
            if param in loaded:
                continue
            for host_tensor in host_state.values():
                host_tensor.zero_()

        # same head-split restore as ``DistributedMuon.load_state_dict``: ``None``
        # where the group carries no ``head_blocks`` at all, so an unsplit run does
        # not gain the key on resume.
        restored = [group.get("head_blocks") for group in self.param_groups]
        for group, blocks in zip(self.param_groups, configured):
            if blocks is None:
                group.pop("head_blocks", None)
            else:
                group["head_blocks"] = blocks
        if restored != configured:
            logger.warning_rank0(
                f"[Muon] checkpoint head_blocks={[1 if b is None else b for b in restored]} disagrees "
                f"with the configured {[1 if b is None else b for b in configured]}; "
                "keeping the configured value."
            )

    def _load_param_state(self, p: Tensor, value: dict) -> None:
        host_state = self._host_states.get(p)
        if host_state is None:
            # An entry whose values are all empty dicts marks a parameter absent
            # from the checkpoint (the flattened loader reconstructs it that way).
            if not any(isinstance(v, torch.Tensor) for v in value.values()):
                return
            self._ensure_param_state(p)
            host_state = self._host_states[p]
        for key, loaded in value.items():
            if isinstance(loaded, DTensor):
                loaded = _to_local(loaded)
            if key in host_state and isinstance(loaded, torch.Tensor):
                if loaded.shape != host_state[key].shape:
                    raise ValueError(
                        f"optimizer state {key!r} has shape {tuple(loaded.shape)} in the checkpoint but "
                        f"{tuple(host_state[key].shape)} here; DCP should reshard before this point."
                    )
                host_state[key].copy_(loaded.to(host_state[key].device))


__all__ = ["SwapMuon"]
