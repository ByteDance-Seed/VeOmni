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

"""Framework-agnostic 1-microbatch async CPU prefetcher for ``VeOmniRLTrainer``."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Generic, TypeVar

import torch
from torch.utils._pytree import tree_map_only

from .preprocessor import _ALGORITHM_ONLY_KEYS, RLMicroBatchPreprocessor


_T = TypeVar("_T")


def _stage_to_cpu(value: Any) -> Any:
    """Detach and ensure tensors are contiguous CPU copies safe for background preprocessing."""

    def _copy(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.requires_grad:
            raise ValueError("CPU micro-batch prefetch requires tensors without gradients")
        if tensor.device.type != "cpu" or not tensor.is_contiguous():
            return tensor.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format)
        return tensor.detach()

    return tree_map_only(torch.Tensor, _copy, value)


def validate_cpu_microbatch_payload(value: Any) -> None:
    """Reject CUDA tensors, autograd tensors, and CUDA handles on background threads."""
    seen: set[int] = set()

    def _walk(item: Any) -> None:
        if item is None or isinstance(item, (str, bytes, bool, int, float, complex)):
            return
        obj_id = id(item)
        if obj_id in seen:
            return
        seen.add(obj_id)
        if isinstance(item, torch.Tensor):
            if item.device.type != "cpu" or item.requires_grad:
                raise ValueError("CPU micro-batch prefetch requires CPU tensors without gradients")
            return
        if isinstance(item, torch.device) and item.type != "cpu":
            raise ValueError("CPU micro-batch prefetch cannot transport CUDA devices")
        if isinstance(item, (torch.distributed.ProcessGroup, torch.cuda.Stream, torch.cuda.Event)):
            raise ValueError("CPU micro-batch prefetch cannot transport process groups or CUDA handles")
        if isinstance(item, Mapping):
            for v in item.values():
                _walk(v)
        elif isinstance(item, (list, tuple, set, frozenset)):
            for v in item:
                _walk(v)

    _walk(value)


class RLMicroBatchPrefetch(Generic[_T]):
    """Depth-1 async lookahead: prepares item ``i + 1`` while the trainer runs item ``i``.

    ``prepare_input(index)`` runs on the trainer thread immediately before
    submitting work to the background thread so D2H copies never touch CUDA
    from a worker thread.
    """

    def __init__(
        self,
        prepare: Callable[[Any], _T],
        count: int,
        *,
        prepare_input: Callable[[int], Any] | None = None,
        prefetch_if: Callable[[_T], bool] | None = None,
        thread_name_prefix: str = "veomni-rl-prefetch",
    ) -> None:
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        self._prepare = prepare
        self._count = count
        self._prepare_input = prepare_input
        self._prefetch_if = prefetch_if
        self._thread_name_prefix = thread_name_prefix
        self._index = 0
        self.wait_seconds = 0.0
        self.prepare_seconds = 0.0
        self._executor: ThreadPoolExecutor | None = None
        self._pending: Future[tuple[_T, float]] | None = None

    def _run(self, request: Any) -> tuple[_T, float]:
        started = time.perf_counter()
        return self._prepare(request), time.perf_counter() - started

    def _stage(self, index: int) -> Any:
        return index if self._prepare_input is None else self._prepare_input(index)

    def __enter__(self) -> RLMicroBatchPrefetch[_T]:
        first = self._stage(0) if self._count else None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=self._thread_name_prefix)
        if self._count:
            self._pending = self._executor.submit(self._run, first)
        return self

    def __iter__(self) -> Iterator[_T]:
        return self

    def __next__(self) -> _T:
        if self._executor is None or self._index >= self._count:
            raise StopIteration
        if self._pending is None:
            self._pending = self._executor.submit(self._run, self._stage(self._index))
        started = time.perf_counter()
        pending, self._pending = self._pending, None
        try:
            result, self.prepare_seconds = pending.result()
        finally:
            del pending
        self.wait_seconds = time.perf_counter() - started
        self._index += 1
        if self._index < self._count and (self._prefetch_if is None or self._prefetch_if(result)):
            self._pending = self._executor.submit(self._run, self._stage(self._index))
        return result

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        if self._pending is not None:
            self._pending.cancel()
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
        self._pending = None
        self._executor = None


@dataclass(frozen=True, slots=True)
class _StagedMicroBatch:
    model_inputs: dict[str, Any]
    options: dict[str, Any]
    context: Any


class RLMicroBatchPrefetcher:
    """Async depth-1 CPU prefetcher wrapping :class:`RLMicroBatchPreprocessor`.

    Allows any RL orchestrator (or standalone training loop) to pass raw
    micro-batch dicts or ``(batch, options, context)`` triples directly to
    ``VeOmniRLTrainer`` while overlapping CPU packing / SP slicing / external
    payload resolution with GPU forward/backward.
    """

    def __init__(
        self,
        preprocessor: RLMicroBatchPreprocessor,
        *,
        resolve_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.preprocessor = preprocessor
        self.resolve_fn = resolve_fn
        self.released_count = 0
        self.wait_seconds = 0.0
        self.prepare_seconds = 0.0

    def close(self) -> None:
        return None

    @staticmethod
    def _default_stage(
        item: Any,
        *,
        shared_options: Mapping[str, Any] | None,
        context_override: Any,
        has_context_override: bool,
    ) -> _StagedMicroBatch:
        if isinstance(item, tuple) and len(item) == 3:
            raw_batch, item_options, item_context = item
            merged_options = dict(shared_options or {})
            if item_options:
                merged_options.update(item_options)
            context = context_override if has_context_override else item_context
        elif isinstance(item, Mapping):
            raw_batch = item
            merged_options = dict(shared_options or {})
            context = context_override if has_context_override else raw_batch
        else:
            raise TypeError(
                "RLMicroBatchPrefetcher expects micro-batch dicts or (batch, options, context) triples, "
                f"got {type(item).__name__}"
            )

        # Keep algorithm-only tensors on the trainer thread inside `context`,
        # while retaining `attention_mask` so pack_and_pad_rl_inputs can unpad.
        excluded = _ALGORITHM_ONLY_KEYS - {"attention_mask"}
        model_inputs = {key: _stage_to_cpu(val) for key, val in raw_batch.items() if key not in excluded}
        return _StagedMicroBatch(model_inputs=model_inputs, options=merged_options, context=context)

    def _prepare(
        self,
        staged: _StagedMicroBatch,
        resolve_fn: Callable[[dict[str, Any]], dict[str, Any]] | None,
    ) -> tuple[dict[str, Any], dict[str, Any], Any]:
        model_inputs = dict(staged.model_inputs)
        if resolve_fn is not None:
            model_inputs = dict(resolve_fn(model_inputs))
        validate_cpu_microbatch_payload(model_inputs)
        return self.preprocessor.precompute_data(
            model_inputs,
            options=staged.options,
            context=staged.context,
        )

    @contextmanager
    def start(
        self,
        microbatches: Iterable[Any],
        *,
        options: Mapping[str, Any] | None = None,
        contexts: Sequence[Any] | None = None,
        resolve_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        stage_fn: Callable[[int, Any], tuple[dict[str, Any], dict[str, Any], Any]] | None = None,
    ) -> Iterator[tuple[Iterator[tuple[dict[str, Any], dict[str, Any], Any]], Callable[..., None]]]:
        """Yield ``(iterator, release)`` with depth-1 background CPU preparation."""
        items = list(microbatches) if not isinstance(microbatches, Sequence) else microbatches
        count = len(items)
        if contexts is not None and len(contexts) != count:
            raise ValueError(f"contexts length ({len(contexts)}) must match microbatches length ({count})")

        eff_resolve = resolve_fn if resolve_fn is not None else self.resolve_fn

        def _stage(index: int) -> _StagedMicroBatch:
            raw_item = items[index]
            if stage_fn is not None:
                model_inputs, item_opts, item_ctx = stage_fn(index, raw_item)
                merged_opts = dict(options or {})
                if item_opts:
                    merged_opts.update(item_opts)
                return _StagedMicroBatch(
                    model_inputs=_stage_to_cpu(dict(model_inputs)),
                    options=merged_opts,
                    context=contexts[index] if contexts is not None else item_ctx,
                )
            return self._default_stage(
                raw_item,
                shared_options=options,
                context_override=contexts[index] if contexts is not None else None,
                has_context_override=contexts is not None,
            )

        active_slot: list[Any] = []

        def _release(_item: Any = None) -> None:
            active_slot.clear()
            self.released_count += 1

        with RLMicroBatchPrefetch(
            lambda staged: self._prepare(staged, eff_resolve),
            count,
            prepare_input=_stage,
        ) as stream:

            def _iter_ready() -> Iterator[tuple[dict[str, Any], dict[str, Any], Any]]:
                for _ in range(count):
                    ready = next(stream)
                    self.wait_seconds += stream.wait_seconds
                    self.prepare_seconds += stream.prepare_seconds
                    active_slot.clear()
                    active_slot.append(ready)
                    yield ready

            try:
                yield _iter_ready(), _release
            finally:
                active_slot.clear()

    iter_microbatches = start
