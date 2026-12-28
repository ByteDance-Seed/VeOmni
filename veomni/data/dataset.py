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

import copy
import hashlib
import json
import math
import os
import random
import re
import traceback
from functools import partial
from itertools import islice
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence

import numpy as np
import torch
from datasets import IterableDataset as HFIterableDataset
from datasets import __version__ as hf_datasets_version
from datasets import interleave_datasets, load_dataset
from datasets.fingerprint import dumps as fingerprint_dumps
from huggingface_hub import hf_hub_download
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from ..utils.registry import Registry


try:
    from hdfs_io import isdir, listdir
except ImportError:
    from ..utils.hdfs_io import isdir, listdir

from ..distributed.parallel_state import get_parallel_state
from ..utils import logging
from ..utils.constants import IGNORE_INDEX
from ..utils.dist_utils import main_process_first
from ..utils.multisource_utils import parse_multisource_config


logger = logging.get_logger(__name__)

DATASET_REGISTRY = Registry("Dataset")


def build_dataset(dataset_name: str, **kwargs) -> "Dataset":
    return DATASET_REGISTRY[dataset_name](**kwargs)


class MappingDataset(Dataset):
    """Map every global index to a reproducible sample.

    The first pass keeps source order. Each later cycle uses ``seed + cycle``
    without changing global RNG state, so the mapping is independent of access
    order and worker-local dataset state. Only the most recently used later
    cycle is cached to bound per-worker memory; non-monotonic reads remain
    correct but may rebuild a cycle permutation.
    """

    def __init__(self, data: "Dataset", transform: Optional[Callable] = None, seed: int = 42):
        self._data = data
        self._transform = transform
        self.seed = seed
        self.data_len = len(self._data)
        self._current_cycle: Optional[int] = None
        self._cycle_indices: Optional[List[int]] = None

    def __len__(self) -> int:
        return self.data_len

    def _get_mapped_index(self, index: int) -> int:
        if self.data_len == 0:
            raise IndexError("Cannot index an empty dataset")
        if index < -self.data_len:
            raise IndexError(f"Index {index} out of range for dataset of length {self.data_len}")
        if index < 0:
            return self.data_len + index
        if index < self.data_len:
            return index

        cycle, index = divmod(index, self.data_len)
        cycle_indices = self._cycle_indices
        if cycle != self._current_cycle or cycle_indices is None:
            cycle_indices = list(range(self.data_len))
            random.Random(self.seed + cycle).shuffle(cycle_indices)
            self._current_cycle = cycle
            self._cycle_indices = cycle_indices
        return cycle_indices[index]

    def _transform_sample(self, sample):
        return self._transform(sample) if self._transform is not None else sample

    def __getitem__(self, index: int) -> List[Dict[str, "torch.Tensor"]]:
        mapped_idx = self._get_mapped_index(index)
        if self._transform is None:
            return self._data[mapped_idx]
        for offset in range(self.data_len):
            features = self._transform_sample(self._data[(mapped_idx + offset) % self.data_len])
            if features:
                return features
        raise ValueError("All transformed samples are empty; cannot assemble a sample.")


class _ReplayableHFStream(IterableDataset):
    """Restore deterministic HF streams by replaying their raw output on load.

    Hugging Face's streaming state omits the shuffle buffer. Keeping a count
    instead permits exact replay without serializing its potentially large
    contents. Restoration rereads the preceding rows of this source.
    """

    def __init__(self, dataset, input_contract=None, deterministic=False, *, file_source_manifest=None):
        self._dataset = dataset
        hf = dataset
        shard_config = None
        if isinstance(dataset, ShardedIterableDataset):
            hf = dataset._dataset
            shard_config = (dataset._dp_rank, dataset._dp_size, dataset._repeat, dataset._seed)
        if not isinstance(hf, HFIterableDataset):
            raise TypeError("exact HF replay requires a Hugging Face iterable source")
        if getattr(hf, "_starting_state_dict", None) is not None:
            raise ValueError("exact HF replay requires an unconsumed source")
        try:
            copy.deepcopy(dataset)
        except Exception as exc:
            raise ValueError("exact HF replay requires a deepcopyable streaming source") from exc
        if file_source_manifest is not None:
            # The native builder supplies the complete stream recipe. Do not
            # pickle HF's file iterator: it captures library and filesystem
            # objects unrelated to source identity and can be unpickleable.
            identity = json.dumps((file_source_manifest, shard_config), separators=(",", ":")).encode()
        else:
            try:
                identity = fingerprint_dumps(
                    (hf._ex_iterable, hf._shuffling, hf._formatting, hf._distributed, shard_config)
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("exact HF replay cannot identify this stream") from exc
        self._source_identity = hashlib.sha256(identity).hexdigest()
        self._input_contract = input_contract
        self._deterministic = deterministic
        self._epoch = 0
        self._yielded = 0
        self._restored_iterator = None

    @staticmethod
    def _worker_geometry():
        worker = get_worker_info()
        return (worker.id, worker.num_workers) if worker is not None else (None, 0)

    def set_epoch(self, epoch: int) -> None:
        if epoch != self._epoch:
            self._epoch = epoch
            self._yielded = 0
            self._restored_iterator = None

    def reset_for_epoch(self, epoch: int) -> None:
        self._epoch = epoch
        self._yielded = 0
        self._restored_iterator = None

    def _new_iterator(self, epoch):
        dataset = copy.deepcopy(self._dataset)
        dataset.set_epoch(epoch)
        return iter(dataset)

    def __iter__(self):
        if self._restored_iterator is None:
            iterator = self._new_iterator(self._epoch)
            self._yielded = 0
        else:
            iterator = self._restored_iterator
            self._restored_iterator = None
        for sample in iterator:
            self._yielded += 1
            yield sample

    def state_dict(self):
        return {
            "version": 1,
            "source_identity": self._source_identity,
            "input_contract": self._input_contract,
            "deterministic": self._deterministic,
            "epoch": self._epoch,
            "yielded": self._yielded,
            "worker_geometry": self._worker_geometry(),
        }

    def validate_state_dict(self, state, worker_geometry=None):
        if not isinstance(state, dict) or state.get("version") != 1:
            raise ValueError("HF stream checkpoint lacks exact replay state")
        if (
            self._deterministic is not True
            or state.get("deterministic") is not True
            or not isinstance(self._input_contract, str)
            or re.fullmatch(r"sha256:[0-9a-f]{64}", self._input_contract) is None
            or state.get("input_contract") != self._input_contract
        ):
            raise ValueError("HF stream replay requires the same attested deterministic input contract")
        if state.get("source_identity") != self._source_identity:
            raise ValueError("HF stream checkpoint source identity differs")
        geometry = self._worker_geometry() if worker_geometry is None else worker_geometry
        saved_geometry = state.get("worker_geometry")
        if not isinstance(saved_geometry, (tuple, list)) or tuple(saved_geometry) != geometry:
            raise ValueError("HF stream checkpoint worker geometry differs")
        epoch, yielded = state.get("epoch"), state.get("yielded")
        if type(epoch) is not int or type(yielded) is not int or epoch < 0 or yielded < 0:
            raise ValueError("HF stream checkpoint has invalid epoch or cursor")

    def load_state_dict(self, state):
        self.validate_state_dict(state)
        epoch, yielded = state["epoch"], state["yielded"]
        iterator = self._new_iterator(epoch)
        try:
            for _ in range(yielded):
                next(iterator)
        except StopIteration as exc:
            raise ValueError("HF stream ended before its checkpoint cursor") from exc
        self._epoch, self._yielded = epoch, yielded
        self._restored_iterator = iterator


class IterativeDataset(IterableDataset):
    def __init__(
        self,
        data: "HFIterableDataset",
        transform: Optional[Callable] = None,
        *,
        exact_stream_replay: bool = False,
        resume_input_contract: Optional[str] = None,
        resume_input_deterministic: bool = False,
        _file_source_manifest: Optional[tuple] = None,
    ):
        if exact_stream_replay:
            data = _ReplayableHFStream(
                data, resume_input_contract, resume_input_deterministic, file_source_manifest=_file_source_manifest
            )
        self._data = data
        self._transform = transform
        self._file_source_manifest = _file_source_manifest

    @property
    def supports_exact_epoch_restart(self) -> bool:
        return isinstance(self._data, _ReplayableHFStream)

    def enable_persistent_epoch(self) -> None:
        """Isolate ordinary HF streams between worker epochs, without attesting resume."""
        if isinstance(self._data, _ReplayableHFStream) or self._file_source_manifest is None:
            return
        raw = self._data
        if isinstance(raw, HFIterableDataset) or (
            isinstance(raw, ShardedIterableDataset) and isinstance(raw._dataset, HFIterableDataset)
        ):
            self._data = _ReplayableHFStream(raw, file_source_manifest=self._file_source_manifest)

    def reset_for_epoch(self, epoch: int) -> None:
        if not self.supports_exact_epoch_restart:
            raise ValueError("source does not support exact persistent-worker epoch restart")
        self._data.reset_for_epoch(epoch)

    def __iter__(self):
        for sample in self._data:
            if self._transform is not None:
                features = self._transform(sample)
                if not features:
                    continue
                yield features
            else:
                yield sample

    def load_state_dict(self, state_dict):
        inner = state_dict.get("dataset")
        if inner is None and isinstance(self._data, _ReplayableHFStream):
            raise ValueError("HF stream checkpoint lacks exact replay state")
        if inner is not None and hasattr(self._data, "load_state_dict"):
            self._data.load_state_dict(inner)

    def validate_state_dict(self, state_dict, worker_geometry=None, epoch=None):
        if not isinstance(state_dict, dict):
            raise ValueError("iterable source checkpoint must be a dict")
        inner = state_dict.get("dataset")
        if isinstance(self._data, _ReplayableHFStream):
            self._data.validate_state_dict(inner, worker_geometry=worker_geometry)
            if epoch is not None and inner["epoch"] != epoch:
                raise ValueError("HF stream checkpoint epoch differs from the multi-source epoch")
        elif inner is None or not callable(getattr(self._data, "load_state_dict", None)):
            raise ValueError("iterable source checkpoint has no restorable source state")
        elif isinstance(self._data, HFIterableDataset):
            raise ValueError("HF iterable source requires exact replay support")

    def state_dict(self):
        if hasattr(self._data, "state_dict"):
            return {"dataset": self._data.state_dict()}
        return {"dataset": None}

    def set_epoch(self, epoch: int):
        if hasattr(self._data, "set_epoch"):
            self._data.set_epoch(epoch)


def _shards_across_workers(dataset) -> bool:
    """Whether ``dataset`` already splits its source shards across DataLoader workers.

    Hugging Face ``IterableDataset`` does this itself: when iterated inside a
    DataLoader worker it dispatches to ``_iter_pytorch`` and assigns each worker
    its own source shards. Splitting such a stream by worker again would drop
    every row that HF handed to the other workers. Plain iterables (lists,
    generators, custom iterables) do not do this and still need our worker split.
    """
    seen = set()
    current = dataset
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, HFIterableDataset):
            return True
        for attr in ("_data", "_dataset"):
            nxt = getattr(current, attr, None)
            if nxt is not None:
                current = nxt
                break
        else:
            return False
    return False


class ShardedIterableDataset(IterableDataset):
    """Row-level DP shard. One pass drops an incomplete last round.

    ``repeat=True`` replays so training can reach ``max_steps`` on a short dump.
    """

    def __init__(self, dataset, dp_rank: int = 0, dp_size: int = 1, repeat: bool = False, seed: int = 42):
        self._dataset = dataset
        self._dp_rank = dp_rank
        self._dp_size = dp_size
        self._repeat = repeat
        self._seed = seed
        self._epoch = 0
        self._pass_i = 0
        self._index = 0
        self._pass_consumed = 0
        self._active_dataset = None
        self._resume_state: Optional[dict] = None

    def set_epoch(self, epoch: int):
        if epoch != self._epoch:
            # Starting a new epoch invalidates any unconsumed resume state from an earlier epoch.
            self._resume_state = None
            self._pass_i = 0
            self._index = 0
            self._pass_consumed = 0
            self._active_dataset = None
        self._epoch = epoch

    def state_dict(self) -> dict:
        # Preserve pending resume state if checkpointed again before __iter__ runs.
        if self._resume_state is not None:
            return copy.deepcopy(self._resume_state)
        # Read from the worker-private deepcopy when iterating so we capture the live stream cursor.
        ds = self._active_dataset if self._active_dataset is not None else self._dataset
        inner_state = ds.state_dict() if hasattr(ds, "state_dict") else None
        return {
            "epoch": self._epoch,
            "pass_i": self._pass_i,
            "index": self._index,
            "pass_consumed": self._pass_consumed,
            "inner_state": inner_state,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        if not state_dict:
            return
        self._epoch = int(state_dict.get("epoch", 0))
        self._pass_i = int(state_dict.get("pass_i", 0))
        self._index = int(state_dict.get("index", 0))
        self._pass_consumed = int(state_dict.get("pass_consumed", 0))
        # Defer restoring the underlying stream until __iter__ creates the worker-private copy.
        self._resume_state = copy.deepcopy(state_dict)

    def __iter__(self):
        worker_info = get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        num_workers = 1 if worker_info is None else worker_info.num_workers
        dataset = self._dataset
        if _shards_across_workers(dataset):
            # The wrapped stream already assigns source shards to DataLoader
            # workers, so splitting by worker a second time would silently drop
            # every row that was handed to another worker.
            worker_id, num_workers = 0, 1
            # HF keeps ``_epoch`` in shared memory across DataLoader workers, so the
            # per-pass ``set_epoch`` below must run on a worker-private copy.
            dataset = copy.deepcopy(dataset)
        # Keep a reference to the live iterable so state_dict() observes its advancing cursor.
        self._active_dataset = dataset

        resume = self._resume_state
        self._resume_state = None
        if resume is not None:
            index = self._index
            pass_i = self._pass_i
            skip_in_pass = self._pass_consumed
            inner_state = resume.get("inner_state")
            resumed_this_pass = self._pass_consumed > 0
        else:
            index = 0
            pass_i = 0
            skip_in_pass = 0
            inner_state = None
            resumed_this_pass = False
            self._index = 0
            self._pass_i = 0
            self._pass_consumed = 0

        pending: List[Any] = []
        while True:
            n_before = index
            if hasattr(dataset, "set_epoch"):
                dataset.set_epoch(self._seed + self._epoch + pass_i)
            source_iter = dataset
            if inner_state is not None and hasattr(dataset, "load_state_dict"):
                # Seek directly to the saved shard/row cursor when the inner stream is stateful (e.g. HF IterableDataset).
                dataset.load_state_dict(inner_state)
                inner_state = None
                skip_in_pass = 0
            elif skip_in_pass > 0:
                # Fallback for plain Python iterables without state_dict: fast-forward past rows already consumed in this pass.
                source_iter = islice(dataset, skip_in_pass, None)
                skip_in_pass = 0

            for sample in source_iter:
                if index % self._dp_size == self._dp_rank and (index // self._dp_size) % num_workers == worker_id:
                    pending.append(sample)
                index += 1
                self._index = index
                self._pass_i = pass_i
                self._pass_consumed += 1
                if index % self._dp_size == 0:
                    yield from pending
                    pending = []

            # Clear HF's sticky _starting_state_dict so subsequent repeat passes start from row 0 instead of the old checkpoint.
            if getattr(dataset, "_starting_state_dict", None) is not None:
                dataset._starting_state_dict = None

            produced = index - n_before
            if not self._repeat:
                return
            # A resumed pass only consumes its remaining tail, so a short or empty tail must advance to the next pass rather than exit.
            if not resumed_this_pass and produced == 0:
                return
            # Drop an incomplete last DP round so it cannot leak into the next pass.
            pending = []
            remainder = index % self._dp_size
            if remainder:
                index += self._dp_size - remainder
            if not resumed_this_pass and produced < self._dp_size:
                return
            pass_i += 1
            self._index = index
            self._pass_i = pass_i
            self._pass_consumed = 0
            resumed_this_pass = False


def _transform_interleaved_sample(transform, sample):
    ds_idx = sample["ds_idx"]
    source_name = sample.get("source_name", None)
    transformed_sample = transform(sample, source_name=source_name)
    if not transformed_sample:
        return None
    if isinstance(transformed_sample, List):
        for idx in range(len(transformed_sample)):
            transformed_sample[idx]["ds_idx"] = ds_idx
    else:
        transformed_sample["ds_idx"] = ds_idx
    return transformed_sample


class InterleavedIterableDataset(IterativeDataset):
    def __init__(self, data: "HFIterableDataset", transform: Optional[Callable] = None):
        self._data = data
        self._transform = transform

    def __iter__(self):
        for sample in self._data:
            if self._transform is not None:
                transformed_sample = _transform_interleaved_sample(self._transform, sample)
                if transformed_sample:
                    yield transformed_sample
            else:
                yield sample


class InterleavedMappingDataset(MappingDataset):
    def _transform_sample(self, sample):
        return _transform_interleaved_sample(self._transform, sample)


class EnergonDataset(IterativeDataset):
    """
    A specialized wrapper for Megatron-Energon datasets that provides:
    - Automatic WorkerConfig management
    - TextSample to dict conversion
    - Native state management using save_state/restore_state
    - Epoch-based state reset

    Args:
        data (Dataset): underlying Megatron-Energon dataset
        transform (Optional[Callable]): transform function
    """

    def __init__(self, data: "Dataset", transform: Optional[Callable] = None):
        self._data = data
        self._transform = transform

    def __len__(self):
        """Get the length of the dataset."""
        if hasattr(self._data, "__len__"):
            return len(self._data)

    def __iter__(self):
        """Iterate over the dataset with WorkerConfig management and TextSample conversion."""
        # For Megatron-Energon datasets, we need to set up the WorkerConfig properly
        if hasattr(self._data, "worker_config"):
            try:
                from megatron.energon import WorkerConfig

                # Ensure active_worker_config is None before activation
                WorkerConfig.active_worker_config = None
                # Activate the worker config
                self._data.worker_config.worker_activate(sample_index=0)
                logger.debug("Activated WorkerConfig for Megatron-Energon dataset")
            except Exception as e:
                logger.warning(f"Failed to activate WorkerConfig: {e}")

        try:
            for sample in self._data:
                # Convert Megatron-Energon TextSample to dict for compatibility
                if hasattr(sample, "__dict__") and not isinstance(sample, dict):
                    # Convert TextSample or similar objects to dict
                    sample_dict = {}
                    for key, value in sample.__dict__.items():
                        if not key.startswith("_"):  # Skip private attributes
                            sample_dict[key] = value

                    # Handle special case for TextSample
                    if hasattr(sample, "text"):
                        sample_dict["text"] = sample.text

                    sample = sample_dict

                if self._transform is not None:
                    transformed_sample = self._transform(sample)
                    if transformed_sample:
                        yield transformed_sample
                else:
                    yield sample
        finally:
            # Clean up WorkerConfig
            if hasattr(self._data, "worker_config"):
                try:
                    self._data.worker_config.worker_deactivate()
                    logger.debug("Deactivated WorkerConfig for Megatron-Energon dataset")
                except Exception as e:
                    logger.warning(f"Failed to deactivate WorkerConfig: {e}")

    def load_state_dict(self, state_dict):
        """Load the state of the dataset from checkpointing."""
        if hasattr(self._data, "restore_state"):
            # Use Megatron-Energon's native restore_state method
            try:
                self._data.restore_state(state_dict["dataset"])
            except Exception as e:
                logger.warning(f"Failed to restore state using restore_state: {e}")
        elif hasattr(self._data, "load_state_dict"):
            # Fallback to load_state_dict if available
            self._data.load_state_dict(state_dict["dataset"])
        else:
            logger.warning(f"Dataset {type(self._data).__name__} does not support state restoration")

    def state_dict(self):
        """Get the state of the dataset for checkpointing."""
        if hasattr(self._data, "save_state"):
            # Use Megatron-Energon's native save_state method
            try:
                state = self._data.save_state()
                return {"dataset": state}
            except Exception as e:
                logger.warning(f"Failed to save state using save_state: {e}")
                return {"dataset": {}}
        elif hasattr(self._data, "state_dict"):
            # Fallback to state_dict if available
            return {"dataset": self._data.state_dict()}
        else:
            # Return empty state dict for datasets that don't support state management
            return {"dataset": {}}

    def set_epoch(self, epoch: int):
        """Set the epoch for the dataset."""
        if hasattr(self._data, "set_epoch"):
            self._data.set_epoch(epoch)
        elif hasattr(self._data, "reset_state_deep"):
            # For Megatron-Energon datasets, reset state when epoch changes
            try:
                self._data.reset_state_deep()
                logger.debug(f"Reset state for epoch {epoch}")
            except Exception as e:
                logger.warning(f"Failed to reset state for epoch {epoch}: {e}")
        else:
            logger.debug(f"Dataset {type(self._data).__name__} does not support set_epoch or state reset")


def _sum_sequence_like(value: Any) -> int:
    """Return the sum of tensor, ndarray, list, tuple, or scalar values."""
    if isinstance(value, torch.Tensor):
        return int(value.sum().item())
    if isinstance(value, np.ndarray):
        return int(value.sum())
    if isinstance(value, (list, tuple)):
        return int(sum(value))
    return int(value)


def _numel_sequence_like(value: Any) -> int:
    """Return the flattened element count of tensor, ndarray, list, tuple, or scalar values."""
    if isinstance(value, torch.Tensor):
        return int(value.numel())
    if isinstance(value, np.ndarray):
        return int(value.size)
    if isinstance(value, (list, tuple)):
        return len(value)
    return int(value)


_OMNI_TOKEN_LEN_KEY = "_omni_token_len"


def _conversation_total_length(conversation_list: Any) -> int:
    """Return total token length across all items (including ``is_dummy=True`` items) in a SeedOmni sample."""
    total = 0
    for item in conversation_list:
        meta = getattr(item, "meta", None) or {}
        token_len = meta.get(_OMNI_TOKEN_LEN_KEY)
        if token_len is not None:
            total += int(token_len)
            continue
        if "attention_mask" in meta:
            total += _sum_sequence_like(meta["attention_mask"])
            continue
        value = getattr(item, "value", None)
        if getattr(item, "type", None) == "text":
            if isinstance(value, (torch.Tensor, np.ndarray, list, tuple)):
                total += _numel_sequence_like(value)
            elif isinstance(value, str):
                total += len(value)
    if total == 0 and conversation_list:
        return len(conversation_list)
    return total


def _conversation_effective_length(conversation_list: Any) -> int:
    """Return effective (loss-contributing) token length across non-dummy items in a SeedOmni sample."""
    total = 0
    for item in conversation_list:
        if getattr(item, "is_dummy", False):
            continue
        meta = getattr(item, "meta", None) or {}
        item_type = getattr(item, "type", None)
        item_role = getattr(item, "role", None)
        if item_type == "text":
            if "labels" in meta:
                labels = meta["labels"]
                if isinstance(labels, torch.Tensor):
                    total += int((labels != IGNORE_INDEX).sum().item())
                elif isinstance(labels, np.ndarray):
                    total += int((labels != IGNORE_INDEX).sum())
                elif isinstance(labels, list):
                    total += sum(1 for label in labels if label != IGNORE_INDEX)
            elif item_role == "assistant":
                token_len = meta.get(_OMNI_TOKEN_LEN_KEY)
                if token_len is not None:
                    total += int(token_len)
                elif isinstance(getattr(item, "value", None), (torch.Tensor, np.ndarray, list, tuple)):
                    total += _numel_sequence_like(item.value)
                elif isinstance(getattr(item, "value", None), str):
                    total += len(item.value)
        elif item_role == "assistant":
            token_len = meta.get(_OMNI_TOKEN_LEN_KEY)
            if token_len is not None:
                total += int(token_len)
    return total


def get_length_fn(sample: Any) -> int:
    """Return total/physical token length from ``attention_mask`` (with ``input_ids`` fallback) or ``conversation_list``.

    Defined as a top-level helper instead of an inline lambda because ``spawn``
    worker mode requires the callable to be pickleable.
    """
    if sample is None:
        return 0
    if isinstance(sample, list):
        return sum(get_length_fn(item) for item in sample)
    if not isinstance(sample, dict):
        return 1

    if "attention_mask" in sample:
        return _sum_sequence_like(sample["attention_mask"])
    if "input_ids" in sample:
        return _numel_sequence_like(sample["input_ids"])
    if "conversation_list" in sample:
        return _conversation_total_length(sample["conversation_list"])
    return 1


def _count_supervised_labels(labels: Any) -> int | None:
    if isinstance(labels, torch.Tensor):
        return int((labels != IGNORE_INDEX).sum().item())
    if isinstance(labels, np.ndarray):
        return int((labels != IGNORE_INDEX).sum())
    if isinstance(labels, list):
        return sum(1 for label in labels if label != IGNORE_INDEX)
    return None


def get_length_by_labels_fn(sample: Any) -> int:
    """Return effective token length from ``labels`` (i.e. tokens contributing to loss).

    A token contributes to loss iff its label is not ``IGNORE_INDEX``. Falls back to
    :func:`get_length_fn` when ``labels`` is absent (e.g. some unsupervised pipelines).

    Note: this counts pre-pack labels; ``PackingCollator`` and SP label shifting may
    set additional ``IGNORE_INDEX`` positions later, but balancing is decided here at
    sample ingestion time.
    """
    if sample is None:
        return 0
    if isinstance(sample, list):
        return sum(get_length_by_labels_fn(item) for item in sample)
    if not isinstance(sample, dict):
        return 1

    if "labels" in sample:
        counted = _count_supervised_labels(sample["labels"])
        if counted is not None:
            return counted

    if "conversation_list" in sample:
        return _conversation_effective_length(sample["conversation_list"])

    return get_length_fn(sample)


def get_length_fn_by_count_mode(count_mode: str):
    """Return the per-sample length callable selected by ``count_mode``.

    - ``"total"``: count all tokens via :func:`get_length_fn` (legacy behavior; matches
      the physical-token budget ``micro_batch_size * max_seq_len``).
    - ``"effective"``: count only tokens with ``labels != IGNORE_INDEX``. A separate
      physical-token cap should still be enforced by dynamic batching to avoid
      unbounded prompt-heavy micro batches.
    """
    if count_mode == "total":
        return get_length_fn
    if count_mode == "effective":
        return get_length_by_labels_fn
    raise ValueError(f"Unknown dyn_bsz count_mode: {count_mode!r} (expected 'total' or 'effective')")


def _supports_output_index_for_resume(dataset: Any) -> bool:
    return callable(getattr(dataset, "get_item", None)) and hasattr(dataset, "output_index_for_resume")


def _detach_hf_epoch_for_worker(dataset) -> None:
    """Replace shared-memory ``HFIterableDataset._epoch`` with a worker-local int.

    Hugging Face ``IterableDataset`` stores ``_epoch`` in a shared-memory tensor
    across DataLoader workers so ``set_epoch`` updates it in-place across
    processes. Inside a worker process, rebinding ``_epoch`` to a plain ``int``
    isolates per-worker reset epochs without deepcopying transforms or
    allocating extra ``/dev/shm`` tensors.
    """
    seen = set()
    current = dataset
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ShardedIterableDataset):
            return
        if isinstance(current, HFIterableDataset):
            current._epoch = int(current._epoch)
            return
        for attr in ("_data", "_dataset"):
            nxt = getattr(current, attr, None)
            if nxt is not None:
                current = nxt
                break
        else:
            return


def _clear_hf_starting_state_dict(dataset) -> None:
    """Clear stale resume state on wrapped streams before a reset pass."""
    seen = set()
    current = dataset
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ShardedIterableDataset):
            current._resume_state = None
            current._pass_i = 0
            current._index = 0
            current._pass_consumed = 0
            if current._active_dataset is not None:
                _clear_hf_starting_state_dict(current._active_dataset)
                current._active_dataset = None
        if isinstance(current, HFIterableDataset):
            if getattr(current, "_starting_state_dict", None) is not None:
                current._starting_state_dict = None
            return
        for attr in ("_data", "_dataset"):
            nxt = getattr(current, attr, None)
            if nxt is not None:
                current = nxt
                break
        else:
            return


class WeightedMultiSourceDataset(IterableDataset):
    """Multi-source dataset with weighted sampling.

    This dataset samples from multiple upstream iterable datasets according to a
    (possibly token-adjusted) weight distribution.

    It supports:
    - Per-epoch deterministic randomness (seeded by epoch and worker id, plus the dp
      rank when ``upstream_sharded`` is True; unsharded upstreams need every rank
      to draw the same source sequence for the modulo split to stay disjoint).
    - Optional distributed sharding behavior controlled by ``upstream_sharded``.
    - Stopping strategies for how to behave when an upstream source is exhausted.
    - Optional resume-index passthrough for checkpointing buffers by index.

    New snapshots record whether this dataset instance has initialized its
    sampling RNG and, when known, its epoch. Legacy snapshots cannot guarantee a
    not-yet-started worker's first sample; provide their epoch before sampling
    if the epoch will later be changed. The dataset state alone does not
    identify one of multiple active or restarted iterators.
    """

    def __init__(
        self,
        datasets: Sequence[IterableDataset],
        weights: Sequence[float],
        seed: int = 42,
        level: Literal["sample", "token"] = "sample",
        sample_token_len_fn: Optional[Callable[[Any], float]] = None,
        source_names: Optional[Sequence[str]] = None,
        source_ids: Optional[Sequence[str]] = None,
        upstream_sharded: bool = False,
        stopping_strategy: Literal["first_exhausted", "all_exhausted", "never_exhausted"] = "first_exhausted",
        output_index_for_resume: bool = False,
    ) -> None:
        """Initialize a WeightedMultiSourceDataset.

        Args:
            datasets: Upstream iterable datasets (one per source).
            weights: Sampling weights aligned with ``datasets``.
            seed: Base random seed.
            level: Sampling level. ``sample`` uses ``weights`` directly; ``token`` reweights
                by the inverse of the running average token length per source.
            sample_token_len_fn: Function that returns the token length of a sample.
                If not provided, a default heuristic is used.
            source_names: Optional display names for each source (for meta fields).
            source_ids: Optional stable IDs for each source (used in checkpoint state).
            upstream_sharded: If False, performs deterministic modulo-based sharding by
                dp rank on the produced samples. If True, assumes upstream datasets
                already handle sharding/splitting.
            stopping_strategy:
                - ``first_exhausted``: Stop the whole dataset once any source is exhausted.
                - ``all_exhausted``: Restart an exhausted source until all sources are exhausted.
                - ``never_exhausted``: Always restart exhausted sources and never terminate.
            output_index_for_resume: If True, yields ``(sample, (source_id, output_index))``
                so downstream components can checkpoint buffers by output indices
                and reconstruct them later.

        Raises:
            ValueError: If input arguments are invalid.
        """
        self._datasets = list(datasets)
        self._weights = np.asarray(weights, dtype=np.float64)
        self._seed = seed
        self._level = level
        self._sample_token_len_fn = sample_token_len_fn or self._default_sample_token_len
        self._source_names = list(source_names) if source_names is not None else None
        self._source_ids = list(source_ids) if source_ids is not None else []
        self._upstream_sharded = upstream_sharded
        self._stopping_strategy = stopping_strategy
        self._ds_num = len(self._datasets)

        if not self._source_names:
            self._source_names = []
            for i, dataset in enumerate(self._datasets):
                if callable(getattr(dataset, "get_name", None)):
                    self._source_names.append(dataset.get_name())
                else:
                    self._source_names.append(f"source_{i}")

        if not self._source_ids:
            self._source_ids = copy.deepcopy(self._source_names)

        self._id2dataset = {
            source_id: (dataset, ds_idx)
            for ds_idx, (source_id, dataset) in enumerate(zip(self._source_ids, self._datasets))
        }
        self._avg_len_sum = [0.0 for _ in range(self._ds_num)]
        self._avg_len_count = [0 for _ in range(self._ds_num)]
        self._global_sample_idx = 0
        self._random_state = np.random.RandomState(seed=self._seed)
        self._iters: List[Any] = []
        self._epoch = 0
        self._shared_epoch = torch.tensor(0, dtype=torch.int64, device="cpu").share_memory_()
        self._reset_counts = [0 for _ in range(self._ds_num)]
        self._exhausted = [False for _ in range(self._ds_num)]
        if self._weights.shape[0] != self._ds_num:
            raise ValueError("weights length must match datasets length")
        if self._source_names is not None and len(self._source_names) != self._ds_num:
            raise ValueError("source_names length must match datasets length")
        if len(self._source_ids) != self._ds_num:
            raise ValueError("source_ids length must match datasets length")
        if len(set(self._source_ids)) != self._ds_num:
            raise ValueError("source_ids must be unique")
        if self._level not in ("sample", "token"):
            raise ValueError("level must be 'sample' or 'token'")
        if self._stopping_strategy not in ("first_exhausted", "all_exhausted", "never_exhausted"):
            raise ValueError("stopping_strategy must be 'first_exhausted', 'all_exhausted', or 'never_exhausted'")

        parallel_state = get_parallel_state()
        self.dp_rank = max(0, int(getattr(parallel_state, "dp_rank", 0)))
        self.dp_size = max(1, int(getattr(parallel_state, "dp_size", 1)))

        from .dynamic_batching import _resume_callable_identity

        identities = []
        for dataset in self._datasets:
            if type(dataset) is IterativeDataset and isinstance(dataset._data, _ReplayableHFStream):
                identities.append((dataset._data._source_identity, _resume_callable_identity(dataset._transform)))
            elif callable(getattr(dataset, "validate_exact_resume_state", None)) and isinstance(
                getattr(dataset, "exact_resume_fingerprint", None), str
            ):
                identities.append(dataset.exact_resume_fingerprint)
        fingerprint = (
            self._source_ids,
            self._source_names,
            self._weights.tolist(),
            self._seed,
            self._level,
            _resume_callable_identity(self._sample_token_len_fn),
            self._stopping_strategy,
            self._upstream_sharded,
            self.dp_rank,
            self.dp_size,
            identities,
        )
        self._fingerprint = (
            hashlib.sha256(fingerprint_dumps(fingerprint)).hexdigest() if len(identities) == self._ds_num else None
        )

        self.output_index_for_resume = output_index_for_resume

        self._just_resumed = False
        self._sampling_initialized = False
        self._resume_epoch_unknown = False
        self._pending_epoch = None
        self._restored_epoch_pending = False
        self._persistent_epoch = None

    def enable_persistent_epoch(self) -> None:
        for source_id, dataset in zip(self._source_ids, self._datasets):
            if type(dataset) is IterativeDataset:
                dataset.enable_persistent_epoch()
            if not getattr(dataset, "supports_exact_epoch_restart", False) or not callable(
                getattr(dataset, "reset_for_epoch", None)
            ):
                raise ValueError(f"persistent workers require exact epoch restart support for source {source_id!r}")
        self._persistent_epoch = self._shared_epoch

    @property
    def supports_persistent_epoch_cold_resume(self) -> bool:
        """Only built-in replay streams have an idempotent epoch setter contract."""
        return all(
            type(dataset) is IterativeDataset and type(dataset._data) is _ReplayableHFStream
            for dataset in self._datasets
        )

    @property
    def output_index_for_resume(self) -> bool:
        """Whether to yield output indices alongside samples for resume."""
        return self._output_index_for_resume

    @output_index_for_resume.setter
    def output_index_for_resume(self, value: bool) -> None:
        """Enable or disable output-index emission for resume.

        When enabled, each upstream dataset must provide:
        - ``get_item(idx)`` to fetch a sample by index
        - ``output_index_for_resume`` attribute to switch yielding ``(sample, idx)``

        Args:
            value: True to emit output indices for resume, False to disable.

        Raises:
            ValueError: If any upstream dataset cannot emit output indices for resume.
        """
        if value:
            for source_id, (dataset, _ds_idx) in self._id2dataset.items():
                if not _supports_output_index_for_resume(dataset):
                    raise ValueError(
                        f"output_index_for_resume is True, but dataset '{source_id}' does not have "
                        f"get_item method or output_index_for_resume attribute to resume samples "
                        f"in buffers based on idx"
                    )
        self._output_index_for_resume = value
        for dataset in self._datasets:
            if hasattr(dataset, "output_index_for_resume"):
                dataset.output_index_for_resume = value

    def get_item(self, resume_index):
        """Fetch a single sample by its source ID and index within that source.

        This is used by downstream checkpoint/resume logic that stores buffer
        contents as ``(source_id, idx)`` pairs instead of full samples.

        Args:
            resume_index: A ``(source_id, idx)`` tuple. ``source_id`` identifies the
                sub-dataset, and ``idx`` is the 0-based index within that sub-dataset.

        Returns:
            The sample returned by the underlying sub-dataset.

        Raises:
            AttributeError: If the underlying sub-dataset does not provide an index-based fetch API.
        """
        source_id, idx = resume_index
        dataset, ds_idx = self._id2dataset[source_id]
        get_item_fn = getattr(dataset, "get_item", None)
        if callable(get_item_fn):
            sample = get_item_fn(idx)
            sample = self._attach_meta(sample, ds_idx)
            return sample
        raise AttributeError(f"dataset '{source_id}' does not implement get_item")

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch for deterministic sampling.

        Args:
            epoch: Current epoch number.
        """
        if self._resume_epoch_unknown:
            if not self._just_resumed:
                raise ValueError("a legacy multi-source checkpoint needs its epoch before sampling")
            # The caller supplies the epoch missing from a legacy snapshot.
            self._resume_epoch_unknown = False
        elif epoch != self._epoch:
            self._sampling_initialized = False
            self._just_resumed = False
            self._restored_epoch_pending = False
        self._epoch = epoch
        if get_worker_info() is None:
            self._shared_epoch.fill_(epoch)
        for index, dataset in enumerate(self._datasets):
            set_epoch_fn = getattr(dataset, "set_epoch", None)
            if callable(set_epoch_fn):
                source_epoch = epoch + self._reset_counts[index] if self._just_resumed else epoch
                set_epoch_fn(source_epoch)
        # StatefulDataLoader may restore the dataset only when its iterator is
        # constructed, after the trainer has supplied the current epoch.
        self._pending_epoch = epoch

    def prepare_resume_epoch(self, epoch: int) -> None:
        """Supply a legacy checkpoint's missing epoch without resetting any source."""
        self._pending_epoch = epoch
        if self._persistent_epoch is not None and get_worker_info() is None:
            self._persistent_epoch.fill_(epoch)

    def __iter__(self):
        """Iterate and yield samples from multiple sources.

        Yields:
            If ``output_index_for_resume`` is False, yields a sample.
            If ``output_index_for_resume`` is True, yields
            ``(sample, (source_id, output_index))``.
        """
        # StatefulDataLoader snapshots persistent workers immediately after
        # creating the new iterator, before requesting their first sample.
        # Prepare that worker's epoch before the startup snapshot is captured.
        prepared = self._persistent_epoch is not None and get_worker_info() is not None
        if prepared:
            self._prepare_iteration()
        return self._iterate(prepared)

    def _prepare_iteration(self):
        self._pending_epoch = None
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        if worker_info is not None:
            for ds in self._datasets:
                _detach_hf_epoch_for_worker(ds)
        if self._persistent_epoch is not None:
            epoch = int(self._shared_epoch.item())
            if self._just_resumed and self._epoch != epoch:
                raise ValueError("restored multi-source epoch differs from the loader epoch")
            if self._epoch != epoch:
                self.set_epoch(epoch)
            if not self._just_resumed:
                for dataset in self._datasets:
                    dataset.reset_for_epoch(epoch)
        elif worker_info is not None and not self._restored_epoch_pending:
            self._epoch = int(self._shared_epoch.item())
        self._restored_epoch_pending = False
        if not self._just_resumed:
            # Without upstream sharding every rank reads the same full upstream
            # streams and keeps every ``dp_size``-th draw, so all ranks must draw
            # the same source sequence; otherwise their per-source cursors drift
            # apart and the modulo split hands the same samples to several ranks.
            rank_seed = self.dp_rank if self._upstream_sharded else 0
            seed_seq = np.random.SeedSequence([self._seed, self._epoch, rank_seed, worker_id])
            current_seed = int(seed_seq.generate_state(1, dtype=np.uint32)[0])
            self._random_state = np.random.RandomState(current_seed)
            for idx, ds in enumerate(self._datasets):
                _clear_hf_starting_state_dict(ds)
                if getattr(ds, "supports_exact_epoch_restart", False) and callable(
                    getattr(ds, "reset_for_epoch", None)
                ):
                    ds.reset_for_epoch(self._epoch)
                elif worker_info is not None or self._reset_counts[idx] > 0:
                    set_epoch_fn = getattr(ds, "set_epoch", None)
                    if callable(set_epoch_fn):
                        set_epoch_fn(self._epoch)
            self._exhausted = [False for _ in range(self._ds_num)]
            self._reset_counts = [0 for _ in range(self._ds_num)]
            self._avg_len_sum = [0.0 for _ in range(self._ds_num)]
            self._avg_len_count = [0 for _ in range(self._ds_num)]
            self._global_sample_idx = 0
            self._sampling_initialized = True
        else:
            self._just_resumed = False
            for idx, ds in enumerate(self._datasets):
                if worker_info is not None or self._reset_counts[idx] > 0:
                    set_epoch_fn = getattr(ds, "set_epoch", None)
                    if callable(set_epoch_fn):
                        set_epoch_fn(self._epoch + self._reset_counts[idx])

        self._iters = [iter(ds) for ds in self._datasets]

    def _iterate(self, prepared):
        if not prepared:
            self._prepare_iteration()
        while True:
            ds_idx = self._random_state.choice(self._ds_num, p=self._runtime_weights())
            try:
                sample = self._next_sample(ds_idx)
            except StopIteration:
                return
            if sample is None:
                continue

            if self._output_index_for_resume:
                sample, output_index = sample[0], sample[1]

            token_len = self._sample_token_len_fn(sample)
            if token_len <= 0:
                continue
            if self._level == "token":
                self._avg_len_sum[ds_idx] += token_len
                self._avg_len_count[ds_idx] += 1
            self._global_sample_idx += 1
            if not self._upstream_sharded and self._global_sample_idx % self.dp_size != self.dp_rank:
                continue

            sample = self._attach_meta(sample, ds_idx)

            if self._output_index_for_resume:
                yield sample, (self._source_ids[ds_idx], output_index)
            else:
                yield sample

    def _runtime_weights(self) -> np.ndarray:
        """Compute the per-source sampling probabilities for the current runtime state.

        Returns:
            A probability vector of shape ``(num_sources,)`` that sums to 1.

        Raises:
            ValueError: If the weight sum is non-positive.
        """
        if self._level == "sample":
            weights = self._weights
        else:
            avg_lens = []
            for idx in range(self._ds_num):
                if self._avg_len_count[idx] > 0:
                    avg_lens.append(self._avg_len_sum[idx] / self._avg_len_count[idx])
                else:
                    avg_lens.append(1.0)
            weights = self._weights / np.asarray(avg_lens, dtype=np.float64)
        total = float(np.sum(weights))
        if total <= 0:
            raise ValueError("sum of weights must be positive")
        return weights / total

    def _next_sample(self, ds_idx: int) -> Any:
        """Fetch the next sample from a specific sub-dataset index.

        Args:
            ds_idx: Index of the sub-dataset to fetch from.

        Returns:
            The next sample from the chosen sub-dataset.

        Raises:
            StopIteration: When the dataset terminates under the configured stopping strategy.
        """
        while True:
            try:
                return next(self._iters[ds_idx])
            except StopIteration:
                if self._stopping_strategy == "first_exhausted":
                    raise
                if self._stopping_strategy == "all_exhausted":
                    self._exhausted[ds_idx] = True
                    if all(self._exhausted):
                        raise
                elif self._stopping_strategy == "never_exhausted":
                    self._exhausted[ds_idx] = True
                    if all(self._exhausted):
                        self._exhausted = [False for _ in range(self._ds_num)]
                logger.warning(
                    f"Data source #{ds_idx} (source_name: {self._source_names[ds_idx]}) is exhausted, reset and continue"
                )
                self._reset_counts[ds_idx] += 1
                _clear_hf_starting_state_dict(self._datasets[ds_idx])
                set_epoch_fn = getattr(self._datasets[ds_idx], "set_epoch", None)
                if callable(set_epoch_fn):
                    set_epoch_fn(self._epoch + self._reset_counts[ds_idx])
                self._iters[ds_idx] = iter(self._datasets[ds_idx])
                try:
                    return next(self._iters[ds_idx])
                except StopIteration as e:
                    raise RuntimeError(
                        f"Data source #{ds_idx} (source_name: {self._source_names[ds_idx]}) remains exhausted "
                        "immediately after reset"
                    ) from e

    def _attach_meta(self, sample: Any, ds_idx: int) -> Any:
        """Attach per-source metadata fields onto a sample.

        Adds:
            - ``ds_idx``: the integer source index
            - ``source_name``: optional display name if provided

        Args:
            sample: A sample or list of samples.
            ds_idx: Source index for this sample.

        Returns:
            The updated sample (mutated in place when possible).
        """
        source_name = self._source_names[ds_idx] if self._source_names is not None else None
        if isinstance(sample, list):
            for item in sample:
                if isinstance(item, dict):
                    item["ds_idx"] = ds_idx
                    if source_name is not None:
                        item["source_name"] = source_name
            return sample
        if isinstance(sample, dict):
            sample["ds_idx"] = ds_idx
            if source_name is not None:
                sample["source_name"] = source_name
        return sample

    def _default_sample_token_len(self, sample: Any) -> float:
        """Default heuristic to estimate token length of a sample.

        Args:
            sample: A single sample or a list of samples.

        Returns:
            Estimated token length as a float.
        """
        return float(get_length_fn(sample))

    def state_dict(self) -> dict:
        """Return a checkpointable state dict for this dataset."""
        dataset_states_by_id = {}
        for dataset, source_id in zip(self._datasets, self._source_ids):
            state_fn = getattr(dataset, "state_dict", None)
            getstate_fn = getattr(dataset, "__getstate__", None)
            if callable(state_fn):
                ds_state = state_fn()
            elif callable(getstate_fn):
                ds_state = getstate_fn()
            else:
                ds_state = None
            dataset_states_by_id[source_id] = ds_state
        avg_len_sum_by_id = {source_id: self._avg_len_sum[idx] for idx, source_id in enumerate(self._source_ids)}
        avg_len_count_by_id = {source_id: self._avg_len_count[idx] for idx, source_id in enumerate(self._source_ids)}
        # save _exhausted and _reset_counts state
        exhausted_by_id = {source_id: self._exhausted[idx] for idx, source_id in enumerate(self._source_ids)}
        reset_counts_by_id = {source_id: self._reset_counts[idx] for idx, source_id in enumerate(self._source_ids)}
        return {
            "version": 1,
            "topology": {
                "source_ids": list(self._source_ids),
                "source_names": list(self._source_names) if self._source_names is not None else None,
                "fingerprint": self._fingerprint,
                "weights": self._weights.tolist(),
                "level": self._level,
                "stopping_strategy": self._stopping_strategy,
                "seed": self._seed,
                "dp_rank": self.dp_rank,
                "dp_size": self.dp_size,
                "upstream_sharded": self._upstream_sharded,
                "worker_geometry": _ReplayableHFStream._worker_geometry(),
            },
            "runtime": {
                **({} if self._resume_epoch_unknown else {"epoch": self._epoch}),
                "sampling_initialized": self._sampling_initialized,
                "random_state": self._random_state.get_state(),
                "avg_len_sum": avg_len_sum_by_id,
                "avg_len_count": avg_len_count_by_id,
                "exhausted": exhausted_by_id,
                "reset_counts": reset_counts_by_id,
                "global_sample_idx": self._global_sample_idx,
                "dataset_states": dataset_states_by_id,
            },
        }

    def validate_exact_resume_state(self, state: dict, worker_geometry=None) -> None:
        """Check sample-order provenance without changing any source state."""
        if not isinstance(state, dict) or "topology" not in state or "runtime" not in state:
            raise ValueError("state_dict missing required keys: topology/runtime")
        topology, runtime = state["topology"], state["runtime"]
        if not isinstance(topology, dict) or not isinstance(runtime, dict):
            raise ValueError("multi-source topology and runtime must be dicts")
        if not isinstance(runtime.get("dataset_states"), dict):
            raise ValueError("runtime.dataset_states must be a dict keyed by source_id")
        if type(runtime.get("sampling_initialized", True)) is not bool:
            raise ValueError("runtime.sampling_initialized must be a bool")
        try:
            rng = np.random.RandomState()
            rng.set_state(runtime["random_state"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("multi-source checkpoint has invalid sampling RNG state") from exc
        sample_index = runtime.get("global_sample_idx")
        if type(sample_index) is not int or sample_index < 0:
            raise ValueError("multi-source checkpoint has invalid global sample index")
        for key in ("avg_len_sum", "avg_len_count", "exhausted"):
            values = runtime.get(key)
            if not isinstance(values, dict) or set(values) != set(self._source_ids):
                raise ValueError(f"multi-source checkpoint has invalid {key}")
            for value in values.values():
                if key == "avg_len_sum" and (
                    isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.integer, np.floating))
                    or not math.isfinite(value)
                    or value < 0
                    or float(value) != value
                ):
                    raise ValueError("multi-source checkpoint has invalid avg_len_sum")
                if key == "avg_len_count" and (type(value) is not int or value < 0):
                    raise ValueError("multi-source checkpoint has invalid avg_len_count")
                if key == "exhausted" and type(value) is not bool:
                    raise ValueError("multi-source checkpoint has invalid exhausted flags")
        if state.get("version") != 1:
            raise ValueError("multi-source checkpoint lacks exact topology provenance")
        geometry = _ReplayableHFStream._worker_geometry() if worker_geometry is None else worker_geometry
        expected = {
            "source_ids": self._source_ids,
            "source_names": self._source_names,
            "fingerprint": self._fingerprint,
            "weights": self._weights.tolist(),
            "level": self._level,
            "stopping_strategy": self._stopping_strategy,
            "seed": self._seed,
            "dp_rank": self.dp_rank,
            "dp_size": self.dp_size,
            "upstream_sharded": self._upstream_sharded,
            "worker_geometry": geometry,
        }
        for key, value in expected.items():
            saved = topology.get(key)
            if key == "worker_geometry" and saved is not None:
                saved = tuple(saved)
            if saved != value:
                raise ValueError(f"multi-source checkpoint topology differs: {key}")
        if "sampling_initialized" not in runtime and not runtime.get("global_sample_idx", 0):
            raise ValueError("legacy multi-source checkpoint cannot prove sampling was initialized")
        saved_epoch = runtime.get("epoch")
        if saved_epoch is not None and self._pending_epoch is not None and saved_epoch != self._pending_epoch:
            raise ValueError("multi-source checkpoint epoch differs from the requested resume epoch")
        reset_counts = runtime.get("reset_counts", dict.fromkeys(self._source_ids, 0))
        if (
            not isinstance(reset_counts, dict)
            or set(reset_counts) != set(self._source_ids)
            or any(type(count) is not int or count < 0 for count in reset_counts.values())
        ):
            raise ValueError("multi-source checkpoint has invalid reset counts")
        logical_epoch = saved_epoch if saved_epoch is not None else self._pending_epoch
        states = runtime["dataset_states"]
        for source_id, dataset in zip(self._source_ids, self._datasets):
            source_epoch = None if logical_epoch is None else logical_epoch + reset_counts[source_id]
            source_state = states.get(source_id)
            if source_state is None or not callable(getattr(dataset, "load_state_dict", None)):
                raise ValueError(f"multi-source checkpoint cannot restore source {source_id!r}")
            if isinstance(dataset, IterativeDataset):
                dataset.validate_state_dict(
                    source_state,
                    worker_geometry=geometry,
                    epoch=source_epoch,
                )
                inner = source_state.get("dataset")
                if (
                    runtime.get("sampling_initialized") is False
                    and isinstance(dataset._data, _ReplayableHFStream)
                    and inner["yielded"] > 0
                ):
                    raise ValueError("uninitialized multi-source checkpoint has a consumed HF source")
            else:
                validate = getattr(dataset, "validate_exact_resume_state", None)
                if not callable(validate):
                    raise ValueError(f"multi-source source {source_id!r} lacks exact resume validation")
                validate(
                    source_state,
                    worker_geometry=geometry,
                    epoch=source_epoch,
                )
        if not isinstance(self._fingerprint, str) or not self._fingerprint:
            raise ValueError("exact multi-source resume requires a source fingerprint")

    def load_state_dict(
        self,
        state: dict,
        reconcile_policy: Literal["strict", "allow_add", "allow_add_remove", "warn_only"] = "strict",
    ) -> None:
        """Restore state from a previous ``state_dict()``.

        Args:
            state: State dict previously produced by ``state_dict()``.
            reconcile_policy: Policy for handling source-id changes:
                - ``strict``: require provenance for exact same-layout recovery.
                - ``allow_add``: allow new sources but error on removed ones.
                - ``allow_add_remove``: allow both add and remove.
                - ``warn_only``: allow changes and log a warning.
                Non-strict policies are explicit migrations and do not claim
                the same subsequent sample order.

        Raises:
            ValueError: If required state fields are missing or incompatible.
        """
        if "topology" not in state or "runtime" not in state:
            raise ValueError("state_dict missing required keys: topology/runtime")
        runtime = state["runtime"]
        topology = state["topology"]
        initialized = runtime.get("sampling_initialized", True)
        if type(initialized) is not bool:
            raise ValueError("runtime.sampling_initialized must be a bool")
        if "source_ids" not in topology:
            raise ValueError("state_dict missing topology.source_ids")
        saved_source_ids = topology["source_ids"]
        if not isinstance(runtime.get("avg_len_sum"), dict) or not isinstance(runtime.get("avg_len_count"), dict):
            raise ValueError("runtime.avg_len_sum and runtime.avg_len_count must be dicts keyed by source_id")
        if not isinstance(runtime.get("dataset_states"), dict):
            raise ValueError("runtime.dataset_states must be a dict keyed by source_id")
        if reconcile_policy == "strict":
            self.validate_exact_resume_state(state)
        added = []
        removed = []
        if saved_source_ids is not None:
            saved_set = set(saved_source_ids)
            added = [source_id for source_id in self._source_ids if source_id not in saved_set]
            removed = [source_id for source_id in saved_source_ids if source_id not in set(self._source_ids)]
            if added or removed:
                if reconcile_policy == "strict":
                    raise ValueError(
                        f"source_ids mismatch: added={added} removed={removed} with policy={reconcile_policy}"
                    )
                if reconcile_policy == "allow_add" and removed:
                    raise ValueError(
                        f"source_ids removed not allowed: removed={removed} with policy={reconcile_policy}"
                    )
                if reconcile_policy == "warn_only":
                    logger.warning(
                        f"source_ids changed: added={added} removed={removed} with policy={reconcile_policy}"
                    )
        random_state = runtime["random_state"]
        self._random_state.set_state(random_state)
        avg_len_sum = runtime["avg_len_sum"]
        avg_len_count = runtime["avg_len_count"]
        if not isinstance(avg_len_sum, dict) or not isinstance(avg_len_count, dict):
            raise ValueError("runtime.avg_len_sum and runtime.avg_len_count must be dicts keyed by source_id")
        self._avg_len_sum = [float(avg_len_sum.get(source_id, 0.0)) for source_id in self._source_ids]
        self._avg_len_count = [int(avg_len_count.get(source_id, 0)) for source_id in self._source_ids]
        self._global_sample_idx = runtime.get("global_sample_idx", 0)
        dataset_states = runtime["dataset_states"]
        if not isinstance(dataset_states, dict):
            raise ValueError("runtime.dataset_states must be a dict keyed by source_id")
        dataset_states_by_id = dataset_states
        for dataset, source_id in zip(self._datasets, self._source_ids):
            ds_state = dataset_states_by_id.get(source_id)
            if ds_state is None:
                continue
            load_state_fn = getattr(dataset, "load_state_dict", None)
            if callable(load_state_fn):
                load_state_fn(ds_state)

        # Ensure _exhausted and _reset_counts are re-initialized for the current source count
        # This is important when sources are added/removed during checkpoint resume
        if "exhausted" in runtime and isinstance(runtime["exhausted"], dict):
            exhausted_dict = runtime["exhausted"]
            self._exhausted = [bool(exhausted_dict.get(source_id, False)) for source_id in self._source_ids]
        else:
            self._exhausted = [False for _ in range(self._ds_num)]
        if "reset_counts" in runtime and isinstance(runtime["reset_counts"], dict):
            reset_counts_dict = runtime["reset_counts"]
            self._reset_counts = [int(reset_counts_dict.get(source_id, 0)) for source_id in self._source_ids]
        else:
            self._reset_counts = [0 for _ in range(self._ds_num)]

        epoch_supplied = self._pending_epoch is not None
        fallback_epoch = self._pending_epoch if epoch_supplied else self._epoch
        self._epoch = runtime.get("epoch", fallback_epoch)
        self._sampling_initialized = initialized
        self._just_resumed = initialized
        self._restored_epoch_pending = True
        self._resume_epoch_unknown = "epoch" not in runtime and not epoch_supplied
        self._pending_epoch = None


class _MapStyleSamplerWrapper(IterableDataset):
    """Internal wrapper that re-creates the sampler for a map-style dataset.

    This is *not* a general-purpose dataset and is not meant to be used directly.
    It exists only for one internal path: ``DynamicBatchingSizeDataset``
    (``dyn_bsz_runtime="worker"``) accepts iterable upstreams only, so a map-style
    dataset gets wrapped into an ``IterableDataset`` *before* the sampler decision in
    ``build_native_dataloader`` and silently loses the ``StatefulDistributedSampler``
    that would otherwise shard it. This wrapper puts that sampler back, inline, on top
    of the map-style dataset:

    1. Rank split: indices are deterministically shuffled with ``seed + epoch`` and
       partitioned across ``num_replicas`` with the exact same padding and
       strided-slice scheme as ``torch.utils.data.DistributedSampler``.
    2. Worker split: inside each DataLoader worker, the rank's indices are further
       strided-sliced by ``worker_id`` so that workers read disjoint samples with
       balanced counts (difference <= 1).
    3. Resume: the number of yielded samples is tracked per worker and exposed via
       ``state_dict()`` / ``load_state_dict()``, composing with ``StatefulDataLoader``
       per-worker snapshots (the same ``num_workers`` must be used on resume). On
       resume the iterator skips the already-consumed prefix of the same
       deterministic permutation.

    It also implements the ``get_item()`` / ``output_index_for_resume`` protocol
    required by ``DynamicBatchingSizeDataset(save_by_idx=True)``: yielded resume
    indices are *global* dataset indices, so buffered samples are refetched in O(1)
    on resume, independent of epoch or permutation.

    Note:
        With ``save_by_idx=True``, ``dataset[idx]`` must be deterministic: resume
        rebuilds the buffer by re-fetching saved indices, so the same index must
        yield the same sample(s). A transform expanding one index into a ``list`` is
        fine (``DynamicBatchingSizeDataset`` tracks the sub-index), as long as that
        expansion is reproducible.

    Attributes:
        dataset: The underlying map-style dataset (must support ``len()`` and
            integer indexing).
        num_replicas: Number of data-parallel ranks.
        rank: This process's data-parallel rank.
        shuffle: Whether to shuffle indices with ``seed + epoch`` each epoch.
        seed: Base random seed shared by all ranks.
    """

    def __init__(
        self,
        dataset: "Dataset",
        num_replicas: int = 1,
        rank: int = 0,
        shuffle: bool = True,
        seed: int = 0,
    ) -> None:
        if num_replicas <= 0:
            raise ValueError(f"num_replicas must be positive, got {num_replicas}")
        if rank < 0 or rank >= num_replicas:
            raise ValueError(f"Invalid rank {rank}, rank should be in the interval [0, {num_replicas - 1}]")
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._dataset_size = len(self.dataset)
        # Set by DynamicBatchingSizeDataset.save_by_idx; when True, yield (sample, global_idx).
        self.output_index_for_resume = False

        self.num_samples = math.ceil(self._dataset_size / self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas

        self._yielded = 0
        # When resumed from a checkpoint, __iter__ keeps the restored _yielded instead of
        # resetting it to 0, mirroring DynamicBatchingSizeDataset's resume handling.
        self._just_resumed = False

    def __len__(self) -> int:
        """Number of samples assigned to this rank (across all of its workers)."""
        return self.num_samples

    def _rank_indices(self) -> torch.Tensor:
        """Compute this rank's global indices, mirroring ``DistributedSampler.__iter__``."""
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(self._dataset_size, generator=g)
        else:
            indices = torch.arange(self._dataset_size)

        # Pad by wrapping around so every rank gets the same number of samples.
        padding_size = self.total_size - len(indices)
        if padding_size > 0:
            if padding_size <= len(indices):
                padding = indices[:padding_size]
            else:
                padding = indices.repeat(math.ceil(padding_size / len(indices)))[:padding_size]
            indices = torch.cat((indices, padding))
        assert len(indices) == self.total_size

        return indices[self.rank : self.total_size : self.num_replicas]

    def __iter__(self):
        if not self._just_resumed:
            self._yielded = 0
        else:
            self._just_resumed = False
            if hasattr(self.dataset, "_just_resumed"):
                self.dataset._just_resumed = False

        return self._iter()

    def _iter(self):
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1
        # Strided worker split keeps per-worker counts balanced (difference <= 1).
        indices = self._rank_indices()[worker_id::num_workers].tolist()
        if self._yielded > len(indices):
            raise RuntimeError(
                f"Restored yielded count {self._yielded} exceeds this worker's {len(indices)} assigned samples."
            )

        for idx in indices[self._yielded :]:
            self._yielded += 1
            sample = self.dataset[idx]
            if self.output_index_for_resume:
                yield sample, int(idx)
            else:
                yield sample

    def get_item(self, idx: int):
        """Refetch a sample by global dataset index (used by ``save_by_idx`` resume)."""
        return self.dataset[idx]

    def _sampler_fingerprint(self) -> Dict[str, Any]:
        return {
            "num_replicas": self.num_replicas,
            "seed": self.seed,
            "dataset_size": self._dataset_size,
            "shuffle": self.shuffle,
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "yielded": self._yielded,
            **self._sampler_fingerprint(),
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        missing_keys = self._sampler_fingerprint().keys() - state_dict.keys()
        if missing_keys:
            raise RuntimeError(
                f"Cannot restore _MapStyleSamplerWrapper: checkpoint is missing sampler fingerprint fields "
                f"{sorted(missing_keys)}."
            )

        mismatches = []
        for key, current_value in self._sampler_fingerprint().items():
            checkpoint_value = state_dict[key]
            if checkpoint_value != current_value:
                mismatches.append(f"{key}: checkpoint={checkpoint_value!r}, current={current_value!r}")
        if mismatches:
            raise RuntimeError(
                f"Cannot restore _MapStyleSamplerWrapper with a different sampler setup: {'; '.join(mismatches)}"
            )

        self.epoch = state_dict["epoch"]
        self._yielded = state_dict["yielded"]
        self._just_resumed = True

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        if hasattr(self.dataset, "set_epoch") and callable(self.dataset.set_epoch):
            self.dataset.set_epoch(epoch)


class DynamicBatchingSizeDataset(IterableDataset):
    """Dynamic batching dataset that yields micro batches based on token count.

    Unlike ``DynamicBatchSizeDataLoader``, which constructs micro batches in the
    main process after fetching from a plain DataLoader, ``DynamicBatchingSizeDataset``
    performs batching inside each DataLoader worker process.
    It is also compatible with ``StatefulDataLoader``'s per-worker ``state_dict()`` /
    ``load_state_dict()`` mechanism, enabling exact checkpoint / resume for dynamic-batching workloads.

    Internally each worker maintains a sample buffer.  A micro batch is emitted once
    the buffer holds at least ``ready_for_micro_batch_threshold`` samples **and** their
    combined token count reaches ``micro_batch_seq_length``.  When the upstream dataset
    is exhausted, remaining buffer contents are drained and emitted as final batches
    regardless of the threshold.

    Attributes:
        dataset: The upstream iterable dataset to read samples from.
        ready_for_micro_batch_threshold: Minimum number of samples that must be in the
            buffer before a microbatch can be formed.
        micro_batch_seq_length: Target total token count per micro batch (soft upper
            bound; may be exceeded by a single overlong sample when
            ``force_generate_long_sequence`` is True).
        get_length_fn: Function that returns the token count of a single sample.
        save_by_idx: Whether to checkpoint the buffer as sample indices (smaller checkpoint size)
            rather than full sample tensors.
        force_generate_long_sequence: If True, a sample whose length alone exceeds
            ``micro_batch_seq_length`` is emitted as a single-sample batch instead of
            being silently discarded. This is not supported yet.
    """

    def __init__(
        self,
        dataset: IterableDataset,
        micro_batch_seq_length: int,
        ready_for_micro_batch_threshold: int,
        dynamic_batching_collate_fn: Callable,
        save_by_idx: bool = True,
        get_length_fn: Optional[Callable] = get_length_fn,
        physical_token_cap: Optional[int] = None,
        get_physical_length_fn: Optional[Callable] = get_length_fn,
        force_generate_long_sequence: bool = False,
    ) -> None:
        """Initialize the DynamicBatchingSizeDataset.

        Args:
            dataset: The underlying iterable dataset to batch from.
            micro_batch_seq_length: Target total token count per micro batch.
            ready_for_micro_batch_threshold: Minimum number of samples required in
                buffer before attempting to create a batch.
            save_by_idx: If True, saves sample indices for checkpoint resumption.
                Requires dataset to have get_item method and output_index_for_resume attribute.
            get_length_fn: Function to compute the length (token count) of a sample.
                Defaults to len.
            force_generate_long_sequence: If True, a sample whose length alone exceeds
                ``micro_batch_seq_length`` is emitted as a single-sample batch instead of
                being silently discarded. This is not supported yet.

        Resume flow when ``save_by_idx=True``::

            Runtime path
            ------------
            DynamicBatchingSizeDataset
            +- sets dataset.output_index_for_resume = True
            +- reads from dataset.__iter__()
            |  `- WeightedMultiSourceDataset.__iter__()
            |     +- reads from source dataset 'zh'.__iter__()
            |     +- gets inner_index = 17 from source dataset 'zh'
            |     +- sample comes from source_dataset['zh'].get_item(17)
            |     |  `- [
            |     |      {'input_ids': [11, 22], 'attention_mask': [1, 1]},
            |     |      {'input_ids': [33], 'attention_mask': [1]},
            |     |     ]
            |     `- yields ([...], ('zh', 17))
            `- keeps
               +- runtime buffer: [
               |     ({'input_ids': [11, 22], 'attention_mask': [1, 1]}, 2),
               |     ({'input_ids': [33], 'attention_mask': [1]}, 1),
               |  ]
               `- checkpoint buffer: [(('zh', 17), 0), (('zh', 17), 1)]

            Resume path
            -----------
            checkpoint['buffer']
            `- [(('zh', 17), 0), (('zh', 17), 1)]
               `- load_state_dict()
                  +- WeightedMultiSourceDataset.get_item(('zh', 17))
                  |  +- 'zh' -> select source dataset 'zh'
                  |  `- 17 -> source_dataset['zh'].get_item(17)
                  `- select sample_idx=1 from the returned list

        Raises:
            ValueError: If ``save_by_idx`` is True but ``dataset`` does not expose the
                ``get_item()`` method and ``output_index_for_resume`` attribute required to
                reconstruct the buffer from indices on resume.
        """
        if not isinstance(dataset, IterableDataset):
            raise TypeError(
                f"DynamicBatchingSizeDataset does not support Mapping style datasets now, the dataset's type must be IterableDataset, got {type(dataset).__name__}"
            )
        self.dataset = dataset
        self.dynamic_batching_collate_fn = dynamic_batching_collate_fn
        self.ready_for_micro_batch_threshold = ready_for_micro_batch_threshold
        self.micro_batch_seq_length = micro_batch_seq_length
        self.get_length_fn = get_length_fn
        self.physical_token_cap = physical_token_cap
        self.get_physical_length_fn = get_physical_length_fn

        self.save_by_idx = save_by_idx

        if force_generate_long_sequence:
            raise ValueError("force_generate_long_sequence is not supported yet.")
        self.force_generate_long_sequence = force_generate_long_sequence

        self._buffer = []
        self._buffer_of_output_index = []
        self._buffer_token_count = 0
        self._buffer_physical_token_count = 0

        self._just_resumed = False  # Flag to indicate if the dataset has just been resumed from a checkpoint, used to skip buffer checks on the first iteration after resume.

    @property
    def save_by_idx(self) -> bool:
        return self._save_by_idx

    @save_by_idx.setter
    def save_by_idx(self, value: bool) -> None:
        if value and not _supports_output_index_for_resume(self.dataset):
            raise ValueError(
                "save_by_idx is True, but dataset does not have get_item method or output_index_for_resume attribute to resume samples in buffers based on idx"
            )
        self._save_by_idx = value
        if hasattr(self.dataset, "output_index_for_resume"):
            self.dataset.output_index_for_resume = value

    def __iter__(self):
        """
        Iterate over the dataset and yield dynamically batched micro batches.

        Buffers samples from the underlying dataset and yields micro batches when
        the buffer contains enough samples and tokens. Each yielded batch is collated
        using the dynamic_batching_collate_fn.
        """
        if not self._just_resumed:
            # Clear buffer state on new iteration unless we just resumed from a checkpoint,
            # in which case we want to keep the buffer contents.
            self._buffer = []
            self._buffer_of_output_index = []
            self._buffer_token_count = 0
            self._buffer_physical_token_count = 0
            if hasattr(self.dataset, "_just_resumed"):
                self.dataset._just_resumed = False
        else:
            self._just_resumed = False

        self._data_iter = iter(self.dataset)
        return self._iter()

    def _iter(self):
        while True:
            try:
                effective_ready = (
                    len(self._buffer) >= self.ready_for_micro_batch_threshold
                    and self._buffer_token_count >= self.micro_batch_seq_length
                )
                physical_ready = (
                    len(self._buffer) >= self.ready_for_micro_batch_threshold
                    and self.physical_token_cap is not None
                    and self._buffer_physical_token_count >= self.physical_token_cap
                )
                if effective_ready or physical_ready:
                    micro_batch = self._get_micro_batch()
                    micro_batch = self.dynamic_batching_collate_fn(micro_batch)
                    if micro_batch is not None:
                        yield micro_batch
                    else:
                        logger.warning("dynamic_batching_collate_fn returned None, skip this micro_batch")

                item = next(self._data_iter)
                if self.save_by_idx:
                    item, output_index = item
                else:
                    output_index = None

                samples_to_add = item if isinstance(item, list) else [item]
                for sample_idx, sample in enumerate(samples_to_add):
                    length = self.get_length_fn(sample)
                    physical_length = (
                        self.get_physical_length_fn(sample) if self.get_physical_length_fn is not None else length
                    )
                    if length > self.micro_batch_seq_length and not self.force_generate_long_sequence:
                        # TODO: record the count of discarded long examples for monitoring
                        logger.warning(
                            f"Sample length {length} exceeds micro batch seq length {self.micro_batch_seq_length}, skipping. If you want to force generate a micro batch with this sample, enable force_generate_long_sequence."
                        )
                        continue
                    self._buffer.append((sample, length, physical_length))
                    if self.save_by_idx:
                        # Save one output-index entry per buffered sample.
                        # An upstream dataset may yield ``list[dict]`` in one
                        # iteration, and ``sample_idx`` selects the buffered
                        # sample within that list during resume.
                        self._buffer_of_output_index.append((output_index, sample_idx))
                    self._buffer_token_count += length
                    self._buffer_physical_token_count += physical_length

            except Exception as e:
                if isinstance(e, StopIteration):
                    while len(self._buffer) > 0:
                        micro_batch = self._get_micro_batch()
                        micro_batch = self.dynamic_batching_collate_fn(micro_batch)
                        if micro_batch is not None:
                            yield micro_batch
                        else:
                            logger.warning("dynamic_batching_collate_fn returned None, skip this micro_batch")
                    return
                else:
                    logger.error(f"DynamicBatchDataset iter data exception: {e} \n{traceback.format_exc()}")
                    raise

    def _get_micro_batch(self):
        """Construct a micro batch from buffered samples using a greedy first-fit strategy.

        Iterates the buffer in order and greedily adds each sample whose length fits
        within the remaining token budget (``micro_batch_seq_length - seq_length``).
        Samples that do not fit are left in the buffer for subsequent batches.

        Special case: when the buffer's first sample alone exceeds
        ``micro_batch_seq_length`` and ``force_generate_long_sequence`` is True, that
        sample is taken unconditionally (``seq_length == 0`` guard) so that the dataset
        never stalls on an overlong sequence.

        Returns:
            list: Non-empty list of samples forming the micro batch.

        Raises:
            AssertionError: If no sample could be selected (should never happen under
                normal operation).
        """
        micro_batch = []
        seq_length = 0
        physical_seq_length = 0
        indices_to_remove_from_buffer = []

        for idx, item in enumerate(self._buffer):
            sample, length = item[0], item[1]
            physical_length = item[2] if len(item) > 2 else length

            if length + seq_length > self.micro_batch_seq_length:
                if micro_batch:
                    continue
                elif not self.force_generate_long_sequence:
                    # Usually it is impossible to reach this branch because too long samples would not be added to the buffer if force_generate_long_sequence is False.
                    continue

            if self.physical_token_cap is not None and physical_length + physical_seq_length > self.physical_token_cap:
                if micro_batch:
                    continue
                logger.warning(
                    f"Sample physical length {physical_length} exceeds physical token cap {self.physical_token_cap}; emitting it alone."
                )

            micro_batch.append(sample)
            seq_length += length
            physical_seq_length += physical_length
            self._buffer_token_count -= length
            self._buffer_physical_token_count -= physical_length
            indices_to_remove_from_buffer.append(idx)

            if seq_length >= self.micro_batch_seq_length:
                break

        # Remove selected items from buffer (iterate backwards to maintain indices)
        for idx in reversed(indices_to_remove_from_buffer):
            del self._buffer[idx]
            if self.save_by_idx:
                del self._buffer_of_output_index[idx]

        assert len(micro_batch) > 0
        return micro_batch

    def state_dict(self):
        """Get the state dictionary for checkpointing.

        Saves the current buffer state and token count. If save_by_idx is True,
        only saves sample indices; otherwise saves the full buffer contents.
        Also saves the upstream dataset state if available.

        Returns:
            dict: State dictionary containing:
                - save_by_idx: Whether indices are saved instead of samples.
                - buffer_token_count: Total token count in the buffer.
                - buffer: Buffered samples or their indices.
                - dynamic_batch_upstream_dataset_state: Upstream dataset state (if available).
        """
        state = {
            "save_by_idx": self.save_by_idx,
            # Make sure we store an integer instead of any tensor
            "buffer_token_count": int(self._buffer_token_count),
            "buffer_physical_token_count": int(self._buffer_physical_token_count),
        }

        # the state_dict might be called frequently with StatefulDataloaders(see more details of snapshot_every_n_steps)
        # so we try to not include extra calculations here.
        if self.save_by_idx:
            state["buffer"] = copy.deepcopy(self._buffer_of_output_index)
        else:
            # deepcopy buffer so that it can be transfered through multiple processes
            state["buffer"] = copy.deepcopy(self._buffer)

        if hasattr(self.dataset, "state_dict"):
            state["dynamic_batch_upstream_dataset_state"] = self.dataset.state_dict()

        return state

    def load_state_dict(self, state_dict):
        """Load state from a checkpoint.

        Restores the buffer and token count from a saved state. Handles both
        index-based and full-sample buffer restoration based on the saved state.
        Also restores the upstream dataset state if available.

        Args:
            state_dict: State dictionary from a previous checkpoint, containing:
                - save_by_idx: Whether the saved buffer contains indices.
                - buffer: Saved buffer (samples or indices).
                - buffer_token_count: Saved token count.
                - dynamic_batch_upstream_dataset_state: Upstream dataset state (optional).

        Raises:
            AssertionError: If the restored ``buffer_token_count`` does not match the
                sum of token lengths recomputed from the reconstructed buffer.
            ValueError: If ``save_by_idx`` is True on the current instance but the
                checkpoint buffer holds some full samples instead of indices (incompatible
                checkpoint format).
        """
        # prev_save_by_idx does not have to be equal to self.save_by_idx, however, we still need to resume the buffer according to it.
        prev_save_by_idx = state_dict["save_by_idx"]
        if prev_save_by_idx:
            self._buffer = []
            self._buffer_of_output_index = []
            cached_output_index = None
            cached_restored_samples = None
            for output_index_entry in state_dict["buffer"]:
                # Each checkpoint entry points to exactly one buffered sample:
                # ``output_index`` identifies the upstream item and ``sample_idx``
                # selects one sample after flattening a possible ``list[dict]``.
                output_index, sample_idx = output_index_entry
                if output_index != cached_output_index:
                    restored_item = self.dataset.get_item(output_index)
                    cached_restored_samples = restored_item if isinstance(restored_item, list) else [restored_item]
                    cached_output_index = output_index
                restored_sample = cached_restored_samples[sample_idx]
                length = self.get_length_fn(restored_sample)
                physical_length = (
                    self.get_physical_length_fn(restored_sample) if self.get_physical_length_fn is not None else length
                )
                self._buffer.append((restored_sample, length, physical_length))
                if self.save_by_idx:
                    self._buffer_of_output_index.append(output_index_entry)
                self._buffer_token_count += length
                self._buffer_physical_token_count += physical_length
        else:
            self._buffer = [
                item
                if len(item) > 2
                else (
                    item[0],
                    item[1],
                    self.get_physical_length_fn(item[0]) if self.get_physical_length_fn is not None else item[1],
                )
                for item in state_dict["buffer"]
            ]
            if self.save_by_idx and len(self._buffer) > 0:
                raise ValueError("save_by_idx is True, but previous buffer contains valid samples instead of indices")
            self._buffer_of_output_index = []

        self._buffer_token_count = state_dict["buffer_token_count"]
        self._buffer_physical_token_count = state_dict.get(
            "buffer_physical_token_count", sum(item[2] if len(item) > 2 else item[1] for item in self._buffer)
        )
        # Verify buffer_token_count matches the sum of token lengths
        assert self._buffer_token_count == sum([item[1] for item in self._buffer]), (
            "buffer_token_count does not match the sum of token lengths in buffer"
        )
        assert self._buffer_token_count == sum(self.get_length_fn(item[0]) for item in self._buffer), (
            "buffer_token_count does not match the sum of lengths computed from samples in buffer"
        )
        assert self._buffer_physical_token_count == sum(
            item[2] if len(item) > 2 else item[1] for item in self._buffer
        ), "buffer_physical_token_count does not match the sum of physical lengths in buffer"

        if "dynamic_batch_upstream_dataset_state" in state_dict:
            self.dataset.load_state_dict(state_dict["dynamic_batch_upstream_dataset_state"])

        self._just_resumed = True

    def prepare_resume_epoch(self, epoch: int) -> None:
        prepare = getattr(self.dataset, "prepare_resume_epoch", None)
        if callable(prepare):
            prepare(epoch)

    def set_epoch(self, epoch: int):
        """Set the epoch for the upstream dataset.

        Passes the epoch to the upstream dataset if it supports set_epoch.
        Has no direct effect on dynamic batching itself.

        Args:
            epoch: The epoch number to set.
        """
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)


# HuggingFace `load_dataset` loader names. `jsonl` is loaded as `json`.
# Single source of truth: the supported-extension set derives from the loader map.
_HF_LOADER_BY_EXT = {
    "parquet": "parquet",
    "jsonl": "json",
    "json": "json",
    "csv": "csv",
    "arrow": "arrow",
}
_DATA_FILE_EXTENSIONS = tuple(_HF_LOADER_BY_EXT)

# HuggingFace `datasets` metadata files that can sit next to the data shards. They carry a
# supported extension (json), so a scan would otherwise collect them as data and trip the
# mixed-types check. `metadata.jsonl` is the imagefolder-style manifest: its rows describe
# the other files in the folder, so it is not a shard either -- list it in `train_path`
# explicitly to train on it. `dataset_dict.json` stays out, because skipping it would load
# every split's shards at once; the mixed-types check keeps rejecting such roots instead.
_AUXILIARY_DATA_FILES = frozenset({"dataset_infos.json", "dataset_info.json", "state.json", "metadata.jsonl"})
_AUXILIARY_DATA_SUFFIX = ", ".join(sorted(_AUXILIARY_DATA_FILES))


def _local_data_extension(path: str) -> str:
    return os.path.splitext(path)[-1][1:].lower()


def _scan_data_files(names: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Split sorted directory entry names into data files, auxiliary metadata, and ignored.

    A "data" name carries a supported extension and is not one of the HuggingFace
    metadata names, so the caller decides how to open it (local path or HDFS download).
    """
    data, auxiliary, ignored = [], [], []
    for filename in names:
        if filename in _AUXILIARY_DATA_FILES:
            auxiliary.append(filename)
        elif _local_data_extension(filename) not in _DATA_FILE_EXTENSIONS:
            ignored.append(filename)
        else:
            data.append(filename)
    return data, auxiliary, ignored


def _warn_skipped_files(root: str, ignored: list[str], auxiliary: list[str]) -> None:
    """Warn once per rank about the files a scan skipped.

    ``get_data_files`` runs on every rank before ``main_process_first()``, so these use
    ``warning_rank0``: one line per category, at most 10 names shown.
    """
    if ignored:
        shown = ", ".join(ignored[:10]) + (", ..." if len(ignored) > 10 else "")
        logger.warning_rank0(
            f"Ignored {len(ignored)} unsupported file(s) under {root} "
            f"(supported: {', '.join(_DATA_FILE_EXTENSIONS)}): {shown}"
        )
    if auxiliary:
        shown = ", ".join(sorted(auxiliary)[:10]) + (", ..." if len(auxiliary) > 10 else "")
        logger.warning_rank0(f"Ignored {len(auxiliary)} HuggingFace metadata file(s) under {root}: {shown}")


def _collect_local_data_files(root: str) -> tuple[list[str], list[str], list[str]]:
    """Recursively collect data paths under ``root`` plus the skipped and auxiliary names."""
    collected, ignored, auxiliary = [], [], []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
        data, found_auxiliary, found_ignored = _scan_data_files(
            [filename for filename in sorted(filenames) if not filename.startswith(".")]
        )
        collected.extend(os.path.join(dirpath, filename) for filename in data)
        auxiliary.extend(found_auxiliary)
        ignored.extend(found_ignored)
    return collected, ignored, auxiliary


def get_data_files(train_path):
    data_files = []
    ignored_files, auxiliary_files = [], []
    data_paths = train_path.split(",")
    for data_path in data_paths:
        if data_path.startswith("hdfs://"):
            if not isdir(data_path):
                raise FileNotFoundError(f"Dataset {data_path} not exists.")

            data, auxiliary, ignored = _scan_data_files(sorted(listdir(data_path)))
            auxiliary_files.extend(auxiliary)
            ignored_files.extend(ignored)
            from ..utils.helper import get_cache_dir

            data_files.extend(hf_hub_download(data_path, filename, cache_dir=get_cache_dir()) for filename in data)

        elif os.path.isdir(data_path):
            collected, ignored, auxiliary = _collect_local_data_files(data_path)
            data_files.extend(collected)
            ignored_files.extend(ignored)
            auxiliary_files.extend(auxiliary)
        elif os.path.isfile(data_path):
            if _local_data_extension(data_path) not in _DATA_FILE_EXTENSIONS:
                # An explicitly listed path is a user assertion (usually a typo): fail
                # loudly, naming the extension, instead of degrading to a warning.
                raise ValueError(f"{_local_data_extension(data_path)} files are not supported.")
            data_files.append(data_path)
        else:
            raise FileNotFoundError(f"Dataset {data_path} not exists.")

    _warn_skipped_files(train_path, ignored_files, auxiliary_files)
    if not data_files:
        raise FileNotFoundError(
            f"No supported data files ({', '.join(_DATA_FILE_EXTENSIONS)}) found under {train_path}."
            + (
                f" Only HuggingFace metadata files were found ({_AUXILIARY_DATA_SUFFIX}); point train_path "
                "at the directory that holds the shards."
                if auxiliary_files
                else ""
            )
        )

    loader_names = {_HF_LOADER_BY_EXT.get(_local_data_extension(path)) for path in data_files}
    if len(loader_names) != 1:
        raise ValueError(f"Mixed data file types under {train_path}: {sorted(loader_names)}")

    return data_files, loader_names.pop()


def _shard_iterable(dataset, dataset_repeat: bool, seed: int, split_by_node: bool):
    dp_rank, dp_size = 0, 1
    if split_by_node:
        parallel_state = get_parallel_state()
        dp_rank = parallel_state.dp_rank
        dp_size = parallel_state.dp_size
    return ShardedIterableDataset(dataset, dp_rank=dp_rank, dp_size=dp_size, repeat=dataset_repeat, seed=seed)


@DATASET_REGISTRY.register("mapping")
def build_mapping_dataset(
    train_path: str,
    transform: Optional[Callable] = None,
    namespace: Literal["train", "test"] = "train",
    seed: int = 42,
    source_name: Optional[str] = None,
    **kwargs,
) -> "Dataset":
    """
    Build mapping dataset.
    Args:
        train_path (str): data path
        transform (Optional[Callable]): transform function
        namespace (Literal["train", "test"]): dataset namespace
        seed (int): random seed
        source_name (Optional[str]): source name
    Returns:
        Dataset: mapping dataset
    """
    logger.info_rank0("Start building mapping dataset")
    data_files, file_extenstion = get_data_files(train_path)
    with main_process_first():
        dataset = load_dataset(file_extenstion, data_files=data_files, split=namespace)

    if transform:
        transform = partial(transform, source_name=source_name)
    return MappingDataset(data=dataset, transform=transform, seed=seed)


@DATASET_REGISTRY.register("iterable")
def build_iterable_dataset(
    train_path: str,
    transform: Optional[Callable] = None,
    namespace: Literal["train", "test"] = "train",
    seed: int = 42,
    source_name: Optional[str] = None,
    split_by_node: bool = True,
    shuffle: bool = True,
    dataset_repeat: bool = False,
    exact_stream_replay: bool = False,
    resume_input_contract: Optional[str] = None,
    resume_input_deterministic: bool = False,
    **kwargs,
) -> "IterableDataset":
    """
    Build iterative dataset.
    Args:
        train_path (str): data path
        transform (Optional[Callable]): transform function
        namespace (Literal["train", "test"]): dataset namespace
        seed (int): random seed
        source_name (Optional[str]): source name
        split_by_node (bool): shard the stream across DP ranks
        shuffle (bool): shuffle examples with a streaming buffer
        dataset_repeat (bool): if True, replay so training can reach max_steps; if False, one pass ends the epoch
    Returns:
        IterableDataset: iterative dataset
    """
    logger.info_rank0("Start building iterative dataset")
    data_files, file_extenstion = get_data_files(train_path)
    dataset = load_dataset(file_extenstion, data_files=data_files, split=namespace, streaming=True)
    shuffle_options = (seed, 10_000) if shuffle else None
    if shuffle_options is not None:
        dataset = dataset.shuffle(seed=shuffle_options[0], buffer_size=shuffle_options[1])
    file_source_manifest = (
        "veomni-hf-files-v1",
        hf_datasets_version,
        file_extenstion,
        tuple(os.path.abspath(name) for name in data_files),
        namespace,
        shuffle_options,
    )

    if dataset_repeat or split_by_node:
        dataset = _shard_iterable(dataset, bool(dataset_repeat), seed, split_by_node)

    if transform:
        transform = partial(transform, source_name=source_name)
    return IterativeDataset(
        dataset,
        transform=transform,
        exact_stream_replay=exact_stream_replay,
        resume_input_contract=resume_input_contract,
        resume_input_deterministic=resume_input_deterministic,
        _file_source_manifest=file_source_manifest,
    )


def _interleave_multisource(
    datasets: List["Dataset"],
    weights: List[float],
    seed: int,
    source_names: List[str],
):
    """Interleave per-source datasets, enriching schema-mismatch errors with the source names and a hint."""
    try:
        return interleave_datasets(datasets=datasets, probabilities=weights, seed=seed)
    except ValueError as e:
        # "can't be aligned" is the private datasets 2.20-2.21 message from
        # features._check_if_features_can_be_aligned (the version pyproject pins);
        # a future bump would silently degrade this to the bare upstream error.
        if "can't be aligned" not in str(e):
            raise
        raise ValueError(
            f"Failed to interleave multisource datasets ({', '.join(map(str, source_names))}): {e}\n"
            "Hint: `datasets.interleave_datasets` requires aligned schemas across sources. "
            "Normalize every source to the same schema (e.g. make `images`/`videos`/`audios` columns "
            "the same type -- path strings, embedded image entries, or binary columns, not a mix), or set "
            "`data.multisource_datasets_type: veomni_weighted_multisource` with "
            "`data.datasets_type: iterable`, which interleaves sources without schema alignment."
        ) from e


@DATASET_REGISTRY.register("interleave")
def build_interleave_dataset(
    train_path: str,
    datasets_type: str = "mapping",
    namespace: Literal["train", "test"] = "train",
    transform: Optional[Callable] = None,
    seed: int = 42,
    shuffle: bool = True,
    **kwargs,
):
    """
    Build interleave dataset.
    Args:
        train_path (str): data path
        datasets_type (str): datasets type
        namespace (Literal["train", "test"]): dataset namespace
        transform (Optional[Callable]): transform function
        seed (int): random seed
        shuffle (bool): shuffle each iterable source with a streaming buffer
    Returns:
        InterleavedIterableDataset: interleaved iterable dataset
        or
        InterleavedMappingDataset: interleaved mapping dataset
    """
    logger.info_rank0("Start building interleave dataset")
    multisource_config = parse_multisource_config(train_path)
    logger.info_rank0(f"multisource_config: {multisource_config}")
    sources = multisource_config["sources"]
    schedule = multisource_config["schedule"]
    source_names = multisource_config["names"]

    if len(schedule) > 1 or schedule[0]["schedule_type"] != "const":
        logger.info_rank0("Interleaved dataset only supports const schedule type.")

    weights = schedule[0]["weights"]

    datasets = []
    if datasets_type == "iterable":
        logger.info_rank0("Start building iterable multisource dataset")

        def add_ds_idx_to_iterable(dataset, ds_idx, source_name):
            def trans_example(example):
                return {**example, "ds_idx": ds_idx, "source_name": source_name}

            return dataset.map(trans_example)

        for idx, source in enumerate(sources):
            dataset = build_iterable_dataset(
                source, namespace=namespace, seed=seed, split_by_node=False, shuffle=shuffle, dataset_repeat=False
            )
            ds = dataset._data
            ds = add_ds_idx_to_iterable(ds, idx, source_names[idx])
            datasets.append(ds)

        interleave_dataset = _interleave_multisource(datasets, weights, seed, source_names)
        interleave_dataset = _shard_iterable(
            interleave_dataset, bool(kwargs.get("dataset_repeat", False)), seed, split_by_node=True
        )

        interleave_dataset = InterleavedIterableDataset(
            interleave_dataset,
            transform=transform,
        )
    elif datasets_type == "mapping":
        logger.info_rank0("Start building mapping multisource dataset")

        for idx, source in enumerate(sources):
            dataset = build_mapping_dataset(source, namespace=namespace)
            ds = dataset._data
            for col, values in (("ds_idx", [idx] * len(ds)), ("source_name", [source_names[idx]] * len(ds))):
                if col in ds.column_names:
                    ds = ds.remove_columns(col)
                ds = ds.add_column(col, values)
            datasets.append(ds)
        interleave_dataset = InterleavedMappingDataset(
            _interleave_multisource(datasets, weights, seed, source_names),
            transform=transform,
            seed=seed,
        )
    else:
        raise ValueError(f"Unsupported datasets_type: {datasets_type}")

    return interleave_dataset


@DATASET_REGISTRY.register("energon")
def build_energon_dataset(
    train_path: str,
    transform: Optional[Callable] = None,
    namespace: Literal["train", "test"] = "train",
    max_samples_per_sequence: Optional[int] = None,
    virtual_epoch_length: Optional[int] = 0,
    shuffle_buffer_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    **kwargs,
) -> "Dataset":
    """
    Build Megatron-Energon native dataset using the official get_train_dataset function.

    This is the recommended way to use Megatron-Energon datasets as it provides:
    - Automatic length calculation based on virtual_epoch_length
    - Built-in field mapping (txt -> text)
    - Professional streaming dataset support
    - Built-in error handling and performance optimizations

    Args:
        train_path (str): Path to the energon dataset directory
        transform (Optional[Callable]): Transform function to apply to samples
        namespace (Literal["train", "test"]): Dataset namespace (not used for energon)
        max_samples_per_sequence (Optional[int]): Maximum samples per sequence
        virtual_epoch_length (Optional[int]): Virtual epoch length for length calculation
        shuffle_buffer_size (Optional[int]): Shuffle buffer size
        num_workers (Optional[int]): Number of workers (if None, will be auto-detected)

    Returns:
        Dataset: Megatron-Energon native dataset
    """
    try:
        from megatron.energon import WorkerConfig, get_train_dataset
    except ImportError as e:
        raise ImportError(
            "Megatron-Energon is not installed. Please install it with: pip install megatron-energon"
        ) from e

    logger.info_rank0(f"Start building Megatron-Energon native dataset from {train_path}")
    # Get parallel state for distributed training
    parallel_state = get_parallel_state()

    # Auto-detect number of workers if not provided
    if num_workers is None:
        # Try to get from environment or use a reasonable default
        num_workers = int(os.environ.get("TORCH_DATA_WORKERS", "1"))

    # Create base WorkerConfig
    base_worker_config = WorkerConfig(
        rank=parallel_state.dp_rank, world_size=parallel_state.dp_size, num_workers=num_workers
    )

    # Wrap it with our compatible version
    worker_config = base_worker_config

    logger.info(f"Created WorkerConfig: rank={parallel_state.dp_rank}, world_size={parallel_state.dp_size}")

    if virtual_epoch_length is None:
        # Estimate based on data path - look for .nv-meta/info.json
        try:
            meta_path = os.path.join(train_path, ".nv-meta", "info.json")
            if os.path.exists(meta_path):
                import json

                with open(meta_path) as f:
                    info = json.load(f)
                    if "splits" in info and "train" in info["splits"]:
                        virtual_epoch_length = info["splits"]["train"].get("num_samples", 1000000)
                    else:
                        virtual_epoch_length = 0
        except Exception as e:
            logger.warning(f"Could not determine virtual_epoch_length from metadata: {e}")
        if virtual_epoch_length is None:
            virtual_epoch_length = 0  # Fallback
    logger.info(f"  - max_samples_per_sequence: {max_samples_per_sequence}")
    logger.info(f"  - virtual_epoch_length: {virtual_epoch_length}")
    logger.info(f"  - shuffle_buffer_size: {shuffle_buffer_size}")

    # Get the dataset using Megatron-Energon's official function
    dataset = get_train_dataset(
        path=train_path,
        split_part=namespace,
        worker_config=worker_config,
        batch_size=None,  # No batching at dataset level
        shuffle_buffer_size=shuffle_buffer_size,
        max_samples_per_sequence=max_samples_per_sequence,
        virtual_epoch_length=virtual_epoch_length,
        repeat=True,  # Always repeat for training
    )

    logger.info(f"Dataset type: {type(dataset)} Dataset length: {len(dataset)}")

    # Wrap in our EnergonDataset for Megatron-Energon specific functionality
    return EnergonDataset(dataset, transform)


@DATASET_REGISTRY.register("veomni_weighted_multisource")
def build_weighted_multisource_dataset(
    train_path: str,
    transform: Optional[Callable] = None,
    seed: int = 42,
    shuffle: bool = True,
    **kwargs: Any,
) -> IterableDataset:
    multisource_config = parse_multisource_config(train_path)
    schedule = multisource_config["schedule"]
    if len(schedule) != 1 or schedule[0].get("schedule_type") != "const":
        raise ValueError("simple_multisource only supports a single const schedule now")
    weights = schedule[0]["weights"]

    sources = multisource_config["sources"]
    source_names = multisource_config.get("names")
    source_ids = multisource_config.get(
        "source_names", source_names
    )  # if source_ids is not provided, use source_names as source_ids

    level = multisource_config.get("level", "sample")
    stopping_strategy = multisource_config.get("stopping_strategy", "first_exhausted")
    split_by_node = multisource_config.get("upstream_sharded", True)
    if kwargs.get("dataset_repeat"):
        logger.warning_rank0(
            "`dataset_repeat=True` is ignored by `veomni_weighted_multisource`; "
            "set `stopping_strategy: never_exhausted` in the multisource YAML instead."
        )

    datasets = [
        build_iterable_dataset(
            train_path=source,
            seed=seed,
            transform=transform,
            source_name=source_names[idx] if source_names is not None else None,
            split_by_node=split_by_node,
            shuffle=shuffle,
            exact_stream_replay=(
                kwargs.get("resume_input_deterministic") is True
                and isinstance(kwargs.get("resume_input_contract"), str)
                and re.fullmatch(r"sha256:[0-9a-f]{64}", kwargs["resume_input_contract"]) is not None
            ),
            resume_input_contract=kwargs.get("resume_input_contract"),
            resume_input_deterministic=kwargs.get("resume_input_deterministic", False),
        )
        for idx, source in enumerate(sources)
    ]

    return WeightedMultiSourceDataset(
        datasets=datasets,
        weights=weights,
        seed=seed,
        level=level,
        source_names=source_names,
        source_ids=source_ids,
        upstream_sharded=split_by_node,
        stopping_strategy=stopping_strategy,
    )
