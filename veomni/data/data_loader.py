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


import math
from typing import Any, Callable, Dict, Literal, Optional

import torch
from torch.utils.data import Dataset, IterableDataset
from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

from ..distributed.parallel_state import get_parallel_state
from ..utils import logging
from ..utils.device import get_device_type
from ..utils.registry import Registry
from .data_collator import (
    MainCollator,
    MakeMicroBatchCollator,
    NoopDataCollator,
    UnpackDataCollator,
)
from .dataset import (
    DynamicBatchingSizeDataset,
    _MapStyleSamplerWrapper,
    get_length_fn,
    get_length_fn_by_count_mode,
)
from .dynamic_batching import DynamicBatchSizeDataLoader, TextBatchingStrategy


DATALOADER_REGISTRY = Registry("dataloader")
logger = logging.get_logger(__name__)


def build_dataloader(dataloader_type: str, **kwargs):
    return DATALOADER_REGISTRY[dataloader_type](**kwargs)


class DistributedDataloader(StatefulDataLoader):
    dataset: "Dataset"
    sampler: "StatefulDistributedSampler"

    def set_epoch(self, epoch: int) -> None:
        if self.sampler is not None and hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(epoch)
        elif hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)


def _build_worker_init_fn(worker_num_threads: int) -> Callable[[int], None]:
    def worker_init_fn(_worker_id: int) -> None:
        torch.set_num_threads(worker_num_threads)

    return worker_init_fn


@DATALOADER_REGISTRY.register("native")
def build_native_dataloader(
    dataset: "Dataset",
    micro_batch_size: int,
    global_batch_size: int,
    dataloader_batch_size: int,
    max_seq_len: int,
    train_steps: int,
    bsz_warmup_ratio: float = 0.02,
    bsz_warmup_init_mbtoken: int = 200,
    dyn_bsz: bool = True,
    dyn_bsz_runtime: Literal["main", "worker"] = "main",
    dyn_bsz_count_mode: Literal["total", "effective"] = "total",
    dyn_bsz_physical_overflow_ratio: float = 1.5,
    dyn_bsz_dataset_save_by_idx: bool = False,  # Whether to save dynamic-batching buffers by index for worker-side checkpoint/resume.
    dyn_bsz_buffer_size: int = 200,
    num_workers: int = 8,
    worker_num_threads: Optional[int] = None,
    drop_last: bool = True,
    pin_memory: bool = True,
    prefetch_factor: int = 2,
    persistent_workers: bool = False,
    in_order: bool = True,
    shuffle: bool = True,
    balance_dp_ranks: bool = False,
    seed: int = 0,
    collate_fn: Optional[Callable] = None,
    build_collate_fn: bool = True,
    collate_fn_kwargs: Optional[Dict[str, Any]] = None,
    multiprocessing_context=None,
    save_steps: int = 0,
    hf_save_steps: int = 0,
    save_hf_weights: bool = True,
    save_epochs: int = 1,
) -> "DistributedDataloader":
    """Build the native training dataloader.

    Args:
        dyn_bsz_runtime: Which process dynamic batching runs in. ``"main"`` keeps the
            legacy main-process ``DynamicBatchSizeDataLoader`` path, while ``"worker"``
            batches inside each DataLoader worker via ``DynamicBatchingSizeDataset`` so
            worker state can participate in ``StatefulDataLoader`` checkpoint/resume.

            Data format by stage when ``dyn_bsz=True``:

            ``dyn_bsz_runtime="main"``

                dataset
                  │  yields: ``list[dict]``
                  ▼
                DataLoader(batch_size=1, collate_fn=UnpackDataCollator)
                  │  yields: ``list[dict]``
                  ▼
                DynamicBatchSizeDataLoader / TextBatchingStrategy
                  │  flatten each upstream item: ``list[dict]`` -> ``dict``
                  │  internal buffer entry: ``dict``
                  │  micro batch from strategy: ``list[dict]``
                  ▼
                trainer step input
                     ``list[list[dict]]``
                     (outer list = micro batches in one optimizer step,
                      inner list = samples in one micro batch)

            ``dyn_bsz_runtime="worker"``

                dataset
                  │  yields: ``list[dict]``
                  ▼
                DynamicBatchingSizeDataset (inside each worker)
                  │  flatten each upstream item: ``list[dict]`` -> ``dict``
                  │  internal buffer entry: ``dict``
                  │  micro batch before collate: ``list[dict]``
                  ▼
                StatefulDataLoader(batch_size=num_micro_batch, collate_fn=NoopDataCollator)
                  │ ``list[list[dict]]``
                  ▼
                trainer step input
                  │ ``list[list[dict]]``

        multiprocessing_context: Optional worker start method override.
            Use ``"spawn"`` when worker-side code must be pickle-safe and should not
            inherit parent-process state; keep ``"fork"`` for the legacy Linux behavior.
            Example: ``multiprocessing_context="spawn"``.
    """
    if collate_fn_kwargs is None:
        collate_fn_kwargs = {}
    parallel_state = get_parallel_state()

    if collate_fn is None:
        if build_collate_fn:
            collate_fn = MainCollator(**collate_fn_kwargs)
        else:
            collate_fn = NoopDataCollator()

    num_micro_batch = global_batch_size // (
        micro_batch_size * parallel_state.dp_size
    )  # num_micro_batch = num accumulation steps

    if dyn_bsz:
        batching_token_len = micro_batch_size * max_seq_len
        bsz_warmup_steps = int(train_steps * bsz_warmup_ratio)

        logger.info_rank0(
            f"Use dynamic_batching -->\n"
            f"micro_batch_size: {micro_batch_size}, max_seq_len: {max_seq_len}, "
            f"batching_token_len = micro_batch_size * max_seq_len = {batching_token_len}.\n"
            f"dp_size: {parallel_state.dp_size}, sp_size: {parallel_state.sp_size}, "
            f"global_batch_size: {global_batch_size}, micro_batch_size: {micro_batch_size}, "
            f"num_micro_batch: {num_micro_batch}.\n"
            f"train_steps: {train_steps}, bsz_warmup_steps: {bsz_warmup_steps}, "
            f"bsz_warmup_init_mbtoken: {bsz_warmup_init_mbtoken}."
        )
        dyn_bsz_collate_fn = collate_fn
        dyn_bsz_length_fn = get_length_fn_by_count_mode(dyn_bsz_count_mode)
        if dyn_bsz_count_mode == "effective":
            if dyn_bsz_physical_overflow_ratio < 1.0:
                raise ValueError(
                    f"dyn_bsz_physical_overflow_ratio must be >= 1.0, got {dyn_bsz_physical_overflow_ratio}."
                )
            physical_token_cap = math.ceil(batching_token_len * dyn_bsz_physical_overflow_ratio)
            dyn_bsz_physical_length_fn = get_length_fn
        else:
            physical_token_cap = None
            dyn_bsz_physical_length_fn = None
        if dyn_bsz_runtime == "main":
            batching_strategy = TextBatchingStrategy(
                token_micro_bsz=batching_token_len,
                buffer_size=dyn_bsz_buffer_size,
                bsz_warmup_steps=bsz_warmup_steps,
                bsz_warmup_init_mbtoken=bsz_warmup_init_mbtoken,
                get_length_fn=dyn_bsz_length_fn,
                physical_token_cap=physical_token_cap,
                get_physical_length_fn=dyn_bsz_physical_length_fn,
            )

            collate_fn = UnpackDataCollator()
        else:
            if not isinstance(dataset, IterableDataset):
                # Map-style datasets lose their DistributedSampler once wrapped into the
                # (iterable) DynamicBatchingSizeDataset. Adapt them to a per-rank,
                # per-worker iterable with sampler-equivalent index assignment.
                dataset = _MapStyleSamplerWrapper(
                    dataset,
                    num_replicas=parallel_state.dp_size,
                    rank=parallel_state.dp_rank,
                    shuffle=shuffle,
                    seed=seed,
                )
            dataset = DynamicBatchingSizeDataset(
                dataset=dataset,
                micro_batch_seq_length=batching_token_len,
                ready_for_micro_batch_threshold=dyn_bsz_buffer_size,
                get_length_fn=dyn_bsz_length_fn,
                physical_token_cap=physical_token_cap,
                get_physical_length_fn=dyn_bsz_physical_length_fn,
                dynamic_batching_collate_fn=dyn_bsz_collate_fn,
                save_by_idx=dyn_bsz_dataset_save_by_idx,
            )
            collate_fn = NoopDataCollator()
    else:
        logger.info_rank0(
            f"Use fixed_sample_batching -->\n"
            f"fixed_sample_num in one batch = micro_batch_size: {micro_batch_size}.\n"
            f"dp_size: {parallel_state.dp_size}, sp_size: {parallel_state.sp_size}, "
            f"global_batch_size: {global_batch_size}, micro_batch_size: {micro_batch_size}, "
            f"num_micro_batch: {num_micro_batch}.\n"
            f"train_steps: {train_steps}."
        )
        collate_fn = MakeMicroBatchCollator(num_micro_batch=num_micro_batch, internal_data_collator=collate_fn)

    sampler = None
    if balance_dp_ranks and (isinstance(dataset, IterableDataset) or dyn_bsz):
        logger.warning_rank0(
            "balance_dp_ranks=True applies only to map-style datasets without dynamic batching; "
            "falling back to the standard path."
        )
    if not isinstance(dataset, IterableDataset):
        if balance_dp_ranks and not dyn_bsz:
            from .balanced_sampler import ComputeBalancedDistributedSampler

            step_samples = max(1, num_micro_batch * micro_batch_size)
            sampler = ComputeBalancedDistributedSampler(
                dataset,
                batch_size=step_samples,
                num_replicas=parallel_state.dp_size,
                rank=parallel_state.dp_rank,
                window_steps=step_samples,
                shuffle=shuffle,
                seed=seed,
                drop_last=drop_last,
            )
        else:
            sampler = StatefulDistributedSampler(
                dataset,
                num_replicas=parallel_state.dp_size,
                rank=parallel_state.dp_rank,
                shuffle=shuffle,
                seed=seed,
            )

    worker_init_fn = _build_worker_init_fn(worker_num_threads) if worker_num_threads is not None else None
    if not in_order and num_workers > 0:
        logger.warning_rank0(
            "data.dataloader.in_order=False can improve throughput for uneven worker loads, "
            "but StatefulDataLoader does not guarantee exact checkpoint/resume ordering in this mode."
        )
    if dyn_bsz and dyn_bsz_runtime == "main":
        snapshot_every_n_steps = 1
        if num_workers > 0:
            logger.warning_rank0(
                "dyn_bsz=True with train.dyn_bsz_runtime='main' decouples inner dataloader batches from "
                "training steps, so StatefulDataLoader keeps snapshot_every_n_steps=1 and snapshots every "
                "inner batch. Set train.dyn_bsz_runtime='worker' to align snapshots with the checkpoint cadence."
            )
    else:
        step_cadences = [n for n in (save_steps, hf_save_steps if save_hf_weights else 0) if n and n > 0]
        if step_cadences:
            snapshot_every_n_steps = math.gcd(*step_cadences)
        elif save_epochs > 0 or save_hf_weights:
            snapshot_every_n_steps = max(train_steps, 1)
        else:
            snapshot_every_n_steps = None
    dataloader = DistributedDataloader(
        dataset,
        batch_size=dataloader_batch_size,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        pin_memory_device=get_device_type(),
        drop_last=drop_last,
        prefetch_factor=prefetch_factor,
        persistent_workers=persistent_workers and num_workers > 0,
        in_order=in_order,
        worker_init_fn=worker_init_fn,
        multiprocessing_context=multiprocessing_context,
        snapshot_every_n_steps=snapshot_every_n_steps,
    )

    if dyn_bsz and dyn_bsz_runtime == "main":
        dataloader = DynamicBatchSizeDataLoader(
            dataloader,
            batching_strategy=batching_strategy,
            collate_fn=dyn_bsz_collate_fn,
            num_micro_batch=num_micro_batch,
            length=train_steps,
            drop_last=drop_last,
        )

    return dataloader
