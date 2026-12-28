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

"""Job-level checkpoint callback, as distinct from per-model checkpoint I/O.

Nothing here belongs to a model: where the dataloader is, the rng, the metric
meters. Written per rank into two directories — ``loader/`` for the dataloader
cursor, ``extra_state/`` for the rest. They are separate because the cursor is
the part a job may want to replace or drop on its own: an Energon or
multisource-sampler state is large, and resuming weights onto a different
dataset means keeping ``extra_state/`` while discarding ``loader/``.

"the rng" spans three streams: the CPU default generator, the accelerator
default generator (diffusion condition models sample noise and timesteps from
it), and any per-run ``torch.Generator`` a condition model owns. Restoring only
the first resumes a different noise stream than an uninterrupted run.

This callback also writes ``checkpoint_manifest.json``, which records that the
files above are down. It says nothing about the model state: that is covered by
DCP's own ``.metadata``, one per directory under ``model/``, and a step counts
as resumable only when both halves are there. Model weights, optimizer, HF/LoRA
export and the tokenizer/config sidecars are scheduled by
:mod:`~veomni.trainer.callbacks.checkpoint_callback`, on the same cadences.

On-disk contract: ``docs/usage/checkpoint.md``.
"""

import hashlib
import json
import os
import re
from collections.abc import Mapping
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Dict, Optional

import torch
import torch.distributed as dist

from ...checkpoint import layout
from ...utils import helper
from ...utils.device import get_device_rng_state, get_device_type, get_torch_device, set_device_rng_state
from ...utils.dist_utils import raise_if_any_rank_failed
from .base import Callback, TrainerState


if TYPE_CHECKING:
    from ..base import BaseTrainer, VeOmniArguments


logger = helper.create_logger(__name__)

# Keys of ``state_dict`` that belong to ``loader/`` rather than ``extra_state/``.
_LOADER_KEYS = ("train_dataloader",)


def _contains_retired_streaming_cursor(cursor):
    """Inspect native loader wrappers before passing a cursor to their restore methods."""
    seen = set()
    while isinstance(cursor, Mapping):
        if id(cursor) in seen:
            raise ValueError("Data loader cursor contains a wrapper cycle")
        seen.add(id(cursor))
        if "_veomni_streaming_cursor_version" in cursor:
            return True
        cursor = cursor.get("dataloader_state")
    return False


def _has_exact_sft_dynamic_resume(trainer):
    """Enable the strict SFT cursor contract for mapping and supported multi-source loaders."""
    from ...data.dataset import WeightedMultiSourceDataset
    from ...data.dynamic_batching import DynamicBatchSizeDataLoader

    loader = getattr(trainer, "train_dataloader", None)
    if (
        getattr(trainer, "_sft_dynamic_exact_resume", False) is not True
        or type(loader) is not DynamicBatchSizeDataLoader
    ):
        return False
    dataset = getattr(loader._dataloader, "dataset", None)
    return not isinstance(dataset, torch.utils.data.IterableDataset) or type(dataset) is WeightedMultiSourceDataset


def _multi_optimizer_checkpoints(trainer):
    """Find every MultiOptimizer owner without silently dropping one."""
    root = getattr(trainer, "model", None)
    runtimes = [("model", root)]
    modules = getattr(root, "module_runtimes", None)
    if isinstance(modules, Mapping) and modules:
        if getattr(root, "checkpoint", None) is None:
            runtimes = []
        runtimes.extend((f"module:{name}", module) for name, module in sorted(modules.items()))
    result, seen = [], set()
    from ...checkpoint.multi_optimizer_checkpoint import is_proven_multi_optimizer

    for name, runtime in runtimes:
        if runtime is None:
            continue
        optimizer = getattr(runtime, "optimizer", None)
        checkpoint = getattr(runtime, "checkpoint", None)
        loaded_step = getattr(checkpoint, "_loaded_optimizer_global_step", None)
        saved_generation = getattr(checkpoint, "_last_saved_optimizer_generation", None)
        if (
            not is_proven_multi_optimizer(optimizer)
            and type(loaded_step) is not int
            and not isinstance(saved_generation, str)
        ):
            continue
        if checkpoint is None or id(checkpoint) in seen:
            raise RuntimeError("Restored MultiOptimizer has no unique checkpoint owner")
        owner = getattr(checkpoint, "runtime", None)
        if owner is not None and owner is not runtime:
            raise RuntimeError("Restored MultiOptimizer checkpoint belongs to another runtime")
        result.append((name, checkpoint))
        seen.add(id(checkpoint))
    return result


def _saved_multi_optimizer_generations(trainer, step):
    generations = {}
    for name, checkpoint in _multi_optimizer_checkpoints(trainer):
        generation = getattr(checkpoint, "_last_saved_optimizer_generation", None)
        if getattr(checkpoint, "_last_saved_step", None) != step or not isinstance(generation, str) or not generation:
            raise RuntimeError("Trainer state has no matching same-step MultiOptimizer checkpoint generation")
        generations[name] = generation
    return generations


def _offline_condition_runtime(trainer):
    runtime = getattr(trainer, "offline_embedding_runtime", None)
    return runtime if getattr(runtime, "_veomni_offline_condition_runtime", False) is True else None


def _legacy_optimizer_checkpoints(trainer):
    """Find the model runtimes responsible for legacy checkpoint recovery."""
    # Offline embedding checkpoints carry a data cursor only; their module
    # runtimes deliberately have no optimizer or optimizer checkpoint.
    cursor_only = getattr(getattr(trainer.args, "train", None), "training_task", None) == "offline_embedding"
    root = getattr(trainer, "model", None)
    runtimes = [("model", root)]
    modules = getattr(root, "module_runtimes", None)
    if isinstance(modules, Mapping) and modules:
        if getattr(root, "checkpoint", None) is None:
            # A composed runtime delegates checkpoint ownership to its modules.
            runtimes = []
        runtimes.extend((f"module:{name}", module) for name, module in sorted(modules.items()))
    result, unknown, seen = [], [], set()
    for name, runtime in runtimes:
        if runtime is None:
            continue
        optimizer = getattr(runtime, "optimizer", None)
        checkpoint = getattr(runtime, "checkpoint", None)
        confirm = getattr(checkpoint, "confirm_legacy_loaded_checkpoint_for_reuse", None)
        if checkpoint is not None and id(checkpoint) in seen:
            continue
        if optimizer is None:
            if not cursor_only and getattr(runtime, "has_trainable_parameters", None) is not False:
                unknown.append(name)
            continue
        multi = getattr(optimizer, "_is_multi_optimizer", False)
        if multi is False and callable(confirm):
            result.append((name, checkpoint))
            seen.add(id(checkpoint))
        elif multi is True and checkpoint is not None and hasattr(checkpoint, "_loaded_optimizer_generation"):
            seen.add(id(checkpoint))
        else:
            unknown.append(name)
    return result, unknown


def _dynamic_resume_context(args, epoch):
    """Capture the source and epoch settings needed for a dynamic cursor."""
    data = getattr(args, "data", None)
    dataloader = getattr(data, "dataloader", None)
    train = getattr(args, "train", None)
    model = getattr(args, "model", None)
    accelerator = getattr(model, "accelerator", None)
    fields = (
        "train_path",
        "data_type",
        "datasets_type",
        "dataset_repeat",
        "text_keys",
        "max_seq_len",
        "dyn_bsz_buffer_size",
        "resume_input_contract",
        "resume_input_deterministic",
    )
    return {
        "version": 1,
        "epoch_steps": getattr(args, "train_steps", None),
        "saved_epoch": epoch,
        "data": {key: getattr(data, key, None) for key in fields},
        "train": {
            key: getattr(train, key, None)
            for key in ("pad_to_length", "micro_batch_size", "global_batch_size", "seed")
        },
        "model": {key: getattr(model, key, None) for key in ("model_path", "config_path", "tokenizer_path")},
        "parallel": {
            key: getattr(accelerator, key, None)
            for key in ("ulysses_size", "cp_size", "ep_size", "dp_shard_size", "dp_replicate_size")
        },
        "background_prefetch": getattr(dataloader, "use_background_prefetcher", None),
    }


def _json_signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).digest()


def _agree_restored_position(global_step, saved_epoch, group, replay_contract=None):
    """Check loaded state, not the job configuration replicated by the launcher."""
    if not dist.is_initialized():
        return
    signature = _json_signature(
        {"global_step": global_step, "saved_epoch": saved_epoch, "replay_contract": replay_contract}
    )
    device = "cpu" if dist.get_backend(group) == "gloo" else get_device_type()
    low = torch.tensor(list(signature), dtype=torch.int32, device=device)
    high = low.clone()
    dist.all_reduce(low, op=dist.ReduceOp.MIN, group=group)
    dist.all_reduce(high, op=dist.ReduceOp.MAX, group=group)
    if not torch.equal(low, high):
        raise RuntimeError("Restored training position differs across ranks, including its data-replay contract")


class GlobalStateCallback(Callback):
    """Save and resume the state that belongs to the job rather than to a model.

    Written per rank, not once on rank 0. The cursor in here is rank-local by
    construction: iterable datasets are ``split_dataset_by_node``-sharded on
    ``dp_rank``, the multisource sampler filters on ``_global_sample_idx %
    dp_size == dp_rank``, and Energon takes ``dp_rank`` in its ``WorkerConfig``.
    Restoring one rank's cursor everywhere would make every rank resume on rank
    0's shard — replaying that slice and skipping the rest.
    """

    def __init__(self, trainer: "BaseTrainer"):
        super().__init__(trainer)
        args: "VeOmniArguments" = self.trainer.args
        # The same cadences ``CheckpointCallback`` runs on, read from the same
        # config. An HF export writes the step's DCP whether or not the DCP
        # cadence reaches that step (``ModelCheckpointManager.prepare_export``),
        # so the cursor has to follow both: model state at a step with no cursor
        # beside it is a step nothing can resume from.
        ckpt = args.train.checkpoint
        self.dcp_every_n_steps = ckpt.save_steps
        self.dcp_every_n_epochs = ckpt.save_epochs
        self.save_hf_weights = ckpt.save_hf_weights
        self.hf_every_n_steps = ckpt.hf_save_steps
        self.hf_every_n_epochs = ckpt.hf_save_epochs
        self._last_saved_step: int = -1
        self._epoch_start_global_step: int = 0
        self._unadvanced_boundary_state = None
        data = getattr(args, "data", None)
        if _has_exact_sft_dynamic_resume(trainer):
            digest = getattr(data, "resume_input_contract", None)
            if (
                not isinstance(digest, str)
                or re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is None
                or getattr(data, "resume_input_deterministic", False) is not True
            ):
                logger.warning(
                    "Dynamic SFT trainer-state resume will be rejected unless an input contract digest and "
                    "deterministic-input attestation are configured before training. To start a new data stream, "
                    "load model weights as a new run instead of resuming the trainer state."
                )

    @property
    def rank(self) -> int:
        return self.trainer.args.train.global_rank

    def on_train_begin(self, state: TrainerState, **kwargs) -> None:
        self.load_global_state()

    def on_step_begin(self, state: TrainerState, **kwargs) -> None:
        self._unadvanced_boundary_state = None

    def on_step_end(self, state: TrainerState, **kwargs) -> None:
        dcp_due = self.dcp_every_n_steps and state.global_step % self.dcp_every_n_steps == 0
        hf_due = self.save_hf_weights and self.hf_every_n_steps and state.global_step % self.hf_every_n_steps == 0
        if dcp_due or hf_due:
            self.save_global_state(state, require_optimizer_checkpoint=bool(dcp_due))

    def on_epoch_begin(self, state: TrainerState, **kwargs) -> None:
        self._epoch_start_global_step = state.global_step

    def on_epoch_end(self, state: TrainerState, **kwargs) -> None:
        if state.global_step <= self._epoch_start_global_step:
            logger.info_rank0(
                f"Skipping trainer state save at epoch_end (epoch {state.epoch}: no training "
                f"step ran, global_step still {state.global_step})."
            )
            return
        dcp_due = self.dcp_every_n_epochs and (state.epoch + 1) % self.dcp_every_n_epochs == 0
        hf_due = self.save_hf_weights and self.hf_every_n_epochs and (state.epoch + 1) % self.hf_every_n_epochs == 0
        if dcp_due or hf_due:
            if state.global_step != self._last_saved_step:
                self.save_global_state(state, require_optimizer_checkpoint=bool(dcp_due))
            else:
                logger.info_rank0(
                    f"Skipping duplicate trainer state save at epoch_end (global_step {state.global_step} "
                    f"already saved at step_end)."
                )

    def on_train_end(self, state: TrainerState, **kwargs) -> None:
        if self.save_hf_weights:
            if state.global_step != self._last_saved_step:
                self.save_global_state(state)
            else:
                logger.info_rank0(
                    f"Skipping duplicate trainer state save at train_end (global_step {state.global_step} "
                    f"already saved)."
                )

    def state_dict(self, state: TrainerState) -> Dict[str, Any]:
        pending = getattr(self, "_unadvanced_boundary_state", None)
        if pending is not None and state.global_step == pending["global_step"]:
            return pending.copy()
        self._unadvanced_boundary_state = None
        loader = self.trainer.train_dataloader
        if _has_exact_sft_dynamic_resume(self.trainer):
            loader._strict_resume_contract = True
        if hasattr(self.trainer, "data_iterator") and hasattr(self.trainer.data_iterator, "state_dict"):
            train_dataloader_state = self.trainer.data_iterator.state_dict()
        elif self.trainer.train_dataloader is not None:
            train_dataloader_state = self.trainer.train_dataloader.state_dict()
        else:
            train_dataloader_state = {}

        channel_loss_callback = getattr(self.trainer, "channel_loss_callback", None)
        channel_loss_state = channel_loss_callback.state_dict() if channel_loss_callback is not None else {}

        # Flushes (or stages) before reporting, so the rows this cursor covers are on disk.
        offline_cache_writer = getattr(self.trainer, "offline_cache_writer", None)
        if offline_cache_writer is not None:
            prepare_writer = getattr(offline_cache_writer, "prepare_checkpoint_state", None)
            offline_cache_writer_state = (
                prepare_writer() if callable(prepare_writer) else offline_cache_writer.state_dict()
            )
        else:
            offline_cache_writer_state = None

        result = {
            "global_step": state.global_step,
            "train_dataloader": train_dataloader_state,
            "environ_meter": self.trainer.environ_meter.state_dict(),
            "channel_loss_callback": channel_loss_state,
            "offline_cache_writer": offline_cache_writer_state,
            "torch_rng_state": torch.get_rng_state(),
            "device_rng_state": get_device_rng_state(),
        }
        offline_runtime = _offline_condition_runtime(self.trainer)
        if offline_runtime is not None:
            result["_veomni_offline_condition"] = offline_runtime.offline_condition_state()
        if _has_exact_sft_dynamic_resume(self.trainer):
            result["_veomni_dynamic_context"] = _dynamic_resume_context(
                self.trainer.args, getattr(state, "epoch", None)
            )
        return result

    def save_global_state(self, state: TrainerState, *, require_optimizer_checkpoint: bool = False) -> None:
        """Clear the step's manifest, write this rank's cursor files, write it back.

        Nothing here waits on the DCP. The cursor does not depend on those
        shards, and the manifest claims only what this method wrote -- the model
        state answers for itself, through the ``.metadata`` DCP puts in each
        directory it owns. Blocking for an async save here is what used to leave
        ``save_async`` overlapping nothing.

        Both ends of the step's trainer half are this method's, which is the
        point: the manifest is the only marker it writes, so it is the only one
        it clears.
        """
        args: "VeOmniArguments" = self.trainer.args
        step_root = layout.step_dir(args.train.checkpoint.save_path, state.global_step)

        # A restarted run reaching this step again overwrites the cursor files, so
        # the manifest an earlier attempt left has to go before the first of them
        # lands -- otherwise a rewrite that dies half-way leaves a step that still
        # reads as complete. Only this file: DCP's markers belong to
        # ``DistributedCheckpointer``, which drops them when it rewrites a module.
        # Rank 0 owns it, so rank 0 clears it, and every rank waits for that
        # before writing anything of its own.
        remove_error: Optional[Exception] = None
        if self.rank == 0:
            try:
                layout.remove_manifest(step_root)
            except Exception as e:  # noqa: BLE001 - re-raised once every rank has agreed
                logger.error(f"[RANK {self.rank}] failed to remove the manifest under {step_root}", exc_info=True)
                remove_error = e
        raise_if_any_rank_failed(remove_error, "removing the stale checkpoint manifest")

        def _abort_offline_shards() -> None:
            writer = getattr(self.trainer, "offline_cache_writer", None)
            abort_fn = getattr(writer, "abort_checkpoint_shards", None)
            if callable(abort_fn):
                try:
                    abort_fn()
                except Exception:
                    pass  # Preserve original save error.

        payload, state_error = None, None
        try:
            payload = self.state_dict(state)
            if not isinstance(payload, dict):
                raise TypeError("Trainer checkpoint state must be a dictionary")
        except BaseException as exc:  # noqa: BLE001 - synchronize a rank-local cursor failure
            state_error = exc
        try:
            raise_if_any_rank_failed(state_error, "collecting trainer checkpoint state")
            assert payload is not None
            loader_payload = {key: payload[key] for key in _LOADER_KEYS if key in payload}
            extra_payload = {key: value for key, value in payload.items() if key not in _LOADER_KEYS}

            # Each rank writes its own files, so a full disk or a bad pickle starts out
            # visible to that rank alone. Reduce before the manifest: the manifest
            # claims every rank's cursor is down, and rank 0 only knows about its own.
            # A rank that raised here would otherwise leave its peers recording a step
            # whose state is incomplete, or waiting in a collective it never reaches.
            generations, generation_error = {}, None
            try:
                generations = _saved_multi_optimizer_generations(self.trainer, state.global_step)
            except BaseException as exc:  # noqa: BLE001 - all ranks must fail before writing
                generation_error = exc
            raise_if_any_rank_failed(generation_error, "preparing trainer checkpoint state")
            if generations:
                extra_payload["_veomni_optimizer_generations"] = generations
            else:
                extra_payload.pop("_veomni_optimizer_generations", None)
            write_error: Optional[Exception] = None
            try:
                for path, blob in (
                    (layout.loader_path(step_root, self.rank), loader_payload),
                    (layout.extra_state_path(step_root, self.rank), extra_payload),
                ):
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    torch.save(blob, path)
            except Exception as e:  # noqa: BLE001 - re-raised once every rank has agreed
                logger.error(f"[RANK {self.rank}] failed to write trainer state under {step_root}", exc_info=True)
                write_error = e
            raise_if_any_rank_failed(write_error, "writing the trainer state")

            commit_error: Optional[Exception] = None
            writer = getattr(self.trainer, "offline_cache_writer", None)
            commit_fn = getattr(writer, "commit_checkpoint_shards", None)
            if callable(commit_fn):
                try:
                    commit_fn()
                except Exception as e:  # noqa: BLE001 - coordinate staged shard publication
                    logger.error(
                        f"[RANK {self.rank}] failed to publish offline shards under {step_root}", exc_info=True
                    )
                    commit_error = e
            raise_if_any_rank_failed(commit_error, "publishing offline output shards")
        except BaseException:
            _abort_offline_shards()
            raise

        # Every rank's cursor is down by now, so the trainer-level half of the
        # step can be recorded. Model completeness is DCP's ``.metadata`` under
        # ``model/``, discovered from the filesystem — this file does not list
        # modules. A trainer whose ``saves_model_state`` is False writes no
        # ``model/``, so the manifest says the cursor is the whole step.
        manifest_error: Optional[Exception] = None
        if self.rank == 0:
            try:
                layout.write_manifest(
                    step_root,
                    global_step=state.global_step,
                    world_size=args.train.world_size,
                    model_state=bool(getattr(self.trainer, "saves_model_state", True)),
                )
            except Exception as e:  # noqa: BLE001 - re-raised once every rank has agreed
                logger.error(f"[RANK {self.rank}] failed to write the manifest under {step_root}", exc_info=True)
                manifest_error = e
        raise_if_any_rank_failed(manifest_error, "writing the checkpoint manifest")

        self._last_saved_step = state.global_step

    def _read_current(self, load_path: str) -> Optional[Dict[str, Any]]:
        """Merge this rank's ``extra_state/`` and ``loader/`` back into one dict.

        ``extra_state/`` is the one that decides whether a current-layout state
        exists: it holds ``global_step``, without which there is nothing to
        resume. A missing ``loader/`` leaves the cursor absent; exact SFT resume
        rejects it.
        """
        extra_path = layout.extra_state_path(load_path, self.rank)
        if not os.path.exists(extra_path):
            return None
        merged = torch.load(extra_path, map_location="cpu", weights_only=False)

        loader_file = layout.loader_path(load_path, self.rank)
        if os.path.exists(loader_file):
            merged.update(torch.load(loader_file, map_location="cpu", weights_only=False))
        else:
            logger.warning(f"No dataloader cursor at {loader_file}; exact data continuation is unavailable.")
        return merged

    def load_global_state(self) -> Optional[Dict[str, Any]]:
        from .checkpoint_callback import CheckpointCallback

        self._last_saved_step = -1
        checkpoint_callback = getattr(self.trainer, "checkpoint_callback", None)
        if isinstance(checkpoint_callback, CheckpointCallback):
            checkpoint_callback._last_dcp_step = -1
            checkpoint_callback._last_hf_step = -1
        args: "VeOmniArguments" = self.trainer.args
        from ...data.dynamic_batching import DynamicBatchSizeDataLoader

        strict_sft = _has_exact_sft_dynamic_resume(self.trainer)
        load_path = args.train.checkpoint.load_path
        if load_path is None:
            return None
        checkpoints, error = [], None
        try:
            checkpoints = _multi_optimizer_checkpoints(self.trainer)
        except BaseException as exc:
            error = exc
        raise_if_any_rank_failed(error, "checking restored optimizer providers")
        steps = [getattr(checkpoint, "_loaded_optimizer_global_step", None) for _, checkpoint in checkpoints]
        generations = {
            name: getattr(checkpoint, "_loaded_optimizer_generation", None) for name, checkpoint in checkpoints
        }
        error = None
        if any(type(step) is not int for step in steps) or len(set(steps)) > 1:
            error = RuntimeError("Model modules restored different optimizer checkpoint steps")
        elif any(not isinstance(generation, str) or not generation for generation in generations.values()):
            error = RuntimeError("Model modules did not restore a proven optimizer checkpoint generation")
        raise_if_any_rank_failed(error, "checking restored optimizer steps")
        optimizer_step = steps[0] if steps else None
        _agree_restored_position(optimizer_step, None, dist.group.WORLD if dist.is_initialized() else None)
        strict_optimizer = type(optimizer_step) is int
        offline_resume = getattr(args.train, "training_task", None) == "offline_embedding"
        strict_resume = strict_sft or strict_optimizer or offline_resume
        legacy_checkpoints, unknown_checkpoints, error = [], [], None
        try:
            legacy_checkpoints, unknown_checkpoints = _legacy_optimizer_checkpoints(self.trainer)
        except BaseException as exc:
            error = exc
        raise_if_any_rank_failed(error, "checking restored optimizer providers")
        # Optimizer ownership and the training task are replicated job configuration.
        has_legacy = bool(legacy_checkpoints)
        requires_manifest = strict_optimizer or bool(legacy_checkpoints or unknown_checkpoints)
        if dist.is_initialized():
            local_generations = tuple(sorted(generations.items()))
            restored_generations = [None] * dist.get_world_size()
            dist.all_gather_object(restored_generations, local_generations)
            if any(value != local_generations for value in restored_generations):
                raise RuntimeError("Restored optimizer checkpoint generations differ across ranks")
        coordinated_resume = strict_resume or requires_manifest

        manifest = None
        if requires_manifest or offline_resume:
            completeness_error = None
            try:
                manifest = layout.read_manifest(load_path)
                if not isinstance(manifest, Mapping) or not layout.checkpoint_is_complete(load_path):
                    raise RuntimeError("Trainer checkpoint is incomplete; optimizer continuation is unsafe")
                model_state = manifest.get("model_state") if strict_optimizer else manifest.get("model_state", True)
                if offline_resume and not requires_manifest:
                    if model_state is not False:
                        raise RuntimeError("Offline embedding checkpoint unexpectedly includes model state")
                elif model_state is not True:
                    raise RuntimeError("Trainer checkpoint does not include model and optimizer state")
                if strict_optimizer and manifest.get("global_step") != optimizer_step:
                    raise RuntimeError("Trainer and optimizer checkpoint steps differ")
                if manifest.get("world_size") != args.train.world_size:
                    raise RuntimeError("Trainer checkpoint world size differs")
            except BaseException as exc:
                completeness_error = exc
            raise_if_any_rank_failed(completeness_error, "checking trainer checkpoint completeness")

        state_path = layout.extra_state_path(load_path, self.rank)
        # A file that is present but unreadable is not the same as an absent one:
        # the reduction below treats absence as "resume weights only", which would
        # silently drop a corrupt cursor. Reduce the read failure separately, and
        # before that reduction, so a rank that raised cannot strand its peers.
        read_error: Optional[Exception] = None
        current_state = None
        try:
            current_state = self._read_current(load_path)
            if isinstance(current_state, Mapping):
                cursor = current_state.get("train_dataloader")
                if "_veomni_external_data" in current_state or _contains_retired_streaming_cursor(cursor):
                    raise ValueError(
                        "External data checkpoint cannot be resumed by the native loader; "
                        "start a weights-only run or use a separately verified migration"
                    )
        except Exception as e:  # noqa: BLE001 - re-raised once every rank has agreed
            logger.error(f"[RANK {self.rank}] failed to read trainer state under {load_path}", exc_info=True)
            read_error = e
        read_group = dist.group.WORLD if dist.is_initialized() else None
        raise_if_any_rank_failed(read_error, "reading the trainer state", group=read_group)

        found = current_state is not None
        if dist.is_initialized():
            device = "cpu" if dist.get_backend(dist.group.WORLD) == "gloo" else get_device_type()
            flag = torch.tensor([int(found)], dtype=torch.int32, device=device)
            dist.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
            found = bool(flag.item())
        if not found:
            if strict_resume or requires_manifest:
                raise RuntimeError("Trainer state is missing on at least one rank; optimizer continuation is unsafe")
            logger.warning_rank0("Trainer state is missing; resuming weights only.")
            return None

        global_state = current_state
        # This cursor format cannot be resumed after the one-shot drain path
        # was removed. Check it before *any* rank enters loader restoration;
        # custom loaders may perform their own collectives during restore.
        cursor = None
        global_step = None
        cursor_error = None
        sft_next_epoch = False
        prepared_sft_buffer = None
        saved_epoch = None
        weighted_replay = False
        replay_timeout = None
        replay_workers = None
        try:
            cursor = global_state.get("train_dataloader")
            global_step = global_state["global_step"]
            if type(global_step) is not int or global_step < 0:
                raise ValueError("Trainer checkpoint global_step must be a non-negative integer")
            if manifest is not None and not strict_optimizer and manifest.get("global_step") != global_step:
                raise ValueError("Trainer and source checkpoint manifest steps differ")
            loader = self.trainer.train_dataloader
            if offline_resume and loader is not None and (cursor is None or (global_step > 0 and not cursor)):
                raise ValueError("Offline embedding checkpoint is missing its dataloader cursor")
            offline_runtime = _offline_condition_runtime(self.trainer)
            if offline_runtime is not None:
                offline_runtime.validate_offline_condition_state(global_state.get("_veomni_offline_condition"))
            elif "_veomni_offline_condition" in global_state:
                raise ValueError("Offline condition-model checkpoint requires its originating runtime")
            writer = getattr(self.trainer, "offline_cache_writer", None)
            writer_state = global_state.get("offline_cache_writer")
            if writer is not None and getattr(self.trainer.args.train, "training_task", None) == "offline_embedding":
                if writer_state is None:
                    raise ValueError("Offline embedding checkpoint is missing its output writer state")
                validate_writer = getattr(writer, "validate_state_dict", None)
                if callable(validate_writer):
                    validate_writer(writer_state)
            saved_sft_context = "_veomni_dynamic_context" in global_state
            saved_geometry = isinstance(cursor, dict) and "_veomni_resume_geometry" in cursor
            is_dpo = getattr(self.trainer, "_dpo_resume_proven", False) is True
            if not strict_sft and (saved_sft_context or (saved_geometry and not is_dpo)):
                raise ValueError(
                    "Cannot restore a strict dynamic SFT cursor into a different data path; "
                    "use a verified migration or start a new weights-only run"
                )
            if strict_optimizer:
                if global_step != optimizer_step:
                    raise ValueError("Trainer and optimizer checkpoint steps differ")
                if global_state.get("_veomni_optimizer_generations") != generations:
                    raise ValueError("Trainer cursor and optimizer checkpoint generations differ")
                dpo_proven = getattr(self.trainer, "_dpo_resume_proven", False) is True
                if loader is not None and not strict_sft and not dpo_proven:
                    logger.warning_rank0(
                        "Resuming the existing loader cursor without a verified exact data-resume contract; "
                        "the optimizer state is validated, but the subsequent data sequence may differ."
                    )
            if requires_manifest:
                if loader is not None and (cursor is None or (global_step > 0 and not cursor)):
                    raise ValueError("Trainer dataloader cursor is missing; optimizer continuation is unsafe")
                rng = global_state.get("torch_rng_state")
                if not isinstance(rng, torch.Tensor):
                    raise ValueError("Trainer CPU RNG state is missing; optimizer continuation is unsafe")
                try:
                    torch.Generator(device="cpu").set_state(rng)
                except (RuntimeError, TypeError) as exc:
                    raise ValueError("Trainer CPU RNG state is invalid") from exc
                device_rng = global_state.get("device_rng_state")
                if (
                    get_device_type() == "cpu"
                    and device_rng is not None
                    and (not isinstance(device_rng, torch.Tensor) or not torch.equal(device_rng, rng))
                ):
                    raise ValueError("Trainer CPU and device RNG states conflict")
                if get_device_type() != "cpu" and device_rng is None:
                    raise ValueError("Trainer accelerator RNG state is missing; optimizer continuation is unsafe")
                if get_device_type() != "cpu" and not callable(getattr(get_torch_device(), "set_rng_state", None)):
                    raise ValueError("Trainer accelerator RNG cannot be restored by this device")
            if type(loader) is DynamicBatchSizeDataLoader and strict_sft:
                if cursor is None:
                    raise ValueError("dynamic loader checkpoint cursor is missing; exact resume is unsafe")
            if type(loader) is DynamicBatchSizeDataLoader and cursor is not None and strict_sft:
                context = global_state.get("_veomni_dynamic_context")
                if not isinstance(context, dict):
                    raise RuntimeError(
                        "Cannot safely restore dynamic batching at an epoch boundary or from a legacy cursor "
                        "without saved source and epoch geometry; use a verified migration."
                    )
                epoch = context.get("saved_epoch")
                if (
                    type(global_step) is not int
                    or global_step < 0
                    or type(epoch) is not int
                    or epoch < 0
                    or type(args.train_steps) is not int
                    or args.train_steps <= 0
                    or _json_signature(context) != _json_signature(_dynamic_resume_context(args, epoch))
                ):
                    raise ValueError("dynamic loader checkpoint source or epoch geometry differs")
                if global_step == 0:
                    raise ValueError("exact dynamic loader resume requires a completed training step")
                loader.validate_resume_state(cursor)
                contract = context["data"]["resume_input_contract"]
                if not isinstance(contract, str) or re.fullmatch(r"sha256:[0-9a-f]{64}", contract) is None:
                    raise ValueError(
                        "exact dynamic loader resume requires an attested input contract digest covering the immutable "
                        "data snapshot, tokenizer, collator and deterministic transforms"
                    )
                if context["data"]["resume_input_deterministic"] is not True:
                    raise ValueError(
                        "exact dynamic loader resume requires an explicit deterministic-input attestation"
                    )
                fingerprint = cursor["_veomni_resume_geometry"]["dataset_fingerprint"]
                if not isinstance(fingerprint, str) or not fingerprint:
                    raise ValueError("exact dynamic loader resume requires a source dataset fingerprint")
                source = loader._dataloader
                if getattr(source, "num_workers", 0) and getattr(source, "in_order", True) is not True:
                    raise ValueError("exact dynamic loader resume requires in-order data workers")
                from torch.utils.data.dataloader import _InfiniteConstantSampler
                from torchdata.stateful_dataloader.sampler import BatchSampler, StatefulDistributedSampler

                from ...data.data_loader import DistributedDataloader
                from ...data.dataset import InterleavedMappingDataset, MappingDataset, WeightedMultiSourceDataset

                dataset = getattr(source, "dataset", None)
                sampler = getattr(source, "sampler", None)
                batch_sampler = getattr(source, "batch_sampler", None)
                batch_size = getattr(source, "batch_size", None)
                batch_layout = (batch_size is None and batch_sampler is None) or (
                    type(batch_sampler) is BatchSampler
                    and batch_sampler.sampler is sampler
                    and batch_sampler.batch_size == batch_size
                    and batch_sampler.drop_last == getattr(source, "drop_last", None)
                )
                mapping_source = (
                    type(dataset) in (MappingDataset, InterleavedMappingDataset)
                    and type(sampler) is StatefulDistributedSampler
                    and type(batch_sampler) is BatchSampler
                )
                weighted_source = (
                    type(dataset) is WeightedMultiSourceDataset
                    and type(sampler) is _InfiniteConstantSampler
                    and bool(dataset._fingerprint)
                )
                if (
                    type(source) is not DistributedDataloader
                    or not batch_layout
                    or not (mapping_source or weighted_source)
                    or source.snapshot_every_n_steps != 1
                    or source.generator is not None
                ):
                    raise ValueError(
                        "exact dynamic loader resume requires a standard native mapping or replayable multi-source loader"
                    )
                if weighted_source:
                    source.validate_weighted_resume_state(cursor.get("dataloader_state"), expected_epoch=epoch)
                rng = global_state.get("torch_rng_state")
                if not isinstance(rng, torch.Tensor):
                    raise ValueError("exact dynamic loader resume requires the saved CPU RNG state")
                try:
                    torch.Generator(device="cpu").set_state(rng)
                except (RuntimeError, TypeError) as exc:
                    raise ValueError("invalid CPU RNG state in dynamic loader checkpoint") from exc
                device_rng = global_state.get("device_rng_state")
                if get_device_type() == "cpu" and device_rng is not None:
                    if not isinstance(device_rng, torch.Tensor) or not torch.equal(device_rng, rng):
                        raise ValueError("conflicting CPU and device RNG states in dynamic loader checkpoint")
                if get_device_type() != "cpu" and global_state.get("device_rng_state") is None:
                    raise ValueError("exact dynamic loader resume requires the saved accelerator RNG state")
                if get_device_type() != "cpu" and not callable(getattr(get_torch_device(), "set_rng_state", None)):
                    raise ValueError("the accelerator runtime cannot restore its saved RNG state")
                expected_step = global_step - epoch * args.train_steps
                if expected_step < 0 or expected_step > args.train_steps or cursor.get("step") != expected_step:
                    raise ValueError("dynamic loader cursor and saved epoch position differ")
                if expected_step == 0 or cursor.get("_veomni_resume_phase") != "after_yield":
                    raise ValueError("dynamic loader cursor was not captured at a completed training step")
                if context["background_prefetch"] is not False:
                    raise ValueError("exact dynamic loader resume requires background prefetch to be disabled")
                if global_step > 0 and expected_step == args.train_steps:
                    from datasets import Dataset as HFDataset

                    source = loader._dataloader
                    dataset = getattr(source, "dataset", None)
                    mapping_epoch_source = (
                        type(getattr(source, "sampler", None)) is StatefulDistributedSampler
                        and type(dataset) in (MappingDataset, InterleavedMappingDataset)
                        and type(dataset._data) in (list, tuple, HFDataset)
                    )
                    weighted_epoch_source = type(dataset) is WeightedMultiSourceDataset and bool(dataset._fingerprint)
                    sft_next_epoch = (
                        strict_sft
                        and type(source) is DistributedDataloader
                        and (mapping_epoch_source or weighted_epoch_source)
                        and (
                            not source.persistent_workers
                            or (weighted_epoch_source and dataset.supports_persistent_epoch_cold_resume)
                        )
                        and (source.num_workers == 0 or getattr(source, "in_order", None) is True)
                        and isinstance(cursor.get("dataloader_state"), dict)
                        and bool(cursor["dataloader_state"])
                    )
                    if not sft_next_epoch:
                        raise RuntimeError(
                            "Cannot safely restore dynamic batching at this epoch boundary with the current source "
                            "or worker configuration."
                        )
                    prepared_sft_buffer = loader.prepare_sft_next_epoch_buffer(cursor)
            elif (
                type(loader) is DynamicBatchSizeDataLoader
                and cursor is not None
                and global_step > 0
                and args.train_steps > 0
                and global_step % args.train_steps == 0
            ):
                raise RuntimeError(
                    "Cannot safely restore main-process dynamic batching at an epoch boundary: "
                    "the saved cursor cannot prove the next epoch's buffered samples and source position."
                )
            if isinstance(cursor, dict) and "_veomni_source_exhausted" in cursor:
                from ...data.dynamic_batching import _check_legacy_exhausted_cursor

                if isinstance(self.trainer.train_dataloader, DynamicBatchSizeDataLoader):
                    _check_legacy_exhausted_cursor(cursor)
            from ...data.data_loader import DistributedDataloader

            raw_loader = loader._dataloader if type(loader) is DynamicBatchSizeDataLoader else loader
            if type(raw_loader) is DistributedDataloader and global_step > 0 and cursor is not None:
                from torch.utils.data.distributed import DistributedSampler
                from torchdata.stateful_dataloader.sampler import BatchSampler, StatefulDistributedSampler

                if (
                    type(raw_loader.batch_sampler) is BatchSampler
                    and raw_loader.batch_sampler.sampler is raw_loader.sampler
                    and raw_loader.generator is None
                    and not isinstance(raw_loader.dataset, torch.utils.data.IterableDataset)
                    and hasattr(raw_loader.batch_sampler, "next_yielded")
                    and (
                        type(raw_loader.sampler) is DistributedSampler
                        or (
                            type(loader) is DistributedDataloader
                            and type(raw_loader.sampler) is StatefulDistributedSampler
                            and raw_loader.num_workers > 0
                            and args.train_steps > 0
                            and global_step % args.train_steps == 0
                        )
                    )
                ):
                    raise ValueError(
                        "Exact resume with this torchdata BatchSampler cannot prove the saved epoch; "
                        "use the locked torchdata 0.11 runtime"
                    )
            if (
                isinstance(raw_loader, DistributedDataloader)
                and type(raw_loader) is not DistributedDataloader
                and raw_loader._weighted_resume_dataset is not None
            ):
                raise ValueError("exact multi-source recovery requires the native DistributedDataloader")
            weighted_loader = (
                type(raw_loader) is DistributedDataloader and raw_loader._weighted_resume_dataset is not None
            )
            if weighted_loader and global_step > 0 and not cursor:
                raise ValueError("multi-source trainer checkpoint is missing its data cursor")
            weighted_replay = weighted_loader and cursor is not None
            if weighted_replay:
                replay_timeout = raw_loader.resume_replay_timeout_seconds
                replay_workers = raw_loader.num_workers
                if not strict_sft:
                    raw_cursor = (
                        cursor.get("dataloader_state") if type(loader) is DynamicBatchSizeDataLoader else cursor
                    )
                    raw_loader.validate_weighted_resume_state(raw_cursor)
                if dist.is_initialized() and raw_loader.num_workers == 0:
                    raise ValueError("distributed exact streaming replay requires at least one data worker")
                if dist.is_initialized() and not dist.is_gloo_available():
                    raise RuntimeError("distributed exact streaming replay requires a Gloo control group")
            if strict_sft:
                context = global_state.get("_veomni_dynamic_context")
                saved_epoch = context.get("saved_epoch") if isinstance(context, dict) else None
        except BaseException as exc:
            cursor_error = exc
        default_group = dist.group.WORLD if dist.is_initialized() else None
        raise_if_any_rank_failed(cursor_error, "validating the training data cursor", group=default_group)
        # DiT loads data only on SP rank zero. All ranks must still create the
        # same replay control group and participate in its failure reduction.
        replay_group_timeout = replay_timeout * (replay_workers + 1) + 30 if weighted_replay else 0
        if dist.is_initialized():
            device = "cpu" if dist.get_backend(default_group) == "gloo" else get_device_type()
            timeout_tensor = torch.tensor([replay_group_timeout], dtype=torch.int64, device=device)
            dist.all_reduce(timeout_tensor, op=dist.ReduceOp.MAX, group=default_group)
            replay_group_timeout = int(timeout_tensor.item())
        global_weighted_replay = replay_group_timeout > 0
        _agree_restored_position(
            global_step,
            saved_epoch,
            default_group,
            replay_contract={"weighted": global_weighted_replay},
        )

        def restore_local(action, description, group=default_group):
            if not (coordinated_resume or global_weighted_replay):
                action()
                return
            error = None
            try:
                action()
            except BaseException as exc:
                error = exc
            raise_if_any_rank_failed(error, description, group=group)

        def restore_position():
            self.trainer.state.global_step = global_step
            self._restore_position(global_state)

        restore_local(restore_position, "restoring trainer position")

        channel_loss_state = global_state.get("channel_loss_callback")
        channel_loss_callback = getattr(self.trainer, "channel_loss_callback", None)
        restore_local(
            lambda: channel_loss_callback.load_state_dict(channel_loss_state)
            if channel_loss_state is not None and channel_loss_callback is not None
            else None,
            "restoring channel-loss state",
        )

        offline_cache_writer_state = global_state.get("offline_cache_writer")
        offline_cache_writer = getattr(self.trainer, "offline_cache_writer", None)
        restore_local(
            lambda: offline_cache_writer.load_state_dict(offline_cache_writer_state)
            if offline_cache_writer_state is not None and offline_cache_writer is not None
            else None,
            "restoring offline-cache state",
        )

        offline_runtime = _offline_condition_runtime(self.trainer)
        restore_local(
            lambda: offline_runtime.load_offline_condition_state(global_state["_veomni_offline_condition"])
            if offline_runtime is not None
            else None,
            "restoring offline condition state",
        )

        def supports_native_iterator_rebuild(loader):
            from torch.utils.data.distributed import DistributedSampler
            from torchdata.stateful_dataloader.sampler import BatchSampler, StatefulDistributedSampler

            if type(loader) is not DistributedDataloader:
                return False
            if loader.generator is not None:
                return False
            if loader._weighted_resume_dataset is not None:
                return True
            return (
                not isinstance(loader.dataset, torch.utils.data.IterableDataset)
                and type(loader.sampler) in (DistributedSampler, StatefulDistributedSampler)
                and type(loader.batch_sampler) is BatchSampler
                and loader.batch_sampler.sampler is loader.sampler
            )

        def restore_loader():
            loader = self.trainer.train_dataloader
            if loader is None or cursor is None:
                return
            if strict_sft and type(loader) is DynamicBatchSizeDataLoader:
                loader._strict_resume_contract = True
            if self.trainer.start_step:
                from torch.utils.data.distributed import DistributedSampler
                from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

                if (
                    type(loader) is DynamicBatchSizeDataLoader
                    and type(loader._dataloader) is DistributedDataloader
                    and type(loader._dataloader.sampler) is StatefulDistributedSampler
                ) or (
                    supports_native_iterator_rebuild(loader)
                    and type(loader.sampler) in (DistributedSampler, StatefulDistributedSampler)
                ):
                    loader.set_epoch(self.trainer.start_epoch)
            if sft_next_epoch:
                loader.load_sft_next_epoch_buffer(prepared_sft_buffer)
                if weighted_replay and raw_loader.persistent_workers:
                    loader.set_epoch(self.trainer.start_epoch)
                    raw_loader.prime_persistent_epoch_for_resume()
            else:
                prepare_epoch = getattr(loader, "prepare_resume_epoch", None)
                if self.trainer.start_step != 0 and callable(prepare_epoch):
                    prepare_epoch(self.trainer.start_epoch)
                loader.load_state_dict(cursor)
                if supports_native_iterator_rebuild(loader) and (
                    self.trainer.start_step != 0 or (global_step == 0 and bool(cursor))
                ):
                    # Recreating a StatefulDataLoader iterator draws a base
                    # seed.  Rebuild it before restoring the checkpoint RNG,
                    # then let the training loop consume that same iterator.
                    loader.prime_restored_iterator()

        replay_group = None
        try:
            if global_weighted_replay and dist.is_initialized():
                replay_group = dist.new_group(backend="gloo", timeout=timedelta(seconds=replay_group_timeout))
            restore_local(
                restore_loader,
                "restoring the training data cursor",
                group=replay_group if replay_group is not None else default_group,
            )
        finally:
            if replay_group is not None:
                dist.destroy_process_group(replay_group)
        restore_local(
            lambda: self.trainer.environ_meter.load_state_dict(global_state["environ_meter"])
            if global_state.get("environ_meter") is not None
            else None,
            "restoring training meter",
        )

        def prime_epoch_loader(*, native):
            loader = self.trainer.train_dataloader
            supported_native = supports_native_iterator_rebuild(loader)
            if (
                strict_sft
                or self.trainer.start_step != 0
                or sft_next_epoch
                or loader is None
                or native != supported_native
                or (native and global_step == 0 and not cursor)
                or (native and global_step == 0 and loader._preloaded_resume_iterator is not None)
                or (cursor is not None and getattr(loader, "_veomni_resume_iterator_prepared", False) is True)
            ):
                return
            iter(loader)
            if (
                native
                and global_step > 0
                and cursor is not None
                and type(loader) is DistributedDataloader
                and not isinstance(loader.dataset, torch.utils.data.IterableDataset)
            ):
                from torchdata.stateful_dataloader.sampler import BatchSampler, StatefulDistributedSampler

                if type(loader.batch_sampler) is BatchSampler and loader.batch_sampler.sampler is loader.sampler:
                    # Loading the old iterator installs a lazy sampler cursor.
                    # The training loop starts a new epoch, not that cursor.
                    if type(loader.sampler) is StatefulDistributedSampler:
                        loader.sampler.load_state_dict({"yielded": 0})
                    # torchdata 0.9/0.10 additionally cache the old epoch's
                    # batch-sampler cursor; 0.11 moved it to the iterator.
                    if hasattr(loader.batch_sampler, "next_yielded"):
                        loader.batch_sampler.next_yielded = 0

        restore_local(lambda: prime_epoch_loader(native=True), "initializing the native data iterator")

        def restore_rng():
            rng_state = global_state.get("torch_rng_state")
            if rng_state is not None:
                torch.set_rng_state(rng_state)
            set_device_rng_state(global_state.get("device_rng_state"))

        restore_local(restore_rng, "restoring training RNG")
        restore_local(lambda: prime_epoch_loader(native=False), "initializing the custom data iterator")
        if sft_next_epoch:
            # The live loader now points at the next epoch. If train_end exports
            # immediately without a step, serialize the original boundary
            # cursor rather than overwriting it with an unconsumed new epoch.
            self._unadvanced_boundary_state = global_state

        legacy_cursor_proven = True
        if has_legacy:
            error = None
            try:
                cpu_rng = global_state.get("torch_rng_state")
                device_rng = global_state.get("device_rng_state")
                if get_device_type() == "cpu":
                    device_proven = device_rng is None or (
                        torch.is_tensor(cpu_rng) and torch.is_tensor(device_rng) and torch.equal(cpu_rng, device_rng)
                    )
                else:
                    device_proven = device_rng is not None and callable(
                        getattr(get_torch_device(), "set_rng_state", None)
                    )
                loader = self.trainer.train_dataloader
                cursor_proven = loader is None or (isinstance(cursor, dict) and (global_step == 0 or bool(cursor)))
                legacy_cursor_proven = torch.is_tensor(cpu_rng) and device_proven and cursor_proven
            except BaseException as exc:
                error = exc
            raise_if_any_rank_failed(error, "checking legacy trainer state completeness")
            if dist.is_initialized():
                proofs = [None] * dist.get_world_size()
                dist.all_gather_object(proofs, legacy_cursor_proven)
                legacy_cursor_proven = all(proofs)
            if not legacy_cursor_proven:
                self._last_saved_step = -1
                if strict_optimizer:
                    raise RuntimeError("Mixed optimizer resume lacks proven legacy trainer RNG or cursor state")
        if requires_manifest:
            self._confirm_same_output_checkpoint(
                global_step,
                load_path,
                checkpoints,
                generations,
                legacy_checkpoints,
                unknown_checkpoints,
                legacy_cursor_proven,
            )

        logger.info_rank0(
            f"Restored trainer state from {state_path} (global_step={self.trainer.state.global_step}, "
            f"start_epoch={self.trainer.start_epoch}, start_step={self.trainer.start_step})."
        )
        return global_state

    def _confirm_same_output_checkpoint(
        self,
        step,
        load_path,
        checkpoints,
        generations,
        legacy_checkpoints=(),
        unknown_checkpoints=(),
        legacy_cursor_proven=True,
    ):
        """Reuse a proven checkpoint only at its original output location."""
        has_legacy = bool(legacy_checkpoints)
        same_output, error = False, None
        try:
            save_root = getattr(self.trainer.args.train.checkpoint, "save_path", None)
            same_output = bool(save_root and layout.same_checkpoint_path(layout.step_dir(save_root, step), load_path))
        except BaseException as exc:
            error = exc
        raise_if_any_rank_failed(error, "checking restored checkpoint output path")
        # Resolving symlinks and mount visibility is an actual filesystem
        # result and must agree before any rank enters the receipt collectives.
        if dist.is_initialized():
            decisions = [None] * dist.get_world_size()
            dist.all_gather_object(decisions, same_output)
            if any(decision != same_output for decision in decisions):
                raise RuntimeError("Restored checkpoint output path differs across ranks")
        if not same_output:
            return
        if has_legacy:
            if not legacy_cursor_proven:
                raise RuntimeError(
                    "Cannot safely reuse a legacy checkpoint without proven trainer RNG and cursor state; "
                    "use a different output directory."
                )
            complete, error = False, None
            try:
                manifest = layout.read_manifest(load_path)
                complete = bool(
                    isinstance(manifest, dict)
                    and layout.checkpoint_is_complete(load_path)
                    and manifest.get("model_state", True) is True
                    and manifest.get("global_step") == step
                    and manifest.get("world_size") == self.trainer.args.train.world_size
                )
            except BaseException as exc:
                error = exc
            raise_if_any_rank_failed(error, "checking legacy checkpoint completeness")
            if not complete:
                self._last_saved_step = -1
                error = RuntimeError(
                    "Cannot safely reuse an incomplete legacy checkpoint in its output directory; "
                    "use a different output directory."
                )
            raise_if_any_rank_failed(error, "checking legacy checkpoint completeness")
        error = None
        try:
            if unknown_checkpoints:
                raise RuntimeError(f"Checkpoint providers cannot confirm optimizer identity: {unknown_checkpoints}")
            for name, checkpoint in checkpoints:
                loaded_path = getattr(checkpoint, "_loaded_checkpoint_path", None)
                if loaded_path is None or not layout.same_checkpoint_path(loaded_path, load_path):
                    raise RuntimeError("Optimizer owner restored from a different checkpoint path")
                confirm = getattr(type(checkpoint), "confirm_loaded_checkpoint_for_reuse", None)
                if not callable(confirm):
                    raise RuntimeError("Strict checkpoint provider cannot confirm restored optimizer identity")
                confirm(checkpoint, step, generations[name])
            for _, checkpoint in legacy_checkpoints:
                checkpoint.confirm_legacy_loaded_checkpoint_for_reuse(step, load_path)
        except BaseException as exc:
            error = exc
        try:
            raise_if_any_rank_failed(error, "confirming restored optimizer checkpoint")
        except BaseException:
            for _, checkpoint in (*checkpoints, *legacy_checkpoints):
                invalidate = getattr(checkpoint, "_invalidate_saved_receipt", None)
                if callable(invalidate):
                    invalidate()
                else:
                    checkpoint._last_saved_step = -1
                    checkpoint._last_saved_optimizer_generation = None
            raise
        self._last_saved_step = step
        from .checkpoint_callback import CheckpointCallback

        callback = getattr(self.trainer, "checkpoint_callback", None)
        if isinstance(callback, CheckpointCallback):
            callback._last_dcp_step = step

    def _restore_position(self, global_state: Dict[str, Any]) -> None:
        args: "VeOmniArguments" = self.trainer.args
        global_step = global_state["global_step"]
        self.trainer.start_epoch = global_step // args.train_steps
        self.trainer.start_step = global_step % args.train_steps


__all__ = ["GlobalStateCallback"]
