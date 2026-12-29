import argparse
import copy
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from functools import partial
from typing import Any, Dict, List, Literal, cast
from unittest.mock import patch


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


import numpy as np
import pytest
import torch
import torch.distributed as dist
import yaml
from tools import resolve_ops_overrides
from torch.utils.data import IterableDataset
from utils import (
    DummyDataset,
    FakeModelRuntime,
    StepAwareResumeGlobalStateCallback,
    compare_global_batch,
    compare_metrics,
    mock_empty_cache,
    setup_test_distributed,
)

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments import VeOmniArguments, parse_args
from veomni.data import build_dataloader
from veomni.data.dataset import WeightedMultiSourceDataset
from veomni.distributed.parallel_state import get_parallel_state
from veomni.trainer.base import BaseTrainer
from veomni.trainer.callbacks import Callback, TrainerState
from veomni.utils import helper
from veomni.utils.constants import IGNORE_INDEX
from veomni.utils.dist_utils import all_reduce
from veomni.utils.helper import get_cache_dir


_CI_LAUNCH = LaunchSpec(nproc=2)


logger = helper.create_logger(__name__)


def _torch_shm_manager_executable() -> bool:
    torch_dir = os.path.dirname(torch.__file__)
    shm_manager = os.path.join(torch_dir, "bin", "torch_shm_manager")
    return os.path.exists(shm_manager) and os.access(shm_manager, os.X_OK)


class MockIterableDataset(IterableDataset):
    def __init__(self, data, name="mock"):
        self.data = list(data)
        self.name = name
        self._state = {"consumed": 0}

    def __iter__(self):
        for item in self.data:
            self._state["consumed"] += 1
            yield item

    def state_dict(self):
        return dict(self._state)

    def load_state_dict(self, state):
        self._state = dict(state)


def _convert_list_to_tensor_fn(sample: Dict[str, Any], max_seq_len: int, **kwargs) -> Dict[str, Any]:
    """Convert list fields in the sample to truncated tensors."""
    converted = {}
    for k, v in sample.items():
        if isinstance(v, list):
            converted[k] = torch.tensor(v[:max_seq_len], dtype=torch.long)
        else:
            converted[k] = v
    return converted


class TrainerTest(BaseTrainer):
    gt_data_list: List[List[Dict[str, Any]]] = []
    pred_data_list: List[List[Dict[str, Any]]] = []
    golden_env_metrics: Dict[str, Any] = {}
    resume_dcp_path: str
    tmp_yaml_path: str

    save_epoch, save_step = 1, None
    is_resume_train: bool = False
    multisource_names = ["dataset_a", "dataset_b"]
    multisource_weights = [0.5, 0.5]

    def _setup(self, args):
        device, _ = setup_test_distributed(args)

        self.multisource_datasets = [DummyDataset(size=100, dataset_name=name) for name in self.multisource_names]
        self.multisource_paths = [dataset.save_path for dataset in self.multisource_datasets]

        multisource_config = dict(
            sources=self.multisource_paths,
            names=self.multisource_names,
            schedule=[dict(schedule_type="const", weights=self.multisource_weights)],
            level="token",
            stopping_strategy="all_exhausted",
            upstream_sharded=False,
        )
        self.tmp_train_path = os.path.join(get_cache_dir("./tmp_train_path.yaml"), "tmp_train_path.yaml")
        if dist.get_rank() == 0:
            with open(self.tmp_train_path, "w") as f:
                yaml.safe_dump(multisource_config, f)
        if dist.is_initialized():
            dist.barrier()

        self.args.data.train_path = self.tmp_train_path
        self.args.data.enable_multisource = True
        self.args.data.dataset_name = "veomni_weighted_multisource"

        self.args.train.num_train_epochs = 3

        # The HF streaming shuffle buffer is not checkpointed, so a resumed run
        # would see different samples from the original one.
        self.args.data.dataloader.shuffle = False
        self.args.data.resume_input_contract = "sha256:" + "a" * 64
        self.args.data.resume_input_deterministic = True
        return device

    def _build_model_runtime(self):
        return FakeModelRuntime(self.args.model, train=self.args.train)

    def _build_data_transform(self):
        self.data_transform = partial(_convert_list_to_tensor_fn, max_seq_len=self.args.data.max_seq_len)

    def _build_dataset(self):
        super()._build_dataset()

        dist.barrier()

        state = cast(WeightedMultiSourceDataset, self.train_dataset).state_dict()
        assert state["version"] == 1
        assert state["topology"]["stopping_strategy"] == "all_exhausted"
        assert state["topology"]["level"] == "token"
        assert state["topology"]["source_names"] == self.multisource_names
        source_ids = state["topology"]["source_ids"]
        assert len(source_ids) == len(self.multisource_names)
        assert len(set(source_ids)) == len(source_ids)
        assert sorted(state["runtime"]["avg_len_sum"].keys()) == sorted(source_ids)
        assert sorted(state["runtime"]["avg_len_count"].keys()) == sorted(source_ids)
        assert sorted(state["runtime"]["dataset_states"].keys()) == sorted(source_ids)

        self.args.compute_train_steps(dataset_length=None)
        self.train_steps = self.args.train_steps
        self.save_step = self.train_steps - 2

    def _build_dataloader(self):
        args = self.args
        global_batch_size = cast(int, args.train.global_batch_size)
        self.train_dataloader = build_dataloader(
            dataloader_type="native",
            dataset=self.train_dataset,
            micro_batch_size=args.train.micro_batch_size,
            global_batch_size=global_batch_size,
            dataloader_batch_size=args.train.dataloader_batch_size,
            max_seq_len=args.data.max_seq_len,
            train_steps=args.train_steps,
            dyn_bsz=args.train.dyn_bsz,
            dyn_bsz_runtime=args.train.dyn_bsz_runtime,
            dyn_bsz_count_mode=args.train.dyn_bsz_count_mode,
            dyn_bsz_physical_overflow_ratio=args.train.dyn_bsz_physical_overflow_ratio,
            bsz_warmup_ratio=args.train.bsz_warmup_ratio,
            dyn_bsz_buffer_size=1,
            dyn_bsz_dataset_save_by_idx=False,
            num_workers=1,
            drop_last=args.data.dataloader.drop_last,
            # Force pin_memory=False: on NPU the pin_memory background thread
            # races with HCCL teardown (triggered inside destroy_distributed)
            # and aborts the process with SIGABRT. The test uses DummyDataset
            # so pin_memory provides no benefit anyway.
            pin_memory=False,
            prefetch_factor=args.data.dataloader.prefetch_factor,
        )

    def _build_lr_scheduler(self):
        self.model.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(self.model.optimizer, lambda _: 1.0)

    def _build_training_context(self, model=None):
        self.model_fwd_context = nullcontext()
        self.model_bwd_context = nullcontext()

    def _init_callbacks(self):
        self.environ_meter_callback = EnvironMeterCallbackTest(self)
        self.global_state_callback = StepAwareResumeGlobalStateCallback(self)
        self.check_callback = CheckCallback(self)
        self.state = TrainerState()

    def on_train_begin(self):
        self.environ_meter_callback.on_train_begin(self.state)
        self.global_state_callback.on_train_begin(self.state)
        self.check_callback.on_train_begin(self.state)

    def on_train_end(self):
        self.environ_meter_callback.on_train_end(self.state)
        self.global_state_callback.on_train_end(self.state)
        self.check_callback.on_train_end(self.state)

    def on_epoch_begin(self):
        self.state.curr_step = self.start_step - 1
        self.environ_meter_callback.on_epoch_begin(self.state)
        self.global_state_callback.on_epoch_begin(self.state)
        self.check_callback.on_epoch_begin(self.state)

    def on_epoch_end(self):
        self.environ_meter_callback.on_epoch_end(self.state)
        self.global_state_callback.on_epoch_end(self.state)
        self.check_callback.on_epoch_end(self.state)

    def on_step_begin(self, micro_batches: List[Dict[str, Any]] = None, **kwargs) -> None:
        # we need to put the check callback before environ meter callback because the later one will remove 'ds_idx' and 'source_name' from it
        self.check_callback.on_step_begin(self.state, micro_batches=micro_batches)
        self.environ_meter_callback.on_step_begin(self.state, micro_batches=micro_batches)
        self.global_state_callback.on_step_begin(self.state, micro_batches=micro_batches)

    def on_step_end(self, loss: float, loss_dict: Dict[str, float], grad_norm: float, **kwargs) -> None:
        self.environ_meter_callback.on_step_end(self.state, loss=loss, loss_dict=loss_dict, grad_norm=grad_norm)
        if not self.is_resume_train and self.state.epoch == self.save_epoch and self.state.curr_step == self.save_step:
            self.save_dcp(self.state)
            self.wait_for_pending_save()
        self.global_state_callback.on_step_end(self.state, loss=loss, loss_dict=loss_dict, grad_norm=grad_norm)
        self.check_callback.on_step_end(self.state, loss=loss, loss_dict=loss_dict, grad_norm=grad_norm)

    def train_step(self, data_iterator: Any) -> Dict[str, float]:
        self.state.global_step += 1
        self.state.curr_step += 1
        micro_batches: List[Dict[str, Any]] = next(data_iterator)
        self.on_step_begin(micro_batches=micro_batches)
        self.on_step_end(loss=0.0, loss_dict={}, grad_norm=0.0)

    def resume_train(self):
        self.is_resume_train = True
        self._build_dataset()
        self._build_dataloader()
        self.load()
        super().train()

    def destroy_distributed(self):
        if self.is_resume_train:
            super().destroy_distributed()


class EnvironMeterCallbackTest(Callback):
    trainer: TrainerTest

    def __init__(self, trainer: TrainerTest) -> None:
        super().__init__(trainer)
        args = self.trainer.args
        self.trainer.environ_meter = helper.EnvironMeter(
            config=trainer.model.model_config,
            global_batch_size=args.train.global_batch_size,
            empty_cache_steps=args.train.empty_cache_steps,
            enable_multisource=args.data.enable_multisource,
            dataloader=trainer.train_dataloader,
            data_path=trainer.tmp_train_path,
            gc_steps=args.train.gc_steps,
        )

    def on_step_begin(self, state: TrainerState, micro_batches: List[Dict[str, Any]] = None, **kwargs) -> None:
        for micro_batch in micro_batches:
            self.trainer.environ_meter.add(micro_batch)
        self.start_time = time.time()

    def on_step_end(
        self, state: TrainerState, loss: float, loss_dict: Dict[str, float], grad_norm: float, **kwargs
    ) -> None:
        delta_time = time.time() - self.start_time
        try:
            step_env_metrics = self.trainer.environ_meter.step(delta_time, global_step=state.global_step)
        except AttributeError as e:
            logger.warning(f"[rank{self.trainer.args.train.global_rank}] Skipping metrics: {e}")
            step_env_metrics = {}

        step_train_metrics = {"total_loss": loss}
        step_train_metrics.update(loss_dict)
        step_train_metrics["grad_norm"] = grad_norm
        step_train_metrics = {
            f"training/{k}": all_reduce(v, group=get_parallel_state().fsdp_group)
            for k, v in step_train_metrics.items()
        }
        step_train_metrics["training/lr"] = max(self.trainer.model.lr_scheduler.get_last_lr())

        step_env_metrics.update(step_train_metrics)
        self.trainer.step_train_metrics = step_train_metrics
        self.trainer.step_env_metrics = step_env_metrics


class CheckCallback(Callback):
    trainer: TrainerTest

    def on_step_begin(self, state: TrainerState, micro_batches: List[Dict[str, Any]] = None, **kwargs) -> None:
        if state.global_step == 1:
            helper.print_example(example=micro_batches[0], rank=self.trainer.args.train.local_rank)
            for micro_batch in micro_batches:
                assert "ds_idx" in micro_batch
                assert "source_name" in micro_batch
                source_name = micro_batch["source_name"]
                if isinstance(source_name, list):
                    assert all(name in self.trainer.multisource_names for name in source_name)
                else:
                    assert source_name in self.trainer.multisource_names
                ds_idx = micro_batch["ds_idx"]
                if isinstance(ds_idx, torch.Tensor):
                    assert torch.all((ds_idx >= 0) & (ds_idx < len(self.trainer.multisource_names)))
                elif isinstance(ds_idx, list):
                    assert all(0 <= int(idx) < len(self.trainer.multisource_names) for idx in ds_idx)
                else:
                    assert 0 <= int(ds_idx) < len(self.trainer.multisource_names)
                assert micro_batch["attention_mask"].shape[-1] == micro_batch["input_ids"].shape[-1]
                assert micro_batch["labels"].shape[-1] == micro_batch["input_ids"].shape[-1]
                assert torch.all(micro_batch["attention_mask"] == 1)
                assert torch.all(
                    (micro_batch["labels"] == IGNORE_INDEX) | (micro_batch["labels"] == micro_batch["input_ids"])
                )

        if state.epoch == self.trainer.save_epoch and state.curr_step > self.trainer.save_step:
            if not self.trainer.is_resume_train:
                self.trainer.gt_data_list.append(micro_batches)
            else:
                self.trainer.pred_data_list.append(micro_batches)

    def on_train_end(self, state: TrainerState, **kwargs) -> None:
        if self.trainer.is_resume_train:
            assert len(self.trainer.gt_data_list) == len(self.trainer.pred_data_list), (
                f"Batch count mismatch: gt={len(self.trainer.gt_data_list)}, pred={len(self.trainer.pred_data_list)}"
            )

            """
            gt_data_list_output = [
                [(list(set(micro_batch["input_ids"].tolist()[0])), micro_batch.get("ds_idx", None))
                for micro_batch in micro_batches
                ]
                for micro_batches in self.trainer.gt_data_list
            ]
            pred_data_list_output = [
                [(list(set(micro_batch["input_ids"].tolist()[0])), micro_batch.get("ds_idx", None))
                for micro_batch in micro_batches
                ]
                for micro_batches in self.trainer.pred_data_list
            ]
            logger.error(f"[rank{self.trainer.args.train.global_rank}] gt_data_list_output: {gt_data_list_output}")
            logger.error(f"[rank{self.trainer.args.train.global_rank}] pred_data_list_output: {pred_data_list_output}")
            """
            compare_global_batch(self.trainer.gt_data_list, self.trainer.pred_data_list)

            metrics = self.trainer.step_env_metrics
            metrics_resume = self.trainer.golden_env_metrics
            compare_metrics(metrics, metrics_resume)

            logger.info_rank0(
                "dataset_a: "
                f"{metrics.get('multi_source/consumed_chunk_num/dataset_a', 0)} "
                f"dataset_b: {metrics.get('multi_source/consumed_chunk_num/dataset_b', 0)}"
            )

            if dist.is_initialized():
                dist.barrier()

            if (not dist.is_initialized() or dist.get_rank() == 0) and os.path.exists(self.trainer.tmp_train_path):
                os.remove(self.trainer.tmp_train_path)
        else:
            self.trainer.golden_env_metrics = copy.deepcopy(self.trainer.step_env_metrics)


def _main_distributed_test():
    """Entry point for the distributed test launched by ``torchrun``."""
    _parser = argparse.ArgumentParser()
    _, remaining_argv = _parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining_argv

    # Patch empty_cache to avoid AttributeError on CPU.
    with patch("veomni.utils.device.empty_cache", mock_empty_cache):
        args = parse_args(VeOmniArguments)
        trainer = TrainerTest(args)
        trainer.train()
        assert trainer.args.train.checkpoint.load_path is not None
        trainer.resume_train()


def _make_simple_dataset(
    datasets,
    weights,
    level="sample",
    stopping_strategy: Literal["first_exhausted", "all_exhausted", "never_exhausted"] = "first_exhausted",
    source_names=None,
    source_ids=None,
):
    return WeightedMultiSourceDataset(
        datasets=datasets,
        weights=weights,
        seed=123,
        level=level,
        sample_token_len_fn=None,
        source_names=source_names,
        source_ids=source_ids,
        upstream_sharded=False,
        stopping_strategy=stopping_strategy,
    )


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_state_dict_structure():
    ds1 = MockIterableDataset([{"input_ids": [1, 2]}], name="a")
    ds2 = MockIterableDataset([{"input_ids": [3, 4, 5]}], name="b")
    dataset = _make_simple_dataset(
        datasets=[ds1, ds2],
        weights=[0.5, 0.5],
        level="token",
        stopping_strategy="all_exhausted",
        source_names=["a", "b"],
        source_ids=["id_a", "id_b"],
    )
    state = dataset.state_dict()
    assert state["version"] == 1
    assert state["topology"]["source_ids"] == ["id_a", "id_b"]
    assert sorted(state["runtime"]["avg_len_sum"].keys()) == ["id_a", "id_b"]
    assert sorted(state["runtime"]["avg_len_count"].keys()) == ["id_a", "id_b"]
    assert sorted(state["runtime"]["dataset_states"].keys()) == ["id_a", "id_b"]
    assert sorted(state["runtime"]["exhausted"].keys()) == ["id_a", "id_b"]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_exhausted_state_save_restore_and_elastic():
    """Test exhausted state save/restore with elastic source add/remove scenarios."""
    # Scenario 1: Basic save and restore
    ds1 = MockIterableDataset([{"input_ids": [1]}], name="a")
    ds2 = MockIterableDataset([{"input_ids": [2]}, {"input_ids": [3]}], name="b")
    dataset = _make_simple_dataset(
        datasets=[ds1, ds2],
        weights=[0.5, 0.5],
        stopping_strategy="all_exhausted",
        source_ids=["id_a", "id_b"],
    )
    dataset._exhausted = [True, False]
    state = dataset.state_dict()
    assert state["runtime"]["exhausted"] == {"id_a": True, "id_b": False}

    # Restore to same structure
    ds1_new = MockIterableDataset([{"input_ids": [1]}], name="a")
    ds2_new = MockIterableDataset([{"input_ids": [2]}, {"input_ids": [3]}], name="b")
    dataset_new = _make_simple_dataset(
        datasets=[ds1_new, ds2_new],
        weights=[0.5, 0.5],
        stopping_strategy="all_exhausted",
        source_ids=["id_a", "id_b"],
    )
    # The mock does not attest source identity; this tests explicit non-exact
    # migration rather than the strict continuation contract.
    dataset_new.load_state_dict(state, reconcile_policy="allow_add_remove")
    assert dataset_new._exhausted == [True, False]

    # Scenario 2: Add a new source - new source should default to False
    ds1_new2 = MockIterableDataset([{"input_ids": [1]}], name="a")
    ds2_new2 = MockIterableDataset([{"input_ids": [2]}, {"input_ids": [3]}], name="b")
    ds3_new = MockIterableDataset([{"input_ids": [4]}], name="c")
    dataset_with_new = _make_simple_dataset(
        datasets=[ds1_new2, ds2_new2, ds3_new],
        weights=[0.3, 0.3, 0.4],
        stopping_strategy="all_exhausted",
        source_ids=["id_a", "id_b", "id_c"],
    )
    dataset_with_new.load_state_dict(state, reconcile_policy="allow_add")
    assert dataset_with_new._exhausted == [True, False, False]

    # Scenario 3: Remove a source - only remaining sources' states preserved
    ds1_new3 = MockIterableDataset([{"input_ids": [1]}], name="a")
    dataset_removed = _make_simple_dataset(
        datasets=[ds1_new3],
        weights=[1.0],
        stopping_strategy="all_exhausted",
        source_ids=["id_a"],
    )
    dataset_removed.load_state_dict(state, reconcile_policy="allow_add_remove")
    assert dataset_removed._exhausted == [True]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_exhausted_state_backward_compatible():
    """Test that loading old checkpoint without exhausted field defaults to all False."""
    ds1 = MockIterableDataset([{"input_ids": [1]}], name="a")
    ds2 = MockIterableDataset([{"input_ids": [2]}], name="b")
    dataset = _make_simple_dataset(
        datasets=[ds1, ds2],
        weights=[0.5, 0.5],
        stopping_strategy="all_exhausted",
        source_ids=["id_a", "id_b"],
    )

    # Simulate old checkpoint without exhausted field
    old_state = {
        "topology": {"source_ids": ["id_a", "id_b"]},
        "runtime": {
            "random_state": np.random.RandomState(42).get_state(),
            "avg_len_sum": {"id_a": 1.0, "id_b": 2.0},
            "avg_len_count": {"id_a": 1, "id_b": 2},
            "dataset_states": {"id_a": {"consumed": 1}, "id_b": {"consumed": 2}},
        },
    }

    # A caller may explicitly migrate old metadata without claiming exact order.
    dataset.load_state_dict(old_state, reconcile_policy="allow_add_remove")
    assert dataset._exhausted == [False, False]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_elastic_load_add_source():
    ds1 = MockIterableDataset([{"input_ids": [1]}], name="a")
    ds2 = MockIterableDataset([{"input_ids": [2]}], name="b")
    dataset = _make_simple_dataset(
        datasets=[ds1, ds2],
        weights=[0.5, 0.5],
        source_ids=["id_a", "id_b"],
    )
    next(iter(dataset))
    state = dataset.state_dict()
    ds3 = MockIterableDataset([{"input_ids": [3]}], name="c")
    dataset_new = _make_simple_dataset(
        datasets=[ds1, ds2, ds3],
        weights=[0.3, 0.3, 0.4],
        source_ids=["id_a", "id_b", "id_c"],
    )
    dataset_new.load_state_dict(state, reconcile_policy="allow_add")
    assert ds1.state_dict()["consumed"] >= 1


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_elastic_load_remove_source():
    ds1 = MockIterableDataset([{"input_ids": [1]}], name="a")
    ds2 = MockIterableDataset([{"input_ids": [2]}], name="b")
    dataset = _make_simple_dataset(
        datasets=[ds1, ds2],
        weights=[0.5, 0.5],
        source_ids=["id_a", "id_b"],
    )
    next(iter(dataset))
    state = dataset.state_dict()
    dataset_new = _make_simple_dataset(
        datasets=[ds1],
        weights=[1.0],
        source_ids=["id_a"],
    )
    dataset_new.load_state_dict(state, reconcile_policy="allow_add_remove")
    assert ds1.state_dict()["consumed"] >= 1


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_elastic_load_strict_policy():
    ds1 = MockIterableDataset([{"input_ids": [1]}], name="a")
    ds2 = MockIterableDataset([{"input_ids": [2]}], name="b")
    dataset = _make_simple_dataset(
        datasets=[ds1, ds2],
        weights=[0.5, 0.5],
        source_ids=["id_a", "id_b"],
    )
    state = dataset.state_dict()
    dataset_new = _make_simple_dataset(
        datasets=[ds1],
        weights=[1.0],
        source_ids=["id_a"],
    )
    with pytest.raises(ValueError):
        dataset_new.load_state_dict(state, reconcile_policy="strict")


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_stopping_strategy_first_exhausted():
    ds1 = MockIterableDataset([{"input_ids": [1]}], name="a")
    ds2 = MockIterableDataset([{"input_ids": [2]}], name="b")
    dataset = _make_simple_dataset(
        datasets=[ds1, ds2],
        weights=[0.5, 0.5],
        source_ids=["id_a", "id_b"],
        stopping_strategy="first_exhausted",
    )
    dataset._iters = [iter(ds1), iter(ds2)]
    dataset._exhausted = [False, False]
    first = dataset._next_sample(0)
    assert first["input_ids"] == [1]
    with pytest.raises(StopIteration):
        dataset._next_sample(0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_stopping_strategy_all_exhausted():
    ds1 = MockIterableDataset([{"input_ids": [1]}], name="a")
    ds2 = MockIterableDataset([{"input_ids": [2]}], name="b")
    dataset = _make_simple_dataset(
        datasets=[ds1, ds2],
        weights=[0.5, 0.5],
        source_ids=["id_a", "id_b"],
        stopping_strategy="all_exhausted",
    )
    dataset._iters = [iter(ds1), iter(ds2)]
    dataset._exhausted = [False, False]
    first = dataset._next_sample(0)
    second = dataset._next_sample(0)
    assert first["input_ids"] == [1]
    assert second["input_ids"] == [1]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_stopping_strategy_never_exhausted():
    ds1 = MockIterableDataset([{"input_ids": [1]}], name="a")
    ds2 = MockIterableDataset([{"input_ids": [2]}], name="b")
    dataset = _make_simple_dataset(
        datasets=[ds1, ds2],
        weights=[0.5, 0.5],
        source_ids=["id_a", "id_b"],
        stopping_strategy="never_exhausted",
    )
    dataset._iters = [iter(ds1), iter(ds2)]
    dataset._exhausted = [False, False]
    first = dataset._next_sample(0)
    second = dataset._next_sample(0)
    assert first["input_ids"] == [1]
    assert second["input_ids"] == [1]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_reset_advances_subdataset_epoch_and_checkpoints_reset_counts():
    class _EpochTrackingStream(MockIterableDataset):
        def __init__(self, data, name):
            super().__init__(data, name=name)
            self.epochs = []

        def set_epoch(self, epoch: int):
            self.epochs.append(epoch)

    ds1 = _EpochTrackingStream([{"input_ids": [1]}], name="a")
    ds2 = _EpochTrackingStream([{"input_ids": [2]}], name="b")
    dataset = _make_simple_dataset(
        datasets=[ds1, ds2],
        weights=[0.5, 0.5],
        source_ids=["id_a", "id_b"],
        stopping_strategy="never_exhausted",
    )
    dataset.set_epoch(5)
    assert ds1.epochs == [5]
    assert ds2.epochs == [5]

    dataset._iters = [iter(ds1), iter(ds2)]
    assert dataset._next_sample(0)["input_ids"] == [1]
    assert dataset._next_sample(0)["input_ids"] == [1]
    assert dataset._next_sample(0)["input_ids"] == [1]
    assert dataset._reset_counts == [2, 0]
    assert ds1.epochs == [5, 6, 7]

    # Save/restore preserves reset_counts and reconciles added/removed sources.
    dataset._sampling_initialized = True
    state = dataset.state_dict()
    assert state["runtime"]["reset_counts"] == {"id_a": 2, "id_b": 0}

    restored_ds1 = _EpochTrackingStream([{"input_ids": [1]}], name="a")
    restored_ds2 = _EpochTrackingStream([{"input_ids": [2]}], name="b")
    restored = _make_simple_dataset(
        datasets=[restored_ds1, restored_ds2],
        weights=[0.5, 0.5],
        source_ids=["id_a", "id_b"],
        stopping_strategy="never_exhausted",
    )
    # StatefulDataLoader resume order: set_epoch(epoch) runs before deferred load_state_dict() -> iter().
    restored.set_epoch(5)
    restored.load_state_dict(state, reconcile_policy="warn_only")
    assert restored._reset_counts == [2, 0]
    next(iter(restored))
    assert restored_ds1.epochs[-1] == 7
    assert restored_ds2.epochs[-1] == 5

    # Direct load_state_dict() -> set_epoch(epoch) -> iter() order also restores epoch + reset_count.
    restored_ds1_b = _EpochTrackingStream([{"input_ids": [1]}], name="a")
    restored_ds2_b = _EpochTrackingStream([{"input_ids": [2]}], name="b")
    restored_b = _make_simple_dataset(
        datasets=[restored_ds1_b, restored_ds2_b],
        weights=[0.5, 0.5],
        source_ids=["id_a", "id_b"],
        stopping_strategy="never_exhausted",
    )
    restored_b.load_state_dict(state, reconcile_policy="warn_only")
    restored_b.set_epoch(5)
    next(iter(restored_b))
    assert restored_ds1_b.epochs[-1] == 7
    assert restored_ds2_b.epochs[-1] == 5

    restored_added = _make_simple_dataset(
        datasets=[
            _EpochTrackingStream([{"input_ids": [1]}], name="a"),
            _EpochTrackingStream([{"input_ids": [2]}], name="b"),
            _EpochTrackingStream([{"input_ids": [3]}], name="c"),
        ],
        weights=[0.4, 0.4, 0.2],
        source_ids=["id_a", "id_b", "id_c"],
        stopping_strategy="never_exhausted",
    )
    restored_added.load_state_dict(state, reconcile_policy="allow_add")
    assert restored_added._reset_counts == [2, 0, 0]

    restored_removed = _make_simple_dataset(
        datasets=[_EpochTrackingStream([{"input_ids": [1]}], name="a")],
        weights=[1.0],
        source_ids=["id_a"],
        stopping_strategy="never_exhausted",
    )
    restored_removed.load_state_dict(state, reconcile_policy="allow_add_remove")
    assert restored_removed._reset_counts == [2]

    # Backward compatibility when an older checkpoint omits reset_counts.
    legacy_state = copy.deepcopy(state)
    legacy_state["runtime"].pop("reset_counts")
    restored.load_state_dict(legacy_state, reconcile_policy="warn_only")
    assert restored._reset_counts == [0, 0]

    # Fresh iteration resets _reset_counts and sub-dataset epochs so re-iterating stays deterministic.
    dataset._reset_counts = [3, 1]
    it = iter(dataset)
    next(it)
    assert dataset._reset_counts == [0, 0]
    assert ds1.epochs[-1] == 5
    assert ds2.epochs[-1] == 5


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_pre_iteration_snapshot_resume_reseeds_epoch_rng():
    from datasets import Dataset as HFDataset

    from veomni.data.dataset import IterativeDataset

    def _make():
        contract = "sha256:" + "0" * 64
        return _make_simple_dataset(
            datasets=[
                IterativeDataset(
                    HFDataset.from_dict({"x": list(range(16))}).to_iterable_dataset(num_shards=1),
                    transform=lambda row: {"input_ids": [int(row["x"])]},
                    exact_stream_replay=True,
                    resume_input_contract=contract,
                    resume_input_deterministic=True,
                ),
                IterativeDataset(
                    HFDataset.from_dict({"x": list(range(100, 116))}).to_iterable_dataset(num_shards=1),
                    transform=lambda row: {"input_ids": [int(row["x"])]},
                    exact_stream_replay=True,
                    resume_input_contract=contract,
                    resume_input_deterministic=True,
                ),
            ],
            weights=[0.5, 0.5],
            source_ids=["id_a", "id_b"],
            stopping_strategy="never_exhausted",
        )

    def _take(dataset, n):
        it = iter(dataset)
        return [next(it)["input_ids"][0] for _ in range(n)]

    fresh = _make()
    fresh.set_epoch(1)
    expected = _take(fresh, 8)
    epoch0 = _make()
    assert _take(epoch0, 8) != expected

    # Worker startup snapshot: captured after set_epoch but before __iter__ seeds the epoch RNG.
    source = _make()
    source.set_epoch(1)
    pre_iter_state = source.state_dict()
    assert pre_iter_state["runtime"]["sampling_initialized"] is False

    for load_first in (False, True):
        resumed = _make()
        if load_first:
            resumed.load_state_dict(copy.deepcopy(pre_iter_state))
            resumed.set_epoch(1)
        else:
            resumed.set_epoch(1)
            resumed.load_state_dict(copy.deepcopy(pre_iter_state))
        assert _take(resumed, 8) == expected

    # Mid-epoch snapshots keep the exact cursor.
    source = _make()
    source.set_epoch(1)
    it = iter(source)
    for _ in range(3):
        next(it)
    mid_state = source.state_dict()
    assert mid_state["runtime"]["sampling_initialized"] is True
    expected_tail = [next(it)["input_ids"][0] for _ in range(5)]
    resumed = _make()
    resumed.set_epoch(1)
    resumed.load_state_dict(copy.deepcopy(mid_state))
    assert _take(resumed, 5) == expected_tail

    # Older checkpoints without the flag keep the previous resume behavior.
    legacy_state = copy.deepcopy(mid_state)
    legacy_state["runtime"].pop("sampling_initialized")
    resumed = _make()
    resumed.set_epoch(1)
    resumed.load_state_dict(legacy_state)
    assert _take(resumed, 5) == expected_tail


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_resumed_hf_source_clears_starting_state_dict_on_reset():
    from datasets import Dataset as HFDataset

    from veomni.data.dataset import IterativeDataset

    hf_stream = HFDataset.from_dict({"x": list(range(4))}).to_iterable_dataset(num_shards=1)
    ds = IterativeDataset(hf_stream, transform=lambda row: {"input_ids": [int(row["x"])]})
    # Consume to the end of the shard and snapshot state.
    it = iter(ds)
    for _ in range(4):
        next(it)
    saved = ds.state_dict()

    hf_resumed = HFDataset.from_dict({"x": list(range(4))}).to_iterable_dataset(num_shards=1)
    ds_resumed = IterativeDataset(hf_resumed, transform=lambda row: {"input_ids": [int(row["x"])]})
    ds_resumed.load_state_dict(saved)
    multisource = _make_simple_dataset(
        datasets=[ds_resumed],
        weights=[1.0],
        source_ids=["src"],
        stopping_strategy="never_exhausted",
    )
    multisource._just_resumed = True
    it_resumed = iter(multisource)
    samples = [next(it_resumed)["input_ids"][0] for _ in range(6)]
    assert samples == [0, 1, 2, 3, 0, 1]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_multisource_workers_keep_hf_epoch_private_without_copying_transform():
    import threading

    from datasets import Dataset as HFDataset

    from veomni.data.dataset import IterativeDataset

    # Lock is intentionally non-deepcopyable: detaching HF's shared _epoch must not deepcopy _transform.
    non_copyable_lock = threading.Lock()

    def _transform(row, lock):
        assert lock is not None
        return {"input_ids": [int(row["x"])]}

    hf_short = HFDataset.from_dict({"x": list(range(8))}).to_iterable_dataset(num_shards=2)
    hf_short = hf_short.shuffle(seed=0, buffer_size=4)
    hf_long = HFDataset.from_dict({"x": list(range(24))}).to_iterable_dataset(num_shards=2)
    hf_long = hf_long.shuffle(seed=1, buffer_size=4)

    ds_short = IterativeDataset(hf_short, transform=partial(_transform, lock=non_copyable_lock))
    ds_long = IterativeDataset(hf_long, transform=partial(_transform, lock=non_copyable_lock))
    dataset = _make_simple_dataset(
        datasets=[ds_short, ds_long],
        weights=[0.5, 0.5],
        source_ids=["short", "long"],
        stopping_strategy="all_exhausted",
    )

    loader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=2)
    samples = list(loader)
    assert len(samples) >= 24
    # Parent HF streams must keep epoch == 0 even after worker exhaustion resets.
    assert int(hf_short._epoch) == 0
    assert int(hf_long._epoch) == 0


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_persistent_workers_receive_set_epoch_updates():
    from datasets import Dataset as HFDataset

    from veomni.data.dataset import IterativeDataset

    hf_a = HFDataset.from_dict({"x": list(range(32))}).to_iterable_dataset(num_shards=2).shuffle(seed=7, buffer_size=8)
    hf_b = (
        HFDataset.from_dict({"x": list(range(100, 132))})
        .to_iterable_dataset(num_shards=2)
        .shuffle(seed=11, buffer_size=8)
    )
    dataset = _make_simple_dataset(
        datasets=[
            IterativeDataset(hf_a, transform=lambda row: {"input_ids": [int(row["x"])]}),
            IterativeDataset(hf_b, transform=lambda row: {"input_ids": [int(row["x"])]}),
        ],
        weights=[0.5, 0.5],
        source_ids=["a", "b"],
        stopping_strategy="first_exhausted",
    )

    loader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=2, persistent_workers=True)
    dataset.set_epoch(0)
    epoch0 = [item["input_ids"][0] for item in loader]
    dataset.set_epoch(1)
    epoch1 = [item["input_ids"][0] for item in loader]
    assert epoch0 != epoch1
    assert [x for x in epoch0 if x < 100] != [x for x in epoch1 if x < 100]
    assert int(hf_a._epoch) == 1
    assert int(hf_b._epoch) == 1


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_build_weighted_multisource_dataset_preserves_cursor_on_resume(tmp_path):
    import json

    import yaml

    from veomni.data import dataset as dataset_mod

    data_file = tmp_path / "src.jsonl"
    data_file.write_text("\n".join(json.dumps({"x": i}) for i in range(4)) + "\n", encoding="utf-8")
    config_path = tmp_path / "multisource.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "sources": [str(data_file)],
                "names": ["src"],
                "schedule": [{"schedule_type": "const", "weights": [1.0]}],
                "stopping_strategy": "never_exhausted",
                "upstream_sharded": False,
            }
        ),
        encoding="utf-8",
    )

    def _transform(row, source_name=None):
        return {"input_ids": [int(row["x"])]}

    ds = dataset_mod.build_weighted_multisource_dataset(
        train_path=str(config_path),
        transform=_transform,
        shuffle=False,
        dataset_repeat=True,
        resume_input_contract="sha256:" + "a" * 64,
        resume_input_deterministic=True,
    )
    it = iter(ds)
    assert next(it)["input_ids"] == [0]
    assert next(it)["input_ids"] == [1]
    assert next(it)["input_ids"] == [2]
    assert next(it)["input_ids"] == [3]
    assert next(it)["input_ids"] == [0]
    assert ds._reset_counts == [1]
    saved = ds.state_dict()
    expected = [next(it)["input_ids"] for _ in range(5)]

    ds_resumed = dataset_mod.build_weighted_multisource_dataset(
        train_path=str(config_path),
        transform=_transform,
        shuffle=False,
        dataset_repeat=True,
        resume_input_contract="sha256:" + "a" * 64,
        resume_input_deterministic=True,
    )
    ds_resumed.load_state_dict(saved)
    ds_resumed.set_epoch(0)
    it_resumed = iter(ds_resumed)
    assert [next(it_resumed)["input_ids"] for _ in range(5)] == expected

    # Matching attestations and bytes do not make a different file manifest
    # the same stream. Its cursor must be rejected before replay.
    other_file = tmp_path / "replacement.jsonl"
    other_file.write_bytes(data_file.read_bytes())
    manifest = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    manifest["sources"] = [str(other_file)]
    config_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    other = dataset_mod.build_weighted_multisource_dataset(
        train_path=str(config_path),
        transform=_transform,
        shuffle=False,
        dataset_repeat=True,
        resume_input_contract="sha256:" + "a" * 64,
        resume_input_deterministic=True,
    )
    with pytest.raises(ValueError, match="identity|fingerprint"):
        other.load_state_dict(saved)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stopping_strategy", ["first_exhausted", "all_exhausted", "never_exhausted"])
def test_build_weighted_multisource_dataset_does_not_repeat_subdatasets(tmp_path, monkeypatch, stopping_strategy):
    import yaml

    from veomni.data import dataset as dataset_mod

    config_path = tmp_path / "multisource.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "sources": ["src_a", "src_b"],
                "names": ["a", "b"],
                "schedule": [{"schedule_type": "const", "weights": [0.5, 0.5]}],
                "stopping_strategy": stopping_strategy,
                "upstream_sharded": False,
            }
        ),
        encoding="utf-8",
    )

    recorded_calls = []

    def _fake_build_iterable(**kwargs):
        recorded_calls.append(kwargs)
        return MockIterableDataset([{"input_ids": [1]}], name=kwargs["source_name"])

    monkeypatch.setattr(dataset_mod, "build_iterable_dataset", _fake_build_iterable)

    warnings = []
    monkeypatch.setattr(dataset_mod.logger, "warning_rank0", warnings.append)

    ds = dataset_mod.build_weighted_multisource_dataset(
        train_path=str(config_path),
        dataset_repeat=True,
    )
    assert ds._stopping_strategy == stopping_strategy
    assert len(recorded_calls) == 2
    assert all("dataset_repeat" not in call for call in recorded_calls)
    assert len(warnings) == 1
    assert "stopping_strategy" in warnings[0]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_determinism_with_seed():
    data_a = [{"input_ids": [i]} for i in range(10)]
    data_b = [{"input_ids": [i]} for i in range(10, 20)]
    ds1_a = MockIterableDataset(data_a, name="a")
    ds2_a = MockIterableDataset(data_b, name="b")
    ds1_b = MockIterableDataset(data_a, name="a")
    ds2_b = MockIterableDataset(data_b, name="b")
    dataset1 = _make_simple_dataset(
        datasets=[ds1_a, ds2_a],
        weights=[0.5, 0.5],
        source_ids=["id_a", "id_b"],
        stopping_strategy="all_exhausted",
    )
    dataset2 = _make_simple_dataset(
        datasets=[ds1_b, ds2_b],
        weights=[0.5, 0.5],
        source_ids=["id_a", "id_b"],
        stopping_strategy="all_exhausted",
    )
    dataset1.set_epoch(0)
    dataset2.set_epoch(0)
    it1 = iter(dataset1)
    it2 = iter(dataset2)
    for _ in range(10):
        sample1 = cast(dict, next(it1))
        sample2 = cast(dict, next(it2))
        assert sample1["ds_idx"] == sample2["ds_idx"]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_level_token_weighting():
    ds1 = MockIterableDataset([{"input_ids": [1, 2, 3, 4]}], name="a")
    ds2 = MockIterableDataset([{"input_ids": [5]}], name="b")
    dataset = _make_simple_dataset(
        datasets=[ds1, ds2],
        weights=[1.0, 1.0],
        level="token",
        source_ids=["id_a", "id_b"],
    )
    dataset._avg_len_sum = [4.0, 1.0]
    dataset._avg_len_count = [1, 1]
    weights = dataset._runtime_weights()
    assert weights[0] == 0.2
    assert weights[1] == 0.8


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {
                "datasets": [MockIterableDataset([{"input_ids": [1]}]), MockIterableDataset([{"input_ids": [2]}])],
                "weights": [1.0],
            },
            "weights length must match datasets length",
        ),
        (
            {
                "datasets": [MockIterableDataset([{"input_ids": [1]}]), MockIterableDataset([{"input_ids": [2]}])],
                "weights": [0.5, 0.5],
                "source_names": ["only_one"],
            },
            "source_names length must match datasets length",
        ),
        (
            {
                "datasets": [MockIterableDataset([{"input_ids": [1]}]), MockIterableDataset([{"input_ids": [2]}])],
                "weights": [0.5, 0.5],
                "source_ids": ["id_a"],
            },
            "source_ids length must match datasets length",
        ),
        (
            {
                "datasets": [MockIterableDataset([{"input_ids": [1]}]), MockIterableDataset([{"input_ids": [2]}])],
                "weights": [0.5, 0.5],
                "source_ids": ["same_id", "same_id"],
            },
            "source_ids must be unique",
        ),
        (
            {"datasets": [MockIterableDataset([{"input_ids": [1]}])], "weights": [1.0], "level": "invalid"},
            "level must be 'sample' or 'token'",
        ),
        (
            {
                "datasets": [MockIterableDataset([{"input_ids": [1]}])],
                "weights": [1.0],
                "stopping_strategy": cast(Literal["first_exhausted", "all_exhausted", "never_exhausted"], "invalid"),
            },
            "stopping_strategy must be",
        ),
    ],
)
def test_init_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        WeightedMultiSourceDataset(**kwargs, seed=42)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        ({"attention_mask": torch.tensor([1, 1, 0])}, 2.0),
        ({"attention_mask": [1, 1, 1, 0]}, 3.0),
        ({"input_ids": torch.tensor([1, 2, 3])}, 3.0),
        ({"input_ids": [1, 2, 3, 4]}, 4.0),
        ([{"input_ids": [1, 2]}, {"input_ids": [3, 4, 5]}], 5.0),
        ({"other_field": "value"}, 1.0),
        (None, 0.0),
    ],
)
def test_default_sample_token_len(sample, expected):
    ds1 = MockIterableDataset([{"input_ids": [1, 2, 3]}], name="a")
    dataset = _make_simple_dataset(datasets=[ds1], weights=[1.0], source_ids=["id_a"])
    assert dataset._default_sample_token_len(sample) == expected


class TestLoadStateDictBoundary:
    @pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
    def test_missing_topology(self):
        ds1 = MockIterableDataset([{"input_ids": [1]}], name="a")
        dataset = _make_simple_dataset(datasets=[ds1], weights=[1.0], source_ids=["id_a"])
        with pytest.raises(ValueError, match="state_dict missing required keys"):
            dataset.load_state_dict({"runtime": {}})

    @pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
    def test_missing_runtime(self):
        ds1 = MockIterableDataset([{"input_ids": [1]}], name="a")
        dataset = _make_simple_dataset(datasets=[ds1], weights=[1.0], source_ids=["id_a"])
        with pytest.raises(ValueError, match="state_dict missing required keys"):
            dataset.load_state_dict({"topology": {}})

    @pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
    def test_missing_source_ids_in_topology(self):
        ds1 = MockIterableDataset([{"input_ids": [1]}], name="a")
        dataset = _make_simple_dataset(datasets=[ds1], weights=[1.0], source_ids=["id_a"])
        state = {
            "topology": {"weights": [1.0], "level": "sample"},
            "runtime": {
                "random_state": np.random.RandomState(42).get_state(),
                "avg_len_sum": {},
                "avg_len_count": {},
                "dataset_states": {},
            },
        }
        with pytest.raises(ValueError, match="state_dict missing topology.source_ids"):
            dataset.load_state_dict(state)

    @pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
    def test_avg_len_not_dict(self):
        ds1 = MockIterableDataset([{"input_ids": [1]}], name="a")
        dataset = _make_simple_dataset(datasets=[ds1], weights=[1.0], source_ids=["id_a"])
        state = {
            "topology": {"source_ids": ["id_a"]},
            "runtime": {
                "random_state": np.random.RandomState(42).get_state(),
                "avg_len_sum": [1.0],
                "avg_len_count": [1],
                "dataset_states": {},
            },
        }
        with pytest.raises(ValueError, match="must be dicts keyed by source_id"):
            dataset.load_state_dict(state)

    @pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
    def test_dataset_states_not_dict(self):
        ds1 = MockIterableDataset([{"input_ids": [1]}], name="a")
        dataset = _make_simple_dataset(datasets=[ds1], weights=[1.0], source_ids=["id_a"])
        state = {
            "topology": {"source_ids": ["id_a"]},
            "runtime": {
                "random_state": np.random.RandomState(42).get_state(),
                "avg_len_sum": {"id_a": 1.0},
                "avg_len_count": {"id_a": 1},
                "dataset_states": [],
            },
        }
        with pytest.raises(ValueError, match="must be a dict keyed by source_id"):
            dataset.load_state_dict(state)

    @pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
    def test_warn_only_policy(self):
        ds1 = MockIterableDataset([{"input_ids": [1]}], name="a")
        ds2 = MockIterableDataset([{"input_ids": [2]}], name="b")
        dataset = _make_simple_dataset(
            datasets=[ds1, ds2],
            weights=[0.5, 0.5],
            source_ids=["id_a", "id_b"],
        )
        dataset._avg_len_sum = [2.0, 5.0]
        dataset._avg_len_count = [1, 2]
        dataset._global_sample_idx = 7
        dataset._random_state = np.random.RandomState(999)
        state = dataset.state_dict()
        dataset_new = _make_simple_dataset(
            datasets=[ds1],
            weights=[1.0],
            source_ids=["id_a"],
        )
        dataset_new.load_state_dict(state, reconcile_policy="warn_only")
        assert dataset_new._avg_len_sum == [2.0]
        assert dataset_new._avg_len_count == [1]
        assert dataset_new._global_sample_idx == 7
        rng = np.random.RandomState()
        rng.set_state(state["runtime"]["random_state"])
        assert dataset_new._random_state.randint(0, 2**31 - 1) == rng.randint(0, 2**31 - 1)


def build_command(output_dir):
    command = [
        "torchrun",
        "--nnodes=1",
        f"--nproc_per_node={_CI_LAUNCH.nproc}",
        "--standalone",
        "tests/data/test_multisource_dataset.py",
        "--model.config_path=test",
        "--data.train_path=None",
        "--data.train_size=1000",
        "--data.max_seq_len=32",
        "--data.datasets_type=iterable",
        "--train.global_batch_size=8",
        "--train.micro_batch_size=2",
        "--model.accelerator.fsdp_config.fsdp_mode=ddp",
        "--train.checkpoint.manager=dcp",
        f"--train.checkpoint.output_dir={output_dir}",
        "--train.dyn_bsz=true",
        "--train.dyn_bsz_runtime=worker",
        "--train.bsz_warmup_ratio=0",
        "--train.max_steps=6",
        # Hardware-aware ops_implementation overrides; see test_datasets.py.
        *resolve_ops_overrides(None),
    ]
    return command


@pytest.mark.launch_plan(provider=_CI_LAUNCH)
def test_multisource_dataset_chain(tmp_path):
    if sys.platform == "darwin":
        pytest.skip(f"torch_shm_manager not supported on macOS: executable={_torch_shm_manager_executable()}")
    command = build_command(tmp_path / "checkpoint")
    result = subprocess.run(command, check=True, env=dict(os.environ, CACHE_DIR=str(tmp_path / "data")))
    assert result.returncode == 0


if __name__ == "__main__":
    _main_distributed_test()


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("level", ["sample", "token"])
def test_unsharded_upstream_splits_samples_disjointly_across_dp_ranks(level):
    """With ``upstream_sharded=False`` every rank reads the full sources and keeps every
    ``dp_size``-th draw, so the ranks must partition the stream without duplicates."""
    dp_size = 4
    sources = {"a": 40, "b": 60}

    def _rank_samples(dp_rank):
        datasets = [
            MockIterableDataset([{"input_ids": [1] * (1 + i % 3), "uid": f"{name}{i}"} for i in range(n)], name=name)
            for name, n in sources.items()
        ]
        parallel_state = type("_PS", (), {"dp_rank": dp_rank, "dp_size": dp_size})()
        with patch("veomni.data.dataset.get_parallel_state", return_value=parallel_state):
            dataset = WeightedMultiSourceDataset(
                datasets=datasets,
                weights=[0.5, 0.5],
                seed=7,
                level=level,
                upstream_sharded=False,
                stopping_strategy="first_exhausted",
            )
        dataset.set_epoch(1)
        return [sample["uid"] for sample in dataset]

    per_rank = [_rank_samples(rank) for rank in range(dp_size)]
    merged = [uid for uids in per_rank for uid in uids]
    assert len(merged) == len(set(merged)), "the same sample was assigned to more than one dp rank"
    # Each rank keeps one draw out of every dp_size, so shard sizes differ by at most one.
    assert max(map(len, per_rank)) - min(map(len, per_rank)) <= 1
    # Together the ranks cover an in-order prefix of every source (no sample skipped).
    for name in sources:
        consumed = sorted(int(uid[len(name) :]) for uid in merged if uid.startswith(name))
        assert consumed == list(range(len(consumed)))
