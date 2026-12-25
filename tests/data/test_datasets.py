import argparse
import copy
import gc
import os
import random
import subprocess
import sys
from functools import partial
from itertools import islice
from typing import Any, Dict, List


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch
import torch.distributed as dist
import yaml
from tools import resolve_ops_overrides
from torch.utils.data import DistributedSampler, IterableDataset
from utils import (
    DummyDataset,
    FakeModelRuntime,
    ShardedMappingDataset,
    compare_global_batch,
    compare_items,
    compare_metrics,
    process_dummy_example,
)

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments import parse_args
from veomni.data import dataset as dataset_module
from veomni.data.data_collator import MainCollator
from veomni.data.data_loader import DistributedDataloader
from veomni.data.dataset import (
    DynamicBatchingSizeDataset,
    InterleavedIterableDataset,
    InterleavedMappingDataset,
    MappingDataset,
    ShardedIterableDataset,
    _MapStyleSamplerWrapper,
    build_dataset,
    get_data_files,
)
from veomni.distributed.parallel_state import clear_parallel_state, get_parallel_state
from veomni.trainer.base import BaseTrainer, VeOmniArguments
from veomni.trainer.callbacks import (
    Callback,
    EnvironMeterCallback,
    GlobalStateCallback,
    TrainerState,
)
from veomni.utils import helper
from veomni.utils.helper import get_cache_dir


_CI_LAUNCH = LaunchSpec(nproc=4)


logger = helper.create_logger(__name__)
os.environ["NCCL_DEBUG"] = "OFF"


class TrainerTest(BaseTrainer):
    gt_data_list: List[Dict[str, Any]]
    pred_data_list: List[Dict[str, Any]]
    gt_epochs: List[int]
    pred_epochs: List[int]
    golden_env_metrics: helper.EnvironMeter
    resume_dcp_path: str

    is_resume: bool = False
    start_save_data: bool = False

    def __init__(self, args: VeOmniArguments):
        self.gt_data_list = []
        self.pred_data_list = []
        self.gt_epochs = []
        self.pred_epochs = []
        self.golden_env_metrics = {}
        self.resume_dcp_path = ""
        self.is_resume = False
        self.start_save_data = False
        super().__init__(args)

    def _init_callbacks(self):
        self.environ_meter_callback = EnvironMeterCallback(self)
        self.global_state_callback = GlobalStateCallbackTest(self)
        self.check_callback = CheckCallback(self)
        self.state = TrainerState()

    def _build_model_runtime(self):
        return FakeModelRuntime(self.args.model, train=self.args.train)

    def _build_data_transform(self):
        args: VeOmniArguments = self.args
        self.data_transform = partial(
            process_dummy_example,
            max_seq_len=args.data.max_seq_len,
        )

    def on_train_begin(self):
        self.environ_meter_callback.on_train_begin(self.state)
        self.global_state_callback.on_train_begin(self.state)
        self.check_callback.on_train_begin(self.state)

    def on_train_end(self):
        self.environ_meter_callback.on_train_end(self.state)
        self.global_state_callback.on_train_end(self.state)
        self.check_callback.on_train_end(self.state)

    def on_epoch_begin(self):
        self.environ_meter_callback.on_epoch_begin(self.state)
        self.global_state_callback.on_epoch_begin(self.state)
        self.check_callback.on_epoch_begin(self.state)
        self.state.curr_step = 0

    def on_epoch_end(self):
        self.environ_meter_callback.on_epoch_end(self.state)
        self.global_state_callback.on_epoch_end(self.state)
        self.check_callback.on_epoch_end(self.state)

    def on_step_begin(self, micro_batches: List[Dict[str, Any]] = None, **kwargs) -> None:
        self.environ_meter_callback.on_step_begin(self.state, micro_batches=micro_batches)
        self.global_state_callback.on_step_begin(self.state, micro_batches=micro_batches)
        self.check_callback.on_step_begin(self.state, micro_batches=micro_batches)

    def on_step_end(self, loss: float, loss_dict: Dict[str, float], grad_norm: float, **kwargs) -> None:
        self.environ_meter_callback.on_step_end(self.state, loss=loss, loss_dict=loss_dict, grad_norm=grad_norm)
        self.global_state_callback.on_step_end(self.state, loss=loss, loss_dict=loss_dict, grad_norm=grad_norm)
        self.check_callback.on_step_end(self.state, loss=loss, loss_dict=loss_dict, grad_norm=grad_norm)

    def train_step(
        self,
        data_iterator: Any,
    ) -> Dict[str, float]:
        self.state.global_step += 1
        self.state.curr_step += 1
        micro_batches: List[Dict[str, Any]] = next(data_iterator)
        self.on_step_begin(micro_batches=micro_batches)
        self.on_step_end(loss=0.0, loss_dict={}, grad_norm=0.0)

    def resume_train(self):
        self.is_resume = True
        self.start_save_data = True
        super().train()

    def destroy_distributed(self):
        # Fused worker manages process-group teardown after all sub-scenarios complete.
        if dist.is_initialized():
            dist.barrier()


class GlobalStateCallbackTest(GlobalStateCallback):
    trainer: TrainerTest

    def on_step_end(self, state: TrainerState, **kwargs):
        pass

    def on_epoch_end(self, state: TrainerState, **kwargs):
        if state.epoch == 0 and not self.trainer.is_resume:
            self.save_global_state(state)
            self.trainer.resume_dcp_path = os.path.join(
                self.trainer.args.train.checkpoint.save_path, f"global_step_{state.global_step}"
            )
            self.trainer.args.train.checkpoint.load_path = self.trainer.resume_dcp_path
            self.trainer.start_save_data = True

    def on_train_begin(self, state: TrainerState, **kwargs) -> None:
        if self.trainer.is_resume:
            self.load_global_state()

    def on_train_end(self, state: TrainerState, **kwargs) -> None:
        pass


class CheckCallback(Callback):
    trainer: TrainerTest

    def on_step_begin(self, state: TrainerState, micro_batches: List[Dict[str, Any]] = None, **kwargs) -> None:
        """
        from itertools import groupby
        micro_batches_output = [[k  for k, _ in groupby(micro_batch["input_ids"].tolist()[0])]  for micro_batch in micro_batches]
        logger.error(f"[rank{get_parallel_state().global_rank}][epoch{state.epoch}][curr_step{state.curr_step}][step {state.global_step}] micro_batches_output: {micro_batches_output}")
        """
        if state.global_step == 1 and get_parallel_state().sp_enabled:
            assert (
                micro_batches[0]["input_ids"].shape[-1] * get_parallel_state().sp_size
                == micro_batches[0]["attention_mask"].shape[-1]
            )
            assert compare_items(
                micro_batches[0]["attention_mask"],
                rank=get_parallel_state().sp_rank,
                group_size=get_parallel_state().sp_size,
                group=get_parallel_state().sp_group,
            )
            assert compare_items(
                micro_batches[0]["cu_seq_lens_q"],
                rank=get_parallel_state().sp_rank,
                group_size=get_parallel_state().sp_size,
                group=get_parallel_state().sp_group,
            )
        if self.trainer.start_save_data:
            if not self.trainer.is_resume:
                self.trainer.gt_data_list.append(micro_batches)
                self.trainer.gt_epochs.append(state.epoch)
            else:
                self.trainer.pred_data_list.append(micro_batches)
                self.trainer.pred_epochs.append(state.epoch)

    def on_train_end(self, state: TrainerState, **kwargs) -> None:
        if self.trainer.is_resume:
            assert len(self.trainer.gt_data_list) > 0, "Expected non-empty ground-truth batches after save point"
            assert len(self.trainer.gt_data_list) == len(self.trainer.pred_data_list), (
                f"Resumed batch count {len(self.trainer.pred_data_list)} != ground truth {len(self.trainer.gt_data_list)}"
            )
            assert self.trainer.gt_epochs == self.trainer.pred_epochs
            assert set(self.trainer.pred_epochs) == {1, 2}, (
                f"Expected resumed run to cover epochs 1 and 2 (crossing an epoch boundary), got {set(self.trainer.pred_epochs)}"
            )
            compare_global_batch(self.trainer.gt_data_list, self.trainer.pred_data_list)
            compare_metrics(self.trainer.step_env_metrics, self.trainer.golden_env_metrics)

            if self.trainer.args.data.enable_multisource:
                dataset_a_consumed_chunk_num = self.trainer.step_env_metrics[
                    "multi_source/consumed_chunk_num/dataset_a"
                ]
                dataset_b_consumed_chunk_num = self.trainer.step_env_metrics[
                    "multi_source/consumed_chunk_num/dataset_b"
                ]
                # assert abs(dataset_a_consumed_chunk_num / dataset_b_consumed_chunk_num - 0.2 / 0.8) < 0.1
                logger.info(
                    f"dataset_a_consumed_chunk_num: {dataset_a_consumed_chunk_num}, "
                    f"dataset_b_consumed_chunk_num: {dataset_b_consumed_chunk_num}"
                )

                if not self.trainer.args.train.dyn_bsz:
                    assert (
                        dataset_a_consumed_chunk_num + dataset_b_consumed_chunk_num
                        == self.trainer.args.train.global_batch_size
                        * self.trainer.train_steps
                        * self.trainer.args.train.num_train_epochs
                    )
            else:
                consumed_chunk_num = self.trainer.step_env_metrics["consumed_chunk_num"]
                if not self.trainer.args.train.dyn_bsz:
                    assert (
                        consumed_chunk_num
                        == self.trainer.args.train.global_batch_size
                        * self.trainer.train_steps
                        * self.trainer.args.train.num_train_epochs
                    )
        else:
            self.trainer.golden_env_metrics = copy.deepcopy(self.trainer.step_env_metrics)


TEST_DATASETS = ["mapping", "iterable"]
DYN_BSZ = [True, False]
_DATASET_SCENARIOS: tuple[tuple[str, bool], ...] = (
    ("mapping", True),
    ("iterable", True),
    ("mapping", False),
    ("iterable", False),
)


def _scenario_argv(dataset_type: str, dyn_bsz: bool, data_path: str, output_dir: str) -> list[str]:
    return [
        "tests/data/test_datasets.py",
        "--model.config_path=test",
        f"--data.train_path={data_path}",
        "--data.train_size=1000",
        "--data.train_sample=4",  # iterable & not dyn_bsz
        "--data.max_seq_len=16",
        "--train.global_batch_size=16",
        "--train.micro_batch_size=2",
        "--model.accelerator.fsdp_config.fsdp_mode=ddp",
        f"--data.datasets_type={dataset_type}",
        f"--train.dyn_bsz={dyn_bsz}",
        "--train.wandb.enable=True",
        "--model.accelerator.ulysses_size=2",
        "--train.bsz_warmup_ratio=0",
        "--data.dataloader.num_workers=1",
        "--data.dataloader.pin_memory=False",
        "--train.num_train_epochs=3",
        f"--train.checkpoint.output_dir={output_dir}",
        *resolve_ops_overrides(None),
    ]


def _run_single_dataset_scenario(args: VeOmniArguments) -> None:
    trainer = TrainerTest(args)
    trainer.train()
    assert trainer.args.train.checkpoint.load_path is not None
    trainer.resume_train()
    del trainer
    gc.collect()
    if dist.is_initialized():
        dist.barrier()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite-name", choices=["multisource", "native"], default=None)
    parser.add_argument("--suite-data-path", default=None)
    parser.add_argument("--reverse-scenarios", action="store_true")
    cli_args, remaining_argv = parser.parse_known_args()

    try:
        if cli_args.suite_name is not None and cli_args.suite_data_path is not None:
            scenarios = list(_DATASET_SCENARIOS)
            reverse = cli_args.reverse_scenarios or os.environ.get("VEOMNI_REVERSE_SCENARIOS") == "1"
            if reverse:
                scenarios = list(reversed(scenarios))
            for dataset_type, dyn_bsz in scenarios:
                label = f"{cli_args.suite_name}_{dataset_type}_dyn{int(dyn_bsz)}"
                output_dir = os.path.join(".tests/cache", label)
                sys.argv = _scenario_argv(
                    dataset_type=dataset_type,
                    dyn_bsz=dyn_bsz,
                    data_path=cli_args.suite_data_path,
                    output_dir=output_dir,
                )
                args: VeOmniArguments = parse_args(VeOmniArguments)
                _run_single_dataset_scenario(args)
        else:
            sys.argv = [sys.argv[0]] + remaining_argv
            args = parse_args(VeOmniArguments)
            _run_single_dataset_scenario(args)
        if dist.is_initialized():
            dist.barrier()
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        finally:
            clear_parallel_state()


if __name__ == "__main__":
    main()


def build_suite_command(suite_name: str, data_path: str) -> list[str]:
    return [
        "torchrun",
        "--nnodes=1",
        f"--nproc_per_node={_CI_LAUNCH.nproc}",
        "--standalone",
        "tests/data/test_datasets.py",
        f"--suite-name={suite_name}",
        f"--suite-data-path={data_path}",
    ]


@pytest.fixture(scope="session")
def dummy_multisource_dataset_ci():
    # build dummy data
    multisource_names = ["dataset_a", "dataset_b"]
    multisource_weights = [0.2, 0.8]
    multisource_datasets = [DummyDataset(size=100, dataset_name=name) for name in multisource_names]
    multisource_path = [dataset.save_path for dataset in multisource_datasets]

    multisource_config = dict(
        sources=multisource_path,
        names=multisource_names,
        schedule=[
            dict(
                schedule_type="const",
                weights=multisource_weights,
            )
        ],
    )

    tmp_yaml_path = os.path.join(get_cache_dir("./tmp.yaml"), "tmp.yaml")

    with open(tmp_yaml_path, "w") as f:
        yaml.safe_dump(multisource_config, f)

    yield tmp_yaml_path

    del multisource_datasets
    os.remove(tmp_yaml_path)


@pytest.fixture(scope="session")
def dummy_native_dataset_ci():
    dummy_dataset = DummyDataset(size=20)
    train_path = dummy_dataset.save_path

    yield train_path
    del dummy_dataset


@pytest.mark.launch_plan(provider=_CI_LAUNCH)
def test_multisource_dataset(dummy_multisource_dataset_ci):
    """Fused 4-rank DP2xSP2 worker covering mapping/iterable x dyn_bsz True/False on multisource dataset."""
    command = build_suite_command("multisource", data_path=dummy_multisource_dataset_ci)
    result = subprocess.run(command, check=True)
    assert result.returncode == 0


@pytest.mark.launch_plan(provider=_CI_LAUNCH)
def test_native_dataset(dummy_native_dataset_ci):
    """Fused 4-rank DP2xSP2 worker covering mapping/iterable x dyn_bsz True/False on native dataset."""
    command = build_suite_command("native", data_path=dummy_native_dataset_ci)
    result = subprocess.run(command, check=True)
    assert result.returncode == 0


_WRAPPER_DATASET_SIZE = 50
_WRAPPER_MICRO_BATCH_SEQ_LENGTH = 64
_WRAPPER_READY_THRESHOLD = 4


def _wrapper_get_length(item):
    return int(item["attention_mask"].sum())


def _wrapper_take_first(micro_batches):
    # batch_size=1 -> one micro batch per item; module-level so it stays picklable for num_workers > 0.
    return micro_batches[0]


def _assert_batch_stream_equal(got_batches, want_batches):
    assert len(got_batches) == len(want_batches)
    for got, want in zip(got_batches, want_batches):
        assert got.keys() == want.keys()
        for key in got:
            if torch.is_tensor(got[key]):
                assert torch.equal(got[key], want[key]), f"mismatch in {key}"


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("num_replicas", [1, 2, 4])
@pytest.mark.parametrize("epoch", [0, 3])
def test_map_style_sampler_wrapper_rank_parity(shuffle, num_replicas, epoch):
    """Per-rank index assignment must be bit-identical to ``DistributedSampler``."""
    dataset = ShardedMappingDataset(size=_WRAPPER_DATASET_SIZE)
    seed = 7
    for rank in range(num_replicas):
        wrapper = _MapStyleSamplerWrapper(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
        )
        wrapper.set_epoch(epoch)
        sampler = DistributedSampler(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
        )
        sampler.set_epoch(epoch)
        assert wrapper._rank_indices().tolist() == list(sampler)
        assert len(wrapper) == sampler.num_samples


def _build_wrapper_pipeline(num_workers, save_by_idx):
    """mapping dataset -> _MapStyleSamplerWrapper -> DynamicBatchingSizeDataset -> DistributedDataloader."""
    dataset = ShardedMappingDataset(size=_WRAPPER_DATASET_SIZE)
    wrapper = _MapStyleSamplerWrapper(dataset, num_replicas=2, rank=0, shuffle=True, seed=11)
    dynamic_ds = DynamicBatchingSizeDataset(
        dataset=wrapper,
        micro_batch_seq_length=_WRAPPER_MICRO_BATCH_SEQ_LENGTH,
        ready_for_micro_batch_threshold=_WRAPPER_READY_THRESHOLD,
        dynamic_batching_collate_fn=MainCollator(),
        get_length_fn=_wrapper_get_length,
        save_by_idx=save_by_idx,
    )
    return DistributedDataloader(dynamic_ds, batch_size=1, num_workers=num_workers, collate_fn=_wrapper_take_first)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_map_style_sampler_wrapper_resume():
    """Checkpoint resume preserves the full worker-side dynamic-batching pipeline."""
    for num_workers in (0, 2):
        for save_by_idx in (False, True):
            # Use an uninterrupted epoch as the reference stream for all resume checks.
            golden_dataloader = _build_wrapper_pipeline(num_workers, save_by_idx)
            golden_dataloader.set_epoch(2)
            golden = list(golden_dataloader)
            assert len(golden) > 4, "test setup must produce enough micro batches"
            epoch_boundary_state = golden_dataloader.state_dict()

            # Case 1: A mid-epoch save/resume must reproduce the uninterrupted stream exactly.
            dataloader = _build_wrapper_pipeline(num_workers, save_by_idx)
            dataloader.set_epoch(2)
            it = iter(dataloader)
            head = [next(it) for _ in range(3)]
            dataloader_state = dataloader.state_dict()
            del it, dataloader

            resumed_dataloader = _build_wrapper_pipeline(num_workers, save_by_idx)
            resumed_dataloader.load_state_dict(dataloader_state)
            resumed_dataloader.set_epoch(2)
            batches = head + list(resumed_dataloader)
            _assert_batch_stream_equal(batches, golden)

            # Case 2: Re-saving before consuming a restored batch must preserve the pending resume state.
            resaved_dataloader = _build_wrapper_pipeline(num_workers, save_by_idx)
            resaved_dataloader.load_state_dict(dataloader_state)
            resaved_dataloader.set_epoch(2)
            resaved_state = resaved_dataloader.state_dict()
            del resaved_dataloader

            resumed_from_resaved = _build_wrapper_pipeline(num_workers, save_by_idx)
            resumed_from_resaved.load_state_dict(resaved_state)
            resumed_from_resaved.set_epoch(2)
            resaved_batches = head + list(resumed_from_resaved)
            _assert_batch_stream_equal(resaved_batches, golden)

            # Case 3: An epoch-boundary checkpoint with an empty buffer must start the next epoch cleanly.
            next_epoch_dataloader = _build_wrapper_pipeline(num_workers, save_by_idx)
            next_epoch_dataloader.load_state_dict(epoch_boundary_state)
            iter(
                next_epoch_dataloader
            )  # check GlobalStateCallback.load_global_state for more details on why we need to call iter() when the checkpoint is saved at the epoch boundary
            next_epoch_dataloader.set_epoch(3)
            next_epoch_batches = list(next_epoch_dataloader)

            full_next_epoch_dataloader = _build_wrapper_pipeline(num_workers, save_by_idx)
            full_next_epoch_dataloader.set_epoch(3)
            full_next_epoch_batches = list(full_next_epoch_dataloader)
            _assert_batch_stream_equal(next_epoch_batches, full_next_epoch_batches)

            # Case 4: An epoch-boundary checkpoint with a non-empty buffer must start the next epoch cleanly.
            buffered_boundary_dataloader = _build_wrapper_pipeline(num_workers, save_by_idx)
            buffered_boundary_dataloader.load_state_dict(dataloader_state)
            iter(buffered_boundary_dataloader)
            buffered_boundary_dataloader.set_epoch(3)
            buffered_next_epoch_batches = list(buffered_boundary_dataloader)
            _assert_batch_stream_equal(buffered_next_epoch_batches, full_next_epoch_batches)

            # Case 5: Starting a new epoch after materializing an unconsumed restored iterator must reset pending state.
            materialized_dataloader = _build_wrapper_pipeline(num_workers, save_by_idx)
            materialized_dataloader.load_state_dict(dataloader_state)
            materialized_dataloader.set_epoch(2)
            restored_it = iter(materialized_dataloader)
            del restored_it
            materialized_dataloader.set_epoch(3)
            materialized_next_epoch_batches = list(materialized_dataloader)
            _assert_batch_stream_equal(materialized_next_epoch_batches, full_next_epoch_batches)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_map_style_sampler_wrapper_rejects_incompatible_resume_state():
    """Restoring a different sampler configuration must fail instead of changing the sample stream."""
    source = _MapStyleSamplerWrapper(
        ShardedMappingDataset(size=_WRAPPER_DATASET_SIZE),
        num_replicas=2,
        rank=0,
        shuffle=True,
        seed=5,
    )
    state = source.state_dict()

    incompatible = _MapStyleSamplerWrapper(
        ShardedMappingDataset(size=_WRAPPER_DATASET_SIZE - 1),
        num_replicas=1,
        rank=0,
        shuffle=False,
        seed=6,
    )
    with pytest.raises(
        RuntimeError,
        match=r"num_replicas.*seed.*dataset_size.*shuffle",
    ):
        incompatible.load_state_dict(state)

    with pytest.raises(RuntimeError, match="missing sampler fingerprint fields"):
        source.load_state_dict({"epoch": 0, "yielded": 0})


def _read_cycle(dataset, cycle):
    start = cycle * len(dataset)
    return [dataset[index] for index in range(start, start + len(dataset))]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_mapping_dataset_overlength_indices_are_deterministic():
    first = MappingDataset(list(range(8)), seed=17)
    second = MappingDataset(list(range(8)), seed=17)

    expected = _read_cycle(first, 1)
    assert expected != list(range(8))
    assert sorted(expected) == list(range(8))
    assert _read_cycle(second, 1) == expected
    assert [second[index] for index in (12, 8, 15, 9)] == [expected[index] for index in (4, 0, 7, 1)]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_mapping_dataset_preserves_python_negative_index_semantics():
    dataset = MappingDataset(list(range(8)), seed=17)
    assert dataset[-1] == 7
    with pytest.raises(IndexError, match="out of range"):
        dataset[-9]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_mapping_dataset_cycle_is_reproducible_after_restart():
    uninterrupted = MappingDataset(list(range(8)), seed=9)
    expected = _read_cycle(uninterrupted, 2)

    resumed = MappingDataset(list(range(8)), seed=9)
    assert [resumed[index] for index in range(19, 24)] == expected[3:]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_mapping_dataset_mapping_is_independent_of_cycle_access_order():
    dataset = MappingDataset(list(range(8)), seed=9)
    expected = {index: dataset[index] for index in range(8, 32)}

    for index in (25, 9, 17, 31, 8, 24, 16):
        assert dataset[index] == expected[index]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_empty_mapping_dataset_raises_index_error():
    dataset = MappingDataset([], seed=9)
    with pytest.raises(IndexError, match="empty dataset"):
        dataset[0]
    with pytest.raises(IndexError, match="empty dataset"):
        dataset[-1]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_mapping_dataset_seed_controls_overlength_order_without_global_rng_side_effect():
    first = MappingDataset(list(range(8)), seed=3)
    second = MappingDataset(list(range(8)), seed=4)
    assert _read_cycle(first, 1) != _read_cycle(second, 1)

    random.seed(123)
    expected = random.random()
    random.seed(123)
    first[len(first)]
    assert random.random() == expected


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_build_mapping_dataset_forwards_seed(monkeypatch):
    monkeypatch.setattr(dataset_module, "get_data_files", lambda _: (["unused.jsonl"], "json"))
    monkeypatch.setattr(dataset_module, "load_dataset", lambda *args, **kwargs: list(range(8)))

    first = build_dataset(dataset_name="mapping", train_path="unused.jsonl", seed=3)
    second = build_dataset(dataset_name="mapping", train_path="unused.jsonl", seed=4)

    assert _read_cycle(first, 1) != _read_cycle(second, 1)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_overlength_read_does_not_change_first_cycle_order():
    dataset = MappingDataset(list(range(8)), seed=3)
    dataset[len(dataset)]
    assert _read_cycle(dataset, 0) == list(range(8))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_interleaved_mapping_dataset_uses_same_deterministic_mapping():
    data = [{"value": index, "ds_idx": index % 2} for index in range(8)]

    first = InterleavedMappingDataset(data, seed=7)
    second = InterleavedMappingDataset(data, seed=7)

    assert _read_cycle(first, 1) == _read_cycle(second, 1)


def test_interleaved_datasets_keep_source_name_after_transform():
    rows = [
        {"ds_idx": 0, "source_name": "src_a", "value": 1},
        {"ds_idx": 1, "source_name": "src_b", "value": 2},
    ]

    def transform(sample, source_name=None):
        return {"input_ids": torch.tensor([sample["value"]]), "seen_source_name": source_name}

    iterable = InterleavedIterableDataset(rows, transform=transform)
    assert [row["source_name"] for row in iterable] == ["src_a", "src_b"]
    assert [row["seen_source_name"] for row in iterable] == ["src_a", "src_b"]

    mapping = InterleavedMappingDataset(rows, transform=transform)
    assert [mapping[index]["source_name"] for index in range(len(rows))] == ["src_a", "src_b"]

    def split_transform(sample, source_name=None):
        return [{"input_ids": torch.tensor([1])}, {"input_ids": torch.tensor([2])}]

    split_rows = [{"ds_idx": 3, "source_name": "src_c", "value": 1}]
    (split_sample,) = list(InterleavedIterableDataset(split_rows, transform=split_transform))
    assert [(item["ds_idx"], item["source_name"]) for item in split_sample] == [(3, "src_c"), (3, "src_c")]
    assert [
        (item["ds_idx"], item["source_name"])
        for item in InterleavedMappingDataset(split_rows, transform=split_transform)[0]
    ] == [(3, "src_c"), (3, "src_c")]


class _ListStream(IterableDataset):
    def __init__(self, values):
        self.values = list(values)
        self.epoch = 0
        self.epochs = []

    def __iter__(self):
        yield from self.values

    def set_epoch(self, epoch: int):
        self.epochs.append(epoch)
        self.epoch = epoch


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_get_data_files_skips_non_table_artifacts(tmp_path):
    nested = tmp_path / "rank0"
    nested.mkdir()
    parquet_path = nested / "shard.parquet"
    parquet_path.write_bytes(b"PAR1")
    (tmp_path / "veomni_cli.yaml").write_text("train: {}\n")
    (tmp_path / "first.png").write_bytes(b"\x89PNG")

    files, loader = get_data_files(str(tmp_path))
    assert loader == "parquet"
    assert files == [str(parquet_path)]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_get_data_files_rejects_mixed_table_types(tmp_path):
    (tmp_path / "a.csv").write_text("x\n1\n")
    (tmp_path / "b.json").write_text("{}\n")
    with pytest.raises(ValueError, match="Mixed data file types"):
        get_data_files(str(tmp_path))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_get_data_files_empty_directory_errors(tmp_path):
    (tmp_path / "readme.md").write_text("not data")
    with pytest.raises(FileNotFoundError, match="No supported data files"):
        get_data_files(str(tmp_path))


def _schema_mismatched_sources():
    """The column shapes from the reported VLM failure: path strings vs embedded images.

    The embedded column is the list-of-struct feature the error message prints as
    ``[{'bytes': ..., 'path': ...}]``; it decodes to ``{'bytes': <bytes>, 'path': None}``,
    the shape ``image_utils.load_image`` consumes. ``Sequence({...})`` is not used because
    it decodes ``bytes`` as a single-element list, which no loader can read.
    """
    import io

    from datasets import Dataset as HFDataset
    from datasets import Features, Sequence, Value
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, format="PNG")
    png = buffer.getvalue()
    path_images = HFDataset.from_dict(
        {"images": [["a.jpg"]]},
        features=Features({"images": Sequence(Value("string"))}),
    )
    embedded_images = HFDataset.from_dict(
        {"images": [[{"bytes": png, "path": None}]]},
        features=Features({"images": [{"bytes": Value("binary"), "path": Value("null")}]}),
    )
    return path_images, embedded_images


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("datasets_type", ["mapping", "iterable"])
def test_interleave_multisource_schema_mismatch_is_actionable(datasets_type):
    from veomni.data.dataset import _interleave_multisource

    sources = _schema_mismatched_sources()
    if datasets_type == "iterable":
        sources = tuple(source.to_iterable_dataset() for source in sources)

    # The bare schema-mismatch ValueError must carry the source names and a hint.
    with pytest.raises(ValueError, match="veomni_weighted_multisource") as excinfo:
        _interleave_multisource(list(sources), [0.5, 0.5], 42, ["source_a", "source_b"])
    assert "source_a" in str(excinfo.value) and "source_b" in str(excinfo.value)
    # The weighted multisource dataset is iterable-only; the hint must say so.
    assert "datasets_type: iterable" in str(excinfo.value)
    assert "can't be aligned" in str(excinfo.value.__cause__)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_interleave_multisource_numeric_source_names_format():
    # YAML `names: [1, 2]` must not turn the hint into a TypeError.
    from veomni.data.dataset import _interleave_multisource

    sources = tuple(source.to_iterable_dataset() for source in _schema_mismatched_sources())
    with pytest.raises(ValueError, match="Failed to interleave") as excinfo:
        _interleave_multisource(list(sources), [0.5, 0.5], 42, [1, 2])
    assert "1, 2" in str(excinfo.value)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_interleave_multisource_non_alignment_errors_pass_through():
    from datasets import Dataset as HFDataset

    from veomni.data.dataset import _interleave_multisource

    # Plain (mapping) datasets validate probabilities at construction time.
    left = HFDataset.from_dict({"images": ["a.jpg"]})
    right = HFDataset.from_dict({"images": ["b.jpg"]})

    # Only schema-alignment errors are enriched; other ValueErrors surface as-is.
    with pytest.raises(ValueError, match="do not sum to 1") as excinfo:
        _interleave_multisource([left, right], [0.9, 0.9], 42, ["source_a", "source_b"])
    assert "source_a" not in str(excinfo.value)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_get_data_files_warns_when_skipping_dir_artifacts(tmp_path, monkeypatch, caplog):
    # VeOmni's logger does not propagate to pytest's root capture handler.
    monkeypatch.setattr(dataset_module.logger, "handlers", [caplog.handler])
    caplog.set_level("WARNING", logger=dataset_module.__name__)
    (tmp_path / "shard.jsonl").write_text("{}\n")
    (tmp_path / "readme.md").write_text("not data")

    files, _ = get_data_files(str(tmp_path))
    assert files == [str(tmp_path / "shard.jsonl")]
    warnings = [r for r in caplog.records if r.name == dataset_module.__name__]
    assert any("readme.md" in r.getMessage() for r in warnings)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_get_data_files_rejects_unsupported_explicit_file(tmp_path):
    # An explicitly listed path is a user assertion (usually a typo): keep the hard
    # error so the typo surfaces, instead of a warning the user may never read.
    readme = tmp_path / "readme.md"
    readme.write_text("not data")

    with pytest.raises(ValueError, match="md files are not supported"):
        get_data_files(str(readme))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_get_data_files_skips_auxiliary_metadata_files(tmp_path, monkeypatch, caplog):
    # HuggingFace metadata files carry a supported extension, so a scan used to
    # collect them as data and reject the directory with "Mixed data file types".
    monkeypatch.setattr(dataset_module.logger, "handlers", [caplog.handler])
    caplog.set_level("WARNING", logger=dataset_module.__name__)
    for name in ("dataset_infos.json", "dataset_info.json", "state.json"):
        (tmp_path / name).write_text("{}")
    parquet = tmp_path / "train-00000-of-00001.parquet"
    parquet.write_bytes(b"PAR1")

    files, loader = get_data_files(str(tmp_path))
    assert loader == "parquet"
    assert files == [str(parquet)]
    messages = [r.getMessage() for r in caplog.records if r.name == dataset_module.__name__]
    for name in ("dataset_infos.json", "dataset_info.json", "state.json"):
        assert any(name in message for message in messages)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_get_data_files_metadata_only_directory_explains_itself(tmp_path, monkeypatch, caplog):
    # Only metadata is left, so the generic "no supported data files" would name jsonl as
    # supported right after skipping metadata.jsonl; say what was found instead.
    monkeypatch.setattr(dataset_module.logger, "handlers", [caplog.handler])
    caplog.set_level("WARNING", logger=dataset_module.__name__)
    (tmp_path / "metadata.jsonl").write_text('{"file_name": "a.png"}\n')

    with pytest.raises(FileNotFoundError, match="Only HuggingFace metadata files were found"):
        get_data_files(str(tmp_path))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_iterable_drop_last_equalizes_ranks():
    source = list(range(15))
    ranks = [
        list(ShardedIterableDataset(_ListStream(source), dp_rank=rank, dp_size=8, repeat=False)) for rank in range(8)
    ]
    assert [len(items) for items in ranks] == [1] * 8
    assert [items[0] for items in ranks] == list(range(8))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_iterable_one_pass_does_not_replay():
    stream = ShardedIterableDataset(_ListStream([0, 1]), repeat=False)
    assert list(stream) == [0, 1]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_iterable_repeat_replays_until_consumed():
    stream = ShardedIterableDataset(_ListStream([0, 1]), repeat=True)
    assert list(islice(stream, 5)) == [0, 1, 0, 1, 0]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_iterable_repeat_drops_incomplete_round_before_replay():
    source = [0, 1, 2]
    ranks = [
        list(islice(ShardedIterableDataset(_ListStream(source), dp_rank=rank, dp_size=2, repeat=True), 4))
        for rank in range(2)
    ]
    assert ranks[0] == [0, 0, 0, 0]
    assert ranks[1] == [1, 1, 1, 1]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_iterable_repeat_exits_when_source_shorter_than_dp():
    ranks = [
        list(islice(ShardedIterableDataset(_ListStream([0]), dp_rank=rank, dp_size=2, repeat=True), 4))
        for rank in range(2)
    ]
    assert ranks == [[], []]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_iterable_repeat_advances_inner_epoch():
    inner = _ListStream(["a"])
    stream = ShardedIterableDataset(inner, repeat=True, seed=10)
    stream.set_epoch(3)
    assert list(islice(stream, 2)) == ["a", "a"]
    assert inner.epochs == [13, 14]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_iterable_hf_dataset_keeps_every_row_with_multiple_workers():
    """A wrapped HF dataset shards itself across workers; we must not drop its rows."""
    from datasets import Dataset as HFDataset
    from torch.utils.data import DataLoader

    for num_workers in (0, 2):
        raw = HFDataset.from_dict({"id": list(range(48))}).to_iterable_dataset(num_shards=1)
        stream = ShardedIterableDataset(raw, dp_rank=0, dp_size=1, repeat=False)
        rows = [row["id"] for row in DataLoader(stream, batch_size=None, num_workers=num_workers)]
        assert sorted(rows) == list(range(48)), f"num_workers={num_workers}: got {len(rows)} rows"


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_iterable_hf_dataset_still_shards_across_dp_ranks():
    from datasets import Dataset as HFDataset
    from torch.utils.data import DataLoader

    raw = HFDataset.from_dict({"id": list(range(48))}).to_iterable_dataset(num_shards=1)
    ranks = []
    for rank in range(2):
        stream = ShardedIterableDataset(raw, dp_rank=rank, dp_size=2, repeat=False)
        ranks.append([row["id"] for row in DataLoader(stream, batch_size=None, num_workers=2)])
    assert [len(items) for items in ranks] == [24, 24]
    assert sorted(ranks[0] + ranks[1]) == list(range(48))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_iterable_hf_dataset_repeat_passes_do_not_overlap_across_workers(tmp_path):
    """Per-pass set_epoch must not race on HF's shared-memory epoch across workers."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from torch.utils.data import DataLoader, get_worker_info

    sizes = {0: 5, 1: 3}  # file index -> rows; ids 0..4 live in file 0, 5..7 in file 1
    pq.write_table(pa.table({"id": list(range(0, 5))}), tmp_path / "part-0.parquet")
    pq.write_table(pa.table({"id": list(range(5, 8))}), tmp_path / "part-1.parquet")
    files = sorted(str(p) for p in tmp_path.glob("*.parquet"))
    raw = load_dataset("parquet", data_files=files, split="train", streaming=True).shuffle(seed=1, buffer_size=4)
    raw = raw.map(lambda x: {"id": x["id"], "wid": get_worker_info().id})
    stream = ShardedIterableDataset(raw, dp_rank=0, dp_size=1, repeat=True)

    per_worker = {0: [], 1: []}
    for i, row in enumerate(DataLoader(stream, batch_size=None, num_workers=2)):
        per_worker[int(row["wid"])].append(0 if row["id"] < 5 else 1)
        if i == 1999:
            break

    def file_per_pass(seq):
        files_read, i = [], 0
        while i < len(seq) and i + sizes[seq[i]] <= len(seq):
            files_read.append(seq[i])
            i += sizes[seq[i]]
        return files_read

    w0, w1 = file_per_pass(per_worker[0]), file_per_pass(per_worker[1])
    overlaps = sum(a == b for a, b in zip(w0, w1))
    assert overlaps == 0, f"{overlaps}/{min(len(w0), len(w1))} passes had both workers read the same shard"


def _sharded_resume_transform(row):
    return {"id": int(row["id"]), "len": 10}


def _sharded_resume_get_length(sample):
    return sample["len"]


def _sharded_resume_identity_collate(samples):
    return samples


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_sharded_iterable_resume_hf_parquet_exact_and_cross_dir(tmp_path):
    """ShardedIterableDataset must checkpoint HF stream state and resume across passes and temp dirs."""
    import shutil

    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import load_dataset

    from veomni.data.dataset import IterativeDataset

    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    dir_a.mkdir()
    for shard in range(4):
        start = shard * 6
        pq.write_table(pa.table({"id": list(range(start, start + 6))}), dir_a / f"part-{shard}.parquet")
    shutil.copytree(dir_a, dir_b)

    def make_stream(root, rank):
        files = sorted(str(p) for p in root.glob("*.parquet"))
        raw = load_dataset("parquet", data_files=files, split="train", streaming=True)
        return IterativeDataset(ShardedIterableDataset(raw, dp_rank=rank, dp_size=2, repeat=True, seed=7))

    for rank in (0, 1):
        expected = [row["id"] for row in islice(make_stream(dir_a, rank), 20)]

        first_stream = make_stream(dir_a, rank)
        it1 = iter(first_stream)
        part1 = [next(it1)["id"] for _ in range(5)]
        sd1 = first_stream.state_dict()
        assert sd1["dataset"] is not None
        assert sd1["dataset"]["inner_state"] is not None

        # Round-trip before iterating must preserve pending resume state.
        second_stream = make_stream(dir_b, rank)
        second_stream.load_state_dict(sd1)
        assert second_stream.state_dict() == sd1

        # Also cover a consecutive second resume crossing the repeat=True pass boundary.
        it2 = iter(second_stream)
        part2 = [next(it2)["id"] for _ in range(5)]
        sd2 = second_stream.state_dict()
        assert sd2["dataset"]["inner_state"] is not None

        third_stream = make_stream(dir_b, rank)
        third_stream.load_state_dict(sd2)
        part3 = [row["id"] for row in islice(third_stream, 10)]
        assert part1 + part2 + part3 == expected

        # Advancing to a new epoch before iterating must discard stale resume state.
        next_epoch_stream = make_stream(dir_b, rank)
        next_epoch_stream.load_state_dict(sd1)
        next_epoch_stream.set_epoch(1)
        ref_epoch1 = make_stream(dir_b, rank)
        ref_epoch1.set_epoch(1)
        assert [row["id"] for row in islice(next_epoch_stream, 5)] == [row["id"] for row in islice(ref_epoch1, 5)]

        # Clearing stream state on multisource reset must drop stale active cursors before re-iterating.
        from veomni.data.dataset import _clear_hf_starting_state_dict

        _clear_hf_starting_state_dict(first_stream)
        reset_sd = first_stream.state_dict()
        assert reset_sd["dataset"]["pass_i"] == 0
        assert reset_sd["dataset"]["index"] == 0
        assert reset_sd["dataset"]["pass_consumed"] == 0
        restarted = make_stream(dir_b, rank)
        restarted.load_state_dict(reset_sd)
        assert [row["id"] for row in islice(restarted, 5)] == expected[:5]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_sharded_iterable_resume_plain_stream_across_repeat_tail():
    """Resuming near the incomplete tail of a repeat=True pass must advance to the next pass."""
    source = [0, 1, 2, 3, 4]  # odd length -> 1 leftover item after 2 DP rounds of size 2
    for rank in (0, 1):
        expected = list(islice(ShardedIterableDataset(_ListStream(source), dp_rank=rank, dp_size=2, repeat=True), 6))

        s1 = ShardedIterableDataset(_ListStream(source), dp_rank=rank, dp_size=2, repeat=True)
        it = iter(s1)
        prefix = [next(it) for _ in range(2)]  # stops right before the leftover item 4
        sd = s1.state_dict()

        s2 = ShardedIterableDataset(_ListStream(source), dp_rank=rank, dp_size=2, repeat=True)
        s2.load_state_dict(sd)
        suffix = list(islice(s2, 4))
        assert prefix + suffix == expected

    # A zero-row checkpoint on a source shorter than dp_size must keep fresh-pass stopping rules.
    short_fresh = ShardedIterableDataset(_ListStream([0]), dp_rank=0, dp_size=2, repeat=True)
    zero_sd = short_fresh.state_dict()
    short_resumed = ShardedIterableDataset(_ListStream([0]), dp_rank=0, dp_size=2, repeat=True)
    short_resumed.load_state_dict(zero_sd)
    assert list(short_resumed) == []


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_sharded_iterable_resume_multisource_dynamic_batch_no_replay(tmp_path):
    """WeightedMultiSource + DynamicBatchingSize + StatefulDataLoader must not rewind shards after buffer drain."""
    import shutil

    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import load_dataset

    from veomni.data.dataset import IterativeDataset, WeightedMultiSourceDataset

    dir_a = tmp_path / "ms_a"
    dir_b = tmp_path / "ms_b"
    for src_idx, base in enumerate((0, 1000)):
        src_dir = dir_a / f"src_{src_idx}"
        src_dir.mkdir(parents=True)
        for shard in range(8):
            start = base + shard * 20
            pq.write_table(pa.table({"id": list(range(start, start + 20))}), src_dir / f"part-{shard}.parquet")
    shutil.copytree(dir_a, dir_b)

    def make_loader(root, shuffle):
        datasets = []
        for src_idx in (0, 1):
            files = sorted(str(p) for p in (root / f"src_{src_idx}").glob("*.parquet"))
            raw = load_dataset("parquet", data_files=files, split="train", streaming=True)
            if shuffle:
                raw = raw.shuffle(seed=42, buffer_size=4)
            sharded = ShardedIterableDataset(raw, dp_rank=0, dp_size=2, repeat=False, seed=42)
            datasets.append(IterativeDataset(sharded, transform=_sharded_resume_transform))
        ms = WeightedMultiSourceDataset(
            datasets=datasets,
            weights=[0.5, 0.5],
            seed=42,
            level="sample",
            source_names=["src_0", "src_1"],
            source_ids=["src_0", "src_1"],
            upstream_sharded=True,
            stopping_strategy="first_exhausted",
        )
        dyn = DynamicBatchingSizeDataset(
            ms,
            micro_batch_seq_length=20,
            ready_for_micro_batch_threshold=4,
            dynamic_batching_collate_fn=_sharded_resume_identity_collate,
            get_length_fn=_sharded_resume_get_length,
            save_by_idx=False,
        )
        return DistributedDataloader(
            dyn,
            batch_size=1,
            num_workers=2,
            persistent_workers=True,
            collate_fn=_wrapper_take_first,
        )

    # Unshuffled multi-worker resume must match the uninterrupted stream exactly.
    dl_ref = make_loader(dir_a, shuffle=False)
    ref_ids = [s["id"] for b in islice(dl_ref, 30) for s in b]
    del dl_ref

    dl1 = make_loader(dir_a, shuffle=False)
    it1 = iter(dl1)
    prefix = [s["id"] for _ in range(10) for s in next(it1)]
    sd = dl1.state_dict()
    del it1, dl1
    for w_idx in (0, 1):
        ws = sd["_snapshot"]["_worker_snapshots"][f"worker_{w_idx}"]
        ds_state = ws.get("dataset_state") or ws["fetcher_state"].get("dataset_iter_state")
        w_states = ds_state["dynamic_batch_upstream_dataset_state"]["runtime"]["dataset_states"]
        for sn in ("src_0", "src_1"):
            assert w_states[sn]["dataset"] is not None
            assert w_states[sn]["dataset"]["inner_state"] is not None

    dl2 = make_loader(dir_b, shuffle=False)
    dl2.load_state_dict(sd)
    suffix = [s["id"] for b in islice(dl2, 20) for s in b]
    del dl2
    assert prefix + suffix == ref_ids

    # Shuffled multi-worker resume must not replay already-consumed samples past the buffer.
    dl3 = make_loader(dir_a, shuffle=True)
    it3 = iter(dl3)
    before_ids = [s["id"] for _ in range(10) for s in next(it3)]
    sd3 = dl3.state_dict()
    del it3, dl3

    dl4 = make_loader(dir_b, shuffle=True)
    dl4.load_state_dict(sd3)
    after_ids = [s["id"] for b in islice(dl4, 25) for s in b]
    del dl4
    assert len(after_ids) >= 40
    assert set(before_ids).isdisjoint(set(after_ids)), f"Replayed samples: {set(before_ids) & set(after_ids)}"
