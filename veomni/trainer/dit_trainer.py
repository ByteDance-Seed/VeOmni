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
import os
import pickle as pk
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Optional, Sequence

import torch
import torch.distributed as dist
from datasets import Dataset
from transformers import PreTrainedModel
from transformers.modeling_outputs import ModelOutput

from veomni.data.multimodal.dit import (
    data_transform as _data_transform_register,  # noqa: F401  (import side effect: registers dit_offline / dit_online / minimax_h3_online transforms)
)

from ..arguments import DataArguments, ModelArguments, TrainingArguments, VeOmniArguments
from ..data import build_data_transform, build_dataloader
from ..data.data_collator import DataCollator
from ..distributed.parallel_state import get_parallel_state, use_parallel_state
from ..models import MODEL_CONFIG_REGISTRY, MODELING_REGISTRY, build_config, build_foundation_model
from ..models.model_runtime import VeOmniModelRuntime
from ..utils import helper
from ..utils.device import (
    get_device_type,
    synchronize,
)
from ..utils.loss_utils import contains_padding, reject_objective_padding, synchronize_step_begin_error
from .base import BaseTrainer, VeOmniIter


logger = helper.create_logger(__name__)


class OfflineEmbeddingSaver:
    def __init__(
        self,
        save_path: str,
        dataset_length: int = 0,
        shard_num: int = 1,
        max_shard=1000,
        *,
        train_steps: Optional[int] = None,
        micro_batch_size: Optional[int] = None,
        dataloader_batch_size: Optional[int] = None,
    ):
        from ..distributed.parallel_state import get_parallel_state

        self.dp_rank = get_parallel_state().dp_rank
        dp_size = get_parallel_state().dp_size
        if dp_size * shard_num > max_shard:
            shard_num = max_shard // dp_size
            logger.info_rank0(f"shard_num * dp_size must be smaller than max_shard, set shard_num = {shard_num}")
        self.shard_num = shard_num
        self.max_shard = max_shard
        self.index = 0
        self.buffer = []
        self._staged_shards: list[tuple[str, str, list[Any]]] = []

        self.save_path = save_path
        self.dataset_length = dataset_length
        self.train_steps = train_steps
        self.micro_batch_size = micro_batch_size
        self.dataloader_batch_size = dataloader_batch_size
        self.batch_len = math.ceil(dataset_length / self.shard_num)
        logger.info(f"Rank [{self.dp_rank}] save to [{self.save_path}] each batch_len [{self.batch_len}].")
        os.makedirs(self.save_path, exist_ok=True)
        self.rest_len = self.dataset_length

    @staticmethod
    def _cpu_recursive(obj):
        """Move tensors to CPU recursively, leave other types unchanged."""
        if isinstance(obj, torch.Tensor):
            return obj.cpu()
        if isinstance(obj, dict):
            return {k: OfflineEmbeddingSaver._cpu_recursive(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(OfflineEmbeddingSaver._cpu_recursive(v) for v in obj)
        return obj

    def to_save_bytes(self, save_item: Dict[str, torch.Tensor]):
        converted_dict = {}
        for key in list(save_item.keys()):
            converted_dict[key] = pk.dumps(self._cpu_recursive(save_item[key]))
            del save_item[key]
        return converted_dict

    def _append_item(self, save_item: Dict[str, torch.Tensor]):
        if self.rest_len > 0:  # 多余的dummy data buffer 不保存
            self.buffer.append(self.to_save_bytes(save_item))
            self.rest_len -= 1

    def save(self, save_item):
        self._append_item(save_item)
        if len(self.buffer) >= self.batch_len:
            ds = Dataset.from_list(self.buffer)
            ds.to_parquet(os.path.join(self.save_path, f"rank_{self.dp_rank}_shard_{self.index}.parquet"))
            self.buffer = []
            self.index += 1

    def save_last(self):
        if len(self.buffer) > 0:
            ds = Dataset.from_list(self.buffer)
            ds.to_parquet(os.path.join(self.save_path, f"rank_{self.dp_rank}_shard_{self.index}.parquet"))
            self.buffer = []
            self.index += 1

    def _state_payload(self):
        return {
            "version": 1,
            "save_path": os.path.realpath(self.save_path),
            "dp_rank": self.dp_rank,
            "dataset_length": self.dataset_length,
            "shard_num": self.shard_num,
            "train_steps": self.train_steps,
            "micro_batch_size": self.micro_batch_size,
            "dataloader_batch_size": self.dataloader_batch_size,
            "index": self.index,
            "rest_len": self.rest_len,
        }

    def prepare_checkpoint_state(self):
        """Stage buffered rows so a failed checkpoint save does not publish an extra shard."""
        if len(self.buffer) > 0:
            rows = self.buffer
            staged_path = os.path.join(self.save_path, f".pending_rank_{self.dp_rank}_shard_{self.index}.parquet")
            final_path = os.path.join(self.save_path, f"rank_{self.dp_rank}_shard_{self.index}.parquet")
            ds = Dataset.from_list(rows)
            ds.to_parquet(staged_path)
            self._staged_shards.append((staged_path, final_path, rows))
            self.buffer = []
            self.index += 1
        return self._state_payload()

    def commit_checkpoint_shards(self):
        """Publish shards staged during ``prepare_checkpoint_state`` once cursor files succeed."""
        while self._staged_shards:
            staged_path, final_path, _ = self._staged_shards.pop(0)
            os.replace(staged_path, final_path)

    def abort_checkpoint_shards(self):
        """Discard unpublished staged shards and restore the writer buffer on save failure."""
        restored: list[Any] = []
        while self._staged_shards:
            staged_path, _, rows = self._staged_shards.pop()
            self.index -= 1
            restored = rows + restored
            try:
                if os.path.exists(staged_path):
                    os.remove(staged_path)
            except OSError:
                pass
        if restored:
            self.buffer = restored + self.buffer

    def state_dict(self):
        """Flush rows before recording the corresponding data cursor."""
        self.save_last()
        return self._state_payload()

    def validate_state_dict(self, state):
        """Reject missing or extra output shards before restoring a cursor."""
        if not isinstance(state, dict) or state.get("version") != 1:
            raise ValueError("Offline embedding checkpoint has no supported writer state")
        expected = {
            "save_path": os.path.realpath(self.save_path),
            "dp_rank": self.dp_rank,
            "dataset_length": self.dataset_length,
            "shard_num": self.shard_num,
        }
        for key in ("train_steps", "micro_batch_size", "dataloader_batch_size"):
            current = getattr(self, key)
            if current is not None or state.get(key) is not None:
                expected[key] = current
        if any(state.get(key) != value for key, value in expected.items()):
            raise ValueError("Offline embedding output or writer geometry differs from the checkpoint")
        index, rest_len = state.get("index"), state.get("rest_len")
        if (
            type(index) is not int
            or index < 0
            or type(rest_len) is not int
            or not 0 <= rest_len <= self.dataset_length
            or self.buffer
        ):
            raise ValueError("Offline embedding writer state is invalid")

        prefix, suffix = f"rank_{self.dp_rank}_shard_", ".parquet"
        shard_files = {}
        for name in os.listdir(self.save_path):
            if name.startswith(prefix) and name.endswith(suffix):
                number = name[len(prefix) : -len(suffix)]
                if not number.isdecimal() or str(int(number)) != number or int(number) in shard_files:
                    raise ValueError("Offline embedding output contains an unexpected shard name")
                shard_files[int(number)] = os.path.join(self.save_path, name)
        if set(shard_files) != set(range(index)):
            raise ValueError("Offline embedding output shards differ from the saved writer position")

        import pyarrow.parquet as parquet

        rows = sum(parquet.read_metadata(shard_files[number]).num_rows for number in range(index))
        if rows != self.dataset_length - rest_len:
            raise ValueError("Offline embedding output row count differs from the saved writer position")

    def load_state_dict(self, state):
        self.validate_state_dict(state)
        self.index, self.rest_len = state["index"], state["rest_len"]


@dataclass
class DiTDataCollator(DataCollator):
    def __call__(self, features: Sequence[Dict[str, "torch.Tensor"]]) -> Dict[str, "torch.Tensor"]:
        batch = defaultdict(list)

        # Fill keys missing from a sample with None so every column stays aligned with its samples.
        keys = dict.fromkeys(key for feature in features for key in feature)
        for feature in features:
            for key in keys:
                batch[key].append(feature.get(key))

        return batch


@dataclass
class DiTModelArguments(ModelArguments):
    condition_model_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to condition model."},
    )
    condition_model_cfg: Optional[Dict] = field(
        default_factory=dict,
        metadata={"help": "Config for condition model."},
    )


@dataclass
class DiTDataArguments(DataArguments):
    supports_torch_compile = False
    mm_configs: Optional[Dict] = field(
        default_factory=dict,
        metadata={"help": "Config for multimodal input."},
    )
    offline_embedding_save_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Path to save offline embeddings."},
    )
    data_transform: Optional[str] = field(
        default="dit_online",
        metadata={
            "help": "Override the DATA_TRANSFORM_REGISTRY transform name. "
            "When None, DiTTrainer picks dit_offline/dit_online by training_task."
        },
    )
    log_sample: bool = field(
        default=True,
        metadata={"help": "Whether to print the first micro batch example to the log."},
    )


@dataclass
class DiTTrainingArguments(TrainingArguments):
    training_task: Literal["offline_training", "online_training", "offline_embedding"] = field(
        default="online_training",
        metadata={
            "help": "Training task. offline_training: training offline embedded data. "
            "online_training: training raw data online. offline_embedding: embedding raw data."
        },
    )


@dataclass
class VeOmniDiTArguments(VeOmniArguments):
    model: DiTModelArguments = field(default_factory=DiTModelArguments)
    data: DiTDataArguments = field(default_factory=DiTDataArguments)
    train: DiTTrainingArguments = field(default_factory=DiTTrainingArguments)


class DiTModelRuntime(VeOmniModelRuntime):
    """A DiT and the frozen condition model that feeds it.

    ``offline_embedding`` runs the condition model only, so the parallelize and
    optimizer steps are overridden to no-ops rather than the build sequence
    itself, which would then have to be kept in step with the base by hand.
    """

    condition_model: PreTrainedModel = None
    _veomni_offline_condition_runtime = True

    def _build_model(self):
        logger.info_rank0("Build model")
        args: DiTModelArguments = self.args
        dit_config = build_config(args.config_path, ops_implementation=args.ops_implementation, **args.model_config)
        self.model_config = dit_config
        logger.info_rank0(f"Detected DiT model type: {dit_config.model_type}.")
        self._build_condition_model(dit_config.condition_model_type)
        if self.train_args.training_task != "offline_embedding":
            logger.info_rank0(f"Task: {self.train_args.training_task}, prepare dit model.")
            self.model = build_foundation_model(
                config_path=args.config_path,
                weights_path=args.model_path,
                torch_dtype="float32" if args.accelerator.fsdp_config.mixed_precision.enable else "bfloat16",
                init_device=args.accelerator.init_device,
                ops_implementation=args.ops_implementation,
                config_kwargs=args.model_config,
            )
            self.model_config = getattr(self.model, "config", None)
        else:
            self.model = None
            logger.info_rank0(f"Task: {self.train_args.training_task}, dit model is not prepared.")

    def _build_condition_model(self, condition_model_type: str) -> None:
        args: DiTModelArguments = self.args
        config_class = MODEL_CONFIG_REGISTRY[condition_model_type]()
        condition_cfg = config_class.from_pretrained(
            args.condition_model_path,
            seed=self.train_args.seed,  # seed for randn noise and scheduler
            ops_implementation=args.ops_implementation,
            **args.condition_model_cfg,
        )
        model_class = MODELING_REGISTRY[condition_model_type]()
        if self.train_args.training_task == "offline_training":
            self.condition_model = model_class._from_config(condition_cfg, meta_init=True)
            logger.info_rank0("Condition model loaded with empty weights.")
        else:
            self.condition_model = model_class._from_config(condition_cfg)
            self.condition_model.to(get_device_type())
            logger.info_rank0("Condition model loaded.")

    def _freeze_model_module(self):
        self.condition_model.requires_grad_(False)

        if self.train_args.training_task != "offline_embedding":
            super()._freeze_model_module()

    def extra_state(self) -> dict[str, Any]:
        """Model-bound state: the condition model's noise/timestep generator."""
        rng_state_dict = getattr(self.condition_model, "rng_state_dict", None)
        if (
            self.condition_model is not None
            and rng_state_dict is None
            and getattr(self.condition_model, "generator", None) is not None
        ):
            logger.warning_rank0(
                "Condition model owns a ``generator`` but exposes no ``rng_state_dict``; "
                "its noise/timestep stream will not be restored across a resume."
            )
        return {} if rng_state_dict is None else {"condition_model_rng_state": rng_state_dict()}

    def load_extra_state(self, extra_state: dict[str, Any]) -> None:
        condition_model_rng_state = extra_state.get("condition_model_rng_state")
        if condition_model_rng_state is None:
            return
        loader = getattr(self.condition_model, "load_rng_state_dict", None)
        if loader is None:
            logger.warning_rank0(
                "Checkpoint carries condition-model RNG state but the model cannot restore it; "
                "the resumed run may replay its initial noise stream."
            )
        else:
            loader(condition_model_rng_state)

    def offline_condition_state(self) -> dict[str, Any]:
        """Capture condition-model RNG for a cursor-only embedding checkpoint."""
        condition = self.condition_model
        if condition is None:
            raise RuntimeError("Offline embedding requires a condition model")
        getter = getattr(condition, "rng_state_dict", None)
        setter = getattr(condition, "load_rng_state_dict", None)
        if callable(getter) != callable(setter) or (
            getattr(condition, "generator", None) is not None and not callable(getter)
        ):
            raise RuntimeError("Offline condition model cannot save and restore its private RNG")
        rng_state = getter() if callable(getter) else None
        if callable(getter) and not isinstance(rng_state, dict):
            raise RuntimeError("Offline condition model returned an invalid private RNG state")
        return {
            "version": 1,
            "condition_type": f"{type(condition).__module__}.{type(condition).__qualname__}",
            "rng_state": rng_state,
        }

    def validate_offline_condition_state(self, state: dict[str, Any]) -> None:
        condition = self.condition_model
        getter = getattr(condition, "rng_state_dict", None)
        setter = getattr(condition, "load_rng_state_dict", None)
        expected_type = f"{type(condition).__module__}.{type(condition).__qualname__}"
        if (
            not isinstance(state, dict)
            or state.get("version") != 1
            or state.get("condition_type") != expected_type
            or "rng_state" not in state
            or callable(getter) != callable(setter)
            or (getattr(condition, "generator", None) is not None and not callable(getter))
            or (state["rng_state"] is None) == callable(getter)
            or (callable(getter) and not isinstance(state["rng_state"], dict))
        ):
            raise ValueError("Offline condition-model RNG state cannot be safely restored")

    def load_offline_condition_state(self, state: dict[str, Any]) -> None:
        self.validate_offline_condition_state(state)
        if state["rng_state"] is not None:
            self.condition_model.load_rng_state_dict(state["rng_state"])

    def _build_parallelized_model(self) -> None:
        """``offline_embedding`` builds no DiT, so there is nothing to wrap."""
        if self.train_args.training_task != "offline_embedding":
            super()._build_parallelized_model()

    def _build_model_assets(self) -> None:
        """A DiT reads latents, not text — there is no preprocessor to load.

        That leaves the config, and only a run that trains the DiT has one worth
        exporting: ``offline_embedding`` builds no DiT at all, it writes cached
        condition embeddings, which need no model sidecars.
        """
        self.model_assets = [self.model_config] if self.train_args.training_task != "offline_embedding" else []

    def _build_optimizer(self, param_groups=None) -> None:
        """``offline_embedding`` trains nothing, so there is nothing to optimize."""
        if self.train_args.training_task != "offline_embedding":
            super()._build_optimizer(param_groups=param_groups)

    def load(self) -> None:
        if self.train_args.training_task != "offline_embedding":
            super().load()

    def save_dcp(self, state) -> None:
        if self.train_args.training_task != "offline_embedding":
            super().save_dcp(state)

    def save_hf_or_lora(self, state, stage: str = "step_end") -> None:
        if self.train_args.training_task != "offline_embedding":
            super().save_hf_or_lora(state, stage=stage)

    def save_model_assets(self) -> None:
        if self.train_args.training_task != "offline_embedding":
            super().save_model_assets()


class DiTTrainer:
    """
    DiT Trainer merging BaseTrainer infrastructure with DiT-specific model setup.
    Reuses BaseTrainer's callbacks, dataloader building (with MainCollator/DiTConcatCollator),
    and training loop; overrides model building and forward pass.
    """

    training_task: Literal["offline_training", "online_training", "offline_embedding"]
    offline_embedding_save_dir: str = None
    offline_embedding_saver: OfflineEmbeddingSaver = None
    # Share of the step's loss carried by the micro batch currently in flight.
    # ``train_step`` sets it per micro batch; the default keeps a direct
    # ``forward_backward_step`` call (one micro batch) unweighted.
    micro_batch_loss_weight: float = 1.0

    def __init__(self, args: VeOmniDiTArguments):
        if args.train.channel_loss.enable:
            raise ValueError(
                "train.channel_loss is only supported by causal-LM trainers; DiTTrainer uses diffusion objectives."
            )
        self.base = BaseTrainer.__new__(BaseTrainer)
        self.base.args = args

        # rewrite _setup, setup arguments for dit training.
        # ``base._setup`` registers ParallelState; DiT then recomputes
        # dataloader_batch_size from ``dp_size``.
        self._setup()
        # Builds the condition model and, unless this is an embedding-only run,
        # the DiT itself along with its optimizer.
        self.base.model = self._build_model_runtime()
        self.base.offline_embedding_runtime = self.base.model if self.training_task == "offline_embedding" else None
        self.base.LOG_SAMPLE = args.data.log_sample

        with use_parallel_state(self.base.model.parallel_state):
            # rewrite _build_data_transform, build data transform for offline or online dit data
            self._build_data_transform()
            # rewrite _build_dataset, init offline_embedding_saver after build_dataset
            self._build_dataset()
            self.base.offline_cache_writer = self.offline_embedding_saver
            # Do not use maincollator in dit training
            # self.base._build_collate_fn()
            # rewrite _build_dataloader, build dataloader only on sp_rank_0 to save memory
            self._build_dataloader()

        if self.training_task != "offline_embedding":
            self.base._build_lr_scheduler()
            self.base._build_training_context(self.base.model)

        self.base._init_callbacks()

    @property
    def condition_model(self) -> PreTrainedModel:
        return self.base.model.condition_model

    def _build_model_runtime(self) -> DiTModelRuntime:
        """Build (and own) this job's DiT. Override to swap in another runtime."""
        return DiTModelRuntime(self.base.args.model, "base", train=self.base.args.train)

    def _setup(self):
        args: VeOmniDiTArguments = self.base.args
        # registers ParallelState("base") before seed
        self.base.device = self.base._setup(args)
        args.train.dyn_bsz = False
        # dataloader_batch_size was computed in __post_init__ when dyn_bsz was still True
        # (default), so it was set to 1. Recompute now that dyn_bsz=False.
        args.train.dataloader_batch_size = args.train.global_batch_size // get_parallel_state().dp_size
        if args.train.training_task == "offline_embedding":
            assert args.data.datasets_type == "mapping", "Datasets type must be mapping for offline embedding."
            if args.data.offline_embedding_save_dir is None:
                self.offline_embedding_save_dir = f"{args.data.train_path}_offline"
            else:
                self.offline_embedding_save_dir = args.data.offline_embedding_save_dir

            args.data.dataloader.drop_last = False
            args.data.dataloader.shuffle = False
            args.train.checkpoint.save_epochs = 0
            args.train.checkpoint.save_hf_weights = False
            # Keep one microbatch per step to limit video broadcast memory; embedding needs no accumulation.
            args.train.global_batch_size = args.train.micro_batch_size * get_parallel_state().dp_size
            args.train.dataloader_batch_size = args.train.micro_batch_size
            args.train.gradient_accumulation_steps = 1
            logger.info_rank0(
                f"Task offline_embedding. Drop last: {args.data.dataloader.drop_last}, shuffle: {args.data.dataloader.shuffle}"
            )
            args.train.num_train_epochs = 1

        self.training_task = args.train.training_task
        self.base.saves_model_state = self.training_task != "offline_embedding"

    def _build_data_transform(self):
        args: VeOmniDiTArguments = self.base.args
        logger.info(f"args.data.data_transform: {args.data.data_transform}, training_task: {self.training_task}")
        if self.training_task == "offline_training":
            self.base.data_transform = build_data_transform("dit_offline")
        else:
            self.base.data_transform = build_data_transform(
                args.data.data_transform,
                **args.data.mm_configs,
            )

    def _build_dataset(self):
        args: VeOmniDiTArguments = self.base.args
        self.base._build_dataset()
        if get_parallel_state().sp_enabled and get_parallel_state().sp_rank != 0:
            self.base.train_dataset = None

        if self.training_task == "offline_embedding":
            if not get_parallel_state().sp_enabled or get_parallel_state().sp_rank == 0:
                dp_rank = get_parallel_state().dp_rank
                dp_size = get_parallel_state().dp_size
                dataset_len = len(self.base.train_dataset)
                base_count = dataset_len // dp_size
                extra = dataset_len % dp_size
                valid_data_length = base_count + (1 if dp_rank < extra else 0)
                logger.info(f"Rank {args.train.global_rank} data length to save: {valid_data_length}")
                padded_len = (
                    math.ceil(self.base.train_dataset.data_len / args.train.global_batch_size)
                    * args.train.global_batch_size
                )
                # Keep the source length intact for MappingDataset's repeated-index mapping.
                self.base.train_dataset = torch.utils.data.Subset(self.base.train_dataset, range(padded_len))
                args._train_steps = padded_len // dp_size // args.train.dataloader_batch_size
                self.base.train_steps = args.train_steps
                self.offline_embedding_saver = OfflineEmbeddingSaver(
                    save_path=self.offline_embedding_save_dir,
                    dataset_length=valid_data_length,
                    train_steps=args.train_steps,
                    micro_batch_size=args.train.micro_batch_size,
                    dataloader_batch_size=args.train.dataloader_batch_size,
                )
            else:
                self.offline_embedding_saver = None

        # Sync _train_steps across the SP group AFTER padding so every rank
        # agrees on step count (required to avoid deadlocks in broadcast_object_list).
        if get_parallel_state().sp_enabled:
            steps_t = torch.zeros(1, dtype=torch.int64, device=torch.device(get_device_type()))
            if get_parallel_state().sp_rank == 0:
                steps_t[0] = args._train_steps
            dist.broadcast(
                steps_t,
                src=dist.get_global_rank(get_parallel_state().sp_group, 0),
                group=get_parallel_state().sp_group,
            )
            args._train_steps = int(steps_t.item())
            self.base.train_steps = args.train_steps

    def _build_dataloader(self):
        """Build dataloader with dyn_bsz=False for DiT (fixed batch)."""
        args = self.base.args
        if not get_parallel_state().sp_enabled or get_parallel_state().sp_rank == 0:
            resume_kwargs = {}
            if args.data.dataloader.type == "native":
                resume_kwargs["resume_replay_timeout_seconds"] = args.data.resume_replay_timeout_seconds
            self.base.train_dataloader = build_dataloader(
                dataloader_type=args.data.dataloader.type,
                dataset=self.base.train_dataset,
                micro_batch_size=args.train.micro_batch_size,
                global_batch_size=args.train.global_batch_size,
                dataloader_batch_size=args.train.dataloader_batch_size,
                max_seq_len=args.data.max_seq_len,
                train_steps=args.train_steps,
                bsz_warmup_ratio=args.train.bsz_warmup_ratio,
                bsz_warmup_init_mbtoken=args.train.bsz_warmup_init_mbtoken,
                dyn_bsz=args.train.dyn_bsz,
                dyn_bsz_runtime=args.train.dyn_bsz_runtime,
                dyn_bsz_count_mode=args.train.dyn_bsz_count_mode,
                dyn_bsz_physical_overflow_ratio=args.train.dyn_bsz_physical_overflow_ratio,
                dyn_bsz_buffer_size=args.data.dyn_bsz_buffer_size,
                num_workers=args.data.dataloader.num_workers,
                drop_last=args.data.dataloader.drop_last,
                pin_memory=args.data.dataloader.pin_memory,
                prefetch_factor=args.data.dataloader.prefetch_factor,
                persistent_workers=args.data.dataloader.persistent_workers,
                in_order=args.data.dataloader.in_order,
                seed=args.train.seed,
                shuffle=args.data.dataloader.shuffle,
                collate_fn=DiTDataCollator(),
                save_steps=args.train.checkpoint.save_steps,
                hf_save_steps=args.train.checkpoint.hf_save_steps,
                save_hf_weights=args.train.checkpoint.save_hf_weights,
                save_epochs=args.train.checkpoint.save_epochs,
                **resume_kwargs,
            )
        else:
            self.base.train_dataloader = None

    def on_train_begin(self):
        self.base.on_train_begin()

    def on_train_end(self):
        self.base.on_train_end()

    def on_epoch_begin(self):
        self.base.on_epoch_begin()

    def on_epoch_end(self):
        self.base.on_epoch_end()

    def on_step_begin(self, micro_batches=None):
        self.base.on_step_begin(micro_batches=micro_batches)

    def on_step_end(self, loss=None, loss_dict=None, grad_norm=None, aux_metrics=None):
        self.base.on_step_end(loss=loss, loss_dict=loss_dict, grad_norm=grad_norm, aux_metrics=aux_metrics)

    def preforward(self, micro_batch: Dict[str, Any]) -> Dict[str, Any]:
        """Preprocess micro batches before forward pass."""

        def _to_device(v: Any) -> Any:
            if isinstance(v, torch.Tensor):
                return v.to(self.base.device, non_blocking=True)
            if isinstance(v, dict):
                return {k: _to_device(vv) for k, vv in v.items()}
            if isinstance(v, list):
                return [_to_device(item) for item in v]
            return v

        micro_batch = {k: _to_device(v) for k, v in micro_batch.items()}
        if getattr(self.base, "LOG_SAMPLE", True):
            helper.print_example(example=micro_batch, rank=self.base.args.train.local_rank)
            self.base.LOG_SAMPLE = False
        return micro_batch

    @staticmethod
    def _num_samples(micro_batch: Dict[str, Any]) -> int:
        """Number of samples in a collated DiT micro batch (one list entry per sample)."""
        return len(next(iter(micro_batch.values())))

    def postforward(
        self, outputs: ModelOutput, micro_batch: Dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Postprocess model outputs after forward pass."""
        loss_dict: Dict[str, torch.Tensor] = outputs.loss
        loss_dict = {k: v * self.micro_batch_loss_weight for k, v in loss_dict.items()}
        loss = torch.stack(list(loss_dict.values())).sum()
        return loss, loss_dict

    @staticmethod
    def _unpack_dict_of_list(batch: Dict[str, Any]) -> list[Dict[str, Any]]:
        if not isinstance(batch, dict) or len(batch) == 0:
            return []
        keys = list(batch.keys())
        num_items = len(batch[keys[0]])
        return [{k: batch[k][idx] for k in keys} for idx in range(num_items)]

    def forward_backward_step(self, micro_batch: Dict[str, torch.Tensor]) -> tuple:
        if contains_padding(micro_batch):
            raise ValueError("DiT does not support padded micro-batches")
        micro_batch = self.preforward(micro_batch)
        if self.training_task == "online_training" or self.training_task == "offline_embedding":
            with torch.no_grad():
                micro_batch = self.condition_model.get_condition(**micro_batch)

        if self.training_task == "offline_embedding":
            if self.offline_embedding_saver is not None:  # sp_rank 0 save
                for item in self._unpack_dict_of_list(micro_batch):
                    self.offline_embedding_saver.save(item)
            del micro_batch
            return 0.0, {}

        with torch.no_grad():
            micro_batch = self.condition_model.process_condition(**micro_batch)

        with use_parallel_state(self.base.model.parallel_state), self.base.model_fwd_context:
            outputs = self.base.model(**micro_batch)

        loss: torch.Tensor
        loss_dict: Dict[str, torch.Tensor]
        # DiT postforward does not read ambient ParallelState.
        loss, loss_dict = self.postforward(outputs, micro_batch)

        with use_parallel_state(self.base.model.parallel_state), self.base.model_bwd_context:
            loss.backward()

        del micro_batch
        return loss, loss_dict

    def train_step(self, data_iterator: Any) -> Dict[str, float]:
        # SP broadcast of micro_batches
        with use_parallel_state(self.base.model.parallel_state):
            if get_parallel_state().sp_enabled:
                if get_parallel_state().sp_rank == 0:
                    micro_batches = next(data_iterator)
                else:
                    micro_batches = None

                obj_list = [micro_batches]
                dist.broadcast_object_list(
                    obj_list,
                    src=dist.get_global_rank(get_parallel_state().sp_group, 0),
                    group=get_parallel_state().sp_group,
                )
                micro_batches = obj_list[0]
            else:
                micro_batches = next(data_iterator)

        self.base._step_preflight_start_time = time.time()
        reject_objective_padding(micro_batches, "DiT")
        previous_step = self.base.state.global_step
        self.base.state.global_step += 1
        try:
            error = None
            try:
                self.base._reset_async_activation_offload_if_enabled(self.base.model)
                self.on_step_begin(micro_batches=micro_batches)
            except Exception as exc:  # noqa: BLE001 - synchronize before distributed model collectives
                error = exc
            synchronize_step_begin_error(error, "DiT")
        except BaseException:
            self.base.state.global_step = previous_step
            raise

        self.base.sync_before_train_step()

        total_loss = 0.0
        total_loss_dict = defaultdict(float)
        grad_norm = 0.0
        num_micro_batches = len(micro_batches)
        self.base.num_micro_batches = num_micro_batches
        # A partial final batch splits into uneven micro batches, so weight each one
        # by its share of the step's samples instead of 1 / num_micro_batches.
        micro_batch_num_samples = [self._num_samples(micro_batch) for micro_batch in micro_batches]
        total_num_samples = sum(micro_batch_num_samples)

        for micro_step, micro_batch in enumerate(micro_batches):
            self.micro_batch_loss_weight = micro_batch_num_samples[micro_step] / total_num_samples
            if self.training_task != "offline_embedding":
                self.base.model_reshard(micro_step, num_micro_batches)
                self.base._configure_hsdp_allreduce(micro_step, num_micro_batches)

            loss: torch.Tensor
            loss_dict: Dict[str, torch.Tensor]

            loss, loss_dict = self.forward_backward_step(micro_batch)

            if self.training_task != "offline_embedding":
                total_loss += loss.item()
                for k, v in loss_dict.items():
                    total_loss_dict[k] += v.item()

        if self.training_task != "offline_embedding":
            grad_norm = self.base.model.clip_grad_norm()
            self.base.model.optimizer.step()
            self.base.model.lr_scheduler.step()
            self.base.model.optimizer.zero_grad()

        self.on_step_end(loss=total_loss, loss_dict=dict(total_loss_dict), grad_norm=grad_norm)

    def train(self):
        args = self.base.args
        self.on_train_begin()
        if self.training_task == "offline_embedding":
            args.train.num_train_epochs = 1

        logger.info(
            f"Rank{args.train.local_rank} Start training. "
            f"Start step: {self.base.start_step}. "
            f"Train steps: {args.train_steps}. "
            f"Start epoch: {self.base.start_epoch}. "
            f"Train epochs: {args.train.num_train_epochs}."
        )

        for epoch in range(self.base.start_epoch, args.train.num_train_epochs):
            if self.base.train_dataloader is not None and hasattr(self.base.train_dataloader, "set_epoch"):
                self.base.train_dataloader.set_epoch(epoch)
            self.base.state.epoch = epoch
            self.on_epoch_begin()

            if self.base.train_dataloader is not None:
                self.base.data_iterator = VeOmniIter(
                    self.base.train_dataloader,
                    use_background_prefetcher=args.data.dataloader.use_background_prefetcher,
                )
            else:
                self.base.data_iterator = None

            for _ in range(self.base.start_step, args.train_steps):
                try:
                    self.train_step(self.base.data_iterator)
                except StopIteration:
                    logger.info(f"epoch:{epoch} Dataloader finished with drop_last {args.data.dataloader.drop_last}")
                    break

            self.on_epoch_end()
            self.base.start_step = 0
            helper.print_device_mem_info(f"VRAM usage after epoch {epoch + 1}")
            if args.data.dataloader.use_background_prefetcher:
                self.base.data_iterator.stop()

        self.on_train_end()

        if args.data.dataloader.use_background_prefetcher:
            self.base.data_iterator.stop()

        synchronize()

        if self.training_task == "offline_embedding" and self.offline_embedding_saver is not None:
            self.offline_embedding_saver.save_last()

        self.base.destroy_distributed()
