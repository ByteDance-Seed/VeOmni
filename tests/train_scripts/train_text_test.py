import json
import os
from collections import defaultdict
from typing import Dict

import torch

from tests.tools.training_utils import dp_mean
from veomni.arguments import parse_args
from veomni.trainer.callbacks import Callback, TrainerState
from veomni.trainer.text_trainer import TextTrainer, VeOmniArguments


os.environ["NCCL_DEBUG"] = "OFF"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"


def process_dummy_example(
    example: dict,
    **kwargs,
):
    example = {key: torch.tensor(v) for key, v in example.items()}
    return [example]


class TestTextTrainer(TextTrainer):
    def __init__(self, args: VeOmniArguments):
        super().__init__(args)
        if args.model.accelerator.fsdp_config.fsdp_mode == "hyper_fsdp2":
            from hyper_parallel import HSDPModule

            assert isinstance(self.base.model.model, HSDPModule)
        if args.model.accelerator.fsdp_config.fsdp_mode == "turbo_fsdp2":
            from fsdp_turbo.distributed.fine_grained_fully_shard.state import FSDPState as TurboFSDPState
            from fsdp_turbo.integration.veomni.adapter import _ADAPTER
            from torch.distributed.fsdp import FSDPModule

            assert isinstance(self.base.model.model, FSDPModule)
            assert _ADAPTER.is_patched
            impl = args.model.accelerator.fsdp_config.fsdp_turbo.fsdp_implementation
            if impl == "custom":
                assert isinstance(self.base.model.model._get_fsdp_state(), TurboFSDPState)
            else:
                assert not isinstance(self.base.model.model._get_fsdp_state(), TurboFSDPState)
        if args.model.optimizer.type == "hyper_muon":
            from hyper_parallel.core.optimizer.muon import Muon

            assert isinstance(self.base.model.optimizer.optimizers_dict["muon"], Muon)
        self.base.logdictsave_callback = LogDictSaveCallback(self.base)

    def _build_data_transform(self):
        self.base.data_transform = process_dummy_example

    def on_train_end(self):
        super().on_train_end()
        self.base.logdictsave_callback.on_train_end(self.base.state)

    def on_step_end(self, **kwargs):
        super().on_step_end(**kwargs)
        self.base.logdictsave_callback.on_step_end(self.base.state, **kwargs)


class LogDictSaveCallback(Callback):
    def __init__(self, trainer: TestTextTrainer) -> None:
        super().__init__(trainer)
        self.log_dict = defaultdict(list)

    def on_step_end(
        self, state: TrainerState, loss: float, loss_dict: Dict[str, float], grad_norm: float, **kwargs
    ) -> None:
        self.log_dict["loss"].append(dp_mean(loss, self.trainer))
        for key, value in loss_dict.items():
            self.log_dict[key].append(dp_mean(value, self.trainer))
        self.log_dict["grad_norm"].append(float(grad_norm))

    def on_train_end(self, state: TrainerState, **kwargs) -> None:
        if self.trainer.args.train.global_rank == 0:
            output_dir = self.trainer.args.train.checkpoint.output_dir
            os.makedirs(output_dir, exist_ok=True)
            with open(os.path.join(output_dir, "log_dict.json"), "w") as f:
                json.dump(self.log_dict, f, indent=4)


if __name__ == "__main__":
    args = parse_args(VeOmniArguments)
    trainer = TestTextTrainer(args)
    trainer.train()
