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

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Union

import torch

from veomni.distributed.parallel_state import get_parallel_state


if TYPE_CHECKING:
    from ..base import BaseTrainer


@dataclass
class TrainerState:
    global_step: int = 0
    epoch: int = 0
    curr_step: int = 0
    step_timing: Dict[str, float] = field(default_factory=dict)
    phase: str = "init"


class Callback:
    def __init__(self, trainer: "BaseTrainer") -> None:
        self.trainer = trainer
        self.parallel_state = get_parallel_state()

    def on_step_begin(self, state: TrainerState, micro_batches: List[Dict[str, Any]] = None, **kwargs) -> None:
        pass

    def on_step_end(
        self,
        state: TrainerState,
        loss: float,
        loss_dict: Dict[str, float],
        grad_norm: Union[float, torch.Tensor],
        aux_metrics: Dict[str, float] = None,
        **kwargs,
    ) -> None:
        pass

    def on_micro_step_begin(self, state: TrainerState, micro_batch: Dict[str, Any], **kwargs) -> None:
        pass

    def on_micro_step_end(self, state: TrainerState, **kwargs) -> None:
        pass

    def on_epoch_begin(self, state: TrainerState, **kwargs) -> None:
        pass

    def on_epoch_end(self, state: TrainerState, **kwargs) -> None:
        pass

    def on_train_begin(self, state: TrainerState, **kwargs) -> None:
        pass

    def on_train_end(self, state: TrainerState, **kwargs) -> None:
        pass
