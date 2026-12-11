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


import json
import math
import weakref
from typing import TYPE_CHECKING, Dict, Literal

from torch.optim.lr_scheduler import LambdaLR

from ..utils import logging


if TYPE_CHECKING:
    from torch.optim import Optimizer


logger = logging.get_logger(__name__)
_CHECKPOINT_SCHEDULER_BINDINGS = weakref.WeakKeyDictionary()
_CHECKPOINT_SCHEDULER_RECIPES = weakref.WeakKeyDictionary()


def checkpoint_scheduler_binding(optimizer):
    """Find a framework-built scheduler without mutating the optimizer payload."""
    reference = _CHECKPOINT_SCHEDULER_BINDINGS.get(optimizer)
    return None if reference is None else reference()


def _is_json_recipe_value(value):
    if type(value) is dict:
        return all(type(key) is str and _is_json_recipe_value(item) for key, item in value.items())
    if type(value) is list:
        return all(_is_json_recipe_value(item) for item in value)
    return value is None or type(value) in (bool, int, float, str)


def register_checkpoint_scheduler(scheduler, *, name: str, version: int, parameters: dict):
    """Bind a trusted, reproducible LambdaLR recipe to its optimizer.

    The caller must keep the recipe consistent with the scheduler callable.
    Parameters must contain only JSON-native values and describe every value affecting the
    schedule; registration does not inspect or sandbox trusted Python code.
    """
    if (
        type(scheduler) is not LambdaLR
        or not isinstance(name, str)
        or not name
        or type(version) is not int
        or version < 1
    ):
        raise ValueError("A LambdaLR recipe needs a name and positive integer version")
    if not isinstance(parameters, dict):
        raise TypeError("Scheduler recipe parameters must be a dictionary")
    recipe = {"name": name, "version": version, "parameters": parameters}
    try:
        if not _is_json_recipe_value(parameters):
            raise TypeError("Scheduler recipe is not JSON-native")
        encoded = json.dumps(recipe, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("Scheduler recipe must contain finite JSON values") from exc
    _CHECKPOINT_SCHEDULER_RECIPES[scheduler] = encoded
    _CHECKPOINT_SCHEDULER_BINDINGS[scheduler.optimizer] = weakref.ref(scheduler)
    return scheduler


def checkpoint_scheduler_recipe(scheduler):
    """Return a detached recipe or fail when the caller supplied none."""
    encoded = _CHECKPOINT_SCHEDULER_RECIPES.get(scheduler)
    if encoded is None:
        raise RuntimeError("MultiOptimizer scheduler has no registered checkpoint recipe")
    return json.loads(encoded)


class MultiLRScheduler(dict):
    """
    Mapping of name -> LR scheduler with convenience methods to mirror a single scheduler.
    """

    _is_multi_lr_scheduler: bool = True

    def step(self) -> None:
        for sched in self.values():
            sched.step()

    def state_dict(self) -> Dict[str, any]:
        return {name: sched.state_dict() for name, sched in self.items()}

    def load_state_dict(self, state_dict: Dict[str, any]) -> None:
        if set(state_dict) != set(self):
            raise RuntimeError("MultiLRScheduler checkpoint leaves differ from the current optimizer layout")
        for name, sched in self.items():
            sched.load_state_dict(state_dict[name])

    def get_last_lr(self):
        # Return the first scheduler's LR for logging consistency
        if not self:
            return [0.0]
        first = next(iter(self.values()))
        return first.get_last_lr()


def build_lr_scheduler(
    optimizer: "Optimizer",
    train_steps: int,
    lr: float = 1e-3,
    lr_decay_style: Literal["constant", "linear", "cosine"] = "constant",
    lr_decay_ratio: float = 1.0,
    lr_warmup_ratio: float = 0.0,
    lr_min: float = 1e-7,
    lr_start: float = 0.0,
):
    # Handle MultiOptimizer by creating one scheduler per underlying optimizer
    if hasattr(optimizer, "_is_multi_optimizer") or isinstance(optimizer, dict):
        schedulers = {}
        for key_name in optimizer.key_names:
            schedulers[key_name] = build_lr_scheduler(
                optimizer=optimizer.optimizers_dict[key_name],
                train_steps=train_steps,
                lr=lr,
                lr_decay_style=lr_decay_style,
                lr_decay_ratio=lr_decay_ratio,
                lr_warmup_ratio=lr_warmup_ratio,
                lr_min=lr_min,
                lr_start=lr_start,
            )
        return MultiLRScheduler(schedulers)

    lr_warmup_steps = int(train_steps * lr_warmup_ratio)
    if lr_decay_style == "constant":
        scheduler = get_constant_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=lr_warmup_steps,
            lr_start=lr_start,
            init_lr=lr,
        )

    elif lr_decay_style == "linear":
        scheduler = get_linear_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=lr_warmup_steps,
            num_training_steps=train_steps,
            init_lr=lr,
            lr_decay_ratio=lr_decay_ratio,
            min_lr=lr_min,
            lr_start=lr_start,
        )

    elif lr_decay_style == "cosine":
        scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=lr_warmup_steps,
            num_training_steps=train_steps,
            init_lr=lr,
            lr_decay_ratio=lr_decay_ratio,
            min_lr=lr_min,
            lr_start=lr_start,
        )

    else:
        raise ValueError(f"Unknown learning rate decay style: {lr_decay_style}.")
    _CHECKPOINT_SCHEDULER_BINDINGS[optimizer] = weakref.ref(scheduler)
    return scheduler


def get_constant_schedule_with_warmup(
    optimizer: "Optimizer",
    num_warmup_steps: int,
    init_lr: float,
    last_epoch: int = -1,
    lr_start: float = 0.0,
):
    """
    Creates a schedule with a constant learning rate preceded by a warmup period during which the learning rate
    increases linearly between 0 and the initial lr set in the optimizer.
    """

    def _lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return (lr_start + (init_lr - lr_start) * current_step / max(1, num_warmup_steps)) / init_lr

        return 1.0

    return register_checkpoint_scheduler(
        LambdaLR(optimizer, _lr_lambda, last_epoch=last_epoch),
        name="veomni.constant_warmup",
        version=1,
        parameters={"num_warmup_steps": num_warmup_steps, "init_lr": init_lr, "lr_start": lr_start},
    )


def get_linear_schedule_with_warmup(
    optimizer: "Optimizer",
    num_warmup_steps: int,
    num_training_steps: int,
    init_lr: float,
    last_epoch: int = -1,
    lr_decay_ratio: float = 1.0,
    min_lr: float = 1e-7,
    lr_start: float = 0.0,
):
    """
    Creates a schedule with a learning rate that decreases linearly from the initial lr set in the optimizer to
    min_lr, after a warmup period during which it increases linearly from 0 to the initial lr set in the optimizer.
    """

    def _lr_lambda(current_step: int):
        lr_decay_steps = int(num_training_steps * lr_decay_ratio)
        if current_step < num_warmup_steps:
            return (lr_start + (init_lr - lr_start) * current_step / max(1, num_warmup_steps)) / init_lr

        min_lr_ratio = min_lr / init_lr
        if current_step > lr_decay_steps:
            return min_lr_ratio

        progress = float(current_step - num_warmup_steps) / float(max(1, lr_decay_steps - num_warmup_steps))
        factor = 1.0 - progress
        return factor * (1 - min_lr_ratio) + min_lr_ratio

    return register_checkpoint_scheduler(
        LambdaLR(optimizer, _lr_lambda, last_epoch),
        name="veomni.linear_warmup",
        version=2,
        parameters={
            "num_warmup_steps": num_warmup_steps,
            "num_training_steps": num_training_steps,
            "init_lr": init_lr,
            "min_lr": min_lr,
            "lr_decay_ratio": lr_decay_ratio,
            "lr_start": lr_start,
        },
    )


def get_cosine_schedule_with_warmup(
    optimizer: "Optimizer",
    num_warmup_steps: int,
    num_training_steps: int,
    init_lr: float,
    num_cycles: float = 0.5,
    last_epoch: int = -1,
    lr_decay_ratio: float = 1.0,
    min_lr: float = 1e-7,
    lr_start: float = 0.0,
):
    """
    Creates a schedule with a learning rate that decreases following the values of the cosine function between
    the initial lr set in the optimizer to min_lr, after a warmup period during which it increases linearly between 0
    and the initial lr set in the optimizer.
    """

    def lr_lambda(current_step: int):
        lr_decay_steps = int(num_training_steps * lr_decay_ratio)
        if current_step < num_warmup_steps:
            return (lr_start + (init_lr - lr_start) * current_step / max(1, num_warmup_steps)) / init_lr

        min_lr_ratio = min_lr / init_lr
        if current_step > lr_decay_steps:
            return min_lr_ratio

        progress = float(current_step - num_warmup_steps) / float(max(1, lr_decay_steps - num_warmup_steps))
        assert 0 <= progress <= 1
        factor = 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress))
        factor = factor * (1 - min_lr_ratio) + min_lr_ratio
        return max(0, factor)

    return register_checkpoint_scheduler(
        LambdaLR(optimizer, lr_lambda, last_epoch),
        name="veomni.cosine_warmup",
        version=1,
        parameters={
            "num_warmup_steps": num_warmup_steps,
            "num_training_steps": num_training_steps,
            "init_lr": init_lr,
            "num_cycles": num_cycles,
            "lr_decay_ratio": lr_decay_ratio,
            "min_lr": min_lr,
            "lr_start": lr_start,
        },
    )
