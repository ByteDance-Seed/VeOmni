# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Fixed-batch train steps match the batches a mapping dataloader yields."""

from __future__ import annotations

import pytest

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments import DataArguments, ModelArguments, TrainingArguments, VeOmniArguments


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _fixed_batch_args(*, drop_last: bool) -> VeOmniArguments:
    args = VeOmniArguments(
        model=ModelArguments(model_path="unused"),
        data=DataArguments(train_path="unused"),
        train=TrainingArguments(micro_batch_size=4, global_batch_size=4, dyn_bsz=False),
    )
    args.data.dataloader.drop_last = drop_last
    return args


@pytest.mark.parametrize(
    ("dataset_length", "drop_last", "expected_steps"),
    [
        # dataset_length is len(dataset) / dp_size, as passed by BaseTrainer._build_dataset.
        (3, False, 1),
        (4, False, 1),
        (7, False, 2),
        (4.5, False, 2),
        (3, True, 0),
        (4, True, 1),
        (7, True, 1),
        (4.5, True, 1),
    ],
)
def test_mapping_dataset_train_steps_follow_drop_last(dataset_length, drop_last, expected_steps):
    args = _fixed_batch_args(drop_last=drop_last)
    args.compute_train_steps(dataset_length)
    assert args.train_steps == expected_steps
