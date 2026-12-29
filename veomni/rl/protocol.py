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

"""Backend-neutral RL trainer execution protocol.

Kept independent of external orchestrators (e.g. veRL) so different RL
orchestrators and runtimes can drive ``VeOmniRLTrainer`` through the same
contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass(frozen=True, slots=True)
class RLBatch:
    """One planned optimizer minibatch with opaque provider context."""

    micro_batches: Sequence[Any]
    context: Any = None

    def __post_init__(self) -> None:
        if len(self.micro_batches) == 0:
            raise ValueError("RLBatch requires at least one micro-batch")


@dataclass(frozen=True, slots=True)
class RLStepResult:
    """Outputs produced by one trainer-owned ``train_minibatch`` update."""

    outputs: list[Any]
    grad_norm: Any = None
    metrics: dict[str, Any] = field(default_factory=dict)
