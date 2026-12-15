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

"""
Trainer Callbacks module.

Provides callback system for customizing trainer behavior at various stages of training.
"""

from .base import Callback, TrainerState
from .channel_loss_callback import ChannelLossCallback, ChannelLossComputer
from .checkpoint_callback import CheckpointCallback
from .comm_audit_callback import CommAuditCallback
from .evaluate_callback import EvaluateCallback
from .global_state_callback import GlobalStateCallback
from .metrics_callback import MetricsLogCallback, summarize_micro_batch_metadata, write_crash_snapshot
from .trace_callback import (
    RESERVED_TRAINING_METRIC_NAMES,
    EnvironMeterCallback,
    MoERouterMonitorCallback,
    ProfileTraceCallback,
    TqdmCallback,
    WandbTraceCallback,
)


__all__ = [
    "Callback",
    "TrainerState",
    "ChannelLossCallback",
    "ChannelLossComputer",
    "CheckpointCallback",
    "CommAuditCallback",
    "GlobalStateCallback",
    "EvaluateCallback",
    "MetricsLogCallback",
    "summarize_micro_batch_metadata",
    "write_crash_snapshot",
    "WandbTraceCallback",
    "ProfileTraceCallback",
    "EnvironMeterCallback",
    "MoERouterMonitorCallback",
    "TqdmCallback",
    "RESERVED_TRAINING_METRIC_NAMES",
]
