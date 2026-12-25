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

"""Checkpoint tensor converter and 2D parallel plan for :class:`Qwen4PLEModule`."""

from __future__ import annotations

from torch.distributed._tensor import Shard

from veomni.models.transformers.qwen4_exp.checkpoint_tensor_converter import (
    Qwen4ExpCheckpointTensorConverter,
    _ple_rows_from_model,
)
from veomni.models.transformers.qwen4_exp.parallel_plan import Qwen4ExpParallelPlan


def get_ple_parallel_plan() -> Qwen4ExpParallelPlan:
    """Shard ``qwen4_ple`` tables 2D-persistently over ``ple_fsdp × ple``."""
    ple_plan = {
        "ple_embeddings.*.ngram_embedding.shard_*.weight": Shard(0),
    }
    persistent_modules = {
        "ple": {"ple_embeddings.*": 1},
    }
    return Qwen4ExpParallelPlan(
        extra_parallel_plan={"ple": ple_plan},
        extra_parallel_persistent_modules=persistent_modules,
    )


def create_qwen4_ple_checkpoint_tensor_converter(model) -> Qwen4ExpCheckpointTensorConverter:
    """Create the dim-0 zero-padding/cropping converter for ``Qwen4PLEModule``."""
    cfg = model.config
    return Qwen4ExpCheckpointTensorConverter(
        split_ngram_parts=cfg.split_ngram_parts,
        shard_row_divisor=cfg.make_ngram_vocab_size_divisible_by,
        ple_rows_by_name=_ple_rows_from_model(model),
    )


__all__ = ["create_qwen4_ple_checkpoint_tensor_converter", "get_ple_parallel_plan"]
