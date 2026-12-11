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

"""Stateless CPU micro-batch preprocessor for asynchronous RL prefetching."""

from __future__ import annotations

from typing import Any

from .config import RLRuntimeConfig
from .data import PackedRLBatchMeta, pack_and_pad_rl_inputs


_ALGORITHM_ONLY_KEYS: frozenset[str] = frozenset(
    {
        "attention_mask",
        "old_log_probs",
        "old_entropy",
        "ref_log_probs",
        "rollout_behavior_log_probs",
        "advantages",
        "response_mask",
        "responses",
        "token_level_rewards",
        "token_level_scores",
        "overlong_mask",
        "model_output_mask",
        "clip_ratio",
        "kl_coef",
        "returns",
        "values",
    }
)


class RLMicroBatchPreprocessor:
    """Pack and pad raw RL micro-batches on CPU for ``VeOmniRLTrainer``.

    Thread-safe and stateless so external prefetchers (e.g. async micro-batch
    prefetchers) can run it on background worker threads ahead of GPU
    forward/backward.
    """

    def __init__(
        self,
        rl_config: RLRuntimeConfig | None = None,
        *,
        model_config: Any | None = None,
        sequence_parallel_size: int = 1,
        sequence_parallel_rank: int = 0,
    ) -> None:
        self.rl_config = rl_config or RLRuntimeConfig()
        self.model_config = model_config
        self.sequence_parallel_size = max(1, int(sequence_parallel_size))
        self.sequence_parallel_rank = int(sequence_parallel_rank)

    def prepare_batch(self, micro_batch: dict[str, Any]) -> tuple[dict[str, Any], PackedRLBatchMeta]:
        """Pack, pad, and compute varlen FA metadata for one micro-batch."""
        if "cu_seq_lens_q" in micro_batch and "shift_labels" in micro_batch and "meta" in micro_batch:
            return micro_batch, micro_batch["meta"]

        prepared, meta = pack_and_pad_rl_inputs(
            input_ids=micro_batch["input_ids"],
            attention_mask=micro_batch.get("attention_mask"),
            position_ids=micro_batch.get("position_ids"),
            labels=micro_batch.get("labels"),
            shift_labels=micro_batch.get("shift_labels"),
            routed_experts=micro_batch.get("routed_experts"),
            sampling_mask=micro_batch.get("sampling_mask") if self.rl_config.reuse_sampling_mask else None,
            model_config=self.model_config,
            sp_size=self.sequence_parallel_size,
            sp_rank=self.sequence_parallel_rank,
            enable_fp8=self.rl_config.enable_fp8_padding,
            fp8_alignment=self.rl_config.fp8_alignment,
            pad_to_length=self.rl_config.pad_to_length,
            pad_to_length_bucket=self.rl_config.pad_to_length_bucket,
        )
        for key, value in micro_batch.items():
            if key not in prepared and key not in _ALGORITHM_ONLY_KEYS:
                prepared[key] = value
        prepared["meta"] = meta
        return prepared, meta

    def precompute_data(
        self,
        micro_batch: dict[str, Any],
        *,
        options: dict[str, Any] | None = None,
        context: Any = None,
    ) -> tuple[dict[str, Any], dict[str, Any], Any]:
        """Prepare one CPU micro-batch into a ``(batch, options, context)`` triple."""
        prepared, _meta = self.prepare_batch(micro_batch)
        return prepared, dict(options or {}), (micro_batch if context is None else context)

    def __call__(
        self,
        micro_batch: dict[str, Any],
        *,
        options: dict[str, Any] | None = None,
        context: Any = None,
    ) -> tuple[dict[str, Any], dict[str, Any], Any]:
        """Return a ready ``(batch, options, context)`` triple for ``VeOmniRLTrainer``."""
        return self.precompute_data(micro_batch, options=options, context=context)
