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

"""Carrier vocabulary for DuplexOmni, extending Qwen3-Omni's carrier contract.

Reuses Qwen3-Omni's :func:`is_thinker_input`, :func:`scatter_hidden_states`,
:func:`thinker_inputs`, :class:`PromptSegment`, and :data:`TALKER_CODES_KEY`
without altering turn-based Qwen3-Omni behavior.

Adds DuplexOmni-specific carrier keys for:
* Precomputed or online-encoded multi-turn Mimi RVQ codec targets
  (:data:`DUPLEX_CODEC_TARGETS_KEY`).
* Per-tick incremental inference inputs and parsed duplex control signals
  (:data:`DUPLEX_TICK_INPUT_KEY`, :data:`DUPLEX_CONTROL_SIGNALS_KEY`).
* Incremental encoding guard (:data:`DUPLEX_ENCODED_FLAG`) so earlier ticks'
  already-encoded media items are never re-encoded across live-KV-cache ticks.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

from .....data.seed_omni.utils.duplex_time_slice import (
    DUPLEX_ASSISTANT_TOTAL_COUNT_KEY,
    DUPLEX_PRECOMPUTED_CODEC_KEY,
)
from ...utils.conversation import ConversationItem
from ..qwen3omni.carrier import (
    TALKER_CODES_KEY,
    PromptSegment,
    is_thinker_input,
    scatter_hidden_states,
    thinker_inputs,
)


# Normalized per-sample codec target payload written by `duplexomni_codec.encode`
# (either passed through from `DUPLEX_PRECOMPUTED_CODEC_KEY` or encoded online via Mimi):
#   {
#       "codes": LongTensor[num_code_groups, T_total],
#       "turn_boundaries": LongTensor[N_turns + 1],
#       "assistant_turn_indices": LongTensor[N_turns],
#   }
DUPLEX_CODEC_TARGETS_KEY = "duplexomni_codec_targets"

# Tick-driven inference ctx keys.
DUPLEX_TICK_INPUT_KEY = "duplexomni_tick_input"
DUPLEX_CONTROL_SIGNALS_KEY = "duplexomni_control_signals"
DUPLEX_ENCODED_FLAG = "_duplex_encoded"
DUPLEX_PENDING_S2_KEY = "duplexomni_pending_s2"


def extract_duplex_codec_targets(sample: Sequence[ConversationItem]) -> Optional[dict[str, Any]]:
    """Return the normalized multi-turn RVQ target dict on ``sample``, if present.

    Checks ``DUPLEX_CODEC_TARGETS_KEY`` first (produced by ``duplexomni_codec.encode``),
    then falls back to ``DUPLEX_PRECOMPUTED_CODEC_KEY`` (attached directly by the
    time-sliced data preprocessor for graphs that omit the codec node).
    """
    for key in (DUPLEX_CODEC_TARGETS_KEY, DUPLEX_PRECOMPUTED_CODEC_KEY):
        for item in sample:
            payload = item.meta.get(key)
            if payload is not None:
                return payload
    return None


def extract_assistant_total_count(sample: Sequence[ConversationItem]) -> Optional[int]:
    """Return the pre-truncation total assistant turn count stored on ``sample``, if any."""
    for item in sample:
        val = item.meta.get(DUPLEX_ASSISTANT_TOTAL_COUNT_KEY)
        if val is not None:
            return int(val)
    return None


__all__ = [
    "DUPLEX_ASSISTANT_TOTAL_COUNT_KEY",
    "DUPLEX_CODEC_TARGETS_KEY",
    "DUPLEX_CONTROL_SIGNALS_KEY",
    "DUPLEX_ENCODED_FLAG",
    "DUPLEX_PENDING_S2_KEY",
    "DUPLEX_PRECOMPUTED_CODEC_KEY",
    "DUPLEX_TICK_INPUT_KEY",
    "PromptSegment",
    "TALKER_CODES_KEY",
    "extract_assistant_total_count",
    "extract_duplex_codec_targets",
    "is_thinker_input",
    "scatter_hidden_states",
    "thinker_inputs",
]
