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

"""Shared carrier metadata keys exchanged across the five Qwen4 SeedOmni modules."""

from __future__ import annotations

from typing import Any

from ...utils.conversation import ConversationItem


# Per-item vision grid metadata (matches qwen3vl convention).
OMNI_GRID = "_omni_grid"

# Training & inference carrier keys.
QWEN4_INPUT_IDS = "_qwen4_input_ids"
QWEN4_PLE_EMBEDS = "_qwen4_ple_embeds"
QWEN4_PRE_MIXER_HIDDEN = "_qwen4_pre_mixer_hidden"
QWEN4_MTP_CTX = "_qwen4_mtp_ctx"
QWEN4_MTP_HIDDEN = "_qwen4_mtp_hidden"
QWEN4_MTP_DETACH_LM_HEAD = "_qwen4_mtp_detach_lm_head"

# Single request-scoped inference FSM state dict stored on conversation_list[0].meta.
QWEN4_INFER_STATE = "_qwen4_infer_state"

# Shared FSM signal emitted when text generation hits EOS / <|im_end|>.
SIGNAL_TEXT_DONE = "text_done"


def get_infer_state(conversation_list: list[ConversationItem]) -> dict[str, Any]:
    """Return (creating if absent) the mutable per-request FSM state dict."""
    if not conversation_list:
        raise ValueError("Qwen4 inference carrier conversation_list must be non-empty.")
    meta = conversation_list[0].meta
    state = meta.get(QWEN4_INFER_STATE)
    if state is None:
        state = {
            "phase": "prefill",
            "pending_token_ids": [],
            "draft_token_id": None,
            "accepted_draft": False,
            "rollback_tokens": 0,
            "text_done": False,
            "target_hidden": None,
            "pre_mixer_hidden": None,
            "mtp_input_embeds": None,
            "mtp_position_ids": None,
            "mtp_draft_hidden": None,
            "prompt_input_embeds": None,
            "prompt_position_ids": None,
            "last_token_position_id": None,
            "prev_token_embed": None,
        }
        meta[QWEN4_INFER_STATE] = state
    return state


def get_training_meta_anchor(conversations: list[list[ConversationItem]]) -> dict[str, Any]:
    """Return the meta dict of the first item in the batch for inter-module training state."""
    for sample in conversations:
        if sample:
            return sample[0].meta
    raise ValueError("Qwen4 training batch has no ConversationItem.")
