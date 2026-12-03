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

"""Unit tests for DiffusionGemma's 3-module generation FSM driver (`DiffusionGemmaTextEncoder`).

Pins the FSM contract:
* End-of-turn ids come from the tokenizer's EOT markers, NOT from ``eos_token_id``.
* ``prompt_encode`` embeds the prompt and flags ``is_prompt_prefill=True``.
* ``diffuse`` runs entropy-bounded denoising steps, commits finished blocks via
  ``commit_canvas_embeds``, emits ``SIGNAL_TEXT_DONE`` and a single ``generated``
  item when EOT or ``max_blocks`` is reached, and emits nothing on subsequent passes.
* Missing prompt tensors fail loudly instead of sampling from nothing.
* ``reset_local_inference_state()`` clears all per-request state.
"""

from __future__ import annotations

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder import (
    DiffusionGemmaTextEncoder,
    DiffusionGemmaTextEncoderConfig,
)
from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder import modeling as mod
from veomni.models.seed_omni.modules.diffusion_gemma.text_encoder.modeling import SIGNAL_TEXT_DONE


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _StubTokenizer:
    """Enough of a tokenizer for the end-of-turn and decode paths."""

    eot_token_id = 42
    eos_token_id = 1
    unk_token_id = 0

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<turn|>": 42, "<end_of_turn>": 43, "<eos>": 1}.get(token, 0)

    def decode(self, ids, skip_special_tokens=True):  # noqa: ARG002 - mirrors HF
        return "|".join(str(i) for i in ids)


class _StubConversationItem:
    def __init__(self, value):
        self.type = "text"
        self.value = value
        self.meta = {}


def _tiny_text_encoder(canvas_length: int = 3) -> DiffusionGemmaTextEncoder:
    cfg = DiffusionGemmaTextEncoderConfig(
        vocab_size=64,
        hidden_size=16,
        pad_token_id=0,
        eos_token_id=1,
        image_token_id=60,
        canvas_length=canvas_length,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "eager"
    te = DiffusionGemmaTextEncoder(cfg)
    te.tokenizer = _StubTokenizer()
    te.eval()
    return te


def _request(prompt_ids: list[int]) -> list[list[_StubConversationItem]]:
    return [[_StubConversationItem({"input_ids": torch.tensor(prompt_ids)})]]


def test_end_of_turn_ids_come_from_the_tokenizer_not_from_eos():
    """``eos`` does not close a turn on these checkpoints; ``eot`` does."""
    te = _tiny_text_encoder()

    ids = te._end_of_turn_ids()

    assert 42 in ids
    assert 43 in ids
    assert 1 not in ids
    assert ids == sorted(ids)


def test_prompt_then_single_step_block_emits_text_done_and_stops():
    """Full FSM cycle: prompt_encode -> diffuse init -> diffuse step -> text_done -> no-op."""
    te = _tiny_text_encoder(canvas_length=3)

    # Pass 1: prompt_encode
    out1 = te.generate(conversation_list=_request([2, 5, 6]), generation_kwargs={"num_steps": 1, "max_blocks": 1})
    assert out1["is_prompt_prefill"] is True
    assert out1["encoder_inputs_embeds"].shape == (1, 3, 16)

    # Pass 2: diffuse step 0 init (emits initial canvas embeds for llm)
    out2 = te.generate(generation_kwargs={"num_steps": 1, "max_blocks": 1})
    assert out2["is_prompt_prefill"] is False
    assert out2["decoder_inputs_embeds"].shape == (1, 3, 16)
    assert out2["self_conditioning_embeddings"] is None
    assert out2["commit_canvas_embeds"] is None

    # Pass 3: diffuse receives llm hidden states -> num_steps==1 & max_blocks==1 finishes immediately.
    fake_hidden = torch.randn(1, 3, 16)
    out3 = te.generate(dg_hidden_states=fake_hidden, generation_kwargs={"num_steps": 1, "max_blocks": 1})
    assert out3[mod.FSM_SIGNAL_KEY] == SIGNAL_TEXT_DONE
    assert out3["generated"]["type"] == "text"
    assert 1 <= len(out3["generated"]["meta"]["token_ids"]) <= 3

    # Pass 4: post-done pass must not emit another answer.
    out4 = te.generate(dg_hidden_states=fake_hidden, generation_kwargs={"num_steps": 1, "max_blocks": 1})
    assert "generated" not in out4
    assert out4["decoder_inputs_embeds"] is None


def test_missing_prompt_is_refused_rather_than_sampled_from_nothing():
    """An unprocessed carrier must fail loudly instead of sampling a blank prompt."""
    te = _tiny_text_encoder()

    with pytest.raises(ValueError, match="preprocessor"):
        te.generate(conversation_list=[[_StubConversationItem("<not encoded>")]], generation_kwargs={})


def test_reset_clears_fsm_state_between_requests():
    """Without the reset, the second request would stay in done state."""
    te = _tiny_text_encoder()
    te._dg_done = True
    te._dg_phase = "diffuse"
    te._dg_canvas = torch.zeros(1, 3, dtype=torch.long)

    te.reset_local_inference_state()

    assert te._dg_done is False
    assert te._dg_phase == "prompt"
    assert te._dg_canvas is None
