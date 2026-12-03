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

"""Unit tests for LLaDA's mask-predictor generation inside ``LladaTextEncoder``.

The denoising loop is exercised against a stub backbone hidden-state producer,
because what these tests pin is the *selection* rule and the termination
conditions, not the predictor's weights: a real checkpoint would answer "does
this converge" but a stub answering with a known distribution says exactly
which positions get committed and in what order.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.graphs.generation_graph import FSM_SIGNAL_KEY
from veomni.models.seed_omni.modules.llada.text_encoder.modeling import SIGNAL_TEXT_DONE, LladaTextEncoder
from veomni.models.seed_omni.utils.conversation import ConversationItem


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

VOCAB = 16
PROMPT = [1, 2, 3]
ANSWER_LEN = 4


class _StubTokenizer:
    eos_token_id = 9

    def decode(self, ids, skip_special_tokens=True):  # noqa: ARG002 - signature mirrors HF
        return "|".join(str(i) for i in ids)


def _bare_module(prompt_ids: list[int] = PROMPT) -> LladaTextEncoder:
    """A ``LladaTextEncoder`` carrying only what the denoising loop reads."""
    module = LladaTextEncoder.__new__(LladaTextEncoder)
    torch.nn.Module.__init__(module)
    module._stub_anchor = torch.nn.Parameter(torch.zeros(1))
    module.embed_tokens = torch.nn.Embedding(VOCAB, 4)
    module.lm_head = None
    module.config = SimpleNamespace(mask_token_id=VOCAB - 1, vocab_size=VOCAB, hidden_size=4)
    module._tokenizer = _StubTokenizer()
    module._text_token_cache = []
    module._reset_diffusion_state()
    module._prompt = prompt_ids
    # Identity projection in stub tests: `_stub_hidden` directly produces logits shaped [1, T, VOCAB].
    module._project = lambda h: h
    return module


def _stub_hidden(module: LladaTextEncoder, preferred: list[int] | None = None) -> torch.Tensor:
    """Produce known logits whose confidence strictly decays by answer position."""
    total = module._diff_x.numel()
    logits = torch.zeros(1, total, VOCAB)
    for index in range(total):
        answer_pos = index - module._diff_prompt_len
        if answer_pos < 0:
            logits[0, index, 0] = 100.0
            continue
        token = preferred[answer_pos] if preferred is not None else answer_pos % VOCAB
        logits[0, index, token] = 10.0 - answer_pos
    return logits


def test_num_transfer_schedule_puts_the_remainder_first():
    """The schedule must commit every position in `steps` passes, front-loaded."""
    assert LladaTextEncoder._make_num_transfer_schedule(4, 2) == [2, 2]
    assert LladaTextEncoder._make_num_transfer_schedule(5, 2) == [3, 2]
    schedule = LladaTextEncoder._make_num_transfer_schedule(128, 64)
    assert sum(schedule) == 128
    assert len(schedule) == 64
    assert schedule[0] >= schedule[-1]


def test_init_masks_the_answer_span_and_keeps_the_prompt():
    """The first pass must leave the prompt intact, mask the whole answer, and emit embeddings."""
    module = _bare_module()
    item = ConversationItem(type="text", value={"input_ids": torch.tensor(PROMPT)}, role="assistant")
    item.meta["_omni_token_len"] = len(PROMPT)

    out = module.generate(
        conversation_list=[[item]],
        generation_kwargs={"gen_length": ANSWER_LEN, "diffusion_steps": 2},
    )

    mask_id = module.config.mask_token_id
    assert module._diff_prompt_len == len(PROMPT)
    assert module._diff_x[: len(PROMPT)].tolist() == PROMPT
    assert module._diff_x[len(PROMPT) :].tolist() == [mask_id] * ANSWER_LEN
    assert out["inputs_embeds"].shape == (1, len(PROMPT) + ANSWER_LEN, 4)


def test_each_step_commits_only_the_masked_span():
    """A pass must never rewrite a prompt token, even if it looks confident."""
    module = _bare_module()
    preferred = [7] * ANSWER_LEN
    item = ConversationItem(type="text", value={"input_ids": torch.tensor(PROMPT)}, role="assistant")
    item.meta["_omni_token_len"] = len(PROMPT)
    gk = {"gen_length": ANSWER_LEN, "diffusion_steps": 2}

    module.generate(conversation_list=[[item]], generation_kwargs=gk)
    out = module.generate(llada_hidden_states=_stub_hidden(module, preferred), generation_kwargs=gk)

    assert module._diff_x[: len(PROMPT)].tolist() == PROMPT
    mask_id = module.config.mask_token_id
    assert module._diff_x[len(PROMPT) :].tolist() == [7, 7, mask_id, mask_id]
    assert module._diff_step == 1
    assert out.get(FSM_SIGNAL_KEY) is None
    assert out["inputs_embeds"].shape == (1, len(PROMPT) + ANSWER_LEN, 4)


def test_denoising_terminates_with_text_done_and_decodes_the_span():
    """The loop must run exactly `diffusion_steps` passes and emit a clean span."""
    module = _bare_module()
    preferred = [5, 6, 7, 8]
    item = ConversationItem(type="text", value={"input_ids": torch.tensor(PROMPT)}, role="assistant")
    item.meta["_omni_token_len"] = len(PROMPT)
    gk = {"gen_length": ANSWER_LEN, "diffusion_steps": 4}

    out = module.generate(conversation_list=[[item]], generation_kwargs=gk)
    for _ in range(ANSWER_LEN):
        if "generated" in out:
            break
        out = module.generate(llada_hidden_states=_stub_hidden(module, preferred), generation_kwargs=gk)

    assert out[FSM_SIGNAL_KEY] == SIGNAL_TEXT_DONE
    assert out["inputs_embeds"] is None
    assert out["generated"]["value"] == "5|6|7|8"
    assert out["generated"]["meta"]["token_ids"] == [5, 6, 7, 8]


def test_all_masked_span_finishes_early_when_every_position_is_decoded():
    """Filling the span before the step budget must stop the loop, not spin."""
    module = _bare_module()
    item = ConversationItem(type="text", value={"input_ids": torch.tensor(PROMPT)}, role="assistant")
    item.meta["_omni_token_len"] = len(PROMPT)
    gk = {"gen_length": ANSWER_LEN, "diffusion_steps": 50}

    module.generate(conversation_list=[[item]], generation_kwargs=gk)
    out = module.generate(llada_hidden_states=_stub_hidden(module, [1, 1, 1, 1]), generation_kwargs=gk)

    assert out.get(FSM_SIGNAL_KEY) is None
    assert module._diff_step == 1


def test_finalize_emits_a_truncated_span_instead_of_masking_it():
    """A budget cut must drop the undecoded masks, not decode them as text."""
    module = _bare_module()
    mask_id = module.config.mask_token_id
    module._diff_x = torch.tensor(PROMPT + [4, mask_id, mask_id])
    module._diff_prompt_len = len(PROMPT)

    out = module.finalize(ctx={})

    assert out["generated"]["value"] == "4"
    assert out["generated"]["meta"]["token_ids"] == [4]


def test_eos_stops_the_loop_once_everything_before_it_is_decoded():
    """EOS terminates once every position before it is decoded, even if masks remain after EOS;
    conversely, an unmasked mask BEFORE EOS must keep denoising."""
    # Case 1: [4, eos, mask_id] — everything before EOS is decoded -> stops.
    module = _bare_module()
    mask_id = module.config.mask_token_id
    eos = _StubTokenizer.eos_token_id
    module._diff_x = torch.tensor(PROMPT + [4, eos, mask_id])
    module._diff_prompt_len = len(PROMPT)
    module._diff_gen_len = 3
    module._diff_steps = 10
    module._diff_step = 1
    module._diff_num_transfer = [0] * 10

    out = module._diffusion_step(torch.zeros(1, 6, VOCAB), {"gen_length": 3, "diffusion_steps": 10})
    assert out.get(FSM_SIGNAL_KEY) == SIGNAL_TEXT_DONE
    assert out["generated"]["meta"]["token_ids"] == [4]

    # Case 2: [mask_id, eos, 4] — mask before EOS -> must not stop yet.
    module2 = _bare_module()
    module2._diff_x = torch.tensor(PROMPT + [mask_id, eos, 4])
    module2._diff_prompt_len = len(PROMPT)
    module2._diff_gen_len = 3
    module2._diff_steps = 10
    module2._diff_step = 1
    module2._diff_num_transfer = [0] * 10

    out2 = module2._diffusion_step(torch.zeros(1, 6, VOCAB), {"gen_length": 3, "diffusion_steps": 10})
    assert out2.get(FSM_SIGNAL_KEY) is None


def test_reset_clears_the_denoising_row_between_requests():
    """A second request must not inherit the previous one's partial span."""
    module = _bare_module()
    module._diff_x = torch.tensor(PROMPT + [4, 5, 6, 7])
    module._diff_step = 3

    module.reset_local_inference_state()

    assert module._diff_x is None
    assert module._diff_step == 0
