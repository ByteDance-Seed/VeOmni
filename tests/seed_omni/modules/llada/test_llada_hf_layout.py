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

"""End-to-end CPU tests for LLaDA's two-module SeedOmni split (``llada_text_encoder`` + ``llada_llm``)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.llada.hf_layout import LLADA_HF_LAYOUT
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.models.seed_omni.utils.convert_registry import convert_checkpoint
from veomni.models.seed_omni.utils.hf_layout import (
    has_hf_layout,
    read_hf_source,
    resolve_omni_checkpoint_root,
    save_hf_source_checkpoint,
)
from veomni.models.transformers.llada.configuration_llada import LLaDAConfig
from veomni.models.transformers.llada.modeling_llada import LLaDAForCausalLM


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _DummyTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens=True):  # noqa: ARG002
        return " ".join(str(int(i)) for i in ids)

    def save_pretrained(self, save_directory: str) -> None:
        (Path(save_directory) / "tokenizer_marker.txt").write_text("dummy")


def _tiny_llada_config(tie_word_embeddings: bool = False) -> LLaDAConfig:
    return LLaDAConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        mask_token_id=63,
        tie_word_embeddings=tie_word_embeddings,
        attn_implementation="eager",
    )


def _save_tiny_llada_hf(tmp_path: Path, tie_word_embeddings: bool = False) -> tuple[Path, LLaDAForCausalLM]:
    torch.manual_seed(0)
    cfg = _tiny_llada_config(tie_word_embeddings=tie_word_embeddings)
    model = LLaDAForCausalLM(cfg).eval()
    ckpt = tmp_path / f"llada_hf_{'tied' if tie_word_embeddings else 'untied'}"
    model.save_pretrained(ckpt)
    return ckpt, model


def test_llada_hf_layout_routes_all_keys_and_round_trips(tmp_path: Path):
    ckpt, hf_model = _save_tiny_llada_hf(tmp_path, tie_word_embeddings=False)
    assert has_hf_layout("llada")

    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()):
        view_root = resolve_omni_checkpoint_root(str(ckpt))
    source = read_hf_source(view_root)
    assert source is not None
    assert source.model_type == "llada"
    assert LLADA_HF_LAYOUT.modules.keys() == {"llada_text_encoder", "llada_llm"}

    omni_dir = tmp_path / "llada_omni"
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()):
        convert_checkpoint(str(ckpt), str(omni_dir), attn_implementation="eager")

    assert (omni_dir / "llada_text_encoder" / "config.json").is_file()
    assert (omni_dir / "llada_llm" / "config.json").is_file()

    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()):
        omni = OmniModel.from_pretrained(str(ckpt), attn_implementation="eager")

    exported = tmp_path / "llada_exported"
    save_hf_source_checkpoint(
        source,
        {name: (mod, None) for name, mod in omni.modules_dict.items()},
        str(exported),
    )
    reloaded = LLaDAForCausalLM.from_pretrained(exported, attn_implementation="eager").eval()

    for key, ref_tensor in hf_model.state_dict().items():
        assert key in reloaded.state_dict()
        assert torch.equal(reloaded.state_dict()[key], ref_tensor), f"Mismatch on {key}"


@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_llada_two_module_logit_parity_and_training_backward(tmp_path: Path, tie_word_embeddings: bool):
    ckpt, hf_model = _save_tiny_llada_hf(tmp_path, tie_word_embeddings=tie_word_embeddings)

    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()):
        omni = OmniModel.from_pretrained(str(ckpt), attn_implementation="eager")
    omni.eval()

    assert set(omni.modules_dict.keys()) == {"llada_text_encoder", "llada_llm"}
    text_enc = omni.modules_dict["llada_text_encoder"]
    llm = omni.modules_dict["llada_llm"]
    assert isinstance(llm.language_model.get_input_embeddings(), torch.nn.Identity)

    input_ids = torch.tensor([[1, 5, 63, 7, 63, 9]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    position_ids = torch.arange(input_ids.shape[1]).unsqueeze(0)

    with torch.no_grad():
        hf_logits = hf_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        ).logits
        enc_out = text_enc.encode(input_ids=input_ids)
        llm_out = llm.forward(
            inputs_embeds=enc_out["inputs_embeds"],
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        omni_logits = text_enc._project(llm_out["hidden_states"])

    torch.testing.assert_close(omni_logits, hf_logits, rtol=1e-5, atol=1e-5)

    # Full training DAG forward + backward through encode -> llm -> decode
    omni.train()
    labels = torch.tensor([[-100, -100, 12, -100, 14, -100]], dtype=torch.long)
    loss_weight = torch.tensor([[0.0, 0.0, 0.5, 0.0, 0.5, 0.0]], dtype=torch.float32)
    out = omni.forward(
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "labels": labels,
            "loss_weight": loss_weight,
        }
    )
    assert "loss" in out
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    assert text_enc.embed_tokens.weight.grad is not None
    if not tie_word_embeddings:
        assert text_enc.lm_head.weight.grad is not None
    llm_grads = [p.grad for p in llm.parameters() if p.grad is not None]
    assert len(llm_grads) > 0


def test_llada_two_module_generation_fsm(tmp_path: Path):
    ckpt, _ = _save_tiny_llada_hf(tmp_path, tie_word_embeddings=False)
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()):
        omni = OmniModel.from_pretrained(str(ckpt), attn_implementation="eager")
    omni.eval()

    prompt_ids = torch.tensor([1, 5, 7], dtype=torch.long)
    item = ConversationItem(
        type="text", value={"input_ids": prompt_ids}, role="assistant", meta={"_omni_token_len": 3}
    )

    artefacts = omni.generate(
        request={"conversation_list": [item]},
        generation_kwargs={"gen_length": 4, "diffusion_steps": 2, "max_new_tokens": 6},
    )
    assert artefacts and artefacts[0]["type"] == "text"
    assert len(artefacts[0]["meta"]["token_ids"]) <= 4
