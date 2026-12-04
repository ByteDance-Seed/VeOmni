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

"""Unit & end-to-end CPU tests for LLaDA's two-module SeedOmni split (``llada_text_encoder`` + ``llada_llm``)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.graphs.generation_graph import FSM_SIGNAL_KEY
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.llada.hf_layout import LLADA_HF_LAYOUT
from veomni.models.seed_omni.modules.llada.llm.configuration import LLaDAConfig
from veomni.models.seed_omni.modules.llada.llm.modeling import LladaLlm
from veomni.models.seed_omni.modules.llada.text_encoder import modeling as llada_te_modeling
from veomni.models.seed_omni.modules.llada.text_encoder.modeling import (
    SIGNAL_TEXT_DONE,
    LladaTextEncoder,
    TrainingMixin,
)
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.models.seed_omni.utils.convert_registry import convert_checkpoint
from veomni.models.seed_omni.utils.hf_layout import (
    has_hf_layout,
    read_hf_source,
    resolve_omni_checkpoint_root,
    save_hf_source_checkpoint,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _DummyTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens=True):  # noqa: ARG002
        return " ".join(str(int(i)) for i in ids)

    def save_pretrained(self, save_directory: str) -> None:
        (Path(save_directory) / "tokenizer_marker.txt").write_text("dummy")


def _tiny_llada_config(tie_word_embeddings: bool = False) -> LLaDAConfig:
    cfg = LLaDAConfig(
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
    cfg._attn_implementation = "eager"
    return cfg


def _save_tiny_llada_hf(tmp_path: Path, tie_word_embeddings: bool = False) -> tuple[Path, dict[str, torch.Tensor]]:
    torch.manual_seed(0)
    cfg = _tiny_llada_config(tie_word_embeddings=tie_word_embeddings)
    te = LladaTextEncoder(LLADA_HF_LAYOUT.modules["llada_text_encoder"].config_for(cfg)).eval()
    llm_cfg = LLADA_HF_LAYOUT.modules["llada_llm"].config_for(cfg)
    llm_cfg._attn_implementation = "eager"
    llm_cfg.text_config._attn_implementation = "eager"
    llm = LladaLlm(llm_cfg).eval()

    tensors: dict[str, torch.Tensor] = {}
    for mod_name, mod in (("llada_text_encoder", te), ("llada_llm", llm)):
        for key, val in mod.state_dict().items():
            src_key = LLADA_HF_LAYOUT.source_key(mod_name, key)
            assert src_key is not None, (mod_name, key)
            tensors[src_key] = val.detach().clone().contiguous()

    ckpt = tmp_path / f"llada_hf_{'tied' if tie_word_embeddings else 'untied'}"
    ckpt.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(ckpt)
    save_file(tensors, ckpt / "model.safetensors", metadata={"format": "pt"})
    return ckpt, tensors


@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_llada_hf_layout_roundtrip_train_and_generate(tmp_path: Path, tie_word_embeddings: bool):
    ckpt, orig_tensors = _save_tiny_llada_hf(tmp_path, tie_word_embeddings=tie_word_embeddings)
    assert has_hf_layout("llada")
    assert LLADA_HF_LAYOUT.modules.keys() == {"llada_text_encoder", "llada_llm"}

    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()):
        view_root = resolve_omni_checkpoint_root(str(ckpt))
        source = read_hf_source(view_root)
        assert source is not None and source.model_type == "llada"

        omni_dir = tmp_path / f"llada_omni_{tie_word_embeddings}"
        convert_checkpoint(str(ckpt), str(omni_dir), attn_implementation="eager")
        assert (omni_dir / "llada_text_encoder" / "config.json").is_file()
        assert (omni_dir / "llada_llm" / "config.json").is_file()

        omni = OmniModel.from_pretrained(str(ckpt), attn_implementation="eager")

    text_enc = omni.modules_dict["llada_text_encoder"]
    llm = omni.modules_dict["llada_llm"]
    assert isinstance(llm.language_model.get_input_embeddings(), torch.nn.Identity)

    # Export round-trip preserves every HF weight identically
    exported = tmp_path / f"llada_exported_{tie_word_embeddings}"
    save_hf_source_checkpoint(
        source,
        {name: (mod, None) for name, mod in omni.modules_dict.items()},
        str(exported),
    )
    exported_sd = load_file(str(exported / "model.safetensors"))
    assert set(exported_sd.keys()) == set(orig_tensors.keys())
    for key, ref_tensor in orig_tensors.items():
        assert torch.equal(exported_sd[key], ref_tensor), f"Mismatch on {key}"

    # Training DAG forward + backward through encode -> llm -> decode
    omni.train()
    input_ids = torch.tensor([[1, 5, 63, 7, 63, 9]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    position_ids = torch.arange(input_ids.shape[1]).unsqueeze(0)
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
    assert "loss" in out and torch.isfinite(out["loss"])
    out["loss"].backward()
    assert text_enc.embed_tokens.weight.grad is not None
    if not tie_word_embeddings:
        assert text_enc.lm_head.weight.grad is not None
    assert any(p.grad is not None for p in llm.parameters())

    # End-to-end 2-module generation FSM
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


def _sample(length: int, answer_at: list[int], supervised_everywhere: bool = True) -> list[ConversationItem]:
    labels = torch.full((length,), -100, dtype=torch.long)
    for pos in answer_at:
        labels[pos] = 10 + pos
    weight = torch.zeros(length, dtype=torch.float32)
    if supervised_everywhere:
        weight.fill_(0.5)
    value = {
        "input_ids": torch.arange(length),
        "attention_mask": torch.ones(length, dtype=torch.long),
        "labels": labels,
        "loss_weight": weight,
        "answer_mask": (labels != -100).long(),
    }
    return [ConversationItem(type="text", value=value, role="assistant", meta={})]


def _mixin() -> TrainingMixin:
    module = TrainingMixin()
    module.config = SimpleNamespace(pad_token_id=0)
    module.embed_tokens = SimpleNamespace(weight=torch.zeros(1))
    return module


def test_llada_batching_packing_sample_counting_and_sp_guard(monkeypatch):
    mod = _mixin()
    pre = mod.encode_pre(conversation_list=[_sample(4, [1, 2]), _sample(3, [1])])
    out = mod.encode_post(inputs_embeds=torch.zeros(1, 7, 4))
    assert pre["input_ids"].shape == (1, 7)
    assert out["position_ids"].tolist() == [[0, 1, 2, 3, 0, 1, 2]]
    assert out["cu_seq_lens_q"].tolist() == [0, 4, 7]
    assert out["max_length_q"] == 4
    assert "answer_mask" not in pre and "answer_mask" not in out

    # Masked-nothing draw still counts as 1 sample; packed segments count per segment; empty counts 0
    assert TrainingMixin._count_conversation_samples([_sample(5, [2], supervised_everywhere=False)]) == 1
    packed = {
        "labels": torch.tensor([[-100, 5, 6, -100, 7]]),
        "loss_weight": torch.tensor([[0.0, 0.5, 0.5, 0.0, 0.5]]),
        "position_ids": torch.tensor([[0, 1, 2, 0, 1]]),
    }
    assert (
        TrainingMixin._count_conversation_samples(
            [[ConversationItem(type="text", value=packed, role="assistant", meta={})]]
        )
        == 2
    )
    assert TrainingMixin._count_conversation_samples([]) == 0

    monkeypatch.setattr(llada_te_modeling, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=True, sp_size=2))
    with pytest.raises(NotImplementedError, match="does not implement sequence parallelism"):
        _mixin().encode_pre(conversation_list=[_sample(4, [1])])


def test_llada_denoising_schedule_eos_and_reset():
    assert LladaTextEncoder._make_num_transfer_schedule(5, 2) == [3, 2]

    module = LladaTextEncoder.__new__(LladaTextEncoder)
    torch.nn.Module.__init__(module)
    module._stub_anchor = torch.nn.Parameter(torch.zeros(1))
    module.embed_tokens = torch.nn.Embedding(16, 4)
    module.lm_head = None
    module.config = SimpleNamespace(mask_token_id=15, vocab_size=16, hidden_size=4)
    module._tokenizer = SimpleNamespace(
        eos_token_id=9, decode=lambda ids, skip_special_tokens=True: "|".join(map(str, ids))
    )
    module._text_token_cache = []
    module._reset_diffusion_state()
    module._project = lambda h: h

    # EOS terminates once everything before it is unmasked
    module._diff_x = torch.tensor([1, 2, 3, 4, 9, 15])
    module._diff_prompt_len = 3
    module._diff_gen_len = 3
    module._diff_steps = 10
    module._diff_step = 1
    module._diff_num_transfer = [0] * 10
    out = module._diffusion_step(torch.zeros(1, 6, 16), {"gen_length": 3, "diffusion_steps": 10})
    assert out.get(FSM_SIGNAL_KEY) == SIGNAL_TEXT_DONE
    assert out["generated"]["meta"]["token_ids"] == [4]

    # Reset clears state cleanly
    module.reset_local_inference_state()
    assert module._diff_x is None and module._diff_step == 0


def test_bidirectional_attention_mask_varlen_vs_unpacked():
    """Unpacked FA2 calls keep 2D attention_mask (varlen path); packed / cu_seq_lens calls return None."""
    from veomni.models.seed_omni.modules.llada.llm.modeling import bidirectional_attention_mask

    cfg = SimpleNamespace(_attn_implementation="veomni_flash_attention_2")
    embeds = torch.zeros(1, 6, 4)
    mask_2d = torch.ones(1, 6, dtype=torch.long)
    unpacked_pos = torch.arange(6).unsqueeze(0)
    packed_pos = torch.tensor([[0, 1, 2, 0, 1, 2]])

    # Unpacked without cu_seq_lens_* preserves 2D attention_mask so FA2 routes through varlen.
    assert bidirectional_attention_mask(cfg, embeds, mask_2d, unpacked_pos, has_varlen=False) is mask_2d
    # Packed or explicit cu_seq_lens_* returns None so FA2 uses varlen boundaries.
    assert bidirectional_attention_mask(cfg, embeds, mask_2d, unpacked_pos, has_varlen=True) is None
    assert bidirectional_attention_mask(cfg, embeds, mask_2d, packed_pos, has_varlen=False) is None
