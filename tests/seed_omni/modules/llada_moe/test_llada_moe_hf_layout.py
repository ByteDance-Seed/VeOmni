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

"""End-to-end CPU tests for LLaDA-MoE's two-module SeedOmni split (``llada_text_encoder`` + ``llada_moe_llm``)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.llada_moe.hf_layout import LLADA_MOE_HF_LAYOUT, _split_fused_experts
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.models.seed_omni.utils.convert_registry import convert_checkpoint
from veomni.models.seed_omni.utils.hf_layout import (
    has_hf_layout,
    read_hf_source,
    resolve_omni_checkpoint_root,
    save_hf_source_checkpoint,
)
from veomni.models.transformers.llada_moe.configuration_llada_moe import LLaDAMoEConfig
from veomni.models.transformers.llada_moe.modeling_llada_moe import LLaDAMoEForCausalLM


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _DummyTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens=True):  # noqa: ARG002
        return " ".join(str(int(i)) for i in ids)

    def save_pretrained(self, save_directory: str) -> None:
        (Path(save_directory) / "tokenizer_marker.txt").write_text("dummy")


def _tiny_llada_moe_config(output_router_logits: bool = True) -> LLaDAMoEConfig:
    return LLaDAMoEConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        mask_token_id=63,
        tie_word_embeddings=False,
        output_router_logits=output_router_logits,
        router_aux_loss_coef=0.05,
        attn_implementation="eager",
    )


def _save_tiny_llada_moe_per_expert_hf(tmp_path: Path) -> tuple[Path, LLaDAMoEForCausalLM, dict[str, torch.Tensor]]:
    """Save a tiny LLaDA-MoE checkpoint in the upstream per-expert safetensors layout."""
    torch.manual_seed(0)
    cfg = _tiny_llada_moe_config()
    model = LLaDAMoEForCausalLM(cfg).eval()
    ckpt = tmp_path / "llada_moe_hf"
    ckpt.mkdir()
    cfg.save_pretrained(ckpt)

    # Upstream checkpoints store experts per-expert: split fused state_dict before writing.
    on_disk = _split_fused_experts(model.state_dict())
    save_file(on_disk, ckpt / "model.safetensors")
    return ckpt, model, on_disk


def test_llada_moe_hf_layout_fuses_on_load_and_splits_on_export(tmp_path: Path):
    ckpt, hf_model, on_disk = _save_tiny_llada_moe_per_expert_hf(tmp_path)
    assert has_hf_layout("llada_moe")
    assert any("experts.0.gate_proj.weight" in k for k in on_disk)

    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()):
        view_root = resolve_omni_checkpoint_root(str(ckpt))
    source = read_hf_source(view_root)
    assert source is not None
    assert source.model_type == "llada_moe"
    assert LLADA_MOE_HF_LAYOUT.modules.keys() == {"llada_text_encoder", "llada_moe_llm"}

    omni_dir = tmp_path / "llada_moe_omni"
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()):
        convert_checkpoint(str(ckpt), str(omni_dir), attn_implementation="eager")
    assert (omni_dir / "llada_text_encoder" / "config.json").is_file()
    assert (omni_dir / "llada_moe_llm" / "config.json").is_file()

    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()):
        omni = OmniModel.from_pretrained(str(ckpt), attn_implementation="eager").eval()

    # Mutate one fused expert tensor and confirm export splits it back accurately.
    experts = omni.modules_dict["llada_moe_llm"].language_model.layers[0].mlp.experts
    with torch.no_grad():
        experts.gate_up_proj.add_(0.25)

    exported = tmp_path / "llada_moe_exported"
    save_hf_source_checkpoint(
        source,
        {name: (mod, None) for name, mod in omni.modules_dict.items()},
        str(exported),
    )

    with safe_open(exported / "model.safetensors", framework="pt", device="cpu") as f:
        exported_keys = set(f.keys())
        assert exported_keys == set(on_disk.keys())
        for j in range(hf_model.config.num_experts):
            gate = f.get_tensor(f"model.layers.0.mlp.experts.{j}.gate_proj.weight")
            up = f.get_tensor(f"model.layers.0.mlp.experts.{j}.up_proj.weight")
            torch.testing.assert_close(gate, on_disk[f"model.layers.0.mlp.experts.{j}.gate_proj.weight"] + 0.25)
            torch.testing.assert_close(up, on_disk[f"model.layers.0.mlp.experts.{j}.up_proj.weight"] + 0.25)


def test_llada_moe_two_module_logit_aux_loss_parity_and_generation(tmp_path: Path):
    ckpt, hf_model, _ = _save_tiny_llada_moe_per_expert_hf(tmp_path)

    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()):
        omni = OmniModel.from_pretrained(str(ckpt), attn_implementation="eager").eval()

    assert set(omni.modules_dict.keys()) == {"llada_text_encoder", "llada_moe_llm"}
    text_enc = omni.modules_dict["llada_text_encoder"]
    llm = omni.modules_dict["llada_moe_llm"]
    assert isinstance(llm.language_model.get_input_embeddings(), torch.nn.Identity)

    input_ids = torch.tensor([[1, 5, 63, 7, 63, 9]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    position_ids = torch.arange(input_ids.shape[1]).unsqueeze(0)

    with torch.no_grad():
        hf_out = hf_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            output_router_logits=True,
        )
        enc_out = text_enc.encode(input_ids=input_ids)
        llm_out = llm.forward(
            inputs_embeds=enc_out["inputs_embeds"],
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_router_logits=True,
        )
        omni_logits = text_enc._project(llm_out["hidden_states"])

    torch.testing.assert_close(omni_logits, hf_out.logits, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(llm_out["aux_loss"], hf_out.aux_loss, rtol=1e-5, atol=1e-5)

    # Full training DAG forward + backward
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
    assert "loss" in out and torch.isfinite(out["loss"])
    out["loss"].backward()
    assert text_enc.embed_tokens.weight.grad is not None
    assert text_enc.lm_head.weight.grad is not None
    assert any(p.grad is not None for p in llm.parameters())

    # End-to-end 2-module generation FSM
    omni.eval()
    item = ConversationItem(
        type="text",
        value={"input_ids": torch.tensor([1, 5, 7], dtype=torch.long)},
        role="assistant",
        meta={"_omni_token_len": 3},
    )
    artefacts = omni.generate(
        request={"conversation_list": [item]},
        generation_kwargs={"gen_length": 4, "diffusion_steps": 2, "max_new_tokens": 6},
    )
    assert artefacts and artefacts[0]["type"] == "text"
    assert len(artefacts[0]["meta"]["token_ids"]) <= 4
