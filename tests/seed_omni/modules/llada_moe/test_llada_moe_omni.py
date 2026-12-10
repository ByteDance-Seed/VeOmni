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

"""Unit & end-to-end CPU tests for LLaDA-MoE's SeedOmni split (``llada_text_encoder`` + ``llada_moe_llm``)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed._tensor import Shard

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.llada.text_encoder.modeling import LladaTextEncoder
from veomni.models.seed_omni.modules.llada_moe.hf_layout import LLADA_MOE_HF_LAYOUT, _split_fused_experts
from veomni.models.seed_omni.modules.llada_moe.llm.configuration import LLaDAMoEConfig, LladaMoeLlmConfig
from veomni.models.seed_omni.modules.llada_moe.llm.modeling import LladaMoeLlm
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


def _tiny_llada_moe_config(output_router_logits: bool = True) -> LLaDAMoEConfig:
    cfg = LLaDAMoEConfig(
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
    cfg._attn_implementation = "eager"
    return cfg


def _save_tiny_llada_moe_per_expert_hf(tmp_path: Path) -> tuple[Path, LLaDAMoEConfig, dict[str, torch.Tensor]]:
    torch.manual_seed(0)
    cfg = _tiny_llada_moe_config()
    te = LladaTextEncoder(LLADA_MOE_HF_LAYOUT.modules["llada_text_encoder"].config_for(cfg)).eval()
    llm_cfg = LLADA_MOE_HF_LAYOUT.modules["llada_moe_llm"].config_for(cfg)
    llm_cfg._attn_implementation = "eager"
    llm_cfg.text_config._attn_implementation = "eager"
    llm = LladaMoeLlm(llm_cfg).eval()

    fused_sd: dict[str, torch.Tensor] = {}
    for mod_name, mod in (("llada_text_encoder", te), ("llada_moe_llm", llm)):
        for key, val in mod.state_dict().items():
            src_key = LLADA_MOE_HF_LAYOUT.source_key(mod_name, key)
            assert src_key is not None, (mod_name, key)
            fused_sd[src_key] = val.detach().clone().contiguous()

    on_disk = _split_fused_experts(fused_sd)
    ckpt = tmp_path / "llada_moe_hf"
    ckpt.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(ckpt)
    save_file(on_disk, ckpt / "model.safetensors", metadata={"format": "pt"})
    return ckpt, cfg, on_disk


def test_llada_moe_ep_plan_converter_and_aux_loss_ordering():
    plan = LladaMoeLlm.get_parallel_plan(LladaMoeLlm.__new__(LladaMoeLlm))
    assert plan.extra_parallel_plan["ep"] == {
        "language_model.layers.*.mlp.experts.gate_up_proj": Shard(0),
        "language_model.layers.*.mlp.experts.down_proj": Shard(0),
    }

    cfg = LladaMoeLlmConfig(text_config=_tiny_llada_moe_config().to_dict(), attn_implementation="eager")
    converter = LladaMoeLlm._create_checkpoint_tensor_converter(LladaMoeLlm(cfg))
    assert converter.num_experts == 4

    encoder = LladaTextEncoder.__new__(LladaTextEncoder)
    encoder._micro_batch_num_samples = 4
    encoder._pending_aux = (None, 0.0)

    encoder.decode_pre(
        hidden_states=torch.zeros(1, 2, 4),
        labels=torch.zeros(1, 2, dtype=torch.long),
        loss_weight=torch.ones(1, 2),
        aux_loss=torch.tensor(1.0),
        router_aux_loss_coef=0.5,
    )
    out = encoder.decode_post(loss=torch.tensor(8.0))
    assert float(out["_loss"]) == 8.0 / 4 + 0.5 * 1.0
    assert int(out["_loss_tokens"]) == 4
    assert "aux_loss" not in out


def test_llada_moe_hf_layout_roundtrip_train_and_generate(tmp_path: Path):
    ckpt, cfg, on_disk = _save_tiny_llada_moe_per_expert_hf(tmp_path)
    # Upstream publishes the sparse variant under the same ``model_type`` as the
    # dense one; the config's ``num_experts`` is what selects the sparse split.
    assert has_hf_layout("llada")
    assert any("experts.0.gate_proj.weight" in k for k in on_disk)

    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()):
        view_root = resolve_omni_checkpoint_root(str(ckpt))
        source = read_hf_source(view_root)
        assert source is not None and source.model_type == "llada"
        assert set(source.layout.modules) == {"llada_text_encoder", "llada_moe_llm"}

        omni_dir = tmp_path / "llada_moe_omni"
        convert_checkpoint(str(ckpt), str(omni_dir), attn_implementation="eager")
        assert (omni_dir / "llada_text_encoder" / "config.json").is_file()
        assert (omni_dir / "llada_moe_llm" / "config.json").is_file()

        omni = OmniModel.from_pretrained(str(ckpt), attn_implementation="eager").eval()

    text_enc = omni.modules_dict["llada_text_encoder"]
    llm = omni.modules_dict["llada_moe_llm"]
    assert isinstance(llm.language_model.get_input_embeddings(), torch.nn.Identity)

    # Mutate fused expert weights and confirm export splits them back per-expert accurately
    experts = llm.language_model.layers[0].mlp.experts
    with torch.no_grad():
        experts.gate_up_proj.add_(0.25)

    exported = tmp_path / "llada_moe_exported"
    save_hf_source_checkpoint(
        source,
        {name: (mod, None) for name, mod in omni.modules_dict.items()},
        str(exported),
    )
    with safe_open(exported / "model.safetensors", framework="pt", device="cpu") as f:
        assert set(f.keys()) == set(on_disk.keys())
        for j in range(cfg.num_experts):
            torch.testing.assert_close(
                f.get_tensor(f"model.layers.0.mlp.experts.{j}.gate_proj.weight"),
                on_disk[f"model.layers.0.mlp.experts.{j}.gate_proj.weight"] + 0.25,
            )
            torch.testing.assert_close(
                f.get_tensor(f"model.layers.0.mlp.experts.{j}.up_proj.weight"),
                on_disk[f"model.layers.0.mlp.experts.{j}.up_proj.weight"] + 0.25,
            )

    # Full training DAG forward + backward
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


def test_llada_moe_experts_eager_routes_through_veomni_moe(monkeypatch):
    """`eager` MoE must invoke `self.veomni_moe` so EP dispatch still runs when `ep_size > 1`."""
    from veomni.models.seed_omni.modules.llada_moe.llm.configuration import LLaDAMoEConfig
    from veomni.models.seed_omni.modules.llada_moe.llm.modeling import LLaDAMoEExperts

    cfg = LLaDAMoEConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        moe_intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
    )
    experts = LLaDAMoEExperts(cfg)
    assert experts.veomni_moe.impl == "eager"
    called = []
    orig = experts.veomni_moe

    def _spy(*args, **kwargs):
        called.append((args, kwargs))
        return orig(*args, **kwargs)

    experts.veomni_moe = _spy
    experts.veomni_moe.impl = "eager"
    out = experts(
        torch.randn(3, 8),
        torch.tensor([[0, 1], [2, 3], [1, 2]]),
        torch.full((3, 2), 0.5),
    )
    assert len(called) == 1 and out.shape == (3, 8)
