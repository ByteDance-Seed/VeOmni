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


def test_cache_is_empty_uses_seq_length_and_packed_mask():
    """Fresh Transformers v5 DynamicCache has non-zero len() (layers) yet 0 cached tokens."""
    from transformers import DynamicCache

    from veomni.models.seed_omni.modules.llada.llm.configuration import LLaDAConfig
    from veomni.models.seed_omni.modules.llada.llm.modeling import _cache_is_empty, bidirectional_attention_mask

    cfg = LLaDAConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        mask_token_id=31,
        attn_implementation="eager",
    )
    cache = DynamicCache(config=cfg)
    assert len(cache) == 2
    assert _cache_is_empty(cache) is True

    embeds = torch.zeros(1, 4, 16)
    packed_pos = torch.tensor([[0, 1, 0, 1]])
    mask = bidirectional_attention_mask(cfg, embeds, None, packed_pos, past_key_values=cache)
    assert mask is not None and mask.shape == (1, 1, 4, 4)
    # Cross-segment positions must be masked out.
    assert float(mask[0, 0, 0, 2]) < -1e4 and float(mask[0, 0, 0, 1]) == 0.0

    # Once tokens are cached, _cache_is_empty becomes False.
    cache.update(torch.zeros(1, 2, 2, 8), torch.zeros(1, 2, 2, 8), layer_idx=0)
    assert _cache_is_empty(cache) is False


def test_llada_preprocessor_moe_header_interleaved_max_seq_len_and_shared_epoch():
    from veomni.models.seed_omni.modules.llada.text_encoder.configuration import LladaTextEncoderConfig
    from veomni.models.seed_omni.modules.llada.text_encoder.processing import (
        LladaMoeTemplate,
        LladaTemplate,
        LladaTextEncoderPreprocessor,
    )

    class _WordTok:
        bos_token = "<bos>"
        chat_template = None

        def __init__(self):
            self._vocab: dict[str, int] = {}

        def _ids(self, text: str) -> list[int]:
            return [self._vocab.setdefault(tok, len(self._vocab) + 1) for tok in text.split()]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return self._ids(text)

        def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
            del add_special_tokens
            return {"input_ids": self._ids(text)}

    tok = _WordTok()
    moe_preproc = LladaTextEncoderPreprocessor(
        LladaMoeTemplate(tok),
        mask_token_id=999,
        max_seq_len=64,
        text_keys=["messages", "conversations"],
    )
    conv_moe = [[ConversationItem(type="text", value="hello world", role="user", meta={})]]
    moe_preproc.preprocess_conversations(conv_moe, inference=True)
    moe_ids = conv_moe[0][0].value["input_ids"].tolist()
    assert moe_ids[-len(tok.encode("<role>ASSISTANT</role>")) :] == tok.encode("<role>ASSISTANT</role>")
    conv_moe_train = [
        [
            ConversationItem(type="text", value="hello", role="user", meta={}),
            ConversationItem(type="text", value="world", role="assistant", meta={}),
        ]
    ]
    moe_preproc.preprocess_conversations(conv_moe_train, inference=False)
    assert conv_moe_train[0][0].value["input_ids"].numel() > 0

    # Interleaved max_seq_len truncates without splitting an image span.
    preproc = LladaTextEncoderPreprocessor(LladaTemplate(tok), mask_token_id=999, max_seq_len=12)
    img1 = ConversationItem(type="image", value="img1", role="user", meta={"_omni_token_len": 4})
    img2 = ConversationItem(type="image", value="img2", role="user", meta={"_omni_token_len": 10})
    interleaved = [
        [
            img1,
            ConversationItem(type="text", value="one two three four", role="user", meta={}),
            img2,
            ConversationItem(type="text", value="five six seven eight", role="assistant", meta={}),
        ]
    ]
    preproc.preprocess_conversations(interleaved, inference=False)
    total_len = sum(int(it.meta.get("_omni_token_len", 0)) for it in interleaved[0])
    assert total_len <= 12
    # img2 (len 10) did not fit in remaining budget and was dropped whole rather than split.
    assert img2 not in interleaved[0]

    # Multimodal inference rejects a max_seq_len smaller than the assistant opener.
    class _MultiTok(_WordTok):
        def _ids(self, text: str) -> list[int]:
            return [ord(ch) for ch in text]

    tiny_preproc = LladaTextEncoderPreprocessor(LladaTemplate(_MultiTok()), mask_token_id=999, max_seq_len=3)
    with pytest.raises(ValueError, match="smaller than the assistant opener length"):
        tiny_preproc.preprocess_conversations(
            [
                [
                    ConversationItem(type="image", value="img", role="user", meta={"_omni_token_len": 4}),
                    ConversationItem(type="text", value="describe", role="user", meta={}),
                ]
            ],
            inference=True,
        )

    # The trainable LLM owns the stochastic masking RNG (checkpointed via rng_state_dict / load_rng_state_dict)
    # while LladaTextEncoder only embeds clean tokens + mask_embed, so frozen text encoders (e.g. LoRA) keep
    # their corruption RNG stream across DCP resume.
    from veomni.models.seed_omni.modules.llada.llm.configuration import LladaLlmConfig

    def _make_clean_sample() -> list[list[ConversationItem]]:
        conv = [
            [
                ConversationItem(type="text", value="question prompt", role="user", meta={}),
                ConversationItem(type="text", value=" ".join(f"w{i}" for i in range(20)), role="assistant", meta={}),
            ]
        ]
        preproc_e = LladaTextEncoderPreprocessor(LladaTemplate(tok), max_seq_len=128)
        preproc_e.preprocess_conversations(conv, inference=False)
        assert "loss_weight" not in conv[0][0].value
        return conv

    te = LladaTextEncoder(
        LladaTextEncoderConfig(vocab_size=1024, hidden_size=16, mask_token_id=999, tie_word_embeddings=False)
    )
    assert not hasattr(te, "rng_state_dict")
    llm_cfg_dict = _tiny_llada_config().to_dict()
    llm_cfg_dict.update(
        {
            "vocab_size": 1024,
            "hidden_size": 16,
            "mask_token_id": 999,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
        }
    )
    llm = LladaLlm(LladaLlmConfig(text_config=llm_cfg_dict, mask_seed=7, attn_implementation="eager"))
    torch.manual_seed(1234)
    global_before = torch.get_rng_state()
    conv_a = _make_clean_sample()
    conv_b = _make_clean_sample()
    enc_a = te.encode_post(**te.encode(**te.encode_pre(conversation_list=conv_a)))
    assert "loss_weight" not in conv_a[0][0].value
    llm_in_a = llm.forward_pre(conversation_list=conv_a, **enc_a)
    # Embedding replacement at masked positions must match direct embed_tokens(masked_ids) bit-for-bit.
    expected_emb_a = te.embed_tokens(conv_a[0][0].value["input_ids"].unsqueeze(0))
    assert torch.equal(llm_in_a["inputs_embeds"], expected_emb_a)
    rng_snapshot = llm.rng_state_dict()
    enc_b = te.encode_post(**te.encode(**te.encode_pre(conversation_list=conv_b)))
    llm.forward_pre(conversation_list=conv_b, **enc_b)
    assert torch.equal(torch.get_rng_state(), global_before)
    assert not torch.equal(conv_a[0][0].value["input_ids"], conv_b[0][0].value["input_ids"])

    # Restoring rng_state_dict reproduces the exact next mask draw on resume.
    llm_resumed = LladaLlm(LladaLlmConfig(text_config=llm_cfg_dict, mask_seed=0, attn_implementation="eager"))
    llm_resumed.load_rng_state_dict(rng_snapshot)
    conv_b_resumed = _make_clean_sample()
    enc_b_resumed = te.encode_post(**te.encode(**te.encode_pre(conversation_list=conv_b_resumed)))
    llm_resumed.forward_pre(conversation_list=conv_b_resumed, **enc_b_resumed)
    assert torch.equal(conv_b[0][0].value["input_ids"], conv_b_resumed[0][0].value["input_ids"])
    assert torch.equal(conv_b[0][0].value["loss_weight"], conv_b_resumed[0][0].value["loss_weight"])

    # Wrapped lm_head (e.g. LoraLinear without .weight/.bias) must route through _project + eager CE.
    class _WrappedHead(torch.nn.Module):
        def __init__(self, base: torch.nn.Linear):
            super().__init__()
            self.base_layer = base

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base_layer(x)

    orig_head = te.lm_head
    te.lm_head = _WrappedHead(orig_head)
    wrapped_out = te.decode(
        hidden_states=torch.randn(1, 4, 16),
        labels=torch.tensor([[-100, 3, -100, 5]], dtype=torch.long),
        loss_weight=torch.tensor([[0.0, 0.5, 0.0, 0.5]], dtype=torch.float32),
    )
    assert torch.isfinite(wrapped_out["loss"])
    te.lm_head = orig_head


def test_llada_hf_layout_olmo_routing_and_raw_configs(tmp_path: Path):
    import json

    from veomni.models.seed_omni.modules.llada.hf_layout import (
        _is_raw_dense_config,
        _is_raw_sparse_config,
        _normalize_dense_config,
        _normalize_sparse_config,
        build_llada_layout,
    )
    from veomni.models.seed_omni.utils.convert_registry import OMNI_CONVERT_REGISTRY

    assert "llada" not in OMNI_CONVERT_REGISTRY.valid_keys()

    raw_dense = {
        "model_type": "llada",
        "d_model": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 4,
        "mlp_hidden_size": 64,
        "vocab_size": 64,
        "weight_tying": False,
    }
    assert _is_raw_dense_config(raw_dense) and not _is_raw_sparse_config(raw_dense)
    dense_out = _normalize_dense_config(raw_dense)
    assert dense_out["model_type"] == "llada"
    assert dense_out["hidden_size"] == 32 and dense_out["intermediate_size"] == 64
    assert not _is_raw_dense_config(dense_out) and not _is_raw_sparse_config(dense_out)

    raw_dense_dir = tmp_path / "raw_dense_cfg"
    raw_dense_dir.mkdir()
    (raw_dense_dir / "config.json").write_text(json.dumps(raw_dense))
    olmo_layout = build_llada_layout(str(raw_dense_dir))
    assert olmo_layout.route("transformer.wte.weight") == ("llada_text_encoder", "embed_tokens.weight")
    assert olmo_layout.route("model.transformer.ln_f.weight") == ("llada_llm", "language_model.norm.weight")
    assert olmo_layout.route("transformer.ff_out.weight") == ("llada_text_encoder", "lm_head.weight")
    assert olmo_layout.route("transformer.blocks.3.attn_norm.weight") == (
        "llada_llm",
        "language_model.layers.3.input_layernorm.weight",
    )
    assert olmo_layout.route("model.transformer.blocks.0.ff_out.weight") == (
        "llada_llm",
        "language_model.layers.0.mlp.down_proj.weight",
    )
    assert olmo_layout.route("transformer.blocks.0.rotary_emb.inv_freq") is None
    assert olmo_layout.route("transformer.causal_attention_bias") is None
    assert (
        olmo_layout.source_key(
            "llada_llm",
            "language_model.layers.0.mlp.down_proj.weight",
            available={"model.transformer.blocks.0.ff_out.weight"},
        )
        == "model.transformer.blocks.0.ff_out.weight"
    )

    raw_sparse = {
        "model_type": "llada",
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "vocab_size": 64,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "expert_intermediate_size": 16,
        "dense_intermediate_size": 64,
        "qk_layernorm": True,
    }
    assert _is_raw_sparse_config(raw_sparse) and not _is_raw_dense_config(raw_sparse)
    sparse_out = _normalize_sparse_config(raw_sparse)
    assert sparse_out["model_type"] == "llada"
    assert sparse_out["moe_intermediate_size"] == 16 and sparse_out["num_experts"] == 4
    assert not _is_raw_sparse_config(sparse_out)

    with pytest.raises(ValueError, match="outside what the sparse block implements"):
        _normalize_sparse_config({**raw_sparse, "qk_layernorm": False})


def test_llada_convert_from_raw_dense_sparse_and_idempotent(tmp_path: Path):
    import json

    from veomni.models.seed_omni.modules.llada.hf_layout import _split_fused_experts
    from veomni.models.seed_omni.modules.llada.llm.configuration import LladaLlmConfig
    from veomni.models.seed_omni.modules.llada_moe.hf_layout import LLADA_MOE_HF_LAYOUT
    from veomni.models.seed_omni.modules.llada_moe.llm.configuration import LLaDAMoEConfig
    from veomni.models.seed_omni.modules.llada_moe.llm.modeling import LladaMoeLlm

    torch.manual_seed(7)

    # 1. Raw upstream dense LLaDA (OLMo keys + OLMo config) -> llada_text_encoder + llada_llm
    raw_dense_dir = tmp_path / "raw_dense"
    raw_dense_dir.mkdir()
    raw_dense_cfg = {
        "model_type": "llada",
        "d_model": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 2,
        "mlp_hidden_size": 64,
        "vocab_size": 64,
        "max_sequence_length": 64,
        "weight_tying": False,
        "mask_token_id": 63,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    (raw_dense_dir / "config.json").write_text(json.dumps(raw_dense_cfg))
    olmo_tensors = {
        "transformer.wte.weight": torch.randn(64, 32),
        "transformer.ln_f.weight": torch.ones(32),
        "transformer.ff_out.weight": torch.randn(64, 32),
        "transformer.blocks.0.rotary_emb.inv_freq": torch.ones(4),
    }
    for i in range(2):
        p = f"transformer.blocks.{i}"
        olmo_tensors.update(
            {
                f"{p}.attn_norm.weight": torch.ones(32),
                f"{p}.ff_norm.weight": torch.ones(32),
                f"{p}.q_proj.weight": torch.randn(32, 32),
                f"{p}.k_proj.weight": torch.randn(16, 32),
                f"{p}.v_proj.weight": torch.randn(16, 32),
                f"{p}.attn_out.weight": torch.randn(32, 32),
                f"{p}.ff_proj.weight": torch.randn(64, 32),
                f"{p}.up_proj.weight": torch.randn(64, 32),
                f"{p}.ff_out.weight": torch.randn(32, 64),
            }
        )
    save_file(olmo_tensors, raw_dense_dir / "model.safetensors", metadata={"format": "pt"})

    omni_dense_dir = tmp_path / "omni_dense"
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()):
        convert_checkpoint(str(raw_dense_dir), str(omni_dense_dir), attn_implementation="eager")
    assert (omni_dense_dir / "llada_text_encoder" / "config.json").is_file()
    assert (omni_dense_dir / "llada_llm" / "config.json").is_file()
    assert not (omni_dense_dir / "llada_moe_llm").exists()
    dense_llm_cfg = json.loads((omni_dense_dir / "llada_llm" / "config.json").read_text())
    assert dense_llm_cfg["text_config"]["model_type"] == "llada"
    dense_llm_weights = load_file(omni_dense_dir / "llada_llm" / "model.safetensors")
    torch.testing.assert_close(
        dense_llm_weights["language_model.layers.0.self_attn.q_proj.weight"].float(),
        olmo_tensors["transformer.blocks.0.q_proj.weight"].to(torch.bfloat16).float(),
    )

    # 2. Raw upstream sparse LLaDA-MoE (model_type="llada" + num_experts) -> llada_text_encoder + llada_moe_llm
    sparse_cfg = LLaDAMoEConfig(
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
        eos_token_id=2,
        mask_token_id=63,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    te = LladaTextEncoder(LLADA_MOE_HF_LAYOUT.modules["llada_text_encoder"].config_for(sparse_cfg)).eval()
    llm_mod_cfg = LLADA_MOE_HF_LAYOUT.modules["llada_moe_llm"].config_for(sparse_cfg)
    llm_mod_cfg._attn_implementation = "eager"
    llm_mod_cfg.text_config._attn_implementation = "eager"
    moe_llm = LladaMoeLlm(llm_mod_cfg).eval()
    sparse_tensors: dict[str, torch.Tensor] = {}
    for key, val in te.state_dict().items():
        src_key = LLADA_MOE_HF_LAYOUT.source_key("llada_text_encoder", key)
        assert src_key is not None
        sparse_tensors[src_key] = val.detach().clone().contiguous()
    for key, val in _split_fused_experts(moe_llm.state_dict()).items():
        src_key = LLADA_MOE_HF_LAYOUT.source_key("llada_moe_llm", key)
        assert src_key is not None
        sparse_tensors[src_key] = val.detach().clone().contiguous()

    raw_sparse_dir = tmp_path / "raw_sparse"
    raw_sparse_dir.mkdir()
    raw_sparse_cfg = {
        "model_type": "llada",
        "hidden_size": 32,
        "dense_intermediate_size": 64,
        "expert_intermediate_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "vocab_size": 64,
        "max_position_embeddings": 64,
        "pad_token_id": 0,
        "eos_token_id": 2,
        "mask_token_id": 63,
        "tie_word_embeddings": False,
        "qk_layernorm": True,
        "torch_dtype": "float32",
    }
    (raw_sparse_dir / "config.json").write_text(json.dumps(raw_sparse_cfg))
    save_file(sparse_tensors, raw_sparse_dir / "model.safetensors", metadata={"format": "pt"})

    omni_sparse_dir = tmp_path / "omni_sparse"
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()):
        convert_checkpoint(str(raw_sparse_dir), str(omni_sparse_dir), attn_implementation="eager")
    assert (omni_sparse_dir / "llada_text_encoder" / "config.json").is_file()
    sparse_te_cfg = json.loads((omni_sparse_dir / "llada_text_encoder" / "config.json").read_text())
    assert sparse_te_cfg["chat_template"] == "llada_moe"
    from veomni.models.seed_omni.modules.llada.text_encoder import processing as llada_te_proc

    with patch.object(llada_te_proc, "build_tokenizer", return_value=_DummyTokenizer()):
        auto_moe_preproc = llada_te_proc.LladaTextEncoderPreprocessor.from_pretrained(
            str(omni_sparse_dir / "llada_text_encoder")
        )
    assert isinstance(auto_moe_preproc._chat_template, llada_te_proc.LladaMoeTemplate)
    assert (omni_sparse_dir / "llada_moe_llm" / "config.json").is_file()
    assert not (omni_sparse_dir / "llada_llm").exists()
    sparse_llm_cfg = json.loads((omni_sparse_dir / "llada_moe_llm" / "config.json").read_text())
    assert sparse_llm_cfg["text_config"]["model_type"] == "llada"
    assert sparse_llm_cfg["text_config"]["num_experts"] == 4
    fused_weights = load_file(omni_sparse_dir / "llada_moe_llm" / "model.safetensors")
    expected_gate_up = torch.stack(
        [
            torch.cat(
                [
                    sparse_tensors[f"model.layers.0.mlp.experts.{j}.gate_proj.weight"],
                    sparse_tensors[f"model.layers.0.mlp.experts.{j}.up_proj.weight"],
                ],
                dim=0,
            )
            for j in range(4)
        ],
        dim=0,
    )
    torch.testing.assert_close(fused_weights["language_model.layers.0.mlp.experts.gate_up_proj"], expected_gate_up)

    # 3. Already-VeOmni sparse checkpoint skips rewrite and still splits into llada_moe_llm.
    veomni_sparse_dir = tmp_path / "veomni_sparse"
    veomni_sparse_dir.mkdir()
    sparse_cfg.save_pretrained(veomni_sparse_dir)
    save_file(sparse_tensors, veomni_sparse_dir / "model.safetensors", metadata={"format": "pt"})
    omni_idempotent_dir = tmp_path / "omni_sparse_idempotent"
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer()):
        convert_checkpoint(str(veomni_sparse_dir), str(omni_idempotent_dir), attn_implementation="eager")
    assert (omni_idempotent_dir / "llada_moe_llm" / "config.json").is_file()
    assert not (omni_idempotent_dir / "llada_llm").exists()

    # 4. Unified LladaLlm branches dense vs sparse directly from LLaDAConfig.is_moe.
    dense_mod_cfg = LladaLlmConfig(text_config=_tiny_llada_config().to_dict(), attn_implementation="eager")
    dense_mod_cfg._attn_implementation = "eager"
    dense_mod_cfg.text_config._attn_implementation = "eager"
    sparse_mod_cfg = LladaLlmConfig(text_config=sparse_cfg.to_dict(), attn_implementation="eager")
    sparse_mod_cfg._attn_implementation = "eager"
    sparse_mod_cfg.text_config._attn_implementation = "eager"
    dense_mod = LladaLlm(dense_mod_cfg).eval()
    sparse_mod = LladaLlm(sparse_mod_cfg).eval()
    assert not dense_mod.config.text_config.is_moe and sparse_mod.config.text_config.is_moe
    assert not hasattr(dense_mod.language_model.layers[0].mlp, "experts")
    assert hasattr(sparse_mod.language_model.layers[0].mlp, "experts")
    x = torch.randn(1, 4, 32)
    with torch.no_grad():
        out_dense = dense_mod(inputs_embeds=x)
        out_sparse = sparse_mod(inputs_embeds=x)
    assert out_dense["hidden_states"].shape == (1, 4, 32) and "aux_loss" not in out_dense
    assert out_sparse["hidden_states"].shape == (1, 4, 32) and torch.isfinite(out_sparse["hidden_states"]).all()
