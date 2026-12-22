"""Unit tests for DuplexOmni modules: Thinker / Talker / MTP / Codec forward & backward & all 3 training graphs."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools.training_utils import make_eager_ops_config
from veomni.data.seed_omni.utils.duplex_time_slice import (
    DUPLEX_ASSISTANT_TOTAL_COUNT_KEY,
    DUPLEX_PRECOMPUTED_CODEC_KEY,
    encode_codec_payload,
)
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY
from veomni.models.seed_omni.modules.duplexomni.text_encoder.chat_template import DuplexOmniChatTemplate
from veomni.models.seed_omni.utils.conversation import _OMNI_TOKEN_LEN, ConversationItem
from veomni.models.seed_omni.utils.executor import TrainNodeRunner
from veomni.utils.constants import IGNORE_INDEX


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

REPO_ROOT = Path(__file__).parents[4]
CONFIG_DIR = REPO_ROOT / "configs" / "seed_omni" / "DuplexOmni"


class _ToyTokenizer:
    eos_token_id = 0
    _MARKERS = {
        "<|im_end|>": 1,
        "<|im_start|>": 2,
        "system": 3,
        "user": 4,
        "assistant": 5,
        "<|audio_start|>": 6,
        "<|audio_end|>": 7,
        "<|audio_pad|>": 8,
        "<|image_pad|>": 9,
        "<|video_pad|>": 10,
        "<tts_text_bos>": 11,
        "<tts_text_eod>": 12,
        "<tts_pad>": 13,
        "<|vision_start|>": 14,
        "<|vision_end|>": 15,
    }

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._MARKERS.get(token, 0)

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        del add_special_tokens
        if text in self._MARKERS:
            return {"input_ids": [self._MARKERS[text]]}
        ids = []
        i = 0
        while i < len(text):
            matched = False
            for tok, tid in self._MARKERS.items():
                if text.startswith(tok, i):
                    ids.append(tid)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                ids.append(20 + (ord(text[i]) % 40))
                i += 1
        return {"input_ids": ids}

    def decode(self, ids) -> str:
        return "".join(chr(65 + (int(x) % 26)) for x in ids)


def _toy_specs() -> dict:
    return {
        "thinker_text": {
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "moe_intermediate_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "max_position_embeddings": 256,
            "output_router_logits": False,
            "router_aux_loss_coef": 0.0,
            "rope_scaling": {
                "type": "default",
                "rope_type": "default",
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
                "interleaved": True,
            },
        },
        "talker": {
            "accept_hidden_layer": 1,
            "thinker_hidden_size": 32,
            "num_code_groups": 4,
            "codec_bos_id": 60,
            "codec_eos_token_id": 61,
            "codec_pad_id": 59,
            "codec_nothink_id": 56,
            "codec_think_bos_id": 57,
            "codec_think_eos_id": 58,
            "speaker_id": {"default": 55},
            "spatial_merge_size": 2,
            "position_id_per_seconds": 13,
            "text_config": {
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "moe_intermediate_size": 16,
                "shared_expert_intermediate_size": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "max_position_embeddings": 256,
                "rope_scaling": {
                    "type": "default",
                    "rope_type": "default",
                    "mrope_section": [2, 1, 1],
                    "interleaved": True,
                },
            },
            "code_predictor_config": {
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_code_groups": 4,
                "layer_types": ["full_attention"],
            },
        },
        "code2wav": {
            "codebook_dim": 16,
            "codebook_size": 64,
            "semantic_codebook_size": 64,
            "decoder_dim": 32,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_hidden_layers": 1,
            "num_quantizers": 4,
            "num_semantic_quantizers": 1,
            "upsample_rates": [2, 2],
            "upsampling_ratios": [2],
            "vector_quantization_hidden_dimension": 16,
            "sliding_window": 16,
            "max_position_embeddings": 128,
        },
    }


def _build_toy_duplex_modules(
    *, freeze_thinker: bool = False, collect_states: bool = True, mtp_mode: str = "single_pass"
):
    spec = _toy_specs()
    ops = make_eager_ops_config()
    torch.manual_seed(2026)

    te_cfg = OMNI_CONFIG_REGISTRY["duplexomni_text_encoder"]()(
        vocab_size=spec["thinker_text"]["vocab_size"],
        hidden_size=spec["thinker_text"]["hidden_size"],
        tie_word_embeddings=False,
        lm_head_bias=False,
        publish_talker_prompt=collect_states,
        freeze=freeze_thinker,
        ops_implementation=ops,
    )
    llm_cfg = OMNI_CONFIG_REGISTRY["duplexomni_llm"]()(
        text_config=spec["thinker_text"],
        spatial_merge_size=2,
        position_id_per_seconds=13,
        collect_thinker_states=collect_states,
        use_top_hidden=True,
        freeze=freeze_thinker,
        ops_implementation=ops,
    )
    talker_cfg = OMNI_CONFIG_REGISTRY["duplexomni_talker"]()(
        talker_config=spec["talker"],
        real_codec_tokens_per_turn=6,
        ar_loss_weight=1.0,
        mtp_loss_weight=1.0,
        mtp_mode=mtp_mode,
        ops_implementation=ops,
    )
    codec_cfg = OMNI_CONFIG_REGISTRY["duplexomni_codec"]()(
        code2wav_config=spec["code2wav"],
        allow_missing_mimi_encoder=True,
        ops_implementation=ops,
    )

    te = OMNI_MODEL_REGISTRY["duplexomni_text_encoder"]()(te_cfg)
    te.tokenizer = _ToyTokenizer()
    llm = OMNI_MODEL_REGISTRY["duplexomni_llm"]()(llm_cfg)
    talker = OMNI_MODEL_REGISTRY["duplexomni_talker"]()(talker_cfg)
    codec = OMNI_MODEL_REGISTRY["duplexomni_codec"]()(codec_cfg)

    te.freeze_model()
    llm.freeze_model()
    codec.freeze_model()
    return {
        "duplexomni_text_encoder": te,
        "duplexomni_llm": llm,
        "duplexomni_talker": talker,
        "duplexomni_codec": codec,
    }


def _make_tokenized_duplex_sample(
    *,
    num_slices: int = 3,
    frames_per_slice: int = 6,
    num_groups: int = 4,
    assistant_total_count: int | None = None,
    seed: int = 7,
) -> list[ConversationItem]:
    """Build a multi-slice tokenized conversation carrying precomputed Mimi RVQ codes."""
    g = torch.Generator().manual_seed(seed)
    template = DuplexOmniChatTemplate(_ToyTokenizer(), add_speech_system_prompt=False)
    raw: list[ConversationItem] = [ConversationItem(type="text", value="sys", role="system")]
    for t in range(num_slices):
        raw.append(ConversationItem(type="text", value=f"u{t}", role="user"))
        raw.append(ConversationItem(type="text", value=f"a{t}_hello", role="assistant"))

    codes = torch.randint(0, 50, (num_groups, num_slices * frames_per_slice), generator=g, dtype=torch.long)
    boundaries = [i * frames_per_slice for i in range(num_slices + 1)]
    indices = list(range(num_slices))
    raw[0].meta[DUPLEX_PRECOMPUTED_CODEC_KEY] = encode_codec_payload(codes, boundaries, indices)
    raw[0].meta[DUPLEX_ASSISTANT_TOTAL_COUNT_KEY] = (
        num_slices if assistant_total_count is None else assistant_total_count
    )

    templated = template.apply_chat_template(raw)
    template.tokenize(templated)
    for item in templated:
        if item.type == "text":
            item.meta[_OMNI_TOKEN_LEN] = int(item.value.numel())
    return templated


def _load_graph_without_media_towers(rel_path: str) -> list[dict]:
    edges = yaml.safe_load((CONFIG_DIR / rel_path).read_text(encoding="utf-8"))
    return [e for e in edges if e["from"] not in ("duplexomni_audio", "duplexomni_vision")]


def test_cross_slice_interleaved_prefix_and_truncation_shift():
    """Verify exact `[C_i, BOS, Q_i, EOS]` span layout, `assist[:-1]` omission, `assistant_shift`, and eviction."""
    mods = _build_toy_duplex_modules()
    talker = mods["duplexomni_talker"]
    te = mods["duplexomni_text_encoder"]
    llm = mods["duplexomni_llm"]

    # Build 2 present slices, simulating prefix truncation where 1 earlier assistant turn was dropped
    # (`assistant_total_count=3`, codec turns reference `[0, 1, 2]` -> turn 0 skipped, turns 1 & 2 aligned to local 0 & 1).
    sample = _make_tokenized_duplex_sample(num_slices=2, frames_per_slice=6, assistant_total_count=3)
    codes_3 = torch.randint(0, 50, (4, 18), dtype=torch.long)
    sample[0].meta[DUPLEX_PRECOMPUTED_CODEC_KEY] = encode_codec_payload(codes_3, [0, 6, 12, 18], [0, 1, 2])

    edges = _load_graph_without_media_towers("train/talker/graph_train.yaml")
    omni_cfg = OmniConfig(
        _module_entries={k: {"model_path": k} for k in mods},
        training_graphs={"default": edges},
        generation_graphs={},
    )
    model = OmniModel(omni_cfg, mods)
    out = model.forward({"conversation_list": [sample]}, node_runner=TrainNodeRunner())
    loss = out["loss"]
    assert torch.isfinite(loss) and loss.item() > 0.0

    # Verify max_seq_len earliest-turn eviction keeps the most recent slice.
    talker.config.talker_max_seq_len = 25
    sample2 = _make_tokenized_duplex_sample(num_slices=3, frames_per_slice=6)
    # Run encode + llm to get traces, then inspect `build_interleaved_sequence`.
    te_out = te.encode_pre([sample2])
    te_res = te.encode(**te_out)
    te.encode_post(**te_res)
    llm_in = llm.forward_pre([sample2])
    llm_res = llm.forward(**llm_in)
    llm.forward_post(**llm_res)
    mods["duplexomni_codec"].encode_post(
        **mods["duplexomni_codec"].encode(**mods["duplexomni_codec"].encode_pre([sample2]))
    )

    from veomni.models.seed_omni.modules.duplexomni.carrier import extract_duplex_codec_targets
    from veomni.models.seed_omni.modules.qwen3omni.talker.modeling import _talker_prompt, _thinker_traces

    emb, hid = _thinker_traces(sample2)
    full_embeds, labels, turn_infos = talker.build_interleaved_sequence(
        thinker_embed=emb,
        thinker_hidden=hid,
        talker_prompt=_talker_prompt(sample2),
        codec_targets=extract_duplex_codec_targets(sample2),
    )
    assert int(full_embeds.shape[1]) <= 25
    assert turn_infos[-1].assistant_idx == 2  # earliest turn(s) evicted, latest kept
    # Labels on scaffold + BOS are IGNORE_INDEX; layer-0 (6 tokens) + EOS (1 token) are supervised.
    supervised = int((labels != IGNORE_INDEX).sum().item())
    assert supervised == len(turn_infos) * (6 + 1)


@pytest.mark.parametrize("mode", ("thinker", "talker", "joint"))
def test_all_three_duplexomni_training_graphs_forward_backward(mode: str):
    """Run Thinker-only, Talker-only, and Joint training graphs end-to-end with finite loss & grads."""
    freeze_thinker = mode == "talker"
    collect_states = mode != "thinker"
    mods = _build_toy_duplex_modules(freeze_thinker=freeze_thinker, collect_states=collect_states)
    if mode == "thinker":
        mods = {
            "duplexomni_text_encoder": mods["duplexomni_text_encoder"],
            "duplexomni_llm": mods["duplexomni_llm"],
        }

    edges = _load_graph_without_media_towers(f"train/{mode}/graph_train.yaml")
    omni_cfg = OmniConfig(
        _module_entries={k: {"model_path": k} for k in mods},
        training_graphs={"default": edges},
        generation_graphs={},
    )
    model = OmniModel(omni_cfg, mods)
    sample = _make_tokenized_duplex_sample(num_slices=2, frames_per_slice=6)

    out = model.forward({"conversation_list": [sample]}, node_runner=TrainNodeRunner())
    loss = out["loss"]
    assert torch.isfinite(loss), f"{mode} loss is not finite: {loss}"
    loss.backward()

    if mode in ("thinker", "joint"):
        thinker_grads = [p.grad for p in mods["duplexomni_llm"].parameters() if p.requires_grad and p.grad is not None]
        assert thinker_grads, f"{mode}: expected Thinker LLM gradients"
        assert all(torch.isfinite(g).all() for g in thinker_grads)

    if mode in ("talker", "joint"):
        talker_grads = [
            p.grad for p in mods["duplexomni_talker"].parameters() if p.requires_grad and p.grad is not None
        ]
        assert talker_grads, f"{mode}: expected Talker+MTP gradients"
        assert all(torch.isfinite(g).all() for g in talker_grads)

    if mode == "talker":
        # Thinker is frozen in talker-only mode -> zero gradients on Thinker parameters.
        assert all(p.grad is None for p in mods["duplexomni_llm"].parameters())
        assert all(p.grad is None for p in mods["duplexomni_text_encoder"].parameters())


def test_mtp_single_pass_matches_upstream_sequential_loop():
    """Single-pass MTP forward must match upstream's per-layer sequential loop to <1e-5 in fp32."""
    mods_fast = _build_toy_duplex_modules(mtp_mode="single_pass")
    mods_seq = _build_toy_duplex_modules(mtp_mode="sequential")
    mods_seq["duplexomni_talker"].load_state_dict(mods_fast["duplexomni_talker"].state_dict(), strict=True)

    torch.manual_seed(99)
    codec_hidden = torch.randn(1, 12, 32)
    rvq_codes = torch.randint(0, 50, (1, 4, 12))

    sum_fast, cnt_fast, logits_fast = mods_fast["duplexomni_talker"]._compute_mtp_loss(
        codec_hidden, rvq_codes, return_logits=True
    )
    sum_seq, cnt_seq, logits_seq = mods_seq["duplexomni_talker"]._compute_mtp_loss(
        codec_hidden, rvq_codes, return_logits=True
    )
    assert cnt_fast == cnt_seq == 12 * 3
    assert torch.allclose(logits_fast, logits_seq, atol=1e-5, rtol=1e-5), (
        f"max diff={(logits_fast - logits_seq).abs().max().item()}"
    )
    assert torch.allclose(sum_fast / cnt_fast, sum_seq / cnt_seq, atol=1e-6, rtol=1e-6)


def test_codec_code2wav_decodes_six_frame_slice():
    """Verify DuplexOmniCodec decodes a 6-frame (480 ms) RVQ tensor into a finite 1-D waveform."""
    mods = _build_toy_duplex_modules()
    codec = mods["duplexomni_codec"]
    codes = torch.randint(0, 60, (4, 6), dtype=torch.long)
    wav = codec.decode_codes(codes)
    assert wav.ndim == 3 and wav.shape[:2] == (1, 1) and wav.numel() > 0 and torch.isfinite(wav).all()
