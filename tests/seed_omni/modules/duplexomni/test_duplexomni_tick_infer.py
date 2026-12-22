"""Phase 4 Tick-Driven (480 ms) full-duplex inference tests for DuplexOmni.

Covers:
1. Multi-tick end-to-end streaming via ``DuplexTickSession`` + ``infer/duplex_tick/graph.yaml``
   (with real 480 ms audio chunk preprocessing + Thinker AR + Talker 6-frame AR/MTP + Code2Wav).
2. Strict numerical parity between **persistent cross-tick live KV-Cache** and
   **full-history recomputation from scratch** for BOTH the Thinker LLM and Talker MoE.
3. Barge-in / ``[STOP]`` control signal skipping Talker + Code2Wav (``skip_vocode -> tick_yield``)
   while keeping both live KV-Caches intact for subsequent ticks.
4. Pluggable asynchronous System-2 callback (``[THINK]`` launches background reasoning,
   completed ``from_s2`` thought is injected into the next tick, ``[WAIT]`` aborts/pauses).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
import torch
import yaml

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools.training_utils import make_eager_ops_config
from veomni.data.seed_omni.utils.duplex_time_slice import DuplexControlSignals
from veomni.models.seed_omni import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.graphs.generation_graph import TICK_YIELD_STATE_NAME, GenerationGraph
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.duplexomni.carrier import DUPLEX_CONTROL_SIGNALS_KEY
from veomni.models.seed_omni.modules.duplexomni.session import AsyncSystem2Callback, DuplexTickSession
from veomni.models.seed_omni.modules.duplexomni.text_encoder.chat_template import DuplexOmniChatTemplate


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

_CONFIG_ROOT = Path(__file__).resolve().parents[4] / "configs" / "seed_omni" / "DuplexOmni"


class _TickTestTokenizer:
    """Deterministic toy tokenizer supporting ChatML markers and DuplexOmni control tags."""

    eos_token_id = 1
    _VOCAB: Dict[str, int] = {
        "<|endoftext|>": 0,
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
        "[THINK]": 14,
        "[WAIT]": 15,
        "[STOP]": 16,
        "hello": 17,
        "world": 18,
        "ok": 19,
        "\n": 20,
    }
    _ID_TO_STR: Dict[int, str] = {v: k for k, v in _VOCAB.items()}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._VOCAB.get(token, 0)

    def __call__(self, text: str, add_special_tokens: bool = False) -> Dict[str, List[int]]:
        del add_special_tokens
        if text in self._VOCAB:
            return {"input_ids": [self._VOCAB[text]]}
        ids: List[int] = []
        i = 0
        # Match special markers greedily so `<|im_start|>`, `<|im_end|>`, `[THINK]`, etc. tokenize cleanly.
        markers = sorted(self._VOCAB.keys(), key=len, reverse=True)
        while i < len(text):
            matched = False
            for m in markers:
                if text.startswith(m, i):
                    ids.append(self._VOCAB[m])
                    i += len(m)
                    matched = True
                    break
            if not matched:
                ids.append(21 + (ord(text[i]) % 40))
                i += 1
        return {"input_ids": ids}

    def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        if torch.is_tensor(ids):
            ids = ids.tolist()
        parts: List[str] = []
        for idx in ids:
            idx = int(idx)
            if idx in self._ID_TO_STR:
                parts.append(self._ID_TO_STR[idx])
            else:
                parts.append(chr(ord("a") + (idx % 26)))
        return " ".join(parts)

    def __len__(self) -> int:
        return 64


class _ToyAudioFeatureExtractor:
    """Lightweight deterministic mel-feature extractor matching Qwen3OmniAudioPreprocessor's contract."""

    sampling_rate = 16000
    n_samples = 480000
    n_window = 50
    num_mel_bins = 16

    def __call__(
        self,
        audio: Any,
        *,
        sampling_rate: int = 16000,
        return_tensors: str = "pt",
        padding: Any = True,
        return_attention_mask: bool = True,
    ) -> Dict[str, torch.Tensor]:
        del sampling_rate, return_tensors, padding, return_attention_mask
        clips = audio if isinstance(audio, list) else [audio]
        mels = []
        attns = []
        max_f = 0
        for c in clips:
            arr = np.asarray(c, dtype=np.float32).reshape(-1)
            # 480 ms @ 16 kHz -> 7680 samples -> 48 mel frames.
            num_frames = max(16, min(48, int(arr.size // 160)))
            max_f = max(max_f, num_frames)
            t = torch.from_numpy(arr[: num_frames * 160].copy()).reshape(num_frames, 160)
            mels.append(t[:, : self.num_mel_bins].T.contiguous())
            attns.append(torch.ones(num_frames, dtype=torch.long))
        mel_batch = torch.stack(mels, dim=0)
        attn_batch = torch.stack(attns, dim=0)
        return {"input_features": mel_batch, "attention_mask": attn_batch}


def _build_toy_tick_model(seed: int = 777) -> tuple[OmniModel, DuplexOmniChatTemplate, Any]:
    """Build a complete 6-module Toy DuplexOmni OmniModel loaded with `infer/duplex_tick/graph.yaml`."""
    ops = make_eager_ops_config(attn_implementation="eager")
    audio_cfg = {
        "d_model": 32,
        "downsample_hidden_size": 16,
        "encoder_attention_heads": 2,
        "encoder_ffn_dim": 64,
        "encoder_layers": 1,
        "num_hidden_layers": 1,
        "num_mel_bins": 16,
        "output_dim": 32,
        "n_window": 50,
        "n_window_infer": 800,
        "max_source_positions": 100,
        "conv_chunksize": 50,
    }
    vision_cfg = {
        "depth": 1,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 2,
        "out_hidden_size": 32,
        "patch_size": 4,
        "spatial_patch_size": 4,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "deepstack_visual_indexes": [0],
    }
    text_cfg = {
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
        "max_position_embeddings": 512,
        "tie_word_embeddings": False,
        "rope_scaling": {
            "type": "default",
            "rope_type": "default",
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
            "interleaved": True,
        },
    }
    talker_cfg = {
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
            "max_position_embeddings": 512,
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
    }
    code2wav_cfg = {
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
    }

    torch.manual_seed(seed)
    audio = OMNI_MODEL_REGISTRY["duplexomni_audio"]()(
        OMNI_CONFIG_REGISTRY["duplexomni_audio"]()(audio_config=audio_cfg, audio_token_id=8, ops_implementation=ops)
    )
    vision = OMNI_MODEL_REGISTRY["duplexomni_vision"]()(
        OMNI_CONFIG_REGISTRY["duplexomni_vision"]()(vision_config=vision_cfg, ops_implementation=ops)
    )
    te = OMNI_MODEL_REGISTRY["duplexomni_text_encoder"]()(
        OMNI_CONFIG_REGISTRY["duplexomni_text_encoder"]()(
            vocab_size=64,
            hidden_size=32,
            tie_word_embeddings=False,
            lm_head_bias=False,
            add_speech_system_prompt=False,
            publish_talker_prompt=True,
            ops_implementation=ops,
        )
    )
    tok = _TickTestTokenizer()
    te.tokenizer = tok
    chat_template = DuplexOmniChatTemplate(tok, add_speech_system_prompt=False)

    llm = OMNI_MODEL_REGISTRY["duplexomni_llm"]()(
        OMNI_CONFIG_REGISTRY["duplexomni_llm"]()(
            text_config=text_cfg,
            spatial_merge_size=2,
            position_id_per_seconds=13,
            accept_hidden_layer=1,
            use_top_hidden=True,
            collect_thinker_states=True,
            ops_implementation=ops,
        )
    )
    talker = OMNI_MODEL_REGISTRY["duplexomni_talker"]()(
        OMNI_CONFIG_REGISTRY["duplexomni_talker"]()(
            talker_config=talker_cfg,
            real_codec_tokens_per_turn=6,
            ops_implementation=ops,
        )
    )
    codec = OMNI_MODEL_REGISTRY["duplexomni_codec"]()(
        OMNI_CONFIG_REGISTRY["duplexomni_codec"]()(
            code2wav_config=code2wav_cfg,
            allow_missing_mimi_encoder=True,
            ops_implementation=ops,
        )
    )

    modules = {
        "duplexomni_audio": audio,
        "duplexomni_vision": vision,
        "duplexomni_text_encoder": te,
        "duplexomni_llm": llm,
        "duplexomni_talker": talker,
        "duplexomni_codec": codec,
    }
    for m in modules.values():
        m.eval()

    graph_spec = yaml.safe_load((_CONFIG_ROOT / "infer" / "duplex_tick" / "graph.yaml").read_text(encoding="utf-8"))
    omni_cfg = OmniConfig(
        _module_entries={k: {"model_path": k} for k in modules},
        training_graphs={},
        generation_graphs={"default": graph_spec},
    )
    model = OmniModel(omni_cfg, modules)

    audio_pre = audio.preprocessor_class(feature_extractor=_ToyAudioFeatureExtractor(), n_window=50)
    return model, chat_template, audio_pre


def test_generation_graph_tick_yield_validation_and_mermaid():
    """Verify `infer/duplex_tick/graph.yaml` validates, renders `tick_yield`, and forbids re-declaring it."""
    spec = yaml.safe_load((_CONFIG_ROOT / "infer" / "duplex_tick" / "graph.yaml").read_text(encoding="utf-8"))
    graph = GenerationGraph(spec)
    assert graph.current_state_name == "tick_encode"
    assert not graph.is_tick_yielded()
    assert not graph.is_stopped()
    mermaid = graph.to_mermaid()
    assert TICK_YIELD_STATE_NAME in mermaid
    assert "skip_vocode" in mermaid

    bad = {
        "initial": "a",
        "states": {"a": {"body": [], "transitions": []}, "tick_yield": {"body": [], "transitions": []}},
    }
    with pytest.raises(ValueError, match="reserved"):
        GenerationGraph(bad)


def test_tick_driven_multitick_e2e_and_live_kv_cache_parity():
    """Run 3 consecutive 480 ms ticks and verify BOTH Thinker and Talker live KV-Caches match full recomputation."""
    model, chat_template, audio_pre = _build_toy_tick_model(seed=777)
    llm = model.get_module("duplexomni_llm")
    talker = model.get_module("duplexomni_talker")
    te = model.get_module("duplexomni_text_encoder")

    # Bias Thinker lm_head away from EOS so each tick deterministically generates 3 tokens (exact budget).
    with torch.no_grad():
        te.lm_head.weight[1].zero_()  # <|im_end|>
        te.lm_head.weight[0].zero_()  # <|endoftext|>

    session = DuplexTickSession(
        model,
        chat_template=chat_template,
        audio_preprocessor=audio_pre,
        system_prompt="You are DuplexOmni.",
    )

    rng = np.random.default_rng(42)
    thinker_cache_lens: List[int] = []
    talker_seen_lens: List[int] = []
    live_talker_step_logits: List[torch.Tensor] = []

    # Intercept Talker `generate_tick_codes` to capture per-frame live KV-Cache logits alongside E2E run.
    orig_gen_tick = talker.generate_tick_codes

    def _spy_gen_tick(**kw):
        codes, logits = orig_gen_tick(**kw)
        live_talker_step_logits.append(logits.detach().clone())
        return codes, logits

    talker.generate_tick_codes = _spy_gen_tick

    for t in range(3):
        # 480 ms @ 16 kHz = 7680 samples.
        wav_chunk = rng.standard_normal(7680).astype(np.float32) * 0.1
        out = session.step(
            audio_chunk=wav_chunk,
            audio_sampling_rate=16000,
            async_thinking_chunk=f"thought_{t}" if t == 1 else "",
            generation_kwargs={
                "do_sample": False,
                "max_tick_tokens": 3,
                "talker_do_sample": False,
                "talker_frames_per_tick": 6,
            },
        )
        assert out.tick_idx == t
        assert model.generation_graph.is_tick_yielded()
        assert out.codes is not None and tuple(out.codes.shape) == (4, 6)
        assert out.waveform is not None and torch.isfinite(out.waveform).all() and out.waveform.numel() > 0

        thinker_cache_lens.append(int(llm._past_key_values.get_seq_length()))
        talker_seen_lens.append(int(talker._seen_tokens))

    # 1. Verify BOTH KV-Caches stayed alive and grew monotonically across all 3 ticks.
    assert thinker_cache_lens[0] < thinker_cache_lens[1] < thinker_cache_lens[2], thinker_cache_lens
    assert talker_seen_lens[0] < talker_seen_lens[1] < talker_seen_lens[2], talker_seen_lens
    assert len(talker.history_blocks) == 3

    # 2. Verify Talker live KV-Cache matches FULL-HISTORY RECOMPUTATION from scratch across ALL 3 ticks!
    # Concatenate the recorded embedding channel `[C_0, BOS, Q_0, EOS, C_1, BOS, Q_1, EOS, C_2, BOS, Q_2, EOS]`.
    full_talker_embeds = torch.cat([blk.embedding_channel_embeds for blk in talker.history_blocks], dim=1)
    total_talker_len = int(full_talker_embeds.shape[1])
    assert total_talker_len == talker_seen_lens[-1]

    pos_full = (
        torch.arange(total_talker_len, dtype=torch.long).view(1, 1, total_talker_len).expand(3, 1, total_talker_len)
    )
    with torch.no_grad():
        recomp_out = talker.talker.model(
            inputs_embeds=full_talker_embeds,
            position_ids=pos_full,
            use_cache=False,
        )
        recomp_logits = talker.talker.codec_head(recomp_out.last_hidden_state)[0].float()  # (S_total, V)

    cursor = 0
    max_talker_kv_diff = 0.0
    for t, blk in enumerate(talker.history_blocks):
        c_len = int(blk.conditioning_embeds.shape[1])
        k_frames = int(blk.codes.shape[1])
        # Frame 0..K-1 are predicted from positions `[cursor + c_len, cursor + c_len + K)` (BOS + frames 0..K-2).
        recomp_tick_logits = recomp_logits[cursor + c_len : cursor + c_len + k_frames]
        diff = float((live_talker_step_logits[t] - recomp_tick_logits).abs().max().item())
        max_talker_kv_diff = max(max_talker_kv_diff, diff)
        assert torch.allclose(live_talker_step_logits[t], recomp_tick_logits, atol=1e-5, rtol=1e-5), (
            f"Talker live KV-Cache vs full-history recompute mismatch at tick {t}: max_abs={diff:.3e}"
        )
        # Dual-channel length alignment check (`token_channel_ids` vs `embedding_channel_embeds`).
        assert blk.token_channel_ids.shape[0] == blk.embedding_channel_embeds.shape[1] == c_len + k_frames + 2
        cursor += c_len + k_frames + 2
    print(f"[Tick KV-Cache Parity] Talker 3-tick max_abs={max_talker_kv_diff:.3e}")

    # 3. Verify Thinker live KV-Cache matches FULL-HISTORY RECOMPUTATION from scratch across ALL 3 ticks!
    # Reconstruct the exact sequence of Thinker embeddings that were fed into `llm._past_key_values`
    # (all non-output thinker inputs up to the prefill cursor of tick 2 + tick 2's generated prefix).
    thinker_items = [
        item
        for item in session.ctx["conversation_list"]
        if item.type in ("text", "audio", "image", "video")
        and not (item.role == "assistant" and item.type == "audio")
        and not item.meta.get("_duplex_unprefilled_closing")
    ]
    # Note: the last tick's un-fed closing token is excluded because it has not entered `_past_key_values` yet,
    # whereas ticks 0 and 1's closing tokens WERE fed into `_past_key_values` when ticks 1 and 2 prefilled!
    # Include ticks 0 and 1's closing tokens (they sit before `llm._prefilled_item_count`).
    prefilled_items = [
        item
        for item in session.ctx["conversation_list"][: llm._prefilled_item_count]
        if item.type in ("text", "audio", "image", "video") and not (item.role == "assistant" and item.type == "audio")
    ]
    del thinker_items
    full_thinker_embeds = torch.cat([it.value for it in prefilled_items], dim=0).unsqueeze(0)  # (1, L_cache, D)
    assert full_thinker_embeds.shape[1] == thinker_cache_lens[-1]

    # Compare the final cached hidden state produced by incremental live KV-Cache vs full-history forward!
    full_len = int(full_thinker_embeds.shape[1])
    pos_3d = torch.arange(full_len, dtype=torch.long).view(1, 1, full_len).expand(3, 1, full_len).contiguous()
    with torch.no_grad():
        recomp_thinker = llm.language_model(
            inputs_embeds=full_thinker_embeds,
            attention_mask=torch.ones(1, full_len, dtype=torch.long),
            position_ids=pos_3d,
            use_cache=False,
        ).last_hidden_state  # (1, L_cache, D)

        # Feed one fresh probe embedding into BOTH the live Thinker KV-Cache and full-history forward.
        probe = torch.randn(1, 1, 32)
        live_probe_out = llm.language_model(
            inputs_embeds=probe,
            attention_mask=None,
            position_ids=torch.full((3, 1, 1), float(full_len), dtype=torch.float),
            past_key_values=llm._past_key_values,
            use_cache=True,
        ).last_hidden_state[:, -1, :]

        recomp_with_probe = llm.language_model(
            inputs_embeds=torch.cat([full_thinker_embeds, probe], dim=1),
            attention_mask=torch.ones(1, full_len + 1, dtype=torch.long),
            position_ids=torch.arange(full_len + 1, dtype=torch.long)
            .view(1, 1, full_len + 1)
            .expand(3, 1, full_len + 1),
            use_cache=False,
        ).last_hidden_state[:, -1, :]

    del recomp_thinker
    thinker_kv_diff = float((live_probe_out - recomp_with_probe).abs().max().item())
    print(f"[Tick KV-Cache Parity] Thinker 3-tick max_abs={thinker_kv_diff:.3e}")
    assert torch.allclose(live_probe_out, recomp_with_probe, atol=1e-5, rtol=1e-5), (
        f"Thinker live KV-Cache vs full-history recompute mismatch: max_abs={thinker_kv_diff:.3e}"
    )


def test_tick_driven_barge_in_stop_suppresses_vocode_and_preserves_cache():
    """When Thinker emits `[STOP]` (barge-in), Talker emits `skip_vocode -> tick_yield` and preserves KV-Cache."""
    model, chat_template, audio_pre = _build_toy_tick_model(seed=888)
    te = model.get_module("duplexomni_text_encoder")
    talker = model.get_module("duplexomni_talker")

    # Force specific token sequence per tick:
    # Tick 0: ["hello", <|im_end|>] -> speaks normally (6 frames + waveform)
    # Tick 1: ["[STOP]", <|im_end|>] -> barge-in! skips Talker + Code2Wav (`skip_vocode -> tick_yield`)
    # Tick 2: ["ok", <|im_end|>] -> resumes speaking cleanly over preserved Talker KV-Cache!
    tok = _TickTestTokenizer()
    scripted = iter([tok._VOCAB["hello"], 1, tok._VOCAB["[STOP]"], 1, tok._VOCAB["ok"], 1])
    te._sample_token = lambda hidden_states, **kw: next(scripted)

    session = DuplexTickSession(model, chat_template=chat_template, audio_preprocessor=audio_pre)
    wav = np.zeros(7680, dtype=np.float32)

    out0 = session.step(audio_chunk=wav, audio_sampling_rate=16000, generation_kwargs={"talker_frames_per_tick": 6})
    assert out0.signals is not None and not out0.signals.is_stop
    assert out0.codes is not None and out0.waveform is not None
    seen_after_t0 = talker._seen_tokens
    assert len(talker.history_blocks) == 1

    out1 = session.step(audio_chunk=wav, audio_sampling_rate=16000, generation_kwargs={"talker_frames_per_tick": 6})
    assert out1.signals is not None and out1.signals.is_stop
    assert out1.waveform is None, "Code2Wav must be skipped on [STOP] barge-in tick"
    assert model.generation_graph.is_tick_yielded()
    assert talker._seen_tokens == seen_after_t0, "Talker KV-Cache must stay untouched on [STOP]"
    assert len(talker.history_blocks) == 1

    out2 = session.step(audio_chunk=wav, audio_sampling_rate=16000, generation_kwargs={"talker_frames_per_tick": 6})
    assert out2.signals is not None and not out2.signals.is_stop
    assert out2.codes is not None and out2.waveform is not None
    assert talker._seen_tokens > seen_after_t0
    assert len(talker.history_blocks) == 2


class _MockAsyncSystem2:
    """Mock pluggable asynchronous System-2 reasoner implementing `AsyncSystem2Callback`."""

    def __init__(self) -> None:
        self.events: List[str] = []
        self._pending_thought: Optional[str] = None
        self.active: bool = False

    def on_think(self, ctx: Dict[str, Any], signals: DuplexControlSignals) -> None:
        del ctx, signals
        self.events.append("on_think")
        self.active = True
        self._pending_thought = "The capital of France is Paris."

    def on_wait(self, ctx: Dict[str, Any], signals: DuplexControlSignals) -> None:
        del ctx, signals
        self.events.append("on_wait")
        self.active = False
        self._pending_thought = None

    def poll_thinking(self) -> Optional[str]:
        thought = self._pending_thought
        self._pending_thought = None
        return thought


def test_tick_driven_async_system2_callback_think_wait_and_injection():
    """Verify `[THINK]` triggers System-2, completed `from_s2` injects on next tick, and `[WAIT]` aborts it."""
    model, chat_template, audio_pre = _build_toy_tick_model(seed=999)
    te = model.get_module("duplexomni_text_encoder")
    s2 = _MockAsyncSystem2()
    assert isinstance(s2, AsyncSystem2Callback)

    tok = _TickTestTokenizer()
    # Tick 0 -> emits "[THINK]" -> triggers s2.on_think (queues thought for Tick 1)
    # Tick 1 -> receives injected `from_s2` thought; emits "[WAIT]" -> triggers s2.on_wait
    # Tick 2 -> no pending thought; emits "ok"
    scripted = iter([tok._VOCAB["[THINK]"], 1, tok._VOCAB["[WAIT]"], 1, tok._VOCAB["ok"], 1])
    te._sample_token = lambda hidden_states, **kw: next(scripted)

    # Spy on `_build_tick_items` to confirm exact `async_thinking_chunk` passed into each tick's user prompt.
    injected_s2_history: List[str] = []
    session = DuplexTickSession(
        model,
        chat_template=chat_template,
        audio_preprocessor=audio_pre,
        system2_callback=s2,
    )
    orig_build = session._build_tick_items

    def _spy_build(**kw):
        injected_s2_history.append(kw.get("async_thinking_chunk", ""))
        return orig_build(**kw)

    session._build_tick_items = _spy_build
    wav = np.zeros(7680, dtype=np.float32)

    out0 = session.step(audio_chunk=wav, audio_sampling_rate=16000, generation_kwargs={"talker_frames_per_tick": 6})
    assert out0.signals is not None and out0.signals.is_think
    assert s2.events == ["on_think"]
    assert s2.active is True

    out1 = session.step(audio_chunk=wav, audio_sampling_rate=16000, generation_kwargs={"talker_frames_per_tick": 6})
    assert out1.signals is not None and out1.signals.is_wait
    assert s2.events == ["on_think", "on_wait"]
    assert s2.active is False

    out2 = session.step(audio_chunk=wav, audio_sampling_rate=16000, generation_kwargs={"talker_frames_per_tick": 6})
    assert out2.signals is not None and not out2.signals.is_think and not out2.signals.is_wait

    # Tick 0 had empty `from_s2`; Tick 1 received the completed System-2 thought; Tick 2 was empty again.
    assert injected_s2_history == ["", "The capital of France is Paris.", ""]
    assert DUPLEX_CONTROL_SIGNALS_KEY in session.ctx
