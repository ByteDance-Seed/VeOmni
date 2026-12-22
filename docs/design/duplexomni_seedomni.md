# DuplexOmni Support in VeOmni (`SeedOmni` Architecture) — Design Document

## 1. Overview & Motivation

**DuplexOmni** ([arXiv:2606.09186](https://arxiv.org/abs/2606.09186), [MuyeHuang/DuplexOmni](https://github.com/muyehuang/duplexomni)) evolves the turn-based **Qwen3-Omni-30B-A3B** Thinker–Talker architecture into a **480 ms Time-Division Multiplexed (TDM) full-duplex multimodal model** capable of simultaneous listening, speaking, barge-in interruption, and asynchronous System-2 reasoning injection.

This document specifies how DuplexOmni is implemented inside VeOmni's `SeedOmni` composable graph runtime while:

1. **Preserving 100% backward compatibility** with existing turn-based `qwen3omni` modules, configs, and all tests in `tests/seed_omni/`.
2. **Extracting model-agnostic full-duplex primitives** into `SeedOmni` (time-sliced data representation, Tick-Driven `GenerationGraph` pause/resume lifecycle, pluggable System-2 callback interface) so future full-duplex models (e.g., MiniCPM-o 4.5) can reuse them directly.
3. **Matching upstream `MuyeHuang/DuplexOmni` mathematically** on Thinker CE, Talker AR CE, MTP residual CE, dual-channel Talker history, and streaming inference boundaries.

---

## 2. Exact Diff: VeOmni `qwen3omni` vs. Upstream `DuplexOmni`

Every item below was verified directly against `MuyeHuang/DuplexOmni` (`config.json`, `added_tokens.json`, `model.safetensors.index.json`, `data_pipeline/`, `training_framework/qwen3_omni_training/swift/megatron/model/mm_gpt/qwen3_omni_e2e.py`, and `inference_framework/realtime_serving/`).

| Dimension | VeOmni `qwen3omni` (Turn-Based Baseline) | Upstream `DuplexOmni` (480 ms Full-Duplex) |
|---|---|---|
| **HF Weights & Config** | `Qwen3OmniMoeForConditionalGeneration` (28,010 keys: `thinker.*`, `talker.*`, `code2wav.*`; `model_type="qwen3_omni_moe"`). | **Identical weight shapes & key schema** (28,010 keys, `vocab_size=152064`). Supports both pre-5.23 (`thinker.model.*`) and 5.23+ (`thinker.model.language_model.*`) spellings. |
| **Special Control Vocabulary** | Standard Qwen3-Omni ChatML + media markers (`<\|im_start\|>`, `<\|im_end\|>`, `<\|audio_start\|>`, `<\|audio_pad\|>`, `<\|audio_end\|>`, `<tts_pad>`, `<tts_text_bos>`, `<tts_text_eod>`). | **Zero new vocab tokens added** (`new_special_tokens: []`). Duplex control signals (`[THINK]`, `[WAIT]`, `[STOP]`, `[CUT]`, `[PENDNS]`/`[PENDXS]`, `^`, `「...」`/`【...】`) are ordinary tokenized text strings inside structured dict-formatted turns (`{'audio_input': '<audio>', 'from_s2': '...'}` / `{'tts_control': '...', 'system2_control': '...', 'asr': '...', 'tts': '...'}`). |
| **Time-Sliced Data Schema** | Whole-utterance audio clips (`voice_assistant*`), 1 assistant audio turn per sample. | `train_e2e_codec_*.parquet`: multi-turn 480 ms slices. `messages` alternates `user` (480 ms audio slice + optional video frame every 4 slices + optional `from_s2`) and `assistant` (control + ASR + TTS dict). `audios` holds 480 ms user clips (after self-audio stripping). `codec` holds a serialized dict `{codes: [16, T], turn_boundaries: [N+1], assistant_turn_indices: [N]}` with **6 Mimi frames (6 × 80 ms = 480 ms) per supervised assistant turn**. |
| **Audio Encoder Causality** | Full-clip mel extraction per audio item. | Each 480 ms user audio slice is a **distinct `ConversationItem(type="audio", role="user")`** encoded independently by the audio tower, guaranteeing strict slice-level causality (slice $t$ never attends to slice $t' > t$). |
| **Barge-In / `[CUT]` & Loss Mask** | Standard ChatML assistant-only supervision (`labels = -100` on user/system). | On `[CUT]` physical interruption slices, upstream truncates Agent PCM at `cut_time` (dropping un-uttered ghost text from audio while emitting `tts_control: "[STOP]"`). Our data transform preserves exact assistant-only Thinker supervision AND supports explicit per-turn/ghost-text loss masking (`loss_mask` / `mask_ghost_text`) matching upstream rules. |
| **Thinker → Talker Hidden Source** | **Interior layer**: `all_hidden_states[accept_hidden_layer]` (layer 24) used only on multimodal user positions; assistant positions use only `text_projection(embed)`. | **Final post-RMSNorm top hidden state** (`outputs.last_hidden_state` / `sample_hidden_states`) PLUS input embeddings (`thinker_embed`). |
| **Talker Input Construction** | Full conversation (system + user + assistant), 6-token codec prefix (`codec_nothink`, `think_bos`, `think_eos`, `speaker_id`, `codec_pad`, `codec_bos`), `trailing_text_hidden` + `tts_pad_embed` added onto every codec frame. | **Assistant-only interleaved cross-slice sequence** (NO user spans, NO 6-token prefix, NO `trailing_text_hidden`/`tts_pad_embed`). For each supervised assistant turn $i$ covering `[start_i, end_i)`:<br>1. **Conditioning scaffold** $C_i$ over `[start_i, end_i - 1)` (omits final token to match streaming decode boundary):<br>   $C_i = \text{text\_projection}(E_i) + \text{hidden\_projection}(H_i)$<br>2. **Codec span** for $Q_i \in \mathbb{Z}^{16 \times 6}$:<br>   `[emb(codec_BOS), sum_codec_embeds(Q_i), emb(codec_EOS)]` (length 8)<br>3. Concatenated across turns $i = 0 \dots N-1$.<br>4. Labels per turn: `[-100 * len(C_i), -100 (BOS), Q_i[0, 0..5], codec_EOS]`. |
| **Talker Position Encoding** | 3D multimodal TMRoPE computed from `talker_input_ids` + media metadata. | **1D sequential RoPE**: `arange(seq_len)` broadcast to `(3, B, seq_len)` (M-RoPE axis markers stripped). |
| **MTP (Code Predictor) Loss** | Single causal pass over `[hidden, emb0(c0), emb1(c1), ..., emb_{G-2}(c_{G-2})]`, `lm_head[g-1]` scores `c_g`. | Identical math to single causal pass over `[hidden, layer0_embed, prev_embed_0..13]` at the **6 predicting positions** per turn (`hidden_start = seq_cursor + len(C_i)`, covering `[BOS, Q_sum[0..4]]` which predicted `layer0[0..5]`), normalized by `num_mtp_layers = 15` (and token-mean reduced across DP/SP ranks). |
| **Codec Target Acquisition** | Online Mimi encoding of raw assistant waveforms in `qwen3omni_codec.encode`. | **Offline precomputed Mimi RVQ pass-through** (`codec` payload on carrier) to avoid re-running Mimi during training, with automatic **online Mimi encoding fallback** when only raw assistant waveforms are supplied. |
| **Inference Execution** | Single-shot turn-based FSM (`prompt_encode → text_ar → talker_bridge → talker_ar → vocode → done`), `reset()` between requests. | **Tick-Driven (480 ms) loop** (`tick_encode → text_ar → talker_bridge → talker_ar → vocode → tick_yield`) keeping **live incremental KV-Caches** on both Thinker and Talker across ticks, dual-channel (token + embedding) Talker history, `[STOP]` vocode suppression, and pluggable **async System-2 callback** (`[THINK]` / `[WAIT]` / `from_s2` injection). |

---

## 3. Architecture & Reusable `SeedOmni` Abstractions

### 3.1 Reusable Full-Duplex Primitives (Model-Agnostic, for DuplexOmni + MiniCPM-o 4.5+)

1. **Time-Sliced TDM Data Representation** (`veomni/data/seed_omni/utils/duplex_time_slice.py` & `veomni/data/seed_omni/preprocess/duplex_time_slice.py`):
   - `DuplexSlice` / `DuplexControlSignals` dataclasses and parser for structured 480 ms turns (`audio_input`, optional `video_frame`, `from_s2`, `tts_control`, `system2_control`, `asr`, `tts`, `cut_ghost_text`).
   - Parquet/dict preprocessor registered as `duplexomni_time_slice` in `SEED_OMNI_PREPROCESSOR_REGISTRY`:
     - Handles both stripped (`audios[::2]`, user-only) and unstripped (`[user_0, self_0, ...]`, discarding warm-up `audios[1]`) parquet rows.
     - Attaches each user 480 ms audio chunk as its own `ConversationItem(type="audio", role="user", meta={"slice_idx": t, "slice_ms": 480})` so the audio encoder runs strictly per-slice causally.
     - Attaches optional video frames (e.g., every 4 slices) as `ConversationItem(type="image", role="user", meta={_IMG_TAG_KEY: "und", "slice_idx": t})`.
     - Attaches precomputed RVQ codec targets as a lightweight metadata carrier (`DUPLEX_PRECOMPUTED_CODEC_KEY`) on the sample (never treated as Thinker input via `is_thinker_input`), OR attaches raw assistant waveforms when precomputed codes are absent for online Mimi encoding fallback.
     - Supports configurable Thinker loss masking for control tokens and `[CUT]` ghost-text spans (strictly adhering to upstream default while exposing explicit ghost-text span masking).

2. **Tick-Driven `GenerationGraph` & `OmniModel.step_tick` Extension** (`veomni/models/seed_omni/graphs/generation_graph.py` & `veomni/models/seed_omni/modeling_omni.py`):
   - Add a second reserved built-in sentinel state `TICK_YIELD_STATE_NAME = "tick_yield"` alongside `DONE_STATE_NAME = "done"`, plus optional YAML key `tick_entry: <state_name>` (defaults to `initial`).
   - Fully backward-compatible: existing FSM YAMLs never reference `tick_yield` and behave identically.
   - New methods on `GenerationGraph`:
     - `is_tick_yielded() -> bool`
     - `is_stopped() -> bool` (`is_done() or is_tick_yielded()`)
     - `resume_tick() -> None` (transitions from `tick_yield` → `tick_entry` without touching module global state / KV-caches).
   - New method on `OmniModel` (pure modeling, **zero** VeOmni runtime imports):
     - `step_tick(ctx, tick_input=None, generation_kwargs=None, *, system2_callback=None, node_runner=None, profiler=None) -> list[dict[str, Any]]`:
       1. Resumes the FSM if yielded from a prior tick (preserving all live Thinker & Talker KV-Caches).
       2. Injects `tick_input` (`audio_chunk`, `video_frame`, `async_thinking_chunk` / pending System-2 results) into `ctx`.
       3. Runs the FSM until `tick_yield` or `done`.
       4. Parses emitted control signals (`[THINK]`, `[WAIT]`, `[STOP]`) and dispatches to the pluggable `AsyncSystem2Callback` interface (`on_think`, `on_wait`, `poll_result`), queuing any completed System-2 thinking fragment for injection on the next tick.

3. **Pure-Modeling Carrier Protocol** (`veomni/models/seed_omni/modules/duplexomni/carrier.py`):
   - Reuses `qwen3omni/carrier.py` (`is_thinker_input`, `scatter_hidden_states`, `thinker_inputs`, `PromptSegment`, `TALKER_CODES_KEY`).
   - Adds duplex carrier keys:
     - `DUPLEX_CODEC_TARGETS_KEY = "duplexomni_codec_targets"` — `{codes: LongTensor[G, T], turn_boundaries: LongTensor[N+1], assistant_turn_indices: LongTensor[N], assistant_total_count: int}`
     - `DUPLEX_TICK_INPUT_KEY = "duplexomni_tick_input"` — per-tick `(audio_chunk, video_frame, from_s2)` payload
     - `DUPLEX_CONTROL_SIGNALS_KEY = "duplexomni_control_signals"` — parsed `{tts_control, system2_control, asr, tts}` for the current tick.

---

### 3.2 `duplexomni` Module Breakdown & Reuse Map

All model-specific code lives under `veomni/models/seed_omni/modules/duplexomni/` and is lazily registered in `OMNI_CONFIG_REGISTRY`, `OMNI_MODEL_REGISTRY`, and `OMNI_PROCESSOR_REGISTRY`:

| Module (`model_type`) | Reused from `qwen3omni` | DuplexOmni Extension / New Capability |
|---|---|---|
| `duplexomni_audio` | Subclasses `Qwen3OmniAudioEncoder` / `Config` / `Preprocessor` | Per-slice causal encoding (each 480 ms slice encoded independently with zero cross-slice lookahead); incremental single-slice `generate()` for tick-driven inference (encodes only newly appended audio slices while leaving previously encoded history untouched). |
| `duplexomni_vision` | Subclasses `Qwen3OmniVisionEncoder` / `Config` / `Preprocessor` | Incremental single-frame `generate()` for tick-driven video slices (encodes only newly appended visual items). |
| `duplexomni_text_encoder` | Subclasses `Qwen3OmniTextEncoder` / `Config` / `Preprocessor` | Supports duplex time-sliced conversations without forcing Qwen3-Omni's speech-persona system prompt (`add_speech_system_prompt=False` by default); preserves exact `assistant_total_count` metadata; incremental multi-tick prompt tokenization & embedding (`_encode_incremental_tick`) that appends only the new tick's ChatML user turn + `<\|im_start\|>assistant\n` without re-encoding history; extracts structured control signals (`[THINK]`, `[WAIT]`, `[STOP]`) on `text_done`. |
| `duplexomni_llm` | Subclasses `Qwen3OmniLlm` / `Config` | `use_top_hidden: bool = True` — captures **`(inputs_embeds.detach(), last_hidden_state.detach())`** (post-RMSNorm top hidden state, matching upstream `qwen3_omni_e2e.py` and vLLM `sample_hidden_states`) while keeping full Ulysses SP / `skip_sp_gather_between_modules` / FSDP2 / MoE EP compatibility. Incremental multi-tick `generate()` prefills ONLY the new tick's items into the **persistent live KV-Cache** (`self._past_key_values`), accumulates training-aligned `(thinker_embed, thinker_top_hidden)` for the current assistant slice (`text_embeds[:-1]` paired with `reply_hidden[1:]`, omitting final token), and flushes only the current slice to the Talker. |
| `duplexomni_talker` | Reuses `Qwen3OmniMoeTalkerForConditionalGeneration`, FSDP2/MoE EP `ParallelPlan`, checkpoint tensor converter | **Training**: Assistant-only interleaved cross-slice forward `[C_i, emb(BOS), sum_codec_embeds(Q_i), emb(EOS)]` with 1D sequential RoPE, `assistant_shift` truncation alignment, `max_seq_len` earliest-turn eviction, causal AR CE loss (`ar_loss`), and single-pass exact MTP residual CE loss (`mtp_loss`) across all 15 residual layers (`w_ar * ar_loss + w_mtp * mtp_loss`, token-mean reduced across `dp_sp`).<br>**Inference**: Persistent **live KV-Cache** across ticks + dual-channel (`token_channel`, `embedding_channel`) `HistoryBlock` state. Each tick appends `[C_t, emb(BOS)]` incrementally into the live Talker KV-Cache, generates 6 frames (layer-0 AR + 15-layer MTP), updates the KV-Cache with the generated frames + `emb(EOS)`, and skips audio emission (`skip_vocode`) when `tts_control == "[STOP]"`. |
| `duplexomni_codec` | Subclasses `Qwen3OmniCodec` / `Config` / `Preprocessor` | **Training**: Zero-cost pass-through when `DUPLEX_PRECOMPUTED_CODEC_KEY` is present on the sample (allowing `allow_missing_mimi_encoder=True` so training doesn't require Mimi weights); transparent fallback to online `kyutai/mimi` encoding when raw assistant waveforms are given.<br>**Inference**: Streaming 6-frame (480 ms) `decode_codes` via `Qwen3OmniMoeCode2Wav.chunked_decode`. |

---

### 3.3 Checkpoint Layout & Bidirectional Conversion (`hf_layout.py` & `convert_model.py`)

- **Registry key**: Registered under `OMNI_HF_LAYOUT_REGISTRY["duplexomni"]` and `OMNI_CONVERT_REGISTRY["duplexomni"]` — leaves `qwen3_omni_moe` 100% untouched.
- **Weight mapping**: Identical longest-prefix routing to `QWEN3OMNI_HF_LAYOUT` (supporting both 5.23+ `thinker.model.language_model.*` and pre-5.23 `thinker.model.*` spellings), mapping into `duplexomni_{audio,vision,text_encoder,llm,talker,codec}`.
- **Bidirectional lossless round-trip**:
  - `convert_duplexomni_checkpoint(model_path, mimi_path=None, ...)`: HF → Split SeedOmni checkpoint (streams shards, fuses MoE experts for `duplexomni_llm` and `duplexomni_talker`, optional Mimi encoder).
  - `export_duplexomni_to_hf(split_dir, output_dir, ...)`: Split SeedOmni checkpoint → HF `Qwen3OmniMoeForConditionalGeneration` checkpoint (unfuses MoE experts back to per-expert tensors, routes every parameter via `DUPLEXOMNI_HF_LAYOUT.source_key(...)`, writes valid `config.json` + `model.safetensors`).

---

### 3.4 Training & Inference Graph Configurations (`configs/seed_omni/DuplexOmni/`)

1. `train/thinker/` — Thinker-only CE (`duplexomni_audio`, `duplexomni_vision`, `duplexomni_text_encoder.{encode,decode}`, `duplexomni_llm`; Talker & Codec absent).
2. `train/talker/` — Frozen Thinker + trainable Talker MoE & MTP (`w_ar * ar_loss + w_mtp * mtp_loss`, `duplexomni_text_encoder.decode` absent, aligning with upstream's 1:1 alternating Thinker/Talker training recipe).
3. `train/joint/` — Single-backward joint training of Thinker CE + Talker AR + MTP (`_thinker_traces` detached so Talker gradients do not retain Thinker activations).
4. `infer/duplex_tick/` — Tick-Driven 480 ms streaming FSM (`tick_encode → text_ar → talker_bridge → talker_ar → vocode → tick_yield`) with `tick_entry: tick_encode`.

---

## 4. VeOmni Engineering Invariants Checklist

- [x] **Pure modeling isolation**: `veomni/models/seed_omni/modeling_omni.py` imports zero VeOmni runtime modules (`accelerator`, `distributed`, `omni_model_runtime`, `omni_module_runtime`, `trainer`), satisfying `tests/seed_omni/model/test_graph.py`.
- [x] **Parallelism & precision**: Every module defines `_no_split_modules`, `supports_gradient_checkpointing`, `get_parallel_plan()` (MoE EP for both `duplexomni_llm` and `duplexomni_talker`), Ulysses SP support, LoRA compatibility, and token-mean reduced single `_loss` protocol.
- [x] **Zero hardcoded large weight paths**: All tests use tiny Toy Configs runnable on CPU / single GPU / 2-GPU in seconds.

---

## 5. Phased Verification Plan

- **Phase 2**: Unit tests for HF ↔ Split round-trip (`test_duplexomni_hf_layout.py`), time-sliced data & parquet transform (`test_duplexomni_data.py`), and module forward/backward & cross-slice prefix alignment (`test_duplexomni_modules.py`).
- **Phase 3**: Numerical alignment (`test_duplexomni_accel_align.py`):
  1. Exact Thinker logits/CE, Talker logits/AR CE, MTP logits/CE, and total Loss parity against upstream `Qwen3OmniE2EModel` reference math on identical Toy weights + real-format time-sliced samples.
  2. Eager single-device vs FSDP2 (+Ulysses SP / EP) loss & gradient parity.
- **Phase 4**: Multi-tick full-duplex inference end-to-end test (`test_duplexomni_tick_infer.py`) verifying cross-tick live KV-Cache numerical equivalence vs full recomputation, `[STOP]`/`[CUT]` interruption handling, and async System-2 `[THINK]`/`[WAIT]`/`from_s2` callback injection — followed by full regression `pytest tests/seed_omni/`.
