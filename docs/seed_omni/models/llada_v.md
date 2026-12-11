# LLaDA-V-8B (SeedOmni)

End-to-end recipe for training and inferring **LLaDA-V** (LLaDA-8B + SigLIP
vision tower) as a SeedOmni graph model. LLaDA-V splits cleanly into three
modality-owned OmniModules:

```text
llada_v_vision ────────────┐
                           ├─→ llada_v_llm → llada_text_encoder.decode → end
llada_text_encoder.encode ─┘
```

| Module | Holds | Role |
|--------|-------|------|
| `llada_v_vision` | SigLIP vision tower + 2-layer GELU `mm_projector` + `image_newline` + `SiglipImageProcessor` | image → projected visual token embeddings (27×28 = 756 slots per 384px tile) |
| `llada_text_encoder` | `embed_tokens` + `lm_head` + tokenizer (reused verbatim from dense `llada`) | pure-text token ↔ embedding, masked-diffusion CE loss head, denoising generation FSM |
| `llada_v_llm` | bidirectional LLaDA transformer backbone (no embed / no head) | merges `text` and `image` conversation items in order (`inputs_embeds → hidden_states`) |

`model.model_path` and `data.train_path` in the shipped YAML files are
**placeholders**: replace each with an absolute path (or `hdfs://` URL) your job
can read before launching.

Config dir: `configs/seed_omni/Llada_v/llada_v_8b/`

Layout follows [the shared config layout](../usage/training_and_inference.md#1-config-layout).

| File | Role |
|------|------|
| `train/base.yaml` | Launcher: `model`, `data`, `train`, and `infer` blocks. |
| `train/modules_train.yaml` | Per-module training overrides (`llada_v_vision`, `llada_text_encoder`, `llada_v_llm`). |
| `train/graph_train.yaml` | 3-module training DAG (`{llada_v_vision, llada_text_encoder.encode} → llada_v_llm → llada_text_encoder.decode → end`). |
| `infer/base.yaml` | Inference launcher for `tasks/omni/infer_omni.py`. |
| `infer/modules_infer.yaml` | Per-module inference overrides. |
| `infer/graph_infer_gen.yaml` | Two-state multimodal denoising FSM (`prompt_encode` runs `llada_v_vision` once, then `diffuse` loops `llada_text_encoder → llada_v_llm`). |

---

## 1. Checkpoint

LLaDA-V registers an HF layout (`veomni/models/seed_omni/modules/llada_v/hf_layout.py`)
for **both** native upstream checkpoints (`model_type: llava_llada`) and
converted checkpoints (`model_type: llada_v`). Point `model.model_path` directly
at the upstream LLaDA-V checkpoint — no offline conversion is required.

On load, the layout:
- routes `model.vision_tower.*`, `model.mm_projector.*`, and `model.image_newline`
  to `llada_v_vision` (and synthesizes a matching `SiglipImageProcessor` if
  `preprocessor_config.json` is absent);
- routes `model.embed_tokens.*` and `lm_head.*` (plus tokenizer) to `llada_text_encoder`;
- routes `model.layers.*` and `model.norm.*` to `llada_v_llm`.

An optional offline SeedOmni split is also supported via the same layout:

```bash
python scripts/seed_omni/convert_model.py \
  --model_path /abs/path/to/LLaDA-V \
  --output_dir /abs/path/to/LLaDA-V-omni
```

---

## 2. Prepare data

LLaDA-V uses `data.data_type: seedomni` with `data.source_name: sharegpt4v_sft`.
The two modality preprocessors operate independently on `conversation_list`:

- `LladaVVisionPreprocessor` processes only `type == "image"` items into `(3, H, W)`
  tensors and records `_omni_token_len = image_seq_len`.
- `LladaTextEncoderPreprocessor` processes only `type == "text"` items using the
  `llada` chat template and applies masked-diffusion corruption strictly to the
  assistant answer text (image slots are never masked).

> **Note**: Each image is encoded as a single 384px tile (`27 * 28 = 756` visual
> tokens including per-row `image_newline`). Upstream AnyRes multi-tile splitting
> is not enabled in this recipe.

See [Data Format](../usage/data_format.md) for the on-disk row schema.

---

## 3. Train

```bash
bash train.sh tasks/omni/train_omni.py \
  configs/seed_omni/Llada_v/llada_v_8b/train/base.yaml \
  --model.model_path /abs/path/to/LLaDA-V \
  --data.train_path /abs/path/to/train.jsonl
```

Key knobs (override on the CLI):

- `--model.model_path` — native `llava_llada` HF root or split SeedOmni root.
- `--data.train_path` — path to image-text SFT dataset.
- `--train.global_batch_size` / `--train.micro_batch_size` — global vs. per-step micro batch.
- `--model.optimizer.lr` — learning rate (`2.0e-5` by default, with `grad_clip_scope: global`).
- `--train.checkpoint.output_dir` — run root; DCP checkpoints land in `<output_dir>/checkpoints/`.

### Mixed text-only & image-bearing micro-batches

When a micro-batch on a given rank contains zero images, `llada_v_vision` runs a
zero-valued dummy tile forward and passes `_vision_dummy_anchor` to `llada_v_llm`
so FSDP2 collective calls stay symmetric across all data-parallel ranks without
altering forward activations or gradients.

---

## 4. Resume

```bash
bash train.sh tasks/omni/train_omni.py \
  configs/seed_omni/Llada_v/llada_v_8b/train/base.yaml \
  --model.model_path /abs/path/to/LLaDA-V \
  --train.checkpoint.load_path outputs/omni_llada_v_8b/checkpoints/global_step_500
```

---

## 5. Inference

### 5.1 VeOmni runtime (`infer_omni.py`)

`tasks/omni/infer_omni.py` runs the two-state `infer_gen` FSM: `prompt_encode`
runs `llada_v_vision` once to cache visual embeddings on the image items, and
`diffuse` loops `llada_text_encoder → llada_v_llm` until `text_done` fires.

```bash
python tasks/omni/infer_omni.py \
  configs/seed_omni/Llada_v/llada_v_8b/infer/base.yaml \
  --model.model_path /abs/path/to/LLaDA-V \
  --infer.prompt "Describe what is in this image." \
  --infer.images /path/to/image.jpg \
  --infer.generation_kwargs.gen_length 128 \
  --infer.generation_kwargs.diffusion_steps 64 \
  --infer.generation_kwargs.max_new_tokens 128
```

### 5.2 Native eager (`infer_omni_native.py`)

```bash
python tasks/omni/infer_omni_native.py \
  --model_path /abs/path/to/LLaDA-V \
  --infer_type infer_gen \
  --prompt "Describe what is in this image." \
  --image /path/to/image.jpg \
  --max_new_tokens 128
```
