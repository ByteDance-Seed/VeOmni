# LLaDA2.0-Uni-16B (SeedOmni)

End-to-end recipe for training and inferring **LLaDA2.0-Uni-16B** — a unified
understanding + generation multimodal masked-diffusion MoE model — as a
SeedOmni graph model. LLaDA2.0-Uni splits into four OmniModules (three active in
training, plus the frozen VQ-to-pixel flow-matching decoder for image
generation):

```text
Training DAG:
  llada2_uni_image_tokenizer ──→ llada2_uni_text_encoder.encode ──→ llada2_uni_llm ──→ llada2_uni_text_encoder.decode ──→ end

Generation FSMs (infer_t2i / infer_t2i_thinking / infer_edit):
  ... → llada2_uni_text_encoder ↔ llada2_uni_llm → llada2_uni_decoder → end
```

| Module | Holds | Role |
|--------|-------|------|
| `llada2_uni_image_tokenizer` | ViT + SigVQ quantizer + `LladaUniImageProcessor` | image pixels → discrete VQ image tokens (frozen during SFT; supports offline token caching) |
| `llada2_uni_text_encoder` | `embed_tokens` + `lm_head` + tokenizer | unified text + image-VQ token ↔ embedding, block-diffusion CE loss head, I2T / T2I / thinking / edit generation FSM driver |
| `llada2_uni_llm` | 20-layer hybrid dense + sparse MoE bidirectional backbone (no embed / no head) | `inputs_embeds → hidden_states` with block-causal / bidirectional attention masks & EP sharding |
| `llada2_uni_decoder` | SigVQ codebook + ZImageTransformer2DModel flow-matching decoder | discrete VQ tokens → RGB images (inference only, loaded from companion decoder checkpoint) |

`model.model_path` and the `sources` entries in `data.yaml` are **placeholders**:
replace each with an absolute path (or `hdfs://` URL) your job can read before
launching.

Config dir: `configs/seed_omni/Llada2_uni/`

| File | Role |
|------|------|
| `data.yaml` | Weighted multisource understanding + generation data mix. |
| `llada2_uni_16b/train/base.yaml` | Training + inference launcher (`model`, `data`, `train`, `infer`). |
| `llada2_uni_16b/train/modules_train.yaml` | Per-module training overrides (`image_tokenizer` frozen, `text_encoder`, `llm`). |
| `llada2_uni_16b/train/graph_train.yaml` | Training DAG (`image_tokenizer → text_encoder.encode → llm → text_encoder.decode → end`). |
| `llada2_uni_16b/infer/graph_infer_und.yaml` | Image-understanding (I2T) generation FSM (`infer_type: infer_und`). |
| `llada2_uni_16b/infer/graph_infer_t2i.yaml` | Text-to-image (T2I) generation FSM (`infer_type: infer_t2i`). |
| `llada2_uni_16b/infer/graph_infer_t2i_thinking.yaml` | Reasoning + text-to-image generation FSM (`infer_type: infer_t2i_thinking`). |
| `llada2_uni_16b/infer/graph_infer_edit.yaml` | Image-editing generation FSM (`infer_type: infer_edit`). |
| `llada2_uni_16b/infer/modules_infer_{eager,fsdp}.yaml` | Single-process eager or distributed FSDP2 inference module overrides. |
| `llada2_uni_16b/offline_cache/graph_train.yaml` | Offline image-token caching graph (precomputes VQ tokens once). |
| `llada2_uni_16b/with_cache/graph_train.yaml` | Training DAG consuming precomputed VQ token cache. |

---

## 1. Checkpoint

First convert the raw upstream LLaDA2.0-Uni checkpoint into the VeOmni key
schema (fusing experts and normalizing vision/VQ prefixes):

```bash
python scripts/convert_llada2uni_to_veomni.py \
  --raw-dir /abs/path/to/LLaDA2.0-Uni \
  --out-dir /abs/path/to/LLaDA2.0-Uni-veomni
```

LLaDA2.0-Uni registers an HF layout (`veomni/models/seed_omni/modules/llada2_uni/hf_layout.py`),
so `model.model_path` can point directly at `LLaDA2.0-Uni-veomni`, or at an
offline split created with:

```bash
python scripts/seed_omni/convert_model.py \
  --model_path /abs/path/to/LLaDA2.0-Uni-veomni \
  --output_dir /abs/path/to/LLaDA2.0-Uni-omni
```

For T2I / editing inference, also set `llada2_uni_decoder.model_path` in the
inference module YAML to the companion decoder checkpoint directory.

---

## 2. Prepare data

`configs/seed_omni/Llada2_uni/data.yaml` defines a weighted multisource dataset
mix (`multisource_datasets_type: veomni_weighted_multisource`). Replace every
`sources` entry with a readable local path or `hdfs://` URL before launching.

`LladaUniImageTokenizerPreprocessor` resizes images and snaps spatial patch
grids to even dimensions (`grid[1] % 2 == 0 and grid[2] % 2 == 0`) so 2×2
spatial merging inside `llada2_uni_image_tokenizer` always aligns cleanly.

See [Data Format](../usage/data_format.md) for the on-disk row schema.

---

## 3. Train

```bash
bash train.sh tasks/omni/train_omni.py \
  configs/seed_omni/Llada2_uni/llada2_uni_16b/train/base.yaml \
  --model.model_path /abs/path/to/LLaDA2.0-Uni-veomni
```

Key knobs (override on the CLI):

- `--model.model_path` — VeOmni-converted or split SeedOmni checkpoint root.
- `--model.ops_implementation.moe_implementation` — MoE kernel backend (`fused_triton`, `fused_npu`, or `eager`).
- `--model.accelerator.ep_size` — Expert Parallel degree for `llada2_uni_llm`.
- `--data.max_seq_len` — maximum sequence length (`4096` by default).
- `--train.global_batch_size` / `--train.micro_batch_size` — global vs. per-step micro batch.
- `--train.checkpoint.output_dir` — run root (`outputs/llada2_uni_16b_omni_sft` by default).

### Offline image-token caching (optional)

Because `llada2_uni_image_tokenizer` is frozen during SFT, you can precompute
discrete VQ image tokens once using `offline_cache/graph_train.yaml` and train
directly from the cached tokens with `with_cache/graph_train.yaml` (see
[Offline Encoding](../mixins/offline_encoding.md)).

---

## 4. Resume

```bash
bash train.sh tasks/omni/train_omni.py \
  configs/seed_omni/Llada2_uni/llada2_uni_16b/train/base.yaml \
  --model.model_path /abs/path/to/LLaDA2.0-Uni-veomni \
  --train.checkpoint.load_path outputs/llada2_uni_16b_omni_sft/checkpoints/global_step_500
```

---

## 5. Inference

LLaDA2.0-Uni ships four generation FSMs selectable via `--model.model_config.infer_type`:

| `infer_type` | Task | Graph |
|---|---|---|
| `infer_und` | Image understanding (I2T) | `infer/graph_infer_und.yaml` |
| `infer_t2i` | Text-to-image generation | `infer/graph_infer_t2i.yaml` |
| `infer_t2i_thinking` | Chain-of-thought reasoning + T2I | `infer/graph_infer_t2i_thinking.yaml` |
| `infer_edit` | Instruction-guided image editing | `infer/graph_infer_edit.yaml` |

### Image understanding (I2T)

```bash
python tasks/omni/infer_omni.py \
  configs/seed_omni/Llada2_uni/llada2_uni_16b/train/base.yaml \
  --model.model_path /abs/path/to/LLaDA2.0-Uni-veomni \
  --model.model_config.modules configs/seed_omni/Llada2_uni/llada2_uni_16b/infer/modules_infer_eager.yaml \
  --model.model_config.infer_type infer_und \
  --infer.prompt "Describe this image in detail." \
  --infer.images /path/to/image.jpg
```

### Text-to-image (T2I)

```bash
python tasks/omni/infer_omni.py \
  configs/seed_omni/Llada2_uni/llada2_uni_16b/train/base.yaml \
  --model.model_path /abs/path/to/LLaDA2.0-Uni-veomni \
  --model.model_config.modules configs/seed_omni/Llada2_uni/llada2_uni_16b/infer/modules_infer_eager.yaml \
  --model.model_config.infer_type infer_t2i \
  --infer.prompt "A watercolor painting of a mountain lake at sunrise."
```

> **Note**: Keep `--infer.generation_kwargs.max_new_tokens 8192` for T2I and
> thinking runs — in SeedOmni FSMs, `max_new_tokens` bounds the total number of
> states visited (a 1024×1024 T2I grid visits ~1040 unmasking states, and
> thinking runs add text steps beforehand).
