# LLaDA-8B-Instruct (SeedOmni)

End-to-end recipe for training and inferring **LLaDA-8B-Instruct** as a
SeedOmni graph model. LLaDA is a masked-diffusion language model (MDM) split
into two OmniModules wired as a masked-diffusion training DAG:

```text
llada_text_encoder.encode → llada_llm → llada_text_encoder.decode → end
```

| Module | Holds | Role |
|--------|-------|------|
| `llada_text_encoder` | `embed_tokens` (+ `lm_head` if untied) + tokenizer + CPU mask-diffusion preprocessor | token ↔ embedding, per-sample `1/(t·N)` masked-diffusion CE loss head, denoising generation FSM |
| `llada_llm` | bidirectional LLaDA transformer backbone (no embed / no head) | `inputs_embeds → hidden_states` with bidirectional packed attention |

`model.model_path` and `data.train_path` in the shipped YAML files are
**placeholders**: replace each with an absolute path (or `hdfs://` URL) your job
can read before launching.

Config dir: `configs/seed_omni/Llada/llada_8b/`

Layout follows [the shared config layout](../usage/training_and_inference.md#1-config-layout).

| File | Role |
|------|------|
| `train/base.yaml` | Launcher: `model` (incl. `model.accelerator`), `data`, `train`, and `infer` blocks. |
| `train/modules_train.yaml` | Per-module training overrides (`llada_text_encoder`, `llada_llm`). |
| `train/graph_train.yaml` | Training DAG (`llada_text_encoder.encode → llada_llm → llada_text_encoder.decode → end`). |
| `infer/base.yaml` | Inference launcher for `tasks/omni/infer_omni.py`. |
| `infer/modules_infer.yaml` | Per-module inference overrides. |
| `infer/graph_infer_gen.yaml` | Iterative low-confidence remasking generation FSM (`diffuse` loop terminating on `text_done`). |

---

## 1. Checkpoint

You can point `model.model_path` directly at a raw upstream `LLaDA-8B`
checkpoint: the family's HF layout (`veomni/models/seed_omni/modules/llada/hf_layout.py`)
normalizes upstream OLMo config fields and weight keys (`transformer.blocks.*`)
in-memory at load time — RoPE and RMSNorm match Llama exactly, so it is a pure
key mapping with no permutation or value transform.

If you prefer an offline split into per-module subdirectories, run:

```bash
python scripts/seed_omni/convert_model.py \
  --model_path /abs/path/to/LLaDA-8B-Instruct \
  --output_dir /abs/path/to/LLaDA-8B-Instruct-omni
```

The same layout inspects `num_experts` to detect the sparse variant, so
`LLaDA-MoE` uses the identical workflow. `--output_dir` splits into
`llada_text_encoder` (`embed_tokens` + `lm_head` + tokenizer) and `llada_llm`
(decoder layers + final norm).

---

## 2. Prepare data

LLaDA uses `data.data_type: seedomni` with a text conversation source (default
`data.source_name: tulu-3-sft-mixture`). During CPU preprocessing,
`LladaTextEncoderPreprocessor` applies the `llada` chat template, samples a
per-example masking probability \(t \sim \mathcal{U}(\text{mask\_eps}, 1)\),
replaces masked answer tokens with `mask_token_id`, and attaches per-token
`loss_weight = 1 / (t * N)` where \(N\) is the answer token count.

See [Data Format](../usage/data_format.md) for the on-disk row schema.

---

## 3. Train

```bash
bash train.sh tasks/omni/train_omni.py \
  configs/seed_omni/Llada/llada_8b/train/base.yaml \
  --model.model_path /abs/path/to/LLaDA-8B-Instruct-veomni \
  --data.train_path /abs/path/to/train.jsonl
```

Key knobs (override on the CLI):

- `--model.model_path` — converted HF checkpoint or split SeedOmni root.
- `--data.train_path` — path to training dataset.
- `--data.max_seq_len` — maximum sequence length (`2048` by default).
- `--train.global_batch_size` / `--train.micro_batch_size` — global vs. per-step micro batch.
- `--model.optimizer.lr` — learning rate (`2.5e-5` by default).
- `--train.checkpoint.output_dir` — run root; DCP checkpoints land in `<output_dir>/checkpoints/`.
- `--train.wandb.enable false` — disable wandb for quick smoke runs.

### Objective & packing notes

- `llada_text_encoder.encode_pre` packs samples in a micro-batch into a single
  varlen row (`cu_seq_lens_q` / `cu_seq_lens_k`) so bidirectional attention never
  leaks across packed samples.
- `llada_text_encoder.decode_post` normalizes the summed masked-diffusion loss
  per micro-batch by the micro-batch supervised sample count (`_loss_tokens = num_samples`), counting
  samples that drew zero masks so the estimator stays unbiased.
- `llada_text_encoder` currently requires `ulysses_size: 1`.

---

## 4. Resume

Each save writes per-module DCP shards plus per-rank trainer state under
`<output_dir>/checkpoints/global_step_N/`. Resume by pointing `load_path` at
that directory:

```bash
bash train.sh tasks/omni/train_omni.py \
  configs/seed_omni/Llada/llada_8b/train/base.yaml \
  --model.model_path /abs/path/to/LLaDA-8B-Instruct-veomni \
  --train.checkpoint.load_path outputs/omni_llada8b/checkpoints/global_step_500
```

---

## 5. Inference

### 5.1 VeOmni runtime (`infer_omni.py`)

`tasks/omni/infer_omni.py` runs the `infer_gen` denoising FSM:
`llada_text_encoder` initializes a masked answer span of length `gen_length` and
iteratively commits the highest-confidence positions over `diffusion_steps`
passes through `llada_llm`, stopping early once an EOS token has no remaining
masks before it.

```bash
python tasks/omni/infer_omni.py \
  configs/seed_omni/Llada/llada_8b/infer/base.yaml \
  --model.model_path /abs/path/to/LLaDA-8B-Instruct-veomni \
  --infer.prompt "Explain masked diffusion language models in one paragraph." \
  --infer.generation_kwargs.gen_length 128 \
  --infer.generation_kwargs.diffusion_steps 64 \
  --infer.generation_kwargs.max_new_tokens 128
```

### 5.2 Native eager (`infer_omni_native.py`)

```bash
python tasks/omni/infer_omni_native.py \
  --model_path /abs/path/to/LLaDA-8B-Instruct-veomni \
  --infer_type infer_gen \
  --prompt "Explain masked diffusion language models in one paragraph." \
  --max_new_tokens 128
```
