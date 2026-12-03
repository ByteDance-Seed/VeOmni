# LLaDA-MoE-7B-A1B-Instruct (SeedOmni)

End-to-end recipe for training and inferring **LLaDA-MoE-7B-A1B-Instruct** as a
SeedOmni graph model. LLaDA-MoE pairs the shared `llada_text_encoder` module
from dense LLaDA with a sparse MoE bidirectional backbone (`llada_moe_llm`):

```text
llada_text_encoder.encode → llada_moe_llm → llada_text_encoder.decode → end
```

| Module | Holds | Role |
|--------|-------|------|
| `llada_text_encoder` | `embed_tokens` (+ `lm_head` if untied) + tokenizer + CPU mask-diffusion preprocessor | token ↔ embedding, per-sample `1/(t·N)` masked-diffusion CE loss head + router aux-loss merge, denoising FSM |
| `llada_moe_llm` | bidirectional sparse MoE backbone with fused `gate_up_proj` / `down_proj` experts (no embed / no head) | `inputs_embeds → hidden_states` + `aux_loss`, Expert Parallel (`ep_size`) sharding |

`model.model_path` and `data.train_path` in the shipped YAML files are
**placeholders**: replace each with an absolute path (or `hdfs://` URL) your job
can read before launching.

Config dir: `configs/seed_omni/Llada_moe/llada_moe_7b/`

Layout follows [the shared config layout](../usage/training_and_inference.md#1-config-layout).

| File | Role |
|------|------|
| `train/base.yaml` | Launcher: `model` (incl. `model.accelerator` with `ep_size`), `data`, `train`, and `infer` blocks. |
| `train/modules_train.yaml` | Per-module training overrides (`llada_text_encoder`, `llada_moe_llm`). |
| `train/graph_train.yaml` | Training DAG (`llada_text_encoder.encode → llada_moe_llm → llada_text_encoder.decode → end`). |
| `infer/base.yaml` | Inference launcher for `tasks/omni/infer_omni.py`. |
| `infer/modules_infer.yaml` | Per-module inference overrides. |
| `infer/graph_infer_gen.yaml` | Iterative low-confidence remasking generation FSM (`diffuse` loop terminating on `text_done`). |

---

## 1. Checkpoint

First convert the upstream LLaDA-MoE config schema (weight tensors stay in the
upstream per-expert layout and are fused on load / split back on HF export):

```bash
python scripts/convert_lladamoe_to_veomni.py \
  --src /abs/path/to/LLaDA-MoE-7B-A1B-Instruct \
  --dst /abs/path/to/LLaDA-MoE-7B-A1B-Instruct-VeOmni
```

LLaDA-MoE registers an HF layout (`veomni/models/seed_omni/modules/llada_moe/hf_layout.py`)
with a checkpoint tensor converter that fuses per-expert `gate_proj` / `up_proj`
/ `down_proj` tensors into 3-D `gate_up_proj` / `down_proj` expert tensors on
load and splits them back to the upstream HF format on export. Point
`model.model_path` directly at the converted checkpoint, or run an optional
offline SeedOmni split:

```bash
python scripts/seed_omni/convert_model.py \
  --model_path /abs/path/to/LLaDA-MoE-7B-A1B-Instruct-VeOmni \
  --output_dir /abs/path/to/LLaDA-MoE-7B-A1B-Instruct-omni
```

---

## 2. Prepare data

LLaDA-MoE reuses `llada_text_encoder` with `model.model_config.chat_template: llada_moe`
and `data.data_type: seedomni` (default `data.source_name: tulu-3-sft-mixture`).
The CPU preprocessor draws per-sample corruption \(t \sim \mathcal{U}(\text{mask\_eps}, 1)\)
and computes `loss_weight = 1 / (t * N)`.

See [Data Format](../usage/data_format.md) for the on-disk row schema.

---

## 3. Train

```bash
bash train.sh tasks/omni/train_omni.py \
  configs/seed_omni/Llada_moe/llada_moe_7b/train/base.yaml \
  --model.model_path /abs/path/to/LLaDA-MoE-7B-A1B-Instruct-VeOmni \
  --data.train_path /abs/path/to/train.jsonl
```

Key knobs (override on the CLI):

- `--model.model_path` — converted HF checkpoint or split SeedOmni root.
- `--model.accelerator.ep_size` — Expert Parallel degree; must divide both world size and `num_experts` (default `1`).
- `--model.ops_implementation.moe_implementation` — MoE kernel backend (`fused_triton` on GPU, `fused_npu` on Ascend, or `eager`).
- `--train.global_batch_size` / `--train.micro_batch_size` — global vs. per-step micro batch.
- `--model.optimizer.lr` — learning rate (`1.0e-5` by default).
- `--train.checkpoint.output_dir` — run root; DCP checkpoints land in `<output_dir>/checkpoints/`.

### Router auxiliary loss & parallelism notes

- `llada_moe_llm` computes the router load-balancing `aux_loss` (when
  `output_router_logits: true`) and forwards it alongside `hidden_states` to
  `llada_text_encoder.decode`.
- `llada_text_encoder.decode_post` divides the masked-diffusion CE sum by the
  global sample count **first**, and adds
  `router_aux_loss_coef * aux_loss / num_micro_batches` **afterward** so the
  per-token auxiliary term is never rescaled by the batch's sample count.
- Under `ep_size > 1`, `LladaMoeLlmAccelerated.get_parallel_plan()` shards
  `language_model.layers.*.mlp.experts.{gate_up_proj,down_proj}` on `Shard(0)`.

---

## 4. Resume

```bash
bash train.sh tasks/omni/train_omni.py \
  configs/seed_omni/Llada_moe/llada_moe_7b/train/base.yaml \
  --model.model_path /abs/path/to/LLaDA-MoE-7B-A1B-Instruct-VeOmni \
  --train.checkpoint.load_path outputs/omni_llada_moe_7b/checkpoints/global_step_500
```

---

## 5. Inference

### 5.1 VeOmni runtime (`infer_omni.py`)

```bash
python tasks/omni/infer_omni.py \
  configs/seed_omni/Llada_moe/llada_moe_7b/infer/base.yaml \
  --model.model_path /abs/path/to/LLaDA-MoE-7B-A1B-Instruct-VeOmni \
  --infer.prompt "Explain mixture-of-experts diffusion language models." \
  --infer.generation_kwargs.gen_length 128 \
  --infer.generation_kwargs.diffusion_steps 64 \
  --infer.generation_kwargs.max_new_tokens 128
```

### 5.2 Native eager (`infer_omni_native.py`)

```bash
python tasks/omni/infer_omni_native.py \
  --model_path /abs/path/to/LLaDA-MoE-7B-A1B-Instruct-VeOmni \
  --infer_type infer_gen \
  --prompt "Explain mixture-of-experts diffusion language models." \
  --max_new_tokens 128
```
