# Qwen4 (Qwen4-35B-A3B) in SeedOmni

Qwen4 is supported in SeedOmni as a **5-module** decomposition that loads directly from an upstream HuggingFace `qwen4_moe` / `qwen4_exp` checkpoint (with zero offline conversion required) and exports back to the exact upstream HF layout.

## Module Split

| Module | `model_type` | Checkpoint Keys | Parallelism |
|---|---|---|---|
| Vision tower | `qwen4_vision` | `model.visual.*` | FSDP2, Ulysses SP |
| Text encoder + LM head | `qwen4_text_encoder` | `model.language_model.embed_tokens.*`, `lm_head.*` | FSDP2, `ShardedEmbedding`, Ulysses SP |
| PLE n-gram tables | `qwen4_ple` | `model.language_model.layers.{i}.ple.ple_embedding.*` (128 shards) | Persistent 2D `ple_fsdp × ple`, optional `freeze: true` + `frozen_dtype` (`"float32"` / `"bfloat16"`, preserved after parallelization via `post_parallelize_model()`) |
| Hybrid GDN + QSA + MoE + mHC backbone | `qwen4_llm` | Remaining `model.language_model.*` (40 layers + layer-1 PLE fusion) | FSDP2, EP (`ep_size`), Ulysses SP |
| Multi-Token Prediction | `qwen4_mtp` | `mtp.*` (1-layer QSA + 256-expert MoE + mHC) | FSDP2, EP (`ep_size`), Ulysses SP, optional `detach_backbone: true` |

## Graphs

* **Standard AR inference** (`configs/seed_omni/Qwen/qwen4/infer/graph_infer.yaml`):
  `qwen4_vision` → `qwen4_text_encoder` → `qwen4_ple` → `qwen4_llm` → `qwen4_text_encoder` (loop).
* **MTP speculative decoding inference** (`configs/seed_omni/Qwen/qwen4/infer/graph_infer_mtp.yaml`):
  Prefills backbone + MTP KV cache, then runs batched 2-token verification with exact GDN recurrent/conv, PLE dilated-conv/history, and QSA KV rollback on rejection.
* **Training with MTP** (`configs/seed_omni/Qwen/qwen4/train/graph_train.yaml`):
  `{qwen4_vision, qwen4_text_encoder.encode}` → `qwen4_ple` → `qwen4_llm` → `qwen4_mtp` → `qwen4_text_encoder.decode` (joint main CE + weighted MTP CE loss).
* **Training without MTP** (`configs/seed_omni/Qwen/qwen4/train/graph_train_no_mtp.yaml`):
  Drops `qwen4_mtp` for 4-module VLM SFT.

## Quick Start

```bash
# Direct HF inference (standard AR)
python tasks/omni/infer_omni.py configs/seed_omni/Qwen/qwen4/train/base.yaml \
  --model.model_path /path/to/Qwen4-35B-A3B \
  --infer.infer_type vision_understanding \
  --infer.prompt "Explain hybrid GatedDeltaNet + sparse attention."

# Direct HF inference (MTP speculative decoding)
python tasks/omni/infer_omni.py configs/seed_omni/Qwen/qwen4/train/base.yaml \
  --model.model_path /path/to/Qwen4-35B-A3B \
  --infer.infer_type vision_understanding_mtp \
  --infer.prompt "Explain hybrid GatedDeltaNet + sparse attention."

# Training (direct HF load, no offline split needed)
bash train.sh tasks/omni/train_omni.py configs/seed_omni/Qwen/qwen4/train/base.yaml \
  --model.model_path /path/to/Qwen4-35B-A3B
```
