# DiffusionGemma-26B-A4B (SeedOmni)

End-to-end recipe for training and inferring **DiffusionGemma-26B-A4B-it** as a
SeedOmni graph model. DiffusionGemma is a weight-tied encoder-decoder
block-diffusion MoE model (with optional Gemma4 vision tower) wired as a
3-module, 6-edge multi-endpoint SeedOmni DAG:

```text
diffusion_gemma_text_encoder.encode
  → diffusion_gemma_vision
  → diffusion_gemma_llm.self_cond
  → diffusion_gemma_text_encoder.soft_embed
  → diffusion_gemma_llm.forward
  → diffusion_gemma_text_encoder.decode
  → end
```

| Module | Holds | Role |
|--------|-------|------|
| `diffusion_gemma_vision` | optional Gemma4 ViT + `embed_vision` multimodal projector | encodes `pixel_values` and scatters visual embeddings into `encoder_inputs_embeds` (zero-parameter no-op for text-only checkpoints) |
| `diffusion_gemma_text_encoder` | tied `embed_tokens` / `lm_head` + tokenizer + CPU canvas-corruption preprocessor | token ↔ embedding, soft-embedding projection for 2-pass self-conditioning, chunked Eq. 13 dual loss (block-diffusion + encoder AR), entropy-bounded generation FSM driver |
| `diffusion_gemma_llm` | single shared Gemma4 MoE transformer stack (`decoder.*`) + encoder `layer_scalar` buffers + `self_conditioning` layer | shared encoder + block-diffusion decoder backbone with `self_cond` / `forward` endpoints, EP sharding (`ep_size`), and `SealableCache` for generation |

`model.model_path` and `data.train_path` in the shipped YAML files are
**placeholders**: replace each with an absolute path (or `hdfs://` URL) your job
can read before launching.

Config dir: `configs/seed_omni/DiffusionGemma/diffusion_gemma_26b/`

Layout follows [the shared config layout](../usage/training_and_inference.md#1-config-layout).

| File | Role |
|------|------|
| `train/base.yaml` | Launcher: `model` (`ep_size: 8`, FSDP2, optimizer), `data`, `train`, and `infer` blocks. |
| `train/modules_train.yaml` | Per-module training overrides (`diffusion_gemma_vision`, `diffusion_gemma_text_encoder` incl. canvas geometry & `self_conditioning_prob`, `diffusion_gemma_llm`). |
| `train/graph_train.yaml` | 6-edge multi-endpoint training DAG. |
| `infer/base.yaml` | Single-device eager inference launcher for `tasks/omni/infer_omni.py`. |
| `infer/modules_infer.yaml` | Per-module inference overrides. |
| `infer/graph_infer_gen.yaml` | Two-state block-autoregressive generation FSM (`prompt_encode` → `diffuse` loop terminating on `text_done`). |

---

## 1. Checkpoint

DiffusionGemma registers an HF layout (`veomni/models/seed_omni/modules/diffusion_gemma/hf_layout.py`),
so `model.model_path` points directly at the **upstream HuggingFace checkpoint**
(`google/diffusiongemma-26B-A4B-it`) without any offline conversion:

- `model.encoder.vision_tower.*` and `model.encoder.embed_vision.*` route to
  `diffusion_gemma_vision`.
- `model.decoder.embed_tokens.weight` (tied with `lm_head.weight` and
  `model.encoder.language_model.embed_tokens.weight`) routes to
  `diffusion_gemma_text_encoder`.
- `model.decoder.*` and `model.encoder.language_model.layers.*.layer_scalar`
  route to `diffusion_gemma_llm` — storing a **single physical transformer stack**
  with zero duplicate weights and zero post-load retieing.

An optional offline SeedOmni split is also supported via the same layout:

```bash
python scripts/seed_omni/convert_model.py \
  --model_path /abs/path/to/diffusiongemma-26B-A4B-it \
  --output_dir /abs/path/to/diffusiongemma-26B-A4B-it-omni
```

---

## 2. Prepare data

DiffusionGemma uses `data.data_type: seedomni`; `DiffusionGemmaTextEncoderPreprocessor`
drives the checkpoint's own `apply_chat_template` directly via
`DiffusionGemmaChatTemplate` (supervising only tokens after the generation
prompt) and emits uncorrupted `(answer_ids, answer_labels, blocks_in_encoder)`
feature fields during CPU preprocessing.

Inside `diffusion_gemma_text_encoder.encode_pre`, `DiffusionGemmaTextEncoder`
builds `(decoder_input_ids, labels, loss_weight, decoder_context_mask)` and
draws both the per-canvas corruption noise and the per-micro-batch
self-conditioning Bernoulli mask from a module-owned CPU `torch.Generator`
seeded with `corruption_seed + dp_rank` (checkpointed and restored through
`OmniModuleRuntime`'s `rng_state_dict` / `load_rng_state_dict` hooks; note that
if `diffusion_gemma_text_encoder` is fully frozen with no trainable parameters,
`OmniModuleRuntime` skips creating a checkpoint manager for it, so its RNG state
is not saved or restored and resume restarts the seeded stream instead).
`DiffusionGemmaCollator` then packs samples according to `canvas_batching`
(`flat_seq_pack`, `flat_seq`, or `flat_batch`).

See [Data Format](../usage/data_format.md) for the on-disk row schema.

---

## 3. Train

```bash
bash train.sh tasks/omni/train_omni.py \
  configs/seed_omni/DiffusionGemma/diffusion_gemma_26b/train/base.yaml \
  --model.model_path /abs/path/to/diffusiongemma-26B-A4B-it \
  --data.train_path /abs/path/to/train.jsonl
```

Key knobs (in `train/base.yaml` or per-module `train/modules_train.yaml`):

- `--model.model_path` — upstream HF root or split SeedOmni root.
- `--model.accelerator.ep_size` — Expert Parallel degree (`8` by default for 26B on 8×80 GB GPUs).
- `canvas_length` / `max_canvases` (in `train/modules_train.yaml`) — canvas block geometry (`256` / `2` by default).
- `canvas_batching` (in `train/modules_train.yaml`) — `flat_seq_pack` (default for text-only), `flat_seq` (unpacked stacked canvases), or `flat_batch`. Note: `DiffusionGemmaTextEncoderPreprocessor` training currently supports text-only samples (non-text training items raise `ValueError`); multimodal image inputs are supported in inference.
- `self_conditioning_prob` (in `train/modules_train.yaml`) — probability of running the 2-pass self-conditioning branch (`0.5` by default).
- `encoder_ar_loss` (in `train/modules_train.yaml`) — enable the auxiliary encoder autoregressive loss (`true` by default).
- `--train.global_batch_size` / `--train.micro_batch_size` — global vs. per-step micro batch.

### Memory, kernels & parallelism notes

- **Expert parallelism (`ep_size: 8`)**: At 26B (~49 GB in BF16), expert weights
  must be sharded across EP ranks (`DiffusionGemmaLlm` shards
  `decoder.layers.*.experts.{gate_up_proj,down_proj}` on `Shard(0)`). On
  8×A800-80 GB, `ep_size: 8` + `max_canvases: 2` peaks around ~64 GB.
- **GELU MoE activation (`fused_triton`)**: DiffusionGemma uses
  `gelu_pytorch_tanh` in its MoE experts. `moe_implementation: fused_triton`
  supports `gelu_pytorch_tanh`; SiLU-only backends (`quack`, `fused_npu`) are
  refused at build time.
- **Attention backend (`sdpa`)**: The decoder attends bidirectionally over
  `[encoder prefix | canvas]`, which standard causal FlashAttention cannot
  express; keep `attn_implementation: sdpa` (or set
  `model_config.backbone_config.text_config.attn_dg_prefix: true` under
  `diffusion_gemma_llm` to dispatch the registered
  `VeomniOp("dllm_hole_attention", "standard")` kernel for `flat_seq` and
  `flat_seq_pack` — `flat_batch` always uses the regular attention path). Both
  `dllm_hole_attention_implementation` and `wide_varlen_attention_implementation`
  default to `eager` (PyTorch SDPA); set them to `triton` under
  `model.ops_implementation` on CUDA GPUs to opt into the fused Triton kernels.
- **Ulysses SP**: Only supported under `canvas_batching: flat_seq_pack` with
  `model_config.backbone_config.text_config.attn_dg_prefix: true`.

---

## 4. Resume

```bash
bash train.sh tasks/omni/train_omni.py \
  configs/seed_omni/DiffusionGemma/diffusion_gemma_26b/train/base.yaml \
  --model.model_path /abs/path/to/diffusiongemma-26B-A4B-it \
  --train.checkpoint.load_path outputs/omni_diffusion_gemma_26b/checkpoints/global_step_500
```

---

## 5. Inference

### 5.1 VeOmni runtime (`infer_omni.py`)

`tasks/omni/infer_omni.py` runs the two-state `infer_gen` FSM (`prompt_encode`
prefills the prompt into `SealableCache`, then `diffuse` runs entropy-bounded
block-autoregressive denoising with self-conditioning until an end-of-turn
marker or `max_blocks` is reached). Inference runs single-device eager
(`ep_size: 1`).

```bash
python tasks/omni/infer_omni.py \
  configs/seed_omni/DiffusionGemma/diffusion_gemma_26b/infer/base.yaml \
  --model.model_path /abs/path/to/diffusiongemma-26B-A4B-it \
  --infer.prompt "Explain block diffusion language models." \
  --infer.generation_kwargs.canvas_length 64 \
  --infer.generation_kwargs.max_blocks 4 \
  --infer.generation_kwargs.num_steps 16 \
  --infer.generation_kwargs.entropy_budget 0.5
```

### 5.2 Native eager (`infer_omni_native.py`)

```bash
python tasks/omni/infer_omni_native.py \
  --model_path /abs/path/to/diffusiongemma-26B-A4B-it \
  --infer_type infer_gen \
  --prompt "Explain block diffusion language models." \
  --max_new_tokens 128
```
