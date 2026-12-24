# Qwen3 training guide

## Download dataset
Download the [tulu-3-sft-mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) dataset.

```python
import pyarrow.parquet as pq
input_path = "tulu-3-sft-mixture/data/train-00000-of-00006.parquet"
output_path = "tulu-first2000.parquet"
# Read parquet file and extract the first 2000 rows
table = pq.read_table(input_path)
table_first_2000 = table.slice(0, 2000)
pq.write_table(table_first_2000, output_path)
```

## Custom multi-turn conversations

To use your own data in place of the Tulu subset, save one conversation per line
in `my-sft.jsonl`. The Qwen3 recipe reads `messages`, an ordered list of turns
with a `role` and a string `content` field.

```json
{"messages":[{"role":"user","content":"What is 2 + 2?","loss_mask":0},{"role":"assistant","content":"4","loss_mask":0},{"role":"user","content":"Add one to that.","loss_mask":0},{"role":"assistant","content":"5","loss_mask":1}]}
```

All four turns are input to the model. With the masks shown, only the final
assistant reply contributes to the loss. If you omit `loss_mask` from every
message, the recipe's `chatml` template supervises both assistant replies.

In either training command below, replace `--data.train_path ./tulu-first2000.parquet`
with `--data.train_path ./my-sft.jsonl`. If you use dynamic batching, set
`--data.train_size` to the training token budget for your dataset.

## Download Qwen3 model

### Qwen3-8B

```shell
python3 scripts/download_hf_model.py \
    --repo_id Qwen/Qwen3-8B \
    --local_dir .
```

### Qwen3-30B

```shell
python3 scripts/download_hf_model.py \
    --repo_id Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --local_dir .
```

> **Note.** VeOmni's runtime `CheckpointTensorConverter` folds the per-expert
> HF safetensor keys into VeOmni's fused expert layout at load time, so the
> stock HF checkpoint can be passed directly to training — no offline merge
> step is required. `scripts/moe_ckpt_merge/moe_merge.py` is deprecated but
> may still be useful as a one-time optimization for very large checkpoints
> (e.g. Qwen3-235B) to amortize per-load stacking cost. See
> [Checkpoints & Weight Conversion](../usage/checkpoint.md) for details.

## Start training on GPU/NPU

### Qwen3-8B

```shell
bash train.sh tasks/train_text.py configs/text/qwen3.yaml \
    --model.model_path ./Qwen3-8B \
    --data.train_path ./tulu-first2000.parquet \
    --model.accelerator.fsdp_config.fsdp_mode fsdp2 \
    --model.accelerator.init_device meta
```

### Qwen3-30B training

Leave the MoE backend unset to use the device default (`fused_triton` on GPU
and `fused_npu` on Ascend NPU). If you specify it explicitly on Ascend, pass
`--model.ops_implementation.moe_implementation fused_npu`.

```shell
bash train.sh tasks/train_text.py configs/text/qwen3.yaml \
    --model.model_path ./Qwen3-30B-A3B-Instruct-2507 \
    --data.train_path ./tulu-first2000.parquet \
    --model.accelerator.fsdp_config.fsdp_mode fsdp2 \
    --model.accelerator.init_device meta \
    --train.global_batch_size 16
```

> **Note.** Both commands set `fsdp_mode: fsdp2` with `init_device: meta`, which need more than
> one rank. A single-process run (`NPROC_PER_NODE=1`) uses the settings in
> [Single-rank runs](../usage/arguments.md#single-rank-runs).
