# VeOmni on Moore Threads GPUs (MUSA)

## Install

Start with Python 3.11 or 3.12 and compatible versions of the Moore Threads driver, MUSA runtime, PyTorch, `torch_musa` and torchvision. Keep PyTorch backend autoload enabled so `torch_musa` registers `torch.musa`. VeOmni uses MCCL for distributed training.

From the repository root, use pip 25.1 or later to install VeOmni and the `transformers-stable` dependency group. Omit the `gpu` extra because it installs CUDA packages.

```bash
python -m pip install -e . --group transformers-stable
python -c 'import torch; assert torch.musa.is_available(); print(torch.musa.device_count())'
```

## Configure AdamW

VeOmni uses PyTorch fused AdamW by default. If your `torch_musa` build does not support `torch.optim.AdamW(fused=True)`, set the following variable before training or running tests to use `torch_musa.optim.FusedAdamW` instead.

```bash
export VEOMNI_MUSA_LEGACY_ADAMW=1
```

The legacy optimizer requires all parameter groups to use fused MUSA updates with `foreach` disabled. Keep the same optimizer setting when [resuming from a checkpoint](../usage/checkpoint.md).

## Fine-tune Qwen3-8B

Follow the [Qwen3 guide](../examples/qwen3.md) to prepare a model and a conversation dataset. Set `model_path` and `dataset_path` to their local paths. With the default dynamic batching, adjust `data.train_size` in `configs/text/qwen3.yaml` to the token budget for your dataset.

This example runs FSDP2 with SDPA on four GPUs. Set `NPROC_PER_NODE` to the number of visible devices if `mthreads-gmi` is unavailable.

```bash
export MUSA_VISIBLE_DEVICES=0,1,2,3
bash train.sh tasks/train_text.py configs/text/qwen3.yaml \
  --model.model_path "${model_path}" \
  --data.train_path "${dataset_path}" \
  --model.ops_implementation.attn_implementation sdpa
```

For one GPU, follow the [single-rank instructions](../usage/arguments.md#single-rank-runs) with `init_device=musa`.

## Run local tests

Select two available GPUs and use the same AdamW setting as for training.

```bash
python -m pip install -e '.[dev]'
MUSA_VISIBLE_DEVICES=0,1 python -m scripts.ci.accelerator --backend musa --suite unit
```
