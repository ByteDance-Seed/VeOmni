# VeOmni on Moore Threads GPUs (MUSA)

Use Python 3.11 or 3.12 with a matching driver, MUSA runtime, PyTorch, `torch_musa` and torchvision. Keep PyTorch backend autoload enabled so `torch_musa` registers `torch.musa`. VeOmni uses MCCL for distributed training. Install the base package without a CUDA extra or a CUDA emulation layer. The example uses Transformers 5.24.1, the version tested on S5000.

```bash
python -m pip install -e . transformers==5.24.1
python -c 'import torch; assert torch.musa.is_available(); print(torch.musa.device_count())'
```

## Compatibility

The following S5000 configurations completed a six-step, four-rank Qwen3-8B SFT run and the local two-device suite.

| PyTorch | torch_musa | Fused AdamW | Environment setting |
| --- | --- | --- | --- |
| 2.13.0.post1 | `2.13.0.post1+10c8c88` (source build) | `torch.optim.AdamW` | `unset VEOMNI_MUSA_LEGACY_ADAMW` |
| 2.9.0.post1 | `2.9.0.post1+ea46892` | `torch_musa.optim.FusedAdamW` | `export VEOMNI_MUSA_LEGACY_ADAMW=1` |

PyTorch fused AdamW is the default. If an older build rejects `torch.optim.AdamW(fused=True)` at the first update, enable the legacy setting above for both training and testing. The extension requires all groups in that optimizer to use fused MUSA parameters with `foreach` disabled. Mixing legacy fused groups with incompatible groups raises an error before the first update. Explicit non-fused groups on their own use PyTorch AdamW. Keep the same implementation on resume because the extension stores the step counter on the CPU.

## Qwen3-8B supervised fine-tuning

Prepare the model and the first 2,000 Tulu conversations with the [Qwen3 guide](../examples/qwen3.md). Apply the AdamW setting for your build before running the commands below. This example uses SDPA and FSDP2 with `init_device=meta` on four S5000 GPUs.

```bash
export MUSA_VISIBLE_DEVICES=0,1,2,3
# Without mthreads-gmi, set the process count explicitly.
if ! command -v mthreads-gmi >/dev/null; then export NPROC_PER_NODE=4; fi
bash train.sh tasks/train_text.py configs/text/qwen3.yaml \
  --model.model_path ./Qwen3-8B \
  --data.train_path ./tulu-first2000.parquet \
  --model.ops_implementation.attn_implementation sdpa \
  --train.num_train_epochs 1 --train.max_steps 6 \
  --train.wandb.enable false --train.checkpoint.output_dir ./musa-sft \
  --train.checkpoint.save_steps 0 --train.checkpoint.save_epochs 0 \
  --train.checkpoint.save_hf_weights false
```

With `mthreads-gmi` available, `train.sh` uses `torch.musa.device_count()` unless `NPROC_PER_NODE` is set. For a checkpoint at step four, change `--train.checkpoint.save_steps` to `4`. To resume, add `--train.checkpoint.load_path ./musa-sft/checkpoints/global_step_4` and choose a new output directory. For the full recipe, remove the epoch and step limits and adjust checkpoint settings to your storage budget.

For [single-rank runs](../usage/arguments.md#single-rank-runs), use `init_device=musa`, `fsdp_mode=ddp` and disable FSDP mixed precision.

## Local tests

In the training environment, install the development dependencies and select two available devices. Keep the same AdamW setting as for training. The suite includes dense packed SDPA forward and backward, AdamW updates, MCCL error propagation and an FSDP2 checkpoint round trip.

```bash
python -m pip install -e '.[dev]'
MUSA_VISIBLE_DEVICES=0,1 python -m scripts.ci.accelerator --backend musa --suite unit
```
