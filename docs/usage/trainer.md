# Trainer

This document details the Trainer system in VeOmni. `BaseTrainer` orchestrates the dataset, model runtime, parallel state, and optimizer to execute the training loop, handle distributed training complexities, and manage the training lifecycle through callbacks.

## Base Trainer

The [`BaseTrainer`](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/trainer/base.py) class is the foundation for all training tasks in VeOmni. It handles:

- **Distributed Setup**: Initializes process groups and parallel states (DP, TP, EP, etc.).
- **Component Construction**: Builds a [`VeOmniModelRuntime`](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/models/model_runtime.py) (model, freeze/LoRA, parallelize, optimizer, preprocessor) and the dataloaders.
- **Training Loop**: Implements the standard training loop with gradient accumulation.
- **State Management**: Handles checkpointing and resuming training.
- **Extensibility**: Provides hooks and a callback system for customization.

### Core Attributes

- `args`: Global arguments containing model, data, and training configurations.
- `model`: A `VeOmniModelRuntime`. The wrapped `nn.Module` is `trainer.model.model`; module APIs (`config`, `parameters()`, `trainer.model(**batch)`) still forward. Optimizer, lr-scheduler, tokenizer, processor, and `model_assets` live on the runtime (`trainer.model.optimizer`, …).
- `train_dataloader`: The distributed dataloader.
- `state`: The `TrainerState` cursor dispatched to callbacks.

## Training Loop

The core training logic is encapsulated in the `train()` and `train_step()` methods of `BaseTrainer`.

### The `train` Method

The `train()` method is the entry point for training. It:
1. Calls `on_train_begin` callback.
2. Iterates through epochs.
3. Calls `on_epoch_begin`.
4. Iterates through the dataloader.
5. Calls `train_step()` for each batch.
6. Calls `on_epoch_end`.
7. Calls `on_train_end` after the loop finishes.

```python
def train(self):
    self.on_train_begin()

    for epoch in range(self.start_epoch, args.train.num_train_epochs):
        self.on_epoch_begin()

        data_iterator = VeOmniIter(self.train_dataloader, ...)
        for _ in range(self.start_step, args.train_steps):
            self.train_step(data_iterator)

        self.on_epoch_end()

    self.on_train_end()
```

### The `train_step` Method

The `train_step()` method handles a single global training step, including gradient accumulation:

1. **Micro-Batch Iteration**: Iterates over micro-batches (accumulated gradients).
2. **Forward & Backward**: Calls `forward_backward_step()` for each micro-batch.
3. **Gradient Synchronization**: Synchronizes gradients across data parallel ranks.
4. **Gradient Clipping**: Clips gradients to ensure stability.
5. **Optimizer Step**: Updates model parameters.
6. **Scheduler Step**: Updates the learning rate.
7. **Zero Grad**: Clears gradients for the next step.

```python
def train_step(self, data_iterator):
    micro_batches: List[Dict[str, Any]] = next(data_iterator)
    self.on_step_begin(micro_batches=micro_batches)

    for micro_step, micro_batch in enumerate(micro_batches):
        loss, loss_dict, aux_metrics = self.forward_backward_step(micro_batch)
        # ... losses summed, aux metrics averaged ...

    grad_norm = self.model.clip_grad_norm()
    self.model.optimizer.step()
    self.model.lr_scheduler.step()
    self.model.optimizer.zero_grad()

    self.on_step_end(loss=..., loss_dict=..., grad_norm=grad_norm)
```

### Forward and Backward

The `forward_backward_step` allows for customization of the forward and backward passes. It includes hooks for pre-processing (`preforward`) and post-processing (`postforward`).

- `preforward`: Moves data to the correct device.
- `postforward`: Computes the final loss from model outputs.

### Auxiliary Metrics (`outputs.aux_metrics`)

A forward can report diagnostics alongside the losses by returning an
`aux_metrics` dict on its model output. They travel in their own channel the whole
way — `postforward` returns `(loss, loss_dict, aux_metrics)`, `train_step` reduces
the two dicts differently, and `on_step_end` passes `aux_metrics` to callbacks
beside `grad_norm` — so no summation of losses can reach a metric. It is
`EnvironMeterCallback` that finally publishes both under the same prefix, as
`training/<key>`, which is the name that reaches wandb.

Keeping them out of `loss_dict` is the point: every entry there is pre-weighted by
its share of the step's tokens, so summing the dict is meaningful, and anything
that sums it — `postforward` building the backward scalar today, any other caller
tomorrow — would train on a metric folded in.

The contract:

- **Values are detached scalar tensors.** `postforward` calls `.detach()` on the
  way out, so a metric that still carries a graph does not keep it alive for the
  step. Anything reported must reduce to a scalar, since the reporting path only
  ever calls `.item()` on it.
- **Reported as the mean over the step's micro batches.** Losses are summed across
  micro batches because `mean_global_loss` has already scaled each by its share of
  the step's tokens; a metric carries no such scaling, so `train_step` averages it
  via `mean_aux_metrics` instead. Emit a key on every micro batch of a step, or on
  none — a key present in only some micro batches is averaged over all of them.
  Values are also averaged across the FSDP group before they are logged.
- **Names already reported under `training/` are reserved.** Separate dicts do not
  separate the published namespace, where every consumer keys on the name alone
  and both collision directions are silent, so a colliding key raises
  `ValueError`. Two groups are reserved:
    - Every key in `loss_dict`, i.e. the losses this step produced. Otherwise the
      auxiliary value would surface as `training/<loss name>`, a loss curve
      reading someone else's number, while the backward scalar stayed correct.
    - The names `EnvironMeterCallback` publishes itself, listed in
      `RESERVED_TRAINING_METRIC_NAMES`: `total_loss`, `avg_effective_len`, and
      `avg_sample_seq_len` are assigned before the merge, so an auxiliary metric
      would overwrite them; `grad_norm` and `lr` are assigned after it, so they
      would overwrite the auxiliary metric and drop it silently. Extend that set
      when adding a metric to the callback.
- **Do not route metrics through `mean_global_loss`.** It applies token / FSDP /
  SP scaling for gradients, which is not a logging semantic. That also means the
  `*_loss` suffix convention it relies on is irrelevant here.

Most model outputs have no such field; `postforward` reads it with `getattr`, so
models that do not report metrics are unaffected.

## Callbacks

The Trainer uses a callback system to decouple logging, checkpointing, and evaluation from the core training loop.

### Built-in Callbacks

VeOmni includes several built-in callbacks:

- **[EnvironMeterCallback](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/trainer/callbacks/trace_callback.py)**: Logs system metrics (MFU, FLOPs, memory usage). Memory metrics describe the worst rank: device and host used memory / usage are the max over ranks, available host memory the min.
- **[OmniStepMetricsCallback](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/trainer/callbacks/omni_callbacks/step_metrics_callback.py)**: The `OmniTrainer` counterpart. Each SeedOmni module that mixes in `MetricMeterMixin` reports its own tokens (via `metric_meter_set_seqlens` in `pre_forward`, before any SP slice) and FLOPs (`estimate_flops`); `OmniEnvironMeter` sums the FLOPs into one MFU and logs tokens per module under `trace/<module>/`. MFU is omitted while no module is metered. See [Metric Meter](../seed_omni/mixins/metric_meter.md) for what a module implements.
- **[TqdmCallback](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/trainer/callbacks/trace_callback.py)**: Displays a progress bar with per-step training metrics and, when available in `step_env_metrics`, efficiency metrics (`mfu(%)`, `tflops_per_gpu`, `flops_achieved(T)`, `step_time(s)`).
- **[WandbTraceCallback](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/trainer/callbacks/trace_callback.py)**: Logs metrics to wandb, flattening config dicts and hash-trimming any key longer than W&B's 64-character limit.
- **[ProfileTraceCallback](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/trainer/callbacks/trace_callback.py)**: Handles profiling.
- **[ChannelLossCallback](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/trainer/callbacks/channel_loss_callback.py)**: Logs detached per-channel causal-LM loss metrics when `train.channel_loss.enable=true`.
- **[CheckpointCallback](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/trainer/callbacks/checkpoint_callback.py)**: Saves resumable DCP checkpoints, exports HuggingFace / LoRA weights, and writes the config / tokenizer sidecars.
- **[GlobalStateCallback](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/trainer/callbacks/global_state_callback.py)**: Saves the job cursor per rank — the dataloader position as `loader/rank_{N}.pt`, the step counter, rng and meters as `extra_state/rank_{N}.pt` — separate from the model's own `model/<module>/extra_state/extra_state_rank_{N}.pt`, which holds the lr scheduler and runtime-contributed state. Runs last, and writes the step's `checkpoint_manifest.json`.
- **[EvaluateCallback](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/trainer/callbacks/evaluate_callback.py)**: Runs evaluation on the validation set.

On-disk layout for weights, optimizer, scheduler and job cursor, and which checkpoints resume: [Checkpoint layout](checkpoint.md).

### Custom Callbacks

You can create custom callbacks by inheriting from [`Callback`](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/trainer/callbacks/base.py) and appending them to `trainer._callbacks` after `_init_callbacks()`.

```python
from veomni.trainer.callbacks import Callback

class MyCustomCallback(Callback):
    def on_step_end(self, state, **kwargs):
        if state.global_step % 100 == 0:
            print(f"Step {state.global_step}: Custom action executed.")

# After BaseTrainer._init_callbacks()
trainer._callbacks.append(MyCustomCallback(trainer))
```

## Customizing the Trainer

To implement a specific training task (like VLM training), compose a `BaseTrainer` and override the step that differs. Model-bound differences belong on a `VeOmniModelRuntime` subclass, not on the trainer. [`VLMTrainer`](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/trainer/vlm_trainer.py) is the in-tree example. Discrete-diffusion LMs go one step further and are not trainers at all: each dLLM family (LLaDA family and DiffusionGemma) is a SeedOmni model under [`OmniTrainer`](../../veomni/trainer/omni/omni_trainer.py), launched from `tasks/omni/train_omni.py`. See [LLaDA](../seed_omni/models/llada.md) and [DiffusionGemma](../seed_omni/models/diffusion_gemma.md).

### Key Methods to Override

1. **`_build_model_runtime(self)`**:
   Return the runtime that owns this job's model. Auxiliary components — tokenizer, processor, chat template — are built there rather than on the trainer, so override `VeOmniModelRuntime._build_model_assets` on a runtime subclass if a model needs different ones.
   ```python
    def _build_model_runtime(self) -> MyModelRuntime:
        return MyModelRuntime(self.args.model, "base", train=self.args.train)
   ```

2. **`VeOmniModelRuntime._freeze_model_module` / `_build_optimizer`**:
   Freeze towers or split parameter groups on the runtime. `VLMModelRuntime` freezes ViT / audio and gives visual params a separate `vit_lr`.

3. **`_build_data_transform(self)`**:
   Define how raw data samples are processed into model inputs. Read the preprocessor off the runtime.
   ```python
   def _build_data_transform(self):
       self.data_transform = build_data_transform(
           model_type, processor=self.model.processor, chat_template=self.model.chat_template, ...
       )
   ```

4. **`_build_collate_fn(self)`**:
   Wire extra collate rules. Prefer model hooks (`get_extra_collate_infos`, `get_metadata_collate_func`) over a trainer-side `model_type` switch.

### Extending Arguments

You can also extend the configuration arguments to support your custom trainer settings.

```python
@dataclass
class MyTrainingArguments(TrainingArguments):
    freeze_vit: bool = field(default=False, metadata={"help": "Freeze ViT"})

@dataclass
class Arguments(VeOmniArguments):
    train: "MyTrainingArguments" = field(default_factory=MyTrainingArguments)
    # ...
```

By following this pattern, you can leverage the robust infrastructure of `BaseTrainer` while tailoring the training process to your specific model and data requirements.

### Token accounting diagnostics

When the batch contains sufficient global length and padding metadata,
`EnvironMeter` reports `token_accounting/*` diagnostics. The physical count is
the SP-padded input window, the aligned count removes its known tail padding,
and the source count uses valid global sequence lengths. Ambiguous batches omit
these metrics. Existing `consume_tokens` and multi-source dataloader accounting
retain their previous behavior and can therefore differ from the new source
count.

`loss_tokens` is a generic shifted-label count, not an objective-specific loss
denominator. In particular, do not compare it across SP configurations for
objectives whose collator does not shift labels, or treat it as the exact DPO,
classification, or MTP target count. Token throughput uses the step timer,
which starts after meter input collection and does not include its overhead.

## Native Telemetry and Profiler Summaries

When `train.metrics.enable=true` (enabled by default) and `train.checkpoint.output_dir` (`train.output_dir`) is set, the trainer writes structured JSON telemetry directly into `output_dir`:

- **`run_manifest.json`** (rank 0 at `on_train_begin`): captures hardware (`device_name`, `peak_tflops_per_gpu`, `flops_known`), parallel topology (`dp_size`, `fsdp_mode`, `tp_size`, `ep_size`, `ulysses_size`), model parameter counts and bound `VeomniOp` implementations (`model.ops_bound`), memory-saving settings, and batching configuration.
- **`metrics.jsonl`** (rank 0 per step, flushed immediately): records loss and `grad_norm` finiteness, host phase timings (`data_wait_s`, `fwd_bwd_s`, `optim_s`, `ckpt_s`, `profile_s`), cross-rank `straggler_ratio`, throughput (`tokens_per_s`, `tflops_per_gpu`, `mfu_pct`), per-step and lifetime device memory watermarks (`step_peak_allocated_gb`, `step_peak_reserved_gb`, `headroom_gb`, `step_alloc_retries`), and `torch.compile` frame deltas.
- **`run_summary.json`** (rank 0 at `on_train_end`): aggregates steady-state `p50`, `p90`, `mean`, `min`, `max`, and `cv` for `step_time_s`, `tokens_per_s`, `tflops_per_gpu`, and `mfu_pct`, automatically excluding initial warmup steps (`train.metrics.steady_warmup_steps`, default `3`) and `profiler_active` steps, alongside `nan_or_inf_steps`, `steady_alloc_retries_total`, `steady_recompiles_total`, and `memory_headroom_min_gb`. Set `train.metrics.sync_steady_window=true` when `train.sync_each_train_step=false` to synchronize device boundaries once around the steady-state window.
- **`crash_rank_<r>.json`** (rank-local on uncaught exception or OOM): written with zero distributed collectives so single-rank failures never hang collectives; records `phase`, `is_oom`, offending micro-batch shapes and `cu_seq_lens_q` metadata, local allocator counters (`num_alloc_retries`, `inactive_split_bytes`), host RAM, and compact traceback before re-raising.

### Interval-Union Profiler Summaries

When `train.profile.enable=true`, `create_profiler()` automatically summarizes exported Chrome/Ascend traces into `<trace_dir>/profile_summary_rank<r>_<stem>.json` and `<trace_dir>/profile_summary_latest.json` (from rank 0). Multi-stream compute, collective communication, and memory copy intervals are merged via interval union (`veomni/utils/profile_summary.py`) rather than raw duration sums, reporting `compute_union_ms`, `comm_union_ms`, `comm_overlapped_ms`, `comm_exposed_pct`, `memcpy_exposed_ms`, `gpu_idle_exposed_pct`, `host_sync_total_ms`, sub-category breakdowns, and `top_kernels` / `top_comm_kernels`.

You can also summarize any historical `.json`, `.pt.trace.json.gz`, or Ascend profiler output directory standalone:

```bash
python3 -m veomni.utils.profile_summary <trace.pt.trace.json.gz> --out <summary.json> --top-k 15
```

