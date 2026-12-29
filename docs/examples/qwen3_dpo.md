# Qwen3 DPO training guide

DPO training with **Qwen3-0.6B** on the
[trl-lib/ultrafeedback_binarized](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized) dataset.

Config: [`configs/text/qwen3_dpo.yaml`](../../configs/text/qwen3_dpo.yaml)

---

## Step 1 — Prepare the dataset

```shell
python scripts/download_hf_data.py \
    --repo_id trl-lib/ultrafeedback_binarized \
    --local_dir ./ultrafeedback_binarized \
    --allow_patterns "*.parquet"
```

This downloads all train and test Parquet files from the Hub into `./ultrafeedback_binarized/`.

---

## Step 2 — Prepare the model

```shell
python scripts/download_hf_model.py \
    --repo_id Qwen/Qwen3-0.6B \
    --local_dir .
```

The script appends the model name to `--local_dir`, saving to `./Qwen3-0.6B`.

---

## Step 3 — Start DPO training

Before launching, audit the downloaded tokenizer's backend, special-token
postprocessor, and native chat template to ensure they produce unpadded single
sequences for this dataset. Compute its fingerprint as shown in
[explicit segment provenance](#experimental-explicit-segment-provenance) and
set `dpo_config.audited_unpadded_tokenizer_sha256` in the YAML. The example
intentionally leaves it unset and fails closed until that audit is performed.

```shell
bash train.sh tasks/train_text_dpo.py configs/text/qwen3_dpo.yaml
```

Key config values (full DPO argument reference: [arguments.md — DPOConfig](../usage/arguments.md#dpoconfig)):

| Parameter | Value |
|---|---|
| `model.model_path` | `./Qwen3-0.6B` |
| `data.train_path` | `./ultrafeedback_binarized` |
| `data.max_seq_len` | `2048` |
| `train.global_batch_size` | `8` |
| `train.micro_batch_size` | `1` |
| `train.num_train_epochs` | `1` |
| `dpo_config.beta` | `0.1` |
| `dpo_config.loss_type` | `sigmoid` |
| frozen reference | copies `model`; custom `reference_model` config is not supported |
| `train.checkpoint.output_dir` | `Qwen3-0.6B-dpo-ultrafeedback` |
| `train.wandb.project` | `VeOmni` |
| `train.wandb.name` | `Qwen3-0.6B-dpo-ultrafeedback` |

---

## Step 4 — Monitor training

Training outputs (DPO loss, chosen/rejected rewards, reward accuracy, grad norm) are printed every
step and logged to Weights & Biases.

---

## Checkpoints

Checkpoints are saved under `train.checkpoint.output_dir` every `save_steps` steps.
With `save_hf_weights: true`, a HuggingFace-compatible checkpoint is also written:

```
Qwen3-0.6B-dpo-ultrafeedback/
└── checkpoints/
    └── global_step_200/
        ├── checkpoint_manifest.json ← written last; marks the step resumable
        ├── model/
        │   ├── ckpt/                ← DCP shards: weights
        │   ├── optimizer/           ← DCP shards: optimizer state
        │   └── extra_state/         ← scheduler, per rank
        ├── loader/rank_{R}.pt       ← dataloader cursor
        ├── extra_state/rank_{R}.pt  ← step, rng, meters
        └── hf_ckpt/                 ← HuggingFace safetensors (when save_hf_weights)
```

File-by-file contract: [Checkpoint layout](../usage/checkpoint.md).

Each optimizer step uses the global mean over preference pairs, including when
microbatches or data-parallel ranks contain different numbers of pairs. The
reported loss and reward metrics use the same pair weights. Sequence-parallel
ranks must receive identical inputs, labels and segment boundaries from the
dataloader, and all data-parallel ranks must execute the same number of
microbatches for an optimizer step. Provenance mode checks local segment
structure; it does not compare sequence-parallel inputs across ranks.
Validate expert and dense gradients separately
on the target EP/HSDP runtime; their distributed reduction implementations
can differ. Callback-internal collective failures still rely on the launcher's
failure handling.
Legacy tail-padding inference can mistake a real final one-token segment for
padding, or treat pre-existing padding as another pair. DPO training requires
producer-provided provenance and fails before training when it is disabled.
For conversation pairs, the shared history is masked and only the divergent
assistant completion is supervised. Chosen and rejected must share their
history, templates must preserve that token prefix and honor the mask, and
left truncation must leave the same nonempty prompt context in both branches.
Samples that cannot satisfy these conditions are rejected before forward.
Plaintext pairs likewise require the tokenized prompt context to match in both
branches; tokenization that changes the shared context is rejected. Tool, user,
and other non-assistant messages after the branch point are never supervised.

Custom DPO trainers overriding `forward_backward_step` must explicitly declare
the `pair_normalization` keyword and apply it to the sum of per-pair losses before
backward. A catch-all `**kwargs` alone is insufficient because it can silently
discard the scale. An old override without that argument is rejected before model forward;
using its unweighted microbatch mean would silently change the objective.

The standard DPO transform carries chosen/rejected lengths before packing; the
collator verifies them and accounts for padding it adds. It does not infer that
the producer supplied unpadded values from an all-one attention mask. DPO
preflight validates integer token IDs against the policy model's configured text
vocabulary before running the model.

Checkpoints record the objective normalization and producer contract version.
Earlier trainer-state checkpoints cannot establish this source contract and are
rejected; start from model weights for a clean comparison or use an independently
validated migration. The legacy resume flags cannot bypass this gate.

## Experimental: explicit segment provenance

Per-source channel-loss metrics are optional. DPO training with
`train.channel_loss.enable: true` reuses the existing policy log-probabilities
and completion masks. It reports token-weighted policy NLL over chosen and
rejected completions, not the pair-level DPO objective or reference-model NLL.
The common callback retains its sampling and source-name behavior. With the
compact per-source data metrics enabled, a sample is one preference pair;
input tokens count both physical segments and exclude collator padding.
These detached metrics require no additional model forward or SP gather and
do not change the loss, gradients, or optimizer update.
The trainer passes configured source ID/name aliases to the DPO wrapper's
`source_keys`; direct `DPOProvenanceCollator` callers should do the same for
custom aliases. The ordinary packing collator needs no channel-loss settings.
Direct callers must construct both `MainCollator` and its DPO wrapper within the
same policy `use_parallel_state` scope and must not reuse them with a different
SP geometry. The built-in trainer does this automatically. The wrapper trusts
that construction contract; mismatched scopes can produce incorrect token slices
and gradients without being detected by provenance metadata.

`dpo_config.explicit_segment_provenance: true` is the default and is required
for DPO training. It retains the physical
chosen/rejected lengths produced by the built-in DPO transform. This distinguishes
a real one-token response from padding appended by the standard collator and
attributes packed source-token counts per original DPO example. It does not
infer or remove padding already present in input examples.
The DPO objective parameters must remain fixed for a run and match on every
rank. Step-begin callbacks may consume source metadata, but must not change the
objective, model inputs, or microbatch order. To change the objective, start a
new run from weights.

This proof assumes the input producer honors its unpadded-output contract. The
built-in text templates declare that contract. A tokenizer's Python class alone
does not prove the behavior of its model-supplied backend or postprocessor. For
the exact `PreTrainedTokenizerFast` (`TokenizersBackend` in Transformers 5) and
`Qwen2Tokenizer`, `LlamaTokenizer`, and `GPT2Tokenizer` classes, audit the tokenizer backend and native chat template,
then set `dpo_config.audited_unpadded_tokenizer_sha256` to its fingerprint:

```python
from transformers.processing_utils import ProcessorMixin
from veomni.models.auto import build_processor
from veomni.utils.dpo_provenance import dpo_tokenizer_fingerprint

loaded = build_processor("<same-model.tokenizer_path>", **{})  # use the training processor_config
tokenizer = loaded.tokenizer if isinstance(loaded, ProcessorMixin) else loaded
print(dpo_tokenizer_fingerprint(tokenizer))
```

For a new audit that must work when identical tokenizer files are loaded from
different directories, use `dpo_tokenizer_fingerprint(tokenizer, portable=True)`
and supply the full `v2:`-prefixed result as
`audited_unpadded_tokenizer_sha256`. The portable fingerprint omits only the
known loading-path fields; it still binds the serialized backend and other
tokenizer settings. The default produces the original path-sensitive fingerprint
to preserve existing attestations and checkpoints. Switching an existing DPO
checkpoint to `v2:` requires a separately validated migration and re-audit;
it is not an implicit resume conversion.

The fingerprint binds the class, serialized backend, special tokens, padding
settings, and native chat template. Transient backend padding/truncation state
that Transformers resets on each call is normalized before hashing; DPO uses
single-sequence calls without padding. It is an operator attestation, not an
automatic audit: do not set it until the actual tokenizer and template are
verified to emit unpadded single sequences. It is checked at trainer
initialization, on each worker's first use, and again when recovering a
checkpoint. The standard transform caches the result in each process:
tokenizer, template, their configuration and methods must remain unchanged
during that process's lifetime. In-place changes after attestation are not
rechecked per example. Other tokenizer or template classes, including subclasses, must explicitly declare
`dpo_unpadded_output_contract = True` on the concrete class and provide a stable
`dpo_unpadded_output_contract_id` string (or zero-argument method). The identifier
must change when the producer's behavior or configuration changes, and the
producer must actually return unpadded sequences. See the
[custom producer contract](../usage/dpo_producer_contract.md) for an example and
the checkpoint consumers. The declaration is the producer's responsibility, not a
mathematical proof derived from tensor values; an opaque custom producer is
rejected. Already padded input must be unpadded by a separately validated
producer before entering this path.

The plaintext path uses tokenizer character
offsets to mask prompt-only tokens, including when BPE merges cross the boundary.
If offsets are unavailable, an exact token-prefix boundary is required.
When a fast tokenizer returns a zero-width token at the prompt boundary,
the boundary cannot be attributed safely; use untrimmed offsets or a
tokenizer that provides an unambiguous tokenization.
A plaintext pair with a non-empty prompt is rejected when its prompt leaves
either completion with no scoreable tokens after truncation; shorten the prompt
or increase `max_seq_len`. A whole one-token segment has no causal prediction
target and is rejected before training. A one-token completion with a preceding
prompt or BOS remains valid.

Exact DPO trainer-state resume requires unchanged batching, worker, and parallel
geometry. In-order multi-worker loading is required; worker-mode dynamic batching,
background prefetch (in every mode), and persistent dataloader workers (whenever
`num_workers > 0`) are not supported for this recovery contract. Disable both
background prefetch and persistent workers before the original run if you need
exact checkpoint recovery; changing them only at restart is rejected because they
are recorded in the checkpoint's recovery geometry. Trainer-state recovery currently requires a mapping
dataset: the built-in iterable and multisource sources do not yet provide a
verified cursor. These sources can train but their trainer-state checkpoints
cannot be resumed through this path. Epoch and intra-epoch positions are stored
separately to handle an early end of a finite dataset. Duplicated padding
microbatches are rejected rather than counted as extra preference pairs.
Main-process dynamic batching rejects unexpected early exhaustion instead of
silently restarting the dataset and repeating samples.
With `train.dyn_bsz=True`, `data.train_size` is an estimated global token budget
used to derive the configured epoch length, not a count of available batches. Do not
overstate the tokens available after filtering and dataset sharding; also verify
that each rank can actually produce the configured number of optimizer steps
with the chosen batch, sequence length, warmup, and packing settings. A token
count alone does not guarantee this. DPO supports main-process dynamic batching;
worker-mode dynamic batching is rejected during configuration. If the source and
buffer are exhausted before the configured length, training raises an error
rather than replaying data. With `drop_last=False`, a final step that would
require synthetic padding is also rejected. Adjust the budget or batching
configuration to fit the available data;
`train.max_steps` can cap steps per epoch for debugging.
The mapping distributed sampler may repeat individual samples to make shards
even when dataset size is not divisible by the data-parallel size; the pair mean
weights each presented pair, including those sampler repetitions. For strict
once-per-epoch sampling, use a dataset size divisible by that size.
Tensor and pipeline parallelism are currently rejected for this DPO path;
their cross-group failure coordination has not been validated.
The checkpoint protocol does not fingerprint dataset or reference-model
contents; pin and record those separately.
Use the option with the same value on every rank, using the built-in DPO transform and standard
`MainCollator`. Each step validates policy/reference SP membership and the local
sample evidence before model execution. The caller must provide the same
transformed inputs and source order to every rank in an SP group; this is not
verified by comparing rank fingerprints. Locally unproven or malformed samples
are rejected on all ranks before model forward; with
multisource loading, every example must have one ordered integer `ds_idx`.
Source names are checked against their IDs only when the loader supplies them.
Token and position tensors must use 32- or 64-bit integers, the packed attention
mask must contain only ones, and input/label token IDs must fit the policy model's
configured text vocabulary. Before packing, non-ignored labels must equal their
corresponding unshifted input IDs, and both chosen and rejected branches must
contain at least one supervised token. Multi-token branches must have a target
after the first position. A one-token branch can be represented as data, but
has no within-branch causal prediction target and is rejected for training.
Pre-padded attention masks containing zeros require a
separately validated packed unpadding implementation and are rejected here.
This experimental path accepts only the built-in text tensors, `cur_token_num`,
and configured source metadata on input features; unknown extra feature keys are
rejected. Source and bookkeeping metadata are never sent to the model in this
mode. Callbacks may remove these fields but may not add or mutate them.
The actual tokenizer and template identities, transform maximum sequence length,
and DPO objective parameters are recorded in checkpoints and rechecked before
any buffered loader data are restored. Each rank must have a loader cursor;
local cursor restoration failures are synchronized. A custom loader's restore
method must not contain its own unmatched collectives. This protocol does not hash reference
weights or dataset contents: an exact resume still requires an immutable external
contract for the reference model and input data. The producer and collator
must preserve the same feature contents and ordering. Tokens and packed
batches are not fingerprinted for mutation; transforms and callbacks must not
change model inputs after the corresponding segment lengths are produced.
Input validation and ordinary rank-local callback exceptions after callbacks
return are coordinated before model execution. Failures inside a callback's own
collective still rely on the launcher's failure handler or timeout.
Use the standard trainer loop: direct `concatenated_forward` calls require a
microbatch whose local provenance and SP group have been checked. The data
loader must supply the same sample, labels and packing layout to every rank in
an SP group before sequence slicing; independent random transforms on those
ranks violate this contract. The pair-count collective does not compare input
fingerprints. A failure may use an additional object collective to report the
error. CPU/Gloo tests do not
establish Ascend HCCL behavior, full-model numerical equivalence, or checkpoint
recovery.

Resume only with the same data-semantics version and provenance option recorded
in trainer state. An old or missing trainer state is rejected: plaintext prompt-masking semantics changed, so a legacy loader buffer can
mix old labels with newly transformed labels. Start a fresh run from model weights
without restoring optimizer, scheduler, or loader state for a consistent objective.
DPO trainer-state protocol v11 also binds the frozen reference's `model_config`
overrides. Earlier versions lack that proof; start from model weights with a
new data cursor or use a validated migration. When a completed epoch refreshes
a checkpoint saved by its final step, the refreshed rank-local sidecars are
published together through the checkpoint manifest after all writes succeed.

Unversioned legacy checkpoints cannot resume through this required provenance
path; use model weights for a fresh run or an independently validated migration.
The streamlined provenance collator has a different recorded callable identity
from older versions, so their exact-resume loader state is also rejected unless
it is migrated and validated separately.
