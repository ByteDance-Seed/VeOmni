# Accelerator CI scheduling

GPU and NPU unit/e2e suites use the same case planner, batching logic and device
pool. `suites/gpu.json` and `suites/npu.json` define test selection and conditional
or per-selection environment settings. Resource requirements come from the
launch configuration of each collected case.

```sh
uv run --frozen python -m scripts.ci.accelerator --backend cuda --suite unit --include-conditional
uv run --frozen python -m scripts.ci.accelerator --backend cuda --suite e2e --include-conditional=moe-ep-balance-e2e
uv run --frozen python -m scripts.ci.accelerator --backend cuda --suite e2e
uv run --frozen python -m scripts.ci.accelerator --backend npu --suite unit
uv run --frozen python -m scripts.ci.accelerator --backend npu --suite e2e
uv run --frozen python -m scripts.ci.accelerator --backend cuda --suite unit --collect-only
```

`--backend xpu` schedules workers on Intel GPU, with each worker's lease passed
through `ZE_AFFINITY_MASK`. It reads `suites/xpu.json`, which lists the unit
selections that do not need kernels missing on Intel GPU; it has no e2e
selections yet. CPU cases hide every Intel GPU with an out-of-range mask and
point `UR_ADAPTERS_FORCE_LOAD` at a missing path, because the Level Zero driver
crashes when the mask leaves it no device.

`--backend musa --suite unit` reads `suites/musa.json`. On a Moore Threads host,
set `MUSA_VISIBLE_DEVICES` to the allocated devices before starting the runner.
The distributed tests require two devices. CPU workers receive an empty mask.

GPU/NPU unit and e2e workflows all use parallel dispatch.
GPU/NPU device discovery, owned host IDs, child visibility and logical-rank
mapping are handled by accelerator adapters. NPU assignments stay inside the
runner's existing eight-card slice. Use `--serial` to serialize a local
diagnostic run.

## Adding tests to CI

Update `suites/gpu.json` and/or `suites/npu.json` when a new test file is outside
existing collection scopes. Each manifest contains both unit and e2e selections;
`suite` chooses the job that collects the entry. New functions or parameter
combinations already included by a selection, and files inside collected
directories, need no extra entry. Account for any node-ID or pytest filters.

Keep machine/dependency setup and triggers in workflow YAML. Selection-specific
environment settings use the manifest's `env` field; card requirements come
from the test's launch plan. See [suite manifests](suites/) for the manifest
example. To check collection of a new selection without running it, add
`--collect-only` to a command above.

The `qwen38-channel_loss_callback-unit` selection is present in both
`suites/gpu.json` and `suites/npu.json`. It collects
`tests/trainer/test_channel_loss_callback.py` for the detached channel-loss
callback, packed-source alignment, and local SP/Gloo checks. The existing
`tests/ops` selection also collects chunk-loss observer/offload tests. Consult
the individual case plans, skip conditions, and job logs for the hardware
actually exercised; inclusion in an accelerator suite alone does not prove a
native device run.

## Launch plans

An unmarked case defaults to one card of the selected accelerator backend, or
CPU on a CPU-only runner. A CPU plan reserves no accelerator cards. Mark CPU-only
preprocessing, config checks, eager CPU references and mocked backend tests with
`pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))`. Use a module
`pytestmark` only when every case is CPU-only; mixed files need case-level
markers. Hardware names in test functions do not determine resource allocation.
Multi-card tests expose their existing `nproc`, `world_size` or parallel configuration
through `pytest.mark.launch_plan(provider=...)`. A provider may be a shared
`LaunchSpec`, a `CasePlan`, or a pure function of collected parameters and the
runner's immutable capabilities. Module/class markers can supply a shared plan;
`SequenceParallelTest` obtains its plan from its `world_size` property.

Use the same configuration to launch workers. Missing or undersized plans fail
before a distributed launch. `skipif` describes eligibility and does not declare
a device count. Use `runner_device_count()` for hardware-dependent launch
configuration and eligibility, and the runtime's visible count for indexing
actual devices. See the [launch plan API](launch_plan.py)
and [scheduler tests](../../../tests/ci/test_accelerator.py).

## Execution and isolation

Collection resolves plans with the complete owned device slice. Sequential
launches reserve their maximum; concurrent launches reserve their sum. Cases
with matching resource requirements and source-file fixture affinity are
batched automatically. Fixed per-case weights are 60 seconds for multi-card
cases and 2 seconds for single-card or CPU cases. The default batch target is
120 estimated seconds with at most 64 cases. These weights only control batch
size; they are not runtime predictions or dispatch priorities.

Cases already skipped during collection retain their declared plans. An
over-capacity skipped case uses a skipped-only batch with the complete owned
device slice, preserving import-time visibility without invalidating the queue.
Runnable requests are never reduced to fit.

The queue is stably sorted by card count, largest first, with collection order
preserved among equal requests. Scan the queue and dispatch every batch that
fits the currently free devices, assigning disjoint leases. Smaller work can
backfill idle cards. Once the accelerator queue head has waited 120 seconds,
the next dispatch check pauses admission of later accelerator batches until
the head fits. CPU work has its own concurrency limit. Each batch has an
isolated working directory and cache. Temporary directories use short paths
under `/tmp` so DataLoader Unix socket names stay within the platform limit;
they are cleaned up after the batch, or retained with failure artifacts.
Distributed spawn helpers create a parent-owned TCPStore on port zero and
keep it listening through worker execution and cleanup after spawn returns.
Partial startup failures inside `mp.spawn` rely on the runner's enclosing
process-scope cleanup. Every rank,
including rank zero, connects to that Store rather than rebinding a probed
port. Single-node torchrun commands use `--standalone`; their agents own the
rendezvous and bootstrap Stores. CI keeps agent Store sharing enabled with
`TORCH_DISABLE_SHARE_RDZV_TCP_STORE=0`.

The legacy `find_free_port()` registry still prevents duplicate numbers among
cooperating callers in one run, including default worker environments and
remaining in-process env:// fixtures. It does not reserve an OS socket or
coordinate other runs. New distributed launchers must use a live Store or
standalone agent instead of probing and closing a socket before startup.
Visibility is set before importing torch,
and launch validation checks nproc and child device assignments against the
case plan and lease. Every distributed launch starts fresh workers.

The launcher's owned process group and tracked descendants are drained before
its lease is released, even if the launcher has already exited.
Ctrl-C cancels owned collection/execution subprocesses before the thread pool
waits for callbacks. Cancellation reaches nested worker scopes; process cleanup
still drains each owned group and tracked descendants before releasing its lease.
By default, the first failed pytest phase or worker stops admission and cancels
other running batches in this suite/job. The runner waits for bounded process
cleanup before exiting with failure. It does not wait for those tests to finish.
`--keep-going` records failures and attempts all cases/batches without cancelling
peers. Failure to drain owned processes always stops admission and cancels
running peers, even with `--keep-going`, because the affected worker process
scope cannot be safely reused. `--serial` uses the same failure policy with one batch at a time.
CPU BLAS and compiler threads are bounded.
Explicit CPU cases also scope checkpoint's fallback device to CPU through
fixture setup, execution and teardown, restoring the previous value afterward.
This prevents CPU checkpoint recomputation from querying a registered but
hidden NPU's autocast support.
CPU optimizer defaults use Torch's original capability helper during the same
scope, so torch_npu's foreach policy does not initialize a hidden device.
Explicit optimizer options are preserved, and the vendor helper is restored
when the case ends.
For CPU cases, the worker also temporarily restores Torch's multi-worker
DataLoader iterator constructor from the loaded torch_npu module. The vendor
wrapper queries NPU affinity even for CPU data. Its original patch is restored
after teardown or failure; accelerator cases keep the vendor constructor.
The same CPU scope disables NPU backend registration by the loaded vendor
Inductor registry, restoring its previous policy afterward. CPU graphs still
compile with Inductor; accelerator cases keep normal NPU registration.
CPU cases initialize a missing built-in CPU device-op override as well. This
handles Torch 2.10's partially populated registry after importing torch_npu,
while preserving existing CPU and vendor overrides.

## Results and local commands

Results are written under `outputs/accelerator-ci/{unit,e2e}`, including on
failure. CI workflows retain progress and failure diagnostics in the Actions
console log; they do not upload the output directory as a GitHub artifact.
Full result files are available in the job workspace while it exists.
Use a fresh `--output-dir` for each local measurement.
Result files include full case inventory, resolved plans, batches, device
assignments, per-case timings/outcomes, logs, JUnit XML, and the suite's
elapsed wall time. Sum of batch
or case durations is not elapsed wall time when work overlaps. Measured timings,
including `durations.json`, are reporting artifacts and are not scheduling inputs.

Manifest selection numbers run consecutively from one across each file,
including both unit and e2e entries. Keep the existing order when renumbering.
The GPU manifest has unit entries 01–58 and e2e entries 59–61. The NPU
manifest has unit entries 01–39 and e2e entries 40–41.
Foreground case statuses use `[unit-09-case-0001][STATUS][devices=0,1,2,3] nodeid`
(or `[e2e-59-case-0001]` and `[devices=cpu]`). The entry ID comes from the
manifest: `09-unit` becomes `unit-09`, `npu-e2e-40` becomes `e2e-40`, and
the GPU CI planner selection `55-unit` becomes `unit-55`. Each case gets a
one-based, four-digit index within
its entry's collected inventory, including parameterized cases. This index is
independent of batching, card-count sorting and parallel completion order.
All batches from one entry share its entry ID; no batch number is shown.

`START` / `DONE` are batch-level statuses: they use the entry ID, file and case
count. `RUN`, case outcomes, and running-case heartbeats use the full case ID
and pytest node ID, including parameters. Outcome statuses include
`(completed/total)` across the suite; cancelled cases do not advance this
counter. `RUNNING` heartbeats include elapsed batch time every 30 seconds.
Collection uses the entry ID; final summaries use `[unit]` / `[e2e]`. Both use
`[devices=-]` because they do not describe an individual device lease. Internal
batch names and artifact filenames are unchanged. Execution records carry the
entry `display_id`; aggregated `cases.json` carries each case's full
`display_id` for locating outcomes by their foreground IDs.

```text
[unit-09][START][devices=cpu] tests/foo/test_bar.py (cases=2)
[unit-09-case-0001][RUN][devices=cpu] tests/foo/test_bar.py::test_a
[unit-09-case-0001][PASSED (12/4508)][devices=cpu] tests/foo/test_bar.py::test_a
[e2e-59-case-0001][FAILED (3/120)][devices=0,1,2,3] tests/e2e/test_parallel.py::test_alignment
    ... traceback ...
```

Failures print the node ID and pytest traceback summary (up to 200 lines),
followed by the complete failed worker's combined stdout/stderr. GitHub Actions
places this output in a collapsible group labelled with the manifest entry ID;
local runs print it inline. This preserves training-rank tracebacks and torchrun
errors that precede pytest's outer `CalledProcessError`. The full worker log is
read and written in one call after worker cleanup; successful batches keep
compact progress output. GitHub Actions also receives an error annotation. Cancelled
batches are labelled separately from failed tests. The final summary reports
outcomes, failed/cancelled batches, batches never started and the first failure.

When a worker is cancelled before pytest writes its final results, the runner
saves observed outcomes in a partial results artifact. Cases interrupted while
running are marked `cancelled`; never-started cases are not counted as executed.
JUnit output is retained when pytest had time to write it. Partial runs are
failures and are not complete CI coverage measurements.

`--collect-only` writes the inventory and batch plan without running tests.
`--only` selects comma-separated manifest entries. `--pytest-arg` passes an
argument through collection and execution. `run_suite.sh` checks paths changed since
the workflow's base SHA for GPU and NPU unit and E2E jobs. GPU unit CI selects
Qwen3.5 GDN independently on sequence-parallel or Qwen3.5 changes. The EP unit
tests and the EP4 and checkpointed EP2 comparisons cover MoE/EP, Qwen3.5-MoE, the balance configuration and model setup,
the metrics callback, the test trainer, the runner and the active backend's
manifest. An unavailable base selects all applicable groups. Repeat
`--include-conditional=NAME` to add specific groups to the default selections or use
`--include-conditional` to add all conditional groups. A name must match a
conditional entry in the selected backend and suite.

## Small integration fixtures

`tests/toy_config/` is the shared fixture set for local tests and CI. Tests load
the canonical `*_toy/config.json` paths directly, with no environment-specific
copies or path rewriting. See the [toy config guide](../../../tests/toy_config/README.md)
for fixture selection and constraints. Processor assets stay alongside their configs.

These configs preserve model families, expert counts/top-k, backend selection,
parallel world sizes and data shapes. Qwen3.5 retains three linear-attention
layers plus full attention, and DeepSeek-V3 retains dense plus MoE layers.
Multimodal fixtures retain their token IDs, vocabularies and RoPE dimensions;
text-only fixtures use vocabularies of 4096. Qwen3-MoE retains four MoE
layers for the LoRA per-layer EP slicing assertions. Vision/audio widths are matched to
the text connectors. Existing numerical tolerances and checkpoint/optimizer
round-trip assertions are unchanged. GPU and NPU e2e suites each include one
Wan alignment invocation. Qwen3-MoE EP1/2/4 saveload cases on four cards check HF export
alongside DCP/optimizer restoration and independent CLI DCP-to-HF verification.

Fused checkpoint formats also require distinguishable weight layouts: for
Qwen3-VL-MoE, keep expert intermediate width different from hidden width, and
keep twice the intermediate width different from hidden width. A square
projection deliberately raises instead of guessing whether to transpose it.

## Module layout

| Module | Responsibility |
|---|---|
| `__main__.py` | Shared command-line entry point |
| `runner.py` | Collection, dispatch and result aggregation |
| `reporting.py` | Foreground progress, failure diagnostics and partial outcomes |
| `launch_plan.py` | Pure launch descriptions and runner capabilities |
| `batching.py` | Fixed-weight batching and card-count ordering |
| `scheduler.py` | Disjoint device leases, greedy dispatch and draining |
| `pytest_plugin.py` | Case inventory, launch validation and pytest results |
| `runtime/devices.py` | GPU/NPU probing and child visibility |
| `runtime/workers.py` | Workspaces, interruptible thread pools, subprocess timeouts and scoped cleanup |
| `runtime/ports.py` | Live spawn rendezvous servers and legacy cooperative port allocation |
| `suites/gpu.json`, `suites/npu.json`, `suites/xpu.json`, `suites/musa.json` | Unit/e2e selections and environment settings |

CPU scheduler tests live in `tests/ci/` and are selected by every manifest.
Documentation checks are separate; see the [CI tool index](../README.md).
