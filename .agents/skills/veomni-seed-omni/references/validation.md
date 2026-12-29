# Validation

Run the checks matching your change before committing or opening a PR.

## 1. Targeted & Suite Tests

```bash
pytest tests/seed_omni/<target_test>.py -q
pytest tests/seed_omni -q
```

### Canonical Test File Layout

Organize every model family under `tests/seed_omni/modules/<family>/` using the
standard 3-file layout (matching `janus`, `qwen3_moe`, `qwen3vl`, `qwen3omni`,
and `deepseek_v41`) rather than fragmenting into 5–6 ad-hoc files:

| File | Scope |
|---|---|
| `test_<family>_modules.py` | Submodule hooks (`**kwargs`), compute-endpoint delegation spy + wrapped dispatch, packed multi-sample isolation, multi-loss & zero-supervision fallback, inference stopping, CPU-side metadata |
| `test_<family>_hf_layout.py` | `route()` module-key round-trip (`route(source_key(module, key)) == (module, key)`) & unknown-key rejection, `validate_module_state()`, real-module load (`assign=True`), independent-fixture export/row-crop round-trips |
| `test_<family>_accel_align.py` | Shipped launcher/graph YAML parsing + `GenerationGraph` execution, `OmniModuleRuntime` freeze/parallel hooks, `sp_size=2` vs `sp_size=1` parity (with media items, plus SP `generate()` if supported) |
| `test_<family>_chat_template.py` | *(Optional)* Token-ID & supervision-label parity against upstream Jinja using the real `tokenizer.json` |

### Test Authoring Rules

Follow `tests/AGENTS.md` (keep test diffs proportional, fold edge cases into
`@pytest.mark.parametrize`, declare `LaunchSpec(device="cpu")` on pure-CPU test
files, and reuse shared helpers/fixtures instead of copy-pasting multi-hundred-line
fake models, tokenizers, or alignment harnesses across families; never commit
local-checkpoint `pytest.skip` tests or `importlib` script tests).

- **Falsifiable assertions**: assert gradients on live `named_parameters()`,
  never on `state_dict()` (tensors in `state_dict()` are detached and have
  `.grad is None`). Test behavior (forward/backward/load), not source strings
  via `inspect.getsource`.
- **No tautological fixtures**: construct source checkpoints independently of
  the export helper under test; when weights are dimension-padded, exercise
  uneven `padded_rows > logical_rows` and verify saved row values/order.
- **Accelerator scheduling (`launch_plan`)**: set module-level
  `pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))` as
  the default on pure-CPU and mixed files, and override only GPU/NPU cases with
  function-level `@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))`
  (or `nproc=N`; `item.get_closest_marker("launch_plan")` honors per-test
  overrides and prevents unmarked CPU tests from silently leasing an accelerator).
  Note that `tests/seed_omni` is collected wholesale by GPU/NPU CI manifests.
- **Exercise the real branch**:
  - Pin compute-performing inference endpoints with a delegation spy (`forward`,
    or `encode`/`decode` on `TextEncoder`) and test wrapped dispatch (for both
    compute and state-only FSM endpoints) via `call_graph_endpoint` /
    `wrapped.__call__`.
  - Test shipped `infer/graph_infer*.yaml` FSMs directly through
    `GenerationGraph` / `OmniModel.generate()`.
  - Verify per-module freezing and custom frozen storage dtypes through
    `OmniModuleRuntime`, not only via standalone method calls.
  - SP parity tests (`sp_size=2` vs `sp_size=1`) must include media items and
    verify the shard branch actually executed (e.g. `_sp_own_len` or
    `slice_input_tensor` call count).
  - Pre-hook tests must pass a collated multisource batch (including extra keys
    like `ds_idx`, `source_name`).
  - Chat template tests must verify token IDs and supervision labels with the
    real `tokenizer.json`, including multi-turn EOS and generation prompts.
  - Decode/CE tests must run every selectable backend (`eager`, `chunk_loss`,
    `liger_kernel`) on realistic `[1, T, H]` shapes with head bias if present,
    plus an all-ignored zero-supervised microbatch case.

## 2. Config, Runtime & End-to-End Checks

- **Configs & graphs**: parse every new or edited launcher YAML via
  `parse_omni_args(OmniArguments)`, confirm all referenced `configs/` paths
  exist, and verify every `TrainingGraph` / `GenerationGraph` builds cleanly
  with all node modules loaded by its paired `modules.yaml`.
- **Checkpoints**: reload via `OmniModel.from_pretrained`, run `OmniHFLayout`
  round-trip (`save_hf_source_checkpoint`), confirm converter `load_state_dict`
  calls pass `assign=True`, and verify routed buckets load into their real
  destination objects.
- **Training & resume**: run a short train + DCP resume smoke test with
  `train.dyn_bsz: true` when touching preprocessors, hooks, or parallel plans.
- **Inference**: test eager and/or FSDP inference for each supported `infer_type`.
- **Docs**: execute every documented CLI command once, link files/symbols
  instead of fragile `#L<line>` anchors, and verify the Sphinx build passes
  with `-W` if docs changed:

  ```bash
  sphinx-build -W -b html docs docs/_build/html
  ```

## 3. Style, CI Gates & Pre-PR Review

```bash
make quality
python3 tests/special_sanity/check_device_api_usage.py -d veomni
python3 tests/special_sanity/check_device_api_usage.py -d tasks
python3 tests/special_sanity/check_device_api_usage.py -d tests
python3 scripts/ci/docs/check_doc_task_paths.py
python3 scripts/ci/docs/check_agent_doc_paths.py
```

- Run `/veomni-pr` before opening or substantially updating a PR.
- Be explicit in the PR summary about anything not executed locally (e.g.
  full upstream-vs-split weight comparison requiring an unavailable checkpoint).
