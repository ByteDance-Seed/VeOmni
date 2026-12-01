# Validation

Run the checks matching your change before committing or opening a PR.

## 1. Mechanical Preflight (CPU-Only)

```bash
python .agents/skills/veomni-seed-omni/scripts/preflight.py \
    --configs configs/seed_omni/<Family>/<variant> \
    --docs docs/seed_omni/models/<family>.md \
    --tests tests/seed_omni/modules/<family> \
    --converters veomni/models/seed_omni/modules/<family>
```

Verifies:
- Every launcher YAML parses via `parse_omni_args(OmniArguments)`.
- Referenced `configs/...` paths exist.
- Every `TrainingGraph` / `GenerationGraph` builds cleanly and every node module
  is loaded by the launcher's `modules` YAML.
- Every `load_state_dict` in `convert*.py` passes `assign=True`.
- Test files contain no `state_dict().grad` or `inspect.getsource` assertions
  (and flags file-wide CPU `launch_plan` alongside accelerator-gated code).
- Doc `#L<line>` anchors point to existing files and in-range lines.
- Repo CI scanners (`check_device_api_usage.py`, `check_agent_doc_paths.py`).

## 2. Targeted & Suite Tests

```bash
pytest tests/seed_omni/<target_test>.py -q
pytest tests/seed_omni -q
```

### Test Authoring Rules

- **Falsifiable assertions**: assert gradients on live `named_parameters()`,
  never on `state_dict()` (tensors in `state_dict()` are detached and have
  `.grad is None`). Test behavior (forward/backward/load), not source strings
  via `inspect.getsource`.
- **Accelerator scheduling (`launch_plan`)**: declare per-class or per-test
  `LaunchSpec` when a file mixes CPU and GPU/NPU tests — a file-wide CPU
  `LaunchSpec` hides `CUDA_VISIBLE_DEVICES` and skips accelerator tests in CI.
  Note that `tests/seed_omni` is collected wholesale by GPU/NPU CI manifests.
- **Exercise the real branch**:
  - SP parity tests (`sp_size=2` vs `sp_size=1`) must include media items and
    verify the shard branch actually executed (e.g. `_sp_own_len` or
    `slice_input_tensor` call count).
  - Pre-hook tests must pass a collated multisource batch (including extra keys
    like `ds_idx`, `source_name`).
  - Chat template tests must verify token IDs and supervision labels with the
    real `tokenizer.json`, including multi-turn EOS and generation prompts.
  - Decode/CE tests must run every selectable backend (`eager`, `chunk_loss`,
    `liger_kernel`) on realistic `[1, T, H]` shapes with head bias if present.

## 3. Runtime & End-to-End Checks

- **Checkpoints**: reload via `OmniModel.from_pretrained`, run `OmniHFLayout`
  round-trip (`save_hf_source_checkpoint`), and verify routed buckets load into
  their real destination objects.
- **Training & resume**: run a short train + DCP resume smoke test with
  `train.dyn_bsz: true` when touching preprocessors, hooks, or parallel plans.
- **Inference**: test eager and/or FSDP inference for each supported `infer_type`.
- **Docs**: execute every documented CLI command once, link files/symbols
  instead of `#L` lines, and verify the Sphinx build passes with `-W` if docs
  changed:

  ```bash
  sphinx-build -W -b html docs docs/_build/html
  ```

## 4. Style, CI Gates & Pre-PR Review

```bash
make quality
python3 scripts/ci/docs/check_doc_task_paths.py
python3 scripts/ci/docs/check_agent_doc_paths.py
```

- Run `/veomni-review` before opening or substantially updating a PR.
- Be explicit in the PR summary about anything not executed locally (e.g.
  full upstream-vs-split weight comparison requiring an unavailable checkpoint).
