# Validation

Use the narrowest validation that proves the changed surface, then broaden.
"Proves" is the operative word: a test that passes whether or not your fix is
present proves nothing, and the review record is full of them
(`review-defect-taxonomy.md` §B).

## 1. Mechanical preflight (no accelerator needed)

```bash
python .agents/skills/veomni-seed-omni/scripts/preflight.py \
    --configs configs/seed_omni/<Family>/<variant> \
    --docs docs/seed_omni/models/<family>.md \
    --tests tests/seed_omni/modules/<family> \
    --converters veomni/models/seed_omni/modules/<family>
```

Covers, in a few seconds each:

- **Launcher parsing** through the real `parse_omni_args` — a stale schema key
  is rejected here, before any model config is migrated.
- **Referenced config paths** — a launcher naming a modules file or graph that
  does not exist. Runtime inputs (`data.train_path`, `model.model_path`) are
  placeholders in shipped configs and are not required to exist.
- **Graph ↔ modules coherence** — builds every training DAG and generation FSM
  and requires each endpoint's module to be in the modules file. A recipe whose
  `infer_type` needs modules the recipe does not load fails here. A training-only
  launcher (`training_task: offline_*`) is exempt from its inference graphs.
- **Doc `#L` anchors** — out-of-range links, and missing anchor targets.
- **Test hygiene** — `state_dict().grad` reads and `inspect.getsource`
  assertions fail; a file-wide CPU lease beside device-gated code is reported as
  a `CHECK` line, because whether it is a defect depends on whether that case
  executes a kernel or only asserts a config value.
- **Converter loads** — every `load_state_dict` in a `convert*.py` needs
  `assign=True`, or it silently no-ops onto `meta` parameters.
- **CI scanners** — `check_device_api_usage.py` over `veomni`, `tasks`, `tests`,
  and `check_agent_doc_paths.py`.

## 2. Graph inspection

Beyond what preflight asserts:

- Training sources are expected carrier/data entry nodes.
- All sinks flow to `end`; no cycles.
- Generation states use valid `module_signal` or `default` transitions, and
  `default` is last.
- **No endpoint repeats within one FSM state body.** `iter_nodes` runs each
  endpoint once per body, so a second `backbone.generate` in the same body is
  silently dropped. Express a second pass as its own state.
- The body order matches the data dependency, not just the topology: a backbone
  node listed before the node that prepares its inputs consumes stale state.

## 3. Focused runtime checks

- Import the module and config directly; build the target `OmniConfig`.
- Run the smallest unit or smoke test for the module.
- Feed a **collated multisource batch** (`ds_idx` / `source_name` present) to
  each training hook, since that is the shape the shipped config produces.
- Cover the absent-modality path: `is_dummy=True` items on every encoder, and a
  zero-row slice for each SP branch (assert the result is finite, not NaN).

## 4. Numerical parity, when anything is sharded or fused

For each module with `sp_size > 1`: `sp_size=2` vs `sp_size=1`, comparing loss,
every gradient, and one optimizer step. Read gradients from
`named_parameters()` — `state_dict()` is detached, so a comparison built on it
runs over empty dicts and always passes. Assert the key sets match before
comparing.

For each selectable fused kernel (`chunk_loss`, `liger_kernel`, …): finite loss,
a gradient on the head **and its bias**, equality with eager, on the shape
training really supplies (`[1,T,H]`, not a 2-D probe), and on a device where the
case actually runs.

## 5. Mutation check every fix

Revert the fix, run the test, watch it fail, restore. If it does not fail, the
test is decoration. State the mutation in the PR when it is the only evidence
that a fix works.

## 6. Broader checks

```bash
pytest tests/seed_omni -q
make quality
```

Confirm your new cases **ran**. A skipped case reports as green in some
summaries and hides the exact defect it was written for.

## 7. The CI gates a model port can trip

Preflight runs the first two; the rest are yours to check.

| Gate | What trips it | How to check |
|---|---|---|
| `device_api_check` | a literal `torch.cuda.*` / `"cuda"` in module, task or test code | run by preflight; use `veomni.utils.device` helpers instead |
| `check_agent_doc_paths` | a repo path or `/skill-name` in `.agents/**` that does not exist | run by preflight |
| `check_pr_lint` (`make quality`) | ruff check + format | `make quality` |
| `check_docs` | a new page not registered in `docs/index.md`, or any unresolved cross-reference — the build runs with `-W` | `make -C docs html SPHINXOPTS=-W` |
| `check_doc_task_paths` | a `tasks/*.py` path inside a doc shell fence that does not exist | `python scripts/ci/docs/check_doc_task_paths.py` |
| `check_pr_title` | title not `[{modules}] {type}: {description}` | see `.github/workflows/check_pr_title.yml`; `omni` is a valid module |
| GPU / NPU unit suites | a test file **outside** a collected directory is invisible | `tests/seed_omni` is collected wholesale in `scripts/ci/accelerator/suites/{gpu,npu}.json`, so a new file under it needs no manifest edit — confirm with `rg -n "tests/seed_omni" scripts/ci/accelerator/suites/*.json` |
| Review gate | — | run `/veomni-review` before opening the PR |

A test that pins `LaunchSpec(device="cpu")` reserves no card: it will not exercise
anything hardware-specific, so a fused-kernel or FlashAttention path needs its own
case with an accelerator plan. A port that passes only on CPU leases has not
verified its backends.
