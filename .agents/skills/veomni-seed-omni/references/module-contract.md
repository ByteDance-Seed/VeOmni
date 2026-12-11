# Module Contract, Stubs, and Workflow

Read this before adding or modifying `veomni/models/seed_omni/modules/**`. See
also `docs/seed_omni/usage/adding_a_model.md` and
`docs/seed_omni/design/architecture.md`.

## 1. Module Folder Shape

```text
modules/<family>/<submodule>/
├── configuration.py     # OmniModuleConfig with unique model_type
├── modeling.py          # the module class: weights, forward, generate, training hooks
├── packed.py            # optional packed-graph hooks (a mixin the class inherits)
└── processing.py        # optional ModulePreprocessorBase / processor wrapper
```

- **`modeling.py`**: one class holding everything. Bases, in order:
  `class Xxx(TrainingMixin, BaseMixin, MetricMeterMixin, InferenceMixin,
  PretrainedOmniModule)`.
  - `InferenceMixin` (in-file) comes **before** `PretrainedOmniModule` so its
    `generate()` / `reset_*` / `finalize` override the no-op defaults.
  - The training mixins come **before** `PretrainedOmniModule` too, so their
    `pre_forward` / `post_forward` / `estimate_flops` win over `nn.Module`
    defaults. A local `TrainingMixin(TrainingModuleMixin)` defined in the same
    file and listed as a base is the convention; its position in `modeling.py`
    does not matter for dispatch (only the base list does), but define it above
    the class for readability.
  - Do **not** create an `accelerated/` directory or an `XxxAccelerated` class.
    There is one class per module.
  - Do **not** create a family-level `carrier.py` side-channel module. Keep
    per-item metadata key constants in the producing submodule.
- **Registration** (the module's own `__init__.py`, keyed by
  `config.model_type`): `OMNI_CONFIG_REGISTRY`, `OMNI_MODEL_REGISTRY`, and
  optional `OMNI_PROCESSOR_REGISTRY`. There is no accelerated registry.

## 2. Runtime, Handoff & Hook Rules

- Graph endpoints and hooks return `dict[str, Any]`.
- **Accept `**kwargs` in pre-hooks and FSM endpoints**: `WeightedMultiSourceDataset`
  appends extra batch keys (`ds_idx`, `source_name`), `SeedOmniCollator` forwards
  the full batch to every node, and `GenerationGraph` passes the full `ctx` dict.
  `forward_pre` / `encode_pre` / `decode_pre` and `generate*` endpoints must
  accept `**kwargs` (test with a collated multisource batch).
- **Inter-module state handoff (explicit `batch` / `ctx`, never `carrier.py` or `conversation_list[0][0].meta`)**:
  - `ConversationItem.value` / `meta` carries **per-item modality payloads and immutable CPU item metadata** (`_OMNI_TOKEN_LEN`, `labels`, per-item CPU geometry or raw IDs).
  - **Training auxiliary activations and handoff state** flow through SeedOmni's native `batch` dict: producer `post_forward` returns `{"conversation_list": conv, "<key>": value}` (`TrainingGraph` runs `batch.update(outputs)`), and consumer `pre_forward` declares explicit keyword parameters (`<key>=None, **kwargs`). For a single-consumer handoff, the consumer's `post_forward` clears `<key>` to `None` so activations are freed immediately; for fan-out graphs where one producer feeds multiple consumers, assign a distinct key per consumer (so each consumer clears only its own key and reordering graph edges cannot drop another consumer's input).
  - **Inference FSM step state** flows through the FSM `ctx` dict via explicit keyword arguments and return dict keys on `generate*` endpoints (`OmniModel._run_generation_node` runs `ctx.update(out)`).
  - **Never** stash batch-level tensors or FSM step state onto `conversation_list[0][0].meta` or introduce a `carrier.py` anchor helper.
- **`generate()` MUST delegate through `self.forward(...)`**:
  - `call_graph_endpoint` enters non-`forward` endpoints via `wrapped.__call__` (running root FSDP/DDP hooks) and temporarily restores `raw.forward` so the endpoint can call `self.forward(...)` without recursing into `self(...)`.
  - Every compute module's implemented **compute-performing** generation/FSM endpoints (`generate()` or custom compute endpoints) must delegate through `self.forward(...)` (or `self.encode()`/`self.decode()` on `TextEncoder`) so training and inference share one compute path; calling `self.child.forward(...)` or reading sharded weights directly can also skip nested wrap-unit hooks (whereas `self.child(...)` still diverges from the module's shared forward). Verify delegation with a spy test on each compute-performing endpoint, and verify wrapped dispatch (including for state-only FSM endpoints that do not run model compute) through `call_graph_endpoint` / `wrapped.__call__`.
  - Every **text-emitting** FSM endpoint must enforce both stop tokens and `generation_kwargs.get("max_new_tokens")` per emitted token (truncating multi-token steps to the remaining budget) before emitting `FSM_SIGNAL_KEY`. Note that the FSM loop itself also counts every graph pass across all states against `max_new_tokens` (`modeling_omni.py`), except when pass 1 emits no artifact (prompt prefill), which increments the pass limit by 1; a non-text decoder's modality-specific step/frame budget does not exempt later states from that global pass cap.
- **Cross-device safety**: in `pre_forward`, `forward`, and `generate`, move incoming cross-module **floating-point** activations to `(self.device, self.dtype)`, and move **integer and boolean** tensors (indices, lengths, masks) to `self.device` only — never cast integer or boolean tensors to `self.dtype`.
- **Zero implicit host-device syncs**:
  - Keep control-flow and shape metadata (sequence lengths, geometric grids, supervised target counts) on CPU **before** calling `.to(device, non_blocking=True)`.
  - Never read device tensors back to Python (`.tolist()`, `.item()`, or GPU scalar conditions) inside `pre_forward`, `forward`, loss helpers, or `generate` metadata preparation.
- Use `@pre_forward("<method>")` and `@post_forward("<method>")` when a module
  has multiple graph call-sites.
- **Losses & `_loss_tokens`**:
  - Return loss under `"_loss"` (`LOSS_KEY = "_loss"`), reduced to a scalar over
    the module's micro-batch (decode losses reduce over `ps.fsdp_group`; see
    `.agents/knowledge/veomni-seed-omni.md` constraint 2).
  - For modules emitting multiple loss terms, return matching
    `{loss_name: tensor}` dicts for both `"_loss"` and `"_loss_tokens"` (each
    count summed over the exact same reduction group as its loss) and implement
    `count_loss_tokens(self, method, micro_batches)` for
    `train.loss_reduction="token_mean"` across `num_micro_steps > 1`
    (`docs/seed_omni/mixins/loss_tokens.md`).
- **Per-module freezing & custom storage dtypes**:
  - Use the standard `freeze: bool` config field + `freeze_model(self)` hook
    called by `OmniModuleRuntime` rather than inventing model-specific
    `freeze_<name>` config aliases for an independently freezable module.
  - `OmniModuleRuntime` calls `freeze_model()` **before** `_build_parallelized_model()`,
    where `mixed_precision.enable=True` runs `model.float()`. If a frozen module
    supports a custom parameter storage dtype, enforce it across/after
    parallelization: under per-module wrapping (`fsdp_scope='module'`), override
    `build_parallelize_model(weights_path=..., args=...)` using
    `torch.utils.swap_tensors` on `DTensor` shards (never mutating
    `DTensor.data`).     Note that during training, `fsdp_scope='module'` with `fsdp_mode='fsdp2'`
    still calls `fully_shard` on frozen online modules (only frozen DDP,
    custom parallelization, or inference `eager` mode leaves them unwrapped),
    and composed wrapping (`fsdp_scope='model'`) bypasses per-module
    `build_parallelize_model`, wraps all online children, and rejects eager
    children — so modules needing custom frozen storage dtypes must restore
    them post-wrap or use per-module `build_parallelize_model` under
    `fsdp_scope='module'`.
- **Custom ops & kernels**:
  - Register missing or custom kernels through `/veomni-new-op` (`VeomniOp`)
    and dispatch strictly from `self.config.ops_config`. Never inline ad-hoc
    kernel wrappers, `inspect.unwrap` workarounds on upstream kernels, or
    untested accelerator backends inside module `modeling.py`.
- Mutate `ConversationItem` fields in place and return `{"conversation_list": conversation}`.
- Store tokenizers/processors in the owning module subfolder via `get_assets()` /
  `attach_module_assets`. Bind extractors under `_processor` as well as
  `_feature_extractor` so the asset binder and HF exporter persist them.
- In training, every active node executes on every micro-batch: use per-sample
  CPU-preprocessor dummies (with `_OMNI_TOKEN_LEN` set) or `dummy_inputs()` + a
  zero-gradient anchor. Always form zero-row anchors with **`sum() * 0`**, never
  `mean()` (`torch.zeros(0, h).mean()` is `NaN` and `NaN * 0` is `NaN`).
- Keep shared stateless carrier helpers as module-level functions in `modeling.py`.
- Verify every auxiliary loss (router load-balancing, VQ loss, etc.) is wired
  into `"_loss"` rather than computed and discarded.
- For fused CE / LM head decode paths: pass head `bias` if the head has one,
  support 3D `[1, T, H]` training shapes (not just 2D `[N, H]`), count
  supervised tokens on CPU in `decode_pre` to route zero-count spans to the
  eager fallback without a GPU sync, and handle `liger_kernel` / `chunk_loss` /
  `eager` cleanly.
- Attention-owning wrappers should declare `_supports_sdpa` / `_supports_flash_attn`
  truthfully so default attention selection does not silently fall back to
  `eager`. Only attention-free modules (e.g. `TextEncoder`) may override
  `_check_and_adjust_attn_implementation` to accept the canonical selection.

## 3. Precision & LoRA Rules

- **Flow-matching / diffusion precision**: keep noise sampling, timestep/sigma
  schedules, and latent interpolation in FP32 to prevent BF16 discretization
  drift.
- **FP32 coordinate inputs**: modules receiving float position coordinates
  (e.g. TMRoPE/M-RoPE coordinates) under mixed precision must set
  `cast_forward_inputs: false` in their FSDP2 mixed-precision config so
  coordinates are not cast to BF16 before RoPE.
- **LoRA-wrapped embeddings/heads**: use `getattr(module, "base_layer", module).weight`
  only for metadata inspection (`.device`, `.dtype`, `.shape`). For forward
  computation (custom lookups, projections, tied-head decode), call the wrapped
  module or an adapter-aware equivalent rather than reading `base_layer.weight`
  directly, which would drop the unmerged LoRA contribution and its gradient.

## 4. IDE Type Stubs on `TrainingMixin`

A module-local `TrainingMixin` is a real base of the module class, listed before
`PretrainedOmniModule`. An unguarded `def foo(...): ...` there still shadows the
module's own `foo` at runtime, so put attribute annotations directly on
`TrainingMixin` and guard typing-only method/property stubs under
`if TYPE_CHECKING:`:

```python
from typing import TYPE_CHECKING


class TrainingMixin(TrainingModuleMixin):
    config: XxxConfig
    device: torch.device
    dtype: torch.dtype

    if TYPE_CHECKING:

        def encode_helper(self, x: torch.Tensor) -> torch.Tensor:
            """IDE stub — implemented on :class:`Xxx` in the same ``modeling.py``."""
            ...
```

## 5. Per-Module Metric Meter

Mix `MetricMeterMixin` into the module class (or into a `MeterMixin` it
inherits):

- Call `self.metric_meter_set_seqlens("<method>", seqlens)` in `pre_forward`
  **before** the `if sp_size > 1:` slice, using full pre-slice per-sample
  lengths (`OmniEnvironMeter` sums over `dp_group`, excluding SP).
- Implement `estimate_flops(seqlens)` counting only this module's compute.

## 6. Ops Configuration Base

`OmniConfig` and `OmniModuleConfig` inherit `VeOmniPretrainedConfig`
(`veomni/models/CONTRACT.md`):

- Forward `ops_implementation` to `super().__init__` in custom constructors.
- Declare `sub_configs = {"<name>": <Cfg>}` on top-level configs wrapping nested
  HF configs so `attn_implementation` and VeOmni config adaptation propagate
  recursively.
- Use `get_veomni_config_class` when constructing an adapted native schema
  directly.
- `OmniModel` treats root ops as inheritance defaults and validates effective
  selections on each independently built module.

## 7. Live References

| Need | Path |
|---|---|
| Minimal module A/B | `veomni/models/seed_omni/modules/fake_model/fake_module_a/`, `veomni/models/seed_omni/modules/fake_model/fake_module_b/` |
| Minimal configs (train / eager & FSDP infer / graphs) | `configs/seed_omni/fake_model/train/`, `configs/seed_omni/fake_model/infer/` |
| Full multi-module families | `veomni/models/seed_omni/modules/<family>/`, `configs/seed_omni/<Family>/<variant>/` |
