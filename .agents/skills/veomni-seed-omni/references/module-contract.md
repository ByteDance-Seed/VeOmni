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
  and `GenerationGraph` forward extra `batch` / `ctx` keys to every node (test
  with a collated multisource batch).
- **Two-channel state handoff**: keep per-item payloads and CPU metadata on
  `ConversationItem`; pass training cross-module auxiliary activations via
  explicit `batch` keys (distinct per consumer on fan-out so each consumer
  clears its own key to `None`) and inference activations / FSM step state via
  explicit `ctx` keys. Never create a `carrier.py` side-channel or stash
  batch/step state on `conversation_list[0][0].meta`.
- **Single compute path & wrapped dispatch**: `call_graph_endpoint`
  (`veomni/models/seed_omni/utils/dispatch.py`) routes non-`forward` endpoints
  through `wrapped.__call__` and restores `raw.forward` inside the body. Route
  compute-performing generation/FSM endpoints through `self.forward(...)` (or
  `encode()`/`decode()` on `TextEncoder`) so training and inference share one
  path and nested wrap-unit hooks are not bypassed by direct `.forward()` /
  raw-weight calls.
- **Inference budgets & stopping**: text-emitting endpoints enforce stop tokens
  and `generation_kwargs.get("max_new_tokens")` per emitted token; check
  `veomni/models/seed_omni/modeling_omni.py` (`_generate_fsm`) for how the FSM
  pass cap interacts with multi-state graphs and silent prefill passes.
- **Cross-device & zero-sync discipline**: move incoming floating-point
  activations to `(self.device, self.dtype)` and integer/boolean tensors to
  `self.device` only. Compute sequence lengths, geometry, and supervision
  counts on CPU before `.to(device, non_blocking=True)` — never read device
  tensors back to Python in hooks or loss branching.
- Use `@pre_forward("<method>")` and `@post_forward("<method>")` when a module
  has multiple graph call-sites.
- **Losses & `_loss_tokens`**: return loss under `"_loss"` (reduced over
  `ps.fsdp_group` for decode losses; see `.agents/knowledge/veomni-seed-omni.md`
  constraint 2). Multi-loss modules return matching `{loss_name: tensor}` dicts
  for `"_loss"` and `"_loss_tokens"` and implement `count_loss_tokens(...)`
  (`docs/seed_omni/mixins/loss_tokens.md`).
- **Per-module freezing & custom storage dtypes**: use standard `freeze: bool`
  + `freeze_model(self)`. Because `OmniModuleRuntime` calls `freeze_model()`
  before parallelization (`mixed_precision` runs `model.float()`; see
  `veomni/models/seed_omni/omni_module_runtime.py` &
  `veomni/models/seed_omni/omni_model_runtime.py`), any module preserving a
  custom frozen storage dtype must enforce it across/after parallelization
  using `torch.utils.swap_tensors` on the converted `DTensor` parameter (not
  its local shard or `.data`) and account for `fsdp_scope`.
- **Custom ops & kernels**: register missing or custom kernels through
  `/veomni-new-op` (`VeomniOp`) and dispatch from `self.config.ops_config`
  instead of inline kernel wrappers or `inspect.unwrap` workarounds.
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
