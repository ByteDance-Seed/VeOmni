# Module Contract, Stubs, and Workflow

Read this before adding or modifying `veomni/models/seed_omni/modules/**`. See
also `docs/seed_omni/usage/adding_a_model.md` and
`docs/seed_omni/design/architecture.md`.

## 1. Module Folder Shape

```text
modules/<family>/<submodule>/
├── configuration.py     # OmniModuleConfig with unique model_type
├── modeling.py          # pure HF-native class + optional in-file InferenceMixin
├── accelerated/
│   ├── __init__.py      # re-exports the accelerated class for the registry
│   ├── accelerated.py   # TrainingMixin / MeterMixin / VeOmniMixin + XxxAccelerated
│   └── packed.py        # optional packed-graph hooks
└── processing.py        # optional ModulePreprocessorBase / processor wrapper
```

- **`modeling.py`**: pure HuggingFace-native, loadable with `from_pretrained` /
  `AutoModel`. When inference-capable, place `InferenceMixin` **before**
  `PretrainedOmniModule`: `class Xxx(InferenceMixin, PretrainedOmniModule)` so
  its `generate()` / `reset_*` / `finalize` methods override no-op defaults.
- **`accelerated/accelerated.py`**: defines `TrainingMixin(TrainingModuleMixin)`,
  optional `MeterMixin(MetricMeterMixin)`, `VeOmniMixin(BaseMixin, TrainingMixin,
  MeterMixin)`, and `class XxxAccelerated(VeOmniMixin, Xxx)`.
- **Registration** (`veomni/models/seed_omni/modules/__init__.py`, keyed by
  `config.model_type`): `OMNI_CONFIG_REGISTRY`, `OMNI_MODEL_REGISTRY`,
  `OMNI_ACCELERATED_MODEL_REGISTRY`, and optional `OMNI_PROCESSOR_REGISTRY`.

## 2. Runtime & Hook Rules

- Graph endpoints and hooks return `dict[str, Any]`.
- **Accept `**kwargs` in pre-hooks**: `WeightedMultiSourceDataset` appends extra
  batch keys (`ds_idx`, `source_name`) and `SeedOmniCollator` forwards the full
  batch to every node. `forward_pre` / `encode_pre` / `decode_pre` must accept
  `**kwargs` (test with a collated multisource batch).
- Use `@pre_forward("<method>")` and `@post_forward("<method>")` when a module
  has multiple graph call-sites.
- Return loss under `"_loss"` (`LOSS_KEY = "_loss"`), reduced to a scalar over
  the module's micro-batch (decode losses reduce over `ps.fsdp_group`; see
  `.agents/knowledge/veomni-seed-omni.md` constraint 2).
- Mutate `ConversationItem` fields in place and return `{"conversation_list": conversation}`.
- Store tokenizers/processors in the owning module subfolder via `get_assets()` /
  `attach_module_assets`. Bind extractors under `_processor` as well as
  `_feature_extractor` so the asset binder and HF exporter persist them.
- In training, every active node executes on every micro-batch: use per-sample
  CPU-preprocessor dummies (with `_OMNI_TOKEN_LEN` set) or `dummy_inputs()` + a
  zero-gradient anchor. Always form zero-row anchors with **`sum() * 0`**, never
  `mean()` (`torch.zeros(0, h).mean()` is `NaN` and `NaN * 0` is `NaN`).
- Keep shared stateless carrier helpers called by both `modeling.py` and
  `accelerated/accelerated.py` as module-level functions in `modeling.py`.
- Verify every auxiliary loss (router load-balancing, VQ loss, etc.) is wired
  into `"_loss"` rather than computed and discarded.
- For fused CE / LM head decode paths: pass head `bias` if the head has one,
  support 3D `[1, T, H]` training shapes (not just 2D `[N, H]`), and handle
  `liger_kernel` / `chunk_loss` / `eager` cleanly.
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

Because `VeOmniMixin` precedes `Xxx` in `XxxAccelerated(VeOmniMixin, Xxx)`'s
MRO, an unguarded `def foo(...): ...` on `TrainingMixin` shadows `Xxx.foo` at
runtime. Put attribute annotations directly on `TrainingMixin`, and guard
typing-only method/property stubs under `if TYPE_CHECKING:`:

```python
from typing import TYPE_CHECKING


class TrainingMixin(TrainingModuleMixin):
    config: XxxConfig
    device: torch.device
    dtype: torch.dtype

    if TYPE_CHECKING:

        def encode_helper(self, x: torch.Tensor) -> torch.Tensor:
            """IDE stub — implemented on :class:`Xxx` in ``modeling.py``."""
            ...
```

## 5. Per-Module Metric Meter

Mix in `MetricMeterMixin` on `VeOmniMixin` (or `MeterMixin`):

- Call `self.metric_meter_set_seqlens("<method>", seqlens)` in `pre_forward`
  **before** the `if sp_size > 1:` slice, using full pre-slice per-sample
  lengths (`OmniEnvironMeter` sums over `dp_group`, excluding SP).
- Implement `estimate_flops(seqlens)` counting only this module's compute.

## 6. Ops Configuration Base

`OmniConfig` and `OmniModuleConfig` inherit `VeOmniPretrainedConfig`
(`docs/design/module_config.md`):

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
| Minimal module A/B (native + accelerated) | `veomni/models/seed_omni/modules/fake_model/fake_module_a/`, `veomni/models/seed_omni/modules/fake_model/fake_module_b/` |
| Minimal configs (train / eager & FSDP infer / graphs) | `configs/seed_omni/fake_model/train/`, `configs/seed_omni/fake_model/infer/` |
| Full multi-module families | `veomni/models/seed_omni/modules/<family>/`, `configs/seed_omni/<Family>/<variant>/` |
