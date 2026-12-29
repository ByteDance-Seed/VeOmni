---
name: veomni-new-model
description: "Integrate a new model (Dense LLM, MoE, VLM, DiT) into VeOmni, update standalone `veomni/models/transformers/<m>/modeling_<m>.py`, or adapt an existing GPU model to Ascend NPU."
---

# New Model & GPU-to-NPU Model Adaptation

Read `veomni/models/CONTRACT.md` (plus `veomni/distributed/CONTRACT.md` for EP/SP and `veomni/data/CONTRACT.md` for VLM/DiT) before editing code.

## Reference Routing

| Model Family / Task | Reference |
|---|---|
| Dense LLM & Ascend NPU adaptation | `references/dense_llm.md` |
| MoE models, `ParallelPlan`, EP, Muon, router replay | `references/moe_ep.md` |
| VLM / Omni multimodal wrappers & metadata precompute | `references/vlm.md` |
| Diffusion Transformers (`veomni/models/diffusers/`) | `references/dit.md` |

## Workflow

1. **Inspect source & pick route**: Record upstream revision, component roles (trainable vs frozen), checkpoint format, and loss semantics.
   - HF-derived models: author **one** standalone `veomni/models/transformers/<m>/modeling_<m>.py` with `# Upstream-Module:` and `# Base-Transformers-Version:` headers. Never split into `_gpu`/`_npu` files.
   - Diffusion backbones: place under `veomni/models/diffusers/<m>/`.
   - SeedOmni V2 composed models: use `/veomni-seed-omni` instead.
2. **Implement modeling & lazy registration**:
   - Subclass `VeOmniPreTrainedModel` (`veomni/models/modeling_base.py`) and register checkpoint conversion / LoRA mapping hooks.
   - Bind instance-local `VeomniOp` handles from `self.config.ops_config`; never import specific kernel modules directly in modeling. Gate rare structural NPU differences with `IS_NPU_AVAILABLE` (never `not IS_CUDA_AVAILABLE`).
   - Register config/modeling/processor in `<m>/__init__.py` without eagerly importing `modeling_<m>.py` at module top level, and add `<m>` to the explicit subpackage import list in `veomni/models/{transformers,diffusers}/__init__.py` (for new HF-derived `modeling_<m>.py` files, also bump `_EXPECTED_HF_MODEL_COUNT` in `tests/models/transformers/test_generated_modeling_imports.py`).
3. **Audit checkpoint & Muon grouping on CPU**:
   Verify zero missing/unexpected/mismatched keys, valid `ParallelPlan`, and ensure custom 2D router gates, indexers, or score heads are routed to AdamW rather than `DistributedMuon` (`veomni/optim/muon.py`).
4. **Integrate data & config**:
   - Reuse transforms/collators in `veomni/data/`; add a training YAML under `configs/{text,multimodal,dit}/`.
   - Prefer `TextTrainer`, `VLMTrainer`, or `DiTTrainer` and runtime-owned `ModelCheckpointManager`.
5. **Validate in increasing cost order** (choose the test dir, task script, and config matching your family: `text`, `vlm`, or `dit`):
   ```bash
   make quality && make check-agent-docs
   python3 tests/special_sanity/check_device_api_usage.py -d tasks && python3 tests/special_sanity/check_device_api_usage.py -d veomni && python3 tests/special_sanity/check_device_api_usage.py -d tests
   pytest tests/models/transformers/test_generated_modeling_imports.py tests/models/base/test_auto_registry.py
   pytest tests/models/transformers/<family>/   # or: pytest tests/models/diffusers/test_<model>.py
   bash train.sh tasks/train_{text,vlm,dit}.py configs/{text,multimodal,dit}/<model>.yaml
   ```
   - Follow `tests/AGENTS.md` (keep tests concise, declare `LaunchSpec(device="cpu")` on CPU-only files, and reuse existing fixtures instead of copy-pasting boilerplate).
   - Add a tiny config in `tests/models/tiny_configs.py` and concise eager forward/backward parity tests (prefer extending existing parametrized suites over new large files).
   - For distributed E2E coverage, extend `tests/e2e/test_e2e_parallel.py` (default 4-proc matrix: dense `(SP1,EP1)/(SP2,EP1)`, MoE `(SP1,EP1)/(SP2,EP2)`) and verify fresh-process DCP resume.
   - For Ascend NPU migration, verify every op has a registered NPU row (or add one via `/veomni-new-op`) and run focused NPU forward/backward parity.
