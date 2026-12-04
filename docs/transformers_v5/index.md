# Transformers v5 Notes

This section documents VeOmni's integration with HuggingFace
`transformers==5.24.1` (the only supported transformers version).

## Included Notes

- [Attention interface](veomni_attention_interface.md): documents instance-local `VeomniOp` dispatch, config routing, native BlockMask contract, and Ulysses restrictions.
- [Flash Attention custom-name handling](veomni_flash_attention_op_adapter.md): explains why `_lazy_imports` fails for VeOmni custom attention names and how the local hub-kernel loader adapter resolves them.
- [MoE weight loading](transformers_v5_moe_weight_loading.md): explains how VeOmni expects MoE expert weights to be laid out and documents qwen3_moe handling.
- [Testing a new model](testing_new_model.md): SOP for adding registry/parity cases under `tests/models/` and `tests/e2e/test_e2e_parallel.py` when onboarding a new model.
- [Upgrading the pin 5.16.1 → 5.24.1](upgrade_5_16_to_5_24.md): what changed across the 5.16 → 5.24 bump, why 5.23.0 is the breaking release, and how each contract change was handled.
- [Upgrading the pin 5.9.0 → 5.16.1](upgrade_5_9_to_5_16.md): historical notes on what upstream changed across the 5.9 → 5.16 bump.

```{toctree}
:maxdepth: 1

veomni_flash_attention_op_adapter.md
veomni_attention_interface.md
transformers_v5_moe_weight_loading.md
testing_new_model.md
upgrade_5_16_to_5_24.md
upgrade_5_9_to_5_16.md
```
