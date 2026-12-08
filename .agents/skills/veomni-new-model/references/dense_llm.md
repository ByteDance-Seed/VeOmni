# Dense LLM & Ascend NPU Adaptation Reference

## Standalone HF Modeling Structure

Every HF-derived model lives in a single file: `veomni/models/transformers/<m>/modeling_<m>.py`.

```python
# Upstream-Module: transformers.models.<m>.modeling_<m>
# Base-Transformers-Version: 5.16.1
```

- Replace `PreTrainedModel` import with `from veomni.models.modeling_base import VeOmniPreTrainedModel as PreTrainedModel`.
- Custom configs inherit `(VeOmniPretrainedConfig, HFConfig)` and call `super().__init__(...)` so `sub_configs` adapt recursively.
- Construct `VeomniOp` handles in module `__init__` from `config.ops_config`:
  ```python
  from veomni.ops import VeomniOp

  self.veomni_rms_norm = VeomniOp("rms_norm", "standard", config.ops_config.rms_norm_implementation)
  ```
- Keep lazy registration in `veomni/models/transformers/<m>/__init__.py` using `MODELING_REGISTRY.register(...)` with a loader function that imports `.modeling_<m>` only when called, and import `<m>` in `veomni/models/transformers/__init__.py`.

## Ascend NPU Adaptation Checklist

Keep one `modeling_<m>.py` across CUDA, ROCm, Ascend NPU, MLU, and CPU. Do not add `_gpu`/`_npu` file splits.

| Op | Typical GPU default | Typical NPU choice |
|---|---|---|
| Attention | `flash_attention_2` / `flex_attention` | `flash_attention_2`, `sdpa`, or `eager` |
| RMSNorm | `liger_kernel` | `torch_npu` (`standard` variant; unweighted uses `eager`) |
| RoPE | `liger_kernel` | `torch_npu` |
| Cross-entropy | `liger_kernel` | `chunk_loss` or `eager` |
| Gated MLP | `liger_kernel` | `eager` (adding a non-eager NPU row also requires updating `_NPU_ALLOWED["gated_mlp_implementation"]` in `veomni/arguments/arguments_types.py`) |
| MoE experts | `fused_triton` | `fused_npu` |

- Never import `torch_npu` at module top level in `modeling_<m>.py`.
- Gate rare structural NPU branches with `IS_NPU_AVAILABLE` (`veomni/utils/device.py`) or `tensor.device.type == "npu"` — never `not IS_CUDA_AVAILABLE`.
- Check device-neutral tensor allocations (`device=hidden_states.device`) and preserve model-specific normalization semantics (e.g., Gemma3 `offset` RMSNorm applies `1 + weight` inside the op).
- If an NPU kernel row is missing from `OP_REGISTRY`, implement it under `veomni/ops/kernels/` using `/veomni-new-op`.
- Verify with `make quality` and `pytest tests/models/transformers/test_generated_call_site_signatures.py`.
