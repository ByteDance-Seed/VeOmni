# Fused GDN gated RMSNorm on Ascend

For Qwen3.5 and Qwen4-Exp GatedDeltaNet, set the following key under
`model.ops_implementation` in the training YAML.

```yaml
model:
  ops_implementation:
    rms_norm_gated_implementation: triton
```

The existing model handle selects this implementation at construction. No
environment variable is required. Set the value to `torch_npu` for the native
Ascend implementation. The default and other GDN selections are unchanged.

## Execution and precision

One forward kernel performs RMS normalization, affine scaling and SiLU or
sigmoid gating. Training saves the per-row reciprocal RMS. One backward kernel
computes the input and gate gradients and partial weight gradients. A second
kernel reduces the partials.

Like the `torch_npu` path, the Triton kernels keep intermediate values and
weight-gradient reductions in FP32. The final stores round to the destination
dtypes. This can differ from the intermediate rounding in the eager path.
The SiLU backward tile is smaller to fit its derivative in the Ascend unified
buffer. Wide rows use single buffering.

## Requirements and validation

Use a compatible Triton-Ascend installation and NPU tensors. Input and gate
must share a shape and device and use FP16, BF16 or FP32. The weight vector
must match the last dimension and use the input dtype or FP32. The last
dimension must be between 1 and 4096 and the input must have fewer than
`2**31 - 1` elements. Noncontiguous inputs are made contiguous. Unsupported
inputs fail explicitly.

Run the numerical tests on an Ascend device.

```bash
python -m pytest -q tests/ops/gated_delta_rule/test_gated_delta_rule.py -k "gated_triton or rms_norm_gated"
```

The kernel scheduling is adapted from MindSpeed-MM
[!3375](https://gitcode.com/Ascend/MindSpeed-MM/pull/3375), commit
`9804bb7941e54cd3e6d25e8ca63f2af453815ae5` by songxy.
