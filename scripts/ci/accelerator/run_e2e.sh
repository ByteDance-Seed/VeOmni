#!/usr/bin/env bash
# Run the four-device MoE comparisons on relevant changes, or if the base is unavailable.
set -euo pipefail

args=(--backend "$1" --suite e2e)
manifest=${1/cuda/gpu}
if [[ -z "${BASE_SHA:-}" ]] || ! git diff --quiet --no-renames "$BASE_SHA" HEAD -- \
    veomni/distributed/{moe,fsdp2/grad_scaling.py,hccl_options.py,hccl_premul_sum.py,clip_grad_norm.py} \
    veomni/ops/kernels/moe_experts veomni/models/transformers/qwen3_5_moe veomni/utils/moe_monitor.py \
    veomni/arguments/arguments_types.py veomni/models/model_runtime.py veomni/distributed/torch_parallelize.py \
    veomni/trainer/callbacks/trace_callback.py tests/train_scripts/train_vlm_test.py \
    'tests/parallel/test_moe_ep_*' tests/utils/test_moe_monitor.py \
    tests/ops/moe_experts tests/ops/test_npu_moe_ep_load_balance.py \
    tests/ci/test_ep_hccl_options.py tests/e2e/test_qwen3_5_moe_ep_load_balance.py \
    tests/toy_config/qwen3_5_moe_toy scripts/ci/accelerator/{run_e2e.sh,runner.py} \
    "scripts/ci/accelerator/suites/$manifest.json"; then
    args+=(--include-conditional=moe-ep-balance-e2e)
fi

exec uv run --frozen python -m scripts.ci.accelerator "${args[@]}"
