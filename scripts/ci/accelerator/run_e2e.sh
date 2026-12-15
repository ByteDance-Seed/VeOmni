#!/usr/bin/env bash
# Run the four-device MoE comparisons on relevant changes, or if the base is unavailable.
set -euo pipefail

args=(--backend "$1" --suite e2e)
if ! git diff --quiet --no-renames "${BASE_SHA:-HEAD~1}" HEAD -- \
    veomni/distributed/{moe,fsdp2,parallel_plan.py,parallel_state.py,torch_parallelize.py} \
    veomni/distributed/{hccl_options,hccl_premul_sum,clip_grad_norm}.py \
    veomni/ops/{kernels/moe_experts,registry.py,platform} veomni/arguments \
    veomni/models/{model_runtime.py,transformers/qwen3_5_moe} veomni/trainer \
    'veomni/utils/moe*' veomni/utils/device.py tasks/train_vlm.py \
    'tests/parallel/test_moe*' 'tests/utils/test_moe*' tests/utils/test_fsdp_singleton_grad_scaling.py \
    'tests/ops/*moe*' tests/ops/test_{ep_weight_grad_group_selection,group_gemm_two_storage}.py \
    tests/e2e/test_qwen3_5_moe_ep_load_balance.py tests/train_scripts/train_vlm_test.py \
    tests/tools tests/toy_config/qwen3_5_moe_toy scripts/ci/accelerator \
    '.github/workflows/*pu_e2e_test.yml' pyproject.toml uv.lock; then
    args+=(--include-conditional)
fi

exec uv run --frozen python -m scripts.ci.accelerator "${args[@]}"
