#!/usr/bin/env bash
# Keep the opt-in groups scoped to relevant changes. Run them if the base is unavailable.
set -euo pipefail

changed() {
    [[ -z "${BASE_SHA:-}" ]] || ! git diff --quiet --no-renames "$BASE_SHA" HEAD -- "$@"
}

args=(--backend "$1" --suite "$2")
manifest=${1/cuda/gpu}
if [[ $1 == cuda && $2 == unit ]] && changed veomni/distributed/sequence_parallel veomni/models/transformers/qwen3_5; then
    args+=(--include-conditional=22-unit)
fi
if changed \
    veomni/distributed/{moe,fsdp2/grad_scaling.py,hccl_options.py,hccl_premul_sum.py,clip_grad_norm.py} \
    veomni/ops/kernels/moe_experts veomni/models/transformers/qwen3_5_moe veomni/utils/moe_monitor.py \
    veomni/arguments/arguments_types.py veomni/models/model_runtime.py veomni/distributed/torch_parallelize.py \
    veomni/trainer/callbacks/trace_callback.py tests/train_scripts/train_vlm_test.py \
    'tests/parallel/test_moe_ep_*' tests/utils/test_moe_monitor.py \
    tests/ops/moe_experts \
    tests/ci/test_ep_hccl_options.py tests/e2e/test_qwen3_5_moe_ep_load_balance.py \
    tests/toy_config/qwen3_5_moe_toy scripts/ci/accelerator/{run_suite.sh,runner.py} \
    "scripts/ci/accelerator/suites/$manifest.json"; then
    args+=("--include-conditional=moe-ep-balance-$2")
fi

if [[ $2 == unit ]] && changed \
    veomni/utils/comm_audit.py veomni/trainer/callbacks/comm_audit_callback.py \
    tests/utils/test_comm_audit.py \
    scripts/ci/accelerator/{run_suite.sh,runner.py} \
    "scripts/ci/accelerator/suites/$manifest.json"; then
    args+=(--include-conditional=rsi-telemetry-unit)
fi

exec uv run --frozen python -m scripts.ci.accelerator "${args[@]}"
