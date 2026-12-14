# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""First-class RL training primitives for Open-VeOmni."""

from .config import RLRuntimeConfig
from .data import (
    PackedRLBatchMeta,
    compute_alignment_factor,
    compute_pad_size,
    pack_and_pad_rl_inputs,
    prepare_packed_fa_kwargs,
    resolve_vlm_token_ids,
    strip_rl_padding,
)
from .golden import (
    GoldenParityReport,
    GoldenStepRecord,
    compare_golden_parity,
    compute_param_update_norm,
    grpo_clipped_policy_loss,
    load_golden_artifacts,
    run_golden_steps,
    save_golden_artifacts,
    snapshot_parameters,
)
from .invariants import apply_rl_model_invariants
from .mtp import collect_mtp_auxiliary_modules, get_mtp_auxiliary_module_fqns, isolate_mtp_modules
from .prefetcher import RLMicroBatchPrefetch, RLMicroBatchPrefetcher, validate_cpu_microbatch_payload
from .preprocessor import RLMicroBatchPreprocessor
from .protocol import RLBatch, RLStepResult
from .weight_export import export_hf_weight_shards, export_hf_weights, save_hf_weights_safetensors


__all__ = [
    "GoldenParityReport",
    "GoldenStepRecord",
    "PackedRLBatchMeta",
    "RLBatch",
    "RLMicroBatchPrefetch",
    "RLMicroBatchPrefetcher",
    "RLMicroBatchPreprocessor",
    "RLRuntimeConfig",
    "RLStepResult",
    "apply_rl_model_invariants",
    "collect_mtp_auxiliary_modules",
    "compare_golden_parity",
    "compute_alignment_factor",
    "compute_pad_size",
    "compute_param_update_norm",
    "export_hf_weight_shards",
    "export_hf_weights",
    "get_mtp_auxiliary_module_fqns",
    "grpo_clipped_policy_loss",
    "isolate_mtp_modules",
    "load_golden_artifacts",
    "pack_and_pad_rl_inputs",
    "prepare_packed_fa_kwargs",
    "resolve_vlm_token_ids",
    "run_golden_steps",
    "save_golden_artifacts",
    "save_hf_weights_safetensors",
    "snapshot_parameters",
    "strip_rl_padding",
    "validate_cpu_microbatch_payload",
]
