# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Platform and operator limits for context parallelism.

Kept separate from the collectives so model construction can ask the question
without importing the exchange helpers.
"""

from __future__ import annotations

# Imported by value. Tests that simulate an NPU host patch this module's name,
# not ``veomni.utils.device.IS_NPU_AVAILABLE``. The NPU allow-list below is
# deepseek_v4 only; ``CONTEXT_PARALLEL_MODEL_TYPES`` also admits qwen4_exp on GPU.
from veomni.utils.device import IS_NPU_AVAILABLE


# ``eager`` and ``cann`` both serve CP's local-query/global-KV layout. The CANN
# adapters narrow the replicated buffers to the prefix the kernels assume.
_NPU_CP_DSA_IMPLEMENTATIONS = {
    "dsa_indexer_implementation": frozenset({"eager", "cann"}),
    "dsa_attention_implementation": frozenset({"eager", "cann"}),
}


def check_cp_platform_support(config: object) -> None:
    """Refuse context-parallel setups this release cannot run.

    Ascend implements context parallelism for DeepSeek-V4 only, and there only
    ``eager`` and ``cann`` DSA selections. GPU runs are not filtered here.
    """
    if not IS_NPU_AVAILABLE:
        return

    model_type = getattr(config, "model_type", None)
    if model_type != "deepseek_v4":
        raise NotImplementedError(
            "Context parallelism is GPU-only in this release except for deepseek_v4; set cp_size=1 on Ascend/NPU runs."
        )

    # Fail closed: a missing tree cannot be judged, so it is not admitted.
    ops_config = getattr(config, "ops_config", None)
    if ops_config is None:
        raise NotImplementedError(
            "Context parallelism on Ascend/NPU requires DeepSeek-V4 DSA operator selections, but ops_config is missing."
        )

    from veomni.ops.registry import OpsSelection, resolve_op

    _field_ops = {
        "dsa_indexer_implementation": ("dsa_indexer", "deepseek_v4"),
        "dsa_attention_implementation": ("dsa_attention", "deepseek_v4"),
    }
    for field, implementations in _NPU_CP_DSA_IMPLEMENTATIONS.items():
        selection = getattr(ops_config, field)
        raw_candidates = selection.all_impls() if isinstance(selection, OpsSelection) else [selection]
        op_name, variant = _field_ops[field]
        candidates = [resolve_op(op_name, variant, None).impl if impl is None else impl for impl in raw_candidates]
        if any(impl not in implementations for impl in candidates):
            allowed = " or ".join(sorted(implementations))
            raise NotImplementedError(
                f"Context parallelism on Ascend/NPU requires {field} to be {allowed}; got {selection!r}. "
                "The CANN implementations serve CP's local-query/global-KV layout; set it in "
                "configs/text/deepseek_v4_npu.yaml, or set cp_size=1."
            )
