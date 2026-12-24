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
# not ``veomni.utils.device.IS_NPU_AVAILABLE``. ``CONTEXT_PARALLEL_MODEL_TYPES``
# also admits qwen4_exp on GPU.
from veomni.utils.device import IS_NPU_AVAILABLE


# SeedOmni DeepSeek-V4.1 modules manage their own CP shard/gather and per-module
# ``ops_implementation`` (rather than a single ``config.ops_config`` tree).
_NPU_CP_SEED_OMNI_MODEL_TYPES = frozenset(
    {
        "deepseek_v41",
        "deepseek_v41_llm",
        "deepseek_v41_mtp",
        "deepseek_v41_ngram",
        "deepseek_v41_text_encoder",
    }
)


# ``eager`` and ``cann`` both serve CP's local-query/global-KV layout. The CANN
# adapters narrow the replicated buffers to the prefix the kernels assume.
_NPU_CP_DSA_ALLOWED = frozenset({"eager", "cann"})
_NPU_CP_DSA_FIELDS = (
    ("dsa_indexer_implementation", "dsa_indexer", "indexer"),
    ("dsa_attention_implementation", "dsa_attention", "attn"),
)


def _dsv4_dsa_sites(config: object, suffix: str) -> list[str]:
    """Return constructed DeepSeek-V4 DSA op sites, or empty when layer count is unknown."""
    n_layers = int(getattr(config, "num_hidden_layers", 0) or 0)
    if n_layers <= 0:
        return []
    if suffix == "indexer":
        layer_types = getattr(config, "layer_types", None) or ()
        layers = [i for i, t in enumerate(layer_types) if t == "compressed_sparse_attention"] or list(range(n_layers))
    else:
        n_mtp = int(getattr(config, "num_nextn_predict_layers", 0) or 0)
        layers = list(range(n_layers + (n_mtp if getattr(config, "dspark_block_size", 0) else 0)))
    return [f"layers.{i}.{suffix}" for i in layers]


def check_cp_platform_support(config: object) -> None:
    """Refuse context-parallel setups this release cannot run.

    Ascend implements context parallelism for DeepSeek-V4 (with ``eager`` or
    ``cann`` DSA selections) and the SeedOmni DeepSeek-V4.1 modules. GPU runs
    are not filtered here.
    """
    if not IS_NPU_AVAILABLE:
        return

    model_type = getattr(config, "model_type", None)
    if model_type in _NPU_CP_SEED_OMNI_MODEL_TYPES:
        return
    if model_type != "deepseek_v4":
        raise NotImplementedError(
            "Context parallelism is GPU-only in this release except for deepseek_v4 and deepseek_v41; "
            "set cp_size=1 on Ascend/NPU runs."
        )

    # Fail closed: a missing tree cannot be judged, so it is not admitted.
    ops_config = getattr(config, "ops_config", None)
    if ops_config is None:
        raise NotImplementedError(
            "Context parallelism on Ascend/NPU requires DeepSeek-V4 DSA operator selections, but ops_config is missing."
        )

    from veomni.ops.registry import OpsSelection, resolve_op

    for field, op_name, suffix in _NPU_CP_DSA_FIELDS:
        selection = OpsSelection.from_config_value(getattr(ops_config, field))
        sites = _dsv4_dsa_sites(config, suffix)
        raw_impls = [selection.resolve(s)[0] for s in sites] if sites else selection.all_impls()
        default_impl = resolve_op(op_name, "deepseek_v4", None).impl if None in raw_impls else None
        if any((default_impl if impl is None else impl) not in _NPU_CP_DSA_ALLOWED for impl in raw_impls):
            allowed = " or ".join(sorted(_NPU_CP_DSA_ALLOWED))
            raise NotImplementedError(
                f"Context parallelism on Ascend/NPU requires {field} to be {allowed}; got {selection!r}. "
                "The CANN implementations serve CP's local-query/global-KV layout; set it in "
                "configs/text/deepseek_v4_npu.yaml, or set cp_size=1."
            )
