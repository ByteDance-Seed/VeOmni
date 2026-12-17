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
        "deepseek_v41_llm",
        "deepseek_v41_mtp",
        "deepseek_v41_ngram",
        "deepseek_v41_text_encoder",
    }
)


# ``eager`` and ``cann`` both serve CP's local-query/global-KV layout. The CANN
# adapters narrow the replicated buffers to the prefix the kernels assume.
_NPU_CP_DSA_IMPLEMENTATIONS = {
    "dsa_indexer_implementation": frozenset({"eager", "cann"}),
    "dsa_attention_implementation": frozenset({"eager", "cann"}),
}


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

    num_hidden_layers = int(getattr(config, "num_hidden_layers", 0) or 0)
    layer_types = getattr(config, "layer_types", None) or ()
    all_layers = list(range(num_hidden_layers))
    sparse_layers = [
        layer_idx for layer_idx, layer_type in enumerate(layer_types) if layer_type == "compressed_sparse_attention"
    ]
    if not sparse_layers:
        sparse_layers = all_layers

    n_mtp = int(getattr(config, "num_nextn_predict_layers", 0) or 0)
    dspark_block_size = int(getattr(config, "dspark_block_size", 0) or 0)
    mtp_layers = (
        list(range(num_hidden_layers, num_hidden_layers + n_mtp)) if (n_mtp > 0 and dspark_block_size > 0) else []
    )

    field_sites = {
        "dsa_indexer_implementation": (
            ("dsa_indexer", "deepseek_v4"),
            [f"layers.{layer_idx}.indexer" for layer_idx in sparse_layers],
        ),
        "dsa_attention_implementation": (
            ("dsa_attention", "deepseek_v4"),
            [f"layers.{layer_idx}.attn" for layer_idx in (*all_layers, *mtp_layers)],
        ),
    }
    for field, implementations in _NPU_CP_DSA_IMPLEMENTATIONS.items():
        selection = getattr(ops_config, field)
        (op_name, variant), sites = field_sites[field]
        if sites:
            site_impls: list[tuple[str | None, str | None]] = [
                (site, selection.resolve(site)[0] if isinstance(selection, OpsSelection) else selection)
                for site in sites
            ]
        else:
            raw_candidates = selection.all_impls() if isinstance(selection, OpsSelection) else [selection]
            site_impls = [(None, raw) for raw in raw_candidates]
        for site, raw in site_impls:
            impl = resolve_op(op_name, variant, None).impl if raw is None else raw
            if impl not in implementations:
                allowed = " or ".join(sorted(implementations))
                where = f"site {site!r} resolved to {impl!r} from {selection!r}" if site else f"got {selection!r}"
                raise NotImplementedError(
                    f"Context parallelism on Ascend/NPU requires {field} to be {allowed}; {where}. "
                    "The CANN implementations serve CP's local-query/global-KV layout; set it in "
                    "configs/text/deepseek_v4_npu.yaml, or set cp_size=1."
                )
