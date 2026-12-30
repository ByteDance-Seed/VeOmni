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

"""Schema guard ensuring every closed-enum argument field uses ``Literal[...]`` or is registry-backed."""

from __future__ import annotations

import dataclasses
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

import pytest

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments.arguments_types import DataArguments, VeOmniArguments
from veomni.arguments.omni_arguments_types import OmniArguments
from veomni.trainer.dit_trainer import VeOmniDiTArguments
from veomni.trainer.text_dpo_trainer import VeOmniDPOArguments
from veomni.trainer.vlm_trainer import VeOmniVLMArguments


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

# Open/extensible string option fields whose legal values are discovered dynamically from a Registry
# (or from external framework backends / per-checkpoint graph scenario names).
REGISTRY_OR_DYNAMIC_STR_FIELDS: dict[str, str] = {
    "data.dataloader.type": "DATALOADER_REGISTRY",
    "data.data_transform": "DATA_TRANSFORM_REGISTRY",
    "infer.prompt": "free-form user prompt",
    "model.accelerator.torch_compile.backend": "torch._dynamo.list_backends()",
    "model.chat_template": "CHAT_TEMPLATE_REGISTRY",
    "model.encoder_data_balance_sorting_algo": "SORTING_ALGO_FUNC",
    "model.infer_type": "per-checkpoint infer_graph scenario key",
    "model.train_type": "per-checkpoint train_graph scenario key",
    "model.ops_implementation.causal_conv1d_implementation": "OP_REGISTRY",
    "model.ops_implementation.chunk_gated_delta_rule_implementation": "OP_REGISTRY",
    "model.ops_implementation.chunk_kda_implementation": "OP_REGISTRY",
    "model.ops_implementation.cross_entropy_loss_implementation": "OP_REGISTRY",
    "model.ops_implementation.gated_mlp_implementation": "OP_REGISTRY",
    "model.ops_implementation.kv_round_implementation": "OP_REGISTRY",
    "model.ops_implementation.linear_implementation": "OP_REGISTRY",
    "model.ops_implementation.load_balancing_loss_implementation": "OP_REGISTRY",
    "model.ops_implementation.moe_implementation": "OP_REGISTRY",
    "model.ops_implementation.rms_norm_gated_implementation": "OP_REGISTRY",
    "model.ops_implementation.rms_norm_implementation": "OP_REGISTRY",
    "model.ops_implementation.rotary_pos_emb_implementation": "OP_REGISTRY",
    "model.ops_implementation.rotary_pos_emb_vision_implementation": "OP_REGISTRY",
    "model.ops_implementation.situ_and_mul_implementation": "OP_REGISTRY",
    "train.checkpoint.manager": "CHECKPOINTER_REGISTRY",
}

_FREE_FORM_LEAF_SUBSTRINGS = ("path", "dir", "name", "project", "id", "prefix", "keys", "url")


def _unwrap_optional(tp: Any) -> Any:
    if get_origin(tp) is Union:
        non_none = [a for a in get_args(tp) if a is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
    return tp


def _walk_str_option_fields(cls: type, prefix: str = "", out: dict[str, Any] | None = None) -> dict[str, Any]:
    if out is None:
        out = {}
    hints = get_type_hints(cls)
    for f in dataclasses.fields(cls):
        if f.name.startswith("_"):
            continue
        full_key = f"{prefix}.{f.name}" if prefix else f.name
        raw_tp = hints.get(f.name, f.type)
        tp = _unwrap_optional(raw_tp)
        if isinstance(tp, type) and dataclasses.is_dataclass(tp):
            _walk_str_option_fields(tp, full_key, out)
            continue
        orig = get_origin(tp)
        if orig is Literal or tp is bool:
            continue
        if tp is str or (orig is Union and str in get_args(tp)):
            leaf = full_key.split(".")[-1]
            if any(tok in leaf for tok in _FREE_FORM_LEAF_SUBSTRINGS):
                continue
            out[full_key] = raw_tp
    return out


def test_all_argument_option_fields_are_literal_or_registry_backed():
    """Every closed-enum option across all Trainer argument schemas must use ``Literal[...]``."""
    found: dict[str, Any] = {}
    for root_cls in (
        VeOmniArguments,
        OmniArguments,
        VeOmniVLMArguments,
        VeOmniDiTArguments,
        VeOmniDPOArguments,
    ):
        _walk_str_option_fields(root_cls, out=found)

    untracked = sorted(k for k in found if k not in REGISTRY_OR_DYNAMIC_STR_FIELDS)
    assert not untracked, (
        "Found bare `str` option field(s) in Arguments dataclasses that are neither `Literal[...]` "
        "nor registered in REGISTRY_OR_DYNAMIC_STR_FIELDS:\n  "
        + "\n  ".join(f"{k}: {found[k]}" for k in untracked)
        + "\nTighten closed enums to `Literal[...]` or register their backing Registry."
    )


def test_data_arguments_accepts_every_declared_data_type_literal():
    """Every value in ``DataArguments.data_type`` Literal must pass ``__post_init__``."""
    hints = get_type_hints(DataArguments)
    data_types = get_args(hints["data_type"])
    assert data_types, "DataArguments.data_type must be a Literal"
    for dt in data_types:
        args = DataArguments(data_type=dt, train_path="dummy")
        assert args.data_type == dt
        assert args.text_keys is not None
