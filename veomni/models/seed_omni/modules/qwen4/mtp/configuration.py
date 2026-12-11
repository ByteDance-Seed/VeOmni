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

"""Config for :class:`Qwen4MTP` (1-layer QSA + 256-expert MoE + mHC MTP head)."""

from __future__ import annotations

from typing import Any, Dict, Optional

from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

from ...module_configuration_base import OmniModuleConfig
from ..llm.configuration import normalize_qwen4_text_config_dict


def build_mtp_layer_config(
    text_config: Dict[str, Any],
    mtp_config: Optional[Dict[str, Any]] = None,
) -> Qwen4ExpTextConfig:
    """Build the ``Qwen4ExpTextConfig`` used to construct MTP's decoder layer(s)."""
    cfg = normalize_qwen4_text_config_dict(text_config)
    mtp = dict(mtp_config or {})
    num_layers = int(mtp.get("num_hidden_layers", 1))
    layer_types = list(mtp.get("layer_types", ["full_attention"] * num_layers))
    cfg["num_hidden_layers"] = num_layers
    cfg["layer_types"] = layer_types
    # MTP never owns PLE layers.
    cfg["ple_layer_ids"] = []
    if "rope_theta" in mtp and mtp["rope_theta"] is not None:
        rope_params = dict(cfg.get("rope_parameters") or {})
        rope_params["rope_theta"] = mtp["rope_theta"]
        cfg["rope_parameters"] = rope_params
    return Qwen4ExpTextConfig(**cfg)


class Qwen4MTPConfig(OmniModuleConfig):
    """Top-level SeedOmni config for Qwen4's standalone Multi-Token Prediction module."""

    model_type = "qwen4_mtp"
    sub_configs = {"text_config": Qwen4ExpTextConfig}

    def __init__(
        self,
        text_config: Optional[Dict[str, Any]] = None,
        mtp_config: Optional[Dict[str, Any]] = None,
        detach_backbone: bool = False,
        freeze: bool = False,
        **kwargs: Any,
    ):
        if isinstance(text_config, Qwen4ExpTextConfig):
            self.text_config = text_config
        elif text_config:
            self.text_config = build_mtp_layer_config(text_config, mtp_config)
        else:
            self.text_config = Qwen4ExpTextConfig(
                num_hidden_layers=1,
                layer_types=["full_attention"],
                ple_layer_ids=[],
                eos_token_id=248044,
            )

        self.mtp_config = dict(mtp_config) if mtp_config else {}
        self.detach_backbone = bool(detach_backbone)
        self.freeze = bool(freeze)
        super().__init__(**kwargs)
