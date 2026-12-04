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

"""MoE and policy RL invariants enforced automatically by ``VeOmniRLTrainer``."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from ..utils import logging


logger = logging.get_logger(__name__)

# Config attributes whose Pretrain defaults must be disabled during RL to keep
# log-prob recomputation and policy updates aligned without auxiliary-loss drift
# or stochastic routing perturbation.
_ZERO_FLOAT_ATTRS = (
    "router_aux_loss_coef",
    "aux_loss_alpha",
    "load_balancing_loss_coef",
    "moe_aux_loss_coef",
    "moe_expert_group_balance_loss_weight",
    "router_jitter_noise",
    "router_z_loss_coef",
    "capacity_factor",
)

_FALSE_BOOL_ATTRS = (
    "output_router_logits",
    "use_cache",
    "moe_use_balance",
    "moe_token_drop",
    "drop_tokens",
    "enable_token_drop",
    "output_aux_losses",
)


def _iter_subconfigs(config: Any) -> list[Any]:
    seen: set[int] = set()
    configs: list[Any] = []

    def _visit(cfg: Any) -> None:
        if cfg is None or id(cfg) in seen:
            return
        seen.add(id(cfg))
        configs.append(cfg)
        for attr in ("text_config", "language_model", "foundation_config", "thinker_config"):
            sub = getattr(cfg, attr, None)
            if sub is not None and not isinstance(sub, (str, int, float, bool)):
                _visit(sub)

    _visit(config)
    return configs


def apply_rl_model_invariants(
    config: Any,
    model: nn.Module | None = None,
    *,
    freeze_moe_gating: bool = True,
) -> dict[str, Any]:
    """Converge MoE / causal LM configs and modules onto RL-safe invariants.

    Turns off router auxiliary / load-balancing losses, token dropping, gating
    jitter noise, and KV caching across the top-level config and nested text /
    language sub-configs. Returns a dictionary of ``{attr: new_value}`` changes
    applied so callers can log or assert them.
    """
    changes: dict[str, Any] = {}

    for cfg in _iter_subconfigs(config):
        for attr in _FALSE_BOOL_ATTRS:
            if hasattr(cfg, attr) and getattr(cfg, attr) is not False:
                setattr(cfg, attr, False)
                changes[attr] = False
        for attr in _ZERO_FLOAT_ATTRS:
            if hasattr(cfg, attr):
                current = getattr(cfg, attr)
                if current is not None and current != 0 and current != 0.0:
                    setattr(cfg, attr, 0.0)
                    changes[attr] = 0.0
        if freeze_moe_gating and hasattr(cfg, "moe_freeze_gating"):
            if not getattr(cfg, "moe_freeze_gating", False):
                cfg.moe_freeze_gating = True
                changes["moe_freeze_gating"] = True

    if model is not None:
        for module in model.modules():
            for attr in ("router_jitter_noise", "jitter_noise"):
                if hasattr(module, attr) and getattr(module, attr):
                    setattr(module, attr, 0.0)
                    changes[f"module.{attr}"] = 0.0
            if hasattr(module, "drop_tokens") and module.drop_tokens:
                module.drop_tokens = False
                changes["module.drop_tokens"] = False
            if freeze_moe_gating and hasattr(module, "update_gate_ema") and callable(module.update_gate_ema):
                if not getattr(module, "_veomni_rl_gate_ema_disabled", False):
                    module._veomni_orig_update_gate_ema = module.update_gate_ema
                    module.update_gate_ema = lambda *args, **kwargs: None
                    module._veomni_rl_gate_ema_disabled = True
                    changes["module.update_gate_ema"] = "disabled"

    if changes:
        logger.info_rank0(f"Applied RL model invariants: {changes}")
    return changes
