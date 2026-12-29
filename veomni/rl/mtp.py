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

"""Skip-MTP layer protocol for RL training.

Models that carry Multi-Token Prediction (MTP) auxiliary heads may declare::

    def get_mtp_auxiliary_module_fqns(self) -> list[str]:
        ...

During RL training (when ``skip_mtp=True``), ``VeOmniRLTrainer`` freezes and
isolates these auxiliary submodules so they consume no forward/backward compute
and do not enter FSDP gradient reduction, while preserving their parameters in
the exported HF checkpoint state dict so inference engines can still load MTP
weights unchanged.
"""

from __future__ import annotations

import torch.nn as nn

from ..utils import logging


logger = logging.get_logger(__name__)


def get_mtp_auxiliary_module_fqns(model: nn.Module) -> list[str]:
    """Return FQN prefixes of MTP auxiliary submodules declared by ``model``.

    Checks ``model.get_mtp_auxiliary_module_fqns()`` first (peeling ``.module``
    or ``._fsdp_wrapped_module`` if present). Returns an empty list if the model
    does not declare MTP auxiliary modules.
    """
    candidates = [model]
    for attr in ("module", "_fsdp_wrapped_module", "language_model"):
        sub = getattr(model, attr, None)
        if isinstance(sub, nn.Module):
            candidates.append(sub)

    for candidate in candidates:
        fn = getattr(candidate, "get_mtp_auxiliary_module_fqns", None)
        if callable(fn):
            fqns = list(fn())
            if candidate is not model:
                # Prefix with the child attribute path when delegated.
                for name, mod in model.named_modules():
                    if mod is candidate and name:
                        fqns = [f"{name}.{f}" if not f.startswith(f"{name}.") else f for f in fqns]
                        break
            return fqns
    return []


def collect_mtp_auxiliary_modules(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Resolve declared MTP FQN strings onto concrete ``(fqn, module)`` pairs."""
    fqns = set(get_mtp_auxiliary_module_fqns(model))
    if not fqns:
        return []
    matched: list[tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if name in fqns:
            matched.append((name, module))
    return matched


def isolate_mtp_modules(model: nn.Module, *, config: object | None = None) -> list[str]:
    """Freeze MTP auxiliary modules and mark them for FSDP/RL forward exclusion.

    Preserves the modules and their weights on ``model`` so checkpoint export
    continues to emit them unmodified.
    """
    matched = collect_mtp_auxiliary_modules(model)
    isolated_fqns: list[str] = []
    for fqn, submod in matched:
        for param in submod.parameters():
            param.requires_grad = False
        submod._veomni_skip_fsdp = True
        submod._veomni_mtp_isolated = True
        isolated_fqns.append(fqn)

    if config is not None:
        for attr in ("mtp_distill_flag", "enable_mtp"):
            if hasattr(config, attr):
                setattr(config, attr, False)
        if hasattr(config, "freeze_mtp"):
            config.freeze_mtp = True

    if isolated_fqns:
        model._veomni_isolated_mtp_fqns = tuple(isolated_fqns)
        logger.info_rank0(f"Isolated MTP auxiliary modules for RL (preserved for HF export): {isolated_fqns}")
    return isolated_fqns
