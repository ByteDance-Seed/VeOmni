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

"""Shared load and save helpers for :class:`~veomni.models.seed_omni.modeling_omni.OmniModel` sub-modules."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel


if TYPE_CHECKING:
    from ..modules.module_configuration_base import OmniModuleConfig
    from ..modules.module_modeling_base import PretrainedOmniModule
    from .hf_layout import HFSource


def load_omni_module(
    mod_cls: type,
    module_name: str,
    module_config: OmniModuleConfig,
    module_path: str,
    *,
    hf_source: HFSource | None = None,
    bind_assets: bool = True,
    **load_kwargs: Any,
) -> PretrainedOmniModule:
    """Load one :class:`PretrainedOmniModule` with weights from a split subfolder or upstream HF source.

    Shared by bare-HF :meth:`OmniModel.from_pretrained` and eager
    :class:`~veomni.models.seed_omni.omni_module_runtime.OmniModuleRuntime`
    inference so both resolve ``torch_dtype`` / ``dtype``, ``device_map``,
    ``hf_source``, and asset binding identically.
    """
    if hf_source is None:
        return mod_cls.from_pretrained(module_path, config=module_config, bind_assets=bind_assets, **load_kwargs)

    from ..modules.module_processing_base import bind_module_assets
    from .hf_layout import load_module_from_hf_source

    kwargs = dict(load_kwargs)
    device_map = kwargs.pop("device_map", None)
    max_memory = kwargs.pop("max_memory", None)
    torch_dtype = kwargs.pop("torch_dtype", None)
    dtype = kwargs.pop("dtype", None)
    torch_dtype = torch_dtype if torch_dtype is not None else dtype
    attn_implementation = kwargs.pop("attn_implementation", None)
    if kwargs:
        raise ValueError(f"Loading from a HuggingFace checkpoint does not take {sorted(kwargs)}.")
    if torch_dtype == "auto":
        torch_dtype = getattr(module_config, "dtype", None)
        if torch_dtype is None:
            hf_config = hf_source.layout.read_hf_config(hf_source.path)
            torch_dtype = getattr(hf_config, "dtype", None) or getattr(hf_config, "torch_dtype", None)
    if isinstance(torch_dtype, str):
        torch_dtype = getattr(torch, torch_dtype)
    module = load_module_from_hf_source(
        mod_cls,
        module_config,
        hf_source,
        module_name,
        device_map=device_map,
        max_memory=max_memory,
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation,
    )
    if bind_assets:
        bind_module_assets(module, checkpoint_path=module_path)
    return module


def save_module_subdirectory(
    name: str,
    module: nn.Module,
    save_directory: str,
    *,
    assets: Sequence[Any],
    save_module_weights: bool,
    **kwargs: Any,
) -> None:
    """Write one module subfolder under an omni checkpoint root.

    ``assets`` is the module's config + processor / tokenizer sidecars
    (:attr:`OmniModuleRuntime.model_assets`), written whether or not weights are.

    The subfolder is the module's name — an entry's ``model_path`` says where a
    module was *loaded* from, which may be another checkpoint entirely, and must
    not decide where this one writes.
    """
    from ...checkpoint import save_model_assets

    module_dir = os.path.join(save_directory, name)
    os.makedirs(module_dir, exist_ok=True)
    save_model_assets(module_dir, assets)
    if isinstance(module, DistributedDataParallel):
        # DDP does not forward ``save_pretrained``. Strip only DDP: a LoRA
        # wrapper's own ``save_pretrained`` is what writes the adapter.
        module = module.module
    if save_module_weights:
        if not hasattr(module, "save_pretrained"):
            raise TypeError(
                f"OmniModelRuntime.save_pretrained: sub-module '{name}' ({type(module).__name__}) has no save_pretrained()."
            )
        module.save_pretrained(module_dir, **kwargs)


__all__ = [
    "load_omni_module",
    "save_module_subdirectory",
]
