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

"""Adapter state-dict extraction, key remapping, and PEFT-format file I/O.

The native equivalent of ``peft.get_peft_model_state_dict`` /
``peft.set_peft_model_state_dict`` / ``peft.load_peft_weights``. All on-disk
keys use PEFT's convention: the adapter-name infix is stripped
(``...lora_A.default.weight`` on the live model becomes ``...lora_A.weight`` on
disk), and the ``base_model.model.`` prefix is preserved verbatim.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from ..utils import logging


if TYPE_CHECKING:
    from .config import VeOmniLoraConfig


logger = logging.get_logger(__name__)

SAFETENSORS_NAME = "adapter_model.safetensors"
BIN_NAME = "adapter_model.bin"

# Segments that identify a LoRA tensor in a live-model FQN.
_LORA_SEGMENTS = ("lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B")
# Standard embedding/output-head module names auto-saved by PEFT (peft.utils.constants.EMBEDDING_LAYER_NAMES).
_PEFT_EMBEDDING_LAYER_NAMES = ("embed_tokens", "lm_head")
# MoE expert LoRA spec sub-module names (see moe_layers).
_MOE_SPEC_NAMES = ("gate_proj", "up_proj", "down_proj")


def _is_lora_key(key: str) -> bool:
    parts = key.split(".")
    return any(seg in parts for seg in _LORA_SEGMENTS)


def is_adapter_lora_key(parts: list[str], adapter_name: str) -> bool:
    """True when ``parts`` names a LoRA tensor belonging to ``adapter_name``."""
    return any(
        i + 1 < len(parts) and parts[i] in _LORA_SEGMENTS and parts[i + 1] == adapter_name for i in range(len(parts))
    )


def collect_lora_adapter_parameters(
    model: nn.Module,
    adapter_name: str = "default",
    config: VeOmniLoraConfig | None = None,
) -> dict[str, nn.Parameter]:
    """Return live-model parameters belonging to ``adapter_name`` (independent of ``requires_grad``)."""
    if config is None:
        get_cfg = getattr(model, "get_lora_config", None)
        if callable(get_cfg):
            try:
                config = get_cfg(adapter_name)
            except KeyError:
                config = None

    bias_policy = config.bias if config is not None else "none"
    modules_to_save = list(config.modules_to_save) if (config and config.modules_to_save) else []

    lora_bias_param_ids: set[int] = set()
    if bias_policy == "lora_only":
        from .layers import LoraLinear

        for module in model.modules():
            if isinstance(module, LoraLinear) and getattr(module.base_layer, "bias", None) is not None:
                lora_bias_param_ids.add(id(module.base_layer.bias))

    out: dict[str, nn.Parameter] = {}
    for name, param in model.named_parameters():
        parts = name.split(".")
        keep = is_adapter_lora_key(parts, adapter_name)
        if not keep and bias_policy == "all" and (name.endswith("bias") or ".bias" in name):
            keep = True
        if not keep and bias_policy == "lora_only" and id(param) in lora_bias_param_ids:
            keep = True
        if not keep and modules_to_save and ".modules_to_save." in name:
            keep = True
        if keep:
            out[name] = param
    return out


def collect_optional_lora_embedding_parameters(
    model: nn.Module,
    adapter_name: str = "default",
) -> dict[str, nn.Parameter]:
    """Return optional PEFT-saved ``base_layer`` parameters on wrapped input/output heads.

    When an output head (e.g. ``lm_head``) is targeted by dense LoRA, PEFT's
    ``get_peft_model_state_dict`` auto-saves ``<head>.base_layer.*`` alongside
    the LoRA tensors even when ``bias="none"`` and ``modules_to_save`` is unset.
    """
    from .layers import LoraLinear

    head_ids: set[int] = set()
    get_base = getattr(model, "get_base_model", None)
    base = get_base() if callable(get_base) else model
    for getter_name in ("get_input_embeddings", "get_output_embeddings"):
        getter = getattr(base, getter_name, None)
        if not callable(getter):
            continue
        try:
            emb = getter()
        except NotImplementedError:
            continue
        if isinstance(emb, nn.Module):
            head_ids.add(id(emb))
            inner_base = getattr(emb, "base_layer", None)
            if isinstance(inner_base, nn.Module):
                head_ids.add(id(inner_base))

    out: dict[str, nn.Parameter] = {}
    for fqn, module in model.named_modules():
        if not isinstance(module, LoraLinear) or adapter_name not in module.lora_A:
            continue
        leaf_name = fqn.rsplit(".", 1)[-1]
        if (
            id(module) not in head_ids
            and id(module.base_layer) not in head_ids
            and leaf_name not in _PEFT_EMBEDDING_LAYER_NAMES
        ):
            continue
        prefix = f"{fqn}.base_layer." if fqn else "base_layer."
        for pname, param in module.base_layer.named_parameters(remove_duplicate=False):
            out[prefix + pname] = param
    return out


def strip_adapter_name(key: str, adapter_name: str) -> str:
    """``...lora_A.<adapter>.weight`` -> ``...lora_A.weight`` (PEFT on-disk form)."""
    return key.replace(f".{adapter_name}.", ".", 1) if f".{adapter_name}." in key else key


def insert_adapter_name(key: str, adapter_name: str) -> str:
    """``...lora_A.weight`` -> ``...lora_A.<adapter>.weight`` (live-model form).

    Inserts the adapter name after each ``lora_A`` / ``lora_B`` segment,
    mirroring PEFT's ``set_peft_model_state_dict`` remap.
    """
    parts = key.split(".")
    out: list[str] = []
    for p in parts:
        out.append(p)
        if p in _LORA_SEGMENTS:
            out.append(adapter_name)
    return ".".join(out)


def get_lora_state_dict(
    model: nn.Module,
    adapter_name: str = "default",
    config: VeOmniLoraConfig | None = None,
) -> dict[str, torch.Tensor]:
    """Collect the adapter-only state dict in PEFT on-disk key format.

    Replaces ``peft.get_peft_model_state_dict``: returns ``lora_A`` / ``lora_B``
    weights (plus, per ``bias`` policy, adapter biases and, if configured,
    ``modules_to_save`` copies), with the adapter-name infix stripped so the
    keys match a stock PEFT ``adapter_model`` file.
    """
    params = collect_lora_adapter_parameters(model, adapter_name=adapter_name, config=config)
    return {strip_adapter_name(name, adapter_name): param for name, param in params.items()}


def _find_adapter_file(adapter_path: str) -> tuple[str, bool]:
    """Return ``(file_path, is_safetensors)`` for the adapter in ``adapter_path``."""
    safetensors_path = os.path.join(adapter_path, SAFETENSORS_NAME)
    bin_path = os.path.join(adapter_path, BIN_NAME)
    if os.path.isfile(safetensors_path):
        return safetensors_path, True
    if os.path.isfile(bin_path):
        return bin_path, False
    raise FileNotFoundError(f"No {SAFETENSORS_NAME} or {BIN_NAME} found in {adapter_path!r}.")


def load_adapter_state_dict(adapter_path: str, device: str = "cpu") -> dict[str, torch.Tensor]:
    """Read the raw adapter tensors (PEFT on-disk keys). Replaces ``load_peft_weights``."""
    file_path, is_safetensors = _find_adapter_file(adapter_path)
    if is_safetensors:
        from safetensors.torch import load_file

        return load_file(file_path, device=device)
    loaded = torch.load(file_path, map_location=device, weights_only=True)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected adapter checkpoint {file_path!r} to be a state dict, got {type(loaded).__name__}.")
    for key, value in loaded.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor) or value.is_meta:
            raise ValueError(
                f"Expected materialized tensor for adapter key {key!r} in {file_path!r}, got {type(value).__name__}."
            )
    return loaded


def save_adapter_file(
    state: dict[str, torch.Tensor],
    save_directory: str,
    safe_serialization: bool = True,
) -> str:
    """Write the adapter state dict to disk in PEFT format. Returns the file path."""
    os.makedirs(save_directory, exist_ok=True)
    cpu_state = {k: v.detach().to("cpu").contiguous() for k, v in state.items()}
    if safe_serialization:
        from safetensors.torch import save_file

        path = os.path.join(save_directory, SAFETENSORS_NAME)
        save_file(cpu_state, path, metadata={"format": "pt"})
    else:
        path = os.path.join(save_directory, BIN_NAME)
        torch.save(cpu_state, path)
    return path


def infer_moe_mode_from_adapter(adapter_path: str) -> str:
    """Infer ``independent`` / ``shared`` from a stock-PEFT adapter's tensor shapes.

    MoE expert LoRA tensors live under an ``.experts.<spec>.lora_{A,B}`` path.
    Independent (per-expert) tensors are 3-D (leading expert dim); shared
    tensors are 2-D. Defaults to ``independent`` if no MoE tensors are found
    (safest: it is the shape-preserving superset).
    """
    state = load_adapter_state_dict(adapter_path, device="cpu")
    for key, tensor in state.items():
        parts = key.split(".")
        is_moe = ".experts." in key and any(spec in parts for spec in _MOE_SPEC_NAMES)
        if is_moe and _is_lora_key(key):
            return "independent" if tensor.ndim == 3 else "shared"
    logger.warning_rank0(
        f"infer_moe_mode_from_adapter: no MoE expert LoRA tensors found in {adapter_path!r}; "
        "defaulting moe_mode='independent'."
    )
    return "independent"
