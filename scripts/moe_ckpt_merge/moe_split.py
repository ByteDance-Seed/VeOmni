"""
Reverse process of moe_merge.py - splits merged MoE expert weights back to individual experts.

This script takes a HF checkpoint with stacked/fused expert weights and splits them back to
the original per-expert format expected by HuggingFace safetensors, preserving flat
(``model.layers.*``), VL (``model.language_model.layers.*``), and nested Omni
(``thinker.model.layers.*``, ``talker.model.layers.*``) key prefixes.

Supported input formats:
  - v4 veomni format (from moe_merge.py):
      {prefix}.{i}.mlp.experts.gate_proj  [E, I, H]
      {prefix}.{i}.mlp.experts.up_proj    [E, I, H]
      {prefix}.{i}.mlp.experts.down_proj  [E, H, I]

  - v5 fused format (from VeOmni training):
      {prefix}.{i}.mlp.experts.gate_up_proj  [E, 2*I, H]
      {prefix}.{i}.mlp.experts.down_proj     [E, H, I]

Output format (original HF per-expert):
    {prefix}.{i}.mlp.experts.{j}.gate_proj.weight  [I, H]
    {prefix}.{i}.mlp.experts.{j}.up_proj.weight    [I, H]
    {prefix}.{i}.mlp.experts.{j}.down_proj.weight  [H, I]

Usage: python moe_split.py --merge_hf_path <merged_checkpoint> --split_hf_path <output_dir>
"""

import os
import shutil
from argparse import ArgumentParser
from dataclasses import dataclass
from glob import glob
from typing import Generator, Iterable, List, Optional, Tuple

import torch
from safetensors.torch import safe_open
from tqdm import tqdm
from transformers import AutoConfig

from veomni.models import save_model_weights


_EXPERT_SUFFIXES = (
    ".mlp.experts.gate_up_proj",
    ".mlp.experts.gate_proj",
    ".mlp.experts.up_proj",
    ".mlp.experts.down_proj",
)
_VL_AND_FLAT_PREFIXES = (
    "model.language_model.layers",
    "language_model.model.layers",
    "language_model.layers",
    "model.layers",
    "layers",
)
# transformers 5.23+ nests Qwen3-Omni thinker under thinker.model.language_model.layers;
# keep pre-5.23 thinker.model.layers as fallback for older checkpoints.
_THINKER_PREFIXES = (
    "thinker.model.language_model.layers",
    "thinker.model.layers",
)


@dataclass
class StateDictIterator:
    filepath: str

    def __iter__(self) -> Generator[Tuple[str, "torch.Tensor"], None, None]:
        if self.filepath.endswith(".safetensors"):
            with safe_open(self.filepath, framework="pt", device="cpu") as f:
                for key in f.keys():
                    yield key, f.get_tensor(key)

        else:
            state_dict = torch.load(self.filepath, map_location="cpu", weights_only=True, mmap=True)
            for key in state_dict.keys():
                yield key, state_dict[key]


@dataclass
class MoEGroup:
    prefix: str  # e.g. "model.layers", "model.language_model.layers", "thinker.model.layers"
    num_hidden_layers: int
    num_experts: int
    moe_layer_start_idx: int = 0


def _get_moe_config(config) -> Tuple[int, int]:
    """Extract num_experts and first_k_dense_replace from a config object."""
    if hasattr(config, "num_experts"):
        num_experts = config.num_experts
    elif hasattr(config, "n_routed_experts"):
        num_experts = config.n_routed_experts
    elif hasattr(config, "num_local_experts"):
        num_experts = config.num_local_experts
    else:
        raise RuntimeError(f"could not find num_experts in config: {type(config)}")

    moe_layer_start_idx = getattr(config, "first_k_dense_replace", 0)
    return num_experts, moe_layer_start_idx


def _resolve_layer_prefix(
    state_keys: Optional[Iterable[str]],
    default_prefix: str,
    candidates: Tuple[str, ...] = _VL_AND_FLAT_PREFIXES,
) -> str:
    """Match the checkpoint's actual MoE layer prefix when state_dict keys are available."""
    if state_keys is None:
        return default_prefix
    expert_keys = [k for k in state_keys if k.endswith(_EXPERT_SUFFIXES)]
    for candidate in candidates:
        marker = f"{candidate}."
        if any(k.startswith(marker) for k in expert_keys):
            return candidate
    return default_prefix


def _detect_moe_groups(config, state_keys: Optional[Iterable[str]] = None) -> List[MoEGroup]:
    """Detect MoE groups from config, supporting flat, VL, and nested Omni models."""
    groups: List[MoEGroup] = []

    # Qwen3-Omni style with thinker_config / talker_config
    if hasattr(config, "thinker_config") or hasattr(config, "talker_config"):
        if hasattr(config, "thinker_config"):
            thinker_cfg = config.thinker_config
            text_cfg = thinker_cfg.text_config if hasattr(thinker_cfg, "text_config") else thinker_cfg
            num_experts, moe_start = _get_moe_config(text_cfg)
            thinker_prefix = _resolve_layer_prefix(
                state_keys, "thinker.model.language_model.layers", _THINKER_PREFIXES
            )
            groups.append(
                MoEGroup(
                    prefix=thinker_prefix,
                    num_hidden_layers=text_cfg.num_hidden_layers,
                    num_experts=num_experts,
                    moe_layer_start_idx=moe_start,
                )
            )

        if hasattr(config, "talker_config"):
            talker_cfg = config.talker_config
            text_cfg = talker_cfg.text_config if hasattr(talker_cfg, "text_config") else talker_cfg
            if any(hasattr(text_cfg, attr) for attr in ("num_experts", "n_routed_experts", "num_local_experts")):
                num_experts, moe_start = _get_moe_config(text_cfg)
                groups.append(
                    MoEGroup(
                        prefix="talker.model.layers",
                        num_hidden_layers=text_cfg.num_hidden_layers,
                        num_experts=num_experts,
                        moe_layer_start_idx=moe_start,
                    )
                )

        return groups

    # Flat or VL model (qwen3_moe, qwen3_vl_moe, deepseek_v3, etc.)
    has_nested_text_cfg = hasattr(config, "text_config") and config.text_config is not None
    text_cfg = config.text_config if has_nested_text_cfg else config
    num_experts, moe_start = _get_moe_config(text_cfg)
    num_hidden_layers = (
        text_cfg.num_hidden_layers if hasattr(text_cfg, "num_hidden_layers") else config.num_hidden_layers
    )
    default_prefix = "model.language_model.layers" if has_nested_text_cfg else "model.layers"
    prefix = _resolve_layer_prefix(state_keys, default_prefix)
    groups.append(
        MoEGroup(
            prefix=prefix,
            num_hidden_layers=num_hidden_layers,
            num_experts=num_experts,
            moe_layer_start_idx=moe_start,
        )
    )
    return groups


def _split_experts_for_group(state_dict: dict, group: MoEGroup) -> int:
    """Split fused/stacked expert tensors into per-expert HF keys for one MoE group."""
    prefix = group.prefix
    num_experts = group.num_experts
    split_count = 0
    for i in range(group.moe_layer_start_idx, group.num_hidden_layers):
        gate_up_key = f"{prefix}.{i}.mlp.experts.gate_up_proj"
        down_key = f"{prefix}.{i}.mlp.experts.down_proj"
        if gate_up_key in state_dict and down_key in state_dict:
            gate_up_shape = tuple(state_dict[gate_up_key].shape)
            down_shape = tuple(state_dict[down_key].shape)
            expected_gate_up = (num_experts, 2 * down_shape[2], down_shape[1]) if len(down_shape) == 3 else None
            if len(gate_up_shape) != 3 or down_shape[0] != num_experts or gate_up_shape != expected_gate_up:
                raise ValueError(
                    f"Unexpected fused expert layout at {prefix}.{i}.mlp.experts: "
                    f"gate_up_proj={gate_up_shape}, down_proj={down_shape} "
                    f"(expected [E={num_experts}, 2*I, H] and [E={num_experts}, H, I])."
                )

        # Handle v5 fused gate_up_proj [E, 2*I, H] -> gate_proj + up_proj per expert
        if gate_up_key in state_dict:
            gate_up_tensor = state_dict.pop(gate_up_key)
            if gate_up_tensor.ndim != 3 or gate_up_tensor.shape[0] != num_experts or gate_up_tensor.shape[1] % 2 != 0:
                raise ValueError(
                    f"Unexpected gate_up_proj shape {tuple(gate_up_tensor.shape)} for {gate_up_key} "
                    f"(expected [E={num_experts}, 2*I, H])."
                )
            for j in range(num_experts):
                gate, up = gate_up_tensor[j].chunk(2, dim=0)
                state_dict[f"{prefix}.{i}.mlp.experts.{j}.gate_proj.weight"] = gate
                state_dict[f"{prefix}.{i}.mlp.experts.{j}.up_proj.weight"] = up
            split_count += 1

        # Handle v4 separate gate_proj [E, I, H] and up_proj [E, I, H] per expert
        for proj_name in ("gate_proj", "up_proj"):
            stacked_key = f"{prefix}.{i}.mlp.experts.{proj_name}"
            if stacked_key in state_dict:
                stacked_tensor = state_dict.pop(stacked_key)
                if stacked_tensor.ndim != 3 or stacked_tensor.shape[0] != num_experts:
                    raise ValueError(
                        f"Unexpected {proj_name} shape {tuple(stacked_tensor.shape)} for {stacked_key} "
                        f"(expected [E={num_experts}, I, H])."
                    )
                for j in range(num_experts):
                    state_dict[f"{prefix}.{i}.mlp.experts.{j}.{proj_name}.weight"] = stacked_tensor[j]
                split_count += 1

        # Handle down_proj [E, H, I] (same key name in both v4 and v5)
        if down_key in state_dict:
            stacked_tensor = state_dict.pop(down_key)
            if stacked_tensor.ndim != 3 or stacked_tensor.shape[0] != num_experts:
                raise ValueError(
                    f"Unexpected down_proj shape {tuple(stacked_tensor.shape)} for {down_key} "
                    f"(expected [E={num_experts}, H, I])."
                )
            for j in range(num_experts):
                state_dict[f"{prefix}.{i}.mlp.experts.{j}.down_proj.weight"] = stacked_tensor[j]
            split_count += 1

    return split_count


def _copy_non_weight_files(src_dir: str, dst_dir: str) -> None:
    """Copy config, tokenizer, and processor assets without round-tripping through Python."""
    weight_extensions = {".safetensors", ".bin", ".pt", ".pth"}
    skip_files = {"model.safetensors.index.json", "pytorch_model.bin.index.json"}
    dst_real = os.path.realpath(dst_dir)

    def _ignore_dst(cur_dir: str, names: List[str]) -> List[str]:
        return [name for name in names if os.path.realpath(os.path.join(cur_dir, name)) == dst_real]

    for filename in os.listdir(src_dir):
        src_path = os.path.join(src_dir, filename)
        if os.path.realpath(src_path) == dst_real:
            continue
        if os.path.isdir(src_path):
            if not filename.startswith("."):
                shutil.copytree(src_path, os.path.join(dst_dir, filename), ignore=_ignore_dst, dirs_exist_ok=True)
            continue
        if os.path.splitext(filename)[1] in weight_extensions or filename in skip_files:
            continue
        shutil.copy2(src_path, os.path.join(dst_dir, filename))


def main(merge_hf_path: str, split_hf_path: str) -> None:
    src_real = os.path.realpath(merge_hf_path)
    dst_real = os.path.realpath(split_hf_path)
    if os.path.commonpath([src_real, dst_real]) == dst_real:
        raise ValueError(
            f"split_hf_path ({split_hf_path!r}) must not equal or contain merge_hf_path ({merge_hf_path!r})."
        )

    config = AutoConfig.from_pretrained(merge_hf_path, trust_remote_code=True)

    safetensor_files = sorted(glob(os.path.join(merge_hf_path, "*.safetensors")))
    state_dict_iterators = [StateDictIterator(shard_file) for shard_file in safetensor_files]
    new_state_dict = {}
    for state_dict_iterator in tqdm(state_dict_iterators, desc="Loading checkpoint shards"):
        for name, tensor in state_dict_iterator:
            new_state_dict[name] = tensor.cpu()

    total_split = 0
    for group in _detect_moe_groups(config, new_state_dict.keys()):
        total_split += _split_experts_for_group(new_state_dict, group)

    if total_split == 0:
        raise RuntimeError(
            f"No fused or stacked MoE expert tensors matched in {merge_hf_path!r}; "
            "refusing to write an unchanged checkpoint."
        )
    leftover_fused = [k for k in new_state_dict if k.endswith(_EXPERT_SUFFIXES)]
    if leftover_fused:
        raise RuntimeError(
            f"Unsplit MoE expert tensors remain after processing {merge_hf_path!r}: {leftover_fused[:5]}"
        )

    os.makedirs(split_hf_path, exist_ok=True)
    _copy_non_weight_files(merge_hf_path, split_hf_path)
    save_model_weights(split_hf_path, new_state_dict)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--merge_hf_path", type=str, required=True)
    parser.add_argument("--split_hf_path", type=str, required=True)
    args = parser.parse_args()
    main(args.merge_hf_path, args.split_hf_path)
