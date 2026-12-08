"""
Reverse process of moe_merge.py - splits merged MoE expert weights back to individual experts.

This script takes a HF checkpoint with stacked/fused expert weights and splits them back to
the original per-expert format expected by HuggingFace safetensors, preserving flat
(``model.layers.*``) and nested Omni (``thinker.model.layers.*``, ``talker.model.layers.*``)
key prefixes.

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
from typing import Generator, List, Tuple

import torch
from safetensors.torch import safe_open
from tqdm import tqdm
from transformers import AutoConfig

from veomni.models import save_model_weights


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
    prefix: str  # e.g. "model.layers", "thinker.model.layers", "talker.model.layers"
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


def _detect_moe_groups(config) -> List[MoEGroup]:
    """Detect MoE groups from config, supporting both flat and nested (Omni) models."""
    groups: List[MoEGroup] = []

    # Qwen3-Omni style with thinker_config / talker_config
    if hasattr(config, "thinker_config") or hasattr(config, "talker_config"):
        if hasattr(config, "thinker_config"):
            thinker_cfg = config.thinker_config
            text_cfg = thinker_cfg.text_config if hasattr(thinker_cfg, "text_config") else thinker_cfg
            num_experts, moe_start = _get_moe_config(text_cfg)
            groups.append(
                MoEGroup(
                    prefix="thinker.model.layers",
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

    # Flat or VL model (qwen3_moe, deepseek_v3, etc.)
    text_cfg = config.text_config if hasattr(config, "text_config") else config
    num_experts, moe_start = _get_moe_config(text_cfg)
    num_hidden_layers = (
        text_cfg.num_hidden_layers if hasattr(text_cfg, "num_hidden_layers") else config.num_hidden_layers
    )
    groups.append(
        MoEGroup(
            prefix="model.layers",
            num_hidden_layers=num_hidden_layers,
            num_experts=num_experts,
            moe_layer_start_idx=moe_start,
        )
    )
    return groups


def _split_experts_for_group(state_dict: dict, group: MoEGroup) -> None:
    """Split fused/stacked expert tensors into per-expert HF keys for one MoE group."""
    prefix = group.prefix
    num_experts = group.num_experts
    for i in range(group.moe_layer_start_idx, group.num_hidden_layers):
        # Handle v5 fused gate_up_proj [E, 2*I, H] -> gate_proj + up_proj per expert
        gate_up_key = f"{prefix}.{i}.mlp.experts.gate_up_proj"
        if gate_up_key in state_dict:
            gate_up_tensor = state_dict.pop(gate_up_key)
            for j in range(num_experts):
                gate, up = gate_up_tensor[j].chunk(2, dim=0)
                state_dict[f"{prefix}.{i}.mlp.experts.{j}.gate_proj.weight"] = gate
                state_dict[f"{prefix}.{i}.mlp.experts.{j}.up_proj.weight"] = up

        # Handle v4 separate gate_proj [E, I, H] and up_proj [E, I, H] per expert
        for proj_name in ("gate_proj", "up_proj"):
            stacked_key = f"{prefix}.{i}.mlp.experts.{proj_name}"
            if stacked_key in state_dict:
                stacked_tensor = state_dict.pop(stacked_key)
                for j in range(num_experts):
                    state_dict[f"{prefix}.{i}.mlp.experts.{j}.{proj_name}.weight"] = stacked_tensor[j]

        # Handle down_proj [E, H, I] (same key name in both v4 and v5)
        down_key = f"{prefix}.{i}.mlp.experts.down_proj"
        if down_key in state_dict:
            stacked_tensor = state_dict.pop(down_key)
            for j in range(num_experts):
                state_dict[f"{prefix}.{i}.mlp.experts.{j}.down_proj.weight"] = stacked_tensor[j]


def _copy_non_weight_files(src_dir: str, dst_dir: str) -> None:
    """Copy config, tokenizer, and processor assets without round-tripping through Python."""
    weight_extensions = {".safetensors", ".bin", ".pt", ".pth"}
    skip_files = {"model.safetensors.index.json", "pytorch_model.bin.index.json"}
    for filename in os.listdir(src_dir):
        src_path = os.path.join(src_dir, filename)
        if os.path.isdir(src_path):
            if not filename.startswith("."):
                shutil.copytree(src_path, os.path.join(dst_dir, filename), dirs_exist_ok=True)
            continue
        if os.path.splitext(filename)[1] in weight_extensions or filename in skip_files:
            continue
        shutil.copy2(src_path, os.path.join(dst_dir, filename))


def main(merge_hf_path: str, split_hf_path: str) -> None:
    os.makedirs(split_hf_path, exist_ok=True)

    config = AutoConfig.from_pretrained(merge_hf_path, trust_remote_code=True)

    safetensor_files = sorted(glob(os.path.join(merge_hf_path, "*.safetensors")))
    state_dict_iterators = [StateDictIterator(shard_file) for shard_file in safetensor_files]
    new_state_dict = {}
    for state_dict_iterator in tqdm(state_dict_iterators, desc="Loading checkpoint shards"):
        for name, tensor in state_dict_iterator:
            new_state_dict[name] = tensor.cpu()

    for group in _detect_moe_groups(config):
        _split_experts_for_group(new_state_dict, group)

    _copy_non_weight_files(merge_hf_path, split_hf_path)
    save_model_weights(split_hf_path, new_state_dict)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--merge_hf_path", type=str, required=True)
    parser.add_argument("--split_hf_path", type=str, required=True)
    args = parser.parse_args()
    main(args.merge_hf_path, args.split_hf_path)
