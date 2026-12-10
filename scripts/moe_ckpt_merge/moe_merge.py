import os
import shutil
import warnings
from argparse import ArgumentParser
from dataclasses import dataclass
from glob import glob
from typing import Generator, List, Tuple

import torch
from safetensors.torch import safe_open
from tqdm import tqdm
from transformers import AutoConfig

from veomni.models import save_model_weights


_DEPRECATION_MESSAGE = (
    "scripts/moe_ckpt_merge/moe_merge.py is deprecated: VeOmni now stacks per-expert "
    "weights on-the-fly at model load time, so you can pass the original HuggingFace "
    "checkpoint directly to training. This script will be removed in a future release. "
    "Pre-merging is still useful for very large checkpoints (e.g. Qwen3-235B) when you "
    "want to amortize the stacking cost across many runs."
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
    prefix: str  # e.g. "model.layers", "thinker.model.language_model.layers", "talker.model.layers"
    num_hidden_layers: int
    num_experts: int
    moe_layer_start_idx: int = 0


def _get_moe_config(config) -> Tuple[int, int]:
    """Extract num_experts and first_k_dense_replace from a config object."""
    if hasattr(config, "num_experts"):
        num_experts = config.num_experts
    elif hasattr(config, "n_routed_experts"):
        num_experts = config.n_routed_experts
    else:
        raise RuntimeError(f"could not find num_experts in config: {type(config)}")

    if hasattr(config, "first_k_dense_replace"):
        moe_layer_start_idx = config.first_k_dense_replace
    else:
        moe_layer_start_idx = 0

    return num_experts, moe_layer_start_idx


def _detect_moe_groups(config) -> List[MoEGroup]:
    """Detect MoE groups from config, supporting both flat and nested (omni) models."""
    groups = []

    # Case 1: Qwen3-Omni style with thinker_config / talker_config
    if hasattr(config, "thinker_config") or hasattr(config, "talker_config"):
        if hasattr(config, "thinker_config"):
            thinker_cfg = config.thinker_config
            text_cfg = thinker_cfg.text_config if hasattr(thinker_cfg, "text_config") else thinker_cfg
            num_experts, moe_start = _get_moe_config(text_cfg)
            groups.append(
                MoEGroup(
                    # transformers 5.23.0 inserted the `*ThinkerModel` hop, so the
                    # backbone sits at `thinker.model.language_model.layers`. Both
                    # spellings are accepted on the way in: `_merge_experts_for_group`
                    # falls back when one yields no keys.
                    prefix="thinker.model.language_model.layers",
                    num_hidden_layers=text_cfg.num_hidden_layers,
                    num_experts=num_experts,
                    moe_layer_start_idx=moe_start,
                )
            )

        if hasattr(config, "talker_config"):
            talker_cfg = config.talker_config
            text_cfg = talker_cfg.text_config if hasattr(talker_cfg, "text_config") else talker_cfg
            if hasattr(text_cfg, "num_experts") or hasattr(text_cfg, "n_routed_experts"):
                num_experts, moe_start = _get_moe_config(text_cfg)
                groups.append(
                    MoEGroup(
                        # The talker has no intermediate `*ThinkerModel` hop: its backbone
                        # is `Qwen3OmniMoeTalkerModel` directly, so the keys stay at
                        # `talker.model.layers.*` in 5.24.1 as they were in 5.16.1.
                        prefix="talker.model.layers",
                        num_hidden_layers=text_cfg.num_hidden_layers,
                        num_experts=num_experts,
                        moe_layer_start_idx=moe_start,
                    )
                )

        return groups

    # Case 2: Flat model (qwen3moe, deepseek, etc.)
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


def _merge_experts_for_group(state_dict: dict, group: MoEGroup):
    """Merge per-expert weights into stacked tensors for one MoE group."""
    prefix = group.prefix
    print(
        f"Merging experts for '{prefix}': layers {group.moe_layer_start_idx}-{group.num_hidden_layers - 1}, "
        f"{group.num_experts} experts"
    )

    # Accept the pre-5.23 flat spelling too: a checkpoint released before 5.23.0
    # spells the backbone `...model.layers.*`, and the script is pointed at such
    # checkpoints by design.
    if not any(key.startswith(f"{prefix}.") for key in state_dict):
        legacy_prefix = prefix.replace(".language_model.", ".")
        if legacy_prefix != prefix and any(key.startswith(f"{legacy_prefix}.") for key in state_dict):
            print(f"  '{prefix}' not found; using the pre-5.23 spelling '{legacy_prefix}'")
            prefix = legacy_prefix
        else:
            tried = (
                f"'{prefix}' or its pre-5.23 spelling '{legacy_prefix}'"
                if legacy_prefix != prefix
                else f"'{prefix}'"
            )
            raise ValueError(f"no expert weights found under {tried}; nothing to merge for {group!r}")

    for i in range(group.moe_layer_start_idx, group.num_hidden_layers):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            tensors = []
            for j in range(group.num_experts):
                key = f"{prefix}.{i}.mlp.experts.{j}.{proj}.weight"
                tensors.append(state_dict.pop(key))
            state_dict[f"{prefix}.{i}.mlp.experts.{proj}"] = torch.stack(tensors)


def _copy_non_weight_files(src_dir: str, dst_dir: str):
    """Copy all non-weight files from source to destination to preserve tokenizer configs faithfully.

    This avoids round-tripping tokenizer through Python objects (load + save_pretrained),
    which can lose fields like chat_template for custom tokenizers.
    """
    weight_extensions = {".safetensors", ".bin", ".pt", ".pth"}
    # Weight index files will be regenerated by save_model_weights with correct merged key mapping
    skip_files = {"model.safetensors.index.json", "pytorch_model.bin.index.json"}
    for filename in os.listdir(src_dir):
        src_path = os.path.join(src_dir, filename)
        if os.path.isdir(src_path):
            if not filename.startswith("."):
                shutil.copytree(src_path, os.path.join(dst_dir, filename), dirs_exist_ok=True)
            continue
        if os.path.splitext(filename)[1] in weight_extensions:
            continue
        if filename in skip_files:
            continue
        shutil.copy2(src_path, os.path.join(dst_dir, filename))
    print(f"Copied non-weight files from {src_dir} to {dst_dir}")


def main(raw_hf_path, merge_hf_path):
    warnings.warn(_DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
    print(f"DeprecationWarning: {_DEPRECATION_MESSAGE}")
    torch.set_default_dtype(torch.bfloat16)
    os.makedirs(merge_hf_path, exist_ok=True)

    config = AutoConfig.from_pretrained(raw_hf_path, trust_remote_code=True)

    safetensor_files = list(glob(os.path.join(raw_hf_path, "*.safetensors")))
    safetensor_files.sort()
    state_dict_iterators = [StateDictIterator(shard_file) for shard_file in safetensor_files]
    new_state_dict = {}
    for state_dict_iterator in tqdm(state_dict_iterators, desc="Loading checkpoint shards"):
        for name, tensor in state_dict_iterator:
            new_state_dict[name] = tensor.cpu()

    print(new_state_dict.keys())

    moe_groups = _detect_moe_groups(config)
    print(f"Detected {len(moe_groups)} MoE group(s)")
    for group in moe_groups:
        _merge_experts_for_group(new_state_dict, group)

    # Copy all non-weight files (tokenizer, config, etc.) directly from source
    # to preserve custom tokenizer fields like chat_template faithfully
    _copy_non_weight_files(raw_hf_path, merge_hf_path)

    # Save only the merged weights (config already copied above)
    save_model_weights(merge_hf_path, new_state_dict)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--raw_hf_path", type=str, required=True)
    parser.add_argument("--merge_hf_path", type=str, required=True)
    args = parser.parse_args()
    main(args.raw_hf_path, args.merge_hf_path)
