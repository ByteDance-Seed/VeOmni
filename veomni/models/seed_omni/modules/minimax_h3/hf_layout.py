"""Load MiniMax-H3 (AV + Image) directly from multi-directory HF release trees.

Direct loading, split-checkpoint conversion, and HF export all share these
layouts. Component shards are symlinked into a temporary HF index so no weights
are copied on load.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import tempfile
from collections.abc import Collection, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from transformers import PretrainedConfig

from ...utils.hf_layout import (
    OMNI_HF_LAYOUT_DETECTORS,
    OMNI_HF_LAYOUT_REGISTRY,
    OmniHFLayout,
    OmniHFModuleLayout,
    copy_source_non_weight_files,
)
from .audio_vae.configuration import MiniMaxH3AudioVaeConfig
from .dit.configuration import MiniMaxH3DiTConfig, load_pdd_release
from .image_vae.configuration import MiniMaxH3ImageVaeConfig
from .text_encoder.configuration import MiniMaxH3TextEncoderConfig
from .video_vae.configuration import MiniMaxH3VideoVaeConfig


TEXT = "minimax_h3_text_encoder"
VIDEO_VAE = "minimax_h3_video_vae"
AUDIO_VAE = "minimax_h3_audio_vae"
IMAGE_VAE = "minimax_h3_image_vae"
DIT = "minimax_h3_dit"

_TEXT_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.")

_DIT_PREFIXES = (
    "audio_patch_proj.",
    "blocks.",
    "condition_proj.",
    "final_layer.",
    "time_embedder.",
    "token_refiner.",
    "video_patch_proj.",
)
_TEXT_PREFIXES = (
    "model.language_model.",
    "model.visual.",
)
_VIDEO_VAE_PREFIXES = (
    "encoder.conv_in.",
    "encoder.conv_out.",
    "encoder.down.",
    "encoder.norm_out.",
    "decoder.norm_out.",
    "decoder.proj_out.",
    "decoder.register_tokens",
    "decoder.transformer_blocks.",
    "decoder.x_embedder.",
    "quant_conv.",
    "post_quant_conv.",
)
_AUDIO_VAE_PREFIXES = (
    "dec_in_proj.",
    "decoder.activation_post.",
    "decoder.conv_post.",
    "decoder.conv_pre.",
    "decoder.resblocks.",
    "decoder.ups.",
    "encoder.block.",
    "logs_proj.",
    "mean_proj.",
    "pre_block.",
)
_IMAGE_VAE_PREFIXES = (
    "encoder.",
    "decoder.",
    "quant_conv.",
    "post_quant_conv.",
)

_VIDEO_VAE_SUFFIX_ADDS = (".scale1", ".scale2")
_AUDIO_VAE_SUFFIX_ADDS = (".q_bias", ".v_bias", ".zero_k_bias")

_DIT_CONFIG_KEYS = (
    "num_layers",
    "token_refiner_num_layers",
    "hidden_size",
    "num_attention_heads",
    "attention_head_dim",
    "ffn_hidden_size",
    "latents_dim",
    "audio_latents_dim",
    "patch_size",
    "text_dim",
    "timestep_input_dim",
    "time_embed_hidden_size",
    "time_embed_dim",
    "adaln_out_features",
    "final_adaln_out_features",
    "rope_inv_freq_len",
    "norm_eps",
    "qk_norm_eps",
    "final_norm_eps",
)


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _root(path: str) -> Path:
    p = Path(path)
    if p.name == "transformer" and not (p / "transformer").is_dir():
        return p.parent
    return p


def _is_minimax_h3_transformer_dir(root: Path) -> bool:
    cfg_path = root / "transformer" / "config.json"
    if not cfg_path.is_file():
        return False
    cfg = _json(cfg_path)
    return (
        cfg.get("_class_name") == "MiniMaxH3DiTModel"
        or cfg.get("model_type") == "minimax_h3_dit"
        or ({"adaln_out_features", "token_refiner_num_layers", "rope_inv_freq_len"} <= cfg.keys())
    )


def is_minimax_h3_av_tree(path: str) -> bool:
    """Return True when ``path`` is a MiniMax-H3 AV (T2VA/FL2VA/Ref2VA) release tree."""
    root = _root(path)
    if not _is_minimax_h3_transformer_dir(root):
        return False
    return (root / "video_vae").is_dir() and (root / "audio_vae").is_dir() and (root / "text_encoder").is_dir()


def is_minimax_h3_image_tree(path: str) -> bool:
    """Return True when ``path`` is a MiniMax-H3-Image (T2I/I2I + PDD) release tree."""
    root = _root(path)
    if not _is_minimax_h3_transformer_dir(root):
        return False
    if (root / "video_vae").is_dir() or (root / "audio_vae").is_dir():
        return False
    return (root / "vae" / "config.json").is_file() and (root / "text_encoder").is_dir()


def _video_vae_shard_dir(root: Path) -> Path:
    source_dir = root / "video_vae" / "source"
    return source_dir if source_dir.is_dir() else root / "video_vae"


def _component_shards(directory: Path) -> tuple[list[Path], dict[str, str] | None]:
    indexes = sorted(directory.glob("*.safetensors.index.json"))
    if len(indexes) > 1:
        raise ValueError(f"Ambiguous component weight indexes under {directory}")
    if not indexes:
        return sorted(directory.glob("*.safetensors")), None
    index = _json(indexes[0])["weight_map"]
    names = sorted(set(index.values()))
    if any(Path(n).name != n or "/" in n or "\\" in n or ":" in n or not n.endswith(".safetensors") for n in names):
        raise ValueError(f"Expected component-local safetensors shard names in {indexes[0]}")
    return [directory / n for n in names], index


def _load_text_assets(root: str) -> dict[str, Any]:
    from transformers import AutoProcessor, AutoTokenizer

    base = _root(root)
    proc_dir = base / "processor"
    tok_dir = base / "tokenizer"
    assets: dict[str, Any] = {}
    if proc_dir.is_dir():
        processor = AutoProcessor.from_pretrained(str(proc_dir), local_files_only=True)
        assets["processor"] = processor
        if getattr(processor, "tokenizer", None) is not None:
            assets["tokenizer"] = processor.tokenizer
    if "tokenizer" not in assets and tok_dir.is_dir():
        assets["tokenizer"] = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    return assets


def _is_unused_text_key(key: str, num_retained_layers: int) -> bool:
    if key.startswith("lm_head.") or key.startswith("model.language_model.norm."):
        return True
    match = _TEXT_LAYER_RE.match(key)
    return match is not None and int(match.group(1)) >= num_retained_layers


def _route_video_vae_key(source_key: str) -> str | None:
    if "mask_token" in source_key:
        return None
    target = source_key
    if "register_tokens" in target and not target.endswith(".weight"):
        target = target + ".weight"
    elif target.endswith(_VIDEO_VAE_SUFFIX_ADDS):
        target = target + ".weight"
    return "vae." + target


def _unroute_video_vae_key(module_key: str) -> str | None:
    if not module_key.startswith("vae."):
        return None
    inner = module_key[len("vae.") :]
    if inner.endswith(".register_tokens.weight") or inner == "register_tokens.weight":
        return inner[: -len(".weight")]
    for suffix in _VIDEO_VAE_SUFFIX_ADDS:
        if inner.endswith(suffix + ".weight"):
            return inner[: -len(".weight")]
    return inner


def _route_audio_vae_key(source_key: str) -> str:
    target = source_key
    if target.endswith(_AUDIO_VAE_SUFFIX_ADDS):
        target = target + ".weight"
    return "vae." + target


def _unroute_audio_vae_key(module_key: str) -> str | None:
    if not module_key.startswith("vae."):
        return None
    inner = module_key[len("vae.") :]
    for suffix in _AUDIO_VAE_SUFFIX_ADDS:
        if inner.endswith(suffix + ".weight"):
            return inner[: -len(".weight")]
    return inner


def _dominant_dtype(seen: set[str]) -> str:
    if "BF16" in seen:
        return "bfloat16"
    if "F16" in seen:
        return "float16"
    if "F32" in seen:
        return "float32"
    raise ValueError(f"Unsupported checkpoint weight dtypes: {sorted(seen)}")


def _read_av_config(root_str: str) -> PretrainedConfig:
    root = _root(root_str)
    if not is_minimax_h3_av_tree(str(root)):
        raise ValueError(f"Not a MiniMax-H3 AV component tree: {root}")
    transformer = _json(root / "transformer" / "config.json")
    model_index = _json(root / "model_index.json") if (root / "model_index.json").is_file() else {}
    h3_meta = model_index.get("_minimax_h3") or {}
    shifts = h3_meta.get("sigma_shift_scales") or {}
    text_cfg_path = root / "text_encoder" / "config.json"
    text_cfg = _json(text_cfg_path) if text_cfg_path.is_file() else {}
    return PretrainedConfig(
        transformer=transformer,
        text_encoder=text_cfg,
        sigma_shift_video=float(shifts.get("video", 12.0)),
        sigma_shift_audio=float(shifts.get("audio", 3.0)),
        partition=str(h3_meta.get("partition", "fl2va")),
        module_dtypes=_av_manifest(str(root))[1],
    )


def _read_image_config(root_str: str) -> PretrainedConfig:
    root = _root(root_str)
    if not is_minimax_h3_image_tree(str(root)):
        raise ValueError(f"Not a MiniMax-H3-Image component tree: {root}")
    transformer = _json(root / "transformer" / "config.json")
    vae_cfg = _json(root / "vae" / "config.json")
    text_cfg_path = root / "text_encoder" / "config.json"
    text_cfg = _json(text_cfg_path) if text_cfg_path.is_file() else {}
    num_pdd_heads = 0
    pdd_sigmas = None
    if (root / "pdd_fused_heads.safetensors").is_file():
        pdd_state, sigmas = load_pdd_release(root)
        num_pdd_heads = int(pdd_state["video_out.weight"].shape[0])
        pdd_sigmas = list(sigmas)
    return PretrainedConfig(
        transformer=transformer,
        vae=vae_cfg,
        text_encoder=text_cfg,
        num_pdd_heads=num_pdd_heads,
        pdd_sigmas=pdd_sigmas,
        module_dtypes=_image_manifest(str(root))[1],
    )


def _build_av_text_config(c: PretrainedConfig) -> MiniMaxH3TextEncoderConfig:
    return MiniMaxH3TextEncoderConfig(
        num_retained_layers=64,
        task_mode="fl2va" if c.partition == "fl2va" else ("ref2va" if c.partition == "ref2va" else "t2va"),
        dtype=c.module_dtypes[TEXT],
    )


def _build_av_video_vae_config(c: PretrainedConfig) -> MiniMaxH3VideoVaeConfig:
    return MiniMaxH3VideoVaeConfig(
        latent_channels=int(c.transformer.get("latents_dim", 24)),
        patch_size=list(c.transformer.get("patch_size", [1, 2, 2])),
        dtype="bfloat16",
    )


def _build_av_audio_vae_config(c: PretrainedConfig) -> MiniMaxH3AudioVaeConfig:
    return MiniMaxH3AudioVaeConfig(
        latent_channels=int(c.transformer.get("audio_latents_dim", 32)),
        dtype="bfloat16",
    )


def _build_av_dit_config(c: PretrainedConfig) -> MiniMaxH3DiTConfig:
    t = c.transformer
    return MiniMaxH3DiTConfig(
        **{k: t[k] for k in _DIT_CONFIG_KEYS if k in t},
        audio_enabled=True,
        num_pdd_heads=0,
        sigma_shift_video=c.sigma_shift_video,
        sigma_shift_audio=c.sigma_shift_audio,
        use_keyframe_condition=(c.partition == "fl2va"),
        dtype=c.module_dtypes[DIT],
    )


def _build_image_text_config(c: PretrainedConfig) -> MiniMaxH3TextEncoderConfig:
    return MiniMaxH3TextEncoderConfig(
        num_retained_layers=50,
        task_mode="t2i",
        max_sequence_length=4096,
        dtype=c.module_dtypes[TEXT],
    )


def _build_image_vae_config(c: PretrainedConfig) -> MiniMaxH3ImageVaeConfig:
    return MiniMaxH3ImageVaeConfig(
        latent_channels=int(c.vae.get("latent_channels", 24)),
        vae_config=dict(c.vae),
        dtype="float32",
    )


def _build_image_dit_config(c: PretrainedConfig) -> MiniMaxH3DiTConfig:
    t = c.transformer
    return MiniMaxH3DiTConfig(
        **{k: t[k] for k in _DIT_CONFIG_KEYS if k in t},
        audio_enabled=False,
        num_pdd_heads=int(c.num_pdd_heads),
        pdd_sigmas=c.pdd_sigmas,
        use_keyframe_condition=False,
        dtype=c.module_dtypes[DIT],
    )


def _load_pdd_generated_tensors(source_path: str, module_config: MiniMaxH3DiTConfig) -> dict[str, torch.Tensor]:
    root = _root(source_path)
    pdd_file = root / "pdd_fused_heads.safetensors"
    if not pdd_file.is_file() or module_config.num_pdd_heads <= 0:
        return {}
    state, _ = load_pdd_release(root)
    weight = state["video_out.weight"].to(torch.float32)
    bias = state["video_out.bias"].to(torch.float32)
    if weight.shape[0] != module_config.num_pdd_heads:
        raise ValueError(
            f"pdd_fused_heads.safetensors has {weight.shape[0]} heads, expected {module_config.num_pdd_heads}."
        )
    tensors: dict[str, torch.Tensor] = {}
    for idx in range(module_config.num_pdd_heads):
        tensors[f"dit.final_layer.pdd_out.{idx}.weight"] = weight[idx].contiguous()
        tensors[f"dit.final_layer.pdd_out.{idx}.bias"] = bias[idx].contiguous()
    return tensors


def _export_pdd_state(model: torch.nn.Module, module_state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Re-stack split PDD heads back into ``pdd_fused_heads.safetensors`` format on export."""
    import torch.distributed as dist

    num_heads = int(getattr(model.config, "num_pdd_heads", 0))
    if num_heads <= 0:
        return dict(module_state)

    out = dict(module_state)
    w_keys = [f"dit.final_layer.pdd_out.{idx}.weight" for idx in range(num_heads)]
    b_keys = [f"dit.final_layer.pdd_out.{idx}.bias" for idx in range(num_heads)]
    if not all(k in out for k in w_keys) or not all(k in out for k in b_keys):
        return out

    is_rank0 = not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0

    def _gather(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.full_tensor() if hasattr(tensor, "full_tensor") else tensor

    weights = [_gather(out.pop(k)) for k in w_keys]
    biases = [_gather(out.pop(k)) for k in b_keys]
    if is_rank0:
        out["dit.final_layer.pdd_out.weight"] = torch.stack(weights, dim=0).contiguous()
        out["dit.final_layer.pdd_out.bias"] = torch.stack(biases, dim=0).contiguous()
    return out


class MiniMaxH3AVHFLayout(OmniHFLayout):
    """Multi-directory HF layout for MiniMax-H3 AV (T2VA / FL2VA / Ref2VA)."""

    def resolve_source_path(self, source_path: str) -> str:
        return str(_root(source_path))

    def route(self, source_key: str) -> tuple[str, str] | None:
        if source_key == "rope.inv_freq" or source_key == "decoder.mask_token":
            return None
        if _is_unused_text_key(source_key, num_retained_layers=64):
            return None
        if source_key.startswith(_DIT_PREFIXES):
            return DIT, "dit." + source_key
        if source_key.startswith(_TEXT_PREFIXES):
            return TEXT, "text_encoder." + source_key
        if source_key.startswith(_VIDEO_VAE_PREFIXES):
            target = _route_video_vae_key(source_key)
            return None if target is None else (VIDEO_VAE, target)
        if source_key.startswith(_AUDIO_VAE_PREFIXES):
            return AUDIO_VAE, _route_audio_vae_key(source_key)
        raise ValueError(f"MiniMax-H3 AV layout has no route for checkpoint key {source_key!r}.")

    def source_key(self, module: str, module_key: str, available: Collection[str] | None = None) -> str | None:
        key: str | None = None
        if module == DIT and module_key.startswith("dit."):
            key = module_key[len("dit.") :]
        elif module == TEXT and module_key.startswith("text_encoder."):
            key = module_key[len("text_encoder.") :]
        elif module == VIDEO_VAE:
            key = _unroute_video_vae_key(module_key)
        elif module == AUDIO_VAE:
            key = _unroute_audio_vae_key(module_key)
        if key is None:
            return None
        if available is not None and key not in available:
            return None
        return key if self.route(key) == (module, module_key) else None

    def validate_module_state(self, root: str, name: str, model: torch.nn.Module) -> None:
        expected = {key: tuple(t.shape) for key, t in model.state_dict().items()}
        actual = _av_manifest(str(_root(root)))[2][name]
        if expected != actual:
            mismatched = sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])
            raise ValueError(
                f"{name} weight mismatch: missing={sorted(expected.keys() - actual.keys())[:10]}, "
                f"unexpected={sorted(actual.keys() - expected.keys())[:10]}, shape mismatch={mismatched[:10]}"
            )

    def source_weight_files(self, source_path: str) -> dict[str, str]:
        return _av_manifest(str(_root(source_path)))[0]

    def resolve_weights_path(self, source_path: str) -> str:
        return _staged_weights(str(_root(source_path)), variant="av")

    def build_fqn_to_index_mapping(self, weight_files: Mapping[str, str]) -> dict[str, int]:
        indices = {path: i for i, path in enumerate(sorted(set(weight_files.values())), 1)}
        return {key: indices[path] for key, path in weight_files.items()}

    def finalize_exported_shards(self, source_path: str, save_path: str, weight_files: Mapping[str, str]) -> None:
        root, out = _root(source_path), Path(save_path)
        copy_source_non_weight_files(str(root), str(out))
        files = sorted(set(weight_files.values()))
        for i, rel in enumerate(files, 1):
            target = out / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            (out / f"model-{i:05d}-of-{len(files):05d}.safetensors").replace(target)
        (out / "model.safetensors.index.json").unlink(missing_ok=True)
        for comp in ("transformer", "text_encoder", "video_vae", "audio_vae"):
            src_comp = root / comp
            if src_comp.is_dir():
                copy_source_non_weight_files(str(src_comp), str(out / comp))
                for index in src_comp.rglob("*.safetensors.index.json"):
                    rel_idx = index.relative_to(root)
                    (out / rel_idx).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(index, out / rel_idx)
        for asset_dir in ("processor", "tokenizer"):
            if (root / asset_dir).is_dir():
                shutil.copytree(root / asset_dir, out / asset_dir, dirs_exist_ok=True)


class MiniMaxH3ImageHFLayout(OmniHFLayout):
    """Multi-directory HF layout for MiniMax-H3-Image (T2I / I2I + 6-step PDD)."""

    def resolve_source_path(self, source_path: str) -> str:
        return str(_root(source_path))

    def route(self, source_key: str) -> tuple[str, str] | None:
        if source_key in ("rope.inv_freq", "video_out.weight", "video_out.bias"):
            return None
        if _is_unused_text_key(source_key, num_retained_layers=50):
            return None
        if source_key.startswith(_DIT_PREFIXES):
            return DIT, "dit." + source_key
        if source_key.startswith(_TEXT_PREFIXES):
            return TEXT, "text_encoder." + source_key
        if source_key.startswith(_IMAGE_VAE_PREFIXES):
            return IMAGE_VAE, "vae." + source_key
        raise ValueError(f"MiniMax-H3-Image layout has no route for checkpoint key {source_key!r}.")

    def source_key(self, module: str, module_key: str, available: Collection[str] | None = None) -> str | None:
        if module == DIT and module_key in ("dit.final_layer.pdd_out.weight", "dit.final_layer.pdd_out.bias"):
            key = "video_out.weight" if module_key.endswith(".weight") else "video_out.bias"
            if available is not None and key not in available:
                return None
            return key
        key: str | None = None
        if module == DIT and module_key.startswith("dit."):
            if module_key.startswith("dit.final_layer.pdd_out."):
                return None
            key = module_key[len("dit.") :]
        elif module == TEXT and module_key.startswith("text_encoder."):
            key = module_key[len("text_encoder.") :]
        elif module == IMAGE_VAE and module_key.startswith("vae."):
            key = module_key[len("vae.") :]
        if key is None:
            return None
        if available is not None and key not in available:
            return None
        return key if self.route(key) == (module, module_key) else None

    def validate_module_state(self, root: str, name: str, model: torch.nn.Module) -> None:
        expected = {
            key: tuple(t.shape)
            for key, t in model.state_dict().items()
            if not key.startswith("dit.final_layer.pdd_out.")
        }
        actual = _image_manifest(str(_root(root)))[2][name]
        if expected != actual:
            mismatched = sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])
            raise ValueError(
                f"{name} weight mismatch: missing={sorted(expected.keys() - actual.keys())[:10]}, "
                f"unexpected={sorted(actual.keys() - expected.keys())[:10]}, shape mismatch={mismatched[:10]}"
            )

    def source_weight_files(self, source_path: str) -> dict[str, str]:
        return _image_manifest(str(_root(source_path)))[0]

    def resolve_weights_path(self, source_path: str) -> str:
        return _staged_weights(str(_root(source_path)), variant="image")

    def build_fqn_to_index_mapping(self, weight_files: Mapping[str, str]) -> dict[str, int]:
        indices = {path: i for i, path in enumerate(sorted(set(weight_files.values())), 1)}
        return {key: indices[path] for key, path in weight_files.items()}

    def finalize_exported_shards(self, source_path: str, save_path: str, weight_files: Mapping[str, str]) -> None:
        root, out = _root(source_path), Path(save_path)
        copy_source_non_weight_files(str(root), str(out))
        files = sorted(set(weight_files.values()))
        for i, rel in enumerate(files, 1):
            target = out / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            (out / f"model-{i:05d}-of-{len(files):05d}.safetensors").replace(target)
        (out / "model.safetensors.index.json").unlink(missing_ok=True)
        for comp in ("transformer", "text_encoder", "vae"):
            src_comp = root / comp
            if src_comp.is_dir():
                copy_source_non_weight_files(str(src_comp), str(out / comp))
                for index in src_comp.glob("*.safetensors.index.json"):
                    shutil.copyfile(index, out / comp / index.name)
        if (root / "pdd_config.json").is_file():
            shutil.copyfile(root / "pdd_config.json", out / "pdd_config.json")
        if (root / "pdd_fused_heads.safetensors").is_file() and not (out / "pdd_fused_heads.safetensors").is_file():
            shutil.copyfile(root / "pdd_fused_heads.safetensors", out / "pdd_fused_heads.safetensors")
        for asset_dir in ("processor", "tokenizer"):
            if (root / asset_dir).is_dir():
                shutil.copytree(root / asset_dir, out / asset_dir, dirs_exist_ok=True)


@lru_cache(maxsize=8)
def _av_manifest(root_str: str) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, tuple[int, ...]]]]:
    root = Path(root_str)
    vv_dir = _video_vae_shard_dir(root)
    vv_rel = str(vv_dir.relative_to(root))
    components = (
        ("transformer", root / "transformer", DIT),
        ("text_encoder", root / "text_encoder", TEXT),
        (vv_rel, vv_dir, VIDEO_VAE),
        ("audio_vae", root / "audio_vae", AUDIO_VAE),
    )
    return _scan_manifest(MINIMAX_H3_HF_LAYOUT, components)


@lru_cache(maxsize=8)
def _image_manifest(root_str: str) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, tuple[int, ...]]]]:
    root = Path(root_str)
    components = (
        ("transformer", root / "transformer", DIT),
        ("text_encoder", root / "text_encoder", TEXT),
        ("vae", root / "vae", IMAGE_VAE),
    )
    files, dtypes, shapes = _scan_manifest(MINIMAX_H3_IMAGE_HF_LAYOUT, components)
    pdd_path = root / "pdd_fused_heads.safetensors"
    if pdd_path.is_file():
        with safe_open(str(pdd_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                files[key] = "pdd_fused_heads.safetensors"
    return files, dtypes, shapes


def _scan_manifest(
    layout: OmniHFLayout,
    components: tuple[tuple[str, Path, str], ...],
) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, tuple[int, ...]]]]:
    files: dict[str, str] = {}
    dtype_sets: dict[str, set[str]] = {name: set() for name in layout.modules}
    shapes: dict[str, dict[str, tuple[int, ...]]] = {name: {} for name in layout.modules}

    for rel_prefix, directory, expected_module in components:
        shards, index = _component_shards(directory)
        if not shards:
            raise FileNotFoundError(f"No safetensors weights under {directory}")
        component_map: dict[str, str] = {}
        for shard in shards:
            with safe_open(str(shard), framework="pt", device="cpu") as f:
                for key in f.keys():
                    if key in files:
                        raise ValueError(f"Duplicate MiniMax-H3 weight {key!r} in {shard} and {files[key]}")
                    files[key] = f"{rel_prefix}/{shard.name}"
                    component_map[key] = shard.name
                    routed = layout.route(key)
                    if routed is None:
                        continue
                    mod_name, target = routed
                    if mod_name != expected_module:
                        raise ValueError(
                            f"Weight {key!r} under {rel_prefix} routed to {mod_name!r}, expected {expected_module!r}."
                        )
                    sl = f.get_slice(key)
                    shapes[mod_name][target] = tuple(sl.get_shape())
                    dtype_sets[mod_name].add(sl.get_dtype())
        if index is not None and index != component_map:
            raise ValueError(f"Weight index does not match shard contents in {directory}")

    missing = [name for name, dts in dtype_sets.items() if not dts]
    if missing:
        raise ValueError(f"Missing MiniMax-H3 module weights: {sorted(missing)}")
    dtypes = {name: _dominant_dtype(dts) for name, dts in dtype_sets.items()}
    return files, dtypes, shapes


@lru_cache(maxsize=8)
def _staged_weights(root_str: str, *, variant: str) -> str:
    files = _av_manifest(root_str)[0] if variant == "av" else _image_manifest(root_str)[0]
    staged = Path(tempfile.mkdtemp(prefix=f"veomni_minimax_h3_{variant}_weights_"))
    atexit.register(shutil.rmtree, staged, True)
    aliases: dict[str, str] = {}
    for i, rel in enumerate(sorted(set(files.values()))):
        alias = f"component-{i:04d}.safetensors"
        aliases[rel] = alias
        src = Path(root_str) / rel
        try:
            (staged / alias).symlink_to(src)
        except OSError:
            os.link(src, staged / alias)
    index = {"metadata": {}, "weight_map": {k: aliases[v] for k, v in files.items()}}
    (staged / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    return str(staged)


def _prefix_pairs(prefixes: tuple[str, ...], target: str) -> tuple[tuple[str, str], ...]:
    return tuple((p, target + p) for p in prefixes)


MINIMAX_H3_HF_LAYOUT = MiniMaxH3AVHFLayout(
    modules={
        TEXT: OmniHFModuleLayout(
            _prefix_pairs(_TEXT_PREFIXES, "text_encoder."), _build_av_text_config, _load_text_assets
        ),
        VIDEO_VAE: OmniHFModuleLayout(_prefix_pairs(_VIDEO_VAE_PREFIXES, "vae."), _build_av_video_vae_config),
        AUDIO_VAE: OmniHFModuleLayout(_prefix_pairs(_AUDIO_VAE_PREFIXES, "vae."), _build_av_audio_vae_config),
        DIT: OmniHFModuleLayout(_prefix_pairs(_DIT_PREFIXES, "dit."), _build_av_dit_config),
    },
    graph_dir="configs/seed_omni/MiniMaxH3/fl2va",
    training_graphs={
        "online_training": "train/graph_online.yaml",
        "offline_embedding": "train/graph_offline_embedding.yaml",
        "offline_training": "train/graph_offline_training.yaml",
    },
    generation_graphs={
        "t2va": "infer/graph_t2va.yaml",
        "fl2va": "infer/graph_fl2va.yaml",
        "ref2va": "infer/graph_ref2va.yaml",
    },
    infer_type="fl2va",
    generation_kwargs={
        "num_inference_steps": 20,
        "height": 192,
        "width": 320,
        "num_frames": 22,
        "fps": 24.0,
        "cfg_scale": 1.0,
        "seed": 42,
    },
    load_hf_config=_read_av_config,
)

MINIMAX_H3_IMAGE_HF_LAYOUT = MiniMaxH3ImageHFLayout(
    modules={
        TEXT: OmniHFModuleLayout(
            _prefix_pairs(_TEXT_PREFIXES, "text_encoder."), _build_image_text_config, _load_text_assets
        ),
        IMAGE_VAE: OmniHFModuleLayout(_prefix_pairs(_IMAGE_VAE_PREFIXES, "vae."), _build_image_vae_config),
        DIT: OmniHFModuleLayout(
            _prefix_pairs(_DIT_PREFIXES, "dit."),
            _build_image_dit_config,
            generated_tensors=_load_pdd_generated_tensors,
            export_state=_export_pdd_state,
        ),
    },
    graph_dir="configs/seed_omni/MiniMaxH3/image",
    training_graphs={
        "online_training": "train/graph_online.yaml",
        "offline_embedding": "train/graph_offline_embedding.yaml",
        "offline_training": "train/graph_offline_training.yaml",
    },
    generation_graphs={
        "t2i": "infer/graph_t2i.yaml",
        "i2i": "infer/graph_i2i.yaml",
    },
    infer_type="t2i",
    generation_kwargs={"height": 1024, "width": 1024, "seed": 0},
    load_hf_config=_read_image_config,
)


@OMNI_HF_LAYOUT_REGISTRY.register("minimax_h3")
def _register_minimax_h3_hf_layout():
    return MINIMAX_H3_HF_LAYOUT


@OMNI_HF_LAYOUT_DETECTORS.register("minimax_h3")
def _detect_minimax_h3_hf_layout(path: str) -> str | None:
    return "minimax_h3" if is_minimax_h3_av_tree(path) else None


@OMNI_HF_LAYOUT_REGISTRY.register("minimax_h3_image")
def _register_minimax_h3_image_hf_layout():
    return MINIMAX_H3_IMAGE_HF_LAYOUT


@OMNI_HF_LAYOUT_DETECTORS.register("minimax_h3_image")
def _detect_minimax_h3_image_hf_layout(path: str) -> str | None:
    return "minimax_h3_image" if is_minimax_h3_image_tree(path) else None
