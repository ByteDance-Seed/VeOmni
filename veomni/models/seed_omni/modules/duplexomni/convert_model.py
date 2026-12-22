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

"""Bidirectional lossless conversion between HF DuplexOmni and SeedOmni split checkpoints.

* :func:`convert_duplexomni_checkpoint` — HF ``MuyeHuang/DuplexOmni`` (or
  ``Qwen3-Omni``) checkpoint -> six ``duplexomni_*`` SeedOmni module subfolders
  (registered under ``OMNI_CONVERT_REGISTRY["duplexomni"]``).
* :func:`export_duplexomni_to_hf` — SeedOmni split checkpoint (or loaded module
  dict) -> single HF ``Qwen3OmniMoeForConditionalGeneration`` checkpoint,
  unfusing MoE expert tensors back into per-expert HF keys (or preserving fused
  keys when requested).
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Mapping
from typing import Any, Dict, Optional

import torch
from safetensors.torch import save_file

from veomni.utils import logging

from ...utils.convert_registry import OMNI_CONVERT_REGISTRY, attach_module_assets, load_family_graphs
from ..qwen3omni.convert_model import (
    _build,
    _fuse_moe_experts,
    _iter_checkpoint_tensors,
    _resolve_mimi_path,
)
from .hf_layout import DUPLEXOMNI_HF_LAYOUT


logger = logging.get_logger(__name__)

_BUCKET_FOR_MODULE = {
    "duplexomni_audio": "audio",
    "duplexomni_vision": "vision",
    "duplexomni_text_encoder": "text_encoder",
    "duplexomni_llm": "llm",
    "duplexomni_talker": "talker",
    "duplexomni_codec": "code2wav",
}


def _route_duplexomni_tensors(model_path: str) -> Dict[str, Dict[str, torch.Tensor]]:
    """Stream an HF DuplexOmni checkpoint once, routing every tensor through :data:`DUPLEXOMNI_HF_LAYOUT`."""
    buckets: Dict[str, Dict[str, torch.Tensor]] = defaultdict(dict)
    for key, tensor in _iter_checkpoint_tensors(model_path):
        routed = DUPLEXOMNI_HF_LAYOUT.route(key)
        if routed is None:
            raise ValueError(f"duplexomni convert: tensor '{key}' matches no module prefix in DUPLEXOMNI_HF_LAYOUT.")
        module_name, module_key = routed
        buckets[_BUCKET_FOR_MODULE[module_name]][module_key] = tensor
    return buckets


def _unfuse_moe_experts(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Invert :func:`_fuse_moe_experts` — split fused ``experts.{gate_up_proj,down_proj}``
    back into per-expert ``experts.{j}.{gate_proj,up_proj,down_proj}.weight`` tensors.
    """
    out: Dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        if key.endswith(".mlp.experts.gate_up_proj"):
            prefix = key[: -len("gate_up_proj")]
            num_experts = tensor.shape[0]
            gate, up = torch.chunk(tensor, 2, dim=1)
            for idx in range(num_experts):
                out[f"{prefix}{idx}.gate_proj.weight"] = gate[idx].contiguous()
                out[f"{prefix}{idx}.up_proj.weight"] = up[idx].contiguous()
        elif key.endswith(".mlp.experts.down_proj"):
            prefix = key[: -len("down_proj")]
            num_experts = tensor.shape[0]
            for idx in range(num_experts):
                out[f"{prefix}{idx}.down_proj.weight"] = tensor[idx].contiguous()
        else:
            out[key] = tensor
    return out


def convert_duplexomni_checkpoint(
    model_path: str,
    mimi_path: Optional[str] = None,
    attach_processors: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Split an upstream ``MuyeHuang/DuplexOmni`` HF checkpoint into six SeedOmni modules.

    Unlike turn-based ``convert_qwen3omni_checkpoint``, ``mimi_path`` is **optional**:
    DuplexOmni training on ``train_e2e_codec_*.parquet`` consumes precomputed Mimi
    RVQ codes and does not require Mimi weights. Pass ``mimi_path=<dir-or-hub-id>``
    when online Mimi waveform encoding fallback is desired.
    """
    training_graphs, generation_graphs = load_family_graphs(
        "configs/seed_omni/DuplexOmni",
        training={
            "thinker": "train/thinker/graph_train.yaml",
            "talker": "train/talker/graph_train.yaml",
            "joint": "train/joint/graph_train.yaml",
        },
        generation={
            "duplex_tick": "infer/duplex_tick/graph.yaml",
        },
        training_graph=kwargs.pop("training_graph", None),
        generation_graph=kwargs.pop("generation_graph", None),
    )
    ops_implementation = kwargs.pop("ops_implementation", None)
    kwargs.pop("attn_implementation", None)
    del kwargs
    ops_kw = {"ops_implementation": ops_implementation} if ops_implementation is not None else {}

    import veomni.models.seed_omni.modules  # noqa: F401
    from veomni.models.seed_omni.modules import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY

    with open(os.path.join(model_path, "config.json"), encoding="utf-8") as handle:
        raw = json.load(handle)
    thinker = raw["thinker_config"]
    text_config = thinker["text_config"]
    talker_config = raw["talker_config"]

    buckets = _route_duplexomni_tensors(model_path)

    # 1. Audio tower
    audio_cfg = OMNI_CONFIG_REGISTRY["duplexomni_audio"]()(
        audio_config=thinker["audio_config"],
        audio_token_id=thinker["audio_token_id"],
        **ops_kw,
    )
    audio = _build(OMNI_MODEL_REGISTRY["duplexomni_audio"](), audio_cfg)
    audio.load_state_dict(buckets["audio"], assign=True, strict=True)

    # 2. Vision tower
    vision_cfg = OMNI_CONFIG_REGISTRY["duplexomni_vision"]()(vision_config=thinker["vision_config"], **ops_kw)
    vision = _build(OMNI_MODEL_REGISTRY["duplexomni_vision"](), vision_cfg)
    vision.load_state_dict(buckets["vision"], assign=True, strict=True)

    # 3. Text encoder
    if bool(text_config.get("tie_word_embeddings", False)):
        raise ValueError("duplexomni convert: tied embeddings are not supported (expected untied lm_head).")
    te_cfg = OMNI_CONFIG_REGISTRY["duplexomni_text_encoder"]()(
        vocab_size=text_config["vocab_size"],
        hidden_size=text_config["hidden_size"],
        tie_word_embeddings=False,
        lm_head_bias=False,
        add_speech_system_prompt=False,
        **ops_kw,
    )
    te = _build(OMNI_MODEL_REGISTRY["duplexomni_text_encoder"](), te_cfg)
    te.load_state_dict(buckets["text_encoder"], assign=True, strict=True)

    if attach_processors:
        from transformers import AutoProcessor, AutoTokenizer

        if os.path.exists(os.path.join(model_path, "preprocessor_config.json")):
            processor = AutoProcessor.from_pretrained(model_path)
            attach_module_assets(
                vision, image_processor=processor.image_processor, video_processor=processor.video_processor
            )
            attach_module_assets(audio, processor=processor.feature_extractor)
        if os.path.exists(os.path.join(model_path, "tokenizer_config.json")):
            attach_module_assets(te, tokenizer=AutoTokenizer.from_pretrained(model_path))

    # 4. Thinker LLM backbone
    llm_cfg = OMNI_CONFIG_REGISTRY["duplexomni_llm"]()(
        text_config=text_config,
        spatial_merge_size=thinker["vision_config"]["spatial_merge_size"],
        position_id_per_seconds=thinker["position_id_per_seconds"],
        accept_hidden_layer=talker_config["accept_hidden_layer"],
        use_top_hidden=True,
        **ops_kw,
    )
    llm = _build(OMNI_MODEL_REGISTRY["duplexomni_llm"](), llm_cfg)
    backbone = _fuse_moe_experts(buckets["llm"], text_config["num_experts"])
    llm.language_model.load_state_dict(
        {k.removeprefix("language_model."): v for k, v in backbone.items()},
        assign=True,
        strict=True,
    )

    # 5. Talker + MTP
    talker_cfg = OMNI_CONFIG_REGISTRY["duplexomni_talker"]()(talker_config=talker_config, **ops_kw)
    talker = _build(OMNI_MODEL_REGISTRY["duplexomni_talker"](), talker_cfg)
    talker_sd = _fuse_moe_experts(buckets["talker"], talker_config["text_config"]["num_experts"])
    talker.load_state_dict(talker_sd, assign=True, strict=True)

    # 6. Codec (Code2Wav vocoder + optional Mimi encoder)
    mimi_raw = None
    resolved_mimi: Optional[str] = None
    if mimi_path is not None:
        resolved_mimi = _resolve_mimi_path(mimi_path)
        with open(os.path.join(resolved_mimi, "config.json"), encoding="utf-8") as handle:
            mimi_raw = json.load(handle)

    codec_cfg = OMNI_CONFIG_REGISTRY["duplexomni_codec"]()(
        code2wav_config=raw["code2wav_config"],
        mimi_config=mimi_raw,
        allow_missing_mimi_encoder=(mimi_raw is None),
        **ops_kw,
    )
    codec = _build(OMNI_MODEL_REGISTRY["duplexomni_codec"](), codec_cfg)
    codec.code2wav.load_state_dict(
        {k.removeprefix("code2wav."): v for k, v in buckets["code2wav"].items()},
        assign=True,
        strict=True,
    )
    if resolved_mimi is not None and codec.mimi is not None:
        mimi_sd = dict(_iter_checkpoint_tensors(resolved_mimi))
        incompatible = codec.mimi.load_state_dict(mimi_sd, assign=True, strict=False)
        if incompatible.missing_keys:
            raise RuntimeError(
                f"duplexomni convert: Mimi checkpoint at {resolved_mimi} is missing "
                f"{len(incompatible.missing_keys)} encoder tensor(s), e.g. {incompatible.missing_keys[:5]}."
            )

    return {
        "modules": {
            "duplexomni_audio": audio,
            "duplexomni_vision": vision,
            "duplexomni_text_encoder": te,
            "duplexomni_llm": llm,
            "duplexomni_talker": talker,
            "duplexomni_codec": codec,
        },
        "training_graphs": training_graphs,
        "generation_graphs": generation_graphs,
        "infer_type": "duplex_tick",
    }


def export_duplexomni_to_hf(
    modules_or_split_dir: Mapping[str, torch.nn.Module] | str | os.PathLike,
    output_dir: str | os.PathLike,
    *,
    hf_config: Optional[dict[str, Any]] = None,
    unfuse_experts: bool = True,
    source_keys: Optional[set[str]] = None,
) -> Dict[str, torch.Tensor]:
    """Export SeedOmni split ``duplexomni_*`` modules back to a lossless HF checkpoint.

    Parameters
    ----------
    modules_or_split_dir:
        Either a mapping ``{module_name: nn.Module}`` (such as
        ``convert_duplexomni_checkpoint(...)["modules"]``) or a path to a saved
        SeedOmni split checkpoint directory containing ``duplexomni_*`` subfolders.
    output_dir:
        Directory where ``model.safetensors`` (and ``config.json`` when
        ``hf_config`` is provided or reconstructible) will be written.
    hf_config:
        Optional upstream ``config.json`` dict to write alongside the weights.
        When omitted and a split directory is given, reconstructed from the
        sub-module configs.
    unfuse_experts:
        When ``True`` (default), unfuses ``experts.{gate_up_proj,down_proj}``
        back into per-expert ``experts.{j}.{gate_proj,up_proj,down_proj}.weight``
        keys matching the original HF checkpoint format.
    source_keys:
        Optional target key set to choose between transformers 5.23+ and pre-5.23
        prefix spellings via :meth:`OmniHFLayout.source_key`.
    """
    os.makedirs(output_dir, exist_ok=True)
    hf_state_dict: Dict[str, torch.Tensor] = {}

    if isinstance(modules_or_split_dir, (str, os.PathLike)):
        split_dir = str(modules_or_split_dir)
        module_state_dicts: Dict[str, Dict[str, torch.Tensor]] = {}
        reconstructed_configs: Dict[str, dict[str, Any]] = {}
        for module_name in DUPLEXOMNI_HF_LAYOUT.modules:
            sub_dir = os.path.join(split_dir, module_name)
            if not os.path.isdir(sub_dir):
                continue
            cfg_path = os.path.join(sub_dir, "config.json")
            if os.path.exists(cfg_path):
                with open(cfg_path, encoding="utf-8") as handle:
                    reconstructed_configs[module_name] = json.load(handle)
            module_state_dicts[module_name] = dict(_iter_checkpoint_tensors(sub_dir))
    else:
        module_state_dicts = {
            name: {k: v.detach().cpu() for k, v in mod.state_dict().items()}
            for name, mod in modules_or_split_dir.items()
            if name in DUPLEXOMNI_HF_LAYOUT.modules
        }
        reconstructed_configs = {
            name: mod.config.to_dict()
            for name, mod in modules_or_split_dir.items()
            if name in DUPLEXOMNI_HF_LAYOUT.modules and hasattr(mod, "config")
        }

    for module_name, sd in module_state_dicts.items():
        if unfuse_experts and module_name in ("duplexomni_llm", "duplexomni_talker"):
            sd = _unfuse_moe_experts(sd)
        for mod_key, tensor in sd.items():
            # Mimi encoder weights come from an external checkpoint (`kyutai/mimi`),
            # not from the upstream Qwen3-Omni / DuplexOmni checkpoint.
            if module_name == "duplexomni_codec" and mod_key.startswith("mimi."):
                continue
            src_key = DUPLEXOMNI_HF_LAYOUT.source_key(module_name, mod_key, source_keys)
            if src_key is None:
                raise ValueError(f"duplexomni export: cannot map {module_name}/{mod_key!r} back to an HF source key.")
            hf_state_dict[src_key] = tensor.detach().cpu().contiguous()

    save_file(hf_state_dict, os.path.join(str(output_dir), "model.safetensors"))

    if hf_config is None and reconstructed_configs:
        audio_c = reconstructed_configs.get("duplexomni_audio", {})
        vision_c = reconstructed_configs.get("duplexomni_vision", {})
        llm_c = reconstructed_configs.get("duplexomni_llm", {})
        talker_c = reconstructed_configs.get("duplexomni_talker", {})
        codec_c = reconstructed_configs.get("duplexomni_codec", {})
        hf_config = {
            "model_type": "qwen3_omni_moe",
            "architectures": ["Qwen3OmniMoeForConditionalGeneration"],
            "thinker_config": {
                "audio_config": audio_c.get("audio_config", {}),
                "audio_token_id": audio_c.get("audio_token_id", 151675),
                "vision_config": vision_c.get("vision_config", {}),
                "text_config": llm_c.get("text_config", {}),
                "position_id_per_seconds": llm_c.get("position_id_per_seconds", 13),
            },
            "talker_config": talker_c.get("talker_config", {}),
            "code2wav_config": codec_c.get("code2wav_config", {}),
        }

    if hf_config is not None:
        with open(os.path.join(str(output_dir), "config.json"), "w", encoding="utf-8") as handle:
            json.dump(hf_config, handle, indent=2)

    return hf_state_dict


@OMNI_CONVERT_REGISTRY.register("duplexomni")
def _register_duplexomni_convert():
    return convert_duplexomni_checkpoint


__all__ = ["convert_duplexomni_checkpoint", "export_duplexomni_to_hf"]
