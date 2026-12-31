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

"""Direct HuggingFace checkpoint layout for Qwen4 under SeedOmni.

Registered under both ``OMNI_HF_LAYOUT_REGISTRY["qwen4_moe"]`` (the upstream
``Qwen4-35B-A3B`` checkpoint ``model_type``) and ``OMNI_HF_LAYOUT_REGISTRY["qwen4_exp"]``.

Five-module split::

    qwen4_vision        # model.visual.*
    qwen4_text_encoder  # model.language_model.embed_tokens.* + lm_head.* + tokenizer
    qwen4_ple           # model.language_model.layers.{i}.ple.ple_embedding.* (128 shards)
    qwen4_llm           # the rest of model.language_model.* (40 layers + layer-1 PLE fusion)
    qwen4_mtp           # mtp.* (1-layer QSA + 256-expert MoE + mHC)

Every prefix mapping is bijective and longest-prefix-first, so direct loading
from and HF export back to ``Qwen4-35B-A3B`` preserves every key verbatim.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Shard

from ...utils.hf_layout import OMNI_HF_LAYOUT_REGISTRY, OmniHFLayout, OmniHFModuleLayout
from .llm.configuration import Qwen4LLMConfig
from .mtp.configuration import Qwen4MTPConfig
from .ple.configuration import Qwen4PLEConfig
from .text_encoder.configuration import Qwen4TextEncoderConfig
from .text_encoder.processing import build_qwen4_tokenizer
from .vision.configuration import Qwen4VisionEncoderConfig
from .vision.processing import Qwen4VisionImageProcessor, Qwen4VisionVideoProcessor


def _read_ple_layer_ids(source_path: str | None) -> List[int]:
    """Read 1-indexed ``ple_layer_ids`` from ``source_path/config.json`` (default ``[2]``)."""
    if not source_path:
        return [2]
    cfg_path = os.path.join(source_path, "config.json")
    if not os.path.isfile(cfg_path):
        return [2]
    with open(cfg_path, encoding="utf-8") as f:
        raw = json.load(f)
    tc = raw.get("text_config", raw)
    return sorted({int(i) for i in tc.get("ple_layer_ids", [2])})


def _vision_config(hf_config: Any) -> Qwen4VisionEncoderConfig:
    return Qwen4VisionEncoderConfig(vision_config=hf_config.vision_config.to_dict())


def _text_encoder_config(hf_config: Any) -> Qwen4TextEncoderConfig:
    tc = hf_config.text_config
    outer_tie = getattr(hf_config, "tie_word_embeddings", None)
    tie = bool(outer_tie) if outer_tie is not None else bool(tc.tie_word_embeddings)
    return Qwen4TextEncoderConfig(
        vocab_size=int(tc.vocab_size),
        hidden_size=int(tc.hidden_size),
        tie_word_embeddings=tie,
        lm_head_bias=False,
    )


def _ple_config(hf_config: Any) -> Qwen4PLEConfig:
    tc = hf_config.text_config
    return Qwen4PLEConfig(
        vocab_size=int(tc.vocab_size),
        hidden_size=int(tc.hidden_size),
        ple_embed_dim=int(tc.ple_embed_dim),
        ple_layer_ids=[int(i) for i in tc.ple_layer_ids],
        ngram_size=int(tc.ngram_size),
        heads_per_ngram=int(tc.heads_per_ngram),
        ngram_vocab_size_base=int(tc.ngram_vocab_size_base),
        make_ngram_vocab_size_divisible_by=int(tc.make_ngram_vocab_size_divisible_by),
        split_ngram_parts=int(tc.split_ngram_parts),
        seed=int(tc.seed),
        eos_token_id=tc.eos_token_id,
        image_token_id=int(hf_config.image_token_id),
        video_token_id=int(hf_config.video_token_id),
    )


def _llm_config(hf_config: Any) -> Qwen4LLMConfig:
    tc = hf_config.text_config
    return Qwen4LLMConfig(
        text_config=tc.to_dict(),
        spatial_merge_size=int(hf_config.vision_config.spatial_merge_size),
        return_pre_mixer_hidden_states=bool(getattr(tc, "num_mtp_layers", 0)),
    )


def _mtp_config(hf_config: Any) -> Qwen4MTPConfig:
    tc = hf_config.text_config
    tc_dict = tc.to_dict()
    num_layers = int(getattr(tc, "num_mtp_layers", None) or 1)
    layer_types = list(getattr(tc, "mtp_layer_types", None) or ["indexed_attention"] * num_layers)
    mtp_cfg: Dict[str, Any] = {"num_hidden_layers": num_layers, "layer_types": layer_types}
    raw_mtp = tc_dict.get("mtp")
    if isinstance(raw_mtp, dict) and raw_mtp.get("rope_theta") is not None:
        mtp_cfg["rope_theta"] = raw_mtp["rope_theta"]
    return Qwen4MTPConfig(
        text_config=tc_dict,
        mtp_config=mtp_cfg,
    )


def _tokenizer_assets(model_path: str) -> dict[str, Any]:
    if any(
        os.path.isfile(os.path.join(model_path, fname))
        for fname in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
    ):
        return {"tokenizer": build_qwen4_tokenizer(model_path)}
    return {}


def _contiguous_stride(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    stride = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        stride[i] = stride[i + 1] * max(shape[i + 1], 1)
    return tuple(stride)


def _crop_ple_tensor_dim0(tensor: torch.Tensor, logical_rows: int) -> torch.Tensor:
    """Crop trailing dim-0 padding while preserving DTensor row/col sharding."""
    padded_rows = int(tensor.shape[0])
    if padded_rows == logical_rows:
        return tensor
    if padded_rows < logical_rows:
        raise ValueError(f"PLE export rows {padded_rows} are shorter than logical rows {logical_rows}.")

    if not isinstance(tensor, DTensor):
        return tensor[:logical_rows].contiguous()

    row_mesh_dims = [i for i, p in enumerate(tensor.placements) if p == Shard(0)]
    if not row_mesh_dims:
        # Dim 0 is unsharded (e.g. col-only sharded or replicated); local dim-0 slice
        # preserves every existing placement without gathering.
        new_local = tensor.to_local()[:logical_rows].contiguous()
        new_shape = torch.Size((logical_rows, *tensor.shape[1:]))
        return DTensor.from_local(
            new_local,
            device_mesh=tensor.device_mesh,
            placements=tensor.placements,
            run_check=False,
            shape=new_shape,
            stride=_contiguous_stride(tuple(new_shape)),
        )

    if len(row_mesh_dims) != 1:
        raise NotImplementedError(f"Unsupported multi-dim Shard(0) placement on PLE export: {tensor.placements}")

    row_dim = row_mesh_dims[0]
    mesh = tensor.device_mesh
    row_size = mesh.size(row_dim)
    row_rank = mesh.get_local_rank(row_dim)
    local = tensor.to_local()

    old_chunk = (padded_rows + row_size - 1) // row_size
    new_chunk = (logical_rows + row_size - 1) // row_size
    old_start = row_rank * old_chunk
    old_end = min(old_start + int(local.shape[0]), padded_rows)

    if old_chunk == new_chunk:
        keep = max(0, min(int(local.shape[0]), logical_rows - old_start))
        new_local = local[:keep].contiguous()
    else:
        # Redistribute only the boundary rows along the row mesh dim so dim 0 is never
        # unsharded while matching canonical DTensor Shard(0) chunk boundaries.
        row_group = mesh.get_group(row_dim)
        new_start = min(row_rank * new_chunk, logical_rows)
        new_end = min(new_start + new_chunk, logical_rows)

        send_splits: List[int] = []
        for dst in range(row_size):
            dst_lo = min(dst * new_chunk, logical_rows)
            dst_hi = min(dst_lo + new_chunk, logical_rows)
            send_splits.append(max(0, min(old_end, dst_hi) - max(old_start, dst_lo)))

        recv_splits: List[int] = []
        for src in range(row_size):
            src_lo = min(src * old_chunk, padded_rows)
            src_hi = min(src_lo + old_chunk, padded_rows)
            recv_splits.append(max(0, min(src_hi, new_end) - max(src_lo, new_start)))

        keep_send = sum(send_splits)
        send_buf = local[:keep_send].contiguous()
        recv_buf = local.new_empty((new_end - new_start, *local.shape[1:]))
        dist.all_to_all_single(recv_buf, send_buf, recv_splits, send_splits, group=row_group)
        new_local = recv_buf

    new_shape = torch.Size((logical_rows, *tensor.shape[1:]))
    return DTensor.from_local(
        new_local,
        device_mesh=mesh,
        placements=tensor.placements,
        run_check=False,
        shape=new_shape,
        stride=_contiguous_stride(tuple(new_shape)),
    )


def _export_ple_state(model: Any, state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Crop padded dim-0 rows of ``qwen4_ple`` shards back to checkpoint-native logical rows."""
    from veomni.models.transformers.qwen4_exp.checkpoint_tensor_converter import _ple_rows_from_model

    rows_by_name = _ple_rows_from_model(model)
    exported: Dict[str, Any] = {}
    for key, tensor in state_dict.items():
        if key in rows_by_name:
            logical_rows, _padded_rows = rows_by_name[key]
            exported[key] = _crop_ple_tensor_dim0(tensor, logical_rows)
        else:
            exported[key] = tensor
    return exported


def _vision_assets(model_path: str) -> dict[str, Any]:
    assets: dict[str, Any] = {}
    if os.path.isfile(os.path.join(model_path, "preprocessor_config.json")):
        assets["image_processor"] = Qwen4VisionImageProcessor.from_pretrained(model_path)
    if os.path.isfile(os.path.join(model_path, "video_preprocessor_config.json")):
        assets["video_processor"] = Qwen4VisionVideoProcessor.from_pretrained(model_path)
    return assets


def build_qwen4_hf_layout(source_path: str | None = None) -> OmniHFLayout:
    """Build the 5-module Qwen4 ``OmniHFLayout`` tailored to ``source_path``'s ``ple_layer_ids``."""
    ple_layer_ids = _read_ple_layer_ids(source_path)
    ple_prefixes: Tuple[Tuple[str, str], ...] = tuple(
        (
            f"model.language_model.layers.{layer_idx - 1}.ple.ple_embedding.",
            f"ple_embeddings.{layer_idx - 1}.",
        )
        for layer_idx in ple_layer_ids
    )

    modules: Dict[str, OmniHFModuleLayout] = {
        "qwen4_vision": OmniHFModuleLayout(
            key_prefixes=(("model.visual.", "visual."),),
            build_config=_vision_config,
            build_assets=_vision_assets,
        ),
        "qwen4_text_encoder": OmniHFModuleLayout(
            key_prefixes=(
                ("model.language_model.embed_tokens.", "embed_tokens."),
                ("lm_head.", "lm_head."),
            ),
            build_config=_text_encoder_config,
            build_assets=_tokenizer_assets,
        ),
        "qwen4_ple": OmniHFModuleLayout(
            key_prefixes=ple_prefixes,
            build_config=_ple_config,
            export_state=_export_ple_state,
        ),
        "qwen4_llm": OmniHFModuleLayout(
            key_prefixes=(("model.language_model.", "language_model."),),
            build_config=_llm_config,
        ),
        "qwen4_mtp": OmniHFModuleLayout(
            key_prefixes=(
                ("mtp.pre_fc_norm_embedding.", "layers.0.enorm."),
                ("mtp.pre_fc_norm_hidden.", "layers.0.hnorm."),
                ("mtp.fc_embedding.", "layers.0.e_proj."),
                ("mtp.fc_hidden.", "layers.0.h_proj."),
                ("mtp.hyper_connection_mixer.", "layers.0.hyper_connection_mixer."),
                ("mtp.layers.0.", "layers.0.mtp_block."),
            ),
            build_config=_mtp_config,
        ),
    }

    return OmniHFLayout(
        modules=modules,
        graph_dir="configs/seed_omni/Qwen/qwen4",
        training_graphs="train/graph_train.yaml",
        generation_graphs={
            "vision_understanding": "infer/graph_infer.yaml",
            "vision_understanding_mtp": "infer/graph_infer_mtp.yaml",
        },
        infer_type="vision_understanding",
        tied_source_keys={"lm_head.weight": "model.language_model.embed_tokens.weight"},
    )


@OMNI_HF_LAYOUT_REGISTRY.register("qwen4_moe")
def _register_qwen4_moe_hf_layout(source_path: str | None = None) -> OmniHFLayout:
    return build_qwen4_hf_layout(source_path)


@OMNI_HF_LAYOUT_REGISTRY.register("qwen4_exp")
def _register_qwen4_exp_hf_layout(source_path: str | None = None) -> OmniHFLayout:
    return build_qwen4_hf_layout(source_path)


__all__ = ["build_qwen4_hf_layout"]
