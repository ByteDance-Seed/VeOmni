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

"""Direct HF layout, released-key routing, and release-format export for DeepSeek-V4.1.

Registered under ``OMNI_HF_LAYOUT_REGISTRY["deepseek_v41"]``. Point
``model.model_path`` at the release and the five modules load from it with no
offline split; the HF export writes trained weights back in the release's own
keys, dtypes and shards.

Covers three closely coupled pieces of the release layout:
- **Released key routing**: maps reference inference keys (``layers.N.attn.wq_a``,
  ``ffn.gate.bias``, ``hc_attn_fn``) and their ``.scale`` tensors to module keys
  (used by both this layout and the offline streaming splitter ``convert_model.py``).
- **Release-format export**: requantizes trained bf16 dense weights back to FP8
  and splits fused expert slabs back into per-expert packed FP4 ``w1``/``w2``/``w3``
  tensors across FSDP/EP ranks.
- **OmniHFLayout registration**: builds module configs, assets, generated
  ``token_map``, and export hooks from the release directory's ``config.json``.
"""

from __future__ import annotations

import functools
import json
import os
import re
from typing import Any, Iterable, Mapping

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard
from transformers import PretrainedConfig

from .....models.checkpoint.convert import split_moe_params
from .....models.transformers.deepseek_v4.checkpoint_tensor_converter import (
    validate_deepseek_v4_export_quant_support,
)
from ...utils.hf_layout import (
    OMNI_HF_LAYOUT_REGISTRY,
    OmniHFLayout,
    OmniHFModuleLayout,
    read_source_weight_files,
    source_tensor_specs,
)
from .checkpoint_tensor_converter import quant_fp4_blockwise, quant_fp8_blockwise
from .llm.configuration import RELEASED_NUM_HIDDEN_LAYERS


# ---------------------------------------------------------------------------
# Released checkpoint key routing (shared with convert_model.py)
# ---------------------------------------------------------------------------

VISION = "deepseek_v41_vision"
TEXT_ENCODER = "deepseek_v41_text_encoder"
NGRAM = "deepseek_v41_ngram"
LLM = "deepseek_v41_llm"
MTP = "deepseek_v41_mtp"

#: The subfolders a full conversion writes, in the order it writes them.
MODULES = (VISION, TEXT_ENCODER, NGRAM, LLM, MTP)

#: The vision tower's names match :class:`DeepseekV41Vision` exactly.
VISION_PREFIXES = ("vision.", "aligner.", "image_")

TEXT_ENCODER_NAMES = {"embed.weight": "embed_tokens.weight", "head.weight": "lm_head.weight"}


def released_scale_name(weight_name: str) -> str:
    """The release's scale key for a weight: ``P.weight`` -> ``P.scale``, anything else ``+ ".scale"``."""
    if weight_name.endswith(".weight"):
        return weight_name[: -len(".weight")] + ".scale"
    return weight_name + ".scale"


def module_scale_name(target: str) -> str:
    """The module's scale key for a weight: ``P`` -> ``P_scale``."""
    return f"{target}_scale"


def llm_attention_names(layer: int) -> dict[str, str]:
    """Released -> module, for one layer's attention block."""
    prefix = f"layers.{layer}.attn"
    target = f"model.layers.{layer}.self_attn"
    names = {
        f"{prefix}.wq_a.weight": f"{target}.wq_a.weight",
        f"{prefix}.wq_b.weight": f"{target}.wq_b.weight",
        f"{prefix}.wkv.weight": f"{target}.wkv.weight",
        f"{prefix}.wo_a.weight": f"{target}.wo_a.weight",
        f"{prefix}.wo_b.weight": f"{target}.wo_b.weight",
        f"{prefix}.q_norm.weight": f"{target}.q_norm.weight",
        f"{prefix}.kv_norm.weight": f"{target}.kv_norm.weight",
        f"{prefix}.attn_sink": f"{target}.attn_sink",
    }
    for suffix in (
        "compressor.norm.weight",
        "compressor.wkv.weight",
        "compressor.wgate.weight",
        "indexer.wq_b.weight",
        "indexer.wk.weight",
        "indexer.k_norm.weight",
        "indexer.weights_proj.weight",
    ):
        names[f"{prefix}.{suffix}"] = f"{target}.{suffix}"
    return names


def llm_layer_names(layer: int) -> dict[str, str]:
    """Released -> module, for everything in one layer except the experts.

    The two norms are renamed rather than passed through: the released
    ``attn_norm`` / ``ffn_norm`` are HF's ``input_layernorm`` /
    ``post_attention_layernorm``, which is what the decoder layer declares.
    """
    names = llm_attention_names(layer)
    names[f"layers.{layer}.attn_norm.weight"] = f"model.layers.{layer}.input_layernorm.weight"
    names[f"layers.{layer}.ffn_norm.weight"] = f"model.layers.{layer}.post_attention_layernorm.weight"
    names[f"layers.{layer}.ffn.gate.weight"] = f"model.layers.{layer}.mlp.gate.weight"
    # The aux-loss-free controllers. The release calls them `bias`; every
    # DeepSeek-family module in this repo calls them e_score_correction_bias and
    # holds them as buffers, not parameters -- they are updated by a sign rule on
    # expert load, not by the objective.
    names[f"layers.{layer}.ffn.gate.bias"] = f"model.layers.{layer}.mlp.gate.e_score_correction_bias"
    names[f"layers.{layer}.ffn.gate.bias_vl"] = f"model.layers.{layer}.mlp.gate.e_score_correction_bias_vl"
    for site in ("attn", "ffn"):
        for part in ("fn", "base", "scale"):
            names[f"layers.{layer}.hc_{site}_{part}"] = f"model.layers.{layer}.{site}_hc.{part}"
    for source_name, target in (
        ("w1", "gate_proj"),
        ("w2", "down_proj"),
        ("w3", "up_proj"),
    ):
        names[f"layers.{layer}.ffn.shared_experts.{source_name}.weight"] = (
            f"model.layers.{layer}.mlp.shared_experts.{target}.weight"
        )
    return names


def mtp_layer_names(stage: int) -> dict[str, str]:
    """Released ``mtp.{stage}.*`` -> ``model.mtp.{stage}.*``, same inner mapping as a backbone layer."""
    return {
        released.replace(f"layers.{stage}", f"mtp.{stage}", 1): target.replace(
            f"model.layers.{stage}", f"model.mtp.{stage}", 1
        )
        for released, target in llm_layer_names(stage).items()
    }


def mtp_extra_names(num_stages: int) -> dict[str, str]:
    """The DSpark tensors outside a stage's layer: the main-stream projection and the last stage's heads."""
    if num_stages <= 0:
        return {}
    last = num_stages - 1
    return {
        "mtp.0.main_proj.weight": "model.mtp.0.main_proj.weight",
        "mtp.0.main_norm.weight": "model.mtp.0.main_norm.weight",
        f"mtp.{last}.norm.weight": f"model.mtp.{last}.norm.weight",
        f"mtp.{last}.markov_head.embed.weight": f"model.mtp.{last}.markov_head.embed.weight",
        f"mtp.{last}.markov_head.head.weight": f"model.mtp.{last}.markov_head.head.weight",
        f"mtp.{last}.confidence_head.proj.weight": f"model.mtp.{last}.confidence_head.proj.weight",
    }


def tied_mtp_names(num_stages: int) -> dict[str, str]:
    """``mtp.*.embed`` / ``mtp.*.head`` alias the text encoder's tensors when a release stores them."""
    tied = {}
    for stage in range(num_stages):
        tied[f"mtp.{stage}.embed.weight"] = "embed.weight"
        tied[f"mtp.{stage}.head.weight"] = "head.weight"
    return tied


def engram_connection_names(layer: int) -> dict[str, str]:
    """The Engram connection's half: ``q``/``k`` gates and ``wkv`` read the mHC stream, so they stay in the llm."""
    connection = f"model.layers.{layer}.engram"
    return {
        f"layers.{layer}.engram.q_weight": f"{connection}.q_weight",
        f"layers.{layer}.engram.k_weight": f"{connection}.k_weight",
        f"layers.{layer}.engram.wkv.weight": f"{connection}.wkv.weight",
    }


def ngram_table_names(layer_ids: Iterable[int]) -> dict[str, str]:
    """The tables' half of the Engram: one table per Engram layer, in ``layer_ids`` order."""
    return {
        f"layers.{layer_id}.engram.embed.weight": f"tables.{index}.weight" for index, layer_id in enumerate(layer_ids)
    }


def expert_prefixes(num_layers: int, num_stages: int = 0) -> dict[str, str]:
    """Released per-expert prefix -> the module prefix the fused experts live under."""
    prefixes = {f"layers.{layer}.ffn.experts.": f"model.layers.{layer}.mlp.experts." for layer in range(num_layers)}
    if num_stages > 0:
        prefixes.update(mtp_expert_prefixes(num_stages))
    return prefixes


def mtp_expert_prefixes(num_stages: int) -> dict[str, str]:
    """Released DSpark per-expert prefix -> ``model.mtp.{stage}.mlp.experts.``."""
    return {f"mtp.{stage}.ffn.experts.": f"model.mtp.{stage}.mlp.experts." for stage in range(num_stages)}


def llm_dense_names(num_layers: int, engram_layer_ids: Iterable[int], num_stages: int = 0) -> dict[str, str]:
    """Every llm tensor but the routed experts: layers, Engram connections, and final norm.

    ``num_stages`` is retained for callers that request combined names; default
    ``0`` keeps ``deepseek_v41_llm`` free of ``mtp.*`` (see :func:`mtp_dense_names`).
    """
    engram_layer_ids = set(engram_layer_ids)
    names: dict[str, str] = {}
    for layer in range(num_layers):
        names.update(llm_layer_names(layer))
        if layer in engram_layer_ids:
            names.update(engram_connection_names(layer))
    if num_stages > 0:
        names.update(mtp_dense_names(num_stages))
    names["norm.weight"] = "model.norm.weight"
    return names


def mtp_dense_names(num_stages: int) -> dict[str, str]:
    """Every ``deepseek_v41_mtp`` tensor but the routed experts."""
    names: dict[str, str] = {}
    for stage in range(num_stages):
        names.update(mtp_layer_names(stage))
    names.update(mtp_extra_names(num_stages))
    return names


def _with_scales(names: dict[str, str]) -> list[tuple[str, str]]:
    pairs = []
    for released, target in names.items():
        pairs.append((released, target))
        pairs.append((released_scale_name(released), module_scale_name(target)))
    return pairs


def release_key_prefixes(text_config: dict) -> dict[str, tuple[tuple[str, str], ...]]:
    """``{module: ((released_prefix, module_prefix), ...)}`` covering every tensor of a release.

    Dense tensors are listed key by key -- most of their renames sit in the
    middle of the key, where a prefix cannot reach -- each with its scale, so a
    quantized weight and its scale land on the module names the split checkpoint
    uses. ``text_config`` is the release's ``text_config``, which fixes the
    layer count, the Engram layers and the DSpark stage count.
    """
    num_layers = text_config["num_hidden_layers"]
    num_stages = text_config.get("num_nextn_predict_layers", 0) or 0
    engram_layer_ids = list(text_config.get("engram_layer_ids") or [])

    llm = _with_scales(llm_dense_names(num_layers, engram_layer_ids))
    llm.extend(expert_prefixes(num_layers).items())
    mtp = _with_scales(mtp_dense_names(num_stages))
    mtp.extend(mtp_expert_prefixes(num_stages).items())
    return {
        VISION: tuple((prefix, prefix) for prefix in VISION_PREFIXES),
        TEXT_ENCODER: tuple(_with_scales(TEXT_ENCODER_NAMES)),
        NGRAM: tuple(_with_scales(ngram_table_names(engram_layer_ids))),
        LLM: tuple(llm),
        MTP: tuple(mtp),
    }


# ---------------------------------------------------------------------------
# Release-format export hooks (FSDP / EP aware)
# ---------------------------------------------------------------------------

_FUSED_EXPERT_KEY = re.compile(
    r"^(?P<prefix>model\.(?:layers|mtp)\.\d+\.mlp\.experts)\.(?P<fused>gate_up_proj|down_proj)$"
)


def _rank_and_world() -> tuple[int, int]:
    if not dist.is_initialized():
        return 0, 1
    return dist.get_rank(), dist.get_world_size()


def _local_experts(tensor: torch.Tensor, slab_index: int) -> tuple[torch.Tensor | None, int]:
    """This rank's experts of a fused slab and the global index of the first, or ``None`` when another replica owns them.

    A DTensor keeps its dim-0 sharding -- the expert one under EP, FSDP's own
    without EP, or both ``(ep_fsdp, ep)`` under Muon zero-comm -- and is
    gathered over every other mesh dimension; of the replicas that then hold
    the same experts, slab ``slab_index`` goes to replica ``slab_index % replicas``.
    """
    if not isinstance(tensor, DTensor):
        rank, _ = _rank_and_world()
        return (tensor if rank == 0 else None), 0
    mesh = tensor.device_mesh
    expert_dims = [i for i, placement in enumerate(tensor.placements) if placement == Shard(0) and mesh.size(i) > 1]
    placements = [Shard(0) if i in expert_dims else Replicate() for i in range(mesh.ndim)]
    local = (
        tensor.to_local()
        if list(tensor.placements) == placements
        else tensor.redistribute(mesh, placements).to_local()
    )
    replica, replicas = 0, 1
    for i in range(mesh.ndim):
        if i in expert_dims:
            continue
        replica = replica * mesh.size(i) + mesh.get_local_rank(i)
        replicas *= mesh.size(i)
    if slab_index % replicas != replica:
        return None, 0
    if not expert_dims:
        return local, 0
    # When both ``ep_fsdp`` and ``ep`` shard dim 0 (Muon zero-comm), ``mesh``
    # orders them ``(..., ep_fsdp, ep)`` whereas physical sharding sliced ``ep``
    # outer and ``ep_fsdp`` inner, so walking ``reversed(expert_dims)`` recovers
    # the contiguous global expert offset.
    chunk_idx, total_chunks = 0, 1
    for i in reversed(expert_dims):
        chunk_idx = chunk_idx * mesh.size(i) + mesh.get_local_rank(i)
        total_chunks *= mesh.size(i)
    chunk = -(-tensor.shape[0] // total_chunks)
    return local, chunk_idx * chunk


def _split_experts(
    prefix: str, fused: str, experts: torch.Tensor, start: int, block: int | None
) -> dict[str, torch.Tensor]:
    """``[E_local, out, in]`` -> per-expert release tensors (packed FP4 when ``block`` is set, else BF16)."""
    out: dict[str, torch.Tensor] = {}
    halves = ("w1", "w3") if fused == "gate_up_proj" else ("w2",)
    for local in range(experts.shape[0]):
        parts = experts[local].chunk(len(halves), dim=0)
        for proj, weight in zip(halves, parts, strict=True):
            if block is None:
                out[f"{prefix}.{start + local}.{proj}.weight"] = weight.contiguous().cpu()
            else:
                packed, scale = quant_fp4_blockwise(weight, block)
                out[f"{prefix}.{start + local}.{proj}.weight"] = packed.cpu()
                out[f"{prefix}.{start + local}.{proj}.scale"] = scale.cpu()
    return out


def _split_packed_experts(
    prefix: str, fused: str, packed: torch.Tensor, scale: torch.Tensor, start: int
) -> dict[str, torch.Tensor]:
    """A quantized module's slabs are already in the release format: only split them."""
    out: dict[str, torch.Tensor] = {}
    halves = ("w1", "w3") if fused == "gate_up_proj" else ("w2",)
    for local in range(packed.shape[0]):
        weights = packed[local].chunk(len(halves), dim=0)
        scales = scale[local].chunk(len(halves), dim=0)
        for proj, weight, weight_scale in zip(halves, weights, scales, strict=True):
            out[f"{prefix}.{start + local}.{proj}.weight"] = weight.contiguous().cpu()
            out[f"{prefix}.{start + local}.{proj}.scale"] = weight_scale.contiguous().cpu()
    return out


def export_llm_state(
    model: torch.nn.Module,
    state: dict[str, torch.Tensor],
    *,
    fp8_blocks: Mapping[str, tuple[int, int]],
    fp4_block: int | None,
) -> dict[str, torch.Tensor]:
    """The release-format tensors of ``state``.

    ``fp8_blocks`` maps each module key the release stores in fp8 to its
    ``(rows, cols)`` block, and ``fp4_block`` is the experts' column block,
    both as the release's own scales have them.

    Refuses a shrunk stack: its layers are a selection of the release's, and
    exporting it as the release would write a model with the wrong depth.
    """
    config = model.config
    if config.num_hidden_layers != RELEASED_NUM_HIDDEN_LAYERS:
        raise NotImplementedError(
            f"Exporting a {config.num_hidden_layers}-layer DeepSeek-V4.1 llm in the release layout is not "
            f"supported: the release has {RELEASED_NUM_HIDDEN_LAYERS} layers, and a shrunk stack is a "
            "selection of them. Export the full model, or save the split checkpoint instead."
        )
    rank, world = _rank_and_world()
    out: dict[str, torch.Tensor] = {}
    dense_index = slab_index = 0
    for key in sorted(state):
        tensor = state[key]
        if key.endswith("_scale") and key[: -len("_scale")] in state:
            continue
        match = _FUSED_EXPERT_KEY.match(key)
        if match is not None:
            local, start = _local_experts(tensor, slab_index)
            scale = state.get(module_scale_name(key))
            local_scale = _local_experts(scale, slab_index)[0] if scale is not None else None
            slab_index += 1
            if local is None:
                continue
            if local_scale is not None:
                out.update(_split_packed_experts(match["prefix"], match["fused"], local, local_scale, start))
            else:
                out.update(_split_experts(match["prefix"], match["fused"], local, start, fp4_block))
            continue
        if key not in fp8_blocks:
            out[key] = tensor
            continue
        scale = state.get(module_scale_name(key))
        full = tensor.full_tensor() if isinstance(tensor, DTensor) else tensor
        full_scale = scale.full_tensor() if isinstance(scale, DTensor) else scale
        owner = dense_index % world
        dense_index += 1
        if rank != owner:
            continue
        if full_scale is not None:
            weight, weight_scale = full, full_scale
        else:
            weight, weight_scale = quant_fp8_blockwise(full, fp8_blocks[key])
        out[key] = weight.cpu()
        out[module_scale_name(key)] = weight_scale.cpu()
    return out


_EXPERT_PROJ_TO_W = {
    "gate_proj": "w1",
    "up_proj": "w3",
    "down_proj": "w2",
}


_PLAIN_FLOAT_DTYPES = (torch.float64, torch.float32, torch.bfloat16, torch.float16)


def _cast_to_source_dtype(
    key: str,
    tensor: torch.Tensor,
    source_dtypes: Mapping[str, torch.dtype] | None,
) -> torch.Tensor:
    if source_dtypes is None:
        return tensor
    target = source_dtypes.get(key)
    if target is not None and tensor.dtype in _PLAIN_FLOAT_DTYPES and target in _PLAIN_FLOAT_DTYPES:
        if tensor.dtype != target:
            return tensor.to(target)
    return tensor


def export_llm_weights(
    model: torch.nn.Module,
    *,
    fp8_blocks: Mapping[str, tuple[int, int]],
    fp4_block: int | None,
    source_dtypes: Mapping[str, torch.dtype] | None = None,
) -> Iterable[tuple[str, torch.Tensor]]:
    """Lockstep GPU streaming export of ``deepseek_v41_llm`` in release format.

    Reuses :func:`veomni.models.checkpoint.convert.export_weights` for FSDP2
    unsharding, EP broadcast, and fused-expert splitting, then renames expert
    projections to ``w1``/``w2``/``w3``, applies FP8/FP4 blockwise quantization
    matching the source release checkpoint, and casts non-quantized floating
    tensors to their source release dtypes.
    """
    from ....checkpoint.convert import export_weights as _export_weights

    config = model.config
    if getattr(config, "model_type", None) != "deepseek_v41_mtp" and (
        config.num_hidden_layers != RELEASED_NUM_HIDDEN_LAYERS
    ):
        raise NotImplementedError(
            f"Exporting a {config.num_hidden_layers}-layer DeepSeek-V4.1 llm in the release layout is not "
            f"supported: the release has {RELEASED_NUM_HIDDEN_LAYERS} layers, and a shrunk stack is a "
            "selection of them. Export the full model, or save the split checkpoint instead."
        )

    for key, tensor in _export_weights(model):
        if ".mlp.experts." in key:
            parts = key.split(".")
            if len(parts) >= 2 and parts[-1] == "weight":
                proj = parts[-2]
                if proj.endswith("_scale") and proj[:-6] in _EXPERT_PROJ_TO_W:
                    parts[-2] = _EXPERT_PROJ_TO_W[proj[:-6]]
                    parts[-1] = "scale"
                    # Clone out of ``export_weights``'s reused EP broadcast buffer.
                    yield ".".join(parts), tensor.contiguous().clone()
                    continue
                if proj in _EXPERT_PROJ_TO_W:
                    parts[-2] = _EXPERT_PROJ_TO_W[proj]
                    out_key = ".".join(parts)
                    if tensor.dtype == torch.int8 or fp4_block is None:
                        yield out_key, _cast_to_source_dtype(out_key, tensor, source_dtypes).contiguous().clone()
                    else:
                        packed, w_scale = quant_fp4_blockwise(tensor.contiguous(), fp4_block)
                        yield out_key, packed
                        yield released_scale_name(out_key), w_scale
                    continue
            yield key, _cast_to_source_dtype(key, tensor, source_dtypes).clone()
            continue

        if key.endswith("_scale") or key not in fp8_blocks or tensor.dtype == torch.float8_e4m3fn:
            yield key, _cast_to_source_dtype(key, tensor, source_dtypes)
            continue

        weight, weight_scale = quant_fp8_blockwise(tensor, fp8_blocks[key])
        yield key, weight
        yield module_scale_name(key), weight_scale


def refuse_ngram_export(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The n-gram tables are frozen by design; a trained copy has no release-format export yet."""
    raise NotImplementedError(
        "Exporting a trained deepseek_v41_ngram in the release layout is not supported: its two tables are "
        "91.6 GiB each and would have to be requantized row block by row block across the embedding-parallel "
        "ranks. Keep the ngram module frozen (the export then copies the released tables), or save the split "
        "checkpoint."
    )


# ---------------------------------------------------------------------------
# OmniHFLayout registration
# ---------------------------------------------------------------------------

_GRAPH_DIR = "configs/seed_omni/DeepSeek/deepseek_v41_flash"
_MODULE_INDEX = {VISION: 0, TEXT_ENCODER: 1, NGRAM: 2, LLM: 3, MTP: 4}


def _read_release_config(source_path: str) -> PretrainedConfig:
    """``AutoConfig`` does not know ``deepseek_v41``; the module configs only need the parsed file."""
    with open(os.path.join(source_path, "config.json"), encoding="utf-8") as f:
        return PretrainedConfig.from_dict(json.load(f))


def _module_config(name: str):
    def build(hf_config: PretrainedConfig):
        from .convert_model import _build_configs

        return _build_configs(hf_config.to_dict())[_MODULE_INDEX[name]]

    return build


def _tokenizer(source_path: str) -> dict[str, Any]:
    from transformers import AutoTokenizer

    return {"tokenizer": AutoTokenizer.from_pretrained(source_path, trust_remote_code=True)}


def _image_processor(source_path: str) -> dict[str, Any]:
    from .convert_model import _build_configs, build_vision_image_processor

    vision_config = _build_configs(_read_release_config(source_path).to_dict())[_MODULE_INDEX[VISION]]
    return {"image_processor": build_vision_image_processor(vision_config)}


def _token_map(source_path: str, config) -> dict[str, Any]:
    from .convert_model import build_ngram_token_map

    return {"token_map": build_ngram_token_map(source_path, config)}


def _release_specs(
    source_path: str, layout: OmniHFLayout
) -> tuple[dict[str, tuple[int, int]], int | None, dict[str, torch.dtype]]:
    """The llm's quantization blocks and plain-float source dtypes, from headers only.

    Returns each fp8 dense weight's ``(rows, cols)`` block under its module key,
    the fp4 experts' column block (``None`` for unquantized releases), and the
    module-keyed source dtypes for non-quantized floating tensors.
    """
    specs = source_tensor_specs(source_path, read_source_weight_files(source_path))
    fp8_blocks: dict[str, tuple[int, int]] = {}
    fp4_blocks: set[int] = set()
    source_dtypes: dict[str, torch.dtype] = {}
    for name, (dtype, shape) in specs.items():
        routed = layout.route(name)
        if routed is None or routed[0] not in (LLM, MTP):
            continue
        if dtype in _PLAIN_FLOAT_DTYPES:
            source_dtypes[routed[1]] = dtype
        scale = specs.get(released_scale_name(name)) if name.endswith(".weight") else None
        if scale is None:
            continue
        scale_shape = scale[1]
        if ".mlp.experts." in routed[1]:
            if dtype != torch.int8:
                raise ValueError(f"{source_path}: expert '{name}' is {dtype}, export expects packed fp4 (int8).")
            fp4_blocks.add(2 * shape[1] // scale_shape[1])
        else:
            fp8_blocks[routed[1]] = (shape[0] // scale_shape[0], shape[1] // scale_shape[1])
    if len(fp4_blocks) > 1:
        raise ValueError(f"{source_path}: experts mix fp4 column blocks {sorted(fp4_blocks)}.")
    return fp8_blocks, (fp4_blocks.pop() if fp4_blocks else None), source_dtypes


def build_deepseek_v41_hf_layout(source_path: str) -> OmniHFLayout:
    """The layout for the release at ``source_path``, its renames sized by its ``config.json``."""
    hf_config = _read_release_config(source_path)
    text_config = hf_config.to_dict()["text_config"]
    prefixes = release_key_prefixes(text_config)
    num_stages = text_config.get("num_nextn_predict_layers", 0) or 0

    @functools.cache
    def release_specs() -> tuple[dict[str, tuple[int, int]], int | None, dict[str, torch.dtype]]:
        return _release_specs(source_path, layout)

    def llm_export(model, state):
        fp8_blocks, fp4_block, _ = release_specs()
        return export_llm_state(model, state, fp8_blocks=fp8_blocks, fp4_block=fp4_block)

    def llm_export_weights(model):
        fp8_blocks, fp4_block, source_dtypes = release_specs()
        return export_llm_weights(model, fp8_blocks=fp8_blocks, fp4_block=fp4_block, source_dtypes=source_dtypes)

    layout = OmniHFLayout(
        modules={
            VISION: OmniHFModuleLayout(
                key_prefixes=prefixes[VISION],
                build_config=_module_config(VISION),
                build_assets=_image_processor,
            ),
            TEXT_ENCODER: OmniHFModuleLayout(
                key_prefixes=prefixes[TEXT_ENCODER],
                build_config=_module_config(TEXT_ENCODER),
                build_assets=_tokenizer,
            ),
            NGRAM: OmniHFModuleLayout(
                key_prefixes=prefixes[NGRAM],
                build_config=_module_config(NGRAM),
                generated_tensors=_token_map,
                export_state=refuse_ngram_export,
            ),
            LLM: OmniHFModuleLayout(
                key_prefixes=prefixes[LLM],
                build_config=_module_config(LLM),
                export_state=llm_export,
                export_weights=llm_export_weights,
            ),
            MTP: OmniHFModuleLayout(
                key_prefixes=prefixes[MTP],
                build_config=_module_config(MTP),
                export_state=llm_export,
                export_weights=llm_export_weights,
            ),
        },
        tied_source_keys=tied_mtp_names(num_stages),
        graph_dir=_GRAPH_DIR,
        training_graphs="graph_train.yaml",
        generation_graphs={"vision_understanding": "infer/graph_infer.yaml"},
        infer_type="vision_understanding",
        load_hf_config=_read_release_config,
    )
    return layout


@OMNI_HF_LAYOUT_REGISTRY.register("deepseek_v41")
def _register_deepseek_v41_hf_layout(source_path: str | None = None) -> OmniHFLayout:
    if source_path is None:
        raise ValueError("The deepseek_v41 HF layout is sized by the release's config.json; it needs its directory.")
    return build_deepseek_v41_hf_layout(source_path)


__all__ = [
    "LLM",
    "MODULES",
    "MTP",
    "NGRAM",
    "TEXT_ENCODER",
    "TEXT_ENCODER_NAMES",
    "VISION",
    "VISION_PREFIXES",
    "build_deepseek_v41_hf_layout",
    "engram_connection_names",
    "expert_prefixes",
    "export_llm_state",
    "export_llm_weights",
    "llm_attention_names",
    "llm_dense_names",
    "llm_layer_names",
    "module_scale_name",
    "mtp_dense_names",
    "mtp_expert_prefixes",
    "mtp_extra_names",
    "mtp_layer_names",
    "ngram_table_names",
    "refuse_ngram_export",
    "release_key_prefixes",
    "released_scale_name",
    "split_moe_params",
    "tied_mtp_names",
    "validate_deepseek_v4_export_quant_support",
]
