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

"""Direct HF layout, released-key routing, streaming offline split, and release-format export for DeepSeek-V4.1.

Registered under ``OMNI_HF_LAYOUT_REGISTRY["deepseek_v41"]``. Point
``model.model_path`` at the release and the five modules load from it with no
offline split; ``scripts/seed_omni/convert_model.py`` routes through the same
layout's streaming offline splitter (``DeepseekV41HFLayout.convert_to_split``);
and the HF export writes trained weights back in the release's own keys, dtypes,
and shards.

Covers four closely coupled pieces of the release layout:
- **Released key routing**: maps reference inference keys (``layers.N.attn.wq_a``,
  ``ffn.gate.bias``, ``hc_attn_fn``) and their ``.scale`` tensors to module keys.
- **Release-format export**: requantizes trained bf16 dense weights back to FP8
  and splits fused expert slabs back into per-expert packed FP4 ``w1``/``w2``/``w3``
  tensors across FSDP/EP ranks.
- **Streaming offline split**: streams the 510 GB checkpoint shard-by-shard into
  module subfolders without materializing a model in host RAM.
- **OmniHFLayout registration**: builds module configs, assets, generated
  ``token_map``, and export hooks from the release directory's ``config.json``.
"""

from __future__ import annotations

import functools
import gc
import json
import os
import re
import shutil
import tempfile
from typing import Any, Iterable, Mapping

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.tensor import DTensor, Replicate, Shard
from transformers import PretrainedConfig

from .....models.checkpoint.convert import split_moe_params
from .....models.transformers.deepseek_v4.checkpoint_tensor_converter import (
    validate_deepseek_v4_export_quant_support,
)
from ...utils.convert_registry import load_family_graphs
from ...utils.hf_layout import (
    OMNI_HF_LAYOUT_REGISTRY,
    OmniHFLayout,
    OmniHFModuleLayout,
    read_source_weight_files,
    source_tensor_specs,
)
from .checkpoint_tensor_converter import fuse_gate_up, quant_fp4_blockwise, quant_fp8_blockwise
from .llm.configuration import RELEASED_NUM_HIDDEN_LAYERS


# ---------------------------------------------------------------------------
# Released checkpoint key routing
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


def _to_quant_input_dtype(tensor: torch.Tensor) -> torch.Tensor:
    """Narrow FP32 FSDP2 master weights to BF16 before blockwise FP8/FP4 export.

    FSDP2 mixed precision keeps master weights in FP32 while forward/backward
    and QAT (``fp4_fake_quant_weight`` / ``fp8_fake_quant_weight``) execute in
    BF16. Quantizing FP32 master weights directly exposes sub-BF16 optimizer
    steps (e.g. ``+-2e-6``) to the exact ``ceil(log2(amax / 6.0))`` UE8M0
    boundary, doubling the block scale on ~42% of FP4 expert blocks in one step.
    """
    return tensor.to(torch.bfloat16) if tensor.dtype == torch.float32 else tensor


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
                packed, scale = quant_fp4_blockwise(_to_quant_input_dtype(weight), block)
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
            weight, weight_scale = quant_fp8_blockwise(_to_quant_input_dtype(full), fp8_blocks[key])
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
                        packed, w_scale = quant_fp4_blockwise(_to_quant_input_dtype(tensor.contiguous()), fp4_block)
                        yield out_key, packed
                        yield released_scale_name(out_key), w_scale
                    continue
            yield key, _cast_to_source_dtype(key, tensor, source_dtypes).clone()
            continue

        if key.endswith("_scale") or key not in fp8_blocks or tensor.dtype == torch.float8_e4m3fn:
            yield key, _cast_to_source_dtype(key, tensor, source_dtypes)
            continue

        weight, weight_scale = quant_fp8_blockwise(_to_quant_input_dtype(tensor), fp8_blocks[key])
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
# Streaming offline split & module config/asset builders
# ---------------------------------------------------------------------------

#: Flush an output shard once it reaches this many bytes. Matches the release's
#: own shard size closely enough that the output file count is comparable.
SHARD_BYTES = 5 * 1000**3


class ShardWriter:
    """Accumulate tensors and flush them to numbered safetensors shards.

    The shard count is not known until the last tensor arrives, so shards are
    written under provisional names and renamed once it is. Writing them with a
    guessed count and fixing the index afterwards would leave file names that
    disagree with their own index on any failure between the two.

    ``save_file`` serializes through a memory map, which the HDFS FUSE mount
    does not implement (``OSError 38``) -- and that is where a 749 B model's
    output has to go, because it does not fit on the local disk. So the writer
    probes the destination once with a one-tensor file: where the map works it
    writes shards in place, and where it does not it writes each shard to local
    scratch and moves it across. Peak local use is then one shard rather than
    the whole module. The probe is a capability test rather than a path
    heuristic because the same mount type can be configured either way.
    """

    def __init__(self, output_dir: str, shard_bytes: int = SHARD_BYTES) -> None:
        self.output_dir = output_dir
        self.shard_bytes = shard_bytes
        self._pending: dict[str, torch.Tensor] = {}
        self._pending_bytes = 0
        self._weight_map: dict[str, int] = {}
        self._total_bytes = 0
        self._shard_index = 0
        os.makedirs(output_dir, exist_ok=True)
        self._stage = not self._destination_takes_a_memory_map(output_dir)

    @staticmethod
    def _destination_takes_a_memory_map(output_dir: str) -> bool:
        probe = os.path.join(output_dir, ".shard_writer_probe.safetensors")
        try:
            save_file({"probe": torch.zeros(1, dtype=torch.uint8)}, probe, metadata={"format": "pt"})
        except Exception:
            return False
        finally:
            if os.path.exists(probe):
                os.remove(probe)
        return True

    def add(self, name: str, tensor: torch.Tensor) -> None:
        if name in self._weight_map or name in self._pending:
            raise ValueError(f"{name} written twice into {self.output_dir}")
        tensor = tensor.contiguous()
        self._pending[name] = tensor
        size = tensor.numel() * tensor.element_size()
        self._pending_bytes += size
        self._total_bytes += size
        if self._pending_bytes >= self.shard_bytes:
            self._flush()

    def _flush(self) -> None:
        if not self._pending:
            return
        path = os.path.join(self.output_dir, self._provisional(self._shard_index))
        if self._stage:
            self._save_via_scratch(path)
        else:
            save_file(self._pending, path, metadata={"format": "pt"})
        for name in self._pending:
            self._weight_map[name] = self._shard_index
        self._pending.clear()
        self._pending_bytes = 0
        self._shard_index += 1
        gc.collect()

    def _save_via_scratch(self, path: str) -> None:
        """Write the shard locally, then move it to ``path``.

        The scratch file is removed on failure so a retry does not inherit a
        half-written shard under a name the index will later claim is complete.
        """
        scratch_dir = tempfile.mkdtemp(prefix="shard_writer_")
        scratch = os.path.join(scratch_dir, os.path.basename(path))
        try:
            save_file(self._pending, scratch, metadata={"format": "pt"})
            shutil.move(scratch, path)
        finally:
            shutil.rmtree(scratch_dir, ignore_errors=True)

    @staticmethod
    def _provisional(index: int) -> str:
        return f"model-{index:05d}.safetensors.partial"

    @staticmethod
    def _final(index: int, total: int) -> str:
        return f"model-{index + 1:05d}-of-{total:05d}.safetensors"

    def finalize(self, config: Any | None = None) -> int:
        """Rename the shards, write the index, and return the tensor count."""
        self._flush()
        total = self._shard_index
        if total == 0:
            raise RuntimeError(f"{self.output_dir}: no tensors were written")

        names = {}
        for index in range(total):
            source = os.path.join(self.output_dir, self._provisional(index))
            target = self._final(index, total)
            os.rename(source, os.path.join(self.output_dir, target))
            names[index] = target

        if total == 1:
            # HF reads a lone `model.safetensors` without an index; emitting one
            # anyway is legal but makes the single-file case look sharded.
            os.rename(
                os.path.join(self.output_dir, names[0]),
                os.path.join(self.output_dir, "model.safetensors"),
            )
        else:
            index_path = os.path.join(self.output_dir, "model.safetensors.index.json")
            with open(index_path, "w") as handle:
                json.dump(
                    {
                        "metadata": {"total_size": self._total_bytes},
                        "weight_map": {name: names[shard] for name, shard in self._weight_map.items()},
                    },
                    handle,
                    indent=2,
                )
        if config is not None:
            config.save_pretrained(self.output_dir)
        return len(self._weight_map)


class TensorSource:
    """Random access to the released checkpoint, by tensor name.

    Handles are cached because the access pattern is by layer while the storage
    is by shard: one MoE layer's 1,152 expert tensors are spread over several
    files, and reopening a file per tensor turns the conversion into an open()
    benchmark.
    """

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        index_path = os.path.join(model_path, "model.safetensors.index.json")
        if not os.path.exists(index_path):
            raise FileNotFoundError(
                f"{index_path} not found. This converter is index-driven because the checkpoint is too "
                "large to scan; a single-file checkpoint is not the released layout."
            )
        with open(index_path) as handle:
            self.weight_map: dict[str, str] = json.load(handle)["weight_map"]
        self._handles: dict[str, Any] = {}

    def __contains__(self, name: str) -> bool:
        return name in self.weight_map

    def names(self) -> Iterable[str]:
        return self.weight_map.keys()

    def get(self, name: str) -> torch.Tensor:
        file_name = self.weight_map[name]
        handle = self._handles.get(file_name)
        if handle is None:
            handle = safe_open(os.path.join(self.model_path, file_name), framework="pt", device="cpu")
            self._handles[file_name] = handle
        return handle.get_tensor(name)

    def get_released(self, name: str) -> tuple[torch.Tensor, torch.Tensor | None]:
        """A weight in the dtype it shipped in, and its scale, unmodified.

        ``None`` means the tensor was never quantized -- norms, biases, the
        sink -- not that its scale is missing. Training spends the scale later,
        in ``DeepseekV41DequantConverter``.
        """
        weight = self.get(name)
        scale_name = released_scale_name(name)
        if scale_name not in self.weight_map:
            return weight, None
        return weight, self.get(scale_name)

    def close(self) -> None:
        self._handles.clear()


class Emitter:
    """Reads a released tensor, renames it, and writes it at released precision.

    Exists so the ``convert_*`` functions stay a list of renames. They describe
    *what* maps to what, which is the part a reader has to check against the
    module definitions; a scale riding along is a property of the source tensor,
    not of a conversion mode.
    """

    def __init__(self, source: TensorSource, writer: ShardWriter) -> None:
        self.source = source
        self.writer = writer

    def emit(self, target: str, released: str) -> None:
        weight, scale = self.source.get_released(released)
        self.writer.add(target, weight)
        if scale is not None:
            self.writer.add(f"{target}_scale", scale)

    def emit_tensor(self, target: str, tensor: torch.Tensor, scale: torch.Tensor | None = None) -> None:
        """For tensors the converter builds rather than reads -- fused, stacked, baked."""
        self.writer.add(target, tensor)
        if scale is not None:
            self.writer.add(f"{target}_scale", scale)


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Collapse token ids that normalize alike, as the released engram does.

    Ported from ``inference/engram.py`` rather than imported: the reference is
    not a package, and this runs once per conversion to bake a buffer into the
    checkpoint. The normalizer sequence is reproduced exactly, including the
    private-use sentinel that keeps a token which is exactly one space from
    being ``Strip()``ed into the empty string and merged with unrelated tokens.

    The returned size is not a diagnostic. Every hash multiplier in
    :class:`DeepseekV41Ngram` is derived from it, so a tokenizer revision that
    compresses to a different size rehashes both 384M-row tables.
    """
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            # A partial UTF-8 byte token: nothing to normalize, so key it raw.
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def build_vision_image_processor(config):
    """The image processor, with the resize policy copied from ``vision_config``."""
    from .vision.processing import DeepseekV41VisionImageProcessor

    return DeepseekV41VisionImageProcessor(
        patch_size=config.patch_size,
        downsample_ratio=config.downsample_ratio,
        max_image_tokens=config.max_image_tokens,
        min_pixels=config.min_pixels,
        max_wh_ratio=config.max_wh_ratio,
    )


def build_ngram_token_map(model_path: str, config) -> torch.Tensor:
    """The ``token_map`` the n-gram module hashes through, from the tokenizer at ``model_path``.

    Checked against the config's sizes, which the tables were trained under.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    lookup, compressed_size = build_compressed_token_map(tokenizer)
    if compressed_size != config.compressed_vocab_size:
        raise ValueError(
            f"the tokenizer at {model_path} compresses to {compressed_size} ids but the config declares "
            f"{config.compressed_vocab_size}. Every hash multiplier is derived from that size, so a "
            "checkpoint baked with this tokenizer would address both tables differently from the one that "
            "trained them -- every lookup would return a wrong row, and nothing downstream would fail."
        )
    if len(lookup) != config.vocab_size:
        raise ValueError(
            f"the tokenizer at {model_path} has {len(lookup)} tokens but the config declares "
            f"vocab_size={config.vocab_size}. token_map is indexed by raw token id, so a short map "
            "would index out of bounds on the tail of the vocabulary and a long one would bake rows "
            "no token can reach. (This is the tokenizer's size, not hash_vocab_size="
            f"{config.hash_vocab_size}, which is the base the bucket primes are drawn above.)"
        )
    return torch.tensor(lookup, dtype=torch.int64)


def convert_vision(source: TensorSource, output_dir: str, config) -> int:
    """The ViT, the aligner and the three image markers -- names unchanged."""
    target_dir = os.path.join(output_dir, VISION)
    writer = ShardWriter(target_dir)
    emitter = Emitter(source, writer)
    for name in sorted(source.names()):
        if name.startswith(VISION_PREFIXES):
            if name.endswith(".scale"):
                continue
            emitter.emit(name, name)
    count = writer.finalize(config)
    build_vision_image_processor(config).save_pretrained(target_dir)
    return count


def convert_text_encoder(source: TensorSource, output_dir: str, config, model_path: str) -> int:
    """``embed`` and ``head``, plus the tokenizer the chat template binds."""
    target_dir = os.path.join(output_dir, TEXT_ENCODER)
    writer = ShardWriter(target_dir)
    emitter = Emitter(source, writer)
    for released, target in TEXT_ENCODER_NAMES.items():
        emitter.emit(target, released)
    count = writer.finalize(config)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.save_pretrained(target_dir)
    return count


def convert_ngram(source: TensorSource, output_dir: str, config, model_path: str) -> int:
    """The two tables, plus the ``token_map`` baked from the tokenizer.

    Each table is a single ``[384M, 256]`` fp8 tensor -- 91.6 GiB that no shard
    boundary can split, since safetensors stores a tensor whole. Copied as it
    lies, with the ``[384M, 8]`` scale beside it. The n-gram module keeps the
    tables frozen in fp8 for both training and inference.
    """
    token_map = build_ngram_token_map(model_path, config)
    writer = ShardWriter(os.path.join(output_dir, NGRAM))
    emitter = Emitter(source, writer)
    writer.add("token_map", token_map)
    for released, target in ngram_table_names(config.layer_ids).items():
        emitter.emit(target, released)
        gc.collect()
    return writer.finalize(config)


def convert_llm(source: TensorSource, output_dir: str, config, engram_layer_ids: list[int]) -> int:
    """The 40 decoder layers, the Engram connections and the final norm."""
    writer = ShardWriter(os.path.join(output_dir, LLM))
    emitter = Emitter(source, writer)

    kv_sources = set(config.kv_source_layer_ids)
    index_sources = set(config.index_source_layer_ids)
    for layer in range(config.num_hidden_layers):
        for released, target in llm_layer_names(layer).items():
            if released not in source:
                is_optional_compressor = ".attn.compressor." in released and (
                    layer not in kv_sources
                    or (released.endswith(".compressor.wgate.weight") and config.compress_ratios[layer] <= 1)
                )
                is_optional_indexer_kv = released.endswith(
                    (".attn.indexer.wk.weight", ".attn.indexer.k_norm.weight")
                ) and (layer not in kv_sources or layer not in index_sources)
                is_optional_indexer_q = (
                    released.endswith((".attn.indexer.wq_b.weight", ".attn.indexer.weights_proj.weight"))
                    and layer not in index_sources
                )
                is_optional_bias_vl = released.endswith(".ffn.gate.bias_vl") and not config.enable_vision_routing_bias
                if is_optional_compressor or is_optional_indexer_kv or is_optional_indexer_q or is_optional_bias_vl:
                    continue
                raise KeyError(
                    f"Required LLM weight {released!r} is missing from the release checkpoint "
                    f"(layer={layer}, target={target!r})."
                )
            emitter.emit(target, released)

        _convert_layer_experts(emitter, layer, config.n_routed_experts)

        # The Engram connection's half: the tables went to the ngram module, the
        # gate and wkv stay here because they read the mHC residual stream.
        if layer in engram_layer_ids:
            for released, target in engram_connection_names(layer).items():
                emitter.emit(target, released)

    emitter.emit("model.norm.weight", "norm.weight")
    return writer.finalize(config)


def convert_mtp(source: TensorSource, output_dir: str, config) -> int:
    """DSpark stages under ``mtp.*`` written to ``deepseek_v41_mtp/``.

    Tied embed/head are skipped on purpose: they live in ``deepseek_v41_text_encoder``.
    """
    target_dir = os.path.join(output_dir, MTP)
    n_stages = config.num_nextn_predict_layers
    if n_stages <= 0 or "mtp.0.attn.wq_a.weight" not in source:
        os.makedirs(target_dir, exist_ok=True)
        config.save_pretrained(target_dir)
        return 0
    writer = ShardWriter(target_dir)
    emitter = Emitter(source, writer)
    n_experts = config.dspark_n_routed_experts or config.n_routed_experts
    for stage in range(n_stages):
        for released, target in mtp_layer_names(stage).items():
            if released not in source:
                continue
            emitter.emit(target, released)
        _convert_layer_experts(emitter, stage, n_experts, source_prefix="mtp", dest_prefix="model.mtp")

    for released, target in mtp_extra_names(n_stages).items():
        if released in source:
            emitter.emit(target, released)
    return writer.finalize(config)


def _convert_layer_experts(
    emitter: Emitter,
    layer: int,
    n_routed_experts: int,
    source_prefix: str = "layers",
    dest_prefix: str = "model.layers",
) -> None:
    """One layer's routed experts, fused and stacked into the module's layout.

    This is the memory high-water mark, which is why the caller loops per layer
    and these intermediates are dropped before the next one: 384 experts of
    packed fp4, not the dequantized slab.

    The fusion is the same ``cat`` on dim 0 for a weight and for its scale. fp4
    packs two values per byte along the *last* dimension, and a block scale
    covers 32 columns of one row, so both tensors are indexed by output row and
    both concatenate along it -- the gate rows keep their scales and the up rows
    keep theirs.
    """
    prefix = f"{source_prefix}.{layer}.ffn.experts"
    target = f"{dest_prefix}.{layer}.mlp.experts"

    gate_up, gate_up_scale, down, down_scale = [], [], [], []
    for expert in range(n_routed_experts):
        expert_prefix = f"{prefix}.{expert}"
        w1, w1_scale = emitter.source.get_released(f"{expert_prefix}.w1.weight")
        w3, w3_scale = emitter.source.get_released(f"{expert_prefix}.w3.weight")
        w2, w2_scale = emitter.source.get_released(f"{expert_prefix}.w2.weight")
        if w1_scale is None or w3_scale is None or w2_scale is None:
            raise ValueError(
                f"layer {layer} expert {expert} has no scale. Routed experts are quantized in every "
                "released DeepSeek-V4.1 checkpoint, so a missing scale means the source is not the "
                "release this converter targets."
            )
        gate_up.append(fuse_gate_up(w1, w3))
        gate_up_scale.append(fuse_gate_up(w1_scale, w3_scale))
        down.append(w2)
        down_scale.append(w2_scale)
    emitter.emit_tensor(f"{target}.gate_up_proj", torch.stack(gate_up), torch.stack(gate_up_scale))
    emitter.emit_tensor(f"{target}.down_proj", torch.stack(down), torch.stack(down_scale))
    del gate_up, gate_up_scale, down, down_scale
    gc.collect()


def _build_configs(hf_config: dict[str, Any]):
    """The five module configs, from the released ``config.json``."""
    import veomni.models.seed_omni.modules  # noqa: F401
    from veomni.models.seed_omni.modules import OMNI_CONFIG_REGISTRY

    text = hf_config["text_config"]
    vision = hf_config["vision_config"]
    quant = hf_config.get("quantization_config", {}) or None

    VisionConfig = OMNI_CONFIG_REGISTRY[VISION]()
    TextEncoderConfig = OMNI_CONFIG_REGISTRY[TEXT_ENCODER]()
    NgramConfig = OMNI_CONFIG_REGISTRY[NGRAM]()
    LlmConfig = OMNI_CONFIG_REGISTRY[LLM]()
    MtpConfig = OMNI_CONFIG_REGISTRY[MTP]()

    vision_config = VisionConfig(**{k: v for k, v in vision.items() if k != "model_type"})
    text_encoder_config = TextEncoderConfig(
        vocab_size=text["vocab_size"],
        hidden_size=text["hidden_size"],
        tie_word_embeddings=text.get("tie_word_embeddings", False),
        dspark_block_size=text.get("dspark_block_size", 5),
        dspark_noise_token_id=text.get("dspark_noise_token_id", 128799),
    )
    ngram_config = NgramConfig(
        layer_ids=text["engram_layer_ids"],
        num_embeddings=text["engram_num_embeddings"],
        max_ngram_size=text["engram_max_ngram_size"],
        n_heads=text["engram_n_heads"],
        head_dim=text["engram_head_dim"],
        # Two different sizes: the tokenizer's, which indexes token_map, and the
        # base the bucket primes are drawn above. See DeepseekV41NgramConfig.
        vocab_size=text["vocab_size"],
        hash_vocab_size=text["engram_vocab_size"],
        compressed_vocab_size=text["engram_compressed_vocab_size"],
        pad_token_id=text["engram_pad_token_id"],
        weight_quantization=dict(quant) if quant else None,
    )
    # The llm declares the engram fields that shape its connection to the
    # tables; the rest describe the tables and belong to the ngram config.
    llm_engram = {"engram_layer_ids", "engram_max_ngram_size", "engram_n_heads", "engram_head_dim"}
    llm_fields = {
        k: v for k, v in text.items() if (not k.startswith("engram_") or k in llm_engram) and k != "model_type"
    }
    # The experts' storage format is a quantization_config key upstream, and a
    # field on the module config here because the QAT path reads it per forward.
    llm_fields["expert_dtype"] = (quant or {}).get("expert_dtype", "fp8")
    llm_fields["compress_kv_dtype"] = (quant or {}).get("compress_kv_dtype", "fp4")
    # Declares that the files still hold the released dtypes. Training clears
    # this on the in-memory config so the modules allocate bf16 and the load
    # converter spends the scales.
    llm_fields["weight_quantization"] = dict(quant) if quant else None
    # Default training graphs wire ``deepseek_v41_mtp`` downstream of the LLM, so
    # enable draft hidden emission whenever the checkpoint declares draft stages.
    llm_fields.setdefault(
        "emit_draft_hiddens",
        bool(llm_fields.get("num_nextn_predict_layers", 3) and llm_fields.get("dspark_block_size", 5)),
    )
    llm_config = LlmConfig(**llm_fields)
    mtp_config = MtpConfig(**llm_fields)
    return vision_config, text_encoder_config, ngram_config, llm_config, mtp_config


def convert_deepseek_v41_checkpoint(
    model_path: str,
    output_dir: str,
    modules: Iterable[str] | str | None = None,
    training_graph: str | None = None,
    generation_graph: str | None = None,
    **kwargs,
) -> dict[str, Any]:
    """Stream the released DeepSeek-V4.1 checkpoint into five module subfolders.

    Dtypes stay as released; training dequantizes at load. Invoked through
    :meth:`DeepseekV41HFLayout.convert_to_split` so
    :func:`~veomni.models.seed_omni.utils.convert_registry.convert_checkpoint`
    leaves the subfolders to this function and writes only the root config and
    graph sidecars from what it returns.

    Args:
        modules: Which subfolders to write, defaulting to all five; a
            comma-separated string as ``--extra modules=...`` passes it. A
            folder is self-contained, so converting one does not invalidate the
            others -- which is the point, since the experts are 269 GiB and a
            rerun to pick up a fix in, say, the n-gram ``token_map`` should not
            repay that. The root config always names all five.
    """
    if "precision" in kwargs:
        raise TypeError(
            "convert_deepseek_v41_checkpoint no longer takes precision=; it always keeps the "
            "released dtypes. Training dequantizes at load via DeepseekV41DequantConverter."
        )
    if kwargs:
        raise TypeError(f"unexpected convert kwargs {sorted(kwargs)}")
    if isinstance(modules, str):
        modules = [name.strip() for name in modules.split(",") if name.strip()]
    selected = set(modules) if modules is not None else set(MODULES)
    unknown = selected - set(MODULES)
    if unknown:
        raise ValueError(f"unknown modules {sorted(unknown)}; expected a subset of {list(MODULES)}")

    from ...configuration_omni import DEFAULT_GENERATION_GRAPH_FILE

    has_existing_generation_graph = os.path.isfile(os.path.join(output_dir, DEFAULT_GENERATION_GRAPH_FILE))
    default_generation: dict[str, str] = (
        {}
        if modules is not None and generation_graph is None and has_existing_generation_graph
        else {"vision_understanding": "infer/graph_infer.yaml"}
    )
    training_graphs, generation_graphs = load_family_graphs(
        _GRAPH_DIR,
        training="graph_train.yaml",
        generation=default_generation,
        training_graph=training_graph,
        generation_graph=generation_graph,
    )

    with open(os.path.join(model_path, "config.json")) as handle:
        hf_config = json.load(handle)

    vision_config, text_encoder_config, ngram_config, llm_config, mtp_config = _build_configs(hf_config)
    source = TensorSource(model_path)

    tied_mtp = sum(
        1
        for name in source.names()
        if name.startswith("mtp.") and name.split(".", 2)[-1] in ("embed.weight", "head.weight")
    )
    print(f"Converting {model_path} -> {output_dir}")
    print(f"  modules={sorted(selected)}")
    print(f"  {len(source.weight_map)} tensors ({tied_mtp} tied mtp embed/head skipped)")

    if VISION in selected:
        print(f"Extracting {VISION} ...")
        count = convert_vision(source, output_dir, vision_config)
        print(f"  {count} tensors")

    if TEXT_ENCODER in selected:
        print(f"Extracting {TEXT_ENCODER} ...")
        count = convert_text_encoder(source, output_dir, text_encoder_config, model_path)
        print(f"  {count} tensors + tokenizer")

    if NGRAM in selected:
        print(f"Extracting {NGRAM} ...")
        count = convert_ngram(source, output_dir, ngram_config, model_path)
        print(f"  {count} tensors (tables kept fp8)")

    if LLM in selected:
        print(f"Extracting {LLM} ...")
        count = convert_llm(source, output_dir, llm_config, list(ngram_config.layer_ids))
        print(f"  {count} tensors")

    if MTP in selected:
        print(f"Extracting {MTP} ...")
        count = convert_mtp(source, output_dir, mtp_config)
        print(f"  {count} tensors")

    # The root config loads every module's config.json, including the ones a
    # partial run skipped; a folder converted earlier keeps the config it has.
    configs = dict(zip(MODULES, (vision_config, text_encoder_config, ngram_config, llm_config, mtp_config)))
    for name in sorted(set(MODULES) - selected):
        if not os.path.isfile(os.path.join(output_dir, name, "config.json")):
            configs[name].save_pretrained(os.path.join(output_dir, name))

    source.close()
    return {
        "module_names": list(MODULES),
        "training_graphs": training_graphs,
        "generation_graphs": generation_graphs,
    }


# ---------------------------------------------------------------------------
# OmniHFLayout registration
# ---------------------------------------------------------------------------

_GRAPH_DIR = "configs/seed_omni/DeepSeek/deepseek_v41_flash"
_MODULE_INDEX = {VISION: 0, TEXT_ENCODER: 1, NGRAM: 2, LLM: 3, MTP: 4}


class DeepseekV41HFLayout(OmniHFLayout):
    """DeepSeek-V4.1 layout whose offline split streams tensors shard-by-shard to disk."""

    def convert_to_split(
        self,
        source_path: str,
        output_dir: str,
        *,
        training_graph: str | None = None,
        generation_graph: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return convert_deepseek_v41_checkpoint(
            source_path,
            output_dir,
            training_graph=training_graph,
            generation_graph=generation_graph,
            **kwargs,
        )


def _read_release_config(source_path: str) -> PretrainedConfig:
    """``AutoConfig`` does not know ``deepseek_v41``; the module configs only need the parsed file."""
    with open(os.path.join(source_path, "config.json"), encoding="utf-8") as f:
        return PretrainedConfig.from_dict(json.load(f))


def _module_config(name: str):
    def build(hf_config: PretrainedConfig):
        return _build_configs(hf_config.to_dict())[_MODULE_INDEX[name]]

    return build


def _tokenizer(source_path: str) -> dict[str, Any]:
    from transformers import AutoTokenizer

    return {"tokenizer": AutoTokenizer.from_pretrained(source_path, trust_remote_code=True)}


def _image_processor(source_path: str) -> dict[str, Any]:
    vision_config = _build_configs(_read_release_config(source_path).to_dict())[_MODULE_INDEX[VISION]]
    return {"image_processor": build_vision_image_processor(vision_config)}


def _token_map(source_path: str, config) -> dict[str, Any]:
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

    layout = DeepseekV41HFLayout(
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
    "DeepseekV41HFLayout",
    "Emitter",
    "LLM",
    "MODULES",
    "MTP",
    "NGRAM",
    "SHARD_BYTES",
    "ShardWriter",
    "TEXT_ENCODER",
    "TEXT_ENCODER_NAMES",
    "TensorSource",
    "VISION",
    "VISION_PREFIXES",
    "build_compressed_token_map",
    "build_deepseek_v41_hf_layout",
    "build_ngram_token_map",
    "build_vision_image_processor",
    "convert_deepseek_v41_checkpoint",
    "convert_llm",
    "convert_mtp",
    "convert_ngram",
    "convert_text_encoder",
    "convert_vision",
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
