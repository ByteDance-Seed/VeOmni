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

import gc
import json
import os
import re
import shutil
import struct
import tempfile
import time
from datetime import timedelta
from functools import partial
from typing import Dict, List, Optional, Sequence, Set

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from veomni.checkpoint import ckpt_to_state_dict, layout
from veomni.models import save_model_assets, save_model_weights
from veomni.models.checkpoint.weights import _save_state_dict
from veomni.models.qwen4_gdn_precision import (
    expected_qwen4_gdn_layer_ids,
    has_qwen4_exp_assets,
    is_qwen4_exp_model,
    is_qwen4_gdn_parameter,
    qwen4_exp_model_config,
    validate_qwen4_gdn_pairs,
)
from veomni.utils import helper
from veomni.utils.device import IS_NPU_AVAILABLE, synchronize
from veomni.utils.import_utils import is_torch_version_greater_than


logger = helper.create_logger(__name__)
_save_state_dict = partial(_save_state_dict, legacy_fuse_fallback=True)


def _publish_lora_adapter(state, config, save_path):
    """Publish an adapter with a single writer and fail closed on config changes.

    An existing adapter keeps its config in place while its weights are replaced.
    A new adapter publishes config first, so an interrupted publish can be retried.
    The filesystem must provide atomic same-filesystem cross-directory replacement.
    """
    stage = tempfile.mkdtemp(prefix=".veomni-adapter-", dir=save_path)
    weights_path = os.path.join(save_path, "adapter_model.safetensors")
    config_path = os.path.join(save_path, "adapter_config.json")
    staged_weights = os.path.join(stage, "adapter_model.safetensors")
    staged_config = os.path.join(stage, "adapter_config.json")
    try:
        config.save_pretrained(stage)

        # Canonical JSON retains scalar types (e.g. true is not the number 1).
        # Refuse to replace two different files independently: a failed publish
        # must not pair new weights with an old, incompatible adapter config.
        def canonical_json(path):
            with open(path, encoding="utf-8") as file:
                return json.dumps(json.load(file), sort_keys=True, allow_nan=False, separators=(",", ":"))

        staged_json = canonical_json(staged_config)
        if os.path.exists(config_path):
            if canonical_json(config_path) != staged_json:
                raise ValueError("Cannot overwrite an adapter with a different config; use a new output directory")
        elif os.path.exists(weights_path) or os.path.exists(os.path.join(save_path, "adapter_model.bin")):
            raise ValueError("Cannot overwrite adapter weights without their config; use a new output directory")
        _save_state_dict(state, staged_weights, safe_serialization=True)
        if not os.path.exists(config_path):
            os.replace(staged_config, config_path)
        os.replace(staged_weights, weights_path)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _attach_weight_conversions_from_mro(model: torch.nn.Module) -> None:
    """Recover class-name converters after FSDP2 wraps the module class.

    ``fully_shard`` builds a subclass whose ``__name__`` no longer matches the
    registered mapping. ``model_type`` fallback is wrong for Bagel: eager and
    accelerated share ``bagel_qwen2_mot``, but only accelerated exports fused
    QKV through converters. Walk the MRO until a class-name mapping hits.
    """
    if getattr(model, "_weight_conversions", None) is not None:
        return

    from transformers.conversion_mapping import get_checkpoint_conversion_mapping

    for cls in type(model).__mro__:
        conversions = get_checkpoint_conversion_mapping(cls.__name__)
        if conversions is not None:
            model._weight_conversions = list(conversions)
            return


def _revert_model_weight_conversions_for_hf(
    model: Optional[torch.nn.Module],
    state_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    while isinstance(getattr(model, "module", None), torch.nn.Module):
        model = model.module
    if model is None or not getattr(model, "_export_hf_checkpoint_with_weight_conversions", False):
        return state_dict

    from transformers.core_model_loading import revert_weight_conversion

    _attach_weight_conversions_from_mro(model)
    return revert_weight_conversion(model, state_dict)


def _is_scale_key(key: str) -> bool:
    return key.endswith((".scale", "_scale"))


def _scale_base_key(key: str) -> str:
    if key.endswith(".scale"):
        return f"{key.removesuffix('.scale')}.weight"
    if key.endswith("_scale"):
        return key.removesuffix("_scale")
    return key


@torch.no_grad()
def get_model_save_state(
    model: torch.nn.Module,
    fqn_to_index_mapping: Optional[Dict[str, int]],
    parallel_state=None,
) -> Dict[str, torch.Tensor]:
    """Build a flat state dict suitable for HuggingFace safetensors saving.

    If the model's checkpoint tensor converter defines ``export_weights(model)``
    and enables it for HF saves (the default),
    delegates directly to it (so online RL weight export and HF checkpoint save share
    the exact same key/dtype/quantization conversion) and partitions non-DTensor
    outputs across ranks by shard index when distributed is initialized.

    Otherwise:
    1. Extracts a flat state dict via ``ModelState`` (FQNs match HF weight_map keys).
    2. Casts float32 tensors to bfloat16 on copies (original model dtypes are preserved).
    3. Filters out tied weights not present in ``fqn_to_index_mapping``.
    """
    from contextlib import nullcontext

    from veomni.checkpoint.dcp_checkpointer import (
        _QWEN4_GDN_FP32_LEGACY_MARKER,
        _QWEN4_GDN_FP32_MARKER,
        ModelState,
        _export_extra_parallel_layout_key,
    )
    from veomni.distributed.parallel_state import use_parallel_state
    from veomni.models.checkpoint import get_checkpoint_tensor_converter

    converter = get_checkpoint_tensor_converter(model) if model is not None else None
    if callable(getattr(converter, "export_weights", None)) and getattr(
        converter, "use_export_weights_for_hf_save", True
    ):
        if is_qwen4_exp_model(model) and expected_qwen4_gdn_layer_ids(qwen4_exp_model_config(model)) != set():
            raise NotImplementedError("Qwen4 converter-based online export has not been validated for FP32 GDN")
        import inspect

        effective_mapping = (
            fqn_to_index_mapping
            if fqn_to_index_mapping is not None
            else getattr(model, "_veomni_fqn_to_index_mapping", None)
        )
        if effective_mapping is not None:
            model._veomni_fqn_to_index_mapping = effective_mapping
        is_dist = dist.is_initialized()
        rank = dist.get_rank() if is_dist else 0
        world_size = dist.get_world_size() if is_dist else 1
        use_shard_owner = effective_mapping is not None and len(set(effective_mapping.values())) > 1

        def _owner_rank(key: str, tensor_idx: int) -> int:
            """Return the rank responsible for quantizing and holding ``key`` during distributed save."""
            if use_shard_owner and effective_mapping is not None and key in effective_mapping:
                return effective_mapping[key] % world_size
            return tensor_idx % world_size

        quant_tensor_idx = 0

        def _should_quantize(origin: str) -> bool:
            """Predicate passed to ``converter.export_weights`` so only the owner rank quantizes ``origin``."""
            nonlocal quant_tensor_idx
            idx = quant_tensor_idx
            quant_tensor_idx += 1
            return rank == _owner_rank(origin, idx)

        sig = inspect.signature(converter.export_weights)
        accepts_should_quantize = "should_quantize" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        save_state = {}
        ps_ctx = use_parallel_state(parallel_state) if parallel_state is not None else nullcontext()
        with ps_ctx:
            exported_iter = (
                converter.export_weights(model, should_quantize=_should_quantize)
                if (is_dist and accepts_should_quantize)
                else converter.export_weights(model)
            )
            tensor_idx = -1
            for k, v in exported_iter:
                if not _is_scale_key(k):
                    tensor_idx += 1
                if fqn_to_index_mapping is not None and k not in fqn_to_index_mapping:
                    logger.info_rank0(f"Skipping weight not in HF weight_map: {k}")
                    continue
                if is_dist and not accepts_should_quantize:
                    base_key = _scale_base_key(k)
                    owner = (
                        effective_mapping[k] % world_size
                        if (use_shard_owner and effective_mapping is not None and k in effective_mapping)
                        else _owner_rank(base_key, max(tensor_idx, 0))
                    )
                    if rank != owner:
                        continue
                save_state[k] = v.detach().cpu()
        if fqn_to_index_mapping is None:
            logger.warning_rank0(
                "fqn_to_index_mapping is None, HuggingFaceStorageWriter will save "
                "all model weights into a single safetensors file."
            )
        return save_state

    # Use flat state dict so DCP FQNs match the original HF weight_map keys
    # (e.g. "model.embed_tokens.weight" instead of "model.model.embed_tokens.weight")
    raw_state = ModelState(model, parallel_state=parallel_state).state_dict()
    save_state = {}
    for name, value in raw_state.items():
        if name in (_QWEN4_GDN_FP32_MARKER, _QWEN4_GDN_FP32_LEGACY_MARKER):
            continue
        name = _export_extra_parallel_layout_key(name)
        if name in (_QWEN4_GDN_FP32_MARKER, _QWEN4_GDN_FP32_LEGACY_MARKER):
            continue
        if name is not None:
            if name in save_state:
                raise RuntimeError(f"Multiple checkpoint tensors map to export key {name}")
            save_state[name] = value
    save_state = _revert_model_weight_conversions_for_hf(model, save_state)
    is_qwen4 = is_qwen4_exp_model(model)
    gdn_names = set()
    if is_qwen4:
        raw_model = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        validate_qwen4_gdn_pairs(save_state, getattr(raw_model, "config", None))
        gdn_names = {name for name in save_state if is_qwen4_gdn_parameter(name)}

    # Convert float32 tensors to bfloat16 on a copy of the state dict,
    # so the original model parameters remain unchanged.
    converted_state = {}
    for k, v in save_state.items():
        preserve_gdn = is_qwen4 and is_qwen4_gdn_parameter(k)
        if preserve_gdn and v.dtype != torch.float32:
            raise RuntimeError(f"Cannot export non-FP32 Qwen4 GDN parameter without explicit migration: {k}")
        if v.dtype == torch.float32 and not preserve_gdn:
            logger.info_rank0(f"Converting {k} from {v.dtype} to torch.bfloat16")
            converted_state[k] = v.to(torch.bfloat16)
        else:
            converted_state[k] = v
    save_state = converted_state

    # Remove tied weights not present in the HF weight_map
    # (e.g. lm_head.weight is tied to model.embed_tokens.weight via tie_word_embeddings)
    if fqn_to_index_mapping is not None:
        filtered_state = {}
        for k, v in save_state.items():
            if k in fqn_to_index_mapping:
                filtered_state[k] = v
            else:
                logger.info_rank0(f"Skipping weight not in HF weight_map: {k}")
        save_state = filtered_state
    else:
        logger.info_rank0(
            f"fqn_to_index_mapping is None, splitting the weights into safetensors files of up to "
            f"{_MAX_SHARD_BYTES / 1e9:.0f} GB."
        )

    if is_qwen4:
        # Filtering tied weights must never silently drop a GDN scalar or layer.
        validate_qwen4_gdn_pairs(save_state, getattr(raw_model, "config", None))
        if {name for name in save_state if is_qwen4_gdn_parameter(name)} != gdn_names:
            raise RuntimeError("HF weight_map dropped Qwen4 GDN parameters during export")

    return save_state


_MAX_SHARD_BYTES = 5_000_000_000


def _size_balanced_index_mapping(save_state: Dict[str, torch.Tensor]) -> Dict[str, int]:
    """1-based output file index per FQN, packing tensors in order into files of up to ``_MAX_SHARD_BYTES``.

    Sizes are those of the full (unsharded) tensors, or gathered across ranks when ``save_state``
    is rank-partitioned by ``converter.export_weights(model)``, so every rank derives the same mapping.
    """
    local_sizes = [(fqn, tensor.numel() * tensor.element_size()) for fqn, tensor in save_state.items()]
    ordered_sizes = local_sizes
    if dist.is_initialized():
        world_size = dist.get_world_size()
        if isinstance(world_size, int) and world_size > 1:
            gathered_sizes: List[Optional[List[tuple[str, int]]]] = [None] * world_size
            dist.all_gather_object(gathered_sizes, local_sizes)
            non_empty = [items for items in gathered_sizes if items is not None]
            if non_empty:
                first_keys = [k for k, _ in non_empty[0]]
                if all([k for k, _ in items] == first_keys for items in non_empty):
                    ordered_sizes = non_empty[0]
                else:
                    rank_groups: List[List[List[tuple[str, int]]]] = []
                    for items in non_empty:
                        groups: List[List[tuple[str, int]]] = []
                        for fqn, size in items:
                            if _is_scale_key(fqn) and groups:
                                groups[-1].append((fqn, size))
                            else:
                                groups.append([(fqn, size)])
                        rank_groups.append(groups)
                    seen_sizes: Dict[str, int] = {}
                    max_groups = max((len(groups) for groups in rank_groups), default=0)
                    for group_idx in range(max_groups):
                        for groups in rank_groups:
                            if group_idx < len(groups):
                                for fqn, size in groups[group_idx]:
                                    seen_sizes.setdefault(fqn, size)
                    ordered_sizes = list(seen_sizes.items())

    mapping, index, file_bytes = {}, 1, 0
    for fqn, size in ordered_sizes:
        if file_bytes and file_bytes + size > _MAX_SHARD_BYTES:
            index, file_bytes = index + 1, 0
        mapping[fqn] = index
        file_bytes += size
    return mapping


# Long-timeout Gloo group for slow multi-GB HDFS consolidation; keyed on WORLD so
# recreating the default process group in the same process does not reuse a dead handle.
_CONSOLIDATION_TIMEOUT = timedelta(hours=4)
_consolidation_group = None
_consolidation_group_owner = None


def _consolidation_process_group():
    global _consolidation_group, _consolidation_group_owner
    owner = dist.group.WORLD
    if _consolidation_group is None or _consolidation_group_owner is not owner:
        _consolidation_group = dist.new_group(backend="gloo", timeout=_CONSOLIDATION_TIMEOUT)
        _consolidation_group_owner = owner
    return _consolidation_group


def _ensure_safetensors_index(save_path: str, fqn_to_index_mapping: Dict[str, int]) -> None:
    """Write ``model.safetensors.index.json`` for multi-file exports if absent (torch <= 2.10)."""
    index_path = os.path.join(save_path, "model.safetensors.index.json")
    if len(set(fqn_to_index_mapping.values())) <= 1 or os.path.isfile(index_path):
        return
    from torch.distributed.checkpoint._hf_utils import _gen_file_name

    max_index = max(fqn_to_index_mapping.values())
    weight_map = {fqn: _gen_file_name(index, max_index) for fqn, index in fqn_to_index_mapping.items()}
    total_size = sum(
        os.path.getsize(path)
        for filename in set(weight_map.values())
        if os.path.isfile(path := os.path.join(save_path, filename))
    )
    with open(index_path, "w") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": weight_map}, f, indent=2)


def _consolidate_hf_safetensors(
    sharded_path: str,
    save_path: str,
    fqn_to_index_mapping: Dict[str, int],
    *,
    process_group=None,
) -> None:
    """Consolidate DCP-sharded safetensors into final HF files and ensure the index exists."""
    from torch.distributed.checkpoint._consolidate_hf_safetensors import (
        consolidate_safetensors_files,
        consolidate_safetensors_files_on_every_rank,
    )

    if dist.is_initialized() and is_torch_version_greater_than("2.10.99"):
        consolidate_safetensors_files_on_every_rank(
            input_dir=sharded_path,
            output_dir=save_path,
            fqn_to_index_mapping=fqn_to_index_mapping,
            process_group=process_group,
        )
        return

    from veomni.utils.dist_utils import raise_if_any_rank_failed

    # Single-process, or torch <= 2.10 (Ascend NPU) where the per-rank helper does not write the index.
    error = None
    try:
        if not dist.is_initialized() or dist.get_rank(group=process_group) == 0:
            consolidate_safetensors_files(
                input_dir=sharded_path,
                output_dir=save_path,
                fqn_to_index_mapping=fqn_to_index_mapping,
                num_threads=5,
            )
            _ensure_safetensors_index(save_path, fqn_to_index_mapping)
    except Exception as exc:
        error = exc
    raise_if_any_rank_failed(error, "HuggingFace export consolidation", group=process_group)


def _whole_rows(tensor: torch.Tensor) -> bool:
    """True when every shard of ``tensor`` is a run of complete dim-0 rows.

    An FSDP-wrapped table is also split along dim 1, so this holds only under
    ``extra_parallel_only``. ``_StridedShard`` subclasses ``Shard`` but its
    local rows are not contiguous.
    """
    from torch.distributed.tensor import DTensor, Replicate, Shard

    if not isinstance(tensor, DTensor):
        return True
    return all(isinstance(p, Replicate) or (type(p) is Shard and p.dim == 0) for p in tensor.placements)


def _deferred_merge_fqns(model: torch.nn.Module, save_state: Dict[str, torch.Tensor]) -> Set[str]:
    """Row-sharded ``emb`` tensors too large for one output file.

    Consolidating one means a single rank streaming the whole table into one
    file while every other rank waits. Their per-rank shards are kept instead,
    and :func:`merge_pending_hf_shards` writes them out off the training job.
    Only whole-row shards qualify: the merge appends them in row order.
    """
    from torch.distributed.tensor import Shard

    spec_info = getattr(model, "_fqn2spec_info", None) or {}
    deferred = set()
    for fqn, tensor in save_state.items():
        spec = spec_info.get(fqn)
        # A parameter the plan does not name still gets a spec, placed Replicate.
        if spec is None or spec.para_name != "emb" or spec.placement != Shard(0):
            continue
        if tensor.numel() * tensor.element_size() > _MAX_SHARD_BYTES and _whole_rows(tensor):
            deferred.add(fqn)
    return deferred


def _isolate_deferred(fqn_to_index_mapping: Dict[str, int], deferred: Set[str]) -> Dict[str, int]:
    """Give each deferred tensor a file of its own, then number the files ``1..N`` in order."""
    mapping = dict(fqn_to_index_mapping)
    next_index = max(mapping.values()) + 1
    for fqn in sorted(deferred):
        mapping[fqn] = next_index
        next_index += 1
    renumbered = {index: i for i, index in enumerate(sorted(set(mapping.values())), start=1)}
    return {fqn: renumbered[index] for fqn, index in mapping.items()}


_SHARD_FILE = re.compile(r"^shard-\d+-model-(?P<index>\d+)-of-\d+\.safetensors$")


def _consolidate_all_but_deferred(
    sharded_path: str,
    save_path: str,
    fqn_to_index_mapping: Dict[str, int],
    deferred: Dict[str, Dict],
    total_size: int,
) -> None:
    """Consolidate every output file but the deferred ones; leave those as per-rank shards.

    Ranks split the files as ``consolidate_safetensors_files_on_every_rank``
    does. Rank 0 then writes the marker naming the files still to be merged
    (with each tensor's shape and size, which the merge checks against), drops
    the other files' shards, and writes the index for the whole export.
    """
    from torch.distributed.checkpoint._consolidate_hf_safetensors import _consolidate_safetensors_files
    from torch.distributed.checkpoint._hf_utils import _gen_file_name

    distributed = dist.is_initialized()
    rank, world_size = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    num_files = max(fqn_to_index_mapping.values())
    file_of = {fqn: _gen_file_name(index, num_files) for fqn, index in fqn_to_index_mapping.items()}
    mine = {
        fqn: file_of[fqn]
        for fqn, index in fqn_to_index_mapping.items()
        if fqn not in deferred and index % world_size == rank
    }
    from veomni.utils.dist_utils import raise_if_any_rank_failed

    group = _consolidation_process_group() if distributed else None
    error = None
    try:
        if mine:
            _consolidate_safetensors_files(sharded_path, save_path, mine, num_threads=1)
    except Exception as exc:
        error = exc
    raise_if_any_rank_failed(error, "HuggingFace deferred export consolidation", group=group)

    error = None
    try:
        if rank == 0:
            # Marker first: until it exists nothing tells a loader or the merge that the
            # index names files that are not there yet.
            pending = {
                "sharded_dir": layout.HF_SHARDED_DIRNAME,
                "tensors": {fqn: {"file": file_of[fqn], **deferred[fqn]} for fqn in sorted(deferred)},
            }
            with open(os.path.join(save_path, layout.HF_PENDING_MERGE_FILENAME), "w") as f:
                json.dump(pending, f, indent=2)
            deferred_indices = {fqn_to_index_mapping[fqn] for fqn in deferred}
            for name in os.listdir(sharded_path):
                match = _SHARD_FILE.match(name)
                if match is None or int(match.group("index")) not in deferred_indices:
                    os.remove(os.path.join(sharded_path, name))
            index = {"metadata": {"total_size": total_size}, "weight_map": file_of}
            with open(os.path.join(save_path, "model.safetensors.index.json"), "w") as f:
                json.dump(index, f, indent=2)
            logger.info(
                f"Left {len(deferred)} row-sharded tensor(s) unmerged under {sharded_path}: "
                f"run `python scripts/merge_hf_export.py {save_path}` before loading this export."
            )
    except Exception as exc:
        error = exc
    raise_if_any_rank_failed(error, "HuggingFace deferred export index", group=group)


_COPY_CHUNK_BYTES = 64 << 20


def _read_safetensors_header(path: str) -> tuple[dict, int]:
    """``(header, data_start)`` of a safetensors file."""
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(length)), 8 + length


def _row_shards(sharded_path: str, fqn: str, shape: List[int], nbytes: int) -> tuple[str, List[tuple]]:
    """``(dtype, [(path, start, end), ...])`` of ``fqn``'s shards in row order, checked to tile it exactly."""
    from torch.distributed.checkpoint._hf_utils import _get_dcp_custom_metadata

    found = []
    for name in sorted(os.listdir(sharded_path)):
        path = os.path.join(sharded_path, name)
        header, data_start = _read_safetensors_header(path)
        if fqn not in header:
            continue
        entry = header[fqn]
        offsets = _get_dcp_custom_metadata(header)[fqn]["saved_offsets"]
        start, end = entry["data_offsets"]
        found.append((offsets, entry["shape"], entry["dtype"], path, data_start + start, data_start + end))
    found.sort(key=lambda shard: shard[0][0])

    dtypes = {shard[2] for shard in found}
    next_row = 0
    for offsets, shard_shape, _, path, *_ in found:
        if offsets[0] != next_row or any(offsets[1:]) or shard_shape[1:] != shape[1:]:
            raise ValueError(
                f"{fqn}: shard {path} holds rows {offsets[0]}..{offsets[0] + shard_shape[0]} of shape "
                f"{shard_shape} where rows from {next_row} of width {shape[1:]} were expected."
            )
        next_row += shard_shape[0]
    total = sum(end - start for *_, start, end in found)
    if len(dtypes) != 1 or next_row != shape[0] or total != nbytes:
        raise ValueError(
            f"{fqn}: the shards under {sharded_path} cover {next_row} of {shape[0]} rows and {total} of "
            f"{nbytes} bytes (dtypes {sorted(dtypes)}); a shard is missing or belongs to another export."
        )
    return dtypes.pop(), [(path, start, end) for *_, path, start, end in found]


def _merge_rows(sharded_path: str, output_path: str, fqn: str, shape: List[int], nbytes: int) -> None:
    """Append ``fqn``'s row shards into a one-tensor safetensors file, a chunk at a time.

    Written under a temporary name and renamed into place: an append-only mount
    may refuse to truncate the partial file an interrupted merge left behind.
    """
    dtype, shards = _row_shards(sharded_path, fqn, shape, nbytes)
    header = json.dumps({fqn: {"dtype": dtype, "shape": shape, "data_offsets": [0, nbytes]}}).encode()
    header += b" " * (-len(header) % 8)
    partial_path = output_path + ".partial"
    for stale in (partial_path, output_path):
        if os.path.exists(stale):
            os.remove(stale)
    with open(partial_path, "wb") as out:
        out.write(struct.pack("<Q", len(header)))
        out.write(header)
        for path, start, end in shards:
            with open(path, "rb") as src:
                src.seek(start)
                remaining = end - start
                while remaining:
                    chunk = src.read(min(remaining, _COPY_CHUNK_BYTES))
                    if not chunk:
                        raise OSError(f"{path} ended {remaining} bytes early.")
                    out.write(chunk)
                    remaining -= len(chunk)
    written, data_start = _read_safetensors_header(partial_path)
    if written[fqn]["shape"] != shape or os.path.getsize(partial_path) != data_start + nbytes:
        raise OSError(f"{partial_path} does not hold the {nbytes} bytes of {fqn} it was written with.")
    os.replace(partial_path, output_path)


def _export_path(save_path: str, relative: str) -> str:
    """Resolve ``relative`` strictly inside ``save_path``, refusing any escape.

    Both the pending-merge marker and the safetensors index name paths that
    offline merge deletes or overwrites. Reject empty, absolute, ``.``, ``..``,
    or symlink-escaped paths so a tampered or corrupted export directory cannot
    touch files outside ``save_path`` (or remove ``save_path`` itself).
    """
    if not isinstance(relative, str) or not relative or os.path.isabs(relative):
        raise ValueError(f"{relative!r} is not a relative path inside {save_path}.")
    root = os.path.realpath(save_path)
    resolved = os.path.realpath(os.path.join(root, relative))
    if os.path.commonpath([root, resolved]) != root or resolved == root:
        raise ValueError(f"{relative!r} resolves outside {save_path} ({resolved}).")
    return resolved


def merge_pending_hf_shards(save_path: str, num_threads: Optional[int] = None) -> None:
    """Write out deferred HF export files, then remove the pending marker and shard directory."""
    from concurrent.futures import ThreadPoolExecutor

    marker = _export_path(save_path, layout.HF_PENDING_MERGE_FILENAME)
    with open(marker) as f:
        pending = json.load(f)
    tensors = pending["tensors"]
    sharded_path = _export_path(save_path, pending["sharded_dir"])
    index_path = _export_path(save_path, "model.safetensors.index.json")
    weight_map = {}
    if os.path.exists(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
    if any(weight_map.get(fqn) != t["file"] for fqn, t in tensors.items()):
        raise ValueError(
            f"{index_path} is missing or does not name the files {marker} lists: the save stopped "
            "before writing it. Export this checkpoint again."
        )
    output_paths = {fqn: _export_path(save_path, t["file"]) for fqn, t in tensors.items()}
    if len(set(output_paths.values())) != len(output_paths):
        raise ValueError(f"{marker} maps multiple deferred tensors to the same output file.")
    for fqn, out_path in output_paths.items():
        if out_path in (marker, index_path) or os.path.commonpath([sharded_path, out_path]) == sharded_path:
            raise ValueError(f"Deferred tensor {fqn!r} targets reserved path {out_path!r} inside {save_path}.")
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=num_threads or len(tensors)) as pool:
        futures = [
            pool.submit(_merge_rows, sharded_path, output_paths[fqn], fqn, t["shape"], t["nbytes"])
            for fqn, t in tensors.items()
        ]
        for future in futures:
            future.result()
    # Remove marker before shards so a crash never leaves a marker pointing at deleted shards.
    os.remove(marker)
    shutil.rmtree(sharded_path, ignore_errors=True)
    logger.info(f"Merged {len(tensors)} deferred tensor(s) into {save_path} in {time.time() - start_time:.2f}s")


def _save_hf_safetensor_distributed(
    model: torch.nn.Module,
    save_path: str,
    fqn_to_index_mapping: Optional[Dict[str, int]],
    model_assets: Optional[Sequence],
    parallel_state=None,
):
    """Distributed HuggingFace safetensors save using HuggingFaceStorageWriter (PyTorch >= 2.9).

    All ranks must call this function.
    """
    from torch.distributed.checkpoint import HuggingFaceStorageWriter

    from veomni.checkpoint.dcp_checkpointer import _reject_unproven_extra_parallel_optimizer

    # Apply DCP consolidation patch just-in-time for HDFS FUSE compatibility
    # and non-floating tensor dtypes. Torch 2.12 still needs this: upstream keeps
    # r+b output opens and torch.finfo-based dtype sizing.
    from veomni.checkpoint.dcp_consolidation import apply_dcp_consolidation_patch
    from veomni.utils.dist_utils import raise_if_any_rank_failed

    apply_dcp_consolidation_patch()

    _reject_unproven_extra_parallel_optimizer({"model": model}, parallel_state)
    save_state, error = None, None
    try:
        save_state = get_model_save_state(model, fqn_to_index_mapping, parallel_state=parallel_state)
    except BaseException as exc:
        error = exc
    raise_if_any_rank_failed(error, "preparing distributed HF checkpoint")

    # Filter fqn_to_index_mapping to only include keys that exist in save_state.
    # This is necessary when training excludes certain modules (e.g., MTP) but the original
    # fqn_to_index_mapping parsed from model.safetensors.index.json still contains those weights.
    # Without this filtering, HuggingFaceStorageWriter's consolidation phase would create invalid
    # metadata entries (with default values like empty shape and 0 dtype_size) for non-existent
    # weights, resulting in corrupted safetensors output.
    if fqn_to_index_mapping is not None:
        original_mapping_size = len(fqn_to_index_mapping)
        if dist.is_initialized():
            gathered_keys = [None] * dist.get_world_size()
            dist.all_gather_object(gathered_keys, list(save_state.keys()))
            global_keys = {k for rank_keys in gathered_keys if rank_keys is not None for k in rank_keys}
        else:
            global_keys = set(save_state.keys())
        fqn_to_index_mapping = {k: v for k, v in fqn_to_index_mapping.items() if k in global_keys}
        if len(fqn_to_index_mapping) < original_mapping_size:
            logger.info_rank0(
                f"Filtered fqn_to_index_mapping from {original_mapping_size} to {len(fqn_to_index_mapping)} keys "
                f"to match actual model weights"
            )
    else:
        fqn_to_index_mapping = _size_balanced_index_mapping(save_state)

    from veomni.checkpoint.row_crop import RowCropSavePlanner, checkpoint_row_counts
    from veomni.utils.dist_utils import raise_if_any_rank_failed

    row_counts = None
    error = None
    try:
        row_counts = checkpoint_row_counts(model)
    except Exception as exc:
        error = exc
    raise_if_any_rank_failed(error, "HuggingFace export metadata preflight")

    def _saved_shape_and_nbytes(fqn: str, tensor: torch.Tensor) -> tuple[List[int], int]:
        shape = list(tensor.shape)
        counts = row_counts.get(fqn)
        if counts is not None and shape:
            logical_rows, _padded_rows = counts
            row_elems = tensor.numel() // shape[0]
            shape[0] = logical_rows
            return shape, logical_rows * row_elems * tensor.element_size()
        return shape, tensor.numel() * tensor.element_size()

    error = None
    try:
        deferred = {}
        for fqn in _deferred_merge_fqns(model, save_state):
            shape, nbytes = _saved_shape_and_nbytes(fqn, save_state[fqn])
            deferred[fqn] = {"shape": shape, "nbytes": nbytes}
    except Exception as exc:
        error = exc
    raise_if_any_rank_failed(error, "HuggingFace export deferred metadata preflight")
    if dist.is_initialized() and dist.get_world_size() > 1:
        # ``save_state`` is rank-partitioned when a converter hands each key to one
        # rank, so the owner may be the only one that can see the tensor. Every rank
        # still has to agree on which tensors are deferred: it decides the file
        # mapping *and* which consolidation branch runs, and a mismatch would make
        # the ranks write different file sets.
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, deferred)
        deferred = {fqn: descriptor for part in gathered if part for fqn, descriptor in part.items()}
    if deferred:
        fqn_to_index_mapping = _isolate_deferred(fqn_to_index_mapping, set(deferred))
        # Per-FQN sizes, then the largest claim per FQN across ranks. Summing per
        # rank would overcount: an ordinary `ModelState` tensor has its **global**
        # shape on every rank, so four ranks would record four copies of it. The
        # max is also what makes this work for rank-partitioned output, where only
        # the owner holds a given FQN at all.
        error = None
        try:
            local_sizes = {fqn: _saved_shape_and_nbytes(fqn, tensor)[1] for fqn, tensor in save_state.items()}
        except Exception as exc:
            error = exc
        raise_if_any_rank_failed(error, "HuggingFace export deferred size preflight")
        if dist.is_initialized() and dist.get_world_size() > 1:
            gathered_sizes = [None] * dist.get_world_size()
            dist.all_gather_object(gathered_sizes, local_sizes)
            merged_sizes: Dict[str, int] = {}
            for part in gathered_sizes:
                for fqn, size in (part or {}).items():
                    merged_sizes[fqn] = max(merged_sizes.get(fqn, 0), size)
            local_sizes = merged_sizes
        total_size = sum(local_sizes.values())

    sharded_path = os.path.join(save_path, layout.HF_SHARDED_DIRNAME)
    storage_writer = None
    error = None
    try:
        storage_writer = HuggingFaceStorageWriter(
            path=sharded_path,
            save_distributed=True,
            fqn_to_index_mapping=fqn_to_index_mapping,
            enable_consolidation=False,
        )
    except Exception as exc:
        error = exc
    raise_if_any_rank_failed(error, "HuggingFace export writer preflight")

    logger.info_rank0("Starting distributed HuggingFace safetensors save...")
    if dist.is_initialized():
        dist.barrier()
    start_time = time.time()
    dcp.save(
        state_dict=save_state,
        storage_writer=storage_writer,
        planner=RowCropSavePlanner(row_counts) if row_counts else None,
    )
    del save_state  # Free copied tensors (e.g. fp32->bf16) to reduce peak memory
    if dist.is_initialized():
        dist.barrier()
    if deferred:
        _consolidate_all_but_deferred(sharded_path, save_path, fqn_to_index_mapping, deferred, total_size)
    else:
        group = _consolidation_process_group() if dist.is_initialized() else None
        _consolidate_hf_safetensors(sharded_path, save_path, fqn_to_index_mapping, process_group=group)
    # Rank 0 returns from the consolidation gather only after every rank has written its files.
    if not deferred and (not dist.is_initialized() or dist.get_rank() == 0):
        shutil.rmtree(sharded_path, ignore_errors=True)
    gc.collect()
    helper.empty_cache()
    elapsed_time = time.time() - start_time
    logger.info_rank0(f"Distributed HuggingFace safetensors save took {elapsed_time:.2f}s")
    # Save model assets (config, tokenizer, etc.) on rank 0
    error = None
    try:
        if model_assets and (not dist.is_initialized() or dist.get_rank() == 0):
            save_model_assets(save_path, model_assets)
    except Exception as exc:
        error = exc
    raise_if_any_rank_failed(error, "HuggingFace export model assets")

    logger.info_rank0(f"HuggingFace checkpoint saved at {save_path} successfully!")


def _save_hf_safetensor_legacy(
    save_checkpoint_path: str,
    save_hf_safetensor_path: str,
    model_assets: Optional[Sequence],
    ckpt_manager: str,
    output_dir: Optional[str],
    model: Optional[torch.nn.Module] = None,
    rows_by_name=None,
):
    """Legacy HuggingFace safetensors save via checkpoint conversion (rank-0 only)."""
    model_state_dict = ckpt_to_state_dict(
        save_checkpoint_path=save_checkpoint_path,
        ckpt_manager=ckpt_manager,
        output_dir=output_dir,
    )
    from veomni.checkpoint.row_crop import checkpoint_row_counts, crop_dense_state_dict

    if rows_by_name is None and model is not None:
        rows_by_name = checkpoint_row_counts(model)
    model_state_dict = crop_dense_state_dict(model_state_dict, rows_by_name or {})
    qwen4_model = is_qwen4_exp_model(model)
    if qwen4_model:
        validate_qwen4_gdn_pairs(model_state_dict, qwen4_exp_model_config(model))
    qwen4_gdn_fp32 = qwen4_model and expected_qwen4_gdn_layer_ids(qwen4_exp_model_config(model)) != set()
    if ckpt_manager == "dcp" and save_checkpoint_path and os.path.isdir(save_checkpoint_path):
        from torch.distributed.checkpoint import FileSystemReader

        from veomni.checkpoint.dcp_checkpointer import (
            _QWEN4_GDN_FP32_LEGACY_MARKER,
            _QWEN4_GDN_FP32_MARKER,
            read_qwen4_gdn_manifest,
        )

        metadata = FileSystemReader(save_checkpoint_path).read_metadata().state_dict_metadata
        if (
            f"model.{_QWEN4_GDN_FP32_LEGACY_MARKER}" in metadata
            and f"model.{_QWEN4_GDN_FP32_MARKER}" not in metadata
            and not (qwen4_gdn_fp32 or has_qwen4_exp_assets(model_assets))
        ):
            raise RuntimeError("Legacy Qwen4 GDN marker needs the Qwen4 model or model assets for export")

        manifest = read_qwen4_gdn_manifest(save_checkpoint_path)
        if manifest is not None:
            actual = {name for name in model_state_dict if is_qwen4_gdn_parameter(name)}
            if actual != manifest:
                raise RuntimeError("Qwen4 GDN checkpoint inventory does not match model tensors")
            qwen4_gdn_fp32 = True
    if qwen4_gdn_fp32:
        validate_qwen4_gdn_pairs(model_state_dict, qwen4_exp_model_config(model))
    model_state_dict = _revert_model_weight_conversions_for_hf(model, model_state_dict)
    save_model_weights(
        save_hf_safetensor_path,
        model_state_dict,
        model_assets=model_assets,
        qwen4_gdn_fp32=qwen4_gdn_fp32,
        legacy_fuse_fallback=True,
    )
    logger.info_rank0(f"HuggingFace checkpoint saved at {save_hf_safetensor_path} successfully!")


def should_use_distributed_hf_safetensor_save(ckpt_manager: Optional[str]) -> bool:
    """Return whether ``save_hf_safetensor`` routes through the distributed writer and converter export.

    Disable the distributed ``HuggingFaceStorageWriter`` path on NPU. Under
    HSDP replicate ranks independently cast fp32->bf16 on-device and write
    per-rank safetensors files. When the casts are not bit-exact (~1 ULP on
    Ascend 910B) the consolidation step bakes in whichever rank's data it
    reads last, causing an intermittent mismatch against the fp32 DCP
    checkpoint. Route through the legacy rank-0 path until the underlying
    fp32->bf16 determinism issue is resolved in the NPU stack.
    """
    return is_torch_version_greater_than("2.9") and ckpt_manager == "dcp" and not IS_NPU_AVAILABLE


def save_hf_safetensor(
    save_hf_safetensor_path: Optional[str] = None,
    ckpt_manager: Optional[str] = None,
    model_assets: Optional[Sequence] = None,
    # Legacy only
    save_checkpoint_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    is_rank_0: bool = False,
    # Live model for distributed export and legacy checkpoint row metadata
    model: Optional[torch.nn.Module] = None,
    fqn_to_index_mapping: Optional[Dict[str, int]] = None,
    parallel_state=None,
):
    """Save model weights in HuggingFace safetensors format.

    This function is self-contained w.r.t. synchronization: it calls ``synchronize()`` at
    entry to flush pending device operations before reading tensor data. When
    distributed is initialized, all ranks must call this function. The legacy
    path coordinates the rank-0 export result on the default world group before
    returning, even when a per-module parallel state is provided.

    Supports two modes:
    - Distributed mode (PyTorch >= 2.9, ckpt_manager="dcp", non-NPU): Uses HuggingFaceStorageWriter
      for efficient distributed save directly from the live FSDP model. Must be called on all ranks.
    - Legacy mode, including NPU: Loads from checkpoint and converts to safetensors on rank 0.

    Args:
        save_hf_safetensor_path: Output path for saved HuggingFace safetensors.
        ckpt_manager: Checkpoint manager type. Used for routing and passed to legacy
            ``ckpt_to_state_dict``. On NPU, "dcp" also uses the legacy path.
        model_assets: Model assets (e.g., config, tokenizer) to save alongside weights.

        save_checkpoint_path: [Legacy only] Path to the distributed checkpoint for conversion.
        output_dir: [Legacy only] Output directory passed to ``ckpt_to_state_dict``.
        is_rank_0: [Legacy only] Whether the current process is global rank 0.
            Only rank 0 reads, converts and writes the checkpoint in legacy mode.
            When distributed is initialized, all ranks must call this function
            to participate in the failure-coordination collective.
            Set to true on the global rank 0 whenever the legacy path is selected.
        model: Live model for distributed export and row-count metadata in legacy export.
            Without a model, legacy conversion skips row cropping. Older padded
            checkpoints require model metadata to export logical rows.
        fqn_to_index_mapping: [Distributed only] Maps FQNs to safetensors file indices
            for multi-file output.
    """
    from veomni.checkpoint.dcp_checkpointer import DistributedCheckpointer
    from veomni.checkpoint.row_crop import checkpoint_row_counts

    use_distributed = should_use_distributed_hf_safetensor_save(ckpt_manager)

    # Ensure all GPU operations are complete before reading tensor data for saving
    synchronize()

    # Wait for any pending async DCP save before HF safetensor save
    if ckpt_manager == "dcp":
        DistributedCheckpointer.wait_for_pending_save()

    if use_distributed:
        from veomni.models.checkpoint import resolve_fqn_to_index_mapping_for_save

        fqn_to_index_mapping = resolve_fqn_to_index_mapping_for_save(model, fqn_to_index_mapping)
        _save_hf_safetensor_distributed(
            model, save_hf_safetensor_path, fqn_to_index_mapping, model_assets, parallel_state=parallel_state
        )
    else:
        # A rank-0 export error must reach every participant before any rank
        # proceeds. A plain barrier would strand peers when validation fails.
        from veomni.utils.dist_utils import raise_if_any_rank_failed

        error = None
        try:
            if is_rank_0:
                _save_hf_safetensor_legacy(
                    save_checkpoint_path,
                    save_hf_safetensor_path,
                    model_assets,
                    ckpt_manager,
                    output_dir,
                    model=model,
                    rows_by_name=checkpoint_row_counts(model),
                )
        except BaseException as exc:
            error = exc
        group = dist.group.WORLD if dist.is_initialized() else None
        raise_if_any_rank_failed(error, "rank-0 HuggingFace export", group=group)
        return

    # Ensure all ranks finish saving before anyone proceeds
    if dist.is_initialized():
        dist.barrier()


@torch.no_grad()
def save_lora_adapter_with_dcp(
    model: torch.nn.Module,
    save_path: str,
    adapter_name: str = "default",
    dcp_subdir: str = ".lora_dcp_tmp",
    parallel_state=None,
) -> None:
    """Save LoRA adapter with DCP parallel write and rank-0 consolidation.

    All ranks must call this function. It performs:
    1. Extract LoRA-only state from the live model.
    2. Save with ``dcp.save`` in parallel to a temporary DCP directory.
    3. Consolidate on rank 0 into ``adapter_model.safetensors`` and ``adapter_config.json``.

    The consolidated adapter is written as **safetensors** (not a pickled ``.bin``)
    so a per-rank ExtraParallel-slice reader (``load_model_weights_ep_sharded`` under
    ``is_peft_model``) can stream only each rank's expert rows of an *independent*
    MoE-LoRA adapter instead of every rank reading the whole gathered ``[E, ...]``
    tensor. ``load_adapter_state_dict`` already prefers ``adapter_model.safetensors``.
    """
    from torch.distributed.tensor import Shard

    from veomni.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
    from veomni.lora import is_veomni_lora_model
    from veomni.lora.state_dict import get_lora_state_dict, validate_lora_export_covers_trainable

    from .dist_utils import raise_if_any_rank_failed

    if not is_veomni_lora_model(model):
        raise TypeError(
            f"save_lora_adapter_with_dcp expects a VeOmniLoraModel, got {type(model).__name__}. "
            "LoRA is served exclusively by the native veomni.lora stack."
        )

    from ..checkpoint.dcp_checkpointer import (
        _extra_parallel_layout_key,
        _ExtraParallelSavePlanner,
        _needs_extra_parallel_layout_marker,
        _validate_extra_parallel_tensor_v2,
    )

    fqn2spec_info = getattr(model, "_fqn2spec_info", None)
    lora_state, error = None, None
    try:
        lora_state = get_lora_state_dict(model, adapter_name=adapter_name, config=model.get_lora_config())
        validate_lora_export_covers_trainable(model, lora_state)
        if _needs_extra_parallel_layout_marker(fqn2spec_info):
            _extra_parallel_layout_key(fqn2spec_info)
    except BaseException as exc:
        error = exc
    raise_if_any_rank_failed(error, "checking LoRA ExtraParallel layout")

    synchronize()
    if dist.is_initialized():
        dist.barrier()

    os.makedirs(save_path, exist_ok=True)
    dcp_save_path = os.path.join(save_path, dcp_subdir)
    error = None
    try:
        qwen4_model = is_qwen4_exp_model(model)
        for name, value in lora_state.items():
            if qwen4_model and is_qwen4_gdn_parameter(name):
                if value.dtype != torch.float32:
                    raise RuntimeError(f"Qwen4 LoRA GDN parameter {name} must be FP32, got {value.dtype}")
            elif value.dtype == torch.float32:
                lora_state[name] = value.to(torch.bfloat16)
        for name, value in lora_state.items():
            spec = (fqn2spec_info or {}).get(name)
            if spec is None and name.endswith(".weight"):
                spec = (fqn2spec_info or {}).get(f"{name[: -len('.weight')]}.{adapter_name}.weight")
            if (
                spec is not None
                and getattr(spec, "checkpoint_layout_v2", False)
                and isinstance(spec.placement, Shard)
                and getattr(spec, "persistent_fsdp_shard_dim", None) is None
            ):
                mesh = spec.para_fsdp_mesh
                _validate_extra_parallel_tensor_v2(
                    value,
                    mesh,
                    mesh[mesh.mesh_dim_names[:-1]],
                    spec.placement.dim,
                    spec.fsdp_shard_dim,
                    spec.global_shape,
                )
    except BaseException as exc:
        error = exc
    raise_if_any_rank_failed(error, "checking LoRA ExtraParallel runtime tensors")
    os.makedirs(dcp_save_path, exist_ok=True)

    # Restore the EP shard dim before DCP sees the LoRA tensors. After
    # ``ParallelPlan.apply`` the EP-sharded params are stored as plain
    # local tensors (then wrapped by FSDP only along the FSDP mesh), so
    # ``get_peft_model_state_dict`` returns FSDP-only DTensors whose
    # data is the EP-local chunk. DCP would happily save these as-is
    # and ``ckpt_to_state_dict`` would consolidate only across FSDP,
    # leaving each rank's per-expert LoRA at ``[E_local, ...]`` instead
    # of the global ``[E, ...]``. Re-wrap every Shard()-placed tensor
    # as a 2-D (FSDP+EP) DTensor so DCP gathers both dimensions.
    # Mirrors what ``ModelState.get_state_dict_with_extra_parallel_dim_preprocess``
    # does for the regular checkpoint path.
    if fqn2spec_info is not None:
        from torch.distributed._tensor import Shard as _ShardPlacement

        from ..checkpoint.dcp_checkpointer import restore_extra_parallel_dim, restore_extra_parallel_dim_v2

        # ``get_peft_model_state_dict`` strips the adapter name from keys
        # (``...gate_proj.lora_A.default.weight`` -> ``...gate_proj.lora_A.weight``)
        # while ``_fqn2spec_info`` is built from ``model.named_parameters()``
        # and keeps the adapter name. Re-insert it (matching the save's
        # ``adapter_name``) when looking up the spec, otherwise no LoRA
        # tensor matches and the EP gather is silently skipped.
        for name in list(lora_state):
            spec = fqn2spec_info.get(name)
            if spec is None and name.endswith(".weight"):
                spec_key = f"{name[: -len('.weight')]}.{adapter_name}.weight"
                spec = fqn2spec_info.get(spec_key)
            if (
                spec is not None
                and isinstance(spec.placement, _ShardPlacement)
                and spec.para_fsdp_mesh is not None
                and getattr(spec, "persistent_fsdp_shard_dim", None) is None
            ):
                if getattr(spec, "checkpoint_layout_v2", False):
                    lora_state[name] = restore_extra_parallel_dim_v2(
                        lora_state[name],
                        spec.para_fsdp_mesh,
                        spec.para_fsdp_mesh[spec.para_fsdp_mesh.mesh_dim_names[:-1]],
                        ep_shard_dim=spec.placement.dim,
                        fsdp_shard_dim=spec.fsdp_shard_dim,
                        global_shape=spec.global_shape,
                    )
                else:
                    lora_state[name] = restore_extra_parallel_dim(
                        lora_state[name],
                        spec.para_fsdp_mesh,
                        spec.para_fsdp_mesh[f"{spec.para_name}_fsdp"],
                        ep_shard_dim=spec.placement.dim,
                        fsdp_shard_dim=spec.fsdp_shard_dim,
                        extra_parallel_only=getattr(parallel_state, "extra_parallel_only", False),
                    )

    # ckpt_to_state_dict's DCP conversion path only recognizes keys starting with "model.".
    # Prefix LoRA keys temporarily for DCP save so consolidation can reuse existing conversion logic.
    dcp_lora_state = {k if k.startswith("model.") else f"model.{k}": v for k, v in lora_state.items()}

    storage_writer = dcp.FileSystemWriter(
        dcp_save_path,
        thread_count=16,
        single_file_per_rank=True,
        sync_files=False,
    )
    planner, error = None, None
    try:
        single_process = (
            dist.get_world_size() == 1 if dist.is_initialized() else os.environ.get("WORLD_SIZE", "1") == "1"
        )
        planner = _ExtraParallelSavePlanner(
            parallel_state=(
                parallel_state
                if parallel_state is not None
                else get_parallel_state()
                if is_parallel_state_initialized() or single_process
                else None
            ),
            source_model=model,
            adapter_name=adapter_name,
        )
    except BaseException as exc:
        error = exc
    raise_if_any_rank_failed(error, "preparing the LoRA checkpoint save planner")
    dcp.save(
        state_dict=dcp_lora_state,
        storage_writer=storage_writer,
        planner=planner,
    )

    if dist.is_initialized():
        dist.barrier()

    is_rank_0 = not dist.is_initialized() or dist.get_rank() == 0
    error = None
    try:
        if is_rank_0:
            consolidated_state = ckpt_to_state_dict(
                save_checkpoint_path=dcp_save_path,
                ckpt_manager="dcp",
            )
            # safetensors needs contiguous, non-aliased tensors; consolidation returns
            # fresh tensors but ``.contiguous()`` is a cheap no-op when already so.
            consolidated_state = {k: v.contiguous() for k, v in consolidated_state.items()}
            # VeOmniLoraModel writes a single PEFT-loadable adapter_config.json
            # (MoE metadata, if any, lives in its ``veomni_lora`` block -- no
            # separate sidecar).
            _publish_lora_adapter(consolidated_state, model.get_lora_config(), save_path)

            shutil.rmtree(dcp_save_path, ignore_errors=True)
            logger.info_rank0(f"LoRA adapter saved at {save_path} successfully!")
    except BaseException as exc:
        error = exc
    group = dist.group.WORLD if dist.is_initialized() else None
    raise_if_any_rank_failed(error, "rank-0 LoRA adapter export", group=group)

    gc.collect()
    helper.empty_cache()
