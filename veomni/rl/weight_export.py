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

"""Unified HuggingFace weight streaming export for RL inference engines (e.g. vLLM, SGLang)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor, Shard

from ..distributed.parallel_state import get_parallel_state
from ..utils import logging


logger = logging.get_logger(__name__)

# Optional weight-converter callback signature:
#   converter(name: str, tensor: torch.Tensor) -> list[tuple[str, torch.Tensor]]
WeightConverter = Callable[[str, torch.Tensor], list[tuple[str, torch.Tensor]]]


def _unwrap_model(model: nn.Module) -> nn.Module:
    while hasattr(model, "module") and isinstance(model.module, nn.Module):
        model = model.module
    return model


def _default_hf_converter(name: str, tensor: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
    return [(name, tensor)]


def _to_full_tensor(
    param: torch.Tensor,
    *,
    ep_group: dist.ProcessGroup | None = None,
    ep_size: int = 1,
    spec_info: object | None = None,
    target_dtype: torch.dtype | None = None,
    target_device: torch.device | str | None = None,
    keep_on_rank: bool = True,
) -> torch.Tensor | None:
    """Materialize a DTensor (or plain Tensor) onto a dense full tensor.

    Handles standard FSDP2 1D DTensors, 2D (EP x EP-FSDP) DTensors, non-persistent
    ExtraParallel parameters sharded across ``spec_info.para_mesh`` outside FSDP2,
    and CPU-offloaded DTensors whose device mesh uses an NCCL GPU backend.

    When ``keep_on_rank=False``, all distributed collectives still execute in
    lockstep across ranks to avoid NCCL deadlocks, while skipping host copies
    and concatenation on non-owning ranks.
    """
    del ep_group, ep_size
    was_2d_dtensor = isinstance(param, DTensor) and param.device_mesh.ndim >= 2
    needs_ep_gather = (
        not was_2d_dtensor
        and spec_info is not None
        and getattr(spec_info, "persistent_fsdp_shard_dim", None) is None
        and isinstance(getattr(spec_info, "placement", None), Shard)
        and getattr(spec_info, "para_mesh", None) is not None
        and spec_info.para_mesh.size() > 1
    )
    want_cpu = target_device is not None and str(target_device) == "cpu"

    if isinstance(param, DTensor):
        local = getattr(param, "_local_tensor", None)
        if local is not None and local.device.type == "cpu" and torch.cuda.is_available():
            gpu_local = local.to(device=torch.cuda.current_device(), non_blocking=False)
            gpu_dtensor = DTensor.from_local(
                gpu_local,
                device_mesh=param.device_mesh,
                placements=param.placements,
                shape=param.shape,
                stride=param.stride(),
            )
            full = gpu_dtensor.full_tensor()
            del gpu_dtensor, gpu_local
        else:
            full = param.full_tensor()
    else:
        full = param

    if not needs_ep_gather and not keep_on_rank:
        del full
        return None

    # Cast on GPU before EP all_gather / CPU offload to halve comm and host RAM traffic.
    if target_dtype is not None and full.is_floating_point() and full.dtype != target_dtype:
        full = full.to(dtype=target_dtype)

    if needs_ep_gather:
        para_mesh = spec_info.para_mesh
        para_group = para_mesh.get_group()
        para_size = para_mesh.size()
        shard_dim = spec_info.placement.dim
        if full.device.type == "cpu" and torch.cuda.is_available():
            local_t = full.to(device=torch.cuda.current_device(), non_blocking=False).contiguous()
        else:
            local_t = full.contiguous()
        del full
        gathered = [torch.empty_like(local_t) for _ in range(para_size)]
        dist.all_gather(gathered, local_t, group=para_group)
        del local_t
        if not keep_on_rank:
            del gathered
            return None
        if want_cpu and gathered[0].device.type != "cpu":
            full = torch.cat([g.cpu() for g in gathered], dim=shard_dim)
        else:
            full = torch.cat(gathered, dim=shard_dim)
        del gathered
        return full

    if want_cpu and full.device.type != "cpu":
        full = full.cpu()
    return full


def _maybe_cast_and_move(
    tensor: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    if dtype is not None and tensor.dtype != dtype:
        tensor = tensor.to(dtype=dtype)
    if device is not None and tensor.device != torch.device(device):
        tensor = tensor.to(device=device)
    return tensor


def _resolve_model_converter(model: nn.Module, converter: WeightConverter | None = None) -> WeightConverter:
    if converter is not None:
        return converter
    raw = _unwrap_model(model)
    fn = getattr(raw, "convert_rl_weight_to_hf", None)
    if callable(fn):
        return fn
    # Also support VeOmni's model-level HF weight converter hook if present.
    create_conv = getattr(raw, "create_weight_converter", None)
    if callable(create_conv):
        conv_obj = create_conv()
        if hasattr(conv_obj, "convert_single_tensor"):
            return conv_obj.convert_single_tensor
    return _default_hf_converter


def export_hf_weights(
    model: nn.Module,
    *,
    dtype: torch.dtype | None = torch.bfloat16,
    device: torch.device | str | None = None,
    converter: WeightConverter | None = None,
    include_buffers: bool = False,
    split_fused_gate_up: bool = False,
    skip_predicate: Callable[[str, nn.Parameter], bool] | None = None,
    shard_rank: int | None = None,
    shard_world_size: int | None = None,
    keep_only_rank: int | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Stream full HuggingFace-named ``(name, tensor)`` pairs from a VeOmni model.

    Properties:
    - Streams parameter-by-parameter so peak memory stays bounded by a single
      parameter (no full-model ``state_dict()`` copy).
    - Works seamlessly with FSDP2 DTensors, EP+FSDP 2D DTensors, plain tensors,
      and ``CPUOffloadPolicy`` (where DTensor ``full_tensor()`` already handles
      CPU-backed shards without mutating offload policies).
    - Preserves isolated MTP auxiliary parameters (which remain attached to
      ``model`` as plain tensors) so downstream inference engines receive the
      complete checkpoint weight set.
    - When ``split_fused_gate_up=True``, splits fused ``gate_up_proj`` tensors
      along dim -2 into ``gate_proj`` and ``up_proj`` when not already handled
      by a custom converter.
    - Optional ``skip_predicate(clean_name, param)`` skips static/oversized
      parameters (e.g., frozen Over-Encoded Embeddings handled via ``skip_keys``).
    """
    conv = _resolve_model_converter(model, converter)
    ps = get_parallel_state()
    ep_group = ps.ep_group if ps.ep_enabled else None
    ep_size = ps.ep_size if ps.ep_enabled else 1
    fqn2spec_info = (
        getattr(model, "_fqn2spec_info", None) or getattr(_unwrap_model(model), "_fqn2spec_info", None) or {}
    )
    my_rank = dist.get_rank() if dist.is_initialized() else 0

    with torch.no_grad():
        param_idx = 0
        for name, param in model.named_parameters():
            clean_name = name.replace("_fsdp_wrapped_module.", "").replace("_orig_mod.", "")
            if skip_predicate is not None and skip_predicate(clean_name, param):
                continue
            is_owner = True
            if keep_only_rank is not None:
                is_owner = my_rank == keep_only_rank
            elif shard_rank is not None and shard_world_size is not None:
                is_owner = (param_idx % shard_world_size) == shard_rank
            param_idx += 1

            spec_info = fqn2spec_info.get(clean_name) or fqn2spec_info.get(name)
            full = _to_full_tensor(
                param.detach(),
                ep_group=ep_group,
                ep_size=ep_size,
                spec_info=spec_info,
                target_dtype=dtype,
                target_device=device,
                keep_on_rank=is_owner,
            )
            if full is None:
                continue
            converted = conv(clean_name, full)
            for out_name, out_tensor in converted:
                if split_fused_gate_up and out_name.endswith("gate_up_proj.weight") and out_tensor.ndim >= 2:
                    gate, up = torch.chunk(out_tensor, 2, dim=-2)
                    prefix = out_name[: -len("gate_up_proj.weight")]
                    yield (
                        f"{prefix}gate_proj.weight",
                        _maybe_cast_and_move(gate.contiguous(), dtype=dtype, device=device),
                    )
                    yield (
                        f"{prefix}up_proj.weight",
                        _maybe_cast_and_move(up.contiguous(), dtype=dtype, device=device),
                    )
                else:
                    yield out_name, _maybe_cast_and_move(out_tensor, dtype=dtype, device=device)
            del full

        if include_buffers:
            for name, buf in model.named_buffers():
                if buf is None:
                    continue
                is_owner = True
                if keep_only_rank is not None:
                    is_owner = my_rank == keep_only_rank
                elif shard_rank is not None and shard_world_size is not None:
                    is_owner = (param_idx % shard_world_size) == shard_rank
                param_idx += 1
                clean_name = name.replace("_fsdp_wrapped_module.", "").replace("_orig_mod.", "")
                full = _to_full_tensor(
                    buf.detach(),
                    ep_group=ep_group,
                    ep_size=ep_size,
                    target_device=device,
                    keep_on_rank=is_owner,
                )
                if full is None:
                    continue
                for out_name, out_tensor in conv(clean_name, full):
                    yield out_name, _maybe_cast_and_move(out_tensor, dtype=None, device=device)
                del full


def export_hf_weight_shards(
    model: nn.Module,
    *,
    dtype: torch.dtype | None = torch.bfloat16,
    device: torch.device | str | None = None,
    converter: WeightConverter | None = None,
    shard_rank: int | None = None,
    shard_world_size: int | None = None,
    split_fused_gate_up: bool = False,
    skip_predicate: Callable[[str, nn.Parameter], bool] | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield a deterministic disjoint shard of HF weights for multi-rank filesystem export.

    All ranks participate in collective ``full_tensor()`` materialization in
    identical parameter order (avoiding NCCL deadlocks), while only the owning
    rank ``param_idx % shard_world_size == shard_rank`` copies to CPU and yields
    the converted tensor to disk or distributed storage.
    """
    if shard_world_size is None:
        shard_world_size = dist.get_world_size() if dist.is_initialized() else 1
    if shard_rank is None:
        shard_rank = dist.get_rank() if dist.is_initialized() else 0

    yield from export_hf_weights(
        model,
        dtype=dtype,
        device=device,
        converter=converter,
        split_fused_gate_up=split_fused_gate_up,
        skip_predicate=skip_predicate,
        shard_rank=shard_rank,
        shard_world_size=shard_world_size,
    )


def _drop_page_cache(path: str) -> None:
    """Best-effort hint to drop OS page cache for large written shard files."""
    import os

    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def save_hf_weights_safetensors(
    model: nn.Module,
    output_dir: str,
    *,
    dtype: torch.dtype | None = torch.bfloat16,
    converter: WeightConverter | None = None,
    split_fused_gate_up: bool = False,
    rank0_only: bool = True,
    skip_predicate: Callable[[str, nn.Parameter], bool] | None = None,
    max_shard_size_gb: float = 4.0,
) -> str | None:
    """Export HF weights to a safetensors checkpoint directory (for filesystem weight sync).

    Compatible with filesystem-based rollout engines and standard vLLM/SGLang reloads.
    """
    import json
    import os

    from safetensors.torch import save_file

    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    os.makedirs(output_dir, exist_ok=True)
    if rank0_only:
        tensors: dict[str, torch.Tensor] = {}
        for name, tensor in export_hf_weights(
            model,
            dtype=dtype,
            device="cpu",
            converter=converter,
            split_fused_gate_up=split_fused_gate_up,
            skip_predicate=skip_predicate,
            keep_only_rank=0,
        ):
            if rank == 0:
                tensors[name] = tensor.contiguous()
        if rank == 0:
            shard_path = os.path.join(output_dir, "model.safetensors")
            save_file(tensors, shard_path)
            _drop_page_cache(shard_path)
            return shard_path
        return None

    # Decouple collective full_tensor() gathers from disk/FUSE writes so no rank
    # stalls the collective loop while flushing a shard.
    from concurrent.futures import ThreadPoolExecutor

    max_shard_bytes = int(max_shard_size_gb * (1024**3)) if max_shard_size_gb > 0 else 0
    chunks: list[dict[str, torch.Tensor]] = []
    cur_chunk: dict[str, torch.Tensor] = {}
    cur_bytes = 0

    for name, tensor in export_hf_weight_shards(
        model,
        dtype=dtype,
        device="cpu",
        converter=converter,
        shard_rank=rank,
        shard_world_size=world_size,
        split_fused_gate_up=split_fused_gate_up,
        skip_predicate=skip_predicate,
    ):
        t = tensor.contiguous()
        t_bytes = t.numel() * t.element_size()
        if max_shard_bytes > 0 and cur_chunk and (cur_bytes + t_bytes) > max_shard_bytes:
            chunks.append(cur_chunk)
            cur_chunk = {}
            cur_bytes = 0
        cur_chunk[name] = t
        cur_bytes += t_bytes
    if cur_chunk:
        chunks.append(cur_chunk)

    local_index: dict[str, str] = {}
    write_tasks: list[tuple[str, dict[str, torch.Tensor]]] = []
    if not chunks:
        shard_name = f"model-{rank + 1:05d}-of-{world_size:05d}.safetensors"
        write_tasks.append((os.path.join(output_dir, shard_name), {}))
    elif len(chunks) == 1:
        shard_name = f"model-{rank + 1:05d}-of-{world_size:05d}.safetensors"
        for k in chunks[0]:
            local_index[k] = shard_name
        write_tasks.append((os.path.join(output_dir, shard_name), chunks[0]))
    else:
        for idx, chunk in enumerate(chunks):
            shard_name = f"model-r{rank:02d}-{idx:04d}.safetensors"
            for k in chunk:
                local_index[k] = shard_name
            write_tasks.append((os.path.join(output_dir, shard_name), chunk))

    def _write_shard(item: tuple[str, dict[str, torch.Tensor]]) -> None:
        shard_path, shard_tensors = item
        save_file(shard_tensors, shard_path)
        _drop_page_cache(shard_path)

    if len(write_tasks) == 1:
        _write_shard(write_tasks[0])
    else:
        with ThreadPoolExecutor(max_workers=min(4, len(write_tasks))) as pool:
            list(pool.map(_write_shard, write_tasks))
    last_shard_path = write_tasks[-1][0]
    chunks.clear()
    write_tasks.clear()

    if dist.is_initialized():
        all_indices: list[dict[str, str]] = [None] * world_size  # type: ignore[list-item]
        dist.all_gather_object(all_indices, local_index)
    else:
        all_indices = [local_index]

    if rank == 0:
        weight_map: dict[str, str] = {}
        for idx_map in all_indices:
            weight_map.update(idx_map)
        index_path = os.path.join(output_dir, "model.safetensors.index.json")
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=2, sort_keys=True)
        return index_path
    return last_shard_path
