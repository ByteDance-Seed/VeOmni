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

"""Empty-init, load, and save helpers for models checkpoints.

Public entry points cover meta-device construction, safetensors / bin load,
ExtraParallel slice streaming, rank-0 broadcast, and sharded save.
"""

import errno
import gc
import itertools
import json
import math
import os
import re
import shutil
import stat
import tempfile
import time
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial, wraps
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Generator,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch


try:
    from hdfs_io import copy  # for internal use only
except ImportError:
    from veomni.utils.hdfs_io import copy
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
from torch import distributed as dist
from torch import nn
from torch.distributed._tensor import DTensor, Shard
from tqdm import tqdm
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME, WEIGHTS_INDEX_NAME, WEIGHTS_NAME
from transformers.utils.hub import cached_file, get_checkpoint_shard_files

from veomni.distributed.parallel_state import get_parallel_state
from veomni.models.checkpoint.convert import (
    checkpoint_converter_dim0_rowwise_companion,
    checkpoint_converter_fused_expert_target,
    checkpoint_converter_is_dim0_zero_pad,
    checkpoint_converter_record_skip_without_loading,
    checkpoint_converter_should_skip_without_loading,
    checkpoint_converter_supports_expert_streaming,
    get_checkpoint_tensor_converter,
    maybe_convert_checkpoint_tensor,
)
from veomni.models.qwen4_gdn_precision import (
    has_qwen4_exp_assets,
    is_qwen4_exp_config,
    is_qwen4_gdn_parameter,
    preserve_qwen4_gdn_fp32,
    qwen4_bf16_hf_source_allowed,
    qwen4_gdn_bf16_source_policy,
    validate_qwen4_gdn_pairs,
)
from veomni.utils import logging
from veomni.utils.device import get_device_type, synchronize
from veomni.utils.helper import empty_cache, get_cache_dir, get_dtype_size
from veomni.utils.import_utils import is_diffusers_available


if TYPE_CHECKING:
    from transformers import GenerationConfig, PretrainedConfig, PreTrainedModel, PreTrainedTokenizer, ProcessorMixin

    from veomni.distributed.parallel_plan import ParallelPlan
    from veomni.models.checkpoint.convert import CheckpointTensorConverter

    ModelAssets = Union[GenerationConfig, PretrainedConfig, PreTrainedTokenizer, ProcessorMixin]


logger = logging.get_logger(__name__)


_FLOAT8_DTYPES = tuple(
    dtype
    for dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e4m3fnuz", None),
        getattr(torch, "float8_e5m2", None),
        getattr(torch, "float8_e5m2fnuz", None),
        getattr(torch, "float8_e8m0fnu", None),
    )
    if dtype is not None
)


def _requires_byte_broadcast(dtype: "torch.dtype") -> bool:
    return dtype in _FLOAT8_DTYPES


def _num_storage_bytes(shape: Tuple[int, ...], dtype: "torch.dtype") -> int:
    if dtype in _FLOAT8_DTYPES or dtype == torch.bool:
        return math.prod(shape)
    elem_size = torch.finfo(dtype).bits // 8 if dtype.is_floating_point else torch.iinfo(dtype).bits // 8
    return math.prod(shape) * elem_size


def _view_as_bytes(tensor: "torch.Tensor") -> "torch.Tensor":
    return tensor.contiguous().view(torch.uint8).reshape(-1)


def _view_from_bytes(tensor: "torch.Tensor", dtype: "torch.dtype", shape: Tuple[int, ...]) -> "torch.Tensor":
    return tensor.view(dtype).reshape(shape)


def _is_all_zero_tensor(tensor: "torch.Tensor") -> bool:
    if tensor.is_meta:
        return False
    try:
        return bool(torch.count_nonzero(tensor).item() == 0)
    except NotImplementedError:
        return False


@contextmanager
def init_empty_weights():
    """
    A context manager under which models are initialized with all parameters on the meta device.

    Borrowed from: https://github.com/huggingface/accelerate/blob/v1.0.0rc1/src/accelerate/big_modeling.py#L57
    """
    old_register_parameter = nn.Module.register_parameter

    def register_empty_parameter(module: "nn.Module", name: str, param: "nn.Parameter"):
        old_register_parameter(module, name, param)
        if param is not None:
            param_cls = type(module._parameters[name])
            kwargs = module._parameters[name].__dict__
            kwargs["requires_grad"] = param.requires_grad
            # When we have a case of tensor2 = tensor1, it would call the set_attr
            # of param, which in turn would call the register_parameter API.
            # In this case, the new param is already on meta-device, since it was moved
            # previously when it was initialized. Hence, when resetting, you can
            # directly assign that tensor instead of re-init. If you re-init you would
            # lose the relationship.
            module._parameters[name] = (
                param
                if param.device == torch.device("meta")
                else param_cls(module._parameters[name].to("meta"), **kwargs)
            )

    try:
        nn.Module.register_parameter = register_empty_parameter
        yield
    finally:
        nn.Module.register_parameter = old_register_parameter


def _hf_read_cache_advice_enabled():
    value = os.getenv("VEOMNI_HF_DROP_READ_CACHE", "0")
    if value not in ("0", "1"):
        # This is a best-effort memory hint, and individual loaders can run on
        # only a subset of ranks. A local error here can strand peers in a model
        # broadcast, so disable the hint rather than diverge on a typo.
        logger.warning("VEOMNI_HF_DROP_READ_CACHE must be 0 or 1; disabling read-cache advice")
        return False
    return value == "1"


def _release_hf_read_cache(paths):
    """Optionally advise the OS that completed checkpoint reads can be evicted.

    This is a hint only: it neither changes the files nor prevents future
    reads. Each reader advises after it has finished loading so a slower rank
    can still reread a page and release it when its own load completes.
    """
    enabled = _hf_read_cache_advice_enabled()
    result = {"enabled": enabled, "attempted": 0, "succeeded": 0, "failed": 0}
    if not enabled:
        return result
    paths = {os.fspath(path) for path in paths}
    if not callable(getattr(os, "posix_fadvise", None)) or not hasattr(os, "POSIX_FADV_DONTNEED"):
        logger.warning("HF read cache advice is unavailable on this platform")
        result["failed"] = len(paths)
        return result

    for path in sorted(paths):
        result["attempted"] += 1
        fd = None
        error = None
        try:
            # Opening read-only also permits ordinary Hugging Face cache
            # symlinks; fadvise never writes to the source checkpoint.
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError("checkpoint shard is not a regular file")
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError as exc:
            error = exc
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError as exc:
                    # A failed close must not be retried: the fd number may
                    # already have been released and reused by another thread.
                    error = error or exc
        if error is None:
            result["succeeded"] += 1
        else:
            result["failed"] += 1
            if result["failed"] == 1:
                logger.warning("HF read cache advice failed; checkpoint data remains intact: %s", error)
    logger.info_rank0("HF read cache advice: %s", result)
    return result


_RESOLVED_BASE_CHECKPOINT_PATHS = ContextVar("veomni_resolved_base_checkpoint_paths", default=None)


def _capture_hf_checkpoint_paths(mode):
    """Capture the exact paths returned by a loader's first base resolver."""

    def decorate(resolver):
        @wraps(resolver)
        def wrapped(*args, **kwargs):
            resolved = resolver(*args, **kwargs)
            capture = _RESOLVED_BASE_CHECKPOINT_PATHS.get()
            if capture is not None and capture["mode"] == mode and capture["paths"] is None:
                if mode == "ep":
                    capture["paths"] = tuple(resolved[1].values())
                else:
                    capture["paths"] = tuple(iterator.filepath for iterator in resolved)
            return resolved

        return wrapped

    return decorate


def _advise_after_hf_load(mode):
    """Apply optional read-cache advice only after the loader's frame exits."""

    def decorate(loader):
        @wraps(loader)
        def wrapped(model, weights_path, *args, **kwargs):
            if not _hf_read_cache_advice_enabled():
                return loader(model, weights_path, *args, **kwargs)
            distributed = dist.is_available() and dist.is_initialized()
            capture = {"mode": "ep" if mode == "ep" else "standard", "paths": None}
            token = _RESOLVED_BASE_CHECKPOINT_PATHS.set(capture)
            try:
                result = loader(model, weights_path, *args, **kwargs)
            finally:
                _RESOLVED_BASE_CHECKPOINT_PATHS.reset(token)
            # The non-distributed broadcast path delegates to the decorated
            # ordinary loader, which already performs the advice.
            if mode == "broadcast" and not distributed:
                return result
            if mode == "broadcast" and dist.get_rank() != 0:
                return result
            try:
                # Source tensor/slice references in the loader frame must be
                # gone before DONTNEED can evict their mmap-backed pages.
                gc.collect()
                if capture["paths"] is None:
                    logger.warning("No resolved HF base shards were recorded for cache advice")
                    return result
                _release_hf_read_cache(capture["paths"])
            except Exception as error:
                # Advice is optional and must not turn a completed load into a
                # rank-local failure that strands distributed peers.
                logger.warning("Unable to release completed HF read cache: %s", error)
            return result

        return wrapped

    return decorate


@dataclass
class StateDictIterator:
    filepath: str
    # Keys for which this returns True are passed over without reading their tensor.
    skip_key: Optional[Callable[[str], bool]] = None

    def __iter__(self) -> Generator[Tuple[str, "torch.Tensor"], None, None]:
        skip_key = self.skip_key
        if self.filepath.endswith(".safetensors"):
            with safe_open(self.filepath, framework="pt", device="cpu") as f:
                for key in f.keys():
                    if skip_key is not None and skip_key(key):
                        continue
                    yield key, f.get_tensor(key)

        else:
            state_dict = torch.load(self.filepath, map_location="cpu", weights_only=True, mmap=True)
            for key in state_dict.keys():
                if skip_key is not None and skip_key(key):
                    continue
                yield key, state_dict[key]


@dataclass
class BroadcastMetadata:
    done: bool
    name: Optional[str]
    shape: Optional["torch.Size"]
    dtype: Optional["torch.dtype"]
    error: Optional[tuple[str, str]] = None


def _rank0_error_payload(exc: BaseException) -> tuple[str, str]:
    """Serialize a rank-0 exception so peers can raise the same failure."""
    return type(exc).__name__, str(exc)


def _raise_rank0_error(error: tuple[str, str]) -> None:
    """Re-raise a rank-0 failure on every rank."""
    name, message = error
    if name == "ValueError":
        raise ValueError(message)
    if name == "RuntimeError":
        raise RuntimeError(message)
    if name == "NotImplementedError":
        raise NotImplementedError(message)
    if name == "FileNotFoundError":
        raise FileNotFoundError(message)
    raise RuntimeError(f"{name}: {message}")


def _load_state_dict(
    weights_path: str, skip_key: Optional[Callable[[str], bool]] = None, **kwargs
) -> List["StateDictIterator"]:
    """
    Loads (sharded) state dict in transformers' format.
    """
    iterators = _resolve_state_dict_iterators(weights_path, **kwargs)
    for iterator in iterators:
        iterator.skip_key = skip_key
    return iterators


def _skip_without_loading_fn(
    model: "nn.Module", converter: Optional["CheckpointTensorConverter"]
) -> Optional[Callable[[str], bool]]:
    """Checkpoint keys the converter discards by name, recorded as skipped and never read."""
    if converter is None or not callable(getattr(converter, "should_skip_without_loading", None)):
        return None

    def skip_key(raw_key: str) -> bool:
        key = _convert_weight_key(raw_key, model)
        if not checkpoint_converter_should_skip_without_loading(converter, key):
            return False
        checkpoint_converter_record_skip_without_loading(converter, key)
        return True

    return skip_key


def _refuse_unmerged_export(weights_path: str) -> None:
    from ...checkpoint.layout import HF_PENDING_MERGE_FILENAME

    if os.path.isfile(os.path.join(weights_path, HF_PENDING_MERGE_FILENAME)):
        raise RuntimeError(
            f"{weights_path} is an HF export whose row-sharded tables are still split by rank "
            f"(see {HF_PENDING_MERGE_FILENAME}). Run `python scripts/merge_hf_export.py {weights_path}` first."
        )


@_capture_hf_checkpoint_paths("standard")
def _resolve_state_dict_iterators(weights_path: str, **kwargs) -> List["StateDictIterator"]:
    _refuse_unmerged_export(weights_path)
    cache_kwargs = {"_raise_exceptions_for_missing_entries": False, **kwargs}
    resolved_weight_file = cached_file(weights_path, SAFE_WEIGHTS_NAME, **cache_kwargs)
    if resolved_weight_file:
        return [StateDictIterator(resolved_weight_file)]

    resolved_weight_file = cached_file(weights_path, SAFE_WEIGHTS_INDEX_NAME, **cache_kwargs)
    if resolved_weight_file:
        shard_files, _ = get_checkpoint_shard_files(weights_path, resolved_weight_file, **kwargs)
        return [StateDictIterator(shard_file) for shard_file in shard_files]

    resolved_weight_file = cached_file(weights_path, WEIGHTS_NAME, **cache_kwargs)
    if resolved_weight_file:
        return [StateDictIterator(resolved_weight_file)]

    resolved_weight_file = cached_file(weights_path, WEIGHTS_INDEX_NAME, **cache_kwargs)
    if resolved_weight_file:
        shard_files, _ = get_checkpoint_shard_files(weights_path, resolved_weight_file, **kwargs)
        return [StateDictIterator(shard_file) for shard_file in shard_files]

    if is_diffusers_available():
        from diffusers.utils import SAFE_WEIGHTS_INDEX_NAME as DIFFUSERS_SAFE_WEIGHTS_INDEX_NAME
        from diffusers.utils import SAFETENSORS_WEIGHTS_NAME as DIFFUSERS_SAFETENSORS_WEIGHTS_NAME

        resolved_weight_file = cached_file(weights_path, DIFFUSERS_SAFETENSORS_WEIGHTS_NAME, **cache_kwargs)
        if resolved_weight_file:
            return [StateDictIterator(resolved_weight_file)]

        resolved_weight_file = cached_file(weights_path, DIFFUSERS_SAFE_WEIGHTS_INDEX_NAME, **cache_kwargs)
        if resolved_weight_file:
            shard_files, _ = get_checkpoint_shard_files(weights_path, resolved_weight_file, **kwargs)
            return [StateDictIterator(shard_file) for shard_file in shard_files]

    raise ValueError(f"Cannot find checkpoint files in {weights_path}.")


def _find_submodule(module: "nn.Module", name: str) -> Tuple["nn.Module", str]:
    """
    Finds the leaf module according to the name.
    """
    pieces = name.split(".")
    for piece in pieces[:-1]:
        if not hasattr(module, piece):
            raise ValueError(f"Cannot find {piece} in {module}.")

        module = getattr(module, piece)

    return module, pieces[-1]


def _dispatch_parameter(
    module: "nn.Module",
    name: str,
    tensor: "torch.Tensor",
    dtensor_factory: Optional[Callable[["torch.Tensor", Any, Any], "torch.Tensor"]] = None,
    parallel_plan: Optional["ParallelPlan"] = None,
    dtensor_to_cpu: bool = False,
    tensor_is_local_dtensor_shard: bool = False,
) -> None:
    """
    Assigns parameter to an empty model.

    NOTE: FSDP module must use in-place operators.
    """
    full_param_name = name
    strict_gdn = is_qwen4_exp_config(getattr(module, "config", None)) and is_qwen4_gdn_parameter(name)
    module, local_name = _find_submodule(module, name)
    # Keep the FSDP parameter and its local storage intact. A legacy .data
    # alias can fail when native CPU offload pins a DTensor's local shard.
    orig_tensor = module._parameters[local_name]
    if strict_gdn:
        if tensor.dtype == torch.bfloat16 and orig_tensor.dtype == torch.float32 and qwen4_bf16_hf_source_allowed():
            logger.warning_once(
                "Loading BF16 Qwen4 GDN source values as FP32 by explicit opt-in. "
                "The BF16 values are represented exactly; any precision lost before loading is not recoverable."
            )
            tensor = tensor.float()
        if tensor.dtype != torch.float32 or orig_tensor.dtype != torch.float32:
            hint = ""
            if (
                tensor.dtype == torch.bfloat16
                and orig_tensor.dtype == torch.float32
                and dist.is_initialized()
                and os.environ.get("VEOMNI_QWEN4_ALLOW_BF16_GDN_SOURCE") == "1"
            ):
                hint = " Distributed BF16 source opt-in requires a coordinated FSDP2 or rank-0 broadcast load."
            raise RuntimeError(
                f"Qwen4 GDN {full_param_name} requires FP32 source and target; "
                f"got source={tensor.dtype}, target={orig_tensor.dtype}.{hint}"
            )
        if not tensor_is_local_dtensor_shard and tuple(tensor.shape) != tuple(orig_tensor.shape):
            raise RuntimeError(f"Qwen4 GDN {full_param_name} source and target shapes differ")

    # Handle parameter slicing according to parallel_plan, now only ExtraParallel-aware
    if parallel_plan is not None:
        tensor = parallel_plan.shard_tensor(tensor, full_param_name, orig_tensor.shape)

    if isinstance(orig_tensor, DTensor):
        if tensor_is_local_dtensor_shard:
            local_target = orig_tensor.to_local()
            tensor = tensor.to(device=local_target.device, dtype=local_target.dtype)
            if tuple(tensor.shape) != tuple(local_target.shape):
                raise RuntimeError(
                    f"Local DTensor shard shape mismatch for {full_param_name}: "
                    f"loaded {tuple(tensor.shape)}, expected {tuple(local_target.shape)}."
                )
            sharded_tensor = DTensor.from_local(
                tensor,
                device_mesh=orig_tensor.device_mesh,
                placements=orig_tensor.placements,
                run_check=False,
                shape=orig_tensor.shape,
                stride=orig_tensor.stride(),
            )
        elif dtensor_factory is None:
            raise ValueError("dtensor parameter requires a dtensor_factory.")
        else:
            device_mesh = orig_tensor.device_mesh
            placements = orig_tensor.placements
            sharded_tensor = dtensor_factory(tensor.to(dtype=orig_tensor.dtype), device_mesh, placements)
        if dtensor_to_cpu:
            sharded_tensor = sharded_tensor.to("cpu")
        module._parameters[local_name].data.copy_(sharded_tensor)
    else:  # not dtensor
        tensor = tensor.to(orig_tensor)
        if tuple(tensor.shape) != tuple(orig_tensor.shape):
            raise RuntimeError(
                f"Shape mismatch for {full_param_name}: loaded {tuple(tensor.shape)}, expected {tuple(orig_tensor.shape)}."
            )
        module._parameters[local_name].data.copy_(tensor)


def _dispatch_buffer(
    module: "nn.Module",
    name: str,
    buffer: "torch.Tensor",
    dtensor_factory: Optional[Callable[["torch.Tensor", Any, Any], "torch.Tensor"]] = None,
    dtensor_to_cpu: bool = False,
) -> None:
    """
    Assigns buffer to an empty model.
    """
    module, name = _find_submodule(module, name)
    orig_tensor = module._buffers[name]

    if hasattr(orig_tensor, "device_mesh"):  # dtensor buffer
        if dtensor_factory is None:
            raise ValueError("dtensor buffer requires a dtensor_factory.")

        device_mesh = orig_tensor.device_mesh
        placements = orig_tensor.placements
        sharded_buffer = dtensor_factory(buffer.to(dtype=orig_tensor.dtype), device_mesh, placements)
        if dtensor_to_cpu:
            sharded_buffer = sharded_buffer.to("cpu")
        module._buffers[name] = sharded_buffer
    else:
        module._buffers[name].copy_(buffer.to(device=orig_tensor.device, dtype=orig_tensor.dtype))


def _get_communication_device(init_device: Literal["cpu", "cuda", "npu", "mlu", "xpu"]) -> torch.device:
    if init_device == "cpu":
        return torch.device(get_device_type())
    return torch.device(init_device)


def _init_parameter(
    module: "nn.Module",
    name: str,
    parameter_names_left: Optional[set[str]] = None,
) -> None:
    """
    Initializes parameter in model.
    """
    pieces = name.split(".")
    if any(p.startswith("lora_") for p in pieces):
        from veomni.lora.weight_loading import init_lora_parameter

        init_lora_parameter(module, name, parameter_names_left=parameter_names_left)
        return
    init_func = None
    for piece in pieces[:-1]:
        if not hasattr(module, piece):
            raise ValueError(f"Cannot find {piece} in {module}.")

        if hasattr(module, "_init_weights"):
            init_func = module._init_weights

        module = getattr(module, piece)

    if init_func is None:
        raise ValueError(f"Cannot retrieve `_init_weights` function in the parents of {module}.")

    module.apply(init_func)


def _convert_weight_key(key: str, model: "PreTrainedModel") -> str:
    """
    Convert a single state dict key using the model's checkpoint conversion mapping.

    For example, in the InternVL, we have _checkpoint_conversion_mapping = {"^model": "language_model"}

    This is to adapt to the big breaking change introduced in HF transformers 4.52:
    https://github.com/huggingface/transformers/pull/38385
    """
    if not hasattr(model, "_checkpoint_conversion_mapping"):
        return key

    for pattern, replacement in model._checkpoint_conversion_mapping.items():
        replacement = replacement.lstrip("^")  # strip off un-needed chars and patterns
        replacement = re.sub(r"\(.*\)", "", replacement)
        converted_key, n_replace = re.subn(pattern, replacement, key)
        # Early exit of the loop
        if n_replace > 0:
            return converted_key

    return key


def rename_checkpoint_keys(
    keys: Mapping[str, int] | Iterable[str],
    model: Optional["nn.Module"],
) -> dict[str, int] | list[str]:
    """Apply ``model._checkpoint_conversion_mapping`` to many keys at once.

    Load and export must agree on key spelling. Load goes through
    :func:`_convert_weight_key`; export builds an ``fqn_to_index_mapping`` that is
    filtered against the live ``state_dict`` afterwards, so a stale source key is
    silently dropped rather than reported. Routing both through the same mapping
    keeps the two directions from drifting.

    Accepts either a ``{key: shard_index}`` mapping or a plain key iterable and
    returns the same shape.
    """
    if model is None:
        return dict(keys) if isinstance(keys, Mapping) else list(keys)
    if isinstance(keys, Mapping):
        return {_convert_weight_key(key, model): index for key, index in keys.items()}
    return [_convert_weight_key(key, model) for key in keys]


def _param_larger_than(shape: Tuple[int, ...], dtype: torch.dtype, max_load_broadcast_size: float = 20.0) -> bool:
    """
    Check if a parameter is large enough to be sharded.
    """
    param_size = _num_storage_bytes(tuple(shape), dtype)
    return param_size >= max_load_broadcast_size * (1024**3)


@torch.no_grad()
@_advise_after_hf_load("standard")
def load_model_weights(
    model: Union["nn.Module", "PreTrainedModel"],
    weights_path: str,
    init_device: Literal["cpu", "cuda", "npu", "mlu", "xpu"] = "cuda",
    dtensor_factory: Optional[Callable[["torch.Tensor", Any, Any], "torch.Tensor"]] = None,
    **kwargs,
) -> None:
    """
    Loads pre-trained model states in transformers' format.
    """
    buffer_dict = {name: buffer.clone() for name, buffer in model.named_buffers()}
    parameter_names_to_load = {name for name, _ in model.named_parameters()}
    # Preserve ParallelPlan spec_info across meta -> device materialization.
    from veomni.distributed.torch_parallelize import to_empty_preserving_spec_info

    to_empty_preserving_spec_info(model, init_device)
    dtensor_to_cpu = init_device == "cpu"

    # Get parallel plan if available -- via the runtime helper which
    # detects PEFT and prepends ``base_model.model.`` to every plan
    # pattern so EP-aware ``parallel_plan.shard_tensor`` matches the
    # full PEFT-namespaced ``full_param_name`` it'll see below.
    parallel_plan = None
    if hasattr(model, "get_parallel_plan"):
        from veomni.distributed.parallel_plan import get_runtime_parallel_plan

        parallel_plan = get_runtime_parallel_plan(model)

    # Remap bare base-model checkpoint keys to their live (PEFT-wrapped) FQNs.
    # Applied AFTER ``maybe_convert_checkpoint_tensor`` so converter-produced merged
    # keys (e.g. Qwen3-MoE per-expert -> fused ``...experts.gate_up_proj``) also flow
    # through the ``base_layer.weight`` rename. No-op when not PEFT.
    is_peft_model = kwargs.get("is_peft_model", False)
    adapter_path = kwargs.get("adapter_path", None)
    from veomni.lora.weight_loading import make_peft_key_mapper

    _apply_peft_override = make_peft_key_mapper(model, is_peft_model)

    converter = get_checkpoint_tensor_converter(model)
    if converter is None and is_peft_model:
        converter = get_checkpoint_tensor_converter(model.get_base_model())
    if converter is not None and hasattr(converter, "set_source_path"):
        converter.set_source_path(weights_path)
    state_dict_iterators = _load_state_dict(weights_path, skip_key=_skip_without_loading_fn(model, converter))
    dispatched_names: set[str] = set()

    def _dispatch_kv(name: str, tensor: "torch.Tensor") -> None:
        if name in dispatched_names:
            raise ValueError(f"Duplicate checkpoint key maps to '{name}'.")
        dispatched_names.add(name)
        if name in buffer_dict.keys():  # persistent buffers
            buffer_dict[name] = tensor.clone()
        elif name in parameter_names_to_load:
            parameter_names_to_load.remove(name)
            _dispatch_parameter(model, name, tensor, dtensor_factory, parallel_plan, dtensor_to_cpu)
        else:
            logger.info_rank0(f"Unexpected key in state dict: {name}.")

    for state_dict_iterator in tqdm(
        state_dict_iterators, desc="Loading checkpoint shards", disable=int(os.getenv("LOCAL_RANK", "-1")) > 0
    ):
        for name, tensor in state_dict_iterator:
            name = _convert_weight_key(name, model)
            _validate_full_tensor_shape(converter, name, tensor)
            converted = maybe_convert_checkpoint_tensor(name, tensor, converter)
            if converted is None:
                continue
            _dispatch_kv(_apply_peft_override(converted.name), converted.tensor)

        del state_dict_iterator
        empty_cache()

    if converter is not None:
        for result in converter.finalize():
            _dispatch_kv(_apply_peft_override(result.name), result.tensor)

    if is_peft_model and adapter_path:
        # Load LoRA adapter weights when an adapter_path is provided; otherwise
        # they are initialised in post_process_after_weight_loading. The native
        # VeOmniLoraModel reads the PEFT-format file without importing peft.
        from veomni.lora.weight_loading import load_lora_weights

        load_lora_weights(
            model,
            adapter_path,
            init_device,
            dtensor_factory,
            parameter_names_to_load=parameter_names_to_load,
            # EP-aware slicing: ``LoraIndependentExperts`` LoRA tensors are shrunk
            # from ``[E, ...]`` to ``[E_local, ...]`` inside ``_dispatch_parameter``
            # before the DTensor copy, or the propagation asserts on shape mismatch.
            parallel_plan=parallel_plan,
        )

    post_process_after_weight_loading(
        model, buffer_dict, parameter_names_to_load, dtensor_factory, dtensor_to_cpu=dtensor_to_cpu
    )

    fqn_to_index_mapping = kwargs.get("fqn_to_index_mapping")
    if fqn_to_index_mapping is not None:
        from veomni.models.checkpoint.convert import prepare_fqn_to_index_mapping_for_model

        prepare_fqn_to_index_mapping_for_model(model, fqn_to_index_mapping)


@_capture_hf_checkpoint_paths("ep")
def _resolve_safetensors_shards(weights_path: str, **kwargs) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Resolve a (sharded) safetensors checkpoint for per-key streaming reads.

    Returns ``(key_to_file, file_to_path)`` where ``key_to_file`` maps each
    checkpoint tensor name to its shard **basename** and ``file_to_path`` maps
    that basename to the resolved local file path. Handles both the sharded
    (``model.safetensors.index.json`` + ``model-0000x-of-0000y.safetensors``)
    and single-file (``model.safetensors``) layouts.
    """
    _refuse_unmerged_export(weights_path)
    cache_kwargs = {"_raise_exceptions_for_missing_entries": False, **kwargs}
    resolved_index = cached_file(weights_path, SAFE_WEIGHTS_INDEX_NAME, **cache_kwargs)
    if resolved_index:
        with open(resolved_index) as fh:
            weight_map = json.load(fh)["weight_map"]  # key -> shard basename
        shard_files, _ = get_checkpoint_shard_files(weights_path, resolved_index, **kwargs)
        file_to_path = {os.path.basename(p): p for p in shard_files}
        return weight_map, file_to_path

    resolved_file = cached_file(weights_path, SAFE_WEIGHTS_NAME, **cache_kwargs)
    if resolved_file:
        base = os.path.basename(resolved_file)
        with safe_open(resolved_file, framework="pt", device="cpu") as fh:
            keys = list(fh.keys())
        return dict.fromkeys(keys, base), {base: resolved_file}

    raise ValueError(f"extra_parallel_stream_load: no safetensors checkpoint found under {weights_path}.")


def _ep_dim0_slice_meta(parallel_state: Any, shard_group: str, target0: int) -> Tuple[int, int, int]:
    """Return ``(para_size, para_rank, expected_full0)`` for a dim-0 EP shard."""
    para_size = (
        parallel_state.extra_parallel_sizes[shard_group] if parallel_state.extra_parallel_enabled(shard_group) else 1
    )
    para_rank = (
        parallel_state.extra_parallel_rank(shard_group) if parallel_state.extra_parallel_enabled(shard_group) else 0
    )
    return para_size, para_rank, target0 * para_size


def _companion_row_transform(
    converter: "CheckpointTensorConverter", name: str, companion_path: str, companion_raw_name: str
) -> Callable[["torch.Tensor", int, int], "torch.Tensor"]:
    """A ``row_transform`` that reads the same rows of ``name``'s row-wise companion."""

    def row_transform(rows: "torch.Tensor", start: int, end: int) -> "torch.Tensor":
        with safe_open(companion_path, framework="pt", device="cpu") as companion_file:
            companion_rows = companion_file.get_slice(companion_raw_name)[start:end]
        return converter.convert_rows(name, rows, companion_rows)

    return row_transform


def _validate_full_tensor_shape(
    converter: Optional["CheckpointTensorConverter"], name: str, tensor: "torch.Tensor"
) -> None:
    """Run a converter's optional whole-tensor validation before dispatch."""
    validate = getattr(converter, "validate_full_tensor", None)
    if callable(validate):
        validate(name, tensor)


def _refuse_unconverted_tensor(converter: Optional["CheckpointTensorConverter"], name: str, tensor: "torch.Tensor"):
    """A tensor the converter claims by content (e.g. a quantized weight) must not load raw."""
    can_handle_tensor = getattr(converter, "can_handle_tensor", None)
    if callable(can_handle_tensor) and can_handle_tensor(name, tensor):
        raise NotImplementedError(
            f"extra_parallel_stream_load: converter {type(converter).__name__} needs the whole-tensor "
            f"conversion for '{name}' ({tensor.dtype}); disable model.extra_parallel_stream_load."
        )


def _read_ep_dim0_slice(
    sl: Any,
    *,
    name: str,
    target0: int,
    para_rank: int,
    expected_full0: int,
    zero_pad: bool = False,
    min_dim0: Optional[int] = None,
    strict_mismatch_message: Optional[str] = None,
    row_transform: Optional[Callable[["torch.Tensor", int, int], "torch.Tensor"]] = None,
) -> "torch.Tensor":
    """Read this rank's dim-0 EP slice from a safetensors ``get_slice`` handle.

    Shared by the base-checkpoint and PEFT-adapter ep_sharded loaders so the
    group lookup / expected-full-dim validation / slice bounds stay in one place.

    * ``zero_pad=False`` (strict, default): checkpoint dim0 must equal
      ``expected_full0``; used for independent MoE-LoRA adapters.
    * ``zero_pad=True``: allow ``real0 < expected_full0`` and zero-fill the
      trailing rows (dim-0 zero-pad converters on the base path).
    * ``row_transform(rows, start, end)`` is applied to the real rows read,
      ``[start, end)`` in checkpoint row numbers, before any zero fill.
    """
    real0 = sl.get_shape()[0]
    if real0 > expected_full0:
        raise RuntimeError(f"{name}: checkpoint dim0={real0} exceeds model dim0={expected_full0}.")
    if min_dim0 is not None and real0 < min_dim0:
        raise RuntimeError(f"{name}: checkpoint dim0={real0} is below required logical dim0={min_dim0}.")
    if not zero_pad and real0 != expected_full0:
        if strict_mismatch_message is not None:
            raise RuntimeError(strict_mismatch_message)
        raise RuntimeError(
            f"{name}: checkpoint dim0={real0} != model dim0={expected_full0} "
            f"(no dim-0 zero-pad converter for this key)."
        )
    start = para_rank * target0
    end = start + target0
    if not zero_pad:
        tensor = sl[start:end]
        return row_transform(tensor, start, end) if row_transform is not None else tensor
    # Clamp both ends to real0 so a rank lying entirely in the zero-pad region
    # (start >= real0) reads an in-bounds empty slice (sl[real0:real0]) instead of
    # relying on out-of-bounds ``get_slice`` semantics, which vary by safetensors
    # version. Missing tail rows are zero-filled.
    read_start = min(start, real0)
    read_end = min(end, real0)
    tensor = sl[read_start:read_end]
    if row_transform is not None:
        tensor = row_transform(tensor, read_start, read_end)
    if tensor.shape[0] < target0:
        pad = torch.zeros((target0 - tensor.shape[0], *tuple(tensor.shape[1:])), dtype=tensor.dtype)
        tensor = torch.cat([tensor, pad], dim=0)
    return tensor


def _read_persistent_extra_parallel_slice(
    sl: Any,
    *,
    name: str,
    parameter: DTensor,
    zero_pad_dim0: bool,
    min_dim0: Optional[int] = None,
) -> "torch.Tensor":
    """Read one persistent ExtraParallel DTensor rectangle from safetensors.

    Unlike ordinary ExtraParallel+FSDP parameters, the model parameter already
    carries every shard placement. The loader must therefore slice once for
    each ``Shard`` placement and wrap the result as an already-local DTensor
    shard instead of feeding it through ``distribute_tensor`` again.
    """
    if parameter.device_mesh.ndim != 2 or parameter.ndim != 2:
        raise NotImplementedError(
            f"Persistent ExtraParallel streaming currently supports 2D tensors on 2D meshes; "
            f"got tensor ndim={parameter.ndim}, mesh ndim={parameter.device_mesh.ndim} for {name}."
        )

    placements = parameter.placements
    shard_dims = [placement.dim for placement in placements if isinstance(placement, Shard)]
    if len(shard_dims) != 2 or len(set(shard_dims)) != 2:
        raise NotImplementedError(
            f"Persistent ExtraParallel streaming requires two distinct Shard placements for {name}; got {placements}."
        )

    real_shape = tuple(sl.get_shape())
    global_shape = tuple(parameter.shape)
    local_shape = tuple(parameter.to_local().shape)
    if len(real_shape) != len(global_shape):
        raise RuntimeError(f"{name}: checkpoint shape {real_shape} does not match model rank {len(global_shape)}.")

    for dim, (real_dim, global_dim) in enumerate(zip(real_shape, global_shape)):
        if dim == 0 and zero_pad_dim0:
            if real_dim > global_dim:
                raise RuntimeError(f"{name}: checkpoint dim0={real_dim} exceeds model dim0={global_dim}.")
            if min_dim0 is not None and real_dim < min_dim0:
                raise RuntimeError(f"{name}: checkpoint dim0={real_dim} is below required logical dim0={min_dim0}.")
        elif real_dim != global_dim:
            raise RuntimeError(
                f"{name}: checkpoint dimension {dim}={real_dim} does not match model dimension {global_dim}."
            )

    read_slices = [slice(0, dim) for dim in real_shape]
    output_slices = [slice(0, dim) for dim in local_shape]
    for mesh_dim, placement in enumerate(placements):
        if not isinstance(placement, Shard):
            continue
        tensor_dim = placement.dim
        mesh_dim_name = parameter.device_mesh.mesh_dim_names[mesh_dim]
        mesh_rank = parameter.device_mesh.get_local_rank(mesh_dim_name)
        start = mesh_rank * local_shape[tensor_dim]
        end = start + local_shape[tensor_dim]
        read_start = min(start, real_shape[tensor_dim])
        read_end = min(end, real_shape[tensor_dim])
        read_slices[tensor_dim] = slice(read_start, read_end)
        output_slices[tensor_dim] = slice(0, max(read_end - read_start, 0))

    tensor = sl[tuple(read_slices)]
    if tuple(tensor.shape) == local_shape:
        return tensor

    if not zero_pad_dim0:
        raise RuntimeError(f"{name}: loaded local shape {tuple(tensor.shape)} does not match expected {local_shape}.")
    output = torch.zeros(local_shape, dtype=tensor.dtype)
    output[tuple(output_slices)] = tensor
    return output


@torch.no_grad()
@_advise_after_hf_load("ep")
def load_model_weights_ep_sharded(
    model: Union["nn.Module", "PreTrainedModel"],
    weights_path: str,
    init_device: Literal["cpu", "cuda", "npu", "mlu", "xpu"] = "cuda",
    dtensor_factory: Optional[Callable[["torch.Tensor", Any, Any], "torch.Tensor"]] = None,
    **kwargs,
) -> None:
    """Per-rank ExtraParallel-slice streaming loader (opt-in alternative to
    :func:`load_model_weights`).

    For parameters the model's ``get_parallel_plan`` marks ExtraParallel-sharded
    (e.g. MoE experts, ``Shard(0)`` over the ``ep`` mesh), this reads **only this
    rank's dim-0 slice** straight from the safetensors shard via
    ``safe_open(...).get_slice()[start:end]`` -- instead of reading the whole
    ``[E, ...]`` tensor and slicing it in host memory (what
    :func:`load_model_weights` does via ``ParallelPlan.shard_tensor``).

    Why it is faster / lighter for large MoE checkpoints:
      * per-rank disk/HDFS bytes for expert tensors drop from the whole set to
        ``1/ep`` of it (in aggregate the expert bytes are read ~once across the
        ``ep`` ranks, in parallel), vs every rank reading the full expert set and
        discarding ``(ep-1)/ep``;
      * peak host RAM drops accordingly -- the full ``[E, ...]`` tensor is never
        materialised, only the ``[E/ep, ...]`` local shard.

    Dense (non-ExtraParallel) params and buffers are read whole (small relative
    to experts) and dispatched exactly as in :func:`load_model_weights` (FSDP's
    ``distribute_tensor`` still shards them). The dispatch of a sliced expert is
    identical to the whole-tensor path's second half: pass the already-sliced
    ``[E/ep, ...]`` with ``parallel_plan=None`` so it is not sliced again, then
    the FSDP ``dtensor_factory`` shards it over the ``ep_fsdp`` sub-mesh.

    Raises ``NotImplementedError`` when the checkpoint/model is unsupported: no
    ExtraParallel ``get_parallel_plan``, or a checkpoint-tensor converter whose
    transform needs the whole tensor set. Three converter transforms stay streamable:

      * a pure dim-0 zero-pad -- each rank reads its real-row slice and zero-fills
        the tail -- opted into via ``CheckpointTensorConverter.is_dim0_zero_pad``;
      * per-expert -> fused stacking (e.g. an HF per-expert MoE checkpoint), opted
        into via ``fused_expert_target`` + ``for_expert_range``: each rank reads only
        the per-expert tensors in its ``Shard(0)`` expert range and stacks them into
        its local ``[E/ep, ...]`` slice; other ranks' experts are never read. Every
        rank raises ``RuntimeError`` if a built fused target that has per-expert keys
        does not have them for exactly experts ``0..E-1``, each with the same number
        of source keys (e.g. both ``gate_proj`` and ``up_proj``);
      * for a converter with the per-expert capabilities only, whole-tensor converts
        of non-ExtraParallel keys (e.g. DeepSeek-V4's renames and FP8 weight+scale
        pairs): every rank reads them whole and dispatches the converter's outputs,
        including its ``finalize`` outputs, as :func:`load_model_weights` does. Such
        an output landing on an ExtraParallel parameter raises. The expert-range
        converter's ``finalize`` outputs (e.g. orphan expert scales) are rank-local,
        so they are only logged as unexpected keys; one naming a model parameter or
        buffer raises.

    PEFT is supported. Base-checkpoint keys are remapped to their PEFT
    ``base_layer`` FQNs (:func:`build_lora_key_overrides`) and streamed exactly
    like the non-PEFT base -- each rank keeps only its ``[E/ep, ...]`` expert
    slice (the fused MoE experts live under ``...experts.<spec>.base_layer.weight``
    and stay EP ``Shard(0)`` in the runtime plan). The LoRA adapter then streams via
    :func:`_stream_lora_adapter_ep_sharded` with that same runtime plan, which decides
    sharding per tensor: **independent** MoE LoRA tensors are 3-D ``Shard(0)`` over the
    ep group, so each rank reads only its own expert-row dim-0 slice from the
    safetensors adapter; **shared** MoE LoRA (2-D) and dense LoRA tensors are not in
    the plan, so every rank reads them whole (replicated). Un-loaded LoRA params -- a
    fresh build (no ``adapter_path``) or any params the adapter omits -- are
    kaiming-``A``/zero-``B`` initialised in ``post_process_after_weight_loading``.
    """
    is_peft_model = kwargs.get("is_peft_model", False)
    adapter_path = kwargs.get("adapter_path", None)

    # A checkpoint-tensor converter generally needs the whole tensor set, which
    # streaming can't provide. The streamable exceptions (dim-0 zero-pad, per-expert
    # stacking restricted to this rank's experts, and non-ExtraParallel converts for a
    # converter that stacks experts) are decided per key below. Under PEFT the
    # converter lives on the *base* model (the wrapper has none).
    converter = get_checkpoint_tensor_converter(model)
    if converter is None and is_peft_model:
        converter = get_checkpoint_tensor_converter(model.get_base_model())
    # A key-renaming source converter (a SeedOmni module read from its upstream HF
    # checkpoint) claims every key. What to slice is decided by the destination
    # parameter, so rename to module keys up front and convert with its ``inner``.
    source_converter = converter if callable(getattr(converter, "module_key", None)) else None
    if source_converter is not None:
        if hasattr(source_converter, "set_source_path"):
            source_converter.set_source_path(weights_path)
        converter = source_converter.inner

    # Runtime plan: PEFT-prefixes every pattern with ``base_model.model.`` and
    # registers the MoE-LoRA wrapper FQNs -- base experts under ``base_layer.weight``
    # stay EP ``Shard(0)``, and ``LoraIndependentExperts`` per-expert LoRA tensors
    # are added as ``Shard(0)`` (shared-LoRA tensors are left replicated). For a
    # non-PEFT / non-LoRA model this is a passthrough of ``get_parallel_plan()``.
    from veomni.distributed.parallel_plan import get_runtime_parallel_plan

    parallel_plan = get_runtime_parallel_plan(model)
    if parallel_plan is None or not getattr(parallel_plan, "extra_parallel_plan", None):
        raise NotImplementedError("extra_parallel_stream_load requires a model with an ExtraParallel parallel_plan.")

    # Base-checkpoint keys (bare base-model FQNs) -> their PEFT-wrapped destinations
    # (``base_model.model.<...>.base_layer.weight``). No-op when not PEFT.
    from veomni.lora.weight_loading import make_peft_key_mapper

    _apply_peft_override = make_peft_key_mapper(model, is_peft_model)

    # This streaming loader reads each rank's ExtraParallel slice with a dim-0
    # ``get_slice()[start:end]`` -- the same dim-0 assumption upstream's
    # ``ParallelPlan._slice_shard_tensor`` makes (every VeOmni ExtraParallel plan
    # today is ``Shard(0)``: MoE experts, embed parallel). If a plan ever shards a
    # non-zero dim, a blind dim-0 slice would silently corrupt weights, so bail to
    # the whole-tensor loader (which handles arbitrary ``Shard(dim)`` via DTensor).
    for _pname, _pplan in parallel_plan.extra_parallel_plan.items():
        for _fqn_pattern, _placement in _pplan.items():
            _dim = getattr(_placement, "dim", None)
            if _dim is not None and _dim != 0:
                raise NotImplementedError(
                    f"extra_parallel_stream_load only supports dim-0 ExtraParallel sharding (Shard(0)); "
                    f"'{_pname}' pattern '{_fqn_pattern}' uses Shard({_dim})."
                )

    buffer_dict = {name: buffer.clone() for name, buffer in model.named_buffers()}
    params_by_name = dict(model.named_parameters())
    param_shapes = {name: tuple(p.shape) for name, p in params_by_name.items()}
    parameter_names_to_load = set(param_shapes.keys())

    parallel_state = get_parallel_state()
    key_to_file, file_to_path = _resolve_safetensors_shards(weights_path, **kwargs)

    def _local_expert_range(fused_name: str) -> Tuple[int, int, int]:
        """``(start, num_local, num_experts)`` of fused parameter ``fused_name`` on this rank."""
        target0 = param_shapes[fused_name][0]
        shard_group = parallel_plan._get_shard_parameter_groupname(fused_name)
        if shard_group is None:
            return 0, target0, target0
        spec_info = getattr(model, "_fqn2spec_info", {}).get(fused_name)
        if spec_info is not None and spec_info.persistent_fsdp_shard_dim is not None:
            raise NotImplementedError(
                f"extra_parallel_stream_load: converter target '{fused_name}' is a persistent ExtraParallel parameter."
            )
        _, para_rank, expected_full0 = _ep_dim0_slice_meta(parallel_state, shard_group, target0)
        return para_rank * target0, target0, expected_full0

    def _converter_transforms(bare_name: str) -> bool:
        """Whether the converter claims ``bare_name`` for more than a dim-0 zero-pad or a row-wise convert."""
        return (
            converter is not None
            and converter.can_handle(bare_name)
            and not checkpoint_converter_is_dim0_zero_pad(converter, bare_name)
            and _rowwise_companion(bare_name) is None
        )

    # Up-front scan of the *raw checkpoint keys* for a converter's non-dim0-zero-pad
    # transforms. It must run over raw keys rather than in the per-destination main loop:
    # a per-expert key (e.g. ``model.layers.0.mlp.experts.3.gate_proj.weight``) has no
    # model param of its own, so the loop's "unexpected key" skip would silently drop it
    # and leave the fused expert un-loaded.
    #
    # Per-expert -> fused stacking streams when the converter can name each key's fused
    # target and expert row (``fused_expert_target``) and build a converter restricted to
    # this rank's ``Shard(0)`` row range (``for_expert_range``): the rank then reads only
    # its own experts and stacks exactly its local slice.
    #
    # Converters that already advertise those capabilities may also claim non-expert keys
    # (renames, FP8/FP4 weight+scale pairs). Those are streamed as whole tensors in the
    # main loop. A converter that claims a key but lacks expert-streaming capabilities
    # still needs the whole tensor set for every transform, so raise before materialising.
    # One range-restricted converter per distinct local expert range: fused targets
    # with different expert counts (e.g. main layers and draft stages) shard differently.
    expert_converters: Dict[Tuple[int, int], Any] = {}
    range_by_target: Dict[str, Tuple[int, int]] = {}
    supports_expert_streaming = checkpoint_converter_supports_expert_streaming(converter)
    # Per-expert keys whose fused target the model does not build (e.g. a checkpoint's MTP
    # experts when MTP is off): unexpected keys, skipped without reading.
    unbuilt_expert_keys = set()

    def _bare_name(raw_name: str) -> Optional[str]:
        """The base-model FQN ``raw_name`` loads into; ``None`` when a source converter does not read it."""
        bare_name = _convert_weight_key(raw_name, model)
        return bare_name if source_converter is None else source_converter.module_key(bare_name)

    bare_to_raw = {}
    for raw in key_to_file:
        bare = _bare_name(raw)
        if bare is None:
            continue
        if bare in bare_to_raw:
            raise ValueError(
                f"extra_parallel_stream_load: checkpoint keys {bare_to_raw[bare]!r} and {raw!r} both map to '{bare}'."
            )
        bare_to_raw[bare] = raw

    def _rowwise_companion(bare_name: str) -> Optional[str]:
        companion = checkpoint_converter_dim0_rowwise_companion(converter, bare_name)
        return companion if companion in bare_to_raw else None

    # Read beside the key that names them, never on their own.
    companions = {companion for bare in bare_to_raw if (companion := _rowwise_companion(bare)) is not None}

    if converter is not None:
        # Source-key count per expert of each fused target. A converter's ``finalize`` only
        # sees its own rank's range, so a gap there would fail one rank (or, for a wholly
        # absent range, none); checking here makes every rank reject the checkpoint.
        expert_key_counts: Dict[str, Dict[int, int]] = {}
        num_experts_by_target: Dict[str, int] = {}
        for bare_name, raw_name in bare_to_raw.items():
            if bare_name in companions or checkpoint_converter_should_skip_without_loading(converter, bare_name):
                continue
            if not _converter_transforms(bare_name):
                continue
            target = checkpoint_converter_fused_expert_target(converter, bare_name)
            if target is None:
                if supports_expert_streaming:
                    if parallel_plan._get_shard_parameter_groupname(_apply_peft_override(bare_name)) is not None:
                        # The main loop would read it whole and refuse it there; refuse before any read.
                        raise NotImplementedError(
                            f"extra_parallel_stream_load: checkpoint-tensor converter {type(converter).__name__} "
                            f"transforms ExtraParallel key '{bare_name}' as a whole tensor (e.g. renames it), "
                            f"so its rank slice cannot be planned. Disable model.extra_parallel_stream_load to "
                            f"use the whole-tensor loader."
                        )
                    # Non-expert convert (rename / dequant); handled in the main loop.
                    continue
                raise NotImplementedError(
                    f"extra_parallel_stream_load: checkpoint-tensor converter "
                    f"{type(converter).__name__} needs a non-dim0-zero-pad transform for key "
                    f"'{bare_name}' and cannot stream it per expert. Per-rank slice streaming "
                    f"cannot reconstruct the whole tensor set from a single shard, so this "
                    f"model/checkpoint combination is unsupported. Either save the checkpoint "
                    f"in the model's fused expert layout, or disable model.extra_parallel_stream_load "
                    f"to use the whole-tensor loader (broadcast or every-rank-read)."
                )
            fused_name = _apply_peft_override(target[0])
            if fused_name not in param_shapes:
                unbuilt_expert_keys.add(raw_name)
                continue
            if fused_name not in num_experts_by_target:
                start, num_local, num_experts_by_target[fused_name] = _local_expert_range(fused_name)
                range_by_target[fused_name] = (start, num_local)
            counts = expert_key_counts.setdefault(fused_name, {})
            counts[target[1]] = counts.get(target[1], 0) + 1
        for fused_name, counts in expert_key_counts.items():
            expected = set(range(num_experts_by_target[fused_name]))
            problems = []
            if expected - counts.keys():
                problems.append(f"missing per-expert keys for experts {sorted(expected - counts.keys())}")
            if counts.keys() - expected:
                problems.append(f"unexpected experts {sorted(counts.keys() - expected)}")
            # Several source keys can fuse into one target (gate_proj + up_proj -> gate_up_proj);
            # every expert must contribute as many as the most complete one.
            full = max(counts.values())
            short = sorted(e for e, n in counts.items() if n < full)
            if short:
                problems.append(f"experts {short} have fewer than {full} source keys")
            if problems:
                raise RuntimeError(
                    f"extra_parallel_stream_load: incomplete checkpoint detected for '{fused_name}' "
                    f"({len(expected)} experts): " + "; ".join(problems) + "."
                )
        for expert_range in sorted(set(range_by_target.values())):
            expert_converters[expert_range] = converter.for_expert_range(*expert_range)

    # Preserve ParallelPlan spec_info across meta -> device materialization.
    from veomni.distributed.torch_parallelize import to_empty_preserving_spec_info

    to_empty_preserving_spec_info(model, init_device)
    dtensor_to_cpu = init_device == "cpu"

    keys_by_file: Dict[str, List[str]] = {}
    for key, fname in key_to_file.items():
        keys_by_file.setdefault(fname, []).append(key)

    n_ep = n_dense = n_buf = n_skipped = n_expert_reads = n_remote_experts = 0

    def _dispatch_whole_converted(converted, source: str) -> None:
        """Dispatch a whole-tensor converter output like :func:`load_model_weights` does."""
        nonlocal n_dense, n_buf
        dest = _apply_peft_override(converted.name)
        if parallel_plan._get_shard_parameter_groupname(dest) is not None:
            raise NotImplementedError(
                f"extra_parallel_stream_load: converter emitted ExtraParallel key '{dest}' from non-expert "
                f"source '{source}'. Per-expert keys must go through fused_expert_target / for_expert_range."
            )
        if dest in buffer_dict:
            buffer_dict[dest] = converted.tensor.clone()
            n_buf += 1
        elif dest in parameter_names_to_load:
            _dispatch_parameter(model, dest, converted.tensor, dtensor_factory, parallel_plan, dtensor_to_cpu)
            parameter_names_to_load.discard(dest)
            n_dense += 1
        else:
            logger.info_rank0(f"Unexpected key in state dict: {dest}.")

    for fname in tqdm(
        sorted(keys_by_file),
        desc="Streaming EP-sharded checkpoint",
        disable=int(os.getenv("LOCAL_RANK", "-1")) > 0,
    ):
        with safe_open(file_to_path[fname], framework="pt", device="cpu") as f:
            for raw_name in keys_by_file[fname]:
                # ``bare_name`` is the base-model FQN the converter is keyed on;
                # ``name`` is the live model destination (PEFT ``base_layer`` FQN
                # under PEFT, else identical to ``bare_name``).
                bare_name = _bare_name(raw_name)
                if bare_name is None:
                    source_converter.record_skip_without_loading(raw_name)
                    n_skipped += 1
                    continue
                if bare_name in companions:
                    n_skipped += 1
                    continue
                name = _apply_peft_override(bare_name)
                if checkpoint_converter_should_skip_without_loading(converter, bare_name):
                    checkpoint_converter_record_skip_without_loading(converter, bare_name)
                    n_skipped += 1
                    continue
                if raw_name in unbuilt_expert_keys:
                    logger.info_rank0(f"Unexpected key in state dict: {name}.")
                    continue
                expert_target = (
                    checkpoint_converter_fused_expert_target(converter, bare_name) if expert_converters else None
                )
                if expert_target is not None:
                    start, num_local = range_by_target[_apply_peft_override(expert_target[0])]
                    if not start <= expert_target[1] < start + num_local:
                        n_remote_experts += 1
                        continue
                    converted = expert_converters[start, num_local].convert(bare_name, f.get_tensor(raw_name))
                    n_expert_reads += 1
                    if converted is not None:
                        fused_name = _apply_peft_override(converted.name)
                        if fused_name not in parameter_names_to_load:
                            raise RuntimeError(
                                f"extra_parallel_stream_load: converter emitted '{fused_name}', which is not a "
                                f"parameter left to load."
                            )
                        if tuple(converted.tensor.shape) != param_shapes[fused_name]:
                            raise RuntimeError(
                                f"extra_parallel_stream_load: converter emitted {fused_name} with shape "
                                f"{tuple(converted.tensor.shape)}, expected the local {param_shapes[fused_name]}."
                            )
                        # Already the local slice -> parallel_plan=None (do not slice again).
                        _dispatch_parameter(model, fused_name, converted.tensor, dtensor_factory, None, dtensor_to_cpu)
                        parameter_names_to_load.discard(fused_name)
                        n_ep += 1
                    continue
                # Whole-tensor converter path: renames and quantized weight+scale pairs that
                # are not ExtraParallel. Must run before the unexpected-key skip so companion
                # scale keys (absent from the model) are still fed to the converter. Converters
                # without expert-streaming capabilities never get here: the up-front scan
                # refused them.
                if _converter_transforms(bare_name):
                    converted = maybe_convert_checkpoint_tensor(bare_name, f.get_tensor(raw_name), converter)
                    if converted is not None:
                        _dispatch_whole_converted(converted, bare_name)
                    continue
                if name in buffer_dict:  # persistent buffers: read whole
                    buffer_dict[name] = f.get_tensor(raw_name).clone()
                    n_buf += 1
                    continue
                if name not in parameter_names_to_load:
                    logger.info_rank0(f"Unexpected key in state dict: {name}.")
                    continue

                shard_group = parallel_plan._get_shard_parameter_groupname(name)
                if shard_group is not None:
                    # ExtraParallel (e.g. EP / embed) param -> read only this rank's
                    # dim-0 slice. ``param_shapes[name][0]`` is the per-rank chunk, so
                    # the model's full dim0 is ``expected_full0 = target0 * para_size``.
                    # If a converter declares this key a pure dim-0 zero-pad, the model
                    # may have more rows than the checkpoint (``real0``): read the
                    # overlap and zero-fill the tail. Otherwise the checkpoint must
                    # match the model exactly.
                    zero_pad = checkpoint_converter_is_dim0_zero_pad(converter, bare_name)
                    min_dim0_fn = getattr(converter, "dim0_min_rows", None)
                    min_dim0 = min_dim0_fn(bare_name) if callable(min_dim0_fn) else None
                    companion = _rowwise_companion(bare_name)
                    if _converter_transforms(bare_name):
                        # A converter that fuses/reshapes this key can't be streamed.
                        raise NotImplementedError(
                            f"extra_parallel_stream_load: converter applies a non-dim0-zero-pad "
                            f"transform to ExtraParallel key '{name}'."
                        )
                    row_transform = None
                    if companion is not None:
                        companion_raw = bare_to_raw[companion]
                        row_transform = _companion_row_transform(
                            converter, bare_name, file_to_path[key_to_file[companion_raw]], companion_raw
                        )
                        # `dim0_rowwise_companion` is declared to allow a rows-split
                        # key, which the companion hook's contract states as
                        # "zero-fill any rows past the checkpoint's". Without this a
                        # converter implementing only the companion hooks would be
                        # held to strict shape equality and refuse a padded table.
                        zero_pad = True

                    spec_info = getattr(model, "_fqn2spec_info", {}).get(name)
                    if spec_info is not None and spec_info.persistent_fsdp_shard_dim is not None:
                        if row_transform is not None:
                            raise NotImplementedError(
                                f"extra_parallel_stream_load: row-wise conversion of persistent ExtraParallel "
                                f"parameter '{name}' is not supported."
                            )
                        parameter = params_by_name[name]
                        if not isinstance(parameter, DTensor):
                            raise RuntimeError(
                                f"Persistent ExtraParallel parameter {name!r} must remain a DTensor during loading."
                            )
                        tensor = _read_persistent_extra_parallel_slice(
                            f.get_slice(raw_name),
                            name=name,
                            parameter=parameter,
                            zero_pad_dim0=zero_pad,
                            min_dim0=min_dim0,
                        )
                        # `row_transform` is refused above, so the slice is raw
                        # checkpoint storage: a converter that claims this key by
                        # content (a quantized weight) must not reach the parameter
                        # unconverted, exactly as on the non-persistent branch.
                        _refuse_unconverted_tensor(converter, bare_name, tensor)
                        _dispatch_parameter(
                            model,
                            name,
                            tensor,
                            dtensor_factory,
                            None,
                            dtensor_to_cpu,
                            tensor_is_local_dtensor_shard=True,
                        )
                        n_ep += 1
                        parameter_names_to_load.discard(name)
                        continue
                    target0 = param_shapes[name][0]
                    _, para_rank, expected_full0 = _ep_dim0_slice_meta(parallel_state, shard_group, target0)
                    tensor = _read_ep_dim0_slice(
                        f.get_slice(raw_name),
                        name=name,
                        target0=target0,
                        para_rank=para_rank,
                        expected_full0=expected_full0,
                        zero_pad=zero_pad,
                        min_dim0=min_dim0,
                        row_transform=row_transform,
                    )
                    if row_transform is None:
                        _refuse_unconverted_tensor(converter, bare_name, tensor)
                    # Already the local slice -> parallel_plan=None (do not slice
                    # again); dtensor_factory then shards over the ep_fsdp sub-mesh
                    # exactly as the whole-tensor path's post-shard_tensor half.
                    _dispatch_parameter(model, name, tensor, dtensor_factory, None, dtensor_to_cpu)
                    n_ep += 1
                else:
                    companion = _rowwise_companion(bare_name)
                    if companion is not None:
                        # Not sharded, so the rows are all of them: convert the whole
                        # tensor with its whole companion.
                        companion_raw = bare_to_raw[companion]
                        with safe_open(
                            file_to_path[key_to_file[companion_raw]], framework="pt", device="cpu"
                        ) as companion_file:
                            companion_tensor = companion_file.get_tensor(companion_raw)
                        tensor = converter.convert_rows(bare_name, f.get_tensor(raw_name), companion_tensor)
                        _dispatch_parameter(model, name, tensor, dtensor_factory, parallel_plan, dtensor_to_cpu)
                        n_dense += 1
                        parameter_names_to_load.discard(name)
                        continue
                    if converter is not None and converter.can_handle(bare_name):
                        # Only a dim-0 zero-pad key gets here (other claimed keys took
                        # the whole-tensor converter path); it must be an ExtraParallel table.
                        raise NotImplementedError(
                            f"extra_parallel_stream_load: converter handles non-ExtraParallel key '{name}'."
                        )
                    tensor = f.get_tensor(raw_name)
                    # ``can_handle_tensor`` catches quantized dense weights whose names
                    # do not change (e.g. DeepSeek-V4 FP8 attention): dequant needs the
                    # tensor dtype, so the by-name path above cannot see them.
                    converted = maybe_convert_checkpoint_tensor(bare_name, tensor, converter)
                    if converted is not None:
                        _dispatch_whole_converted(converted, bare_name)
                    continue
                parameter_names_to_load.discard(name)
        empty_cache()

    if converter is not None:
        finalized = converter.finalize()
        if finalized and not supports_expert_streaming:
            raise NotImplementedError(
                "extra_parallel_stream_load cannot dispatch converter outputs produced only at finalize time."
            )
        # E.g. DeepSeek-V4's orphan block scales: whole tensors, dispatched as the
        # whole-tensor loader does (typically logged as unexpected keys).
        for result in finalized:
            _dispatch_whole_converted(result, result.name)
    if source_converter is not None:
        # Whole tensors the source does not store, built on every rank.
        for result in source_converter.generated_tensors():
            _dispatch_whole_converted(result, result.name)
    # E.g. DeepSeek-V4 ``.scale`` keys left beside BF16 expert weights. These come
    # from this rank's experts only, so they may not be dispatched into the model
    # (other ranks would not do the same); unexpected keys are logged, as the
    # whole-tensor loader does.
    for expert_converter in expert_converters.values():
        for result in expert_converter.finalize():
            dest = _apply_peft_override(result.name)
            if dest in parameter_names_to_load or dest in buffer_dict:
                raise NotImplementedError(
                    f"extra_parallel_stream_load: expert-range converter emitted '{dest}' at finalize time; "
                    f"rank-local finalize outputs cannot be dispatched."
                )
            logger.info_rank0(f"Unexpected key in state dict: {dest}.")

    logger.info_rank0(
        f"extra_parallel_stream_load: read {n_ep} ExtraParallel-sliced, {n_dense} dense, {n_buf} buffer tensors/rank; "
        f"skipped {n_skipped} converter-declared tensors without reading; stacked {n_expert_reads} local "
        f"per-expert tensors and skipped {n_remote_experts} other ranks' without reading."
    )

    if is_peft_model and adapter_path:
        # Stream the LoRA adapter the same per-rank way as the base: independent MoE
        # LoRA (3-D ``Shard(0)`` in the runtime plan) is read one dim-0 expert slice
        # per rank; shared/dense LoRA (not in the plan) is read whole on every rank
        # (replicated). When ``adapter_path`` is None (fresh build) the LoRA params
        # stay un-loaded and are kaiming-A/zero-B init'd below.
        _stream_lora_adapter_ep_sharded(
            model,
            adapter_path,
            init_device,
            dtensor_factory,
            parallel_plan,
            parameter_names_to_load,
            param_shapes,
            parallel_state,
            dtensor_to_cpu,
        )

    post_process_after_weight_loading(
        model, buffer_dict, parameter_names_to_load, dtensor_factory, dtensor_to_cpu=dtensor_to_cpu
    )

    fqn_to_index_mapping = kwargs.get("fqn_to_index_mapping")
    if fqn_to_index_mapping is not None:
        from veomni.models.checkpoint.convert import prepare_fqn_to_index_mapping_for_model

        prepare_fqn_to_index_mapping_for_model(model, fqn_to_index_mapping)


@torch.no_grad()
def _stream_lora_adapter_ep_sharded(
    model: "nn.Module",
    adapter_path: str,
    init_device: str,
    dtensor_factory: Optional[Callable[["torch.Tensor", Any, Any], "torch.Tensor"]],
    parallel_plan: Any,
    parameter_names_to_load: set,
    param_shapes: Dict[str, tuple],
    parallel_state: Any,
    dtensor_to_cpu: bool,
    adapter_name: str = "default",
) -> None:
    """Per-rank ExtraParallel-slice streaming of a PEFT adapter.

    The adapter companion to :func:`load_model_weights_ep_sharded`. Reads the
    consolidated PEFT adapter (``adapter_model.safetensors``, full gathered
    ``[E, ...]`` tensors) and dispatches per tensor by the runtime ``parallel_plan``:

    * **independent** MoE LoRA tensors (3-D, ``Shard(0)`` over the ep group) are read
      one dim-0 expert slice per rank -- ``get_slice()[start:end]`` -- so each rank
      only ever materialises its ``[E/ep, ...]`` chunk (no whole-tensor host copy),
      then ``dtensor_factory`` shards it over the ``ep_fsdp`` sub-mesh (dispatch with
      ``parallel_plan=None`` since it's already the local slice);
    * **shared** MoE LoRA (2-D) and **dense** LoRA tensors are not in the plan, so
      every rank reads them whole (replicated) and dispatches through the plan (FSDP
      shards them normally) -- matching the user contract "shared 不用切分, each rank
      reads the full adapter".

    A pickled ``.bin`` adapter can't be partially read, so it falls back to the
    whole-file :func:`load_lora_weights` (correct, but independent LoRA is not
    streamed per-rank). Newly saved adapters are safetensors (see
    :func:`save_lora_adapter_with_dcp`).
    """
    from veomni.lora.state_dict import _find_adapter_file, insert_adapter_name

    # Fail closed: an explicitly configured adapter_path must resolve. Soft-skip
    # would let post_process fresh-init a random adapter and training would
    # proceed as if resume succeeded (other loaders propagate FileNotFoundError).
    file_path, is_safetensors = _find_adapter_file(adapter_path)

    if not is_safetensors:
        from veomni.lora.weight_loading import load_lora_weights

        logger.warning_rank0(
            f"ep_sharded adapter: {adapter_path} is a pickled .bin (not sliceable); falling back to "
            "whole-file load_lora_weights (independent LoRA won't be streamed per-rank)."
        )
        load_lora_weights(
            model,
            adapter_path,
            init_device,
            dtensor_factory,
            parameter_names_to_load=parameter_names_to_load,
            parallel_plan=parallel_plan,
            adapter_name=adapter_name,
        )
        return

    n_ep = n_rep = 0
    with safe_open(file_path, framework="pt", device="cpu") as f:
        for raw_key in f.keys():
            name = insert_adapter_name(raw_key, adapter_name)
            if name not in parameter_names_to_load:
                logger.info_rank0(f"ep_sharded adapter: unexpected key {name}.")
                continue
            shard_group = parallel_plan._get_shard_parameter_groupname(name)
            if shard_group is not None:
                # independent per-expert LoRA -> read only this rank's dim-0 slice.
                target0 = param_shapes[name][0]
                _, para_rank, expected_full0 = _ep_dim0_slice_meta(parallel_state, shard_group, target0)
                sl = f.get_slice(raw_key)
                real0 = sl.get_shape()[0]
                tensor = _read_ep_dim0_slice(
                    sl,
                    name=name,
                    target0=target0,
                    para_rank=para_rank,
                    expected_full0=expected_full0,
                    zero_pad=False,
                    strict_mismatch_message=(
                        f"ep_sharded adapter {name}: file dim0={real0} != model dim0={expected_full0} "
                        f"(independent LoRA expects the gathered [E, ...] tensor)."
                    ),
                )
                _dispatch_parameter(model, name, tensor, dtensor_factory, None, dtensor_to_cpu)
                n_ep += 1
            else:
                # shared / dense LoRA -> read whole (replicated); FSDP shards via plan.
                tensor = f.get_tensor(raw_key)
                _dispatch_parameter(model, name, tensor, dtensor_factory, parallel_plan, dtensor_to_cpu)
                n_rep += 1
            parameter_names_to_load.discard(name)

    logger.info_rank0(
        f"ep_sharded adapter: streamed {n_ep} EP-sliced (independent) + {n_rep} whole "
        "(shared/dense) adapter tensors/rank."
    )


def _coordinated_qwen4_gdn_source_policy(loader):
    @wraps(loader)
    def wrapped(model, *args, **kwargs):
        group = dist.group.WORLD if dist.is_available() and dist.is_initialized() else None
        with qwen4_gdn_bf16_source_policy(model, group=group):
            return loader(model, *args, **kwargs)

    return wrapped


@torch.no_grad()
@_advise_after_hf_load("broadcast")
@_coordinated_qwen4_gdn_source_policy
def rank0_load_and_broadcast_weights(
    model: Union["nn.Module", "PreTrainedModel"],
    weights_path: str,
    init_device: Literal["cpu", "cuda", "npu", "mlu", "xpu"] = "cuda",
    dtensor_factory: Optional[Callable[["torch.Tensor", Any, Any], "torch.Tensor"]] = None,
    cpu_load_param_name: List[str] = None,
    max_load_broadcast_size: float = 20.0,  # in GB
    **kwargs,
):
    """
    This functions serves as the same purpose as `load_model_weights`
    but reduces disk I/O by broadcasting weights from rank0.
    In comparison, `load_model_weights` would require every GPU to go through the entire model weights on disk.
    """
    if not dist.is_available() or not dist.is_initialized():
        logger.warning_once("Distributed environment not initialized, falling back to load_model_weights.")
        return load_model_weights(model, weights_path, init_device, dtensor_factory, **kwargs)

    buffer_dict = {name: buffer.clone() for name, buffer in model.named_buffers()}
    parameter_names_to_load = {name for name, _ in model.named_parameters()}
    broadcast_names: set[str] = set()
    # Preserve ParallelPlan spec_info across meta -> device materialization.
    from veomni.distributed.torch_parallelize import to_empty_preserving_spec_info

    to_empty_preserving_spec_info(model, init_device)
    dtensor_to_cpu = init_device == "cpu"

    # Get parallel plan if available -- routed through the runtime helper
    # so PEFT-prefix bridging happens once per call (see ``load_model_weights``).
    parallel_plan = None
    if hasattr(model, "get_parallel_plan"):
        from veomni.distributed.parallel_plan import get_runtime_parallel_plan

        parallel_plan = get_runtime_parallel_plan(model)

    # Build LoRA key remapping when loading a base checkpoint into a PEFT-wrapped model.
    # non-lora-layer: xxx.xxx -> base_model.model.xxx.xxx
    # lora-layer: xxx.xxx.weight -> base_model.model.xxx.xxx.base_layer.weight
    is_peft_model = kwargs.get("is_peft_model", False)
    adapter_path = kwargs.get("adapter_path", None)
    from veomni.lora.weight_loading import make_peft_key_mapper

    _apply_peft_override = make_peft_key_mapper(model, is_peft_model)

    converter = get_checkpoint_tensor_converter(model)
    if converter is None and is_peft_model:
        converter = get_checkpoint_tensor_converter(model.get_base_model())
    if converter is not None and hasattr(converter, "set_source_path"):
        converter.set_source_path(weights_path)
    global_rank = get_parallel_state().global_rank
    torch_device = _get_communication_device(init_device)

    def _broadcast_and_dispatch(name, shape, dtype, tensor):
        """Broadcast a single (name, tensor) from rank0 and dispatch it."""
        logger.info_rank0(f"rank0_load_and_broadcast_weights: broadcasting {name=}")
        broadcast_as_bytes = _requires_byte_broadcast(dtype)
        if global_rank == 0:
            tensor = tensor.to(torch_device, non_blocking=True)
            broadcast_tensor = _view_as_bytes(tensor) if broadcast_as_bytes else tensor
        else:
            if broadcast_as_bytes:
                broadcast_tensor = torch.empty(
                    _num_storage_bytes(shape, dtype), dtype=torch.uint8, device=torch_device
                )
            else:
                tensor = torch.empty(shape, dtype=dtype, device=torch_device)
                broadcast_tensor = tensor

        start_time = time.perf_counter()
        dist.broadcast(broadcast_tensor, src=0)
        logger.info_rank0(
            f"{name=}, {shape=}, {dtype=}, broadcast time (ms) spent: {1000 * (time.perf_counter() - start_time)}"
        )
        if broadcast_as_bytes:
            tensor = _view_from_bytes(broadcast_tensor, dtype, shape)

        if name in buffer_dict:
            buffer_dict[name] = tensor.detach().clone()
        elif name in parameter_names_to_load:
            parameter_names_to_load.discard(name)
            _dispatch_parameter(model, name, tensor, dtensor_factory, parallel_plan, dtensor_to_cpu)
        else:
            if global_rank == 0:
                logger.info_rank0(f"Unexpected key in state dict: {name}.")
        del tensor

    # P2P chunk transfer parameter
    extra_parallel_shard_dst_cache: Dict[str, List[List[int]]] = {}
    p2p_chunk_tag_counter = 0

    def _next_chunk_p2p_tag() -> int:
        nonlocal p2p_chunk_tag_counter
        p2p_chunk_tag_counter += 1
        return p2p_chunk_tag_counter

    def _get_extra_parallel_shard_dst_ranks(
        parallel_state: Any,
        para_group_name: str,
        para_size: int,
        device: torch.device,
    ) -> List[List[int]]:
        """
        Build chunk_id -> [global ranks] table via one all_gather (cached for this load).

        Each global rank reports its extra_parallel_rank for `para_group_name`; ranks whose
        rank is in [0, para_size) are grouped by shard index.
        """
        if para_group_name in extra_parallel_shard_dst_cache:
            return extra_parallel_shard_dst_cache[para_group_name]
        if not dist.is_initialized():
            raise RuntimeError("_get_extra_parallel_shard_dst_ranks requires initialized process group")
        world_size = dist.get_world_size()
        mine = torch.tensor(
            [parallel_state.extra_parallel_rank(para_group_name)],
            dtype=torch.long,
            device=device,
        )

        gathered = [torch.empty_like(mine) for _ in range(world_size)]
        dist.all_gather(gathered, mine)
        table: List[List[int]] = [[] for _ in range(para_size)]
        for r in range(world_size):
            epr = int(gathered[r].item())
            assert 0 <= epr < para_size, (
                f"Global rank {r} reports extra_parallel_rank {epr} for parallel group {para_group_name}, which is out of range [0, {para_size})."
            )
            table[epr].append(r)
        extra_parallel_shard_dst_cache[para_group_name] = table
        return table

    def _chunk_and_broadcast_and_dispatch(name, shape, dtype, tensor):
        """Broadcast a single (name, tensor) from rank0 and dispatch it."""
        logger.info_rank0(f"rank0_load_and_broadcast_weights: chunking and broadcasting {name=}")

        assert name not in buffer_dict, f"Buffer {name} should not be chunked."
        assert name in parameter_names_to_load, f"Unexpected key in state dict: {name}."

        if global_rank == 0:
            assert tensor.device == torch.device("cpu"), "Large parameter should be loaded to CPU first."

        start_time = time.perf_counter()

        para_group_name = parallel_plan._get_shard_parameter_groupname(name)
        assert para_group_name is not None, (
            f"Parameter {name} can not be chunked as it is not part of any parallel group."
        )

        parallel_state = get_parallel_state()
        assert parallel_state.extra_parallel_enabled(para_group_name), (
            f"Parallel group {para_group_name} is not enabled for extra parallel."
        )

        module, local_name = _find_submodule(model, name)
        shard_tensor = module._parameters[local_name].data
        target_shape = shard_tensor.shape

        para_size = parallel_state.extra_parallel_sizes[para_group_name]
        assert len(shape) >= 1, f"Original parameter {name} to be chunked has shape {shape}, which is 0-dim."
        assert len(target_shape) >= 1, f"Shard parameter {name} to get chunk has shape {target_shape}, which is 0-dim."

        if global_rank == 0:
            if shape[0] % para_size != 0:
                logger.info_rank0(
                    f"Parallel group {para_group_name} size {para_size} does not divide original parameter shape {shape} at dim 0."
                )

                target_size = list(shard_tensor.size())
                target_size[0] *= para_size
                target_size = torch.Size(target_size)
                loaded_size = tensor.size()
                pad_size = tuple(
                    (0, target_dim - loaded_dim) for target_dim, loaded_dim in zip(target_size, loaded_size)
                )
                pad_size = tuple(itertools.chain(*(pad_size[::-1])))

                logger.info_rank0(
                    f"Shard parameter shape = {target_shape}, Loaded parameter shape = {tensor.shape}, pad_size = {pad_size}"
                )

                tensor = torch.nn.functional.pad(tensor, pad_size, value=0.0)

            assert tensor.shape[0] // para_size == target_shape[0], (
                f"Parallel {para_group_name}: padded shape {shape} at dim 0 // {para_size} == {tensor.shape[0] // para_size}, not equal to {target_shape[0]}"
            )

            chunk_loaded_data = list(tensor.chunk(para_size, dim=0))

        is_shard_tensor_dtensor = hasattr(shard_tensor, "device_mesh")
        if is_shard_tensor_dtensor:
            device_mesh = shard_tensor.device_mesh
            placements = shard_tensor.placements
            shard_comm_device = torch.device(device_mesh.device_type)
        else:
            device_mesh = None
            placements = None
            shard_comm_device = _get_communication_device(init_device)

        chunk_broadcast_as_bytes = _requires_byte_broadcast(shard_tensor.dtype)
        if chunk_broadcast_as_bytes:
            broadcast_buffer = torch.empty(
                _num_storage_bytes(tuple(shard_tensor.shape), shard_tensor.dtype),
                dtype=torch.uint8,
                device=shard_comm_device,
            )
        else:
            broadcast_buffer = torch.empty(
                shard_tensor.shape,
                dtype=shard_tensor.dtype,
                device=shard_comm_device,
            )
        shard_dst_ranks = _get_extra_parallel_shard_dst_ranks(
            parallel_state, para_group_name, para_size, shard_comm_device
        )
        for chunk_id in range(para_size):
            # For example:
            #   if we have two params, ranks = [0, 1, 2, 3, 4, 5, 6, 7], then
            #   at extra_parallel_1 with para_size = 2,
            #     when chunk_id = 0, send_seq = [2, 4, 6], p2p tag = [1, 1, 1]
            #     when chunk_id = 1, send_seq = [1, 3, 5, 7], p2p tag = [2, 2, 2, 2]
            #   at extra_parallel_2 with para_size = 4,
            #     when chunk_id = 0, send_seq = [4], p2p tag = [3]
            #     when chunk_id = 1, send_seq = [1, 5], p2p tag = [4, 4]
            #     when chunk_id = 2, send_seq = [2, 6], p2p tag = [5, 5]
            #     when chunk_id = 3, send_seq = [3, 7], p2p tag = [6, 6]

            if dist.get_rank() == 0:
                if chunk_broadcast_as_bytes:
                    chunk_tensor = chunk_loaded_data[chunk_id].to(device=shard_comm_device, dtype=shard_tensor.dtype)
                    broadcast_buffer.copy_(_view_as_bytes(chunk_tensor))
                else:
                    broadcast_buffer.copy_(chunk_loaded_data[chunk_id].contiguous())
            dst_ranks = sorted(shard_dst_ranks[chunk_id])
            # One tag increment per chunk_id on every rank so the counter stays aligned.
            tag = _next_chunk_p2p_tag()
            send_seq = [d for d in dst_ranks if d != 0]
            extra_para_local_rank = parallel_state.extra_parallel_rank(para_group_name)

            if global_rank == 0:
                for dst in send_seq:
                    dist.send(broadcast_buffer, dst=dst, tag=tag)

                if global_rank in dst_ranks:
                    dispatch_buffer = (
                        _view_from_bytes(broadcast_buffer, shard_tensor.dtype, tuple(shard_tensor.shape))
                        if chunk_broadcast_as_bytes
                        else broadcast_buffer
                    )
                    if is_shard_tensor_dtensor:
                        chunk_tensor = dtensor_factory(dispatch_buffer, device_mesh, placements).contiguous()
                        if dtensor_to_cpu:
                            chunk_tensor = chunk_tensor.to("cpu")
                        shard_tensor.copy_(chunk_tensor)
                    else:
                        shard_tensor.copy_(dispatch_buffer.to(shard_tensor.device).contiguous())

            elif global_rank in send_seq:
                if is_shard_tensor_dtensor:
                    assert device_mesh.mesh.tolist() == dst_ranks, (
                        f"Device mesh {device_mesh.mesh.tolist()} does not match dst ranks {dst_ranks}."
                    )

                assert extra_para_local_rank == chunk_id, f"Rank {global_rank} is not the shard {chunk_id} rank."
                dist.recv(broadcast_buffer, src=0, tag=tag)

                dispatch_buffer = (
                    _view_from_bytes(broadcast_buffer, shard_tensor.dtype, tuple(shard_tensor.shape))
                    if chunk_broadcast_as_bytes
                    else broadcast_buffer
                )
                if is_shard_tensor_dtensor:
                    chunk_tensor = dtensor_factory(dispatch_buffer, device_mesh, placements).contiguous()
                    if dtensor_to_cpu:
                        chunk_tensor = chunk_tensor.to("cpu")
                    shard_tensor.copy_(chunk_tensor)
                else:
                    shard_tensor.copy_(dispatch_buffer.to(shard_tensor.device).contiguous())

        logger.info_rank0(
            f"{name=}, {shape=}, {dtype=}, chunk and broadcast time (ms) spent: {1000 * (time.perf_counter() - start_time)}"
        )

        parameter_names_to_load.discard(name)
        del tensor

    # --- Broadcast shard count (propagate rank-0 setup failures to every rank) ---
    state_dict_iterators = None
    load_error = None
    if global_rank == 0:
        try:
            state_dict_iterators = _load_state_dict(weights_path, skip_key=_skip_without_loading_fn(model, converter))
        except Exception as exc:
            load_error = _rank0_error_payload(exc)
    load_status = [load_error]
    dist.broadcast_object_list(load_status, src=0)
    if load_status[0] is not None:
        _raise_rank0_error(load_status[0])
    shard_count = len(state_dict_iterators) if global_rank == 0 else 0
    logger.info_rank0(f"rank0_load_and_broadcast_weights: {shard_count=} ")
    shard_count_tensor = torch.tensor(
        [shard_count],
        dtype=torch.int64,
        device=torch_device if torch_device.type != "cpu" else torch.device("cpu"),
    )
    dist.broadcast(shard_count_tensor, src=0)
    shard_count = int(shard_count_tensor.item())

    if global_rank == 0:
        shard_iterable = enumerate(
            tqdm(
                state_dict_iterators,
                desc="Loading checkpoint shards",
                disable=int(os.getenv("LOCAL_RANK", "-1")) > 0,
            )
        )
    else:
        shard_iterable = enumerate(range(shard_count))

    # iterate safetensor files; each file would have a iterator to read weight keys and tensors
    for _shard_idx, shard_payload in shard_iterable:
        state_dict_iterator = shard_payload if global_rank == 0 else None
        iterator = iter(state_dict_iterator) if global_rank == 0 else None

        while True:
            tensor: Optional["torch.Tensor"] = None

            if global_rank == 0:
                while True:
                    # Inner loop: rank0 keeps reading tensors until the converter
                    # produces a result or the shard is exhausted. The converter may
                    # return None to indicate "still accumulating" (e.g. collecting
                    # per-expert MoE tensors), so we continue without broadcasting.
                    try:
                        key, tensor = next(iterator)  # type: ignore[arg-type]
                        key = _convert_weight_key(key, model)
                        _validate_full_tensor_shape(converter, key, tensor)
                        converted = maybe_convert_checkpoint_tensor(key, tensor, converter)
                        if converted is None:
                            continue
                        key, tensor = converted.name, converted.tensor
                        # PEFT override is applied AFTER the converter so that
                        # converter-produced merged keys (e.g. Qwen3-MoE
                        # per-expert -> ``...experts.gate_up_proj``) also get
                        # mapped to their PEFT-wrapped ``...base_layer.weight``
                        # destination when the experts module is wrapped by
                        # ``LoraSharedExperts`` / ``LoraIndependentExperts``.
                        # Bare key in (converter matches on base-model FQNs) ->
                        # live-model key out; no-op when not PEFT.
                        key = _apply_peft_override(key)
                        logger.info_rank0(f"loading {key=}")
                        if _is_all_zero_tensor(tensor):
                            logger.warning_rank0(
                                f"Detected tensor with all-zero values when reading safetensor: {key=}"
                            )
                        metadata = BroadcastMetadata(False, key, tensor.shape, tensor.dtype)
                        break
                    except StopIteration:
                        metadata = BroadcastMetadata(True, None, None, None)
                        break
                    except Exception as exc:
                        metadata = BroadcastMetadata(True, None, None, None, _rank0_error_payload(exc))
                        break
            else:
                metadata = BroadcastMetadata(False, None, None, None)

            metadata_list = [metadata]
            dist.broadcast_object_list(metadata_list, src=0)
            metadata = metadata_list[0]

            if metadata.error is not None:
                _raise_rank0_error(metadata.error)
            if metadata.done:
                break

            name = metadata.name
            shape = metadata.shape
            dtype = metadata.dtype

            if name is None or shape is None or dtype is None:
                raise RuntimeError("Received incomplete broadcast metadata.")
            if name in broadcast_names:
                raise ValueError(f"Duplicate checkpoint key maps to '{name}'.")
            broadcast_names.add(name)
            if (
                (
                    (cpu_load_param_name is not None and name in cpu_load_param_name)
                    or _param_larger_than(shape, dtype, max_load_broadcast_size=max_load_broadcast_size)
                )
                and name in parameter_names_to_load
                and (parallel_plan is not None and parallel_plan._get_shard_parameter_groupname(name) is not None)
            ):
                _chunk_and_broadcast_and_dispatch(name, shape, dtype, tensor)
            else:
                _broadcast_and_dispatch(name, shape, dtype, tensor)

        if global_rank == 0:
            del state_dict_iterator

        empty_cache()

    # --- Flush converter (broadcast any finalized tensors) ---
    if converter is not None:
        finalize_error = None
        finalized = []
        if global_rank == 0:
            try:
                finalized = converter.finalize()
            except Exception as exc:
                finalize_error = _rank0_error_payload(exc)
        finalize_status = [finalize_error]
        dist.broadcast_object_list(finalize_status, src=0)
        if finalize_status[0] is not None:
            _raise_rank0_error(finalize_status[0])
        fin_count_tensor = torch.tensor(
            [len(finalized)],
            dtype=torch.int64,
            device=torch_device if torch_device.type != "cpu" else torch.device("cpu"),
        )
        dist.broadcast(fin_count_tensor, src=0)
        fin_count = int(fin_count_tensor.item())

        for i in range(fin_count):
            if global_rank == 0:
                try:
                    result = finalized[i]
                    # Same post-converter PEFT override as the streaming loop
                    # above -- finalize() may emit merged keys after every shard
                    # has been read, e.g. the last gate/up pair for the
                    # Qwen3-MoE per-expert -> fused converter.
                    fin_name = _apply_peft_override(result.name)
                    metadata = BroadcastMetadata(False, fin_name, result.tensor.shape, result.tensor.dtype)
                    tensor = result.tensor
                except Exception as exc:
                    metadata = BroadcastMetadata(True, None, None, None, _rank0_error_payload(exc))
                    tensor = None
            else:
                metadata = BroadcastMetadata(False, None, None, None)
                tensor = None

            metadata_list = [metadata]
            dist.broadcast_object_list(metadata_list, src=0)
            metadata = metadata_list[0]

            if metadata.error is not None:
                _raise_rank0_error(metadata.error)
            name = metadata.name
            shape = metadata.shape
            dtype = metadata.dtype
            if name is None or shape is None or dtype is None:
                raise RuntimeError("Received incomplete broadcast metadata from finalize.")
            if name in broadcast_names:
                raise ValueError(f"Duplicate checkpoint key maps to '{name}'.")
            broadcast_names.add(name)
            _broadcast_and_dispatch(name, shape, dtype, tensor)

    if is_peft_model and adapter_path:
        # Rank-0 reads the PEFT-format adapter file (natively, no peft import)
        # and broadcasts each tensor to all ranks. The runtime plan is forwarded
        # so EP-sharded LoRA tensors (registered by
        # ``_extend_plan_for_moe_lora_independent`` for ``LoraIndependentExperts``)
        # get sliced from the disk-side ``[E, ...]`` shape down to the local
        # ``[E_local, ...]`` shape inside ``_dispatch_parameter`` before the
        # DTensor ``.copy_()`` -- without this the copy asserts on a global-shape
        # mismatch (the ep_size=2 + ``mode=="independent"`` failure mode).
        from veomni.lora.weight_loading import rank0_load_and_broadcast_lora_weights

        rank0_load_and_broadcast_lora_weights(
            model,
            adapter_path,
            init_device,
            dtensor_factory,
            parameter_names_to_load=parameter_names_to_load,
            parallel_plan=parallel_plan,
        )

    post_process_after_weight_loading(
        model, buffer_dict, parameter_names_to_load, dtensor_factory, dtensor_to_cpu=dtensor_to_cpu
    )

    fqn_to_index_mapping = kwargs.get("fqn_to_index_mapping")
    if fqn_to_index_mapping is not None:
        from veomni.models.checkpoint.convert import prepare_fqn_to_index_mapping_for_model

        prepare_fqn_to_index_mapping_for_model(model, fqn_to_index_mapping)


def tie_word_embeddings_if_requested(model: Union["nn.Module", "PreTrainedModel"]) -> bool:
    """Re-attach the output head to the input embedding when the config asks for it.

    ``to_empty()`` (and building on meta) leaves a tied pair as two independent
    storages, so the embedding and head have to be re-pointed at one tensor. This
    is the single implementation both load paths use — ``post_process_after_weight_loading``
    (meta / FSDP) and ``CustomizedModelingLoader.load_model`` (eager) — because a
    divergence between them is how one path ties and the other crashes.

    A model with no output head is skipped, not treated as an error. That is the
    normal shape of a SeedOmni backbone (``Qwen3Llm``, ``Qwen3MoeLlm``): it owns
    only the decoder, and the vocabulary half — where the one real tie lives —
    is a separate module. Their ``get_output_embeddings()`` returns ``None``, and
    assigning to ``None._parameters`` used to raise.

    A tied ``TextEncoder`` still takes this path: it reports ``embed_tokens`` as
    its output head when ``tie_word_embeddings`` is set (see
    ``TextEncoder.get_output_embeddings``), so the assignment is a harmless
    self-assignment that keeps the pair pointing at one tensor.

    Returns whether an assignment was made.
    """
    # Nested multimodal layouts can disable tying on either side (InternVL on
    # inner, Qwen3VLMoe on outer with inner silent), so AND both. Treat unset as
    # True so a silent side does not override an explicit True, but require at
    # least one side to set the flag -- if neither does, default to False
    # (matches HF v5).
    text_config = (
        model.config.get_text_config(decoder=True) if hasattr(model.config, "get_text_config") else model.config
    )
    if not (hasattr(model.config, "tie_word_embeddings") or hasattr(text_config, "tie_word_embeddings")):
        return False
    if not getattr(model.config, "tie_word_embeddings", True):
        return False
    if not getattr(text_config, "tie_word_embeddings", True):
        return False

    output_embeddings = model.get_output_embeddings()
    if output_embeddings is None:
        # No vocabulary head on this module: nothing to tie.
        return False
    input_embeddings = model.get_input_embeddings()
    output_embeddings._parameters["weight"] = input_embeddings._parameters["weight"]
    return True


def post_process_after_weight_loading(
    model: Union["nn.Module", "PreTrainedModel"],
    buffer_dict,
    parameter_names_left: Optional[set[str]] = None,
    dtensor_factory: Optional[Callable[["torch.Tensor", Any, Any], "torch.Tensor"]] = None,
    dtensor_to_cpu: bool = False,
):
    """
    shared logic after weight loading that handles buffer, missing weight keys and tied embedding weights.
    """
    parameter_names_left = parameter_names_left or set()

    if is_qwen4_exp_config(getattr(model, "config", None)):
        missing_gdn = sorted(name for name in parameter_names_left if is_qwen4_gdn_parameter(name))
        if missing_gdn:
            raise RuntimeError(f"Qwen4 checkpoint is missing required FP32 GDN parameters: {missing_gdn}")

    for name, buffer in buffer_dict.items():
        _dispatch_buffer(model, name, buffer, dtensor_factory, dtensor_to_cpu=dtensor_to_cpu)
    if parameter_names_left:
        logger.info_rank0(f"Find missing key(s) in state dict: {parameter_names_left}, initialize them.")
        for name in sorted(parameter_names_left):
            _init_parameter(model, name, parameter_names_left=parameter_names_left)

    try:
        tie_word_embeddings_if_requested(model)
    except Exception as e:
        logger.info_rank0(f"Failed to tie embeddings: {e}")
        raise RuntimeError("Failed to tie input/output embeddings") from e


def _normalize_save_dtype(save_dtype: Optional[Union[str, "torch.dtype"]]) -> Optional["torch.dtype"]:
    if isinstance(save_dtype, str):
        try:
            save_dtype = getattr(torch, save_dtype)
        except AttributeError as exc:
            raise ValueError(f"Unknown save dtype: {save_dtype}") from exc

    if save_dtype is not None and not isinstance(save_dtype, torch.dtype):
        raise TypeError(f"save_dtype must be a torch.dtype, string, or None, got {type(save_dtype).__name__}")
    if save_dtype is not None and not save_dtype.is_floating_point:
        raise ValueError(f"save_dtype must be floating-point, got {save_dtype}")
    return save_dtype


def _resolve_save_dtype(tensor: "torch.Tensor", save_dtype: Optional["torch.dtype"]) -> "torch.dtype":
    if save_dtype is None or not tensor.is_floating_point():
        return tensor.dtype
    return save_dtype


def _get_tensor_save_size(tensor: "torch.Tensor", dtype: "torch.dtype", safe_serialization: bool) -> int:
    if safe_serialization:
        try:
            element_size = get_dtype_size(dtype)
        except KeyError as exc:
            raise ValueError(f"Unsupported dtype for safetensors serialization: {dtype}") from exc
    elif dtype == tensor.dtype:
        element_size = tensor.element_size()
    else:
        element_size = torch.empty((), dtype=dtype).element_size()
    return tensor.numel() * element_size


def _get_shard_info(
    state_dict: Dict[str, "torch.Tensor"],
    save_dtype: Optional[Union[str, "torch.dtype"]],
    shard_size: int,
    safe_serialization: bool,
    preserve_fp32_keys: Optional[set[str]] = None,
) -> Tuple[bool, int, Dict[str, str]]:
    """
    Gets the shard information, should be executed at rank 0.
    """
    save_dtype = _normalize_save_dtype(save_dtype)
    current_size, total_size = 0, 0
    current_shard, shard_list = [], []
    for name, tensor in state_dict.items():
        dtype = (
            tensor.dtype
            if preserve_fp32_keys and name in preserve_fp32_keys
            else _resolve_save_dtype(tensor, save_dtype)
        )
        tensor_size = _get_tensor_save_size(tensor, dtype, safe_serialization)
        if current_size != 0 and current_size + tensor_size > shard_size:
            total_size += current_size
            shard_list.append(current_shard)
            current_size = 0
            current_shard = []

        current_size += tensor_size
        current_shard.append(name)

    if current_size != 0:
        total_size += current_size
        shard_list.append(current_shard)

    weights_name = SAFE_WEIGHTS_NAME if safe_serialization else WEIGHTS_NAME
    num_shards = len(shard_list)
    weight_map = OrderedDict()
    is_sharded = None
    if num_shards == 1:
        is_sharded = False
        for name in shard_list[0]:
            weight_map[name] = weights_name
    else:
        is_sharded = True
        for shard_idx, shard in enumerate(shard_list):
            prefix, extension = weights_name.rsplit(".", maxsplit=1)
            file_name = f"{prefix}-{shard_idx + 1:05d}-of-{num_shards:05d}.{extension}"
            for name in shard:
                weight_map[name] = file_name

    return is_sharded, total_size, weight_map


def _cleanup_safetensors_temp(path: str) -> None:
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        pass
    except OSError as error:
        logger.warning("Could not remove temporary safetensors directory %s: %s", path, error)


def _save_legacy_safetensors(state_dict: Dict[str, "torch.Tensor"], path_to_save: "os.PathLike") -> None:
    """Write a single HF shard, staging locally when serialization reports ENOSYS."""
    destination_dir = os.path.dirname(os.path.abspath(path_to_save))
    destination_stage = tempfile.mkdtemp(prefix=".veomni-safetensors-", dir=destination_dir)
    temporary_path = os.path.join(destination_stage, "weights.safetensors")
    try:
        try:
            save_file(state_dict, temporary_path, metadata={"format": "pt"})
        except SafetensorError as error:
            # The Rust exception has no errno attribute; restrict retry to ENOSYS.
            if f"(os error {errno.ENOSYS})" not in str(error):
                raise
            logger.warning_once(
                "safetensors direct save returned ENOSYS; staging one shard in the local temporary directory"
            )
            stage_dir = tempfile.mkdtemp(prefix="veomni-safetensors-")
            try:
                local_path = os.path.join(stage_dir, "weights.safetensors")
                save_file(state_dict, local_path, metadata={"format": "pt"})
                permissions = stat.S_IMODE(os.stat(local_path).st_mode)
                temporary_path = os.path.join(destination_stage, "fallback.safetensors")
                descriptor = os.open(temporary_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, permissions)
                with os.fdopen(descriptor, "wb") as target, open(local_path, "rb") as source:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
            finally:
                _cleanup_safetensors_temp(stage_dir)
        os.replace(temporary_path, path_to_save)
    finally:
        _cleanup_safetensors_temp(destination_stage)


def _save_state_dict(
    state_dict: Dict[str, "torch.Tensor"],
    path_to_save: "os.PathLike",
    safe_serialization: bool,
    *,
    legacy_fuse_fallback: bool = False,
) -> None:
    """
    Save function.
    """
    if safe_serialization and legacy_fuse_fallback:
        _save_legacy_safetensors(state_dict, path_to_save)
    elif safe_serialization:
        save_file(state_dict, path_to_save, metadata={"format": "pt"})
    else:
        torch.save(state_dict, path_to_save)


@torch.no_grad()
def save_model_weights(
    output_dir: Union[str, "os.PathLike"],
    state_dict: Dict[str, "torch.Tensor"],
    global_rank: Optional[int] = None,
    save_dtype: Optional[Union[str, "torch.dtype"]] = "bfloat16",
    shard_size: int = 5_000_000_000,
    safe_serialization: bool = True,
    model_assets: Optional[Sequence["ModelAssets"]] = None,
    qwen4_gdn_fp32: bool = False,
    legacy_fuse_fallback: bool = False,
) -> None:
    """
    Saves full model weights. The model parameters should be either tensor or dtensor.

    If global_rank is given, it will assume it is executed on all ranks.
    """
    if legacy_fuse_fallback and global_rank is not None:
        raise ValueError("legacy_fuse_fallback requires a rank-0-only export")
    if output_dir.startswith("hdfs://"):
        hdfs_dir = output_dir
        hdfs_upper_dir = output_dir.rstrip("/")
        hdfs_upper_dir = hdfs_upper_dir[: hdfs_upper_dir.rfind("/")]
        output_dir = get_cache_dir(output_dir)
    else:
        hdfs_dir = None

    os.makedirs(output_dir, exist_ok=True)
    save_dtype = _normalize_save_dtype(save_dtype)
    if qwen4_gdn_fp32 or has_qwen4_exp_assets(model_assets):
        qwen4_config = next((asset for asset in model_assets or () if is_qwen4_exp_config(asset)), None)
        validate_qwen4_gdn_pairs(state_dict, qwen4_config)
        invalid = [
            name
            for name, tensor in state_dict.items()
            if is_qwen4_gdn_parameter(name) and tensor.dtype != torch.float32
        ]
        if invalid:
            raise RuntimeError(f"Cannot export non-FP32 Qwen4 GDN parameters without explicit migration: {invalid}")
    elif not any(getattr(asset, "model_type", None) for asset in model_assets or ()) and any(
        is_qwen4_gdn_parameter(name)
        and tensor.is_floating_point()
        and _resolve_save_dtype(tensor, save_dtype) != tensor.dtype
        for name, tensor in state_dict.items()
    ):
        logger.warning_rank0(
            "GDN model identity is unknown; provide Qwen4 model assets or qwen4_gdn_fp32 to preserve precision."
        )
    preserve_fp32_keys = (
        {name for name in state_dict if is_qwen4_gdn_parameter(name)}
        if qwen4_gdn_fp32 or preserve_qwen4_gdn_fp32(model_assets)
        else set()
    )
    is_sharded, total_size, weight_map = _get_shard_info(
        state_dict, save_dtype, shard_size, safe_serialization, preserve_fp32_keys
    )
    full_state_dict = OrderedDict()
    prev_file_name = None
    for name, tensor in state_dict.items():
        if hasattr(tensor.data, "full_tensor"):  # dtensor
            tensor = tensor.data.full_tensor()
        else:
            tensor = tensor.data

        target_dtype = tensor.dtype if name in preserve_fp32_keys else _resolve_save_dtype(tensor, save_dtype)
        if tensor.dtype != target_dtype:
            tensor = tensor.to(dtype=target_dtype)

        if prev_file_name is not None and weight_map[name] != prev_file_name:
            if global_rank is None or global_rank == 0:
                _save_state_dict(
                    full_state_dict,
                    os.path.join(output_dir, prev_file_name),
                    safe_serialization,
                    legacy_fuse_fallback=legacy_fuse_fallback,
                )
                full_state_dict = OrderedDict()

            empty_cache()
            if global_rank is not None and dist.is_initialized():  # avoid process hanging
                synchronize()
                dist.barrier()

        if global_rank is None or global_rank == 0:
            full_state_dict[name] = tensor.detach().cpu()

        prev_file_name = weight_map[name]
        del tensor

    if global_rank is None or global_rank == 0:
        if len(full_state_dict):
            _save_state_dict(
                full_state_dict,
                os.path.join(output_dir, prev_file_name),
                safe_serialization,
                legacy_fuse_fallback=legacy_fuse_fallback,
            )

        if is_sharded:
            index = {
                "metadata": {"total_size": total_size},
                "weight_map": weight_map,
            }
            index_file = SAFE_WEIGHTS_INDEX_NAME if safe_serialization else WEIGHTS_INDEX_NAME
            with open(os.path.join(output_dir, index_file), "w", encoding="utf-8") as f:
                content = json.dumps(index, indent=2, sort_keys=True) + "\n"
                f.write(content)

            logger.info(f"Model weight splits saved in {output_dir}.")
        else:
            logger.info(f"Model weights saved at {os.path.join(output_dir, prev_file_name)}.")

        if model_assets is not None:
            for model_asset in model_assets:
                if hasattr(model_asset, "save_pretrained"):
                    model_asset.save_pretrained(output_dir)
                else:
                    logger.warning(f"Model asset {model_asset} should implement `save_pretrained`.")

        if hdfs_dir is not None:
            copy(output_dir, hdfs_upper_dir)
            logger.info(f"Model weights uploaded to {hdfs_dir}.")


def save_model_assets(output_dir: Union[str, "os.PathLike"], model_assets: Sequence["ModelAssets"]):
    """Save tokenizer / config / processor assets next to the weight shards."""
    if output_dir.startswith("hdfs://"):
        hdfs_dir = output_dir
        hdfs_upper_dir = output_dir.rstrip("/")
        hdfs_upper_dir = hdfs_upper_dir[: hdfs_upper_dir.rfind("/")]
        output_dir = get_cache_dir(output_dir)
    else:
        hdfs_dir = None

    for model_asset in model_assets:
        if hasattr(model_asset, "save_pretrained"):
            model_asset.save_pretrained(output_dir)
        else:
            logger.warning(f"Model asset {model_asset} should implement `save_pretrained`.")

    if hdfs_dir is not None:
        copy(output_dir, hdfs_upper_dir)
        logger.info(f"Model config and tokenizer uploaded to {hdfs_dir}.")


class GradientCheckpointingLayer(nn.Module):
    """Base class for layers with gradient checkpointing.

    This class enables gradient checkpointing functionality for a layer. By default, gradient checkpointing is disabled
    (`gradient_checkpointing = False`). When `model.set_gradient_checkpointing()` is called, gradient checkpointing is
    enabled by setting `gradient_checkpointing = True` and assigning a checkpointing function to `_gradient_checkpointing_func`.

    Important:

        When using gradient checkpointing with `use_reentrant=True`, inputs that require gradients (e.g. hidden states)
        must be passed as positional arguments (`*args`) rather than keyword arguments to properly propagate gradients.

        Example:

            ```python
            >>> # Correct - hidden_states passed as positional arg
            >>> out = self.layer(hidden_states, attention_mask=attention_mask)

            >>> # Incorrect - hidden_states passed as keyword arg
            >>> out = self.layer(hidden_states=hidden_states, attention_mask=attention_mask)
            ```
    """

    gradient_checkpointing = False

    def __call__(self, *args, **kwargs):
        if self.gradient_checkpointing and self.training:
            return self._gradient_checkpointing_func(partial(super().__call__, **kwargs), *args)
        return super().__call__(*args, **kwargs)
