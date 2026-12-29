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


import types
from collections.abc import Collection, Mapping, Sequence
from contextlib import nullcontext
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed._tensor import Shard
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule
from torch.distributed.tensor.parallel import parallelize_module
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import noop_context_fn

from ..arguments import MixedPrecisionConfig
from ..arguments.arguments_types import (
    DEFAULT_HCCL_REDUCE_SCATTER_MIN_BYTES,
    normalize_low_precision_all_gather,
    validate_expert_fsdp_shard_dim,
    validate_low_precision_reduce_scatter_comm,
)
from ..models import load_model_weights, load_model_weights_ep_sharded, rank0_load_and_broadcast_weights
from ..models.qwen4_gdn_precision import (
    expected_qwen4_gdn_layer_ids,
    is_qwen4_exp_config,
    qwen4_gdn_modules,
    qwen4_gdn_parameters,
)
from ..ops.qat._hardware import reject_qat_without_native_bf16
from ..utils import logging, recompute_utils
from ..utils.device import IS_NPU_AVAILABLE, get_device_id, get_device_type
from .checkpoint import CheckpointFunction
from .fsdp2.grad_scaling import configure_singleton_gradient_scaling
from .fsdp2.reduce_scatter import (
    ReduceScatterTransportPolicy,
    register_fp32_reduce_scatter_with_low_precision_transport,
)
from .parallel_plan import ParallelPlan, get_runtime_parallel_plan
from .parallel_state import get_parallel_state
from .torch_compile import CompileConfig, compile_decoder_blocks, validate_compile_runtime
from .utils import check_fqn_match, sort_fqn_by_submodule_first


logger = logging.get_logger(__name__)


def _reset_hf_initialized_flag(module: nn.Module) -> None:
    if hasattr(module, "_is_hf_initialized"):
        module._is_hf_initialized = False
    for child in module.children():
        _reset_hf_initialized_flag(child)


def to_empty_preserving_spec_info(model: nn.Module, device: str | torch.device) -> None:
    """``model.to_empty(device)`` preserving ``param.spec_info`` set by ``ParallelPlan``."""
    spec_infos = {
        name: spec_info for name, param in model.named_parameters() if (spec_info := getattr(param, "spec_info", None))
    }
    model.to_empty(device=device)
    if not spec_infos:
        return
    for name, param in model.named_parameters():
        if name in spec_infos:
            param.spec_info = spec_infos[name]


def _to_empty_preserving_nonpersistent_buffers(
    model: nn.Module, device: str, preserve_persistent_buffers: bool = False
) -> None:
    """Materialize parameters without discarding config-derived buffers.

    ``init_empty_weights()`` patches ``register_parameter`` only, so a
    meta-initialized model still holds real buffer values -- and ``to_empty()``
    replaces every one of them with uninitialized memory. Snapshot them across it
    instead, on the random-init path as much as the resume path: distributed
    checkpoints restore ``state_dict()``, which excludes ``persistent=False``,
    and HF's ``_init_weights`` recomputes a rope table only for a module that
    exposes ``original_inv_freq``. Buffers outside that shape -- Gemma3's
    per-layer-type ``{type}_inv_freq`` and its ``embed_scale``, the Omni audio
    tower's sinusoidal ``positional_embedding`` -- have nothing else to restore
    them. Persistent buffers are preserved for random initialization and left
    to the loader during checkpoint recovery. Shared registration aliases follow
    ``to_empty`` semantics and are not reconstructed by this helper.
    """
    buffers = []
    for module in model.modules():
        names = module._buffers.keys() if preserve_persistent_buffers else module._non_persistent_buffers_set
        for name in names:
            buffer = module._buffers.get(name)
            if buffer is None:
                continue
            if buffer.is_meta:
                # A buffer derived from a parameter (``self.weight.detach()``) is
                # on meta like the parameter, and holds nothing to copy out of.
                # No model does this today; say so rather than let ``to_empty()``
                # leave uninitialized memory behind unannounced.
                logger.warning_rank0(
                    f"Buffer {name!r} on {type(module).__name__} is on meta and cannot be "
                    "preserved across materialization; it will hold uninitialized memory unless init_weights() sets it."
                )
                continue
            buffers.append((module, name, buffer.detach().clone()))

    # Buffers first, then materialize through the spec_info-preserving helper:
    # the plan runs before this load, so its metadata has to survive it.
    to_empty_preserving_spec_info(model, device)

    for module, name, buffer in buffers:
        materialized_buffer = module._buffers[name]
        materialized_buffer.copy_(buffer.to(device=materialized_buffer.device, dtype=materialized_buffer.dtype))


def _has_extra_parallel_plan(model: nn.Module) -> bool:
    """True when the model's parallel plan shards tensors on an active ExtraParallel dimension.

    The question both ExtraParallel guards below actually need to ask. A plan is
    a property of the *model*, unlike ``ParallelState.any_extra_parallel_enabled``,
    which only says an ExtraParallel dim exists in the mesh — and a mesh dim is
    inherited by every sub-module of a SeedOmni V2 config, including the ones that
    have no experts or declare a different ExtraParallel axis (e.g. ``emb`` while
    only ``ep`` is enabled).
    """
    plan = get_runtime_parallel_plan(model)
    extra_plan = getattr(plan, "extra_parallel_plan", None) if plan is not None else None
    if not extra_plan:
        return False
    planned_dims = {para for para, entries in extra_plan.items() if entries}
    if not planned_dims:
        return False
    parallel_state = get_parallel_state()
    if hasattr(parallel_state, "extra_parallel_enabled") and getattr(
        parallel_state, "any_extra_parallel_enabled", False
    ):
        return any(
            parallel_state.extra_parallel_enabled(para)
            for para in planned_dims
            if para in getattr(parallel_state, "extra_parallel_sizes", ())
        )
    return True


def _hf_loading_models(model, weights_path, should_skip_hf_weight_load, module_skip_hf_weight_load):
    """Identify modules whose HF weights will be loaded by the materializer."""
    if weights_path is None:
        return ()
    if not isinstance(weights_path, Mapping):
        return () if should_skip_hf_weight_load else (model,)
    children = dict(model.named_children())
    skip_map = module_skip_hf_weight_load or {}
    return tuple(
        children[name]
        for name, path in weights_path.items()
        if name in children and path is not None and not skip_map.get(name, should_skip_hf_weight_load)
    )


def _materialize_and_load_weights(
    model: nn.Module,
    weights_path: Optional[str | Mapping[str, str]],
    materialize_device: str,
    *,
    should_skip_hf_weight_load: bool,
    is_peft_model: bool,
    adapter_path: Optional[str],
    broadcast_from_rank0: bool,
    cpu_load_param_name: Optional[List[str]] = None,
    max_load_broadcast_size: float = 20.0,
    fqn_to_index_mapping: Optional[dict] = None,
    extra_parallel_stream_load: bool = False,
    module_skip_hf_weight_load: Optional[Mapping[str, bool]] = None,
    module_is_peft_model: Optional[Mapping[str, bool]] = None,
    module_adapter_path: Optional[Mapping[str, Optional[str]]] = None,
) -> None:
    """Move meta-initialized parameters onto a real device and fill them in.

    Shared by the FSDP2 and DDP paths: both build the model on ``meta`` and are
    the only place that materializes it, so the choice between random init, an
    HF snapshot and a checkpoint resume has to be made identically for each.

    ``weights_path`` is ``None`` (random init), a single HF snapshot for the
    whole ``model``, or a ``{child_name: snapshot_path}`` mapping for a composed
    model whose children each have their own split-checkpoint subfolder (SeedOmni
    ``fsdp_scope='model'``). Per-child skip / LoRA flags override the scalars
    when the mapping form is used.
    """
    if isinstance(weights_path, Mapping):
        children = dict(model.named_children())
        missing = [name for name in weights_path if name not in children]
        if missing:
            raise KeyError(
                f"weights_path mapping has unknown child module(s) {missing}; model children are {sorted(children)}."
            )
        skip_map = dict(module_skip_hf_weight_load or {})
        peft_map = dict(module_is_peft_model or {})
        adapter_map = dict(module_adapter_path or {})
        for name, path in weights_path.items():
            _materialize_and_load_weights(
                children[name],
                path,
                materialize_device,
                should_skip_hf_weight_load=bool(skip_map.get(name, should_skip_hf_weight_load)),
                is_peft_model=bool(peft_map.get(name, is_peft_model)),
                adapter_path=adapter_map.get(name, adapter_path),
                broadcast_from_rank0=broadcast_from_rank0,
                cpu_load_param_name=cpu_load_param_name,
                max_load_broadcast_size=max_load_broadcast_size,
                fqn_to_index_mapping=fqn_to_index_mapping,
                extra_parallel_stream_load=extra_parallel_stream_load,
            )
        leftover_meta = [
            name
            for name, child in children.items()
            if name not in weights_path and any(param.is_meta for param in child.parameters())
        ]
        if leftover_meta:
            raise ValueError(
                "weights_path mapping left meta-initialized children unmaterialized: "
                f"{leftover_meta}; mapped={sorted(weights_path)}."
            )
        return
    # A full non-LoRA checkpoint will overwrite the model, so its resume path can
    # skip expensive HF weight materialization. LoRA checkpoints are trainable-only
    # and still need the HF base weights.
    if should_skip_hf_weight_load and is_peft_model:
        raise ValueError(
            "should_skip_hf_weight_load=True is incompatible with LoRA/PEFT models: the checkpoint is "
            "trainable-only and the frozen base must still be loaded from weights_path."
        )

    if weights_path is None or should_skip_hf_weight_load:
        if should_skip_hf_weight_load:
            logger.info_rank0(
                "Skipping pretrained weight load for checkpoint resume; "
                "parameters will be restored from the distributed checkpoint."
            )
        # Preserve non-persistent buffers on the random-init path too: HF's
        # ``_init_weights`` recomputes only rope tables shaped the way it expects,
        # so the rest would train on whatever ``to_empty()`` left behind.
        _to_empty_preserving_nonpersistent_buffers(
            model, materialize_device, preserve_persistent_buffers=not should_skip_hf_weight_load
        )
        _reset_hf_initialized_flag(model)
        # Random init is unnecessary when the checkpoint will overwrite every parameter.
        if not should_skip_hf_weight_load:
            model.init_weights()
        if fqn_to_index_mapping is not None:
            from veomni.models.checkpoint.convert import prepare_fqn_to_index_mapping_for_model

            prepare_fqn_to_index_mapping_for_model(model, fqn_to_index_mapping)
        return

    from torch.distributed.tensor import distribute_tensor

    logger.info_rank0(f"starting to load model weights from {weights_path}...")
    if is_peft_model:
        if adapter_path is not None:
            logger.info_rank0(f"also loading lora adapter weights from {adapter_path}...")
        else:
            logger.info_rank0("also init peft model lora weights...")

    if broadcast_from_rank0:
        logger.info_rank0("Loading model weights from disk on rank0 then broadcasting to other ranks...")
        rank0_load_and_broadcast_weights(
            model,
            weights_path,
            materialize_device,
            dtensor_factory=distribute_tensor,
            cpu_load_param_name=cpu_load_param_name,
            max_load_broadcast_size=max_load_broadcast_size,
            is_peft_model=is_peft_model,
            adapter_path=adapter_path,
            fqn_to_index_mapping=fqn_to_index_mapping,
        )
    else:
        _dt_local_split = partial(distribute_tensor, src_data_rank=None)
        if extra_parallel_stream_load and _has_extra_parallel_plan(model):
            # Opt-in fast/low-memory path for large MoE checkpoints: each rank
            # reads only its ExtraParallel dim-0 slice of the expert tensors
            # straight from the checkpoint (see ``load_model_weights_ep_sharded``).
            # Only valid on the every-rank-reads (non-broadcast) path. An
            # unsupported *checkpoint* still raises ``NotImplementedError``, which
            # we surface directly rather than silently falling back -- an opt-in
            # flag that quietly degrades is hard to reason about.
            logger.info_rank0(
                "Loading model weights via per-rank ExtraParallel-slice streaming (extra_parallel_stream_load)..."
            )
            load_model_weights_ep_sharded(
                model,
                weights_path,
                materialize_device,
                dtensor_factory=_dt_local_split,
                is_peft_model=is_peft_model,
                adapter_path=adapter_path,
                fqn_to_index_mapping=fqn_to_index_mapping,
            )
        else:
            if extra_parallel_stream_load:
                # The flag is set once for a whole run, but this helper runs once
                # per model -- once per OmniModule under SeedOmni V2 -- and a model
                # with no ExtraParallel plan (vision encoder, VAE, connector) has
                # no expert tensors to stream. Skipping is not a silent degrade:
                # there was never a fast path to take here, and refusing instead
                # would make the flag unusable for any heterogeneous model whose
                # MoE backbone wants it.
                logger.info_rank0(
                    "Ignoring extra_parallel_stream_load for a model with no ExtraParallel parallel_plan."
                )
            logger.info_rank0("Every rank would read weights from disk and expect this to be slow!")
            load_model_weights(
                model,
                weights_path,
                materialize_device,
                dtensor_factory=_dt_local_split,
                is_peft_model=is_peft_model,
                adapter_path=adapter_path,
                fqn_to_index_mapping=fqn_to_index_mapping,
            )


def _veomni_shard_placement_fn(param: "nn.Parameter") -> Optional[Shard]:
    """``fully_shard(..., shard_placement_fn=...)`` hook: shard on a model-chosen
    dimension instead of the FSDP2 default ``Shard(0)``.

    A model opts a specific parameter in by tagging it with a
    ``_veomni_fsdp_shard_dim`` attribute in its own ``__init__`` (e.g. DeepSeek-V4's
    compressor/indexer ``position_bias`` -- shape ``(compress_rate, head_dim*k)``
    where ``compress_rate`` can be as small as 4, but the trailing dim is a large,
    reliably-divisible power of 2). Sharding such a param on dim-0 across a large
    FSDP world leaves most ranks with a genuinely empty local shard; redirecting it
    to a dimension that divides evenly avoids that at no memory cost. Returning
    ``None`` for untagged params keeps the FSDP2 default (``Shard(0)``).
    """
    dim = getattr(param, "_veomni_fsdp_shard_dim", None)
    return Shard(dim) if dim is not None else None


def _move_buffers_to_device(model: nn.Module, device: str) -> None:
    """Place every buffer on ``device``.

    ``CPUOffloadPolicy`` only offloads parameters, gradients and optimizer states:
    ``fully_shard`` puts buffers on the FSDP device once at wrap time and never stages
    them again. Meta init defers that move, so a CPU materialization leaves buffers such
    as the DeepSeek-V4 hash-router ``tid2eid`` table or rotary ``inv_freq`` on CPU while
    the activations are on the accelerator.
    """
    for module in model.modules():
        for name, buffer in module._buffers.items():
            if buffer is not None and buffer.device.type != device:
                module._buffers[name] = buffer.to(device)


def _can_shard_extra_parallel_dim0(
    model: "nn.Module",
    parallel_plan: Optional["ParallelPlan"],
    para_name: str,
    para_fsdp_size: int,
) -> bool:
    """Return whether the extra-parallel group supports whole-expert FSDP shards.

    Require at least one 3D expert stack and a dim-0 parallel plan. This is
    also the layout DistributedMuon recognizes as ``moe_local_3d``. Every
    matched parameter, including 2D biases, must divide the FSDP mesh on dim
    0 because the placement applies to the entire wrapped module.

    Plan keys are glob patterns resolved by ``check_fqn_match``. Use the
    runtime plan so PEFT-prefixed parameter names match as well.
    """
    if parallel_plan is None or not parallel_plan.extra_parallel_plan:
        return False
    para_plan = parallel_plan.extra_parallel_plan.get(para_name)
    if not para_plan:
        return False

    matched = 0
    expert_stacks = 0
    for fqn, param in model.named_parameters():
        for fqn_pattern, shard in para_plan.items():
            if not check_fqn_match(fqn_pattern, fqn):
                continue
            matched += 1
            if shard.dim != 0:
                logger.warning_rank0(
                    f"[expert FSDP Shard(0)] {para_name}: {fqn!r} is sliced on dim {shard.dim}; "
                    "Shard(0) only lines up with a dim-0 plan."
                )
                return False
            # ParallelPlan.apply already cut dim 0 down to the local expert count.
            if param.shape[0] % para_fsdp_size != 0:
                logger.warning_rank0(
                    f"[expert FSDP Shard(0)] {para_name}: {fqn!r} dim-0 ({param.shape[0]}) is not "
                    f"divisible by {para_name}_fsdp size {para_fsdp_size}."
                )
                return False
            if param.ndim == 3:
                expert_stacks += 1
            break

    if matched == 0:
        logger.warning_rank0(
            f"[expert FSDP Shard(0)] {para_name}: no parameter matched the plan patterns {sorted(para_plan)}."
        )
        return False
    if expert_stacks == 0:
        logger.warning_rank0(
            f"[expert FSDP Shard(0)] {para_name}: the plan holds no 3D expert stack, "
            "so whole-expert sharding is not applicable."
        )
        return False
    return True


def _is_fsdp_wrap_target(fqn: str, class_name: str, targets: Collection[str]) -> bool:
    """Whether ``fqn`` / ``class_name`` should be an FSDP wrap unit.

    A bare name (``LlamaDecoderLayer``, the HF convention) matches that class
    anywhere in the tree. A scoped name (``janus_text_encoder.Embedding``)
    matches it only under that child: ``fqn == prefix`` or
    ``fqn.startswith(prefix + ".")``.

    Scoping exists because a class name alone is ambiguous on a composed model.
    ``Embedding`` is a legitimate wrap unit under a child that reads the weight
    only through the embedding's own forward, but wrapping the same class under the
    VQVAE makes ``JanusVQVAEVectorQuantizer.forward`` read a sharded codebook —
    it touches ``self.embedding.weight`` directly, never through the
    embedding's own ``__call__``, so no unshard hook fires.
    """
    for target in targets:
        if not isinstance(target, str):
            continue
        prefix, _, name = target.rpartition(".")
        if name != class_name:
            continue
        if not prefix:
            return True
        if fqn == prefix or fqn.startswith(prefix + "."):
            return True
    return False


def _fsdp_target_classes(model, basic_modules, expert_fp32_wgrad):
    classes = set(getattr(model, "_no_split_modules", None) or []) | set(basic_modules or [])
    if expert_fp32_wgrad:
        # The VLM root may not expose the text model's own no-split modules.
        classes.add("Qwen4ExpTextDecoderLayer")
    return classes


def _finish_without_fsdp_wrap(
    model: "nn.Module",
    weights_path: Optional[str | Mapping[str, str]],
    parallel_state,
    fqn2spec_info,
    should_skip_hf_weight_load: bool,
    kwargs: Dict[str, Any],
) -> "nn.Module":
    """Materialize and load a model whose only parallelism is its ExtraParallel plan.

    The plan and the wrap shard different things: the plan splits a dimension
    for *compute* (tokens are routed to the rank holding their expert or table
    rows), while FSDP splits for *storage* and all-gathers the parameter back.
    Only the second shards away gradients and optimizer state, which is why it
    can be dropped when there are none.

    Two consequences bound where this mode applies. Dropping the wrap leaves the
    ``<para>_fsdp`` axis unsharded, so ``<para>_size`` must already span the shard
    axis (``<para>_fsdp_size == 1``). And because FSDP2's ``MixedPrecisionPolicy``
    is skipped along with the wrap, ``mixed_precision.enable`` must be ``False``
    (otherwise ``model.float()`` would leave parameters in FP32 with no cast back
    to the compute dtype).
    """
    if not parallel_state.extra_parallel_only:
        raise ValueError(
            "extra_parallel_only=True requires the active ParallelState to be initialized with "
            "extra_parallel_only=True (via AcceleratorConfig.fsdp_config.extra_parallel_only)."
        )
    for para in parallel_state.extra_parallel_names:
        if not parallel_state.extra_parallel_enabled(para):
            continue
        para_fsdp_size = parallel_state.extra_parallel_fsdp_size(para)
        if para_fsdp_size != 1:
            raise ValueError(
                f"fsdp_config.extra_parallel_only requires {para}_fsdp_size=1, got {para_fsdp_size}. "
                f"Set {para}_size to the dp_shard size."
            )

    sharded_bytes = replicated_bytes = 0
    for fqn, param in model.named_parameters():
        spec_info = (fqn2spec_info or {}).get(fqn)
        size = param.numel() * param.element_size()
        if spec_info is not None and isinstance(spec_info.placement, Shard):
            sharded_bytes += size
        else:
            replicated_bytes += size
    logger.info_rank0(
        "ExtraParallel only: skipping the FSDP2 wrap. "
        f"{sharded_bytes / 1024**3:.2f} GiB/rank sharded by plan; "
        f"{replicated_bytes / 1024**3:.2f} GiB replicated per rank."
    )

    enable_fsdp_cpu_offload = kwargs.pop("enable_fsdp_offload", False) or bool(
        getattr(getattr(model, "config", None), "cpu_offload", False)
    )
    if enable_fsdp_cpu_offload:
        raise ValueError(
            "fsdp_config.offload cannot be combined with fsdp_config.extra_parallel_only: "
            "CPU offload relies on FSDP2 pre-forward hooks to stage weights onto the accelerator."
        )
    model._fsdp_cpu_offload_enabled = False
    assert kwargs.get("init_device") == "meta", "Please use init_device: meta for FSDP2"
    materialize_device = get_device_type()

    _materialize_and_load_weights(
        model,
        weights_path,
        materialize_device,
        should_skip_hf_weight_load=should_skip_hf_weight_load,
        is_peft_model=kwargs.pop("is_peft_model", False),
        adapter_path=kwargs.pop("adapter_path", None),
        broadcast_from_rank0=bool(kwargs.get("broadcast_model_weights_from_rank0")),
        cpu_load_param_name=kwargs.get("cpu_load_param_name", None),
        max_load_broadcast_size=kwargs.get("max_load_broadcast_size", 20.0),
        fqn_to_index_mapping=kwargs.get("fqn_to_index_mapping"),
        extra_parallel_stream_load=bool(kwargs.get("extra_parallel_stream_load")),
        module_skip_hf_weight_load=kwargs.pop("module_skip_hf_weight_load", None),
        module_is_peft_model=kwargs.pop("module_is_peft_model", None),
        module_adapter_path=kwargs.pop("module_adapter_path", None),
    )

    _divide_extra_parallel_grads_like_fsdp(model, parallel_state, fqn2spec_info)
    return model


def _divide_extra_parallel_grads_like_fsdp(model: "nn.Module", parallel_state, fqn2spec_info) -> None:
    """Divide non-persistent plan-sharded grads by ``extra_parallel_gradient_divide_factor``.

    Matches FSDP2's ``set_gradient_divide_factor``; persistent params are skipped
    because their own backward operator already divides.
    """
    for fqn, param in model.named_parameters():
        spec_info = (fqn2spec_info or {}).get(fqn)
        if not param.requires_grad or spec_info is None or not isinstance(spec_info.placement, Shard):
            continue
        if spec_info.persistent_fsdp_shard_dim is not None:
            continue
        para = spec_info.para_name
        if not parallel_state.extra_parallel_enabled(para):
            continue
        factor = parallel_state.extra_parallel_gradient_divide_factor(para)
        if factor > 1:
            param.register_hook(lambda grad, factor=factor: grad / factor)


def _fsdp_reduce_scatter_size(mesh) -> int:
    """Size of the FSDP reduce-scatter axis (innermost dim on 2D HSDP, sole dim on 1D)."""
    if mesh is None:
        return 1
    ndim = getattr(mesh, "ndim", 1)
    return int(mesh.size(ndim - 1) if ndim > 1 else mesh.size())


def _configure_extra_parallel_reduce_scatter(
    module: FSDPModule,
    gradient_divide_factor: float,
    *,
    reduce_scatter_size: int,
    mixed_precision: Optional[MixedPrecisionConfig] = None,
) -> None:
    """Use ``ReduceOp.SUM`` + local post-divide for multi-rank ExtraParallel FSDP2 units.

    When ``gradient_divide_factor != reduce_scatter_size`` (true whenever ``para_size > 1``),
    PyTorch defaults to ``_make_nccl_premul_sum(1 / factor)``, which silently zeroes BF16
    gradients on NCCL (``ncclRedOpCreatePreMulSum`` copies the low 2 bytes of the host FP32
    scalar, i.e. ``0x0000`` for every ``1 / 2^k``), disables NVLS, and fails on Gloo.
    Enabling ``set_force_sum_reduction_for_comms(True)`` switches to ``ReduceOp.SUM`` +
    ATen post-division. Must stay gated on ``reduce_scatter_size > 1``: singleton groups
    already divide in PyTorch's singleton copy branch and would otherwise divide twice.
    """
    module.set_gradient_divide_factor(gradient_divide_factor)
    if reduce_scatter_size <= 1:
        return
    if hasattr(module, "set_force_sum_reduction_for_comms"):
        module.set_force_sum_reduction_for_comms(True)
    elif (
        mixed_precision is not None
        and mixed_precision.enable
        and (mixed_precision.reduce_dtype or mixed_precision.param_dtype) == "bfloat16"
    ):
        from ..utils.device import IS_MLU_AVAILABLE, IS_NPU_AVAILABLE

        if not (IS_NPU_AVAILABLE or IS_MLU_AVAILABLE):
            raise RuntimeError(
                "BF16 gradient reduction over a multi-rank ExtraParallel reduce-scatter group "
                "requires FSDPModule.set_force_sum_reduction_for_comms (to avoid NCCL PreMulSum "
                "silently zeroing gradients). Upgrade PyTorch or set reduce_dtype='float32'."
            )


def _configure_fsdp_gradient_reduction(
    module: FSDPModule,
    *,
    gradient_divide_factor: float,
    reduce_scatter_size: int,
    use_low_precision_transport: bool,
    transport_reduction_scales: dict[nn.Module, float],
    mixed_precision: Optional[MixedPrecisionConfig] = None,
) -> None:
    if use_low_precision_transport:
        transport_reduction_scales[module] = 1.0 / gradient_divide_factor
    else:
        # Singleton, cross-node and unknown-placement groups keep native scaling.
        _configure_extra_parallel_reduce_scatter(
            module,
            gradient_divide_factor,
            reduce_scatter_size=reduce_scatter_size,
            mixed_precision=mixed_precision,
        )


def parallelize_model_fsdp2(
    model: "nn.Module",
    weights_path: Optional[str | Mapping[str, str]] = None,
    extra_parallel_only: bool = False,
    enable_reshard_after_forward: bool = True,
    mixed_precision: MixedPrecisionConfig = MixedPrecisionConfig(enable=True),  # noqa
    basic_modules: Optional[List[str]] = None,
    muon_expert_zero_comm: bool = False,
    low_precision_reduce_scatter_comm: bool = False,
    low_precision_all_gather: Optional[Sequence[str] | str] = None,
    expert_fsdp_shard_dim: Optional[int] = None,
    compile_config: Optional[CompileConfig] = None,
    should_skip_hf_weight_load: bool = False,
    *,
    low_precision_reduce_scatter_min_bytes: int = DEFAULT_HCCL_REDUCE_SCATTER_MIN_BYTES,
    singleton_grad_scaling_groups: Sequence[str] = (),
    **kwargs,
) -> "nn.Module":
    """
    Apply ExtraParallel (e.g. Expert Parallel or Embed Parallel) + FSDP2 parallel strategy to the model.

    For Expert Parallel, the flow is as follows:
        1. Apply EP: Expert tensors [128,H,I] -> [32,H,I] local tensors per EP rank
        2. Apply FSDP2 to expert modules: Shard expert tensors along dim-1 (hidden dim)
        3. Apply FSDP2 to regular modules: Standard dim-0 sharding
        4. Result: Expert params [32,H/fsdp_size,I], regular params use standard FSDP2

    For ExtraParallel, see test_clip_grad_norm_fsdp2_ep2_emb4 with Expert Parallel + Embed Parallel, where
        ToyMoeAndEmbedModel(
            (embed_tokens): ToyEmbed()
            (decoder): ToyMoeAndEmbedDecoderLayer(
                (embed_tokens): ToyEmbed()
                (moe): ToyMoeExperts()
            )
        )
        ToyMoeAndEmbedModel._no_split_modules = ["ToyMoeAndEmbedDecoderLayer", "ToyEmbed"]
        ep_plan = {"decoder.moe.experts": Shard(0)}
        emb_plan = {"embed_tokens.weight": Shard(0), "decoder.embed_tokens.weight": Shard(0)}
        ep_size, emb_size = 2, 4
    We will use this model for illustration of Expert Parallel + Embed Parallel below.
    """
    compile_config = compile_config or CompileConfig()
    active_low_precision_all_gather = normalize_low_precision_all_gather(low_precision_all_gather)
    low_precision_all_gather_aliases: dict[str, str] = {}
    if active_low_precision_all_gather:
        from .fsdp2.low_precision_all_gather import (
            prepare_low_precision_all_gather,
            resolve_low_precision_all_gather,
        )

        active_low_precision_all_gather = resolve_low_precision_all_gather(
            model,
            active_low_precision_all_gather,
            mixed_precision,
            offload=bool(kwargs.get("enable_fsdp_offload", False)),
            extra_parallel_only=extra_parallel_only,
            compile_enabled=compile_config.enable,
        )
        if active_low_precision_all_gather:
            if mixed_precision is not None and mixed_precision.npu_expert_fp32_wgrad:
                raise ValueError("FP32 expert weight gradients require native parameter all-gather")
            if kwargs.get("cpu_offload_extra_parallel_names"):
                raise ValueError("Low-precision parameter all-gather cannot be combined with selective CPU offload")
            low_precision_all_gather_aliases = prepare_low_precision_all_gather(model, active_low_precision_all_gather)

    parallel_state = get_parallel_state()
    if extra_parallel_only and (
        kwargs.get("cpu_offload_extra_parallel_names") or kwargs.get("cpu_offload_exclude_module_patterns")
    ):
        raise ValueError("Selective ExtraParallel CPU offload requires FSDP2 wrapping")
    if extra_parallel_only and mixed_precision.enable:
        raise ValueError(
            "fsdp_config.mixed_precision.enable cannot be combined with fsdp_config.extra_parallel_only: "
            "MixedPrecisionPolicy requires the FSDP2 wrap, so without it weights would stay in FP32. "
            "Set fsdp_config.mixed_precision.enable=false."
        )
    if extra_parallel_only and compile_config.enable:
        # `validate_compile_runtime` below would reject ExtraParallel + compile,
        # and the unwrapped path returns before reaching it. Fail up front rather
        # than run eager while the config claims otherwise.
        raise RuntimeError(
            "model.accelerator.torch_compile.enable is not supported with "
            "fsdp_config.extra_parallel_only: there is no FSDP2 wrap to compile decoder blocks under."
        )
    if mixed_precision is not None and mixed_precision.npu_expert_fp32_wgrad:
        from .npu_moe_precision import validate_expert_precision_config

        validate_expert_precision_config(
            mixed_precision,
            parallel_state.dp_mode,
            low_precision_reduce_scatter_comm,
            parallel_state.tp_size,
            parallel_state.pp_size,
            compile_config.enable,
        )
        if not parallel_state.fsdp_enabled or parallel_state.dp_mode != "fsdp2":
            raise ValueError("FP32 expert weight gradients require FSDP2")

    expert_fp32_wgrad = mixed_precision is not None and mixed_precision.npu_expert_fp32_wgrad
    if expert_fp32_wgrad:
        if not IS_NPU_AVAILABLE or get_device_type() != "npu":
            raise ValueError("FP32 expert weight gradients require an NPU")
        from .npu_moe_precision import validate_qwen4_experts

        expert_ids = validate_qwen4_experts(model)
        basic_modules = list(_fsdp_target_classes(model, basic_modules, True))
    else:
        expert_ids = set()
    wrapped_expert_ids = set()
    reject_qat_without_native_bf16(model)

    validate_expert_fsdp_shard_dim(expert_fsdp_shard_dim)
    use_low_precision_transport = validate_low_precision_reduce_scatter_comm(
        low_precision_reduce_scatter_comm, mixed_precision, hccl_min_input_bytes=low_precision_reduce_scatter_min_bytes
    )
    if use_low_precision_transport:
        device_type = get_device_type()
        if device_type not in ("cuda", "npu"):
            raise RuntimeError("Low-precision ReduceScatter transport requires CUDA/NCCL or Ascend/HCCL.")
        if device_type == "npu" and (mixed_precision.param_dtype != "bfloat16" or parallel_state.dp_replicate_enabled):
            raise ValueError("Ascend/HCCL low-precision ReduceScatter requires BF16 transport without HSDP replicas.")
    elif low_precision_reduce_scatter_comm:
        logger.info_rank0("Parameter dtype matches reduce dtype; using the native PyTorch collective.")

    model_no_split_modules = getattr(model, "_no_split_modules", None) or []
    keep_qwen4_gdn_fp32 = is_qwen4_exp_config(getattr(model, "config", None))
    expected_gdn_ids = {id(module) for module in qwen4_gdn_modules(model)} if keep_qwen4_gdn_fp32 else set()
    wrapped_gdn_ids = set()
    if keep_qwen4_gdn_fp32 and not expected_gdn_ids:
        if expected_qwen4_gdn_layer_ids(model.config) == set():
            keep_qwen4_gdn_fp32 = False
        else:
            raise RuntimeError("Qwen4-Exp FSDP requires recognizable GDN modules")
    if keep_qwen4_gdn_fp32 and expected_qwen4_gdn_layer_ids(model.config) == set():
        raise RuntimeError("Qwen4-Exp config declares no GDN layers but GDN modules are present")
    if keep_qwen4_gdn_fp32 and compile_config is not None and compile_config.enable:
        raise NotImplementedError("Qwen4 FP32 GDN parameter groups are not yet qualified with torch.compile")
    target_classes = set(model_no_split_modules) | set(basic_modules or [])
    if keep_qwen4_gdn_fp32:
        # The VLM wrapper's HF _no_split_modules may name a different decoder
        # class than the actual text stack. Always include the actual class so
        # no GDN scalar is accidentally left in the root FSDP group.
        target_classes.add("Qwen4ExpTextDecoderLayer")

    # Make a list of tuples that contains target classes' name and module
    # Note that all target classes should include all ExtraParallel modules.
    #   e.g. `ToyEmbed` and `ToyMoeAndEmbedDecoderLayer` include `embed_tokens.weight` and `decoder.embed_tokens.weight`
    # Note that target class A is allowed to include target class B:
    #   e.g. `ToyMoeAndEmbedDecoderLayer` includes target class `ToyEmbed`
    # Thus, target module A could include target module B.
    #   e.g. `decoder` includes `decoder.embed_tokens`
    target_modules: List[Tuple[str, nn.Module]] = [
        (fqn, mod)
        for fqn, mod in model.named_modules()
        if _is_fsdp_wrap_target(fqn, mod.__class__.__name__, target_classes)
    ]
    logger.info_rank0(f"target classes to shard: {target_classes}")

    model._veomni_compile_enabled = False

    # Step 1: Apply ExtraParallel
    #   e.g. Apply expert parallelism (slice expert tensors [128,H,I] -> [16,H,I])
    #        Apply embed parallelism (slice embed tensors [64,H] -> [16,H])
    if parallel_state.any_extra_parallel_enabled:
        parallel_plan = get_runtime_parallel_plan(model)
        assert parallel_plan is not None, (
            f"ExtraParallel {parallel_state.extra_parallel_names} is enabled for this run, but "
            f"{type(model).__name__} declares no parallel plan. Either:\n"
            "  * define a parallel plan on this model (see veomni/models/transformers/qwen3_moe/parallel_plan.py "
            "or tests/utils/test_extra_parallel.py::test_clip_grad_norm_fsdp2_4gpu); or\n"
            "  * disable the inherited ExtraParallel dimension on this module's `accelerator` block "
            "(set `ep_size: 1` for `ep`, or drop non-`ep` dimensions from `extra_parallel_*`)."
        )
        # Add SpecInfo to extra_parallel modules,
        #   e.g. embed_tokens.weight, decoder.regular_mlp, decoder.embed_tokens.weight, and decoder.moe.experts
        fqn2spec_info = parallel_plan.apply(model, parallel_state.extra_parallel_fsdp_device_mesh)

        model._fqn2spec_info = fqn2spec_info
        persistent_extra_parallel_params = {
            param
            for fqn, param in model.named_parameters()
            if fqn2spec_info[fqn].persistent_fsdp_shard_dim is not None
        }
        persistent_para_names = {
            spec_info.para_name
            for spec_info in fqn2spec_info.values()
            if spec_info.persistent_fsdp_shard_dim is not None
        }
        if persistent_extra_parallel_params:
            if parallel_state.dp_replicate_enabled:
                raise NotImplementedError("Persistent ExtraParallel parameters do not support HSDP replicas yet.")
            for para in persistent_para_names:
                para_mesh = parallel_state.extra_parallel_fsdp_device_mesh[para]
                flat_mesh = parallel_state.extra_parallel_flat_device_mesh[para]
                if (
                    para_mesh is None
                    or para_mesh.ndim != 2
                    or para_mesh.size() != parallel_state.world_size
                    or flat_mesh is None
                ):
                    raise NotImplementedError(
                        f"Persistent {para} parameters currently require a 2D ({para}_fsdp, {para}) mesh "
                        "covering the complete world."
                    )
                logger.info_rank0(
                    f"Persistent {para} 2D layout: rows={para_mesh.size(1)} ({para}), "
                    f"columns={para_mesh.size(0)} ({para}_fsdp); parameter all-gather is disabled."
                )
        _extra_parallel_mesh = {}
        _extra_parallel_map = {}
        for para in parallel_state.extra_parallel_names:
            # A globally-enabled ExtraParallel (e.g. ``ep``) may not be declared by
            # THIS model's plan -- e.g. a text-encoder / over-encoder has no experts,
            # so ``ep`` shards nothing here even though a MoE sibling module uses it.
            # Treat such a para as a no-op for this model (``None``) instead of
            # crashing in ``get_extra_parallel_fsdp_no_shard_info`` (which requires
            # >=1 matching module). Nothing downstream wraps it (its layer para_mods
            # stay empty).
            if parallel_state.extra_parallel_enabled(para) and para in parallel_plan.extra_parallel_plan:
                _extra_parallel_mesh[para] = parallel_state.extra_parallel_fsdp_device_mesh[para]
                _extra_parallel_map[para] = parallel_plan.get_extra_parallel_fsdp_no_shard_info(model, para)
            else:
                _extra_parallel_mesh[para] = None
                _extra_parallel_map[para] = None

            logger.info_rank0(
                f"Applied {para}: tensors sliced along dimension ({para} mesh: {_extra_parallel_mesh[para]})"
            )
            logger.info_rank0(f"{para} Map: {_extra_parallel_map[para]}")

    else:
        parallel_plan = None
        fqn2spec_info = None
        persistent_extra_parallel_params = set()
        persistent_para_names = set()
        _extra_parallel_mesh = None
        _extra_parallel_map = None

    if extra_parallel_only:
        return _finish_without_fsdp_wrap(
            model,
            weights_path,
            parallel_state,
            fqn2spec_info,
            should_skip_hf_weight_load=should_skip_hf_weight_load,
            kwargs=kwargs,
        )

    # Extract ExtraParallel modules from the target classes if any, then pair them.
    # Regard each target module as a layer.
    # Note that all target modules should include ExtraParallel modules.
    #     If we have ToyMoeAndEmbedModel like the above, then,
    #         layer_pairs_list = [
    #            ('decoder.embed_tokens', (ToyEmbed, {'emb': ToyEmbed, 'ep': None})),
    #            ('embed_tokens', (ToyEmbed, {'emb': ToyEmbed, 'ep': None})),
    #            ('decoder', (ToyMoeAndEmbedDecoderLayer, {'emb': ToyEmbed, 'ep': ToyMoeExperts}))
    #         ]
    layer_pairs = {}
    for layer_fqn, layer_mod in target_modules:
        layer_pair = [layer_mod]
        extra_parallel_mod = {}

        if parallel_state.any_extra_parallel_enabled:
            for para in parallel_state.extra_parallel_names:
                if _extra_parallel_map[para] is not None:
                    # Collect ALL extra-parallel (e.g. ep) modules under this layer,
                    # not just the first. A single layer may hold more than one such
                    # module (e.g. multiple experts modules in one decoder layer), and
                    # EACH must be fully_shard'd over the ep_fsdp mesh. If only the
                    # first were wrapped, the others would fall through to the regular
                    # ``fully_shard(layer_mod)`` below and be re-sharded over the
                    # FSDP mesh -- but their params were already EP-sliced (each rank
                    # holds a *different* [E/ep, ...] slice), so that second shard
                    # scrambles them and corrupts the experts.
                    # Match ``layer_fqn + "."`` (not a bare ``startswith``) so e.g.
                    # ``model.layers.1`` does not also swallow ``model.layers.10``.
                    para_mods = [
                        para_mod
                        for para_mod_fqn, para_mod in _extra_parallel_map[para].items()
                        if para_mod_fqn == layer_fqn or para_mod_fqn.startswith(layer_fqn + ".")
                    ]
                else:
                    para_mods = []
                extra_parallel_mod[para] = para_mods
        layer_pair.append(extra_parallel_mod)
        layer_pairs[layer_fqn] = tuple(layer_pair)

    logger.info_rank0(f"extra_parallel layer pairs: {layer_pairs}")

    if compile_config.enable:
        validate_compile_runtime(
            compile_config,
            device_type=get_device_type(),
            fsdp_enabled=parallel_state.fsdp_enabled,
            fsdp_mode=parallel_state.dp_mode,
            any_extra_parallel_enabled=parallel_state.any_extra_parallel_enabled,
            enable_reshard_after_forward=enable_reshard_after_forward,
            sequence_parallel_enabled=parallel_state.sp_enabled,
            async_parallel_enabled=bool(parallel_state.async_enabled),
        )

        compiled_count = compile_decoder_blocks(model, compile_config)
        if compiled_count == 0:
            raise RuntimeError("model.accelerator.torch_compile.enable found no decoder blocks to compile.")
        model._veomni_compile_enabled = True
        model._veomni_compile_uses_cuda_graphs = compile_config.uses_cuda_graphs()

    # Step 2: Update fsdp2 kwargs
    fsdp_kwargs = {
        "mesh": parallel_state.fsdp_mesh,
        "reshard_after_forward": enable_reshard_after_forward,
        "shard_placement_fn": _veomni_shard_placement_fn,
    }
    ignored_params = set(persistent_extra_parallel_params or ())
    # FSDP2 cannot shard non-floating parameters (e.g. packed int8 4-bit quantized weights);
    # ignore those already sharded by the ExtraParallel plan so ancestor FSDP groups leave them alone.
    for fqn, param in model.named_parameters():
        if param.is_floating_point():
            continue
        spec_info = (fqn2spec_info or {}).get(fqn)
        if spec_info is not None and isinstance(spec_info.placement, Shard):
            ignored_params.add(param)
    if ignored_params:
        # These params already carry their complete placement. Every ancestor
        # FSDP group must ignore them or the parent layer/root would absorb them
        # and reintroduce a parameter all-gather.
        fsdp_kwargs["ignored_params"] = ignored_params
    # prepare mp_policy kwargs
    if mixed_precision.enable:
        # Models may opt out of input casting (e.g. DeepSeek-V4.1 mHC `pre_mix`
        # must stay FP32). A False module flag wins over the config default.
        cast_forward_inputs = mixed_precision.cast_forward_inputs
        if getattr(model, "_fsdp_cast_forward_inputs", True) is False:
            cast_forward_inputs = False
        mp_policy = MixedPrecisionPolicy(
            param_dtype=getattr(torch, mixed_precision.param_dtype) if mixed_precision.param_dtype else None,
            reduce_dtype=getattr(torch, mixed_precision.reduce_dtype) if mixed_precision.reduce_dtype else None,
            output_dtype=getattr(torch, mixed_precision.output_dtype) if mixed_precision.output_dtype else None,
            cast_forward_inputs=cast_forward_inputs,
        )
        fsdp_kwargs["mp_policy"] = mp_policy

    if expert_fp32_wgrad:
        expert_mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.float32, reduce_dtype=torch.float32, cast_forward_inputs=False
        )

        def configure_fp32_expert(expert):
            expert._veomni_fp32_expert_wgrad = True
            wrapped_expert_ids.add(id(expert))

    # prepare offload_policy kwargs
    enable_fsdp_cpu_offload = kwargs.pop("enable_fsdp_offload", False)
    offload_pin_memory = kwargs.pop("fsdp_offload_pin_memory", True)
    cpu_offload_axes = kwargs.pop("cpu_offload_extra_parallel_names", [])
    resident_patterns = kwargs.pop("cpu_offload_exclude_module_patterns", [])
    if resident_patterns and not cpu_offload_axes:
        raise ValueError("Resident module exclusions require selective ExtraParallel CPU offload")
    matched_resident_patterns = set()
    resident_module_fqns = []
    module_fqns = {id(module): name for name, module in model.named_modules()} if resident_patterns else {}
    if cpu_offload_axes:
        if cpu_offload_axes != ["ep"] or enable_fsdp_cpu_offload:
            raise ValueError("Selective CPU offload supports ep only, without global CPU offload")
        if not parallel_state.extra_parallel_enabled("ep"):
            raise ValueError("Selective expert CPU offload requires expert parallelism")
        if compile_config.enable:
            raise ValueError("Selective expert CPU offload is not qualified with torch.compile")
    cpu_offloaded_modules = []
    model._fsdp_cpu_offload_enabled = enable_fsdp_cpu_offload
    if enable_fsdp_cpu_offload:
        if persistent_extra_parallel_params:
            raise NotImplementedError(
                "FSDP CPU offload is not supported with persistent ExtraParallel parameters: "
                "FSDP does not manage or stage ignored parameters."
            )
        logger.info_rank0("Enable FSDP2 CPU offload for parameters, gradients, and optimizer states.")
        # ``CPUOffloadPolicy`` defaults to ``pin_memory=True``: the offloaded CPU
        # param shards are page-locked, which (a) is accounted as non-reclaimable
        # ``Shmem`` against the container memcg and (b) cannot be swapped/evicted.
        # For a very large model (e.g. the ~1.5 TiB MoT experts) each rank pins
        # its whole shard, so N ranks/host pin ~N * shard_size of Shmem and OOM
        # the cgroup during load. ``fsdp_offload_pin_memory=False`` keeps the
        # shards in ordinary pageable anon memory (what a bespoke manual offload
        # does) at the cost of a non-pinned (slightly slower) H2D per layer.
        fsdp_kwargs["offload_policy"] = CPUOffloadPolicy(pin_memory=offload_pin_memory)

    if hasattr(model, "get_ignore_modules_in_mixed_precision"):
        modules_to_ignore_in_mixed_precision = model.get_ignore_modules_in_mixed_precision()
    else:
        modules_to_ignore_in_mixed_precision = None

    if modules_to_ignore_in_mixed_precision:
        assert isinstance(modules_to_ignore_in_mixed_precision, tuple), (
            "modules_to_ignore_in_mixed_precision needs to be a tuple!"
        )
        mp_ignored_classes = modules_to_ignore_in_mixed_precision
        fsdp_kwargs_without_mp = dict(fsdp_kwargs)
        fsdp_kwargs_without_mp.pop("mp_policy", None)
        # for high-precision modules, we do not reshard them after forward to avoid all-gather them in backward
        # these modules will stay in GPU memory so please ensure high-precision modules do not contain too many parameters
        fsdp_kwargs_without_mp["reshard_after_forward"] = False
    else:
        mp_ignored_classes = None
        fsdp_kwargs_without_mp = fsdp_kwargs

    # prepare extra_parallel_fsdp2 kwargs
    extra_parallel_fsdp_kwargs = {}
    for para in parallel_state.extra_parallel_names:
        if parallel_state.extra_parallel_enabled(para):
            para_mesh = parallel_state.extra_parallel_fsdp_device_mesh[para]
            para_mesh_dim_names = para_mesh.mesh_dim_names
            # exclude para_size dimension:
            # - (ep_fsdp, ep) -> (ep_fsdp,)
            # - (ep_replicate, ep_fsdp, ep) -> (ep_replicate, ep_fsdp)
            para_fsdp_mesh = para_mesh[para_mesh_dim_names[:-1]]
            para_fsdp_kwargs = dict(fsdp_kwargs)
            para_fsdp_kwargs["mesh"] = para_fsdp_mesh
            if para in cpu_offload_axes:
                if para_fsdp_mesh.size() != 1:
                    raise ValueError("Selective expert CPU offload currently requires ep_fsdp_size=1")
                para_fsdp_kwargs["offload_policy"] = CPUOffloadPolicy(pin_memory=offload_pin_memory)
            shard_dim_for_para = 1
            # Muon zero-comm needs whole experts per rank; otherwise keep the
            # default hidden-dim sharding. A para this model's plan does not
            # declare wraps nothing here, so leave it out of the report.
            declared = parallel_plan is not None and para in (parallel_plan.extra_parallel_plan or {})
            if para == "ep" and declared and expert_fsdp_shard_dim is not None:
                para_fsdp_size = para_mesh[f"{para}_fsdp"].size()
                if expert_fsdp_shard_dim == 0 and not _can_shard_extra_parallel_dim0(
                    model, parallel_plan, para, para_fsdp_size
                ):
                    raise ValueError("expert_fsdp_shard_dim=0 requires evenly divisible EP expert stacks.")
                shard_dim_for_para = expert_fsdp_shard_dim
                logger.info_rank0(f"Using explicit EP expert FSDP Shard({shard_dim_for_para}).")
            elif muon_expert_zero_comm and declared:
                para_fsdp_size = para_mesh[f"{para}_fsdp"].size()
                if _can_shard_extra_parallel_dim0(model, parallel_plan, para, para_fsdp_size):
                    shard_dim_for_para = 0
                    logger.info_rank0(
                        f"[muon_expert_zero_comm] {para}: enabling Shard(0) for "
                        f"the FSDP step ({para}_fsdp size={para_fsdp_size}); Muon will "
                        "run batched NS locally with zero communication."
                    )
                else:
                    logger.warning_rank0(
                        f"[muon_expert_zero_comm] {para}: falling back to the default "
                        "Shard(1) layout (Muon will use the all-to-all-gather path)."
                    )
            para_fsdp_kwargs["shard_placement_fn"] = lambda param, _d=shard_dim_for_para: Shard(_d)
            extra_parallel_fsdp_kwargs[para] = para_fsdp_kwargs
            # Record the FSDP shard dim on the spec_info so the checkpointer can
            # build correct DTensor placements (EP dim vs FSDP dim) on save/load.
            for spec_info in getattr(model, "_fqn2spec_info", {}).values():
                if spec_info.para_name == para:
                    spec_info.fsdp_shard_dim = shard_dim_for_para
        else:
            extra_parallel_fsdp_kwargs[para] = None

    # Here we have a basic assumption for target module (e.g. embed_tokens, decoder) hierarchy:
    # | -- target module A (e.g. decoder)
    #   | -- target module B (e.g. decoder.embed_tokens)
    #   | -- extra parallel module C (e.g. decoder.moe)
    #     | -- no more target module or extra parallel module
    #   | -- mp modules
    #     | -- no more target module or extra parallel module
    #   | -- other module (e.g. attention, if provided)
    # e.g. Decoder Layer
    # | -- layers that are sharded by fully_shard(decode_layer) (e.g., Attention)
    # | -- experts layer (apply fully_shard separately in order to shard across EP groups on the same EP rank instead of sharding globally)
    # | -- layers (declared in model.modules_to_ignore_in_mixed_precision) that need to apply fully_shard separately due to different mp policy as the decoder layer
    #      (e.g., some models requires MoE TopK gate layer to have parameters in higher FP32 precision in forward).
    # NPU currently does not support the PreSumMul operation, so this operation is supported through the apply_hccl_premul_sum_patch.
    # TODO(https://github.com/ByteDance-Seed/VeOmni/issues/241):
    # NPU is missing PreSumMul ReduceOp. Need to remove this condition after the issue is resolved.
    if IS_NPU_AVAILABLE and parallel_state.any_extra_parallel_enabled:
        from .hccl_premul_sum import apply_hccl_premul_sum_patch

        apply_hccl_premul_sum_patch()

    # Sort layer_pairs by fqn by submodule order, as fully_shard should starts from bottom modules to top modules
    #   e.g. sorted_fqn_list = ['decoder.embed_tokens', 'embed_tokens', 'decoder']
    sorted_fqn_list = sort_fqn_by_submodule_first(list(layer_pairs.keys()))
    layer_pairs_list = [(fqn, layer_pairs[fqn]) for fqn in sorted_fqn_list]
    if use_low_precision_transport:
        transport_reduction_scales = {}
        transport_policy = ReduceScatterTransportPolicy()
        fsdp_transport_enabled = transport_policy.can_use(parallel_state.fsdp_mesh)
        extra_parallel_transport_enabled = {
            para: transport_policy.can_use(para_kwargs["mesh"])
            for para, para_kwargs in extra_parallel_fsdp_kwargs.items()
            if para_kwargs is not None
        }
        fsdp_reduction_scale = 1.0 / parallel_state.fsdp_mesh.size()
    else:
        transport_reduction_scales = None

    for layer_fqn, (layer_mod, extra_parallel_mod) in layer_pairs_list:
        # register all the FSDPModule inside this decoder layer for the convenience of manual prefetching configuration
        layer_mod._fsdp_modules = []
        gdn_modules = qwen4_gdn_modules(layer_mod) if keep_qwen4_gdn_fp32 else []
        if wrapped_gdn_ids.intersection(map(id, gdn_modules)):
            raise RuntimeError("Qwen4 GDN belongs to multiple FSDP wrap targets")
        gdn_params = set().union(*(qwen4_gdn_parameters(gdn) for gdn in gdn_modules))

        for para in parallel_state.extra_parallel_names:
            # para (e.g. ep, emb) enabled and this layer contains the para module(s)
            # (e.g. expert/decoder.moe, embed_tokens/decoder.embed_tokens). A layer
            # may hold more than one (e.g. multiple experts modules) -- wrap each.
            if not parallel_state.extra_parallel_enabled(para):
                continue
            for _para_mod in extra_parallel_mod[para]:
                if isinstance(_para_mod, FSDPModule):
                    continue
                if any(param in persistent_extra_parallel_params for param in _para_mod.parameters()):
                    # Persistent params remain on the complete 2D mesh. Any
                    # non-persistent siblings are picked up by the enclosing
                    # decoder/root FSDP group through the normal bottom-up walk.
                    continue
                # shard para module (e.g. expert/decoder.moe, embed_tokens/decoder.embed_tokens)
                para_kwargs = dict(extra_parallel_fsdp_kwargs[para])
                if mp_ignored_classes and isinstance(_para_mod, mp_ignored_classes):
                    para_kwargs.pop("mp_policy", None)
                resident_matches = (
                    [pattern for pattern in resident_patterns if check_fqn_match(pattern, module_fqns[id(_para_mod)])]
                    if para in cpu_offload_axes
                    else []
                )
                if resident_matches:
                    para_kwargs.pop("offload_policy")
                    matched_resident_patterns.update(resident_matches)
                    resident_module_fqns.append(module_fqns[id(_para_mod)])
                if expert_fp32_wgrad and id(_para_mod) in expert_ids:
                    if para != "ep" or id(_para_mod) in wrapped_expert_ids:
                        raise RuntimeError("Unexpected or duplicate expert FSDP wrap")
                    configure_fp32_expert(_para_mod)
                    para_kwargs["mp_policy"] = expert_mp_policy
                fully_shard(_para_mod, **para_kwargs)
                if para in cpu_offload_axes and not resident_matches:
                    cpu_offloaded_modules.append(_para_mod)
                # average para (e.g. ep) grads across para (e.g. ep) ranks
                # NOTE: in torch 2.8 and later we should use
                # experts_mod.set_gradient_divide_factor(parallel_state.ep_size)
                # but for torch 2.7 we still use set_reduce_scatter_divide_factor(parallel_state.ep_size)
                gradient_divide_factor = parallel_state.extra_parallel_gradient_divide_factor(para)
                para_rs_size = _fsdp_reduce_scatter_size(extra_parallel_fsdp_kwargs[para]["mesh"])
                logger.info(f"setting grad divide factor for {para} module to {gradient_divide_factor}")
                if IS_NPU_AVAILABLE and (
                    transport_reduction_scales is None or not extra_parallel_transport_enabled[para]
                ):
                    para_kwargs = extra_parallel_fsdp_kwargs[para]
                    para_mp_policy = para_kwargs.get("mp_policy")
                    if para not in singleton_grad_scaling_groups or not configure_singleton_gradient_scaling(
                        _para_mod,
                        mesh_size=para_kwargs["mesh"].size(),
                        reduce_dtype=para_mp_policy.reduce_dtype if para_mp_policy is not None else None,
                        gradient_divide_factor=gradient_divide_factor,
                    ):
                        _para_mod.set_reduce_scatter_divide_factor(gradient_divide_factor)
                elif transport_reduction_scales is None:
                    _configure_extra_parallel_reduce_scatter(
                        _para_mod,
                        gradient_divide_factor,
                        reduce_scatter_size=para_rs_size,
                        mixed_precision=mixed_precision,
                    )
                else:
                    _configure_fsdp_gradient_reduction(
                        _para_mod,
                        gradient_divide_factor=gradient_divide_factor,
                        reduce_scatter_size=para_rs_size,
                        use_low_precision_transport=extra_parallel_transport_enabled[para],
                        transport_reduction_scales=transport_reduction_scales,
                        mixed_precision=mixed_precision,
                    )
                layer_mod._fsdp_modules.append(_para_mod)

        if expert_fp32_wgrad and not parallel_state.extra_parallel_enabled("ep"):
            for expert in layer_mod.modules():
                if id(expert) not in expert_ids or id(expert) in wrapped_expert_ids:
                    continue
                configure_fp32_expert(expert)
                fully_shard(expert, **{**fsdp_kwargs, "mp_policy": expert_mp_policy})
                layer_mod._fsdp_modules.append(expert)

        # shard module that needs to ignore mixed precision control
        if mp_ignored_classes:
            for sub_mod in layer_mod.modules():
                if isinstance(sub_mod, mp_ignored_classes) and not isinstance(sub_mod, FSDPModule):
                    if sub_mod in gdn_modules:
                        raise RuntimeError("Qwen4 GDN cannot also be an ignored mixed-precision module")
                    fully_shard(sub_mod, **fsdp_kwargs_without_mp)
                    # Keep these modules off transport_reduction_scales: their genuine FP32
                    # gradients need native FP32 communication, not a lossy wire cast.
                    layer_mod._fsdp_modules.append(sub_mod)

        # Shard everything else in the module:
        #   Note:
        #      if we have a model and layer_pairs_list like the above,
        #      when layer_mod (also called as target module, e.g. decoder.embed_tokens),
        #      is the parent of or equal to extra_parallel_mod[para] (e.g. ToyEmbed),
        #      no need to shard layer_mod again.
        if isinstance(layer_mod, FSDPModule) and gdn_modules:
            raise RuntimeError("Cannot assign FP32 GDN parameters: decoder is already an FSDP module")
        if not isinstance(layer_mod, FSDPModule):
            layer_fsdp_kwargs = dict(fsdp_kwargs)
            if gdn_params:
                layer_fsdp_kwargs["ignored_params"] = set(layer_fsdp_kwargs.get("ignored_params", ())) | gdn_params
            fully_shard(layer_mod, **layer_fsdp_kwargs)
            for gdn in gdn_modules:
                # Parent wrapping replaces its managed Parameters. Rebuild the
                # excluded set from the live objects before wrapping the child.
                fp32_params = qwen4_gdn_parameters(gdn)
                gdn_kwargs = dict(fsdp_kwargs)
                gdn_kwargs.pop("mp_policy", None)
                gdn_kwargs["reshard_after_forward"] = False
                gdn_kwargs["ignored_params"] = {p for p in gdn.parameters() if p not in fp32_params}
                fully_shard(gdn, **gdn_kwargs)
                wrapped_gdn_ids.add(id(gdn))
                layer_mod._fsdp_modules.append(gdn)
            if transport_reduction_scales is not None and fsdp_transport_enabled:
                transport_reduction_scales[layer_mod] = fsdp_reduction_scale
            layer_mod._fsdp_modules.append(layer_mod)
        logger.info_rank0(f"{layer_fqn=}, {layer_mod._fsdp_modules=}")

    if wrapped_gdn_ids != expected_gdn_ids:
        raise RuntimeError("Not every Qwen4 GDN was assigned to an FP32 FSDP group")
    unmatched_resident_patterns = set(resident_patterns) - matched_resident_patterns
    if unmatched_resident_patterns:
        raise ValueError(
            f"Resident patterns did not match selected CPU-offload modules: {sorted(unmatched_resident_patterns)}"
        )

    # Shard root WITHOUT explicit `reshard_after_forward` so FSDP2's
    # auto-no-reshard for the root kicks in (`_fsdp_state.py:_lazy_init`).
    # This keeps the root's params (lm_head + embeddings + final norm)
    # unsharded between forward and backward, which is what fused-linear
    # kernels (chunk_logprobs / chunk_topk_distill) need — they save the
    # lm_head weight via `save_for_backward` and would otherwise hit
    # `setStorage … storage of size 0` when the saved reference points
    # to a freed buffer. Decoder layers reshard normally (their calls
    # above pass `reshard_after_forward` explicitly).
    if expert_fp32_wgrad and wrapped_expert_ids != expert_ids:
        raise RuntimeError("Not every Qwen4-Exp expert was wrapped for FP32 weight gradients")
    root_fsdp_kwargs = {k: v for k, v in fsdp_kwargs.items() if k != "reshard_after_forward"}
    fully_shard(model, **root_fsdp_kwargs)
    if active_low_precision_all_gather:
        from .fsdp2.low_precision_all_gather import validate_low_precision_all_gather_after_shard

        validate_low_precision_all_gather_after_shard(model, low_precision_all_gather_aliases)
    # Persistent ExtraParallel parameters are ignored by every FSDP group and
    # retain their original 2D DTensor identity. Record them after wrapping so
    # gradient clipping can reduce their unique local shards once over the
    # flattened 2D mesh instead of traversing the two mesh axes separately.
    model._persistent_extra_parallel_param_ids = {id(param) for param in persistent_extra_parallel_params}

    if use_low_precision_transport:
        assert transport_reduction_scales is not None
        if fsdp_transport_enabled:
            transport_reduction_scales[model] = fsdp_reduction_scale
        registered = register_fp32_reduce_scatter_with_low_precision_transport(
            model,
            transport_dtype=getattr(torch, mixed_precision.param_dtype),
            reduction_scales=transport_reduction_scales,
            hccl_min_input_bytes=low_precision_reduce_scatter_min_bytes if device_type == "npu" else None,
        )
        threshold = (
            f" for buckets of at least {low_precision_reduce_scatter_min_bytes} bytes" if device_type == "npu" else ""
        )
        logger.info_rank0(
            f"Registered {mixed_precision.param_dtype} ReduceScatter transport with FP32 output on "
            f"{registered} FSDP module{'s' if registered != 1 else ''}{threshold}."
        )

    # configure manual prefetching when needed
    need_manual_prefetch = (
        parallel_state.any_extra_parallel_enabled or mp_ignored_classes is not None or keep_qwen4_gdn_fp32
    ) and kwargs.pop("enable_forward_prefetch", True)
    if need_manual_prefetch:
        # Group target modules by their parent container prefix (e.g. "model.layers"
        # vs standalone targets such as "model.embed_tokens" / "decoder.embed_tokens",
        # or separate block stacks) so modules outside a sequential block stack do
        # not chain into or out of its prefetch list.
        # Additionally, in backward, only attach explicit prefetch to the inner
        # FSDP module (or single-module block) so that when gradient checkpointing
        # is enabled, layer L's outer pre_backward does not prefetch layer L-1's
        # experts before layer L's own AC recomputation and expert backward have run.
        groups_by_prefix: Dict[str, List[nn.Module]] = {}
        for fqn, (layer_mod, _) in layer_pairs_list:
            prefix = fqn.rsplit(".", 1)[0] if "." in fqn else ""
            groups_by_prefix.setdefault(prefix, []).append(layer_mod)

        for blocks in groups_by_prefix.values():
            if len(blocks) <= 1:
                continue
            next_blocks = blocks[1:] + [None]
            for current_block, next_block in zip(blocks, next_blocks):
                if next_block is not None:
                    prefetch_modules = next_block._fsdp_modules
                    # prefetch in order of attn, gate, experts
                    current_block.set_modules_to_forward_prefetch(list(reversed(prefetch_modules)))

            # configure backward prefetch
            rev_blocks = list(reversed(blocks))
            prev_blocks = rev_blocks[1:] + [None]
            for current_block, prev_block in zip(rev_blocks, prev_blocks):
                if prev_block is not None:
                    prefetch_modules = prev_block._fsdp_modules
                    # Trigger backward prefetch from the inner FSDP submodule
                    # (e.g. current_block.mlp.experts) rather than the outer
                    # decoder layer so that under activation checkpointing the
                    # next layer's weights are prefetched during current_block's
                    # backward rather than before current_block's recompute.
                    trigger_mod = current_block._fsdp_modules[0] if current_block._fsdp_modules else current_block
                    trigger_mod.set_modules_to_backward_prefetch(list(reversed(prefetch_modules)))

    # Handle meta initialization for FSDP2 (fallback if pre-load not done)
    assert kwargs.get("init_device") == "meta", "Please use init_device: meta for FSDP2"
    materialize_device = "cpu" if enable_fsdp_cpu_offload else get_device_type()

    source_policy = nullcontext()
    if weights_path is not None and not kwargs.get("broadcast_model_weights_from_rank0"):
        from ..models.qwen4_gdn_precision import qwen4_gdn_bf16_source_policy

        loading_models = _hf_loading_models(
            model, weights_path, should_skip_hf_weight_load, kwargs.get("module_skip_hf_weight_load")
        )
        policy_group = getattr(parallel_state, "fsdp_group", None)
        if loading_models and policy_group is not None:
            source_policy = qwen4_gdn_bf16_source_policy(loading_models, group=policy_group)

    with source_policy:
        _materialize_and_load_weights(
            model,
            weights_path,
            materialize_device,
            should_skip_hf_weight_load=should_skip_hf_weight_load,
            is_peft_model=kwargs.pop("is_peft_model", False),
            adapter_path=kwargs.pop("adapter_path", None),
            broadcast_from_rank0=bool(kwargs.get("broadcast_model_weights_from_rank0")),
            cpu_load_param_name=kwargs.get("cpu_load_param_name", None),
            max_load_broadcast_size=kwargs.get("max_load_broadcast_size", 20.0),
            fqn_to_index_mapping=kwargs.get("fqn_to_index_mapping"),
            extra_parallel_stream_load=bool(kwargs.get("extra_parallel_stream_load")),
            module_skip_hf_weight_load=kwargs.pop("module_skip_hf_weight_load", None),
            module_is_peft_model=kwargs.pop("module_is_peft_model", None),
            module_adapter_path=kwargs.pop("module_adapter_path", None),
        )

    # FSDP stages the selected expert shards and their reduced gradients on CPU.
    # Move them before optimizer construction so its parameter references agree.
    for module in cpu_offloaded_modules:
        module.cpu()
        for parameter in module.parameters():
            parameter._veomni_optimizer_compute_device = get_device_type()
    model._cpu_offloaded_extra_parallel_names = tuple(cpu_offload_axes)
    model._cpu_offload_resident_module_fqns = tuple(sorted(resident_module_fqns))

    if active_low_precision_all_gather:
        from .fsdp2.low_precision_all_gather import register_low_precision_all_gather

        counts = register_low_precision_all_gather(model, active_low_precision_all_gather)
        for transport, count in counts.items():
            logger.info_rank0(f"Enabled {transport} low-precision all-gather for {count} parameters.")

    if materialize_device == "cpu" or cpu_offloaded_modules:
        accelerator_type = get_device_type()
        _move_buffers_to_device(model, accelerator_type)
        if enable_fsdp_cpu_offload and accelerator_type != "cpu":
            from ..models.modeling_base import set_fsdp_cpu_offload_device

            set_fsdp_cpu_offload_device(model, torch.device(accelerator_type, get_device_id()))

    # Register grad norm clipping method for FSDP2
    from .fsdp2 import clip_grad_norm as clip_grad_norm_fn

    model.clip_grad_norm_ = types.MethodType(clip_grad_norm_fn, model)

    return model


def parallelize_model_ddp(
    model: "nn.Module",
    weights_path: Optional[str] = None,
    should_skip_hf_weight_load: bool = False,
    **kwargs,
) -> "nn.Module":
    """Replicate the model with DDP, materializing it first under meta-init.

    DDP keeps a full replica of plain tensors per rank: it registers gradient
    hooks and broadcasts rank0's parameters at construction, but it neither
    materializes meta parameters nor loads weights. Under meta-init nothing else
    does either — ``build_model`` returns an empty model and ``BaseTrainer`` has
    no load step of its own — so the wrap used to reach DDP's constructor with
    meta parameters and die there on ``Tensor.item()``. A model that arrives with
    real weights already loaded must not be touched here. A model with no
    parameter that requires grad is loaded but returned unwrapped.
    """
    parallel_state = get_parallel_state()

    # Only fsdp2 applies the ExtraParallel plan that shards expert weights, so a
    # DDP module's experts are whole. Refuse rather than load full tensors into a
    # model whose plan says they are sharded -- until now the meta crash below hid
    # this combination. Keyed on the model's plan, not on
    # ``any_extra_parallel_enabled``: a SeedOmni V2 sub-module inherits the global
    # accelerator's ep dim whether or not it owns any experts, so the mesh alone
    # would refuse a plan-less DDP vision tower that is perfectly fine.
    if parallel_state.any_extra_parallel_enabled and _has_extra_parallel_plan(model):
        raise RuntimeError(
            "ExtraParallel (ep) requires fsdp_mode='fsdp2'; DDP does not apply the parallel plan that shards experts."
        )

    # Ask the parameters, not ``init_device``: the flag states an intent a model
    # builder is free to ignore -- the data tests construct their model eagerly
    # while the config still says ``meta`` -- and materializing a model that
    # already holds real weights would discard them, or raise outright on a plain
    # nn.Module with no ``init_weights``.
    if any(param.is_meta for param in model.parameters()):
        _materialize_and_load_weights(
            model,
            weights_path,
            get_device_type(),
            should_skip_hf_weight_load=should_skip_hf_weight_load,
            is_peft_model=kwargs.pop("is_peft_model", False),
            adapter_path=kwargs.pop("adapter_path", None),
            # The flag was fsdp2-only while DDP loaded nothing at all. Now that
            # this path loads, it applies verbatim: ``rank0_load_and_broadcast_weights``
            # broadcasts over the default (world) group from global rank0, and a
            # DDP replica wants exactly that whole tensor. Honouring it is what
            # keeps a DDP run off the every-rank-reads path, which the flag
            # defaults to avoiding.
            broadcast_from_rank0=bool(kwargs.get("broadcast_model_weights_from_rank0")),
            cpu_load_param_name=kwargs.get("cpu_load_param_name", None),
            max_load_broadcast_size=kwargs.get("max_load_broadcast_size", 20.0),
            fqn_to_index_mapping=kwargs.get("fqn_to_index_mapping"),
        )

        # Anything the loader left behind would otherwise surface as
        # ``Tensor.item() cannot be called on meta tensors`` from inside DDP's
        # constructor, which names neither the parameter nor the cause.
        unmaterialized = [name for name, param in model.named_parameters() if param.is_meta]
        if unmaterialized:
            raise RuntimeError(
                f"DDP received unmaterialized parameters after loading from {weights_path!r}: "
                f"{unmaterialized[:5]}{'...' if len(unmaterialized) > 5 else ''}"
            )

    # DDP's constructor rejects a module with no parameter that requires grad,
    # and a frozen replica (e.g. every encoder of an ``offline_embedding`` run)
    # has no gradient to all-reduce. Its weights are loaded above; skip the wrap.
    if not any(param.requires_grad for param in model.parameters()):
        logger.info_rank0("No parameter requires grad: loaded the weights without a DDP wrap.")
        return model

    # ``broadcast_buffers=False`` because FSDP2 syncs no buffers at all, and a
    # module's buffer semantics must not change with the ``fsdp_mode`` a config
    # happened to pick. Nothing is lost: rank0's copy is either identical to the
    # others or, for dynamic-rope ``inv_freq``, wrong for them. See constraint 7a
    # in `.agents/knowledge/constraints.md`.
    return DDP(
        model,
        device_ids=[parallel_state.local_rank],
        process_group=parallel_state.dp_group,
        broadcast_buffers=False,
    )


def _fsdp_shard_axis_enabled(parallel_state) -> bool:
    """Whether the native FSDP2 wrap shards parameters across > 1 rank.

    Unlike ``parallel_state.fsdp_enabled`` (which is true for replica-only HSDP
    such as ``dp_replicate=2, dp_shard=1, sp=1``), this inspects the effective
    shard axis of ``fsdp_mesh`` (including any SP contribution).
    """
    if not parallel_state.fsdp_enabled:
        return False
    if getattr(parallel_state, "device_mesh", None) is not None:
        if getattr(parallel_state, "dp_replicate_enabled", False) and not getattr(
            parallel_state, "dp_shard_enabled", True
        ):
            return False
        fsdp_mesh = parallel_state.fsdp_mesh
        return fsdp_mesh.size(fsdp_mesh.ndim - 1) > 1
    dp_shard_size = getattr(parallel_state, "dp_shard_size", None)
    if dp_shard_size is not None:
        return dp_shard_size * getattr(parallel_state, "sp_size", 1) > 1
    return True


def build_parallelize_model(
    model: "nn.Module",
    weights_path: Optional[str | Mapping[str, str]] = None,
    extra_parallel_only: bool = False,
    enable_reshard_after_forward: bool = True,
    mixed_precision: MixedPrecisionConfig = MixedPrecisionConfig(enable=True),  # noqa
    enable_gradient_checkpointing: bool = True,
    basic_modules: Optional[List[str]] = None,
    recompute_policy: Optional[recompute_utils.RecomputePolicy] = None,
    muon_expert_zero_comm: bool = False,
    low_precision_reduce_scatter_comm: bool = False,
    low_precision_all_gather: Optional[Sequence[str] | str] = None,
    expert_fsdp_shard_dim: Optional[int] = None,
    compile_config: Optional[CompileConfig] = None,
    should_skip_hf_weight_load: bool = False,
    freeze_ple_embeddings: bool = False,
    frozen_ple_dtype: Optional[str] = None,
    *,
    low_precision_reduce_scatter_min_bytes: int = DEFAULT_HCCL_REDUCE_SCATTER_MIN_BYTES,
    **kwargs,
) -> "nn.Module":
    """Apply parallel strategies to the model.

    Args:
        weights_path: ``None`` for random init, a single HF snapshot for the
            whole ``model``, or ``{child_name: snapshot_path}`` for a composed
            model (SeedOmni ``fsdp_scope='model'``). The single-model trainers
            pass ``args.model.model_path``; per-module SeedOmni wrap passes that
            module's path; the composed wrap passes one path per child.
        muon_expert_zero_comm: Shard ExtraParallel weights on dim-0 when the
            EP-local dim is divisible by ``ep_fsdp_size``.
        recompute_policy: Per-block recomputation strategy, bound after HF has
            enabled gradient checkpointing and before FSDP2 shards the blocks.
        low_precision_all_gather: Optional quantized FSDP2 parameter all-gather
            mode(s) (e.g. ``"fp8"``, ``"mxfp8"``, ``["fp8", "mxfp8"]``, or
            ``"auto"``). Ignored when the model contains no matching bound ops.
        freeze_ple_embeddings: Freeze Qwen4 PLE n-gram tables before parallelization.
        frozen_ple_dtype: Optional storage dtype (``"float32"`` or ``"bfloat16"``) applied
            to frozen PLE tables after parallelization and weight loading.
    """
    from ..models.frozen_ple import validate_frozen_ple_config

    validate_frozen_ple_config(
        freeze_ple_embeddings,
        frozen_ple_dtype,
        enable_fsdp_offload=bool(kwargs.get("enable_fsdp_offload", False)),
    )

    parallel_state = get_parallel_state()
    compile_config = compile_config or CompileConfig()
    if mixed_precision is not None and mixed_precision.npu_expert_fp32_wgrad:
        from .npu_moe_precision import validate_expert_precision_config

        validate_expert_precision_config(
            mixed_precision,
            parallel_state.dp_mode,
            low_precision_reduce_scatter_comm,
            parallel_state.tp_size,
            parallel_state.pp_size,
            compile_config.enable,
        )
        if not parallel_state.fsdp_enabled or parallel_state.dp_mode != "fsdp2":
            raise ValueError("FP32 expert weight gradients require FSDP2")
    reject_qat_without_native_bf16(model)
    active_low_precision_all_gather = normalize_low_precision_all_gather(low_precision_all_gather)
    if active_low_precision_all_gather:
        from .fsdp2.low_precision_all_gather import resolve_low_precision_all_gather

        active_low_precision_all_gather = resolve_low_precision_all_gather(
            model,
            active_low_precision_all_gather,
            mixed_precision,
            fsdp_mode=parallel_state.dp_mode,
            offload=bool(kwargs.get("enable_fsdp_offload", False)),
            extra_parallel_only=extra_parallel_only,
            compile_enabled=compile_config.enable,
            sharded=_fsdp_shard_axis_enabled(parallel_state),
        )
    validate_expert_fsdp_shard_dim(expert_fsdp_shard_dim, fsdp_mode=parallel_state.dp_mode)
    if low_precision_reduce_scatter_comm is not False:
        # Only literal False bypasses validation; false-like non-booleans must still raise.
        validate_low_precision_reduce_scatter_comm(
            low_precision_reduce_scatter_comm,
            mixed_precision,
            fsdp_mode=parallel_state.dp_mode,
            hccl_min_input_bytes=low_precision_reduce_scatter_min_bytes,
        )

    if not parallel_state.fsdp_enabled:
        if kwargs.get("init_device") not in ["cuda", "npu", "mlu", "xpu"]:
            raise ValueError(
                "`init_device=meta` needs a wrapper (FSDP2 or DDP) to materialize the model, and a wrapper "
                "is applied only with more than one rank. On a single rank use fsdp_config.fsdp_mode: ddp "
                "with an accelerator init_device (e.g. cuda) and fsdp_config.mixed_precision.enable: false. "
                "Without the FSDP2 wrap nothing casts the float32 weights back for the forward."
            )

    if parallel_state.dp_mode == "fsdp2" and extra_parallel_only and mixed_precision.enable:
        raise ValueError(
            "fsdp_config.mixed_precision.enable cannot be combined with fsdp_config.extra_parallel_only: "
            "MixedPrecisionPolicy requires the FSDP2 wrap, so without it weights would stay in FP32. "
            "Set fsdp_config.mixed_precision.enable=false."
        )

    if freeze_ple_embeddings:
        from ..models.frozen_ple import freeze_ple_embeddings as _freeze_ple_embeddings
        from ..models.frozen_ple import has_frozen_ple_embeddings

        if not has_frozen_ple_embeddings(model):
            count = _freeze_ple_embeddings(model)
            logger.info_rank0("Frozen PLE: %d tables", count)

    if mixed_precision.enable:  # upcast to float32 before feed it to optimizer
        model = model.float()

    checkpoint_early_stop = kwargs.pop("early_stop", True)
    use_reentrant = False
    if enable_gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        logger.info_rank0("Enable gradient checkpointing.")
        use_reentrant = kwargs.pop("enable_reentrant", False)
        if (
            recompute_policy is not None
            and recompute_policy.active
            and recompute_policy.use_reentrant != use_reentrant
        ):
            raise ValueError("recompute_policy.use_reentrant must match enable_reentrant.")

        # The entry points the policy does not bind keep whatever HF is given here,
        # so the run's own recompute context has to be in it — otherwise a module
        # whose blocks are not selected would recompute outside its scoping.
        recompute_context_fn = kwargs.pop("recompute_context_fn", None)
        if recompute_context_fn is None and recompute_policy is not None:
            recompute_context_fn = recompute_utils.recompute_context_fn(recompute_policy.recompute_context)
        if use_reentrant:
            # ``checkpoint`` rejects any other ``context_fn`` when reentrant, and
            # reentrant recomputation never enters one anyway.
            recompute_context_fn = None

        gradient_checkpointing_kwargs = {
            "use_reentrant": use_reentrant,
            "context_fn": recompute_context_fn or noop_context_fn,
        }
        if not use_reentrant:
            gradient_checkpointing_kwargs["early_stop"] = checkpoint_early_stop

        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs,
        )

    # Layer selection and SAC are bound per block, after HF has set its own
    # function on every checkpointing layer and before FSDP shards them. Runs
    # outside the branch above: models whose block loops drive checkpointing
    # themselves still need their blocks bound.
    if recompute_policy is not None:
        recompute_utils.apply_recompute_policy(model, recompute_policy, basic_modules=basic_modules)

    if use_reentrant:
        # Install only after the model and policy have accepted checkpoint setup.
        torch.utils.checkpoint.CheckpointFunction = CheckpointFunction

    if parallel_state.tp_enabled:
        logger.info_rank0("Apply tensor parallel to the model.")
        model = parallelize_module(
            model,
            device_mesh=parallel_state.tp_mesh,
        )

    if parallel_state.fsdp_enabled:
        logger.info_rank0(f"Apply data parallel to the model: {parallel_state.dp_mode}.")
        if parallel_state.dp_mode == "fsdp2":
            model = parallelize_model_fsdp2(
                model=model,
                weights_path=weights_path,
                extra_parallel_only=extra_parallel_only,
                enable_reshard_after_forward=enable_reshard_after_forward,
                mixed_precision=mixed_precision,
                basic_modules=basic_modules,
                muon_expert_zero_comm=muon_expert_zero_comm,
                low_precision_reduce_scatter_comm=low_precision_reduce_scatter_comm,
                low_precision_reduce_scatter_min_bytes=low_precision_reduce_scatter_min_bytes,
                low_precision_all_gather=active_low_precision_all_gather,
                expert_fsdp_shard_dim=expert_fsdp_shard_dim,
                compile_config=compile_config,
                should_skip_hf_weight_load=should_skip_hf_weight_load,
                **kwargs,
            )
        else:
            if compile_config.enable:
                raise RuntimeError(
                    "model.accelerator.torch_compile.enable requires fsdp_mode='fsdp2'; DDP is not supported."
                )
            model = parallelize_model_ddp(
                model=model,
                weights_path=weights_path,
                should_skip_hf_weight_load=should_skip_hf_weight_load,
                **kwargs,
            )
    elif compile_config.enable:
        raise RuntimeError(
            "model.accelerator.torch_compile.enable requires FSDP2; compile without FSDP is not supported."
        )

    if freeze_ple_embeddings:
        from ..models.frozen_ple import prepare_ple_storage
        from ..utils.device import get_device_type

        prepare_ple_storage(model, frozen_ple_dtype, expected_device=get_device_type())

    return model
