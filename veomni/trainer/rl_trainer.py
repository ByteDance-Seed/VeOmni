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

"""First-class passive RL Engine (``VeOmniRLTrainer``) for Open-VeOmni.

Exposes VeOmni's full Pretrain infrastructure (model registry, ops/kernels,
FSDP2/EP/SP/TP parallelization, Muon/AdamW optimizers, offload, checkpointing)
as a passive step-driven RL engine consumed by external orchestrators such as
veRL without owning the rollout loop or dataloader.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import fields
from numbers import Integral
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from ..arguments import OffloadConfig, VeOmniArguments
from ..checkpoint import build_checkpointer
from ..distributed.async_offload import apply_async_activation_offload
from ..distributed.clip_grad_norm import veomni_clip_grad_norm
from ..distributed.offloading import (
    build_activation_offloading_context,
    load_gradients,
    load_model_to_gpu,
    load_optimizer,
    offload_gradients,
    offload_model_to_cpu,
    offload_optimizer,
)
from ..distributed.parallel_state import get_parallel_state, init_parallel_state_from_config, use_parallel_state
from ..distributed.sequence_parallel import gather_outputs
from ..distributed.torch_compile import CompileConfig
from ..distributed.torch_parallelize import build_parallelize_model
from ..models import build_foundation_model
from ..models.loss_utils.chunk_logprobs import chunk_logprobs_function
from ..optim import build_lr_scheduler, build_optimizer
from ..plugins import load_plugins
from ..rl.config import RLRuntimeConfig
from ..rl.data import PackedRLBatchMeta, strip_rl_padding
from ..rl.invariants import apply_rl_model_invariants
from ..rl.mtp import isolate_mtp_modules
from ..rl.prefetcher import RLMicroBatchPrefetcher
from ..rl.preprocessor import RLMicroBatchPreprocessor
from ..rl.protocol import RLStepResult
from ..rl.weight_export import (
    WeightConverter,
    export_hf_weight_shards,
    export_hf_weights,
    save_hf_weights_safetensors,
)
from ..utils import helper, logging
from ..utils.checkpoint_utils import should_skip_hf_weight_load
from ..utils.device import empty_cache, get_device_type, get_dist_comm_backend, get_torch_device
from ..utils.moe_router_replay import (
    MoERouterReplay,
    RouterReplayAction,
    get_active_replay,
    set_active_replay,
    validate_model_for_replay,
)


logger = logging.get_logger(__name__)


def _release_accepts_item(release: Callable[..., None] | None) -> bool:
    """Return True if ``release`` accepts a positional argument (``release(item)`` vs ``release()``)."""
    if release is None:
        return False
    try:
        sig = inspect.signature(release)
    except (TypeError, ValueError):
        return True
    for param in sig.parameters.values():
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            return True
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
    return False


def _resolve_offload_config(args: Any) -> OffloadConfig:
    accelerator = getattr(getattr(args, "train", None), "accelerator", None)
    config = getattr(accelerator, "offload_config", None)
    return config if config is not None else OffloadConfig()


def _call_through_root_module(
    root_module: nn.Module,
    inner_module: nn.Module,
    fn: Callable[[], Any],
) -> Any:
    """Execute ``fn()`` via ``root_module.__call__`` so FSDP2/FSDP1 root hooks run.

    FSDP2 attaches unshard/reshard and backward reduce-scatter hooks to the root
    ``FSDPModule.__call__``; calling ``backbone(...)`` or ``raw.rl_forward(...)``
    directly would leave root parameters (``embed_tokens``, ``norm``, ``lm_head``)
    sharded as DTensors.
    """
    orig_forward = inner_module.__dict__.get("forward")

    def _trampoline(_dummy=None):
        return fn()

    inner_module.__dict__["forward"] = _trampoline
    try:
        # Pass a dummy positional arg so PyTorch FSDP2's `_root_pre_forward`
        # `_to_kwargs(args, kwargs, ...)` returns non-empty tuples.
        return root_module(None)
    finally:
        if orig_forward is None:
            inner_module.__dict__.pop("forward", None)
        else:
            inner_module.__dict__["forward"] = orig_forward


def _extract_backbone_and_lm_head(model: nn.Module) -> tuple[nn.Module | None, nn.Module | None]:
    """Locate ``(backbone, lm_head)`` on standard HF/VeOmni causal LMs and VLMs."""
    raw = model.module if hasattr(model, "module") and isinstance(model.module, nn.Module) else model
    lm_head = getattr(raw, "lm_head", None)
    if lm_head is None and hasattr(raw, "get_output_embeddings"):
        lm_head = raw.get_output_embeddings()

    for attr in ("model", "transformer", "language_model", "base_model"):
        backbone = getattr(raw, attr, None)
        if isinstance(backbone, nn.Module):
            if lm_head is None and hasattr(backbone, "lm_head"):
                lm_head = backbone.lm_head
            if hasattr(backbone, "model") and isinstance(backbone.model, nn.Module) and attr == "language_model":
                return backbone.model, lm_head
            return backbone, lm_head
    return None, lm_head


def _collect_basic_modules(model: nn.Module, arg_basic_modules: Sequence[str]) -> list[str]:
    """Merge ``_no_split_modules`` across top-level, vision, and language submodules."""
    names: set[str] = set(arg_basic_modules or ())
    for candidate in (
        model,
        getattr(model, "vision_encoder", None),
        getattr(model, "language_model", None),
        getattr(model, "model", None),
    ):
        if candidate is not None:
            names.update(getattr(candidate, "_no_split_modules", None) or ())
    return sorted(names)


class VeOmniRLTrainer:
    """Passive, step-driven RL engine reusing Open-VeOmni's Pretrain stack.

    Supports ``actor``, ``ref``, and ``critic`` roles, dual-file configuration
    (Pretrain ``VeOmniArguments`` + ``RLRuntimeConfig``), fused policy head
    (``chunk_logprobs`` without materializing ``[T, V]`` logits), built-in
    MoE Router Replay (R2/R3), automatic MoE RL invariants, Skip-MTP isolation,
    and unified HF weight streaming export.
    """

    def __init__(
        self,
        args: VeOmniArguments | None = None,
        rl_config: RLRuntimeConfig | None = None,
        *,
        model: nn.Module | None = None,
        device: str | torch.device | None = None,
        auto_initialize: bool = True,
        parallelize: bool | None = None,
        build_optimizer: bool = True,
        policy_head_fn: Callable[..., Any] | None = None,
        enable_prefetch: bool | None = None,
        resolve_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.args: VeOmniArguments | None = args
        self.rl_config: RLRuntimeConfig = rl_config or RLRuntimeConfig()
        self.parallel_state_name: str = self.rl_config.parallel_state_name
        self._injected_model: nn.Module | None = model
        self._parallelize_override: bool | None = parallelize
        self._build_optimizer_on_init: bool = build_optimizer
        self._policy_head_fn: Callable[..., Any] | None = policy_head_fn
        self._enable_prefetch: bool = (
            self.rl_config.enable_microbatch_prefetch if enable_prefetch is None else bool(enable_prefetch)
        )
        self._resolve_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = resolve_fn
        self._initialized: bool = False
        self._rl_role_prepared: bool = False
        self._forward_only: bool = self.rl_config.role == "ref"
        self.statistics_step: int = 0
        self._global_step: int = 0
        self._last_forward_metrics: dict[str, Any] = {}

        if device is not None:
            self.device = torch.device(device)
        elif get_device_type() != "cpu":
            local_rank = args.train.local_rank if args is not None else 0
            self.device = torch.device(f"{get_device_type()}:{local_rank}")
        else:
            self.device = torch.device("cpu")

        self.model: nn.Module | None = None
        self.model_config: Any = None
        self.optimizer: Any = None
        self.lr_scheduler: Any = None
        self.value_head: nn.Module | None = None
        self.router_replay: MoERouterReplay | None = None
        self.get_optimizer_pre_hook: Callable | None = None
        self.model_fwd_context: Any = nullcontext()
        self.model_bwd_context: Any = nullcontext()
        self.isolated_mtp_fqns: list[str] = []
        self.applied_invariants: dict[str, Any] = {}
        self.checkpointer: Any = None
        self._prefetcher: RLMicroBatchPrefetcher | None = None

        if auto_initialize:
            self.initialize()

    @classmethod
    def from_yaml(
        cls,
        pretrain_yaml: str | Path,
        rl_runtime_yaml: str | Path | None = None,
        *,
        role: str | None = None,
        overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> VeOmniRLTrainer:
        """Construct ``VeOmniRLTrainer`` from a Pretrain YAML + optional ``rl_runtime.yaml``."""
        from ..arguments import parse_args

        cli_overrides: list[str] = [str(pretrain_yaml)]
        for k, v in (overrides or {}).items():
            cli_overrides.append(f"--{k}={v}")
        args = parse_args(VeOmniArguments, argv=cli_overrides)
        rl_cfg = RLRuntimeConfig.from_yaml(rl_runtime_yaml) if rl_runtime_yaml is not None else RLRuntimeConfig()
        if role is not None:
            rl_cfg.role = role  # type: ignore[assignment]
        return cls(args=args, rl_config=rl_cfg, **kwargs)

    # ------------------------------------------------------------------
    # Initialization & Lifecycle
    # ------------------------------------------------------------------
    def _should_parallelize(self) -> bool:
        if self._parallelize_override is not None:
            return self._parallelize_override
        return self.args is not None and dist.is_initialized()

    def _register_parallel_state(self) -> None:
        if self.args is None or not dist.is_initialized():
            return
        init_parallel_state_from_config(self.args.model.accelerator, name=self.parallel_state_name)

    def _build_model(self) -> None:
        if self._injected_model is not None:
            self.model = self._injected_model
            self.model_config = getattr(self.model, "config", None)
        else:
            if self.args is None:
                raise ValueError("VeOmniRLTrainer requires either `args` or an explicit `model`.")
            acc = self.args.model.accelerator
            fsdp_mp = acc.fsdp_config.mixed_precision.enable
            self.model = build_foundation_model(
                config_path=self.args.model.config_path,
                weights_path=self.args.model.model_path,
                torch_dtype="float32" if fsdp_mp else "bfloat16",
                init_device=acc.init_device,
                ops_implementation=self.args.model.ops_implementation,
                config_kwargs=self.args.model.model_config,
                modeling_backend=self.args.model.modeling_backend,
            )
            self.model_config = getattr(self.model, "config", None)

        self.get_optimizer_pre_hook = getattr(self.model, "get_optimizer_pre_hook", None)

    def _build_parallelized_model(self) -> None:
        assert self.model is not None
        if not self._should_parallelize():
            if any(p.is_meta for p in self.model.parameters()):
                raise ValueError(
                    "Single-process VeOmniRLTrainer cannot materialize a meta-initialized model without "
                    "parallelization; set model.accelerator.init_device to 'cuda', 'npu', or 'cpu'."
                )
            self.model.to(self.device)
            return

        assert self.args is not None
        args = self.args
        if bool(args.model.lora_config):
            raise NotImplementedError(
                "LoRA (model.lora_config) is not yet supported in VeOmniRLTrainer; leave model.lora_config empty."
            )
        offload_config = _resolve_offload_config(args)
        if offload_config.enable_async_activation:
            apply_async_activation_offload(
                self.model,
                offload_config.activation_offload_modules,
                host_cache_limit_bytes=int(offload_config.activation_offload_host_cache_limit_gb * 1024**3),
            )

        kwargs: dict[str, Any] = {}
        if hasattr(self.model, "get_parallel_plan"):
            kwargs["cpu_load_param_name"] = getattr(self.model.get_parallel_plan(), "cpu_load_param_name", None)
        if args.model.fqn_to_index_mapping is not None:
            kwargs["fqn_to_index_mapping"] = args.model.fqn_to_index_mapping

        acc = args.model.accelerator
        opt_cfg = args.model.optimizer
        muon_expert_zero_comm = opt_cfg.type == "muon" and opt_cfg.muon_expert_zero_comm
        skip_hf_weight_load = should_skip_hf_weight_load(
            args.train.checkpoint.load_path,
            args.model.lora_config,
        )

        self.model = build_parallelize_model(
            self.model,
            init_device=acc.init_device,
            weights_path=args.model.model_path,
            should_skip_hf_weight_load=skip_hf_weight_load,
            enable_reshard_after_forward=acc.fsdp_config.reshard_after_forward,
            mixed_precision=acc.fsdp_config.mixed_precision,
            enable_gradient_checkpointing=acc.gradient_checkpointing.enable,
            basic_modules=_collect_basic_modules(self.model, args.model.basic_modules),
            enable_reentrant=acc.gradient_checkpointing.enable_reentrant,
            early_stop=acc.gradient_checkpointing.early_stop,
            enable_forward_prefetch=acc.fsdp_config.forward_prefetch,
            enable_fsdp_offload=acc.fsdp_config.offload,
            fsdp_offload_pin_memory=acc.fsdp_config.offload_pin_memory,
            broadcast_model_weights_from_rank0=args.model.broadcast_model_weights_from_rank0,
            extra_parallel_stream_load=args.model.extra_parallel_stream_load,
            max_load_broadcast_size=acc.fsdp_config.max_load_broadcast_size,
            muon_expert_zero_comm=muon_expert_zero_comm,
            compile_config=CompileConfig(
                **{f.name: getattr(acc.torch_compile, f.name) for f in fields(CompileConfig)}
            ),
            **kwargs,
        )

    def _build_optimizer_and_scheduler(self) -> None:
        assert self.model is not None
        if self.rl_config.role == "ref":
            self.optimizer = None
            self.lr_scheduler = None
            return

        if self.args is not None:
            acc = self.args.model.accelerator
            opt_cfg = self.args.model.optimizer
            fsdp_cpu_offload = bool(acc.fsdp_config.offload)
            self.optimizer = build_optimizer(
                self.model,
                lr=opt_cfg.lr,
                betas=opt_cfg.betas,
                weight_decay=opt_cfg.weight_decay,
                fused=(self.device.type != "cpu") and (not fsdp_cpu_offload),
                optimizer_type=opt_cfg.type,
                no_decay_modules=opt_cfg.no_decay_modules,
                no_decay_params=opt_cfg.no_decay_params,
                optimizer_config=opt_cfg,
            )
            if self.get_optimizer_pre_hook is not None:
                hook = self.get_optimizer_pre_hook(
                    self.model,
                    self.model_config,
                    acc.fsdp_config.fsdp_mode,
                )
                self.optimizer.register_step_pre_hook(hook)

            raw_train_steps = getattr(self.args.train, "_train_steps", -1)
            total_steps = max(
                1,
                int(
                    raw_train_steps if raw_train_steps and raw_train_steps > 0 else (self.args.train.max_steps or 1000)
                ),
            )
            self.lr_scheduler = build_lr_scheduler(
                self.optimizer,
                train_steps=total_steps * max(1, int(self.args.train.num_train_epochs)),
                lr=opt_cfg.lr,
                lr_min=opt_cfg.lr_min,
                lr_decay_style=opt_cfg.lr_decay_style,
                lr_decay_ratio=opt_cfg.lr_decay_ratio,
                lr_warmup_ratio=opt_cfg.lr_warmup_ratio,
                lr_start=opt_cfg.lr_start,
            )
        else:
            params = [p for p in self.model.parameters() if p.requires_grad]
            self.optimizer = torch.optim.AdamW(params, lr=1e-5)
            self.lr_scheduler = None

    def _build_training_context(self) -> None:
        if self.args is None:
            self.model_fwd_context, self.model_bwd_context = nullcontext(), nullcontext()
            return
        offload_config = _resolve_offload_config(self.args)
        if offload_config.enable_async_activation:
            self.model_fwd_context, self.model_bwd_context = nullcontext(), nullcontext()
            return
        self.model_fwd_context, self.model_bwd_context = build_activation_offloading_context(
            offload_config.enable_activation,
            self.args.model.accelerator.gradient_checkpointing.enable,
            offload_config.activation_gpu_limit,
        )

    @property
    def forward_only(self) -> bool:
        return self._forward_only

    @property
    def global_step(self) -> int:
        return self._global_step

    @property
    def optimizers(self) -> list[Any]:
        return [self.optimizer] if self.optimizer is not None else []

    def get_parameter_meshes(self) -> tuple[Any, Any, Any]:
        """Return ``(fsdp_mesh, ep_mesh, oe_mesh)`` parameter device meshes."""
        ps = get_parallel_state()
        fsdp_mesh = None
        ep_mesh = None
        if getattr(ps, "device_mesh", None) is not None:
            fsdp_mesh = getattr(ps, "fsdp_mesh", None) or getattr(ps, "dp_mesh", None)
            if getattr(ps, "ep_enabled", False):
                ep_mesh = getattr(ps, "ep_mesh", None)
        raw = (
            self.model.module
            if self.model is not None and hasattr(self.model, "module") and isinstance(self.model.module, nn.Module)
            else self.model
        )
        oe_mesh = getattr(raw, "oe_mesh", None) if raw is not None else None
        return fsdp_mesh, ep_mesh, oe_mesh

    def prepare_rl_role(
        self,
        role: str | None = None,
        *,
        with_optimizer: bool | None = None,
        freeze_mtp_modules: bool | None = None,
    ) -> None:
        """Configure model parameters and auxiliary heads for ``actor``/``ref``/``critic``."""
        assert self.model is not None
        target_role = role or self.rl_config.role
        self.rl_config.role = target_role  # type: ignore[assignment]
        if with_optimizer is not None:
            self._build_optimizer_on_init = bool(with_optimizer)
        if freeze_mtp_modules is not None:
            self.rl_config.skip_mtp = bool(freeze_mtp_modules)

        if target_role == "ref":
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()
            self._forward_only = True
        elif target_role == "critic":
            self._forward_only = False
            if (
                not hasattr(self.model, "v_head")
                and not hasattr(self.model, "value_head")
                and not hasattr(self.model, "score")
            ):
                hidden_size = getattr(self.model_config, "hidden_size", None)
                if hidden_size is None and hasattr(self.model_config, "text_config"):
                    hidden_size = getattr(self.model_config.text_config, "hidden_size", None)
                if hidden_size is not None:
                    self.value_head = nn.Linear(int(hidden_size), int(self.rl_config.value_head_num_heads), bias=False)
                    self.model.v_head = self.value_head
        elif target_role == "actor":
            self._forward_only = False
        else:
            raise ValueError(f"Unknown RL role {target_role!r}; expected 'actor', 'ref', or 'critic'.")

    def initialize(self) -> VeOmniRLTrainer:
        """Build model, apply RL invariants / MTP isolation / router replay, parallelize, and create optimizer."""
        if self._initialized:
            return self

        load_plugins()

        if self.device.type != "cpu" and self.args is not None:
            get_torch_device().set_device(self.device)
            if not dist.is_initialized() and self.args.train.world_size > 1:
                dist.init_process_group(backend=get_dist_comm_backend())

        if self.args is not None:
            self._register_parallel_state()
            helper.set_seed(self.args.train.seed, self.args.train.enable_full_determinism)
            helper.enable_high_precision_for_bf16()

        ps_ctx = use_parallel_state(self.parallel_state_name) if self._should_parallelize() else nullcontext()
        with ps_ctx:
            self._build_model()
            assert self.model is not None

            if self.rl_config.enforce_moe_rl_invariants:
                self.applied_invariants = apply_rl_model_invariants(
                    self.model_config,
                    self.model,
                    freeze_moe_gating=self.rl_config.freeze_moe_gating,
                )

            if self.rl_config.skip_mtp:
                self.isolated_mtp_fqns = isolate_mtp_modules(self.model, config=self.model_config)

            self.prepare_rl_role(self.rl_config.role)
            self._build_parallelized_model()
            if self._build_optimizer_on_init:
                self._build_optimizer_and_scheduler()
            self._build_training_context()

            if self.rl_config.router_replay_mode != "disabled":
                self.router_replay = MoERouterReplay(monitor_mismatch=self.rl_config.monitor_expert_mismatch)
                # Validate unless model is a synthetic/custom test module without a HuggingFace model_type.
                has_model_type = getattr(self.model_config, "model_type", None) is not None
                if has_model_type:
                    validate_model_for_replay(self.model)

            if self.args is not None:
                self.checkpointer = build_checkpointer(
                    dist_backend=self.args.model.accelerator.fsdp_config.fsdp_mode,
                    ckpt_manager=self.args.train.checkpoint.manager,
                )
                if self.args.train.checkpoint.load_path:
                    self.load_checkpoint(self.args.train.checkpoint.load_path)

            if self._enable_prefetch:
                self._prefetcher = self.build_prefetcher(resolve_fn=self._resolve_fn)

        self._initialized = True
        self._rl_role_prepared = True
        return self

    # ------------------------------------------------------------------
    # Residency & Mode Context Managers
    # ------------------------------------------------------------------
    @property
    def supports_phase_memory_offload(self) -> bool:
        return self.device.type != "cpu"

    def move_role_memory(
        self,
        device: str | torch.device,
        *,
        model: bool = True,
        optimizer: bool = True,
        empty_cache: bool = True,
    ) -> None:
        """Move role model/optimizer residency between CPU and GPU."""
        if not self._rl_role_prepared:
            raise RuntimeError("move_role_memory requires successful initialize/prepare_rl_role")
        self.to(device, model=model, optimizer=optimizer, grad=False)
        if empty_cache and get_device_type() != "cpu":
            empty_cache()

    @property
    def supports_activation_buffer_release(self) -> bool:
        return bool(self.args is not None and _resolve_offload_config(self.args).enable_async_activation)

    def release_activation_offload_buffer(self) -> None:
        """Release async activation offload host buffers if active."""
        if not self._rl_role_prepared:
            raise RuntimeError("release_activation_offload_buffer requires successful initialize/prepare_rl_role")
        if self.model is None:
            return
        for mod in self.model.modules():
            release_fn = getattr(mod, "release_offload_buffer", None)
            if callable(release_fn):
                release_fn()

    def release_process_resources(self) -> None:
        """Release role-level cached state when shutting down a dedicated worker process."""
        if self._prefetcher is not None:
            self._prefetcher.close()
            self._prefetcher = None
        if self.router_replay is not None:
            self.router_replay.clear()
        if get_device_type() != "cpu":
            empty_cache()

    def restore_rl_step(self, step: int) -> None:
        """Restore the externally coordinated RL global step."""
        if isinstance(step, bool) or not isinstance(step, Integral) or step < 0:
            raise ValueError(f"RL role step must be a non-negative integer, got {step!r}")
        self._global_step = int(step)

    @contextmanager
    def _forward_only_mode(self) -> Iterator[None]:
        assert self.model is not None
        was_training = self.model.training
        prev_forward_only = self._forward_only
        self._forward_only = True
        try:
            self.model.eval()
            with torch.no_grad():
                yield
        finally:
            self._forward_only = prev_forward_only
            self.model.train(was_training)

    def to(
        self,
        device: str | torch.device,
        *,
        model: bool = True,
        optimizer: bool = True,
        grad: bool = False,
    ) -> None:
        """Move model parameters, optimizer states, and/or gradients between CPU and GPU."""
        assert self.model is not None
        target = torch.device(device)
        if target.type == "cpu":
            if model:
                offload_model_to_cpu(self.model)
            if optimizer and self.optimizer is not None:
                offload_optimizer(self.optimizer)
            if grad:
                offload_gradients(self.model)
        else:
            if model:
                load_model_to_gpu(self.model, device=target)
            if optimizer and self.optimizer is not None:
                cpu_offload = bool(getattr(self.model, "_fsdp_cpu_offload_enabled", False)) or (
                    bool(self.args.model.accelerator.fsdp_config.offload) if self.args is not None else False
                )
                load_optimizer(self.optimizer, device=target, cpu_offload=cpu_offload)
            if grad:
                load_gradients(self.model, device=target)

    @contextmanager
    def train_mode(self) -> Iterator[VeOmniRLTrainer]:
        """Enter active training scope (load GPU residency if offloaded, set train mode, bind ParallelState)."""
        assert self.model is not None
        ps_ctx = use_parallel_state(self.parallel_state_name) if self._should_parallelize() else nullcontext()
        with ps_ctx:
            if self.device.type != "cpu":
                if self.rl_config.param_offload:
                    self.to(self.device, model=True, optimizer=False, grad=False)
                if self.rl_config.optimizer_offload and self.optimizer is not None:
                    self.to(self.device, model=False, optimizer=True, grad=False)
                if self.rl_config.grad_offload:
                    self.to(self.device, model=False, optimizer=False, grad=True)
            self.model.train()
            try:
                yield self
            finally:
                if self.device.type != "cpu":
                    if self.rl_config.grad_offload:
                        self.to("cpu", model=False, optimizer=False, grad=True)
                    if self.rl_config.optimizer_offload and self.optimizer is not None:
                        self.to("cpu", model=False, optimizer=True, grad=False)
                    if self.rl_config.param_offload:
                        self.to("cpu", model=True, optimizer=False, grad=False)

    @contextmanager
    def eval_mode(self) -> Iterator[VeOmniRLTrainer]:
        """Enter inference/logprob scope (no grad, load weights if offloaded, set eval mode)."""
        assert self.model is not None
        ps_ctx = use_parallel_state(self.parallel_state_name) if self._should_parallelize() else nullcontext()
        with ps_ctx:
            if self.device.type != "cpu" and self.rl_config.param_offload:
                self.to(self.device, model=True, optimizer=False, grad=False)
            was_training = self.model.training
            self.model.eval()
            try:
                with torch.no_grad():
                    yield self
            finally:
                if was_training:
                    self.model.train()
                if self.device.type != "cpu" and self.rl_config.param_offload:
                    self.to("cpu", model=True, optimizer=False, grad=False)

    # ------------------------------------------------------------------
    # Forward / Backward / Policy Head
    # ------------------------------------------------------------------
    def build_preprocessor(self) -> RLMicroBatchPreprocessor:
        """Return a stateless CPU preprocessor matching this trainer's SP and RL config."""
        ps = get_parallel_state()
        sp_size = ps.sp_size if ps.sp_enabled else 1
        sp_rank = ps.sp_rank if ps.sp_enabled else 0
        return RLMicroBatchPreprocessor(
            self.rl_config,
            model_config=self.model_config,
            sequence_parallel_size=sp_size,
            sequence_parallel_rank=sp_rank,
        )

    def build_prefetcher(
        self,
        *,
        preprocessor: RLMicroBatchPreprocessor | None = None,
        resolve_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> RLMicroBatchPrefetcher:
        """Return a depth-1 async CPU prefetcher bound to this trainer's preprocessor."""
        eff_resolve = self._resolve_fn if resolve_fn is None else resolve_fn
        return RLMicroBatchPrefetcher(
            preprocessor if preprocessor is not None else self.build_preprocessor(),
            resolve_fn=eff_resolve,
        )

    @contextmanager
    def prefetch_microbatches(
        self,
        microbatches: Iterable[Any],
        *,
        options: Mapping[str, Any] | None = None,
        contexts: Sequence[Any] | None = None,
        resolve_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        stage_fn: Callable[[int, Any], tuple[dict[str, Any], dict[str, Any], Any]] | None = None,
    ) -> Iterator[tuple[Iterator[tuple[dict[str, Any], dict[str, Any], Any]], Callable[..., None]]]:
        """Overlap CPU packing/SP slicing for microbatch ``i + 1`` with GPU compute for ``i``."""
        if self._prefetcher is None:
            self._prefetcher = self.build_prefetcher()
        with self._prefetcher.start(
            microbatches,
            options=options,
            contexts=contexts,
            resolve_fn=resolve_fn,
            stage_fn=stage_fn,
        ) as stream_and_release:
            yield stream_and_release

    def _prepare_micro_batch(
        self,
        micro_batch: dict[str, Any],
    ) -> tuple[dict[str, Any], PackedRLBatchMeta]:
        if "cu_seq_lens_q" in micro_batch and "shift_labels" in micro_batch and "meta" in micro_batch:
            return micro_batch, micro_batch["meta"]
        return self.build_preprocessor().prepare_batch(micro_batch)

    def _move_batch_to_device(self, batch: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.to(self.device, non_blocking=True)
            else:
                out[k] = v
        return out

    def _compute_policy_head(
        self,
        hidden_states: torch.Tensor,
        lm_head: nn.Module,
        shift_labels: torch.Tensor,
        *,
        temperature: float,
        compute_entropy: bool,
        sampling_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute per-token ``(log_probs, entropy)`` via fused chunked kernel or eager logits."""
        if self.rl_config.use_fused_policy_head and getattr(lm_head, "bias", None) is None:
            log_probs, entropy = chunk_logprobs_function(
                hidden_states=hidden_states,
                weights=lm_head.weight,
                labels=shift_labels,
                shift_labels=shift_labels,
                temperature=temperature,
                chunk_size=self.rl_config.chunk_logprobs_size,
                sampling_mask=sampling_mask,
            )
            return log_probs, (entropy if compute_entropy else None)

        # Eager fallback (used for parity verification or biased heads).
        logits = lm_head(hidden_states).float()
        if temperature != 1.0:
            logits = logits / float(temperature)
        if sampling_mask is not None:
            sm = sampling_mask.to(device=logits.device, dtype=torch.bool)
            if sm.ndim < logits.ndim:
                sm = sm.view(*logits.shape)
            logits = logits.masked_fill(~sm, float("-inf"))
        log_softmax = F.log_softmax(logits, dim=-1)
        safe_labels = shift_labels.clamp(min=0).long()
        gathered = torch.gather(log_softmax, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
        valid = (shift_labels != -100).to(dtype=gathered.dtype)
        log_probs = gathered * valid

        entropy: torch.Tensor | None = None
        if compute_entropy:
            probs = torch.exp(log_softmax)
            ent = -(probs * torch.where(probs > 0, log_softmax, torch.zeros_like(log_softmax))).sum(dim=-1)
            entropy = ent * valid
        return log_probs, entropy

    def _run_policy_head(
        self,
        hidden_states: torch.Tensor,
        lm_head: nn.Module,
        shift_labels: torch.Tensor,
        *,
        temperature: float,
        compute_entropy: bool,
        sampling_mask: torch.Tensor | None = None,
        policy_head_fn: Callable[..., Any] | None = None,
        policy_head_inputs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
        """Dispatch to caller-injected ``policy_head_fn`` or the built-in fused/eager head."""
        if policy_head_fn is not None:
            head_kwargs = {
                "temperature": temperature,
                "compute_entropy": compute_entropy,
                "sampling_mask": sampling_mask,
                **(policy_head_inputs or {}),
            }
            head_out = policy_head_fn(
                hidden_states=hidden_states,
                lm_head=lm_head,
                shift_labels=shift_labels,
                **head_kwargs,
            )
            if isinstance(head_out, dict):
                return head_out.get("log_probs"), head_out.get("entropy"), head_out
            if isinstance(head_out, tuple) and len(head_out) == 2:
                return head_out[0], head_out[1], {}
            return head_out, None, {}
        lp, ent = self._compute_policy_head(
            hidden_states,
            lm_head,
            shift_labels,
            temperature=temperature,
            compute_entropy=compute_entropy,
            sampling_mask=sampling_mask,
        )
        return lp, ent, {}

    def forward_micro_batch(
        self,
        micro_batch: dict[str, Any],
        *,
        compute_entropy: bool | None = None,
        entropy_requires_grad: bool | None = None,
        temperature: float | None = None,
        router_replay_action: RouterReplayAction | None = None,
        router_targets: Sequence[torch.Tensor] | None = None,
        reuse_old_experts: bool | None = None,
        output_selected_experts: bool = False,
        monitor_expert_mismatch: bool | None = None,
        skip_mtp_compute: bool = True,
        update_gate_ema: bool = False,
        return_hidden_states: bool = False,
        policy_head_fn: Callable[..., Any] | None = None,
        policy_head_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run one RL micro-batch forward and return ``log_probs``, optional ``entropy``, and metadata."""
        assert self.model is not None
        del skip_mtp_compute, update_gate_ema
        head_inputs = dict(policy_head_inputs or {})
        eff_head_fn = policy_head_fn if policy_head_fn is not None else self._policy_head_fn
        if compute_entropy is None and "compute_entropy" in head_inputs:
            eff_entropy = bool(head_inputs["compute_entropy"])
        else:
            eff_entropy = self.rl_config.compute_entropy if compute_entropy is None else compute_entropy
        if entropy_requires_grad is None and "entropy_requires_grad" in head_inputs:
            eff_entropy_grad = bool(head_inputs["entropy_requires_grad"])
        else:
            eff_entropy_grad = True if entropy_requires_grad is None else bool(entropy_requires_grad)
        if temperature is None and "temperature" in head_inputs:
            eff_temp = float(head_inputs["temperature"])
        else:
            eff_temp = self.rl_config.temperature if temperature is None else float(temperature)
        eff_monitor_mismatch = (
            self.rl_config.monitor_expert_mismatch
            if monitor_expert_mismatch is None
            else bool(monitor_expert_mismatch)
        )

        prepared, meta = self._prepare_micro_batch(micro_batch)
        device_batch = self._move_batch_to_device(prepared)
        device_batch.pop("meta", None)

        # Configure MoE router replay for this micro-batch if active.
        if self.router_replay is not None:
            action = router_replay_action
            if action is None:
                if reuse_old_experts is False and not output_selected_experts:
                    action = RouterReplayAction.DISABLED
                elif "routed_experts" in device_batch or router_targets is not None:
                    action = RouterReplayAction.REPLAY
                elif output_selected_experts or self.rl_config.router_replay_mode == "R2":
                    action = RouterReplayAction.RECORD
                else:
                    action = RouterReplayAction.DISABLED

            if action is RouterReplayAction.RECORD:
                self.router_replay.begin_record()
            elif action is RouterReplayAction.REPLAY:
                targets = router_targets
                if targets is None and "routed_experts" in device_batch:
                    routed = device_batch["routed_experts"]
                    # [T, num_layers, top_k] -> list of num_layers x [T, top_k]
                    targets = [routed[:, layer_idx, :] for layer_idx in range(routed.shape[1])]
                self.router_replay.begin_replay(monitor_mismatch=eff_monitor_mismatch)
                self.router_replay.begin_microbatch(targets=targets)
            else:
                self.router_replay.clear()

        shift_labels = device_batch.pop("shift_labels")
        sampling_mask = device_batch.pop("sampling_mask", None)
        device_batch.pop("routed_experts", None)
        labels = device_batch.pop("labels", None)

        raw = (
            self.model.module
            if hasattr(self.model, "module") and isinstance(self.model.module, nn.Module)
            else self.model
        )

        # Bind this trainer's router replay manager for the duration of this forward
        # so colocated actor/ref/critic trainers in the same process stay isolated.
        prev_replay = get_active_replay()
        set_active_replay(self.router_replay)
        try:
            with self.model_fwd_context:
                if hasattr(raw, "rl_forward") and callable(raw.rl_forward):

                    def _run_adapter_rl_forward():
                        adapter_out = raw.rl_forward(
                            **device_batch,
                            shift_labels=shift_labels,
                            temperature=eff_temp,
                            compute_entropy=eff_entropy,
                            sampling_mask=sampling_mask,
                            use_fused_policy_head=self.rl_config.use_fused_policy_head,
                            chunk_size=self.rl_config.chunk_logprobs_size,
                            role=self.rl_config.role,
                            policy_head_fn=eff_head_fn,
                            policy_head_inputs=head_inputs,
                        )
                        hs = adapter_out.get("hidden_states")
                        extra_head: dict[str, Any] = {}
                        if "log_probs" in adapter_out:
                            lp = adapter_out["log_probs"]
                            ent = adapter_out.get("entropy")
                            vals = adapter_out.get("values")
                            extra_head = {
                                k: v
                                for k, v in adapter_out.items()
                                if k not in ("hidden_states", "lm_head", "log_probs", "entropy", "values")
                            }
                        else:
                            head = adapter_out["lm_head"]
                            lp, ent, extra_head = self._run_policy_head(
                                hs,
                                head,
                                shift_labels,
                                temperature=eff_temp,
                                compute_entropy=eff_entropy,
                                sampling_mask=sampling_mask,
                                policy_head_fn=eff_head_fn,
                                policy_head_inputs=head_inputs,
                            )
                            vals = adapter_out.get("values")
                        return lp, ent, vals, (hs if return_hidden_states else None), extra_head

                    log_probs, entropy, values, hidden_states, extra_head_outputs = _call_through_root_module(
                        self.model, raw, _run_adapter_rl_forward
                    )
                else:
                    backbone, lm_head = _extract_backbone_and_lm_head(self.model)
                    values = None
                    extra_head_outputs = {}
                    if backbone is not None and lm_head is not None:

                        def _run_backbone_rl_forward():
                            # Call backbone inside root_module.__call__ so FSDP2 root params
                            # (embed_tokens, norm, lm_head) unshard without materializing [T, V] logits.
                            fwd_kwargs = dict(device_batch)
                            fwd_kwargs["use_cache"] = False
                            backbone_sig = getattr(backbone.forward, "__code__", None)
                            has_var_kw = bool(backbone_sig and (backbone_sig.co_flags & 0x08))
                            if not has_var_kw and backbone_sig is not None:
                                allowed = set(
                                    backbone_sig.co_varnames[
                                        : backbone_sig.co_argcount + backbone_sig.co_kwonlyargcount
                                    ]
                                )
                                fwd_kwargs = {k: v for k, v in fwd_kwargs.items() if k in allowed}
                            backbone_out = backbone(**fwd_kwargs)
                            hs = (
                                backbone_out.last_hidden_state
                                if hasattr(backbone_out, "last_hidden_state")
                                else backbone_out[0]
                            )
                            vals = None
                            if self.rl_config.role == "critic":
                                v_head = (
                                    getattr(raw, "v_head", None)
                                    or getattr(raw, "value_head", None)
                                    or getattr(raw, "score", None)
                                )
                                if v_head is not None:
                                    vals = v_head(hs)
                            lp, ent, extra_head = self._run_policy_head(
                                hs,
                                lm_head,
                                shift_labels,
                                temperature=eff_temp,
                                compute_entropy=eff_entropy,
                                sampling_mask=sampling_mask,
                                policy_head_fn=eff_head_fn,
                                policy_head_inputs=head_inputs,
                            )
                            return lp, ent, vals, (hs if return_hidden_states else None), extra_head

                        log_probs, entropy, values, hidden_states, extra_head_outputs = _call_through_root_module(
                            self.model, raw, _run_backbone_rl_forward
                        )
                    else:
                        # Generic fallback for arbitrary nn.Module returning logits.
                        model_sig = getattr(self.model.forward, "__code__", None)
                        has_var_kw = bool(model_sig and (model_sig.co_flags & 0x08))
                        fwd_kwargs = dict(device_batch)
                        if not has_var_kw and model_sig is not None:
                            allowed = set(model_sig.co_varnames[: model_sig.co_argcount + model_sig.co_kwonlyargcount])
                            fwd_kwargs = {k: v for k, v in fwd_kwargs.items() if k in allowed}
                        out = self.model(**fwd_kwargs)
                        logits = out.logits if hasattr(out, "logits") else out
                        hidden_states = getattr(out, "hidden_states", None)
                        logits = logits.float()
                        if eff_temp != 1.0:
                            logits = logits / eff_temp
                        if sampling_mask is not None:
                            sm = sampling_mask.to(device=logits.device, dtype=torch.bool).view(*logits.shape)
                            logits = logits.masked_fill(~sm, float("-inf"))
                        log_sm = F.log_softmax(logits, dim=-1)
                        safe_labels = shift_labels.clamp(min=0).long()
                        valid = (shift_labels != -100).to(dtype=log_sm.dtype)
                        log_probs = torch.gather(log_sm, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1) * valid
                        entropy = None
                        if eff_entropy:
                            probs = torch.exp(log_sm)
                            entropy = (
                                -(probs * torch.where(probs > 0, log_sm, torch.zeros_like(log_sm))).sum(dim=-1)
                            ) * valid
        finally:
            set_active_replay(prev_replay)

        # Gather across SP ranks and strip SP/FP8 padding.
        ps = get_parallel_state()
        if ps.sp_enabled and ps.sp_size > 1:
            if log_probs is not None:
                log_probs = gather_outputs(log_probs, gather_dim=-1, group=ps.sp_group)
            if entropy is not None:
                entropy = gather_outputs(entropy, gather_dim=-1, group=ps.sp_group)
            if values is not None:
                values = gather_outputs(values, gather_dim=-2, group=ps.sp_group)

        if log_probs is not None:
            log_probs = strip_rl_padding(log_probs, meta, seq_dim=-1)
        if entropy is not None:
            entropy = strip_rl_padding(entropy, meta, seq_dim=-1)
            if not eff_entropy_grad:
                entropy = entropy.detach()
        if values is not None:
            values = strip_rl_padding(values, meta, seq_dim=-2)

        result: dict[str, Any] = {
            "log_probs": log_probs,
            "meta": meta,
            "labels": labels,
        }
        for k, v in extra_head_outputs.items():
            if k not in result:
                result[k] = v
        if entropy is not None:
            result["entropy"] = entropy
        if values is not None:
            result["values"] = values
        if return_hidden_states and hidden_states is not None:
            result["hidden_states"] = hidden_states
        if self.router_replay is not None:
            if self.router_replay.action is RouterReplayAction.RECORD and self.router_replay.num_fired > 0:
                result["recorded_routed_experts"] = self.router_replay.take_recorded()
            elif self.router_replay.action is RouterReplayAction.REPLAY and eff_monitor_mismatch:
                result["router_mismatch"] = self.router_replay.take_expert_mismatch()
        return result

    def _run_forward_backward_batch(
        self,
        microbatches: Iterable[tuple[dict[str, Any], dict[str, Any], Any]],
        process_output: Callable[[dict[str, Any], Any], Any],
        *,
        forward_only: bool = False,
        release: Callable[[Any], None] | None = None,
        reshard_root_module: bool = False,
    ) -> list[Any]:
        results: list[Any] = []
        mismatch_values: list[float] = []
        release_takes_item = _release_accepts_item(release)
        ps_ctx = use_parallel_state(self.parallel_state_name) if self._should_parallelize() else nullcontext()

        with ps_ctx, self._forward_only_mode() if forward_only else nullcontext():
            for item in microbatches:
                prev_replay = get_active_replay()
                set_active_replay(self.router_replay)
                try:
                    batch, options, context = item
                    out = self.forward_micro_batch(batch, **(options or {}))
                    if "router_mismatch" in out:
                        mismatch_values.append(float(out["router_mismatch"].get("expert_mismatch_mean", 0.0)))

                    result = process_output(out, context)
                    if not forward_only:
                        with self.model_bwd_context:
                            result.backward()
                        result = result.detach()
                    results.append(result)
                    del out, result, batch, options, context
                finally:
                    set_active_replay(prev_replay)
                    if release is not None:
                        if release_takes_item:
                            release(item)
                        else:
                            release()
                    del item

        if forward_only and reshard_root_module and self.model is not None:
            reshard_fn = getattr(self.model, "reshard", None)
            if callable(reshard_fn):
                reshard_fn()

        self._last_forward_metrics = (
            {"expert_mismatch_mean": float(sum(mismatch_values) / len(mismatch_values))} if mismatch_values else {}
        )
        return results

    def forward_backward_batch(
        self,
        microbatches: Iterable[Any],
        process_output: Callable[[dict[str, Any], Any], Any],
        *,
        forward_only: bool = False,
        release: Callable[[Any], None] | None = None,
        reshard_root_module: bool = False,
    ) -> list[Any]:
        """Execute microbatches in input order.

        - When initialized with ``enable_microbatch_prefetch=True`` (or ``enable_prefetch=True``),
          accepts raw micro-batch dicts or ``(batch, options, context)`` triples and overlaps
          CPU preparation via :meth:`prefetch_microbatches` with automatic slot release.
        - Otherwise consumes a caller-provided lazy iterator of ``(batch, options, context)``
          triples directly (e.g. from an external orchestrator prefetcher).
        - Calls ``process_output(output, context)`` per microbatch; in training,
          the returned scalar loss is already weighted for the minibatch and is
          backpropagated directly without dividing by ``len(microbatches)``.
        - Releases every acquired item in ``finally`` even when processing fails.
        """
        if not self._rl_role_prepared:
            raise RuntimeError("forward_backward_batch requires a prepared role")

        if self._enable_prefetch:
            with self.prefetch_microbatches(microbatches) as (prefetched_iter, prefetch_release):
                if release is None:
                    chained_release: Callable[..., None] = prefetch_release
                else:
                    caller_takes_item = _release_accepts_item(release)

                    def chained_release(item: Any = None) -> None:
                        try:
                            if caller_takes_item:
                                release(item)
                            else:
                                release()
                        finally:
                            prefetch_release(item)

                return self._run_forward_backward_batch(
                    prefetched_iter,
                    process_output,
                    forward_only=forward_only,
                    release=chained_release,
                    reshard_root_module=reshard_root_module,
                )

        return self._run_forward_backward_batch(
            microbatches,
            process_output,
            forward_only=forward_only,
            release=release,
            reshard_root_module=reshard_root_module,
        )

    def forward_minibatch(
        self,
        microbatches: Iterable[Any],
        process_output: Callable[[dict[str, Any], Any], Any],
        *,
        release: Callable[[Any], None] | None = None,
        reshard_root_module: bool = False,
    ) -> list[Any]:
        """Run forward-only inference across a minibatch on the shared execution path."""
        return self.forward_backward_batch(
            microbatches,
            process_output,
            forward_only=True,
            release=release,
            reshard_root_module=reshard_root_module,
        )

    def train_minibatch(
        self,
        microbatches: Iterable[Any],
        loss_fn: Callable[[dict[str, Any], Any], torch.Tensor],
        *,
        release: Callable[[Any], None] | None = None,
        max_grad_norm: float | None = None,
    ) -> RLStepResult:
        """Run one full minibatch forward/backward + optimizer update; caller owns LR scheduler."""
        if not self._rl_role_prepared or self.forward_only or not self.optimizers:
            raise RuntimeError("train_minibatch requires a prepared training role with an optimizer")
        assert self.model is not None

        self.model.train()
        try:
            losses = self.forward_backward_batch(
                microbatches,
                loss_fn,
                forward_only=False,
                release=release,
            )
            if not losses:
                raise ValueError("train_minibatch requires at least one microbatch")
            grad_norm, metrics = self.optimizer_step_and_zero_grad(max_grad_norm=max_grad_norm)
            return RLStepResult(outputs=losses, grad_norm=grad_norm, metrics=metrics)
        except BaseException:
            self.optimizer_zero_grad(set_to_none=True)
            raise

    # ------------------------------------------------------------------
    # Optimizer & Scheduler Steps
    # ------------------------------------------------------------------
    def optimizer_zero_grad(self, set_to_none: bool = True) -> None:
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=set_to_none)
        if self.args is not None and self.args.model.accelerator.fsdp_config.offload:
            import ctypes
            import gc

            gc.collect()
            try:
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except OSError:
                pass

    def optimizer_step(self, max_grad_norm: float | None = None) -> dict[str, float]:
        assert self.model is not None
        if self.optimizer is None:
            return {"grad_norm": 0.0}

        eff_clip = max_grad_norm
        if eff_clip is None and self.args is not None:
            eff_clip = float(self.args.model.optimizer.max_grad_norm)

        grad_norm = 0.0
        ps_ctx = use_parallel_state(self.parallel_state_name) if self._should_parallelize() else nullcontext()
        with ps_ctx:
            if self._should_parallelize():
                if get_device_type() != "cpu":
                    empty_cache()
                # Always invoke veomni_clip_grad_norm on parallelized models even when
                # eff_clip <= 0: under DDP+SP it owns mandatory dp_sp gradient sync.
                gn = veomni_clip_grad_norm(self.model, float(eff_clip or 0.0))
                grad_norm = float(gn.item() if isinstance(gn, torch.Tensor) else gn)
            elif eff_clip is not None and eff_clip > 0:
                params = [p for p in self.model.parameters() if p.grad is not None]
                if params:
                    gn = torch.nn.utils.clip_grad_norm_(params, eff_clip)
                    grad_norm = float(gn.item() if isinstance(gn, torch.Tensor) else gn)
            else:
                grads = [p.grad.detach().float() for p in self.model.parameters() if p.grad is not None]
                if grads:
                    grad_norm = float(torch.linalg.vector_norm(torch.stack([g.norm() for g in grads])).item())

            self.optimizer.step()
        return {"grad_norm": grad_norm}

    def optimizer_step_and_zero_grad(self, max_grad_norm: float | None = None) -> tuple[float, dict[str, Any]]:
        """Clip gradients, step optimizer, zero grads, and return ``(grad_norm, metrics)``."""
        step_out = self.optimizer_step(max_grad_norm=max_grad_norm)
        self.optimizer_zero_grad(set_to_none=True)
        self.statistics_step += 1
        metrics = dict(self._last_forward_metrics)
        self._last_forward_metrics = {}
        return float(step_out["grad_norm"]), metrics

    def get_learning_rates(self) -> list[float]:
        """Return current optimizer param-group learning rates."""
        if self.optimizer is not None and getattr(self.optimizer, "param_groups", None):
            return [float(group.get("lr", 0.0)) for group in self.optimizer.param_groups]
        return [0.0]

    def lr_scheduler_step(self) -> float:
        """Advance role LR scheduler when requested by the external controller and return current LR."""
        if self.lr_scheduler is None:
            if self.optimizer is not None and getattr(self.optimizer, "param_groups", None):
                return float(self.optimizer.param_groups[0].get("lr", 0.0))
            return 0.0
        self.lr_scheduler.step()
        get_last = getattr(self.lr_scheduler, "get_last_lr", None)
        if callable(get_last):
            lrs = get_last()
            if lrs:
                return float(lrs[0])
        if self.optimizer is not None and getattr(self.optimizer, "param_groups", None):
            return float(self.optimizer.param_groups[0].get("lr", 0.0))
        return 0.0

    # ------------------------------------------------------------------
    # HF Weight Streaming Export & Checkpointing
    # ------------------------------------------------------------------
    def get_per_tensor_param(
        self,
        *,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
        converter: WeightConverter | None = None,
        split_fused_gate_up: bool = False,
        skip_predicate: Callable[[str, nn.Parameter], bool] | None = None,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Stream full HF-named ``(name, tensor)`` pairs for inference weight sync.

        Defaults ``dtype=None`` to preserve each parameter's native precision
        (e.g. FP32 linear-attention ``A_log`` / ``dt_bias`` in Qwen3.5) so the
        rollout engine casts each parameter to its own target dtype.
        """
        assert self.model is not None
        return export_hf_weights(
            self.model,
            dtype=dtype,
            device=device,
            converter=converter,
            split_fused_gate_up=split_fused_gate_up,
            skip_predicate=skip_predicate,
        )

    def get_per_tensor_param_shard(
        self,
        *,
        dtype: torch.dtype | None = torch.bfloat16,
        device: str | torch.device | None = None,
        converter: WeightConverter | None = None,
        shard_rank: int | None = None,
        shard_world_size: int | None = None,
        split_fused_gate_up: bool = False,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Stream disjoint per-rank HF weight shards for filesystem weight export."""
        assert self.model is not None
        return export_hf_weight_shards(
            self.model,
            dtype=dtype,
            device=device,
            converter=converter,
            shard_rank=shard_rank,
            shard_world_size=shard_world_size,
            split_fused_gate_up=split_fused_gate_up,
        )

    def save_hf_weights(
        self,
        output_dir: str,
        *,
        dtype: torch.dtype | None = torch.bfloat16,
        converter: WeightConverter | None = None,
        split_fused_gate_up: bool = False,
        rank0_only: bool = True,
        skip_predicate: Callable[[str, nn.Parameter], bool] | None = None,
    ) -> str | None:
        """Save full or sharded HF safetensors for filesystem-based rollout reload."""
        assert self.model is not None
        return save_hf_weights_safetensors(
            self.model,
            output_dir,
            dtype=dtype,
            converter=converter,
            split_fused_gate_up=split_fused_gate_up,
            rank0_only=rank0_only,
            skip_predicate=skip_predicate,
        )

    def save_checkpoint(self, path: str | Path, extra_state: dict[str, Any] | None = None) -> None:
        """Persist training state (model + optimizer + lr_scheduler + RNG + optional extra_state)."""
        assert self.model is not None
        merged_extra = dict(extra_state or {})
        if self.lr_scheduler is not None and hasattr(self.lr_scheduler, "state_dict"):
            merged_extra["_lr_scheduler_state_dict"] = self.lr_scheduler.state_dict()
        merged_extra["_rng_state"] = {
            "cpu": torch.get_rng_state(),
            "device": get_torch_device().get_rng_state() if get_device_type() != "cpu" else None,
        }
        if self.checkpointer is not None and self._should_parallelize():
            state = {"model": self.model, "optimizer": self.optimizer, "extra_state": merged_extra}
            self.checkpointer.save(str(path), state)
        else:
            out = Path(path)
            out.mkdir(parents=True, exist_ok=True)
            payload: dict[str, Any] = {
                "model": self.model.state_dict(),
                "extra_state": merged_extra,
            }
            if self.optimizer is not None:
                payload["optimizer"] = self.optimizer.state_dict()
            torch.save(payload, out / "rl_checkpoint.pt")

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        """Restore training state saved by :meth:`save_checkpoint`."""
        assert self.model is not None
        if self.checkpointer is not None and self._should_parallelize():
            state: dict[str, Any] = {"model": self.model, "optimizer": self.optimizer, "extra_state": {}}
            self.checkpointer.load(str(path), state)
            extra = dict(state.get("extra_state") or {})
        else:
            payload = torch.load(Path(path) / "rl_checkpoint.pt", map_location="cpu", weights_only=False)
            self.model.load_state_dict(payload["model"], strict=True)
            if self.optimizer is not None and "optimizer" in payload:
                self.optimizer.load_state_dict(payload["optimizer"])
            extra = dict(payload.get("extra_state") or {})

        sched_state = extra.pop("_lr_scheduler_state_dict", None)
        if sched_state is not None and self.lr_scheduler is not None and hasattr(self.lr_scheduler, "load_state_dict"):
            self.lr_scheduler.load_state_dict(sched_state)
        rng_state = extra.pop("_rng_state", None)
        if isinstance(rng_state, dict):
            if rng_state.get("cpu") is not None:
                torch.set_rng_state(rng_state["cpu"])
            dev_rng = rng_state.get("device") if "device" in rng_state else rng_state.get("cuda")
            if dev_rng is not None and get_device_type() != "cpu":
                get_torch_device().set_rng_state(dev_rng)
        return extra

    def save_role_checkpoint(
        self,
        path: str | Path,
        *,
        global_step: int | None = None,
        enable_shm: bool = False,
        external_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist role training state and external controller metadata."""
        del enable_shm
        if not self._rl_role_prepared:
            raise RuntimeError("save_role_checkpoint requires a prepared role")
        step = self._global_step if global_step is None else int(global_step)
        ext = dict(external_state or {})
        extra = {
            "global_step": step,
            "statistics_step": self.statistics_step,
            "role": self.rl_config.role,
            "external_state": ext,
        }
        self.save_checkpoint(path, extra_state=extra)
        return {
            "path": str(path),
            "global_step": step,
            "external_state": ext,
        }

    def load_role_checkpoint(
        self,
        path: str | Path,
        *,
        enable_shm: bool = False,
    ) -> dict[str, Any]:
        """Restore role training state and external controller metadata."""
        del enable_shm
        if not self._rl_role_prepared:
            raise RuntimeError("load_role_checkpoint requires a prepared role")
        extra = self.load_checkpoint(path) or {}
        if "global_step" in extra and extra["global_step"] is not None:
            self.restore_rl_step(int(extra["global_step"]))
        if "statistics_step" in extra and extra["statistics_step"] is not None:
            self.statistics_step = int(extra["statistics_step"])
        ext = dict(extra.get("external_state") or {})
        return {
            "path": str(path),
            "global_step": self._global_step,
            "external_state": ext,
        }
