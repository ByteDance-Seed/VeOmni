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

import math
import os
import sys
from dataclasses import asdict, dataclass, field
from functools import wraps
from operator import index
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Dict, List, Literal, Optional, Tuple

from ..ops.registry import OpsSelection
from ..utils import logging
from ..utils.env import get_env


if TYPE_CHECKING:
    from torch import nn


logger = logging.get_logger(__name__)

_MAX_HOST_CACHE_LIMIT_GB = sys.maxsize // 1024**3


def _resolve_hdfs_path(path: Optional[str]) -> Optional[str]:
    """Copy an ``hdfs://`` path to a local cache and return the local path.

    Non-HDFS paths (local filesystem, HF hub ids, hdfs-fuse mounts) are returned
    unchanged. Concurrent processes on the same node are serialized by the file
    lock inside ``copy_to_local``, so the download happens only once per node.
    """
    from ..utils.fs import copy_to_local, is_non_local

    if path is None or not is_non_local(path):
        return path

    return copy_to_local(path.rstrip("/"), verbose=True)


# ================================ Training Arguments ======================================
#
# Hierarchy:
#   model.*
#   ├── ops_implementation.* → OpsImplementationConfig
#   ├── optimizer.*          → OptimizerConfig
#   └── accelerator.*        → AcceleratorConfig
#       ├── fsdp_config.*    → FSDPConfig
#       |   └── mixed_precision.* → MixedPrecisionConfig
#       ├── offload_config.* → OffloadConfig
#       ├── gradient_checkpointing.*  → GradientCheckpointingConfig
#       └── torch_compile.*  → TorchCompileConfig
#   train.*
#   ├── wandb.*              → WandbConfig
#   ├── tensorboard.*        → TensorBoardConfig
#   ├── profile.*            → ProfileConfig
#   ├── channel_loss.*       → ChannelLossConfig
#   └── checkpoint.*         → CheckpointConfig
#
# `accelerator` and `optimizer` sit under `model`, not `train`, because both are
# per-model decisions: an omni model gives each module its own block, so
# `model.modules.<name>.accelerator.*` has the same shape as `model.accelerator.*`
# and the two merge through one code path. What is left under `train.*` is the
# job-level schedule — batch sizes, steps, logging, checkpointing — which stays
# singular no matter how many modules the model has.
#
# `model.*` is split so an omni module reuses the same shape as the root:
#   BaseModelArguments   identity (model_path, config_path, tokenizer/index, lora, ops, …)
#   └── ModelArguments   + load flags, accelerator, optimizer
# A tower that never tokenizes simply does not call those paths. Every unit
# still needs `model_path` or `config_path`.
#


def _accept_positional_state_offload(cls):
    """Keep both the upstream offload and historical learning-rate call forms."""
    original_init = cls.__init__

    @wraps(original_init)
    def init(self, *args, **kwargs):
        if len(args) > 1 and not isinstance(args[1], str):
            offload = kwargs.pop("state_offload", "none")
            args = (args[0], offload, *args[1:])
        original_init(self, *args, **kwargs)

    cls.__init__ = init
    return cls


@_accept_positional_state_offload
@dataclass
class OptimizerConfig:
    """model.optimizer.* — Optimizer and learning-rate schedule.

    ``type="muon"`` builds a Muon + AdamW multi-optimizer: 2D hidden weights
    and 3D MoE expert stacks use Muon, while embeddings, lm_head, biases and
    norms use AdamW.
    """

    type: Literal[
        "adamw",
        "adafactor",
        "anyprecision_adamw",
        "muon",
        "hyper_muon",
        "master_fp32_adamw",
        "full_fp32_adamw",
        "cpu_offload_adamw",
        "qwen38_muon",
    ] = field(
        default="adamw",
        metadata={"help": "Optimizer type. Default to adamw."},
    )
    state_offload: Literal["none", "cpu"] = field(
        default="none",
        metadata={
            "help": (
                "Optimizer-managed state offload. 'none' disables it (training state may still be "
                "offloaded by model.accelerator.fsdp_config.offload); 'cpu' keeps the optimizer states "
                "in host buffers, lowering peak device memory (supported for type='adamw' and "
                "type='muon': both optimizers stream their state in budget-sized batches; under "
                "type='muon' the Muon leaves stream their momentum and the AdamW leaf its moments). "
                "It cannot be combined with selective ExtraParallel CPU offload."
            )
        },
    )
    lr: float = field(
        default=5e-5,
        metadata={"help": "Maximum learning rate or default learning rate, or init learning rate for warmup."},
    )
    lr_min: float = field(
        default=1e-7,
        metadata={"help": "Minimum learning rate."},
    )
    lr_start: float = field(
        default=0.0,
        metadata={"help": "Learning rate for warmup start. Default to 0.0."},
    )
    lr_warmup_ratio: float = field(
        default=0,
        metadata={"help": "Ratio of learning rate warmup steps."},
    )
    lr_decay_style: str = field(
        default="constant",
        metadata={"help": "Name of the learning rate scheduler."},
    )
    lr_decay_ratio: float = field(
        default=1.0,
        metadata={"help": "Ratio of learning rate decay steps."},
    )
    weight_decay: float = field(
        default=0,
        metadata={"help": "L2 regularization strength."},
    )
    no_decay_modules: List[str] = field(
        default_factory=list,
        metadata={"help": "Modules without weight decay, for example, RMSNorm."},
    )
    no_decay_params: List[str] = field(
        default_factory=list,
        metadata={"help": "Parameters without weight decay, for example, bias."},
    )
    max_grad_norm: float = field(
        default=1.0,
        metadata={
            "help": (
                "Clip value for gradient norm. Values <= 0 (or None) disable gradient clipping, "
                "skip the grad-norm reduction pass (including non-finite grad-norm checks), and "
                "report 0.0 as grad_norm; use inf to disable scaling while still computing grad_norm."
            )
        },
    )
    grad_clip_scope: Literal["per_module", "global"] = field(
        default="per_module",
        metadata={
            "help": (
                "How OmniTrainer applies max_grad_norm across OmniModules. "
                "'per_module' (default): clip each module to max_grad_norm independently, "
                "then report sqrt(sum n_i^2). "
                "'global': measure each module unclipped, total=sqrt(sum n_i^2), then scale "
                "all modules by one coefficient (single-model / seedream gradient_clip_val semantics)."
            )
        },
    )
    betas: Tuple[float, float] = field(
        default=(0.9, 0.95),
        metadata={"help": "AdamW betas (beta1, beta2). Default (0.9, 0.95)."},
    )
    # ---- state_offload-specific (only consulted when state_offload == "cpu") ----
    state_offload_device_memory_fraction: float = field(
        default=0.8,
        metadata={
            "help": (
                "With model.optimizer.state_offload='cpu', the fraction of currently free device memory "
                "used to size one streamed batch of optimizer states (both leaves under type='muon'). "
                "It is recomputed every batch. A single parameter whose state exceeds the budget cannot "
                "be swapped in and step() raises: raise this value if the free memory is there. If a step "
                "runs out of memory for another reason, lower it: the fraction is the headroom for the "
                "step's own temporaries."
            )
        },
    )
    state_offload_pin_memory: bool = field(
        default=True,
        metadata={
            "help": (
                "With model.optimizer.state_offload='cpu', pin the host-side optimizer state buffers. "
                "Disable if page-locked memory is scarce; a failed pinned allocation degrades to "
                "pageable buffers (rank-0 warning)."
            )
        },
    )
    # ---- Muon-specific (only consulted when type == "muon") ---------------
    muon_lr: Optional[float] = field(
        default=None,
        metadata={
            "help": (
                "Learning rate for the Muon group (2D hidden weights and 3D expert stacks). "
                "If unset: inherits model.optimizer.lr when muon_adjust_lr_fn=match_rms_adamw "
                "(default); uses 25x model.optimizer.lr when muon_adjust_lr_fn=original "
                "(Moonlight-style starting point)."
            )
        },
    )
    muon_momentum: float = field(
        default=0.95,
        metadata={"help": "Momentum factor for the Muon group."},
    )
    muon_nesterov: bool = field(
        default=True,
        metadata={"help": "Use Nesterov momentum in Muon."},
    )
    muon_weight_decay: float = field(
        default=0.0,
        metadata={"help": "Decoupled weight decay for the Muon group."},
    )
    muon_ns_steps: int = field(
        default=5,
        metadata={"help": "Number of Newton-Schulz iteration steps in Muon."},
    )
    muon_ns_coefficients: List[float] = field(
        default_factory=lambda: [3.4445, -4.7750, 2.0315],
        metadata={"help": "Quintic Newton-Schulz polynomial coefficients (a, b, c)."},
    )
    muon_eps: float = field(
        default=1e-7,
        metadata={"help": "Numerical-stability epsilon for the spectral-norm normalization in Muon."},
    )
    muon_adjust_lr_fn: Literal["original", "match_rms_adamw"] = field(
        default="match_rms_adamw",
        metadata={
            "help": (
                "Per-matrix learning-rate adjustment used by Muon. "
                "'original' follows Keller Jordan; 'match_rms_adamw' (default) "
                "matches the RMS of an AdamW update so AdamW-tuned hyperparams transfer."
            )
        },
    )
    muon_head_group_size: int = field(
        default=0,
        metadata={
            "help": (
                "Attention heads per Newton-Schulz block for head-split Muon. "
                "0 (default) orthogonalizes each projection as a single matrix; 1 is fully per-head; "
                "g > 1 puts g heads in each block. Any value >= 1 also requires "
                "muon_head_split_modules."
            )
        },
    )
    muon_head_split_modules: List[str] = field(
        default_factory=list,
        metadata={
            "help": (
                "Projection modules to head-split, each matched as a leaf module name or a dotted "
                "path suffix, e.g. ['self_attn.q_b_proj'] for DeepSeek V3/V4 MLA up-projections or "
                "['q_proj', 'k_proj', 'v_proj'] for GQA. An entry that would split two nested "
                "projections is rejected with the qualified names to use instead -- DeepSeek-V4's "
                "MLA and the DSA indexer inside it both call theirs q_b_proj. Required whenever "
                "muon_head_group_size >= 1; see docs/usage/basic_modules.md."
            )
        },
    )
    muon_expert_zero_comm: bool = field(
        default=False,
        metadata={
            "help": (
                "Use whole-expert Shard(0) for Muon under FSDP+ExtraParallel when "
                "(num_experts/ep_size) %% ep_fsdp_size == 0; otherwise fall back "
                "to the default hidden-dim sharding path."
            )
        },
    )
    muon_expert_ns_max_experts: int = field(
        default=-1,
        metadata={
            "help": (
                "Enable chunked Newton-Schulz for a local-expert stack on device (the "
                "muon_expert_zero_comm path). -1 (default) disables chunking: the whole local "
                "stack is orthogonalized in one call, which is fastest and needs the most NS "
                "workspace. A positive value bounds the workspace at max_experts * min(M, K)**2 "
                "instead of local_experts * min(M, K)**2, splitting the stack into balanced "
                "slices of at most that many experts (a remainder never becomes a single-expert "
                "call). Costs a few percent of step time; use it only when the unchunked "
                "workspace would OOM."
            )
        },
    )
    muon_ns_implementation: Literal["std", "gram", "gram_quack"] = field(
        default="gram_quack",
        metadata={
            "help": (
                "Newton-Schulz implementation used by Muon. "
                "'std': torch.optim.Muon-compatible Newton-Schulz; "
                "'gram': pure-PyTorch Dao-AILab Gram Newton-Schulz; "
                "'gram_quack' (default): Dao-AILab Gram-NS with quack CuTeDSL GEMM kernels "
                "(Hopper/Blackwell). If quack/package is missing, falls back to gram."
            )
        },
    )
    muon_gram_ns_reset_iterations: List[int] = field(
        default_factory=lambda: [2],
        metadata={
            "help": (
                "Restart indices for Gram Newton-Schulz (applied immediately before "
                "those iteration indices). Default [2] matches Dao-AILab guidance "
                "for 5-step schedules."
            )
        },
    )

    cpu_offload_param_patterns: List[str] = field(
        default_factory=list,
        metadata={"help": "Full parameter-name regexes selecting CPU master and moments for optimizer offload."},
    )
    cpu_offload_resident_moment_dtype: Literal["float32", "bfloat16"] = field(
        default="float32", metadata={"help": "Resident Adam moment precision; master remains FP32."}
    )
    cpu_offload_cpu_moment_dtype: Literal["float32", "bfloat16"] = field(
        default="float32", metadata={"help": "CPU-offloaded Adam moment precision; master remains FP32."}
    )
    qwen38_ple_moments_scratch_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Local scratch directory for FP32 PLE moments; rebuilt from DCP on resume."},
    )
    qwen38_ple_moments_world_profile: bool = field(
        default=False,
        metadata={"help": "Declare that all world ranks participate in the PLE scratch optimizer profile."},
    )

    def __post_init__(self):
        if isinstance(self.lr, (list, tuple)):
            raise TypeError("Pass CPU-offload options by keyword; the second positional argument is learning rate")
        if isinstance(self.lr, str) and self.lr in ("none", "cpu"):
            raise TypeError("Pass state_offload by keyword; the second positional argument is learning rate")
        # YAML sequences arrive as lists; the declared tuple also prevents
        # optimizer defaults and groups from sharing mutable beta options.
        if isinstance(self.betas, list):
            self.betas = tuple(self.betas)
        supported_types = (
            "adamw",
            "adafactor",
            "anyprecision_adamw",
            "muon",
            "hyper_muon",
            "master_fp32_adamw",
            "full_fp32_adamw",
            "cpu_offload_adamw",
            "qwen38_muon",
        )
        if self.type not in supported_types:
            raise ValueError(
                f"Unknown model.optimizer.type: {self.type!r}. Supported values: {', '.join(supported_types)}."
            )
        # Annotations are not enforced for YAML values (see constraints), so the
        # literal is validated explicitly; otherwise a typo would silently fall
        # back to the stock path in the builder.
        if self.state_offload not in ("none", "cpu"):
            raise ValueError(f"model.optimizer.state_offload must be 'none' or 'cpu', got {self.state_offload!r}")
        if self.state_offload == "cpu":
            if self.type in ("adamw", "muon"):
                # YAML resolves an exponent literal without a decimal point
                # (``8e-1``) to a string, so coerce before the range check (same
                # reason as ``_collect_muon_kwargs`` does for ``muon_lr``).
                # Under ``muon`` both leaves read it: the AdamW sibling
                # (embeddings, lm_head, norms) and Muon's own budgeted batches.
                self.state_offload_device_memory_fraction = float(self.state_offload_device_memory_fraction)
                if not 0.0 < self.state_offload_device_memory_fraction <= 1.0:
                    raise ValueError(
                        "model.optimizer.state_offload_device_memory_fraction must be in (0, 1], "
                        f"got {self.state_offload_device_memory_fraction}"
                    )
            else:
                raise ValueError(
                    "model.optimizer.state_offload='cpu' is only supported for type='adamw' or "
                    f"'muon'; got type={self.type!r}."
                )


@dataclass
class WandbConfig:
    """train.wandb.* — Weights & Biases logging."""

    enable: bool = field(
        default=False,
        metadata={"help": "Enable wandb logging."},
    )
    project: str = field(
        default="VeOmni",
        metadata={"help": "Wandb project name."},
    )
    name: Optional[str] = field(
        default=None,
        metadata={"help": "Wandb experiment name."},
    )
    id: Optional[str] = field(
        default=None,
        metadata={"help": "Wandb run ID for resuming a previous run."},
    )


@dataclass
class TensorBoardConfig:
    """train.tensorboard.* — TensorBoard local logging."""

    enable: bool = field(
        default=False,
        metadata={"help": "Enable TensorBoard logging."},
    )
    dir: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Directory to save TensorBoard event files. Defaults to "
                "`<train.checkpoint.output_dir>/tensorboard` when omitted."
            )
        },
    )

    def __post_init__(self):
        if not isinstance(self.enable, bool):
            raise ValueError(f"train.tensorboard.enable must be a boolean (true or false), got {self.enable!r}.")


@dataclass
class ProfileConfig:
    """train.profile.* — Torch profiler settings."""

    enable: bool = field(
        default=False,
        metadata={"help": "Enable profiling."},
    )
    start_step: int = field(
        default=1,
        metadata={"help": "Start step for profiling."},
    )
    end_step: int = field(
        default=2,
        metadata={"help": "End step for profiling."},
    )
    trace_dir: str = field(
        default="./trace",
        metadata={"help": "Directory to save profiling traces."},
    )
    record_shapes: bool = field(
        default=True,
        metadata={"help": "Whether or not to record the shapes of the input tensors."},
    )
    profile_memory: bool = field(
        default=True,
        metadata={"help": "Whether or not to profile the memory usage."},
    )
    with_stack: bool = field(
        default=True,
        metadata={"help": "Whether or not to record the stack traces."},
    )
    with_modules: bool = field(
        default=False,
        metadata={"help": "Whether or not to record module hierarchy in profiling traces."},
    )
    rank0_only: bool = field(
        default=True,
        metadata={
            "help": "whether to profile rank0 only. When false, every rank will be profiled; Please expect many files to save, which can be slow and take a lot of disk space."
        },
    )


@dataclass
class ChannelLossConfig:
    """train.channel_loss.* — Per-channel causal-LM loss logging."""

    enable: bool = field(
        default=False,
        metadata={
            "help": (
                "Enable detached per-channel cross-entropy logging. This is an observability-only "
                "side channel and does not change the training objective."
            )
        },
    )
    interval: int = field(
        default=10,
        metadata={
            "help": (
                "Compute and log channel loss every N optimizer steps. The detached fused-loss "
                "fallback recomputes the LM-head projection on sampled steps; use 1 to sample every step."
            )
        },
    )
    source_id_keys: List[str] = field(
        default_factory=lambda: ["channel_id", "source_id", "dataset_id", "ds_idx"],
        metadata={
            "help": (
                "Batch metadata keys to read as channel/source IDs. The first key found in each "
                "micro-batch is used. Values should be one per packed sequence."
            )
        },
    )
    source_name_keys: List[str] = field(
        default_factory=lambda: ["channel_name", "source_name", "dataset_name", "data_name"],
        metadata={
            "help": (
                "Batch metadata keys to read as display names for channel/source IDs. Values should "
                "align with source_id_keys when provided."
            )
        },
    )
    extra_strip_keys: List[str] = field(
        default_factory=lambda: ["cur_token_num"],
        metadata={
            "help": (
                "Extra metadata keys to remove from each micro-batch before model forward when "
                "channel loss is enabled."
            )
        },
    )
    loss_metric_prefix: str = field(
        default="channel_loss",
        metadata={"help": "Metric prefix for per-channel average CE."},
    )
    weighted_loss_metric_prefix: str = field(
        default="channel_loss_weighted",
        metadata={"help": "Metric prefix for per-channel CE weighted by all logged tokens in the step."},
    )
    token_count_metric_prefix: str = field(
        default="channel_tokens",
        metadata={"help": "Metric prefix for per-channel supervised token counts."},
    )
    log_weighted_loss: bool = field(
        default=True,
        metadata={"help": "Log loss_sum / total_step_tokens for each channel."},
    )
    log_token_count: bool = field(
        default=True,
        metadata={"help": "Log supervised token count for each channel."},
    )
    strict: bool = field(
        default=False,
        metadata={
            "help": (
                "Raise when enabled but a micro-batch has no configured source ID, or when "
                "source metadata cannot be aligned with packed segments. Default False skips "
                "micro-batches with missing or mismatched metadata."
            )
        },
    )

    def __post_init__(self) -> None:
        if self.interval < 1:
            raise ValueError("train.channel_loss.interval must be at least 1.")


@dataclass
class GradientCheckpointingConfig:
    """model.accelerator.gradient_checkpointing.* — Activation recomputation settings."""

    enable: bool = field(
        default=True,
        metadata={
            "help": (
                "Enable gradient checkpointing. Master switch: with it off recompute_layers, "
                "selective_recompute_layers and save_ops have no effect."
            )
        },
    )
    debug: bool = field(
        default=False,
        metadata={
            "help": "Debug gradient checkpointing: https://docs.pytorch.org/docs/stable/checkpoint.html#torch.utils.checkpoint.set_checkpoint_debug_enabled."
        },
    )
    enable_reentrant: bool = field(
        default=False,
        metadata={
            "help": (
                "Use reentrant gradient checkpointing. Kept off by default. MiniMax-H3 rejects "
                "this when enabling checkpointing because differentiable block inputs are passed "
                "by keyword. Reentrant checkpointing also does not support SAC."
            )
        },
    )
    early_stop: bool = field(
        default=True,
        metadata={
            "help": (
                "Stop non-reentrant checkpoint recomputation as soon as all needed tensors are computed. "
                "PyTorch ignores this option when enable_reentrant=True."
            )
        },
    )
    recompute_layers: int = field(
        default=-1,
        metadata={
            "help": (
                "How many layers run recomputation while checkpointing is on, counted from the "
                "last block: -1 (default) = every layer, N = the last N layers, 0 = "
                "none. A value above the model depth means every layer. The layers in "
                "front of that range keep their activations, so memory grows. Applies "
                "to every model: the framework finds the block stack itself "
                "(_no_split_modules / basic_modules) and folds sibling stacks into one "
                "sequence. A model with several stacks (a VLM tower beside the decoder) "
                "counts the trainable one, the one with more blocks if both train; list "
                "a class in model.basic_modules to count that one instead. A model "
                "calling torch.utils.checkpoint directly does not honour it and is "
                "reported. Ignored when enable=False."
            )
        },
    )
    selective_recompute_layers: int = field(
        default=0,
        metadata={
            "help": (
                "How many of those layers run selective activation checkpointing (SAC) — "
                "keep the operators named in save_ops and recompute the rest — counted "
                "from the front of the recomputed range, the rest of the range "
                "recomputing in full. 0 (default) = SAC off, N = the first N, a value "
                "above the length of that range means the whole range. Ignored when "
                "enable=False, and needs enable_reentrant=False."
            )
        },
    )
    save_ops: List[str] = field(
        default_factory=list,
        metadata={
            "help": (
                "Operators SAC keeps (MUST_SAVE) instead of recomputing, on top of the "
                "attention set it always keeps. Empty (default) or 'attn' = that "
                "attention set. Any other entry is read as a literal operator string, "
                "e.g. 'aten._scaled_dot_product_attention.default'. Only applies while "
                "SAC is on."
            )
        },
    )

    def __post_init__(self) -> None:
        # YAML values reach the dataclass untyped (the parser casts CLI args only),
        # so a quoted count would otherwise fail much later, inside the policy build.
        for name, minimum, expected in (
            ("recompute_layers", -1, "a non-negative integer or -1"),
            ("selective_recompute_layers", 0, "a non-negative integer"),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(
                    f"model.accelerator.gradient_checkpointing.{name} must be {expected}, "
                    f"got {value!r} ({type(value).__name__})"
                )
        # A bare operator string would be iterated character by character by the op
        # resolver (one warning per letter), so normalise it and reject anything
        # that is not a sequence of names.
        if self.save_ops is None:
            self.save_ops = []
        elif isinstance(self.save_ops, str):
            self.save_ops = [self.save_ops]
        elif not isinstance(self.save_ops, list):
            raise ValueError(
                "model.accelerator.gradient_checkpointing.save_ops must be a list of names, "
                f"got {self.save_ops!r} ({type(self.save_ops).__name__})"
            )


@dataclass
class TorchCompileConfig:
    """model.accelerator.torch_compile.* — Per-block torch.compile options."""

    enable: bool = field(
        default=False,
        metadata={"help": "Enable per-block torch.compile for supported FSDP2 text and VLM training."},
    )
    backend: Optional[str] = field(
        default="inductor",
        metadata={"help": "Backend passed to torch.compile."},
    )
    mode: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Mode passed to torch.compile. Leave as None to use the inductor default. "
                "'reduce-overhead' enables CUDA Graphs on the inductor backend and requires "
                "model.accelerator.fsdp_config.reshard_after_forward=False."
            )
        },
    )
    fullgraph: bool = field(
        default=True,
        metadata={"help": "Whether to pass fullgraph=True to torch.compile."},
    )
    dynamic: Optional[bool] = field(
        default=None,
        metadata={
            "help": (
                "Whether to pass dynamic=True to torch.compile. Unset keeps torch's default: the first call "
                "compiles a static graph and a shape change promotes it to a symbolic one covering the rest of "
                "the run. Leave it unset. False is not the safe choice: with fullgraph=True a re-cache is a "
                "hard failure, so one new shape per step raises FailOnRecompileLimitHit once "
                "torch._dynamo.config.cache_size_limit (8) is exhausted. True survives a moving shape but pays "
                "for it on the first call, and it breaks a custom autograd Function that chains two Triton "
                "kernels (the fused-Triton MoE experts)."
            )
        },
    )


@dataclass
class MixedPrecisionConfig:
    """model.accelerator.fsdp_config.mixed_precision.* — Mixed precision settings."""

    enable: bool = field(
        default=True,
        metadata={"help": "Enable mixed precision training."},
    )
    param_dtype: str = field(
        default="bfloat16",
        metadata={"help": "Dtype for the unsharded parameter."},
    )
    reduce_dtype: str = field(
        default="float32",
        metadata={"help": "Dtype for gradient reduction (i.e. reduce-scatter or all-reduce)."},
    )
    output_dtype: str = field(
        default=None,
        metadata={"help": "Dtype for casting floating-point forward outputs (FSDP2)."},
    )
    cast_forward_inputs: bool = field(
        default=True,
        metadata={"help": "Enable mixed precision cast forward inputs (FSDP2)."},
    )
    npu_expert_fp32_wgrad: bool = field(
        default=False,
        metadata={
            "help": (
                "Compute NPU fused MoE expert weight gradients in FP32 while keeping BF16 forward and "
                "input gradients. Currently supports Qwen4-Exp with FSDP2, BF16 parameters, FP32 "
                "reduction, and native communication; increases expert gather and temporary memory."
            )
        },
    )

    def __post_init__(self):
        if not isinstance(self.npu_expert_fp32_wgrad, bool):
            raise ValueError("npu_expert_fp32_wgrad must be a boolean (true or false).")

        def _check_dtype(dtype: str):
            if dtype is not None and dtype not in ["bfloat16", "float32", "float16"]:
                raise ValueError(f"Invalid dtype {dtype} for mixed precision training.")

        _check_dtype(self.param_dtype)
        _check_dtype(self.reduce_dtype)
        _check_dtype(self.output_dtype)


DEFAULT_HCCL_REDUCE_SCATTER_MIN_BYTES = 64 * 1024**2


def validate_low_precision_reduce_scatter_comm(
    enabled: bool,
    mixed_precision: MixedPrecisionConfig,
    *,
    fsdp_mode: str = "fsdp2",
    hccl_min_input_bytes: int = DEFAULT_HCCL_REDUCE_SCATTER_MIN_BYTES,
) -> bool:
    """Validate the opt-in flag and precision settings; return whether a custom path is needed."""
    if not isinstance(enabled, bool):
        raise ValueError("low_precision_reduce_scatter_comm must be a boolean (true or false).")
    if type(hccl_min_input_bytes) is not int or hccl_min_input_bytes < 0:
        raise ValueError("low_precision_reduce_scatter_min_bytes must be a non-negative integer.")
    if not enabled:
        return False
    if (
        mixed_precision.param_dtype in ("bfloat16", "float16", "float32")
        and mixed_precision.param_dtype == mixed_precision.reduce_dtype
    ):
        return False
    if fsdp_mode != "fsdp2":
        raise ValueError("low_precision_reduce_scatter_comm requires fsdp_mode='fsdp2'.")
    if (
        not mixed_precision.enable
        or mixed_precision.reduce_dtype != "float32"
        or mixed_precision.param_dtype not in ("bfloat16", "float16")
    ):
        raise ValueError(
            "low_precision_reduce_scatter_comm requires enabled mixed-precision FSDP2 with "
            "param_dtype='bfloat16' or 'float16' and reduce_dtype='float32'. "
            "Communication precision is inferred from param_dtype. Disable the option or use equal "
            "parameter and reduction dtypes for the native path."
        )
    return True


SUPPORTED_LOW_PRECISION_ALL_GATHER_MODES = ("auto", "fp8", "mxfp8")


def normalize_low_precision_all_gather(value) -> tuple[str, ...]:
    """Validate and normalize ``low_precision_all_gather`` into canonical mode names.

    Returns ``()`` when disabled (standard ``mixed_precision.param_dtype`` all-gather).
    Accepts ``None``, ``"none"``/``["none"]``, a single mode string (e.g. ``"mxfp8"``), or
    a sequence of mode strings (e.g. ``["fp8", "mxfp8"]``). Rejects booleans and unknown modes.
    """
    if value is None:
        return ()
    if isinstance(value, bool):
        raise ValueError(
            "low_precision_all_gather must be a mode name or list of mode names "
            f"{SUPPORTED_LOW_PRECISION_ALL_GATHER_MODES} (or 'none'/empty), not a boolean."
        )
    if isinstance(value, str):
        raw_items = [value]
    elif isinstance(value, (list, tuple, set, frozenset)):
        raw_items = list(value)
    else:
        raise ValueError(
            "low_precision_all_gather must be a mode name or list of mode names "
            f"{SUPPORTED_LOW_PRECISION_ALL_GATHER_MODES} (or 'none'/empty), got {type(value).__name__}."
        )
    if not raw_items:
        return ()
    modes: list[str] = []
    for item in raw_items:
        if not isinstance(item, str):
            raise ValueError(f"low_precision_all_gather entries must be strings, got {type(item).__name__}.")
        mode = item.strip().lower()
        if mode == "none":
            if len(raw_items) > 1:
                raise ValueError("low_precision_all_gather cannot combine 'none' with other modes.")
            return ()
        if mode not in SUPPORTED_LOW_PRECISION_ALL_GATHER_MODES:
            raise ValueError(
                f"Unsupported low_precision_all_gather mode {item!r}; expected one of "
                f"{SUPPORTED_LOW_PRECISION_ALL_GATHER_MODES} (or 'none'/empty to use "
                "mixed_precision.param_dtype such as bfloat16)."
            )
        if mode not in modes:
            modes.append(mode)
    if "auto" in modes:
        return ("auto",)
    return tuple(sorted(modes))


def validate_expert_fsdp_shard_dim(dim, *, fsdp_mode="fsdp2"):
    """Validate an explicit expert FSDP placement independently of its optimizer."""
    if dim is not None and (type(dim) is not int or dim not in (0, 1) or fsdp_mode not in ("fsdp2", "hyper_fsdp2")):
        raise ValueError("expert_fsdp_shard_dim must be null, 0 or 1 and requires FSDP2.")


@dataclass
class HyperParallelFSDPConfig:
    """Optional Hyper-specific controls under the shared FSDP configuration."""

    comm_fusion: bool = False
    comm_fusion_vit: Optional[bool] = None
    forward_prefetch_depth: int = 1
    backward_prefetch_depth: int = 1
    reduce_comm_interval: int = 1

    def __post_init__(self):
        if type(self.comm_fusion) is not bool:
            raise ValueError("hyper_parallel.comm_fusion must be bool.")
        if self.comm_fusion_vit is not None and type(self.comm_fusion_vit) is not bool:
            raise ValueError("hyper_parallel.comm_fusion_vit must be bool or null.")
        for name in ("forward_prefetch_depth", "backward_prefetch_depth", "reduce_comm_interval"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"hyper_parallel.{name} must be a positive integer.")


@dataclass
class FSDPConfig:
    """model.accelerator.fsdp_config.* — FSDP sharding configuration."""

    fsdp_mode: Literal["ddp", "fsdp2", "hyper_fsdp2", "eager"] = field(
        default="fsdp2",
        metadata={
            "help": (
                "Data parallel mode. 'eager' skips every wrapper for the single-process "
                "inference path an omni module takes via OmniModuleRuntime._init_eager_inference."
            )
        },
    )
    fsdp_scope: Literal["module", "model"] = field(
        default="module",
        metadata={
            "help": (
                "Where to apply the FSDP2/DDP wrap for a SeedOmni composed model. "
                "'module' (default) wraps each omni module independently. 'model' wraps "
                "the composed OmniModel once, so one FSDP tree spans every sub-module. "
                "Wrap targets are each child's _no_split_modules scoped as "
                "'{child}.{ClassName}'; leftover params unshard on OmniModel.forward. "
                "Under 'model', per-module fsdp_mode / extra_parallel / init_device and "
                "SP-CP-TP-PP overlays stay as written but no longer decide mesh, init or "
                "wrap — the top-level accelerator does, and only its fsdp_scope counts. "
                "Every module must defer to that one wrap, so a module on inference "
                "fsdp_mode='eager' is rejected under 'model'."
            )
        },
    )
    reshard_after_forward: bool = field(
        default=True,
        metadata={"help": "Enable reshard after forward for FSDP2."},
    )
    reshard_after_backward: bool = field(
        default=True,
        metadata={"help": "Enable reshard after backward for FSDP2."},
    )
    forward_prefetch: bool = field(
        default=True,
        metadata={"help": "Enable forward prefetch."},
    )
    offload: bool = field(
        default=False,
        metadata={"help": "Enable CPU offload for FSDP2."},
    )
    offload_pin_memory: bool = field(
        default=True,
        metadata={
            "help": (
                "Pin the CPU offload buffers, matching torch's CPUOffloadPolicy default. "
                "Set False to keep offloaded shards pageable, so a large-MoE job is not "
                "charged non-reclaimable Shmem."
            )
        },
    )
    cpu_offload_extra_parallel_names: List[str] = field(
        default_factory=list,
        metadata={"help": "CPU-offload selected ExtraParallel parameter/gradient groups (currently ep only)."},
    )
    cpu_offload_exclude_module_patterns: List[str] = field(
        default_factory=list,
        metadata={"help": "Keep matching selected expert modules resident on the accelerator; complete FQN patterns."},
    )
    expert_fsdp_shard_dim: Optional[int] = field(
        default=None,
        metadata={
            "help": "Override EP expert FSDP sharding: 0 keeps whole experts, 1 splits hidden dimensions. Null preserves existing placement/Muon policy. Dim 0 requires evenly divisible local expert stacks."
        },
    )
    low_precision_all_gather: List[str] = field(
        default_factory=list,
        metadata={
            "help": (
                "Opt-in quantized FSDP2 parameter all-gather transports applied on top of "
                "mixed_precision.param_dtype (empty uses native mixed precision such as BF16). "
                "Accepts one or more of 'fp8' (DeepGEMM experts or tensorwise torchao), 'mxfp8' (dense torchao MXFP8 "
                "projections), 'auto' (all supported low-precision ops bound on the model), or 'none' "
                "to disable. Ignored without matching ops; requires native FSDP2, BF16 mixed precision, "
                "no CPU offload, and no torch.compile."
            )
        },
    )
    low_precision_reduce_scatter_comm: bool = field(
        default=False,
        metadata={
            "help": (
                "Use mixed_precision.param_dtype for node-local FSDP2 ReduceScatter communication, while "
                "keeping FP32 reduction buffers and accumulation. Disabled by default. Equal parameter and "
                "reduction dtypes retain native communication. The custom path requires enabled mixed precision "
                "and float32 reduction. CUDA/NCCL supports bfloat16 or float16 parameters and HSDP "
                "replica-linked groups. Ascend/HCCL supports bfloat16 parameters with no HSDP replicas. "
                "Cross-node or unknown-placement shard groups fall back to native communication. "
                "FP32 modules excluded from mixed precision keep native communication."
            )
        },
    )
    low_precision_reduce_scatter_min_bytes: int = field(
        default=DEFAULT_HCCL_REDUCE_SCATTER_MIN_BYTES,
        metadata={"help": "Minimum per-rank FP32 input size in bytes for BF16 ReduceScatter transport on Ascend."},
    )
    max_load_broadcast_size: float = field(
        default=20.0,
        metadata={
            "help": "Maximum size (in GB) of parameters broadcasted from rank 0 during loading weights (FSDP2). Parameters exceeding this threshold will be chunked according to the parallel plan before broadcasting."
        },
    )
    mixed_precision: MixedPrecisionConfig = field(default_factory=MixedPrecisionConfig)
    extra_parallel_only: bool = field(
        default=False,
        metadata={
            "help": (
                "Apply the model's ExtraParallel plan (ep / emb) but skip the FSDP2 wrap. "
                "Only applies when fsdp_mode='fsdp2'; ignored under 'ddp' or 'eager'. "
                "The plan shards the dimension it names (e.g. experts on dim0) and the wrap "
                "shards the rest (dim1 for experts); without the wrap that second axis must "
                "be size 1, so this only fits a dimension already as wide as the shard axis. "
                "For inference on a checkpoint kept quantized (fp8/fp4 storage), whose layer "
                "mixes several floating-point dtypes that an FSDP parameter group refuses; "
                "a training run dequantizes at load and does not need it for that reason."
            )
        },
    )
    hyper_parallel: HyperParallelFSDPConfig = field(default_factory=HyperParallelFSDPConfig)

    def __post_init__(self):
        if self.cpu_offload_exclude_module_patterns and not self.cpu_offload_extra_parallel_names:
            raise ValueError("Resident module exclusions require selective ExtraParallel CPU offload")
        if self.cpu_offload_extra_parallel_names:
            if self.fsdp_mode != "fsdp2" or self.offload or self.extra_parallel_only:
                raise ValueError("Selective ExtraParallel CPU offload requires FSDP2 and global offload=False")
            if self.cpu_offload_extra_parallel_names != ["ep"]:
                raise ValueError("Only the ep ExtraParallel axis supports selective CPU offload")
        if self.fsdp_mode not in ("ddp", "fsdp2", "hyper_fsdp2", "eager"):
            raise ValueError(
                f"Unsupported fsdp_mode={self.fsdp_mode!r}. FSDP1 has been removed; "
                "switch to fsdp_mode='fsdp2' (with model.accelerator.init_device='meta'), "
                "'hyper_fsdp2', 'ddp', or 'eager'."
            )
        if self.fsdp_scope not in ("module", "model"):
            raise ValueError(f"Unsupported fsdp_scope={self.fsdp_scope!r}; expected 'module' or 'model'.")
        self.low_precision_all_gather = list(normalize_low_precision_all_gather(self.low_precision_all_gather))
        validate_expert_fsdp_shard_dim(self.expert_fsdp_shard_dim, fsdp_mode=self.fsdp_mode)
        validate_low_precision_reduce_scatter_comm(
            self.low_precision_reduce_scatter_comm,
            self.mixed_precision,
            fsdp_mode=self.fsdp_mode,
            hccl_min_input_bytes=self.low_precision_reduce_scatter_min_bytes,
        )


@dataclass
class OffloadConfig:
    """model.accelerator.offload_config.* — Activation offload settings."""

    enable_activation: bool = field(
        default=False,
        metadata={"help": "Enable synchronous activation offload to CPU."},
    )
    activation_gpu_limit: float = field(
        default=0.0,
        metadata={
            "help": "When enabling activation offload, `activation_gpu_limit` GB activations are allowed to reserve on GPU."
        },
    )
    enable_async_activation: bool = field(
        default=False,
        metadata={
            "help": (
                "Enable async activation offload to CPU via stream-based D2H/H2D transfers. "
                "More efficient than synchronous offload. Mutually exclusive with "
                "`enable_activation`. When `activation_offload_modules` is empty, uses "
                "`model._activation_offload_target_classes` if defined, otherwise `model._no_split_modules`."
            )
        },
    )
    activation_offload_modules: List[str] = field(
        default_factory=list,
        metadata={
            "help": (
                "Module name patterns for async activation offload. Supports glob patterns "
                "(e.g. `model.layers.*`) and the special `{*}` wildcard for sequential "
                "module groups (e.g. `model.layers.{*}` expands to all decoder layers)."
            )
        },
    )
    activation_offload_host_cache_limit_gb: float = field(
        default=4.0,
        metadata={
            "help": (
                "Maximum GB of free host buffers retained between steps by one host-buffer "
                "pool. Each `apply_async_activation_offload` call given only this limit owns "
                "a pool of this size; pass the same `host_buffer_pool` to share one budget "
                "across calls. Bounds the idle cache only; in-flight offloads may temporarily "
                "use more. Set to 0 to disable reuse."
            )
        },
    )

    def __post_init__(self):
        if self.enable_activation and self.enable_async_activation:
            raise ValueError(
                "enable_activation and enable_async_activation are mutually exclusive; "
                "select exactly one activation offload mode."
            )
        if not math.isfinite(self.activation_offload_host_cache_limit_gb) or (
            self.activation_offload_host_cache_limit_gb < 0
        ):
            raise ValueError(
                "activation_offload_host_cache_limit_gb must be a finite non-negative value, "
                f"got {self.activation_offload_host_cache_limit_gb}."
            )
        if self.activation_offload_host_cache_limit_gb > _MAX_HOST_CACHE_LIMIT_GB:
            raise ValueError(
                "activation_offload_host_cache_limit_gb is too large to convert to bytes: "
                f"got {self.activation_offload_host_cache_limit_gb}, maximum {_MAX_HOST_CACHE_LIMIT_GB}."
            )


@dataclass
class AcceleratorConfig:
    """model.accelerator.* — Parallelism and distributed-training topology."""

    dp_replicate_size: int = field(
        default=-1,
        metadata={"help": "Data parallel replicate size."},
    )
    dp_shard_size: int = field(
        default=-1,
        metadata={"help": "Data parallel shard degree."},
    )
    tp_size: int = field(
        default=1,
        metadata={"help": "Tensor parallel size."},
    )
    ep_size: int = field(
        default=1,
        metadata={"help": "Expert parallel size."},
    )
    npu_ep_hccl_buffer_mib: Optional[int] = field(
        default=None,
        metadata={"help": "Opt-in HCCL EP buffer size in MiB; may increase device memory use."},
    )
    npu_ep_hccl_expansion_mode: Optional[Literal["host", "device"]] = field(
        default=None,
        metadata={"help": "Opt-in HCCL EP operator expansion placement (host or device)."},
    )
    ep_outside: bool = field(
        default=False,
        metadata={"help": "Enable expert parallelism outside in ep-fsdp."},
    )
    extra_parallel_sizes: List[int] = field(
        default_factory=list,
        metadata={"help": "Extra parallelism sizes."},
    )
    extra_parallel_placement_innermost: List[bool] = field(
        default_factory=list,
        metadata={"help": "Extra parallelism outside in para-fsdp."},
    )
    extra_parallel_names: List[str] = field(
        default_factory=list,
        metadata={"help": "Extra parallelism names."},
    )
    pp_size: int = field(
        default=1,
        metadata={"help": "Pipeline parallel size."},
    )
    ulysses_size: int = field(
        default=1,
        metadata={"help": "Ulysses sequence parallel size."},
    )
    enable_async: bool = field(
        default=False,
        metadata={"help": "Whether or not to enable async ulysses."},
    )
    cp_size: int = field(
        default=1,
        metadata={"help": "Context parallel size."},
    )
    skip_sp_gather_between_modules: bool = field(
        default=False,
        metadata={
            "help": "SeedOmni: every module's post_forward hands its sequence-parallel shard "
            "directly to the next module instead of all-gathering full-sequence tensors onto "
            "`conversation_list`. Global to the run: per-module overrides are ignored."
        },
    )
    init_device: Literal["cuda", "meta", "npu", "mlu", "xpu"] = field(
        default="meta",
        metadata={
            "help": "Device to initialize model weights. 1. `cuda`: Init parameters on GPU. 2. `meta`: Init parameters on meta (required for FSDP2). 3. `npu`: Init parameters on Ascend NPU. 4. `mlu`: Init parameters on Cambricon MLU. 5. `xpu`: Init parameters on Intel GPU."
        },
    )
    fsdp_config: FSDPConfig = field(default_factory=FSDPConfig)
    offload_config: OffloadConfig = field(default_factory=OffloadConfig)
    gradient_checkpointing: GradientCheckpointingConfig = field(default_factory=GradientCheckpointingConfig)
    torch_compile: TorchCompileConfig = field(default_factory=TorchCompileConfig)

    @property
    def resolved_extra_parallel(self) -> tuple[list[str], list[int], list[bool]]:
        """Effective ``(names, sizes, placement_innermost)`` with ``ep`` folded in on demand.

        Keeps the raw dataclass fields untouched so ``asdict()`` and per-module overlay
        merging never inherit a pre-folded ``"ep"`` entry that shadows ``ep_size``.
        """
        names = list(self.extra_parallel_names)
        sizes = list(self.extra_parallel_sizes)
        innermost = list(self.extra_parallel_placement_innermost)
        if "ep" not in names:
            names.append("ep")
            sizes.append(self.ep_size)
            innermost.append(self.ep_outside)
        return names, sizes, innermost

    def __post_init__(self):
        from ..distributed.hccl_options import validate_ep_hccl_options

        validate_ep_hccl_options(self.npu_ep_hccl_buffer_mib, self.npu_ep_hccl_expansion_mode)
        extra_parallel_names, extra_parallel_sizes, _ = self.resolved_extra_parallel
        ep_size = dict(zip(extra_parallel_names, extra_parallel_sizes)).get("ep", 1)
        if (self.npu_ep_hccl_buffer_mib is not None or self.npu_ep_hccl_expansion_mode is not None) and ep_size <= 1:
            raise ValueError("HCCL expert-parallel options require an enabled ep dimension")

        # world_size and dp_size are plain attributes rather than fields: an omni model
        # builds one of these per module, and a field would let asdict() round-trip a
        # value derived under a different WORLD_SIZE back in as if the user had set it.
        self.world_size = int(os.getenv("WORLD_SIZE", 1))
        self._resolve_topology()
        self._validate_init_device()

    def _resolve_topology(self):
        # Ahead of the topology arithmetic below, which cannot defend itself: a
        # cp_size of 0 makes the modulo raise ZeroDivisionError instead of naming
        # the constraint, and a negative one derives a negative dp_size that then
        # passes ParallelState's product check, because the two negatives cancel.
        # Unlike dp_replicate_size / dp_shard_size, where non-positive means
        # "derive it", cp_size is always an explicit divisor of the world size.
        if self.cp_size < 1:
            raise ValueError(f"cp_size must be a positive integer; got {self.cp_size}.")
        if self.ulysses_size < 1:
            raise ValueError(f"ulysses_size must be a positive integer; got {self.ulysses_size}.")

        non_dp_size = self.pp_size * self.ulysses_size * self.cp_size * self.tp_size
        if self.world_size % non_dp_size != 0:
            raise ValueError(
                f"World size should be a multiple of pp_size: {self.pp_size}, "
                f"ulysses_size: {self.ulysses_size}, cp_size: {self.cp_size}, "
                f"tp_size: {self.tp_size}."
            )
        assert self.tp_size == 1, "Tensor parallel size not supported yet."
        assert self.pp_size == 1, "Pipeline parallel size not supported yet."
        if self.cp_size > 1 and self.ulysses_size > 1:
            raise NotImplementedError(
                "Context parallelism cannot be combined with Ulysses yet; "
                f"got cp_size={self.cp_size} with ulysses_size={self.ulysses_size}. "
                "Set ulysses_size=1 to use context parallelism."
            )

        self.dp_size = self.world_size // non_dp_size

        # dp_replicate_size / dp_shard_size stay fields so HSDP is configurable, and
        # are resolved in place: -1 means "derive me".
        if self.dp_replicate_size > 0 and self.dp_shard_size > 0:
            assert self.dp_size == self.dp_replicate_size * self.dp_shard_size, (
                f"dp_size should be equal to dp_replicate_size: {self.dp_replicate_size} "
                f"* dp_shard_size: {self.dp_shard_size}."
            )
        elif self.dp_replicate_size > 0:
            if self.dp_size % self.dp_replicate_size != 0:
                raise ValueError("dp_size should be a multiple of dp_replicate_size.")
            self.dp_shard_size = self.dp_size // self.dp_replicate_size
        elif self.dp_shard_size > 0:
            if self.dp_size % self.dp_shard_size != 0:
                raise ValueError("dp_size should be a multiple of dp_shard_size.")
            self.dp_replicate_size = self.dp_size // self.dp_shard_size
        else:
            self.dp_replicate_size = 1
            self.dp_shard_size = self.dp_size

    def _validate_init_device(self):
        if self.fsdp_config.fsdp_mode in ("fsdp2", "hyper_fsdp2"):
            # FSDP2 is applied only with more than one rank. On a single rank no
            # ``init_device`` satisfies this rule and the parallelize step, so the
            # message names the configuration that does start.
            assert self.init_device == "meta", (
                "Please use model.accelerator.init_device: meta for FSDP2 training. "
                "FSDP2 is applied only with more than one rank; on a single rank use "
                "fsdp_config.fsdp_mode: ddp with an accelerator init_device and "
                "fsdp_config.mixed_precision.enable: false."
            )
        else:
            # DDP wraps with ``device_ids=[local_rank]``, which torch refuses for a
            # CPU-resident module, and only rank0 would hold weights anyway. Fail
            # here so every rank stops at parse time, rather than let rank0 die in
            # DDP's constructor while the others block in its first collective.
            assert self.init_device != "cpu", (
                "model.accelerator.init_device: cpu is not supported with fsdp_mode: ddp. "
                "Use meta or an accelerator device."
            )


@dataclass
class MoEEPBalanceConfig:
    """train.moe_ep_load_balance.* — Temporary expert-replica load balancing."""

    enabled: bool = field(
        default=False,
        metadata={"help": "Enable temporary expert replicas to balance MoE expert-parallel token load."},
    )
    max_replicas_per_rank: int = field(
        default=1,
        metadata={"help": "Maximum temporary expert replicas allocated on each EP rank when enabled."},
    )
    optimize_memory: bool = field(
        default=False,
        metadata={"help": "Use separate local/replica expert weights and reusable replica buffers (experimental)."},
    )

    def validate(self, model: "ModelArguments", *, load_path: Optional[str]) -> None:
        """Apply the same EP restrictions to job configs and standalone model builds."""
        for flag in ("enabled", "optimize_memory"):
            if type(getattr(self, flag)) is not bool:
                raise ValueError(f"train.moe_ep_load_balance.{flag} must be a boolean.")
        if not self.enabled:
            if self.optimize_memory:
                raise ValueError("train.moe_ep_load_balance.optimize_memory requires load balancing enabled.")
            return

        from torch import version

        from ..utils.import_utils import is_torch_mlu_available

        if version.hip is not None:
            raise ValueError("train.moe_ep_load_balance.enabled is unsupported on ROCm.")
        if is_torch_mlu_available():
            raise ValueError("train.moe_ep_load_balance.enabled is unsupported on Cambricon MLU.")
        replicas = self.max_replicas_per_rank
        error = "train.moe_ep_load_balance.max_replicas_per_rank must be a positive integer when load balancing is enabled."
        try:
            max_replicas = index(replicas)
        except TypeError as exc:
            raise ValueError(error) from exc
        if isinstance(replicas, bool) or max_replicas <= 0:
            raise ValueError(error)
        self.max_replicas_per_rank = max_replicas

        accelerator = model.accelerator
        names, sizes, placement_innermost = accelerator.resolved_extra_parallel
        ep_index = names.index("ep")
        if sizes[ep_index] <= 1:
            raise ValueError("train.moe_ep_load_balance.enabled requires ep_size > 1 in the resolved EP topology.")
        if accelerator.fsdp_config.fsdp_mode != "fsdp2":
            raise ValueError(
                "train.moe_ep_load_balance.enabled requires model.accelerator.fsdp_config.fsdp_mode='fsdp2'."
            )
        if accelerator.fsdp_config.extra_parallel_only:
            raise ValueError(
                "train.moe_ep_load_balance.enabled requires FSDP2 wrapping (fsdp_config.extra_parallel_only=False)."
            )
        if accelerator.dp_replicate_size != 1:
            raise ValueError(
                "train.moe_ep_load_balance.enabled requires resolved "
                "model.accelerator.dp_replicate_size == 1; HSDP is unsupported."
            )
        if placement_innermost[ep_index]:
            raise ValueError(
                "train.moe_ep_load_balance.enabled requires ep_outside=False in the resolved EP topology."
            )
        if accelerator.fsdp_config.offload:
            raise ValueError("train.moe_ep_load_balance.enabled requires model.accelerator.fsdp_config.offload=False.")
        if accelerator.offload_config.enable_activation:
            raise ValueError(
                "train.moe_ep_load_balance.enabled requires model.accelerator.offload_config.enable_activation=False."
            )
        if accelerator.offload_config.enable_async_activation:
            raise ValueError(
                "train.moe_ep_load_balance.enabled requires "
                "model.accelerator.offload_config.enable_async_activation=False."
            )
        if load_path:
            raise ValueError(
                "train.moe_ep_load_balance.enabled requires train.checkpoint.load_path=None; "
                "checkpoint resume is unsupported."
            )
        if model.lora_config:
            raise ValueError("train.moe_ep_load_balance.enabled requires full (non-LoRA) training.")
        moe_impl = model.ops_implementation.moe_implementation
        if isinstance(moe_impl, OpsSelection):
            moe_impl = moe_impl.name
        if moe_impl not in (None, "fused_npu", "fused_triton"):
            raise ValueError(
                "train.moe_ep_load_balance.enabled requires model.ops_implementation.moe_implementation "
                "to be 'fused_npu' or 'fused_triton'."
            )


@dataclass
class CheckpointConfig:
    """train.checkpoint.* — Checkpoint saving and loading."""

    output_dir: str = field(
        default="output",
        metadata={"help": "Path to save model checkpoints."},
    )
    manager: str = field(
        default="dcp",
        metadata={"help": "Checkpoint manager."},
    )
    save_async: bool = field(
        default=False,
        metadata={
            "help": (
                "Return from the checkpoint save while the write is still in flight. "
                "Cannot be combined with `stage_dir`: the staged copy is dropped when the "
                "save returns, which an in-flight write would then be reading from."
            )
        },
    )
    stage_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Write checkpoints under this directory and copy them to `output_dir` "
                "afterwards, instead of writing straight to `output_dir`. Intended for a "
                "destination far slower than local disk, where a direct write can block the "
                "training loop long enough to trip the collective timeout. The caller owns "
                "the choice of directory: nothing is probed and free space is not checked, "
                "so point it at a node-local filesystem that can hold every rank on the node "
                "writing the model plus its optimizer state at once. Unset (default) writes "
                "directly. Cannot be combined with `save_async`."
            )
        },
    )
    save_timeout_seconds: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Collective timeout in seconds for the gloo groups checkpoint saves run their "
                "own collectives on: a staged save's copy to `output_dir`, and each `save_async` "
                "write. A positive integer that must outlast the work, since the ranks not "
                "writing wait on it for the whole duration. Unset (default) keeps gloo's "
                "30-minute default."
            )
        },
    )
    dcp_save_to_lowest_rank: bool = field(
        default=False,
        metadata={
            "help": (
                "Route each replicated DCP shard to the lowest global rank that holds it, instead "
                "of load-balancing writes across all replica holders. Useful on a non-shared "
                "filesystem (each node writes to local disk): it concentrates the deduplicated copy "
                "onto the lowest-ranked replica group instead of scattering writes across all "
                "replicas. In the standard HSDP layout (FSDP shard within a node, replication "
                "across nodes) that lowest replica group lives on one node, so that node holds a "
                "complete checkpoint. Only affects replicated data (the FSDP/HSDP replicate dim); "
                "unique expert/tensor/pipeline-parallel shards are never deduplicated and stay "
                "distributed. Trades write parallelism for locality, so leave False when output_dir "
                "is shared."
            )
        },
    )
    load_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to checkpoint to resume from."},
    )
    save_steps: int = field(
        default=0,
        metadata={"help": "Number of steps between two checkpoint saves."},
    )
    save_epochs: int = field(
        default=1,
        metadata={"help": "Number of epochs between two checkpoint saves."},
    )
    hf_save_steps: int = field(
        default=0,
        metadata={"help": "Number of steps between two hf model weights save."},
    )
    hf_save_epochs: int = field(
        default=0,
        metadata={"help": "Number of epochs between two hf model weights save."},
    )
    save_hf_weights: bool = field(
        default=True,
        metadata={"help": "Save the huggingface format weights to the last checkpoint dir."},
    )
    extra_parallel_canonical_layout: bool = field(
        default=False,
        metadata={
            "help": "Use the versioned canonical EP/PLE model checkpoint layout. Legacy checkpoints require migration."
        },
    )

    def __post_init__(self):
        """Reject a save configuration that cannot do what it says.

        ``DistributedCheckpointer.save`` rejects ``stage_dir`` with
        ``save_async`` too, but not until the first checkpoint is due -- a
        ``save_steps``-long wait to be told the configuration was never valid.
        """
        if not isinstance(self.extra_parallel_canonical_layout, bool):
            raise ValueError(
                "extra_parallel_canonical_layout must be a boolean; use unquoted true or false in YAML, "
                f"got {self.extra_parallel_canonical_layout!r}."
            )

        if self.stage_dir and self.save_async:
            raise ValueError(
                "stage_dir cannot be combined with save_async: the staged copy is dropped when the save "
                "returns, which an in-flight write would then be reading from."
            )

        if self.save_timeout_seconds is None:
            return

        # ``bool`` is an ``int`` subclass and the parser passes YAML through
        # untouched: a stray ``true`` would be a one-second timeout. ``__index__``
        # rather than ``isinstance(int)`` because a numpy scalar -- what a
        # programmatic caller tends to hold -- is not an ``int`` subclass but is
        # an integer in every way that matters here; ``float`` has no ``__index__``.
        if (
            isinstance(self.save_timeout_seconds, bool)
            or not hasattr(self.save_timeout_seconds, "__index__")
            or self.save_timeout_seconds <= 0
        ):
            raise ValueError(f"save_timeout_seconds must be a positive integer, got {self.save_timeout_seconds!r}.")

        # Normalized here so everything downstream holds a builtin ``int``:
        # ``timedelta(seconds=...)`` rejects a numpy scalar outright.
        self.save_timeout_seconds = int(self.save_timeout_seconds)

        # It only bounds the gloo groups those two paths create; a direct
        # synchronous save has none and keeps the training backend's timeout.
        # Truthiness rather than ``is None``: an empty ``stage_dir`` is what the
        # checkpointer reads as unset, so it creates no group here either.
        if not self.stage_dir and not self.save_async:
            logger.warning_rank0(
                f"save_timeout_seconds={self.save_timeout_seconds} has no effect: it bounds the gloo "
                "groups used by `stage_dir` and `save_async`, and neither is enabled."
            )


@dataclass
class TrainingArguments:
    """train.* — Top-level training configuration."""

    dyn_bsz: bool = field(
        default=True,
        metadata={"help": "Enable dynamic batch size for padding-free training."},
    )
    micro_batch_size: int = field(
        default=1,
        metadata={"help": "Micro batch size. The number of samples per iteration on each device."},
    )
    global_batch_size: Optional[int] = field(
        default=None,
        metadata={"help": "Global batch size. If None, use `micro_batch_size` * `data_parallel_size`."},
    )
    num_train_epochs: int = field(
        default=1,
        metadata={"help": "Epochs to train."},
    )
    pad_to_length: bool = field(
        default=False,
        metadata={"help": "Pad packed sequences to a fixed length when using dynamic batch size."},
    )
    bsz_warmup_ratio: float = field(
        default=0,
        metadata={"help": "Ratio of batch size warmup steps."},
    )
    bsz_warmup_init_mbtoken: int = field(
        default=200,
        metadata={"help": "Initial number of tokens in a batch in warmup phase."},
    )
    dyn_bsz_runtime: Literal["main", "worker"] = field(
        default="main",
        metadata={"help": "Which process dynamic batching runs in: main process or DataLoader worker."},
    )
    dyn_bsz_count_mode: Literal["total", "effective"] = field(
        default="total",
        metadata={
            "help": (
                "How dynamic batching counts tokens when packing a micro batch. "
                "'total' (default, legacy) sums attention_mask; 'effective' sums "
                "only loss-contributing tokens (labels != IGNORE_INDEX), which "
                "balances effective tokens across DP ranks at the cost of allowing "
                "controlled physical-token overflow."
            )
        },
    )
    dyn_bsz_physical_overflow_ratio: float = field(
        default=1.5,
        metadata={
            "help": (
                "Physical-token cap multiplier used when dyn_bsz_count_mode='effective'. "
                "The cap is ceil(micro_batch_size * max_seq_len * ratio), so values "
                "> 1.0 let effective-token batching differ from total-token batching "
                "while still bounding prompt-heavy micro batches."
            )
        },
    )
    enable_full_determinism: bool = field(
        default=False,
        metadata={"help": "Enable full determinism."},
    )
    enable_batch_invariant_mode: bool = field(
        default=False,
        metadata={"help": "Enable batch invariant mode."},
    )
    sync_each_train_step: bool = field(
        default=True,
        metadata={
            "help": (
                "Synchronize the accelerator before each training step's forward/backward work. "
                "Disable to allow asynchronous dataloader and H2D work to overlap with the next step."
            )
        },
    )
    empty_cache_steps: int = field(
        default=500,
        metadata={"help": "Number of steps between two empty cache operations."},
    )
    gc_steps: int = field(
        default=500,
        metadata={"help": "Number of steps between two gc.collect. GC is disabled if it is positive."},
    )
    eval_steps: int = field(
        default=0,
        metadata={"help": "Number of steps between two evaluations. 0 to disable."},
    )
    eval_epochs: int = field(
        default=1,
        metadata={"help": "Number of epochs between two evaluations. 0 to disable."},
    )
    seed: int = field(
        default=42,
        metadata={"help": "Random seed."},
    )
    max_steps: Optional[int] = field(
        default=None,
        metadata={"help": "Max training steps per epoch. (for debug)"},
    )
    moe_load_balance_monitor_interval: int = field(
        default=0,
        metadata={
            "help": (
                "Log MoE expert load heatmap every N steps. 0 = disabled. Counts are "
                "all-reduced across EP and DP groups so the heatmap is global. "
                "Wandb logging is performed only when train.wandb.enable=True."
            )
        },
    )
    # sub-argument groups
    wandb: WandbConfig = field(default_factory=WandbConfig)
    tensorboard: TensorBoardConfig = field(default_factory=TensorBoardConfig)
    profile: ProfileConfig = field(default_factory=ProfileConfig)
    channel_loss: ChannelLossConfig = field(default_factory=ChannelLossConfig)
    moe_ep_load_balance: MoEEPBalanceConfig = field(default_factory=MoEEPBalanceConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    def __post_init__(self):
        if self.dyn_bsz_physical_overflow_ratio < 1.0:
            raise ValueError(
                f"dyn_bsz_physical_overflow_ratio must be >= 1.0, got {self.dyn_bsz_physical_overflow_ratio}."
            )

        self._train_steps = -1
        self.local_rank = int(os.getenv("LOCAL_RANK", 0))
        self.global_rank = int(os.getenv("RANK", 0))
        self.world_size = int(os.getenv("WORLD_SIZE", 1))

        self._warn_multi_node()
        self._resolve_checkpoint_paths()
        self._resolve_profile()

    # -- validation & derivation helpers (called by __post_init__) -----------------------

    def _warn_multi_node(self):
        num_nodes = self.world_size // int(os.getenv("LOCAL_WORLD_SIZE", 1))
        if num_nodes > 1:
            logger.warning_rank0(
                f"Detected {num_nodes} nodes. "
                "Make sure that `train.checkpoint.output_dir` is shared by all nodes. "
                "Otherwise, each node will save checkpoints to its local directory, which may cause inconsistencies or job failures."
            )

    @property
    def _singleton_grad_scaling_groups(self) -> tuple[str, ...]:
        """Opt in only the balanced expert axis to owned-output gradient scaling."""
        return ("ep",) if self.moe_ep_load_balance.enabled else ()

    def _prepare_model_setup(self, model: "ModelArguments") -> Optional[Callable[["nn.Module"], None]]:
        """Validate optional job settings and prepare setup for the wrapped model."""
        balance = self.moe_ep_load_balance
        balance.validate(model, load_path=self.checkpoint.load_path)
        if not balance.enabled:
            return None

        from ..distributed.moe.ep_load_balance.replicas import make_ep_balance_setup

        return make_ep_balance_setup(balance.max_replicas_per_rank, optimize_memory=balance.optimize_memory)

    def _derive_batch_config(self, accelerator: AcceleratorConfig):
        """Derive batch/accumulation sizes from the model's accelerator topology.

        Takes the accelerator as an argument rather than reading it off ``self``:
        it lives on ``model`` now, so only the root config can pair the two.
        """
        acc = accelerator

        # gradient accumulation steps
        if self.global_batch_size is None:
            self.global_batch_size = self.micro_batch_size * acc.dp_size
            self.gradient_accumulation_steps = 1
            logger.info_rank0("`global_batch_size` is None, disable gradient accumulation.")
        elif self.global_batch_size % (self.micro_batch_size * acc.dp_size) == 0:
            self.gradient_accumulation_steps = self.global_batch_size // (self.micro_batch_size * acc.dp_size)
            logger.info_rank0(f"Set gradient accumulation to {self.gradient_accumulation_steps}.")
        else:
            raise ValueError(f"`global_batch_size` should be a multiple of {self.micro_batch_size * acc.dp_size}.")

        # dataloader batch size
        if self.dyn_bsz:
            if self.dyn_bsz_runtime == "main":
                self.dataloader_batch_size = 1
            else:
                self.dataloader_batch_size = self.global_batch_size // acc.dp_size // self.micro_batch_size
        else:
            self.dataloader_batch_size = self.global_batch_size // acc.dp_size  # = micro bsz * grad accu

    def _resolve_checkpoint_paths(self):
        from ..checkpoint.layout import ASSETS_DIRNAME

        ckpt = self.checkpoint

        if ckpt.load_path == "auto":
            from ..utils.checkpoint_utils import get_checkpoint_path

            ckpt.load_path = get_checkpoint_path(
                output_dir=ckpt.output_dir,
                is_local_rank0=self.local_rank == 0,
                ckpt_manager=ckpt.manager,
            )

        if ckpt.load_path:
            load_path = Path(os.path.normpath(os.path.abspath(ckpt.load_path)))
            output_dir = Path(os.path.normpath(os.path.abspath(ckpt.output_dir)))

            try:
                load_path.relative_to(output_dir)
            except ValueError:
                logger.warning("load_checkpoint_path should be under output_dir.")

        # output_dir/
        # ├── checkpoints/          # DCP: model + optimizer + per-rank extra_state
        # │   ├── global_step_100/
        # │   └── global_step_200/
        # │       └── hf_ckpt/      # HF safetensors saved under the last checkpoint folder
        # └── model_assets/         # or model_assets/<module>/ in a multi-module job
        # See docs/usage/checkpoint.md.
        ckpt.save_path = os.path.join(ckpt.output_dir, "checkpoints")
        ckpt.model_assets_dir = os.path.join(ckpt.output_dir, ASSETS_DIRNAME)

    def _resolve_profile(self):
        if self.profile.enable:
            if self.profile.rank0_only:
                self.profile.this_rank = self.global_rank == 0
            else:
                logger.warning_rank0(
                    "Profiling on ALL ranks is enabled. This would save a lot of files which takes time and space."
                )
                self.profile.this_rank = True
        else:
            self.profile.this_rank = False


# ================================ Model Arguments ======================================
#
# Hierarchy:
#   model.*
#   └── ops_implementation.* → OpsImplementationConfig
#


# NPU compatibility tables for ``_validate_implementations``. ``"eager"`` and
# unset (``None``) are always allowed implicitly. An explicit value not in
# ``_NPU_ALLOWED[field]`` raises on NPU; a value in ``_NPU_REQUIRED[field]``
# raises off NPU.
#
# Hardcoded rather than inferred from registry requirements because backend
# names alone do not capture per-model compatibility.
_NPU_ALLOWED: Dict[str, frozenset] = {
    "rms_norm_implementation": frozenset({"torch_npu"}),
    "rotary_pos_emb_implementation": frozenset({"torch_npu", "cann"}),
    "rotary_pos_emb_vision_implementation": frozenset({"torch_npu"}),
    "gated_mlp_implementation": frozenset({"tilelang", "qat"}),
    "linear_implementation": frozenset({"qat"}),
    "kv_round_implementation": frozenset({"none", "triton"}),
    "load_balancing_loss_implementation": frozenset(),
    "cross_entropy_loss_implementation": frozenset({"chunk_loss"}),
    "moe_implementation": frozenset({"fused_npu", "fused_hyper_megamoe", "qat"}),
    "engram_implementation": frozenset({"tilelang"}),
    "moe_router_implementation": frozenset({"tilelang"}),
    "minimax_sparse_attention_implementation": frozenset({"torch_npu"}),
    "situ_and_mul_implementation": frozenset({"triton"}),
    "chunk_kda_implementation": frozenset({"ascendc"}),
}

_NPU_REQUIRED: Dict[str, frozenset] = {
    "rms_norm_implementation": frozenset({"torch_npu"}),
    "rotary_pos_emb_implementation": frozenset({"torch_npu", "cann"}),
    "rotary_pos_emb_vision_implementation": frozenset({"torch_npu"}),
    "moe_implementation": frozenset({"fused_npu", "fused_hyper_megamoe"}),
    "minimax_sparse_attention_implementation": frozenset({"torch_npu"}),
}

_AITER_ATTENTION_IMPLEMENTATIONS = frozenset(
    {"aiter", "veomni_flash_attention_aiter", "veomni_flash_attention_aiter_with_sp"}
)

# MLU compatibility tables for ``_validate_implementations``.
# ``fused_triton`` is the same group-gemm as on GPU; ``fused_mlu`` is Apex grouped-GEMM.
# ``liger_kernel`` rows resolve against the Cambricon MLU liger build, which keeps
# the upstream ``liger_kernel.ops.*`` API; ``is_liger_kernel_mlu_available`` gates it.
_MLU_ALLOWED: Dict[str, frozenset] = {
    "rms_norm_implementation": frozenset({"liger_kernel"}),
    "rotary_pos_emb_implementation": frozenset({"liger_kernel"}),
    "rotary_pos_emb_vision_implementation": frozenset({"liger_kernel"}),
    "gated_mlp_implementation": frozenset({"liger_kernel"}),
    "linear_implementation": frozenset(),
    "kv_round_implementation": frozenset({"none"}),
    "cross_entropy_loss_implementation": frozenset({"liger_kernel", "chunk_loss"}),
    "moe_implementation": frozenset({"fused_mlu", "fused_triton"}),
}


# Values renamed by the OpSlot -> VeomniOp migration. They still parse, resolve to
# the new name with a warning, and are listed in docs/usage/arguments.md.
_DEPRECATED_IMPLEMENTATION_ALIASES: Dict[str, Dict[str, str]] = {
    "attn_implementation": {
        f"{name}_with_sp": name
        for name in (
            "veomni_flash_attention_2",
            "veomni_flash_attention_2_hub",
            "veomni_flash_attention_3",
            "veomni_flash_attention_3_hub",
            "veomni_flash_attention_4",
            "veomni_flex_attention",
            "veomni_magi_attention",
        )
    },
    "moe_implementation": {"fused_mlu_triton": "fused_triton"},
    # ``npu`` named the hardware rather than the kernel behind it. Each row now
    # says which third-party kernel it calls; the old CE ``npu`` was ``chunk_loss``.
    "cross_entropy_loss_implementation": {"npu": "chunk_loss"},
    "rms_norm_implementation": {"npu": "torch_npu"},
    "rotary_pos_emb_implementation": {"npu": "torch_npu"},
    "rotary_pos_emb_vision_implementation": {"npu": "torch_npu"},
    "rms_norm_gated_implementation": {"npu": "torch_npu"},
    "causal_conv1d_implementation": {"npu": "triton"},
    "chunk_gated_delta_rule_implementation": {"npu": "triton", "npu_ascendc": "fla_npu"},
}

# Values that were never implementation names and have no implementation equivalent.
_REJECTED_IMPLEMENTATION_VALUES: Dict[str, Dict[str, str]] = {
    "rms_norm_implementation": {
        "qwen3_5": "'qwen3_5' was the Qwen3.5 RMSNorm variant name (now 'offset'), not an implementation; "
        "use one of 'liger_kernel', 'torch_npu', 'triton', or 'eager'.",
    },
}


@dataclass
class OpsImplementationConfig:
    """model.ops_implementation.* — kernel backend selection per op.

    The general-purpose kernel fields default to ``None`` and resolve to the
    host default for each ``(op, variant)`` in ``resolve_op`` / ``VeomniOp``
    via ``OP_REGISTRY.default_impl``. Explicit values are never rewritten; they
    are validated and unsupported values raise. Per-op fields are ``str`` so
    third-party backends can register without changing this dataclass.

    NPU validation runs at two times:

    - **Config-parse time** (``__post_init__``) for the model-agnostic fields:
      ``rms_norm``, ``rotary_pos_emb``,
      ``rotary_pos_emb_vision``, ``gated_mlp``, ``linear``, ``load_balancing_loss``, plus
      ``cross_entropy_loss`` and ``moe``. Errors fire immediately with a
      model-agnostic allow-list.
    - **Model-build time** (instance-local ``VeomniOp`` resolution) for
      model-specific ops such as ``rms_norm_gated``, ``causal_conv1d``, and
      ``chunk_gated_delta_rule``. Keeping this compatibility check at the
      consuming model avoids forcing unrelated models to configure them.
      All three ship both a GPU (``fla``) and an NPU backend; the
      kernel's ``HardwareRequirement`` raises only when the requested value has
      no backend for the current hardware. The varlen (``dyn_bsz=True``) caveat
      is documented in the field metadata.

    Backends: ``"eager"`` (HF reference, always available),
    ``"liger_kernel"`` (GPU, needs ``liger-kernel``), (MLU, needs the Cambricon liger_kernel build), ``"torch_npu"`` (Ascend),
    ``"triton"`` (CUDA ``triton``, or Triton-Ascend on NPU). Load-balancing loss has a CUDA Triton
    backend; its NPU default is ``"eager"``.
    """

    attn_implementation: Optional[
        Literal[
            "eager",
            "sdpa",
            "flash_attention_2",
            "flash_attention_2_hub",
            "flash_attention_3",
            "flash_attention_3_hub",
            "flash_attention_4",
            "flex_attention",
            "aiter",
            "magi_attention",
            "sage_attention",
            "native-sparse",
            "veomni_eager",
            "veomni_flash_attention_2",
            "veomni_flash_attention_2_hub",
            "veomni_flash_attention_3",
            "veomni_flash_attention_3_hub",
            "veomni_flash_attention_4",
            "veomni_flash_attention_aiter",
            "veomni_flex_attention",
            "veomni_magi_attention",
            "veomni_sage_attention",
            "veomni_sdpa",
        ]
    ] = field(
        default="flash_attention_2",
        metadata={
            "help": "Attention implementation. Short names (eager, flash_attention_2, flex_attention, "
            "aiter, magi_attention, sage_attention, sdpa) rewrite to the matching veomni_* adapter when "
            "MODELING_BACKEND=veomni. Pass a veomni_* name to select that adapter directly."
        },
    )
    moe_implementation: Optional[str] | OpsSelection = field(
        default=None,
        metadata={
            "help": "MoE experts forward. 'fused_triton' (GPU SM70+ or MLU) | "
            "'fused_quack' (GPU SM90+) | 'deepgemm' (SM90/SM100, dtype='fp8') | 'fused_npu' (NPU) | "
            "'fused_hyper_megamoe' (NPU, EP > 1, megamoe extra) | "
            "'fused_mlu' (MLU Apex grouped-GEMM) | 'qat' (dtype='fp8' or 'fp4') | 'eager'. "
            "Unset: 'fused_triton' on GPU, 'fused_npu' on NPU, 'fused_mlu' on MLU with Apex "
            "and 'fused_triton' otherwise."
        },
    )
    cross_entropy_loss_implementation: Optional[str] = field(
        default=None,
        metadata={
            "help": "Cross-entropy loss. 'liger_kernel' (GPU, MLU; fused linear+CE — "
            "requires VeOmni-patched modeling that passes hidden_states=/weights= to "
            "self.loss_function; unpatched HF models raise) | 'chunk_loss' (chunked "
            "F.linear+CE, hardware-agnostic) | 'eager' (PyTorch F.cross_entropy). "
            "Unset: 'liger_kernel' on GPU/MLU, 'chunk_loss' on NPU."
        },
    )
    rms_norm_implementation: Optional[str] = field(
        default=None,
        metadata={
            "help": "RMSNorm. 'liger_kernel' (GPU, MLU) | 'torch_npu' (Ascend weighted variants only; "
            "unweighted requires 'eager' or an unset selection on Ascend) | "
            "'triton' (DeepSeek-V3 batch-invariant; GPU only) | 'eager'. "
            "Unset: 'liger_kernel' on GPU/MLU, 'torch_npu' on NPU."
        },
    )
    gated_mlp_implementation: Optional[str] | OpsSelection = field(
        default=None,
        metadata={
            "help": "Gated MLP (act(gate(x)) * up(x)). 'liger_kernel' (SiLU only; GPU, MLU) | "
            "'tilelang' (TileKernels fused clamped SwiGLU; Ascend NPU) | "
            "'qat' (dtype='fp8', SM90+ or ROCm gfx942/gfx950) | "
            "'torchao' (dtype='fp8', 'mxfp8', 'nvfp4', or 'mxfp4', needs the "
            "'torchao' package) | 'deepgemm' (native FP8 GEMM forward/dgrad/wgrad, dtype='fp8', "
            "SiLU only, SM90/SM100) | 'eager'. "
            "Unset: 'liger_kernel' on GPU/MLU, 'eager' on NPU."
        },
    )
    linear_implementation: Optional[str] | OpsSelection = field(
        default=None,
        metadata={
            "help": "Dense projection. 'qat' (fake quantization of both GEMM operands, dtype='fp8', "
            "SM90+ or ROCm gfx942/gfx950) | "
            "'torchao' (FP8 or MXFP8 GEMMs, or FP4 fake quantization, 'standard' variant only, needs the "
            "'torchao' package, dtype='fp8', 'mxfp8', 'nvfp4', or 'mxfp4') | 'deepgemm' (native FP8 GEMM "
            "forward/dgrad/wgrad, dtype='fp8', SM90/SM100) | 'eager' (calls the projection module). "
            "Unset: 'eager'. Selected independently of gated_mlp_implementation: a model that owns its "
            "own projections reads this field, a model that runs the fused gated-MLP row reads that one."
        },
    )
    rotary_pos_emb_implementation: Optional[str] = field(
        default=None,
        metadata={
            "help": "Rotary positional embedding. 'liger_kernel' (GPU, MLU) | "
            "'torch_npu' (Ascend) | 'cann' (Ascend, cann_ops_transformer) | "
            "'triton' (per-model: DeepSeek-V3 deterministic, "
            "DeepSeek-V4 fused partial-interleaved, Wan; GPU only) | 'eager'. "
            "Unset: 'liger_kernel' on GPU/MLU, 'torch_npu' on NPU."
        },
    )
    rotary_pos_emb_vision_implementation: Optional[str] = field(
        default=None,
        metadata={
            "help": "Rank-3 vision layout for full rotary positional embedding. "
            "Uses the same 'rope' op with an independent implementation choice: 'liger_kernel' | 'torch_npu' | 'eager'. "
            "Unset: 'liger_kernel' on GPU/MLU, 'torch_npu' on NPU."
        },
    )
    load_balancing_loss_implementation: Optional[str] = field(
        default=None,
        metadata={
            "help": "MoE load-balancing loss. 'triton' (needs 'triton' on CUDA) | 'eager'. "
            "Unset: 'triton' on GPU, 'eager' on NPU and MLU."
        },
    )
    rms_norm_gated_implementation: str = field(
        default="fla",
        metadata={
            "help": "Gated RMSNorm implementation (Qwen3.5/Qwen4-Exp GatedDeltaNet `self.norm`). "
            "'fla' (default) uses fla.modules.FusedRMSNormGated (requires flash-linear-attention, GPU, MLU, or NPU). "
            "'eager' uses the HuggingFace Qwen3_5RMSNormGated. "
            "'torch_npu' uses npu_rms_norm, fuses a SiLU gate with npu_swiglu (Qwen3.5), "
            "and keeps the eager gate multiply for sigmoid (Qwen4-Exp's output_gate_type)."
        },
    )
    causal_conv1d_implementation: str = field(
        default="fla",
        metadata={
            "help": "Varlen depthwise causal conv1d implementation (Qwen3.5/Qwen4-Exp GatedDeltaNet pre-mixer). "
            "'fla' (default) uses fla.modules.convolution.causal_conv1d (requires flash-linear-attention, GPU, MLU, or NPU). "
            "'eager' leaves causal_conv1d_fn unset; the varlen training path then raises "
            "because no torch fallback handles cu_seqlens. "
            "'triton' uses the vendored Triton-Ascend kernel (requires triton-ascend, NPU). "
            "Only affects varlen (dyn_bsz) training; a non-eager value on hardware without a "
            "matching backend raises when the model resolves its kernel."
        },
    )
    situ_and_mul_implementation: Optional[str] = field(
        default=None,
        metadata={
            "help": "Kimi-K3 SituGLU activation (beta*tanh(gate/beta)*sigmoid(gate) * up). "
            "'eager' is the ops-side fp32 PyTorch reference. "
            "'triton' is the fused Triton-Ascend kernel (requires triton-ascend, NPU). "
            "Unset: 'triton' on NPU, 'eager' elsewhere."
        },
    )
    chunk_kda_implementation: Optional[str] = field(
        default=None,
        metadata={
            "help": "Kimi-K3 KDA chunked linear attention. "
            "'eager' is the ops-side pure-PyTorch reference (chunk_kda_naive, slow). "
            "'fla' is fla.ops.kda.chunk_kda (requires flash-linear-attention with KDA "
            "beta-sigmoid gating support, GPU). "
            "'ascendc' is the fused AscendC kernel from the flash-linear-attention-npu "
            "package (NPU; routes around two verified fused-kernel bugs, see "
            "veomni/ops/kernels/kda/kimi_k3/ascendc.py). "
            "Unset: 'ascendc' on NPU, 'eager' elsewhere."
        },
    )
    chunk_gated_delta_rule_implementation: str = field(
        default="fla",
        metadata={
            "help": "Chunk gated delta-rule kernel for Qwen3.5/Qwen4-Exp linear attention. "
            "'fla' (default) uses fla.ops.gated_delta_rule.chunk_gated_delta_rule (requires flash-linear-attention, GPU, MLU, or NPU). "
            "'flash_qla' uses QwenLM FlashQLA (ships under the gpu extra, Hopper SM90 only — "
            "no Ampere/Ada below or Blackwell above; SM10x wheels are WIP upstream). "
            "'eager' uses transformers' torch_chunk_gated_delta_rule, which does NOT support "
            "cu_seqlens; varlen training therefore raises at runtime. "
            "'triton' uses the vendored Triton-Ascend kernel (requires triton-ascend, NPU). "
            "'fla_npu' uses the AscendC fused ops (requires fla_npu + triton-ascend, NPU; "
            "delegates heavy GDN compute to the stable fla_npu.ops.ascendc entry). "
            "A non-eager value on hardware without a matching backend raises when the model resolves its kernel."
        },
    )
    minimax_sparse_attention_implementation: Optional[Literal["eager", "torch_npu"]] = field(
        default=None,
        metadata={
            "help": "MiniMax sparse language attention. Defaults to NPU fusion on Ascend and PyTorch elsewhere."
        },
    )
    qsa_attention_implementation: Literal["eager", "tilelang", "torch_npu"] = field(
        default="eager",
        metadata={
            "help": "Qwen4-Exp QSA sparse attention. 'eager' expands the compact global token "
            "selection to a dense mask and runs quadratic PyTorch attention (numerical reference). "
            "'tilelang' gathers the selected K/V rows instead (requires tilelang, bf16, NVIDIA CUDA). "
            "'torch_npu' prunes per-query-chunk KV intervals with an int8 scatter mask and runs "
            "torch_npu.npu_fusion_attention (requires bf16, Ascend NPU). "
            "Both fused backends cover training forward/backward only, no KV cache, and raise on an "
            "attention mask. Nonzero attention dropout falls back to eager with a warning."
        },
    )
    qsa_indexer_implementation: Literal["eager"] = field(
        default="eager",
        metadata={
            "help": "Qwen4-Exp QSA block top-k. 'eager' masks invisible blocks with finite -1.0 "
            "and runs PyTorch topk. Visible scores are ReLU outputs (>= 0), so -1.0 stays below "
            "them without an -inf sentinel that faults Ascend TopKV2. On NPU the validity gather "
            "uses int8. Projections, RoPE, and the compressed-row gather stay in the model."
        },
    )
    dsa_indexer_implementation: Literal["eager", "cudnn", "cann", "tilelang", "triton"] = field(
        default="eager",
        metadata={
            "help": "DeepSeek sparse attention top-k indexer implementation: 'eager', 'cudnn', 'cann', "
            "'tilelang', or 'triton'. 'cann' is the DeepSeek-V4 Ascend CANN Lightning Indexer (requires "
            "cann_ops_transformer), or, for GLM-5.3-Flash, the Ascend CANN k-pool selection "
            "(pool_key_indexer; raises for padded or cached sequences, use 'eager' for those; Ulysses SP "
            "requires 'eager'); 'triton' is the DeepSeek-V4 indexer on AMD ROCm."
        },
    )
    dsa_attention_implementation: Literal["eager", "flashmla_cudnn", "cann", "tilelang", "triton"] = field(
        default="eager",
        metadata={
            "help": "DeepSeek sparse attention implementation: 'eager', 'flashmla_cudnn', 'cann', "
            "'tilelang', or 'triton'. 'cann' is the DeepSeek-V4 / GLM-5.3-Flash Ascend CANN sparse "
            "FlashMLA (requires cann_ops_transformer; for GLM-5.3-Flash, Ulysses SP requires 'eager'); "
            "'triton' is DeepSeek-V4 sparse MQA on AMD ROCm."
        },
    )
    dllm_hole_attention_implementation: Literal["eager", "triton"] = field(
        default="eager",
        metadata={
            "help": "dLLM hole attention over packed canvases with a shared clean encoder prefix "
            "(DiffusionGemma `attn_dg_prefix=True`). 'eager' uses PyTorch SDPA with an explicit "
            "boolean hole mask (portable across CPU/GPU/NPU/MLU). 'triton' uses the fused GPU "
            "Triton kernel that reads the shared prefix KV cache in place (requires CUDA + triton)."
        },
    )
    wide_varlen_attention_implementation: Literal["eager", "triton"] = field(
        default="eager",
        metadata={
            "help": "Packed varlen causal attention for wide head dimensions exceeding FlashAttention's "
            "limit (DiffusionGemma full-attention encoder layers with head_dim=512). 'eager' uses "
            "PyTorch SDPA with a block-diagonal causal mask (portable across CPU/GPU/NPU/MLU). "
            "'triton' uses the fused GPU Triton kernel up to head_dim=512 (requires CUDA + triton)."
        },
    )
    compressor_implementation: Literal["eager", "cann"] = field(
        default="eager",
        metadata={
            "help": "DeepSeek-V4.1 KV compressor implementation: 'eager' or 'cann'. 'cann' is the Ascend "
            "CANN TND compressor from cann_ops_transformer (requires NPU BF16; training needs CANN "
            "9.3.0-beta.2 or newer); it does not support context parallelism. 'eager' uses PyTorch."
        },
    )
    mhc_implementation: Literal["eager", "cann", "tilelang", "triton"] = field(
        default="eager",
        metadata={
            "help": "Manifold-constrained Hyper-Connection implementation. 'tilelang' enables the "
            "DeepSeek V4/V4.1 TileKernels forward/backward path on NVIDIA SM90+ and Ascend NPU; "
            "'triton' enables DeepSeek V4 forward/backward kernels on AMD ROCm and does not support "
            "V4.1 staggered mHC; 'cann' enables the Ascend CANN fused pre/post path "
            "with a PyTorch final-head collapse (requires NPU BF16 and cann_ops_transformer); on V4.1 "
            "staggered mHC it fuses the pre-mix collapse into mhc_pre_sinkhorn(pre_mix=...) (requires a "
            "cann_ops_transformer build with the pre_mix kernel; older builds keep the eager pre transform); "
            "'eager' uses PyTorch."
        },
    )
    engram_implementation: Literal["eager", "tilelang"] = field(
        default="eager",
        metadata={
            "help": "DeepSeek-V4.1 Engram residual-stream gate implementation. 'tilelang' uses "
            "TileKernels fused Engram gate on Ascend NPU; 'eager' uses PyTorch."
        },
    )
    moe_router_implementation: Literal["eager", "tilelang"] = field(
        default="eager",
        metadata={
            "help": "DeepSeek-V4.1 MoE top-k router implementation. 'tilelang' uses TileKernels "
            "fused sqrtsoftplus top-k routing on Ascend NPU; 'eager' uses PyTorch."
        },
    )
    kv_round_implementation: Optional[str] | OpsSelection = field(
        default="none",
        metadata={
            "help": "KV-cache and indexer-activation storage rounding. 'none' leaves stored tensors "
            "unchanged and is the default, because this family has no host default and its reference "
            "row ('eager') does round -- unlike every other field, 'eager' here is not 'off'. "
            "'triton' (GPU and Ascend NPU) and 'eager' both round stored KV and indexer operands to their inference "
            "storage dtype on every forward, which is what quantization-aware training needs to see "
            "deployment's rounding. A model selects the variant that owns its geometry; this field "
            "only chooses the implementation."
        },
    )

    @staticmethod
    def validate_hub_attention_backend(implementation: Optional[str]) -> None:
        """Reject unsupported Hub attention requests before HF kernel preloading."""
        if implementation not in (
            "flash_attention_2_hub",
            "flash_attention_3_hub",
            "veomni_flash_attention_2_hub",
            "veomni_flash_attention_3_hub",
        ):
            return

        from ..utils.device import IS_NPU_AVAILABLE

        if IS_NPU_AVAILABLE:
            raise ValueError(
                f"{implementation} is not supported on Ascend NPU; "
                "select a supported non-Hub attention backend instead."
            )
        if get_env("MODELING_BACKEND") != "veomni":
            raise ValueError(f"{implementation} requires MODELING_BACKEND=veomni.")

    @staticmethod
    def validate_attention_backend(implementation: Optional[str]) -> None:
        """Reject AITER where its VeOmni ROCm adapter cannot be installed."""
        if implementation not in _AITER_ATTENTION_IMPLEMENTATIONS:
            return

        from ..utils.device import IS_NPU_AVAILABLE

        if IS_NPU_AVAILABLE:
            raise ValueError(f"{implementation} is not supported on Ascend NPU; AITER is an AMD ROCm-only backend.")
        if get_env("MODELING_BACKEND") != "veomni":
            raise ValueError(f"{implementation} requires MODELING_BACKEND=veomni.")
        if implementation == "veomni_flash_attention_aiter_with_sp":
            raise ValueError(
                "veomni_flash_attention_aiter_with_sp is not a supported attention implementation; "
                "use 'aiter' or 'veomni_flash_attention_aiter'."
            )

    @staticmethod
    def normalize_hub_attention_backend(implementation: Optional[str]) -> Optional[str]:
        """Validate Hub and AITER requests and resolve their registered VeOmni names."""
        OpsImplementationConfig.validate_attention_backend(implementation)
        OpsImplementationConfig.validate_hub_attention_backend(implementation)
        return OpsImplementationConfig.normalize_attention_backend(implementation, veomni_names=False)

    @staticmethod
    def normalize_attention_backend(implementation: Optional[str], *, veomni_names: bool = True) -> Optional[str]:
        """Normalize names without validating an intermediate config selection."""
        aliases = _DEPRECATED_IMPLEMENTATION_ALIASES["attn_implementation"]
        if implementation in aliases:
            replacement = aliases[implementation]
            OpsImplementationConfig._warn_deprecated("attn_implementation", implementation, replacement)
            implementation = replacement
        implementation = {
            "aiter": "veomni_flash_attention_aiter",
            "flash_attention_2_hub": "veomni_flash_attention_2_hub",
            "flash_attention_3_hub": "veomni_flash_attention_3_hub",
        }.get(implementation, implementation)
        if veomni_names and get_env("MODELING_BACKEND") == "veomni":
            return {
                "eager": "veomni_eager",
                "flash_attention_2": "veomni_flash_attention_2",
                "flash_attention_3": "veomni_flash_attention_3",
                "flash_attention_4": "veomni_flash_attention_4",
                "flex_attention": "veomni_flex_attention",
                "magi_attention": "veomni_magi_attention",
                "sage_attention": "veomni_sage_attention",
                "sdpa": "veomni_sdpa",
            }.get(implementation, implementation)
        return implementation

    def __post_init__(self):
        self._normalize_selections()
        self._apply_deprecated_aliases()
        self.validate_attention_backend(self.attn_implementation)
        self.validate_hub_attention_backend(self.attn_implementation)
        self.attn_implementation = self.normalize_attention_backend(self.attn_implementation)
        self._validate_implementations()

    _PER_SITE_FIELDS = (
        "moe_implementation",
        "gated_mlp_implementation",
        "linear_implementation",
        "kv_round_implementation",
    )

    def _normalize_selections(self) -> None:
        """Convert mapping-form per-site op fields into ``OpsSelection``."""
        for field_name in self._PER_SITE_FIELDS:
            value = getattr(self, field_name)
            if isinstance(value, dict):
                setattr(self, field_name, OpsSelection.from_config_value(value))

    def to_dict(self) -> Dict[str, Any]:
        """Serialize non-None op implementation selections to a dict."""
        return {k: v for k, v in asdict(self).items() if v is not None}

    def _apply_deprecated_aliases(self) -> None:
        """Resolve renamed implementation values and reject values that were never implementations."""

        def _rewrite_field(field_name: str, transform) -> None:
            value = getattr(self, field_name)
            if isinstance(value, str):
                setattr(self, field_name, transform(value))
            elif isinstance(value, OpsSelection):
                if isinstance(value.name, str):
                    value.name = transform(value.name)
                for rule in value.overrides:
                    if isinstance(rule.name, str):
                        rule.name = transform(rule.name)

        for field_name, messages in _REJECTED_IMPLEMENTATION_VALUES.items():

            def _reject(name: str, *, _field=field_name, _msgs=messages) -> str:
                if name in _msgs:
                    raise ValueError(f"{_field}={name!r}: {_msgs[name]}")
                return name

            _rewrite_field(field_name, _reject)

        for field_name, aliases in _DEPRECATED_IMPLEMENTATION_ALIASES.items():

            def _alias(name: str, *, _field=field_name, _aliases=aliases) -> str:
                if name in _aliases:
                    self._warn_deprecated(_field, name, _aliases[name])
                    return _aliases[name]
                return name

            _rewrite_field(field_name, _alias)

        def _resolve_fused_moe(name: str) -> str:
            if name != "fused":
                return name
            from ..utils.device import IS_NPU_AVAILABLE
            from ..utils.import_utils import is_apex_mlu_available, is_torch_mlu_available

            if IS_NPU_AVAILABLE:
                resolved = "fused_npu"
            elif is_torch_mlu_available():
                resolved = "fused_mlu" if is_apex_mlu_available() else "fused_triton"
            else:
                resolved = "fused_quack"
            self._warn_deprecated("moe_implementation", "fused", resolved)
            return resolved

        _rewrite_field("moe_implementation", _resolve_fused_moe)

    @staticmethod
    def _warn_deprecated(field_name: str, old: str, new: str) -> None:
        logger.warning_rank0(
            f"{field_name}={old!r} is deprecated and resolves to {new!r} on this host. "
            f"Set {field_name}={new!r} explicitly; the old value will be removed in a future release."
        )

    def _validate_implementations(self):
        """Fail fast on incompatible selections and hardware/op mismatch at config-parse time.

        Only checks things cheaper to catch here than at model-build time.
        Package availability (liger / torch_npu) and model-specific backend
        compatibility are validated by instance-local ``VeomniOp``
        resolution — not duplicated here.
        """
        # No cross-family conflict needs rejecting here. ``deepgemm`` and
        # ``qat`` are two values of the same ``moe_implementation`` field, so they
        # cannot both be selected; ``linear_implementation`` and
        # ``gated_mlp_implementation`` are separate GEMMs with separate operands,
        # so quantizing them alongside a DeepGEMM expert GEMM rounds nothing twice.
        # The shared expert in particular is a dense gated MLP, not one of the
        # routed experts.

        from ..utils.device import IS_NPU_AVAILABLE
        from ..utils.import_utils import (
            is_apex_mlu_available,
            is_liger_kernel_mlu_available,
            is_torch_mlu_available,
        )

        on_npu = IS_NPU_AVAILABLE
        on_mlu = is_torch_mlu_available()

        def impls_for(field_name: str):
            """Every impl this field can resolve to, across its overrides.

            A per-site selection carries one row per override, and each is a
            separate kernel, so all of them have to clear the host check -- not
            just the default. The site itself is unknown here, so a selection with
            a low-precision block contributes its low-precision row and its
            reference row.
            """
            value = getattr(self, field_name)
            if isinstance(value, OpsSelection):
                seen = []
                for candidate in value.all_impls():
                    if candidate not in seen:
                        seen.append(candidate)
                return seen
            return [value]

        for field_name in ("dllm_hole_attention_implementation", "wide_varlen_attention_implementation"):
            value = getattr(self, field_name)
            if value not in ("eager", "triton"):
                raise ValueError(f"{field_name}={value!r} is invalid; expected one of ['eager', 'triton'].")
        if self.compressor_implementation not in ("eager", "cann"):
            raise ValueError(
                f"compressor_implementation={self.compressor_implementation!r} is invalid; "
                "expected one of ['eager', 'cann']."
            )

        for field_name, npu_ok in _NPU_ALLOWED.items():
            for value in impls_for(field_name):
                if value is None or value == "eager":
                    continue
                if on_npu and value not in npu_ok:
                    allowed = sorted(npu_ok | {"eager"})
                    raise ValueError(
                        f"{field_name}={value!r} is not supported on Ascend NPU. "
                        f"Set to one of {allowed}, or leave it unset for the NPU default; "
                        f"'eager' is the universal fallback for ops with no NPU kernel for the current model."
                    )
                if not on_npu and value in _NPU_REQUIRED.get(field_name, frozenset()):
                    raise ValueError(f"{field_name}={value!r} requires Ascend NPU but none is available.")

        for field_name, mlu_ok in _MLU_ALLOWED.items():
            for value in impls_for(field_name):
                if value is None or value == "eager":
                    continue
                if on_mlu:
                    if value == "fused_mlu" and not is_apex_mlu_available():
                        raise ValueError(
                            "moe_implementation='fused_mlu' requires apex_mlu installed on Cambricon MLU."
                        )
                    if value == "liger_kernel" and not is_liger_kernel_mlu_available():
                        raise ValueError(
                            f"{field_name}='liger_kernel' requires the Cambricon MLU liger_kernel build on MLU "
                            "(upstream GPU liger-kernel does not run on MLU). Install the MLU liger_kernel wheel, "
                            "set 'eager', or leave the field unset."
                        )
                    if value not in mlu_ok:
                        allowed = sorted(mlu_ok | {"eager"})
                        raise ValueError(
                            f"{field_name}={value!r} is not supported on Cambricon MLU. "
                            f"Set to one of {allowed}; 'eager' is the universal fallback "
                            f"for ops with no MLU kernel for the current model."
                        )


@dataclass
class BaseModelArguments:
    """Model fields shared by every trainable unit, whole model or single module.

    Paths live here: architecture (``config_path``), weights (``model_path``),
    tokenizer, and the safetensor index. A tower may carry ``tokenizer_path``
    without ever calling it; an independent module can point at its own index.
    """

    model_path: Optional[str] = field(
        default=None,
        metadata={"help": "Local path/HDFS path to the pre-trained model. If unspecified, use random init."},
    )
    config_path: Optional[str] = field(
        default=None,
        metadata={"help": "Local path/HDFS path to the model config. Defaults to `model_path`."},
    )
    tokenizer_path: Optional[str] = field(
        default=None,
        metadata={"help": "Local path/HDFS path to the tokenizer. Defaults to `config_path`."},
    )
    safetensor_idx_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Local path/HDFS path to model.safetensors.index.json. "
            "Defaults to `model_path`/model.safetensors.index.json."
        },
    )
    model_config: Optional[Dict] = field(
        default_factory=dict,
        metadata={"help": "Config to overwrite foundation model config."},
    )
    processor_config: Optional[Dict] = field(
        default_factory=dict,
        metadata={
            "help": (
                "Kwargs to overwrite the processor/tokenizer config, e.g. "
                "`size: {shortest_edge: 3136, longest_edge: 602112}` for a Qwen-VL image processor."
            )
        },
    )
    chat_template: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Registered chat-template name used to lay conversations out into training samples. "
                "Leave unset for data with no conversation structure (plaintext, diffusion) or for a "
                "model that formats prompts through its own processor (Qwen-Omni)."
            )
        },
    )
    basic_modules: Optional[List[str]] = field(
        default_factory=list,
        metadata={"help": "Basic modules beyond model._no_split_modules to be sharded in FSDP."},
    )
    lora_config: Optional[Dict] = field(
        default_factory=dict,
        metadata={"help": "Config for lora."},
    )
    ops_implementation: OpsImplementationConfig = field(default_factory=OpsImplementationConfig)

    _fqn_to_index_mapping_cache: ClassVar[Dict[str, Optional[Dict[str, int]]]] = {}

    def __post_init__(self):
        if self.config_path is None and self.model_path is None:
            raise ValueError("`config_path` must be specified when `model_path` is None.")
        # Localize here rather than in each owner: every subclass needs a
        # ``model_path`` that exists on disk before any loader touches it, and a
        # composed model resolves its module subfolders against this root.
        self.model_path = _resolve_hdfs_path(self.model_path)
        self.config_path = _resolve_hdfs_path(self.config_path)
        if self.config_path is None:
            self.config_path = self.model_path
        self.tokenizer_path = _resolve_hdfs_path(self.tokenizer_path)
        # Resolved once here rather than in ``_safetensor_idx_path()``, which the
        # ``fqn_to_index_mapping`` property calls on every access.
        self.safetensor_idx_path = _resolve_hdfs_path(self.safetensor_idx_path)
        if self.tokenizer_path is None:
            self.tokenizer_path = self.config_path

    def _safetensor_idx_path(self) -> Optional[str]:
        """Honour an explicit index path, else the one under ``model_path``."""
        if self.safetensor_idx_path is not None:
            return self.safetensor_idx_path
        if self.model_path is None:
            return None
        return os.path.join(self.model_path, "model.safetensors.index.json")

    @property
    def fqn_to_index_mapping(self) -> Optional[Dict[str, int]]:
        """Raw HF ``weight_map`` from the safetensor index (MoE key renames happen at runtime).

        Resolved lazily and cached per index path: a composed model builds one of
        these per module and re-instantiates them on every merge, and sibling
        modules routinely share a checkpoint, so parsing eagerly would re-read the
        same index file several times per job.
        """
        idx_path = self._safetensor_idx_path()
        if idx_path is None:
            self._warn_unsharded()
            return None

        cache = BaseModelArguments._fqn_to_index_mapping_cache
        if idx_path not in cache:
            if os.path.exists(idx_path):
                from ..models.checkpoint import parse_fqn_to_index_mapping_from_json

                cache[idx_path] = parse_fqn_to_index_mapping_from_json(idx_path)
            else:
                cache[idx_path] = None

        mapping = cache[idx_path]
        if mapping is None:
            self._warn_unsharded()
        return mapping

    @staticmethod
    def _warn_unsharded() -> None:
        logger.warning_once("fqn_to_index_mapping is None, saved safetensor will be a single file instead of sharded.")


@dataclass
class ModelArguments(BaseModelArguments):
    """model.* — One training unit: identity plus load policy, accelerator, optimizer.

    Root ``model.*`` and a per-module overlay share this class. An omni model
    builds one of these per module and merges it over the model-level defaults.
    Weight loading sits here rather than on :class:`AcceleratorConfig`: broadcast
    vs per-rank streaming is how this unit's checkpoint is ingested, not a mesh
    dimension.
    """

    broadcast_model_weights_from_rank0: bool = field(
        default=True,
        metadata={
            "help": "When enabled, only rank0 reads model weights from HuggingFace safetensor from disk. Other ranks would receive weights through broadcast. This helps to avoid disk I/O bottleneck."
        },
    )
    extra_parallel_stream_load: bool = field(
        default=False,
        metadata={
            "help": "Opt-in fast/low-memory loader for large ExtraParallel-sharded checkpoint tensors (for example MoE experts or PLE embedding tables): each rank reads only its dim-0 slice straight from the checkpoint. Requires the every-rank-reads path (`broadcast_model_weights_from_rank0=False`) and a model with an ExtraParallel parallel_plan; unsupported model/checkpoint combinations raise `NotImplementedError`."
        },
    )
    accelerator: AcceleratorConfig = field(default_factory=AcceleratorConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)

    def __post_init__(self):
        if self.accelerator.fsdp_config.fsdp_mode == "hyper_fsdp2" and self.optimizer.type in (
            "anyprecision_adamw",
            "adafactor",
        ):
            raise ValueError(
                f"Hyper FSDP does not support optimizer.type={self.optimizer.type!r}. "
                "Use 'adamw', 'muon', or 'hyper_muon'."
            )
        if self.optimizer.type == "adafactor" and (
            self.accelerator.fsdp_config.offload or self.accelerator.fsdp_config.cpu_offload_extra_parallel_names
        ):
            raise ValueError(
                "model.optimizer.type='adafactor' does not support CPU offload "
                "(model.accelerator.fsdp_config.offload or cpu_offload_extra_parallel_names; "
                "CPU-resident shards are incompatible with DTensor/EP accelerator reductions in DistributedAdafactor)."
            )
        super().__post_init__()
        # Both move training state to host; running them together would double
        # the host footprint and fight over the accelerator. Reject at parse time.
        if self.optimizer.state_offload == "cpu" and self.accelerator.fsdp_config.offload:
            raise ValueError(
                "model.optimizer.state_offload='cpu' cannot be combined with "
                "model.accelerator.fsdp_config.offload; both move training state to host."
            )
        if self.optimizer.state_offload == "cpu" and self.accelerator.fsdp_config.cpu_offload_extra_parallel_names:
            raise ValueError(
                "model.optimizer.state_offload='cpu' cannot be combined with selective ExtraParallel CPU offload."
            )
        # extra_parallel_stream_load only runs on the every-rank-reads path, so it is
        # mutually exclusive with broadcast_model_weights_from_rank0. Fail early
        # instead of silently ignoring the flag.
        assert not (self.extra_parallel_stream_load and self.broadcast_model_weights_from_rank0), (
            "model.extra_parallel_stream_load requires "
            "model.broadcast_model_weights_from_rank0=False "
            "(it reads each rank's ExtraParallel slice directly and cannot run on the broadcast path)."
        )

        extra_parallel_names, extra_parallel_sizes, _ = self.accelerator.resolved_extra_parallel
        ple_size = dict(zip(extra_parallel_names, extra_parallel_sizes)).get("ple", 1)
        if ple_size > 1:
            effective_fsdp_shard_size = (
                self.accelerator.dp_shard_size * self.accelerator.ulysses_size * self.accelerator.cp_size
            )
            if effective_fsdp_shard_size % ple_size != 0:
                raise ValueError(
                    f"PLE size ({ple_size}) must divide the effective FSDP shard size ({effective_fsdp_shard_size})."
                )
            if not self.extra_parallel_stream_load:
                raise ValueError(
                    "PLE two-dimensional parallelism requires model.extra_parallel_stream_load=true so each rank "
                    "reads only its local row-by-column checkpoint rectangle."
                )


# ================================ Data Arguments ======================================
#
# Hierarchy:
#   data.*
#   └── dataloader.*         → DataloaderConfig
#


@dataclass
class DataloaderConfig:
    """data.dataloader.* — DataLoader construction parameters."""

    type: str = field(
        default="native",
        metadata={"help": "Type of the dataloader."},
    )
    num_workers: int = field(
        default=2,
        metadata={"help": "Number of workers to load data."},
    )
    worker_num_threads: Optional[int] = field(
        default=None,
        metadata={"help": "Per-worker torch thread count for dataloader subprocesses."},
    )
    prefetch_factor: int = field(
        default=2,
        metadata={"help": "Number of batches loaded in advance by each worker."},
    )
    persistent_workers: bool = field(
        default=False,
        metadata={"help": "Keep DataLoader worker processes alive between iterator recreations."},
    )
    in_order: bool = field(
        default=True,
        metadata={"help": "Return worker-loaded batches in first-in, first-out order."},
    )
    drop_last: bool = field(
        default=True,
        metadata={"help": "Whether to drop the last incomplete batch."},
    )
    shuffle: bool = field(
        default=True,
        metadata={
            "help": "Whether to shuffle the training data: the sampler order of mapping datasets "
            "(reseeded each epoch) and the streaming shuffle buffer of iterable datasets."
        },
    )
    pin_memory: bool = field(
        default=True,
        metadata={"help": "Whether to pin memory for dataloader."},
    )
    use_background_prefetcher: bool = field(
        default=False,
        metadata={"help": "Whether to use BackgroundPrefetcher for dataloader."},
    )


@dataclass
class DataArguments:
    """data.* — Dataset paths, tokenization, and batching."""

    supports_torch_compile = True

    train_path: str = field(
        metadata={"help": "Local path/HDFS path of the training data. Use comma to separate multiple datasets."},
    )
    eval_path: Optional[str] = field(
        default=None,
        metadata={"help": "path of the evaluation data. If None, use a subset of train_path."},
    )
    train_size: int = field(
        default=10_000_000,
        metadata={"help": "Number of tokens for training to compute training steps for dynamic batch dataloader."},
    )
    train_sample: int = field(
        default=10_000,
        metadata={
            "help": "Number of samples for training to compute training steps for non-dynamic batch dataloader."
        },
    )
    data_type: Literal["plaintext", "conversation", "diffusion", "classification", "dpo"] = field(
        default="conversation",
        metadata={"help": "Type of the training data."},
    )
    datasets_type: str = field(
        default="mapping",
        metadata={"help": "Type of the datasets."},
    )
    dataset_repeat: bool = field(
        default=False,
        metadata={
            "help": (
                "Iterable-only. If True, replay the stream so one epoch can reach "
                "train.max_steps when the dump is shorter. Mapping ignores this."
            )
        },
    )
    multisource_datasets_type: str = field(
        default="interleave",
        metadata={"help": "Type of the datasets for multisource training."},
    )
    source_name: str = field(
        default=None,
        metadata={"help": "Dataset name for training. If multisource, dataset name will be loaded from yaml config."},
    )
    dyn_bsz_buffer_size: int = field(
        default=200,
        metadata={"help": "Buffer size for dynamic batch size."},
    )
    text_keys: str = field(
        default=None,
        metadata={"help": "Key to get text from the training data."},
    )
    max_seq_len: int = field(
        default=2048,
        metadata={"help": "Maximum sequence length in training."},
    )
    silent_exception: bool = field(  # TODO: add silent_exception feature
        default=False,
        metadata={"help": "Whether to ignore exceptions when loading data. Defaults to ``False``"},
    )
    dataloader: DataloaderConfig = field(default_factory=DataloaderConfig)

    def __post_init__(self):
        self.enable_multisource = self.train_path.endswith(".yaml")

        if self.enable_multisource:
            self.dataset_name = self.multisource_datasets_type
        else:
            self.dataset_name = self.datasets_type

        if self.text_keys is None:
            if self.data_type == "plaintext":
                self.text_keys = "content_split"
            elif self.data_type == "conversation":
                self.text_keys = "messages"
            elif self.data_type == "classification":
                self.text_keys = "text"
            elif self.data_type == "dpo":
                self.text_keys = "chosen"
            else:
                raise ValueError(f"Unknown data type: {self.data_type}")

        if self.dataloader.num_workers == 0:
            self.dataloader.prefetch_factor = None


# ================================ Top-Level Arguments ======================================


@dataclass
class VeOmniArguments:
    """Root config — assembles model, data, and train."""

    model: ModelArguments = field(default_factory=ModelArguments)
    data: DataArguments = field(default_factory=DataArguments)
    train: TrainingArguments = field(default_factory=TrainingArguments)

    def __post_init__(self):
        self.train._derive_batch_config(self.model.accelerator)
        self.train.moe_ep_load_balance.validate(self.model, load_path=self.train.checkpoint.load_path)

        if self.train.pad_to_length:
            if not self.train.dyn_bsz:
                logger.warning_rank0(
                    "pad_to_length is enabled without dyn_bsz, which is not supported. "
                    "Please set pad_to_length to False or enable dyn_bsz."
                )
                self.train.pad_to_length = False
            else:
                self.train.pad_to_length = self.train.micro_batch_size * self.data.max_seq_len
                logger.info_rank0(f"set pad_to_length = micro_batch_size * max_seq_len = {self.train.pad_to_length}")

        if self.model.accelerator.torch_compile.enable:
            if not getattr(self.data, "supports_torch_compile", True):
                raise ValueError(
                    "model.accelerator.torch_compile.enable is not supported by this data pipeline. "
                    "The pipeline must implement pad_to_length for static packed shapes."
                )
            if self.data.data_type not in ("plaintext", "conversation", "classification", "dpo"):
                raise ValueError(
                    "model.accelerator.torch_compile.enable currently supports packed language-model data types only; "
                    f"got data.data_type={self.data.data_type!r}."
                )
            if not self.train.dyn_bsz or not self.train.pad_to_length:
                raise ValueError(
                    "model.accelerator.torch_compile.enable requires train.dyn_bsz=True and "
                    "train.pad_to_length=True. "
                    "Variable packed lengths trigger recompilation and prevent stable CUDA Graph replay when enabled; "
                    "see https://github.com/ByteDance-Seed/VeOmni/issues/401."
                )

    def compute_train_steps(self, dataset_length: Optional[int] = None):
        if self.train.dyn_bsz:
            assert self.data.max_seq_len is not None and self.data.train_size is not None, (
                "data.max_seq_len and data.train_size are required."
            )
            train_size = int(self.data.train_size * (1 + self.train.bsz_warmup_ratio / 2))
            self._train_steps = math.ceil(train_size / (self.train.global_batch_size * self.data.max_seq_len))
        else:
            if dataset_length is not None:  # mapping dataset
                self._train_steps = math.floor(dataset_length / self.train.dataloader_batch_size)
            else:
                self._train_steps = math.ceil(self.data.train_sample / self.train.dataloader_batch_size)

    @property
    def train_steps(self) -> int:
        if self.train.max_steps is not None and self._train_steps >= self.train.max_steps:
            logger.warning_once(f"Set train_steps to {self.train.max_steps}. It should be for debug purpose only.")
            return self.train.max_steps

        if self._train_steps == -1:
            raise ValueError("Please run `compute_train_steps` first!")

        return self._train_steps


# ================================ Infer Arguments ======================================


@dataclass
class InferArguments:
    """Standalone inference configuration."""

    model_path: str = field(
        metadata={"help": "Local path/HDFS path to the pre-trained model."},
    )
    tokenizer_path: Optional[str] = field(
        default=None,
        metadata={"help": "Local path/HDFS path to the tokenizer. Defaults to `config_path`."},
    )
    seed: int = field(
        default=42,
        metadata={"help": "Random seed."},
    )
    do_sample: bool = field(
        default=True,
        metadata={"help": "Whether or not to use sampling in decoding."},
    )
    temperature: float = field(
        default=1.0,
        metadata={"help": "The temperature value of decoding."},
    )
    top_p: float = field(
        default=1.0,
        metadata={"help": "The top_p value of decoding."},
    )
    max_tokens: int = field(
        default=1024,
        metadata={"help": "Max tokens to generate."},
    )

    def __post_init__(self):
        self.model_path = _resolve_hdfs_path(self.model_path)
        self.tokenizer_path = _resolve_hdfs_path(self.tokenizer_path)
        if self.tokenizer_path is None:
            self.tokenizer_path = self.model_path
