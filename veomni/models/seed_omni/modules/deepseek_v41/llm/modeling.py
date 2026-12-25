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

"""DeepSeek-V4.1 CED backbone (``deepseek_v41_llm``).

Single-file modeling for the 40-layer decoder stack, covering:
- shared ``deepseek_v4`` reuse surface & module-scoped ``VeomniOp`` resolution,
- storage-rounding hooks (``kv_round``),
- optional pre-quantized checkpoint storage modules (training runs on plain
  ``nn.Linear`` / ``DeepseekV4GroupedLinear`` / ``DeepseekV4MLP`` /
  ``DeepseekV4Experts`` dispatched through ``VeomniOp``),
- ``SequenceShard`` context parallelism,
- pipelined manifold-constrained Hyper-Connections (mHC),
- Engram residual-stream connection,
- hybrid sliding-window + compressed-KV attention & two-level DSA indexer,
- aux-loss-free VL-aware MoE router & sparse MoE block,
- ``DeepseekV41DecoderLayer``, ``DeepseekV41Backbone``, and ``DeepseekV41Llm``.

**No embedding and no LM head**: those live in ``deepseek_v41_text_encoder``.
**No DSpark / MTP**: those live in ``deepseek_v41_mtp``.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed._tensor import Shard
from transformers.activations import ACT2FN
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.utils.generic import maybe_autocast

from ......distributed.context_parallel.dsa_cp import all_gather_kv
from ......distributed.parallel_plan import ParallelPlan
from ......distributed.parallel_state import get_parallel_state
from ......distributed.sequence_parallel import gather_outputs
from ......distributed.sequence_parallel.loss import reduce_sequence_parallel_loss
from ......models.transformers.deepseek_v4 import modeling_deepseek_v4 as _generated
from ......models.transformers.deepseek_v4.dspark import (
    DSparkConfidenceHead,
    DSparkMarkovHead,
    main_window_indices,
)
from ......ops import VeomniOp
from ......ops.kernels.dsa.attention.deepseek_v4.eager import SPARSE_QUERY_CHUNK
from ......ops.kernels.linear import paired_linear
from ......utils.device import IS_CUDA_AVAILABLE, get_torch_device
from ......utils.moe_router_replay import get_active_replay, maybe_replay_indices
from ......utils.seqlen_pos_transform_utils import prepare_fa_kwargs_from_position_ids, valid_seqlens_from_cu_seqlens
from ......utils.tensor_utils import unflatten
from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.training_module_mixin import (
    TrainingModuleMixin,
    packed_post_forward,
    packed_pre_forward,
    post_forward,
    pre_forward,
)
from ....utils.conversation import ConversationItem
from ...base.llm_packing import item_token_len, pack_llm_conversations_for_forward, scatter_llm_hidden_states
from ...base.packing import PACKED_HIDDEN, ensure_packed_batch_dim, masked_scatter_embeds
from ...base.sp_shard import (
    gather_sp_sharded_groups,
    modality_groups,
    pack_sp_sharded_conversations_for_forward,
    sp_valid_in_window,
    split_sp_sharded_tensor,
)
from ...module_modeling_base import PretrainedOmniModule
from ..checkpoint_tensor_converter import (
    QUANT_BLOCK_SIZE,
    SCALE_DTYPE,
    SCALE_FMT,
    quantized_storage_dtype,
    validate_deepinfer_gemm_ops,
)
from .configuration import DeepseekV41LlmConfig


_SHARED_EXPERT_STREAMS: dict[int, Any] = {}


def _get_shared_expert_stream(device: torch.device):
    idx = device.index if device.index is not None else 0
    stream = _SHARED_EXPERT_STREAMS.get(idx)
    if stream is None:
        stream = get_torch_device().Stream(device=device)
        _SHARED_EXPERT_STREAMS[idx] = stream
    return stream


# ---------------------------------------------------------------------------
# DeepSeek-V4 reuse surface & module-level op resolution
# ---------------------------------------------------------------------------


class DeepseekV4RMSNorm(_generated.DeepseekV4RMSNorm):
    """RMS norm with VeOmni's ``rms_norm``/``deepseek_v4`` op dispatch."""

    fuse_fp8_quant: bool = False

    def __init__(self, hidden_size: int, eps: float = 1e-6, config: Any = None) -> None:
        super().__init__(hidden_size, eps=eps)
        if config is not None:
            self.veomni_rms_norm = VeomniOp(
                "rms_norm",
                "deepseek_v4",
                config.ops_config.rms_norm_implementation,
            )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.veomni_rms_norm(
            hidden_states,
            self.weight,
            eps=self.variance_epsilon,
            fuse_fp8_quant=self.fuse_fp8_quant,
        )


class DeepseekV4UnweightedRMSNorm(_generated.DeepseekV4UnweightedRMSNorm):
    """The mHC input norm -- RMS without a learned weight, respecting module-level ``config.ops_config``."""

    def __init__(self, eps: float = 1e-6, config: Any = None) -> None:
        super().__init__(eps=eps)
        if config is not None:
            self.veomni_unweighted_rms_norm = VeomniOp(
                "rms_norm",
                "unweighted",
                config.ops_config.rms_norm_implementation,
            )


DeepseekV4GroupedLinear = _generated.DeepseekV4GroupedLinear
DeepseekV4Experts = _generated.DeepseekV4Experts
DeepseekV4MLP = _generated.DeepseekV4MLP


# ---------------------------------------------------------------------------
# Storage rounding hooks (``kv_round``)
# ---------------------------------------------------------------------------

WINDOW_KV_FP8_BLOCK = 32
COMPRESS_KV_FP4_GROUP = 16
INDEX_FP4_GROUP = 32


def _default_kv_round_op(variant: str) -> VeomniOp:
    return VeomniOp("kv_round", variant)


def _resolve_kv_round_handle(op: VeomniOp | None, variant: str, *, training: bool) -> VeomniOp | None:
    if training:
        if op is None or op.impl == "none":
            return None
        return op
    if op is None or op.impl == "none":
        return _default_kv_round_op(variant)
    return op


def round_window_kv(
    kv: torch.Tensor,
    *,
    training: bool,
    inplace: bool = False,
    out: torch.Tensor | None = None,
    op: VeomniOp | None = None,
) -> torch.Tensor:
    """Official window-KV storage: FP8, 32-wide, whole vector including RoPE."""
    del inplace
    handle = None if kv.numel() == 0 else _resolve_kv_round_handle(op, "standard", training=training)
    if handle is None:
        if out is not None:
            out.copy_(kv)
            return out
        return kv
    res = handle(kv, block_size=WINDOW_KV_FP8_BLOCK)
    if out is not None:
        out.copy_(res)
        return out
    return res


def round_compress_kv(
    kv: torch.Tensor,
    compress_kv_dtype: str = "fp4",
    *,
    training: bool,
    inplace: bool = False,
    op_fp4: VeomniOp | None = None,
    op_fp8: VeomniOp | None = None,
) -> torch.Tensor:
    """Compressed-KV storage rounding keyed on ``compress_kv_dtype`` (``'fp4'`` or ``'fp8'``)."""
    del inplace
    if kv.numel() == 0:
        return kv
    if compress_kv_dtype == "fp4":
        handle = _resolve_kv_round_handle(op_fp4, "fp4", training=training)
        return kv if handle is None else handle(kv, block_size=COMPRESS_KV_FP4_GROUP, scale_fmt="e4m3")
    if compress_kv_dtype == "fp8":
        handle = _resolve_kv_round_handle(op_fp8, "standard", training=training)
        return kv if handle is None else handle(kv, block_size=WINDOW_KV_FP8_BLOCK)
    raise ValueError(f"Unsupported compress_kv_dtype={compress_kv_dtype!r}; expected 'fp4' or 'fp8'.")


def round_index_act(
    x: torch.Tensor,
    *,
    training: bool,
    inplace: bool = False,
    op: VeomniOp | None = None,
) -> torch.Tensor:
    """Official indexer Q/K storage: FP4, 32-wide groups, E8M0 scales."""
    del inplace
    if x.numel() == 0:
        return x
    handle = _resolve_kv_round_handle(op, "fp4", training=training)
    return x if handle is None else handle(x, block_size=INDEX_FP4_GROUP, scale_fmt="ue8m0")


# ---------------------------------------------------------------------------
# Pre-quantized storage helpers & training linear factories
# ---------------------------------------------------------------------------


def is_quantized(weight: torch.Tensor) -> bool:
    """Whether ``weight`` holds pre-quantized FP8 or packed FP4 storage."""
    return weight.dtype in (torch.float8_e4m3fn, torch.float4_e2m1fn_x2, torch.int8)


def linear_quant_dtype(config) -> torch.dtype | None:
    """The storage dtype for a dense projection, or ``None`` for an ordinary layer."""
    return quantized_storage_dtype(config)


def expert_quant_dtype(config) -> torch.dtype | None:
    """The storage dtype for the stacked routed experts, or ``None``."""
    if linear_quant_dtype(config) is None:
        return None
    expert_dtype = getattr(config, "expert_dtype", "fp8")
    if expert_dtype != "fp4":
        raise ValueError(
            f"This checkpoint stores its routed experts as {expert_dtype!r}. Only fp4 is handled "
            "here: V4.1-Flash is an fp4-expert release, and an fp8 stack would carry a different "
            "scale layout that the fp4 path would misread rather than reject."
        )
    return torch.float4_e2m1fn_x2


def _raise_prequantized_forward_error(module_name: str, op_name: str, op_impl: str) -> None:
    raise ValueError(
        f"{module_name} holds pre-quantized weights (`weight_scale` / packed FP4) and cannot execute under "
        f"{op_name}={op_impl!r}. Set {op_name}='deepinfer' for pre-quantized inference, or clear "
        "`weight_quantization` so the checkpoint converter dequantizes weights to bf16 on load for training."
    )


def dispatch_linear(op: VeomniOp, linear: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Dispatch a projection through ``op``."""
    return op(linear, x)


def quantized_linear_pair(
    x: torch.Tensor,
    linear_a: nn.Module,
    linear_b: nn.Module,
    *,
    op_a: VeomniOp | None = None,
    op_b: VeomniOp | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run two projections sharing input ``x`` via the ``linear`` family's paired dispatcher."""
    return paired_linear(x, linear_a, linear_b, op_a=op_a, op_b=op_b)


class QuantizedWeightMixin:
    """Gives an ``nn.Linear`` subclass the option of a pre-quantized FP8 weight and scale."""

    def _replace_weight_with_quantized(self, quant_dtype: torch.dtype) -> None:
        out_features, in_features = self.weight.shape
        blocks = lambda size: (size + QUANT_BLOCK_SIZE - 1) // QUANT_BLOCK_SIZE  # noqa: E731
        device = self.weight.device

        if quant_dtype == torch.float8_e4m3fn:
            weight = torch.empty(out_features, in_features, dtype=quant_dtype, device=device)
            scale_shape = (blocks(out_features), blocks(in_features))
        else:
            raise ValueError(
                f"{quant_dtype} is not a quantized storage dtype for a linear weight. The released "
                "checkpoint quantizes dense projections to fp8 and only the stacked routed experts to "
                "fp4, and a stack is not an nn.Linear."
            )

        self.weight = nn.Parameter(weight, requires_grad=False)
        self.weight_scale = nn.Parameter(
            torch.empty(*scale_shape, dtype=SCALE_DTYPE, device=device),
            requires_grad=False,
        )

    @property
    def is_quantized(self) -> bool:
        return getattr(self, "weight_scale", None) is not None


class DeepseekV41Linear(nn.Linear, QuantizedWeightMixin):
    """``nn.Linear`` holding optional pre-quantized FP8 weight + ``weight_scale`` storage."""

    _veomni_plain_linear = True
    _veomni_self_dispatched = True

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        quant_dtype: torch.dtype | None = None,
        config: Any = None,
        *,
        site: str | None = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.veomni_linear = VeomniOp(
            "linear",
            "standard",
            config.ops_config.linear_implementation if config is not None else None,
            site=site,
        )
        if quant_dtype is not None:
            self._replace_weight_with_quantized(quant_dtype)

    def _eager_forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.Linear.forward(self, x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.veomni_linear(self, x)


class DeepseekV41GroupedLinear(DeepseekV4GroupedLinear, QuantizedWeightMixin):
    """Grouped linear holding optional pre-quantized FP8 weight + ``weight_scale`` storage."""

    _veomni_plain_linear = True
    _veomni_self_dispatched = True

    def __init__(
        self,
        in_features_per_group: int,
        out_features: int,
        n_groups: int,
        bias: bool = False,
        quant_dtype: torch.dtype | None = None,
        config: Any = None,
        *,
        site: str | None = None,
    ) -> None:
        super().__init__(in_features_per_group, out_features, n_groups=n_groups, bias=bias)
        self.veomni_linear = VeomniOp(
            "linear",
            "grouped",
            config.ops_config.linear_implementation if config is not None else None,
            site=site,
        )
        if quant_dtype is None:
            return
        out_per_group = out_features // n_groups
        if out_per_group % QUANT_BLOCK_SIZE:
            raise ValueError(
                f"A group's {out_per_group} output rows do not divide into {QUANT_BLOCK_SIZE}-row "
                "scale tiles, so this weight cannot be sliced per group."
            )
        self._replace_weight_with_quantized(quant_dtype)

    def _eager_forward(self, x: torch.Tensor) -> torch.Tensor:
        return DeepseekV4GroupedLinear.forward(self, x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.veomni_linear(self, x)


def make_linear(
    in_features: int,
    out_features: int,
    *,
    bias: bool = False,
    quant_dtype: torch.dtype | None = None,
    config: Any = None,
    site: str | None = None,
) -> nn.Linear:
    """Return a plain ``nn.Linear`` for training, or ``DeepseekV41Linear`` when holding pre-quantized FP8."""
    if quant_dtype is None:
        return nn.Linear(in_features, out_features, bias=bias)
    return DeepseekV41Linear(in_features, out_features, bias=bias, quant_dtype=quant_dtype, config=config, site=site)


def make_grouped_linear(
    in_features_per_group: int,
    out_features: int,
    *,
    n_groups: int,
    bias: bool = False,
    quant_dtype: torch.dtype | None = None,
    config: Any = None,
    site: str | None = None,
) -> DeepseekV4GroupedLinear:
    """Return a plain ``DeepseekV4GroupedLinear`` for training, or ``DeepseekV41GroupedLinear`` for FP8 storage."""
    if quant_dtype is None:
        return DeepseekV4GroupedLinear(in_features_per_group, out_features, n_groups=n_groups, bias=bias)
    return DeepseekV41GroupedLinear(
        in_features_per_group,
        out_features,
        n_groups=n_groups,
        bias=bias,
        quant_dtype=quant_dtype,
        config=config,
        site=site,
    )


class DeepseekV41SharedExpert(DeepseekV4MLP):
    """Shared expert MLP dispatched through ``VeomniOp("gated_mlp", "standard", ...)``."""

    def __init__(self, config, quant_dtype: torch.dtype | None = None, *, layer_idx: int = 0) -> None:
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = make_linear(
            self.hidden_size, self.intermediate_size, bias=config.mlp_bias, quant_dtype=quant_dtype, config=config
        )
        self.up_proj = make_linear(
            self.hidden_size, self.intermediate_size, bias=config.mlp_bias, quant_dtype=quant_dtype, config=config
        )
        self.down_proj = make_linear(
            self.intermediate_size, self.hidden_size, bias=config.mlp_bias, quant_dtype=quant_dtype, config=config
        )
        self.act_fn = ACT2FN[config.hidden_act]
        self.limit = config.swiglu_limit
        self.veomni_gated_mlp = VeomniOp(
            "gated_mlp",
            "standard",
            config.ops_config.gated_mlp_implementation,
            site=f"layers.{layer_idx}.mlp",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.veomni_gated_mlp(
            self,
            x,
            swiglu_limit=self.limit,
            activation=self.config.hidden_act,
        )


class DeepseekV41QuantizedExperts(DeepseekV4Experts):
    """Routed experts dispatched through ``VeomniOp("moe_experts", "standard", ...)``."""

    def __init__(self, config, quant_dtype: torch.dtype | None = None, *, layer_idx: int = 0) -> None:
        nn.Module.__init__(self)
        self.layer_idx = layer_idx
        self.num_experts = config.num_local_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]
        self.activation = config.hidden_act
        self.limit = config.swiglu_limit
        self.assume_distinct_experts = False
        self.expert_dtype = getattr(config, "expert_dtype", "fp8")
        self.veomni_moe = VeomniOp(
            "moe_experts",
            "standard",
            config.ops_config.moe_implementation,
            site=f"layers.{layer_idx}.experts",
        )
        self.experts_are_quantized = quant_dtype is not None
        if not self.experts_are_quantized:
            return
        if self.hidden_dim % QUANT_BLOCK_SIZE or self.intermediate_dim % QUANT_BLOCK_SIZE:
            raise ValueError(
                f"Expert dimensions {self.hidden_dim} and {self.intermediate_dim} must be whole "
                f"numbers of {QUANT_BLOCK_SIZE}-wide scale blocks."
            )

        device = self.gate_up_proj.device
        self.gate_up_proj = self._packed(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim, device=device)
        self.gate_up_proj_scale = self._scale(
            self.num_experts, 2 * self.intermediate_dim, self.hidden_dim, device=device
        )
        self.down_proj = self._packed(self.num_experts, self.hidden_dim, self.intermediate_dim, device=device)
        self.down_proj_scale = self._scale(self.num_experts, self.hidden_dim, self.intermediate_dim, device=device)

    @staticmethod
    def _packed(experts: int, out_features: int, in_features: int, device) -> nn.Parameter:
        return nn.Parameter(
            torch.empty(experts, out_features, in_features // 2, dtype=torch.int8, device=device),
            requires_grad=False,
        )

    @staticmethod
    def _scale(experts: int, out_features: int, in_features: int, device) -> nn.Parameter:
        return nn.Parameter(
            torch.empty(
                experts,
                out_features,
                in_features // QUANT_BLOCK_SIZE,
                dtype=SCALE_DTYPE,
                device=device,
            ),
            requires_grad=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if self.experts_are_quantized and self.veomni_moe.impl != "deepinfer":
            _raise_prequantized_forward_error(
                "DeepseekV41QuantizedExperts", "moe_implementation", self.veomni_moe.impl
            )
        unused = self.gate_up_proj.new_empty(0)
        routing_weights = top_k_weights if self.veomni_moe.impl == "eager" else top_k_weights.to(hidden_states.dtype)
        scale_kwargs: dict[str, Any] = {}
        gate_up_scale = getattr(self, "gate_up_proj_scale", None)
        down_scale = getattr(self, "down_proj_scale", None)
        if gate_up_scale is not None or down_scale is not None:
            scale_kwargs["fc1_1_2_scale"] = gate_up_scale
            scale_kwargs["fc2_scale"] = down_scale
        return self.veomni_moe(
            hidden_states,
            routing_weights,
            top_k_index,
            unused,
            unused,
            self.down_proj,
            self.gate_up_proj,
            num_experts=self.num_experts,
            activation=self.activation,
            swiglu_limit=self.limit,
            assume_distinct_experts=self.assume_distinct_experts,
            dtype=self.expert_dtype,
            **scale_kwargs,
        )


# ---------------------------------------------------------------------------
# Context-parallel SequenceShard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SequenceShard:
    """Rows ``[start, end)`` of a row of ``full_len`` tokens, ``valid_len`` of them real."""

    group: dist.ProcessGroup
    rank: int
    size: int
    position_ids: torch.Tensor
    valid_len: int

    def __post_init__(self) -> None:
        full_len = self.position_ids.shape[1]
        if full_len % self.size:
            raise ValueError(f"a {full_len}-token row does not split into {self.size} equal shards; pad it first")
        if not 0 < self.valid_len <= full_len:
            raise ValueError(f"valid_len={self.valid_len} is outside the {full_len}-token row")

    @property
    def full_len(self) -> int:
        return int(self.position_ids.shape[1])

    @property
    def local_len(self) -> int:
        return self.full_len // self.size

    @property
    def start(self) -> int:
        return self.rank * self.local_len

    @property
    def end(self) -> int:
        return self.start + self.local_len

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        return gather_outputs(x, gather_dim=1, group=self.group)

    def gather_kv(self, kv: torch.Tensor) -> torch.Tensor:
        return all_gather_kv(kv.unsqueeze(1), self.group).squeeze(1)

    def local_rows(self, x: torch.Tensor) -> torch.Tensor:
        return x.narrow(1, self.start, self.local_len)

    def valid_rows(self, device: torch.device) -> torch.Tensor:
        return torch.arange(self.start, self.end, device=device) < self.valid_len


# ---------------------------------------------------------------------------
# Pipelined Manifold-Constrained Hyper-Connections (mHC)
# ---------------------------------------------------------------------------

POST_MULTIPLIER = 2.0


class DeepseekV41HyperConnection(nn.Module):
    """One site's mHC coefficients: ``(pre, post, comb)`` from the stream itself."""

    def __init__(self, config: DeepseekV41LlmConfig) -> None:
        super().__init__()
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.input_norm = DeepseekV4UnweightedRMSNorm(eps=config.rms_norm_eps, config=config)
        mhc_impl = config.ops_config.mhc_implementation
        self.veomni_mhc_pre = VeomniOp("mhc", "pre", mhc_impl)
        self.veomni_mhc_post = VeomniOp("mhc", "post", mhc_impl)
        mix = (2 + self.hc_mult) * self.hc_mult
        self.fn = nn.Parameter(torch.empty(mix, self.hc_mult * config.hidden_size))
        self.base = nn.Parameter(torch.empty(mix))
        self.scale = nn.Parameter(torch.empty(3))
        self._initializer_range = config.initializer_range
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.fn, mean=0.0, std=self._initializer_range)
        nn.init.zeros_(self.base)
        nn.init.ones_(self.scale)

    def forward(
        self, hidden_streams: torch.Tensor, pre_mix: torch.Tensor | None = None
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        """``[B, S, hc, D]`` (and ``pre_mix[B, S, hc]``) -> ``pre``, ``post``, ``comb[B, S, hc, hc]`` (and ``collapsed``).

        ``collapsed`` is the staggered-mHC input of this site: the ``pre_mix``
        collapse of ``hidden_streams``, fused into the op when it supports it.
        """
        return self.veomni_mhc_pre(
            hidden_streams,
            self.fn,
            self.scale,
            self.base,
            float(self.input_norm.eps),
            self.hc_mult,
            self.hc_sinkhorn_iters,
            self.hc_eps,
            collapse=False,
            pre_mix=pre_mix,
        )


def mhc_collapse(
    hidden_streams: torch.Tensor,
    pre: torch.Tensor,
    *,
    op: VeomniOp | None = None,
) -> torch.Tensor:
    """Weight the ``hc_mult`` copies down into one sublayer input."""
    if op is None:
        op = VeomniOp("mhc", "collapse")
    return op(hidden_streams, pre)


def mhc_expand(
    output: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    *,
    op: VeomniOp | None = None,
) -> torch.Tensor:
    """Place a sublayer output back across the copies and mix the residual in."""
    if op is None:
        op = VeomniOp("mhc", "post")
    return op(output, residual, post, comb)


def require_fp32_pre_mix(pre_mix: torch.Tensor) -> None:
    """Refuse a ``pre`` that something outside the model narrowed."""
    if torch.finfo(pre_mix.dtype).bits < 32:
        raise RuntimeError(
            f"the hyper-connection pre mix reached a block as {pre_mix.dtype}, narrower than float32. Under FSDP2 mixed "
            "precision set `accelerator.fsdp_config.mixed_precision.cast_forward_inputs: false` for the "
            "DeepSeek-V4.1 llm."
        )


def identity_pre_mix(hidden_streams: torch.Tensor, hc_mult: int) -> torch.Tensor:
    pre_mix = hidden_streams.new_zeros(hidden_streams.shape[0], hidden_streams.shape[1], hc_mult, dtype=torch.float32)
    pre_mix[:, :, 0] = 1.0
    return pre_mix


def expand_to_streams(hidden_states: torch.Tensor, hc_mult: int) -> torch.Tensor:
    return hidden_states.unsqueeze(2).expand(-1, -1, hc_mult, -1).contiguous()


# ---------------------------------------------------------------------------
# Engram residual-stream connection
# ---------------------------------------------------------------------------


class DeepseekV41EngramConnection(nn.Module):
    """Write one engram layer's gathered rows into the mHC residual stream."""

    clamp_value: float = 1e-6

    def __init__(self, config: DeepseekV41LlmConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_hash_index = config.engram_layer_ids.index(layer_idx)
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.eps = config.rms_norm_eps

        n_hash_cols = (config.engram_max_ngram_size - 1) * config.engram_n_heads
        self.wkv = make_linear(
            n_hash_cols * config.engram_head_dim,
            config.hidden_size * (config.hc_mult + 1),
            bias=False,
            quant_dtype=linear_quant_dtype(config),
            config=config,
            site=f"layers.{layer_idx}.engram_wkv",
        )
        self.veomni_wkv = VeomniOp(
            "linear",
            "standard",
            config.ops_config.linear_implementation,
            site=f"layers.{layer_idx}.engram_wkv",
        )
        self.q_weight = nn.Parameter(torch.ones(config.hc_mult, config.hidden_size))
        self.k_weight = nn.Parameter(torch.ones(config.hc_mult, config.hidden_size))
        self.veomni_engram_gate = VeomniOp(
            "engram",
            "gate",
            config.ops_config.engram_implementation,
        )

    def forward(
        self,
        hidden_streams: torch.Tensor,
        ngram_embeds: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kv = dispatch_linear(self.veomni_wkv, self.wkv, ngram_embeds.flatten(-2))
        return self.veomni_engram_gate(
            hidden_streams,
            kv,
            self.q_weight,
            self.k_weight,
            self.eps,
            self.clamp_value,
            token_mask=token_mask,
        )


def engram_layer_order(config: DeepseekV41LlmConfig) -> list[int]:
    return list(config.engram_layer_ids)


# ---------------------------------------------------------------------------
# Hybrid sliding-window + compressed-KV attention & two-level DSA indexer
# ---------------------------------------------------------------------------


_RotaryTables = _generated.DeepseekV4RotaryTables


@dataclass
class SharedAttentionState:
    """What a source layer publishes for the layers that follow it."""

    compress_kv: torch.Tensor | None = None
    compress_ratio: int | None = None
    index_k: torch.Tensor | None = None
    topk_idxs: torch.Tensor | None = None
    candidates: torch.Tensor | None = None
    window_indices: torch.Tensor | None = None
    main_rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | _RotaryTables | None = None
    compress_rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | _RotaryTables | None = None
    decode_plan: CompressionPlan | None = None
    capture_slices: tuple[tuple[int, int], ...] | None = None


class DeepseekV41AttentionCache:
    """One layer's carried attention state between decode steps."""

    def __init__(
        self,
        sliding_window: int,
        compress_ratio: int = 0,
        window: torch.Tensor | None = None,
        compress_kv: torch.Tensor | None = None,
        index_k: torch.Tensor | None = None,
        pending: torch.Tensor | None = None,
    ) -> None:
        self.sliding_window = sliding_window
        self.compress_ratio = compress_ratio
        self._window_buf: torch.Tensor | None = None
        self._window_start: int = 0
        self._window_end: int = 0
        self._compress_kv_buf: torch.Tensor | None = None
        self._compress_len: int = 0
        self._index_k_buf: torch.Tensor | None = None
        self._index_len: int = 0
        self.pending: torch.Tensor | None = pending
        if window is not None:
            self.window = window
        if compress_kv is not None:
            self.compress_kv = compress_kv
        if index_k is not None:
            self.index_k = index_k

    @property
    def window(self) -> torch.Tensor | None:
        if self._window_buf is None:
            return None
        return self._window_buf[:, self._window_start : self._window_end]

    @window.setter
    def window(self, value: torch.Tensor | None) -> None:
        if value is None:
            self._window_buf = None
            self._window_start = 0
            self._window_end = 0
            return
        cur = value[:, -self.sliding_window :] if value.shape[1] > self.sliding_window else value
        n = int(cur.shape[1])
        cap = max(self.sliding_window * 2, self.sliding_window + 64)
        if (
            self._window_buf is None
            or self._window_buf.shape[0] != cur.shape[0]
            or self._window_buf.shape[1] < cap
            or self._window_buf.shape[2:] != cur.shape[2:]
            or self._window_buf.dtype != cur.dtype
            or self._window_buf.device != cur.device
        ):
            self._window_buf = cur.new_empty((cur.shape[0], cap, *cur.shape[2:]))
        if n > 0:
            self._window_buf[:, :n].copy_(cur)
        self._window_start = 0
        self._window_end = n

    @property
    def compress_kv(self) -> torch.Tensor | None:
        if self._compress_kv_buf is None:
            return None
        return self._compress_kv_buf[:, : self._compress_len]

    @compress_kv.setter
    def compress_kv(self, value: torch.Tensor | None) -> None:
        if value is None:
            self._compress_kv_buf = None
            self._compress_len = 0
            return
        n = int(value.shape[1])
        cap = max(64, n * 2)
        if (
            self._compress_kv_buf is None
            or self._compress_kv_buf.shape[0] != value.shape[0]
            or self._compress_kv_buf.shape[1] < n
            or self._compress_kv_buf.shape[2:] != value.shape[2:]
            or self._compress_kv_buf.dtype != value.dtype
            or self._compress_kv_buf.device != value.device
        ):
            self._compress_kv_buf = value.new_empty((value.shape[0], cap, *value.shape[2:]))
        if n > 0:
            self._compress_kv_buf[:, :n].copy_(value)
        self._compress_len = n

    @property
    def index_k(self) -> torch.Tensor | None:
        if self._index_k_buf is None:
            return None
        return self._index_k_buf[:, : self._index_len]

    @index_k.setter
    def index_k(self, value: torch.Tensor | None) -> None:
        if value is None:
            self._index_k_buf = None
            self._index_len = 0
            return
        n = int(value.shape[1])
        cap = max(64, n * 2)
        if (
            self._index_k_buf is None
            or self._index_k_buf.shape[0] != value.shape[0]
            or self._index_k_buf.shape[1] < n
            or self._index_k_buf.shape[2:] != value.shape[2:]
            or self._index_k_buf.dtype != value.dtype
            or self._index_k_buf.device != value.device
        ):
            self._index_k_buf = value.new_empty((value.shape[0], cap, *value.shape[2:]))
        if n > 0:
            self._index_k_buf[:, :n].copy_(value)
        self._index_len = n

    @property
    def window_len(self) -> int:
        return 0 if self._window_buf is None else (self._window_end - self._window_start)

    @property
    def compressed_len(self) -> int:
        return 0 if self._compress_kv_buf is None else self._compress_len

    def _ensure_window_room(self, n_new: int, sample: torch.Tensor) -> None:
        cur_len = self._window_end - self._window_start
        if self._window_buf is None:
            cap = max(self.sliding_window * 2, self.sliding_window + n_new + 64)
            self._window_buf = sample.new_empty((sample.shape[0], cap, *sample.shape[2:]))
            self._window_start = 0
            self._window_end = 0
            return
        if self._window_end + n_new <= self._window_buf.shape[1]:
            return
        if cur_len + n_new > self._window_buf.shape[1]:
            cap = max(self.sliding_window * 2, cur_len + n_new + 64)
            new_buf = sample.new_empty((sample.shape[0], cap, *sample.shape[2:]))
            if cur_len > 0:
                new_buf[:, :cur_len].copy_(self._window_buf[:, self._window_start : self._window_end])
            self._window_buf = new_buf
        elif cur_len > 0:
            tmp = self._window_buf[:, self._window_start : self._window_end].clone()
            self._window_buf[:, :cur_len].copy_(tmp)
        self._window_start = 0
        self._window_end = cur_len

    def append_window(self, kv: torch.Tensor) -> None:
        """Keep the newest ``sliding_window`` rows, oldest first."""
        n_new = int(kv.shape[1])
        if n_new == 0:
            if self._window_buf is None:
                self.window = kv
            return
        if n_new >= self.sliding_window:
            self.window = kv[:, -self.sliding_window :]
            return
        self._ensure_window_room(n_new, kv)
        assert self._window_buf is not None
        self._window_buf[:, self._window_end : self._window_end + n_new].copy_(kv)
        self._window_end += n_new
        if self._window_end - self._window_start > self.sliding_window:
            self._window_start = self._window_end - self.sliding_window

    def append_compress_kv(self, rows: torch.Tensor) -> None:
        """Append new compressed KV rows in place."""
        if self._compress_kv_buf is None:
            self.compress_kv = rows
            return
        n_new = int(rows.shape[1])
        if n_new == 0:
            return
        if self._compress_len + n_new > self._compress_kv_buf.shape[1]:
            new_cap = max(64, (self._compress_len + n_new) * 2)
            new_buf = rows.new_empty((rows.shape[0], new_cap, *rows.shape[2:]))
            if self._compress_len > 0:
                new_buf[:, : self._compress_len].copy_(self._compress_kv_buf[:, : self._compress_len])
            self._compress_kv_buf = new_buf
        self._compress_kv_buf[:, self._compress_len : self._compress_len + n_new].copy_(rows)
        self._compress_len += n_new

    def append_index_k(self, rows: torch.Tensor) -> None:
        """Append new index key rows in place."""
        if self._index_k_buf is None:
            self.index_k = rows
            return
        n_new = int(rows.shape[1])
        if n_new == 0:
            return
        if self._index_len + n_new > self._index_k_buf.shape[1]:
            new_cap = max(64, (self._index_len + n_new) * 2)
            new_buf = rows.new_empty((rows.shape[0], new_cap, *rows.shape[2:]))
            if self._index_len > 0:
                new_buf[:, : self._index_len].copy_(self._index_k_buf[:, : self._index_len])
            self._index_k_buf = new_buf
        self._index_k_buf[:, self._index_len : self._index_len + n_new].copy_(rows)
        self._index_len += n_new

    def snapshot(self) -> dict[str, torch.Tensor | int | None]:
        """Snapshot carried state so a rejected draft can roll this layer back."""
        return {
            "window": None if self.window is None else self.window.clone(),
            "compress_len": None if self._compress_kv_buf is None else self._compress_len,
            "index_len": None if self._index_k_buf is None else self._index_len,
            "pending": None if self.pending is None else self.pending.clone(),
        }

    def restore(self, snap: dict[str, torch.Tensor | int | None]) -> None:
        self.window = snap["window"]
        compress_len = snap["compress_len"]
        if compress_len is None or self._compress_kv_buf is None:
            self._compress_kv_buf = None
            self._compress_len = 0
        else:
            self._compress_len = int(compress_len)
        index_len = snap["index_len"]
        if index_len is None or self._index_k_buf is None:
            self._index_k_buf = None
            self._index_len = 0
        else:
            self._index_len = int(index_len)
        self.pending = snap["pending"]


@dataclass
class IndexerLossTerms:
    """One layer's contribution to the indexer objective."""

    kl: torch.Tensor
    uniform: torch.Tensor


def indexer_kl_terms(index_score: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-query ``KL(target || softmax(index_score))``, and its uniform reference."""
    scoreable = torch.isfinite(index_score)
    nothing_to_learn = ~scoreable.any(-1, keepdim=True) | (target.sum(-1, keepdim=True) <= 0)
    scores = torch.where(nothing_to_learn, 0.0, index_score.float())
    log_q = torch.log_softmax(scores, dim=-1)
    log_target = torch.log(target.clamp_min(torch.finfo(torch.float32).tiny))
    contributions = torch.where(target > 0, target * (log_target - log_q), 0.0)
    neg_entropy = (target * log_target).sum(-1)
    uniform_kl = torch.where(
        nothing_to_learn.squeeze(-1),
        0.0,
        torch.log(scoreable.sum(-1).clamp_min(1).to(torch.float32)) + neg_entropy,
    )
    return contributions.sum(-1), uniform_kl.detach()


def _host_cann_causal_runs(
    sequence_slices: Sequence[tuple[int, int]],
    ratio: int,
    query_start: int,
    query_end: int,
) -> tuple[tuple[int, int, int, int, int, int], ...]:
    """Precompute host-side ``(q0, q1, k0, vis_end, ratio, residual)`` runs with zero D2H sync."""
    runs: list[tuple[int, int, int, int, int, int]] = []
    k_offset = 0
    for begin, end in sequence_slices:
        length = end - begin
        groups = length // ratio
        ov_start = max(begin, query_start)
        ov_end = min(end, query_end)
        if ov_start < ov_end:
            q0 = ov_start - query_start
            q1 = ov_end - query_start
            pos_last = ov_end - 1 - begin
            vis_groups = min((pos_last + 1) // ratio, groups)
            vis_end = k_offset + vis_groups
            residual = (pos_last + 1) % ratio
            runs.append((q0, q1, k_offset, vis_end, ratio, residual))
        k_offset += groups
    return tuple(runs)


@dataclass
class CompressionPlan:
    """Which tokens form each compression group, and which groups a query sees."""

    ratio: int
    window_indices: torch.Tensor
    window_positions: torch.Tensor
    range_starts: torch.Tensor
    range_ends: torch.Tensor
    sequence_slices: tuple[tuple[int, int], ...] | None = None
    query_offset: int = 0
    # Packed-document [start, end) spans of the row for every plan; `sequence_slices` is only
    # populated for unit-stride position ids.
    slices: tuple[tuple[int, int], ...] = ()

    @property
    def compressed_len(self) -> int:
        return int(self.window_indices.shape[0])

    def visibility_mask(self, device: torch.device) -> torch.Tensor:
        groups = torch.arange(self.compressed_len, device=device)
        return (groups >= self.range_starts.unsqueeze(-1)) & (groups < self.range_ends.unsqueeze(-1))

    def narrow_queries(self, start: int, end: int) -> CompressionPlan:
        # The range tensors are local to this view, but document boundaries are global.
        start, end, _ = slice(start, end).indices(self.range_starts.shape[0])
        offset = self.query_offset + start
        rs = self.range_starts[start:end]
        if self.sequence_slices is not None:
            rs._cann_causal_runs = _host_cann_causal_runs(
                self.sequence_slices, self.ratio, offset, self.query_offset + end
            )
        return CompressionPlan(
            ratio=self.ratio,
            window_indices=self.window_indices,
            window_positions=self.window_positions,
            range_starts=rs,
            range_ends=self.range_ends[start:end],
            sequence_slices=self.sequence_slices,
            query_offset=offset,
            slices=self.slices,
        )


def sequence_slices_from_positions(position_ids: torch.Tensor) -> tuple[tuple[int, int], ...]:
    """Recover the packed samples' ``[start, end)`` spans from their positions."""
    if position_ids.ndim != 2:
        raise ValueError(f"expected [batch, seq_len] position ids, got {position_ids.ndim} dims")
    seq_len = position_ids.shape[1]
    cached_slices = getattr(position_ids, "_sequence_slices", None)
    if cached_slices is not None and cached_slices and cached_slices[-1][1] == seq_len:
        return cached_slices
    starts = (position_ids[0] == 0).nonzero(as_tuple=True)[0].tolist()
    if not starts or starts[0] != 0:
        raise ValueError(
            "position ids must start a sample at index 0; got a row whose first position is "
            f"{int(position_ids[0, 0])}. Decode-time offsets are not a training input."
        )
    ends = starts[1:] + [seq_len]
    return tuple(zip(starts, ends))


def trailing_partial_group(
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    ratio: int,
    sequence_slices: Sequence[tuple[int, int]] | None = None,
) -> torch.Tensor | None:
    if ratio <= 1:
        return None
    slices = sequence_slices_from_positions(position_ids) if sequence_slices is None else sequence_slices
    if not slices:
        return None
    start, end = slices[-1]
    remainder = (end - start) % ratio
    return hidden_states[:, end - remainder : end] if remainder else None


def build_compression_plans(
    config: DeepseekV41LlmConfig,
    position_ids: torch.Tensor,
    sequence_slices: Sequence[tuple[int, int]] | None = None,
) -> dict[int, CompressionPlan]:
    """One plan per distinct non-zero ``compress_ratio``, for this forward."""
    if position_ids.ndim != 2:
        raise ValueError(
            f"DeepSeek-V4.1 compression needs [batch, seq_len] position ids, got {position_ids.ndim} dims"
        )
    batch_size, seq_len = position_ids.shape
    if batch_size > 1 and not bool((position_ids == position_ids[:1]).all()):
        raise ValueError(
            "DeepSeek-V4.1 compression requires every batch row to share one position layout; "
            "pack the samples into a single row instead of batching rows with different positions"
        )
    if sequence_slices is None:
        sequence_slices = ((0, seq_len),)

    device = position_ids.device
    positions = position_ids[0]
    slice_begins = torch.tensor([begin for begin, _ in sequence_slices], device=device, dtype=torch.long)
    slice_lengths = torch.tensor([end - begin for begin, end in sequence_slices], device=device, dtype=torch.long)
    unit_stride = bool(getattr(position_ids, "_unit_stride_slices", False))
    seq_slices_tuple = tuple((int(b), int(e)) for b, e in sequence_slices) if unit_stride else None
    if (
        seq_slices_tuple is not None
        and getattr(position_ids, "_sequence_slices", seq_slices_tuple) != seq_slices_tuple
    ):
        seq_slices_tuple = None
    plans: dict[int, CompressionPlan] = {}
    for ratio in sorted({r for r in config.compress_ratios if r > 0}):
        group_counts = slice_lengths // ratio
        compressed_offsets = torch.cumsum(group_counts, dim=0) - group_counts
        total_groups = int(sum((end - begin) // ratio for begin, end in sequence_slices))
        if total_groups > 0:
            group_slice_begins = torch.repeat_interleave(slice_begins, group_counts, output_size=total_groups)
            group_compressed_offsets = torch.repeat_interleave(
                compressed_offsets, group_counts, output_size=total_groups
            )
            group_idx_in_slice = torch.arange(total_groups, device=device, dtype=torch.long) - group_compressed_offsets
            window_starts = group_slice_begins + group_idx_in_slice * ratio
        else:
            window_starts = torch.empty(0, device=device, dtype=torch.long)
        offsets = torch.arange(ratio, device=device, dtype=torch.long)
        window_indices = window_starts[:, None] + offsets[None, :]

        if seq_len > 0:
            range_starts = torch.repeat_interleave(
                compressed_offsets.to(torch.int32), slice_lengths, output_size=seq_len
            )
            max_groups = torch.repeat_interleave(group_counts.to(torch.int32), slice_lengths, output_size=seq_len)
            visible = torch.minimum(((positions + 1) // ratio).to(torch.int32), max_groups)
            range_ends = range_starts + visible
        else:
            range_starts = torch.empty(0, device=device, dtype=torch.int32)
            range_ends = torch.empty(0, device=device, dtype=torch.int32)

        if seq_len > 0 and seq_slices_tuple is not None:
            range_starts._cann_causal_runs = _host_cann_causal_runs(seq_slices_tuple, ratio, 0, seq_len)

        plans[ratio] = CompressionPlan(
            ratio=ratio,
            window_indices=window_indices,
            window_positions=positions[window_starts] if window_starts.numel() else window_starts,
            range_starts=range_starts,
            range_ends=range_ends,
            sequence_slices=seq_slices_tuple,
            slices=tuple(sequence_slices),
        )
    return plans


def rotate_half_interleaved(x: torch.Tensor) -> torch.Tensor:
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((-odd, even), dim=-1).flatten(-2)


def apply_interleaved_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    inplace: bool = False,
    conjugate: bool = False,
    op: VeomniOp | None = None,
) -> torch.Tensor:
    """Rotate the trailing ``2 * cos.shape[-1]`` channels of ``x``, leaving NoPE alone."""
    if op is not None and x.ndim in (3, 4):
        if x.ndim == 4:
            c = cos.squeeze(-2) if cos.ndim == 4 else cos
            s = sin.squeeze(-2) if sin.ndim == 4 else sin
            return op(x, c, s, unsqueeze_dim=2, inplace=inplace, conjugate=conjugate)
        c = cos.unsqueeze(0).expand(x.shape[0], -1, -1) if cos.ndim == 2 else cos
        s = sin.unsqueeze(0).expand(x.shape[0], -1, -1) if sin.ndim == 2 else sin
        return op(x.unsqueeze(1), c, s, unsqueeze_dim=1, inplace=inplace, conjugate=conjugate).squeeze(1)

    cos_r = cos.repeat_interleave(2, dim=-1)
    sin_r = (-sin if conjugate else sin).repeat_interleave(2, dim=-1)
    rope_dim = cos_r.shape[-1]
    nope, rope = x[..., :-rope_dim], x[..., -rope_dim:]
    rotated = (rope.float() * cos_r + rotate_half_interleaved(rope).float() * sin_r).to(x.dtype)
    return torch.cat([nope, rotated], dim=-1)


class DeepseekV41RotaryEmbedding(nn.Module):
    """The two rotary schedules V4.1 uses, selected per layer by compress ratio."""

    def __init__(self, config: DeepseekV41LlmConfig) -> None:
        super().__init__()
        scaling = config.rope_scaling or {}
        self.register_buffer(
            "main_inv_freq",
            self._inv_freq(config.qk_rope_head_dim, config.rope_theta),
            persistent=False,
        )
        self.register_buffer(
            "compress_inv_freq",
            self._inv_freq(
                config.qk_rope_head_dim,
                config.compress_rope_theta,
                original_seq_len=int(scaling.get("original_max_position_embeddings", 0)),
                factor=float(scaling.get("factor", 1.0)),
                beta_fast=float(scaling.get("beta_fast", 32.0)),
                beta_slow=float(scaling.get("beta_slow", 1.0)),
            ),
            persistent=False,
        )

    @staticmethod
    def _inv_freq(
        dim: int,
        base: float,
        original_seq_len: int = 0,
        factor: float = 1.0,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
    ) -> torch.Tensor:
        freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        if original_seq_len <= 0:
            return freqs

        def corrected_dim(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        return freqs / factor * (1 - smooth) + freqs * smooth

    def forward(self, positions: torch.Tensor, compressed: bool) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.compress_inv_freq if compressed else self.main_inv_freq
        freqs = positions.float().unsqueeze(-1) * inv_freq
        return freqs.cos(), freqs.sin()


class DeepseekV41Compressor(nn.Module):
    """Pool ``compress_ratio`` consecutive tokens into one KV latent."""

    def __init__(self, config: DeepseekV41LlmConfig, layer_idx: int) -> None:
        super().__init__()
        self.compress_ratio = config.compress_ratios[layer_idx]
        if self.compress_ratio < 1:
            raise ValueError(f"Layer {layer_idx} has compress_ratio {self.compress_ratio} and cannot compress")
        self.head_dim = config.head_dim
        self.norm = DeepseekV4RMSNorm(config.head_dim, eps=config.rms_norm_eps, config=config)
        self.wkv = nn.Linear(config.hidden_size, config.head_dim, bias=False)
        self.wgate = nn.Linear(config.hidden_size, config.head_dim, bias=False) if self.compress_ratio > 1 else None
        self.veomni_compressor = VeomniOp("compressor", "deepseek_v41", config.ops_config.compressor_implementation)

    def forward(
        self,
        hidden_states: torch.Tensor,
        plan: CompressionPlan,
        shard: SequenceShard | None = None,
    ) -> torch.Tensor:
        if plan.ratio != self.compress_ratio:
            raise ValueError(
                f"Compression plan is for ratio {plan.ratio}, this layer compresses by {self.compress_ratio}"
            )
        if plan.compressed_len == 0:
            return hidden_states.new_zeros((hidden_states.shape[0], 0, self.head_dim))

        if self.wgate is None:
            if shard is None:
                return self.norm(self.wkv(hidden_states[:, plan.window_indices[:, 0]]))
            return self.norm(shard.gather(self.wkv(hidden_states))[:, plan.window_indices[:, 0]])

        pooled = self.veomni_compressor(
            hidden_states, self.wkv.weight, self.wgate.weight, plan.window_indices, plan.slices, shard=shard
        )
        return self.norm(pooled)


@torch.no_grad()
def dense_sparse_mqa_target(
    q: torch.Tensor,
    kv: torch.Tensor,
    topk_idxs: torch.Tensor,
    lse: torch.Tensor,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Pure PyTorch sparse-MQA teacher target matching ``sparse_mqa_target_fwd`` (detached)."""
    if sm_scale is None:
        sm_scale = q.shape[-1] ** -0.5
    batch, kv_len, dim = kv.shape
    seq_len = q.shape[1]
    if seq_len == 0 or kv_len == 0 or topk_idxs.shape[-1] == 0:
        return q.new_zeros((batch, seq_len, topk_idxs.shape[-1]), dtype=torch.float32)
    batch_offsets = torch.arange(batch, device=kv.device).view(-1, 1, 1) * kv_len
    flat_kv = kv.reshape(batch * kv_len, dim)
    chunks: list[torch.Tensor] = []
    for begin in range(0, seq_len, SPARSE_QUERY_CHUNK):
        rows = slice(begin, min(begin + SPARSE_QUERY_CHUNK, seq_len))
        idx = topk_idxs[:, rows]
        valid = (idx >= 0) & (idx < kv_len)
        safe = idx.clamp(0, max(kv_len - 1, 0)).long()
        flat_idx = safe + batch_offsets
        gathered = flat_kv.index_select(0, flat_idx.flatten()).reshape(*idx.shape, dim)
        scores = torch.einsum("bmhd,bmkd->bmhk", q[:, rows].float(), gathered.float()) * sm_scale
        log_mass = scores * math.log2(math.e) - lse[:, rows].float().unsqueeze(-1)
        chunks.append(log_mass.masked_fill(~valid.unsqueeze(2), -torch.inf).exp2().sum(dim=2))
    return torch.cat(chunks, dim=1)


class DeepseekV41Indexer(nn.Module):
    """Pick the ``index_topk`` most promising compressed entries for each query."""

    def __init__(self, config: DeepseekV41LlmConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.owns_keys = layer_idx in config.kv_source_layer_ids
        self.is_candidate_source = layer_idx == config.candidate_source_layer_id
        self.uses_candidates = 0 <= config.candidate_source_layer_id < layer_idx
        self.candidate_topk_blocks = config.candidate_topk_blocks
        self.candidate_block_size = config.candidate_block_size
        self.index_topk = config.index_topk
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.softmax_scale = self.head_dim**-0.5

        self.wq_b = make_linear(
            config.q_lora_rank,
            config.index_n_heads * config.index_head_dim,
            bias=False,
            quant_dtype=linear_quant_dtype(config),
            config=config,
            site=f"layers.{layer_idx}.indexer_q_b_proj",
        )
        self.veomni_wq_b = VeomniOp(
            "linear",
            "standard",
            config.ops_config.linear_implementation,
            site=f"layers.{layer_idx}.indexer_q_b_proj",
        )
        self.weights_proj = nn.Linear(config.hidden_size, config.index_n_heads, bias=False)
        if self.owns_keys:
            self.wk = nn.Linear(config.head_dim, config.index_head_dim, bias=False)
            self.k_norm = DeepseekV4RMSNorm(config.index_head_dim, eps=config.rms_norm_eps, config=config)
        self.veomni_kv_round_fp4 = VeomniOp(
            "kv_round",
            "fp4",
            config.ops_config.kv_round_implementation,
            site=f"layers.{layer_idx}.indexer",
        )
        self.veomni_rope = VeomniOp(
            "rope",
            "deepseek_v4",
            config.ops_config.rotary_pos_emb_implementation,
        )
        self.veomni_dsa_indexer = VeomniOp(
            "dsa_indexer",
            "deepseek_v41",
            config.ops_config.dsa_indexer_implementation,
            site=f"layers.{layer_idx}.indexer",
        )

    def build_keys(
        self,
        latent: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        latent = latent.detach()
        keys = self.k_norm(self.wk(latent))
        keys = apply_interleaved_rope(keys, cos, sin, op=self.veomni_rope)
        return round_index_act(
            keys,
            training=self.training,
            op=self.veomni_kv_round_fp4,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_residual: torch.Tensor,
        index_k: torch.Tensor,
        plan: CompressionPlan,
        shared: SharedAttentionState,
        cos: torch.Tensor,
        sin: torch.Tensor,
        return_scores: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden_states = hidden_states.detach()
        q_residual = q_residual.detach()

        with torch.set_grad_enabled(return_scores and torch.is_grad_enabled()):
            query = dispatch_linear(self.veomni_wq_b, self.wq_b, q_residual).unflatten(
                -1, (self.n_heads, self.head_dim)
            )
            query = apply_interleaved_rope(query, cos.unsqueeze(-2), sin.unsqueeze(-2), op=self.veomni_rope)
            query = round_index_act(
                query,
                training=self.training,
                op=self.veomni_kv_round_fp4,
            )
            weights = self.weights_proj(hidden_states) * (self.softmax_scale * self.n_heads**-0.5)

        if self.uses_candidates and shared.candidates is None:
            raise RuntimeError(
                f"Layer {self.layer_idx} indexes inside the candidate blocks but none were published; "
                "candidate_source_layer_id must name a layer in index_source_layer_ids"
            )
        topk_idxs, student, emitted = self.veomni_dsa_indexer(
            query,
            index_k,
            weights,
            plan.range_starts,
            plan.range_ends,
            self.index_topk,
            return_scores=return_scores,
            candidate_block_size=self.candidate_block_size,
            candidate_topk_blocks=self.candidate_topk_blocks,
            is_candidate_source=self.is_candidate_source,
            candidates=shared.candidates if self.uses_candidates else None,
        )
        if self.is_candidate_source and emitted is not None:
            shared.candidates = emitted
        return topk_idxs, student


class DeepseekV41Attention(nn.Module):
    """One layer's attention over the sliding window plus the compressed history."""

    def __init__(self, config: DeepseekV41LlmConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.config = config
        self.n_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.n_groups = config.o_groups
        self.o_lora_rank = config.o_lora_rank
        self.sliding_window = config.sliding_window
        self.compress_ratio = config.compress_ratios[layer_idx]
        self.softmax_scale = config.head_dim**-0.5

        self.is_kv_source = layer_idx in config.kv_source_layer_ids
        self.is_index_source = layer_idx in config.index_source_layer_ids

        self.attn_sink = nn.Parameter(torch.zeros(self.n_heads))
        quant_dtype = linear_quant_dtype(config)
        linear_impl = config.ops_config.linear_implementation

        self.wq_a = make_linear(
            config.hidden_size,
            config.q_lora_rank,
            bias=False,
            quant_dtype=quant_dtype,
            config=config,
            site=f"layers.{layer_idx}.q_a_proj",
        )
        self.veomni_wq_a = VeomniOp("linear", "standard", linear_impl, site=f"layers.{layer_idx}.q_a_proj")
        self.q_norm = DeepseekV4RMSNorm(config.q_lora_rank, eps=config.rms_norm_eps, config=config)
        self.q_norm.fuse_fp8_quant = quant_dtype is not None

        self.wq_b = make_linear(
            config.q_lora_rank,
            self.n_heads * config.head_dim,
            bias=False,
            quant_dtype=quant_dtype,
            config=config,
            site=f"layers.{layer_idx}.q_b_proj",
        )
        self.veomni_wq_b = VeomniOp("linear", "standard", linear_impl, site=f"layers.{layer_idx}.q_b_proj")

        self.wkv = make_linear(
            config.hidden_size,
            config.head_dim,
            bias=False,
            quant_dtype=quant_dtype,
            config=config,
            site=f"layers.{layer_idx}.kv_proj",
        )
        self.veomni_wkv = VeomniOp("linear", "standard", linear_impl, site=f"layers.{layer_idx}.kv_proj")
        self.kv_norm = DeepseekV4RMSNorm(config.head_dim, eps=config.rms_norm_eps, config=config)

        self.wo_a = make_grouped_linear(
            self.n_heads * config.head_dim // self.n_groups,
            self.n_groups * config.o_lora_rank,
            n_groups=self.n_groups,
            quant_dtype=quant_dtype,
            config=config,
            site=f"layers.{layer_idx}.o_a_proj",
        )
        self.veomni_wo_a = VeomniOp("linear", "grouped", linear_impl, site=f"layers.{layer_idx}.o_a_proj")

        self.wo_b = make_linear(
            self.n_groups * config.o_lora_rank,
            config.hidden_size,
            bias=False,
            quant_dtype=quant_dtype,
            config=config,
            site=f"layers.{layer_idx}.o_b_proj",
        )
        self.veomni_wo_b = VeomniOp("linear", "standard", linear_impl, site=f"layers.{layer_idx}.o_b_proj")

        self.compressor = DeepseekV41Compressor(config, layer_idx) if self.is_kv_source else None
        self.indexer = DeepseekV41Indexer(config, layer_idx) if self.is_index_source else None
        self.compress_kv_dtype = getattr(config, "compress_kv_dtype", "fp4")
        kv_round_impl = config.ops_config.kv_round_implementation
        self.veomni_kv_round_fp8 = VeomniOp(
            "kv_round", "standard", kv_round_impl, site=f"layers.{layer_idx}.window_kv"
        )
        self.veomni_kv_round_compress_fp8 = VeomniOp(
            "kv_round", "standard", kv_round_impl, site=f"layers.{layer_idx}.compress_kv"
        )
        self.veomni_kv_round_fp4 = VeomniOp("kv_round", "fp4", kv_round_impl, site=f"layers.{layer_idx}.compress_kv")
        self.veomni_rope = VeomniOp(
            "rope",
            "deepseek_v4",
            config.ops_config.rotary_pos_emb_implementation,
        )
        self.veomni_dsa_attention = VeomniOp(
            "dsa_attention",
            "deepseek_v4",
            config.ops_config.dsa_attention_implementation,
            site=f"layers.{layer_idx}.attn",
        )

    @property
    def rope_is_compressed(self) -> bool:
        return self.compress_ratio > 0

    @property
    def builds_indexer_loss(self) -> bool:
        if self.indexer is None or not getattr(self.config, "dsa_indexer_loss", False):
            return False
        return getattr(self.config, "dsa_indexer_loss_coef", 1.0) > 0

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_emb: DeepseekV41RotaryEmbedding,
        shared: SharedAttentionState,
        plans: dict[int, CompressionPlan],
        capture: DeepseekV41AttentionCache | None = None,
        capture_seq_len: int | None = None,
        shard: SequenceShard | None = None,
        decode_cache: DeepseekV41AttentionCache | None = None,
        decode_position: int | None = None,
        rollback_out: list[Callable[[int], None]] | None = None,
    ) -> tuple[torch.Tensor, IndexerLossTerms | None]:
        if shard is not None and (capture is not None or decode_cache is not None):
            raise NotImplementedError(
                "prefill capture and decode are inference paths and do not run under sequence parallelism"
            )
        batch, seq_len, _ = hidden_states.shape
        cached_rope = shared.compress_rope_cos_sin if self.rope_is_compressed else shared.main_rope_cos_sin
        if cached_rope is None or cached_rope[0].shape[1] != position_ids.shape[1]:
            cached_rope = rotary_emb(position_ids, compressed=self.rope_is_compressed)
        cos, sin = cached_rope
        can_inplace = not torch.is_grad_enabled()

        if can_inplace:
            wq_a_out, wkv_out = paired_linear(
                hidden_states, self.wq_a, self.wkv, op_a=self.veomni_wq_a, op_b=self.veomni_wkv
            )
        else:
            wq_a_out = dispatch_linear(self.veomni_wq_a, self.wq_a, hidden_states)
            wkv_out = dispatch_linear(self.veomni_wkv, self.wkv, hidden_states)
        q_residual = self.q_norm(wq_a_out)
        query = dispatch_linear(self.veomni_wq_b, self.wq_b, q_residual).unflatten(-1, (self.n_heads, self.head_dim))
        query = apply_interleaved_rope(
            query, cos.unsqueeze(-2), sin.unsqueeze(-2), inplace=can_inplace, op=self.veomni_rope
        )

        kv = self.kv_norm(wkv_out)
        kv = apply_interleaved_rope(kv, cos, sin, inplace=can_inplace, op=self.veomni_rope)

        student = None
        cmp_kv: torch.Tensor | None = None
        if decode_cache is not None:
            ori_kv, cmp_kv, topk_idxs, rollback_layer = update_decode_cache_and_indices(
                self,
                hidden_states,
                q_residual,
                kv,
                position_ids,
                rotary_emb,
                shared,
                decode_cache,
                can_inplace=can_inplace,
                position=decode_position,
            )
            if rollback_out is not None:
                rollback_out.append(rollback_layer)
        else:
            kv = round_window_kv(
                kv,
                training=self.training,
                op=self.veomni_kv_round_fp8,
            )
            if capture is not None:
                valid = seq_len if capture_seq_len is None else capture_seq_len
                if valid < 1 or valid > seq_len:
                    raise ValueError(
                        f"capture_seq_len={capture_seq_len} is outside the forward's sequence length {seq_len}"
                    )
                if shared.capture_slices is not None:
                    slices = shared.capture_slices
                else:
                    prefix_ids = position_ids if valid == seq_len else position_ids[:, :valid]
                    slices = sequence_slices_from_positions(prefix_ids)
                last_start, last_end = slices[-1]
                width = min(self.sliding_window, last_end - last_start)
                capture.window = kv[:, last_end - width : last_end].detach().clone()

            if shard is None:
                if shared.window_indices is not None and shared.window_indices.shape[1] == seq_len:
                    topk_idxs = shared.window_indices
                else:
                    topk_idxs = self._window_indices(position_ids, seq_len)
            else:
                win_start = max(0, shard.start - self.sliding_window + 1)
                kv = shard.gather_kv(kv)[:, win_start : shard.end]
                if shared.window_indices is not None and shared.window_indices.shape[1] == seq_len:
                    topk_idxs = shared.window_indices
                else:
                    topk_idxs = self._local_window_indices(shard)
            ori_kv = kv
            if self.compress_ratio:
                compress_kv, compress_idxs, student = self._compressed_kv(
                    hidden_states,
                    q_residual,
                    position_ids,
                    rotary_emb,
                    shared,
                    plans,
                    offset=ori_kv.shape[1],
                    capture=capture,
                    capture_seq_len=capture_seq_len,
                    shard=shard,
                )
                cmp_kv = compress_kv
                topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)

        sink = self.attn_sink.float().contiguous()

        indexer_loss = None
        if student is None:
            output = self.veomni_dsa_attention(
                query,
                ori_kv,
                cmp_kv,
                sink,
                position_ids,
                sliding_window=self.sliding_window,
                compress_ratio=self.compress_ratio,
                sm_scale=self.softmax_scale,
                topk_idxs=topk_idxs,
            )
        else:
            output, lse = self.veomni_dsa_attention(
                query,
                ori_kv,
                cmp_kv,
                sink,
                position_ids,
                sliding_window=self.sliding_window,
                compress_ratio=self.compress_ratio,
                sm_scale=self.softmax_scale,
                return_lse=True,
                topk_idxs=topk_idxs,
            )
            full_kv = ori_kv if cmp_kv is None else torch.cat([ori_kv, cmp_kv], dim=1)
            valid_rows = None if shard is None else shard.valid_rows(query.device)
            indexer_loss = self._indexer_loss(
                query.contiguous(), full_kv.contiguous(), topk_idxs.contiguous(), lse, student, valid_rows
            )

        inverse_sin = cached_rope.inverse_sin if isinstance(cached_rope, _RotaryTables) else -sin
        output = apply_interleaved_rope(
            output, cos.unsqueeze(-2), inverse_sin.unsqueeze(-2), inplace=can_inplace, op=self.veomni_rope
        )
        grouped = dispatch_linear(self.veomni_wo_a, self.wo_a, output.reshape(batch, seq_len, self.n_groups, -1))
        return dispatch_linear(self.veomni_wo_b, self.wo_b, grouped.flatten(2)), indexer_loss

    def _indexer_loss(
        self,
        query: torch.Tensor,
        kv: torch.Tensor,
        topk_idxs: torch.Tensor,
        lse: torch.Tensor,
        student: torch.Tensor,
        valid_rows: torch.Tensor | None = None,
    ) -> IndexerLossTerms:
        width = student.shape[-1]
        if width == 0:
            zero = query.new_zeros((), dtype=torch.float32)
            return IndexerLossTerms(kl=zero, uniform=zero.clone())
        if width > topk_idxs.shape[-1]:
            raise RuntimeError(
                f"the indexer scored {width} slots but the attention selected {topk_idxs.shape[-1]} in total; "
                "the compressed slice cannot be wider than the concatenation holding it"
            )
        with torch.no_grad():
            target_idxs = topk_idxs[:, :, -width:].contiguous()
            if self.veomni_dsa_attention.impl == "tilelang" and query.is_cuda and query.dtype == torch.bfloat16:
                from ......ops.kernels.dsa.sparse_mqa_target import sparse_mqa_target_fwd

                target = sparse_mqa_target_fwd(query, kv, target_idxs, lse, self.softmax_scale)
            else:
                target = dense_sparse_mqa_target(query, kv, target_idxs, lse, self.softmax_scale)
            mass = target.sum(-1, keepdim=True)
            tiny = torch.finfo(torch.float32).tiny
            target = torch.where(mass > tiny, target / mass.clamp_min(tiny), 0.0)
        kl, uniform = indexer_kl_terms(student, target)
        if valid_rows is not None:
            kl = torch.where(valid_rows, kl, 0.0)
            uniform = torch.where(valid_rows, uniform, 0.0)
        return IndexerLossTerms(kl=kl.sum(), uniform=uniform.sum())

    def _window_indices(self, position_ids: torch.Tensor, seq_len: int) -> torch.Tensor:
        device = position_ids.device
        width = min(self.sliding_window, seq_len)
        queries = torch.arange(seq_len, device=device, dtype=torch.int32)
        offsets = torch.arange(width - 1, -1, -1, device=device, dtype=torch.int32)
        indices = (queries[None, :, None] - offsets[None, None, :]).expand(position_ids.shape[0], -1, -1)
        return indices.masked_fill(offsets[None, None, :] > position_ids.to(torch.int32)[:, :, None], -1)

    def _local_window_indices(self, shard: SequenceShard) -> torch.Tensor:
        device = shard.position_ids.device
        width = min(self.sliding_window, shard.full_len)
        win_start = max(0, shard.start - self.sliding_window + 1)
        local_pos = shard.local_rows(shard.position_ids)
        queries = torch.arange(shard.start - win_start, shard.end - win_start, device=device, dtype=torch.int32)
        offsets = torch.arange(width - 1, -1, -1, device=device, dtype=torch.int32)
        indices = (queries[None, :, None] - offsets[None, None, :]).expand(local_pos.shape[0], -1, -1)
        return indices.masked_fill(offsets[None, None, :] > local_pos.to(torch.int32)[:, :, None], -1)

    def _compressed_kv(
        self,
        hidden_states: torch.Tensor,
        q_residual: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_emb: DeepseekV41RotaryEmbedding,
        shared: SharedAttentionState,
        plans: dict[int, CompressionPlan],
        offset: int,
        capture: DeepseekV41AttentionCache | None = None,
        capture_seq_len: int | None = None,
        shard: SequenceShard | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        plan = plans[self.compress_ratio]

        if self.is_kv_source:
            latent = self.compressor(hidden_states, plan, shard)
            group_cos, group_sin = rotary_emb(plan.window_positions, compressed=True)
            if self.indexer is not None:
                shared.index_k = self.indexer.build_keys(latent, group_cos, group_sin)
            rotated = apply_interleaved_rope(latent, group_cos, group_sin, op=self.veomni_rope)
            shared.compress_kv = round_compress_kv(
                rotated,
                self.compress_kv_dtype,
                training=self.training,
                op_fp4=self.veomni_kv_round_fp4,
                op_fp8=self.veomni_kv_round_compress_fp8,
            )
            shared.compress_ratio = self.compress_ratio
            if capture is not None:
                valid = hidden_states.shape[1] if capture_seq_len is None else capture_seq_len
                prefix_ids = position_ids if valid == hidden_states.shape[1] else position_ids[:, :valid]
                slices = (
                    shared.capture_slices
                    if shared.capture_slices is not None
                    else sequence_slices_from_positions(prefix_ids)
                )
                prev_groups = sum((end - start) // self.compress_ratio for start, end in slices[:-1])
                last_groups = (slices[-1][1] - slices[-1][0]) // self.compress_ratio
                group_end = prev_groups + last_groups
                capture.compress_kv = shared.compress_kv[:, prev_groups:group_end].detach().clone()
                if self.indexer is not None and shared.index_k is not None:
                    capture.index_k = shared.index_k[:, prev_groups:group_end].detach().clone()
                pending = trailing_partial_group(
                    hidden_states[:, :valid], prefix_ids, self.compress_ratio, sequence_slices=slices
                )
                capture.pending = None if pending is None else pending.detach().clone()

        if shared.compress_kv is None:
            raise RuntimeError(
                f"Layer {self.layer_idx} attends over compressed KV but no source layer has published any; "
                "kv_source_layer_ids must contain a layer at or before it"
            )
        if shared.compress_ratio is not None and shared.compress_ratio != self.compress_ratio:
            raise RuntimeError(
                f"Layer {self.layer_idx} expects compress_ratio={self.compress_ratio} but the active KV source "
                f"published compress_ratio={shared.compress_ratio}."
            )

        student: torch.Tensor | None = None
        if self.indexer is not None:
            if shared.index_k is None:
                raise RuntimeError(
                    f"Layer {self.layer_idx} runs an indexer but no index keys have been published; "
                    "every index source must be at or after a kv source"
                )
            if (
                shared.compress_rope_cos_sin is not None
                and shared.compress_rope_cos_sin[0].shape[1] == position_ids.shape[1]
            ):
                cos, sin = shared.compress_rope_cos_sin
            else:
                cos, sin = rotary_emb(position_ids, compressed=True)
            shared.topk_idxs, student = self.indexer(
                hidden_states,
                q_residual,
                shared.index_k,
                plan if shard is None else plan.narrow_queries(shard.start, shard.end),
                shared,
                cos,
                sin,
                return_scores=self.builds_indexer_loss,
            )
        elif shared.topk_idxs is None:
            raise RuntimeError(
                f"Layer {self.layer_idx} reuses a top-k selection but none has been published; "
                "index_source_layer_ids must contain a layer at or before it"
            )

        selection = torch.where(shared.topk_idxs >= 0, shared.topk_idxs + offset, -1)
        return shared.compress_kv, selection, student


# ---------------------------------------------------------------------------
# Aux-loss-free VL-aware MoE router & sparse MoE block
# ---------------------------------------------------------------------------

TOPK_NORM_EPS = 1e-20


class DeepseekV41TopKRouter(nn.Module):
    """Pick ``num_experts_per_tok`` experts per token; weight them by unbiased scores."""

    def __init__(self, config: DeepseekV41LlmConfig) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_local_experts
        self.hidden_dim = config.hidden_size
        self.gate_temp = config.gate_temp
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.scoring_func_name = config.scoring_func
        self.score_fn = ACT2FN[config.scoring_func]
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim))
        self._initializer_range = config.initializer_range
        self.e_score_correction_bias = nn.Buffer(torch.zeros(self.num_experts))
        self.e_score_correction_bias_vl = (
            nn.Buffer(torch.zeros(self.num_experts)) if config.enable_vision_routing_bias else None
        )
        self.veomni_moe_router = VeomniOp(
            "moe_router",
            "deepseek_v41",
            config.ops_config.moe_router_implementation,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=self._initializer_range)

    def forward(
        self,
        hidden_states: torch.Tensor,
        image_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.reshape(-1, self.hidden_dim)
        device_type = flat.device.type if isinstance(flat.device.type, str) and flat.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):
            logits = F.linear(flat.float(), self.weight.float())
            if self.gate_temp != 1.0:
                logits = logits / self.gate_temp

        uniform_route = bool(image_mask is not None and getattr(self, "_uniform_route_image_mask", False))
        if get_active_replay() is None:
            weights, indices = self.veomni_moe_router(
                logits,
                self.e_score_correction_bias,
                top_k=self.top_k,
                scoring_func=self.scoring_func_name,
                norm_topk_prob=self.norm_topk_prob,
                routed_scaling_factor=self.routed_scaling_factor,
                image_bias=self.e_score_correction_bias_vl,
                image_mask=image_mask,
                uniform_route_image_mask=uniform_route,
            )
            return logits, weights, indices

        scores = self.score_fn(logits)

        bias = self.e_score_correction_bias.float()
        if image_mask is not None and self.e_score_correction_bias_vl is not None:
            bias = torch.where(
                image_mask.reshape(-1, 1),
                self.e_score_correction_bias_vl.float(),
                bias,
            )

        indices = torch.topk(scores + bias, self.top_k, dim=-1, sorted=False).indices
        indices = maybe_replay_indices(self, scores, indices)
        weights = scores.gather(1, indices)
        if self.norm_topk_prob and self.top_k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + TOPK_NORM_EPS)
        weights = weights * self.routed_scaling_factor
        if uniform_route:
            img_flat = image_mask.reshape(-1, 1)
            ar = torch.arange(indices.shape[0], device=indices.device, dtype=indices.dtype).unsqueeze(1)
            ks = torch.arange(self.top_k, device=indices.device, dtype=indices.dtype).unsqueeze(0)
            uniform_idx = (ar * self.top_k + ks) % self.num_experts
            indices = torch.where(img_flat, uniform_idx, indices)
            weights = torch.where(img_flat, torch.zeros_like(weights), weights)
        return logits, weights, indices


class DeepseekV41SparseMoeBlock(nn.Module):
    """Routed experts plus the one shared expert every token passes through."""

    def __init__(
        self,
        config: DeepseekV41LlmConfig,
        *,
        layer_idx: int = 0,
        n_routed_experts: int | None = None,
        num_experts_per_tok: int | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        if n_routed_experts is not None or num_experts_per_tok is not None:
            config = copy.copy(config)
            if n_routed_experts is not None:
                config.n_routed_experts = n_routed_experts
            if num_experts_per_tok is not None:
                config.num_experts_per_tok = num_experts_per_tok
        self.gate = DeepseekV41TopKRouter(config)
        self.experts = DeepseekV41QuantizedExperts(config, quant_dtype=expert_quant_dtype(config), layer_idx=layer_idx)
        self.experts.assume_distinct_experts = True
        self.shared_experts = DeepseekV41SharedExpert(
            config, quant_dtype=linear_quant_dtype(config), layer_idx=layer_idx
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        image_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, hidden_dim = hidden_states.shape
        logits, weights, indices = self.gate(hidden_states, image_mask)
        use_side_stream = (
            IS_CUDA_AVAILABLE
            and hidden_states.is_cuda
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and self.experts.veomni_moe.impl == "deepgemm"
            and get_parallel_state().ep_enabled
        )
        if use_side_stream:
            side_stream = _get_shared_expert_stream(hidden_states.device)
            torch_device = get_torch_device()
            main_stream = torch_device.current_stream(hidden_states.device)
            fork_evt = torch_device.Event()
            fork_evt.record(main_stream)
            ran_on_side_stream = False

            def _run_shared_on_side_stream() -> torch.Tensor:
                nonlocal ran_on_side_stream
                ran_on_side_stream = True
                side_stream.wait_event(fork_evt)
                with get_torch_device().stream(side_stream):
                    hidden_states.record_stream(side_stream)
                    for param in self.shared_experts.parameters():
                        param.data.record_stream(side_stream)
                    return self.shared_experts(hidden_states)

            indices._shared_experts_fn = _run_shared_on_side_stream
            try:
                routed = self.experts(hidden_states.reshape(-1, hidden_dim), indices, weights)
                shared_out = getattr(indices, "_shared_experts_out", None)
            finally:
                if ran_on_side_stream:
                    main_stream.wait_stream(side_stream)
                if hasattr(indices, "_shared_experts_fn"):
                    delattr(indices, "_shared_experts_fn")
                if hasattr(indices, "_shared_experts_out"):
                    delattr(indices, "_shared_experts_out")
            if shared_out is not None:
                shared_out.record_stream(main_stream)
            else:
                shared_out = self.shared_experts(hidden_states)
        else:
            routed = self.experts(hidden_states.reshape(-1, hidden_dim), indices, weights)
            shared_out = self.shared_experts(hidden_states)
        return routed.view(batch, seq_len, hidden_dim) + shared_out, logits.detach()


# ---------------------------------------------------------------------------
# Decoder layer, backbone & OmniModule
# ---------------------------------------------------------------------------


class DeepseekV41DecoderLayer(GradientCheckpointingLayer):
    """Attention then MoE, both wrapped in manifold-constrained Hyper-Connections."""

    def __init__(self, config: DeepseekV41LlmConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.engram = DeepseekV41EngramConnection(config, layer_idx) if layer_idx in config.engram_layer_ids else None
        self.self_attn = DeepseekV41Attention(config, layer_idx)
        n_routed, n_activated = config.moe_config_for_layer(layer_idx)
        self.mlp = DeepseekV41SparseMoeBlock(
            config, layer_idx=layer_idx, n_routed_experts=n_routed, num_experts_per_tok=n_activated
        )
        self.input_layernorm = DeepseekV4RMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.post_attention_layernorm = DeepseekV4RMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        if linear_quant_dtype(config) is not None:
            self.input_layernorm.fuse_fp8_quant = True
            self.post_attention_layernorm.fuse_fp8_quant = True
        self.attn_hc = DeepseekV41HyperConnection(config)
        self.ffn_hc = DeepseekV41HyperConnection(config)
        self.veomni_mhc_post = self.attn_hc.veomni_mhc_post

    def forward(
        self,
        hidden_streams: torch.Tensor,
        pre_mix: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_emb: DeepseekV41RotaryEmbedding,
        shared: SharedAttentionState,
        plans: dict[int, CompressionPlan],
        image_mask: torch.Tensor | None = None,
        capture: DeepseekV41AttentionCache | None = None,
        capture_seq_len: int | None = None,
        shard: SequenceShard | None = None,
        ngram_embed: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
        capture_draft_input: bool = False,
        decode_cache: DeepseekV41AttentionCache | None = None,
        decode_position: int | None = None,
        rollback_out: list[Callable[[int], None]] | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        IndexerLossTerms | None,
        torch.Tensor | None,
        SharedAttentionState,
    ]:
        require_fp32_pre_mix(pre_mix)
        # Keep the caller's SharedAttentionState immutable across the checkpoint/FSDP2 boundary
        # and return the updated state explicitly; FSDP2 pre-forward hooks may rebuild dataclass
        # containers holding requires_grad tensors, which would silently drop in-place mutations.
        shared = dataclasses.replace(shared)
        if self.engram is not None and ngram_embed is not None:
            hidden_streams = self.engram(hidden_streams, ngram_embed, token_mask)
        draft_input = hidden_streams.mean(dim=2) if capture_draft_input else None
        residual = hidden_streams
        attn_pre, attn_post, attn_comb, collapsed = self.attn_hc(hidden_streams, pre_mix)
        attn_out, indexer_loss = self.self_attn(
            self.input_layernorm(collapsed),
            position_ids,
            rotary_emb,
            shared,
            plans,
            capture=capture,
            capture_seq_len=capture_seq_len,
            shard=shard,
            decode_cache=decode_cache,
            decode_position=decode_position,
            rollback_out=rollback_out,
        )
        hidden_streams = mhc_expand(attn_out, residual, attn_post, attn_comb, op=self.veomni_mhc_post)

        residual = hidden_streams
        ffn_pre, ffn_post, ffn_comb, collapsed = self.ffn_hc(hidden_streams, attn_pre)
        mlp_out, router_logits = self.mlp(self.post_attention_layernorm(collapsed), image_mask)
        hidden_streams = mhc_expand(mlp_out, residual, ffn_post, ffn_comb, op=self.veomni_mhc_post)

        return hidden_streams, ffn_pre, router_logits, indexer_loss, draft_input, shared


class DeepseekV41Backbone(nn.Module):
    """The 40-layer decoder stack, separated from the OmniModule wrapper around it."""

    def __init__(self, config: DeepseekV41LlmConfig | None = None) -> None:
        super().__init__()
        if config is not None:
            self.config = config
            self._init_backbone_modules(config)

    def _init_backbone_modules(self, config: DeepseekV41LlmConfig) -> None:
        validate_deepinfer_gemm_ops(config)
        self.layers = nn.ModuleList(
            [DeepseekV41DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = DeepseekV4RMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.rotary_emb = DeepseekV41RotaryEmbedding(config)
        self.veomni_mhc_collapse = VeomniOp("mhc", "collapse", config.ops_config.mhc_implementation)

    @property
    def _backbone_config(self) -> DeepseekV41LlmConfig:
        return self.config

    @property
    def has_engram(self) -> bool:
        return any(layer.engram is not None for layer in self.layers)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        ngram_embeds: list[torch.Tensor] | None = None,
        image_mask: torch.Tensor | None = None,
        capture: list[DeepseekV41AttentionCache] | None = None,
        capture_seq_len: int | None = None,
        return_draft_hiddens: bool = False,
        shard: SequenceShard | None = None,
        decode_cache: Any = None,
        decode_position: int | None = None,
        return_rollback: bool = False,
    ) -> dict[str, Any]:
        cfg = self._backbone_config
        if capture is not None and decode_cache is not None:
            raise ValueError("capture and decode_cache are mutually exclusive.")
        if capture is not None and len(capture) != len(self.layers):
            raise ValueError(f"capture has {len(capture)} entries but the backbone has {len(self.layers)} layers.")
        if decode_cache is not None and len(decode_cache.layers) != len(self.layers):
            raise ValueError(
                f"decode_cache has {len(decode_cache.layers)} entries but the backbone has {len(self.layers)} layers."
            )
        if ngram_embeds is None and self.has_engram:
            raise ValueError(
                f"this backbone has Engram connections at layers {list(cfg.engram_layer_ids)} but no "
                "ngram_embeds were passed. The deepseek_v41_ngram node must run before this one in the graph; "
                "its absence would train the connections' wkv on nothing while the loss still fell."
            )
        if ngram_embeds is not None and len(ngram_embeds) != len(cfg.engram_layer_ids):
            raise ValueError(
                f"ngram_embeds has {len(ngram_embeds)} entries but engram_layer_ids names "
                f"{len(cfg.engram_layer_ids)} layers. They are positional -- entry i belongs to "
                f"layer {list(cfg.engram_layer_ids)[:1]}... -- so a length mismatch silently "
                "pairs a layer with another layer's table."
            )

        token_mask = None if image_mask is None else ~image_mask

        shared = SharedAttentionState()
        if decode_cache is None:
            row_position_ids = position_ids if shard is None else shard.position_ids
            seq_slices = sequence_slices_from_positions(row_position_ids)
            plans = build_compression_plans(cfg, row_position_ids, seq_slices)
            if capture is not None:
                seq_len = int(inputs_embeds.shape[1])
                valid = seq_len if capture_seq_len is None else capture_seq_len
                if valid < 1 or valid > seq_len:
                    raise ValueError(
                        f"capture_seq_len={capture_seq_len} is outside the forward's sequence length {seq_len}"
                    )
                shared.capture_slices = (
                    seq_slices
                    if valid == seq_len
                    else tuple((start, min(end, valid)) for start, end in seq_slices if start < valid)
                )
            if len(self.layers) > 0:
                first_attn = self.layers[0].self_attn
                if shard is None:
                    shared.window_indices = first_attn._window_indices(position_ids, position_ids.shape[1])
                else:
                    shared.window_indices = first_attn._local_window_indices(shard)
        else:
            plans = {}
        if len(self.layers) > 0:
            shared.main_rope_cos_sin = _RotaryTables(self.rotary_emb(position_ids, compressed=False))
            shared.compress_rope_cos_sin = _RotaryTables(self.rotary_emb(position_ids, compressed=True))

        hidden_streams = expand_to_streams(inputs_embeds, cfg.hc_mult)
        pre_mix = identity_pre_mix(hidden_streams, cfg.hc_mult)

        router_logits: list[torch.Tensor] = []
        indexer_terms: list[IndexerLossTerms] = []
        draft_targets = set(cfg.dspark_target_layer_ids)
        draft_inputs: dict[int, torch.Tensor] = {}
        rollbacks: list[Callable[[int], None]] | None = [] if decode_cache is not None else None
        start_pos: int | None = None
        if decode_cache is not None:
            start_pos = int(position_ids[0, 0].item()) if decode_position is None else int(decode_position)

        for layer_idx, layer in enumerate(self.layers):
            layer_ngram = None if layer.engram is None else ngram_embeds[layer.engram.layer_hash_index]
            capture_draft = return_draft_hiddens and layer_idx in draft_targets

            # Clear fields this layer unconditionally republishes so checkpoint/FSDP2
            # hooks do not retain dead autograd references to prior source layers.
            cleared: dict[str, None] = {}
            if layer.self_attn.is_kv_source:
                cleared["compress_kv"] = None
                cleared["compress_ratio"] = None
                if layer.self_attn.indexer is not None:
                    cleared["index_k"] = None
                    cleared["topk_idxs"] = None
                    if layer.self_attn.indexer.is_candidate_source:
                        cleared["candidates"] = None
            elif layer.self_attn.indexer is not None:
                cleared["topk_idxs"] = None
            if cleared:
                shared = dataclasses.replace(shared, **cleared)

            hidden_streams, pre_mix, layer_logits, indexer_loss, draft_input, shared = layer(
                hidden_streams,
                pre_mix,
                position_ids,
                self.rotary_emb,
                shared,
                plans,
                image_mask,
                capture=None if capture is None else capture[layer_idx],
                capture_seq_len=capture_seq_len,
                shard=shard,
                ngram_embed=layer_ngram,
                token_mask=token_mask if layer_ngram is not None else None,
                capture_draft_input=capture_draft,
                decode_cache=None if decode_cache is None else decode_cache.layers[layer_idx],
                decode_position=start_pos,
                rollback_out=rollbacks,
            )
            if capture_draft:
                draft_inputs[layer_idx] = draft_input
            router_logits.append(layer_logits)
            if indexer_loss is not None:
                indexer_terms.append(indexer_loss)

        if cfg.dsa_indexer_loss and decode_cache is None and not indexer_terms:
            raise RuntimeError(
                "dsa_indexer_loss is enabled but no layer built an indexer KL: index_source_layer_ids="
                f"{list(cfg.index_source_layer_ids)} selects no layer that owns an indexer, or "
                "dsa_indexer_loss_coef is non-positive. The flag would be accepted and train nothing."
            )

        hidden_states = self.norm(mhc_collapse(hidden_streams, pre_mix, op=self.veomni_mhc_collapse))

        outputs: dict[str, Any] = {
            "hidden_states": hidden_states,
            "router_logits": router_logits,
        }
        if decode_cache is not None:
            assert start_pos is not None
            seq_len = int(inputs_embeds.shape[1])
            if return_rollback:
                assert rollbacks is not None

                def finalize_accepted(accepted: int) -> None:
                    if accepted < 1 or accepted > seq_len:
                        raise ValueError(f"accepted={accepted} out of range [1, {seq_len}]")
                    for rb in rollbacks:
                        rb(accepted)
                    decode_cache.position = start_pos + accepted

                outputs["finalize_accepted"] = finalize_accepted
            else:
                decode_cache.position = start_pos + seq_len
        if indexer_terms:
            kl_total = torch.stack([term.kl for term in indexer_terms]).sum()
            uniform_total = torch.stack([term.uniform for term in indexer_terms]).sum()
            query_tokens = hidden_states.shape[0] * hidden_states.shape[1]
            if shard is not None:
                kl_total = kl_total * shard.size
                uniform_total = uniform_total * shard.size
                query_tokens = hidden_states.shape[0] * shard.valid_len
            outputs["indexer_kl_total"] = kl_total
            outputs["indexer_uniform_total"] = uniform_total
            outputs["indexer_kl_layers"] = len(indexer_terms)
            outputs["indexer_query_tokens"] = query_tokens
        if return_draft_hiddens:
            outputs["draft_hiddens"] = [draft_inputs[idx] for idx in cfg.dspark_target_layer_ids]
        return outputs


# ---------------------------------------------------------------------------
# Incremental decode KV / indexer cache management
# ---------------------------------------------------------------------------


@dataclass
class DeepseekV41DecodeCache:
    """Every backbone layer's state, plus the position the next token will occupy.

    DSpark / MTP window caches live on ``deepseek_v41_mtp`` rather than here.
    """

    layers: list[DeepseekV41AttentionCache]
    position: int = 0

    @classmethod
    def empty(cls, config) -> DeepseekV41DecodeCache:
        return cls(
            layers=[
                DeepseekV41AttentionCache(
                    sliding_window=config.sliding_window,
                    compress_ratio=config.compress_ratios[idx],
                )
                for idx in range(config.num_hidden_layers)
            ],
        )

    def snapshot(self) -> dict[str, Any]:
        """Clone every layer so a rejected speculative token can roll the stack back."""
        return {
            "layers": [layer.snapshot() for layer in self.layers],
            "position": self.position,
        }

    def restore(self, snap: dict[str, Any]) -> None:
        for layer, layer_snap in zip(self.layers, snap["layers"]):
            layer.restore(layer_snap)
        self.position = snap["position"]


def _group_plan(ratio: int, first_position: int, device: torch.device, n_groups: int = 1) -> CompressionPlan:
    """A plan for ``n_groups`` consecutive groups starting at ``first_position``."""
    window_indices = torch.arange(n_groups * ratio, device=device, dtype=torch.long).view(n_groups, ratio)
    window_positions = first_position + torch.arange(n_groups, device=device, dtype=torch.long) * ratio
    return CompressionPlan(
        ratio=ratio,
        window_indices=window_indices,
        window_positions=window_positions,
        range_starts=torch.zeros(n_groups, device=device, dtype=torch.int32),
        range_ends=torch.arange(1, n_groups + 1, device=device, dtype=torch.int32),
    )


def _absorb(
    attn: DeepseekV41Attention,
    hidden_states: torch.Tensor,
    position: int,
    rotary_emb: DeepseekV41RotaryEmbedding,
    cache: DeepseekV41AttentionCache,
):
    """Feed ``S >= 1`` tokens to this layer's compressor, emitting completed groups."""
    ratio = cache.compress_ratio
    prev_pending = cache.pending
    prev_pending_len = 0 if prev_pending is None else int(prev_pending.shape[1])
    prev_compress_len = cache._compress_len
    prev_index_len = cache._index_len
    had_compress_buf = cache._compress_kv_buf is not None
    had_index_buf = cache._index_k_buf is not None

    combined = hidden_states if prev_pending is None else torch.cat([prev_pending, hidden_states], dim=1)
    total_len = int(combined.shape[1])
    n_groups = total_len // ratio
    rem = total_len % ratio
    cache.pending = None if rem == 0 else combined[:, total_len - rem :]

    can_inplace = not torch.is_grad_enabled()
    if n_groups > 0:
        first_position = position - prev_pending_len
        plan = _group_plan(ratio, first_position, hidden_states.device, n_groups=n_groups)
        latent = attn.compressor(combined[:, : n_groups * ratio], plan)
        group_cos, group_sin = rotary_emb(plan.window_positions, compressed=True)
        if attn.indexer is not None:
            keys = attn.indexer.build_keys(latent, group_cos, group_sin)
            cache.append_index_k(keys)
        rotated = round_compress_kv(
            apply_interleaved_rope(
                latent,
                group_cos,
                group_sin,
                inplace=can_inplace,
                op=attn.veomni_rope,
            ),
            attn.compress_kv_dtype,
            training=attn.training,
            inplace=can_inplace,
            op_fp4=attn.veomni_kv_round_fp4,
            op_fp8=attn.veomni_kv_round_compress_fp8,
        )
        cache.append_compress_kv(rotated)

    seq_len = int(hidden_states.shape[1])
    vis_ends = prev_compress_len + torch.div(
        prev_pending_len + torch.arange(1, seq_len + 1, device=hidden_states.device, dtype=torch.int32),
        ratio,
        rounding_mode="floor",
    )
    decode_plan = CompressionPlan(
        ratio=ratio,
        window_indices=torch.empty((0, ratio), device=hidden_states.device, dtype=torch.long),
        window_positions=torch.empty((0,), device=hidden_states.device, dtype=torch.long),
        range_starts=torch.zeros(seq_len, device=hidden_states.device, dtype=torch.int32),
        range_ends=vis_ends,
    )

    def rollback(accepted: int) -> None:
        used = prev_pending_len + accepted
        keep_groups = used // ratio
        rem_accepted = used % ratio
        if not had_compress_buf and keep_groups == 0:
            cache._compress_len = 0
        else:
            cache._compress_len = prev_compress_len + keep_groups
        if attn.indexer is not None:
            if not had_index_buf and keep_groups == 0:
                cache._index_len = 0
            else:
                cache._index_len = prev_index_len + keep_groups
        cache.pending = None if rem_accepted == 0 else combined[:, used - rem_accepted : used]

    return rollback, decode_plan


def update_decode_cache_and_indices(
    attn: DeepseekV41Attention,
    hidden_states: torch.Tensor,
    q_residual: torch.Tensor,
    kv: torch.Tensor,
    position_ids: torch.Tensor,
    rotary_emb: DeepseekV41RotaryEmbedding,
    shared: SharedAttentionState,
    cache: DeepseekV41AttentionCache,
    *,
    can_inplace: bool,
    position: int | None = None,
):
    """Update window + compressed caches for ``S >= 1`` decode tokens and return ``(ori_kv, cmp_kv, topk_idxs, rollback)``."""
    batch, seq_len, _ = hidden_states.shape
    device = hidden_states.device
    if position is None:
        position = int(position_ids[0, 0].item())

    cache._ensure_window_room(seq_len, kv)
    assert cache._window_buf is not None
    w_start_0 = cache._window_start
    w_end_0 = cache._window_end
    w_0 = w_end_0 - w_start_0
    win_dst = cache._window_buf[:, w_end_0 : w_end_0 + seq_len]
    if can_inplace:
        round_window_kv(
            kv,
            training=attn.training,
            inplace=True,
            out=win_dst,
            op=attn.veomni_kv_round_fp8,
        )
    else:
        win_dst.copy_(round_window_kv(kv, training=attn.training, op=attn.veomni_kv_round_fp8))
    cache._window_end = w_end_0 + seq_len
    if cache._window_end - cache._window_start > cache.sliding_window:
        cache._window_start = cache._window_end - cache.sliding_window

    if seq_len == 1:
        window_len = cache.window_len
        pool = cache.window
        topk_idxs = torch.arange(window_len, device=device, dtype=torch.int32).view(1, 1, -1).expand(batch, 1, -1)
    else:
        pool = cache._window_buf[:, w_start_0 : w_end_0 + seq_len]
        window_len = int(pool.shape[1])
        max_win = min(attn.sliding_window, window_len)
        q_idx = (w_0 + torch.arange(seq_len, device=device, dtype=torch.int32)).view(1, seq_len, 1)
        offsets = torch.arange(max_win - 1, -1, -1, device=device, dtype=torch.int32).view(1, 1, max_win)
        raw_idx = q_idx - offsets
        min_valid = torch.clamp(q_idx + 1 - attn.sliding_window, min=0)
        topk_idxs = raw_idx.masked_fill(raw_idx < min_valid, -1).expand(batch, seq_len, max_win)

    rollback_compress = None
    compress_kv_extra: torch.Tensor | None = None
    if attn.compress_ratio:
        if attn.is_kv_source:
            rollback_compress, decode_plan = _absorb(attn, hidden_states, position, rotary_emb, cache)
            shared.decode_plan = decode_plan
            if cache.compress_kv is None:
                cache.compress_kv = hidden_states.new_zeros((batch, 0, attn.head_dim))
                if attn.indexer is not None:
                    cache.index_k = hidden_states.new_zeros((batch, 0, attn.indexer.head_dim))
            shared.compress_kv = cache.compress_kv
            if attn.indexer is not None:
                shared.index_k = cache.index_k
        if shared.compress_kv is None:
            raise RuntimeError(
                f"Layer {attn.layer_idx} attends over compressed KV but no source layer has published any; "
                "kv_source_layer_ids must contain a layer at or before it"
            )
        if shared.compress_kv.shape[1]:
            if attn.indexer is not None:
                if shared.index_k is None or shared.decode_plan is None:
                    raise RuntimeError(
                        f"Layer {attn.layer_idx} runs an indexer but no index keys have been published; "
                        "every index source must be at or after a kv source"
                    )
                if shared.compress_rope_cos_sin is not None and shared.compress_rope_cos_sin[0].shape[1] == seq_len:
                    index_cos, index_sin = shared.compress_rope_cos_sin
                else:
                    index_cos, index_sin = rotary_emb(position_ids, compressed=True)
                shared.topk_idxs, _ = attn.indexer(
                    hidden_states,
                    q_residual,
                    shared.index_k,
                    shared.decode_plan,
                    shared,
                    index_cos,
                    index_sin,
                    return_scores=False,
                )
            elif shared.topk_idxs is None:
                raise RuntimeError(
                    f"Layer {attn.layer_idx} reuses a top-k selection but none has been published; "
                    "index_source_layer_ids must contain a layer at or before it"
                )
            compress_kv_extra = shared.compress_kv
            selection = torch.where(shared.topk_idxs >= 0, shared.topk_idxs + window_len, -1)
            topk_idxs = torch.cat([topk_idxs, selection], dim=-1)

    def rollback_layer(accepted: int) -> None:
        cache._window_end = w_end_0 + accepted
        cache._window_start = max(w_start_0, cache._window_end - cache.sliding_window)
        if rollback_compress is not None:
            rollback_compress(accepted)

    return pool, compress_kv_extra, topk_idxs, rollback_layer


def decode_backbone_block(
    backbone: DeepseekV41Backbone,
    inputs_embeds: torch.Tensor,
    position: int,
    cache: DeepseekV41DecodeCache,
    ngram_embeds: list[torch.Tensor] | None = None,
    image_mask: torch.Tensor | None = None,
    *,
    return_draft_hiddens: bool = False,
):
    """Run ``S >= 1`` decode tokens through ``backbone.forward`` with ``decode_cache`` and return rollback closure."""
    batch, seq = inputs_embeds.shape[:2]
    if seq < 1:
        raise ValueError(f"decode_backbone_block requires at least one token, got {seq}")
    position_ids = (
        (position + torch.arange(seq, device=inputs_embeds.device, dtype=torch.long)).unsqueeze(0).expand(batch, seq)
    )
    outputs = backbone(
        inputs_embeds=inputs_embeds,
        position_ids=position_ids,
        ngram_embeds=ngram_embeds,
        image_mask=image_mask,
        decode_cache=cache,
        decode_position=position,
        return_draft_hiddens=return_draft_hiddens,
        return_rollback=True,
    )
    if return_draft_hiddens:
        return outputs["hidden_states"], outputs["finalize_accepted"], outputs["draft_hiddens"]
    return outputs["hidden_states"], outputs["finalize_accepted"]


def decode_backbone_step(
    backbone: DeepseekV41Backbone,
    inputs_embeds: torch.Tensor,
    position: int,
    cache: DeepseekV41DecodeCache,
    ngram_embeds: list[torch.Tensor] | None = None,
    image_mask: torch.Tensor | None = None,
    *,
    return_draft_hiddens: bool = False,
):
    """Run one decode token through ``backbone.forward`` with ``decode_cache``."""
    seq = inputs_embeds.shape[1]
    if seq != 1:
        raise ValueError(f"decode_backbone_step carries one token, got {seq}")
    position_ids = torch.full((inputs_embeds.shape[0], 1), position, device=inputs_embeds.device, dtype=torch.long)
    outputs = backbone(
        inputs_embeds=inputs_embeds,
        position_ids=position_ids,
        ngram_embeds=ngram_embeds,
        image_mask=image_mask,
        decode_cache=cache,
        decode_position=position,
        return_draft_hiddens=return_draft_hiddens,
        return_rollback=False,
    )
    if return_draft_hiddens:
        return outputs["hidden_states"], outputs["draft_hiddens"]
    return outputs["hidden_states"]


def init_deepseek_v41_module_weights(module: nn.Module, std: float) -> None:
    """Initialize custom DeepSeek-V4.1 parameters skipped by ``PreTrainedModel._init_weights``."""
    if isinstance(module, DeepseekV41HyperConnection):
        nn.init.normal_(module.fn, mean=0.0, std=std)
        nn.init.zeros_(module.base)
        nn.init.ones_(module.scale)
    elif isinstance(module, DeepseekV41EngramConnection):
        nn.init.ones_(module.q_weight)
        nn.init.ones_(module.k_weight)
    elif isinstance(module, DeepseekV41Attention):
        nn.init.zeros_(module.attn_sink)
    elif isinstance(module, DeepseekV41TopKRouter):
        nn.init.normal_(module.weight, mean=0.0, std=std)
    elif isinstance(module, DeepseekV4Experts) and not getattr(module, "experts_are_quantized", False):
        nn.init.normal_(module.gate_up_proj, mean=0.0, std=std)
        nn.init.normal_(module.down_proj, mean=0.0, std=std)


class TrainingMixin(TrainingModuleMixin):
    """Training-graph hooks: pack in, scatter out, thread the n-gram rows."""

    config: DeepseekV41LlmConfig
    device: torch.device
    training: bool

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: list[list[ConversationItem]] | None = None
        self._pack_inputs_embeds_shape: torch.Tensor | None = None
        self._sequence_shard: SequenceShard | None = None
        self._dspark_handoff: dict[str, Any] | None = None

    @property
    def _should_emit_draft_hiddens(self) -> bool:
        return bool(
            self.config.emit_draft_hiddens
            and self.config.dspark_target_layer_ids
            and self.config.dspark_block_size > 0
        )

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: list[list[ConversationItem]] | None = None,
        ngram_embeds: list[torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        ps = get_parallel_state()
        emit_draft = self._should_emit_draft_hiddens
        if ps.cp_size > 1 and ps.skip_sp_gather_between_modules:
            packed = pack_sp_sharded_conversations_for_forward(conversation_list, self.device)
            if packed is not None:
                local_embeds, _, position_ids, inputs_embeds_shape, sample_seqlens = packed
                valid_len = int(inputs_embeds_shape.prod(-1).sum().item())
                if self.training:
                    local_embeds = fold_dummy_anchors(local_embeds, conversation_list)
                if sample_seqlens and sum(sample_seqlens) == valid_len:
                    self.metric_meter_set_seqlens("forward", sample_seqlens)
                    position_ids._sequence_slices = _seq_slices_from_lengths(sample_seqlens)
                    position_ids._unit_stride_slices = True
                    resolved_seqlens = sample_seqlens
                else:
                    (cu_seq_lens_q, _), _ = prepare_fa_kwargs_from_position_ids(position_ids)
                    resolved_seqlens = [int(s) for s in valid_seqlens_from_cu_seqlens(cu_seq_lens_q).tolist()]
                    self.metric_meter_set_seqlens("forward", resolved_seqlens)
                self._conversation_carrier = conversation_list
                self._pack_inputs_embeds_shape = inputs_embeds_shape
                ngram_embeds = self._align_ngram_embeds(ngram_embeds, valid_len)
                pad = -valid_len % ps.cp_size
                if pad:
                    prev_slices = getattr(position_ids, "_sequence_slices", None)
                    prev_unit_stride = bool(getattr(position_ids, "_unit_stride_slices", False))
                    tail = torch.arange(pad, device=position_ids.device, dtype=position_ids.dtype)
                    position_ids = torch.cat([position_ids, tail.expand(position_ids.shape[0], -1)], dim=1)
                    if prev_slices is not None:
                        position_ids._sequence_slices = (*prev_slices, (valid_len, valid_len + pad))
                        if prev_unit_stride:
                            position_ids._unit_stride_slices = True
                shard = SequenceShard(
                    group=ps.cp_group, rank=ps.cp_rank, size=ps.cp_size, position_ids=position_ids, valid_len=valid_len
                )
                if ngram_embeds is not None:
                    sharded_ngram: list[torch.Tensor] = []
                    for rows in ngram_embeds:
                        if rows.shape[1] == shard.local_len and shard.local_len != valid_len:
                            sharded_ngram.append(rows)
                        else:
                            padded_rows = (
                                torch.cat([rows, rows.new_zeros((rows.shape[0], pad, *rows.shape[2:]))], dim=1)
                                if pad
                                else rows
                            )
                            sharded_ngram.append(shard.local_rows(padded_rows))
                    ngram_embeds = sharded_ngram
                local_position_ids = shard.local_rows(position_ids)
                self._sequence_shard = shard
                kwargs["sequence_shard"] = shard
                if emit_draft:
                    self._dspark_handoff = {
                        "inputs_embeds": local_embeds,
                        "position_ids": local_position_ids,
                        "image_mask": None,
                        "sequence_shard": shard,
                        "pack_shape": inputs_embeds_shape,
                        "sample_seqlens": resolved_seqlens,
                    }
                else:
                    self._dspark_handoff = None
                return dict(
                    inputs_embeds=local_embeds,
                    position_ids=local_position_ids,
                    ngram_embeds=ngram_embeds,
                    image_mask=None,
                    **kwargs,
                )
            gather_sp_sharded_groups(modality_groups(conversation_list), ps.sp_group, meta_list_keys=("deepstack",))

        inputs_embeds, _, position_ids, inputs_embeds_shape = pack_llm_conversations_for_forward(
            conversation_list, self.device
        )
        if self.training:
            inputs_embeds = fold_dummy_anchors(inputs_embeds, conversation_list)
        image_mask = build_packed_image_mask(conversation_list, self.device)

        self._conversation_carrier = conversation_list
        self._pack_inputs_embeds_shape = inputs_embeds_shape

        ngram_embeds = self._align_ngram_embeds(ngram_embeds, inputs_embeds.shape[1])

        # This rank's own per-sample lengths, computed directly on CPU from the
        # conversation carrier items that built ``position_ids`` to avoid a
        # synchronous GPU ``nonzero()`` + DtoH ``.tolist()`` stall.
        sample_seqlens: list[int] = []
        seq_slices: list[tuple[int, int]] = []
        offset = 0
        for sample in conversation_list or []:
            slen = sum(int(item.value.size(0)) for item in sample if not item.is_dummy)
            if slen > 0:
                sample_seqlens.append(slen)
                seq_slices.append((offset, offset + slen))
                offset += slen
        if sample_seqlens and offset == inputs_embeds.shape[1]:
            self.metric_meter_set_seqlens("forward", sample_seqlens)
            position_ids._sequence_slices = tuple(seq_slices)
            position_ids._unit_stride_slices = True
            resolved_seqlens = sample_seqlens
        else:
            (cu_seq_lens_q, _), _ = prepare_fa_kwargs_from_position_ids(position_ids)
            resolved_seqlens = [int(s) for s in valid_seqlens_from_cu_seqlens(cu_seq_lens_q).tolist()]
            self.metric_meter_set_seqlens("forward", resolved_seqlens)

        ps = get_parallel_state()
        if ps.cp_size > 1:
            inputs_embeds, position_ids, ngram_embeds, image_mask, self._sequence_shard = shard_packed_row(
                inputs_embeds, position_ids, ngram_embeds, image_mask, ps.cp_group, ps.cp_rank, ps.cp_size
            )
            kwargs["sequence_shard"] = self._sequence_shard

        if emit_draft:
            self._dspark_handoff = {
                "inputs_embeds": inputs_embeds,
                "position_ids": position_ids,
                "image_mask": image_mask,
                "sequence_shard": self._sequence_shard,
                "pack_shape": inputs_embeds_shape,
                "sample_seqlens": resolved_seqlens,
            }
        else:
            self._dspark_handoff = None

        return dict(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            ngram_embeds=ngram_embeds,
            image_mask=image_mask,
            **kwargs,
        )

    def _align_ngram_embeds(
        self,
        ngram_embeds: list[torch.Tensor] | None,
        packed_length: int,
    ) -> list[torch.Tensor] | None:
        """Check the n-gram rows against the row they will be indexed alongside.

        The rows are positional: entry ``t`` is the memory for token ``t`` of the
        packed sequence. A length mismatch means the ngram node saw a different
        packing than this one did, which pairs every token past the divergence
        with another token's memory -- a wrong answer with the right shape at
        every layer that reads it.
        """
        if ngram_embeds is None:
            return None
        from ......distributed.parallel_state import is_parallel_state_initialized

        cp_local_length: int | None = None
        if is_parallel_state_initialized():
            ps = get_parallel_state()
            if ps.cp_size > 1:
                full_len = packed_length + (-packed_length % ps.cp_size)
                cp_local_length = full_len // ps.cp_size
        aligned = []
        for index, rows in enumerate(ngram_embeds):
            if rows.shape[1] != packed_length and (cp_local_length is None or rows.shape[1] != cp_local_length):
                raise ValueError(
                    f"ngram_embeds[{index}] covers {rows.shape[1]} positions but the packed row has "
                    f"{packed_length}. The deepseek_v41_ngram node must be given the same conversation "
                    "packing as this one; the rows are positional and a mismatch silently pairs each "
                    "token with another token's n-gram memory."
                )
            aligned.append(rows.to(self.device))
        return aligned

    @post_forward("forward")
    def forward_post(self, **outputs: Any) -> dict[str, Any]:
        hidden_states = outputs["hidden_states"]
        conversation = self._conversation_carrier
        pack_shape = self._pack_inputs_embeds_shape
        shard = self._sequence_shard
        dspark_handoff = self._dspark_handoff
        self._conversation_carrier = None
        self._pack_inputs_embeds_shape = None
        self._sequence_shard = None
        self._dspark_handoff = None

        if shard is not None and not get_parallel_state().skip_sp_gather_between_modules:
            # Every CP rank scores the full row downstream, so each one needs
            # all of it back. The gather's summed backward is the size-times
            # convention FSDP's division by dp * sp undoes.
            hidden_states = shard.gather(hidden_states).narrow(1, 0, shard.valid_len)

        if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
            hidden_states = hidden_states.squeeze(0)

        ps = get_parallel_state()
        use_sharded_scatter = shard is not None and ps.skip_sp_gather_between_modules
        lengths = pack_shape.prod(-1).tolist()
        if use_sharded_scatter:
            scatter_llm_hidden_states(
                conversation,
                split_sp_sharded_tensor(hidden_states, lengths, ps.sp_rank, ps.sp_size),
            )
        else:
            scatter_llm_hidden_states(conversation, unflatten(hidden_states, pack_shape))

        forwarded: dict[str, Any] = {"conversation_list": conversation}
        if outputs.get("draft_hiddens") is not None and dspark_handoff is not None:
            dspark_handoff["draft_hiddens"] = outputs["draft_hiddens"]
            forwarded["dspark_inputs"] = dspark_handoff
        # OmniModel collects ``_loss`` and ``_loss_tokens``. Leaving the KL
        # tensors on the batch would hand them to ``text_encoder.decode`` as
        # unexpected kwargs; folding here is how the indexer gets a gradient at
        # all -- top-k does not backprop into the scores it ranked.
        kl_loss, kl_tokens = self._fold_and_reduce_indexer_kl(outputs, shard, ps)
        if kl_loss is not None:
            forwarded["_loss"] = {"indexer_kl_loss": kl_loss}
            if kl_tokens is not None:
                forwarded["_loss_tokens"] = {"indexer_kl_loss": kl_tokens}
        return forwarded

    @packed_pre_forward("forward")
    def packed_forward_pre(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        ngram_embeds: list[torch.Tensor] | None = None,
        image_mask: torch.Tensor | None = None,
        image_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        ps = get_parallel_state()
        embeds = ensure_packed_batch_dim(inputs_embeds.to(self.device, non_blocking=True))
        pos = position_ids.to(self.device, non_blocking=True)
        if pos.dim() == 1:
            pos = pos.unsqueeze(0)
        valid_len = int(pos.shape[1])

        if image_mask is not None:
            mask = image_mask.to(self.device, dtype=torch.bool, non_blocking=True)
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
        else:
            mask = None

        if cu_seqlens is not None:
            cu = cu_seqlens.reshape(-1)
            sample_seqlens = [int(s) for s in (cu[1:] - cu[:-1]).tolist()]
        else:
            (cu_seq_lens_q, _), _ = prepare_fa_kwargs_from_position_ids(pos)
            sample_seqlens = [
                int(s) for s in valid_seqlens_from_cu_seqlens(cu_seq_lens_q, tail_padding_length=0).tolist()
            ]
        self.metric_meter_set_seqlens("forward", sample_seqlens)
        pos._sequence_slices = _seq_slices_from_lengths(sample_seqlens)

        ngram_embeds = self._align_ngram_embeds(ngram_embeds, valid_len)

        if ps.cp_size > 1:
            pad = -valid_len % ps.cp_size
            if pad:
                tail = torch.arange(pad, device=pos.device, dtype=pos.dtype)
                seq_slices = getattr(pos, "_sequence_slices", None)
                pos = torch.cat([pos, tail.expand(pos.shape[0], -1)], dim=1)
                if seq_slices is not None:
                    pos._sequence_slices = (*seq_slices, (valid_len, valid_len + pad))
            shard = SequenceShard(
                group=ps.cp_group, rank=ps.cp_rank, size=ps.cp_size, position_ids=pos, valid_len=valid_len
            )
            full_embeds = not ps.skip_sp_gather_between_modules
            if image_embeds is not None and mask is not None and full_embeds:
                embeds = masked_scatter_embeds(embeds, mask, image_embeds)
            if full_embeds:
                if pad:
                    embeds = torch.cat([embeds, embeds.new_zeros((embeds.shape[0], pad, embeds.shape[2]))], dim=1)
                embeds = shard.local_rows(embeds)
            if mask is not None:
                full_mask = torch.cat([mask, mask.new_zeros((mask.shape[0], pad))], dim=1) if pad else mask
                local_mask = shard.local_rows(full_mask)
                if image_embeds is not None and not full_embeds:
                    n_before = int(full_mask[:, : shard.start].sum().item())
                    k_local = int(local_mask.sum().item())
                    flat_img = image_embeds.reshape(-1, image_embeds.size(-1))
                    embeds = masked_scatter_embeds(embeds, local_mask, flat_img[n_before : n_before + k_local])
                mask = local_mask
            if ngram_embeds is not None:
                sharded_ngram: list[torch.Tensor] = []
                for rows in ngram_embeds:
                    if rows.shape[1] == shard.local_len and shard.local_len != valid_len:
                        sharded_ngram.append(rows)
                    else:
                        padded_rows = (
                            torch.cat([rows, rows.new_zeros((rows.shape[0], pad, *rows.shape[2:]))], dim=1)
                            if pad
                            else rows
                        )
                        sharded_ngram.append(shard.local_rows(padded_rows))
                ngram_embeds = sharded_ngram
            local_pos = shard.local_rows(pos)
            self._sequence_shard = shard
            return dict(
                inputs_embeds=embeds,
                position_ids=local_pos,
                ngram_embeds=ngram_embeds,
                image_mask=mask,
                sequence_shard=shard,
            )

        if image_embeds is not None and mask is not None:
            embeds = masked_scatter_embeds(embeds, mask, image_embeds)

        self._sequence_shard = None
        return dict(
            inputs_embeds=embeds,
            position_ids=pos,
            ngram_embeds=ngram_embeds,
            image_mask=mask,
        )

    @packed_post_forward("forward")
    def packed_forward_post(self, **outputs: Any) -> dict[str, Any]:
        hidden_states = outputs["hidden_states"]
        shard = self._sequence_shard
        self._sequence_shard = None
        ps = get_parallel_state()

        if shard is not None:
            if not ps.skip_sp_gather_between_modules:
                hidden_states = shard.gather(hidden_states).narrow(1, 0, shard.valid_len)
            else:
                valid_rows = sp_valid_in_window(shard.valid_len, shard.rank, shard.size)
                hidden_states = hidden_states.narrow(1, 0, valid_rows)

        forwarded: dict[str, Any] = {PACKED_HIDDEN: ensure_packed_batch_dim(hidden_states)}
        kl_loss, kl_tokens = self._fold_and_reduce_indexer_kl(outputs, shard, ps)
        if kl_loss is not None:
            forwarded["_loss"] = {"indexer_kl_loss": kl_loss}
            if kl_tokens is not None:
                forwarded["_loss_tokens"] = {"indexer_kl_loss": kl_tokens}
        return forwarded

    @staticmethod
    def _indexer_loss_reduce_group(ps: Any, shard: SequenceShard | None = None) -> Any:
        if ps.fsdp_group is not None:
            return ps.fsdp_group
        if shard is not None:
            return shard.group
        if getattr(ps, "cp_size", 1) > 1 and getattr(ps, "cp_group", None) is not None:
            return ps.cp_group
        return getattr(ps, "sp_group", None) if getattr(ps, "sp_enabled", False) else None

    def _fold_and_reduce_indexer_kl(
        self,
        outputs: dict[str, Any],
        shard: SequenceShard | None,
        ps: Any,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        total = outputs.get("indexer_kl_total")
        coef = self.config.dsa_indexer_loss_coef
        if total is None or coef <= 0:
            return None, None
        query_tokens = int(outputs.get("indexer_query_tokens") or 0)
        if shard is not None:
            batch = max(query_tokens // shard.valid_len, 1) if shard.valid_len > 0 else 1
            local_kl = total / shard.size
            local_tokens = batch * max(0, min(shard.end, shard.valid_len) - shard.start)
        else:
            local_kl = total
            local_tokens = query_tokens

        reduce_group = self._indexer_loss_reduce_group(ps, shard)
        local_tokens_t = torch.tensor(local_tokens, device=local_kl.device, dtype=torch.int64)
        if reduce_group is not None and dist.is_available() and dist.is_initialized():
            local_mean = coef * (local_kl / local_tokens_t.clamp_min(1))
            kl_loss = reduce_sequence_parallel_loss(local_mean, local_tokens_t, group=reduce_group)
            return kl_loss, local_tokens_t.detach().clone()

        kl_loss = fold_indexer_kl_loss(outputs, coef)
        return kl_loss, local_tokens_t

    def count_loss_tokens(
        self,
        method: str,
        micro_batches: Sequence[Mapping[str, Any]],
    ) -> dict[str, torch.Tensor]:
        """Pre-count window ``indexer_kl_loss`` query tokens across ``micro_batches``."""
        if method != "forward" or not self.config.dsa_indexer_loss or self.config.dsa_indexer_loss_coef <= 0:
            return {}
        ps = get_parallel_state()
        local_total = 0
        for mb in micro_batches:
            conv = mb.get("conversation_list")
            if conv is not None:
                valid_len = sum(item_token_len(part) for sample in conv for part in sample if not part.is_dummy)
            elif mb.get("position_ids") is not None:
                valid_len = int(mb["position_ids"].shape[-1])
            elif mb.get("input_ids") is not None:
                valid_len = int(mb["input_ids"].reshape(-1).numel())
            else:
                valid_len = 0
            if ps.cp_size > 1:
                local_total += sp_valid_in_window(valid_len, ps.cp_rank, ps.cp_size)
            else:
                local_total += valid_len
        tokens = torch.tensor(local_total, device=self.device, dtype=torch.int64)
        reduce_group = self._indexer_loss_reduce_group(ps)
        if reduce_group is not None and dist.is_available() and dist.is_initialized():
            dist.all_reduce(tokens, op=dist.ReduceOp.SUM, group=reduce_group)
        return {"indexer_kl_loss": tokens}


class MeterMixin(MetricMeterMixin):
    """Per-module training meter.

    V4.1's attention is **linear** in sequence length, not quadratic: every query
    attends to ``sliding_window`` raw entries plus at most ``index_topk``
    compressed ones, regardless of how long the sequence is. Reusing the dense
    backbones' ``12 * seqlen^2 * ...`` term would report an MFU that grows with
    context on a model whose cost does not -- at 32k tokens and the released
    settings it overstates the attention term by more than an order of magnitude.

    The indexer is the one term that does grow with the square, and only on the
    ``index_source_layer_ids``: scoring every query against every reachable
    compressed slot is ``S * (S / ratio)`` before the top-k. That is why it is
    counted separately rather than folded into the attention.
    """

    config: DeepseekV41LlmConfig

    def estimate_flops(self, seqlens: list[int]) -> float:
        config = self.config
        hidden = config.hidden_size
        heads = config.num_attention_heads
        head_dim = config.head_dim
        layers = config.num_hidden_layers

        # Per-token linear work, per layer.
        attn_linear = (
            hidden * config.q_lora_rank  # wq_a
            + config.q_lora_rank * heads * head_dim  # wq_b
            + hidden * head_dim  # wkv
            + heads * head_dim * config.o_lora_rank  # wo_a, block-diagonal
            + config.o_groups * config.o_lora_rank * hidden  # wo_b
        )
        # Routed experts cost only the activated ones; the shared expert runs for
        # every token; the router projects to every expert.
        moe = (
            config.num_experts_per_tok * 3 * hidden * config.moe_intermediate_size
            + config.n_shared_experts * 3 * hidden * config.moe_intermediate_size
            + hidden * config.n_routed_experts
        )
        # Both mHC sites project the flattened hc_mult stream once per token.
        mhc = 2 * (2 + config.hc_mult) * config.hc_mult * config.hc_mult * hidden
        per_token = (attn_linear + moe + mhc) * layers

        # The Engram connections, on their layers only.
        n_hash_cols = (config.engram_max_ngram_size - 1) * config.engram_n_heads
        per_token += (
            len(config.engram_layer_ids) * n_hash_cols * config.engram_head_dim * hidden * (config.hc_mult + 1)
        )

        tokens = sum(seqlens)
        dense_flops = 6 * per_token * tokens

        # Sparse attention: a bounded number of KV entries per query, so linear.
        attended = config.sliding_window + config.index_topk
        attn_flops = 12 * tokens * attended * head_dim * heads * layers

        # The eager indexer, on its own layers: S queries x S/ratio slots.
        ratios = [r for r in config.compress_ratios[:layers] if r > 0]
        mean_ratio = (sum(ratios) / len(ratios)) if ratios else 1.0
        index_pairs = sum(s * s / mean_ratio for s in seqlens)
        indexer_flops = (
            12 * index_pairs * config.index_head_dim * config.index_n_heads * len(config.index_source_layer_ids)
        )

        return (dense_flops + attn_flops + indexer_flops) / 1e12

    def get_parallel_plan(self) -> ParallelPlan:
        # fqns are module-local: the stack lives under ``self.model``, which is the
        # bare backbone rather than another ``ForCausalLM`` wrapper. DSpark / MTP
        # experts live on ``deepseek_v41_mtp`` with their own parallel plan.
        ep_plan = {
            "model.layers.*.mlp.experts.gate_up_proj": Shard(0),
            "model.layers.*.mlp.experts.down_proj": Shard(0),
        }
        # A quantized expert weight is two tensors, and both are indexed by the
        # expert on dim 0. Sharding the slab without its scales would leave
        # ~15.6 GiB of scales replicated on every rank -- enough, together with
        # the n-gram tables, to put eight H20s over their 97 GiB.
        #
        # Added only when they exist. A bf16 training module has no scale
        # Parameters -- the load converter spent them -- and a plan entry that
        # resolves to nothing is exactly what a stale prefix looks like -- the
        # thing `test_plan_fqns_resolve_against_the_real_module_tree` exists to
        # catch.
        if quantized_storage_dtype(self.config) is not None:
            ep_plan["model.layers.*.mlp.experts.gate_up_proj_scale"] = Shard(0)
            ep_plan["model.layers.*.mlp.experts.down_proj_scale"] = Shard(0)
        return ParallelPlan(extra_parallel_plan={"ep": ep_plan})


class DeepseekV41Llm(TrainingMixin, MeterMixin, BaseMixin, PretrainedOmniModule):
    """``deepseek_v41_llm`` -- the CED backbone as an OmniModule."""

    config_class = DeepseekV41LlmConfig
    supports_sp_sharded_handoff = True
    base_model_prefix = "deepseek_v41_llm"
    main_input_name = "inputs_embeds"
    _no_split_modules = ["DeepseekV41DecoderLayer"]
    supports_gradient_checkpointing = True

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        return attn_implementation

    @staticmethod
    def _create_checkpoint_tensor_converter(model: DeepseekV41Llm):
        from ..checkpoint_tensor_converter import create_deepseek_v41_llm_checkpoint_tensor_converter

        return create_deepseek_v41_llm_checkpoint_tensor_converter(model)

    def __init__(self, config: DeepseekV41LlmConfig) -> None:
        validate_deepinfer_gemm_ops(config)
        super().__init__(config)
        self.config = config
        self.model = DeepseekV41Backbone(config)
        self._decode_cache: Any = None
        self._next_position: int = 0
        self._emitted_tokens: int = 0
        self.post_init()

    def get_decoder(self) -> nn.Module:
        return self.model

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, **kwargs) -> None:
        checkpoint_kwargs = dict(gradient_checkpointing_kwargs or {})
        if checkpoint_kwargs.get("use_reentrant"):
            raise ValueError(
                "deepseek_v41_llm does not support reentrant gradient checkpointing because layers return "
                "IndexerLossTerms and publish shared compressed KV state across layers. "
                "Set model.accelerator.gradient_checkpointing.enable_reentrant=False."
            )
        checkpoint_kwargs["use_reentrant"] = False
        super().gradient_checkpointing_enable(gradient_checkpointing_kwargs=checkpoint_kwargs, **kwargs)

    def _init_weights(self, module: nn.Module) -> None:
        if getattr(module, "is_quantized", False):
            return
        super()._init_weights(module)
        init_deepseek_v41_module_weights(module, self.config.initializer_range)

    def get_input_embeddings(self) -> nn.Module:
        raise NotImplementedError(
            "deepseek_v41_llm holds no token embedding: it lives in deepseek_v41_text_encoder, which also "
            "serves the DSpark draft stages. This module takes inputs_embeds."
        )

    def set_input_embeddings(self, value: nn.Module) -> None:
        raise NotImplementedError(
            "deepseek_v41_llm holds no token embedding; set it on deepseek_v41_text_encoder instead."
        )

    def freeze_model(self) -> None:
        trainable = self._trainable_backbone_layer_ids()
        if trainable is None:
            return
        for layer_idx, layer in enumerate(self.model.layers):
            if layer_idx not in trainable:
                layer.requires_grad_(False)
        last = self.config.num_hidden_layers - 1
        if last not in trainable:
            self.model.norm.requires_grad_(False)

    def _trainable_backbone_layer_ids(self) -> set | None:
        if self.config.trainable_layer_ids is not None:
            return set(self.config.trainable_layer_ids)
        n = self.config.n_trainable_layers
        if n is None:
            return None
        return set(range(n))

    def forward(  # type: ignore[override]
        self,
        inputs_embeds: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        ngram_embeds: list[torch.Tensor] | None = None,
        image_mask: torch.Tensor | None = None,
        return_draft_hiddens: bool | None = None,
        sequence_shard: SequenceShard | None = None,
        capture: list[DeepseekV41AttentionCache] | None = None,
        capture_seq_len: int | None = None,
        decode_cache: Any = None,
        decode_position: int | None = None,
        return_rollback: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        if inputs_embeds is None:
            raise ValueError("deepseek_v41_llm requires inputs_embeds; it holds no token embedding.")
        if position_ids is None:
            raise ValueError(
                "deepseek_v41_llm requires position_ids: they carry the packed sample boundaries, and "
                "assuming a single arange here would compress across them."
            )
        if return_draft_hiddens is None:
            return_draft_hiddens = bool(
                self.config.emit_draft_hiddens
                and self.config.dspark_target_layer_ids
                and self.config.dspark_block_size > 0
            )
        return self.model(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            ngram_embeds=ngram_embeds,
            image_mask=image_mask,
            capture=capture,
            capture_seq_len=capture_seq_len,
            return_draft_hiddens=return_draft_hiddens,
            shard=sequence_shard,
            decode_cache=decode_cache,
            decode_position=decode_position,
            return_rollback=return_rollback,
        )

    def reset_local_inference_state(self) -> None:
        return

    def reset_global_inference_state(self) -> None:
        self.reset_local_inference_state()
        self._decode_cache = None
        self._next_position = 0
        self._emitted_tokens = 0

    def generate(
        self,
        conversation_list: list[ConversationItem] | None = None,
        ngram_embeds: list[torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if getattr(self, "_decode_cache", None) is None:
            return self._prefill(conversation_list, ngram_embeds)
        return self._step(conversation_list, ngram_embeds, kwargs)

    def _prefill(
        self,
        conversation_list: list[ConversationItem],
        ngram_embeds: list[torch.Tensor] | None,
    ) -> dict[str, Any]:
        """One batched backbone forward, capturing the decode caches from it."""
        inputs_embeds, _, position_ids, _ = pack_llm_conversations_for_forward([conversation_list], self.device)
        if inputs_embeds.shape[1] == 0:
            raise ValueError("deepseek_v41_llm was asked to prefill an empty conversation.")
        image_mask = build_packed_image_mask([conversation_list], self.device)

        orig_len = int(inputs_embeds.shape[1])
        position_ids._sequence_slices = ((0, orig_len),)
        decode_cache = DeepseekV41DecodeCache.empty(self.config)
        should_emit_draft = self._should_emit_draft
        # Full-prompt prefill keeps every retained query's full causal sliding window so
        # subsequent decode matches full-prompt reference prefill.
        outputs = self.forward(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            ngram_embeds=ngram_embeds,
            image_mask=image_mask,
            return_draft_hiddens=should_emit_draft,
            capture=decode_cache.layers,
            capture_seq_len=orig_len,
        )
        hidden_states = outputs["hidden_states"][:, :orig_len]
        if hidden_states.numel() and not torch.isfinite(hidden_states).all():
            raise RuntimeError(
                "batched prefill produced non-finite hidden states: "
                f"shape={tuple(hidden_states.shape)} dtype={hidden_states.dtype}"
            )
        draft_hiddens = outputs.get("draft_hiddens") if should_emit_draft else None
        prefill_positions = None
        if draft_hiddens:
            seed_width = int(draft_hiddens[0].shape[1])
            prefill_positions = position_ids[:, -seed_width:]
        decode_cache.position = orig_len
        self._decode_cache = decode_cache
        self._emitted_tokens = 0
        self._next_position = orig_len
        emitted = self._emit(conversation_list, hidden_states)
        emitted["dspark_prefill_hiddens"] = draft_hiddens
        emitted["dspark_prefill_positions"] = prefill_positions
        return emitted

    @property
    def _should_emit_draft(self) -> bool:
        return bool(self.config.dspark_target_layer_ids) and int(self.config.dspark_block_size) > 0

    def _prefill_per_position(
        self,
        conversation_list: list[ConversationItem],
        ngram_embeds: list[torch.Tensor] | None,
    ) -> dict[str, Any]:
        """Step the prompt one token at a time (reference implementation for batched capture)."""
        inputs_embeds, _, _, _ = pack_llm_conversations_for_forward([conversation_list], self.device)
        image_mask = build_packed_image_mask([conversation_list], self.device)

        decode_cache = DeepseekV41DecodeCache.empty(self.config)
        hidden_states = None
        batch = inputs_embeds.shape[0]
        for position in range(inputs_embeds.shape[1]):
            pos_ids = torch.full((batch, 1), position, device=inputs_embeds.device, dtype=torch.long)
            outputs = self.forward(
                inputs_embeds=inputs_embeds[:, position : position + 1],
                position_ids=pos_ids,
                ngram_embeds=None if ngram_embeds is None else [e[:, position : position + 1] for e in ngram_embeds],
                image_mask=None if image_mask is None else image_mask[:, position : position + 1],
                return_draft_hiddens=False,
                decode_cache=decode_cache,
                decode_position=position,
                return_rollback=False,
            )
            hidden_states = outputs["hidden_states"]
        if hidden_states is None:
            raise ValueError("deepseek_v41_llm was asked to prefill an empty conversation.")
        self._decode_cache = decode_cache
        self._emitted_tokens = 0
        self._next_position = int(inputs_embeds.shape[1])
        return self._emit(conversation_list, hidden_states)

    def _step(
        self,
        conversation_list: list[ConversationItem],
        ngram_embeds: list[torch.Tensor] | None,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        tail = conversation_list[-1]
        if tail.type != "output":
            raise ValueError(
                f"deepseek_v41_llm expected the carrier to end on an 'output' item, found '{tail.type}'. "
                "The text encoder writes the sampled token's embedding onto that item; a different tail "
                "means the FSM body ran the two in the wrong order."
            )

        inputs_embeds, ngram_embeds = self._this_step_inputs(tail, ngram_embeds)
        n_tokens = int(inputs_embeds.shape[1])
        spec_ids = tail.meta.get("dspark_spec_ids")
        ngram_commit: Callable[[int], None] | None = kwargs.get("dspark_ngram_commit")
        step_position = self._next_position
        should_emit_draft = self._should_emit_draft
        gen_kwargs = kwargs.get("generation_kwargs") or {}
        max_new_tokens_raw = gen_kwargs.get("max_new_tokens")
        max_new_tokens = 2048 if max_new_tokens_raw is None else int(max_new_tokens_raw)
        remaining_budget = max(1, max_new_tokens - int(getattr(self, "_emitted_tokens", 0)))

        if n_tokens == 1 or spec_ids is None or remaining_budget <= 1:
            pos_ids = torch.full(
                (inputs_embeds.shape[0], 1), step_position, device=inputs_embeds.device, dtype=torch.long
            )
            fwd_out = self.forward(
                inputs_embeds=inputs_embeds[:, :1],
                position_ids=pos_ids,
                ngram_embeds=self._token_ngram(ngram_embeds, 0),
                image_mask=None,
                return_draft_hiddens=should_emit_draft,
                decode_cache=self._decode_cache,
                decode_position=step_position,
                return_rollback=False,
            )
            hidden_states = fwd_out["hidden_states"]
            draft_hiddens = fwd_out.get("draft_hiddens") if should_emit_draft else None
            accepted = 1
            rejected_sample = None
            verified_block = False
            self._next_position += 1
        else:
            accepted, hidden_states, rejected_sample, draft_hiddens = self._verify_block(
                inputs_embeds,
                ngram_embeds,
                spec_ids,
                kwargs.get("dspark_sample_hiddens"),
                kwargs.get("dspark_sampling") or {},
                remaining_budget=remaining_budget,
                return_draft_hiddens=should_emit_draft,
            )
            self._fill_spec_embeds(tail, inputs_embeds, accepted)
            verified_block = True

        self._emitted_tokens = int(getattr(self, "_emitted_tokens", 0)) + accepted

        if ngram_commit is not None:
            ngram_commit(accepted)

        outputs = self._emit(conversation_list, hidden_states)
        if rejected_sample is not None:
            conversation_list[-1].meta["dspark_sampled_id"] = rejected_sample
        else:
            conversation_list[-1].meta.pop("dspark_sampled_id", None)
        last_id = tail.meta.get("input_ids")
        if last_id is not None:
            last_id = last_id.reshape(-1)[accepted - 1 : accepted]
        extras = None
        if spec_ids is not None and accepted > 1:
            extras = spec_ids.reshape(-1)[: accepted - 1]
        outputs["dspark_step"] = {
            "draft_hiddens": draft_hiddens,
            "position": step_position,
            "accepted": accepted,
            "verified_block": verified_block,
            "dspark_start_id": last_id,
            "dspark_accepted_ids": extras,
        }
        outputs["dspark_accepted_ids"] = extras
        return outputs

    def _verify_block(
        self,
        inputs_embeds: torch.Tensor,
        ngram_embeds: list[torch.Tensor] | None,
        spec_ids: torch.Tensor | None,
        sample_hiddens: Callable[[torch.Tensor, dict[str, Any]], list[int]] | None,
        sampling: dict[str, Any],
        *,
        remaining_budget: int | None = None,
        return_draft_hiddens: bool = False,
    ) -> tuple:
        """Run K draft tokens in one batched backbone pass, keep the AR prefix, roll the KV back on the first miss."""
        batch, n_tokens = inputs_embeds.shape[:2]
        position = self._next_position
        spec = [] if spec_ids is None else [int(token) for token in spec_ids.reshape(-1).tolist()]
        max_verify = min(n_tokens, len(spec) + 1) if (spec and sample_hiddens is not None) else 1
        if remaining_budget is not None:
            max_verify = min(max_verify, max(1, int(remaining_budget)))

        if max_verify == 1:
            pos_ids = torch.full((batch, 1), position, device=inputs_embeds.device, dtype=torch.long)
            fwd_out = self.forward(
                inputs_embeds=inputs_embeds[:, :1],
                position_ids=pos_ids,
                ngram_embeds=self._token_ngram(ngram_embeds, 0),
                image_mask=None,
                return_draft_hiddens=return_draft_hiddens,
                decode_cache=self._decode_cache,
                decode_position=position,
                return_rollback=False,
            )
            hidden = fwd_out["hidden_states"]
            draft_hiddens = fwd_out.get("draft_hiddens") if return_draft_hiddens else None
            self._next_position = position + 1
            return 1, hidden, None, draft_hiddens

        block_embeds = inputs_embeds[:, :max_verify]
        block_ngram = None if ngram_embeds is None else [row[:, :max_verify] for row in ngram_embeds]
        block_pos = (
            (position + torch.arange(max_verify, device=inputs_embeds.device, dtype=torch.long))
            .unsqueeze(0)
            .expand(batch, max_verify)
        )
        fwd_out = self.forward(
            inputs_embeds=block_embeds,
            position_ids=block_pos,
            ngram_embeds=block_ngram,
            image_mask=None,
            return_draft_hiddens=return_draft_hiddens,
            decode_cache=self._decode_cache,
            decode_position=position,
            return_rollback=True,
        )
        all_hiddens = fwd_out["hidden_states"]
        finalize_accepted = fwd_out["finalize_accepted"]
        draft_hiddens = fwd_out.get("draft_hiddens") if return_draft_hiddens else None
        assert sample_hiddens is not None
        sampled_list = sample_hiddens(all_hiddens[:, : max_verify - 1], sampling)
        accepted = 1
        rejected_sample: int | None = None
        for index, sampled in enumerate(sampled_list):
            if sampled != spec[index]:
                rejected_sample = sampled
                break
            accepted = index + 2

        finalize_accepted(accepted)
        self._next_position = position + accepted
        return accepted, all_hiddens[:, accepted - 1 : accepted], rejected_sample, draft_hiddens

    def _fill_spec_embeds(self, tail: ConversationItem, inputs_embeds: torch.Tensor, accepted: int) -> None:
        """Point DSpark's next draft at the last verified token, not the first of the block."""
        block = tail.meta.get("dspark_embeds")
        if block is None or accepted <= 1:
            return
        last = inputs_embeds[:, accepted - 1]
        noise = tail.meta.get("dspark_noise_embed")
        if not torch.is_tensor(block):
            return
        if block.dim() == 2:
            block = block.unsqueeze(0)
        filled = last.unsqueeze(1).expand(-1, block.shape[1], -1).clone()
        if torch.is_tensor(noise) and block.shape[1] > 1:
            filled[:, 1:] = noise.reshape(1, 1, -1).expand(filled.shape[0], filled.shape[1] - 1, -1)
        tail.meta["dspark_embeds"] = filled.squeeze(0) if filled.shape[0] == 1 else filled

    @staticmethod
    def _token_ngram(ngram_embeds: list[torch.Tensor] | None, index: int) -> list[torch.Tensor] | None:
        if ngram_embeds is None:
            return None
        return [row[:, index : index + 1] for row in ngram_embeds]

    def _this_step_inputs(
        self,
        tail: ConversationItem,
        ngram_embeds: list[torch.Tensor] | None,
    ) -> tuple:
        """Embeddings and n-gram rows for *this* decode step, same width."""
        inputs_embeds = tail.value.to(self.device)
        if inputs_embeds.dim() == 1:
            inputs_embeds = inputs_embeds.view(1, 1, -1)
        elif inputs_embeds.dim() == 2:
            inputs_embeds = inputs_embeds.unsqueeze(0)

        n_tokens = int(inputs_embeds.shape[1])
        stored_ids = tail.meta.get("input_ids")
        if stored_ids is not None:
            n_tokens = min(n_tokens, int(stored_ids.reshape(-1).numel()))
        ngram_len = None if not ngram_embeds else int(ngram_embeds[0].shape[1])
        if ngram_len is not None:
            n_tokens = min(n_tokens, ngram_len)
        if n_tokens < 1:
            raise ValueError(
                "decode step has no tokens: "
                f"embeds={tuple(tail.value.shape)} ngram_len={ngram_len} "
                f"input_ids={None if stored_ids is None else int(stored_ids.numel())}"
            )
        if inputs_embeds.shape[1] != n_tokens:
            inputs_embeds = inputs_embeds[:, -n_tokens:]
        if ngram_embeds is not None and ngram_len != n_tokens:
            ngram_embeds = [row[:, -n_tokens:] for row in ngram_embeds]
        if tail.meta.get("dspark_spec_ids") is None and n_tokens > 1:
            inputs_embeds = inputs_embeds[:, -1:]
            ngram_embeds = None if ngram_embeds is None else [row[:, -1:] for row in ngram_embeds]
        return inputs_embeds, ngram_embeds

    def _emit(self, conversation_list: list[ConversationItem], hidden_states: torch.Tensor) -> dict[str, Any]:
        hidden = self._tail_hidden(hidden_states)
        if conversation_list and conversation_list[-1].type == "output":
            conversation_list[-1].value = hidden
        else:
            conversation_list.append(ConversationItem(type="output", value=hidden, role="assistant"))
        return {"conversation_list": conversation_list}

    @staticmethod
    def _tail_hidden(hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
            return hidden_states.squeeze(0)[-1:].contiguous()
        return hidden_states[:, -1:, :].contiguous()


def _seq_slices_from_lengths(sample_seqlens: Sequence[int]) -> tuple[tuple[int, int], ...]:
    """``(start, end)`` per sample over the packed row, from per-sample lengths."""
    slices: list[tuple[int, int]] = []
    offset = 0
    for length in sample_seqlens:
        slices.append((offset, offset + int(length)))
        offset += int(length)
    return tuple(slices)


def build_packed_image_mask(
    conversations: list[list[ConversationItem]],
    device: torch.device,
) -> torch.Tensor | None:
    """``[1, total]`` bool over the packed row, true inside an image span.

    Walks the conversation in the same order and with the same dummy-skipping as
    :func:`pack_llm_conversations_for_forward`, so the mask lines up with the
    embeddings by construction rather than by a length that happens to agree.

    Returns ``None`` for a text-only batch. That is not the same as an all-false
    mask to the consumers: both the router's bias select and the Engram gate's
    mask skip entirely on ``None``, and there is no point paying for either when
    no token is an image.
    """
    flags: list[torch.Tensor] = []
    saw_image = False
    for sample in conversations:
        for item in sample:
            if item.is_dummy:
                continue
            length = item.value.size(0)
            is_image = item.type == "image"
            saw_image |= is_image
            flags.append(torch.full((length,), is_image, dtype=torch.bool, device=device))
    if not saw_image:
        return None
    return torch.cat(flags).unsqueeze(0)


def fold_dummy_anchors(
    inputs_embeds: torch.Tensor,
    conversations: list[list[ConversationItem]],
) -> torch.Tensor:
    """Add ``0 * sum`` of every ``is_dummy`` item so its encoder stays in the backward.

    The packer skips dummy items, so without this a text-only micro-batch drops
    the ViT's output before the loss. The ViT's FSDP unit then never runs its
    backward on that rank while ranks holding a real image do, and the two sides
    wait on each other's collectives forever.

    ``sum``, not ``mean``: a dummy whose rows all fell outside this rank's CP
    window is 0 rows, and ``mean`` of that is NaN (``0.0 * NaN`` is still NaN).
    ``sum`` is 0.0 over no rows and keeps the encoder's grad_fn, so its FSDP
    reduce-scatter is still issued on every rank.
    """
    for sample in conversations:
        for item in sample:
            if not item.is_dummy or not isinstance(item.value, torch.Tensor):
                continue
            inputs_embeds = inputs_embeds + item.value.sum().to(inputs_embeds.device, inputs_embeds.dtype) * 0.0
    return inputs_embeds


def fold_indexer_kl_loss(outputs: dict[str, Any], coef: float) -> torch.Tensor | None:
    """Mean indexer KL, scaled by ``dsa_indexer_loss_coef``, or None when the objective is off.

    The backbone sums KL over query rows so each source layer's gradient does not
    depend on how many other layers built a term. The language-model loss is a
    mean, so the fold-in uses the same mean -- matching
    ``DeepseekV4ForCausalLM`` -- rather than adding a sum onto a mean.
    """
    total = outputs.get("indexer_kl_total")
    if total is None or coef <= 0:
        return None
    tokens = outputs.get("indexer_query_tokens")
    denom = 1 if not tokens else max(int(tokens), 1)
    return coef * (total / denom)


def shard_packed_row(
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    ngram_embeds: list[torch.Tensor] | None,
    image_mask: torch.Tensor | None,
    group: Any,
    rank: int,
    size: int,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor] | None, torch.Tensor | None, SequenceShard]:
    """Pad the packed row to a multiple of ``size`` and keep this rank's rows.

    Every CP rank holds the same packed row. The pad is appended as one more
    packed sample, positions restarting at zero: sample boundaries are read off
    the positions, so no real token can attend to it. Zeros at every pad
    position would instead make each pad token its own sample.
    """

    def pad_rows(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, x.new_zeros((x.shape[0], pad, *x.shape[2:]))], dim=1)

    valid_len = inputs_embeds.shape[1]
    pad = -valid_len % size
    seq_slices = getattr(position_ids, "_sequence_slices", None)
    unit_stride = bool(getattr(position_ids, "_unit_stride_slices", False))
    if pad:
        tail = torch.arange(pad, device=position_ids.device, dtype=position_ids.dtype)
        position_ids = torch.cat([position_ids, tail.expand(position_ids.shape[0], -1)], dim=1)
        if seq_slices is not None:
            position_ids._sequence_slices = (*seq_slices, (valid_len, valid_len + pad))
            if unit_stride:
                position_ids._unit_stride_slices = True
        inputs_embeds = pad_rows(inputs_embeds)
        image_mask = None if image_mask is None else pad_rows(image_mask)
    shard = SequenceShard(group=group, rank=rank, size=size, position_ids=position_ids, valid_len=valid_len)
    if ngram_embeds is not None:
        sharded_ngram: list[torch.Tensor] = []
        for rows in ngram_embeds:
            if rows.shape[1] == shard.local_len and shard.local_len != valid_len:
                sharded_ngram.append(rows)
            else:
                padded_rows = pad_rows(rows) if pad else rows
                sharded_ngram.append(shard.local_rows(padded_rows))
        ngram_embeds = sharded_ngram
    return (
        shard.local_rows(inputs_embeds),
        shard.local_rows(position_ids),
        ngram_embeds,
        None if image_mask is None else shard.local_rows(image_mask),
        shard,
    )


__all__ = [
    "COMPRESS_KV_FP4_GROUP",
    "INDEX_FP4_GROUP",
    "POST_MULTIPLIER",
    "QUANT_BLOCK_SIZE",
    "SCALE_DTYPE",
    "SCALE_FMT",
    "TOPK_NORM_EPS",
    "WINDOW_KV_FP8_BLOCK",
    "CompressionPlan",
    "DSparkConfidenceHead",
    "DSparkMarkovHead",
    "DeepseekV41Attention",
    "DeepseekV41AttentionCache",
    "DeepseekV41Backbone",
    "DeepseekV41Compressor",
    "DeepseekV41DecodeCache",
    "DeepseekV41DecoderLayer",
    "DeepseekV41EngramConnection",
    "DeepseekV41GroupedLinear",
    "DeepseekV41HyperConnection",
    "DeepseekV41Indexer",
    "DeepseekV41Linear",
    "DeepseekV41Llm",
    "DeepseekV41QuantizedExperts",
    "DeepseekV41RotaryEmbedding",
    "DeepseekV41SharedExpert",
    "DeepseekV41SparseMoeBlock",
    "DeepseekV41TopKRouter",
    "DeepseekV4Experts",
    "DeepseekV4GroupedLinear",
    "DeepseekV4MLP",
    "DeepseekV4RMSNorm",
    "DeepseekV4UnweightedRMSNorm",
    "IndexerLossTerms",
    "QuantizedWeightMixin",
    "SequenceShard",
    "SharedAttentionState",
    "apply_interleaved_rope",
    "build_compression_plans",
    "decode_backbone_block",
    "decode_backbone_step",
    "dispatch_linear",
    "engram_layer_order",
    "expand_to_streams",
    "expert_quant_dtype",
    "identity_pre_mix",
    "indexer_kl_terms",
    "init_deepseek_v41_module_weights",
    "is_quantized",
    "linear_quant_dtype",
    "main_window_indices",
    "make_grouped_linear",
    "make_linear",
    "mhc_collapse",
    "mhc_expand",
    "quantized_linear_pair",
    "require_fp32_pre_mix",
    "rotate_half_interleaved",
    "round_compress_kv",
    "round_index_act",
    "round_window_kv",
    "sequence_slices_from_positions",
    "trailing_partial_group",
    "update_decode_cache_and_indices",
]
