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

"""RL runtime configuration paired with Pretrain ``VeOmniArguments``."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass
class RLRuntimeConfig:
    """RL-specific runtime knobs layered on top of a Pretrain ``VeOmniArguments`` YAML.

    Keeping RL controls separate from the Pretrain YAML guarantees that model
    architecture, ops selection, parallelism, optimizer, and precision settings
    are reused verbatim between Pretrain and RL.
    """

    role: Literal["actor", "ref", "critic"] = field(
        default="actor",
        metadata={"help": "RL worker role: 'actor', 'ref', or 'critic'."},
    )
    router_replay_mode: Literal["disabled", "R2", "R3"] = field(
        default="disabled",
        metadata={"help": "MoE router replay mode: 'disabled', 'R2' (record/replay), or 'R3' (rollout replay)."},
    )
    monitor_expert_mismatch: bool = field(
        default=False,
        metadata={"help": "Record per-layer expert mismatch rate during router replay."},
    )
    use_fused_policy_head: bool = field(
        default=True,
        metadata={
            "help": "Use chunked fused policy head (chunk_logprobs / chunk_topk_distill) "
            "instead of materializing full [T, V] logits."
        },
    )
    chunk_logprobs_size: int = field(
        default=1024,
        metadata={"help": "Token chunk size for chunk_logprobs_function."},
    )
    temperature: float = field(
        default=1.0,
        metadata={"help": "Default sampling temperature dividing logits in policy head."},
    )
    compute_entropy: bool = field(
        default=True,
        metadata={"help": "Whether to return per-token policy entropy."},
    )
    reuse_sampling_mask: bool = field(
        default=False,
        metadata={"help": "Forward optional per-token sampling_mask into chunk_logprobs."},
    )
    enforce_moe_rl_invariants: bool = field(
        default=True,
        metadata={
            "help": "Disable router aux/load-balancing losses, token drop, and gating noise "
            "automatically on RL initialization."
        },
    )
    freeze_moe_gating: bool = field(
        default=True,
        metadata={"help": "Disable MoE gating EMA updates during RL when supported by the model."},
    )
    skip_mtp: bool = field(
        default=True,
        metadata={
            "help": "Skip auxiliary MTP layers during RL forward/backward and isolate them from FSDP "
            "while preserving their weights on HF export."
        },
    )
    enable_fp8_padding: bool = field(
        default=False,
        metadata={"help": "Align packed sequence length to lcm(sp_size, fp8_alignment) for FP8/TMA kernels."},
    )
    fp8_alignment: int = field(
        default=16,
        metadata={"help": "Token alignment multiple required by FP8/TMA kernels when enable_fp8_padding=True."},
    )
    pad_to_length: bool = field(
        default=False,
        metadata={"help": "Pad packed inputs up to a fixed bucket multiple to stabilize CUDA graphs / compile."},
    )
    pad_to_length_bucket: int = field(
        default=0,
        metadata={"help": "Bucket multiple for pad_to_length (0 = align to lcm(sp_size, fp8) only)."},
    )
    enable_microbatch_prefetch: bool = field(
        default=False,
        metadata={
            "help": "Use VeOmniRLTrainer's built-in depth-1 async CPU prefetcher in "
            "forward_minibatch/train_minibatch (leave False when an external orchestrator "
            "already supplies a prefetched iterator)."
        },
    )
    param_offload: bool = field(
        default=False,
        metadata={"help": "Manually offload model parameters to CPU outside active train/eval scopes."},
    )
    optimizer_offload: bool = field(
        default=False,
        metadata={"help": "Manually offload optimizer state tensors to CPU outside active train scopes."},
    )
    grad_offload: bool = field(
        default=False,
        metadata={"help": "Manually offload materialized gradients to CPU outside active train scopes."},
    )
    value_head_num_heads: int = field(
        default=1,
        metadata={"help": "Number of scalar value heads when role='critic'."},
    )
    parallel_state_name: str = field(
        default="base",
        metadata={"help": "Named ParallelState slot used by this RL trainer instance."},
    )
    extra_config: dict[str, Any] = field(
        default_factory=dict,
        metadata={"help": "Additional adapter-specific RL options."},
    )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> RLRuntimeConfig:
        if not data:
            return cls()
        known = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        extra: dict[str, Any] = dict(data.get("extra_config") or {})
        for key, value in data.items():
            if key == "extra_config":
                continue
            if key in known:
                kwargs[key] = value
            else:
                extra[key] = value
        if extra:
            kwargs["extra_config"] = extra
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: str | Path) -> RLRuntimeConfig:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if "rl" in raw and isinstance(raw["rl"], dict):
            raw = raw["rl"]
        return cls.from_dict(raw)
