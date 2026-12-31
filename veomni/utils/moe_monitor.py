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

"""Driver-attached router telemetry. No modeling imports or host reads in forward."""

from collections import defaultdict
from numbers import Integral
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist
import torch.nn as nn

from .device import get_device_type


@torch.library.custom_op("veomni::record_moe_expert_counts", mutates_args=("counts_table",))
def record_moe_expert_counts(
    counts_table: torch.Tensor, router_indices: torch.Tensor, active_flag: torch.Tensor, layer_slot: int
) -> None:
    """Scatter into a fixed-size row, skipping eager checkpoint recomputation."""
    if torch._C._current_graph_task_id() != -1:
        return
    indices = router_indices.reshape(-1).long()
    counts_table[layer_slot].scatter_add_(0, indices, active_flag.expand_as(indices))


@record_moe_expert_counts.register_fake
def _fake_record_moe_expert_counts(
    counts_table: torch.Tensor, router_indices: torch.Tensor, active_flag: torch.Tensor, layer_slot: int
) -> None:
    return None


# Keep the driver activation API for external engines. Compiled hooks capture
# only tensors, the extractor and a fixed slot, never this Python singleton.
_active_monitor: Optional["MoERouterMonitor"] = None


def get_active_monitor() -> Optional["MoERouterMonitor"]:
    return _active_monitor


def set_active_monitor(monitor: Optional["MoERouterMonitor"]) -> None:
    global _active_monitor
    old, _active_monitor = _active_monitor, monitor
    if old is not None:
        old._update_flags()
    if monitor is not None:
        monitor._update_flags()


RouterExtractor = Callable[[Any], Optional[torch.Tensor]]
ROUTER_EXTRACTORS: dict[str, RouterExtractor] = {}
EXTERNAL_RECORD_ROUTERS: set[str | type[nn.Module]] = set()


def register_router_extractor(class_name: str) -> Callable[[RouterExtractor], RouterExtractor]:
    """Register by class name so importing the monitor doesn't import models."""

    def deco(fn: RouterExtractor) -> RouterExtractor:
        ROUTER_EXTRACTORS[class_name] = fn
        return fn

    return deco


@register_router_extractor("Qwen3MoeTopKRouter")
@register_router_extractor("Qwen3VLMoeTopKRouter")
@register_router_extractor("Qwen3OmniMoeTopKRouter")
@register_router_extractor("Qwen3VLMoeTextTopKRouter")
@register_router_extractor("Qwen3OmniMoeTextTopKRouter")
@register_router_extractor("Qwen3OmniMoeThinkerTextTopKRouter")
@register_router_extractor("Qwen3_5MoeTopKRouter")
@register_router_extractor("Qwen4ExpTextTopKRouter")
@register_router_extractor("GptOssTopKRouter")
@register_router_extractor("MiniMaxM3VLTopKRouter")
@register_router_extractor("DeepseekV3TopkRouter")
@register_router_extractor("GlmMoeDsaTopkRouter")
@register_router_extractor("Glm5NextTextTopkRouter")
@register_router_extractor("DeepseekV4TopKRouter")
@register_router_extractor("DeepseekV4HashRouter")
@register_router_extractor("DeepseekV41TopKRouter")
@register_router_extractor("DiffusionGemmaTextRouter")
@register_router_extractor("LLaDATopKRouter")
def _extract_topk(output: Any, index: int = 2) -> Optional[torch.Tensor]:
    if isinstance(output, (tuple, list)) and len(output) > index:
        indices = output[index]
        if isinstance(indices, torch.Tensor) and indices.dtype in (torch.int32, torch.int64):
            return indices
    return None


@register_router_extractor("KimiMoEGate")
@register_router_extractor("LLaDA2UniGate")
def _extract_kimi(output: Any) -> Optional[torch.Tensor]:
    return _extract_topk(output, 0)


def register_external_record_router(class_name: str | type[nn.Module]) -> None:
    """Register a router class or class name that calls ``record_router_indices`` directly."""
    EXTERNAL_RECORD_ROUTERS.add(class_name)


def record_router_indices(router_module: nn.Module, indices: torch.Tensor) -> None:
    monitor = _active_monitor
    if monitor is None or monitor._paused or monitor._disabled or id(router_module) not in monitor._counts:
        return
    monitor.record(router_module, indices)


def _make_router_hook(extractor, table, flag, slot):
    def hook(module, inputs, output):
        indices = extractor(output)
        assert indices is not None, f"MoE router extractor for {type(module).__name__} returned None."
        record_moe_expert_counts(table, indices, flag, slot)

    return hook


def _expert_count(module):
    return (
        getattr(module, "num_experts", None)
        or getattr(module, "n_routed_experts", None)
        or getattr(module, "num_local_experts", None)
        or getattr(getattr(module, "config", None), "num_experts", None)
    )


def attach_moe_router_monitor(model, monitor: "MoERouterMonitor") -> int:
    """Discover routers once, preserving traversal order within each tower and expert count."""
    towers = getattr(model, "module_runtimes", {"": model})
    seen = set()
    for name, runtime in towers.items():
        root = runtime if isinstance(runtime, nn.Module) else getattr(runtime, "unwrapped_module", None)
        if root is None:
            root = runtime.model
        state = getattr(runtime, "parallel_state", None)
        groups = defaultdict(list)
        for path, module in root.named_modules():
            router_type = type(module)
            cls = router_type.__name__
            is_external = router_type in EXTERNAL_RECORD_ROUTERS or cls in EXTERNAL_RECORD_ROUTERS
            extractor = None if is_external else ROUTER_EXTRACTORS.get(cls)
            if extractor is None and not is_external:
                continue
            experts = _expert_count(module)
            seen.add(id(module))
            if id(module) in monitor._counts:
                continue
            experts = experts or monitor.num_experts
            if not experts:
                raise ValueError(f"No expert count for {cls} at {path}")
            tower = name or next((p for p in path.split(".") if p in ("thinker", "talker", "llm", "mtp")), "")
            groups[tower, experts].append((module, extractor))

        for (tower, experts), entries in groups.items():
            routers = [module for module, _ in entries]
            first = routers[0]
            param = None
            for iterable in (first.parameters(), first.buffers(), root.parameters(), root.buffers()):
                param = next(iterable, None)
                if param is not None:
                    break
            if param is not None:
                device = param.device
            else:
                device = torch.device(getattr(state, "device_type", None) or torch.get_default_device())
            if device.type == "meta":
                device = get_device_type()
            elif device.type == "cpu":
                # Offloaded parameters may live on the host between forwards.
                device = getattr(state, "device_type", device)
            group = monitor._add_group(tower, experts, routers, device, state)
            for slot, (module, extractor) in enumerate(entries):
                if extractor is not None:
                    hook = _make_router_hook(extractor, group.counts, group.active, slot)
                    monitor._handles.append(module.register_forward_hook(hook))
    return len(seen)


class _RouterGroup:
    """A static [layers, experts] table for routers sharing a parallel layout."""

    def __init__(self, tower, experts, routers, device, dp_group, ep_size):
        self.tower = tower
        self.routers = routers
        self.dp_group = dp_group
        self.ep_size = ep_size
        self.counts = torch.zeros((len(routers), experts), device=device, dtype=torch.int64)
        self.active = self.counts.new_zeros(())
        self.previous_bias = {}

    def reduce(self):
        if self.dp_group is not None and dist.is_initialized():
            dist.all_reduce(self.counts, op=dist.ReduceOp.SUM, group=self.dp_group)

    def statistics(self):
        counts = self.counts.double()
        layers, experts = counts.shape
        totals = counts.sum(1)
        ratio = counts / (totals[:, None] / experts).clamp_min(1e-12)
        deviation = ratio - 1
        neff2 = totals.square() / counts.square().sum(1).clamp_min(1e-12)
        stats = {
            "max_vio": deviation.amax(1),
            "min_vio": deviation.amin(1),
            "avg_vio": deviation.abs().mean(1),
            "neff2": neff2,
            "neff2_ratio": neff2 / experts,
            "dead_experts": (ratio < 0.05).sum(1).float(),
            "healthy_experts": ((ratio >= 0.5) & (ratio <= 2)).sum(1).float(),
            "normal_experts": ((ratio >= 0.1) & (ratio <= 5)).sum(1).float(),
        }
        if self.ep_size > 1 and experts % self.ep_size == 0:
            loads = counts.view(layers, self.ep_size, -1).sum(-1)
            stats["ep_load"] = loads.amax(1) / (totals / self.ep_size).clamp_min(1e-12)

        # Hash routers and uncorrected gates may coexist with biased routers.
        for suffix in ("", "_vl"):
            biases = [getattr(router, f"e_score_correction_bias{suffix}", None) for router in self.routers]
            biases = [
                bias.detach().to(device=counts.device, dtype=torch.float32) for bias in biases if bias is not None
            ]
            if biases:
                bias = torch.stack(biases)
                previous = self.previous_bias.get(suffix, bias)
                stats[f"bias{suffix}_spread"] = bias.amax(1) - bias.amin(1)
                stats[f"bias{suffix}_absmean"] = bias.abs().mean(1)
                stats[f"bias{suffix}_delta_absmean"] = (bias - previous).abs().mean(1)
                self.previous_bias[suffix] = bias
        return stats


_VIOLATIONS = ("max_vio", "min_vio", "avg_vio")


def _aggregate(stats):
    scalars = {
        "neff2_mean": stats["neff2"].mean(),
        "neff2_min": stats["neff2"].amin(),
        "neff2_ratio_mean": stats["neff2_ratio"].mean(),
        "dead_experts_avg": stats["dead_experts"].mean(),
        "dead_experts_max": stats["dead_experts"].amax(),
        "healthy_experts_avg": stats["healthy_experts"].mean(),
        "normal_experts_avg": stats["normal_experts"].mean(),
    }
    for name in _VIOLATIONS:
        scalars[f"{name}/max"] = stats[name].amax()
        scalars[f"{name}/avg"] = stats[name].mean()
    if "ep_load" in stats:
        scalars["logical_ep_load_max_over_mean"] = stats["ep_load"].amax()
    for key, values in stats.items():
        if key.endswith("_spread"):
            scalars[f"{key}_max"] = values.amax()
        elif key.endswith("_absmean"):
            scalars[key] = values.mean()
    return scalars


class MoERouterMonitor:
    """Accumulate device counts and reduce once per homogeneous router group."""

    def __init__(
        self,
        num_experts: Optional[int] = None,
        dp_group: Optional[dist.ProcessGroup] = None,
        ep_size: int = 1,
        *,
        collect_ep_balance: bool = False,
    ):
        self.num_experts = num_experts
        self.dp_group = dp_group
        self.ep_size = ep_size
        self._collect_ep_balance = collect_ep_balance
        self._groups: list[_RouterGroup] = []
        self._handles = []
        self._counts: dict[int, torch.Tensor] = {}
        self._layer_order: list[int] = []
        self._ep_rank_loads_before: dict[int, torch.Tensor] = {}
        self._ep_rank_loads_after: dict[int, torch.Tensor] = {}
        self._ep_stats: dict[int, torch.Tensor] = {}
        self._ep_plan_stats: dict[int, list[float]] = {}
        self._ep_rank_size: Optional[int] = None
        self._disabled = False
        self._paused = False
        self._accumulate_start_step = 0
        self._last_step_range = (0, 0)

    def _update_flags(self):
        for group in self._groups:
            group.active.fill_(int(_active_monitor is self and not self._paused))

    def pause(self):
        self._paused = True
        self._update_flags()

    def resume(self):
        if not self._disabled:
            self._paused = False
            self._update_flags()

    def disable(self):
        self._disabled = True
        self.pause()
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _add_group(self, tower, experts, routers, device, state=None):
        extra_sizes = getattr(state, "extra_parallel_sizes", None)
        if isinstance(extra_sizes, dict):
            ep_size = int(extra_sizes.get("ep", 1))
        else:
            ep_size = int(getattr(state, "ep_size", self.ep_size) or 1)
        group = _RouterGroup(
            tower,
            experts,
            routers,
            device,
            getattr(state, "fsdp_group", self.dp_group),
            ep_size,
        )
        group.active.fill_(int(_active_monitor is self and not self._paused))
        self._groups.append(group)
        for slot, module in enumerate(routers):
            mid = id(module)
            self._counts[mid] = group.counts[slot]
            if mid not in self._layer_order:
                self._layer_order.append(mid)
        return group

    def record(self, module: nn.Module, router_indices: torch.Tensor) -> None:
        """Eager API for external drivers that supply already-selected indices."""
        if self._paused or self._disabled:
            return
        if id(module) not in self._counts:
            experts = _expert_count(module) or self.num_experts
            if not experts:
                raise ValueError("record requires an expert count")
            self._add_group("", experts, [module], router_indices.device)
        row = self._counts[id(module)]
        record_moe_expert_counts(row.unsqueeze(0), router_indices, row.new_ones(()), 0)

    @staticmethod
    def _validate_nonnegative_integer(name: str, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer.")
        return int(value)

    @staticmethod
    def _normalize_rank_loads(name: str, values: Any) -> tuple[int, ...]:
        if isinstance(values, torch.Tensor):
            if values.ndim != 1:
                raise ValueError(f"{name} must have one-dimensional rank-load shape.")
            if values.dtype == torch.bool or values.is_floating_point() or values.is_complex():
                raise ValueError(f"{name} entries must be non-negative integers.")
            values = values.detach().cpu().tolist()
        else:
            try:
                values = tuple(values)
            except TypeError as exc:
                raise ValueError(f"{name} must have one-dimensional rank-load shape.") from exc

        if not values:
            raise ValueError(f"{name} must contain at least one EP-rank load.")
        normalized = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} entries must be non-negative integers.")
            normalized.append(int(value))
        return tuple(normalized)

    def record_ep_balance(
        self,
        layer_index: int,
        before_rank_loads: Any,
        after_rank_loads: Any,
        active_replicas: int,
        moved_tokens: int,
    ) -> None:
        """Accumulate physical EP-rank balance telemetry for one routing plan."""
        if not self._collect_ep_balance or self._paused or self._disabled:
            return

        layer_index = self._validate_nonnegative_integer("layer_index", layer_index)
        if layer_index >= len(self._layer_order):
            raise ValueError(
                f"layer_index {layer_index} does not match an attached router layer "
                f"(registered layers: {len(self._layer_order)})."
            )
        before = self._normalize_rank_loads("before_rank_loads", before_rank_loads)
        after = self._normalize_rank_loads("after_rank_loads", after_rank_loads)
        if len(before) != len(after):
            raise ValueError("before_rank_loads and after_rank_loads must have the same shape.")
        total = sum(before)
        if total != sum(after):
            raise ValueError("before_rank_loads and after_rank_loads must conserve routed tokens.")
        if self._ep_rank_size is not None and len(before) != self._ep_rank_size:
            raise ValueError(f"EP rank-load size must remain {self._ep_rank_size} across layers; got {len(before)}.")
        active_replicas = self._validate_nonnegative_integer("active_replicas", active_replicas)
        moved_tokens = self._validate_nonnegative_integer("moved_tokens", moved_tokens)

        router_mid = self._layer_order[layer_index]
        if router_mid not in self._counts:
            raise ValueError(
                f"layer_index {layer_index} has no router counts yet; physical telemetry must follow router recording."
            )

        before_tensor = torch.tensor(before, dtype=torch.long, device="cpu")
        after_tensor = torch.tensor(after, dtype=torch.long, device="cpu")
        stats_tensor = torch.tensor(
            (active_replicas, moved_tokens, total),
            dtype=torch.long,
            device="cpu",
        )
        if layer_index in self._ep_rank_loads_before:
            self._ep_rank_loads_before[layer_index] += before_tensor
            self._ep_rank_loads_after[layer_index] += after_tensor
            self._ep_stats[layer_index] += stats_tensor
        else:
            self._ep_rank_loads_before[layer_index] = before_tensor
            self._ep_rank_loads_after[layer_index] = after_tensor
            self._ep_stats[layer_index] = stats_tensor
        rank_count = len(before)
        before_vio = sum(abs(rank_count * value / total - 1) for value in before) / rank_count if total else 0.0
        after_vio = sum(abs(rank_count * value / total - 1) for value in after) / rank_count if total else 0.0
        summary = self._ep_plan_stats.setdefault(layer_index, [0.0] * 5)
        summary[0] += before_vio
        summary[1] += after_vio
        summary[2] += int(total > 0)
        summary[3] = max(summary[3], before_vio)
        summary[4] = max(summary[4], after_vio)
        if self._ep_rank_size is None:
            self._ep_rank_size = len(before)

    def _reset_ep_balance(self) -> None:
        self._ep_rank_loads_before.clear()
        self._ep_rank_loads_after.clear()
        self._ep_stats.clear()
        self._ep_plan_stats.clear()
        self._ep_rank_size = None

    def _reset(self, current_step):
        self._last_step_range = (self._accumulate_start_step, current_step)
        self._accumulate_start_step = current_step + 1
        for group in self._groups:
            group.counts.zero_()
        self._reset_ep_balance()

    def _stack_and_reduce(self) -> torch.Tensor:
        """Reduce per-group counts and stack into an on-device ``[layers, width]`` long tensor."""
        if not self._groups:
            return torch.zeros(0, self.num_experts or 0, dtype=torch.long)
        width = max(group.counts.size(1) for group in self._groups)
        rows = []
        for group in self._groups:
            group.reduce()
            rows.append(nn.functional.pad(group.counts, (0, width - group.counts.size(1))))
        return torch.cat(rows)

    def _resolve_interval_ep_rank_size(self, device: torch.device) -> Optional[int]:
        local_has_ep = bool(self._ep_rank_loads_before)
        local_rank_size = self._ep_rank_size if local_has_ep else 0
        assert local_rank_size is not None
        metadata = torch.tensor(
            (int(local_has_ep), local_rank_size, local_rank_size * local_rank_size),
            dtype=torch.long,
            device=device,
        )
        if self.dp_group is not None and dist.is_initialized():
            dist.all_reduce(metadata, op=dist.ReduceOp.SUM, group=self.dp_group)

        present_count, rank_size_sum, rank_size_square_sum = (int(value) for value in metadata.tolist())
        if present_count == 0:
            return None
        if rank_size_sum % present_count != 0 or present_count * rank_size_square_sum != rank_size_sum**2:
            raise ValueError("EP rank-load size must be consistent across the configured DP+SP/FSDP group.")
        return rank_size_sum // present_count

    def _stack_and_reduce_ep_balance(
        self,
        num_layers: int,
        device: torch.device,
        rank_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zero_loads = torch.zeros(rank_size, dtype=torch.long, device="cpu")
        zero_stats = torch.zeros(3, dtype=torch.long, device="cpu")
        before = torch.stack([self._ep_rank_loads_before.get(i, zero_loads) for i in range(num_layers)])
        after = torch.stack([self._ep_rank_loads_after.get(i, zero_loads) for i in range(num_layers)])
        stats = torch.stack([self._ep_stats.get(i, zero_stats) for i in range(num_layers)])

        packed = torch.cat((before.reshape(-1), after.reshape(-1), stats.reshape(-1))).to(device)
        if self.dp_group is not None and dist.is_initialized():
            dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=self.dp_group)
        before_size = before.numel()
        after_size = after.numel()
        before = packed[:before_size].reshape_as(before)
        after = packed[before_size : before_size + after_size].reshape_as(after)
        stats = packed[before_size + after_size :].reshape_as(stats)
        summaries = torch.tensor(
            [self._ep_plan_stats.get(i, [0.0] * 5) for i in range(num_layers)], dtype=torch.float32, device=device
        )
        sums, peaks = summaries[:, :3].contiguous(), summaries[:, 3:].contiguous()
        if self.dp_group is not None and dist.is_initialized():
            dist.all_reduce(sums, op=dist.ReduceOp.SUM, group=self.dp_group)
            dist.all_reduce(peaks, op=dist.ReduceOp.MAX, group=self.dp_group)
        return before, after, stats, sums, peaks

    def get_load_matrix(self, current_step: int = 0) -> torch.Tensor:
        """Return normalized loads, right-padding narrower towers with zeroes."""
        if not self._groups:
            return torch.empty(0, self.num_experts or 0)
        matrix = self._stack_and_reduce().float().cpu()
        self._reset(current_step)
        return matrix / matrix.sum(1, keepdim=True).clamp_min(1)

    @staticmethod
    def compute_vio(load_matrix: torch.Tensor) -> dict[str, torch.Tensor]:
        """Centered expert load violations (zero for uniform routing)."""
        deviation = load_matrix * load_matrix.shape[1] - 1.0
        return {"max_vio": deviation.amax(1), "min_vio": deviation.amin(1), "avg_vio": deviation.abs().mean(1)}

    @staticmethod
    def compute_rank_imbalance(rank_load_matrix: torch.Tensor) -> torch.Tensor:
        """Return exact normalized EP-rank imbalance for every layer row."""
        rank_load_matrix = rank_load_matrix.float()
        rank_count = rank_load_matrix.shape[1]
        totals = rank_load_matrix.sum(dim=1)
        safe_totals = totals.clamp(min=1.0).unsqueeze(1)
        imbalance = (rank_count * rank_load_matrix / safe_totals - 1.0).abs().mean(dim=1)
        return torch.where(totals > 0, imbalance, torch.zeros_like(imbalance))

    def _format_ep_balance_metrics(
        self,
        ep_balance: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        prefix: str,
    ) -> dict[str, Any]:
        before, after, stats, plan_sums, plan_peaks = (value.cpu() for value in ep_balance)
        num_layers = before.shape[0]
        before_imbalance = plan_sums[:, 0] / plan_sums[:, 2].clamp(min=1)
        after_imbalance = plan_sums[:, 1] / plan_sums[:, 2].clamp(min=1)
        cumulative_before = self.compute_rank_imbalance(before)
        cumulative_after = self.compute_rank_imbalance(after)
        active_replicas = stats[:, 0]
        moved_tokens = stats[:, 1]
        total_routed_tokens = stats[:, 2]
        moved_fraction = torch.where(
            total_routed_tokens > 0,
            moved_tokens.float() / total_routed_tokens.float().clamp(min=1.0),
            torch.zeros_like(total_routed_tokens, dtype=torch.float),
        )

        metrics: dict[str, Any] = {}
        for i in range(num_layers):
            metrics[f"{prefix}/ep_rank_imbalance_before/layer_{i}"] = before_imbalance[i].item()
            metrics[f"{prefix}/ep_rank_imbalance_after/layer_{i}"] = after_imbalance[i].item()
            metrics[f"{prefix}/ep_rank_cumulative_imbalance_before/layer_{i}"] = cumulative_before[i].item()
            metrics[f"{prefix}/ep_rank_cumulative_imbalance_after/layer_{i}"] = cumulative_after[i].item()
            metrics[f"{prefix}/ep_rank_plan_imbalance_before_peak/layer_{i}"] = plan_peaks[i, 0].item()
            metrics[f"{prefix}/ep_rank_plan_imbalance_after_peak/layer_{i}"] = plan_peaks[i, 1].item()
            metrics[f"{prefix}/ep_active_replicas/layer_{i}"] = active_replicas[i].item()
            metrics[f"{prefix}/ep_moved_tokens/layer_{i}"] = moved_tokens[i].item()
            metrics[f"{prefix}/ep_total_routed_tokens/layer_{i}"] = total_routed_tokens[i].item()
            metrics[f"{prefix}/ep_moved_token_fraction/layer_{i}"] = moved_fraction[i].item()

        for name, values in (
            ("ep_rank_imbalance_before", before_imbalance),
            ("ep_rank_imbalance_after", after_imbalance),
            ("ep_moved_token_fraction", moved_fraction),
        ):
            metrics[f"{prefix}/{name}/max"] = values.max().item()
            metrics[f"{prefix}/{name}/avg"] = values.mean().item()
        for name, values in (
            ("ep_active_replicas", active_replicas),
            ("ep_moved_tokens", moved_tokens),
            ("ep_total_routed_tokens", total_routed_tokens),
        ):
            metrics[f"{prefix}/{name}/sum"] = values.sum().item()
            metrics[f"{prefix}/{name}/max"] = values.max().item()
            metrics[f"{prefix}/{name}/avg"] = values.float().mean().item()
        return metrics

    def compute_metrics(
        self,
        current_step: int,
        prefix: str = "moe",
        format_only_on: Optional[bool] = None,
        render_heatmap: bool = True,
        log_per_layer: bool = True,
        *,
        render_heatmaps: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Collective on all ranks. Format all towers with a single host transfer."""
        if render_heatmaps is not None:
            render_heatmap = render_heatmaps
        if not self._groups:
            return {}
        for group in self._groups:
            group.reduce()
        ep_balance = None
        if self._collect_ep_balance:
            collective_device = self._groups[0].counts.device
            interval_rank_size = self._resolve_interval_ep_rank_size(collective_device)
            if interval_rank_size is not None:
                ep_balance = self._stack_and_reduce_ep_balance(
                    len(self._layer_order),
                    collective_device,
                    interval_rank_size,
                )
        if format_only_on is False:
            self._reset(current_step)
            return {}

        # Pack scalars, optional layer vectors and optional heatmaps together.
        payload = {}
        combined = defaultdict(list)
        base_labels = []
        if len(self._groups) > 1:
            for group in self._groups:
                tower = group.tower
                if not tower or sum(g.tower == tower for g in self._groups) > 1:
                    tower = f"{tower}/e{group.counts.size(1)}" if tower else f"e{group.counts.size(1)}"
                base_labels.append(tower)
        label_counts: dict[str, int] = defaultdict(int)
        for idx, group in enumerate(self._groups):
            path = prefix
            stats = group.statistics()
            if len(self._groups) > 1:
                tower = base_labels[idx]
                if base_labels.count(tower) > 1:
                    occ = label_counts[tower]
                    label_counts[tower] = occ + 1
                    tower = f"{tower}_{occ}"
                path = f"{prefix}/{tower}"
                for key, values in stats.items():
                    combined[key].append(values)
            for key, scalar in _aggregate(stats).items():
                payload[f"{path}/{key}"] = scalar
            if log_per_layer:
                for key in _VIOLATIONS:
                    payload[f"{path}/{key}"] = stats[key]
            if render_heatmap:
                counts = group.counts.float()
                payload[f"{path}/expert_load_heatmap"] = counts / counts.sum(1, keepdim=True).clamp_min(1)
        if combined:
            aggregate = _aggregate({k: torch.cat(v) for k, v in combined.items()})
            payload.update({f"{prefix}/{k}": v for k, v in aggregate.items()})
        packed = torch.cat([value.reshape(-1) for value in payload.values()])
        self._reset(current_step)
        values = packed.cpu().tolist()
        metrics = {}
        offset = 0
        for key, tensor in payload.items():
            end = offset + tensor.numel()
            if tensor.ndim == 0:
                metrics[key] = values[offset]
            elif tensor.ndim == 1:
                metrics.update({f"{key}/layer_{i}": v for i, v in enumerate(values[offset:end])})
            else:
                matrix = torch.tensor(values[offset:end], device="cpu").view(tensor.shape)
                metrics[key] = self.build_heatmap_image(matrix)
            offset = end
        if ep_balance is not None:
            metrics.update(self._format_ep_balance_metrics(ep_balance, prefix))
        return metrics

    def build_heatmap_image(self, load_matrix: torch.Tensor, caption: Optional[str] = None):
        """Render the normalized host matrix as a PIL image."""
        import io

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import Image

        if caption is None:
            start, end = self._last_step_range
            caption = f"Steps {start}-{end}"

        fig, ax = plt.subplots(figsize=(max(8, load_matrix.shape[1] * 0.1), max(4, load_matrix.shape[0] * 0.2)))
        try:
            im = ax.imshow(load_matrix.numpy(), aspect="auto", cmap="YlOrRd")
            ax.set_xlabel("Expert Index")
            ax.set_ylabel("MoE Layer Index")
            ax.set_title(f"MoE Expert Load Distribution ({caption})")
            fig.colorbar(im, ax=ax, label="Normalized Token Frequency")
            fig.tight_layout()
            with io.BytesIO() as buf:
                fig.savefig(buf, format="png", dpi=100)
                buf.seek(0)
                return Image.open(buf).copy()
        finally:
            plt.close(fig)
