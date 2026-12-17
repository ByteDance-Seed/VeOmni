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
EXTERNAL_RECORD_ROUTERS: set[str] = set()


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


def register_external_record_router(class_name: str) -> None:
    """Compatibility for third-party logits-only gates."""
    EXTERNAL_RECORD_ROUTERS.add(class_name)


def record_router_indices(router_module: nn.Module, indices: torch.Tensor) -> None:
    if _active_monitor is not None and not _active_monitor._paused:
        _active_monitor.record(router_module, indices)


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
            cls = type(module).__name__
            extractor = ROUTER_EXTRACTORS.get(cls)
            if extractor is None and cls not in EXTERNAL_RECORD_ROUTERS:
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
        scalars["ep_load_max_over_mean"] = stats["ep_load"].amax()
    for key, values in stats.items():
        if key.endswith("_spread"):
            scalars[f"{key}_max"] = values.amax()
        elif key.endswith("_absmean"):
            scalars[key] = values.mean()
    return scalars


class MoERouterMonitor:
    """Accumulate device counts and reduce once per homogeneous router group."""

    def __init__(
        self, num_experts: Optional[int] = None, dp_group: Optional[dist.ProcessGroup] = None, ep_size: int = 1
    ):
        self.num_experts = num_experts
        self.dp_group = dp_group
        self.ep_size = ep_size
        self._groups: list[_RouterGroup] = []
        self._handles = []
        self._counts: dict[int, torch.Tensor] = {}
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
            self._counts[id(module)] = group.counts[slot]
        return group

    def record(self, module: nn.Module, router_indices: torch.Tensor) -> None:
        """Eager API for external drivers that supply already-selected indices."""
        if self._paused:
            return
        if id(module) not in self._counts:
            experts = _expert_count(module) or self.num_experts
            if not experts:
                raise ValueError("record requires an expert count")
            self._add_group("", experts, [module], router_indices.device)
        row = self._counts[id(module)]
        record_moe_expert_counts(row.unsqueeze(0), router_indices, row.new_ones(()), 0)

    def _reset(self, current_step):
        self._last_step_range = (self._accumulate_start_step, current_step)
        self._accumulate_start_step = current_step + 1
        for group in self._groups:
            group.counts.zero_()

    def get_load_matrix(self, current_step: int = 0) -> torch.Tensor:
        """Return normalized loads, right-padding narrower towers with zeroes."""
        if not self._groups:
            return torch.empty(0, self.num_experts or 0)
        width = max(group.counts.size(1) for group in self._groups)
        rows = []
        for group in self._groups:
            group.reduce()
            rows.append(nn.functional.pad(group.counts.float(), (0, width - group.counts.size(1))))
        matrix = torch.cat(rows).cpu()
        self._reset(current_step)
        return matrix / matrix.sum(1, keepdim=True).clamp_min(1)

    @staticmethod
    def compute_vio(load_matrix: torch.Tensor) -> dict[str, torch.Tensor]:
        """Centered expert load violations (zero for uniform routing)."""
        deviation = load_matrix * load_matrix.shape[1] - 1.0
        return {"max_vio": deviation.amax(1), "min_vio": deviation.amin(1), "avg_vio": deviation.abs().mean(1)}

    def compute_metrics(
        self,
        current_step: int,
        prefix: str = "moe",
        format_only_on: Optional[bool] = None,
        render_heatmap: bool = True,
        log_per_layer: bool = True,
    ) -> dict[str, Any]:
        """Collective on all ranks. Format all towers with a single host transfer."""
        if not self._groups:
            return {}
        for group in self._groups:
            group.reduce()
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
        im = ax.imshow(load_matrix.numpy(), aspect="auto", cmap="YlOrRd")
        ax.set_xlabel("Expert Index")
        ax.set_ylabel("MoE Layer Index")
        ax.set_title(f"MoE Expert Load Distribution ({caption})")
        fig.colorbar(im, ax=ax, label="Normalized Token Frequency")
        fig.tight_layout()

        buf = io.BytesIO()
        try:
            fig.savefig(buf, format="png", dpi=100)
            plt.close(fig)
            buf.seek(0)
            return Image.open(buf).copy()
        finally:
            buf.close()
