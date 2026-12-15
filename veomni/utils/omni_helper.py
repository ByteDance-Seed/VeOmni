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

"""OmniModel training-efficiency meter.

Split out from :mod:`veomni.utils.helper` because the OmniModel metric input is a
different shape from the single-model :class:`~veomni.utils.helper.EnvironMeter`:
FLOPs and token lengths are produced **per module** (each module's
:class:`~veomni.models.seed_omni.mixins.metric_meter_mixin.MetricMeterMixin`), so this meter does not
inspect the batch for token lengths at all.  It only owns the global,
module-agnostic concerns.
"""

import gc
import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch.distributed as dist

from ..distributed.parallel_state import get_parallel_state
from . import logging
from .count_flops import get_device_flops
from .dist_utils import all_reduce
from .helper import (
    MultiSourceInfoTracker,
    _get_multisource_ds_idx,
    _memory_and_skew_metrics,
    _reset_memory_meter_state,
    compute_device_memory_metrics,
    empty_cache,
)
from .triton_metrics import maybe_install_triton_hooks


if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from ..distributed.parallel_state import ParallelState

logger = logging.get_logger(__name__)


def _is_dummy_item(item: Any) -> bool:
    if isinstance(item, dict):
        return bool(item.get("is_dummy", False))
    return bool(getattr(item, "is_dummy", False))


def _count_dummy_items(conversation_list: Any) -> int:
    if not isinstance(conversation_list, (list, tuple)):
        return 0
    count = 0
    for sample in conversation_list:
        if isinstance(sample, (list, tuple)):
            for item in sample:
                if _is_dummy_item(item):
                    count += 1
        elif _is_dummy_item(sample):
            count += 1
    return count


class OmniEnvironMeter:
    """Training-efficiency meter for OmniModel (per-module metrics + global roll-up).

    Unlike :class:`~veomni.utils.helper.EnvironMeter` — which counts tokens and
    estimates FLOPs itself from a single ``model_type`` — ``OmniModel`` is a
    *composition* of independent sub-modules with no single config to dispatch a
    FLOPs formula on.  So **FLOPs and token lengths are produced per module** by
    each module's :class:`~veomni.models.seed_omni.mixins.metric_meter_mixin.MetricMeterMixin` and
    handed to :meth:`step` as ``module_metrics``.

    This meter therefore does **not** inspect the batch for token lengths.  Its
    only jobs are:

    * :meth:`add` (per micro-batch) — count the number of training samples
      (``batch_count``) and gather the per-sample multi-source dataset indices.
      **No token-length computation here.**
    * :meth:`step` (per global step) — roll up the per-module metrics:
      **sum** the theoretical FLOPs (→ one overall MFU) but keep token statistics
      **per-module** (``trace/<module>/…``), since the backbone's tokens already
      include the other modules' tokens and merging would double-count. Reports
      the real sample count (from :meth:`add`) as the global chunk count; runs
      multi-source + memory.
    """

    supports_step_timing: bool = True

    def __init__(
        self,
        global_batch_size: int,
        enable_multisource: bool = False,
        dataloader: Optional["DataLoader"] = None,
        data_path: str = "",
        empty_cache_steps: int = 500,
        gc_steps: int = 0,
        parallel_state: Optional["ParallelState"] = None,
    ) -> None:
        maybe_install_triton_hooks()
        _reset_memory_meter_state()
        self.global_batch_size = global_batch_size
        self.parallel_state = parallel_state if parallel_state is not None else get_parallel_state()
        self.enable_multisource = enable_multisource
        self.empty_cache_steps = empty_cache_steps
        self.gc_steps = gc_steps
        self.world_size = dist.get_world_size()
        # consume_tokens is per-module (the backbone's tokens already include the
        # text/image tokens the other modules also see, so a single merged total
        # would double-count); consume_chunks is the global real sample count.
        self.consume_tokens: Dict[str, int] = {}
        self.consume_chunks = 0
        # Per-step accumulators (reset in step), filled by add():
        self.batch_count = 0
        self.batch_ds_idx: List[int] = []
        self._padding_micro_batches = 0
        self._dummy_items = 0

        if self.enable_multisource:
            if dataloader is None or data_path is None:
                raise ValueError(
                    "`dataloader` and `data_path` is required for `OmniEnvironMeter` with multi-source dataloader."
                )
            self.multisource_tracker = MultiSourceInfoTracker(
                dataloader=dataloader, data_path=data_path, parallel_state=self.parallel_state
            )

        if self.gc_steps > 0:
            gc.disable()

    def reset(self) -> None:
        """Reset per-step accumulators."""
        self.batch_count = 0
        self.batch_ds_idx = []
        self._padding_micro_batches = 0
        self._dummy_items = 0

    def state_dict(self) -> Dict[str, Any]:
        state_dict = {"consume_tokens": self.consume_tokens, "consume_chunks": self.consume_chunks}
        if self.enable_multisource:
            state_dict.update({"multisource_tracker": self.multisource_tracker.state_dict()})
        return state_dict

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.consume_tokens = state_dict["consume_tokens"]
        self.consume_chunks = state_dict["consume_chunks"]
        if self.enable_multisource:
            self.multisource_tracker.load_state_dict(state_dict["multisource_tracker"])

    def add(self, micro_batch: Dict[str, Any]) -> None:
        """Accumulate the sample count + multi-source dataset indices.

        Called once per micro-batch.  **Token lengths are NOT computed here** —
        they come from the modules' metric meters at :meth:`step`.  Here we only count
        the training samples (one per conversation, or one per packed sequence) and,
        for multi-source, gather the per-sample dataset indices.
        """
        if isinstance(micro_batch, dict) and micro_batch.get("padding_flag", False):
            self._padding_micro_batches = getattr(self, "_padding_micro_batches", 0) + 1
            return

        conversation_list = micro_batch.get("conversation_list")
        if conversation_list is not None:
            self.batch_count += len(conversation_list)
            dummy_count = _count_dummy_items(conversation_list)
            if dummy_count:
                self._dummy_items = getattr(self, "_dummy_items", 0) + dummy_count
        elif "packed_input_ids" in micro_batch:
            # A packed batch carries no carrier, so the count above does not apply.
            # Its samples are the packed sequences the collator joined, and
            # `packed_cu_seqlens` has one boundary per sample — the count that does
            # not depend on multi-source metadata being attached.
            cu = micro_batch.get("packed_cu_seqlens")
            self.batch_count += max(0, int(cu.numel()) - 1) if cu is not None else 1
            if micro_batch.get("is_dummy", False):
                self._dummy_items = getattr(self, "_dummy_items", 0) + 1
        elif micro_batch.get("is_dummy", False):
            self._dummy_items = getattr(self, "_dummy_items", 0) + 1

        if self.enable_multisource:
            # Pops `ds_idx` / `source_name` / `cur_token_num` off the batch.
            self.batch_ds_idx.extend(_get_multisource_ds_idx(micro_batch))

    def step(
        self,
        delta_time: float,
        global_step: int,
        module_metrics: Optional[Dict[str, Any]] = None,
        *,
        step_compute_s: Optional[float] = None,
        data_wait_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Roll up per-module ``(theoretical_flops, seqlens)`` into metrics.

        ``module_metrics`` maps ``module_name → (theoretical_flops, seqlens)`` from
        every metered module (its time-independent contribution this step).

        * **FLOPs / MFU are summed across modules** — each module's FLOPs is a
          distinct compute (backbone layers vs ViT vs lm_head), so summing is
          correct and gives one overall MFU.
        * **Token statistics are per-module** — a token is *not* summable across
          modules: the backbone's per-sample lengths already include the text /
          image tokens the text-encoder / vision modules also count, so merging
          would double-count. Each module gets its own ``trace/<module>/`` tokens.

        Totals use the DP sum; per-module maxima share the world memory reduction.
        ``module_metrics`` must have the same keys on every rank; they are packed
        in sorted order, so insertion order may differ.
        """
        module_metrics = module_metrics or {}
        names = sorted(module_metrics)
        n_mods = len(names)
        num_samples = len(self.batch_ds_idx)
        local_padding_mb = int(getattr(self, "_padding_micro_batches", 0))
        local_dummy_items = int(getattr(self, "_dummy_items", 0))

        # Pack one DP all-reduce:
        # Preserve the existing slots and append rank time and squared lengths.
        total_flops_local = sum(flops for flops, _ in module_metrics.values())
        tokens = [float(sum(module_metrics[name][1])) for name in names]
        seqlen_sq = [float(sum(s * s for s in module_metrics[name][1])) for name in names]
        packed = [float(total_flops_local), float(self.batch_count), 1.0]
        packed += tokens
        packed += [float(len(module_metrics[name][1]) == num_samples) for name in names]
        packed += [float(local_padding_mb), float(local_dummy_items)]
        packed += [float(step_compute_s or 0.0), *seqlen_sq]
        reduced = all_reduce(tuple(packed), op="sum", group=self.parallel_state.dp_group)

        total_flops = reduced[0]
        real_global_batch_size = int(reduced[1])
        num_ranks = int(reduced[2])
        global_tokens = dict(zip(names, reduced[3 : 3 + n_mods]))
        ranks_aligned = dict(zip(names, reduced[3 + n_mods : 3 + 2 * n_mods]))
        padding_micro_batches = int(reduced[3 + 2 * n_mods])
        dummy_items = int(reduced[4 + 2 * n_mods])
        step_time_sum, *global_seqlen_sq = reduced[5 + 2 * n_mods :]

        flops_achieved = total_flops / delta_time if delta_time else 0
        device_flops = get_device_flops()
        flops_known = float(math.isfinite(device_flops) and device_flops > 0)
        flops_promised = device_flops * self.world_size
        mfu = flops_achieved / flops_promised if flops_promised else 0

        self.consume_chunks += real_global_batch_size

        metrics: Dict[str, Any] = {"consumed_chunk_num": self.consume_chunks}  # global real training samples
        # With no metered module the FLOPs are unmeasured, not zero.
        if names:
            metrics.update(
                {
                    "flops_achieved(T)": flops_achieved,
                    "flops_promised(T)": flops_promised,
                    "mfu": mfu,
                    "environ/flops_known": flops_known,
                }
            )
        if padding_micro_batches > 0:
            metrics["environ/padding_micro_batches"] = padding_micro_batches
        if dummy_items > 0:
            metrics["omni/dummy_items"] = dummy_items

        # Per-module token statistics (no cross-module merge → no double count).
        for name in names:
            tokens_m = global_tokens[name]
            self.consume_tokens[name] = self.consume_tokens.get(name, 0) + tokens_m
            prefix = f"trace/{name}/"
            metrics[prefix + "tokens_per_second(M)"] = tokens_m / delta_time / 1e6 if delta_time else 0
            metrics[prefix + "consume_tokens(M)"] = self.consume_tokens[name] / 1e6
            metrics[prefix + "consume_tokens(B)"] = self.consume_tokens[name] / 1e9
            # avg_seq_len: this module's tokens per configured sample slot (global_batch_size).
            metrics[prefix + "avg_seq_len"] = tokens_m / self.global_batch_size if self.global_batch_size else 0

        skew = {"omni/flops_max_over_mean": (total_flops_local, total_flops)}
        for i, name in enumerate(names):
            skew[f"trace/{name}/tokens_max_over_mean"] = (tokens[i], global_tokens[name])
        for i, name in enumerate(names):
            skew[f"trace/{name}/seqlen_sq_max_over_mean"] = (seqlen_sq[i], global_seqlen_sq[i])
        metrics.update(
            _memory_and_skew_metrics(
                compute_device_memory_metrics,
                step_compute_s=step_compute_s,
                data_wait_s=data_wait_s,
                step_time_sum=step_time_sum,
                dp_size=num_ranks,
                skew=skew,
            )
        )

        if self.enable_multisource:
            # The tracker step is a DP collective, so every rank enters it, and the
            # source module is chosen from reduced values so every rank picks the same one.
            source = self._multisource_module(global_tokens, ranks_aligned, num_ranks)
            if source is None:
                aligned_text = ", ".join(f"{name}={int(ranks_aligned[name])}" for name in names)
                logger.warning_once(
                    "OmniEnvironMeter: no metered module reports per-sample seqlens aligned with ds_idx "
                    f"on every DP rank (ranks aligned per module out of {num_ranks}: {aligned_text or 'none'}); "
                    "multi-source token counts are reported as zero."
                )
                per_sample_seqlens = [0] * num_samples
            else:
                per_sample_seqlens = module_metrics[source][1]
            metrics.update(self.multisource_tracker.step(self.batch_ds_idx, per_sample_seqlens))

        self.reset()

        if self.empty_cache_steps > 0 and global_step % self.empty_cache_steps == 0:
            empty_cache()

        if self.gc_steps > 0 and global_step % self.gc_steps == 0:
            gc.collect()

        return metrics

    @staticmethod
    def _multisource_module(
        global_tokens: Dict[str, float], ranks_aligned: Dict[str, float], num_ranks: int
    ) -> Optional[str]:
        """The module whose per-sample lengths feed multi-source accounting.

        Multi-source attributes the *whole training sequence* of each sample to
        its dataset, so we want the backbone's per-sample lengths (its packed
        sequence is the union of all modalities: text + image + boundary tokens).
        Candidates are modules with one length per sample on **every** DP rank;
        several can qualify (e.g. the text encoder and the backbone), so we take
        the one with the most global tokens. This is a heuristic: it assumes no
        aligned module stashes more tokens than the backbone (e.g. a ViT reporting
        pre-merge patch counts with one image per sample would outnumber it).
        Ties resolve to the first name in sorted order.
        """
        candidates = [name for name in sorted(global_tokens) if ranks_aligned[name] == num_ranks]
        return max(candidates, key=lambda name: global_tokens[name], default=None)


__all__ = ["OmniEnvironMeter"]
