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

from collections.abc import Mapping
from typing import Any, Union

import torch
import torch.distributed as dist

from ..distributed.parallel_state import get_parallel_state
from .constants import IGNORE_INDEX
from .device import get_device_type
from .dist_utils import all_reduce


_DEFAULT_ALL_REDUCE = all_reduce


def count_loss_token(batches: Union[list[dict[str, torch.Tensor]], dict[str, torch.Tensor]]):
    """Calculate the total number of text_tokens/image_tokens/** for loss in a global batch, or one micro batch."""
    if isinstance(batches, dict):
        batches = [batches]
    token_len = {
        "foundation_tokens": torch.tensor(0),
    }

    def _count(obj):
        if isinstance(obj, dict):
            if obj.get("padding_flag", False):
                # Padded micro batches repeat another micro batch only to keep
                # gradient-accumulation steps aligned across ranks. They carry no
                # loss tokens, but every ``*_labels`` key still needs a zero count
                # so losses such as ``mtp_loss`` can read their denominator.
                for key in obj.keys():
                    if key.endswith("_labels"):
                        token_name = key.split("_labels")[0]
                        token_len.setdefault(f"{token_name}_tokens", torch.tensor(0))
                return
            token_len["foundation_tokens"] = token_len["foundation_tokens"] + torch.sum(
                obj["labels"] != IGNORE_INDEX
            )  # text tokens

            for key in obj.keys():
                if key.endswith("_labels"):
                    token_name = key.split("_labels")[0]
                    token_len[f"{token_name}_tokens"] = token_len.get(
                        f"{token_name}_tokens", torch.tensor(0)
                    ) + torch.sum(obj[key] != IGNORE_INDEX)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _count(item)
        else:
            raise TypeError(f"Unsupported batch type: {type(obj)}")

    _count(batches)
    return token_len


def _reduce_scalar_sum_device(
    value: Union[torch.Tensor, int, float],
    *,
    device: torch.device,
    group: Any = None,
) -> torch.Tensor:
    """All-reduce a scalar token count on ``device`` without a GPU->CPU ``.item()`` sync."""
    is_float = isinstance(value, float) or (isinstance(value, torch.Tensor) and value.is_floating_point())
    dtype = torch.float32 if is_float else torch.int64
    if isinstance(value, torch.Tensor):
        tensor = value.detach().to(device=device, dtype=dtype, copy=True).reshape(())
    else:
        tensor = torch.tensor(value, device=device, dtype=dtype)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
    return tensor


def mean_global_loss(
    losses: Union[dict[str, torch.Tensor], torch.Tensor],
    micro_batch_token_len: dict[str, torch.Tensor],
    micro_batches_token_len: dict[str, torch.Tensor],
    global_micro_batches_token_len: dict[str, Union[float, torch.Tensor]] | None = None,
    zero_token_error_flags: dict[str, torch.Tensor] | None = None,
):
    """Calcuate the global mean loss. Avg on all_reduced_token_num instead of on dp_size.
    - cur_losses[key] = cur_loss * cur_token_num / global_batches_token_num * get_parallel_state().fsdp_size
    # fsdp by default divides gradients by its size, so we need to multiply by fsdp_size
    """
    loss_dict = {}

    if isinstance(losses, torch.Tensor):  # text loss only
        losses = {"foundation_loss": losses}

    ps = get_parallel_state()
    use_device_reduce = all_reduce is _DEFAULT_ALL_REDUCE and dist.is_initialized()

    for key, cur_loss in losses.items():
        loss_name = key.split("_loss")[0]  # foundation/image_decoder/**
        is_tensor_loss = isinstance(cur_loss, torch.Tensor)

        cur_token_len: Any = micro_batch_token_len[f"{loss_name}_tokens"]
        if ps.sp_enabled:
            if use_device_reduce and is_tensor_loss:
                cur_token_len = _reduce_scalar_sum_device(cur_token_len, device=cur_loss.device, group=ps.sp_group)
            else:
                cur_token_val = cur_token_len.item() if isinstance(cur_token_len, torch.Tensor) else cur_token_len
                cur_token_len = all_reduce(cur_token_val, op="sum", group=ps.sp_group)

        if global_micro_batches_token_len is None:
            raw_len = micro_batches_token_len[f"{loss_name}_tokens"]
            if use_device_reduce and is_tensor_loss:
                all_reduced_len: Any = _reduce_scalar_sum_device(raw_len, device=cur_loss.device)
            else:
                raw_val = raw_len.item() if isinstance(raw_len, torch.Tensor) else raw_len
                all_reduced_len = all_reduce(raw_val, op="sum")
        else:
            all_reduced_len = global_micro_batches_token_len[f"{loss_name}_tokens"]

        if isinstance(all_reduced_len, torch.Tensor) and is_tensor_loss:
            denom = all_reduced_len.detach().to(device=cur_loss.device, dtype=torch.float32)
            cur_tok = (
                cur_token_len.detach().to(device=cur_loss.device, dtype=torch.float32)
                if isinstance(cur_token_len, torch.Tensor)
                else float(cur_token_len)
            )
            if zero_token_error_flags is not None:
                loss_f = cur_loss.detach().float()
                invalid_zero = (denom == 0) & ((loss_f.abs() > 1e-8) | ~torch.isfinite(loss_f))
                prev = zero_token_error_flags.get(loss_name)
                zero_token_error_flags[loss_name] = invalid_zero if prev is None else (prev | invalid_zero)
            weight = torch.where(
                denom > 0,
                cur_tok / denom.clamp_min(1.0) * float(ps.fsdp_size),
                torch.zeros_like(denom),
            )
            cur_loss = (cur_loss.float() * weight).to(dtype=cur_loss.dtype)
        elif all_reduced_len != 0:
            cur_tok = (
                cur_token_len.detach().to(device=cur_loss.device, dtype=cur_loss.dtype)
                if isinstance(cur_token_len, torch.Tensor) and is_tensor_loss
                else cur_token_len
            )
            cur_loss = cur_loss * cur_tok / all_reduced_len * ps.fsdp_size
        else:
            if not torch.allclose(cur_loss, torch.zeros_like(cur_loss)):
                raise ValueError(
                    f"The all_reduced_len for {loss_name}_tokens is 0, but the cur_loss is not 0: {cur_loss}"
                )

        if ps.sp_enabled:
            cur_loss = cur_loss / ps.sp_size

        loss_dict[key] = cur_loss

    return loss_dict


def reduce_global_loss_token(
    micro_batches_token_len: dict[str, torch.Tensor],
) -> dict[str, Union[float, torch.Tensor]]:
    """All-reduce per-step loss-token denominators once for reuse across micro-batches.

    In initialized distributed runs with the default ``all_reduce``, packs all keys
    into a single device tensor reduction and returns 0-D device tensors to avoid
    per-step GPU->CPU ``.item()`` stalls.
    """
    if not micro_batches_token_len:
        return {}
    if all_reduce is _DEFAULT_ALL_REDUCE and dist.is_initialized():
        keys = list(micro_batches_token_len.keys())
        device = torch.device(get_device_type())
        vals = [micro_batches_token_len[k] for k in keys]
        any_float = any(isinstance(v, float) or (isinstance(v, torch.Tensor) and v.is_floating_point()) for v in vals)
        dtype = torch.float32 if any_float else torch.int64
        packed = torch.stack(
            [
                value.detach().to(device=device, dtype=dtype).reshape(())
                if isinstance(value, torch.Tensor)
                else torch.tensor(value, device=device, dtype=dtype)
                for value in vals
            ]
        )
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        return {key: packed[idx] for idx, key in enumerate(keys)}
    return {
        key: all_reduce(value.item() if isinstance(value, torch.Tensor) else value, op="sum")
        for key, value in micro_batches_token_len.items()
    }


def _to_int64_scalar(raw_tokens: Any, device: torch.device) -> torch.Tensor:
    if isinstance(raw_tokens, torch.Tensor):
        return raw_tokens.detach().to(device=device, dtype=torch.int64)
    return torch.tensor(raw_tokens, device=device, dtype=torch.int64)


def scale_omni_micro_batch_loss(
    total_loss: torch.Tensor,
    loss_dict: Mapping[str, torch.Tensor],
    loss_tokens: Mapping[str, Any],
    *,
    loss_reduction: str,
    num_micro_steps: int,
    window_loss_tokens: Mapping[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
    """Scale one OmniTrainer micro-batch loss for backward under ``sample_mean`` or ``token_mean``.

    Under ``sample_mean``, returns ``(total_loss / num_micro_steps, None)``.
    Under ``token_mean``:

    * Single-loss graphs scale backward by ``_loss_tokens`` so the trainer can
      divide accumulated gradients once by the window total before clipping.
    * Multi-loss graphs require every loss key to report a matching
      ``_loss_tokens``; with ``num_micro_steps == 1`` each already-reduced loss
      keeps weight ``1`` (``0`` if its token count is zero), and with
      ``num_micro_steps > 1`` each loss ``k`` is weighted by
      ``_loss_tokens[k] / window_loss_tokens[k]`` so every loss is independently
      token-averaged across the accumulation window.
    """
    if loss_reduction != "token_mean":
        return total_loss / num_micro_steps, None

    if not loss_dict or loss_dict.keys() != loss_tokens.keys():
        raise ValueError(
            "train.loss_reduction='token_mean' requires every loss to report a matching '_loss_tokens'; "
            f"got losses={list(loss_dict.keys())} and loss_tokens={list(loss_tokens.keys())}. "
            "Use train.loss_reduction='sample_mean' instead."
        )

    token_counts = {k: _to_int64_scalar(v, total_loss.device) for k, v in loss_tokens.items()}
    if len(loss_dict) == 1:
        token_count = next(iter(token_counts.values()))
        return total_loss * token_count.float(), token_counts

    if num_micro_steps == 1:
        scaled_loss: torch.Tensor | None = None
        for k, v in loss_dict.items():
            term = v * (token_counts[k] > 0).float()
            scaled_loss = term if scaled_loss is None else (scaled_loss + term)
        assert scaled_loss is not None
        return scaled_loss, token_counts

    if window_loss_tokens is None or not (loss_dict.keys() <= window_loss_tokens.keys()):
        missing = sorted(set(loss_dict.keys()) - set((window_loss_tokens or {}).keys()))
        raise ValueError(
            "train.loss_reduction='token_mean' with multiple losses and gradient accumulation "
            f"(num_micro_steps={num_micro_steps}) requires count_loss_tokens() for every loss key; "
            f"missing={missing}. Implement count_loss_tokens() on the loss modules or use "
            "train.loss_reduction='sample_mean'."
        )

    scaled_loss = None
    for k, v in loss_dict.items():
        win_k = _to_int64_scalar(window_loss_tokens[k], v.device)
        tok_k = token_counts[k].to(device=v.device)
        zero = torch.zeros((), device=v.device, dtype=torch.float32)
        weight_k = torch.where(win_k > 0, tok_k.float() / win_k.clamp_min(1).float(), zero)
        term = v * weight_k
        scaled_loss = term if scaled_loss is None else (scaled_loss + term)
    assert scaled_loss is not None
    return scaled_loss, token_counts


class OmniLossAccumulator:
    """Step-level loss and token-count aggregator for :class:`OmniTrainer`."""

    def __init__(self, *, loss_reduction: str, num_micro_steps: int) -> None:
        self.loss_reduction = loss_reduction
        self.num_micro_steps = num_micro_steps
        self._total_loss_tensor: torch.Tensor | None = None
        self._total_loss_dict_tensors: dict[str, torch.Tensor] = {}
        self._total_tokens_dict: dict[str, torch.Tensor] = {}
        self._single_loss_scaled_in_post = False

    def update(
        self,
        loss: torch.Tensor,
        loss_dict: Mapping[str, torch.Tensor],
        token_counts: Mapping[str, torch.Tensor] | None,
    ) -> None:
        if self.loss_reduction == "token_mean":
            assert token_counts is not None
            if len(loss_dict) == 1:
                self._single_loss_scaled_in_post = True
            for k, v in loss_dict.items():
                tok_k = token_counts[k]
                v_w = v.detach().float() * tok_k.float()
                self._total_loss_dict_tensors[k] = (
                    v_w if k not in self._total_loss_dict_tensors else (self._total_loss_dict_tensors[k] + v_w)
                )
                self._total_tokens_dict[k] = (
                    tok_k.clone() if k not in self._total_tokens_dict else (self._total_tokens_dict[k] + tok_k)
                )
        else:
            loss_w = loss.detach().float()
            self._total_loss_tensor = (
                loss_w.clone() if self._total_loss_tensor is None else (self._total_loss_tensor + loss_w)
            )
            for k, v in loss_dict.items():
                v_w = v.detach().float()
                self._total_loss_dict_tensors[k] = (
                    v_w.clone() if k not in self._total_loss_dict_tensors else (self._total_loss_dict_tensors[k] + v_w)
                )

    def finalize_grad_scale(self) -> float | None:
        """Return optional post-accumulation gradient scale (only for single-loss ``token_mean``)."""
        if self.loss_reduction != "token_mean":
            return None
        if self._single_loss_scaled_in_post and len(self._total_tokens_dict) > 1:
            raise ValueError(
                "train.loss_reduction='token_mean' observed inconsistent loss keys across micro-batches "
                f"in the same step: {list(self._total_tokens_dict.keys())}."
            )
        if self._single_loss_scaled_in_post and len(self._total_tokens_dict) == 1:
            denom = float(next(iter(self._total_tokens_dict.values())).item())
            if denom > 0.0:
                return 1.0 / denom
        return None

    def finalize_metrics(self) -> tuple[float, dict[str, float]]:
        """Materialize ``(total_loss, per_key_loss_dict)`` in a single batched host transfer."""
        if self.loss_reduction == "token_mean":
            keys = list(self._total_loss_dict_tensors.keys())
            if not keys:
                return 0.0, {}
            loss_tensors = [self._total_loss_dict_tensors[k].detach().float().reshape(()) for k in keys]
            tok_tensors = [
                self._total_tokens_dict[k].detach().float().reshape(())
                if k in self._total_tokens_dict
                else torch.zeros((), device=loss_tensors[0].device, dtype=torch.float32)
                for k in keys
            ]
            vals = torch.stack(loss_tensors + tok_tensors).cpu().tolist()
            n = len(keys)
            total_loss_dict: dict[str, float] = {}
            for idx, k in enumerate(keys):
                denom_k = float(vals[n + idx])
                total_loss_dict[k] = float(vals[idx]) / denom_k if denom_k > 0.0 else 0.0
            return sum(total_loss_dict.values()), total_loss_dict

        denom = float(self.num_micro_steps)
        if denom <= 0.0:
            return 0.0, dict.fromkeys(self._total_loss_dict_tensors, 0.0)
        keys = list(self._total_loss_dict_tensors.keys())
        tensors: list[torch.Tensor] = []
        has_total = self._total_loss_tensor is not None
        if has_total:
            tensors.append(self._total_loss_tensor.detach().float().reshape(()))
        for k in keys:
            tensors.append(self._total_loss_dict_tensors[k].detach().float().reshape(()))
        if not tensors:
            return 0.0, {}
        vals = torch.stack(tensors).cpu().tolist()
        offset = 1 if has_total else 0
        total_loss = float(vals[0]) / denom if has_total else 0.0
        total_loss_dict = {k: float(vals[offset + idx]) / denom for idx, k in enumerate(keys)}
        return total_loss, total_loss_dict

    def finalize(self) -> tuple[float, dict[str, float], float | None]:
        """Return ``(total_loss, per_key_loss_dict, post_grad_scale)``."""
        grad_scale = self.finalize_grad_scale()
        total_loss, total_loss_dict = self.finalize_metrics()
        return total_loss, total_loss_dict, grad_scale
