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

from ..distributed.parallel_state import get_parallel_state
from .constants import IGNORE_INDEX
from .dist_utils import all_reduce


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
            token_len["foundation_tokens"] += torch.sum(obj["labels"] != IGNORE_INDEX)  # text tokens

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


def mean_global_loss(
    losses: Union[dict[str, torch.Tensor], torch.Tensor],
    micro_batch_token_len: dict[str, torch.Tensor],
    micro_batches_token_len: dict[str, torch.Tensor],
    global_micro_batches_token_len: dict[str, float] | None = None,
):
    """Calcuate the global mean loss. Avg on all_reduced_token_num instead of on dp_size.
    - cur_losses[key] = cur_loss * cur_token_num / global_batches_token_num * get_parallel_state().fsdp_size
    # fsdp by default divides gradients by its size, so we need to multiply by fsdp_size
    """
    loss_dict = {}

    if isinstance(losses, torch.Tensor):  # text loss only
        losses = {"foundation_loss": losses}

    for key, cur_loss in losses.items():
        loss_name = key.split("_loss")[0]  # foundation/image_decoder/**

        cur_token_len = micro_batch_token_len[f"{loss_name}_tokens"]
        if get_parallel_state().sp_enabled:
            cur_token_len = all_reduce(cur_token_len.item(), op="sum", group=get_parallel_state().sp_group)

        if global_micro_batches_token_len is None:
            all_reduced_len = all_reduce((micro_batches_token_len[f"{loss_name}_tokens"].item()), op="sum")
        else:
            all_reduced_len = global_micro_batches_token_len[f"{loss_name}_tokens"]

        if all_reduced_len != 0:
            cur_loss = cur_loss * cur_token_len / all_reduced_len * get_parallel_state().fsdp_size
        else:
            if not torch.allclose(cur_loss, torch.zeros_like(cur_loss)):
                raise ValueError(
                    f"The all_reduced_len for {loss_name}_tokens is 0, but the cur_loss is not 0: {cur_loss}"
                )

        if get_parallel_state().sp_enabled:
            cur_loss = cur_loss / get_parallel_state().sp_size

        loss_dict[key] = cur_loss

    return loss_dict


def reduce_global_loss_token(micro_batches_token_len: dict[str, torch.Tensor]) -> dict[str, float]:
    """All-reduce per-step loss-token denominators once for reuse across micro-batches."""
    return {key: all_reduce(value.item(), op="sum") for key, value in micro_batches_token_len.items()}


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
                    tok_k if k not in self._total_tokens_dict else (self._total_tokens_dict[k] + tok_k)
                )
        else:
            loss_w = loss.detach().float()
            self._total_loss_tensor = loss_w if self._total_loss_tensor is None else (self._total_loss_tensor + loss_w)
            for k, v in loss_dict.items():
                v_w = v.detach().float()
                self._total_loss_dict_tensors[k] = (
                    v_w if k not in self._total_loss_dict_tensors else (self._total_loss_dict_tensors[k] + v_w)
                )

    def finalize(self) -> tuple[float, dict[str, float], float | None]:
        """Return ``(total_loss, per_key_loss_dict, post_grad_scale)``."""
        if self.loss_reduction == "token_mean":
            if self._single_loss_scaled_in_post and len(self._total_tokens_dict) > 1:
                raise ValueError(
                    "train.loss_reduction='token_mean' observed inconsistent loss keys across micro-batches "
                    f"in the same step: {list(self._total_tokens_dict.keys())}."
                )
            grad_scale: float | None = None
            if self._single_loss_scaled_in_post and len(self._total_tokens_dict) == 1:
                denom = float(next(iter(self._total_tokens_dict.values())).item())
                if denom > 0.0:
                    grad_scale = 1.0 / denom
            total_loss_dict: dict[str, float] = {}
            for k, v in self._total_loss_dict_tensors.items():
                denom_k = float(self._total_tokens_dict[k].item()) if k in self._total_tokens_dict else 0.0
                total_loss_dict[k] = float(v.item()) / denom_k if denom_k > 0.0 else 0.0
            return sum(total_loss_dict.values()), total_loss_dict, grad_scale

        denom = float(self.num_micro_steps)
        total_loss = (
            float(self._total_loss_tensor.item()) / denom
            if (self._total_loss_tensor is not None and denom > 0.0)
            else 0.0
        )
        total_loss_dict = {
            k: float(v.item()) / denom if denom > 0.0 else 0.0 for k, v in self._total_loss_dict_tensors.items()
        }
        return total_loss, total_loss_dict, None
