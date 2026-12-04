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

"""Training hooks for :class:`DiffusionGemmaTextEncoder`.

* ``encode_pre`` / ``encode_post``: runs :class:`DiffusionGemmaCollator`, aligns
  canvas counts across ranks when not using ``flat_seq_pack``, draws the
  per-canvas Bernoulli ``self_conditioning_mask`` from PyTorch's RNG (saved and
  restored by ``GlobalStateCallback``), and attaches the collated tensors to the
  graph batch after embedding lookup.
* ``soft_embed_pre``: forwards ``self_cond_hidden_states`` + batch-invariance flag.
* ``decode_pre`` / ``decode_post``: computes Eq. 13 dual-path chunked loss and
  returns the per-micro-batch sample mean (with ``_loss_tokens`` carrying the
  local supervised sample count for ``OmniTrainer``).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from .......distributed.parallel_state import get_parallel_state
from .......ops.batch_invariant.patch import is_batch_invariant_mode_enabled
from .......utils.dist_utils import all_reduce
from .....mixins.base_mixin import BaseMixin
from .....mixins.inference_module_mixin import InferenceModuleMixin
from .....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....llada.text_encoder.loss_utils import dllm_micro_batch_mean_loss
from ..modeling import DiffusionGemmaTextEncoder
from ..processing import DiffusionGemmaCollator, _local_canvas_count, pad_decoder_canvases


_DECODE_KEYS = (
    "hidden_states",
    "encoder_hidden_states",
    "labels",
    "loss_weight",
    "input_ids",
    "attention_mask",
    "position_ids",
    "mm_token_type_ids",
    "encoder_prompt_mask",
    "encoder_ar_row_weight",
    "pack_samples",
    "logit_elements_per_chunk",
)


def _canvas_sample_count(decoder_input_ids: torch.Tensor, canvas_length: int) -> int:
    if decoder_input_ids.ndim == 3:
        return int(decoder_input_ids.shape[0] * decoder_input_ids.shape[1])
    batch, seq = decoder_input_ids.shape[:2]
    if seq == canvas_length:
        return batch
    if canvas_length < 1 or seq % canvas_length != 0:
        raise ValueError(f"A canvas row of {seq} tokens is not a whole number of {canvas_length}-token canvases.")
    return batch * (seq // canvas_length)


class TrainingMixin(TrainingModuleMixin):
    """Canvas-aware collation, self-conditioning draw, and Eq. 13 per-micro-batch sample-mean loss."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._collated_meta: dict[str, Any] = {}
        self._micro_batch_num_samples: int = 1

    @pre_forward("encode")
    def encode_pre(self, conversation_list: list[Any] = None, **kwargs: Any) -> dict[str, Any]:
        """Collate carrier items, align canvas counts across ranks, and draw the self-conditioning mask."""
        if conversation_list is None:
            self._collated_meta = {}
            self._micro_batch_num_samples = 1
            return {k: kwargs[k] for k in ("input_ids", "decoder_input_ids") if k in kwargs}

        features = []
        for sample in conversation_list:
            for item in sample:
                value = getattr(item, "value", None)
                if isinstance(value, dict) and "input_ids" in value:
                    features.append(value)
                    break
            else:
                raise ValueError(
                    "DiffusionGemmaTextEncoder: no processed item in this sample. The module's "
                    "preprocessor must run before the forward; check that `data_type: seedomni` "
                    "and `processing.py` are wired."
                )

        state = get_parallel_state()
        mode = getattr(self.config, "canvas_batching", None)
        pack = bool(mode in ("flat_seq", "flat_seq_pack"))
        collator = DiffusionGemmaCollator(
            pad_token_id=int(getattr(self.config, "pad_token_id", 0) or 0),
            pack_samples=pack,
            sp_size=state.sp_size,
        )
        micro_batch = collator(features)
        self._micro_batch_num_samples = int(micro_batch.pop("num_supervised_examples", len(features)))

        device = self.get_input_embeddings().weight.device
        micro_batch = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in micro_batch.items()
        }

        if mode != "flat_seq_pack" and dist.is_available() and dist.is_initialized():
            target_k = int(all_reduce(_local_canvas_count(micro_batch["decoder_input_ids"]), op="max"))
            micro_batch = pad_decoder_canvases(micro_batch, target_k)

        prob = float(getattr(self.config, "self_conditioning_prob", 0.0) or 0.0)
        sc_active = bool(self.training and prob > 0.0 and "decoder_input_ids" in micro_batch)
        micro_batch["self_conditioning_active"] = sc_active
        micro_batch["self_conditioning_batch_invariant"] = is_batch_invariant_mode_enabled()
        if sc_active:
            n_samples = _canvas_sample_count(micro_batch["decoder_input_ids"], int(self.config.canvas_length))
            condition = torch.rand(n_samples, device=device) < prob
            micro_batch["self_conditioning_mask"] = condition

        self._collated_meta = micro_batch
        return {
            "input_ids": micro_batch.get("input_ids"),
            "decoder_input_ids": micro_batch.get("decoder_input_ids"),
        }

    @post_forward("encode")
    def encode_post(self, **outputs: Any) -> dict[str, Any]:
        meta = self._collated_meta
        self._collated_meta = {}
        return {**meta, **outputs}

    @pre_forward("soft_embed")
    def soft_embed_pre(self, **kwargs: Any) -> dict[str, Any]:
        return {
            k: kwargs[k]
            for k in ("self_cond_hidden_states", "self_conditioning_batch_invariant", "logit_elements_per_chunk")
            if k in kwargs
        }

    @pre_forward("decode")
    def decode_pre(self, **kwargs: Any) -> dict[str, Any]:
        inputs = {k: kwargs[k] for k in _DECODE_KEYS if k in kwargs}
        inputs["return_logits"] = False
        return inputs

    @post_forward("decode")
    def decode_post(self, loss: torch.Tensor | None = None, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        if not isinstance(loss, torch.Tensor):
            return {}
        num_samples = self._micro_batch_num_samples
        mean_loss = dllm_micro_batch_mean_loss(loss, num_samples)
        return {
            "_loss": mean_loss,
            "_loss_tokens": torch.tensor(num_samples, dtype=torch.long, device=mean_loss.device),
        }


class VeOmniMixin(BaseMixin, TrainingMixin, InferenceModuleMixin):
    pass


class DiffusionGemmaTextEncoderAccelerated(VeOmniMixin, DiffusionGemmaTextEncoder):
    pass


__all__ = ["DiffusionGemmaTextEncoderAccelerated", "TrainingMixin", "VeOmniMixin"]
