# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright 2026 the HuggingFace Team. All rights reserved.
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

"""DiffusionGemma vocabulary module: scaled word embeddings, chunked soft-embeddings,
dual-path Eq. 13 chunked loss, and entropy-bounded block-diffusion generation FSM."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ......distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from ......ops.batch_invariant import set_batch_invariant_mode
from ......ops.batch_invariant.patch import is_batch_invariant_mode_enabled
from ......utils.constants import IGNORE_INDEX
from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ....mixins.base_mixin import BaseMixin
from ....mixins.inference_module_mixin import InferenceModuleMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ...llada.text_encoder.loss_utils import dllm_masked_cross_entropy, dllm_micro_batch_mean_loss
from ...module_modeling_base import PretrainedOmniModule
from ..llm.modeling import _packs_samples, encoder_segments, sharded_ar_slice, sum_over_shards
from .configuration import DiffusionGemmaTextEncoderConfig
from .processing import (
    DiffusionGemmaCollator,
    DiffusionGemmaTextEncoderPreprocessor,
    _build_diffusion_gemma_decoder_targets,
)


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


SIGNAL_TEXT_DONE = "text_done"
_END_OF_TURN_TOKENS = ("<turn|>", "<end_of_turn>")


class DiffusionGemmaTextScaledWordEmbedding(nn.Embedding):
    """Word embedding table scaled by ``embed_scale`` (``sqrt(hidden_size)``)."""

    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int, embed_scale: float = 1.0):
        super().__init__(num_embeddings, embedding_dim, padding_idx)
        self.scalar_embed_scale = embed_scale
        self.register_buffer("embed_scale", torch.tensor(embed_scale), persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return super().forward(input_ids) * self.embed_scale.to(self.weight.dtype)


# ── Chunked LM-head loss & soft self-conditioning helpers ─────────────────────


def _first_eos_token_id(eos_token_id: int | list[int] | None) -> int:
    if isinstance(eos_token_id, (list, tuple)):
        eos_token_id = eos_token_id[0] if eos_token_id else 1
    return int(eos_token_id) if eos_token_id is not None else 1


def _other_tail_eos_mask(input_ids: torch.Tensor, is_real: torch.Tensor, eos_token_id: int) -> torch.Tensor:
    trailing = ((input_ids == int(eos_token_id)) & is_real).flip(-1).cummin(dim=-1).values.flip(-1)
    first = trailing & (trailing.to(torch.long).cumsum(dim=-1) == 1)
    return trailing & ~first


def _segment_ids(cu_seqlens: torch.Tensor, total: int) -> torch.Tensor:
    starts = cu_seqlens[1:-1].to(torch.long)
    ids = torch.zeros(total, dtype=torch.long, device=cu_seqlens.device)
    ids[starts] = 1
    return ids.cumsum(0)


def _segmented_tail_eos_mask(
    input_ids: torch.Tensor, is_real: torch.Tensor, eos_token_id: int, cu_seqlens: torch.Tensor
) -> torch.Tensor:
    total = input_ids.shape[1]
    device = input_ids.device
    segment = _segment_ids(cu_seqlens, total)
    ends = cu_seqlens[1:].to(torch.long)[segment]
    is_eos = (input_ids == int(eos_token_id)) & is_real
    suffix = torch.zeros(total + 1, dtype=torch.long, device=device)
    suffix[:total] = (~is_eos[0]).long().flip(0).cumsum(0).flip(0)
    trailing = is_eos & (suffix[torch.arange(total, device=device)] - suffix[ends] == 0)
    inclusive = trailing[0].long().cumsum(0)
    before = torch.cat([torch.zeros(1, dtype=torch.long, device=device), inclusive])[cu_seqlens[:-1].to(torch.long)][
        segment
    ]
    first = trailing & ((inclusive - before) == 1)
    return trailing & ~first


def encoder_ar_targets(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | dict | None = None,
    mm_token_type_ids: torch.Tensor | None = None,
    encoder_prompt_mask: torch.Tensor | None = None,
    mask_prompt_ar_loss: bool = False,
    mask_other_tail_eos: bool = True,
    eos_token_id: int = 1,
    cu_seqlens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(attention_mask, dict):
        raise ValueError("encoder_ar_targets requires a 2D `attention_mask`, not a mask dict.")
    if cu_seqlens is not None and input_ids.shape[0] != 1:
        raise ValueError(f"segmented AR targets require shape (1, T), got {tuple(input_ids.shape)}.")
    is_real = attention_mask.bool() if attention_mask is not None else torch.ones_like(input_ids, dtype=torch.bool)
    supervised = is_real.clone()
    supervised[:, 1:] &= is_real[:, :-1]
    supervised[:, 0] = False
    if cu_seqlens is not None:
        supervised[:, cu_seqlens[:-1].to(torch.long)] = False
    if mm_token_type_ids is not None:
        supervised &= mm_token_type_ids == 0
    if mask_prompt_ar_loss and encoder_prompt_mask is not None:
        supervised &= ~encoder_prompt_mask.bool()
    if mask_other_tail_eos:
        if cu_seqlens is None:
            supervised &= ~_other_tail_eos_mask(input_ids, is_real, eos_token_id)
        else:
            supervised &= ~_segmented_tail_eos_mask(input_ids, is_real, eos_token_id, cu_seqlens)

    labels = input_ids.masked_fill(~supervised, IGNORE_INDEX)
    if cu_seqlens is None:
        counts = supervised.sum(dim=-1, keepdim=True)
        weights = supervised.to(torch.float32) / counts.clamp(min=1)
        return labels, weights

    total = input_ids.shape[1]
    segment = _segment_ids(cu_seqlens, total)
    counts = torch.zeros(cu_seqlens.numel() - 1, dtype=torch.float32, device=input_ids.device)
    counts.index_add_(0, segment, supervised[0].to(torch.float32))
    weights = supervised.to(torch.float32) / counts.clamp(min=1)[segment]
    return labels, weights


class ChunkLoss(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        head_weight: torch.Tensor,
        head_bias: torch.Tensor | None,
        loss_forward: Callable,
        loss_kwargs_chunks: list[dict],
        chunk_size: int,
    ):
        if head_bias is not None:
            raise NotImplementedError("head_bias is not supported in ChunkLoss")
        device = hidden_states.device
        accumulated_loss = torch.tensor(0.0, device=device)
        grad_inputs = torch.empty_like(hidden_states)
        grad_weight = torch.zeros_like(head_weight)

        for hidden_states_chunk, grad_inputs_chunk, loss_kwargs in zip(
            torch.split(hidden_states, chunk_size, dim=1),
            torch.split(grad_inputs, chunk_size, dim=1),
            loss_kwargs_chunks,
            strict=False,
        ):
            (chunk_grad_input, chunk_grad_weight), (chunk_loss, _) = ChunkLoss.compute_loss(
                loss_forward, hidden_states_chunk, head_weight, head_bias, loss_kwargs
            )
            accumulated_loss.add_(chunk_loss)
            grad_inputs_chunk.copy_(chunk_grad_input)
            grad_weight.add_(chunk_grad_weight)

        ctx.save_for_backward(grad_inputs, grad_weight)
        return accumulated_loss

    @staticmethod
    def backward(ctx, *grad_output):
        grad_input, grad_weight = ctx.saved_tensors
        if torch.ne(grad_output[0], torch.tensor(1.0, device=grad_output[0].device)):
            grad_input = grad_input * grad_output[0]
            grad_weight = grad_weight * grad_output[0]
        return grad_input, grad_weight, None, None, None, None

    @staticmethod
    def compute_loss(
        loss_forward: Callable,
        chunk_input: torch.Tensor,
        head_weight: torch.Tensor,
        head_bias: torch.Tensor | None,
        chunk_loss_kwargs: dict,
    ):
        with torch.enable_grad():
            chunk_input = chunk_input.detach().requires_grad_()
            head_weight = head_weight.detach().requires_grad_()
            if head_bias is not None:
                head_bias = head_bias.detach().requires_grad_()
            chunk_loss, chunk_logits = loss_forward(chunk_input, head_weight, head_bias, **chunk_loss_kwargs)
            grad_input, grad_weight = torch.autograd.grad(
                chunk_loss,
                (chunk_input, head_weight),
                allow_unused=False,
            )
        return (grad_input.detach(), grad_weight.detach()), (chunk_loss.detach(), chunk_logits.detach())


def chunked_weighted_causal_loss(
    hidden_states: torch.Tensor,
    head_weight: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    softcapping: float | None = None,
    logit_elements_per_chunk: int = 2**26,
) -> torch.Tensor:
    labels = labels[:, 1:]
    weights = weights[:, 1:]
    hidden_states = hidden_states[:, :-1, :].contiguous()
    if labels.shape != weights.shape or hidden_states.shape[:-1] != labels.shape:
        raise ValueError("encoder hidden states, labels, and weights shape mismatch.")
    labels = labels.to(device=hidden_states.device)
    weights = weights.to(device=hidden_states.device, dtype=torch.float32).masked_fill(labels == IGNORE_INDEX, 0.0)

    def loss_forward(hidden_chunk, weight, bias, labels, weights):
        del bias
        logits = F.linear(hidden_chunk.reshape(-1, hidden_chunk.size(-1)), weight).float()
        if softcapping is not None:
            logits = torch.tanh(logits / softcapping) * softcapping
        per_token = F.cross_entropy(logits, labels.reshape(-1), ignore_index=IGNORE_INDEX, reduction="none")
        return (per_token * weights.reshape(-1)).sum(), logits.new_empty(0)

    chunk_size = max(1, logit_elements_per_chunk // (hidden_states.shape[0] * head_weight.shape[0]))
    chunk_kwargs = [
        {"labels": lc, "weights": wc}
        for lc, wc in zip(
            torch.split(labels.contiguous(), chunk_size, dim=1),
            torch.split(weights.contiguous(), chunk_size, dim=1),
            strict=True,
        )
    ]
    return ChunkLoss.apply(hidden_states, head_weight, None, loss_forward, chunk_kwargs, chunk_size)


def chunked_weighted_diffusion_loss(
    hidden_states: torch.Tensor,
    head_weight: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    softcapping: float | None = None,
    logit_elements_per_chunk: int = 2**26,
) -> torch.Tensor:
    if labels.shape != weights.shape or hidden_states.shape[:-1] != labels.shape:
        raise ValueError("decoder hidden states, labels, and weights shape mismatch.")
    hidden_states = hidden_states.reshape(1, -1, hidden_states.shape[-1]).contiguous()
    labels = labels.reshape(1, -1).contiguous().to(device=hidden_states.device)
    weights = weights.reshape(1, -1).contiguous().to(device=hidden_states.device, dtype=torch.float32)
    weights = weights.masked_fill(labels == IGNORE_INDEX, 0.0)

    def loss_forward(hidden_chunk, weight, bias, labels, weights):
        del bias
        logits = F.linear(hidden_chunk.reshape(-1, hidden_chunk.size(-1)), weight).float()
        if softcapping is not None:
            logits = torch.tanh(logits / softcapping) * softcapping
        per_token = F.cross_entropy(logits, labels.reshape(-1), ignore_index=IGNORE_INDEX, reduction="none")
        return (per_token * weights.reshape(-1)).sum(), logits.new_empty(0)

    chunk_size = max(1, logit_elements_per_chunk // head_weight.shape[0])
    chunk_kwargs = [
        {"labels": lc, "weights": wc}
        for lc, wc in zip(torch.split(labels, chunk_size, dim=1), torch.split(weights, chunk_size, dim=1), strict=True)
    ]
    return ChunkLoss.apply(hidden_states, head_weight, None, loss_forward, chunk_kwargs, chunk_size)


def _probabilities(hidden: torch.Tensor, head_weight: torch.Tensor, softcapping: float | None) -> torch.Tensor:
    logits = F.linear(hidden, head_weight).float()
    if softcapping is not None:
        logits = torch.tanh(logits / softcapping) * softcapping
    return logits.softmax(dim=-1)


class _SelfConditioningEmbeddings(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, head_weight, embedding_weight, embed_scale, softcapping, chunk_size):
        ctx.save_for_backward(hidden, head_weight, embed_scale)
        ctx.softcapping = softcapping
        ctx.chunk_size = chunk_size
        chunks = [
            torch.matmul(_probabilities(chunk, head_weight, softcapping).to(embedding_weight.dtype), embedding_weight)
            for chunk in torch.split(hidden, chunk_size, dim=0)
        ]
        embeddings = torch.cat(chunks, dim=0)
        return embeddings * embed_scale.to(device=embeddings.device, dtype=embeddings.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        hidden, head_weight, embed_scale = ctx.saved_tensors
        if not ctx.needs_input_grad[2]:
            return None, None, None, None, None, None
        grad_output = grad_output * embed_scale.to(device=grad_output.device, dtype=grad_output.dtype)
        grad_embedding = None
        for chunk, grad_chunk in zip(
            torch.split(hidden, ctx.chunk_size, dim=0),
            torch.split(grad_output, ctx.chunk_size, dim=0),
            strict=True,
        ):
            probs = _probabilities(chunk, head_weight, ctx.softcapping).to(grad_chunk.dtype)
            contrib = torch.matmul(probs.transpose(0, 1), grad_chunk)
            grad_embedding = contrib if grad_embedding is None else grad_embedding.add_(contrib)
        return None, None, grad_embedding, None, None, None


def chunked_self_conditioning_embeddings(
    hidden_states: torch.Tensor,
    head_weight: torch.Tensor,
    embedding_weight: torch.Tensor,
    embed_scale: torch.Tensor,
    softcapping: float | None = None,
    logit_elements_per_chunk: int = 2**26,
) -> torch.Tensor:
    if hidden_states.shape[-1] != head_weight.shape[-1] or head_weight.shape != embedding_weight.shape:
        raise ValueError("shape mismatch between hidden_states, head_weight, and embedding_weight.")
    if logit_elements_per_chunk < 1:
        raise ValueError("`logit_elements_per_chunk` must be positive.")
    leading_shape = hidden_states.shape[:-1]
    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    chunk_size = max(1, logit_elements_per_chunk // head_weight.shape[0])
    chunks = [
        torch.matmul(_probabilities(chunk, head_weight, softcapping).to(embedding_weight.dtype), embedding_weight)
        for chunk in torch.split(flat_hidden, chunk_size, dim=0)
    ]
    embeddings = torch.cat(chunks, dim=0).reshape(*leading_shape, embedding_weight.shape[-1])
    return embeddings * embed_scale.to(device=embeddings.device, dtype=embeddings.dtype)


def _nemo_aligned_self_conditioning_embeddings(
    hidden_states: torch.Tensor,
    head_weight: torch.Tensor,
    embedding_weight: torch.Tensor,
    embed_scale: torch.Tensor,
    softcapping: float | None = None,
    logit_elements_per_chunk: int = 2**26,
) -> torch.Tensor:
    if hidden_states.shape[-1] != head_weight.shape[-1] or head_weight.shape != embedding_weight.shape:
        raise ValueError("shape mismatch between hidden_states, head_weight, and embedding_weight.")
    leading_shape = hidden_states.shape[:-1]
    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1]).detach()
    chunk_size = max(1, logit_elements_per_chunk // head_weight.shape[0])
    with torch.enable_grad():
        embeddings = _SelfConditioningEmbeddings.apply(
            flat_hidden, head_weight.detach(), embedding_weight, embed_scale, softcapping, chunk_size
        )
        return embeddings.reshape(*leading_shape, embedding_weight.shape[-1])


# ── Entropy-bounded block-diffusion sampler helpers ───────────────────────────


@dataclass
class EntropyBoundedSamplerConfig:
    num_steps: int = 48
    entropy_budget: float = 0.1
    stop_threshold: float = 0.005
    temperature_max: float = 0.8
    temperature_min: float = 0.4


def acceptance_mask(entropies: torch.Tensor, entropy_budget: float) -> torch.Tensor:
    ordered, positions = torch.sort(entropies, dim=-1, stable=True)
    within_budget = (ordered.cumsum(dim=-1) - ordered) <= entropy_budget
    return torch.zeros_like(within_budget).scatter_(-1, positions, within_budget)


def _first_end_of_turn(canvas: torch.Tensor, eos_token_ids: Sequence[int]) -> int | None:
    if not len(eos_token_ids):
        return None
    is_end = torch.isin(canvas, torch.tensor(tuple(eos_token_ids), device=canvas.device, dtype=canvas.dtype))
    hits = is_end.nonzero(as_tuple=True)[0]
    return int(hits[0]) if hits.numel() else None


# ── OmniModule ────────────────────────────────────────────────────────────────


class TrainingMixin(TrainingModuleMixin):
    """Canvas-aware collation, self-conditioning draw, and Eq. 13 per-micro-batch sample-mean loss."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._collated_meta: dict[str, Any] = {}
        self._micro_batch_num_samples: int = 1
        self._generator: torch.Generator | None = None

    def _sampling_generator(self) -> torch.Generator:
        if self._generator is None:
            self._generator = torch.Generator(device="cpu")
            dp_rank = get_parallel_state().dp_rank if is_parallel_state_initialized() else 0
            self._generator.manual_seed(int(getattr(self.config, "corruption_seed", 0)) + dp_rank)
        return self._generator

    def rng_state_dict(self) -> dict[str, torch.Tensor]:
        """Sampling RNG state to checkpoint per rank; see :meth:`OmniModuleRuntime.extra_state`."""
        return {"generator": self._sampling_generator().get_state()}

    def load_rng_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self._sampling_generator().set_state(state["generator"])

    def _materialize_decoder_targets(self, feature: dict[str, Any]) -> dict[str, Any]:
        """Draw stochastic canvas corruption for uncorrupted preprocessor features using module RNG."""
        if "decoder_input_ids" in feature or "answer_ids" not in feature:
            return feature
        canvas, canvas_labels, loss_weight, decoder_context_mask, encoder_prompt_mask = (
            _build_diffusion_gemma_decoder_targets(
                feature["answer_ids"].to(device="cpu", dtype=torch.long),
                feature["answer_labels"].to(device="cpu", dtype=torch.long),
                feature["input_ids"].to(device="cpu", dtype=torch.long),
                int(self.config.canvas_length),
                int(self.config.vocab_size),
                float(getattr(self.config, "noise_eps", 1e-3)),
                _first_eos_token_id(self.config.eos_token_id),
                int(feature.get("blocks_in_encoder", 0)),
                bool(self.config.compute_all_canvas_df_loss),
                generator=self._sampling_generator(),
            )
        )
        return {
            "input_ids": feature["input_ids"],
            "attention_mask": feature["attention_mask"],
            "decoder_context_mask": decoder_context_mask,
            "encoder_prompt_mask": encoder_prompt_mask,
            "decoder_input_ids": canvas,
            "labels": canvas_labels,
            "loss_weight": loss_weight,
        }

    @pre_forward("encode")
    def encode_pre(self, conversation_list: list[Any] = None, **kwargs: Any) -> dict[str, Any]:
        """Draw corruption targets with module RNG, collate carrier items, and draw self-conditioning."""
        if conversation_list is None:
            self._collated_meta = {}
            self._micro_batch_num_samples = 1
            return {k: kwargs[k] for k in ("input_ids", "decoder_input_ids") if k in kwargs}

        features = []
        for sample in conversation_list:
            for item in sample:
                value = getattr(item, "value", None)
                if isinstance(value, dict) and "input_ids" in value:
                    features.append(self._materialize_decoder_targets(value))
                    break
            else:
                raise ValueError(
                    "DiffusionGemmaTextEncoder: no processed item in this sample. The module's "
                    "preprocessor must run before the forward; check that `data_type: seedomni` "
                    "and `processing.py` are wired."
                )

        state = get_parallel_state()
        mode = getattr(self.config, "canvas_batching", None)
        pack = mode == "flat_seq_pack"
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

        prob = float(getattr(self.config, "self_conditioning_prob", 0.0) or 0.0)
        sc_active = bool(self.training and prob > 0.0 and "decoder_input_ids" in micro_batch)
        micro_batch["self_conditioning_active"] = sc_active
        micro_batch["self_conditioning_batch_invariant"] = is_batch_invariant_mode_enabled()
        if sc_active:
            n_samples = _canvas_sample_count(micro_batch["decoder_input_ids"], int(self.config.canvas_length))
            condition = (torch.rand(n_samples, generator=self._sampling_generator()) < prob).to(device)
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


class DiffusionGemmaTextEncoder(TrainingMixin, BaseMixin, InferenceModuleMixin, PretrainedOmniModule):
    """Scaled embedding table, optional untied LM head, chunked Eq. 13 loss, and block-diffusion FSM."""

    config_class = DiffusionGemmaTextEncoderConfig
    preprocessor_class = DiffusionGemmaTextEncoderPreprocessor
    base_model_prefix = "diffusion_gemma_text_encoder"
    _no_split_modules: list[str] = []
    SIGNAL_TEXT_DONE = SIGNAL_TEXT_DONE

    def _check_and_adjust_attn_implementation(self, attn_implementation: Any, **kwargs: Any):
        del kwargs
        return attn_implementation

    def __init__(self, config: DiffusionGemmaTextEncoderConfig):
        super().__init__(config)
        self.config = config
        self.embed_tokens = DiffusionGemmaTextScaledWordEmbedding(
            config.vocab_size,
            config.hidden_size,
            padding_idx=config.pad_token_id,
            embed_scale=float(config.hidden_size) ** 0.5,
        )
        self.lm_head: nn.Linear | None = (
            None if config.tie_word_embeddings else nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        )
        self.final_logit_softcapping = config.final_logit_softcapping
        self._reset_diffusion_state()
        self.post_init()

    def _reset_diffusion_state(self) -> None:
        self._dg_phase: str = "prompt"
        self._dg_block: int = 0
        self._dg_step: int = 0
        self._dg_canvas: torch.Tensor | None = None
        self._dg_prev_prediction: torch.Tensor | None = None
        self._dg_last_prediction: torch.Tensor | None = None
        self._dg_generated: list[torch.Tensor] = []
        self._dg_generator: torch.Generator | None = None
        self._dg_sampler: EntropyBoundedSamplerConfig | None = None
        self._dg_max_blocks: int = 4
        self._dg_done: bool = False

    def reset_local_inference_state(self) -> None:
        super().reset_local_inference_state()
        self._reset_diffusion_state()

    def freeze_model(self) -> None:
        if getattr(self.config, "freeze", False):
            self.requires_grad_(False)

    @property
    def tokenizer(self) -> Any:
        return getattr(self, "_tokenizer", None)

    @tokenizer.setter
    def tokenizer(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def _head_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight

    def _project_softcapped(self, hidden_states: torch.Tensor) -> torch.Tensor:
        weight = self._head_weight()
        logits = F.linear(hidden_states.to(weight.dtype), weight).to(torch.float32)
        if self.final_logit_softcapping is not None:
            logits = torch.tanh(logits / self.final_logit_softcapping) * self.final_logit_softcapping
        return logits

    def encode(
        self,
        input_ids: torch.LongTensor | None = None,
        decoder_input_ids: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        out: dict[str, Any] = {}
        if input_ids is not None:
            image_mask = input_ids == self.config.image_token_id
            if bool(image_mask.any()):
                safe_ids = input_ids.clone()
                safe_ids[image_mask] = self.config.pad_token_id
            else:
                safe_ids = input_ids
            out["encoder_inputs_embeds"] = self.embed_tokens(safe_ids)
            out["image_mask"] = image_mask
        if decoder_input_ids is not None:
            out["decoder_inputs_embeds"] = self.embed_tokens(decoder_input_ids)
        return out

    def soft_embed(
        self,
        self_cond_hidden_states: torch.FloatTensor | None = None,
        self_conditioning_batch_invariant: bool = False,
        logit_elements_per_chunk: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        if self_cond_hidden_states is None:
            return {"self_conditioning_embeddings": None}
        chunk_kwargs: dict[str, Any] = {}
        if logit_elements_per_chunk is not None:
            chunk_kwargs["logit_elements_per_chunk"] = logit_elements_per_chunk
        keep_embed_grad = os.environ.get("VEOMNI_ALIGN_NEMO_SELF_COND_EMBED_GRAD", "0") == "1"
        build_embeddings = (
            _nemo_aligned_self_conditioning_embeddings if keep_embed_grad else chunked_self_conditioning_embeddings
        )
        grad_ctx = contextlib.nullcontext() if keep_embed_grad else torch.no_grad()
        with grad_ctx, set_batch_invariant_mode(bool(self_conditioning_batch_invariant)):
            embeddings = build_embeddings(
                self_cond_hidden_states,
                self._head_weight(),
                self.embed_tokens.weight,
                self.embed_tokens.embed_scale,
                softcapping=self.final_logit_softcapping,
                **chunk_kwargs,
            )
        return {"self_conditioning_embeddings": embeddings}

    def _encoder_ar_term(
        self,
        encoder_hidden: torch.Tensor,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.LongTensor | None,
        mm_token_type_ids: torch.LongTensor | None,
        encoder_prompt_mask: torch.Tensor | None,
        encoder_ar_row_weight: torch.Tensor | None,
        pack_samples: bool,
    ) -> torch.Tensor:
        ar_cu_seqlens = encoder_segments(position_ids)[0] if pack_samples else None
        ar_labels, ar_weights = encoder_ar_targets(
            input_ids,
            attention_mask,
            mm_token_type_ids,
            encoder_prompt_mask=encoder_prompt_mask,
            mask_prompt_ar_loss=self.config.mask_prompt_ar_loss,
            mask_other_tail_eos=self.config.mask_other_tail_eos,
            eos_token_id=_first_eos_token_id(self.config.eos_token_id),
            cu_seqlens=ar_cu_seqlens,
        )
        if encoder_ar_row_weight is not None:
            scale = encoder_ar_row_weight.to(device=ar_weights.device, dtype=ar_weights.dtype).reshape(-1)
            if ar_cu_seqlens is None:
                ar_weights = ar_weights * scale.reshape(-1, 1)
            else:
                segments = ar_cu_seqlens.numel() - 1
                if scale.numel() != segments:
                    raise ValueError(f"`encoder_ar_row_weight` has {scale.numel()} weights for {segments} segments.")
                ar_weights = ar_weights * scale[_segment_ids(ar_cu_seqlens, input_ids.shape[1])]

        if get_parallel_state().sp_enabled:
            encoder_hidden, ar_labels, ar_weights = sharded_ar_slice(encoder_hidden, ar_labels, ar_weights)
        loss = chunked_weighted_causal_loss(
            encoder_hidden,
            self._head_weight(),
            ar_labels,
            ar_weights.to(encoder_hidden.device),
            softcapping=self.final_logit_softcapping,
        )
        return sum_over_shards(loss)

    def decode(
        self,
        hidden_states: torch.FloatTensor | None = None,
        encoder_hidden_states: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        loss_weight: torch.Tensor | None = None,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        encoder_prompt_mask: torch.Tensor | None = None,
        encoder_ar_row_weight: torch.Tensor | None = None,
        pack_samples: bool = False,
        return_logits: bool = False,
        logit_elements_per_chunk: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        if hidden_states is None:
            raise ValueError("DiffusionGemmaTextEncoder.decode requires `hidden_states`.")
        pack_samples = _packs_samples(self.config, pack_samples)
        logits = self._project_softcapped(hidden_states) if return_logits else None

        loss = diffusion_loss = encoder_ar_loss = None
        if labels is not None:
            if loss_weight is None:
                raise ValueError("`loss_weight` is required when `labels` is provided.")
            if logits is None:
                chunk_kwargs: dict[str, Any] = {}
                if logit_elements_per_chunk is not None:
                    chunk_kwargs["logit_elements_per_chunk"] = logit_elements_per_chunk
                diffusion_loss = chunked_weighted_diffusion_loss(
                    hidden_states,
                    self._head_weight(),
                    labels,
                    loss_weight,
                    softcapping=self.final_logit_softcapping,
                    **chunk_kwargs,
                )
            else:
                diffusion_loss = dllm_masked_cross_entropy(logits, labels, loss_weight, reduction="sum")

            loss = diffusion_loss
            if self.config.encoder_ar_loss and encoder_hidden_states is not None and input_ids is not None:
                encoder_ar_loss = self._encoder_ar_term(
                    encoder_hidden_states,
                    input_ids,
                    attention_mask,
                    position_ids,
                    mm_token_type_ids,
                    encoder_prompt_mask,
                    encoder_ar_row_weight,
                    pack_samples,
                )
                loss = loss + encoder_ar_loss

        return {
            "_loss": loss,
            "loss": loss,
            "diffusion_loss": diffusion_loss,
            "encoder_ar_loss": encoder_ar_loss,
            "logits": logits,
        }

    def _end_of_turn_ids(self) -> list[int]:
        tokenizer = self.tokenizer
        if tokenizer is None:
            return []
        candidates: set[int] = set()
        eot = getattr(tokenizer, "eot_token_id", None)
        if eot is not None:
            candidates.add(int(eot))
        for token in _END_OF_TURN_TOKENS:
            token_id = tokenizer.convert_tokens_to_ids(token)
            if token_id is not None and token_id != tokenizer.unk_token_id:
                candidates.add(int(token_id))
        return sorted(candidates)

    def _extract_prompt_inputs(self, conversation_list: Any) -> dict[str, torch.Tensor]:
        items = conversation_list or []
        if items and not isinstance(items[0], (list, tuple)):
            items = [items]
        for sample in items:
            for item in sample:
                value = getattr(item, "value", None)
                if isinstance(value, dict) and "input_ids" in value:
                    return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in value.items()}
        raise ValueError("DiffusionGemmaTextEncoder.generate: no encoded prompt in carrier.")

    def _sample_fresh_canvas(self, batch_size: int = 1) -> torch.Tensor:
        return torch.randint(
            0,
            self.config.vocab_size,
            (batch_size, self.config.canvas_length),
            generator=self._dg_generator,
            device=self.device,
            dtype=torch.long,
        )

    @staticmethod
    def _strip_thinking_channel_tokens(tokens: list[int], tokenizer: Any) -> list[int]:
        """Remove complete ``<|channel>...<channel|>`` thinking spans before decoding."""
        if tokenizer is None or not tokens or not hasattr(tokenizer, "convert_tokens_to_ids"):
            return tokens
        soc_id = tokenizer.convert_tokens_to_ids("<|channel>")
        eoc_id = tokenizer.convert_tokens_to_ids("<channel|>")
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if not isinstance(soc_id, int) or not isinstance(eoc_id, int) or soc_id == eoc_id:
            return tokens
        if unk_id is not None and (soc_id == unk_id or eoc_id == unk_id):
            return tokens
        out: list[int] = []
        i = 0
        n = len(tokens)
        while i < n:
            if tokens[i] == soc_id:
                try:
                    end = tokens.index(eoc_id, i + 1)
                except ValueError:
                    # Unclosed channel (truncated mid-thought): keep remaining tokens.
                    out.extend(tokens[i + 1 :])
                    break
                i = end + 1
            else:
                out.append(tokens[i])
                i += 1
        return out

    def _finish_generation(self) -> dict[str, Any]:
        if self._dg_generated:
            tokens = torch.cat(self._dg_generated, dim=-1)[0].tolist()
        elif self._dg_last_prediction is not None:
            tokens = self._dg_last_prediction[0].tolist()
        else:
            tokens = []
        tokenizer = self.tokenizer
        clean_tokens = self._strip_thinking_channel_tokens(tokens, tokenizer)
        text = tokenizer.decode(clean_tokens, skip_special_tokens=True) if tokenizer is not None else ""
        self._dg_done = True
        return {
            FSM_SIGNAL_KEY: SIGNAL_TEXT_DONE,
            "generated": {"type": "text", "value": text, "meta": {"token_ids": clean_tokens, "raw_token_ids": tokens}},
            "decoder_inputs_embeds": None,
            "self_conditioning_embeddings": None,
            "commit_canvas_embeds": None,
            "dg_hidden_states": None,
            "is_prompt_prefill": False,
        }

    @torch.no_grad()
    def generate(
        self,
        conversation_list: Any = None,
        dg_hidden_states: torch.Tensor | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        if self._dg_done:
            return {"decoder_inputs_embeds": None, "commit_canvas_embeds": None, "is_prompt_prefill": False}

        gk = generation_kwargs or {}
        if self._dg_phase == "prompt":
            prompt_inputs = self._extract_prompt_inputs(conversation_list)
            input_ids = prompt_inputs["input_ids"]
            if input_ids.dim() == 1:
                input_ids = input_ids.unsqueeze(0)
            if input_ids.shape[0] != 1:
                raise ValueError(f"DiffusionGemmaTextEncoder.generate handles 1 sequence, got {input_ids.shape[0]}.")
            enc = self.encode(input_ids=input_ids)
            self._dg_sampler = EntropyBoundedSamplerConfig(
                num_steps=int(gk.get("num_steps", 48)),
                entropy_budget=float(gk.get("entropy_budget", 0.1)),
                stop_threshold=float(gk.get("stop_threshold", 0.005)),
                temperature_max=float(gk.get("temperature_max", 0.8)),
                temperature_min=float(gk.get("temperature_min", 0.4)),
            )
            self._dg_max_blocks = int(gk.get("max_blocks", 4))
            gen = gk.get("generator")
            if isinstance(gen, torch.Generator):
                self._dg_generator = gen
            elif gk.get("seed") is not None:
                self._dg_generator = torch.Generator(device=self.device).manual_seed(int(gk["seed"]))
            self._dg_phase = "diffuse"
            return {
                "encoder_inputs_embeds": enc["encoder_inputs_embeds"],
                "image_mask": enc["image_mask"],
                "attention_mask": prompt_inputs.get("attention_mask"),
                "pixel_values": prompt_inputs.get("pixel_values"),
                "image_position_ids": prompt_inputs.get("image_position_ids"),
                "mm_token_type_ids": prompt_inputs.get("mm_token_type_ids"),
                "is_prompt_prefill": True,
            }

        if self._dg_canvas is None:
            self._dg_canvas = self._sample_fresh_canvas(batch_size=1)
            self._dg_step = 0
            self._dg_prev_prediction = None
            return {
                "decoder_inputs_embeds": self.encode(decoder_input_ids=self._dg_canvas)["decoder_inputs_embeds"],
                "self_conditioning_embeddings": None,
                "commit_canvas_embeds": None,
                "is_prompt_prefill": False,
            }

        if dg_hidden_states is None:
            raise RuntimeError("DiffusionGemmaTextEncoder.generate expects `dg_hidden_states`.")

        sampler = self._dg_sampler or EntropyBoundedSamplerConfig()
        logits = self.decode(hidden_states=dg_hidden_states, return_logits=True)["logits"]
        prediction = logits.argmax(dim=-1)
        self._dg_last_prediction = prediction

        remaining = 1.0 - self._dg_step / sampler.num_steps
        temperature = (sampler.temperature_max - sampler.temperature_min) * remaining + sampler.temperature_min
        probabilities = (logits / temperature).softmax(dim=-1, dtype=torch.float32)
        entropies = torch.special.entr(probabilities).sum(dim=-1)

        settled = bool((entropies.mean(dim=-1) <= sampler.stop_threshold).all().item())
        block_done = (
            self._dg_step > 0
            and settled
            and self._dg_prev_prediction is not None
            and torch.equal(prediction, self._dg_prev_prediction)
        ) or (self._dg_step >= sampler.num_steps - 1)

        if not block_done:
            self._dg_prev_prediction = prediction
            self._dg_step += 1
            soft_probs = logits.softmax(dim=-1, dtype=torch.float32).to(self.embed_tokens.weight.dtype)
            soft_embeds = torch.matmul(soft_probs, self.embed_tokens.weight) * self.embed_tokens.embed_scale.to(
                self.embed_tokens.weight.dtype
            )
            sampled = torch.multinomial(
                probabilities.reshape(-1, self.config.vocab_size),
                num_samples=1,
                generator=self._dg_generator,
            ).reshape(1, self.config.canvas_length)
            accepted = acceptance_mask(entropies, sampler.entropy_budget)
            renoised = self._sample_fresh_canvas(batch_size=1)
            self._dg_canvas = torch.where(accepted, sampled, renoised)
            return {
                "decoder_inputs_embeds": self.encode(decoder_input_ids=self._dg_canvas)["decoder_inputs_embeds"],
                "self_conditioning_embeddings": soft_embeds,
                "commit_canvas_embeds": None,
                "is_prompt_prefill": False,
            }

        eos_ids = self._end_of_turn_ids()
        end = _first_end_of_turn(prediction[0], eos_ids)
        self._dg_generated.append(prediction[:, : end + 1] if end is not None else prediction)
        if end is not None or self._dg_block >= self._dg_max_blocks - 1:
            return self._finish_generation()

        self._dg_block += 1
        self._dg_step = 0
        self._dg_prev_prediction = None
        self._dg_canvas = self._sample_fresh_canvas(batch_size=1)
        enc = self.encode(input_ids=prediction, decoder_input_ids=self._dg_canvas)
        return {
            "commit_canvas_embeds": enc["encoder_inputs_embeds"],
            "decoder_inputs_embeds": enc["decoder_inputs_embeds"],
            "self_conditioning_embeddings": None,
            "is_prompt_prefill": False,
        }

    def finalize(self, *, ctx: dict[str, Any]) -> dict[str, Any]:
        del ctx
        return self._finish_generation()


__all__ = [
    "ChunkLoss",
    "DiffusionGemmaTextEncoder",
    "DiffusionGemmaTextScaledWordEmbedding",
    "EntropyBoundedSamplerConfig",
    "SIGNAL_TEXT_DONE",
    "acceptance_mask",
    "chunked_self_conditioning_embeddings",
    "chunked_weighted_causal_loss",
    "chunked_weighted_diffusion_loss",
    "encoder_ar_targets",
]
