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

"""LLaDA word-token embedding + LM head + masked-diffusion FSM.

Owns ``embed_tokens`` and (when untied) ``lm_head`` via :class:`TextEncoder`:
when ``tie_word_embeddings=True``, both ``encode`` and ``decode`` share the
single ``embed_tokens`` table through ``embed_tokens.project``; when untied,
``lm_head`` is a separate ``nn.Linear``.

In training, the graph calls ``.encode`` before the backbone (``llada_llm`` /
``llada_moe_llm``) and ``.decode`` after it to compute the in-place masked CE
sum over masked positions. In inference, ``generate`` manages the partially
decoded row ``_diff_x``: each FSM step embeds ``_diff_x`` for the backbone, and
on the next pass projects the backbone's ``llada_hidden_states`` to commit the
most confident masked positions until ``text_done``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from ......distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from ......distributed.sequence_parallel.loss import reduce_sequence_parallel_loss
from ......ops import VeomniOp
from ......utils.constants import IGNORE_INDEX
from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ...text_encoder.modeling import TextEncoder
from .configuration import LladaTextEncoderConfig
from .processing import LladaTextEncoderPreprocessor


#: Emitted when the masked span is fully decoded (or truncated by EOS).
SIGNAL_TEXT_DONE = "text_done"


def add_packed_varlen_kwargs(
    batch: dict[str, Any],
    sample_lengths: list[int],
    device: torch.device,
) -> None:
    """Populate FlashAttention varlen kwargs from CPU ``sample_lengths`` with zero host-device syncs."""
    cu_cpu = torch.zeros(len(sample_lengths) + 1, dtype=torch.int32)
    if sample_lengths:
        cu_cpu[1:] = torch.tensor(sample_lengths, dtype=torch.int32).cumsum(0)
    cu = cu_cpu.to(device=device)
    max_len = max(sample_lengths, default=0)
    batch["cu_seq_lens_q"] = cu
    batch["cu_seq_lens_k"] = cu
    batch["max_length_q"] = max_len
    batch["max_length_k"] = max_len


def _count_supervised_samples(micro_batch: dict[str, torch.Tensor]) -> int:
    """Count supervised samples in one packed or padded micro-batch."""
    marker = micro_batch.get("answer_mask", micro_batch["loss_weight"])
    position_ids = micro_batch.get("position_ids")
    if position_ids is not None and position_ids.dim() == 3:
        position_ids = position_ids[:, 0, :]
    if position_ids is None or position_ids.shape != marker.shape:
        return int((marker.sum(dim=-1) > 0).sum())
    count = 0
    for row_positions, row_weight in zip(position_ids, marker):
        starts = row_positions == 0
        starts[0] = True
        segment_ids = starts.cumsum(dim=0) - 1
        per_segment = torch.zeros(int(segment_ids[-1]) + 1, dtype=torch.float64, device=row_weight.device)
        per_segment.index_add_(0, segment_ids, row_weight.to(torch.float64))
        count += int((per_segment > 0).sum())
    return count


class TrainingMixin(TrainingModuleMixin):
    """Embed ``type == "text"`` items on ``encode`` and reduce masked CE on ``decode``.

    Shared across pure-text backbones (``llada_llm``, ``llada_moe_llm``) and
    multimodal backbones (``llada_v_llm``): ``encode_post`` writes each text
    item's ``inputs_embeds`` back onto its ``ConversationItem`` (so multimodal
    LLMs can interleave text and non-text embeddings in conversation order) and
    also publishes packed text tensors for pure-text backbones.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._packed_meta: dict[str, Any] = {}
        self._text_item_spans: list[tuple[Any, int]] = []
        self._pending_aux: tuple[torch.Tensor | None, float] = (None, 0.0)
        self._micro_batch_num_samples: int = 1

    @pre_forward("encode")
    def encode_pre(self, conversation_list: list[Any] = None, **kwargs: Any) -> dict[str, Any]:
        """Gather ``type == "text"`` ``input_ids`` into one batched embed call.

        Stochastic dLLM masking runs downstream on the trainable LLM module
        (``llada_llm`` / ``llada_moe_llm`` / ``llada_v_llm``) so the corruption
        RNG stays checkpointed even when this encoder is frozen (e.g. LoRA).
        """
        state = get_parallel_state()
        if state.sp_enabled:
            raise NotImplementedError(
                "LladaTextEncoder does not implement sequence parallelism yet: `encode_pre` hands the whole "
                f"packed row to every rank, so the loss would be wrong with sp_size={state.sp_size}. Run with "
                "`ulysses_size: 1` and `cp_size: 1`, or slice the batch in `encode_pre` first."
            )
        if conversation_list is None:
            self._packed_meta = {}
            self._text_item_spans = []
            ids = kwargs.get("input_ids")
            self._micro_batch_num_samples = int(ids.shape[0]) if isinstance(ids, torch.Tensor) and ids.ndim >= 2 else 1
            return {"input_ids": ids} if ids is not None else {}

        device = self.embed_tokens.weight.device

        input_ids: list[torch.Tensor] = []
        attention_mask: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        loss_weight: list[torch.Tensor] = []
        position_ids: list[torch.Tensor] = []
        sample_lengths: list[int] = []
        item_spans: list[tuple[Any, int]] = []
        has_loss_weight = True

        for sample in conversation_list:
            sample_text_items = [
                item
                for item in sample
                if getattr(item, "type", None) == "text"
                and isinstance(getattr(item, "value", None), dict)
                and "input_ids" in item.value
            ]
            if not sample_text_items:
                raise ValueError(
                    "LladaTextEncoder: no processed text item in this sample. The module's preprocessor "
                    "must run before the forward; check that `data_type: seedomni` and `processing.py` are wired."
                )
            sample_len = 0
            for item in sample_text_items:
                r = item.value
                ids = r["input_ids"].to(device=device, dtype=torch.long).reshape(-1)
                n = int(ids.numel())
                input_ids.append(ids)
                attention_mask.append(r["attention_mask"].to(device=device, dtype=torch.long).reshape(-1))
                labels.append(r["labels"].to(device=device, dtype=torch.long).reshape(-1))
                if "loss_weight" in r:
                    loss_weight.append(r["loss_weight"].to(device=device, dtype=torch.float32).reshape(-1))
                else:
                    has_loss_weight = False
                item_spans.append((item, n))
                sample_len += n
            position_ids.append(torch.arange(sample_len, device=device, dtype=torch.long))
            sample_lengths.append(sample_len)

        self._micro_batch_num_samples = (
            self._count_conversation_samples(conversation_list) if has_loss_weight else len(conversation_list)
        )

        packed: dict[str, Any] = {
            "attention_mask": torch.cat(attention_mask).unsqueeze(0),
            "labels": torch.cat(labels).unsqueeze(0),
            "position_ids": torch.cat(position_ids).unsqueeze(0),
        }
        if has_loss_weight:
            packed["loss_weight"] = torch.cat(loss_weight).unsqueeze(0)
        add_packed_varlen_kwargs(packed, sample_lengths, device)
        self._packed_meta = packed
        self._text_item_spans = item_spans
        return {"input_ids": torch.cat(input_ids).unsqueeze(0)}

    @post_forward("encode")
    def encode_post(
        self,
        inputs_embeds: torch.Tensor,
        mask_embed: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Write each text item's embeddings onto the carrier and publish packed text tensors."""
        del kwargs
        meta = self._packed_meta
        spans = self._text_item_spans
        self._packed_meta = {}
        self._text_item_spans = []
        if spans:
            flat = inputs_embeds.squeeze(0) if inputs_embeds.dim() == 3 else inputs_embeds
            offset = 0
            for item, length in spans:
                item.value = {**item.value, "inputs_embeds": flat[offset : offset + length]}
                offset += length
        out: dict[str, Any] = {"inputs_embeds": inputs_embeds, **meta}
        if mask_embed is not None:
            out["mask_embed"] = mask_embed
        return out

    @pre_forward("decode")
    def decode_pre(
        self,
        hidden_states: torch.Tensor = None,
        labels: torch.LongTensor = None,
        loss_weight: torch.Tensor = None,
        aux_loss: torch.Tensor | None = None,
        router_aux_loss_coef: float = 0.0,
        num_samples: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Hand the backbone's hidden states and packed targets to :meth:`decode`."""
        del kwargs
        self._pending_aux = (aux_loss, float(router_aux_loss_coef or 0.0))
        if num_samples is not None:
            self._micro_batch_num_samples = int(num_samples)
        return {
            "hidden_states": hidden_states,
            "labels": labels,
            "loss_weight": loss_weight,
        }

    @post_forward("decode")
    def decode_post(self, loss: torch.Tensor | None = None, **kwargs: Any) -> dict[str, Any]:
        """Return globally sample-weighted masked CE across ``fsdp_group`` (plus any MoE aux loss)."""
        del kwargs
        aux_loss, aux_coef = self._pending_aux
        self._pending_aux = (None, 0.0)
        if not isinstance(loss, torch.Tensor):
            return {}
        num_samples = max(int(self._micro_batch_num_samples), 0)
        local_mean = loss * 0.0 if num_samples <= 0 else loss / num_samples
        local_n = torch.tensor(num_samples, dtype=torch.long, device=loss.device)
        if is_parallel_state_initialized() and dist.is_available() and dist.is_initialized():
            ps = get_parallel_state()
            fsdp_group = ps.fsdp_group
            if fsdp_group is not None:
                loss = reduce_sequence_parallel_loss(local_mean, local_n.clone(), group=fsdp_group)
                global_n = local_n.clone()
                dist.all_reduce(global_n, op=dist.ReduceOp.SUM, group=fsdp_group)
                sp_size = max(int(getattr(ps, "sp_size", 1) or 1), 1)
                if sp_size > 1:
                    global_n = global_n // sp_size
            else:
                loss = local_mean
                global_n = local_n
        else:
            loss = local_mean
            global_n = local_n
        if isinstance(aux_loss, torch.Tensor):
            loss = loss + aux_coef * aux_loss.to(loss.device)
        return {
            "_loss": loss,
            "_loss_tokens": global_n,
        }

    @staticmethod
    def _count_conversation_samples(conversation_list: list[Any]) -> int:
        count = 0
        for sample in conversation_list:
            text_values = [
                item.value
                for item in sample
                if getattr(item, "type", None) == "text"
                and isinstance(getattr(item, "value", None), dict)
                and "loss_weight" in item.value
            ]
            if not text_values:
                continue
            if len(text_values) == 1:
                count += _count_supervised_samples(text_values[0])
            else:
                merged: dict[str, Any] = {
                    "loss_weight": torch.cat([v["loss_weight"].reshape(-1) for v in text_values]),
                }
                if all("answer_mask" in v for v in text_values):
                    merged["answer_mask"] = torch.cat([v["answer_mask"].reshape(-1) for v in text_values])
                count += _count_supervised_samples(merged)
        return count


class LladaTextEncoder(TrainingMixin, TextEncoder):
    """Word-token embedding + LM head + low-confidence remasking FSM for LLaDA / LLaDA-MoE."""

    config_class = LladaTextEncoderConfig
    preprocessor_class = LladaTextEncoderPreprocessor
    base_model_prefix = "llada_text_encoder"
    SIGNAL_TEXT_DONE = SIGNAL_TEXT_DONE

    def __init__(self, config: LladaTextEncoderConfig):
        super().__init__(config)
        self._weighted_ce_chunk = VeomniOp("cross_entropy_loss", "weighted", "chunk_loss")
        self._weighted_ce_eager = VeomniOp("cross_entropy_loss", "weighted", "eager")
        self._reset_diffusion_state()

    @property
    def tokenizer(self) -> Any:
        return getattr(self, "_tokenizer", None)

    @tokenizer.setter
    def tokenizer(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    @property
    def _eos_token_id(self) -> int | None:
        """EOS token id read dynamically off ``_tokenizer`` bound by ``bind_module_assets``."""
        tokenizer = getattr(self, "_tokenizer", None)
        eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(eos, (list, tuple)):
            eos = eos[0] if eos else None
        return int(eos) if eos is not None else None

    def _reset_diffusion_state(self) -> None:
        self._diff_x: torch.Tensor | None = None
        self._diff_prompt_len: int = 0
        self._diff_gen_len: int = 0
        self._diff_steps: int = 0
        self._diff_step: int = 0
        self._diff_num_transfer: list[int] = []
        self._diff_done: bool = False

    def reset_local_inference_state(self) -> None:
        super().reset_local_inference_state()
        self._reset_diffusion_state()

    def encode(
        self,
        input_ids: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Embed ``input_ids`` preserving the leading batch axis ``[B, L, H]``."""
        del kwargs
        if input_ids is None:
            raise ValueError("LladaTextEncoder.encode requires `input_ids`.")
        ids = input_ids.unsqueeze(0) if input_ids.dim() == 1 else input_ids
        embeds = self.embed_tokens(ids)
        out: dict[str, Any] = {"inputs_embeds": embeds}
        mask_id = int(self.config.mask_token_id)
        if 0 <= mask_id < self.embed_tokens.num_embeddings:
            out["mask_embed"] = self.embed_tokens(torch.tensor(mask_id, device=ids.device, dtype=torch.long))
        return out

    def decode(
        self,
        hidden_states: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        loss_weight: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Compute the local weighted masked-CE sum ``sum_i w_i * CE_i`` over masked positions.

        Projects only the masked rows (matching ``dllm_lm_head_loss``) so a
        126k-vocab training step never materializes full ``[B, L, V]`` logits.
        """
        del kwargs
        if hidden_states is None:
            raise ValueError("LladaTextEncoder.decode requires `hidden_states`.")
        if (labels is None) != (loss_weight is None):
            raise ValueError(
                "LLaDA is trained with the masked-diffusion objective: pass `labels` and `loss_weight` together."
            )
        loss: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        if labels is not None:
            if labels.shape != hidden_states.shape[:-1] or loss_weight.shape != labels.shape:
                raise ValueError(
                    f"`labels` {tuple(labels.shape)} and `loss_weight` {tuple(loss_weight.shape)} must match "
                    f"the hidden states' token axes {tuple(hidden_states.shape[:-1])}."
                )
            selected = labels != IGNORE_INDEX
            if bool(selected.any()):
                from torch.distributed.tensor import DTensor

                if (
                    type(self.lm_head) is nn.Linear
                    and self.lm_head.bias is None
                    and not isinstance(self.lm_head.weight, DTensor)
                ):
                    loss = self._weighted_ce_chunk(
                        hidden_states[selected],
                        labels[selected],
                        self.lm_head.weight,
                        loss_weight[selected],
                        ignore_index=IGNORE_INDEX,
                    )
                else:
                    sel_logits = self._project(hidden_states[selected])
                    loss = self._weighted_ce_eager(
                        sel_logits,
                        labels[selected],
                        sel_logits.new_empty(0),
                        loss_weight[selected],
                        ignore_index=IGNORE_INDEX,
                    )
            else:
                # Keep one row connected through `_project` so FSDP2 collectives
                # and backward stay intact when a draw masks zero tokens.
                anchor = hidden_states.reshape(-1, hidden_states.size(-1))[:1]
                loss = self._project(anchor).sum() * 0.0
        else:
            logits = self._project(hidden_states)
        return {"_loss": loss, "loss": loss, "logits": logits}

    # ── Low-confidence remasking FSM ──────────────────────────────────────────

    @staticmethod
    def _make_num_transfer_schedule(gen_len: int, steps: int) -> list[int]:
        """Front-loaded per-step transfer counts summing to ``gen_len``."""
        base, rem = divmod(gen_len, steps)
        return [base + 1 if index < rem else base for index in range(steps)]

    def _prompt_ids(self, conversation_list: Any) -> torch.Tensor:
        items = conversation_list or []
        if items and not isinstance(items[0], (list, tuple)):
            items = [items]
        for sample in items:
            chunks: list[torch.Tensor] = []
            for item in sample:
                if getattr(item, "type", None) != "text":
                    continue
                value = getattr(item, "value", None)
                if isinstance(value, dict) and "input_ids" in value:
                    chunks.append(value["input_ids"].to(device=self.device, dtype=torch.long).reshape(-1))
            if chunks:
                return torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
        raise ValueError(
            "LladaTextEncoder.generate: no tokenized text prompt in the carrier. The module's preprocessor must run "
            "before the FSM; check that `data_type: seedomni` and `processing.py` are both wired."
        )

    def _embed_current_row(self) -> dict[str, Any]:
        x = self._diff_x
        if x is None:
            raise RuntimeError("LladaTextEncoder: embed requested without an initialised denoising row.")
        return {"inputs_embeds": self.encode(x.unsqueeze(0))["inputs_embeds"]}

    def _diffusion_init(
        self,
        conversation_list: Any,
        generation_kwargs: dict[str, Any] | None,
    ) -> dict[str, Any]:
        gk = generation_kwargs or {}
        gen_length = int(gk.get("gen_length", 256))
        steps = max(1, int(gk.get("diffusion_steps", gk.get("steps", gen_length))))
        prompt_ids = self._prompt_ids(conversation_list)
        prompt_len = int(prompt_ids.numel())
        mask_id = int(self.config.mask_token_id)
        x = torch.full((prompt_len + gen_length,), mask_id, dtype=torch.long, device=self.device)
        x[:prompt_len] = prompt_ids

        self._diff_x = x
        self._diff_prompt_len = prompt_len
        self._diff_gen_len = gen_length
        self._diff_steps = steps
        self._diff_step = 0
        self._diff_num_transfer = self._make_num_transfer_schedule(gen_length, steps)
        self._diff_done = False
        return self._embed_current_row()

    def _diffusion_step(
        self,
        llada_logits: torch.Tensor | None,
        generation_kwargs: dict[str, Any] | None,
    ) -> dict[str, Any]:
        del generation_kwargs
        if llada_logits is None:
            raise RuntimeError("LladaTextEncoder.generate expects `llada_hidden_states` or `llada_logits` after init.")
        logits = llada_logits.squeeze(0) if llada_logits.dim() == 3 else llada_logits
        start = self._diff_prompt_len
        span = logits[start:].float()
        xb = self._diff_x[start:]
        mask_id = int(self.config.mask_token_id)
        active = xb == mask_id

        if 0 <= mask_id < span.shape[-1]:
            span = span.clone()
            span[..., mask_id] = float("-inf")
        x0 = span.argmax(dim=-1)
        probs = torch.softmax(span, dim=-1)
        confidence = probs.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
        neg_inf = torch.finfo(confidence.dtype).min
        confidence = torch.where(active, confidence, torch.full_like(confidence, neg_inf))

        num_to_transfer = (
            self._diff_num_transfer[self._diff_step]
            if self._diff_step < len(self._diff_num_transfer)
            else int(active.sum().item())
        )
        kk = min(num_to_transfer, int(active.sum().item()))
        if kk > 0:
            chosen = torch.topk(confidence, kk).indices
            xb = xb.clone()
            xb[chosen] = x0[chosen].to(xb.dtype)
            self._diff_x[start:] = xb

        self._diff_step += 1
        finished = self._diff_step >= self._diff_steps or not bool((self._diff_x[start:] == mask_id).any())
        if not finished:
            eos_id = self._eos_token_id
            if eos_id is not None:
                gen = self._diff_x[start:]
                eos_hits = (gen == eos_id).nonzero(as_tuple=True)[0]
                if len(eos_hits) > 0 and bool((gen[: eos_hits[0]] != mask_id).all()):
                    finished = True
        if finished:
            return self._finish_diffusion()

        return self._embed_current_row()

    def _finish_diffusion(self) -> dict[str, Any]:
        gen_ids = self._diff_x[self._diff_prompt_len :].tolist()
        mask_id = int(self.config.mask_token_id)
        eos_id = self._eos_token_id
        if mask_id in gen_ids:
            gen_ids = gen_ids[: gen_ids.index(mask_id)]
        if eos_id is not None and eos_id in gen_ids:
            gen_ids = gen_ids[: gen_ids.index(eos_id)]
        tokenizer = self.tokenizer
        text = tokenizer.decode(gen_ids, skip_special_tokens=True) if tokenizer is not None else ""
        self._diff_done = True
        return {
            FSM_SIGNAL_KEY: SIGNAL_TEXT_DONE,
            "generated": {"type": "text", "value": text, "meta": {"token_ids": gen_ids}},
            # Signal the downstream backbone node to skip its forward on this terminal pass.
            "inputs_embeds": None,
            "llada_hidden_states": None,
        }

    def generate(
        self,
        conversation_list: Any = None,
        llada_hidden_states: torch.Tensor | None = None,
        llada_logits: torch.Tensor | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """One FSM pass: embed the initial masked row, or project & commit one denoising step."""
        del kwargs
        if self._diff_x is None:
            return self._diffusion_init(conversation_list, generation_kwargs)
        if llada_logits is None and llada_hidden_states is not None:
            llada_logits = self.decode(hidden_states=llada_hidden_states.to(self.device))["logits"]
        return self._diffusion_step(llada_logits, generation_kwargs)

    def finalize(self, *, ctx: dict[str, Any]) -> dict[str, Any]:
        del ctx
        if self._diff_x is None:
            return {}
        self._diff_done = True
        return self._finish_diffusion()


__all__ = ["LladaTextEncoder", "SIGNAL_TEXT_DONE"]
