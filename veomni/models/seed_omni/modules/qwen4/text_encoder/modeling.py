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

"""Qwen4 text encoder (``embed_tokens`` + untied ``lm_head`` + AR/MTP inference + MTP CE loss)."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F

from veomni.distributed.parallel_state import get_parallel_state
from veomni.models.loss_utils import ForCausalLMLoss
from veomni.utils.constants import IGNORE_INDEX
from veomni.utils.tensor_utils import naflatten, unflatten

from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ....mixins.training_module_mixin import post_forward, pre_forward
from ....utils.conversation import ConversationItem, maybe_merge_outputs
from ...base.llm_packing import item_token_len
from ...base.sp_shard import sp_local_len, sp_valid_in_window
from ...text_encoder.modeling import TextEncoder, scatter_text_encoder_embeds
from .chat_template import Qwen4ChatTemplate
from .configuration import Qwen4TextEncoderConfig
from .processing import Qwen4TextEncoderPreprocessor


# Per-item raw token IDs preserved on text ConversationItems for downstream qwen4_ple n-gram lookup.
_QWEN4_INPUT_IDS = "_qwen4_input_ids"

# FSM signal emitted when text generation hits EOS / <|im_end|> or max_new_tokens.
SIGNAL_TEXT_DONE = "text_done"


def _build_mtp_shift_labels(
    conversation_list: Optional[list[list[ConversationItem]]],
    ps: Any = None,
) -> torch.Tensor:
    """Build per-sample shift-by-2 labels over the full packed sequence for Qwen4 MTP.

    At sequence position ``t`` within a sample of length ``L``:
      * Backbone output ``H_t`` predicts ``labels[t + 1]`` (shift-by-1).
      * MTP fuses ``pre_mixer_h[t]`` with ``embed(token[t + 1])`` and predicts
        ``labels[t + 2]`` (shift-by-2). Positions ``L - 2`` and ``L - 1`` have no
        ``t + 2`` target and are masked to ``IGNORE_INDEX``.
    """
    sharded = ps is not None
    per_sample_shifted: list[torch.Tensor] = []
    total_len = 0

    for sample in conversation_list or []:
        chunks: list[torch.Tensor] = []
        for part in sample:
            if part.is_dummy:
                continue
            if part.type == "text":
                labels = part.meta["labels"].detach().cpu()
                chunks.append(labels)
            else:
                seg_len = item_token_len(part)
                chunks.append(torch.full((seg_len,), IGNORE_INDEX, dtype=torch.long))
        if not chunks:
            continue
        sample_labels = torch.cat(chunks, dim=0)
        sample_len = int(sample_labels.shape[0])
        total_len += sample_len
        if sample_len <= 2:
            shifted = torch.full((sample_len,), IGNORE_INDEX, dtype=torch.long)
        else:
            shifted = F.pad(sample_labels[2:], (0, 2), "constant", IGNORE_INDEX)
        per_sample_shifted.append(shifted)

    if not per_sample_shifted:
        return torch.empty((0,), dtype=torch.long)

    mtp_labels = torch.cat(per_sample_shifted, dim=0)
    if not sharded:
        return mtp_labels

    rows = sp_valid_in_window(total_len, ps.sp_rank, ps.sp_size)
    local_len = sp_local_len(total_len, ps.sp_size)
    pad_len = local_len * ps.sp_size - total_len
    if pad_len > 0:
        mtp_labels = F.pad(mtp_labels, (0, pad_len), "constant", IGNORE_INDEX)
    shard_start = ps.sp_rank * local_len
    return mtp_labels[shard_start : shard_start + rows].contiguous()


class Qwen4TextEncoder(TextEncoder):
    """Qwen4 ``TextEncoder`` — ``embed_tokens``, untied ``lm_head``, ChatML + MTP support."""

    config_class = Qwen4TextEncoderConfig
    preprocessor_class = Qwen4TextEncoderPreprocessor
    base_model_prefix = "qwen4_text_encoder"

    def __init__(self, config: Qwen4TextEncoderConfig):
        super().__init__(config)
        self.config: Qwen4TextEncoderConfig = config

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._chat_template = Qwen4ChatTemplate(tokenizer)

    def freeze_model(self) -> None:
        if self.config.freeze:
            self.requires_grad_(False)

    # ------------------------------------------------------------------
    # Training hooks: preserve raw input_ids for PLE/MTP + add MTP CE loss
    # ------------------------------------------------------------------

    @pre_forward("encode")
    def encode_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        for sample in conversation_list or []:
            for part in sample:
                if part.is_dummy or part.type != "text":
                    continue
                if isinstance(part.value, torch.Tensor) and part.value.dtype in (
                    torch.int32,
                    torch.int64,
                    torch.long,
                ):
                    part.meta[_QWEN4_INPUT_IDS] = part.value.detach().clone()
        return super().encode_pre(conversation_list)

    @post_forward("encode")
    def encode_post(self, **outputs: Any) -> Dict[str, Any]:
        return super().encode_post(**outputs)

    @pre_forward("decode")
    def decode_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        mtp_hidden_states: Optional[torch.Tensor] = None,
        mtp_detach_lm_head: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        packed = super().decode_pre(conversation_list)
        if not conversation_list or mtp_hidden_states is None:
            return packed
        mtp_hidden = mtp_hidden_states.squeeze(0) if mtp_hidden_states.dim() == 3 else mtp_hidden_states
        ps = get_parallel_state()
        sp_sharded = ps.sp_size > 1 and ps.skip_sp_gather_between_modules
        mtp_labels_cpu = _build_mtp_shift_labels(conversation_list, ps if sp_sharded else None)
        mtp_num_supervised = int((mtp_labels_cpu != IGNORE_INDEX).sum().item())
        mtp_labels = mtp_labels_cpu.to(device=mtp_hidden.device, non_blocking=True)
        if mtp_labels.numel() != mtp_hidden.shape[0]:
            raise RuntimeError(
                f"Qwen4 MTP hidden rows ({mtp_hidden.shape[0]}) != mtp_labels length ({mtp_labels.numel()})."
            )
        packed["mtp_hidden_states"] = mtp_hidden
        packed["mtp_labels"] = mtp_labels
        packed["mtp_detach_lm_head"] = bool(mtp_detach_lm_head)
        packed["mtp_num_supervised"] = mtp_num_supervised
        return packed

    def decode(
        self,
        hidden_states: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        shift_labels: torch.LongTensor | None = None,
        mtp_hidden_states: torch.Tensor | None = None,
        mtp_labels: torch.LongTensor | None = None,
        mtp_detach_lm_head: bool = False,
        mtp_num_supervised: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        outputs = super().decode(hidden_states=hidden_states, labels=labels, shift_labels=shift_labels, **kwargs)
        if mtp_hidden_states is None or mtp_labels is None or outputs.get("loss") is None:
            return outputs

        mtp_loss, mtp_loss_tokens = self._mtp_loss(
            mtp_hidden_states,
            mtp_labels,
            detach_lm_head=mtp_detach_lm_head,
            num_supervised=mtp_num_supervised,
        )
        outputs["mtp_loss"] = mtp_loss * self.config.mtp_loss_weight
        outputs["mtp_loss_tokens"] = mtp_loss_tokens
        return outputs

    @staticmethod
    def _loss_reduce_group(ps: Any) -> Any:
        if ps.fsdp_group is not None:
            return ps.fsdp_group
        return getattr(ps, "sp_group", None) if getattr(ps, "sp_enabled", False) else None

    def _mtp_loss(
        self,
        hidden_states: torch.Tensor,
        mtp_labels: torch.LongTensor,
        *,
        detach_lm_head: bool = False,
        num_supervised: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ps = get_parallel_state()
        fsdp_group = ps.fsdp_group
        if num_supervised is None:
            num_supervised = int((mtp_labels != IGNORE_INDEX).sum().item())
        has_supervised = num_supervised > 0
        if (
            has_supervised
            and not self.config.tie_word_embeddings
            and self.lm_head is not None
            and self.lm_head.bias is None
        ):
            lm_weight = self.lm_head.weight.detach() if detach_lm_head else self.lm_head.weight
            loss, _, _ = self.loss_function(
                logits=None,
                labels=None,
                shift_labels=mtp_labels,
                vocab_size=self.config.vocab_size,
                hidden_states=hidden_states,
                weights=lm_weight,
                ignore_index=IGNORE_INDEX,
                loss_reduction_group=fsdp_group,
            )
        else:
            if has_supervised:
                mask = mtp_labels != IGNORE_INDEX
                hidden_states = hidden_states[mask]
                mtp_labels = mtp_labels[mask]
            else:
                hidden_states = hidden_states.reshape(-1, hidden_states.size(-1))[:1]
                mtp_labels = mtp_labels.reshape(-1)[:1]
            if detach_lm_head and not self.config.tie_word_embeddings and self.lm_head is not None:
                bias = None if self.lm_head.bias is None else self.lm_head.bias.detach()
                logits = F.linear(hidden_states, self.lm_head.weight.detach(), bias)
            else:
                logits = self._project(hidden_states)
            loss, _, _ = ForCausalLMLoss(
                logits=logits,
                labels=None,
                shift_labels=mtp_labels,
                vocab_size=self.config.vocab_size,
                num_items_in_batch=max(num_supervised, 1),
                loss_reduction_group=fsdp_group,
            )
        loss_tokens = torch.tensor(num_supervised, device=hidden_states.device, dtype=torch.int64)
        reduce_group = self._loss_reduce_group(ps)
        if reduce_group is not None and dist.is_available() and dist.is_initialized():
            dist.all_reduce(loss_tokens, op=dist.ReduceOp.SUM, group=reduce_group)
        return loss, loss_tokens

    def count_loss_tokens(
        self,
        method: str,
        micro_batches: Sequence[Mapping[str, Any]],
    ) -> Dict[str, torch.Tensor]:
        if method != "decode":
            return {}
        ps = get_parallel_state()
        sp_sharded = ps.sp_size > 1 and ps.skip_sp_gather_between_modules
        ce_local = 0
        mtp_local = 0
        for mb in micro_batches:
            conv = mb.get("conversation_list")
            shift_labels = self._build_decode_shift_labels(conv, ps if sp_sharded else None)
            if shift_labels.numel() > 0:
                ce_local += int((shift_labels != IGNORE_INDEX).sum().item())
            mtp_labels = _build_mtp_shift_labels(conv, ps if sp_sharded else None)
            if mtp_labels.numel() > 0:
                mtp_local += int((mtp_labels != IGNORE_INDEX).sum().item())
        counts = torch.tensor([ce_local, mtp_local], device=self.device, dtype=torch.int64)
        reduce_group = self._loss_reduce_group(ps)
        if reduce_group is not None and dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=reduce_group)
        return {"ce_loss": counts[0], "mtp_loss": counts[1]}

    @post_forward("decode")
    def decode_post(
        self,
        mtp_loss: Optional[torch.Tensor] = None,
        mtp_loss_tokens: Optional[torch.Tensor] = None,
        **outputs: Any,
    ) -> Dict[str, Any]:
        forwarded = super().decode_post(**outputs)
        forwarded["mtp_hidden_states"] = None
        forwarded["mtp_detach_lm_head"] = False
        if mtp_loss is None:
            return forwarded
        ce_loss = forwarded.get("_loss")
        ce_loss_tokens = forwarded.pop("_loss_tokens", None)
        loss_dict: Dict[str, torch.Tensor] = {}
        token_dict: Dict[str, torch.Tensor] = {}
        if ce_loss is not None:
            loss_dict["ce_loss"] = ce_loss
            if ce_loss_tokens is not None:
                token_dict["ce_loss"] = ce_loss_tokens
        loss_dict["mtp_loss"] = mtp_loss
        if mtp_loss_tokens is not None:
            token_dict["mtp_loss"] = mtp_loss_tokens
        forwarded["_loss"] = loss_dict
        if token_dict:
            forwarded["_loss_tokens"] = token_dict
        return forwarded

    # ------------------------------------------------------------------
    # Inference FSM: standard AR (generate) + MTP spec decode
    # ------------------------------------------------------------------

    def _is_stop_token(self, token_id: int) -> bool:
        stop_ids = {self._chat_template.eos_token_id, self._chat_template.im_end_token_id}
        stop_ids.discard(None)
        return token_id in stop_ids

    def _encode_prompt(self, conversation_list: List[ConversationItem]) -> Dict[str, Any]:
        self._prompt_encoded = True
        for part in conversation_list:
            part.meta.pop("labels", None)
            if part.type == "text" and isinstance(part.value, torch.Tensor):
                part.meta[_QWEN4_INPUT_IDS] = part.value.detach().clone()
        if self._chat_template is not None:
            input_ids = self._chat_template.pack_input_ids(conversation_list)
        else:
            input_ids = [part.value for part in conversation_list if part.type == "text"]
        input_ids, batch_shape = naflatten(input_ids)
        input_ids = input_ids.to(self.device)
        inputs_embeds = self.encode(input_ids)["inputs_embeds"]
        scatter_text_encoder_embeds([conversation_list], unflatten(inputs_embeds, batch_shape))
        return {
            "conversation_list": conversation_list,
            "phase": "prefill",
            "text_done": False,
        }

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Standard AR FSM step (``infer/graph_infer.yaml``) and prompt encoder for MTP."""
        del kwargs
        if not self._prompt_encoded:
            return self._encode_prompt(conversation_list)

        tail = conversation_list[-1]
        if tail.type != "output":
            raise ValueError(f"Invalid conversation tail type: {tail.type}")

        hidden_states = tail.value
        if hidden_states.dim() == 2:
            hidden_states = hidden_states.unsqueeze(0)
        sampling = self._extract_sampling_kwargs(generation_kwargs, 1.0, 1.0, {})
        output_token_id = self._sample_token(hidden_states, **sampling)
        self._text_token_cache.append(output_token_id)

        inputs_embeds = self._embed_tokens_3d([output_token_id])

        tail.value = inputs_embeds.squeeze(0)
        tail.meta[_QWEN4_INPUT_IDS] = torch.tensor([output_token_id], dtype=torch.long)
        maybe_merge_outputs(conversation_list)

        outputs: Dict[str, Any] = {
            "conversation_list": conversation_list,
            "phase": "ar",
            "pending_token_ids": [output_token_id],
            "ar_input_embeds": inputs_embeds,
        }
        raw_max_new = (generation_kwargs or {}).get("max_new_tokens")
        max_new_tokens = int(raw_max_new) if raw_max_new is not None else None
        if self._is_stop_token(output_token_id) or (
            max_new_tokens is not None and len(self._text_token_cache) >= max_new_tokens
        ):
            outputs["text_done"] = True
            outputs[FSM_SIGNAL_KEY] = SIGNAL_TEXT_DONE
            outputs["generated"] = self._flush_text_generated(conversation_list)
        return outputs

    def _logits_to_probs(self, logits: torch.Tensor, *, temperature: float, top_p: float) -> torch.Tensor:
        if temperature != 1.0:
            logits = logits / max(temperature, 1e-6)
        if top_p < 1.0:
            logits = self._top_p_filter(logits, top_p)
        return F.softmax(logits.float(), dim=-1)

    def _embed_tokens_3d(self, token_ids: List[int]) -> torch.Tensor:
        ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        embeds = self.encode(ids)["inputs_embeds"]
        if embeds.dim() == 2:
            embeds = embeds.unsqueeze(0)
        return embeds

    def verify_and_prepare_mtp(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        *,
        phase: str = "prefill",
        text_done: bool = False,
        target_hidden: Optional[torch.Tensor] = None,
        pre_mixer_hidden: Optional[torch.Tensor] = None,
        prompt_input_embeds: Optional[torch.Tensor] = None,
        prompt_position_ids: Optional[torch.Tensor] = None,
        verify_position_ids: Optional[torch.Tensor] = None,
        draft_token_id: Optional[int] = None,
        draft_probs: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Verify target tokens (1 after prefill, 2 during MTP verify) and prepare MTP inputs."""
        del kwargs
        outputs: Dict[str, Any] = {"conversation_list": conversation_list}
        if text_done:
            return outputs

        sampling = self._extract_sampling_kwargs(generation_kwargs, 1.0, 1.0, {})
        do_sample = bool(sampling.get("do_sample", True))
        temperature = float(sampling.get("temperature", 1.0))
        top_p = float(sampling.get("top_p", 1.0))
        raw_max_new = (generation_kwargs or {}).get("max_new_tokens")
        max_new_tokens = int(raw_max_new) if raw_max_new is not None else None

        def _finish() -> Dict[str, Any]:
            outputs["text_done"] = True
            outputs[FSM_SIGNAL_KEY] = SIGNAL_TEXT_DONE
            outputs["generated"] = self._flush_text_generated(conversation_list)
            return outputs

        def _budget_exhausted() -> bool:
            return max_new_tokens is not None and len(self._text_token_cache) >= max_new_tokens

        if _budget_exhausted():
            return _finish()

        target_hidden = target_hidden.to(self.device)

        if phase == "prefill":
            # Prefill produced H[0..P-1]; sample first token t_0 from H[P-1].
            t0 = self._sample_token(target_hidden[:, -1:, :], **sampling)
            self._text_token_cache.append(t0)
            if self._is_stop_token(t0) or _budget_exhausted():
                return _finish()

            t0_embed = self._embed_tokens_3d([t0])  # [1, 1, H]
            # MTP prefill pairs pre_mixer[0..P-1] with [prompt_embeds[1..P-1], embed(t0)].
            if prompt_input_embeds.shape[1] > 1:
                mtp_embeds = torch.cat([prompt_input_embeds[:, 1:, :].to(t0_embed.device), t0_embed], dim=1)
            else:
                mtp_embeds = t0_embed

            outputs.update(
                phase="mtp_verify",
                rollback_tokens=0,
                accepted_draft=False,
                last_emitted_token_id=t0,
                last_emitted_embed=t0_embed,
                mtp_pre_mixer_hidden=pre_mixer_hidden,
                mtp_input_embeds=mtp_embeds,
                mtp_position_ids=prompt_position_ids,
            )
            return outputs

        # Speculative 2-token verification: target_hidden has [1, 2, H] corresponding to [t_cur, d_cur].
        draft_id = int(draft_token_id)
        logits_0 = self._project(target_hidden[:, 0, :])  # [1, V], predicts token after t_cur
        logits_1 = self._project(target_hidden[:, 1, :])  # [1, V], predicts bonus token after d_cur

        if not do_sample:
            target_t1 = int(logits_0.argmax(dim=-1).item())
            accepted = target_t1 == draft_id
        else:
            p_target = self._logits_to_probs(logits_0, temperature=temperature, top_p=top_p)
            if draft_probs is not None:
                p_draft = draft_probs.to(p_target.device)
                ratio = (p_target[0, draft_id] / p_draft[0, draft_id].clamp_min(1e-12)).clamp(max=1.0)
                accepted = bool(torch.rand((), device=p_target.device).item() < ratio.item())
                if not accepted:
                    residual = (p_target - p_draft).clamp_min(0.0)
                    denom = residual.sum(dim=-1, keepdim=True)
                    if denom.item() > 0:
                        target_t1 = int(torch.multinomial(residual / denom, num_samples=1).item())
                    else:
                        target_t1 = int(torch.multinomial(p_target, num_samples=1).item())
                else:
                    target_t1 = draft_id
            else:
                target_t1 = int(torch.multinomial(p_target, num_samples=1).item())
                accepted = target_t1 == draft_id

        if accepted:
            outputs["accepted_draft"] = True
            outputs["rollback_tokens"] = 0
            self._text_token_cache.append(draft_id)
            if self._is_stop_token(draft_id) or _budget_exhausted():
                return _finish()

            # Bonus token from position 1!
            if not do_sample:
                t_bonus = int(logits_1.argmax(dim=-1).item())
            else:
                p_bonus = self._logits_to_probs(logits_1, temperature=temperature, top_p=top_p)
                t_bonus = int(torch.multinomial(p_bonus, num_samples=1).item())
            self._text_token_cache.append(t_bonus)
            if self._is_stop_token(t_bonus) or _budget_exhausted():
                return _finish()

            pair_embeds = self._embed_tokens_3d([draft_id, t_bonus])  # [1, 2, H]
            outputs.update(
                last_emitted_token_id=t_bonus,
                last_emitted_embed=pair_embeds[:, 1:2, :],
                mtp_pre_mixer_hidden=pre_mixer_hidden,  # [1, 2, hc * H]
                mtp_input_embeds=pair_embeds,  # [1, 2, H]
                mtp_position_ids=verify_position_ids,  # [3, 1, 2]
            )
            return outputs

        # Draft rejected: rollback 1 token in PLE & LLM, emit target_t1, advance MTP by 1.
        outputs["accepted_draft"] = False
        outputs["rollback_tokens"] = 1
        self._text_token_cache.append(target_t1)
        if self._is_stop_token(target_t1) or _budget_exhausted():
            return _finish()

        t1_embed = self._embed_tokens_3d([target_t1])  # [1, 1, H]
        outputs.update(
            last_emitted_token_id=target_t1,
            last_emitted_embed=t1_embed,
            mtp_pre_mixer_hidden=pre_mixer_hidden[:, :1, :],  # [1, 1, hc * H]
            mtp_input_embeds=t1_embed,  # [1, 1, H]
            mtp_position_ids=verify_position_ids[:, :, :1],  # [3, 1, 1]
        )
        return outputs

    def draft_token(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        *,
        text_done: bool = False,
        mtp_draft_hidden: Optional[torch.Tensor] = None,
        last_emitted_token_id: Optional[int] = None,
        last_emitted_embed: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Sample draft token from MTP hidden state and queue ``[last_emitted, draft]`` for next verify step."""
        del kwargs
        if text_done:
            return {"conversation_list": conversation_list}

        sampling = self._extract_sampling_kwargs(generation_kwargs, 1.0, 1.0, {})
        do_sample = bool(sampling.get("do_sample", True))
        temperature = float(sampling.get("temperature", 1.0))
        top_p = float(sampling.get("top_p", 1.0))

        mtp_hidden = mtp_draft_hidden.to(self.device)
        logits = self._project(mtp_hidden[:, -1, :])  # [1, V]
        if not do_sample:
            draft_id = int(logits.argmax(dim=-1).item())
            draft_probs = None
        else:
            probs = self._logits_to_probs(logits, temperature=temperature, top_p=top_p)
            draft_id = int(torch.multinomial(probs, num_samples=1).item())
            draft_probs = probs

        draft_embed = self._embed_tokens_3d([draft_id])  # [1, 1, H]
        last_id = int(last_emitted_token_id)
        last_embed = last_emitted_embed.to(draft_embed.device)
        verify_embeds = torch.cat([last_embed, draft_embed], dim=1)  # [1, 2, H]

        # Keep conversation tail updated so SeedOmni's FSM trace stays clean.
        tail = conversation_list[-1]
        if tail.type == "output":
            tail.value = verify_embeds
            tail.meta[_QWEN4_INPUT_IDS] = torch.tensor([last_id, draft_id], dtype=torch.long)
            maybe_merge_outputs(conversation_list)
        return {
            "conversation_list": conversation_list,
            "draft_token_id": draft_id,
            "draft_probs": draft_probs,
            "pending_token_ids": [last_id, draft_id],
            "verify_input_embeds": verify_embeds,
        }


__all__ = ["Qwen4TextEncoder", "SIGNAL_TEXT_DONE", "_QWEN4_INPUT_IDS", "_build_mtp_shift_labels"]
