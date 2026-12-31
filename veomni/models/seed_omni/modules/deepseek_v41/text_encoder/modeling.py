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

"""DeepSeek-V4.1 token embedding + LM head (``deepseek_v41_text_encoder``).

The module is the generic :class:`TextEncoder` -- ``embed_tokens`` + an untied
``lm_head`` -- plus the V4.1 chat template and optional module-level freezing.

It also owns the shared embedding and LM head used by the DSpark draft stages
(``deepseek_v41_mtp``): ``mtp.*`` in the released checkpoint aliases the
backbone's ``embed`` / ``head`` rather than carrying its own.
"""

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F

from veomni.distributed.parallel_state import get_parallel_state
from veomni.models.loss_utils import ForCausalLMLoss
from veomni.ops import OpsSelection, VeomniOp
from veomni.utils.constants import IGNORE_INDEX

from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ....mixins.training_module_mixin import TrainingModuleMixin, packed_post_forward, post_forward, pre_forward
from ....utils.conversation import ConversationItem, maybe_merge_outputs
from ...base.llm_packing import item_token_len
from ...base.packing import shift_packed_labels
from ...base.sp_shard import sp_local_len, sp_valid_in_window
from ...text_encoder.modeling import TextEncoder
from ..llm.modeling import resolve_module_op_impl
from .chat_template import DeepseekV41ChatTemplate
from .configuration import DeepseekV41TextEncoderConfig
from .processing import DeepseekV41TextEncoderPreprocessor


_DSPARK_CHUNK_SIZE = 2048
SIGNAL_TEXT_DONE = "text_done"


class TrainingMixin(TrainingModuleMixin):
    config: DeepseekV41TextEncoderConfig
    device: torch.device
    _chat_template: DeepseekV41ChatTemplate

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # DSpark CE passes ``logits_bias`` / ``logits_bias_weight``, which ``liger_kernel``
        # does not accept; respect ``eager`` when requested and default to ``chunk_loss``.
        ce_impl = resolve_module_op_impl(self.config, "cross_entropy_loss_implementation")
        ce_name = ce_impl.name if isinstance(ce_impl, OpsSelection) else ce_impl
        dspark_ce_impl = "eager" if ce_name == "eager" else "chunk_loss"
        self.veomni_dspark_ce = VeomniOp("cross_entropy_loss", "standard", dspark_ce_impl)

    @pre_forward("encode")
    def encode_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        # The shared batch still holds ngram_embeds from the sibling node.
        del kwargs
        return super().encode_pre(conversation_list)

    @post_forward("encode")
    def encode_post(self, **outputs: Any) -> Dict[str, Any]:
        return super().encode_post(**outputs)

    @pre_forward("decode")
    def decode_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        packed = super().decode_pre(conversation_list)
        ps = get_parallel_state()
        sp_sharded = ps.sp_size > 1 and ps.skip_sp_gather_between_modules
        dspark_hidden = self._pack_dspark_rows(conversation_list, "dspark_hidden", sp_sharded=sp_sharded)
        if dspark_hidden is not None:
            packed["dspark_hidden_states"] = dspark_hidden
            packed["dspark_markov_bias"] = self._pack_dspark_rows(
                conversation_list, "dspark_markov_bias", sp_sharded=sp_sharded
            )
            for sample in conversation_list or []:
                for part in sample:
                    if part.is_dummy:
                        continue
                    if "dspark_markov_head_weight" in part.meta:
                        packed["dspark_markov_head_weight"] = part.meta.pop("dspark_markov_head_weight")
                    if "dspark_detach_lm_head" in part.meta:
                        packed["dspark_detach_lm_head"] = bool(part.meta.pop("dspark_detach_lm_head"))
                    break
                else:
                    continue
                break
            if sp_sharded:
                packed["mtp_labels"] = self._mask_sharded_dspark_labels(packed["shift_labels"], conversation_list, ps)
            else:
                packed["mtp_labels"] = self._mask_dspark_labels(packed["shift_labels"], conversation_list)
        return packed

    def _mask_sharded_dspark_labels(
        self,
        local_shift_labels: torch.Tensor,
        conversation_list: Optional[list[list[ConversationItem]]],
        ps: Any,
    ) -> torch.Tensor:
        """Mask the draft-CE rows this rank's CP window scores which decode never drafts from.

        The window holds only real rows (padding never enters the carrier), so the
        mask is built over the padded global row and then narrowed to the same
        ``[shard_start, shard_start + rows)`` span the labels were — never the
        padded width, which would be one item longer on the tail rank.
        """
        from ...base.sp_shard import sp_local_len, sp_valid_in_window

        unsupervised = []
        for sample in conversation_list or []:
            sample_start = len(unsupervised)
            for part in sample:
                if part.is_dummy:
                    continue
                if part.type == "text":
                    unsupervised.extend([False] * int(part.meta["labels"].shape[0]))
                elif part.type in ("image", "video", "audio"):
                    unsupervised.extend([True] * item_token_len(part))
            if len(unsupervised) > sample_start:
                unsupervised[sample_start] = True
        valid_len = len(unsupervised)
        local_len = sp_local_len(valid_len, ps.sp_size)
        rows = sp_valid_in_window(valid_len, ps.sp_rank, ps.sp_size)
        shard_start = ps.sp_rank * local_len
        if local_len * ps.sp_size > valid_len:
            unsupervised.extend([True] * (local_len * ps.sp_size - valid_len))
        local_mask = torch.tensor(unsupervised[shard_start : shard_start + rows], dtype=torch.bool).to(
            local_shift_labels.device, non_blocking=True
        )
        return local_shift_labels.masked_fill(local_mask, IGNORE_INDEX)

    def _mask_dspark_labels(
        self,
        shift_labels: torch.Tensor,
        conversation_list: Optional[list[list[ConversationItem]]],
    ) -> torch.Tensor:
        """The causal labels minus the rows decode never drafts from.

        A sample's first row sees no main KV (decode always has at least the
        verified token), and a vision row puts an image embedding in the slot
        where decode always has a sampled text token.
        """
        unsupervised = []
        for sample in conversation_list or []:
            sample_start = len(unsupervised)
            for part in sample:
                if part.is_dummy:
                    continue
                if part.type == "text":
                    unsupervised.extend([False] * part.meta["labels"].shape[0])
                elif part.type in ("image", "video", "audio"):
                    # Decode packs exactly one row per media segment (see
                    # `_prepare_decode_inputs`); draft CE never targets it.
                    unsupervised.append(True)
            if len(unsupervised) > sample_start:
                unsupervised[sample_start] = True
        mask = torch.tensor(unsupervised, dtype=torch.bool).to(shift_labels.device, non_blocking=True)
        if mask.numel() != shift_labels.numel():
            raise RuntimeError(
                f"DSpark mask walked {mask.numel()} rows but the packed decode labels have "
                f"{shift_labels.numel()}; the two walks must cover the same non-dummy parts."
            )
        return shift_labels.masked_fill(mask, IGNORE_INDEX)

    def _pack_dspark_rows(
        self,
        conversation_list: Optional[list[list[ConversationItem]]],
        meta_key: str,
        *,
        sp_sharded: bool = False,
    ) -> Optional[torch.Tensor]:
        """Same walk as ``_prepare_decode_inputs``, reading ``meta[meta_key]``."""
        chunks = []
        for sample in conversation_list or []:
            for part in sample:
                if part.is_dummy:
                    continue
                rows = part.meta.pop(meta_key, None)
                if rows is None:
                    return None
                if rows.dim() == 3:
                    rows = rows.squeeze(0)
                if part.type == "text" or sp_sharded:
                    chunks.append(rows)
                elif part.type in ("image", "video", "audio"):
                    # One draft row per media segment, matching
                    # `_prepare_decode_inputs` (audio spans are packed as one).
                    chunks.append(rows[-1:])
        if not chunks:
            return None
        return torch.cat(chunks, dim=0)

    def decode(
        self,
        hidden_states: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        shift_labels: torch.LongTensor | None = None,
        dspark_hidden_states: torch.Tensor | None = None,
        dspark_markov_bias: torch.Tensor | None = None,
        dspark_markov_head_weight: torch.Tensor | None = None,
        dspark_detach_lm_head: bool = False,
        mtp_labels: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> dict:
        if dspark_hidden_states is not None and hidden_states is not None:
            for name, rows in (("hidden", dspark_hidden_states), ("Markov bias", dspark_markov_bias)):
                if rows is not None and rows.shape[:-1] != hidden_states.shape[:-1]:
                    raise RuntimeError(
                        f"DSpark {name} packed to {tuple(rows.shape[:-1])} but the LM head packed "
                        f"{tuple(hidden_states.shape[:-1])}. Scatter and decode must walk "
                        "the same non-dummy conversation parts."
                    )
        outputs = super().decode(hidden_states=hidden_states, labels=labels, shift_labels=shift_labels, **kwargs)
        if dspark_hidden_states is None or outputs.get("loss") is None:
            return outputs
        if dspark_markov_bias is None or mtp_labels is None:
            raise RuntimeError(
                "DSpark hidden states reached decode without dspark_markov_bias / mtp_labels; "
                "the draft CE is only defined with the Markov residual on the draft-slot labels."
            )
        mtp_loss, mtp_loss_tokens = self._dspark_loss(
            dspark_hidden_states,
            dspark_markov_bias,
            mtp_labels,
            dspark_markov_head_weight,
            detach_lm_head=dspark_detach_lm_head,
        )
        outputs["mtp_loss"] = mtp_loss
        outputs["mtp_loss_tokens"] = mtp_loss_tokens
        return outputs

    @staticmethod
    def _loss_reduce_group(ps: Any) -> Any:
        if ps.fsdp_group is not None:
            return ps.fsdp_group
        return getattr(ps, "sp_group", None) if getattr(ps, "sp_enabled", False) else None

    def _dspark_loss(
        self,
        hidden_states: torch.Tensor,
        markov_bias: torch.Tensor,
        labels: torch.LongTensor,
        markov_head_weight: torch.Tensor | None = None,
        *,
        detach_lm_head: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``CE(lm_head(h) + markov(x), labels)``, token-mean over the ``dp_sp`` mesh like the main head.

        A bias-free untied head goes through ``chunk_loss`` with the Markov
        residual as its ``logits_bias``, which projects only the supervised
        rows and keeps one chunk of their fp32 logits live. Any other head
        materializes the supervised rows' logits.
        """
        ps = get_parallel_state()
        fsdp_group = ps.fsdp_group
        num_supervised_tokens = (labels != IGNORE_INDEX).sum()
        if (
            num_supervised_tokens > 0
            and not self.config.tie_word_embeddings
            and self.lm_head is not None
            and self.lm_head.bias is None
        ):
            lm_head_weight = self.lm_head.weight.detach() if detach_lm_head else self.lm_head.weight
            loss, _, _ = ForCausalLMLoss(
                logits=None,
                labels=None,
                shift_labels=labels,
                vocab_size=self.config.vocab_size,
                hidden_states=hidden_states,
                weights=lm_head_weight,
                chunk_size=_DSPARK_CHUNK_SIZE,
                ignore_index=IGNORE_INDEX,
                loss_reduction_group=fsdp_group,
                logits_bias=markov_bias,
                logits_bias_weight=markov_head_weight,
                op=self.veomni_dspark_ce,
            )
        else:
            if num_supervised_tokens > 0:
                supervised = labels != IGNORE_INDEX
                hidden_states, markov_bias, labels = (
                    hidden_states[supervised],
                    markov_bias[supervised],
                    labels[supervised],
                )
            else:
                hidden_states = hidden_states.reshape(-1, hidden_states.size(-1))[:1]
                markov_bias = markov_bias.reshape(-1, markov_bias.size(-1))[:1]
                labels = labels.reshape(-1)[:1]
            if markov_head_weight is not None:
                markov_bias = torch.nn.functional.linear(markov_bias, markov_head_weight)
            if detach_lm_head:
                if self.config.tie_word_embeddings or self.lm_head is None:
                    raise NotImplementedError(
                        "DSpark detach_backbone=True requires an untied lm_head (tie_word_embeddings=False)."
                    )
                bias = None if self.lm_head.bias is None else self.lm_head.bias.detach()
                base_logits = torch.nn.functional.linear(hidden_states, self.lm_head.weight.detach(), bias)
            else:
                base_logits = self._project(hidden_states)
            loss, _, _ = ForCausalLMLoss(
                logits=base_logits + markov_bias,
                labels=None,
                shift_labels=labels,
                vocab_size=self.config.vocab_size,
                num_items_in_batch=num_supervised_tokens.clamp(min=1),
                loss_reduction_group=fsdp_group,
            )
        loss_tokens = num_supervised_tokens.detach().to(dtype=torch.int64)
        reduce_group = self._loss_reduce_group(ps)
        if reduce_group is not None and dist.is_available() and dist.is_initialized():
            dist.all_reduce(loss_tokens, op=dist.ReduceOp.SUM, group=reduce_group)
        return loss, loss_tokens

    def count_loss_tokens(
        self,
        method: str,
        micro_batches: Sequence[Mapping[str, Any]],
    ) -> Dict[str, torch.Tensor]:
        """Pre-count window ``ce_loss`` and ``mtp_loss`` tokens across ``micro_batches``."""
        if method != "decode":
            return {}
        ps = get_parallel_state()
        sp_sharded = ps.sp_size > 1 and ps.skip_sp_gather_between_modules
        ce_local = 0
        mtp_local = 0
        for mb in micro_batches:
            conv = mb.get("conversation_list")
            if conv is not None:
                shift_labels = self._build_decode_shift_labels(conv, ps if sp_sharded else None)
                if shift_labels.numel() == 0:
                    continue
                ce_local += int((shift_labels != IGNORE_INDEX).sum().item())
                mtp_labels = (
                    self._mask_sharded_dspark_labels(shift_labels, conv, ps)
                    if sp_sharded
                    else self._mask_dspark_labels(shift_labels, conv)
                )
                mtp_local += int((mtp_labels != IGNORE_INDEX).sum().item())
            elif mb.get("labels") is not None:
                flat_labels = mb["labels"].reshape(-1)
                shift_labels = shift_packed_labels(flat_labels.unsqueeze(0)).reshape(-1)
                if sp_sharded:
                    decode_len = int(shift_labels.size(0))
                    rows = sp_valid_in_window(decode_len, ps.sp_rank, ps.sp_size)
                    local_len = sp_local_len(decode_len, ps.sp_size)
                    padded = F.pad(shift_labels, (0, local_len * ps.sp_size - decode_len), "constant", IGNORE_INDEX)
                    shard_start = ps.sp_rank * local_len
                    shift_labels = padded[shard_start : shard_start + rows]
                ce_local += int((shift_labels != IGNORE_INDEX).sum().item())
        counts = torch.tensor([ce_local, mtp_local], device=self.device, dtype=torch.int64)
        reduce_group = self._loss_reduce_group(ps)
        if reduce_group is not None and dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=reduce_group)
        return {"ce_loss": counts[0], "mtp_loss": counts[1]}

    @packed_post_forward("decode")
    def packed_decode_post(
        self,
        loss: Optional[torch.Tensor],
        logits: Optional[torch.Tensor] = None,
        loss_tokens: Optional[torch.Tensor] = None,
        **outputs: Any,
    ) -> Dict[str, Any]:
        forwarded = super().packed_decode_post(loss=loss, logits=logits, loss_tokens=loss_tokens, **outputs)
        ce_loss = forwarded.get("_loss")
        ce_loss_tokens = forwarded.pop("_loss_tokens", None)
        if ce_loss is not None:
            forwarded["_loss"] = {"ce_loss": ce_loss}
            if ce_loss_tokens is not None:
                forwarded["_loss_tokens"] = {"ce_loss": ce_loss_tokens}
        return forwarded

    @post_forward("decode")
    def decode_post(
        self,
        mtp_loss: Optional[torch.Tensor] = None,
        mtp_loss_tokens: Optional[torch.Tensor] = None,
        **outputs: Any,
    ) -> Dict[str, Any]:
        forwarded = super().decode_post(**outputs)
        ce_loss = forwarded.get("_loss")
        ce_loss_tokens = forwarded.pop("_loss_tokens", None)
        loss_dict: Dict[str, torch.Tensor] = {}
        token_dict: Dict[str, torch.Tensor] = {}
        if ce_loss is not None:
            loss_dict["ce_loss"] = ce_loss
            if ce_loss_tokens is not None:
                token_dict["ce_loss"] = ce_loss_tokens
        if mtp_loss is not None:
            loss_dict["mtp_loss"] = mtp_loss
            if mtp_loss_tokens is not None:
                token_dict["mtp_loss"] = mtp_loss_tokens
        if loss_dict:
            forwarded["_loss"] = loss_dict
            if token_dict:
                forwarded["_loss_tokens"] = token_dict
        return forwarded


class TextEncoderMixin(TrainingMixin):
    _chat_template: DeepseekV41ChatTemplate

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._chat_template = DeepseekV41ChatTemplate(
            tokenizer,
            thinking_mode=self.config.thinking_mode,
            reasoning_effort=self.config.reasoning_effort,
            drop_thinking=self.config.drop_thinking,
        )


class DeepseekV41TextEncoder(TextEncoderMixin, TrainingMixin, TextEncoder):
    """V4.1 ``TextEncoder`` -- DeepSeek chat templating + tokenize + wte / lm_head.

    Image items pass through ``encode`` untouched: ``deepseek_v41_vision`` has
    already replaced their value with the span's ``(L, D)`` embeddings (delimiters
    included), and the backbone splices them by segment order. Only ``text`` rows
    are tokenized and embedded here.
    """

    config_class = DeepseekV41TextEncoderConfig
    preprocessor_class = DeepseekV41TextEncoderPreprocessor
    base_model_prefix = "deepseek_v41_text_encoder"

    def __init__(self, config: DeepseekV41TextEncoderConfig):
        super().__init__(config)
        self._dspark_queue: List[int] = []

    def freeze_model(self) -> None:
        """Freeze ``embed_tokens`` and ``lm_head`` together when ``config.freeze`` is set."""
        if self.config.freeze:
            self.requires_grad_(False)

    def reset_global_inference_state(self) -> None:
        super().reset_global_inference_state()
        self._dspark_queue = []

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        tail = conversation_list[-1]
        if not self._prompt_encoded:
            return self._encode_prompt(conversation_list)

        if tail.type != "output":
            raise ValueError(f"Invalid conversation tail type: {tail.type}")

        outputs: Dict[str, Any] = {"conversation_list": conversation_list}
        hidden_states = tail.value
        if hidden_states.dim() == 2:
            hidden_states = hidden_states.unsqueeze(0)
        sampling = self._extract_sampling_kwargs(generation_kwargs, 1.0, 1.0, {})
        sampled_id = tail.meta.pop("dspark_sampled_id", None)
        if sampled_id is not None:
            output_token_id = int(sampled_id)
        else:
            output_token_id = self._sample_token(hidden_states, **sampling)
        max_new_tokens_raw = None if generation_kwargs is None else generation_kwargs.get("max_new_tokens")
        max_new_tokens = 2048 if max_new_tokens_raw is None else int(max_new_tokens_raw)
        spec_rest: List[int] = []
        if self._dspark_queue:
            proposed = self._dspark_queue.pop(0)
            if proposed == output_token_id and output_token_id != self.config.eos_token_id:
                spec_rest = list(self._dspark_queue)
            self._dspark_queue.clear()
        self._text_token_cache.append(output_token_id)
        remaining = max(0, max_new_tokens - len(self._text_token_cache))
        spec_rest = spec_rest[:remaining]
        token_ids = [output_token_id, *spec_rest]
        input_ids = torch.tensor(token_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        inputs_embeds = self.encode(input_ids)["inputs_embeds"]

        tail.value = inputs_embeds
        if (
            len(conversation_list) >= 2
            and conversation_list[-2].type == "output"
            and "input_ids" in conversation_list[-2].meta
        ):
            maybe_merge_outputs(conversation_list)
        tail = conversation_list[-1]
        tail.meta["input_ids"] = input_ids
        if spec_rest:
            tail.meta["dspark_spec_ids"] = torch.tensor(spec_rest, dtype=torch.long, device=self.device)
        else:
            tail.meta.pop("dspark_spec_ids", None)
        self._stash_dspark_block(tail, output_token_id)
        outputs["dspark_sample_hiddens"] = self._sample_hidden_batch
        outputs["dspark_sampling"] = sampling

        if output_token_id == self.config.eos_token_id or remaining == 0:
            outputs[FSM_SIGNAL_KEY] = SIGNAL_TEXT_DONE
            outputs["generated"] = self._flush_text_generated(conversation_list)
        return outputs

    def draft(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        dspark_hiddens: Optional[torch.Tensor] = None,
        dspark_start_id: Optional[torch.Tensor] = None,
        dspark_markov_logits: Optional[Callable[[int], torch.Tensor]] = None,
        dspark_accepted_ids: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Sample the DSpark block with the shared LM head plus the Markov residual."""
        outputs: Dict[str, Any] = {"conversation_list": conversation_list}
        max_new_tokens_raw = None if generation_kwargs is None else generation_kwargs.get("max_new_tokens")
        max_new_tokens = 2048 if max_new_tokens_raw is None else int(max_new_tokens_raw)
        if kwargs.get(FSM_SIGNAL_KEY) == SIGNAL_TEXT_DONE:
            self._dspark_queue.clear()
            return outputs
        if dspark_accepted_ids is not None:
            for token_id in dspark_accepted_ids.reshape(-1).tolist():
                if len(self._text_token_cache) >= max_new_tokens:
                    break
                token_id = int(token_id)
                self._text_token_cache.append(token_id)
                if token_id == self.config.eos_token_id or len(self._text_token_cache) >= max_new_tokens:
                    self._dspark_queue.clear()
                    outputs[FSM_SIGNAL_KEY] = SIGNAL_TEXT_DONE
                    outputs["generated"] = self._flush_text_generated(conversation_list)
                    return outputs
        if (
            dspark_hiddens is None
            or dspark_start_id is None
            or dspark_markov_logits is None
            or self.config.dspark_block_size <= 0
        ):
            return outputs
        hidden = dspark_hiddens.to(self.device)
        if hidden.dim() == 2:
            hidden = hidden.unsqueeze(0)
        sampling = self._extract_sampling_kwargs(generation_kwargs, 1.0, 1.0, {})
        token_id = int(dspark_start_id.reshape(-1)[0].item())
        drafts: List[int] = []
        base_logits = self._project(hidden).squeeze(0)
        for index in range(hidden.shape[1]):
            markov_logits = dspark_markov_logits(token_id).to(base_logits.device)
            logits = base_logits[index : index + 1] + markov_logits
            token_id = self._sample_from_logits(logits, **sampling)
            drafts.append(token_id)
            if token_id == self.config.eos_token_id:
                break
        self._dspark_queue = drafts
        return outputs

    def _stash_dspark_block(self, tail: ConversationItem, token_id: int) -> None:
        block_size = self.config.dspark_block_size
        if block_size <= 0:
            return
        block = torch.full(
            (1, block_size),
            self.config.dspark_noise_token_id,
            dtype=torch.long,
            device=self.device,
        )
        block[0, 0] = token_id
        tail.meta["dspark_input_ids"] = block
        embeds = self.encode(block)["inputs_embeds"]
        tail.meta["dspark_embeds"] = embeds
        if block_size > 1:
            noise = embeds[:, 1:2] if embeds.dim() == 3 else embeds[1:2]
            tail.meta["dspark_noise_embed"] = noise
        else:
            noise = torch.tensor([[self.config.dspark_noise_token_id]], dtype=torch.long, device=self.device)
            tail.meta["dspark_noise_embed"] = self.encode(noise)["inputs_embeds"]

    @staticmethod
    def _agree_on_token(token_id: int, device: torch.device) -> int:
        if not dist.is_available() or not dist.is_initialized():
            return token_id
        agreed = torch.tensor([token_id], dtype=torch.long, device=device)
        dist.broadcast(agreed, src=0)
        return int(agreed.item())

    def _sample_token(
        self,
        hidden_states: torch.Tensor,
        temperature: float = 1.0,
        top_p: float = 1.0,
        do_sample: bool = True,
        **kwargs,
    ) -> int:
        token_id = super()._sample_token(
            hidden_states,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            **kwargs,
        )
        return self._agree_on_token(token_id, self.device)

    def _sample_hidden_batch(
        self,
        hidden_states: torch.Tensor,
        sampling: Dict[str, Any],
    ) -> List[int]:
        """Project ``[B, K, hidden]`` through ``self._project`` (FSDP2-safe) and sample with cross-rank broadcast."""
        rows = hidden_states.to(self.device).reshape(-1, hidden_states.shape[-1])
        logits = self._project(rows)
        do_sample = bool(sampling.get("do_sample", True))
        if not do_sample:
            tokens = logits.argmax(dim=-1).to(torch.long)
        else:
            temperature = float(sampling.get("temperature", 1.0))
            if temperature != 1.0:
                logits = logits / max(temperature, 1e-6)
            top_p = float(sampling.get("top_p", 1.0))
            if top_p < 1.0:
                logits = self._top_p_filter(logits, top_p)
            probs = F.softmax(logits, dim=-1)
            tokens = torch.multinomial(probs, num_samples=1).squeeze(-1).to(torch.long)
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(tokens, src=0)
        return [int(t) for t in tokens.tolist()]

    def _sample_from_logits(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_p: float = 1.0,
        do_sample: bool = True,
        **kwargs,
    ) -> int:
        del kwargs
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        if not do_sample:
            return self._agree_on_token(int(logits.argmax(dim=-1).item()), logits.device)
        if temperature != 1.0:
            logits = logits / max(temperature, 1e-6)
        if top_p < 1.0:
            logits = self._top_p_filter(logits, top_p)
        probs = F.softmax(logits, dim=-1)
        token = torch.multinomial(probs, num_samples=1)
        return self._agree_on_token(int(token.item()), logits.device)


__all__ = ["DeepseekV41TextEncoder", "SIGNAL_TEXT_DONE"]
