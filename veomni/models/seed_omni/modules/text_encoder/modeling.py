"""Generic word-token embedding (``wte``) + LM head as a graph node.

``TextEncoder(InferenceMixin, BaseMixin, TrainingModuleMixin, MetricMeterMixin,
PretrainedOmniModule)`` — one class for both bare-HF use and the SeedOmni graph
runtime. ``PretrainedOmniModule`` owns weights / ``forward`` (here ``encode`` /
``decode``, which mirror a VQ codec pre/post stage so the backbone stays
vocab-agnostic); ``InferenceMixin`` owns the FSM ``generate`` sampling helpers
shared by every text encoder; ``TrainingModuleMixin`` owns the training-graph
hooks. Each family's ``modeling.py`` subclasses ``TextEncoder`` and implements
the concrete ``generate()`` (ChatML autoregression, T2I signal emission, …) plus
its own chat template.

A module that never appears in a training graph simply never has its hooks
invoked — ``OmniModel`` resolves them with ``getattr`` — so carrying them here
costs nothing at inference time and removes the second class along with the
registry slot that had to be kept in step with this one.
"""

from functools import partial
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

from veomni.distributed.emb_parallel import ShardedEmbedding
from veomni.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from veomni.distributed.sequence_parallel import gather_outputs, slice_input_tensor, sp_pad
from veomni.models.loss_utils import ForCausalLMLoss
from veomni.ops import VeomniOp
from veomni.utils.constants import IGNORE_INDEX
from veomni.utils.tensor_utils import naflatten, unflatten

from ...mixins.base_mixin import BaseMixin
from ...mixins.metric_meter_mixin import MetricMeterMixin
from ...mixins.training_module_mixin import (
    TrainingModuleMixin,
    packed_post_forward,
    packed_pre_forward,
    post_forward,
    pre_forward,
)
from ...utils.conversation import ConversationItem, seal_outputs
from ..base.llm_packing import item_token_len
from ..base.packing import PACKED_FEATURES, ensure_packed_batch_dim, shift_packed_labels
from ..base.sp_shard import sp_local_len, sp_valid_in_window, split_sp_sharded_tensor
from ..module_modeling_base import PretrainedOmniModule
from .chat_template import TextEncoderChatTemplate
from .configuration import TextEncoderConfig


_SAMPLING_KWARGS = ("temperature", "top_p", "do_sample")


def scatter_text_encoder_embeds(
    conversation_list: list[list[ConversationItem]],
    segment_embeds: list[torch.Tensor],
) -> None:
    """Write packed text embeds back onto conversation text segments."""
    segment_embeds_iterator = iter(segment_embeds)
    for sample in conversation_list:
        for part in sample:
            if part.type != "text":
                continue
            part.value = next(segment_embeds_iterator)
    if next(segment_embeds_iterator, None) is not None:
        raise RuntimeError("TextEncoder text segment count mismatch during embed scatter.")


class InferenceMixin:
    """FSM ``generate`` + shared sampling helpers — analogous to HF's ``GenerationMixin``.

    Inference differs substantially across text encoders (Qwen ChatML
    autoregression keyed on eos / ``<|im_end|>``; Janus T2I with ``<boi>`` /
    ``<eoi>`` + classifier-free guidance), so each concrete module owns its
    ``generate``. This mixin only provides the shared sampling / embedding
    helpers below, plus the FSM inference state initialized in
    :meth:`TextEncoder.__init__`.

    Listed *before* :class:`~...module_modeling_base.PretrainedOmniModule` in
    :class:`TextEncoder`'s bases: ``PretrainedOmniModule`` ships no-op
    ``reset_local_inference_state`` / ``finalize`` defaults (kept so
    inference-only modules that don't mix this in still satisfy the FSM
    runtime's unconditional ``module.finalize(ctx=...)`` call), and MRO
    resolves left-to-right — put second, those no-ops would shadow the real
    implementations below.
    """

    def reset_local_inference_state(self) -> None:
        self._text_token_cache.clear()

    def reset_global_inference_state(self) -> None:
        self.reset_local_inference_state()
        self._bos_injected = False
        self._prompt_encoded = False

    def _encode_prompt(self, conversation_list: List[ConversationItem]) -> Dict[str, Any]:
        """First FSM step: embed the already-prepared prompt + scatter back.

        The inference CPU preprocessor (run before the FSM, mirroring training's
        collator) has already applied the chat template, appended the generation
        prompt and tokenized every text row, so this only packs the token ids,
        embeds them through :meth:`~TextEncoder.encode`, and scatters the segment
        embeds — the text-encoder twin of the per-step "pack → encode → scatter".
        Subsequent ``generate`` calls autoregress (``_prompt_encoded`` guards
        re-entry).
        """
        self._prompt_encoded = True
        for part in conversation_list:
            part.meta.pop("labels", None)
        input_ids = self._chat_template.pack_input_ids(conversation_list)
        input_ids, batch_shape = naflatten(input_ids)
        input_ids = input_ids.to(self.device)
        inputs_embeds = self.encode(input_ids)["inputs_embeds"]
        scatter_text_encoder_embeds([conversation_list], unflatten(inputs_embeds, batch_shape))
        return {"conversation_list": conversation_list}

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """One FSM inference step — implemented per module (see class docstring)."""
        del conversation_list, generation_kwargs, kwargs
        raise NotImplementedError(f"{type(self).__name__} must implement generate().")

    @staticmethod
    def _top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        sorted_indices_to_remove = cumulative - sorted_probs > top_p
        sorted_logits[sorted_indices_to_remove] = float("-inf")
        return logits.scatter(1, sorted_indices, sorted_logits)

    def _sample_token(
        self,
        hidden_states: torch.Tensor,
        temperature: float = 1.0,
        top_p: float = 1.0,
        do_sample: bool = True,
        **kwargs,
    ) -> int:
        del kwargs
        hidden_states = hidden_states.to(self.device)
        last = hidden_states[:, -1, :]
        logits = self._project(last) if last.dim() == 2 else self._project(last.squeeze(0))
        if not do_sample:
            return int(logits.argmax(dim=-1).item())
        if temperature != 1.0:
            logits = logits / max(temperature, 1e-6)
        if top_p < 1.0:
            logits = self._top_p_filter(logits, top_p)
        probs = F.softmax(logits, dim=-1)
        token = torch.multinomial(probs, num_samples=1)
        return int(token.item())

    def _token_id_tensor(self, token_id: int) -> torch.Tensor:
        device = self.device
        return torch.tensor([[token_id]], dtype=torch.long, device=device)

    @staticmethod
    def _extract_sampling_kwargs(
        generation_kwargs: Optional[Dict[str, Any]],
        temperature: float,
        top_p: float,
        kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        merged: Dict[str, Any] = {"temperature": temperature, "top_p": top_p, "do_sample": True}
        if generation_kwargs:
            for k in _SAMPLING_KWARGS:
                if k in generation_kwargs:
                    merged[k] = generation_kwargs[k]
        for k in _SAMPLING_KWARGS:
            if k in kwargs:
                merged[k] = kwargs[k]
        return merged

    def finalize(self, *, ctx: Dict[str, Any]) -> Dict[str, Any]:
        if not self._text_token_cache:
            return {}
        flushed = self._flush_text_generated(ctx["conversation_list"])
        if not flushed:
            return {}
        return {"generated": flushed}

    def _flush_text_generated(self, conversation_list: List[ConversationItem]) -> Dict[str, Any]:
        token_ids = list(self._text_token_cache)
        self._text_token_cache.clear()
        if not token_ids:
            return {}
        meta = {"token_ids": token_ids}
        text = self._tokenizer.decode(token_ids, skip_special_tokens=True)
        seal_outputs(conversation_list, new_type="text")
        return {"type": "text", "value": text, "meta": meta}


class TextEncoder(InferenceMixin, BaseMixin, TrainingModuleMixin, MetricMeterMixin, PretrainedOmniModule):
    """Word-token embedding + LM head, plus shared FSM ``generate`` sampling helpers.

    Also the base every family text encoder subclasses, so the training hooks
    below run for all of them: a family overrides only the call-sites it has to
    differ on (``encode_pre`` for an image-mode freeze, ``decode_pre`` for a
    different label layout).
    """

    config_class = TextEncoderConfig
    base_model_prefix = ""
    # ``wte`` is a per-token lookup, so slicing the packed ids is exact: the shard
    # ``encode_post`` writes back is the next module's input shard, item by item.
    # ``decode`` likewise scores only this rank's label slice.
    supports_sp_sharded_handoff = True
    # ``ShardedEmbedding`` must be its own FSDP2 unit: under ``emb`` its table is
    # vocab-split and a parent unit would mix different ranks' vocab slices.
    _no_split_modules: list = ["ShardedEmbedding"]
    main_input_name = "input_ids"

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        # This module embeds and projects tokens; it does not execute attention.
        return attn_implementation

    def __init__(self, config: TextEncoderConfig):
        super().__init__(config)

        self.embed_tokens = ShardedEmbedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=config.lm_head_bias)
        self._tokenizer: Optional[PreTrainedTokenizerBase] = None
        self._chat_template: Optional[TextEncoderChatTemplate] = None
        # FSM inference state (see ``InferenceMixin.generate`` / ``_encode_prompt``):
        # first step embeds the whole (pre-templated, pre-tokenized) prompt; later
        # steps autoregress.
        self._prompt_encoded: bool = False
        self._text_token_cache: list[int] = []
        self._bos_injected: bool = False

        ce_impl = self.config.ops_config.cross_entropy_loss_implementation
        self.veomni_ce = VeomniOp("cross_entropy_loss", "standard", ce_impl)
        self.loss_function = partial(ForCausalLMLoss, op=self.veomni_ce)
        # Training-graph state, set by the hooks below.
        self._conversation_carrier: Any = None
        self._encode_batch_shape: torch.LongTensor | None = None
        # Active sample's packed token count. Under SP the encode output-gather
        # hook (``encode_post``) narrows the all-gathered (seq-padded) embeds to it.
        self._sp_own_len: Optional[int] = None
        self.post_init()

    def get_parallel_plan(self):
        from .parallel_plan import get_parallel_plan as _get_parallel_plan

        return _get_parallel_plan()

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._chat_template = TextEncoderChatTemplate(tokenizer)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embed_tokens = value

    def get_output_embeddings(self) -> Optional[nn.Module]:
        # When tied there is no separate ``lm_head`` — ``_project`` goes through
        # ``embed_tokens.project``. Returning ``embed_tokens`` makes the
        # generic load-time weight-tie a harmless self-assignment instead of
        # crashing on a ``None`` output module.
        if self.config.tie_word_embeddings:
            return self.embed_tokens
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        if not self.config.tie_word_embeddings:
            self.lm_head = new_embeddings

    def forward(self, **kwargs) -> Dict[str, Any]:  # type: ignore[override]
        return self.encode(**kwargs)

    def encode(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        input_ids = input_ids.unsqueeze(0) if input_ids.dim() == 1 else input_ids
        embeds = self.embed_tokens(input_ids)
        return {
            "inputs_embeds": embeds.squeeze(0) if embeds.size(0) == 1 else embeds,
        }

    @pre_forward("encode")
    def encode_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        # The graph hands a node the whole batch; this hook owns only the carrier.
        # Subclasses forward **kwargs, so accepting (and dropping) the rest keeps
        # framework metadata and sibling-module keys from failing the call.
        del kwargs
        self._conversation_carrier = conversation_list
        input_ids = self._prepare_encode_inputs(self._conversation_carrier)

        # Metering: this rank's OWN packed token count, stashed BEFORE the SP slice
        # below. The meter sums over the DP group only, so each rank reports just its
        # own tokens (not the SP peers that hold the same replicated sample) —
        # identical to the non-SP run for both SP-disabled and uniform SP.
        self.metric_meter_set_seqlens("encode", [int(input_ids.numel())])

        if get_parallel_state().sp_size > 1:
            # SP input-slice: hand this rank its ``1/sp_size`` slice of the packed
            # token sequence (wte is a per-token lookup, so slicing is exact —
            # mirrors VeOmni's whole-model SP where the embedding is
            # sequence-sharded). Every SP rank already holds the same ``input_ids``
            # (the dataloader replicates each shard); pad it to a multiple of
            # ``sp_size`` and take this rank's contiguous chunk. ``encode_post``
            # all-gathers the embeds back unless ``skip_sp_gather_between_modules`` is enabled.
            self._sp_own_len = input_ids.size(0)
            input_ids = sp_pad(input_ids, dim=0, pad_value=0)
            input_ids = slice_input_tensor(input_ids, dim=0, padding=False, group=get_parallel_state().sp_group)
        return {"input_ids": input_ids}

    @post_forward("encode")
    def encode_post(self, inputs_embeds: torch.Tensor) -> Dict[str, Any]:
        ps = get_parallel_state()
        conversation = self._conversation_carrier
        self._conversation_carrier = None
        batch_shape = self._encode_batch_shape
        self._encode_batch_shape = None
        if ps.sp_size > 1:
            if ps.skip_sp_gather_between_modules:
                self._sp_own_len = None
                lengths = batch_shape.prod(-1).tolist()
                scatter_text_encoder_embeds(
                    conversation,
                    split_sp_sharded_tensor(inputs_embeds, lengths, ps.sp_rank, ps.sp_size),
                )
                return {"conversation_list": conversation}
            # SP output-gather: all-gather token shards back to the full sequence
            # (autograd-aware; backward sums grads across the SP group), then drop
            # the SP pad tail so the packed length matches its carrier below.
            inputs_embeds = gather_outputs(inputs_embeds, gather_dim=0, group=ps.sp_group)
            inputs_embeds = inputs_embeds.narrow(0, 0, self._sp_own_len)
            self._sp_own_len = None
        scatter_text_encoder_embeds(conversation, unflatten(inputs_embeds, batch_shape))
        return {"conversation_list": conversation}

    @packed_pre_forward("encode")
    def packed_encode_pre(
        self,
        input_ids: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        ids = input_ids.reshape(-1).to(self.device, non_blocking=True)
        if cu_seqlens is not None:
            cu = cu_seqlens.reshape(-1)
            lengths = [int(s) for s in (cu[1:] - cu[:-1]).tolist()]
        else:
            lengths = [int(ids.numel())]
        self.metric_meter_set_seqlens("encode", lengths)
        ps = get_parallel_state()
        if ps.sp_size > 1:
            self._sp_own_len = int(ids.size(0))
            ids = sp_pad(ids, dim=0, pad_value=0)
            ids = slice_input_tensor(ids, dim=0, padding=False, group=ps.sp_group)
        return {"input_ids": ids}

    @packed_post_forward("encode")
    def packed_encode_post(self, inputs_embeds: torch.Tensor) -> Dict[str, Any]:
        ps = get_parallel_state()
        if ps.sp_size > 1:
            if not ps.skip_sp_gather_between_modules:
                inputs_embeds = gather_outputs(inputs_embeds, gather_dim=0, group=ps.sp_group)
                inputs_embeds = inputs_embeds.narrow(0, 0, self._sp_own_len)
            self._sp_own_len = None
        return {PACKED_FEATURES: ensure_packed_batch_dim(inputs_embeds)}

    @packed_pre_forward("decode")
    def packed_decode_pre(
        self,
        hidden_states: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if hidden_states is None or labels is None:
            raise ValueError("TextEncoder packed decode: hidden_states and labels are required.")
        hidden = ensure_packed_batch_dim(hidden_states)
        if hidden.dim() == 3 and hidden.size(0) == 1:
            hidden = hidden.squeeze(0)
        flat_labels = labels.reshape(-1) if labels.dim() > 1 else labels
        shift_labels = shift_packed_labels(flat_labels.unsqueeze(0)).reshape(-1)
        ps = get_parallel_state()
        if ps.sp_size > 1 and ps.skip_sp_gather_between_modules:
            decode_len = int(shift_labels.size(0))
            rows = sp_valid_in_window(decode_len, ps.sp_rank, ps.sp_size)
            local_len = sp_local_len(decode_len, ps.sp_size)
            padded = F.pad(shift_labels, (0, local_len * ps.sp_size - decode_len), "constant", IGNORE_INDEX)
            shard_start = ps.sp_rank * local_len
            shift_labels = padded[shard_start : shard_start + rows].contiguous()
        shift_labels = shift_labels.to(device=hidden.device, non_blocking=True)
        return {"hidden_states": hidden, "shift_labels": shift_labels, "return_logits": False}

    @packed_post_forward("decode")
    def packed_decode_post(
        self,
        loss: Optional[torch.Tensor],
        logits: Optional[torch.Tensor] = None,
        loss_tokens: Optional[torch.Tensor] = None,
        **outputs: Any,
    ) -> Dict[str, Any]:
        del logits, outputs
        if loss is not None:
            result: Dict[str, Any] = {"_loss": loss}
            if loss_tokens is not None:
                result["_loss_tokens"] = loss_tokens
            return result
        return {}

    @pre_forward("decode")
    def decode_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        # The graph hands a node the whole batch; this hook owns only the carrier.
        # Subclasses forward **kwargs, so accepting (and dropping) the rest keeps
        # framework metadata and sibling-module keys from failing the call.
        del kwargs
        self._conversation_carrier = conversation_list
        ps = get_parallel_state()
        if ps.sp_size > 1 and ps.skip_sp_gather_between_modules:
            # The switch decides, and the build gate guarantees every module in the
            # graph honours it (`_reject_sp_handoff_unsupported_modules`), so a batch
            # that had to gather its modalities still hands a shard on here: the
            # consumer, not the producer, decides whether it wants full spans.
            hidden_states, shift_labels = self._prepare_decode_inputs(self._conversation_carrier, ps)
        else:
            hidden_states, shift_labels = self._prepare_decode_inputs(self._conversation_carrier)
        # No SP sharding here: the lm-head loss is a token-weighted mean over the whole
        # ``dp_sp`` (``fsdp_group``) mesh (``decode`` →
        # ``reduce_sequence_parallel_loss``), so each rank scoring only its OWN span
        # yields the identical global loss + gradient regardless of the DP/SP split.
        # Skipping the gather-concat keeps peak logits at this rank's own span.
        return {"hidden_states": hidden_states, "shift_labels": shift_labels, "return_logits": False}

    @post_forward("decode")
    def decode_post(
        self,
        loss: torch.Tensor,
        logits: torch.Tensor,
        loss_tokens: torch.Tensor | None = None,
        **outputs: Any,
    ) -> Dict[str, Any]:
        del logits, outputs
        conversation = self._conversation_carrier
        self._conversation_carrier = None
        # Single-loss protocol: drop logits, rename ``loss`` → ``_loss``.
        if loss is not None:
            result: Dict[str, Any] = {"_loss": loss, "conversation_list": conversation}
            if loss_tokens is not None:
                result["_loss_tokens"] = loss_tokens
            return result
        # TODO: scatter logits for rl training
        return {"conversation_list": conversation}

    def _prepare_encode_inputs(
        self,
        conversation_list: Optional[list[list[ConversationItem]]],
    ) -> torch.Tensor:
        input_ids: list[torch.Tensor] = []
        self._encode_batch_shape = None
        for sample in conversation_list or []:
            input_ids.extend(self._chat_template.pack_input_ids(sample))
        # ``naflatten`` keeps the shape on CPU (avoids the post-forward D2H sync);
        # the flat ids may be CPU (worker path) or device (fallback) — move once.
        input_ids, self._encode_batch_shape = naflatten(input_ids)
        input_ids = input_ids.to(self.device, non_blocking=True)
        return input_ids

    @staticmethod
    def _build_decode_shift_labels(
        conversation_list: Optional[list[list[ConversationItem]]],
        ps: Any = None,
    ) -> torch.Tensor:
        """Build CPU causal ``shift_labels`` from ``conversation_list`` matching :meth:`_prepare_decode_inputs`."""
        sharded = ps is not None
        label_chunks: list[torch.Tensor] = []
        sample_starts: list[int] = []
        decode_len = 0

        for sample in conversation_list or []:
            sample_start = decode_len
            for part in sample:
                if part.is_dummy:
                    continue
                if part.type == "text":
                    labels = part.meta["labels"].cpu()
                    label_chunks.append(labels)
                    decode_len += int(labels.shape[0])
                elif sharded:
                    seg_len = item_token_len(part)
                    label_chunks.append(torch.full((seg_len,), IGNORE_INDEX, dtype=torch.long))
                    decode_len += seg_len
                else:
                    label_chunks.append(torch.full((1,), IGNORE_INDEX, dtype=torch.long))
                    decode_len += 1
            if decode_len > sample_start:
                sample_starts.append(sample_start)

        if not label_chunks:
            return torch.empty((0,), dtype=torch.long)

        labels = torch.cat(label_chunks, dim=0)
        for start in sample_starts[1:]:
            labels[start] = IGNORE_INDEX
        labels = labels[..., 1:].contiguous()
        if not sharded:
            return F.pad(labels, (0, 1), "constant", IGNORE_INDEX)
        rows = sp_valid_in_window(decode_len, ps.sp_rank, ps.sp_size)
        local_len = sp_local_len(decode_len, ps.sp_size)
        shift_labels = F.pad(labels, (0, 1 + (local_len * ps.sp_size - decode_len)), "constant", IGNORE_INDEX)
        shard_start = ps.sp_rank * local_len
        return shift_labels[shard_start : shard_start + rows].contiguous()

    def _prepare_decode_inputs(
        self,
        conversation_list: Optional[list[list[ConversationItem]]],
        ps: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare decode ``(hidden_states, shift_labels)`` from the carrier.

        With ``ps`` (the ``skip_sp_gather_between_modules`` path) every ``part.value``
        already holds this rank's window, so a media segment contributes all of its
        real rows and only this rank's label slice is scored. Without it the carrier
        is the full packed sequence, and a media segment contributes one row — the
        sequence only has to stay aligned across the causal label shift.
        """
        sharded = ps is not None
        hidden_states_chunks: list[torch.Tensor] = []
        label_chunks: list[torch.Tensor] = []
        sample_starts: list[int] = []
        decode_len = 0

        for sample in conversation_list or []:
            sample_start = decode_len
            for part in sample:
                if part.is_dummy:
                    continue
                hidden_states = part.value
                if hidden_states.dim() == 3:
                    hidden_states = hidden_states.squeeze(0)
                if part.type == "text":
                    labels = part.meta["labels"]
                    if not sharded:
                        assert labels.shape[0] == hidden_states.shape[0]
                    hidden_states_chunks.append(hidden_states)
                    label_chunks.append(labels)
                    decode_len += int(labels.shape[0])
                elif sharded:
                    # The window keeps every real media row; none of them is a target.
                    seg_len = item_token_len(part)
                    hidden_states_chunks.append(hidden_states)
                    label_chunks.append(torch.full((seg_len,), IGNORE_INDEX, dtype=torch.long))
                    decode_len += seg_len
                else:
                    # Non-text segment (image, video, audio, ...) carries projected
                    # media embeds; keep one row (no label) so the sequence stays
                    # aligned with the backbone across causal label shifting.
                    hidden_states_chunks.append(hidden_states[-1:])
                    label_chunks.append(torch.full((1,), IGNORE_INDEX, dtype=torch.long))
                    decode_len += 1
            if decode_len > sample_start:
                sample_starts.append(sample_start)

        hidden_states = torch.cat(hidden_states_chunks, dim=0)
        labels = torch.cat(label_chunks, dim=0)  # CPU

        # The shift below is global over the concatenated samples, so sample k's
        # first label would become the target of sample k-1's last position -- a
        # token in a different attention span. Mask it, exactly as
        # ``PackingCollator`` does on the single-model path, instead of relying on
        # the chat template happening to emit a masked leading marker. ``torch.cat``
        # copied, so each part's own ``meta["labels"]`` stays intact.
        for start in sample_starts[1:]:
            labels[start] = IGNORE_INDEX

        labels = labels[..., 1:].contiguous()
        if not sharded:
            shift_labels = F.pad(labels, (0, 1), "constant", IGNORE_INDEX)
        else:
            # Each rank scores exactly the rows its window holds. ``item.value`` keeps
            # only real rows (padding never enters the carrier), so the label slice has
            # to stop at the window's real row count, not at its padded width.
            rows = sp_valid_in_window(decode_len, ps.sp_rank, ps.sp_size)
            local_len = sp_local_len(decode_len, ps.sp_size)
            shift_labels = F.pad(labels, (0, 1 + (local_len * ps.sp_size - decode_len)), "constant", IGNORE_INDEX)
            shard_start = ps.sp_rank * local_len
            shift_labels = shift_labels[shard_start : shard_start + rows].contiguous()
        # Single H2D move (labels are tiny host-side bookkeeping); the loss forward
        # orders after the backbone kernels on the GPU stream without a CPU stall.
        shift_labels = shift_labels.to(device=hidden_states.device, non_blocking=True)
        return hidden_states, shift_labels

    @staticmethod
    def _drop_unsupervised_decode_rows(
        hidden_states: torch.Tensor,
        labels: torch.LongTensor | None,
        shift_labels: torch.LongTensor | None,
        target_labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.LongTensor | None, torch.LongTensor | None, torch.Tensor]:
        """Keep only rows whose target is not ``IGNORE_INDEX``.

        Fused linear+CE still projects every row it is given; dropping here is
        what stops image placeholders from paying ``lm_head``.
        """
        supervised = target_labels != IGNORE_INDEX
        if bool(supervised.all()):
            return hidden_states, labels, shift_labels, target_labels
        hidden_states = hidden_states[supervised]
        target_labels = target_labels[supervised]
        if labels is not None:
            labels = labels[supervised]
        if shift_labels is not None:
            shift_labels = shift_labels[supervised]
        return hidden_states, labels, shift_labels, target_labels

    def decode(
        self,
        hidden_states: Optional[torch.Tensor] = None,
        labels: torch.LongTensor | None = None,
        shift_labels: torch.LongTensor | None = None,
        return_logits: bool = True,
        **kwargs: Any,
    ) -> dict:
        """FSDP2/SP-safe LM-head loss + optional logits.

        (a) When ``return_logits=False`` (set by training-graph hooks such as
        :meth:`decode_pre`, whose post-hook discards logits), an untied
        bias-free head delegates to the ops-selected cross-entropy backend
        (``logits=None`` + ``hidden_states`` + ``weights``) so fused kernels
        (Liger / chunk_loss) never materialize ``[T, V]`` logits, and
        ``IGNORE_INDEX`` rows are dropped before the linear so packed image
        placeholders do not pay an ``lm_head`` matmul. Standalone callers keep
        the default ``return_logits=True`` and always receive full
        token-aligned logits for both tied and untied heads.

        (b) ``loss_reduction_group=fsdp_group`` token-weights the loss mean across
        the whole ``dp_sp`` mesh — required once SP is enabled, since each rank only
        scores its own (unsliced, per :meth:`decode_pre`) span.
        ``ForCausalLMLoss`` applies exactly the
        :func:`~veomni.distributed.sequence_parallel.reduce_sequence_parallel_loss`
        this method used to call inline.

        (c) A span with no supervised token scores 0.0, matching the native
        clamped denominator required by `.agents/knowledge/veomni-seed-omni.md` (§3).
        Every fused backend normalizes by its own supervised-token count with no way
        to clamp it (Liger divides by ``n_non_ignore``, chunk_loss recounts the
        labels), so such a span is routed to the eager branch and given an explicit
        denominator instead of dividing 0 by 0.
        """
        loss: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        if shift_labels is None and labels is not None:
            # Causal shift before counting or filtering rows: position ``t``
            # predicts ``labels[t + 1]``, so filtering on unshifted ``labels``
            # would drop the last prompt position that predicts the first
            # supervised assistant token and over-count column 0 in the
            # denominator.
            shift_labels = F.pad(labels, (0, 1), value=IGNORE_INDEX)[..., 1:].contiguous()
        target_labels = shift_labels if shift_labels is not None else labels
        if target_labels is None:
            # Inference / logits-only path: return before consulting ParallelState
            # so bare-HF callers with an external process group need no VeOmni state.
            return {"loss": None, "logits": self._project(hidden_states)}

        num_supervised_tokens = (target_labels != IGNORE_INDEX).sum()

        if return_logits and not is_parallel_state_initialized():
            # Standalone labeled path without VeOmni ParallelState: compute local
            # eager CE directly without calling get_parallel_state() or
            # ForCausalLMLoss (which queries get_parallel_state().sp_enabled), so
            # bare-HF callers under an external multi-rank process group work
            # without VeOmni initialization.
            logits = self._project(hidden_states)
            ce_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                target_labels.reshape(-1).to(logits.device),
                ignore_index=IGNORE_INDEX,
                reduction="sum",
            )
            loss = ce_sum / num_supervised_tokens.to(logits.device).clamp(min=1)
            return {
                "loss": loss,
                "logits": logits,
                "loss_tokens": num_supervised_tokens.detach().to(dtype=torch.int64),
            }

        ps = get_parallel_state()
        fsdp_group = ps.fsdp_group

        if return_logits:
            logits = self._project(hidden_states)
            loss, _, _ = ForCausalLMLoss(
                logits=logits,
                labels=target_labels,
                shift_labels=shift_labels,
                vocab_size=self.config.vocab_size,
                num_items_in_batch=num_supervised_tokens.clamp(min=1),
                loss_reduction_group=fsdp_group,
            )
        elif num_supervised_tokens > 0:
            hidden_states, labels, shift_labels, target_labels = self._drop_unsupervised_decode_rows(
                hidden_states, labels, shift_labels, target_labels
            )
            if self.lm_head is not None and self.lm_head.bias is None:
                loss, logits, _ = self.loss_function(
                    logits=None,
                    labels=target_labels,
                    shift_labels=shift_labels,
                    vocab_size=self.config.vocab_size,
                    hidden_states=hidden_states,
                    weights=self.lm_head.weight,
                    loss_reduction_group=fsdp_group,
                )
            else:
                logits = self._project(hidden_states)
                loss, _, _ = ForCausalLMLoss(
                    logits=logits,
                    labels=target_labels,
                    shift_labels=shift_labels,
                    vocab_size=self.config.vocab_size,
                    num_items_in_batch=num_supervised_tokens.clamp(min=1),
                    loss_reduction_group=fsdp_group,
                )
        else:
            # Project a single masked anchor row so FSDP2 / ShardedEmbedding
            # collectives still fire without materializing full [T, V] logits.
            anchor_hidden = hidden_states.reshape(-1, hidden_states.size(-1))[:1]
            anchor_labels = target_labels.reshape(-1)[:1]
            logits = self._project(anchor_hidden)
            loss, _, _ = ForCausalLMLoss(
                logits=logits,
                labels=anchor_labels,
                shift_labels=anchor_labels,
                vocab_size=self.config.vocab_size,
                num_items_in_batch=num_supervised_tokens.clamp(min=1),
                loss_reduction_group=fsdp_group,
            )

        out: dict[str, Any] = {
            "loss": loss,
            "logits": logits,
        }
        if loss is not None and num_supervised_tokens is not None:
            loss_tokens = num_supervised_tokens.detach().to(dtype=torch.int64)
            reduce_group = (
                fsdp_group
                if fsdp_group is not None
                else (getattr(ps, "sp_group", None) if getattr(ps, "sp_enabled", False) else None)
            )
            if reduce_group is not None and dist.is_available() and dist.is_initialized():
                dist.all_reduce(loss_tokens, op=dist.ReduceOp.SUM, group=reduce_group)
            out["loss_tokens"] = loss_tokens
        return out

    def estimate_flops(self, seqlens: List[int]) -> float:
        # This module owns wte (an embedding lookup ≈ 0 FLOPs) + the lm_head
        # projection (hidden → vocab); the transformer layers belong to the
        # backbone module. fwd+bwd ⇒ 6x; lm_head params = vocab * hidden.
        lm_head_n = self.config.vocab_size * self.config.hidden_size
        return 6 * lm_head_n * sum(seqlens) / 1e12

        # Token lengths come from ``metric_meter_set_seqlens`` in ``encode_pre`` (the
        # full pre-slice packed length); ``decode`` stashes nothing and contributes
        # no tokens (its lm_head FLOPs are covered by the ``encode`` count).

    def _project(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.config.tie_word_embeddings:
            return self.lm_head(hidden_states)
        # Never read ``embed_tokens.weight`` here: under FSDP2 it is only unsharded
        # inside the embedding's own hooks, which ``project`` runs in.
        return self.embed_tokens.project(hidden_states)


__all__ = ["InferenceMixin", "TextEncoder", "scatter_text_encoder_embeds"]
