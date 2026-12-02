"""Qwen3-Omni ``TextEncoder`` — ChatML templating + tokenize + wte / lm_head."""

from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from ......utils.constants import IGNORE_INDEX
from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ....mixins.training_module_mixin import post_forward, pre_forward
from ....utils.conversation import ConversationItem, maybe_merge_outputs
from ...base.llm_packing import item_token_len
from ...base.sp_shard import sp_local_len, sp_valid_in_window
from ...text_encoder.modeling import TextEncoder
from ..carrier import PromptSegment as PromptSegment
from ..carrier import is_thinker_input
from .chat_template import Qwen3OmniChatTemplate
from .configuration import Qwen3OmniTextEncoderConfig
from .processing import Qwen3OmniTextEncoderPreprocessor


SIGNAL_TEXT_DONE = "text_done"


# Where the training path leaves the talker's prompt view. On the carrier, not in
# the batch dict: ``OmniModel.forward`` merges every node's outputs into one dict
# that is splatted into every *later* node's pre-hook, and those hooks take named
# parameters -- an extra key reaches ``text_encoder.decode_pre`` as an unexpected
# keyword, and before that rides into the thinker's attention kwargs. Sample-level
# rather than per-item state, so it is written on the sample's first packed row
# and found by scanning (the same way the codec's code targets are).
TALKER_PROMPT = "qwen3omni_talker_prompt"


def talker_prompt_segments(conversation: List[ConversationItem]) -> List[PromptSegment]:
    """Per-item (role, type, length) for one sample.

    Must run while text rows still hold token ids: both they and the media rows
    answer ``size(0)`` with their row count, but once the embeds are scattered
    over them the *ids* are gone, and it is the ids the talker rebuilds its 3D
    RoPE from. Skips exactly the rows the backbone's packer skips, so segment
    ``i`` is the same row as trace slice ``i``.
    """
    return [
        PromptSegment(item.role, item.type, item_token_len(item)) for item in conversation if is_thinker_input(item)
    ]


def talker_supervised_mask(conversation: List[ConversationItem]) -> torch.Tensor:
    """Per-token: is this row's position one the thinker is scored on?

    This is what tells the talker where the prompt stops and the response the
    talker must speak begins. At inference nothing is supervised — the response
    has not been generated yet — and the talker falls back to "the prompt is
    everything I was given", which is right there. In training the response is
    already on the carrier, teacher-forced, so without this the speech-span
    prefix would swallow the very text the talker is supposed to say.

    Token granularity, not item granularity, and read from ``meta["labels"]``
    rather than ``meta["loss_mask"]``: ``tokenize`` *pops* ``loss_mask`` once it
    has expanded it into per-token labels, and ``merge_text_embeds`` then merges
    the masked ``<|im_start|>assistant\\n`` prefix into the supervised response
    as a single item. ``labels`` survives both (it is concatenated by the merge),
    and it is the only view that still resolves the boundary *inside* that
    merged item.

    Media rows are never supervised, so they contribute ``False``.
    """
    spans: List[torch.Tensor] = []
    for item in conversation:
        if not is_thinker_input(item):
            continue
        rows = item_token_len(item)
        labels = item.meta.get("labels")
        if labels is None:
            spans.append(torch.zeros(rows, dtype=torch.bool))
        else:
            spans.append((labels.reshape(-1) != IGNORE_INDEX).cpu())
    if not spans:
        return torch.zeros(0, dtype=torch.bool)
    return torch.cat(spans)


class Qwen3OmniTextEncoder(TextEncoder):
    """Qwen3-Omni thinker text encoder — owns the tokenizer, wte and lm_head.

    Image / video / audio items (already carrying embeds from their own encoder
    module) pass through ``encode`` untouched: they keep their ``(N, D)`` value,
    get wrapped by marker text rows, and the backbone splices them in by segment
    order. Only ``text`` rows are tokenized and embedded here.

    ``generate`` is the thinker's ChatML autoregression, keyed on eos /
    ``<|im_end|>``. When it fires ``text_done`` the generation graph moves on to
    the talker, so this signal is what separates the thinking phase from the
    speaking phase.

    Qwen3-Omni expects a default system turn ("You are Qwen, a virtual human
    developed by the Qwen Team…") that conditions its speech output. As in the
    V1 path (``veomni/data/data_transform.py``), the data layer owns that turn —
    the chat template here templates whatever roles the conversation carries and
    does not inject one.
    """

    config_class = Qwen3OmniTextEncoderConfig
    preprocessor_class = Qwen3OmniTextEncoderPreprocessor

    def __init__(self, config: Qwen3OmniTextEncoderConfig):
        super().__init__(config)
        self._prompt_input_ids: Optional[torch.Tensor] = None
        self._prompt_segments: List[PromptSegment] = []
        self._prompt_supervised: Optional[torch.Tensor] = None
        self._talker_prompt_views: Optional[list[tuple[torch.Tensor, list[PromptSegment], torch.Tensor]]] = None

    def reset_global_inference_state(self) -> None:
        # Global, not local: the local reset fires between AR phases within one
        # request, and the talker runs after the text phase ends — clearing there
        # would wipe the prompt view before the talker ever sees it.
        super().reset_global_inference_state()
        self._prompt_input_ids = None
        self._prompt_segments = []
        self._prompt_supervised = None

    def _encode_prompt(self, conversation_list: List[ConversationItem]) -> Dict[str, Any]:
        # Record the token-level view before the base overwrites text rows with
        # embeddings — after that the ids are gone and cannot be recovered.
        self._prompt_input_ids = self._chat_template.pack_talker_input_ids(conversation_list)
        self._prompt_segments = talker_prompt_segments(conversation_list)
        self._prompt_supervised = talker_supervised_mask(conversation_list)
        return super()._encode_prompt(conversation_list)

    def flush_talker_prompt(self, **kwargs: Any) -> Dict[str, Any]:
        """Hand the talker everything only the tokenizer / wte owner can supply.

        A generation-graph node, like the backbone's ``flush_thinker_states``
        (the FSM splats ``ctx`` into node methods, hence ``**kwargs``). Three
        things travel together because they all come from this module:

        * ``input_ids`` / ``segments`` — the token-level prompt view. The
          talker's ``forward`` computes 3D RoPE by scanning a token sequence,
          which the segment carrier does not otherwise hold.
        * ``tts_embeds`` — thinker embeddings of the three speech-span framing
          tokens, in ``(bos, eos, pad)`` order. They are thinker-vocabulary
          tokens, so only this module's ``embed_tokens`` can produce them.
        """
        del kwargs
        chat_template = self._chat_template
        if chat_template is None:
            raise RuntimeError(
                "qwen3omni_text_encoder: flush_talker_prompt needs the chat template (for the tts token ids), but it "
                "has not been attached yet — the tokenizer must be set on this module before the graph runs."
            )
        if self._prompt_input_ids is None:
            raise RuntimeError(
                "qwen3omni_text_encoder: flush_talker_prompt ran before the prompt was encoded, so there is no token "
                "view to hand the talker. The generation graph must reach this node after the thinking phase."
            )
        outputs = {
            "talker_prompt": self.talker_prompt_payload(
                self._prompt_input_ids, self._prompt_segments, self._prompt_supervised
            )
        }
        self._prompt_input_ids = None
        self._prompt_segments = []
        self._prompt_supervised = None
        return outputs

    def freeze_model(self) -> None:
        """Freeze the wte and the text head when ``config.freeze``.

        Whole-module, unlike ``qwen3_text_encoder``'s row-masked variant: that
        one keeps newly-added vision special-token rows trainable, while here
        the vocabulary is the shipped one and the talker's speech-span framing
        tokens are read through ``tts_embeds`` under ``no_grad``.
        """
        if self.config.freeze:
            self.requires_grad_(False)

    def talker_prompt_payload(
        self,
        input_ids: torch.Tensor,
        segments: List[PromptSegment],
        supervised: torch.Tensor,
        tts_embeds: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """The talker's prompt view, in one place for both graphs.

        Training reaches this from the ``encode`` training hook rather than from
        an FSM node, and the talker reads the result by parameter name either
        way, so the two paths must agree on the keys down to spelling — hence
        one definition instead of a copy per path.

        ``tts_embeds`` may be passed in when a caller builds several payloads at
        once: it is the same three-token lookup for every sample in a batch, and
        repeating it would issue one embedding collective per sample under the
        ``emb`` parallel group — a per-rank collective count that varies with the
        batch is a hang, not an error.
        """
        chat_template = self._chat_template
        if chat_template is None:
            raise RuntimeError(
                "qwen3omni_text_encoder: the talker's prompt view needs the chat template (for the tts token ids), "
                "but the tokenizer has not been attached to this module yet."
            )
        return {
            "input_ids": input_ids,
            "segments": segments,
            "supervised": supervised,
            "tts_embeds": self.tts_embeds() if tts_embeds is None else tts_embeds,
            "tts_pad_token_id": chat_template.tts_pad_token_id,
            "im_start_token_id": chat_template.im_start_token_id,
            "im_end_token_id": chat_template.im_end_token_id,
            "role_token_ids": chat_template.role_token_ids,
        }

    def tts_embeds(self) -> torch.Tensor:
        """Thinker embeddings of the speech-span framing tokens, in (bos, eos, pad) order.

        Detached: the talker's loss must not flow back into the thinker's
        embedding table through them. The understanding stack is frozen while
        the talker trains, and the thinker traces are detached for the same
        reason — this is the third route out of the thinker and it would
        otherwise be the one that leaks.
        """
        chat_template = self._chat_template
        tts_ids = torch.tensor(
            [[chat_template.tts_bos_token_id, chat_template.tts_eos_token_id, chat_template.tts_pad_token_id]],
            dtype=torch.long,
            device=self.device,
        )
        # ``self.embed_tokens``, not a raw table read: it is a
        # :class:`~veomni.distributed.emb_parallel.sharded_embedding.ShardedEmbedding`,
        # whose ``forward`` takes *global* ids and handles the ``emb`` extra-parallel
        # all-to-all itself (falling through to ``nn.Embedding`` when the table is
        # not split). There is no ``_embed_tokens`` on this class or its bases.
        with torch.no_grad():
            return self.embed_tokens(tts_ids)

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        tail = conversation_list[-1]
        if not self._prompt_encoded:
            # First step: the request was already templated + tokenized by the
            # inference CPU preprocessor (run before the FSM), so just embed + scatter.
            return self._encode_prompt(conversation_list)

        if tail.type == "output":
            outputs: Dict[str, Any] = {"conversation_list": conversation_list}
            hidden_states = tail.value
            if hidden_states.dim() == 2:
                hidden_states = hidden_states.unsqueeze(0)
            sampling = self._extract_sampling_kwargs(generation_kwargs, 1.0, 1.0, {})
            output_token_id = self._sample_token(hidden_states, **sampling)
            self._text_token_cache.append(output_token_id)
            input_ids = self._token_id_tensor(output_token_id)
            inputs_embeds = self.encode(input_ids)["inputs_embeds"]

            tail.value = inputs_embeds
            maybe_merge_outputs(conversation_list)

            if output_token_id in (self._chat_template.eos_token_id, self._chat_template.im_end_token_id):
                outputs[FSM_SIGNAL_KEY] = SIGNAL_TEXT_DONE
                outputs["generated"] = self._flush_text_generated(conversation_list)
            return outputs

        raise ValueError(f"Invalid conversation tail type: {tail.type}")

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._chat_template = Qwen3OmniChatTemplate(
            tokenizer, add_speech_system_prompt=self.config.add_speech_system_prompt
        )

    def _init_training_state(self) -> None:
        """Training-graph caches; called from ``__init__`` after the base build."""
        self._talker_prompt_views: Optional[list[tuple[torch.Tensor, list[PromptSegment], torch.Tensor]]] = None

    @pre_forward("encode")
    def encode_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        # Captured here, not in ``encode_post``: the base scatters embeds over the
        # text rows, and it is the token ids underneath that the talker rebuilds
        # its 3D RoPE from.
        if self.config.publish_talker_prompt:
            self._talker_prompt_views = [
                (
                    self._chat_template.pack_talker_input_ids(sample),
                    talker_prompt_segments(sample),
                    talker_supervised_mask(sample),
                )
                for sample in conversation_list or []
            ]
        return super().encode_pre(conversation_list, **kwargs)

    @post_forward("encode")
    def encode_post(self, **outputs: Any) -> Dict[str, Any]:
        result = super().encode_post(**outputs)
        views = self._talker_prompt_views
        self._talker_prompt_views = None
        if views is not None:
            # Looked up here rather than in the pre-hook: ``embed_tokens`` is its
            # own FSDP2 unit (``_no_split_modules = ["Embedding"]``), and a nested
            # unit may not run forward before its root — which is what a pre-hook
            # lookup would do. Once per batch, not per sample, because under the
            # ``emb`` parallel group each lookup is a collective and a count that
            # varies with the batch size hangs.
            tts_embeds = self.tts_embeds()
            _stash_talker_prompts(
                result["conversation_list"],
                [
                    self.talker_prompt_payload(ids, segments, supervised, tts_embeds)
                    for ids, segments, supervised in views
                ],
            )
        return result

    def _prepare_decode_inputs(
        self,
        conversation_list: Optional[list[ConversationItem]],
        ps: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode ``(hidden_states, shift_labels)``, skipping this family's labels.

        Overridden rather than inherited: the base walk skips only dummy rows, and
        this carrier also holds the assistant's speech — a talker label that never
        entered the thinker's forward and still carries a raw waveform, not hidden
        states. Walking into it would append that waveform to the scored sequence.

        Otherwise identical to the base implementation, including the SP window
        handling; see :meth:`~...text_encoder.modeling.TextEncoder._prepare_decode_inputs`.
        """
        sharded = ps is not None
        hidden_states_chunks: list[torch.Tensor] = []
        label_chunks: list[torch.Tensor] = []
        sample_starts: list[int] = []
        decode_len = 0

        for sample in conversation_list or []:
            sample_start = decode_len
            for part in sample:
                if not is_thinker_input(part):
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
                    seg_len = item_token_len(part)
                    hidden_states_chunks.append(hidden_states)
                    label_chunks.append(torch.full((seg_len,), IGNORE_INDEX, dtype=torch.long))
                    decode_len += seg_len
                else:
                    hidden_states_chunks.append(hidden_states[-1:])
                    label_chunks.append(torch.full((1,), IGNORE_INDEX, dtype=torch.long))
                    decode_len += 1
            if decode_len > sample_start:
                sample_starts.append(sample_start)

        hidden_states = torch.cat(hidden_states_chunks, dim=0)
        labels = torch.cat(label_chunks, dim=0)  # CPU

        for start in sample_starts[1:]:
            labels[start] = IGNORE_INDEX

        labels = labels[..., 1:].contiguous()
        if not sharded:
            shift_labels = F.pad(labels, (0, 1), "constant", IGNORE_INDEX)
        else:
            rows = sp_valid_in_window(decode_len, ps.sp_rank, ps.sp_size)
            local_len = sp_local_len(decode_len, ps.sp_size)
            shift_labels = F.pad(labels, (0, 1 + (local_len * ps.sp_size - decode_len)), "constant", IGNORE_INDEX)
            shard_start = ps.sp_rank * local_len
            shift_labels = shift_labels[shard_start : shard_start + rows].contiguous()
        shift_labels = shift_labels.to(device=hidden_states.device, non_blocking=True)
        return hidden_states, shift_labels


def _stash_talker_prompts(
    conversation_list: list[list[ConversationItem]],
    payloads: list[Dict[str, Any]],
) -> None:
    """Leave one payload per sample on the carrier, for the talker to find.

    On the sample's first packed row: the payload describes the whole sample, and
    the carrier has no sample-level slot, so a designated row stands in for one.
    The talker scans for the key rather than assuming which row, so this choice
    stays an implementation detail.
    """
    for sample, payload in zip(conversation_list, payloads, strict=True):
        host = next(
            (item for item in sample if is_thinker_input(item)),
            None,
        )
        if host is None:
            raise ValueError(
                "qwen3omni_text_encoder: a sample has no row in the thinker's sequence, so there is nowhere to "
                "leave the talker's prompt view."
            )
        host.meta[TALKER_PROMPT] = payload


__all__ = [
    "PromptSegment",
    "Qwen3OmniTextEncoder",
    "SIGNAL_TEXT_DONE",
    "talker_supervised_mask",
    "talker_prompt_segments",
]
