"""BAGEL token embedding and LM head module."""

from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import PreTrainedTokenizerBase

from veomni.distributed.parallel_state import get_parallel_state
from veomni.distributed.sequence_parallel import gather_outputs
from veomni.utils.tensor_utils import naflatten, unflatten

from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ....mixins.training_module_mixin import post_forward
from ....utils.conversation import ConversationItem, iter_desired_items, maybe_merge_outputs
from ...text_encoder.modeling import TextEncoder
from ..sources import BAGEL_FLOW_QUERY, BAGEL_PHASE_KEY
from .chat_template import BAGEL_DENOISE_FOLLOWS, BagelChatTemplate
from .configuration import BagelTextEncoderConfig
from .processing import BagelTextEncoderPreprocessor, apply_image_marker


SIGNAL_START_IMAGE_GEN = "start_image_gen"
SIGNAL_TEXT_DONE = "text_done"


def _text_token_limit(
    generation_kwargs: Optional[Dict[str, Any]],
    conversation_list: List[ConversationItem],
) -> int:
    """Return how many text tokens this request may sample.

    ``max_new_tokens`` is the shared FSM step cap. ``infer_gen`` think still has
    to commit the text and run the denoise steps inside that cap, so the
    planning span stops early by that many passes. Understanding decode uses
    the full cap.
    """
    limit = 2048
    if generation_kwargs is not None and generation_kwargs.get("max_new_tokens") is not None:
        limit = int(generation_kwargs["max_new_tokens"])
    if not any(item.meta.get(BAGEL_DENOISE_FOLLOWS) for item in conversation_list):
        return limit
    raw_steps = 50 if generation_kwargs is None else generation_kwargs.get("num_timesteps", 50)
    denoise_steps = int(raw_steps) if raw_steps is not None else 50
    # commit_text, one query/velocity pair per Euler interval, then VAE decode.
    reserve = max(denoise_steps, 0) * 2
    return max(limit - reserve, 1)


# Sentinel written by BagelTextEncoderPreprocessor onto every text item so
# encode_pre can skip tokenizer work already completed by a DataLoader worker.
_OMNI_TOKENIZED = "_omni_tokenized"


def prepare_bagel_encode_input_ids(
    conversation_list: Optional[List[List[ConversationItem]]],
    *,
    device: torch.device,
    fallback_input_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.LongTensor | None]:
    """Pack CPU-preprocessed BAGEL text token ids (training + inference)."""
    if conversation_list is None:
        raise ValueError("BagelTextEncoder.prepare_bagel_encode_input_ids requires conversation_list.")

    input_ids: List[torch.Tensor] = []
    for item in iter_desired_items(conversation_list, types=["text"]):
        if item.is_dummy:
            continue
        if not item.meta.get(_OMNI_TOKENIZED):
            raise ValueError("BAGEL text encoder expects CPU-preprocessed text items.")
        token_ids = item.meta.get("input_ids")
        input_ids.append(token_ids.reshape(-1))

    if not input_ids:
        return fallback_input_ids, None

    flat_ids, batch_shape = naflatten(input_ids)
    return flat_ids.to(device, non_blocking=True), batch_shape


def scatter_bagel_text_embeds(
    conversation_list: List[List[ConversationItem]],
    segment_embeds: List[torch.Tensor],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Write BAGEL text embeds back onto conversation text items."""
    segment_embeds_iterator = iter(segment_embeds)
    for item in iter_desired_items(conversation_list, types=["text"]):
        if item.is_dummy:
            continue
        item.value = next(segment_embeds_iterator).to(device=device, dtype=dtype)
    if next(segment_embeds_iterator, None) is not None:
        raise RuntimeError("BAGEL text segment count mismatch during embed scatter.")


class BagelTextEncoder(TextEncoder):
    """BAGEL token embedding + LM head, plus the T2I generation FSM.

    Only the T2I generation FSM (image-gen signal, marker embedding) and the
    packed-token CE hook are genuinely BAGEL-specific; the encode/decode
    plumbing comes from :class:`~...text_encoder.modeling.TextEncoder`.
    """

    config_class = BagelTextEncoderConfig
    preprocessor_class = BagelTextEncoderPreprocessor
    # ``TextEncoder`` opts in because ``wte`` is a per-token lookup. BAGEL's decode
    # side is not: ``bagel_qwen2_mot.forward_post`` scatters hidden states through a
    # two-stream packed mask rather than by walking the carrier.
    supports_sp_sharded_handoff = False

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Embed prompt text tokens or sample the next AR decode token."""
        tail = conversation_list[-1]
        batched = [conversation_list]

        if tail.type == "text":
            input_ids, batch_shape = prepare_bagel_encode_input_ids(
                batched,
                device=self.device,
                fallback_input_ids=self.dummy_inputs(kind="encode")["input_ids"],
            )
            inputs_embeds = self.encode(input_ids)["inputs_embeds"]
            scatter_bagel_text_embeds(
                batched,
                unflatten(inputs_embeds, batch_shape),
                device=self.device,
                dtype=self.dtype,
            )
            return {"conversation_list": batched[0]}

        if tail.type == "output":
            outputs: Dict[str, Any] = {"conversation_list": batched[0]}
            hidden_states = tail.value
            if not torch.is_tensor(hidden_states):
                raise TypeError("BAGEL text generate expects the tail output value to be a hidden-state tensor.")
            if hidden_states.dim() == 2:
                hidden_states = hidden_states.unsqueeze(0)
            sampling = self._extract_sampling_kwargs(generation_kwargs, 1.0, 1.0, kwargs)

            output_token_id = self._sample_token(hidden_states, **sampling)
            self._text_token_cache.append(output_token_id)

            input_ids = self._token_id_tensor(output_token_id)
            inputs_embeds = self.encode(input_ids)["inputs_embeds"]
            tail.value = inputs_embeds.to(device=self.device, dtype=self.dtype)
            tail.meta["input_ids"] = input_ids.reshape(-1).detach()
            maybe_merge_outputs(batched[0])
            # Ending the span here, including on the text cap, lets commit and
            # denoise run before the shared FSM step budget is exhausted.
            if output_token_id == self._chat_template.eos_token_id or len(self._text_token_cache) >= _text_token_limit(
                generation_kwargs, batched[0]
            ):
                outputs[FSM_SIGNAL_KEY] = SIGNAL_TEXT_DONE
                outputs["generated"] = self._flush_text_generated(batched[0])
            return outputs

        raise ValueError(f"Invalid type: {tail.type}")

    def encode_image_markers(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Bracket ``flow_query`` output items with embedded ``<|vision_start|>`` and ``<|vision_end|>`` tokens."""
        del generation_kwargs, kwargs
        marker_embeds: Optional[torch.Tensor] = None
        for item in iter_desired_items(
            [conversation_list],
            types=["output"],
            meta={BAGEL_PHASE_KEY: [BAGEL_FLOW_QUERY]},
        ):
            if item.is_dummy:
                continue

            if marker_embeds is None:
                marker_ids = torch.tensor(
                    [[self._chat_template.vision_start_token_id, self._chat_template.vision_end_token_id]],
                    dtype=torch.long,
                    device=self.device,
                )
                marker_embeds = self.encode(marker_ids)["inputs_embeds"].to(device=self.device, dtype=self.dtype)
                marker_embeds = marker_embeds.squeeze(0)
            apply_image_marker(item, marker_embeds, device=self.device, dtype=self.dtype)

        return {"conversation_list": conversation_list}

    def dummy_inputs(self, kind: str = "encode") -> Dict[str, torch.Tensor]:
        """Return minimal dummy ``encode`` or ``decode`` inputs for FSDP anchor execution."""
        if kind == "encode":
            return {"input_ids": torch.zeros(1, device=self.device, dtype=torch.long)}
        return {
            "hidden_states": torch.zeros(1, int(self.config.hidden_size), device=self.device, dtype=self.dtype),
            "labels": torch.full((1,), -100, device=self.device, dtype=torch.long),
        }

    def _anchor_dummy_decode_inputs(
        self,
        conversation_list: Optional[List[List[ConversationItem]]],
        dummy: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Tie dummy CE loss to MoT hidden states without changing its value."""
        if conversation_list is None:
            return dummy

        anchor = None
        for item in iter_desired_items(conversation_list, types=["text", "image", "output"], exclude_roles=["system"]):
            if item.is_dummy:
                continue
            value = item.value
            if not torch.is_tensor(value):
                continue
            if value.dim() == 3 and value.shape[0] == 1:
                value = value.squeeze(0)
            if value.dim() == 2 and int(value.shape[-1]) == int(self.config.hidden_size):
                anchor = value.to(device=self.device, dtype=self.dtype).sum() * 0.0
                break
        if anchor is None:
            return dummy

        return {
            "hidden_states": dummy["hidden_states"] + anchor,
            "labels": dummy["labels"],
        }

    def _prepare_encode_inputs(
        self,
        conversation_list: Optional[List[List[ConversationItem]]],
    ) -> torch.Tensor:
        """Pack non-dummy text token IDs into a flat tensor and record segment lengths."""
        if conversation_list is None:
            raise ValueError("BagelTextEncoder._prepare_encode_inputs requires conversation_list.")

        input_ids, self._encode_batch_shape = prepare_bagel_encode_input_ids(
            conversation_list,
            device=self.device,
            fallback_input_ids=self.dummy_inputs(kind="encode")["input_ids"],
        )
        return input_ids

    @post_forward("encode")
    def encode_post(self, inputs_embeds: torch.Tensor) -> Dict[str, Any]:
        """Gather SP shards if active and scatter embeds onto non-dummy BAGEL text items."""
        ps = get_parallel_state()
        conversation = self._conversation_carrier
        self._conversation_carrier = None
        batch_shape = self._encode_batch_shape
        self._encode_batch_shape = None
        if ps.sp_size > 1:
            inputs_embeds = gather_outputs(inputs_embeds, gather_dim=0, group=ps.sp_group)
            inputs_embeds = inputs_embeds.narrow(0, 0, self._sp_own_len)
            self._sp_own_len = None
        if batch_shape is None:
            return {"conversation_list": conversation}
        scatter_bagel_text_embeds(
            conversation,
            unflatten(inputs_embeds, batch_shape),
            device=self.device,
            dtype=inputs_embeds.dtype,
        )
        return {"conversation_list": conversation}

    def _prepare_decode_inputs(
        self,
        conversation_list: Optional[List[List[ConversationItem]]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Collect text hidden states and pre-shifted causal LM labels across ``conversation_list``."""
        if conversation_list is None:
            raise ValueError("BagelTextEncoder._prepare_decode_inputs requires conversation_list.")

        hidden_parts: List[torch.Tensor] = []
        shift_label_parts: List[torch.Tensor] = []
        for item in iter_desired_items(conversation_list, types=["text"]):
            if item.is_dummy:
                continue

            hidden_states = item.value
            labels = item.meta["labels"]
            if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
                hidden_states = hidden_states.squeeze(0)
            labels = labels.reshape(-1)
            if hidden_states.shape[0] != labels.shape[0]:
                raise ValueError(
                    "BAGEL text decode requires hidden-state and label lengths to match: "
                    f"got {hidden_states.shape[0]} and {labels.shape[0]}."
                )

            shift_labels = torch.full_like(labels, -100, dtype=torch.long)
            shift_labels[:-1] = labels[1:]
            hidden_parts.append(hidden_states.to(device=self.device, dtype=self.dtype))
            shift_label_parts.append(shift_labels)

        if hidden_parts:
            hidden_states = torch.cat(hidden_parts, dim=0)
            shift_labels = torch.cat(shift_label_parts, dim=0).to(device=hidden_states.device, non_blocking=True)
            if torch.any(shift_labels != -100):
                return hidden_states, shift_labels

        dummy = self._anchor_dummy_decode_inputs(conversation_list, self.dummy_inputs(kind="decode"))
        return dummy["hidden_states"], dummy["labels"]

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, tokenizer: PreTrainedTokenizerBase) -> None:
        """Bind the tokenizer and build the BAGEL chat template it implies.

        BAGEL's template knows the image-marker tokens the base template does
        not, so this family must not inherit the default setter. Build and
        validate the template before updating either field so a rejected
        tokenizer leaves existing state intact.
        """
        chat_template = BagelChatTemplate(tokenizer)
        self._tokenizer = tokenizer
        self._chat_template = chat_template


__all__ = [
    "BagelTextEncoder",
    "BagelTextEncoderConfig",
    "SIGNAL_START_IMAGE_GEN",
    "SIGNAL_TEXT_DONE",
    "prepare_bagel_encode_input_ids",
    "scatter_bagel_text_embeds",
]
