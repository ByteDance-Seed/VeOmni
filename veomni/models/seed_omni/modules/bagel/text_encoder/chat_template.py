"""BAGEL chat template for text/materialized image prompt rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase

from ....utils.conversation import _IMG_TAG_KEY, _OMNI_TOKEN_LEN, ConversationItem
from ...text_encoder.chat_template import ChatMarkers, TextEncoderChatTemplate
from ..sources import BAGEL_CONTEXT_KEY, BAGEL_PHASE_KEY, BAGEL_START_TOKEN, bagel_context
from .processing import is_bagel_vision_marker


_OMNI_TOKENIZED = "_omni_tokenized"

# Official BAGEL GEN_THINK prompt, including the trailing space on the first line.
# Inserted only when a sample already has assistant planning text and a gen image.
GEN_THINK_SYSTEM_PROMPT = (
    "You should first think about the planning process in the mind and then generate the image. \n"
    "The planning process is enclosed within <think> </think> tags, i.e. "
    "<think> planning process here </think> image here"
)

# Set on the infer_gen think start token. The text encoder stops the planning
# span early enough that commit and denoise still fit in ``max_new_tokens``.
BAGEL_DENOISE_FOLLOWS = "_bagel_denoise_follows"


@dataclass(frozen=True)
class BagelChatMarkers(ChatMarkers):
    vision_start_token: str
    vision_end_token: str


class BagelChatTemplate(TextEncoderChatTemplate):
    """BAGEL-specific template over SeedOmni conversation rows.

    The template is intentionally row-preserving: text rows are tokenized, and
    image rows are bracketed by marker text rows, but marker-image-marker packing
    remains a MoT responsibility.
    """

    chat_markers: BagelChatMarkers

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        super().__init__(tokenizer)

        bos_token = "<|im_start|>"
        eos_token = "<|im_end|>"
        vision_start_token = "<|vision_start|>"
        vision_end_token = "<|vision_end|>"

        self.bos_token_id = self._resolve_token_id_from_token(tokenizer, bos_token)
        self.eos_token_id = self._resolve_token_id_from_token(tokenizer, eos_token)
        self.vision_start_token_id = self._resolve_token_id_from_token(tokenizer, vision_start_token)
        self.vision_end_token_id = self._resolve_token_id_from_token(tokenizer, vision_end_token)

        self.chat_markers = BagelChatMarkers(
            bos_token=bos_token,
            eos_token=eos_token,
            vision_start_token=vision_start_token,
            vision_end_token=vision_end_token,
        )

    @staticmethod
    def _resolve_token_id_from_token(tokenizer: PreTrainedTokenizerBase, token: str) -> int:
        """Look up ``token`` in ``tokenizer`` and raise if it is missing or maps to ``unk_token_id``."""
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is None or token_id == getattr(tokenizer, "unk_token_id", None):
            raise ValueError(f"BAGEL tokenizer is missing required token: {token!r}.")
        return int(token_id)

    def tokenize_conversation(
        self,
        sample: list[ConversationItem],
        *,
        add_generation_prompt: bool = False,
        generation_kwargs: dict[str, Any] | None = None,
    ) -> list[ConversationItem]:
        """Apply the BAGEL chat template, wrap image rows with vision markers, and tokenize text rows."""
        parts = self.apply_chat_template(
            sample,
            inference=add_generation_prompt,
            generation_kwargs=generation_kwargs,
        )
        if add_generation_prompt:
            parts = self.apply_generation_prompt(parts, generation_kwargs=generation_kwargs)
        self.tokenize(parts)
        return self.merge_text_embeds(parts)

    def apply_chat_template(
        self,
        sample: list[ConversationItem],
        *,
        inference: bool = False,
        generation_kwargs: dict[str, Any] | None = None,
    ) -> list[ConversationItem]:
        """Wrap untokenized text items with ``<|im_start|>...<|im_end|>`` and insert image marker items.

        A sample that already has assistant text plus a ``_img_tag="gen"`` image is a
        generation CoT: the prompt is prepended and the assistant text is wrapped in
        ``<think>``. ImageNet (gen image, no assistant text) and understanding rows
        are left to the wrap below.

        An ``infer_gen`` request with ``generation_kwargs["think"]`` has no assistant
        text yet, so the same prompt is inserted here and ``apply_generation_prompt``
        opens the assistant span.
        """
        self._apply_gen_cot(sample)
        if inference and _infer_gen_think(generation_kwargs):
            self._insert_infer_gen_think(sample)

        for item in sample:
            if item.type == "text" and not is_bagel_vision_marker(item):
                if not item.meta.get(_OMNI_TOKENIZED) and not torch.is_tensor(item.value):
                    item.value = f"{self.chat_markers.bos_token}{item.value}{self.chat_markers.eos_token}"
                    item.meta["loss_mask"] = int(item.role == "assistant")

        return self._insert_prompt_context_image_markers(sample)

    def apply_generation_prompt(
        self,
        sample: list[ConversationItem],
        *,
        generation_kwargs: dict[str, Any] | None = None,
    ) -> list[ConversationItem]:
        """Append the assistant ``<|im_start|>`` start token when text will be sampled.

        Understanding inference always samples text. ``infer_gen`` samples text
        only when ``generation_kwargs["think"]`` is set; otherwise the prompt goes
        straight to image denoising.
        """
        infer_type = None if generation_kwargs is None else generation_kwargs.get("infer_type")
        if infer_type != "infer_und" and not _infer_gen_think(generation_kwargs):
            return sample
        out = list(sample)
        meta: dict[str, Any] = {"loss_mask": 0, BAGEL_PHASE_KEY: BAGEL_START_TOKEN}
        if _infer_gen_think(generation_kwargs):
            meta[BAGEL_DENOISE_FOLLOWS] = True
        out.append(
            ConversationItem(
                type="text",
                value=self.chat_markers.bos_token,
                role="assistant",
                meta=meta,
            )
        )
        return out

    def tokenize(self, parts: list[ConversationItem]) -> None:
        """Tokenize untokenized text items in place and populate ``input_ids``, ``labels``, and ``attention_mask``."""
        for item in parts:
            if item.type != "text" or item.is_dummy or item.meta.get(_OMNI_TOKENIZED):
                continue

            raw_value = item.value
            token_ids = self._token_ids_for_text_item(item)
            loss_mask = int(item.meta.pop("loss_mask", int(item.role == "assistant")))
            item.value = token_ids
            item.meta["input_ids"] = token_ids.detach()
            item.meta["attention_mask"] = torch.ones_like(token_ids, dtype=torch.long)
            item.meta["labels"] = (
                token_ids.detach().clone() if loss_mask else torch.full_like(token_ids, -100, dtype=torch.long)
            )
            item.meta[_OMNI_TOKEN_LEN] = int(token_ids.numel())
            item.meta[_OMNI_TOKENIZED] = True

            if (
                isinstance(raw_value, str)
                and raw_value in {self.chat_markers.bos_token, self.chat_markers.eos_token}
                and int(token_ids.numel()) != 1
            ):
                raise ValueError("BAGEL start/end tokens must tokenize to exactly one token.")

    @staticmethod
    def merge_text_embeds(parts: list[ConversationItem]) -> list[ConversationItem]:
        return parts

    def _token_ids_for_text_item(self, item: ConversationItem) -> torch.Tensor:
        """Convert ``item.value`` (tensor or string) into a 1-D int64 token-id tensor."""
        value = item.value
        if torch.is_tensor(value):
            token_ids = value.detach().reshape(-1).to(dtype=torch.long)
        else:
            token_ids = torch.tensor(
                self.tokenizer(str(value), add_special_tokens=False)["input_ids"],
                dtype=torch.long,
            )
        return token_ids

    def _apply_gen_cot(self, sample: list[ConversationItem]) -> None:
        """Prepend ``GEN_THINK`` and wrap assistant planning text when a gen image is present."""
        gen_at = next(
            (
                index
                for index, item in enumerate(sample)
                if item.type == "image"
                and item.role == "assistant"
                and not item.is_dummy
                and item.meta.get(_IMG_TAG_KEY) == "gen"
            ),
            None,
        )
        if gen_at is None:
            return
        cot_at = next(
            (
                index
                for index in range(gen_at - 1, -1, -1)
                if sample[index].type == "text"
                and sample[index].role == "assistant"
                and not sample[index].is_dummy
                and not is_bagel_vision_marker(sample[index])
                and isinstance(sample[index].value, str)
            ),
            None,
        )
        if cot_at is None:
            return
        caption_at = next(
            (
                index
                for index in range(cot_at - 1, -1, -1)
                if sample[index].type == "text"
                and sample[index].role == "user"
                and not sample[index].is_dummy
                and isinstance(sample[index].value, str)
                and sample[index].value != GEN_THINK_SYSTEM_PROMPT
            ),
            None,
        )
        if caption_at is None:
            return

        if not sample[caption_at].value.strip():
            return
        plan = sample[cot_at].value.strip()
        think_prefix = "<think>"
        wrapped_prefix = f"{self.chat_markers.bos_token}{think_prefix}"
        if not plan.startswith((think_prefix, wrapped_prefix)):
            sample[cot_at].value = f"<think>{plan}</think>"
        already_prompted = caption_at > 0 and sample[caption_at - 1].value in {
            GEN_THINK_SYSTEM_PROMPT,
            f"{self.chat_markers.bos_token}{GEN_THINK_SYSTEM_PROMPT}{self.chat_markers.eos_token}",
        }
        if not already_prompted:
            sample.insert(
                caption_at,
                ConversationItem(type="text", value=GEN_THINK_SYSTEM_PROMPT, role="user"),
            )

    def _insert_infer_gen_think(self, sample: list[ConversationItem]) -> None:
        """Put ``GEN_THINK`` before the user caption on a think-enabled generation request."""
        if any(
            item.type == "text" and isinstance(item.value, str) and item.value == GEN_THINK_SYSTEM_PROMPT
            for item in sample
        ):
            return
        caption_at = next(
            (
                index
                for index, item in enumerate(sample)
                if item.type == "text" and item.role == "user" and isinstance(item.value, str)
            ),
            None,
        )
        prompt = ConversationItem(type="text", value=GEN_THINK_SYSTEM_PROMPT, role="user")
        if caption_at is None:
            sample.append(prompt)
        else:
            sample.insert(caption_at, prompt)

    def _insert_prompt_context_image_markers(self, sample: list[ConversationItem]) -> list[ConversationItem]:
        """Bracket each non-dummy image item with ``<|vision_start|>`` and ``<|vision_end|>`` marker items."""
        out: list[ConversationItem] = []

        index = 0
        while index < len(sample):
            item = sample[index]

            if item.type != "image" or item.is_dummy:
                out.append(item)
                index += 1
                continue

            # Add vision marker for image items: <vision_start> + image + <vision_end>.
            # Markers carry the image's context tag so MoT can regroup the triplet.
            context = bagel_context(item)
            marker_meta = {"loss_mask": 0} if context is None else {"loss_mask": 0, BAGEL_CONTEXT_KEY: context}
            if not (out and bagel_context(out[-1]) == context and is_bagel_vision_marker(out[-1], context=context)):
                out.append(
                    ConversationItem(
                        type="text",
                        value=self.chat_markers.vision_start_token,
                        role=item.role,
                        meta=dict(marker_meta),
                    )
                )

            out.append(item)

            if (
                index + 1 < len(sample)
                and bagel_context(sample[index + 1]) == context
                and is_bagel_vision_marker(sample[index + 1], context=context)
            ):
                out.append(sample[index + 1])
                index += 2
            else:
                out.append(
                    ConversationItem(
                        type="text",
                        value=self.chat_markers.vision_end_token,
                        role=item.role,
                        meta=dict(marker_meta),
                    )
                )
                index += 1

        return out


def _infer_gen_think(generation_kwargs: dict[str, Any] | None) -> bool:
    """True when an ``infer_gen`` request asked to sample a planning span first."""
    if not generation_kwargs or generation_kwargs.get("infer_type") != "infer_gen":
        return False
    value = generation_kwargs.get("think", False)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return value is True


__all__ = [
    "GEN_THINK_SYSTEM_PROMPT",
    "BagelChatMarkers",
    "BagelChatTemplate",
]
