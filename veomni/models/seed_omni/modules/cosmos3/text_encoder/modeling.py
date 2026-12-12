"""Cosmos3 prompt encoder: the reasoner tower's ``embed_tokens`` (+ its unused ``lm_head``).

Every reasoner *block* runs inside the joint two-pass attention and therefore
lives in ``cosmos3_mot``; the word embedding is all that stays here, which is
exactly what the shared :class:`TextEncoder` is. ``lm_head`` is kept so the
module round-trips the released checkpoint, and is never trained: there is no
autoregressive loss.

Inference embeds the prompt once (``encode_prompt``) and does not sample text.
The negative prompt is embedded in the same call and handed to the flow connector
through the FSM context; it is not a second row of the conversation, because the
MoT still expects one prompt per sample.
"""

from typing import Any, List

import torch

from ....utils.conversation import ConversationItem
from ...text_encoder.modeling import TextEncoder
from .chat_template import Cosmos3ChatTemplate
from .configuration import Cosmos3TextEncoderConfig
from .processing import Cosmos3TextEncoderPreprocessor


class Cosmos3TextEncoder(TextEncoder):
    config_class = Cosmos3TextEncoderConfig
    preprocessor_class = Cosmos3TextEncoderPreprocessor

    def freeze_model(self) -> None:
        self.embed_tokens.requires_grad_(self.config.train_joint_reasoner)
        if self.lm_head is not None:
            self.lm_head.requires_grad_(False)

    @torch.no_grad()
    def encode_prompt(
        self,
        conversation_list: list[Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Embed the one T2V prompt and the CFG negative prompt.

        The positive row is whatever the inference preprocessor left: a string, or
        the token ids from the chat template. The negative prompt is not a
        conversation row; it arrives in ``generation_kwargs`` and is tokenized
        with the same template.
        """
        del kwargs
        if not conversation_list:
            raise ValueError("cosmos3_text_encoder.encode_prompt requires a conversation_list.")
        samples = _conversation_samples(conversation_list)
        if len(samples) != 1:
            raise ValueError(f"Cosmos3 T2V inference encodes one sample, got {len(samples)}.")
        prompts = [item for item in samples[0] if item.type == "text" and not item.is_dummy]
        if len(prompts) != 1:
            raise ValueError(f"Cosmos3 T2V inference expects one text prompt, got {len(prompts)}.")
        prompt = prompts[0]
        if isinstance(prompt.value, str):
            prompt.value = self._embed_text(prompt.value)
        elif torch.is_tensor(prompt.value) and not prompt.value.is_floating_point():
            prompt.value = self._embed_ids(prompt.value)
        elif not (torch.is_tensor(prompt.value) and prompt.value.is_floating_point()):
            raise TypeError(
                f"Cosmos3 prompt value must be text, token ids, or embeddings, got {type(prompt.value).__name__}."
            )
        negative = ""
        if generation_kwargs is not None and generation_kwargs.get("negative_prompt") is not None:
            negative = str(generation_kwargs["negative_prompt"])
        return {"conversation_list": conversation_list, "negative_hidden": self._embed_text(negative)}

    def _embed_text(self, text: str) -> torch.Tensor:
        tokenized = self._prompt_template().tokenize_conversation(
            [ConversationItem(type="text", value=text, role="user")],
            add_generation_prompt=True,
        )
        return self._embed_ids(tokenized[0].value)

    def _embed_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        input_ids = input_ids.to(device=self.embed_tokens.weight.device)
        embeds = self.encode(input_ids)["inputs_embeds"]
        if embeds.dim() != 2:
            raise ValueError(f"Cosmos3 prompt embeddings must be (tokens, hidden), got {tuple(embeds.shape)}.")
        return embeds

    def _prompt_template(self) -> Cosmos3ChatTemplate:
        template = self._chat_template
        if isinstance(template, Cosmos3ChatTemplate):
            return template
        if self._tokenizer is None:
            raise ValueError(
                "cosmos3_text_encoder.encode_prompt needs the checkpoint tokenizer. "
                "Bind it with the module preprocessor before generate."
            )
        template = Cosmos3ChatTemplate(
            self._tokenizer,
            generation_marker_ids=self.config.generation_marker_ids,
            max_sequence_length=self.config.max_sequence_length,
        )
        self._chat_template = template
        return template

    def estimate_flops(self, seqlens: List[int]) -> float:
        # The base counts the lm_head projection; Cosmos3 only looks embeddings up.
        del seqlens
        return 0.0

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._chat_template = Cosmos3ChatTemplate(
            tokenizer,
            generation_marker_ids=self.config.generation_marker_ids,
            max_sequence_length=self.config.max_sequence_length,
        )


def _conversation_samples(conversation_list: list[Any]) -> list[list[ConversationItem]]:
    """Inference passes one flat conversation; training passes a batch of them."""
    if isinstance(conversation_list[0], ConversationItem):
        return [list(conversation_list)]
    return conversation_list


__all__ = ["Cosmos3TextEncoder"]
