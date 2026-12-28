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


import json
import math
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Union

import torch
import torch.nn.functional as F

from veomni.utils import logging

from ..utils.constants import IGNORE_INDEX, IMAGE_INPUT_INDEX, TYPE2INDEX
from ..utils.registry import Registry


if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer, ProcessorMixin


logger = logging.get_logger(__name__)

ROLE_SUPPORTED = ["system", "user", "assistant", "tool"]
CHAT_TEMPLATE_REGISTRY = Registry("ChatTemplate")


def add_mtp_labels(feature: Dict[str, torch.Tensor | List[int]], num_depths: int) -> None:
    """Add future-token labels to one un-packed sample when MTP is enabled."""
    if num_depths <= 0:
        return
    labels = feature["labels"]
    if not isinstance(labels, torch.Tensor):
        labels = torch.tensor(labels)
    feature["mtp_labels"] = torch.stack(
        [F.pad(labels, (0, depth + 2), value=IGNORE_INDEX)[..., depth + 2 :] for depth in range(num_depths)],
        dim=-2,
    )


def _get_mtp_num_hidden_layers(tokenizer_or_processor) -> int:
    tokenizer = getattr(tokenizer_or_processor, "tokenizer", tokenizer_or_processor)
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if not name_or_path:
        name_or_path = getattr(tokenizer, "init_kwargs", {}).get("name_or_path")
    if not name_or_path:
        return 0
    config_path = Path(name_or_path) / "config.json"
    try:
        with config_path.open() as config_file:
            config = json.load(config_file)
    except (OSError, json.JSONDecodeError):
        return 0
    text_config = config.get("text_config", config)
    return int(text_config.get("mtp_num_hidden_layers", 0) or 0)


def build_chat_template(
    template_name: str,
    tokenizer_or_processor: Union["PreTrainedTokenizer", "ProcessorMixin"],
    **kwargs,
) -> "ChatTemplate":
    """Builds any registered template, text-only or multimodal.

    Multimodal templates need the processor, which carries both the tokenizer and
    the grid parameters they use. Text-only templates accept either and encode
    through the tokenizer, so callers can pass the processor whenever one loaded.

    ``kwargs`` reach the template constructor. No template currently declares
    one, so an unrecognised option raises there instead of being silently
    dropped.
    """
    return CHAT_TEMPLATE_REGISTRY[template_name](tokenizer_or_processor, **kwargs)


class ChatTemplate(ABC):
    """
    Abstract class for chat template.
    """

    supports_loss_weights = False

    def __init__(self, tokenizer_or_processor: Union["PreTrainedTokenizer", "ProcessorMixin"]) -> None:
        self.tokenizer = getattr(tokenizer_or_processor, "tokenizer", tokenizer_or_processor)

    @abstractmethod
    def encode_messages(self, messages: Sequence[Dict[str, str]], max_seq_len: int = 8192) -> Dict[str, List[int]]:
        """
        Encodes messages to a dictionary of input_ids, attention_mask, and labels.
        """
        ...

    def get_jinja_template(self) -> str:
        """This template's layout expressed as jinja, for whoever wants to serialise it.

        Optional, and read by nothing in the training or export path: training
        lays out tokens through :meth:`encode_messages`, and an export keeps the
        jinja the checkpoint shipped with rather than substituting a job's
        formatting choice. A layout that jinja cannot express — image
        placeholders sized from the processor's grid parameters — says so by
        leaving this alone.
        """
        return ""


@CHAT_TEMPLATE_REGISTRY.register("default")
class DefaultTemplate(ChatTemplate):
    def encode_messages(self, messages: Sequence[Dict[str, str]], max_seq_len: int = 8192) -> Dict[str, List[int]]:
        input_ids, attention_mask, labels = [], [], []
        for message in messages:
            content_str = message["role"].title() + ": " + message["content"].strip() + self.tokenizer.eos_token + "\n"
            content_ids = self.tokenizer.encode(content_str, add_special_tokens=False)
            input_ids += content_ids
            attention_mask += [1] * len(content_ids)
            if message["loss_mask"] == 1:
                labels += content_ids
            else:
                labels += [IGNORE_INDEX] * len(content_ids)

        model_inputs = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
        model_inputs = {k: v[-max_seq_len:] for k, v in model_inputs.items()}
        return model_inputs

    def get_jinja_template(self) -> str:
        return (
            "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}"
            "{% for message in messages %}"
            "{{ message['role'].title() + ': ' + message['content'] | trim + eos_token + '\n' }}"
            "{% endfor %}"
            "{% if add_generation_prompt %}{{ 'Assistant: ' }}{% endif %}"
        )


@CHAT_TEMPLATE_REGISTRY.register("tokenizer")
class TokenizerTemplate(ChatTemplate):
    """Use a prefix-stable native chat template with assistant-only labels."""

    def _update_prefix_labels(self, previous_ids: List[int], current_ids: List[int], labels: List[int]) -> None:
        """Validate that adding a message preserved the previously rendered prefix."""
        previous_length = len(previous_ids)
        if current_ids[:previous_length] != previous_ids:
            raise ValueError(
                "The tokenizer chat template structurally rewrote an earlier conversation prefix; "
                "the generic tokenizer template requires prefix-stable rendering."
            )

    def encode_messages(self, messages: Sequence[Dict[str, str]], max_seq_len: int = 8192) -> Dict[str, List[int]]:
        input_ids: List[int] = []
        labels: List[int] = []
        previous_length = 0

        for end, message in enumerate(messages, start=1):
            encoded = self.tokenizer.apply_chat_template(
                messages[:end],
                tokenize=True,
                add_generation_prompt=False,
                return_dict=True,
            )
            current_ids = encoded["input_ids"]
            current_length = len(current_ids)
            if current_length < previous_length:
                raise ValueError(
                    "The tokenizer chat template shortened the conversation after adding a message; "
                    "assistant-only loss masking requires monotonic message boundaries."
                )

            self._update_prefix_labels(input_ids, current_ids, labels)

            loss_mask = message.get("loss_mask", 1 if message["role"] == "assistant" else 0)
            new_ids = current_ids[previous_length:]
            labels.extend(new_ids if loss_mask == 1 else [IGNORE_INDEX] * len(new_ids))
            input_ids = current_ids
            previous_length = current_length

        input_ids = input_ids[-max_seq_len:]
        labels = labels[-max_seq_len:]
        model_inputs = {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}
        return model_inputs

    def get_jinja_template(self) -> str:
        if not self.tokenizer.chat_template:
            raise ValueError("The tokenizer does not define a native chat template.")
        return self.tokenizer.chat_template


@CHAT_TEMPLATE_REGISTRY.register("qwen4")
class Qwen4Template(ChatTemplate):
    """Use the checkpoint's Python encoder for Qwen4 SFT supervision."""

    def __init__(self, tokenizer_or_processor):
        from importlib import import_module

        super().__init__(tokenizer_or_processor)
        tokenizer_module = import_module(type(self.tokenizer).__module__)
        encoder_class = getattr(tokenizer_module, "Qwen4ChatEncoder", None)
        if encoder_class is None:
            raise ValueError("The qwen4 chat template requires the official Qwen4 tokenizer.")
        self.encoder = encoder_class(self.tokenizer)

    @staticmethod
    def _split_image_markers(content):
        for part in content:
            text = part.get("text") if isinstance(part, dict) and part.get("type") == "text" else part
            if not isinstance(text, str) or "<image>" not in text:
                yield part
                continue
            for index, segment in enumerate(text.split("<image>")):
                if index:
                    yield {"type": "image"}
                if segment:
                    yield {"type": "text", "text": segment}

    def encode_messages(
        self,
        messages: Sequence[Dict[str, Any]],
        max_seq_len: int = 8192,
        *,
        image_token_counts: Sequence[int] = (),
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool = True,
    ) -> Dict[str, List[int]]:
        supported_parts = {"text", "image", "image_url"} if image_token_counts else {"text"}
        normalized_messages = []
        for message in messages:
            content = message.get("content")
            if message["role"] == "user":
                if isinstance(content, str) and "<image>" in content:
                    content = [content]
                if isinstance(content, list):
                    content = list(self._split_image_markers(content))
                    message = {**message, "content": content}
            if isinstance(content, list) and any(
                not isinstance(part, str) and (not isinstance(part, dict) or part.get("type") not in supported_parts)
                for part in content
            ):
                raise ValueError("The qwen4 SFT template supports text and image parts with matching images.")
            normalized_messages.append(message)

        input_ids, labels = self.encoder.render_tokens_and_labels(
            normalized_messages,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
        )
        if image_token_counts:
            input_ids, labels = self._expand_image_tokens(input_ids, labels, image_token_counts)
            if len(input_ids) > max_seq_len:
                raise ValueError(
                    f"Qwen4 image conversation has {len(input_ids)} tokens after image expansion, "
                    f"exceeding max_seq_len={max_seq_len}. Use a smaller image or a shorter conversation."
                )
        elif len(input_ids) > max_seq_len:
            input_ids = input_ids[-max_seq_len:]
            labels = labels[-max_seq_len:]
            # The first retained token has no preceding logit after left truncation.
            labels[0] = IGNORE_INDEX
        return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}

    def _expand_image_tokens(self, input_ids, labels, image_token_counts):
        image_pad_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        placeholder_count = input_ids.count(image_pad_id)
        if placeholder_count != len(image_token_counts):
            raise ValueError(
                f"Found {placeholder_count} Qwen4 image placeholders for {len(image_token_counts)} images."
            )

        counts = iter(image_token_counts)
        expanded_ids, expanded_labels = [], []
        for token_id, label in zip(input_ids, labels, strict=True):
            if token_id == image_pad_id:
                count = next(counts)
                expanded_ids.extend([IMAGE_INPUT_INDEX] * count)
                expanded_labels.extend([IGNORE_INDEX] * count)
            else:
                expanded_ids.append(token_id)
                expanded_labels.append(label)
        return expanded_ids, expanded_labels


@CHAT_TEMPLATE_REGISTRY.register("gpt_oss")
class GptOssTokenizerTemplate(TokenizerTemplate):
    """GPT-OSS native template with its terminal assistant-token rewrite."""

    def __init__(self, tokenizer_or_processor: Union["PreTrainedTokenizer", "ProcessorMixin"]) -> None:
        super().__init__(tokenizer_or_processor)
        tokenizer = self.tokenizer
        self.return_token_id = tokenizer.convert_tokens_to_ids("<|return|>")
        self.end_token_id = tokenizer.convert_tokens_to_ids("<|end|>")
        if self.return_token_id == tokenizer.unk_token_id or self.end_token_id == tokenizer.unk_token_id:
            raise ValueError("The GPT-OSS chat template requires <|return|> and <|end|> tokenizer tokens.")

    def _update_prefix_labels(self, previous_ids: List[int], current_ids: List[int], labels: List[int]) -> None:
        previous_length = len(previous_ids)
        rewritten_positions = [index for index in range(previous_length) if previous_ids[index] != current_ids[index]]
        if not rewritten_positions:
            return

        is_terminal_rewrite = (
            rewritten_positions == [previous_length - 1]
            and len(current_ids) > previous_length
            and previous_ids[-1] == self.return_token_id
            and current_ids[previous_length - 1] == self.end_token_id
            and self.return_token_id not in current_ids[previous_length:]
        )
        if not is_terminal_rewrite:
            raise ValueError(
                "The GPT-OSS tokenizer chat template structurally rewrote an earlier conversation prefix; "
                "only the terminal <|return|>-to-<|end|> substitution is supported."
            )

        if labels[-1] != IGNORE_INDEX:
            labels[-1] = self.end_token_id


@CHAT_TEMPLATE_REGISTRY.register("llama2")
class Llama2Template(ChatTemplate):
    def encode_messages(self, messages: Sequence[Dict[str, str]], max_seq_len: int = 8192) -> Dict[str, List[int]]:
        input_ids, attention_mask, labels = [], [], []
        for message in messages:
            if message["role"] == "system":
                content_str = "<<SYS>>\n" + message["content"].strip() + "\n<</SYS>>\n\n"
            elif message["role"] == "user":
                content_str = self.tokenizer.bos_token + "[INST] " + message["content"].strip() + " [/INST]"
            elif message["role"] == "assistant":
                content_str = " " + message["content"].strip() + " " + self.tokenizer.eos_token
            elif message["role"] == "tool":
                content_str = self.tokenizer.bos_token + "[TOOL] " + message["content"].strip() + " [/TOOL]"
            else:
                raise ValueError(
                    f"Unknown role {message['role']}, should be one of {{system, user, assistant, tool}}."
                )

            content_ids = self.tokenizer.encode(content_str, add_special_tokens=False)
            input_ids += content_ids
            attention_mask += [1] * len(content_ids)
            if message["loss_mask"] == 1:
                labels += content_ids
            else:
                labels += [IGNORE_INDEX] * len(content_ids)

        model_inputs = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
        model_inputs = {k: v[-max_seq_len:] for k, v in model_inputs.items()}
        return model_inputs

    def get_jinja_template(self) -> str:
        return (
            "{% if messages[0]['role'] == 'system' %}"
            "{{ '<<SYS>>\n' + messages[0]['content'] | trim + '\n<</SYS>>\n\n' }}"
            "{% set loop_messages = messages[1:] %}"
            "{% else %}"
            "{% set loop_messages = messages %}"
            "{% endif %}"
            "{% for message in loop_messages %}"
            "{% set content = message['content'] %}"
            "{% if message['role'] == 'user' %}"
            "{{ bos_token + '[INST] ' + content | trim + ' [/INST]' }}"
            "{% elif message['role'] == 'tool' %}"
            "{{ bos_token + '[TOOL] ' + content | trim + ' [/TOOL]' }}"
            "{% elif message['role'] == 'assistant' %}"
            "{{ ' ' + content | trim + ' ' + eos_token }}"
            "{% endif %}"
            "{% endfor %}"
        )


@CHAT_TEMPLATE_REGISTRY.register("chatml")
class ChatmlTemplate(ChatTemplate):
    supports_loss_weights = True
    dpo_unpadded_output_contract = True
    dpo_unpadded_output_contract_id = "veomni.chatml.v1"

    def encode_messages(self, messages: Sequence[Dict[str, str]], max_seq_len: int = 8192) -> Dict[str, List[int]]:
        """Tokenize ChatML turns and retain optional per-token supervision weights."""
        input_ids, attention_mask, labels = [], [], []

        def message_mask(message):
            default = int(message["role"] == "assistant")
            mask = message.get("loss_mask", default)
            if mask is None:
                return default if message.get("loss_weight") is not None else 0
            return mask

        has_weights = any(
            message_mask(message) == 1 and message.get("loss_weight") not in (None, 0, 1) for message in messages
        )
        loss_weights = []
        for message in messages:
            content_str = "<|im_start|>" + message["role"] + "\n" + message["content"].strip() + "<|im_end|>\n"
            content_ids = self.tokenizer.encode(content_str, add_special_tokens=False)
            input_ids += content_ids
            attention_mask += [1] * len(content_ids)

            loss_mask = message_mask(message)
            if loss_mask not in (0, 1):
                raise ValueError("loss_mask must be binary; use loss_weight for fractional weights")
            token_weight = message.get("loss_weight")
            token_weight = float(loss_mask) if token_weight is None else float(token_weight)
            if (
                not math.isfinite(token_weight)
                or token_weight < 0
                or token_weight > 1.0
                or (0 < token_weight < torch.finfo(torch.float32).tiny)
            ):
                raise ValueError("loss_weight must be in [0, 1] and any positive weight must be normal float32")
            if loss_mask == 0:
                token_weight = 0.0
            if loss_mask == 1 and token_weight > 0:
                labels += content_ids
            else:
                labels += [IGNORE_INDEX] * len(content_ids)
            if has_weights:
                loss_weights.extend([token_weight] * len(content_ids))

        model_inputs = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
        if has_weights:
            model_inputs["loss_weights"] = loss_weights
        model_inputs = {k: v[-max_seq_len:] for k, v in model_inputs.items()}
        if "loss_weights" in model_inputs and not any(
            label != IGNORE_INDEX and 0 < weight < 1
            for label, weight in zip(model_inputs["labels"][1:], model_inputs["loss_weights"][1:])
        ):
            del model_inputs["loss_weights"]
        return model_inputs

    def get_jinja_template(self) -> str:
        return (
            "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}"
            "{% for message in messages %}"
            "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] | trim + '<|im_end|>\n' }}"
            "{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
        )


class MTPLabelMixin:
    def __init__(self, tokenizer_or_processor):
        super().__init__(tokenizer_or_processor)
        self.mtp_num_hidden_layers = _get_mtp_num_hidden_layers(tokenizer_or_processor)

    def encode_messages(self, *args, **kwargs):
        feature = super().encode_messages(*args, **kwargs)
        add_mtp_labels(feature, self.mtp_num_hidden_layers)
        return feature


@CHAT_TEMPLATE_REGISTRY.register("qwen3_5")
class Qwen3_5ChatTemplate(MTPLabelMixin, ChatmlTemplate):
    pass


class MultimodalChatTemplate(ChatTemplate):
    """Base for templates whose messages carry non-text content.

    ``encode_messages`` takes a different contract from the text-only base: it
    receives the per-modality token counts the processor derived from the actual
    pixels, because only then can the template expand a placeholder into the
    right number of pad tokens. Selecting one of these by name from a text-only
    trainer therefore fails at encode time, not at build time.

    Built from the processor rather than the tokenizer, since laying those
    placeholders out also needs the grid parameters the processor used.
    """

    def __init__(self, processor: "ProcessorMixin") -> None:
        super().__init__(processor.tokenizer)
        self.processor = processor

    @abstractmethod
    def encode_messages(
        self, messages: Sequence[Dict[str, str]], num_tokens: Dict[str, List[int]] = None, **kwargs
    ) -> Dict[str, List[int]]:
        """
        Encodes messages to a dictionary of input_ids, attention_mask, labels, and mm with mm_seqlens.
        """


class Qwen2VLTemplate(MultimodalChatTemplate):
    def __init__(self, processor: "ProcessorMixin") -> None:
        super().__init__(processor)
        self.image_pad = "<|image_pad|>"
        self.video_pad = "<|video_pad|>"
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(self.image_pad)
        self.video_token_id = self.tokenizer.convert_tokens_to_ids(self.video_pad)
        # A tokenizer that never learned a pad answers with its unk id, and
        # _tokenize_and_remap would then rewrite every unk in the batch into a
        # modality sentinel, marking positions that carry no pixels. A tokenizer
        # with no unk id answers None instead, which the remap leaves alone.
        unk_token_id = getattr(self.tokenizer, "unk_token_id", None)
        missing_pads = [
            pad
            for pad, token_id in ((self.image_pad, self.image_token_id), (self.video_pad, self.video_token_id))
            if unk_token_id is not None and token_id == unk_token_id
        ]
        if missing_pads:
            raise ValueError(f"The Qwen-VL chat template requires the {' and '.join(missing_pads)} tokenizer tokens.")

        logger.info_rank0("Qwen2VLTemplate will not truncate sequence when longer than [max_seq_lens].")

    def image_pattern(self, token_num):
        return "<|vision_start|>" + self.image_pad * token_num + "<|vision_end|>"

    def video_pattern(self, token_num):
        return "<|vision_start|>" + self.video_pad * token_num + "<|vision_end|>"

    @staticmethod
    def _next_token_num(token_nums, modality: str) -> int:
        """Pull the next per-item token count, naming the modality when short.

        A bare ``StopIteration`` here surfaces inside a dataloader worker with no
        indication of which modality ran out of counts.
        """
        try:
            return next(token_nums)
        except StopIteration as e:
            raise ValueError(f"{modality.capitalize()} token number is missing for a {modality} input.") from e

    def _tokenize_and_remap(self, messages: List[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        """Tokenize rendered messages and remap modality pads to TYPE2INDEX.

        Shared by every Qwen-VL variant: the subclasses differ only in how they
        render ``messages`` (system prompt, video timestamps), not in how the
        rendered text becomes ids. Keeping one copy means a change to the
        modality contract cannot land in one variant and miss the other.
        """
        input_ids, attention_mask, labels = [], [], []
        has_weights = any(
            message["loss_mask"] == 1 and message.get("loss_weight") not in (None, 0, 1) for message in messages
        )
        loss_weights = []
        for message in messages:
            content_str = message["content"].strip()
            loss_mask = message["loss_mask"]
            token_weight = message.get("loss_weight")
            token_weight = float(loss_mask) if token_weight is None else float(token_weight)
            if (
                loss_mask not in (0, 1)
                or not math.isfinite(token_weight)
                or not 0 <= token_weight <= 1
                or (0 < token_weight < torch.finfo(torch.float32).tiny)
            ):
                raise ValueError("loss_weight must be in [0, 1] and any positive weight must be normal float32")
            if loss_mask == 0:
                token_weight = 0.0
            message_ids = self.tokenizer.encode("<|im_start|>" + message["role"] + "\n", add_special_tokens=False)
            # The "<|im_start|>{role}\n" header is a fixed prompt prefix, never a training target.
            prefix_len = len(message_ids)

            if content_str:
                end_ids = self.tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
                content_ids = self.tokenizer.encode(content_str, add_special_tokens=False)
                message_ids += content_ids + end_ids

            input_ids += message_ids
            attention_mask += [1] * len(message_ids)
            if loss_mask == 1 and token_weight > 0:
                labels += [IGNORE_INDEX] * prefix_len + message_ids[prefix_len:]
            else:
                labels += [IGNORE_INDEX] * len(message_ids)
            if has_weights:
                loss_weights += [0.0] * prefix_len + [token_weight] * (len(message_ids) - prefix_len)

        tokenized_example = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
        tokenized_example = {k: torch.tensor(v) for k, v in tokenized_example.items()}
        if has_weights and any(
            label != IGNORE_INDEX and 0 < weight < 1 for label, weight in zip(labels[1:], loss_weights[1:])
        ):
            tokenized_example["loss_weights"] = torch.tensor(loss_weights, dtype=torch.float32)

        # Replace the Qwen image/video pad ids with VeOmni's modality sentinels,
        # which is what process_sample_qwen_vl turns into image_mask / video_mask.
        image_mask = tokenized_example["input_ids"] == self.image_token_id
        tokenized_example["input_ids"][image_mask] = TYPE2INDEX["input"]["image"]

        video_mask = tokenized_example["input_ids"] == self.video_token_id
        tokenized_example["input_ids"][video_mask] = TYPE2INDEX["input"]["video"]

        return tokenized_example

    @abstractmethod
    def encode_messages(self, messages: Sequence[Dict[str, str]], **kwargs) -> Dict[str, List[int]]:
        pass


@CHAT_TEMPLATE_REGISTRY.register("qwen2vl")
class Qwen2VLChatTemplate(Qwen2VLTemplate):
    system_prompt = "You are a helpful assistant."

    def _get_system_message(self):
        system_message = {
            "role": "system",
            "content": self.system_prompt,
            "loss_mask": 0,
        }
        return system_message

    def encode_messages(
        self, conversations: Sequence[Dict[str, str]], num_tokens: Dict[str, List[int]] = None, **kwargs
    ) -> Dict[str, List[int]]:
        """Render Qwen2-VL media placeholders and preserve turn supervision."""
        if num_tokens is None:
            num_tokens = defaultdict(list)
        sys_msg = self._get_system_message()
        messages = [] if sys_msg is None else [sys_msg]
        # Read, not popped: the per-modality counts belong to the caller, and the
        # local iterators already give the one-shot consumption this needs.
        image_token_num_list = iter(num_tokens.get("image", []))
        video_token_num_list = iter(num_tokens.get("video", []))
        for message in conversations:
            role = message[0]
            content = ""
            supervision = {}
            for value in message[1:]:
                if value[0] in ("loss_mask", "loss_weight"):
                    if value[0] in supervision:
                        raise ValueError(f"Duplicate supervision metadata: {value[0]}")
                    supervision[value[0]] = value[1]
                elif value[0] == "text":
                    content += value[1]
                elif value[0] == "image":
                    content += self.image_pattern(self._next_token_num(image_token_num_list, "image"))
                elif value[0] == "video":
                    content += self.video_pattern(self._next_token_num(video_token_num_list, "video"))
                else:
                    raise ValueError(f"Unknown value type: {value[0]}")
            messages.append(
                {
                    "role": role,
                    "content": content,
                    "loss_mask": supervision.get("loss_mask", 1 if role == "assistant" else 0),
                    **({"loss_weight": supervision["loss_weight"]} if "loss_weight" in supervision else {}),
                }
            )

        return self._tokenize_and_remap(messages)


# Qwen2.5-VL shares Qwen2-VL's template; the decorator form takes one name per class.
CHAT_TEMPLATE_REGISTRY.register("qwen2_5vl", Qwen2VLChatTemplate)


class _Glm5NextNativeEncodeMixin:
    """Shared GLM native jinja encode + assistant-only labels (text and VLM)."""

    _ROLE_MARKERS = ("<|system|>", "<|user|>", "<|assistant|>")
    _PREFIX_TOKENS = ("[gMASK]", "<sop>")
    _THINK_TOKENS = ("<think>", "</think>")
    _template_name = "glm5_next"

    def _require_glm_native_tokens(self, required: Sequence[str]) -> None:
        unk_token_id = getattr(self.tokenizer, "unk_token_id", None)
        missing = []
        for token in required:
            token_id = self.tokenizer.convert_tokens_to_ids(token)
            if token_id is None or (unk_token_id is not None and token_id == unk_token_id):
                missing.append(token)
        if missing:
            raise ValueError(
                f"The {self._template_name} chat template requires the {' and '.join(missing)} tokenizer tokens."
            )
        if getattr(self.tokenizer, "eos_token_id", None) is None:
            raise ValueError(
                f"The {self._template_name} chat template requires tokenizer.eos_token_id for supervised stop tokens."
            )

    def _require_apply_chat_template(self, apply_owner: Any) -> None:
        if (
            getattr(apply_owner, "apply_chat_template", None) is None
            and getattr(self.tokenizer, "apply_chat_template", None) is None
        ):
            raise ValueError(
                f"The {self._template_name} chat template requires apply_chat_template "
                "(checkpoint native jinja) on the processor or tokenizer."
            )
        self._apply_owner = apply_owner

    def _apply_chat_template(self, messages: List[Dict[str, str]], *, add_generation_prompt: bool) -> str:
        apply = getattr(self._apply_owner, "apply_chat_template", None)
        if apply is None:
            apply = self.tokenizer.apply_chat_template
        return apply(messages, tokenize=False, add_generation_prompt=add_generation_prompt)

    def _render_and_tokenize(self, messages: List[Dict[str, str]], *, add_generation_prompt: bool) -> List[int]:
        rendered = self._apply_chat_template(messages, add_generation_prompt=add_generation_prompt)
        return self.tokenizer.encode(rendered, add_special_tokens=False)

    @staticmethod
    def _require_prefix(prefix: List[int], sequence: List[int], context: str) -> None:
        if sequence[: len(prefix)] != prefix:
            raise ValueError(
                f"The glm5_next native chat template rewrote the {context}; "
                "assistant-only loss masking requires prefix-stable rendering."
            )

    def _tokenize_and_label(self, messages: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Render turn by turn with native jinja; supervise by ``loss_mask`` (+ final eos).

        Default policy matches other VeOmni templates: assistant turns are
        supervised (``loss_mask=1``), other roles are ignored. An explicit
        ``loss_mask`` on a message overrides that default, including masking the
        final supervised EOS when the last assistant turn is ``loss_mask=0``.
        """
        if messages and messages[0]["role"] == "assistant":
            raise ValueError("glm5_next conversations must not start with an assistant message.")

        # Jinja only needs role/content; keep loss_mask off the render path.
        render_messages = [{"role": message["role"], "content": message["content"]} for message in messages]
        input_ids: List[int] = []
        labels: List[int] = []
        eos_id = int(self.tokenizer.eos_token_id)

        for end, message in enumerate(messages, start=1):
            loss_mask = message.get("loss_mask", 1 if message["role"] == "assistant" else 0)
            if message["role"] == "assistant":
                prefix = self._render_and_tokenize(render_messages[: end - 1], add_generation_prompt=True)
                self._require_prefix(input_ids, prefix, "rendered conversation history")
                current_ids = self._render_and_tokenize(render_messages[:end], add_generation_prompt=False)
                self._require_prefix(prefix, current_ids, "assistant generation prefix")
                boundary = len(prefix)
                new_tokens = current_ids[boundary:]
                if loss_mask == 1:
                    labels.extend([IGNORE_INDEX] * (boundary - len(input_ids)) + new_tokens)
                else:
                    labels.extend([IGNORE_INDEX] * (len(current_ids) - len(input_ids)))
                input_ids = current_ids
                # Only the last turn gets an explicit stop: mid-conversation native
                # histories continue with <|user|> / <|observation|>, not <|endoftext|>.
                if end == len(messages):
                    input_ids = input_ids + [eos_id]
                    labels = labels + ([eos_id] if loss_mask == 1 else [IGNORE_INDEX])
            else:
                current_ids = self._render_and_tokenize(render_messages[:end], add_generation_prompt=False)
                self._require_prefix(input_ids, current_ids, "rendered conversation history")
                new_tokens = current_ids[len(input_ids) :]
                labels.extend(new_tokens if loss_mask == 1 else [IGNORE_INDEX] * len(new_tokens))
                input_ids = current_ids

        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
            "labels": torch.tensor(labels),
        }


@CHAT_TEMPLATE_REGISTRY.register("glm5_next_text")
class Glm5NextTextChatTemplate(_Glm5NextNativeEncodeMixin, ChatTemplate):
    """Text-only GLM-5.3-Flash native chat template (``[gMASK]<sop>``, ``<think>``).

    Use this for text SFT instead of ``chatml``: ChatML's ``<|im_start|>`` markers
    do not match the released GLM tokenizer / inference jinja. Labels default to
    assistant-only + final-eos (same as multimodal ``glm5_next``); an explicit
    per-message ``loss_mask`` overrides that default.
    """

    _template_name = "glm5_next_text"

    def __init__(self, tokenizer_or_processor: Union["PreTrainedTokenizer", "ProcessorMixin"]) -> None:
        super().__init__(tokenizer_or_processor)
        required = self._ROLE_MARKERS + self._PREFIX_TOKENS + self._THINK_TOKENS
        self._require_glm_native_tokens(required)
        self._require_apply_chat_template(tokenizer_or_processor)

    def encode_messages(self, messages: Sequence[Dict[str, str]], max_seq_len: int = 8192) -> Dict[str, List[int]]:
        normalized = []
        for message in messages:
            item: Dict[str, Any] = {"role": message["role"], "content": message["content"]}
            if "loss_mask" in message:
                item["loss_mask"] = message["loss_mask"]
            normalized.append(item)
        tokenized = self._tokenize_and_label(normalized)
        return {key: value[-max_seq_len:].tolist() for key, value in tokenized.items()}

    def get_jinja_template(self) -> str:
        if not getattr(self.tokenizer, "chat_template", None):
            raise ValueError("The tokenizer does not define a native chat template.")
        return self.tokenizer.chat_template


@CHAT_TEMPLATE_REGISTRY.register("glm5_next")
class Glm5NextChatTemplate(_Glm5NextNativeEncodeMixin, MultimodalChatTemplate):
    """GLM-5.3-Flash media expansion with the processor's native chat template.

    Media placeholders are expanded from Qwen-VL-style ``num_tokens`` so
    ``process_sample_qwen_vl`` can still derive ``image_mask`` / ``video_mask``
    via TYPE2INDEX remapping. Conversation text is rendered with the
    checkpoint's own jinja (``apply_chat_template``) so training matches
    native inference (``[gMASK]<sop>``, Reasoning Effort system, ``<think>``).
    Assistant-only labels use turn-by-turn prefix diffs like MiniMax M3 VL.
    A supervised ``eos_token`` is appended only after the **final** assistant
    turn: mid-conversation native history is ``…answer<|user|>…`` (no
    ``<|endoftext|>``), while a last-turn stop still needs an explicit target
    because the released GLM jinja omits eos.

    Do not point VLM jobs at ``qwen3vl``: the released GLM tokenizer has
    neither Qwen pad token. Text-only jobs should use ``glm5_next_text``.
    """

    _MEDIA_MARKERS = (
        "<|image|>",
        "<|video|>",
        "<|begin_of_image|>",
        "<|end_of_image|>",
        "<|begin_of_video|>",
        "<|end_of_video|>",
    )
    _template_name = "glm5_next"

    def __init__(self, processor: "ProcessorMixin") -> None:
        super().__init__(processor)
        self.image_pad = "<|image|>"
        self.video_pad = "<|video|>"
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(self.image_pad)
        self.video_token_id = self.tokenizer.convert_tokens_to_ids(self.video_pad)
        required = self._MEDIA_MARKERS + self._ROLE_MARKERS + self._PREFIX_TOKENS + self._THINK_TOKENS
        self._require_glm_native_tokens(required)
        self._require_apply_chat_template(processor)
        logger.info_rank0("Glm5NextChatTemplate will not truncate sequence when longer than [max_seq_lens].")

    def image_pattern(self, token_num: int) -> str:
        return f"<|begin_of_image|>{self.image_pad * token_num}<|end_of_image|>"

    def video_pattern(self, token_num: int) -> str:
        return f"<|begin_of_video|>{self.video_pad * token_num}<|end_of_video|>"

    def encode_messages(
        self, conversations: Sequence[Any], num_tokens: Dict[str, List[int]] = None, **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Expand media from token counts, then render with the native chat template.

        Unlike Qwen-VL, this does not inject a hand-written system prompt: the
        checkpoint jinja already emits ``Reasoning Effort: Max`` (or the
        configured effort). ``video_metadata`` is accepted for API compatibility
        with ``process_sample_qwen_vl`` but not consumed yet (per-frame GLM
        expansion is deferred).
        """
        del kwargs  # video_metadata etc. reserved for per-frame expansion
        if num_tokens is None:
            num_tokens = defaultdict(list)
        image_token_num_list = iter(num_tokens.get("image", []))
        video_token_num_list = iter(num_tokens.get("video", []))
        messages: List[Dict[str, str]] = []
        for message in conversations:
            role = message[0]
            content = ""
            for value in message[1:]:
                if value[0] == "text":
                    content += value[1]
                elif value[0] == "image":
                    content += self.image_pattern(Qwen2VLTemplate._next_token_num(image_token_num_list, "image"))
                elif value[0] == "video":
                    content += self.video_pattern(Qwen2VLTemplate._next_token_num(video_token_num_list, "video"))
                else:
                    raise ValueError(f"Unknown value type: {value[0]}")
            messages.append({"role": role, "content": content})

        tokenized_example = self._tokenize_and_label(messages)
        image_mask = tokenized_example["input_ids"] == self.image_token_id
        tokenized_example["input_ids"][image_mask] = TYPE2INDEX["input"]["image"]
        video_mask = tokenized_example["input_ids"] == self.video_token_id
        tokenized_example["input_ids"][video_mask] = TYPE2INDEX["input"]["video"]
        return tokenized_example


@CHAT_TEMPLATE_REGISTRY.register("qwen3vl")
class Qwen3VLChatTemplate(Qwen2VLTemplate):
    def _calculate_timestamps(self, indices: List[int], video_fps: float, temporal_patch_size: int):
        """
        Replicates Qwen3-VL official logic: Pad -> Convert to Seconds -> Average.
        """
        # 1. Pad frame indices to be divisible by temporal_patch_size
        # Copied first: VideoMetadata.frames_indices is declared list[int], and
        # padding it in place would append duplicate frames to the caller's
        # metadata.
        indices = list(indices)
        if len(indices) % temporal_patch_size != 0:
            indices.extend([indices[-1]] * (temporal_patch_size - len(indices) % temporal_patch_size))

        # 2. Convert indices to timestamps (seconds)
        timestamps = [idx / video_fps for idx in indices]

        # 3. Merge by size and take the average of start/end timestamps for each chunk
        timestamps = [
            (timestamps[i] + timestamps[i + temporal_patch_size - 1]) / 2
            for i in range(0, len(timestamps), temporal_patch_size)
        ]
        return timestamps

    def encode_messages(
        self, conversations: Sequence[Dict[str, str]], num_tokens: Dict[str, List[int]] = None, **kwargs
    ) -> Dict[str, List[int]]:
        """Render Qwen3-VL conversations with media timing and turn supervision."""
        if num_tokens is None:
            num_tokens = defaultdict(list)
        messages = []
        image_token_num_list = iter(num_tokens.get("image", []))
        video_token_num_list = iter(num_tokens.get("video", []))

        # Retrieve video metadata iterator; ensures order matches video inputs in conversations
        video_metadata_list = iter(kwargs.get("video_metadata", []))

        for message in conversations:
            role = message[0]
            content = ""
            supervision = {}
            for value in message[1:]:
                if value[0] in ("loss_mask", "loss_weight"):
                    if value[0] in supervision:
                        raise ValueError(f"Duplicate supervision metadata: {value[0]}")
                    supervision[value[0]] = value[1]
                elif value[0] == "text":
                    content += value[1]
                elif value[0] == "image":
                    content += self.image_pattern(self._next_token_num(image_token_num_list, "image"))

                elif value[0] == "video":
                    total_video_tokens = self._next_token_num(video_token_num_list, "video")
                    # Read off the same video processor that derived the grid, so
                    # the two agree on the chunk count. Models reusing this
                    # template need not all patch time by the same amount. Read
                    # here so a processor with no video side is never touched.
                    temporal_patch_size = self.processor.video_processor.temporal_patch_size

                    # Get metadata for the current video
                    try:
                        v_meta = next(video_metadata_list)
                    except StopIteration as e:
                        raise ValueError("Video metadata is missing for a video input.") from e

                    # 1. Extract FPS (default to 2.0 if missing)
                    fps = v_meta.fps if v_meta.fps is not None else 2.0

                    # 2. Retrieve sampled frame indices
                    if hasattr(v_meta, "frames_indices") and v_meta.frames_indices is not None:
                        indices = v_meta.frames_indices
                        # Convert numpy array to list if necessary
                        if hasattr(indices, "tolist"):
                            indices = indices.tolist()
                        elif not isinstance(indices, list):
                            indices = list(indices)
                    else:
                        # Fallback: create indices based on total frame count
                        total_frames = v_meta.total_num_frames if v_meta.total_num_frames is not None else 16
                        indices = list(range(total_frames))

                    # 3. Calculate timestamps using the new logic
                    timestamps = self._calculate_timestamps(indices, fps, temporal_patch_size=temporal_patch_size)

                    # 4. Calculate visual tokens per time chunk
                    num_time_chunks = len(timestamps)
                    # The vision tower emits exactly total_video_tokens embeddings and
                    # the model scatters them onto the placeholders emitted below, so
                    # an uneven split would drop placeholders and misalign every
                    # visual feature after it. The chunk count is re-derived from
                    # frames_indices rather than taken from video_grid_thw, so this
                    # only stays exact while the two agree -- fail loudly when not.
                    if num_time_chunks == 0 or total_video_tokens % num_time_chunks != 0:
                        raise ValueError(
                            f"Cannot lay out {total_video_tokens} video tokens over {num_time_chunks} time "
                            f"chunks ({len(indices)} frame indices, temporal_patch_size={temporal_patch_size}): "
                            f"the token count must divide evenly across chunks."
                        )
                    tokens_per_chunk = total_video_tokens // num_time_chunks

                    # 5. Construct Qwen3-VL style video string
                    # Format: <t seconds><|vision_start|>...tokens...<|vision_end|>
                    video_str_buffer = ""
                    for t_val in timestamps:
                        video_str_buffer += f"<{float(t_val):.1f} seconds>"
                        video_str_buffer += "<|vision_start|>"
                        video_str_buffer += self.video_pad * tokens_per_chunk
                        video_str_buffer += "<|vision_end|>"

                    content += video_str_buffer

                else:
                    raise ValueError(f"Unknown value type: {value[0]}")

            messages.append(
                {
                    "role": role,
                    "content": content,
                    "loss_mask": supervision.get("loss_mask", 1 if role == "assistant" else 0),
                    **({"loss_weight": supervision["loss_weight"]} if "loss_weight" in supervision else {}),
                }
            )

        return self._tokenize_and_remap(messages)


@CHAT_TEMPLATE_REGISTRY.register("qwen3_5vl")
class Qwen3_5VLChatTemplate(MTPLabelMixin, Qwen3VLChatTemplate):
    pass


@CHAT_TEMPLATE_REGISTRY.register("minimax_m3_vl")
class MiniMaxM3VLChatTemplate(MultimodalChatTemplate):
    """MiniMax M3 VL media expansion with the processor's native chat template.

    Media placeholders are expanded here, then the conversation is rendered with
    the checkpoint's own jinja so the training text matches MiniMax exactly.
    Assistant-only labels come from rendering the conversation turn by turn,
    which requires that adding a message never rewrites what was rendered before.
    """

    IMAGE_TOKEN = "]<]image[>["
    VIDEO_TOKEN = "]<]video[>["
    VISION_START_TOKEN = "]<]start of image[>["
    VISION_END_TOKEN = "]<]end of image[>["

    def __init__(self, processor: "ProcessorMixin") -> None:
        super().__init__(processor)
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(self.IMAGE_TOKEN)
        self.video_token_id = self.tokenizer.convert_tokens_to_ids(self.VIDEO_TOKEN)

    # Media expansion mirrors MiniMaxM3VLProcessor.replace_image_token /
    # replace_video_token instead of calling them: under MODELING_BACKEND=hf, or
    # when the registry does not recognise the checkpoint's processor class, the
    # processor here is the checkpoint's bundled MiniMaxVLProcessor, which has no
    # such methods. Only image/video processor attributes that both carry are used.
    def image_pattern(self, token_num: int) -> str:
        return self.VISION_START_TOKEN + self.IMAGE_TOKEN * token_num + self.VISION_END_TOKEN

    def video_pattern(self, token_num: int) -> str:
        return self.VISION_START_TOKEN + self.VIDEO_TOKEN * token_num + self.VISION_END_TOKEN

    @staticmethod
    def _require_grid(inputs: Dict[str, Any], key: str, index: int, modality: str) -> None:
        grid = inputs.get(key)
        if grid is None or index >= len(grid):
            raise ValueError(f"The conversation has more {modality} placeholders than processed {modality} inputs.")

    def _expand_image(self, image_inputs: Dict[str, torch.Tensor], image_idx: int) -> str:
        self._require_grid(image_inputs, "image_grid_thw", image_idx, "image")
        merge_length = self.processor.image_processor.merge_size**2
        token_num = int(image_inputs["image_grid_thw"][image_idx].prod() // merge_length)
        return self.image_pattern(token_num)

    def _expand_video(self, video_inputs: Dict[str, Any], video_idx: int, video_metadata: Sequence[Any]) -> str:
        self._require_grid(video_inputs, "video_grid_thw", video_idx, "video")
        video_processor = self.processor.video_processor
        grid_thw = video_inputs["video_grid_thw"][video_idx]
        grid_t = int(grid_thw[0])
        frame_seqlen = int(grid_thw[1:].prod() // video_processor.merge_size**2)
        metadata = video_metadata[video_idx] if video_metadata is not None else None
        fps = getattr(metadata, "fps", None)
        frames_indices = getattr(metadata, "frames_indices", None)
        temporal_patch_size = getattr(video_processor, "temporal_patch_size", 1)

        chunks = []
        for frame in range(grid_t):
            if fps is not None and frames_indices is not None and len(frames_indices) > 0:
                frame_idx = min(frame * temporal_patch_size, len(frames_indices) - 1)
                chunks.append(f"]<]{frames_indices[frame_idx] / fps:.1f} seconds[>[")
            chunks.append(self.video_pattern(frame_seqlen))
        return "".join(chunks)

    def _expand_media(
        self,
        conversations: Sequence[Sequence[Any]],
        image_inputs: Dict[str, torch.Tensor],
        video_inputs: Dict[str, Any],
        video_metadata: Sequence[Any],
    ) -> List[Dict[str, str]]:
        messages = []
        image_idx = video_idx = 0
        for message in conversations:
            role = message[0]
            content = ""
            for value in message[1:]:
                if value[0] == "text":
                    content += value[1]
                elif value[0] == "image":
                    content += self._expand_image(image_inputs, image_idx)
                    image_idx += 1
                elif value[0] == "video":
                    content += self._expand_video(video_inputs, video_idx, video_metadata)
                    video_idx += 1
                else:
                    raise ValueError(f"Unknown value type: {value[0]}")
            messages.append({"role": role, "content": content})
        return messages

    def _render_and_tokenize(self, messages: List[Dict[str, str]], *, add_generation_prompt: bool) -> List[int]:
        rendered = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt
        )
        return self.tokenizer.encode(rendered, add_special_tokens=False)

    @staticmethod
    def _require_prefix(prefix: List[int], sequence: List[int], context: str) -> None:
        if sequence[: len(prefix)] != prefix:
            raise ValueError(
                f"The MiniMax M3 VL native chat template rewrote the {context}; "
                "assistant-only loss masking requires prefix-stable rendering."
            )

    def _tokenize_and_label(self, messages: List[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        """Render the conversation turn by turn; only assistant replies are trained on."""
        if messages and messages[0]["role"] == "assistant":
            # The generation prefix of a first assistant turn would need rendering an
            # empty conversation, which apply_chat_template cannot do.
            raise ValueError("MiniMax M3 VL conversations must not start with an assistant message.")

        input_ids: List[int] = []
        labels: List[int] = []
        for end, message in enumerate(messages, start=1):
            # Loss starts after the assistant generation prefix, or nowhere in other turns.
            if message["role"] == "assistant":
                prefix = self._render_and_tokenize(messages[: end - 1], add_generation_prompt=True)
                self._require_prefix(input_ids, prefix, "rendered conversation history")
                current_ids = self._render_and_tokenize(messages[:end], add_generation_prompt=False)
                self._require_prefix(prefix, current_ids, "assistant generation prefix")
                boundary = len(prefix)
            else:
                current_ids = self._render_and_tokenize(messages[:end], add_generation_prompt=False)
                self._require_prefix(input_ids, current_ids, "rendered conversation history")
                boundary = len(current_ids)
            labels.extend([IGNORE_INDEX] * (boundary - len(input_ids)) + current_ids[boundary:])
            input_ids = current_ids

        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
            "labels": torch.tensor(labels),
        }

    def encode_messages(self, conversations: Sequence[Sequence[Any]], **kwargs) -> Dict[str, torch.Tensor]:
        """Expand media from the processor outputs, then render with the native chat template.

        Placeholder counts and video frame timestamps are read from ``image_inputs`` /
        ``video_inputs`` / ``video_metadata`` produced by ``process_sample_minimax_m3_vl``.
        """
        messages = self._expand_media(
            conversations,
            image_inputs=kwargs.get("image_inputs") or {},
            video_inputs=kwargs.get("video_inputs") or {},
            video_metadata=kwargs.get("video_metadata"),
        )
        return self._tokenize_and_label(messages)
