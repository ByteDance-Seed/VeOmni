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

"""CPU worker, chat templates, and dLLM masking utilities for :class:`LladaTextEncoder`.

Tokenizing, chat-templating and the dLLM corruption for ``type == "text"`` items
all happen here, in a DataLoader worker, before ``dyn_bsz`` measures the sample.
Non-text items (e.g. ``type == "image"`` produced by a sibling modality module)
are preserved untouched in place so each modality owns its own items and the
downstream LLM merges embeddings in conversation order.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any, Sequence

import torch

from ......data.data_transform import process_conversation_example
from ......models.auto import build_tokenizer
from ......utils.constants import IGNORE_INDEX
from ....utils.conversation import _OMNI_TOKEN_LEN, ConversationItem
from ...module_processing_base import ModulePreprocessorBase


if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer


_U64_MASK = 0xFFFFFFFFFFFFFFFF


class DllmCorruptionEpoch:
    """Epoch counter shared between the trainer and a dLLM data transform.

    A plain int cannot work: the dataset builders re-wrap the transform in a second
    ``functools.partial``, which flattens the nested one by copying its keyword dict,
    so a write to the trainer's copy never lands. The copy still points at this object.
    DataLoader workers snapshot it on fork, so the trainer writes the epoch before the
    epoch's iterator is created.
    """

    def __init__(self, epoch: int = 0):
        self.epoch = int(epoch)


def _corruption_epoch_value(corruption_epoch: int | DllmCorruptionEpoch) -> int:
    """Unwrap the shared counter; tests pass a bare int."""
    if isinstance(corruption_epoch, DllmCorruptionEpoch):
        return corruption_epoch.epoch
    return int(corruption_epoch)


def dllm_sample_key(
    corruption_seed: int,
    corruption_epoch: int | DllmCorruptionEpoch,
    token_ids: torch.Tensor,
) -> bytes:
    """Fold the run seed, the epoch and the sample's own tokens into one digest.

    Keying on what a sample *is* rather than on where it sits in the stream makes the
    draw independent of which rank, worker or pack it lands in, and identical across a
    resume. The epoch stops a sample from redrawing the same corruption all run.
    """
    digest = hashlib.blake2b(digest_size=8)
    digest.update((int(corruption_seed) & _U64_MASK).to_bytes(8, "little"))
    digest.update((_corruption_epoch_value(corruption_epoch) & _U64_MASK).to_bytes(8, "little"))
    digest.update(token_ids.to("cpu", torch.int64).numpy().tobytes())
    return digest.digest()


def dllm_noise_generator(sample_key: bytes, slot_index: int = 0) -> torch.Generator:
    """CPU generator for one sample/canvas corruption draw.

    Every rank calls ``set_seed(train.seed)`` with no rank offset and workers seed from
    that same base, so the process RNG is one shared stream; seeding per
    ``(sample_key, slot_index)`` keeps each sample's corruption independent across ranks
    and reproducible on resume.
    """
    digest = hashlib.blake2b(sample_key + (int(slot_index) & _U64_MASK).to_bytes(8, "little"), digest_size=8)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int.from_bytes(digest.digest(), "little"))
    return generator


def apply_dllm_masking(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    mask_token_id: int,
    mask_eps: float = 1e-3,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """LLaDA's absorbing-state forward process over one sample's answer tokens.

    Draws one mask ratio ``t ~ U(mask_eps, 1)`` for the sample and masks each answer
    token (``labels != IGNORE_INDEX``) with probability ``t``. Returns the corrupted
    ``input_ids``, ``labels`` kept only at masked positions, and ``loss_weight`` of
    ``1 / (t * N)`` there, ``N`` being the answer length, so that ``sum_i w_i * CE_i``
    is this sample's unbiased ELBO term and a batch averages it over samples.
    """
    answer = labels != IGNORE_INDEX
    num_answer = int(answer.sum())
    mask_ratio = (1.0 - mask_eps) * float(torch.rand((), generator=generator)) + mask_eps
    loss_weight = torch.zeros(labels.shape, dtype=torch.float32)
    if num_answer == 0:
        return input_ids, torch.full_like(labels, IGNORE_INDEX), loss_weight
    masked = (torch.rand(labels.shape, generator=generator) < mask_ratio) & answer
    input_ids = input_ids.masked_fill(masked, mask_token_id)
    labels = torch.where(masked, labels, torch.full_like(labels, IGNORE_INDEX))
    loss_weight = loss_weight.masked_fill(masked, 1.0 / (mask_ratio * num_answer))
    return input_ids, labels, loss_weight


def process_llada_example(
    example: dict[str, Any],
    chat_template: Any,
    max_seq_len: int,
    mask_token_id: int | None = None,
    text_keys: str | list[str] = "messages",
    mask_eps: float = 1e-3,
    mask_seed: int = 0,
    mask_epoch: int | DllmCorruptionEpoch = 0,
    **kwargs: Any,
) -> list[dict[str, torch.Tensor]]:
    """Chat-template a conversation and apply ``apply_dllm_masking`` to its answers."""
    del kwargs
    if mask_token_id is None:
        raise ValueError(
            "LLaDA preprocessing needs the model's `mask_token_id`; the model config does not define one."
        )
    (tokenized,) = process_conversation_example(example, chat_template, max_seq_len, text_keys)
    generator = dllm_noise_generator(dllm_sample_key(mask_seed, mask_epoch, tokenized["input_ids"]), 0)
    input_ids, labels, loss_weight = apply_dllm_masking(
        tokenized["input_ids"], tokenized["labels"], mask_token_id, mask_eps, generator=generator
    )
    return [
        {
            "input_ids": input_ids,
            "attention_mask": tokenized["attention_mask"],
            "labels": labels,
            "loss_weight": loss_weight,
            "answer_mask": (tokenized["labels"] != IGNORE_INDEX).long(),
        }
    ]


def _encode_segments(
    tokenizer: PreTrainedTokenizer, segments: Sequence[tuple[str, bool]], max_seq_len: int
) -> dict[str, list[int]]:
    """Tokenize ``(text, is_target)`` segments one by one and concatenate them.

    The LLaDA checkpoints were fine-tuned on this segmentation (header, content, and
    terminator encoded separately), so encoding a turn in one go could merge BPE pieces
    across a boundary the model never saw merged.
    """
    input_ids, labels = [], []
    for text, is_target in segments:
        ids = tokenizer.encode(text, add_special_tokens=False)
        input_ids += ids
        labels += ids if is_target else [IGNORE_INDEX] * len(ids)
    model_inputs = {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}
    return {k: v[-max_seq_len:] for k, v in model_inputs.items()}


def _is_target(message: dict[str, str]) -> bool:
    return message.get("loss_mask", 1 if message["role"] == "assistant" else 0) == 1


class LladaTemplate:
    """LLaDA-8B-Instruct / LLaDA-V: Llama-3 headers, BOS on the first message only.

    ``{bos}<|start_header_id|>{role}<|end_header_id|>\\n\\n{content}<|eot_id|>...``; an
    answer's content and its closing ``<|eot_id|>`` are the loss targets.
    """

    start_header = "<|start_header_id|>"
    end_header = "<|end_header_id|>"
    eot = "<|eot_id|>"
    assistant_header = "<|start_header_id|>assistant<|end_header_id|>\n\n"

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        self.tokenizer = tokenizer

    def encode_messages(self, messages: Sequence[dict[str, str]], max_seq_len: int = 8192) -> dict[str, list[int]]:
        segments = []
        for index, message in enumerate(messages):
            header = self.start_header + message["role"] + self.end_header + "\n\n"
            if index == 0:
                header = self.tokenizer.bos_token + header
            target = _is_target(message)
            segments += [(header, False), (str(message["content"]).strip(), target), (self.eot, target)]
        return _encode_segments(self.tokenizer, segments, max_seq_len)

    def get_jinja_template(self) -> str:
        if self.tokenizer.chat_template is not None:
            return self.tokenizer.chat_template
        return (
            "{% for message in messages %}"
            "{% if loop.index0 == 0 %}{{ bos_token }}{% endif %}"
            "{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] | trim + '<|eot_id|>' }}"
            "{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}"
        )


class LladaMoeTemplate:
    """LLaDA-MoE-7B-A1B-Instruct: Bailing role markers, no BOS, text-only SFT subset.

    ``<role>SYSTEM</role>{system\\n?}detailed thinking off<|role_end|><role>HUMAN</role>{q}<|role_end|>``
    ``<role>ASSISTANT</role>{a}<|role_end|>``, as the checkpoint's own template renders it
    without tools or reasoning. A leading system message folds into the always-present
    preamble, and an answer's content plus its ``<|role_end|>`` is the loss target.
    """

    system_prefix = "<role>SYSTEM</role>"
    human_prefix = "<role>HUMAN</role>"
    assistant_prefix = "<role>ASSISTANT</role>"
    assistant_header = "<role>ASSISTANT</role>"
    role_end = "<|role_end|>"
    thinking = "detailed thinking off"

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        self.tokenizer = tokenizer

    def encode_messages(self, messages: Sequence[dict[str, str]], max_seq_len: int = 8192) -> dict[str, list[int]]:
        body = list(messages)
        system_text = ""
        if body and body[0]["role"] == "system":
            system_text = str(body[0]["content"]) + "\n"
            body = body[1:]
        segments = [(self.system_prefix + system_text + self.thinking + self.role_end, False)]
        for message in body:
            if message["role"] == "assistant":
                segments += [
                    (self.assistant_prefix, False),
                    (str(message["content"]) + self.role_end, _is_target(message)),
                ]
            else:
                prefix = self.system_prefix if message["role"] == "system" else self.human_prefix
                segments.append((prefix + str(message["content"]) + self.role_end, False))
        return _encode_segments(self.tokenizer, segments, max_seq_len)

    def get_jinja_template(self) -> str:
        if self.tokenizer.chat_template is not None:
            return self.tokenizer.chat_template
        return (
            "{% set ns = namespace(system='') %}"
            "{% if messages and messages[0]['role'] == 'system' %}{% set ns.system = messages[0]['content'] + '\n' %}"
            "{% set body = messages[1:] %}{% else %}{% set body = messages %}{% endif %}"
            "{{ '<role>SYSTEM</role>' + ns.system + 'detailed thinking off<|role_end|>' }}"
            "{% for message in body %}"
            "{% if message['role'] == 'assistant' %}{{ '<role>ASSISTANT</role>' + message['content'] + '<|role_end|>' }}"
            "{% elif message['role'] == 'system' %}{{ '<role>SYSTEM</role>' + message['content'] + '<|role_end|>' }}"
            "{% else %}{{ '<role>HUMAN</role>' + message['content'] + '<|role_end|>' }}{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}{{ '<role>ASSISTANT</role>' }}{% endif %}"
        )


_LLADA_CHAT_TEMPLATES: dict[str, type[LladaTemplate | LladaMoeTemplate]] = {
    "llada": LladaTemplate,
    "llada_moe": LladaMoeTemplate,
}


def _group_turns(sample: list[Any]) -> list[tuple[str, list[Any]]]:
    """Group consecutive conversation items with the same ``role`` into turns."""
    turns: list[tuple[str, list[Any]]] = []
    for item in sample:
        role = getattr(item, "role", "user") or "user"
        if turns and turns[-1][0] == role:
            turns[-1][1].append(item)
        else:
            turns.append((role, [item]))
    return turns


class LladaTextEncoderPreprocessor(ModulePreprocessorBase):
    """Chat-template + dLLM masking for ``type == "text"`` items, on CPU.

    Shared across LLaDA, LLaDA-MoE, and LLaDA-V. Holds the chat template and
    special-token ids only -- never the model, and zero knowledge of non-text
    modalities -- so it is picklable into DataLoader workers.
    """

    def __init__(
        self,
        chat_template: Any,
        *,
        mask_token_id: int | None,
        max_seq_len: int,
        text_keys: str | list[str] = "messages",
        mask_eps: float = 1e-3,
        mask_seed: int = 0,
    ) -> None:
        self._chat_template = chat_template
        self._mask_token_id = mask_token_id
        self._max_seq_len = max_seq_len
        self._text_keys = text_keys
        self._mask_eps = mask_eps
        self._mask_seed = mask_seed
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def set_epoch(self, epoch: int) -> None:
        """Advance the shared-memory corruption epoch (visible across persistent DataLoader workers)."""
        self._shared_epoch.fill_(int(epoch))

    @classmethod
    def from_pretrained(
        cls,
        module_path: str,
        *,
        config_overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LladaTextEncoderPreprocessor:
        """Build from the checkpoint subfolder alone, mirroring HF's ``from_pretrained``."""
        overrides = dict(config_overrides or {})
        del kwargs
        tokenizer = build_tokenizer(module_path)
        template_name = overrides.pop("chat_template", "llada")
        template_cls = _LLADA_CHAT_TEMPLATES.get(template_name)
        if template_cls is None:
            raise ValueError(
                f"Unknown LLaDA chat_template {template_name!r}; expected one of {sorted(_LLADA_CHAT_TEMPLATES)}."
            )
        chat_template = template_cls(tokenizer)
        mask_token_id = overrides.pop("mask_token_id", None)
        if mask_token_id is None:
            from transformers import PretrainedConfig

            config_dict, _ = PretrainedConfig.get_config_dict(module_path)
            mask_token_id = config_dict.get("mask_token_id")
        worker = cls(
            chat_template,
            mask_token_id=mask_token_id,
            max_seq_len=int(overrides.pop("max_seq_len", 4096)),
            text_keys=overrides.pop("text_keys", "messages"),
            mask_eps=float(overrides.pop("mask_eps", 1e-3)),
            mask_seed=int(overrides.pop("mask_seed", 0)),
        )
        # Held directly so `bind_module_assets` can reach it via `MODULE_ASSET_ATTRS`.
        worker._tokenizer = tokenizer
        return worker

    def preprocess_conversations(
        self, conversation_list: list[list[Any]], inference: bool = False, **kwargs: Any
    ) -> None:
        """Tokenize and mask ``type == "text"`` items while leaving non-text items in place."""
        mask_epoch = kwargs.get("mask_epoch", int(self._shared_epoch.item()))
        for index, sample in enumerate(conversation_list):
            text_items = [item for item in sample if getattr(item, "type", None) == "text"]
            if not text_items:
                continue
            # Leave already-tokenized samples untouched (e.g. direct unit-test inputs).
            if all(
                isinstance(getattr(item, "value", None), dict) and "input_ids" in item.value for item in text_items
            ):
                continue

            has_non_text = any(getattr(item, "type", None) != "text" for item in sample)
            if not has_non_text:
                conversation_list[index] = self._preprocess_text_only(
                    sample, inference=inference, mask_epoch=mask_epoch
                )
            else:
                conversation_list[index] = self._preprocess_interleaved(
                    sample, inference=inference, mask_epoch=mask_epoch
                )

    def _preprocess_text_only(self, sample: list[Any], *, inference: bool, mask_epoch: Any) -> list[ConversationItem]:
        messages = [
            {"role": getattr(item, "role", "user"), "content": getattr(item, "value", "")}
            for item in sample
            if getattr(item, "type", None) == "text"
        ]
        example = {"messages": messages}
        if inference:
            processed = self._encode_for_inference(example)
        else:
            (processed,) = process_llada_example(
                example,
                self._chat_template,
                self._max_seq_len,
                mask_token_id=self._mask_token_id,
                text_keys=self._text_keys,
                mask_eps=self._mask_eps,
                mask_seed=self._mask_seed,
                mask_epoch=mask_epoch,
            )
        item = ConversationItem(type="text", value=processed, role="assistant")
        item.meta[_OMNI_TOKEN_LEN] = int(processed_len(processed))
        return [item]

    def _preprocess_interleaved(self, sample: list[Any], *, inference: bool, mask_epoch: Any) -> list[Any]:
        """Format and tokenize ``type == "text"`` runs around untouched non-text items.

        Produces the exact same text token stream as ``LladaTemplate`` (headers,
        BOS on turn 0, ``\\n`` separator when text immediately follows a non-text
        item within a turn, ``<|eot_id|>`` at turn end) while preserving every
        non-text ``ConversationItem`` untouched at its original position.
        """
        tokenizer = self._chat_template.tokenizer
        start_header = getattr(self._chat_template, "start_header", "<|start_header_id|>")
        end_header = getattr(self._chat_template, "end_header", "<|end_header_id|>")
        eot = getattr(self._chat_template, "eot", "<|eot_id|>")
        bos_token = getattr(tokenizer, "bos_token", None) or ""

        # Build an ordered list of entries: either ("text", role, ids, labels) or ("other", item).
        # Adjacent text runs (not separated by a non-text item) are coalesced into one text item.
        entries: list[tuple[str, Any]] = []

        def append_text(role: str, text: str, is_target: bool) -> None:
            if not text:
                return
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                return
            lbls = list(ids) if is_target else [IGNORE_INDEX] * len(ids)
            if entries and entries[-1][0] == "text":
                _, prev_role, prev_ids, prev_lbls = entries[-1]
                prev_ids.extend(ids)
                prev_lbls.extend(lbls)
                entries[-1] = ("text", role if is_target else prev_role, prev_ids, prev_lbls)
            else:
                entries.append(("text", role, ids, lbls))

        turns = _group_turns(sample)
        for turn_idx, (role, items) in enumerate(turns):
            header = f"{start_header}{role}{end_header}\n\n"
            if turn_idx == 0 and bos_token:
                header = bos_token + header
            append_text(role, header, False)
            is_target = (not inference) and (role == "assistant")
            after_non_text = False
            for part_idx, item in enumerate(items):
                if getattr(item, "type", None) != "text":
                    if is_target:
                        raise ValueError("LladaTextEncoder supervises text only; non-text items cannot be targets.")
                    entries.append(("other", item))
                    after_non_text = True
                    continue
                text = str(getattr(item, "value", ""))
                if part_idx == 0:
                    text = text.lstrip()
                if part_idx == len(items) - 1:
                    text = text.rstrip()
                if after_non_text and not text.startswith("\n"):
                    text = "\n" + text
                append_text(role, text, is_target)
                after_non_text = False
            append_text(role, eot, is_target)

        if inference:
            append_text("assistant", _generation_prompt_header(self._chat_template), False)

        if self._max_seq_len and self._max_seq_len > 0:
            budget = int(self._max_seq_len)
            trimmed: list[tuple[str, Any]] = []
            for entry in entries:
                if budget <= 0:
                    break
                if entry[0] == "text":
                    _, role, ids, lbls = entry
                    if len(ids) <= budget:
                        trimmed.append(entry)
                        budget -= len(ids)
                    else:
                        trimmed.append(("text", role, ids[:budget], lbls[:budget]))
                        budget = 0
                        break
                else:
                    other_item = entry[1]
                    other_len = int(getattr(other_item, "meta", {}).get(_OMNI_TOKEN_LEN, 0))
                    if other_len > budget:
                        break
                    trimmed.append(entry)
                    budget -= other_len
            entries = trimmed

        # Concatenate all text spans, apply dLLM masking once for training, then slice back.
        text_spans: list[tuple[int, int, str]] = []
        all_ids: list[int] = []
        all_labels: list[int] = []
        for entry in entries:
            if entry[0] == "text":
                _, role, ids, lbls = entry
                start = len(all_ids)
                all_ids.extend(ids)
                all_labels.extend(lbls)
                text_spans.append((start, len(all_ids), role))

        ids_t = torch.tensor(all_ids, dtype=torch.long)
        labels_t = torch.tensor(all_labels, dtype=torch.long)
        if inference:
            n = int(ids_t.numel())
            masked_ids = ids_t
            masked_labels = torch.full((n,), IGNORE_INDEX, dtype=torch.long)
            loss_weight = torch.zeros(n, dtype=torch.float32)
            answer_mask = torch.zeros(n, dtype=torch.long)
        else:
            if self._mask_token_id is None:
                raise ValueError("LladaTextEncoderPreprocessor requires `mask_token_id` for training.")
            generator = dllm_noise_generator(dllm_sample_key(self._mask_seed, mask_epoch, ids_t), 0)
            masked_ids, masked_labels, loss_weight = apply_dllm_masking(
                ids_t, labels_t, int(self._mask_token_id), self._mask_eps, generator=generator
            )
            answer_mask = (labels_t != IGNORE_INDEX).long()

        out: list[Any] = []
        span_iter = iter(text_spans)
        for entry in entries:
            if entry[0] != "text":
                out.append(entry[1])
                continue
            start, end, role = next(span_iter)
            n = end - start
            processed = {
                "input_ids": masked_ids[start:end].clone(),
                "attention_mask": torch.ones(n, dtype=torch.long),
                "labels": masked_labels[start:end].clone(),
                "loss_weight": loss_weight[start:end].clone(),
                "answer_mask": answer_mask[start:end].clone(),
            }
            item = ConversationItem(type="text", value=processed, role=role)
            item.meta[_OMNI_TOKEN_LEN] = int(n)
            out.append(item)
        return out

    def _encode_for_inference(self, example: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Tokenize without corrupting, and open the assistant turn."""
        (tokenized,) = process_conversation_example(example, self._chat_template, self._max_seq_len, self._text_keys)
        input_ids = tokenized["input_ids"]
        labels = tokenized["labels"]
        tokenizer = self._chat_template.tokenizer
        header_text = _generation_prompt_header(self._chat_template)
        header = tokenizer(header_text, add_special_tokens=False)["input_ids"]
        if header:
            input_ids = torch.cat([input_ids, torch.tensor(header, dtype=input_ids.dtype)])
        n = int(input_ids.numel())
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones(n, dtype=torch.long),
            "labels": torch.full((n,), IGNORE_INDEX, dtype=labels.dtype),
            "loss_weight": torch.zeros(n, dtype=torch.float32),
            "answer_mask": torch.zeros(n, dtype=torch.long),
        }


#: Llama-3 style turn opener, the same one ``LladaTemplate`` uses.
_ASSISTANT_HEADER = "<|start_header_id|>assistant<|end_header_id|>\n\n"


def _generation_prompt_header(chat_template: Any) -> str:
    """Return the assistant turn opener matching the selected chat template."""
    header = getattr(chat_template, "assistant_header", None)
    if header:
        return str(header)
    prefix = getattr(chat_template, "assistant_prefix", None)
    if prefix:
        return str(prefix)
    return _ASSISTANT_HEADER


def processed_len(value: Any) -> int:
    """Physical token span of a processed sample value."""
    if isinstance(value, dict):
        ids = value.get("input_ids")
        if ids is not None:
            return int(ids.numel())
    return 0


__all__ = [
    "DllmCorruptionEpoch",
    "LladaMoeTemplate",
    "LladaTemplate",
    "LladaTextEncoderPreprocessor",
    "_ASSISTANT_HEADER",
    "apply_dllm_masking",
    "dllm_noise_generator",
    "dllm_sample_key",
    "process_llada_example",
    "processed_len",
]
