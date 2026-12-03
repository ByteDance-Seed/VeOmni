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

"""CPU worker for :class:`LladaTextEncoder`.

Tokenizing, chat-templating and the dLLM corruption for ``type == "text"`` items
all happen here, in a DataLoader worker, before ``dyn_bsz`` measures the sample.
Non-text items (e.g. ``type == "image"`` produced by a sibling modality module)
are preserved untouched in place so each modality owns its own items and the
downstream LLM merges embeddings in conversation order.
"""

from __future__ import annotations

from typing import Any

import torch

from ......data.chat_template import build_chat_template
from ......data.data_transform import (
    apply_dllm_masking,
    diffusion_gemma_noise_generator,
    diffusion_gemma_sample_key,
    process_conversation_example,
    process_llada_example,
)
from ......models.auto import build_tokenizer
from ......utils.constants import IGNORE_INDEX
from ....utils.conversation import _OMNI_TOKEN_LEN, ConversationItem
from ...module_processing_base import ModulePreprocessorBase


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
        chat_template = build_chat_template(template_name, tokenizer)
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
            **overrides,
        )
        # Held directly so `bind_module_assets` can reach it via `MODULE_ASSET_ATTRS`.
        worker._tokenizer = tokenizer
        return worker

    def preprocess_conversations(
        self, conversation_list: list[list[Any]], inference: bool = False, **kwargs: Any
    ) -> None:
        """Tokenize and mask ``type == "text"`` items while leaving non-text items in place."""
        mask_epoch = kwargs.get("mask_epoch", 0)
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
            append_text("assistant", _ASSISTANT_HEADER, False)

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
            generator = diffusion_gemma_noise_generator(
                diffusion_gemma_sample_key(self._mask_seed, mask_epoch, ids_t), 0
            )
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
        header = tokenizer(_ASSISTANT_HEADER, add_special_tokens=False)["input_ids"]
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


def processed_len(value: Any) -> int:
    """Physical token span of a processed sample value."""
    if isinstance(value, dict):
        ids = value.get("input_ids")
        if ids is not None:
            return int(ids.numel())
    return 0


__all__ = ["LladaTextEncoderPreprocessor", "_ASSISTANT_HEADER", "processed_len"]
