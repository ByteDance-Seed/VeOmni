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

"""CPU worker, canvas transform, and collator for :class:`DiffusionGemmaTextEncoder`."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import torch
import torch.nn.functional as F

from ......data.data_collator import DataCollator
from ......models.auto import build_tokenizer
from ......utils.constants import IGNORE_INDEX
from ....utils.conversation import ConversationItem
from ...llada.text_encoder.processing import (
    DllmCorruptionEpoch,
    dllm_noise_generator,
    dllm_sample_key,
)
from ...module_processing_base import ModulePreprocessorBase


if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer


class DiffusionGemmaChatTemplate:
    """Drives the tokenizer's own chat template, supervising only what follows the generation prompt.

    Unlike templates that supervise the assistant role header, this supervises
    exactly what the model produces after ``add_generation_prompt=True``, so the
    label span matches inference input ids. Labels come from a prefix diff
    rather than a ``{% generation %}`` block (encoding through turn ``k``'s
    generation prompt and then through turn ``k`` itself), and assume the
    tokenizer's template is append-only.
    """

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        self.tokenizer = tokenizer

    def encode_messages(self, messages: Sequence[dict[str, str]], max_seq_len: int = 8192) -> dict[str, list[int]]:
        if self.tokenizer.chat_template is None:
            raise ValueError(
                "The tokenizer has no chat template of its own, so `DiffusionGemmaChatTemplate` cannot render messages."
            )

        input_ids = self._encode(messages)
        labels = [IGNORE_INDEX] * len(input_ids)
        for index, message in enumerate(messages):
            loss_mask = message.get("loss_mask", 1 if message["role"] == "assistant" else 0)
            if loss_mask != 1 or index == 0:
                continue
            prompt = self._encode(messages[:index], add_generation_prompt=True)
            through_turn = self._encode(messages[: index + 1])
            if input_ids[: len(through_turn)] != through_turn or through_turn[: len(prompt)] != prompt:
                raise ValueError(
                    f"Encoding the conversation through turn {index} is not a prefix of the full encoding, so the "
                    "turn's token span cannot be recovered. The tokenizer's chat template is not append-only and "
                    "this template class cannot mask its labels."
                )
            labels[len(prompt) : len(through_turn)] = input_ids[len(prompt) : len(through_turn)]

        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }
        return {k: v[-max_seq_len:] for k, v in model_inputs.items()}

    def _encode(self, messages: Sequence[dict[str, str]], add_generation_prompt: bool = False) -> list[int]:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=add_generation_prompt, return_dict=True
        )["input_ids"]

    def get_jinja_template(self) -> str:
        return self.tokenizer.chat_template


def _build_diffusion_gemma_canvas(
    answer_ids: torch.Tensor,
    answer_labels: torch.Tensor,
    canvas_length: int,
    vocab_size: int,
    noise_eps: float,
    generator: torch.Generator,
    eos_token_id: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lay the answer into a fixed-length canvas and apply uniform-random corruption."""
    n_answer = int(answer_ids.numel())
    canvas = torch.randint(0, vocab_size, (canvas_length,), dtype=torch.long, generator=generator)
    canvas_labels = torch.full((canvas_length,), IGNORE_INDEX, dtype=torch.long)
    if n_answer == 0:
        return canvas, canvas_labels, torch.zeros(canvas_length, dtype=torch.float32)

    n = min(n_answer, canvas_length)
    canvas[:n] = answer_ids[:n]
    canvas_labels[:n] = answer_labels[:n]
    if n < canvas_length:
        canvas[n:] = int(eos_token_id)
        canvas_labels[n:] = int(eos_token_id)
    supervised = canvas_labels != IGNORE_INDEX
    num_supervised = int(supervised.sum())
    loss_weight = torch.zeros(canvas_length, dtype=torch.float32)
    if num_supervised:
        loss_weight[supervised] = 1.0 / num_supervised

    noise_ratio = (1.0 - noise_eps) * float(torch.rand((), generator=generator)) + noise_eps
    corrupt = torch.rand(canvas_length, generator=generator) < noise_ratio
    noise = torch.randint(0, vocab_size, (canvas_length,), dtype=torch.long, generator=generator)
    canvas = torch.where(corrupt, noise, canvas)
    return canvas, canvas_labels, loss_weight


def _shift_answer_to_canvas_start(
    prompt_ids: torch.Tensor,
    answer_ids: torch.Tensor,
    answer_labels: torch.Tensor,
    canvas_start: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Move the first ``canvas_start`` answer tokens into the prompt."""
    if canvas_start < 0:
        raise ValueError(f"`canvas_start` must be >= 0, got {canvas_start}.")
    n = min(int(canvas_start), int(answer_ids.numel()))
    if n == 0:
        return prompt_ids, answer_ids, answer_labels
    return torch.cat([prompt_ids, answer_ids[:n]]), answer_ids[n:], answer_labels[n:]


def _diffusion_gemma_block_count(num_answer_tokens: int, canvas_length: int, num_blocks_allowed: int) -> int:
    """How many canvases of the answer this sample can draw from (at least 1)."""
    return max(1, min(-(-num_answer_tokens // canvas_length), num_blocks_allowed))


def _pad_answer_to_canvas_grid(
    answer_ids: torch.Tensor,
    answer_labels: torch.Tensor,
    canvas_length: int,
    eos_token_id: int,
    max_canvases: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fill the last canvas with supervised EOS, matching official ``CanvasChunker``."""
    n = int(answer_ids.numel())
    if n == 0:
        return answer_ids, answer_labels
    target = _diffusion_gemma_block_count(n, canvas_length, max_canvases) * canvas_length
    if n >= target:
        return answer_ids[:target], answer_labels[:target]
    pad = torch.full((target - n,), int(eos_token_id), dtype=answer_ids.dtype, device=answer_ids.device)
    return torch.cat([answer_ids, pad]), torch.cat([answer_labels, pad.clone()])


def _strict_encoder_layout(
    prompt_ids: torch.Tensor,
    answer_ids: torch.Tensor,
    canvas_length: int,
    max_canvases: int,
    max_seq_len: int,
    truncate_prompt: bool,
) -> tuple[torch.Tensor, int]:
    """Eq. 13's encoder sequence: prompt plus every canvas that fits."""
    n_prompt = int(prompt_ids.numel())
    n_answer = int(answer_ids.numel())
    k_max = _diffusion_gemma_block_count(n_answer, canvas_length, max_canvases)
    reserved_prompt = 1 if truncate_prompt else n_prompt
    blocks_in_encoder = k_max
    while blocks_in_encoder > 0 and reserved_prompt + blocks_in_encoder * canvas_length > max_seq_len:
        blocks_in_encoder -= 1

    answer_in_encoder = answer_ids[: blocks_in_encoder * canvas_length] if blocks_in_encoder > 0 else answer_ids[:0]

    if truncate_prompt:
        prompt_budget = max(1, max_seq_len - int(answer_in_encoder.numel()))
        prompt_ids = prompt_ids[-prompt_budget:]

    return torch.cat([prompt_ids, answer_in_encoder]), blocks_in_encoder


def _decoder_context_mask_for_block(encoder_len: int, prompt_len: int, block: int, canvas_length: int) -> torch.Tensor:
    """1 on the prompt and canvases ``0..block-1``, 0 on the drawn block and after."""
    mask = torch.zeros(int(encoder_len), dtype=torch.long)
    mask[: int(prompt_len) + int(block) * int(canvas_length)] = 1
    return mask


def _build_diffusion_gemma_decoder_targets(
    answer_ids: torch.Tensor,
    answer_labels: torch.Tensor,
    encoder_ids: torch.Tensor,
    canvas_length: int,
    vocab_size: int,
    noise_eps: float,
    eos_token_id: int,
    blocks_in_encoder: int,
    compute_all_canvas_df_loss: bool,
    sample_key: bytes,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the decoder canvas(es) and the matching encoder-side masks."""
    encoder_len = int(encoder_ids.numel())
    n_answer = int(blocks_in_encoder) * int(canvas_length)
    prompt_len = encoder_len - n_answer if blocks_in_encoder > 0 else encoder_len
    if compute_all_canvas_df_loss and blocks_in_encoder > 0:
        block_ids = list(range(blocks_in_encoder))
    elif blocks_in_encoder > 0:
        block_generator = dllm_noise_generator(sample_key, -1)
        block_ids = [int(torch.randint(0, blocks_in_encoder, (), generator=block_generator))]
    else:
        block_ids = [0]

    scale = (1.0 / len(block_ids)) if compute_all_canvas_df_loss else 1.0
    canvases, labels, weights, masks = [], [], [], []
    for block in block_ids:
        start = block * canvas_length
        canvas, canvas_labels, loss_weight = _build_diffusion_gemma_canvas(
            answer_ids[start : start + canvas_length],
            answer_labels[start : start + canvas_length],
            canvas_length,
            vocab_size,
            noise_eps,
            dllm_noise_generator(sample_key, block),
            eos_token_id,
        )
        canvases.append(canvas)
        labels.append(canvas_labels)
        weights.append(loss_weight * scale)
        masks.append(_decoder_context_mask_for_block(encoder_len, prompt_len, block, canvas_length))

    encoder_prompt_mask = torch.zeros(encoder_len, dtype=torch.bool)
    encoder_prompt_mask[:prompt_len] = True
    if len(block_ids) == 1:
        return canvases[0], labels[0], weights[0], masks[0], encoder_prompt_mask
    return torch.stack(canvases), torch.stack(labels), torch.stack(weights), torch.stack(masks), encoder_prompt_mask


def process_diffusion_gemma_example(
    example: dict[str, Any],
    chat_template: Any = None,
    tokenizer: PreTrainedTokenizer | None = None,
    max_seq_len: int = 2048,
    canvas_length: int = 256,
    max_canvases: int = 8,
    vocab_size: int | None = None,
    noise_eps: float = 1e-3,
    pad_token_id: int = 0,
    eos_token_id: int = 1,
    text_keys: str | list[str] = "messages",
    canvas_start: int = 0,
    compute_all_canvas_df_loss: bool = False,
    corruption_seed: int = 0,
    corruption_epoch: int | DllmCorruptionEpoch = 0,
    **kwargs: Any,
) -> list[dict[str, torch.Tensor]]:
    """Build one text-only block-diffusion training sample for DiffusionGemma."""
    del tokenizer, kwargs
    if vocab_size is None:
        raise ValueError("`vocab_size` is required to sample uniform corruption noise.")

    if isinstance(text_keys, str):
        text_example = example[text_keys]
    elif isinstance(text_keys, list):
        for key in text_keys:
            if key in example:
                text_example = example[key]
                break
        else:
            raise ValueError(f"None of the keys {text_keys} are found in the example.")
    else:
        raise ValueError(f"text_keys must be a string or a list of strings, but got {type(text_keys)}")

    if chat_template is None:
        raise ValueError("`chat_template` is required for the diffusion_gemma data transform.")

    tokenized = chat_template.encode_messages(text_example, max_seq_len=sys.maxsize)
    input_ids = torch.tensor(tokenized["input_ids"], dtype=torch.long)
    labels = torch.tensor(tokenized["labels"], dtype=torch.long)

    supervised = (labels != IGNORE_INDEX).nonzero(as_tuple=True)[0]
    answer_start = int(supervised[0]) if supervised.numel() else int(input_ids.numel())
    answer_ids = input_ids[answer_start:]
    answer_labels = labels[answer_start:]
    prompt_ids, answer_ids, answer_labels = _shift_answer_to_canvas_start(
        input_ids[:answer_start], answer_ids, answer_labels, canvas_start
    )
    answer_ids, answer_labels = _pad_answer_to_canvas_grid(
        answer_ids, answer_labels, canvas_length, eos_token_id, max_canvases
    )

    encoder_ids, blocks_in_encoder = _strict_encoder_layout(
        prompt_ids,
        answer_ids,
        canvas_length,
        max_canvases,
        max_seq_len,
        truncate_prompt=True,
    )
    if encoder_ids.numel() == 0:
        encoder_ids = torch.full((1,), pad_token_id, dtype=torch.long)
        blocks_in_encoder = 0

    canvas, canvas_labels, loss_weight, decoder_context_mask, encoder_prompt_mask = (
        _build_diffusion_gemma_decoder_targets(
            answer_ids,
            answer_labels,
            encoder_ids,
            canvas_length,
            vocab_size,
            noise_eps,
            eos_token_id,
            blocks_in_encoder,
            compute_all_canvas_df_loss,
            dllm_sample_key(corruption_seed, corruption_epoch, encoder_ids),
        )
    )
    return [
        {
            "input_ids": encoder_ids,
            "attention_mask": torch.ones(encoder_ids.numel(), dtype=torch.long),
            "decoder_context_mask": decoder_context_mask,
            "encoder_prompt_mask": encoder_prompt_mask,
            "decoder_input_ids": canvas,
            "labels": canvas_labels,
            "loss_weight": loss_weight,
        }
    ]


def _diffusion_gemma_num_canvases(feature: dict[str, torch.Tensor]) -> int:
    decoder_input_ids = feature["decoder_input_ids"]
    if decoder_input_ids.ndim == 1:
        return 1
    if decoder_input_ids.ndim == 2:
        return int(decoder_input_ids.shape[0])
    raise ValueError(
        "`decoder_input_ids` must be `(canvas_length,)` or `(num_canvases, canvas_length)`, "
        f"got shape {tuple(decoder_input_ids.shape)}."
    )


def _as_canvas_stack(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.unsqueeze(0) if tensor.ndim == 1 else tensor


def _diffusion_gemma_parts(
    feature: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Canonicalize one feature to ``(ids, prompt_mask, canvases, labels, weight, context)``."""
    ids = feature["input_ids"]
    length = int(ids.numel())
    prompt_mask = feature.get("encoder_prompt_mask", torch.zeros_like(ids, dtype=torch.bool))
    if int(prompt_mask.numel()) != length:
        raise ValueError(
            f"`encoder_prompt_mask` must be the same length as `input_ids` ({length}), got {int(prompt_mask.numel())}."
        )
    canvases = _as_canvas_stack(feature["decoder_input_ids"])
    canvas_labels = _as_canvas_stack(feature["labels"])
    canvas_weight = _as_canvas_stack(feature["loss_weight"])
    if canvas_labels.shape != canvases.shape or canvas_weight.shape != canvases.shape:
        raise ValueError(
            "`labels` and `loss_weight` must match `decoder_input_ids` "
            f"{tuple(canvases.shape)}, got {tuple(canvas_labels.shape)} and {tuple(canvas_weight.shape)}."
        )
    context = _as_canvas_stack(feature["decoder_context_mask"])
    if int(context.shape[-1]) != length:
        raise ValueError(
            f"`decoder_context_mask` must be the same length as `input_ids` ({length}), got {int(context.shape[-1])}."
        )
    if int(context.shape[0]) != int(canvases.shape[0]):
        raise ValueError(
            "`decoder_context_mask` must have one row per canvas "
            f"({int(canvases.shape[0])}), got {int(context.shape[0])}."
        )
    return ids, prompt_mask.bool(), canvases, canvas_labels, canvas_weight, context


def _pad_canvas_stack(tensor: torch.Tensor, max_canvases: int, value: float | int) -> torch.Tensor:
    extra = max_canvases - int(tensor.shape[0])
    if extra <= 0:
        return tensor
    return F.pad(tensor, (0, 0, 0, extra), value=value)


@dataclass
class DiffusionGemmaCollator(DataCollator):
    """Batching collator for DiffusionGemma's encoder-prompt / decoder-canvas layout."""

    pad_token_id: int = 0
    pack_samples: bool = False
    sp_size: int = 1

    def __post_init__(self):
        if self.sp_size > 1 and not self.pack_samples:
            raise ValueError(
                f"`sp_size` is {self.sp_size} but `pack_samples` is off. Sequence parallelism shards "
                "the encoder row, and the padded path has one row per sample with its length set by "
                "the longest prompt in the batch. Set `canvas_batching: flat_seq_pack`."
            )

    def __call__(self, features: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        if not features:
            raise ValueError("DiffusionGemmaCollator received an empty feature list")

        if self.pack_samples:
            return self._packed_batch(features)

        valid_examples = [float(feature["loss_weight"].sum()) > 0 for feature in features]
        num_supervised_examples = sum(valid_examples)
        max_canvases = max(_diffusion_gemma_num_canvases(feature) for feature in features)
        prompt_len = max(int(f["input_ids"].numel()) for f in features)
        input_ids, attention_mask, encoder_prompt_mask, mm_token_type_ids = [], [], [], []
        decoder_input_ids, labels, loss_weight, decoder_context = [], [], [], []
        for feature in features:
            ids, prompt_mask, canvases, canvas_labels, canvas_weight, context = _diffusion_gemma_parts(feature)
            pad = prompt_len - int(ids.numel())
            input_ids.append(F.pad(ids, (pad, 0), value=self.pad_token_id))
            attention_mask.append(F.pad(torch.ones_like(ids), (pad, 0), value=0))
            encoder_prompt_mask.append(F.pad(prompt_mask, (pad, 0), value=False))
            if "mm_token_type_ids" in feature:
                mm_token_type_ids.append(F.pad(feature["mm_token_type_ids"], (pad, 0), value=0))
            context = torch.stack([F.pad(row, (pad, 0), value=0) for row in context])
            decoder_input_ids.append(_pad_canvas_stack(canvases, max_canvases, 0))
            labels.append(_pad_canvas_stack(canvas_labels, max_canvases, IGNORE_INDEX))
            loss_weight.append(_pad_canvas_stack(canvas_weight, max_canvases, 0))
            decoder_context.append(_pad_canvas_stack(context, max_canvases, 0))

        stacked_canvases = torch.stack(decoder_input_ids)
        stacked_context = torch.stack(decoder_context).bool()
        if max_canvases == 1:
            stacked_canvases = stacked_canvases.squeeze(1)
            stacked_labels = torch.stack(labels).squeeze(1)
            stacked_weight = torch.stack(loss_weight).squeeze(1)
            stacked_context = stacked_context.squeeze(1)
        else:
            stacked_labels = torch.stack(labels)
            stacked_weight = torch.stack(loss_weight)
        canvas_length = stacked_canvases.shape[-1]
        batch = {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
            "encoder_prompt_mask": torch.stack(encoder_prompt_mask),
            "decoder_input_ids": stacked_canvases,
            "labels": stacked_labels,
            "loss_weight": stacked_weight,
            "decoder_attention_mask": F.pad(stacked_context, (0, canvas_length), value=True),
            "encoder_ar_row_weight": torch.tensor([1.0 if ok else 0.0 for ok in valid_examples], dtype=torch.float32),
            "num_supervised_examples": torch.tensor(num_supervised_examples, dtype=torch.long),
        }

        if mm_token_type_ids:
            if len(mm_token_type_ids) != len(features):
                raise ValueError(
                    "Some samples carry `mm_token_type_ids` and some do not; the encoder needs the tag "
                    "for the whole batch or none of it."
                )
            batch["mm_token_type_ids"] = torch.stack(mm_token_type_ids)
        for key in ("pixel_values", "image_position_ids"):
            tensors = [f[key] for f in features if key in f]
            if tensors:
                batch[key] = torch.cat(tensors, dim=0)
        return batch

    def _packed_batch(self, features: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """One row for the whole batch: encoder tokens concatenated, canvases stacked."""
        lengths: list[int] = []
        ids_parts, position_parts, prompt_parts = [], [], []
        canvas_parts, label_parts, weight_parts, context_parts = [], [], [], []
        for feature in features:
            for key in ("mm_token_type_ids", "pixel_values", "image_position_ids"):
                if key in feature:
                    raise ValueError(
                        f"`pack_samples` cannot pack `{key}`: the packed encoder runs varlen attention "
                        "kernels that carry no image block boundaries. Pack text-only data, or leave `pack_samples` off."
                    )
            ids, prompt_mask, canvases, canvas_labels, canvas_weight, context = _diffusion_gemma_parts(feature)
            lengths.append(int(ids.numel()))
            ids_parts.append(ids)
            position_parts.append(torch.arange(lengths[-1], dtype=torch.long, device=ids.device))
            prompt_parts.append(prompt_mask)
            canvas_parts.append(canvases)
            label_parts.append(canvas_labels)
            weight_parts.append(canvas_weight)
            context_parts.append(context)

        pad_size = -sum(lengths) % self.sp_size if self.sp_size > 1 else 0
        if pad_size:
            template = ids_parts[0]
            ids_parts.append(torch.full((pad_size,), self.pad_token_id, dtype=template.dtype, device=template.device))
            position_parts.append(torch.arange(pad_size, dtype=torch.long, device=template.device))
            prompt_parts.append(torch.zeros(pad_size, dtype=prompt_parts[0].dtype, device=template.device))

        total = sum(lengths) + pad_size
        rows, start = [], 0
        for length, context in zip(lengths, context_parts):
            rows.append(F.pad(context.bool(), (start, total - start - length), value=False))
            start += length
        packed_context = torch.cat(rows, dim=0)
        canvas_length = int(canvas_parts[0].shape[-1])
        template = ids_parts[0]
        attention_mask = torch.ones(1, total, dtype=template.dtype, device=template.device)
        attention_mask[:, total - pad_size :] = 0
        valid_examples = [float(feature["loss_weight"].sum()) > 0 for feature in features]
        ar_row_weights = [1.0 if ok else 0.0 for ok in valid_examples]
        if pad_size:
            ar_row_weights.append(0.0)
        return {
            "input_ids": torch.cat(ids_parts).unsqueeze(0),
            "position_ids": torch.cat(position_parts).unsqueeze(0),
            "attention_mask": attention_mask,
            "encoder_prompt_mask": torch.cat(prompt_parts).unsqueeze(0),
            "decoder_input_ids": torch.cat(canvas_parts).unsqueeze(0),
            "labels": torch.cat(label_parts).unsqueeze(0),
            "loss_weight": torch.cat(weight_parts).unsqueeze(0),
            "decoder_attention_mask": F.pad(packed_context, (0, canvas_length), value=True).unsqueeze(0),
            "encoder_ar_row_weight": torch.tensor(ar_row_weights, dtype=torch.float32),
            "num_supervised_examples": torch.tensor(sum(valid_examples), dtype=torch.long),
        }


class DiffusionGemmaTextEncoderPreprocessor(ModulePreprocessorBase):
    """Block-diffusion canvas construction for one DiffusionGemma sample, on CPU."""

    def __init__(
        self,
        chat_template: Any,
        tokenizer: Any,
        *,
        canvas_length: int,
        max_canvases: int,
        vocab_size: int,
        max_seq_len: int,
        text_keys: str | list[str] = "messages",
        noise_eps: float = 1e-3,
        pad_token_id: int = 0,
        eos_token_id: int = 1,
        canvas_start: int = 0,
        compute_all_canvas_df_loss: bool = False,
        corruption_seed: int = 0,
        processor: Any = None,
    ) -> None:
        self._chat_template = chat_template
        self._tokenizer = tokenizer
        self._processor = processor
        self._canvas_length = canvas_length
        self._max_canvases = max_canvases
        self._vocab_size = vocab_size
        self._max_seq_len = max_seq_len
        self._text_keys = text_keys
        self._noise_eps = noise_eps
        self._pad_token_id = pad_token_id
        self._eos_token_id = eos_token_id
        self._canvas_start = canvas_start
        self._compute_all_canvas_df_loss = compute_all_canvas_df_loss
        self._corruption_seed = corruption_seed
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
    ) -> DiffusionGemmaTextEncoderPreprocessor:
        import os

        overrides = dict(config_overrides or {})
        del kwargs
        processor = None
        if os.path.isfile(os.path.join(module_path, "processor_config.json")):
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(module_path)
            tokenizer = processor.tokenizer
        else:
            tokenizer = build_tokenizer(module_path)
        overrides.pop("chat_template", None)
        chat_template = DiffusionGemmaChatTemplate(tokenizer)

        from transformers import PretrainedConfig

        config_dict, _ = PretrainedConfig.get_config_dict(module_path)
        text_config = config_dict.get("text_config") or {}

        def _pick(key: str, default: Any) -> Any:
            value = overrides.pop(key, None)
            if value is not None:
                return value
            return text_config.get(key, config_dict.get(key, default))

        def _first_eos(value: Any) -> int:
            if isinstance(value, (list, tuple)):
                value = value[0] if value else 1
            return int(value) if value is not None else 1

        return cls(
            chat_template,
            tokenizer,
            canvas_length=int(_pick("canvas_length", 256)),
            max_canvases=int(_pick("max_canvases", 8)),
            vocab_size=int(_pick("vocab_size", 262144)),
            max_seq_len=int(overrides.pop("max_seq_len", 2048)),
            text_keys=overrides.pop("text_keys", "messages"),
            noise_eps=float(overrides.pop("noise_eps", 1e-3)),
            pad_token_id=int(_pick("pad_token_id", 0)),
            eos_token_id=_first_eos(_pick("eos_token_id", 1)),
            canvas_start=int(_pick("canvas_start", 0)),
            compute_all_canvas_df_loss=bool(_pick("compute_all_canvas_df_loss", False)),
            corruption_seed=int(_pick("corruption_seed", 0)),
            processor=processor,
        )

    def preprocess_conversations(
        self, conversation_list: list[list[Any]], inference: bool = False, **kwargs: Any
    ) -> None:
        if inference:
            self._encode_for_inference(conversation_list)
            return
        corruption_epoch = kwargs.get("mask_epoch", int(self._shared_epoch.item()))
        for index, sample in enumerate(conversation_list):
            messages = [
                {"role": getattr(item, "role", "user"), "content": getattr(item, "value", "")}
                for item in sample
                if getattr(item, "type", None) == "text"
            ]
            if not messages:
                continue
            (processed,) = process_diffusion_gemma_example(
                {"messages": messages},
                chat_template=self._chat_template,
                tokenizer=self._tokenizer,
                max_seq_len=self._max_seq_len,
                canvas_length=self._canvas_length,
                max_canvases=self._max_canvases,
                vocab_size=self._vocab_size,
                noise_eps=self._noise_eps,
                pad_token_id=self._pad_token_id,
                eos_token_id=self._eos_token_id,
                text_keys=self._text_keys,
                canvas_start=self._canvas_start,
                compute_all_canvas_df_loss=self._compute_all_canvas_df_loss,
                corruption_seed=self._corruption_seed,
                corruption_epoch=corruption_epoch,
            )
            item = ConversationItem(type="text", value=processed, role="assistant")
            item.meta["_omni_token_len"] = int(processed["input_ids"].numel())
            conversation_list[index] = [item]

    def _encode_for_inference(self, conversation_list: list[list[Any]]) -> None:
        for index, sample in enumerate(conversation_list):
            content: list[dict[str, Any]] = []
            for item in sample:
                if getattr(item, "type", None) == "image":
                    content.append({"type": "image", "image": _to_pil(item.value)})
                elif getattr(item, "type", None) == "text":
                    content.append({"type": "text", "text": getattr(item, "value", "")})
            if not content:
                continue
            encoder = self._processor if self._processor is not None else self._chat_template.tokenizer
            encoded = encoder.apply_chat_template(
                [{"role": "user", "content": content}],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            processed = {k: v for k, v in encoded.items() if k != "token_type_ids"}
            item = ConversationItem(type="text", value=processed, role="assistant")
            item.meta["_omni_token_len"] = int(processed["input_ids"].numel())
            conversation_list[index] = [item]


def _to_pil(value: Any) -> Any:
    from PIL import Image

    if isinstance(value, torch.Tensor):
        return Image.fromarray(value.permute(1, 2, 0).contiguous().cpu().numpy())
    return value


__all__ = [
    "DiffusionGemmaChatTemplate",
    "DiffusionGemmaCollator",
    "DiffusionGemmaTextEncoderPreprocessor",
    "_build_diffusion_gemma_decoder_targets",
    "dllm_sample_key",
    "process_diffusion_gemma_example",
]
