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

from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Sequence, Union

import torch

from veomni.utils.constants import AUDIO_INPUT_INDEX, IGNORE_INDEX, IMAGE_INPUT_INDEX, VIDEO_INPUT_INDEX
from veomni.utils.registry import Registry


if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer, ProcessorMixin

    from .chat_template import ChatTemplate


DATA_TRANSFORM_REGISTRY = Registry("DataTransform")


def _replace_gemma3_image_tokens(text: str, processor: "ProcessorMixin", num_crops: torch.Tensor, image_count: int):
    """Expand each original Gemma 3 image placeholder exactly once."""
    text_parts = text.split(processor.boi_token)
    if len(text_parts) != image_count + 1:
        raise ValueError(
            f"Gemma 3 chat template produced {len(text_parts) - 1} image placeholders for {image_count} images."
        )

    replacements = [
        processor.replace_image_token({"num_crops": num_crops}, image_idx) for image_idx in range(image_count)
    ]
    return text_parts[0] + "".join(
        replacement + suffix for replacement, suffix in zip(replacements, text_parts[1:], strict=True)
    )


def _get_exact_token_id(tokenizer: "PreTrainedTokenizer", token: str, fallback_token: str | None = None) -> int:
    candidates = (token,) if fallback_token is None else (token, fallback_token)
    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    for candidate in candidates:
        token_id = tokenizer.convert_tokens_to_ids(candidate)
        if token_id is not None and token_id != unk_token_id:
            return token_id

    token_names = " or ".join(candidates)
    raise ValueError(f"Cannot find token ({token_names}) in tokenizer vocab.")


def _prepare_vlm_media_inputs(
    sample: Dict[str, Any], processor: "ProcessorMixin", **kwargs
) -> tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Any]:
    """Load and tensorize image/video inputs through a model's HF processor."""
    from .multimodal.image_utils import fetch_images
    from .multimodal.video_utils import fetch_videos_metadata

    image_inputs, video_inputs = {}, {}
    video_metadata = None

    if sample.get("images"):
        images = fetch_images(sample["images"], **kwargs)
        image_inputs = processor.image_processor(images=images, return_tensors="pt")

    if sample.get("videos"):
        video_kwargs = kwargs
        if "min_frames" not in kwargs:
            video_processor = getattr(processor, "video_processor", None)
            temporal_patch_size = getattr(video_processor, "temporal_patch_size", None)
            if temporal_patch_size:
                # Qwen-VL video processors reject frame counts below the temporal patch
                # grid. A floor pads short clips while leaving valid frame counts to the
                # processor, which pads odd counts itself during patchification.
                video_kwargs = {**kwargs, "min_frames": temporal_patch_size}
        videos, metadata, _, _ = fetch_videos_metadata(sample["videos"], **video_kwargs)
        video_inputs = processor.video_processor(
            videos=videos,
            video_metadata=metadata,
            do_sample_frames=False,
            return_tensors="pt",
            return_metadata=True,
        )
        video_metadata = video_inputs.pop("video_metadata", None)

    return image_inputs, video_inputs, video_metadata


def build_data_transform(transform_name: str, **kwargs) -> Callable:
    return partial(DATA_TRANSFORM_REGISTRY[transform_name], **kwargs)


def split_into_chunks(sequence: Sequence[int], chunk_size: int) -> List[List[int]]:
    """
    Splits a long sequence into chunks.
    """
    total_len = len(sequence)
    chunks = []
    for i in range(0, total_len, chunk_size):
        chunks.append(sequence[i : i + chunk_size])

    return chunks


@DATA_TRANSFORM_REGISTRY.register("plaintext")
def process_plaintext_example(
    example: Dict[str, Any],
    tokenizer: "PreTrainedTokenizer",
    max_seq_len: int,
    text_keys: Union[str, List[str]] = "content_split",
    **kwargs,
) -> List[Dict[str, "torch.Tensor"]]:
    examples = []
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

    tokens = tokenizer.encode(text_example, add_special_tokens=False) + [tokenizer.eos_token_id]
    for input_ids in split_into_chunks(tokens, max_seq_len):
        examples.append(
            {
                "input_ids": torch.tensor(input_ids),
                "attention_mask": torch.tensor([1] * len(input_ids)),
                "labels": torch.tensor(input_ids),
            }
        )

    return examples


@DATA_TRANSFORM_REGISTRY.register("conversation")
def process_conversation_example(
    example: Dict[str, Any],
    chat_template: "ChatTemplate",
    max_seq_len: int,
    text_keys: Union[str, List[str]] = "messages",
    *,
    template_kwargs: Dict[str, Any] | None = None,
    **kwargs,
) -> List[Dict[str, "torch.Tensor"]]:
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

    tokenized_example = chat_template.encode_messages(text_example, max_seq_len=max_seq_len, **(template_kwargs or {}))
    tokenized_example = {k: torch.tensor(v) for k, v in tokenized_example.items()}
    return [tokenized_example]


def _encode_with_offsets(tokenizer, text):
    """Return ``(input_ids, offset_mapping)`` for fast tokenizers, else ``(None, None)``."""
    try:
        encoded = tokenizer(text, add_special_tokens=True, return_offsets_mapping=True)
    except (TypeError, NotImplementedError, ValueError):
        return None, None
    if not hasattr(encoded, "get"):
        return None, None
    input_ids = encoded.get("input_ids")
    offset_mapping = encoded.get("offset_mapping")
    if input_ids is None or offset_mapping is None:
        return None, None
    if hasattr(input_ids, "tolist"):
        input_ids = input_ids.tolist()
    if hasattr(offset_mapping, "tolist"):
        offset_mapping = offset_mapping.tolist()
    if input_ids and isinstance(input_ids[0], (list, tuple)):
        if len(input_ids) != 1:
            return None, None
        input_ids = input_ids[0]
    if (
        offset_mapping
        and isinstance(offset_mapping[0], (list, tuple))
        and offset_mapping[0]
        and isinstance(offset_mapping[0][0], (list, tuple))
    ):
        if len(offset_mapping) != 1:
            return None, None
        offset_mapping = offset_mapping[0]
    if len(input_ids) != len(offset_mapping):
        return None, None
    try:
        offsets = [(int(start), int(end)) for start, end in offset_mapping]
    except (TypeError, ValueError):
        return None, None
    return list(input_ids), offsets


@DATA_TRANSFORM_REGISTRY.register("dpo")
def process_dpo_example(
    example: Dict[str, Any],
    chat_template: "ChatTemplate" = None,
    tokenizer: "PreTrainedTokenizer" = None,
    max_seq_len: int = 2048,
    **kwargs,
) -> List[Dict[str, "torch.Tensor"]]:
    """Process a DPO preference pair into a single flat sample.

    Chosen and rejected sequences are concatenated into one 1-D tensor with
    ``position_ids`` that reset at the boundary so that flash-attention treats
    them as two independent sequences.  This format is directly compatible with
    ``MainCollator`` (packing + SP) — no DPO-specific collator is needed.

    Supported input formats:
      1. Conversation: {"chosen": [messages...], "rejected": [messages...]}
      2. Plaintext with prompt: {"prompt": str, "chosen": str, "rejected": str}

    Returns:
        A list with one dict.  Each value is a 1-D tensor of length
        ``len_chosen + len_rejected``.  Keys: ``input_ids``, ``attention_mask``,
        ``labels``, ``position_ids``.
    """
    chosen_raw = example["chosen"]
    rejected_raw = example["rejected"]

    if isinstance(chosen_raw, list):
        assert chat_template is not None, "chat_template is required for conversation-format DPO data"
        chosen_tok = chat_template.encode_messages(chosen_raw, max_seq_len=max_seq_len)
        rejected_tok = chat_template.encode_messages(rejected_raw, max_seq_len=max_seq_len)
    else:
        assert tokenizer is not None, "tokenizer is required for plaintext-format DPO data"
        prompt = example.get("prompt", "")
        chosen_text = prompt + chosen_raw
        rejected_text = prompt + rejected_raw

        chosen_ids, chosen_offsets = _encode_with_offsets(tokenizer, chosen_text)
        rejected_ids, rejected_offsets = _encode_with_offsets(tokenizer, rejected_text)
        chosen_raw_ids = rejected_raw_ids = None
        if chosen_ids is None:
            chosen_raw_ids = tokenizer.encode(chosen_text, add_special_tokens=True)
            chosen_ids = chosen_raw_ids
        if rejected_ids is None:
            rejected_raw_ids = tokenizer.encode(rejected_text, add_special_tokens=True)
            rejected_ids = rejected_raw_ids

        def decode_ids(ids, keep_specials=False):
            decode = getattr(tokenizer, "decode", None)
            if not callable(decode):
                raise ValueError(
                    "plaintext DPO tokenization requires a tokenizer supporting "
                    "return_offsets_mapping=True or decode() to locate the response boundary"
                )
            skip_special_tokens = not keep_specials
            try:
                try:
                    return decode(
                        ids,
                        skip_special_tokens=skip_special_tokens,
                        clean_up_tokenization_spaces=False,
                    )
                except TypeError:
                    try:
                        return decode(ids, skip_special_tokens=skip_special_tokens)
                    except TypeError:
                        return decode(ids)
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(
                    "plaintext DPO tokenization requires a tokenizer supporting "
                    "return_offsets_mapping=True or a decodable tokenizer"
                ) from exc

        def encode_without_specials(text):
            try:
                return tokenizer.encode(text, add_special_tokens=False)
            except TypeError:
                return None

        def automatic_prefix_len(text, raw_ids):
            content_ids = encode_without_specials(text)
            if not content_ids or len(content_ids) > len(raw_ids):
                return 0
            for start in range(len(raw_ids) - len(content_ids) + 1):
                if list(raw_ids[start : start + len(content_ids)]) == list(content_ids):
                    return start
            return 0

        prompt_content_ids = []
        chosen_auto_prefix = rejected_auto_prefix = 0
        if chosen_offsets is None or rejected_offsets is None:
            prompt_content_ids = encode_without_specials(prompt) if prompt else []
            if prompt_content_ids is None:
                prompt_content_ids = []
            if chosen_offsets is None:
                chosen_auto_prefix = automatic_prefix_len(chosen_text, chosen_raw_ids)
            if rejected_offsets is None:
                rejected_auto_prefix = automatic_prefix_len(rejected_text, rejected_raw_ids)
        chosen_ids = chosen_ids[:max_seq_len]
        rejected_ids = rejected_ids[:max_seq_len]
        chosen_offsets = chosen_offsets[:max_seq_len] if chosen_offsets is not None else None
        rejected_offsets = rejected_offsets[:max_seq_len] if rejected_offsets is not None else None

        prompt_ids = None
        if chosen_offsets is None or rejected_offsets is None:
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=True) if prompt else []
        eos_token_id = getattr(tokenizer, "eos_token_id", None)

        special_token_cache = {}

        def token_is_skipped_special(token_id):
            if token_id not in special_token_cache:
                kept = decode_ids([token_id], keep_specials=True)
                skipped = decode_ids([token_id], keep_specials=False)
                special_token_cache[token_id] = skipped == "" and bool(kept)
            return special_token_cache[token_id]

        def prompt_prefix_len(ids):
            # The separately encoded prompt can carry trailing special tokens
            # (e.g. EOS) that the full prompt+response encoding only places at
            # the end, so its length is not the response boundary. Match the
            # full encoding against it instead.
            boundary = 0
            while boundary < len(ids) and boundary < len(prompt_ids) and ids[boundary] == prompt_ids[boundary]:
                boundary += 1
            return boundary

        def decoded_reaches_response(decoded, prompt_text):
            """Return True once a decoded prefix includes response text."""
            common = 0
            limit = min(len(decoded), len(prompt_text))
            while common < limit and decoded[common] == prompt_text[common]:
                common += 1
            if common == len(prompt_text):
                # Any text beyond the prompt, including a trailing replacement
                # character from an incomplete response byte, starts the response.
                return len(decoded) > len(prompt_text)
            if common == len(decoded):
                # The prefix decoded cleanly and is still inside the prompt.
                return False
            # A trailing replacement character can represent an incomplete
            # prompt character; keep masking while the prompt has more text.
            return not all(char == "\ufffd" for char in decoded[common:])

        def labels_for(ids, offsets, full_text, auto_prefix_len):
            if offsets is not None:
                has_response = len(full_text) > len(prompt)
                labels = []
                for index, (token_id, (start, end)) in enumerate(zip(ids, offsets)):
                    is_response = end > len(prompt)
                    if (
                        not is_response
                        and has_response
                        and eos_token_id is not None
                        and token_id == eos_token_id
                        and start == end == 0
                        and index == len(ids) - 1
                        and index > 0
                    ):
                        # Fast tokenizers report inserted EOS as a (0, 0)
                        # offset at the end; leading BOS can share its id.
                        is_response = True
                    labels.append(token_id if is_response else IGNORE_INDEX)
                return labels
            if len(full_text) <= len(prompt):
                return [IGNORE_INDEX] * len(ids)
            # Decoded-prefix alignment is only valid when decoding reproduces
            # the source text. Keep special-token literals in the round trip
            # and encode the prompt without auto-added BOS/EOS.
            if decode_ids(prompt_content_ids, keep_specials=True) != prompt:
                raise ValueError(
                    "plaintext DPO tokenization requires a tokenizer supporting return_offsets_mapping=True "
                    "or a reversible decode() that reproduces the prompt text for response-boundary alignment"
                )
            boundary = prompt_prefix_len(ids)
            boundary = max(boundary, min(auto_prefix_len, len(ids)))
            for index in range(boundary, len(ids)):
                if token_is_skipped_special(ids[index]):
                    # Automatic prefix tokens were skipped above; any further
                    # skipped special token is a response literal or inserted EOS.
                    boundary = index
                    break
                decoded = decode_ids(ids[: index + 1])
                if decoded_reaches_response(decoded, prompt):
                    boundary = index
                    break
            else:
                boundary = len(ids)
            return [IGNORE_INDEX] * boundary + ids[boundary:]

        chosen_tok = {
            "input_ids": chosen_ids,
            "attention_mask": [1] * len(chosen_ids),
            "labels": labels_for(chosen_ids, chosen_offsets, chosen_text, chosen_auto_prefix),
        }
        rejected_tok = {
            "input_ids": rejected_ids,
            "attention_mask": [1] * len(rejected_ids),
            "labels": labels_for(rejected_ids, rejected_offsets, rejected_text, rejected_auto_prefix),
        }

    def _to_tensor(v):
        return v if isinstance(v, torch.Tensor) else torch.tensor(v)

    c_ids = _to_tensor(chosen_tok["input_ids"])
    r_ids = _to_tensor(rejected_tok["input_ids"])
    c_len = c_ids.shape[-1]
    r_len = r_ids.shape[-1]

    result = {
        "input_ids": torch.cat([c_ids, r_ids]),
        "attention_mask": torch.cat(
            [_to_tensor(chosen_tok["attention_mask"]), _to_tensor(rejected_tok["attention_mask"])]
        ),
        "labels": torch.cat([_to_tensor(chosen_tok["labels"]), _to_tensor(rejected_tok["labels"])]),
        "position_ids": torch.cat([torch.arange(c_len, dtype=torch.int64), torch.arange(r_len, dtype=torch.int64)]),
    }
    return [result]


@DATA_TRANSFORM_REGISTRY.register("classification")
def process_classification_example(
    example: dict[str, Any],
    tokenizer: "PreTrainedTokenizer",
    max_seq_len: int,
    text_keys: Union[str, list[str]] = "text",
    label_key: str = "label",
    **kwargs,
) -> list[dict[str, "torch.Tensor"]]:
    """
    Convert a single raw example into one classification training sample.

    Args:
        example:
            A single record from the dataset. Expected format (minimal):
                {
                    "<text_key>":  str,   # e.g. news article / sentence
                    "<label_key>": int,   # e.g. 0..(num_labels-1)
                    ...                   # other fields are ignored
                }
            By default:
                text_key  = "text"
                label_key = "label"

        tokenizer:
            A HuggingFace tokenizer used to tokenize the input text.

        max_seq_len:
            Maximum sequence length (in tokens). Text longer than this
            will be truncated to the first `max_seq_len` tokens.

        text_keys:
            Keys in `example` that contains the raw input text. If a list, the first key found in `example` will be used.

        label_key:
            Key in `example` that contains the class id. The value should be int-like.

    Returns:
        A list with exactly one sample dict:
            {
                "input_ids":      LongTensor[L],
                "attention_mask": LongTensor[L],
                "labels":         LongTensor[L],
                "position_ids":   LongTensor[L]
            }
    """
    # 1) text
    if isinstance(text_keys, str):
        text = example[text_keys]
    elif isinstance(text_keys, list):
        for key in text_keys:
            if key in example:
                text = example[key]
                break
        else:
            raise ValueError(f"None of the keys {text_keys} are found in the example.")
    else:
        raise ValueError(f"text_keys must be a string or a list of strings, but got {type(text_keys)}")

    # 2) label
    if label_key not in example:
        raise ValueError(f"Missing label key '{label_key}' in example.")
    try:
        label_val = int(example[label_key])
    except Exception as e:
        raise ValueError(f"Label '{example[label_key]}' is not an int-like value.") from e

    # 3) tokenize
    tokens: list[int] = tokenizer.encode(text, add_special_tokens=True)

    # 4) build samples
    examples: list[dict[str, torch.Tensor]] = []

    def build_sample(seq: list[int]) -> dict[str, "torch.Tensor"]:
        L = len(seq)
        token_labels = torch.full((L,), IGNORE_INDEX, dtype=torch.long)
        token_labels[L - 1] = label_val

        sample: dict[str, torch.Tensor] = {
            "input_ids": torch.tensor(seq, dtype=torch.long),
            "attention_mask": torch.ones(len(seq), dtype=torch.long),
            "labels": token_labels,
        }
        sample["position_ids"] = torch.arange(len(seq), dtype=torch.long)
        return sample

    if len(tokens) > max_seq_len:
        tokens = tokens[:max_seq_len]

    examples.append(build_sample(tokens))
    return examples


def _process_sample_qwen_vl_base(
    sample: Dict[str, Any],
    processor: "ProcessorMixin",
    chat_template: "ChatTemplate",
    position_id_func: "Callable",
    **kwargs,
):
    from .multimodal import conv_preprocess

    source = kwargs.get("source_name") or sample.get("source") or sample.get("source_name")

    if "conversations" in sample and sample["conversations"] is not None and len(sample["conversations"]) > 0:
        conversations = sample["conversations"]
    else:
        conversations = sample
    conversations = conv_preprocess(source, conversations, **kwargs)

    token_num_inputs = {}
    image_inputs, video_inputs, video_metadata = _prepare_vlm_media_inputs(sample, processor, **kwargs)
    image_grid_thw = image_inputs["image_grid_thw"] if image_inputs else None
    video_grid_thw = video_inputs["video_grid_thw"] if video_inputs else None

    if image_grid_thw is not None:
        merge_length = processor.image_processor.merge_size**2
        image_token_num = image_grid_thw.prod(dim=-1) // merge_length
        token_num_inputs["image"] = image_token_num

    if video_grid_thw is not None:
        merge_length = processor.video_processor.merge_size**2
        video_token_num = video_grid_thw.prod(dim=-1) // merge_length
        token_num_inputs["video"] = video_token_num

    # Encoding
    encode_kwargs = {}
    if video_metadata is not None:
        encode_kwargs["video_metadata"] = video_metadata

    tokenized_example = chat_template.encode_messages(conversations, token_num_inputs, **encode_kwargs)

    tokenized_example = {
        k: (v if isinstance(v, torch.Tensor) else torch.tensor(v)) for k, v in tokenized_example.items()
    }

    input_ids = tokenized_example["input_ids"]
    attention_mask = tokenized_example["attention_mask"]

    # Masks and Token Types
    tokenized_example["image_mask"] = input_ids == IMAGE_INPUT_INDEX
    tokenized_example["video_mask"] = input_ids == VIDEO_INPUT_INDEX

    # Position IDs
    position_id_func_kwargs = {
        "input_ids": input_ids.unsqueeze(0),
        "image_grid_thw": image_grid_thw,
        "video_grid_thw": video_grid_thw,
        "attention_mask": attention_mask.unsqueeze(0),
    }
    # Qwen2.5-VL spaces video frames in temporal RoPE by the seconds each temporal
    # grid covers. Mirror Qwen2_5_VLProcessor: the frames are already sampled, so
    # the effective rate is VideoMetadata.sampled_fps, not the requested fps.
    if video_metadata is not None and "second_per_grid_ts" in getattr(processor, "model_input_names", ()):
        temporal_patch_size = processor.video_processor.temporal_patch_size
        position_id_func_kwargs["second_per_grid_ts"] = torch.tensor(
            [temporal_patch_size / metadata.sampled_fps for metadata in video_metadata]
        )

    mm_token_type_ids = torch.zeros_like(input_ids)
    mm_token_type_ids[tokenized_example["image_mask"]] = 1
    mm_token_type_ids[tokenized_example["video_mask"]] = 2
    tokenized_example["mm_token_type_ids"] = mm_token_type_ids
    position_id_func_kwargs["mm_token_type_ids"] = mm_token_type_ids.unsqueeze(0)

    position_id_returns = position_id_func(**position_id_func_kwargs)
    # Squeeze position_ids to match the per-sample (no batch dim) convention
    # used everywhere else in this dict.
    position_id_returns["position_ids"] = position_id_returns["position_ids"].squeeze().clone()
    # Only position_ids is propagated into the training feature dict. The
    # rope_deltas position_id_func also returns is generation-only (KV-cache
    # decode); the training forward always receives a precomputed
    # position_ids and never derives or reads rope_deltas.
    tokenized_example["position_ids"] = position_id_returns["position_ids"]

    # Final cleanup
    tokenized_example["input_ids"][tokenized_example["image_mask"]] = 0
    tokenized_example["input_ids"][tokenized_example["video_mask"]] = 0
    tokenized_example.update(image_inputs)
    tokenized_example.update(video_inputs)
    # image_inputs / video_inputs carry the HF processor's CPU `image_grid_thw`
    # / `video_grid_thw` tensors; the collator packs them (DataCollateInfo
    # pack_dim=0) and the model's metadata_collate_func hook derives the ViT
    # metadata from them. No per-sample `.tolist()` sidecar needed here.

    return [tokenized_example]


@DATA_TRANSFORM_REGISTRY.register("qwen2_vl")
@DATA_TRANSFORM_REGISTRY.register("qwen2_5_vl")
@DATA_TRANSFORM_REGISTRY.register("qwen3_vl")
@DATA_TRANSFORM_REGISTRY.register("qwen3_vl_moe")
@DATA_TRANSFORM_REGISTRY.register("qwen3_5")
@DATA_TRANSFORM_REGISTRY.register("qwen3_5_moe")
@DATA_TRANSFORM_REGISTRY.register("qwen4_exp")
@DATA_TRANSFORM_REGISTRY.register("glm5_next")
def process_sample_qwen_vl(
    sample: Dict[str, Any],
    processor: "ProcessorMixin",
    chat_template: "ChatTemplate",
    position_id_func: "Callable",
    **kwargs,
):
    """
    Unified processing function for Qwen-VL series models.
    Automatically determines whether to use mm_token_type_ids based on transformers version.
    """
    return _process_sample_qwen_vl_base(
        sample,
        processor,
        chat_template,
        position_id_func,
        **kwargs,
    )


@DATA_TRANSFORM_REGISTRY.register("qwen4_moe")
def process_sample_qwen4_moe(
    sample: Dict[str, Any],
    chat_template: "ChatTemplate",
    position_id_func: "Callable",
    max_seq_len: int,
    processor: "ProcessorMixin" = None,
    template_kwargs: Dict[str, Any] | None = None,
    **kwargs,
) -> List[Dict[str, "torch.Tensor"]]:
    """Prepare text and image conversations for Qwen4 MoE SFT."""
    if sample.get("videos") or sample.get("audios"):
        raise ValueError("The qwen4_moe SFT data transform supports text and images.")

    image_inputs = {}
    if sample.get("images"):
        image_inputs, _, _ = _prepare_vlm_media_inputs(sample, processor, **kwargs)
    image_grid_thw = image_inputs.get("image_grid_thw")
    if image_grid_thw is not None:
        merge_length = processor.image_processor.merge_size**2
        image_token_counts = (image_grid_thw.prod(dim=-1) // merge_length).tolist()
        template_kwargs = {**(template_kwargs or {}), "image_token_counts": image_token_counts}

    (tokenized_example,) = process_conversation_example(
        sample, chat_template, max_seq_len, template_kwargs=template_kwargs, **kwargs
    )
    input_ids = tokenized_example["input_ids"]
    position = position_id_func(
        input_ids=input_ids.unsqueeze(0),
        image_grid_thw=image_grid_thw,
        attention_mask=tokenized_example["attention_mask"].unsqueeze(0),
    )
    tokenized_example["position_ids"] = position["position_ids"].squeeze(1)
    image_mask = input_ids == IMAGE_INPUT_INDEX
    tokenized_example["image_mask"] = image_mask
    tokenized_example["video_mask"] = torch.zeros_like(image_mask)
    input_ids.masked_fill_(image_mask, 0)
    tokenized_example.update(image_inputs)
    return [tokenized_example]


@DATA_TRANSFORM_REGISTRY.register("minimax_m3_vl")
def process_sample_minimax_m3_vl(
    sample: Dict[str, Any],
    processor: "ProcessorMixin",
    chat_template: "ChatTemplate",
    **kwargs,
):
    """Prepare MiniMax M3 VL image/video inputs and packed 1-D text labels."""
    from .multimodal import conv_preprocess

    source = kwargs.get("source_name") or sample.get("source") or sample.get("source_name")
    if "conversations" in sample and sample["conversations"] is not None and len(sample["conversations"]) > 0:
        conversations = sample["conversations"]
    else:
        conversations = sample
    conversations = conv_preprocess(source, conversations, **kwargs)

    image_inputs, video_inputs, video_metadata = _prepare_vlm_media_inputs(sample, processor, **kwargs)

    tokenized_example = chat_template.encode_messages(
        conversations,
        processor=processor,
        image_inputs=image_inputs,
        video_inputs=video_inputs,
        video_metadata=video_metadata,
    )
    tokenized_example = {
        key: value if isinstance(value, torch.Tensor) else torch.tensor(value)
        for key, value in tokenized_example.items()
    }

    input_ids = tokenized_example["input_ids"]
    image_mask = input_ids == chat_template.image_token_id
    video_mask = input_ids == chat_template.video_token_id
    tokenized_example["image_mask"] = image_mask
    tokenized_example["video_mask"] = video_mask
    tokenized_example["labels"][image_mask | video_mask] = IGNORE_INDEX
    tokenized_example["position_ids"] = torch.arange(input_ids.numel(), dtype=torch.long)
    tokenized_example.update(image_inputs)
    tokenized_example.update(video_inputs)
    return [tokenized_example]


@DATA_TRANSFORM_REGISTRY.register("gemma4")
def process_sample_gemma4(sample, processor, position_id_func, max_seq_len=8192, **kwargs):
    """Expand image and timestamped video tokens before constructing Gemma 4 SFT labels."""
    from .multimodal import conv_preprocess

    turns = sample.get("conversations", sample.get("messages"))
    if not turns:
        raise ValueError("Gemma 4 requires a non-empty conversation.")
    loss_masks = None
    if isinstance(turns[0], dict) and "role" in turns[0]:
        loss_masks = [turn.get("loss_mask") for turn in turns]
        converted = []
        for message in turns:
            parts = message["content"]
            if isinstance(parts, str):
                parts = [{"type": "text", "text": parts}]
            converted.append([message["role"], *((part["type"], part.get("text")) for part in parts)])
        turns = converted
    elif isinstance(turns[0], dict):
        source = kwargs.get("source_name") or sample.get("source") or sample.get("source_name")
        raw_turns = list(turns)
        turns = conv_preprocess(source, turns, **kwargs)
        if source in ("sharegpt4v_sft", "sharegpt4v_captioner_sft") and any(
            turn.get("loss_mask") is not None for turn in raw_turns
        ):
            # sharegpt4v_sft_preprocess drops a leading non-human turn; keep masks aligned.
            if raw_turns and raw_turns[0].get("from") != "human":
                raw_turns = raw_turns[1:]
            if len(raw_turns) != len(turns):
                raise ValueError("Gemma 4 loss_mask alignment requires one output turn per source turn.")
            loss_masks = [turn.get("loss_mask") for turn in raw_turns]

    images, videos, metadata = _prepare_vlm_media_inputs(sample, processor, **kwargs)
    if metadata is not None:
        videos["video_metadata"] = metadata
    tokenizer = processor.tokenizer
    ids = [tokenizer.bos_token_id]
    targets = [IGNORE_INDEX]
    seen = {"image": 0, "video": 0}
    for turn_idx, (role, *parts) in enumerate(turns):
        if role not in ("user", "assistant", "system"):
            raise ValueError(f"Unsupported Gemma 4 role: {role}")
        speaker = "model" if role == "assistant" else role
        prefix = tokenizer.encode(f"{tokenizer.sot_token}{speaker}\n", add_special_tokens=False)
        ids.extend(prefix)
        targets.extend([IGNORE_INDEX] * len(prefix))
        content = []
        for kind, value in parts:
            if kind == "text":
                content.append(value)
            elif kind in seen and role == "user":
                index = seen[kind]
                if index >= len(sample.get(kind + "s") or []):
                    raise ValueError(f"Missing Gemma 4 {kind} input.")
                if kind == "image":
                    content.append(processor.replace_image_token(images, index))
                else:
                    content.append(processor.replace_video_token(videos, index))
                seen[kind] += 1
            else:
                raise ValueError(f"Unsupported Gemma 4 {role} content: {kind}")
        tokens = tokenizer.encode("".join(content) + tokenizer.eot_token, add_special_tokens=False)
        ids.extend(tokens)
        supervise = role == "assistant"
        if loss_masks is not None and loss_masks[turn_idx] is not None:
            supervise = supervise and loss_masks[turn_idx] == 1
        targets.extend(tokens if supervise else [IGNORE_INDEX] * len(tokens))
        newline = tokenizer.encode("\n", add_special_tokens=False)
        ids.extend(newline)
        targets.extend([IGNORE_INDEX] * len(newline))

    if any(n != len(sample.get(k + "s") or []) for k, n in seen.items()):
        raise ValueError("Gemma 4 media counts do not match the conversation.")
    if len(ids) > max_seq_len:
        # Truncation may split a visual block, so skip the sample instead.
        return []
    input_ids = torch.tensor(ids)
    labels = torch.tensor(targets)
    image_mask = input_ids == processor.image_token_id
    video_mask = input_ids == processor.video_token_id
    input_ids[image_mask] = IMAGE_INPUT_INDEX
    input_ids[video_mask] = VIDEO_INPUT_INDEX
    labels[image_mask | video_mask] = IGNORE_INDEX
    if not (labels != IGNORE_INDEX).any():
        raise ValueError("Gemma 4 SFT needs a supervised turn.")
    batch = dict(
        input_ids=input_ids,
        labels=labels,
        attention_mask=torch.ones_like(input_ids),
        position_ids=position_id_func(input_ids=input_ids[None])["position_ids"][0],
        image_mask=image_mask,
        video_mask=video_mask,
        mm_token_type_ids=image_mask.long() + 2 * video_mask.long(),
    )
    for media, key, positions in (
        (images, "pixel_values", "image_position_ids"),
        (videos, "pixel_values_videos", "video_position_ids"),
    ):
        if key in media:
            batch[key] = media[key]
            batch[positions] = media[positions]
    if videos:
        batch["num_frames_per_video"] = torch.as_tensor(videos["num_frames_per_video"])
    return [batch]


@DATA_TRANSFORM_REGISTRY.register("gemma3")
def process_sample_gemma3(
    sample: Dict[str, Any],
    processor: "ProcessorMixin",
    position_id_func: "Callable",
    max_seq_len: int = 8192,
    **kwargs,
):
    """Build a Gemma 3 multimodal SFT sample with assistant-only labels."""
    from .multimodal import conv_preprocess
    from .multimodal.image_utils import fetch_images

    source = kwargs.get("source_name") or sample.get("source") or sample.get("source_name")
    conversations = sample.get("conversations")
    if conversations is None:
        conversations = sample
    conversations = conv_preprocess(source, conversations, **kwargs)

    images = sample.get("images")
    if images is None:
        images = []
    images = fetch_images(images, **kwargs)
    if images:
        image_inputs = processor.image_processor(images=images, return_tensors="pt", do_pan_and_scan=False)
        num_crops = image_inputs.pop("num_crops", torch.zeros(len(images), dtype=torch.long))
    else:
        image_inputs = {}
        num_crops = torch.empty(0, dtype=torch.long)

    messages = []
    for conversation in conversations:
        role = conversation[0]
        content = []
        for value_type, value in conversation[1:]:
            if value_type == "image":
                content.append({"type": "image"})
            elif value_type == "text":
                content.append({"type": "text", "text": value})
            else:
                raise ValueError(f"Unsupported Gemma 3 content type: {value_type}")
        messages.append({"role": role, "content": content})

    def tokenize_prefix(end: int) -> torch.Tensor:
        prefix_messages = messages[:end]
        text = processor.apply_chat_template(prefix_messages, tokenize=False, add_generation_prompt=False)
        image_count = sum(item["type"] == "image" for msg in prefix_messages for item in msg["content"])
        text = _replace_gemma3_image_tokens(text, processor, num_crops, image_count)
        return processor.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]

    input_ids = tokenize_prefix(len(messages))
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    previous_length = 0
    for end, message in enumerate(messages, start=1):
        current_length = tokenize_prefix(end).numel()
        if message["role"] == "assistant":
            labels[previous_length:current_length] = input_ids[previous_length:current_length]
        previous_length = current_length

    if input_ids.numel() > max_seq_len:
        input_ids = input_ids[:max_seq_len]
        labels = labels[:max_seq_len]

    image_token_id = processor.tokenizer.image_token_id
    expected_image_tokens = len(images) * processor.image_seq_length
    actual_image_tokens = int((input_ids == image_token_id).sum())
    if actual_image_tokens != expected_image_tokens:
        raise ValueError(
            "Gemma 3 max_seq_len truncated an image placeholder: "
            f"expected {expected_image_tokens} image tokens, found {actual_image_tokens}."
        )

    attention_mask = torch.ones_like(input_ids)
    position_ids = position_id_func(input_ids=input_ids.unsqueeze(0), attention_mask=attention_mask.unsqueeze(0))[
        "position_ids"
    ].squeeze(0)

    model_inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "token_type_ids": (input_ids == image_token_id).long(),
        "labels": labels,
    }
    model_inputs.update(image_inputs)
    return [model_inputs]


@DATA_TRANSFORM_REGISTRY.register("qwen2_5_omni")
@DATA_TRANSFORM_REGISTRY.register("qwen3_omni_moe")
def process_sample_qwen_omni(
    sample: Dict[str, Any],
    processor: "ProcessorMixin",
    position_id_func: "Callable",
    **kwargs,
):
    from .multimodal import conv_preprocess
    from .multimodal.audio_utils import fetch_audios
    from .multimodal.image_utils import fetch_images
    from .multimodal.video_utils import fetch_videos_metadata

    QWEN_OMNI_SYSTEM_MESSAGE = (
        "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
        "capable of perceiving auditory and visual inputs, as well as generating text and speech."
    )

    def get_omni_token_ids(processor: "ProcessorMixin") -> tuple[int, int, int]:
        tokenizer = getattr(processor, "tokenizer", processor)
        image_token_id = _get_exact_token_id(tokenizer, "<|image_pad|>", "<|IMAGE|>")
        video_token_id = _get_exact_token_id(tokenizer, "<|video_pad|>", "<|VIDEO|>")
        audio_token_id = _get_exact_token_id(tokenizer, "<|audio_pad|>", "<|AUDIO|>")
        return image_token_id, video_token_id, audio_token_id

    image_token_id, video_token_id, audio_token_id = get_omni_token_ids(processor)

    source = kwargs.get("source_name") or sample.get("source") or sample.get("source_name")
    conversations = (
        sample["conversations"] if ("conversations" in sample and len(sample["conversations"]) > 0) else sample
    )
    conversations = conv_preprocess(source, conversations, **kwargs)
    input_conversations = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": QWEN_OMNI_SYSTEM_MESSAGE,
                },
            ],
        },
    ]
    for conversation in conversations:
        contents = []
        for message in conversation[1:]:
            contents.append({"type": message[0], message[0]: message[1]})
        tmp_conv = {
            "role": conversation[0],
            "content": contents,
        }
        input_conversations.append(tmp_conv)
    text = processor.apply_chat_template(input_conversations, tokenize=False)

    images = sample.get("images", [])
    if images:
        images = fetch_images(images, **kwargs)
    else:
        images = []

    videos = sample.get("videos", [])
    if videos:
        videos, video_metadata, video_audios, _ = fetch_videos_metadata(videos, **kwargs)
    else:
        videos, video_metadata, video_audios = [], [], []

    audios = sample.get("audios", [])
    if audios:
        audio_audios = fetch_audios(audios, **kwargs)
    else:
        audio_audios = []

    video_audios_iter = iter(video_audios)
    audio_audios_iter = iter(audio_audios)
    audios = []
    for item in input_conversations:
        for content in item["content"]:
            if content["type"] == "video":
                audios.append(next(video_audios_iter))
            elif content["type"] == "audio":
                audios.append(next(audio_audios_iter))

    model_inputs = processor(
        text=text,
        audios=audios,
        images=images,
        videos=videos,
        video_metadata=video_metadata,
        do_sample_frames=False,
        return_tensors="pt",
        padding=True,
    )
    model_inputs = model_inputs.data
    input_features = model_inputs.pop("input_features", None)
    feature_attention_mask = model_inputs.pop("feature_attention_mask", None)

    if feature_attention_mask is not None:
        audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
        valid_mask = audio_feature_lengths != 0
        input_features = input_features[valid_mask].permute(0, 2, 1)[feature_attention_mask[valid_mask].bool()]

        model_inputs["input_features"] = input_features
        model_inputs["audio_feature_lengths"] = audio_feature_lengths
    else:
        audio_feature_lengths = None

    input_ids = model_inputs["input_ids"].squeeze(0)
    image_mask = input_ids == image_token_id
    video_mask = input_ids == video_token_id
    audio_mask = input_ids == audio_token_id
    input_ids[image_mask] = IMAGE_INPUT_INDEX
    input_ids[video_mask] = VIDEO_INPUT_INDEX
    input_ids[audio_mask] = AUDIO_INPUT_INDEX

    position_id_returns = position_id_func(
        input_ids=input_ids.unsqueeze(0),
        image_grid_thw=model_inputs.get("image_grid_thw", None),
        video_grid_thw=model_inputs.get("video_grid_thw", None),
        attention_mask=model_inputs["attention_mask"],
        audio_seqlens=audio_feature_lengths,
        second_per_grids=model_inputs.pop("video_second_per_grid", None),
    )
    position_id_returns["position_ids"] = position_id_returns["position_ids"].clone()
    # Only position_ids is propagated — rope_deltas is generation-only; see
    # _process_sample_qwen_vl_base for the rationale. grid_thw tensors flow
    # through model_inputs and are packed by the collator.
    model_inputs["position_ids"] = position_id_returns["position_ids"]

    model_inputs["image_mask"] = image_mask
    model_inputs["video_mask"] = video_mask
    model_inputs["audio_mask"] = audio_mask
    input_ids[image_mask | video_mask | audio_mask] = 0
    model_inputs["input_ids"] = input_ids
    model_inputs["attention_mask"] = model_inputs["attention_mask"].squeeze(0)

    labels = torch.full_like(input_ids, fill_value=IGNORE_INDEX)
    tokenizer = getattr(processor, "tokenizer", processor)
    user_token_id = _get_exact_token_id(tokenizer, "user")
    assistant_token_id = _get_exact_token_id(tokenizer, "assistant")
    user_start_index = torch.where(input_ids == user_token_id)[0].tolist()
    assistant_start_index = torch.where(input_ids == assistant_token_id)[0].tolist()
    user_start_index.append(len(input_ids) + 1)
    user_i = 0
    for assis_i in assistant_start_index:
        while user_start_index[user_i] < assis_i:
            user_i += 1
        labels[assis_i + 2 : user_start_index[user_i] - 1] = input_ids[assis_i + 2 : user_start_index[user_i] - 1]
    model_inputs["labels"] = labels
    return [model_inputs]


@DATA_TRANSFORM_REGISTRY.register("kimi_k3")
def process_sample_kimi_k3(
    sample: Dict[str, Any],
    processor: "ProcessorMixin",
    chat_template: "ChatTemplate",
    position_id_func: "Callable",
    max_seq_len: int = 8192,
    **kwargs,
):
    """Kimi K3 multimodal processing (single image + caption).

    One ``<|media_pad|>`` per merged vision token (the pre-expanded form):
    the image is preprocessed first so ``grid_thws`` fixes the merged patch
    count, and that many ``<|media_pad|>`` tokens are materialized inline in
    the text. ``tpool_patch_merger`` in the modeling pools (averages) the
    temporal axis instead of concatenating it, so an image contributes
    ``(h // mh) * (w // mw)`` merged tokens regardless of ``t``.
    The merge inside the modeling is then length-preserving
    (masked_scatter of the projected features onto the pad slots), which
    keeps the collator's packed position_ids / cu_seq_lens and the SP label
    pre-shift valid. Labels supervise only the caption tail (everything up
    to and including ``<|media_end|>`` is masked, which also covers the
    expanded media span). Position ids come from the collator (per-sample
    arange; the modeling itself is NoPE / divided-fixed), so
    ``position_id_func`` is accepted but unused.
    """
    from .multimodal.image_utils import load_image_from_path

    caption = str(sample.get("caption", "")).strip()
    if not caption:
        return []

    image = load_image_from_path(str(sample["image"])).convert("RGB")
    image_processor = getattr(processor, "image_processor", processor)
    out = image_processor.preprocess([{"type": "image", "image": image}], return_tensors="pt")
    grid_thws = out["grid_thws"]

    merge_size = getattr(image_processor, "merge_size", None) or (2, 2)
    mh, mw = int(merge_size[0]), int(merge_size[1])
    # The vision tower's tpool_patch_merger AVERAGES over the temporal axis
    # (t is pooled, not concatenated), so an image contributes
    # (h // mh) * (w // mw) merged tokens regardless of t -- the prod-based
    # count would multiply in t and overshoot the pad slots for multi-frame
    # grids. (h % mh != 0 already raises inside tpool_patch_merger, so no
    # extra guard is needed here.)
    num_pads = int(((grid_thws[:, 1] // mh) * (grid_thws[:, 2] // mw)).sum().item())

    width = int(sample["width"])
    height = int(sample["height"])
    text = f"<|media_begin|>image {width}x{height}<|media_content|>{'<|media_pad|>' * num_pads}<|media_end|> {caption}"

    tokenizer = getattr(processor, "tokenizer", None) or getattr(chat_template, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(
            "kimi_k3 transform needs a tokenizer (processor.tokenizer or chat_template.tokenizer); "
            "check model.tokenizer_path points at the kimi_k3_hf repository."
        )
    media_end_id = tokenizer.encode("<|media_end|>")[0]
    input_ids = tokenizer.encode(text) + [tokenizer.eos_token_id]
    media_end_pos = input_ids.index(media_end_id)
    labels = [-100] * (media_end_pos + 1) + input_ids[media_end_pos + 1 :]

    if len(input_ids) > max_seq_len:
        # Truncate the caption tail only: a cut into the media span would
        # desynchronize input_ids from the published grid_thws (the merge
        # scatters exactly (h // mh) * (w // mw) features per image onto the
        # pad slots).
        if media_end_pos + 1 >= max_seq_len:
            raise ValueError(
                f"Kimi K3 max_seq_len ({max_seq_len}) truncated the media span "
                f"(the {num_pads} media_pad tokens end at position {media_end_pos}); "
                "the sample needs a larger max_seq_len."
            )
        input_ids = input_ids[:max_seq_len]
        labels = labels[:max_seq_len]

    model_inputs = {
        # 1-D per-sample tensors: MainCollator packs along dim=-1 then unsqueezes
        # dim 0, so 2-D per-sample tensors would produce a 3-D packed batch.
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "pixel_values": out["pixel_values"],
        "grid_thws": grid_thws,
    }
    return [model_inputs]
