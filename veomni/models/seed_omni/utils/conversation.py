"""``ConversationItem`` — the single carrier object of SeedOmni.

The whole pipeline (training and inference) operates on one batched
``conversation_list`` (``list[list[ConversationItem]]`` for training, a flat
``list[ConversationItem]`` for one inference request).  Modules read and
**mutate ``item.value`` in place** — there are no per-field edge channels;
``OmniModel`` writes the (possibly grown) list back into the shared batch /
``ctx`` after every node.

Item shape
----------
Each item is ``{type, value, role, is_dummy, meta}``:

* ``type``  — ``"text"`` | ``"image"`` | ``"video"`` | ``"audio"`` | ``"output"``.
  ``"output"`` is the transient row a backbone appends while generating;
  :func:`seal_outputs` renames it to its final modality once the span closes.
  ``"audio"`` is a standalone sound item (speech in, or speech out once sealed).
  Sound carried *inside* a video clip is not an ``"audio"`` item — it rides on
  the video item's own ``value`` (``VideoInputs.audio``) so that one clip stays
  one item and the backbone can interleave both streams on a shared timeline;
  see ``docs/seed_omni/design/media.md``. Either way its rate is stated the
  same way, in ``meta["audio_metadata"]``.
* ``value`` — polymorphic: raw content (``str`` / PIL image / pixel tensor /
  ``(samples,)`` waveform) before encoding, an ``(L, D)`` / ``(1, L, D)``
  embedding tensor after.
* ``role``  — ``"system"`` | ``"user"`` | ``"assistant"`` | ``"tool"``.
  ``"assistant"`` is the supervised output/target role; ``"user"`` and ``"tool"``
  are non-loss input roles (input media encoders select non-``assistant`` items).
  A ``system`` row carries text only; what it means is the text encoder's decision.
* ``is_dummy`` — a zero-tensor FSDP placeholder an encoder appends on a
  micro-batch with nothing for it to encode; the backbone skips it and folds a
  zero-grad anchor. It keeps the ``role`` / ``meta`` tags of the items it
  stands in for, so the encoder selects it with the same filter as real ones.
  Items carry no module ownership: which encoder takes an item is decided by
  ``type`` / ``role`` / ``meta`` tags (e.g. ``_IMG_TAG_KEY``) alone, so the
  same data works under any combination of modules.
* ``meta``  — the item's only durable channel. What the data layer loaded
  (``video_metadata`` / ``audio_metadata``, see
  ``veomni/data/seed_omni/utils/media_metadata.py``)
  plus per-module baggage written during forward (``labels`` /
  ``attention_mask`` / ``janus_vqvae_labels`` / …). Anything the
  backbone still needs after an encoder has overwritten ``value`` has to be
  here.

Lifecycle
---------
1. An item is born with a raw ``value`` (text string, PIL image, pixels).
2. An encoder (SigLIP / VQVAE / text wte) overwrites ``value`` with its
   embedding tensor.
3. The backbone overwrites ``value`` again with the per-segment hidden state.
4. During inference, backbone steps append ``type="output"`` rows; when a
   modality span finishes, :func:`seal_outputs` renames the trailing
   ``output`` row to ``"text"`` / ``"image"``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Iterator, Union

import torch
from PIL import Image


ItemType = str  # "text" | "image" | "video" | "audio" | "output"
ItemRole = str  # "system" | "user" | "assistant" | "tool"
VALID_ROLES: tuple[str, ...] = ("system", "user", "assistant", "tool")
ItemValue = Union[str, torch.Tensor, Image.Image]

# Per-image data-tag key written on ``meta`` by the data layer (preprocessors).
# Image-only: text items do NOT carry it. Values: ``"und"`` | ``"gen"`` | ``"edit"``
# — a model-agnostic declaration of the image's role in the sample. Model-side
# routing reads it via ``iter_desired_items(..., meta={_IMG_TAG_KEY: [...]})`` or
# ``item.meta.get(_IMG_TAG_KEY)``; this module only owns the key.
_IMG_TAG_KEY = "_img_tag"

# Per-item sequence-token length written on ``meta`` by CPU preprocessors so
# ``dyn_bsz`` (``get_length_fn`` / ``get_length_by_labels_fn``)
# can measure each sample's backbone token length before collation.
_OMNI_TOKEN_LEN = "_omni_token_len"


@dataclass
class ConversationItem:
    """One element of a conversation list — ``{type, value, role, is_dummy, meta}``."""

    type: ItemType
    value: ItemValue
    role: ItemRole = "user"
    is_dummy: bool = False
    meta: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        # Multi-line with a blank line on each side, so ``print(conversation_list)``
        # shows one block per item.
        lines = [
            f"ConversationItem(type={self.type}, role={self.role}, is_dummy={self.is_dummy})",
            f"  value: {_format_value(self.value)}",
        ]
        if self.meta:
            lines.append("  meta:")
            lines.extend(f"    {key}: {_format_value(value)}" for key, value in self.meta.items())
        else:
            lines.append("  meta: {}")
        return "\n" + "\n".join(lines) + "\n"


# Longer sequences print their head and tail only (``frames_indices``, id lists).
_MAX_SEQ_ITEMS = 6


def _format_value(value: Any) -> str:
    """One-line summary of an item ``value`` or a ``meta`` entry.

    The media payload and metadata types are duck-typed so this core module does
    not import the optional video/audio (ffmpeg/torchcodec/librosa) stack.
    """
    if value is None or isinstance(value, (bool, int)):
        return repr(value)
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, str):
        return f"[str]{value!r}"
    if isinstance(value, torch.Tensor):
        return f"[torch.Tensor]{tuple(value.shape)}"
    if isinstance(value, Image.Image):
        return f"[PIL.Image]{value.size}"
    if hasattr(value, "video") and hasattr(value, "has_audio"):
        # VideoInputs: both streams of one clip; their timelines are on ``meta``.
        parts = [f"video={_format_value(value.video)}"]
        if value.audio is not None:
            parts.append(f"audio={_format_value(value.audio)}")
        return f"[VideoInputs] {', '.join(parts)}"
    if is_dataclass(value) and not isinstance(value, type):
        # VideoMetadata / AudioMetadata; unset fields are left out.
        parts = [
            f"{f.name}={_format_value(getattr(value, f.name))}"
            for f in fields(value)
            if getattr(value, f.name) is not None
        ]
        return f"[{type(value).__name__}] {', '.join(parts)}"
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        # Raw audio waveforms arrive as numpy arrays.
        return f"[{type(value).__name__}]{tuple(value.shape)}"
    if isinstance(value, (list, tuple)):
        items = [_format_value(v) for v in value]
        if len(items) > _MAX_SEQ_ITEMS:
            half = _MAX_SEQ_ITEMS // 2
            items = [*items[:half], "...", *items[-half:]]
            return f"[{', '.join(items)}](len={len(value)})"
        return f"[{', '.join(items)}]"
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{k}: {_format_value(v)}" for k, v in value.items()) + "}"
    return f"[UnknownType]{type(value).__name__}"


def maybe_merge_outputs(parts: list[ConversationItem]) -> bool:
    """Merge the last two ``output`` rows in the same AR phase (concat on seq dim)."""
    if len(parts) < 2:
        return False
    a, b = parts[-2], parts[-1]
    if a.type != "output" or b.type != "output":
        return False
    emb_a, emb_b = a.value, b.value
    emb_b = emb_b.to(device=emb_a.device, dtype=emb_a.dtype)
    a.value = torch.cat([emb_a, emb_b], dim=-2)
    parts.pop()
    return True


def seal_outputs(parts: list[ConversationItem], new_type: ItemType) -> None:
    """Rename completed ``output`` spans to a sealed type (``text`` / ``image``)."""
    assert parts[-1].type == "output"
    parts[-1].type = new_type


def _split_entry(entry: Any) -> tuple[Any, Mapping]:
    """Read a media entry as ``(payload, meta)``, defaulting the meta to empty.

    Pair-ness is decided on the second element being a mapping rather than on
    tuple-ness alone, so a payload that happens to be a 2-tuple is not mistaken
    for a pair.
    """
    if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], Mapping):
        return entry[0], entry[1]
    return entry, {}


def build_conversation(
    *,
    prompt: str,
    media: Mapping[str, Sequence[Any]] | None = None,
) -> list[ConversationItem]:
    """Build the canonical conversation list for a single inference request.

    ``media`` is ``{item_type: [payload | (payload, meta), ...]}`` — the shape
    ``veomni.data.seed_omni.utils.media.fetch_media`` returns. Passing the
    fetchers' output straight through is what makes a request carry the same
    metadata a training sample does: a clip's sampling rate and a video's frame
    timeline are facts only the decode knew, and a consumer cannot recover them
    from the payload. Bare payloads are accepted for callers that already hold
    decoded media and have nothing to state about it.

    Items come out in the mapping's own order, prompt last. Adding a modality
    needs no change here — any type keyed in that table flows through untouched.

    Sound belonging to a video clip is not a separate ``"audio"`` entry: it rides
    on the video payload's ``VideoInputs.audio``, so one clip stays one item
    however many tracks it has.
    """
    parts: list[ConversationItem] = []
    for item_type, entries in (media or {}).items():
        for entry in entries:
            value, meta = _split_entry(entry)
            parts.append(ConversationItem(type=item_type, value=value, role="user", meta=dict(meta)))
    parts.append(ConversationItem(type="text", value=prompt, role="user"))
    return parts


# Training batch helpers, unified with the inference ConversationItem.


def iter_desired_items(
    conversation_list: list[list[ConversationItem]],
    types: list[str] | None = None,
    roles: Sequence[str] | None = None,
    reverse_item: bool = False,
    *,
    exclude_roles: Sequence[str] | None = None,
    meta_keys: list[str] | None = None,
    meta: dict[str, list[Any]] | None = None,
) -> Iterator[ConversationItem]:
    """Yield matching items in micro-batch order (sample 0, then sample 1, …).

    ``meta`` requires every configured key to exist and its value to match one
    of the corresponding allowed values.
    """

    for sample in conversation_list:
        items = reversed(sample) if reverse_item else sample
        for item in items:
            if types is not None and item.type not in types:
                continue
            if roles is not None and item.role not in roles:
                continue
            if exclude_roles is not None and item.role in exclude_roles:
                continue
            if meta_keys is not None and any(key not in item.meta for key in meta_keys):
                continue
            if meta is not None and any(
                key not in item.meta or item.meta[key] not in allowed_values for key, allowed_values in meta.items()
            ):
                continue
            yield item


def get_tail_output_item(
    conversation_list: list[ConversationItem],
    *,
    roles: Sequence[str] | None = None,
    exclude_roles: Sequence[str] | None = None,
    meta_keys: list[str] | None = None,
) -> ConversationItem | None:
    """Return the latest matching output item in a single conversation."""
    return next(
        iter_desired_items(
            [conversation_list],
            types=["output"],
            roles=roles,
            exclude_roles=exclude_roles,
            reverse_item=True,
            meta_keys=meta_keys,
        ),
        None,
    )


def collect_desired_values(
    conversation_list: list[list[ConversationItem]],
    types: list[str] | None = None,
    roles: Sequence[str] | None = None,
    *,
    exclude_roles: Sequence[str] | None = None,
    meta_keys: list[str] | None = None,
) -> list[Any]:
    """Flat ``item.value`` list for matching items in micro-batch order."""
    return [
        item.value
        for item in iter_desired_items(
            conversation_list,
            types,
            roles,
            exclude_roles=exclude_roles,
            meta_keys=meta_keys,
        )
    ]


__all__ = [
    "ConversationItem",
    "VALID_ROLES",
    "build_conversation",
    "maybe_merge_outputs",
    "seal_outputs",
    "get_tail_output_item",
    "iter_desired_items",
    "collect_desired_values",
    "_IMG_TAG_KEY",
    "_OMNI_TOKEN_LEN",
]
