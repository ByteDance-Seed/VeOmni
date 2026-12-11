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

"""SeedOmni multimodal data transform.

Reads a raw jsonl-style sample (already source-tagged conversations + media
paths/bytes), builds ``conversation_list`` where each item is a
:class:`~veomni.models.seed_omni.utils.conversation.ConversationItem` with
``type`` / ``value`` / ``role``, and—when an
:class:`~veomni.models.seed_omni.processing_omni.OmniProcessor` is provided—runs
each active module's CPU preprocessor per sample so ``dyn_bsz`` can read
per-item ``_omni_token_len`` and ``labels`` metadata at the Dataset stage.

Understanding vs generation images both use ``type="image"``; ``role`` distinguishes
them (``user`` = SigLIP input, ``assistant`` = VQVAE target).

This transform performs:

1. Source-specific conversation normalization (delegated to
   ``veomni.data.seed_omni.preprocess``) so that downstream code sees a uniform
   ``[[role, (type, value), ...], ...]`` structure regardless of the upstream
   dataset.
2. Image IO + an aspect-preserving downscale to ``image_max_pixels`` (delegated
   to ``utils/image.fetch_images``), followed by PIL → uint8 ``torch.Tensor`` of
   shape ``(C, H, W)``.  That downscale is an OOM guard, not a resize to the
   model's grid.
3. Conversation list assembly — pair each ``("image", None)`` tuple with the
   next image tensor in source order and attach ``role`` per item.
4. Per-module CPU preprocessing via ``processor.preprocess(conversation_list)``
   (chat-template formatting, tokenization, ``labels`` / ``attention_mask`` /
   ``_omni_token_len`` construction, image/video patchification, and per-sample
   ``is_dummy`` FSDP anchors) when ``processor`` is passed by
   ``OmniTrainer._build_data_transform``.

Audio turns (``("audio", _)``) are paired with the per-sample ``audios`` list and
loaded by ``utils/audio.fetch_audios`` **at the source's own rate**, which each
item then states in ``meta["audio_metadata"]``. The data layer does not pick a
rate because there is no single right one: a Qwen3-Omni thinker's tower wants
16 kHz while the codec that turns assistant speech into talker targets wants
24 kHz, and the rate is also what places a clip on TMRoPE's shared clock.
``role`` separates the two uses of the same ``type="audio"`` row — ``user`` is an
input to an audio encoder, ``assistant`` is the speech a talker is trained to
say, i.e. a label.

Video turns (``("video", _)``) are paired with the per-sample ``videos`` list
and decoded via ``fetch_videos`` into a :class:`VideoInputs` payload — the
sampled-frame tensor plus the optional in-video audio waveform.  Both streams
ride on one media item; splitting them across a video and an audio module is
not implemented yet.

Both fetchers hand back ``(payload, meta)``. What the data layer *loaded* —
frame timeline, sample rate — goes on ``ConversationItem.meta``, not into the
payload, because ``value`` is overwritten by the first encoder that touches the
item while the backbone reads the timeline after that. It also means a rate
reads the same whether the sound came in as its own item or inside a clip: both
spell it ``meta["audio_metadata"].sampling_rate``.

Registered as ``data_type: seedomni`` and ``data_type: seedomni_lerobot`` in
``veomni/data/data_transform.py``. ``seedomni_lerobot`` also stitches the camera
grid a LeRobot preprocessor declared. ``seedomni_cached`` reads a conversation
that was already materialized::

    args:
      data:
        data_type: seedomni
"""

from __future__ import annotations

import json
import pickle
from typing import Any, List

from ...models.seed_omni.utils.conversation import ConversationItem
from ..data_transform import DATA_TRANSFORM_REGISTRY
from .preprocess import conv_preprocess
from .preprocess.cosmos3_libero_lerobot_v3 import configured_action_mode
from .utils.lerobot_compose import compose_lerobot_views
from .utils.media import MEDIA_FETCHERS, fetch_media


# Tuple-form turn entry used by ``conv_preprocess``: ``(type, value)`` or the
# optional 3-tuple ``(type, value, meta)`` where ``meta`` is merged into the
# resulting ``ConversationItem.meta`` (e.g. ``{_IMG_TAG_KEY: "und"}``). For
# ``type == "image"`` / ``"video"`` the inline ``value`` is always ``None`` —
# the actual tensor is pulled from the per-sample media list in source order.
_TupleTurn = List  # ``[role: str, (type, value) | (type, value, meta), ...]``


def _build_conversation_list(
    constructed: list[_TupleTurn],
    media: dict[str, list[tuple[Any, dict[str, Any]]]] | None = None,
) -> list[ConversationItem]:
    """Flatten ``[[role, (type, value) | (type, value, meta), ...], ...]`` into
    :class:`ConversationItem` rows, pairing each media turn with ``media``.

    ``media`` is the decoded output of :data:`~veomni.data.seed_omni.utils.media.MEDIA_FETCHERS`, keyed by item
    type: ``{"image": [(tensor, meta), ...], "video": [...], ...}``. Every
    modality is handled by the same branch — take the next ``(payload, meta)``
    for this type, make the payload the item's ``value`` and merge the meta into
    the item's ``meta`` — so a new modality needs no code here.

    Pairing is purely positional: the *n*-th ``("video", _)`` turn takes the
    *n*-th entry of ``media["video"]``. The preprocessor owns that alignment,
    and a mismatch in either direction stops the sample rather than shifting
    every later turn onto the wrong media.

    An optional 3-tuple ``(type, value, meta)`` carries per-item ``meta``, e.g.
    ``{_IMG_TAG_KEY: "und"}``. It is copied, not aliased, so a preprocessor's
    dict cannot be mutated by a module downstream. Keys a fetcher writes (the
    decoded timeline, e.g. ``audio_metadata`` / ``video_metadata``) belong to
    the decoder: the file's header is the only authority on them, so a
    preprocessor that declares one is refused rather than silently overwritten.

    Raises:
        ValueError: if a turn names a modality ``media`` has no entries left
            for, or if entries are left over once every turn is built — either
            way the preprocessor and the dataset disagree on a count. Also if a
            preprocessor's per-item meta declares a key the fetcher writes.
    """
    iters = {type_: iter(items) for type_, items in (media or {}).items()}
    consumed = dict.fromkeys(iters, 0)
    out: list[ConversationItem] = []
    for turn in constructed:
        if not turn:
            continue
        role = turn[0]
        assert role in ["system", "user", "assistant"], f"role must be system, user, or assistant, got {role}"
        for entry in turn[1:]:
            assert len(entry) in (2, 3), (
                f"turn entry must be a (type, value) or (type, value, meta) tuple, got {entry}"
            )
            type_ = entry[0]
            value = entry[1]

            # 2-tuples keep an empty meta.
            meta = dict(entry[2]) if len(entry) == 3 else {}
            if type_ in MEDIA_FETCHERS:
                # ``next`` with a sentinel rather than letting StopIteration
                # escape: this runs inside dataset iteration, where a leaked
                # StopIteration ends the epoch silently instead of naming a bad
                # sample.
                item = next(iters.get(type_, iter(())), None)
                if item is None:
                    raise ValueError(
                        f"sample has more {type_} turn(s) than decoded {type_} media "
                        f"({consumed.get(type_, 0)} supplied); they are paired by position, so the missing "
                        f"one would shift every later turn onto the wrong media."
                    )
                value, media_meta = item
                declared = sorted(meta.keys() & media_meta.keys())
                if declared:
                    raise ValueError(
                        f"{type_} item declares meta key(s) {declared} that the {type_} fetcher writes from the "
                        f"decoded file. Drop them from the preprocessor; the decoded values are the only ones "
                        f"that describe the payload."
                    )
                meta.update(media_meta)
                consumed[type_] += 1
            elif type_ in ("text", "action"):
                # Action is computed by the preprocessor. It is not a file the
                # fetchers decode.
                assert value is not None, f"{type_} value must not be None"
            else:
                raise ValueError(f"modality type {type_!r} is not yet handled")
            out.append(ConversationItem(type=type_, value=value, role=role, meta=meta))
    for type_, it in iters.items():
        leftover = len(list(it))
        if leftover:
            raise ValueError(
                f"sample has {leftover} unused {type_} media after consuming {consumed[type_]}; they are "
                f"paired by position with the {type_} turns, so an unequal count would misattach them."
            )
    return out


def _load_seedomni_conversation(example: dict[str, Any], **kwargs) -> list[ConversationItem]:
    """Run the source preprocessor and pair its turns with decoded media."""
    source = kwargs.get("source_name") or example.get("source") or example.get("source_name")
    if source is None:
        raise KeyError(
            "seedomni transform: sample is missing 'source_name' (and no fallback "
            "was passed via kwargs); without it ``conv_preprocess`` cannot dispatch to "
            "the right dataset preprocessor."
        )

    conversations = example["conversations"] if ("conversations" in example and example["conversations"]) else example
    if isinstance(conversations, (bytes, bytearray)):
        conversations = json.loads(conversations.decode("utf-8"))

    call_kwargs = dict(kwargs)
    mode = configured_action_mode(source, call_kwargs.get("mode"), call_kwargs.get("modes"))
    if mode is not None:
        call_kwargs["mode"] = mode
    constructed, media_refs = conv_preprocess(source, conversations, example, **call_kwargs)
    media = fetch_media(media_refs, f"seedomni transform: preprocessor for source {source!r}", kwargs)
    return _build_conversation_list(constructed, media)


@DATA_TRANSFORM_REGISTRY.register("seedomni")
def process_seedomni_example(
    example: dict[str, Any],
    processor: Any = None,
    **kwargs,
) -> list[dict[str, Any]]:
    """SeedOmni transform — emit a single-key sample ``{"conversation_list": [...]}``.

    Args:
        example: a dataset sample dict.  Required keys:
            - ``"source_name"`` (or pass ``source_name=...`` via ``kwargs``):
              key into ``SEED_OMNI_PREPROCESSOR_REGISTRY`` from
              ``veomni/data/seed_omni/preprocess``.
            - ``"conversations"``: list of message dicts in the source's
              native schema (``conv_preprocess`` translates it).  May be
              JSON-encoded ``bytes`` for parquet/arrow formats.
            - ``"images"`` (optional): list of image refs (paths / bytes /
              URLs / PIL).
            - ``"videos"`` (optional): list of video refs.
            - ``"audios"`` (optional): list of audio refs (paths / wav-or-flac
              bytes), decoded at each clip's own rate, which the resulting item
              states in ``meta["audio_metadata"]``.

            The preprocessor reorganizes these into the refs actually decoded,
            keyed by item type (``conv_preprocess`` returns
            ``{"image": [...], "video": [...], ...}``), so each list's length
            matches that modality's flattened turn count and
            ``_build_conversation_list`` can pair them in order.
        processor: optional :class:`~veomni.models.seed_omni.processing_omni.OmniProcessor`
            that runs every active module's CPU preprocessor (chat template,
            tokenization, image/video patchification, per-sample dummy anchor,
            and ``_omni_token_len`` metadata) on the constructed conversation.
        **kwargs: forwarded to ``conv_preprocess`` (e.g. ``generation_ratio``)
            and to every fetcher in :data:`~veomni.data.seed_omni.utils.media.MEDIA_FETCHERS`
            (``image_max_pixels`` / ``video_max_pixels`` / ``fps`` /
            ``max_frames`` — the OOM caps; see
            ``utils/image.resize_to_max_pixels``).  The fetchers drop every
            other keyword, so a knob named here that they do not read is
            ignored rather than rejected.
            ``OmniTrainer`` passes ``data.mm_configs`` here; SeedOmni
            modules own their own tokenizer.

    Returns:
        A single-element list ``[{"conversation_list": items}]`` to match
        the ``MappingDataset`` contract (one source sample → one or more
        training samples).  We do not split by length here.
    """
    # Non-destructive read — datasets often share dict references and a
    # subsequent ``__getitem__`` would otherwise see the key gone.
    conversation_list = _load_seedomni_conversation(example, **kwargs)
    if processor is not None:
        return [processor.preprocess(conversation_list)]
    return [{"conversation_list": conversation_list}]


@DATA_TRANSFORM_REGISTRY.register("seedomni_lerobot")
def process_seedomni_lerobot_example(
    example: dict[str, Any],
    processor: Any = None,
    **kwargs,
) -> list[dict[str, Any]]:
    """SeedOmni LeRobot transform. Same as ``seedomni``, then one camera grid.

    The grid is ``lerobot_compose`` on the text item. Which cameras, and whether
    a cell is an absolute size or a scale of the first cell, is the preprocessor's
    decision.
    """
    conversation_list = compose_lerobot_views(_load_seedomni_conversation(example, **kwargs))
    if processor is not None:
        return [processor.preprocess(conversation_list)]
    return [{"conversation_list": conversation_list}]


@DATA_TRANSFORM_REGISTRY.register("seedomni_cached")
def process_seedomni_cached_example(
    example: dict[str, Any],
    processor: Any = None,
    **kwargs,
) -> list[dict[str, Any]]:
    """Read a cached SeedOmni conversation carrier from a parquet row.

    Offline-cache production stores the already-materialized
    ``conversation_list`` as pickle bytes so cached tensors keep their exact
    dtype/shape and no source-specific raw dataset parsing runs on reload.
    """
    del kwargs
    conversation_list = example["conversation_list"]
    if isinstance(conversation_list, (bytes, bytearray)):
        conversation_list = pickle.loads(conversation_list)
    if processor is not None:
        return [processor.preprocess(conversation_list)]
    return [{"conversation_list": conversation_list}]
