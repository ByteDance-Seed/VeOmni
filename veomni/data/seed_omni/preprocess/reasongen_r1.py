# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""ReasonGen-R1: a caption, a planning trace, and one generated image."""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Mapping

from ....models.seed_omni.utils.conversation import _IMG_TAG_KEY
from .registry import SEED_OMNI_PREPROCESSOR_REGISTRY


def _reasongen_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"reasongen_r1: {field} is missing")
    return value.strip()


def _reasongen_step_by_step(example: Mapping[str, object]) -> str:
    cots = example.get("augmented_cots")
    if isinstance(cots, str):
        try:
            cots = json.loads(cots)
        except json.JSONDecodeError as exc:
            raise ValueError("reasongen_r1: augmented_cots.step_by_step is missing") from exc
    if not isinstance(cots, Mapping):
        raise ValueError("reasongen_r1: augmented_cots.step_by_step is missing")
    return _reasongen_text(cots.get("step_by_step"), "augmented_cots.step_by_step")


def _reasongen_plan(caption: str, step_by_step: str) -> str:
    """ReasonGen's trace has no opening goal, so state one before ``First, ...``."""
    if caption[-1] not in ".!?":
        caption = f"{caption}."
    return f"The goal is to generate an image of {caption} {step_by_step}"


def _reasongen_image_bytes(image: object) -> bytes:
    """Decode a ReasonGen ``image`` cell to raw bytes.

    On disk the cell is a ``data:image/jpeg;base64,...`` string. Bytes already
    decoded by a caller are passed through.
    """
    if isinstance(image, (bytes, bytearray)):
        payload = bytes(image)
        if not payload:
            raise ValueError("reasongen_r1: image is missing")
        return payload
    if not isinstance(image, str) or not image.strip():
        raise ValueError("reasongen_r1: image is missing")
    text = image.strip()
    if text.startswith("data:"):
        _, sep, encoded = text.partition(",")
        if not sep or not encoded.strip():
            raise ValueError("reasongen_r1: image data URL has no payload")
        text = encoded
    try:
        payload = base64.b64decode("".join(text.split()), validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("reasongen_r1: image is not valid base64") from exc
    if not payload:
        raise ValueError("reasongen_r1: image is missing")
    return payload


@SEED_OMNI_PREPROCESSOR_REGISTRY.register("reasongen_r1")
def reasongen_r1_preprocess(conversations, example, **kwargs):
    """ReasonGen-R1 row -> caption, planning text, and one generation image.

    The parquet row is not a SeedOmni conversation. Columns used:

    * ``brief_caption`` — the user request. ``raw_prompt`` and ``sft_prompt``
      are ignored.
    * ``augmented_cots.step_by_step`` — the planning trace. ReasonGen starts at
      ``First, ...`` and has no goal sentence, so this preprocessor adds one.
    * ``image`` — ``data:image/...;base64,...`` target image.

    Model chat templates own prompt text and special tokens such as ``<think>``.
    The image's ``_img_tag="gen"`` is the shared data-layer role, read by
    whichever model trains on the row.
    """
    del conversations, kwargs
    if not isinstance(example, Mapping):
        raise ValueError("reasongen_r1: example row is missing")

    caption = _reasongen_text(example.get("brief_caption"), "brief_caption")
    step_by_step = _reasongen_step_by_step(example)
    image = _reasongen_image_bytes(example.get("image"))
    constructed = [
        ["user", ("text", caption)],
        ["assistant", ("text", _reasongen_plan(caption, step_by_step)), ("image", None, {_IMG_TAG_KEY: "gen"})],
    ]
    return constructed, {"image": [image]}
