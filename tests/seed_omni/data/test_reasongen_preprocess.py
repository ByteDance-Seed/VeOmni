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

"""ReasonGen-R1 rows become a caption, a planning trace, and one generated image."""

from __future__ import annotations

import base64

import pytest

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.seed_omni.preprocess import conv_preprocess
from veomni.models.seed_omni.utils.conversation import _IMG_TAG_KEY


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _row(**overrides: object) -> dict[str, object]:
    image = base64.b64encode(b"jpeg-bytes").decode("ascii")
    row: dict[str, object] = {
        "brief_caption": "A red bike on a dock.",
        "raw_prompt": "unused webpage title",
        "sft_prompt": "To create an image closely resembling the given one, ...",
        "augmented_cots": {"step_by_step": "First, paint the bike. Next, place the dock."},
        "image": f"data:image/jpeg;base64,{image}",
    }
    row.update(overrides)
    return row


def test_reasongen_r1_emits_caption_plan_and_image():
    constructed, media_refs = conv_preprocess("reasongen_r1", None, _row())

    plan = "The goal is to generate an image of A red bike on a dock. First, paint the bike. Next, place the dock."
    assert constructed == [
        ["user", ("text", "A red bike on a dock.")],
        ["assistant", ("text", plan), ("image", None, {_IMG_TAG_KEY: "gen"})],
    ]
    assert media_refs == {"image": [b"jpeg-bytes"]}
    flat = " ".join(entry[1] for turn in constructed for entry in turn[1:] if entry[0] == "text")
    assert "<think>" not in flat
    assert "<system>" not in flat
    assert "unused webpage title" not in flat
    assert "closely resembling" not in flat


@pytest.mark.parametrize(
    "overrides",
    [
        {"brief_caption": "  "},
        {"augmented_cots": None},
        {"augmented_cots": {"step_by_step": ""}},
        {"augmented_cots": "not-json"},
        {"image": ""},
        {"image": "data:image/jpeg;base64,"},
        {"image": "data:image/jpeg;base64,@@@"},
    ],
)
def test_reasongen_r1_rejects_unusable_rows(overrides: dict[str, object]):
    with pytest.raises(ValueError, match="reasongen_r1:"):
        conv_preprocess("reasongen_r1", None, _row(**overrides))
