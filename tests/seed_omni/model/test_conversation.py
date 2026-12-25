"""Unit tests for SeedOmni conversation-list helpers; items are selected by data tags, never by module."""

from __future__ import annotations

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.seed_omni.utils.media_metadata import AudioMetadata
from veomni.models.seed_omni.utils.conversation import (
    _IMG_TAG_KEY,
    VALID_ROLES,
    ConversationItem,
    build_conversation,
    collect_desired_values,
    get_tail_output_item,
    iter_desired_items,
    maybe_merge_outputs,
    seal_outputs,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def test_build_conversation_text_only_yields_user_part():
    parts = build_conversation(prompt="hello")
    assert [(p.type, p.role, p.value) for p in parts] == [("text", "user", "hello")]


def test_build_conversation_with_images_places_them_first():
    img_a, img_b = object(), object()
    parts = build_conversation(prompt="describe", media={"image": [img_a, img_b]})
    assert [(p.type, p.role) for p in parts] == [
        ("image", "user"),
        ("image", "user"),
        ("text", "user"),
    ]
    assert parts[0].value is img_a
    assert parts[1].value is img_b
    assert parts[2].value == "describe"


def test_build_conversation_with_audios_places_them_before_the_prompt():
    wav_a, wav_b = object(), object()
    parts = build_conversation(prompt="transcribe", media={"audio": [wav_a, wav_b]})
    assert [(p.type, p.role) for p in parts] == [
        ("audio", "user"),
        ("audio", "user"),
        ("text", "user"),
    ]
    assert parts[0].value is wav_a
    assert parts[1].value is wav_b


def test_build_conversation_keeps_the_mapping_order_and_ends_on_the_prompt():
    img, wav, clip = object(), object(), object()
    parts = build_conversation(prompt="what is in these", media={"image": [img], "audio": [wav], "video": [clip]})
    assert [p.type for p in parts] == ["image", "audio", "video", "text"]


def test_build_conversation_carries_a_modality_it_was_never_taught():
    """A new modality is an entry in the fetcher table, not an edit to this function.

    Pinned because the alternative — a parameter per modality — is what made
    ``video`` silently unsupported here while the data layer already decoded it.
    """
    payload = object()
    parts = build_conversation(prompt="act", media={"action": [payload]})
    assert [p.type for p in parts] == ["action", "text"]
    assert parts[0].value is payload


def test_build_conversation_merges_fetcher_meta_onto_the_item():
    """The decode's facts (a clip's rate) have to survive into the item.

    Without this the inference path builds an audio item with no sampling rate —
    a fact its consumers require and cannot recover from the samples.
    """
    wav = object()
    meta = {"audio_metadata": AudioMetadata(sampling_rate=24_000, num_samples=48_000)}
    parts = build_conversation(prompt="transcribe", media={"audio": [(wav, meta)]})
    assert parts[0].value is wav
    assert parts[0].meta["audio_metadata"].sampling_rate == 24_000


def test_build_conversation_copies_the_meta_it_is_handed():
    """Two items decoded from one ref must not share a meta dict.

    Modules write into ``item.meta`` during forward, so a shared dict lets the
    first writer reach the other item.
    """
    meta = {"audio_metadata": AudioMetadata(sampling_rate=16_000, num_samples=1600)}
    parts = build_conversation(prompt="hi", media={"audio": [(object(), meta), (object(), meta)]})
    assert parts[0].meta is not parts[1].meta
    parts[0].meta["written_by_a_module"] = True
    assert "written_by_a_module" not in parts[1].meta


def test_build_conversation_does_not_mistake_a_tuple_payload_for_a_pair():
    payload = (1, 2)
    parts = build_conversation(prompt="hi", media={"image": [payload]})
    assert parts[0].value == payload
    assert parts[0].meta == {}


def test_audio_items_are_filterable_like_any_other_modality():
    conversation_list = [
        [
            ConversationItem(type="audio", value=torch.zeros(16000), role="user"),
            ConversationItem(type="text", value="hi", role="user"),
        ],
        [ConversationItem(type="audio", value=torch.zeros(8000), role="assistant")],
    ]
    user_audio = list(iter_desired_items(conversation_list, types=["audio"], roles=["user"]))
    assert [tuple(item.value.shape) for item in user_audio] == [(16000,)]
    all_audio = list(iter_desired_items(conversation_list, types=["audio"]))
    assert len(all_audio) == 2


def test_value_repr_shows_shape_for_array_like_waveforms():
    class FakeArray:
        shape = (24000,)
        dtype = "float32"

    item = ConversationItem(type="audio", value=FakeArray(), role="user")
    assert "  value: [FakeArray](24000,)\n" in repr(item)


def test_conversation_item_meta_defaults_empty():
    p = ConversationItem(type="text", value="", role="user")
    assert p.meta == {}


def test_output_merge_and_seal():
    a = ConversationItem(type="output", value=torch.zeros(1, 2, 4), meta={"phase": "text"})
    b = ConversationItem(type="output", value=torch.ones(1, 1, 4), meta={"phase": "text"})
    parts = [a, b]
    assert maybe_merge_outputs(parts)
    assert len(parts) == 1
    assert parts[0].value.shape == (1, 3, 4)
    seal_outputs(parts, new_type="text")
    assert parts[0].type == "text"
    assert "phase" in parts[0].meta


def test_iter_desired_items_allows_multiple_images_per_sample():
    img_a, img_b, img_c = object(), object(), object()
    batch = [
        [
            ConversationItem(type="image", value=img_a, role="user"),
            ConversationItem(type="image", value=img_b, role="user"),
        ],
        [ConversationItem(type="image", value=img_c, role="user")],
    ]
    items = list(iter_desired_items(batch, types=["image"], roles=["user"]))
    assert [item.value for item in items] == [img_a, img_b, img_c]
    assert collect_desired_values(batch, types=["image"], roles=["user"]) == [img_a, img_b, img_c]


def test_iter_desired_items_filters_meta_keys():
    batch = [
        [
            ConversationItem(type="output", value=torch.zeros(1), role="assistant", meta={}),
            ConversationItem(
                type="output",
                value=torch.ones(1),
                role="assistant",
                meta={"flow_velocity_target": torch.zeros(1)},
            ),
        ]
    ]

    items = list(iter_desired_items(batch, types=["output"], meta_keys=["flow_velocity_target"]))

    assert len(items) == 1
    assert torch.equal(items[0].value, torch.ones(1))


def test_get_tail_output_item_returns_latest_matching_output():
    first = ConversationItem(type="output", value=torch.zeros(1), role="assistant", meta={"a": 1})
    middle = ConversationItem(type="text", value="done", role="assistant")
    second = ConversationItem(type="output", value=torch.ones(1), role="user", meta={"b": 1})
    third = ConversationItem(type="output", value=torch.full((1,), 2.0), role="assistant", meta={"a": 1})
    conversation = [first, middle, second, third]

    assert get_tail_output_item(conversation) is third
    assert get_tail_output_item(conversation, meta_keys=["a"]) is third
    assert get_tail_output_item(conversation, meta_keys=["b"]) is second
    assert get_tail_output_item(conversation, roles=["user"]) is second
    assert get_tail_output_item(conversation, meta_keys=["missing"]) is None


def test_a_dummy_is_selected_by_the_same_filter_as_the_items_it_stands_in_for():
    """An encoder reads real and placeholder rows with one filter and tells them
    apart by ``is_dummy``; a placeholder tagged for another encoder is not taken."""
    und = ConversationItem(type="image", value=torch.zeros(1), role="user", meta={_IMG_TAG_KEY: "und"})
    und_dummy = ConversationItem(
        type="image", value=torch.zeros(1), role="user", is_dummy=True, meta={_IMG_TAG_KEY: "und"}
    )
    gen_dummy = ConversationItem(
        type="image", value=torch.zeros(1), role="assistant", is_dummy=True, meta={_IMG_TAG_KEY: "gen"}
    )
    conversation_list = [[und], [und_dummy, gen_dummy]]

    picked = list(iter_desired_items(conversation_list, types=["image"], roles=["user"], meta={_IMG_TAG_KEY: ["und"]}))

    assert picked == [und, und_dummy]
    assert [item.is_dummy for item in picked] == [False, True]


def test_exclude_roles_selects_user_and_tool_input_media_without_assistant():
    assert set(VALID_ROLES) == {"system", "user", "assistant", "tool"}
    u_img = ConversationItem(type="image", value=torch.zeros(1), role="user")
    t_img = ConversationItem(type="image", value=torch.ones(1), role="tool")
    a_img = ConversationItem(type="image", value=torch.full((1,), 2.0), role="assistant")
    batch = [[u_img, t_img, a_img]]

    inputs = list(iter_desired_items(batch, types=["image"], exclude_roles=["assistant"]))
    assert inputs == [u_img, t_img]
    assert collect_desired_values(batch, types=["image"], exclude_roles=["assistant"]) == [u_img.value, t_img.value]
