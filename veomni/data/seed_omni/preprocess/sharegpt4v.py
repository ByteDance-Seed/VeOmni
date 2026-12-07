"""ShareGPT4V caption and SFT rows."""

from __future__ import annotations

from ....models.seed_omni.utils.conversation import _IMG_TAG_KEY
from .registry import SEED_OMNI_PREPROCESSOR_REGISTRY


def _sharegpt4v_sft_layout(conversations):
    role_mapping = {"human": "user", "gpt": "assistant"}
    constructed_conversation = []
    if conversations[0]["from"] != "human":
        conversations = conversations[1:]
    assert conversations[0]["from"] == "human"

    for message in conversations:
        value = message["value"]
        role = role_mapping[message["from"]]
        if "<image>" in value:
            value = value.replace("<image>", "")
            constructed_conversation.append([role, ("image", None, {_IMG_TAG_KEY: "und"}), ("text", value)])
        else:
            constructed_conversation.append([role, ("text", value)])
    return constructed_conversation


@SEED_OMNI_PREPROCESSOR_REGISTRY.register("sharegpt4v_cap_100k")
@SEED_OMNI_PREPROCESSOR_REGISTRY.register("sharegpt4v_sft")
def sharegpt4v_cap_preprocess(conversations, example, **kwargs):
    del kwargs
    return _sharegpt4v_sft_layout(conversations), {"image": list(example.get("images", []) or [])}
