"""SeedOmni dataset preprocessors.

Maps each multisource ``names`` entry to a conversation layout understood by
``veomni.data.seed_omni.seedomni_transform``. Importing this package registers
every in-tree source.
"""

from __future__ import annotations

from . import (  # noqa: F401
    audio_choice,
    cosmos3_droid,
    imagenet1k,
    insight_doc,
    llava_video,
    minimax_h3,
    seed_edit,
    sharegpt4v,
    tulu_3_sft_mixture,
    voice_assistant,
)
from .audio_choice import (
    cota_choice_chat_preprocess,
    cota_choice_preprocess,
    esc50_choice_chat_preprocess,
    esc50_choice_preprocess,
)
from .cosmos3_bridge_data_v2 import cosmos3_bridge_data_v2_preprocess
from .cosmos3_droid import cosmos3_droid_preprocess
from .imagenet1k import imagenet1k_preprocess
from .insight_doc import insight_doc_preprocess
from .llava_video import llava_video_preprocess
from .minimax_h3 import minimax_h3_av_preprocess, minimax_h3_image_preprocess
from .registry import SEED_OMNI_PREPROCESSOR_REGISTRY, conv_preprocess
from .seed_edit import seed_edit_p23_multi_turn_preprocess
from .sharegpt4v import sharegpt4v_cap_preprocess
from .tulu_3_sft_mixture import tulu_3_sft_mixture_preprocess
from .voice_assistant import (
    voice_assistant_preprocess,
    voice_assistant_talker_omni_preprocess,
    voice_assistant_talker_preprocess,
)


__all__ = [
    "SEED_OMNI_PREPROCESSOR_REGISTRY",
    "conv_preprocess",
    "cosmos3_bridge_data_v2_preprocess",
    "cosmos3_droid_preprocess",
    "cota_choice_chat_preprocess",
    "cota_choice_preprocess",
    "esc50_choice_chat_preprocess",
    "esc50_choice_preprocess",
    "imagenet1k_preprocess",
    "insight_doc_preprocess",
    "llava_video_preprocess",
    "minimax_h3_av_preprocess",
    "minimax_h3_image_preprocess",
    "seed_edit_p23_multi_turn_preprocess",
    "sharegpt4v_cap_preprocess",
    "tulu_3_sft_mixture_preprocess",
    "voice_assistant_preprocess",
    "voice_assistant_talker_omni_preprocess",
    "voice_assistant_talker_preprocess",
]
