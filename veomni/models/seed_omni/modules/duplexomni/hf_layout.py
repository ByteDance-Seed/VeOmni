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

"""How a DuplexOmni checkpoint splits into SeedOmni modules (and exports back).

Registered under ``OMNI_HF_LAYOUT_REGISTRY["duplexomni"]`` so it never
overwrites or alters ``qwen3_omni_moe``. Upstream ``MuyeHuang/DuplexOmni`` uses
the identical ``Qwen3OmniMoeForConditionalGeneration`` parameter tree (28,010
keys), supporting both transformers 5.23+ (``thinker.model.language_model.*``)
and pre-5.23 (``thinker.model.*``) spellings.

Modules::

    duplexomni_audio         # thinker.model.audio_tower.*        (+ mel feature extractor)
    duplexomni_vision        # thinker.model.visual.*             (+ image / video processors)
    duplexomni_text_encoder  # thinker.model.language_model.embed_tokens + thinker.lm_head + tokenizer
    duplexomni_llm           # thinker.model.language_model.*     (decoder layers, top-hidden trace)
    duplexomni_talker        # talker.*                           (interleaved cross-slice MoE + MTP)
    duplexomni_codec         # code2wav.*                         (Code2Wav vocoder; optional Mimi encoder)
"""

from __future__ import annotations

from typing import Any

from ...utils.hf_layout import OMNI_HF_LAYOUT_REGISTRY, OmniHFLayout, OmniHFModuleLayout
from ..qwen3omni.hf_layout import _media_processors, _mel_extractor, _thinker_and_talker, _tokenizer
from .audio.configuration import DuplexOmniAudioEncoderConfig
from .codec.configuration import DuplexOmniCodecConfig
from .llm.configuration import DuplexOmniLlmConfig
from .talker.configuration import DuplexOmniTalkerConfig
from .text_encoder.configuration import DuplexOmniTextEncoderConfig
from .vision.configuration import DuplexOmniVisionEncoderConfig


def _audio_config(hf_config: Any) -> DuplexOmniAudioEncoderConfig:
    thinker, _ = _thinker_and_talker(hf_config)
    return DuplexOmniAudioEncoderConfig(
        audio_config=thinker.audio_config.to_dict(),
        audio_token_id=thinker.audio_token_id,
    )


def _vision_config(hf_config: Any) -> DuplexOmniVisionEncoderConfig:
    thinker, _ = _thinker_and_talker(hf_config)
    return DuplexOmniVisionEncoderConfig(vision_config=thinker.vision_config.to_dict())


def _text_encoder_config(hf_config: Any) -> DuplexOmniTextEncoderConfig:
    thinker, _ = _thinker_and_talker(hf_config)
    text_config = thinker.text_config
    if bool(getattr(text_config, "tie_word_embeddings", False)):
        raise ValueError(
            "duplexomni: checkpoint reports tied embeddings, but DuplexOmni / Qwen3-Omni ships an untied lm_head."
        )
    return DuplexOmniTextEncoderConfig(
        vocab_size=text_config.vocab_size,
        hidden_size=text_config.hidden_size,
        tie_word_embeddings=False,
        lm_head_bias=False,
        add_speech_system_prompt=False,
    )


def _llm_config(hf_config: Any) -> DuplexOmniLlmConfig:
    thinker, talker = _thinker_and_talker(hf_config)
    return DuplexOmniLlmConfig(
        text_config=thinker.text_config.to_dict(),
        spatial_merge_size=thinker.vision_config.spatial_merge_size,
        position_id_per_seconds=thinker.position_id_per_seconds,
        accept_hidden_layer=talker.accept_hidden_layer,
        use_top_hidden=True,
    )


def _talker_config(hf_config: Any) -> DuplexOmniTalkerConfig:
    _, talker = _thinker_and_talker(hf_config)
    return DuplexOmniTalkerConfig(talker_config=talker.to_dict())


def _codec_config(hf_config: Any) -> DuplexOmniCodecConfig:
    code2wav = getattr(hf_config, "code2wav_config", None)
    return DuplexOmniCodecConfig(
        code2wav_config=code2wav.to_dict() if code2wav is not None else None,
        allow_missing_mimi_encoder=True,
    )


DUPLEXOMNI_HF_LAYOUT = OmniHFLayout(
    modules={
        "duplexomni_audio": OmniHFModuleLayout(
            key_prefixes=(
                ("thinker.model.audio_tower.", "audio_tower."),
                ("thinker.audio_tower.", "audio_tower."),
            ),
            build_config=_audio_config,
            build_assets=_mel_extractor,
        ),
        "duplexomni_vision": OmniHFModuleLayout(
            key_prefixes=(
                ("thinker.model.visual.", "visual."),
                ("thinker.visual.", "visual."),
            ),
            build_config=_vision_config,
            build_assets=_media_processors,
        ),
        "duplexomni_text_encoder": OmniHFModuleLayout(
            key_prefixes=(
                ("thinker.model.language_model.embed_tokens.", "embed_tokens."),
                ("thinker.model.embed_tokens.", "embed_tokens."),
                ("thinker.lm_head.", "lm_head."),
            ),
            build_config=_text_encoder_config,
            build_assets=_tokenizer,
        ),
        "duplexomni_llm": OmniHFModuleLayout(
            key_prefixes=(
                ("thinker.model.language_model.", "language_model."),
                ("thinker.model.", "language_model."),
            ),
            build_config=_llm_config,
        ),
        "duplexomni_talker": OmniHFModuleLayout(
            key_prefixes=(("talker.", "talker."),),
            build_config=_talker_config,
        ),
        "duplexomni_codec": OmniHFModuleLayout(
            key_prefixes=(("code2wav.", "code2wav."),),
            build_config=_codec_config,
        ),
    },
    graph_dir="configs/seed_omni/DuplexOmni",
    training_graphs={
        "thinker": "train/thinker/graph_train.yaml",
        "talker": "train/talker/graph_train.yaml",
        "joint": "train/joint/graph_train.yaml",
    },
    generation_graphs={
        "duplex_tick": "infer/duplex_tick/graph.yaml",
    },
    infer_type="duplex_tick",
)


@OMNI_HF_LAYOUT_REGISTRY.register("duplexomni")
def _register_duplexomni_hf_layout(source_path: str | None = None) -> OmniHFLayout:
    del source_path
    return DUPLEXOMNI_HF_LAYOUT


__all__ = ["DUPLEXOMNI_HF_LAYOUT"]
