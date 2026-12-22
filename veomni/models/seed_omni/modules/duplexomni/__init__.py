"""DuplexOmni full-duplex module registrations (lazy imports via OMNI_*_REGISTRY)."""

from .. import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY, OMNI_PROCESSOR_REGISTRY
from . import convert_model, hf_layout  # noqa: F401


@OMNI_CONFIG_REGISTRY.register("duplexomni_audio")
def _duplexomni_audio_config():
    from .audio.configuration import DuplexOmniAudioEncoderConfig

    return DuplexOmniAudioEncoderConfig


@OMNI_MODEL_REGISTRY.register("duplexomni_audio")
def _duplexomni_audio_model():
    from .audio.modeling import DuplexOmniAudioEncoder

    return DuplexOmniAudioEncoder


@OMNI_PROCESSOR_REGISTRY.register("duplexomni_audio")
def _duplexomni_audio_processor():
    from .audio.processing import DuplexOmniAudioPreprocessor

    return DuplexOmniAudioPreprocessor


@OMNI_CONFIG_REGISTRY.register("duplexomni_vision")
def _duplexomni_vision_config():
    from .vision.configuration import DuplexOmniVisionEncoderConfig

    return DuplexOmniVisionEncoderConfig


@OMNI_MODEL_REGISTRY.register("duplexomni_vision")
def _duplexomni_vision_model():
    from .vision.modeling import DuplexOmniVisionEncoder

    return DuplexOmniVisionEncoder


@OMNI_PROCESSOR_REGISTRY.register("duplexomni_vision")
def _duplexomni_vision_processor():
    from .vision.processing import DuplexOmniVisionPreprocessor

    return DuplexOmniVisionPreprocessor


@OMNI_CONFIG_REGISTRY.register("duplexomni_text_encoder")
def _duplexomni_text_encoder_config():
    from .text_encoder.configuration import DuplexOmniTextEncoderConfig

    return DuplexOmniTextEncoderConfig


@OMNI_MODEL_REGISTRY.register("duplexomni_text_encoder")
def _duplexomni_text_encoder_model():
    from .text_encoder.modeling import DuplexOmniTextEncoder

    return DuplexOmniTextEncoder


@OMNI_PROCESSOR_REGISTRY.register("duplexomni_text_encoder")
def _duplexomni_text_encoder_processor():
    from .text_encoder.processing import DuplexOmniTextEncoderPreprocessor

    return DuplexOmniTextEncoderPreprocessor


@OMNI_CONFIG_REGISTRY.register("duplexomni_llm")
def _duplexomni_llm_config():
    from .llm.configuration import DuplexOmniLlmConfig

    return DuplexOmniLlmConfig


@OMNI_MODEL_REGISTRY.register("duplexomni_llm")
def _duplexomni_llm_model():
    from .llm.modeling import DuplexOmniLlm

    return DuplexOmniLlm


@OMNI_CONFIG_REGISTRY.register("duplexomni_talker")
def _duplexomni_talker_config():
    from .talker.configuration import DuplexOmniTalkerConfig

    return DuplexOmniTalkerConfig


@OMNI_MODEL_REGISTRY.register("duplexomni_talker")
def _duplexomni_talker_model():
    from .talker.modeling import DuplexOmniTalker

    return DuplexOmniTalker


@OMNI_CONFIG_REGISTRY.register("duplexomni_codec")
def _duplexomni_codec_config():
    from .codec.configuration import DuplexOmniCodecConfig

    return DuplexOmniCodecConfig


@OMNI_MODEL_REGISTRY.register("duplexomni_codec")
def _duplexomni_codec_model():
    from .codec.modeling import DuplexOmniCodec

    return DuplexOmniCodec


@OMNI_PROCESSOR_REGISTRY.register("duplexomni_codec")
def _duplexomni_codec_processor():
    from .codec.processing import DuplexOmniCodecPreprocessor

    return DuplexOmniCodecPreprocessor
