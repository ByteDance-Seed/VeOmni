"""Janus text-encoder OmniModule."""

from ... import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY


@OMNI_CONFIG_REGISTRY.register("janus_text_encoder")
def register_janus_text_encoder_config():
    from .configuration import JanusTextEncoderConfig

    return JanusTextEncoderConfig


@OMNI_MODEL_REGISTRY.register("janus_text_encoder")
def register_janus_text_encoder_model():
    from .modeling import JanusTextEncoder

    return JanusTextEncoder
