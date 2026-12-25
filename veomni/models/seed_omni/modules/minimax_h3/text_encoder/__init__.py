from ... import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY, OMNI_PROCESSOR_REGISTRY


@OMNI_CONFIG_REGISTRY.register("minimax_h3_text_encoder")
def _get_config():
    from .configuration import MiniMaxH3TextEncoderConfig

    return MiniMaxH3TextEncoderConfig


@OMNI_MODEL_REGISTRY.register("minimax_h3_text_encoder")
def _get_model():
    from .modeling import MiniMaxH3TextEncoderModule

    return MiniMaxH3TextEncoderModule


@OMNI_PROCESSOR_REGISTRY.register("minimax_h3_text_encoder")
def _get_processor():
    from .processing import MiniMaxH3TextEncoderPreprocessor

    return MiniMaxH3TextEncoderPreprocessor
