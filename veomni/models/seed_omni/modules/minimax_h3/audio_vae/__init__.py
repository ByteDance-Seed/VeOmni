from ... import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY, OMNI_PROCESSOR_REGISTRY


@OMNI_CONFIG_REGISTRY.register("minimax_h3_audio_vae")
def _get_config():
    from .configuration import MiniMaxH3AudioVaeConfig

    return MiniMaxH3AudioVaeConfig


@OMNI_MODEL_REGISTRY.register("minimax_h3_audio_vae")
def _get_model():
    from .modeling import MiniMaxH3AudioVaeModule

    return MiniMaxH3AudioVaeModule


@OMNI_PROCESSOR_REGISTRY.register("minimax_h3_audio_vae")
def _get_processor():
    from .processing import MiniMaxH3AudioVaePreprocessor

    return MiniMaxH3AudioVaePreprocessor
