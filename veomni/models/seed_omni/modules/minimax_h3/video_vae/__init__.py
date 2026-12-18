from ... import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY, OMNI_PROCESSOR_REGISTRY


@OMNI_CONFIG_REGISTRY.register("minimax_h3_video_vae")
def _get_config():
    from .configuration import MiniMaxH3VideoVaeConfig

    return MiniMaxH3VideoVaeConfig


@OMNI_MODEL_REGISTRY.register("minimax_h3_video_vae")
def _get_model():
    from .modeling import MiniMaxH3VideoVaeModule

    return MiniMaxH3VideoVaeModule


@OMNI_PROCESSOR_REGISTRY.register("minimax_h3_video_vae")
def _get_processor():
    from .processing import MiniMaxH3VideoVaePreprocessor

    return MiniMaxH3VideoVaePreprocessor
