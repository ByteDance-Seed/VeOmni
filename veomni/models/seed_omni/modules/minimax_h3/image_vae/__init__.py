from ... import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY, OMNI_PROCESSOR_REGISTRY


@OMNI_CONFIG_REGISTRY.register("minimax_h3_image_vae")
def _get_config():
    from .configuration import MiniMaxH3ImageVaeConfig

    return MiniMaxH3ImageVaeConfig


@OMNI_MODEL_REGISTRY.register("minimax_h3_image_vae")
def _get_model():
    from .modeling import MiniMaxH3ImageVaeModule

    return MiniMaxH3ImageVaeModule


@OMNI_PROCESSOR_REGISTRY.register("minimax_h3_image_vae")
def _get_processor():
    from .processing import MiniMaxH3ImageVaePreprocessor

    return MiniMaxH3ImageVaePreprocessor
