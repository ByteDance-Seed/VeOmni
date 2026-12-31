from ... import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY


@OMNI_CONFIG_REGISTRY.register("minimax_h3_dit")
def _get_config():
    from .configuration import MiniMaxH3DiTConfig

    return MiniMaxH3DiTConfig


@OMNI_MODEL_REGISTRY.register("minimax_h3_dit")
def _get_model():
    from .modeling import MiniMaxH3DiTModule

    return MiniMaxH3DiTModule
