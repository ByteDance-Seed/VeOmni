"""Lazy registration for the MAGI-2 diffusion backbone."""

from veomni.models.registry import MODEL_CONFIG_REGISTRY, MODELING_REGISTRY


@MODEL_CONFIG_REGISTRY.register("magi2")
def register_magi2_config():
    from .configuration_magi2 import Magi2Config

    return Magi2Config


@MODELING_REGISTRY.register("magi2")
def register_magi2_modeling(_architecture: str | None = None):
    from .modeling_magi2 import Magi2Transformer

    return Magi2Transformer
