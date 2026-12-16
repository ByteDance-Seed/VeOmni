"""Cosmos3 domain-specific action projections and flow-matching loss."""

from ... import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY


@OMNI_CONFIG_REGISTRY.register("cosmos3_action")
def register_cosmos3_action_config():
    from .configuration import Cosmos3ActionConfig

    return Cosmos3ActionConfig


@OMNI_MODEL_REGISTRY.register("cosmos3_action")
def register_cosmos3_action_model():
    from .modeling import Cosmos3Action

    return Cosmos3Action
