"""Config for the per-embodiment Cosmos3 action module."""

from typing import Any

from ...module_configuration_base import OmniModuleConfig


class Cosmos3ActionConfig(OmniModuleConfig):
    model_type = "cosmos3_action"

    def __init__(
        self,
        hidden_size: int = 4096,
        action_dim: int = 64,
        num_embodiment_domains: int = 32,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if min(hidden_size, action_dim, num_embodiment_domains) < 1:
            raise ValueError("hidden_size, action_dim and num_embodiment_domains must be positive.")
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.num_embodiment_domains = num_embodiment_domains
