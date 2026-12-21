"""Per-embodiment action projections shared by policy training and inference."""

import math
from typing import Any

import torch
from torch import nn

from ....mixins.base_mixin import BaseMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem, iter_desired_items
from ...module_modeling_base import PretrainedOmniModule
from ..flow_connector.flow_matching import flow_matching_loss
from .configuration import DOMAIN_ID_KEY, RAW_ACTION_DIM_KEY, Cosmos3ActionConfig
from .processing import Cosmos3ActionPreprocessor


class _Weight(nn.Module):
    """Keep the release's ``*.weight`` names and initialize each parameter on its owning leaf."""

    def __init__(self, domains: int, width: int, *, fan_in: int | None = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(domains, width))
        self.fan_in = fan_in


class _ActionProjection(nn.Module):
    """One flattened linear map per embodiment, stored as ``fc.weight`` and ``bias.weight``."""

    def __init__(self, num_domains: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.fc = _Weight(num_domains, in_features * out_features, fan_in=in_features)
        self.bias = _Weight(num_domains, out_features)

    def forward(self, tokens: torch.Tensor, domain_id: int) -> torch.Tensor:
        domains = self.fc.weight.shape[0]
        if not 0 <= domain_id < domains:
            raise ValueError(f"domain id {domain_id} is outside 0..{domains - 1}.")
        weight = self.fc.weight[domain_id].view(self.in_features, self.out_features)
        return tokens.to(weight) @ weight + self.bias.weight[domain_id].to(weight.dtype)


class TrainingMixin(TrainingModuleMixin):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._actions: list[ConversationItem] = []

    @pre_forward("embed")
    def embed_pre(
        self,
        conversation_list: list[list[ConversationItem]],
        time_embeddings: list[torch.Tensor],
        action_mask: list[torch.Tensor],
        **kwargs: Any,
    ) -> dict[str, Any]:
        self._actions = [item for item in iter_desired_items(conversation_list, types=["action"]) if not item.is_dummy]
        return {
            "noisy_actions": [item.value for item in self._actions],
            "domain_ids": [int(item.meta[DOMAIN_ID_KEY]) for item in self._actions],
            "time_embeddings": time_embeddings,
            "action_mask": action_mask,
        }

    @post_forward("embed")
    def embed_post(self, action_hidden: list[torch.Tensor]) -> dict[str, Any]:
        for item, hidden in zip(self._actions, action_hidden, strict=True):
            item.value = hidden
        self._actions = []
        return {}

    @pre_forward("decode")
    def decode_pre(
        self,
        conversation_list: list[list[ConversationItem]],
        action_target: list[torch.Tensor],
        action_mask: list[torch.Tensor],
        **kwargs: Any,
    ) -> dict[str, Any]:
        actions = [item for item in iter_desired_items(conversation_list, types=["action"]) if not item.is_dummy]
        return {
            "action_hidden": [item.value for item in actions],
            "domain_ids": [int(item.meta[DOMAIN_ID_KEY]) for item in actions],
            "raw_action_dims": [int(item.meta[RAW_ACTION_DIM_KEY]) for item in actions],
            "action_target": action_target,
            "action_mask": action_mask,
        }


class Cosmos3Action(TrainingMixin, BaseMixin, PretrainedOmniModule):
    """Project actions to and from MoT rows. The flow connector owns time and noise."""

    config_class = Cosmos3ActionConfig
    preprocessor_class = Cosmos3ActionPreprocessor
    main_input_name = "noisy_actions"

    def _check_and_adjust_attn_implementation(self, attn_implementation: str, **kwargs: Any) -> str:
        return attn_implementation

    def __init__(self, config: Cosmos3ActionConfig) -> None:
        super().__init__(config)
        self.action_proj_in = _ActionProjection(config.num_embodiment_domains, config.action_dim, config.hidden_size)
        self.action_proj_out = _ActionProjection(config.num_embodiment_domains, config.hidden_size, config.action_dim)
        self.action_modality_embed = nn.Parameter(torch.empty(config.hidden_size))
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, _Weight):
            if module.fan_in is None:
                nn.init.zeros_(module.weight)
            else:
                std = 1.0 / math.sqrt(module.fan_in)
                nn.init.trunc_normal_(module.weight, std=std, a=-3 * std, b=3 * std)
        elif module is self:
            std = 1.0 / math.sqrt(self.config.hidden_size)
            nn.init.trunc_normal_(self.action_modality_embed, std=std, a=-3 * std, b=3 * std)

    def embed(
        self,
        noisy_actions: list[torch.Tensor],
        domain_ids: list[int],
        time_embeddings: list[torch.Tensor],
        action_mask: list[torch.Tensor],
        **kwargs: Any,
    ) -> dict[str, list[torch.Tensor]]:
        """Clean rows receive the modality embedding but no timestep conditioning."""
        hidden = []
        for tokens, domain, time, mask in zip(noisy_actions, domain_ids, time_embeddings, action_mask, strict=True):
            projected = self.action_proj_in(tokens, domain)
            projected = projected + self.action_modality_embed.to(projected)
            weight = (1.0 - mask).to(projected).reshape(-1, 1)
            hidden.append(projected + time.to(projected) * weight)
        return {"action_hidden": hidden}

    def decode(
        self,
        action_hidden: list[torch.Tensor],
        domain_ids: list[int],
        raw_action_dims: list[int],
        action_target: list[torch.Tensor],
        action_mask: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Exclude padding, but keep fully conditioned samples in the graph with zero loss."""
        losses = []
        for hidden, domain, width, target, mask in zip(
            action_hidden, domain_ids, raw_action_dims, action_target, action_mask, strict=True
        ):
            prediction = self.action_proj_out(hidden, domain)
            if not 1 <= width <= prediction.shape[-1]:
                raise ValueError(f"raw_action_dim must be in 1..{prediction.shape[-1]}, got {width}.")
            losses.append(
                flow_matching_loss(
                    [prediction[:, :width].float()],
                    [target[:, :width].to(device=prediction.device, dtype=torch.float32)],
                    condition_mask=[mask.to(device=prediction.device, dtype=torch.float32)],
                    loss_scale=1.0,
                )
            )
        loss = torch.stack(losses).mean()
        return {"_loss": loss, "action_loss": loss}

    @torch.no_grad()
    def read_velocity(
        self, action_branches: tuple[torch.Tensor, torch.Tensor], domain_ids: list[int], **kwargs: Any
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Read both CFG branches for the same embodiment before guidance."""
        (domain,) = domain_ids
        positive, negative = action_branches
        return {"action_velocities": (self.action_proj_out(positive, domain), self.action_proj_out(negative, domain))}
