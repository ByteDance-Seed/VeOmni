"""Cosmos3 VAE: the frozen Wan2.2 ``AutoencoderKLWan`` and Cosmos3's latent normalization."""

from typing import Any, Dict, Optional

import torch

from ....mixins.base_mixin import BaseMixin
from ....mixins.offline_encoding_mixin import OfflineEncodingMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem, iter_desired_items
from ...module_modeling_base import PretrainedOmniModule
from ..item_meta import LATENT_KEY
from .configuration import Cosmos3VaeConfig
from .processing import Cosmos3VaePreprocessor


class Cosmos3Vae(BaseMixin, TrainingModuleMixin, OfflineEncodingMixin, PretrainedOmniModule):
    """``encode`` (online) == ``online_process(offline_encode(...))``.

    The reference trains against the posterior *mode*, not a sample, so the whole
    encoding is deterministic and caches as is: ``offline_encode`` is ``encode``,
    and ``online_process`` has nothing left to do.
    """

    config_class = Cosmos3VaeConfig
    preprocessor_class = Cosmos3VaePreprocessor
    main_input_name = "videos"

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        # The diffusers VAE runs its own attention, not an HF attention backend.
        return attn_implementation

    def __init__(self, config: Cosmos3VaeConfig):
        super().__init__(config)
        from diffusers import AutoencoderKLWan

        self.vae = AutoencoderKLWan.from_config(config.vae_config)
        self.post_init()

    def freeze_model(self) -> None:
        self.requires_grad_(False)

    @torch.no_grad()
    def encode(self, videos: list[torch.Tensor], **kwargs: Any) -> Dict[str, list[torch.Tensor]]:
        """``(3, T, H, W)`` clips in ``[-1, 1]`` -> normalized ``(C, T_lat, H/16, W/16)`` latents."""
        del kwargs
        return {"latents": [self._encode_clip(video) for video in videos]}

    def offline_encode(self, videos: list[torch.Tensor], **kwargs: Any) -> Dict[str, list[torch.Tensor]]:
        return self.encode(videos, **kwargs)

    def online_process(self, **kwargs: Any) -> Dict[str, Any]:
        """The cached latent is already final; reads nothing, so it runs on meta."""
        del kwargs
        return {}

    def _encode_clip(self, video: torch.Tensor) -> torch.Tensor:
        latent = self.vae.encode(video.unsqueeze(0)).latent_dist.mode()
        mean = self._channel_stats("latents_mean", like=latent)
        std = self._channel_stats("latents_std", like=latent)
        return ((latent - mean) / std)[0]

    def _channel_stats(self, name: str, *, like: torch.Tensor) -> torch.Tensor:
        values = [float(value) for value in self.config.vae_config[name]]
        return torch.as_tensor(values, dtype=like.dtype, device=like.device).view(1, -1, 1, 1, 1)


class TrainingMixin(TrainingModuleMixin):
    config: Cosmos3VaeConfig
    device: torch.device
    dtype: torch.dtype

    @pre_forward("encode", "offline_encode")
    def encode_pre(
        self, conversation_list: Optional[list[list[ConversationItem]]] = None, **kwargs: Any
    ) -> Dict[str, Any]:
        del kwargs
        self._conversation_carrier = conversation_list
        self._clip_items = [
            item
            for item in iter_desired_items(conversation_list or [], types=["video"])
            if not item.meta.get(LATENT_KEY)
        ]
        return {
            "videos": [item.value.to(self.device, dtype=self.dtype, non_blocking=True) for item in self._clip_items]
        }

    @post_forward("encode", "offline_encode")
    def encode_post(self, latents: list[torch.Tensor]) -> Dict[str, Any]:
        # Written here, on the batch's own items: the endpoint body sees FSDP's input copies.
        for item, latent in zip(self._clip_items, latents):
            item.value = latent
            item.meta[LATENT_KEY] = True
        conversation = self._conversation_carrier
        self._conversation_carrier, self._clip_items = None, []
        return {"conversation_list": conversation}

    @pre_forward("online_process")
    def online_process_pre(
        self, conversation_list: Optional[list[list[ConversationItem]]] = None, **kwargs: Any
    ) -> Dict[str, Any]:
        del kwargs
        raw = sum(
            1 for item in iter_desired_items(conversation_list or [], types=["video"]) if not item.meta.get(LATENT_KEY)
        )
        if raw:
            raise ValueError(
                f"cosmos3_vae.online_process got {raw} clip(s) that were never encoded. It reads latents from the "
                "offline cache: train with `data.data_type: seedomni_cached` on a cache written by "
                "`train.training_task: offline_embedding`."
            )
        return {}

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None
        self._clip_items: list[ConversationItem] = []


__all__ = ["Cosmos3Vae"]
