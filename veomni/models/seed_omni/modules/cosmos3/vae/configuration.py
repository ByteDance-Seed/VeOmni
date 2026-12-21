"""Config for :class:`Cosmos3Vae`."""

from typing import Any, Optional

from ...module_configuration_base import OmniModuleConfig


# Set by the VAE once the item's value is the normalized latent. The offline
# cache stores it with the item, so the VAE preprocessor leaves such an item alone
# when ``seedomni_cached`` replays it.
LATENT_KEY = "cosmos3_latent"

# Frame rate of the frames the VAE encoded (``None`` when the clip states none);
# the MoT's mRoPE spaces the latent frames by it.
FPS_KEY = "cosmos3_fps"


class Cosmos3VaeConfig(OmniModuleConfig):
    """The released ``vae/config.json`` and the latent patch size.

    ``vae_config`` is that file verbatim, so the module builds the same
    ``AutoencoderKLWan`` on any device (meta included) and loads the weights from
    its own subfolder. Frame selection belongs to ``Cosmos3VaePreprocessor``.
    """

    model_type = "cosmos3_vae"

    def __init__(
        self,
        vae_config: Optional[dict[str, Any]] = None,
        latent_patch_size: int = 2,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.vae_config = dict(vae_config or {})
        self.latent_patch_size = latent_patch_size

    @property
    def spatial_scale(self) -> int:
        return int(self.vae_config.get("scale_factor_spatial", 16))

    @property
    def temporal_scale(self) -> int:
        return int(self.vae_config.get("scale_factor_temporal", 4))
