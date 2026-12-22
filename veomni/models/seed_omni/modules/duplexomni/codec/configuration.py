"""Configuration for the DuplexOmni audio codec (precomputed Mimi pass-through + Code2Wav)."""

from ...qwen3omni.codec.configuration import Qwen3OmniCodecConfig


class DuplexOmniCodecConfig(Qwen3OmniCodecConfig):
    """DuplexOmni audio codec config.

    Adds ``allow_missing_mimi_encoder`` (default ``True``): in DuplexOmni
    training with ``train_e2e_codec_*.parquet``, Mimi RVQ targets are
    precomputed offline so training does not need to load ``kyutai/mimi``
    encoder weights. If raw assistant waveforms are passed without precomputed
    codes, online Mimi encoding is still used when Mimi weights are loaded (and
    raises a clear error if Mimi weights are absent).
    """

    model_type = "duplexomni_codec"

    def __init__(self, allow_missing_mimi_encoder: bool = True, **kwargs):
        self.allow_missing_mimi_encoder = bool(allow_missing_mimi_encoder)
        super().__init__(**kwargs)

    def _check_halves_agree(self) -> None:
        if getattr(self, "allow_missing_mimi_encoder", False) and not getattr(self, "encoder_from_checkpoint", False):
            return
        super()._check_halves_agree()


__all__ = ["DuplexOmniCodecConfig"]
