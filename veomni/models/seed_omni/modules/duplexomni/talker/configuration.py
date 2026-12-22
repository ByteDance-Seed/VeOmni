"""Configuration for the DuplexOmni cross-slice interleaved Talker + MTP module."""

from ...qwen3omni.talker.configuration import Qwen3OmniTalkerConfig


class DuplexOmniTalkerConfig(Qwen3OmniTalkerConfig):
    """DuplexOmni Talker config extending Qwen3-Omni Talker weights with TDM settings.

    Attributes
    ----------
    real_codec_tokens_per_turn:
        Number of Mimi RVQ frames per 480 ms slice (default ``6`` = 480 ms / 80 ms).
    ar_loss_weight:
        Weight on Talker layer-0 + ``codec_eos`` causal cross-entropy loss.
    mtp_loss_weight:
        Weight on Code Predictor residual-layer (groups ``1..G-1``) cross-entropy loss.
    talker_max_seq_len:
        Optional cap on the interleaved Talker sequence length; when exceeded,
        earliest turns are evicted first (matching upstream ``qwen3_omni_e2e.py``).
        ``0`` falls back to ``talker_config.text_config.max_position_embeddings``.
    mtp_mode:
        ``"single_pass"`` (exact single causal pass over length ``G``) or
        ``"sequential"`` (upstream 15-iteration reference loop; mathematically identical).
    """

    model_type = "duplexomni_talker"

    def __init__(
        self,
        real_codec_tokens_per_turn: int = 6,
        ar_loss_weight: float = 1.0,
        mtp_loss_weight: float = 1.0,
        talker_max_seq_len: int = 0,
        mtp_mode: str = "single_pass",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.real_codec_tokens_per_turn = int(real_codec_tokens_per_turn)
        self.ar_loss_weight = float(ar_loss_weight)
        self.mtp_loss_weight = float(mtp_loss_weight)
        self.talker_max_seq_len = int(talker_max_seq_len)
        if mtp_mode not in ("single_pass", "sequential"):
            raise ValueError(
                f"DuplexOmniTalkerConfig: mtp_mode must be 'single_pass' or 'sequential', got {mtp_mode!r}"
            )
        self.mtp_mode = mtp_mode


__all__ = ["DuplexOmniTalkerConfig"]
