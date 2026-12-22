"""Configuration for the DuplexOmni thinker backbone (LLM) module."""

from ...qwen3omni.llm.configuration import Qwen3OmniLlmConfig


class DuplexOmniLlmConfig(Qwen3OmniLlmConfig):
    """DuplexOmni thinker backbone config.

    Unlike turn-based Qwen3-Omni (which reads an interior layer
    ``accept_hidden_layer=24``), DuplexOmni conditions the Talker on the
    Thinker's **final post-RMSNorm top hidden state** (``last_hidden_state``)
    paired with the input embeddings (``use_top_hidden=True``).
    """

    model_type = "duplexomni_llm"

    def __init__(self, use_top_hidden: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.use_top_hidden = bool(use_top_hidden)


__all__ = ["DuplexOmniLlmConfig"]
