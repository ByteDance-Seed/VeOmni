"""CPU preprocessor for the DuplexOmni vision encoder module."""

from ...qwen3omni.vision.processing import Qwen3OmniVisionPreprocessor


class DuplexOmniVisionPreprocessor(Qwen3OmniVisionPreprocessor):
    """Patchifies per-slice image/video inputs for DuplexOmni."""


__all__ = ["DuplexOmniVisionPreprocessor"]
