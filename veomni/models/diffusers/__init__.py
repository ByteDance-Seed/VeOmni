"""Registered Diffusers modeling that calls local ``VeomniOp`` handles."""

import diffusers

from . import hunyuanvideo15, ltx2_3, minimax_h3, minimax_h3_image, qwen_image, wan_t2v


__all__ = ["hunyuanvideo15", "ltx2_3", "minimax_h3", "minimax_h3_image", "qwen_image", "wan_t2v"]

_QWEN_IMAGE21_COMPONENTS = (
    "AutoencoderKLQwenImage21",
    "QwenImage21Pipeline",
    "QwenImage21Transformer2DModel",
)

if set(_QWEN_IMAGE21_COMPONENTS).issubset(dir(diffusers)):
    from . import qwen_image21

    __all__.append("qwen_image21")
