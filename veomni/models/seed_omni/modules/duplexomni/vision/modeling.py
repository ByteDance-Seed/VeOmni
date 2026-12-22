"""DuplexOmni vision tower — reuses Qwen3-Omni ViT + incremental tick inference."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ....utils.conversation import ConversationItem
from ...qwen3omni.vision.modeling import Qwen3OmniVisionEncoder
from ...qwen3omni.vision.processing import _OMNI_GRID
from ..carrier import DUPLEX_ENCODED_FLAG
from .configuration import DuplexOmniVisionEncoderConfig
from .processing import DuplexOmniVisionPreprocessor


class DuplexOmniVisionEncoder(Qwen3OmniVisionEncoder):
    """DuplexOmni vision encoder with incremental per-tick encoding."""

    config_class = DuplexOmniVisionEncoderConfig
    preprocessor_class = DuplexOmniVisionPreprocessor

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if not conversation_list:
            return {"conversation_list": conversation_list}
        # Only encode visual items that still carry raw `_OMNI_GRID` and have not
        # been encoded in a previous tick.
        pending = [
            p
            for p in conversation_list
            if p.type in ("image", "video") and _OMNI_GRID in p.meta and not p.meta.get(DUPLEX_ENCODED_FLAG)
        ]
        if not pending:
            return {"conversation_list": conversation_list}
        super().generate(conversation_list=pending, **kwargs)
        for item in pending:
            item.meta[DUPLEX_ENCODED_FLAG] = True
        return {"conversation_list": conversation_list}


__all__ = ["DuplexOmniVisionEncoder"]
