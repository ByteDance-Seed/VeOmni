# Copyright 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Plan parameter ownership before wrapping individual Qwen3 VLM stages with FSDP2."""

from collections.abc import Sequence
from itertools import pairwise


_ARCHITECTURES = {
    "qwen3_vl": "Qwen3VLForConditionalGeneration",
    "qwen3_vl_moe": "Qwen3VLMoeForConditionalGeneration",
    "qwen3_omni_moe": "Qwen3OmniMoeForConditionalGeneration",
}


def plan_qwen3_pipeline(config, pp_size: int, split_points: Sequence[int] = ()) -> tuple[tuple[str, ...], ...]:
    """Return parameter-bearing module paths for each stage, in global checkpoint coordinates.

    A split point is the index of the first decoder block on the next stage.
    The plan can be computed before model construction. It excludes parameterless
    operations such as rotary embeddings that each stage can recreate locally.
    """
    expected = _ARCHITECTURES.get(config.model_type)
    if expected is None:
        raise ValueError(f"Unsupported Qwen3 pipeline model type: {config.model_type}")
    if config.architectures and config.architectures[0] != expected:
        raise ValueError(f"Pipeline planning requires {expected}, got {config.architectures[0]}.")
    omni = config.model_type == "qwen3_omni_moe"
    head = config.thinker_config if omni else config
    text = head.text_config
    n_layers = text.num_hidden_layers
    if type(pp_size) is not int or not 1 <= pp_size <= n_layers:
        raise ValueError("Each pipeline stage needs at least one decoder layer.")
    if pp_size > 1 and getattr(head, "tie_word_embeddings", False):
        raise ValueError("Pipeline stages cannot share tied input and output embeddings.")

    # DeepStack injects the selected vision features into consecutive decoder
    # blocks starting at zero, regardless of the selected vision layer numbers.
    first_min = max(1, len(head.vision_config.deepstack_visual_indexes))
    if first_min + pp_size - 1 > n_layers:
        raise ValueError("Too few decoder layers for the DeepStack prefix and the remaining stages.")
    if split_points:
        bounds = (0, *split_points, n_layers)
        if len(split_points) != pp_size - 1 or any(
            type(end) is not int or start >= end for start, end in pairwise(bounds)
        ):
            raise ValueError("Expected pp_size - 1 increasing split points strictly inside the decoder.")
        if bounds[1] < first_min:
            raise ValueError("Stage zero must own all decoder layers that receive DeepStack features.")
    else:
        # Balance by decoder depth, reserving the DeepStack prefix on stage zero.
        bounds = [0]
        for remaining in range(pp_size, 0, -1):
            width = (n_layers - bounds[-1] + remaining - 1) // remaining
            if remaining == pp_size:
                width = max(width, first_min)
            bounds.append(bounds[-1] + width)

    prefix = "thinker." if omni else ""
    decoder = f"{prefix}model.language_model"
    stages = []
    for start, end in pairwise(bounds):
        modules = []
        if start == 0:
            modules.extend((f"{prefix}model.visual", f"{decoder}.embed_tokens"))
            if omni:
                modules.append("thinker.model.audio_tower")
        modules.extend(f"{decoder}.layers.{index}" for index in range(start, end))
        if end == n_layers:
            modules.extend((f"{decoder}.norm", f"{prefix}lm_head"))
        stages.append(tuple(modules))
    return tuple(stages)
