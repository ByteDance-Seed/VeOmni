"""ImageNet-1k: a class name and one generated image."""

from __future__ import annotations

import random

from ....models.seed_omni.utils.conversation import _IMG_TAG_KEY
from .registry import SEED_OMNI_PREPROCESSOR_REGISTRY


@SEED_OMNI_PREPROCESSOR_REGISTRY.register("imagenet1k")
def imagenet1k_preprocess(conversations, example, **kwargs):
    del kwargs
    class_labels = [item.strip() for item in conversations.split(",")]
    class_label = random.choice(class_labels)
    constructed = [
        ["user", ("text", class_label)],
        ["assistant", ("image", None, {_IMG_TAG_KEY: "gen"})],
    ]
    return constructed, {"image": list(example.get("images", []) or [])}
