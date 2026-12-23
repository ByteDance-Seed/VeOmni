"""Registry and dispatch for SeedOmni dataset preprocessors."""

from __future__ import annotations

from ....utils.registry import Registry


SEED_OMNI_PREPROCESSOR_REGISTRY = Registry("SeedOmniPreprocessor")


def conv_preprocess(source: str, conversations, example, **kwargs) -> tuple[list, dict[str, list]]:
    """Dispatch ``source`` to its registered preprocessor.

    Returns ``(constructed, media_refs)``:

    * ``constructed`` — the ``[[role, (type, value) | (type, value, meta), ...],
      ...]`` layout.
    * ``media_refs`` — per-sample media refs **keyed by the item type they pair
      with**: ``{"image": [...], "video": [...], "audio": [...]}``. An absent key
      means the sample has none of that modality, so a text-only preprocessor
      returns ``{}``.

    Keyed rather than positional because this registry is an extension point —
    a preprocessor for a private corpus lives outside this repo — and the
    modality list is still growing (action, 3d, camera). A tuple makes every
    new modality a change to every implementation and to every unpack site; a
    dict makes it one new key, read by whoever knows that key.

    Using the item ``type`` as the key is what keeps the pairing readable:
    ``media_refs["image"]`` is consumed by the ``("image", None)`` turns, in
    order. Lengths must match per modality — pairing is positional and the
    preprocessor owns that alignment (the multi-turn edit preprocessor
    duplicates copy-image refs to express reuse).
    """
    return SEED_OMNI_PREPROCESSOR_REGISTRY[source](conversations, example, **kwargs)
