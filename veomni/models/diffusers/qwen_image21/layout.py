"""Qwen-Image 2.1 prompt layout shared by cached training and direct DiT calls."""

from itertools import groupby
from math import prod


TOKENS_PER_SLOT = 4


def prompt_segments(image_slots, reference_shapes):
    """Return (start, end, is_text) spans in latent-token coordinates, excluding the target."""
    sizes = (prod(shape) for shape in reference_shapes)
    segments = []
    start = 0
    for is_image, slots in groupby(image_slots):
        count = sum(1 for _ in slots)
        if not is_image:
            segments.append((start, start + count, True))
            start += count
            continue

        # Adjacent images share one run of slots but have separate RoPE grids and attention spans.
        remaining = count * TOKENS_PER_SLOT
        while remaining:
            size = next(sizes, 0)
            if not 0 < size <= remaining or size % TOKENS_PER_SLOT:
                raise ValueError("Each reference image must occupy contiguous slots matching its VAE grid.")
            segments.append((start, start + size, False))
            start += size
            remaining -= size
    if next(sizes, None) is not None:
        raise ValueError("Missing image slots for a reference VAE grid.")
    return segments
