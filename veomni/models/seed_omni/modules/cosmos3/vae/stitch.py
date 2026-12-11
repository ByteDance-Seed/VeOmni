"""Stitch Cosmos3 camera items into one clip.

Each video item already says where it sits: ``_stitch_row``, ``_stitch_col``,
and either ``_stitch_size`` or ``_stitch_scale``. This is the LIBERO pair and
the DROID concat, written by those preprocessors. It is not a layout language.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from veomni.data.seed_omni.utils.action_meta import (
    CAMERA_KEY,
    STITCH_COL_KEY,
    STITCH_ROW_KEY,
    STITCH_SCALE_KEY,
    STITCH_SIZE_KEY,
)
from veomni.models.seed_omni.utils.conversation import ConversationItem


_STITCH_META = {CAMERA_KEY, STITCH_ROW_KEY, STITCH_COL_KEY, STITCH_SIZE_KEY, STITCH_SCALE_KEY}


def stitch_camera_items(sample: list[ConversationItem]) -> list[ConversationItem]:
    """Replace camera items that carry a stitch place with one clip.

    A sample whose videos have no ``_stitch_row`` is returned unchanged.
    """
    videos = [item for item in sample if item.type == "video"]
    if not videos or not any(STITCH_ROW_KEY in item.meta for item in videos):
        return sample
    placed = [_placement(item) for item in videos]
    origin = _origin(placed)
    origin_hw = _target_hw(origin, _frames(origin).shape[-2:])
    rows = _rows(placed)
    stitched = [_stitch_row(row, origin, origin_hw) for row in rows]
    width = int(stitched[0].shape[-1])
    if any(int(row.shape[-1]) != width or tuple(row.shape[:2]) != tuple(stitched[0].shape[:2]) for row in stitched):
        shapes = [tuple(row.shape) for row in stitched]
        raise ValueError(f"Cosmos3 camera rows do not share a width and frame count: {shapes}.")
    combined = torch.cat(stitched, dim=-2)
    from veomni.data.seed_omni.utils.video import VideoInputs

    video = ConversationItem(
        type="video",
        value=VideoInputs(video=combined, audio=None),
        role=origin.role,
        meta={key: value for key, value in origin.meta.items() if key not in _STITCH_META},
    )
    kept: list[ConversationItem] = []
    inserted = False
    for item in sample:
        if item.type != "video":
            kept.append(item)
            continue
        if not inserted:
            kept.append(video)
            inserted = True
    sample.clear()
    sample.extend(kept)
    return sample


def _placement(item: ConversationItem) -> tuple[ConversationItem, int, int]:
    camera = item.meta.get(CAMERA_KEY, "")
    row = _index(item.meta.get(STITCH_ROW_KEY), STITCH_ROW_KEY, camera)
    col = _index(item.meta.get(STITCH_COL_KEY), STITCH_COL_KEY, camera)
    size = item.meta.get(STITCH_SIZE_KEY)
    scale = item.meta.get(STITCH_SCALE_KEY)
    if size is not None and scale is not None:
        raise ValueError(f"Cosmos3 camera {camera!r} has both {STITCH_SIZE_KEY} and {STITCH_SCALE_KEY}.")
    if size is None and scale is None:
        raise ValueError(f"Cosmos3 camera {camera!r} needs {STITCH_SIZE_KEY} or {STITCH_SCALE_KEY}.")
    return item, row, col


def _origin(placed: list[tuple[ConversationItem, int, int]]) -> ConversationItem:
    positions = {(row, col) for _, row, col in placed}
    if len(positions) != len(placed) or (0, 0) not in positions:
        raise ValueError(f"Cosmos3 cameras need unique places including row 0 column 0, got {sorted(positions)}.")
    return next(item for item, row, col in placed if row == 0 and col == 0)


def _rows(placed: list[tuple[ConversationItem, int, int]]) -> list[list[ConversationItem]]:
    row_ids = sorted({row for _, row, _ in placed})
    if row_ids != list(range(len(row_ids))):
        raise ValueError(f"Cosmos3 camera rows must be 0..{len(row_ids) - 1}, got {row_ids}.")
    rows = []
    for row_id in row_ids:
        cells = sorted((col, item) for item, row, col in placed if row == row_id)
        cols = [col for col, _ in cells]
        if cols != list(range(len(cols))):
            raise ValueError(f"Cosmos3 camera row {row_id} columns must be 0..{len(cols) - 1}, got {cols}.")
        rows.append([item for _, item in cells])
    return rows


def _stitch_row(row: list[ConversationItem], origin: ConversationItem, origin_hw: tuple[int, int]) -> torch.Tensor:
    frames = []
    for item in row:
        decoded = _frames(item)
        size = origin_hw if item is origin else _target_hw(item, decoded.shape[-2:], origin_hw)
        frames.append(_resize(decoded, size))
    if any(tuple(frame.shape[:3]) != tuple(frames[0].shape[:3]) for frame in frames):
        shapes = [tuple(frame.shape) for frame in frames]
        raise ValueError(f"Cosmos3 cameras in one row do not share a height and frame count: {shapes}.")
    return torch.cat(frames, dim=-1)


def _target_hw(
    item: ConversationItem,
    decoded_hw: tuple[int, int],
    origin_hw: tuple[int, int] | None = None,
) -> tuple[int, int]:
    camera = item.meta.get(CAMERA_KEY, "")
    size = item.meta.get(STITCH_SIZE_KEY)
    if size is not None:
        if not isinstance(size, (list, tuple)) or len(size) != 2:
            raise ValueError(f"{STITCH_SIZE_KEY} must be [height, width], got {size!r}.")
        height, width = int(size[0]), int(size[1])
    else:
        scale = float(item.meta[STITCH_SCALE_KEY])
        if scale <= 0:
            raise ValueError(f"{STITCH_SCALE_KEY} must be positive, got {scale}.")
        base = decoded_hw if origin_hw is None else origin_hw
        height, width = round(base[0] * scale), round(base[1] * scale)
    if height < 1 or width < 1:
        raise ValueError(f"Cosmos3 camera {camera!r} resized to {(height, width)}.")
    return height, width


def _index(value: Any, name: str, camera: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Cosmos3 camera {camera!r} {name} must be a non-negative int, got {value!r}.")
    return value


def _frames(item: ConversationItem) -> torch.Tensor:
    from veomni.data.seed_omni.utils.video import VideoInputs

    value = item.value
    frames = value.video if isinstance(value, VideoInputs) else value
    if not torch.is_tensor(frames) or frames.ndim != 4:
        raise ValueError(f"Cosmos3 camera {item.meta.get(CAMERA_KEY)!r} has no (T, C, H, W) frames.")
    return frames


def _resize(frames: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if tuple(frames.shape[-2:]) == size:
        return frames
    flat = frames.reshape(-1, int(frames.shape[1]), int(frames.shape[-2]), int(frames.shape[-1])).float()
    resized = F.interpolate(flat, size=size, mode="bilinear", align_corners=False)
    return (
        resized.round()
        .clamp(0, 255)
        .to(torch.uint8)
        .reshape(int(frames.shape[0]), int(frames.shape[1]), size[0], size[1])
    )
