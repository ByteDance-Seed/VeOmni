"""Stitch a LeRobot camera grid into one clip.

The preprocessor declares the grid on the text item. This module does not
know which dataset produced it. A cell names a camera and either an absolute
``size`` or a ``scale`` of the first cell's decoded frame.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ....models.seed_omni.utils.conversation import ConversationItem
from .action_meta import CAMERA_KEY


LEROBOT_COMPOSE_KEY = "lerobot_compose"


def compose_lerobot_views(items: list[ConversationItem]) -> list[ConversationItem]:
    """Replace the camera clips with one clip laid out by ``lerobot_compose``."""
    from .video import VideoInputs

    text = [item for item in items if item.type == "text"]
    videos = [item for item in items if item.type == "video"]
    actions = [item for item in items if item.type == "action"]
    if len(text) != 1 or len(actions) != 1 or not videos:
        raise ValueError(
            "A LeRobot sample needs one text, one action, and its camera clips, "
            f"got {len(text)} text, {len(videos)} video, {len(actions)} action."
        )
    spec = text[0].meta.get(LEROBOT_COMPOSE_KEY)
    if not isinstance(spec, dict) or not spec.get("rows"):
        raise ValueError(f"LeRobot text is missing a {LEROBOT_COMPOSE_KEY} grid.")
    by_camera = _videos_by_camera(videos)
    rows = _rows(spec)
    grid_cameras = [str(cell["camera"]) for row in rows for cell in row]
    if len(grid_cameras) != len(set(grid_cameras)) or set(grid_cameras) != set(by_camera):
        raise ValueError(f"{LEROBOT_COMPOSE_KEY} cameras are {grid_cameras}, the clips are {sorted(by_camera)}.")
    reference = _frames(by_camera[str(rows[0][0]["camera"])])
    reference_hw = (int(reference.shape[-2]), int(reference.shape[-1]))
    stitched = [_stitch_row(row, by_camera, reference_hw) for row in rows]
    width = int(stitched[0].shape[-1])
    if any(int(row.shape[-1]) != width or tuple(row.shape[:2]) != tuple(stitched[0].shape[:2]) for row in stitched):
        shapes = [tuple(row.shape) for row in stitched]
        raise ValueError(f"LeRobot rows do not share a width and frame count: {shapes}.")
    combined = torch.cat(stitched, dim=-2)
    source = by_camera[str(rows[0][0]["camera"])]
    meta = {key: value for key, value in source.meta.items() if key not in {CAMERA_KEY, LEROBOT_COMPOSE_KEY}}
    video = ConversationItem(
        type="video",
        value=VideoInputs(video=combined, audio=None),
        role=source.role,
        meta=meta,
    )
    caption = ConversationItem(
        type="text",
        value=text[0].value,
        role=text[0].role,
        meta={key: value for key, value in text[0].meta.items() if key != LEROBOT_COMPOSE_KEY},
    )
    return [caption, video, actions[0]]


def _videos_by_camera(videos: list[ConversationItem]) -> dict[str, ConversationItem]:
    by_camera: dict[str, ConversationItem] = {}
    for item in videos:
        name = item.meta.get(CAMERA_KEY)
        if not isinstance(name, str) or not name or name in by_camera:
            raise ValueError(f"LeRobot clips need one unique {CAMERA_KEY}, got {name!r}.")
        by_camera[name] = item
    return by_camera


def _rows(spec: dict[str, Any]) -> list[list[dict[str, Any]]]:
    rows = spec["rows"]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{LEROBOT_COMPOSE_KEY} rows must be a non-empty list.")
    parsed = []
    for row in rows:
        if not isinstance(row, list) or not row:
            raise ValueError(f"{LEROBOT_COMPOSE_KEY} row must be a non-empty list of cells.")
        cells = []
        for cell in row:
            if not isinstance(cell, dict) or "camera" not in cell:
                raise ValueError(f"{LEROBOT_COMPOSE_KEY} cell needs a camera, got {cell!r}.")
            if "size" in cell and "scale" in cell:
                raise ValueError(f"{LEROBOT_COMPOSE_KEY} cell {cell['camera']!r} has both size and scale.")
            cells.append(cell)
        parsed.append(cells)
    return parsed


def _stitch_row(
    row: list[dict[str, Any]],
    by_camera: dict[str, ConversationItem],
    reference_hw: tuple[int, int],
) -> torch.Tensor:
    frames = []
    for cell in row:
        decoded = _frames(by_camera[str(cell["camera"])])
        frames.append(_resize(decoded, _target_size(cell, reference_hw)))
    if any(tuple(frame.shape[:3]) != tuple(frames[0].shape[:3]) for frame in frames):
        shapes = [tuple(frame.shape) for frame in frames]
        raise ValueError(f"LeRobot cells in one row do not share a height and frame count: {shapes}.")
    return torch.cat(frames, dim=-1)


def _target_size(cell: dict[str, Any], reference_hw: tuple[int, int]) -> tuple[int, int]:
    if "size" in cell:
        size = cell["size"]
        if not isinstance(size, (list, tuple)) or len(size) != 2:
            raise ValueError(f"{LEROBOT_COMPOSE_KEY} size must be [height, width], got {size!r}.")
        height, width = int(size[0]), int(size[1])
    else:
        scale = float(cell.get("scale", 1.0))
        if scale <= 0:
            raise ValueError(f"{LEROBOT_COMPOSE_KEY} scale must be positive, got {scale}.")
        height, width = round(reference_hw[0] * scale), round(reference_hw[1] * scale)
    if height < 1 or width < 1:
        raise ValueError(f"{LEROBOT_COMPOSE_KEY} cell {cell['camera']!r} resized to {(height, width)}.")
    return height, width


def _frames(item: ConversationItem) -> torch.Tensor:
    from .video import VideoInputs

    value = item.value
    frames = value.video if isinstance(value, VideoInputs) else value
    if not torch.is_tensor(frames) or frames.ndim != 4:
        raise ValueError(f"LeRobot clip {item.meta.get(CAMERA_KEY)!r} has no (T, C, H, W) frames.")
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
