"""SeedOmni dataset preprocessors for MiniMax-H3 (AV: T2VA/FL2VA/Ref2VA and Image: T2I/I2I)."""

from __future__ import annotations

import json
import os
from typing import Any

from .registry import SEED_OMNI_PREPROCESSOR_REGISTRY


def _resolve_path(path: str, data_dir: str) -> str:
    if data_dir and "://" not in path and not os.path.isabs(path):
        return os.path.join(data_dir, path)
    return path


def _parse_json_list(raw: Any) -> list[Any]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise ValueError(f"Expected a JSON list, got {type(parsed).__name__}: {raw!r}")
        return parsed
    if isinstance(raw, (list, tuple)):
        return list(raw)
    raise ValueError(f"Expected list or JSON list string, got {type(raw).__name__}.")


@SEED_OMNI_PREPROCESSOR_REGISTRY.register("minimax_h3_av")
def minimax_h3_av_preprocess(
    conversations: dict[str, Any],
    example: dict[str, Any],
    data_dir: str = "",
    **kwargs: Any,
) -> tuple[list[list[Any]], dict[str, list[Any]]]:
    """Normalize a MiniMax-H3 audio-video sample (T2VA / FL2VA / Ref2VA) into SeedOmni turns.

    Supported row fields (CSV or JSONL):
      - ``prompt`` (or ``text``): conditioning text description (required).
      - ``video``: target video path relative to ``data_dir`` (required).
      - ``input_audio`` (optional): target audio path (may point to the same ``video`` file);
        empty / ``None`` marks a silent target video (``has_audio=False`` downstream).
      - ``keyframes`` (optional): list or JSON array of explicit keyframe image paths (FL2VA).
      - ``references`` (optional): list or JSON array of Ref2VA reference specs
        (``{"type": "image"|"video"|"audio"|"video_audio", "path": ..., "audio": ...}``).
    """
    del example, kwargs
    prompt = conversations.get("prompt")
    if prompt is None:
        prompt = conversations.get("text")
    if not isinstance(prompt, str):
        raise ValueError(f"minimax_h3_av requires a string 'prompt' field; got keys {sorted(conversations)}.")

    video_ref = conversations.get("video")
    if not isinstance(video_ref, str) or not video_ref.strip():
        raise ValueError(f"minimax_h3_av requires a non-empty 'video' path; got {video_ref!r}.")
    video_path = _resolve_path(video_ref.strip(), data_dir)

    audio_ref = conversations.get("input_audio")
    audio_path: str | None = None
    if isinstance(audio_ref, str) and audio_ref.strip():
        audio_path = _resolve_path(audio_ref.strip(), data_dir)

    user_entries: list[Any] = ["user", ("text", prompt)]
    media: dict[str, list[Any]] = {"image": [], "video": [], "audio": []}

    keyframes = _parse_json_list(conversations.get("keyframes"))
    for kf_idx, kf in enumerate(keyframes):
        if not isinstance(kf, str) or not kf.strip():
            raise ValueError(f"minimax_h3_av keyframe path must be a non-empty string, got {kf!r}.")
        media["image"].append(_resolve_path(kf.strip(), data_dir))
        user_entries.append(("image", None, {"minimax_h3_cond_kind": "keyframe", "minimax_h3_ref_index": kf_idx}))

    references = _parse_json_list(conversations.get("references"))
    for ref_idx, ref in enumerate(references):
        if not isinstance(ref, dict) or "type" not in ref:
            raise ValueError(f"minimax_h3_av reference entry must be a dict with 'type', got {ref!r}.")
        ref_type = str(ref["type"])
        if ref_type == "image":
            media["image"].append(_resolve_path(str(ref["path"]), data_dir))
            user_entries.append(
                ("image", None, {"minimax_h3_cond_kind": "ref_image", "minimax_h3_ref_index": ref_idx})
            )
        elif ref_type == "video":
            media["video"].append(_resolve_path(str(ref["path"]), data_dir))
            user_entries.append(
                ("video", None, {"minimax_h3_cond_kind": "ref_video", "minimax_h3_ref_index": ref_idx})
            )
        elif ref_type == "audio":
            media["audio"].append(_resolve_path(str(ref.get("audio") or ref["path"]), data_dir))
            user_entries.append(
                ("audio", None, {"minimax_h3_cond_kind": "ref_audio", "minimax_h3_ref_index": ref_idx})
            )
        elif ref_type == "video_audio":
            v_path = _resolve_path(str(ref.get("video") or ref["path"]), data_dir)
            a_path = _resolve_path(str(ref.get("audio") or ref.get("video") or ref["path"]), data_dir)
            media["video"].append(v_path)
            media["audio"].append(a_path)
            user_entries.append(
                ("video", None, {"minimax_h3_cond_kind": "ref_video_audio", "minimax_h3_ref_index": ref_idx})
            )
            user_entries.append(
                ("audio", None, {"minimax_h3_cond_kind": "ref_video_audio", "minimax_h3_ref_index": ref_idx})
            )
        else:
            raise ValueError(f"Unsupported minimax_h3_av reference type: {ref_type!r}")

    assistant_entries: list[Any] = ["assistant", ("video", None)]
    media["video"].append(video_path)
    if audio_path is not None:
        assistant_entries.append(("audio", None))
        media["audio"].append(audio_path)

    media = {k: v for k, v in media.items() if v}
    return [user_entries, assistant_entries], media


@SEED_OMNI_PREPROCESSOR_REGISTRY.register("minimax_h3_image")
def minimax_h3_image_preprocess(
    conversations: dict[str, Any],
    example: dict[str, Any],
    data_dir: str = "",
    **kwargs: Any,
) -> tuple[list[list[Any]], dict[str, list[Any]]]:
    """Normalize a MiniMax-H3-Image sample (T2I or I2I) into SeedOmni turns.

    Supported row fields (CSV or JSONL):
      - ``prompt`` (or ``text``): conditioning text description (required).
      - ``image``: target image path relative to ``data_dir`` (required).
      - ``reference_images`` (optional): list or JSON array of reference image paths for editing (I2I).
    """
    del example, kwargs
    prompt = conversations.get("prompt")
    if prompt is None:
        prompt = conversations.get("text")
    if not isinstance(prompt, str) or not prompt:
        raise ValueError(f"minimax_h3_image requires a non-empty string 'prompt'; got keys {sorted(conversations)}.")

    target_ref = conversations.get("image")
    if not isinstance(target_ref, str) or not target_ref.strip():
        raise ValueError(f"minimax_h3_image requires a non-empty 'image' path; got {target_ref!r}.")

    user_entries: list[Any] = ["user", ("text", prompt)]
    images: list[str] = []

    ref_images = _parse_json_list(conversations.get("reference_images"))
    for ref_idx, ref_path in enumerate(ref_images):
        if not isinstance(ref_path, str) or not ref_path.strip():
            raise ValueError(f"minimax_h3_image reference image path must be a non-empty string, got {ref_path!r}.")
        images.append(_resolve_path(ref_path.strip(), data_dir))
        user_entries.append(("image", None, {"minimax_h3_cond_kind": "ref_image", "minimax_h3_ref_index": ref_idx}))

    images.append(_resolve_path(target_ref.strip(), data_dir))
    assistant_entries: list[Any] = ["assistant", ("image", None)]
    return [user_entries, assistant_entries], {"image": images}
