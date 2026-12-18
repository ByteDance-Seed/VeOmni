"""Per-module processors + worker-side preprocessor for the Qwen3-VL vision tower.

Qwen3-VL keeps image and video preprocessing in **two distinct processors with
two distinct configs** (mirroring the upstream Qwen3-VL checkpoint). The vision
module loads **both**:

* **image** → :class:`transformers.Qwen2VLImageProcessor`, config
  ``preprocessor_config.json``.  Qwen3-VL *reuses* the Qwen2-VL image processor
  (the upstream ``preprocessor_config.json`` declares
  ``image_processor_type: Qwen2VLImageProcessorFast``, which resolves to
  ``Qwen2VLImageProcessor`` in transformers v5) — there is **no** Qwen3-VL
  specific image processor.
* **video** → :class:`transformers.Qwen3VLVideoProcessor`, config
  ``video_preprocessor_config.json`` (temporal patchify; not a Qwen2-VL class).

Aliased (not subclassed) to the canonical classes so the saved configs keep
their registered ``*_processor_type`` and stay Auto-loadable.

:class:`Qwen3VLVisionPreprocessor` is the picklable, weight-free CPU worker
counterpart (see :class:`~veomni.models.seed_omni.modules.module_processing_base.ModulePreprocessorBase`)
— built straight off the checkpoint dir, with no model instance involved.
"""

from __future__ import annotations

from typing import Any

import torch
from transformers import Qwen2VLImageProcessor
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

from ......data.seed_omni.utils.media_metadata import VIDEO_METADATA_KEY
from ....utils.conversation import _IMG_TAG_KEY, _OMNI_TOKEN_LEN, ConversationItem, iter_desired_items
from ...module_processing_base import ModulePreprocessorBase
from .configuration import Qwen3VLVisionEncoderConfig


# Image: Qwen3-VL reuses the Qwen2-VL image processor.
Qwen3VLVisionImageProcessor = Qwen2VLImageProcessor
# Video: Qwen3-VL's own (non-Qwen2VL) video processor.
Qwen3VLVisionVideoProcessor = Qwen3VLVideoProcessor

# qwen3vl-specific meta key: per-item ``grid_thw`` stashed alongside the
# normalized patches (which go onto ``item.value``, like siglip/vqvae) by the
# CPU preprocessor (DataLoader worker for training, pre-FSM pass for inference).
# ``_pixels_and_grid`` pops it on the main process.
_OMNI_GRID = "_omni_grid"


def _video_metadata(items: list) -> list[dict]:
    """HF ``video_metadata`` for the handed-over (already decoded) frames.

    Forwards the source-axis timeline from the item's ``meta`` verbatim. The
    data layer (``seed_omni/utils/video.load_video``) already sampled the
    frames, and this is paired with ``do_sample_frames=False`` at the call
    site: a second sampling pass would re-pick frames, after which
    ``frames_indices`` describes a frame set the vision tower never saw and
    every timestamp derived from it is wrong. That is the second half of the
    bug PR #1165 fixed on the BaseTrainer path
    (``veomni/data/data_transform.py``), and it bites even when the rates look
    equal — a 25 fps source trimmed to "2 fps" lands at 2.083 fps, enough for
    the processor to drop a frame.

    The processor still does its spatial preprocessing and patch construction,
    and pads the frame count up to a whole ``temporal_patch_size``.
    :meth:`VideoMetadata.frame_timestamps` pads the indices the same way, so
    the two stay in step.
    """
    declared = []
    for it in items:
        video_metadata = (it.meta or {}).get(VIDEO_METADATA_KEY)
        if video_metadata is None:
            # Named here rather than surfacing as a bare KeyError from inside a
            # DataLoader worker: every producer of a video item owes this key.
            raise ValueError(
                f"qwen3vl_vision: a video item carries no meta[{VIDEO_METADATA_KEY!r}], so the frames "
                "cannot be placed on the source clip's timeline. Video items must come from "
                "veomni/data/seed_omni/utils/video.load_video (or state the same metadata themselves)."
            )
        declared.append(
            {
                "total_num_frames": video_metadata.total_num_frames,
                "fps": video_metadata.fps,
                "frames_indices": video_metadata.frames_indices,
            }
        )
    return declared


def _store_patches(
    items: list,
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
    dtype: Any,
    *,
    spatial_merge_size: int = 2,
) -> None:
    """Split flat ViT patches by per-item grid; stash patches on ``value`` + grid on ``meta``.

    Used by the CPU preprocessor (both training and inference share it) so items
    are left in the preprocessed form that ``_pixels_and_grid`` reads back. Each
    item also records the merged-token count it contributes, which is what
    ``dyn_bsz`` counts (``_omni_token_len``).
    """
    grids = grid_thw.tolist()
    sizes = [g[0] * g[1] * g[2] for g in grids]
    chunks = torch.split(pixel_values, sizes, dim=0)
    merge_area = spatial_merge_size**2
    for it, px, g in zip(items, chunks, grids, strict=True):
        it.value = px.to(dtype=dtype)
        it.meta[_OMNI_GRID] = g
        it.meta[_OMNI_TOKEN_LEN] = int(g[0] * g[1] * g[2]) // merge_area


class Qwen3VLVisionPreprocessor(ModulePreprocessorBase):
    """Worker-side image/video patchify+normalize for the Qwen3-VL vision tower.

    Holds only the (picklable) HF image / video processors + a CPU zero-patch
    template — never the model. Runs them on **CPU** (bf16, to halve IPC), writes
    the per-item normalized patches onto ``item.value`` and stashes ``grid_thw`` on
    ``meta``. When a whole micro-batch has no user image/video, appends one
    ``is_dummy`` user-image placeholder carrying the zero patches + grid (the merger still
    runs on it in the GPU forward for the FSDP gradient anchor).
    """

    def __init__(
        self,
        image_processor: Any,
        video_processor: Any,
        dtype: torch.dtype | None = None,
        dummy_pixel_values: torch.Tensor | None = None,
        dummy_grid: list | None = None,
        spatial_merge_size: int = 2,
    ) -> None:
        self._image_processor = image_processor
        self._video_processor = video_processor
        self._dtype = dtype
        self._dummy_pixel_values = dummy_pixel_values  # CPU (t*h*w, pixel_row), model dtype
        self._dummy_grid = dummy_grid  # [t, h, w]
        # Merged-token count per item (``_omni_token_len``) needs the same merge
        # factor the ViT applies; the preprocessor gets it from the processor
        # config so it can tag items before any model exists.
        self._spatial_merge_size = int(spatial_merge_size)

    @classmethod
    def from_pretrained(cls, module_path: str, **kwargs: Any) -> Qwen3VLVisionPreprocessor:
        """Build straight from the checkpoint dir — no model instance needed.

        Expects both ``preprocessor_config.json`` (image) and
        ``video_preprocessor_config.json`` (video) under ``module_path`` — the
        ``qwen3_vl`` convert script writes both into ``qwen3vl_vision/``.

        ``config_overrides`` mirrors the module's YAML ``model_config:`` block.
        Only ``spatial_merge_size`` is read from it: that is the one field this
        worker duplicates from the live model (it sizes ``_OMNI_TOKEN_LEN``), so
        an override that changes it on the model must change it here too.
        """
        overrides = kwargs.pop("config_overrides", None) or {}
        del kwargs
        image_processor = Qwen3VLVisionImageProcessor.from_pretrained(module_path)
        video_processor = Qwen3VLVisionVideoProcessor.from_pretrained(module_path)
        # ``spatial_merge_size`` lives on the image processor; fall back to the
        # Qwen3-VL default of 2 when an older processor config omits it.
        merge = int(overrides.get("spatial_merge_size") or getattr(image_processor, "merge_size", 2) or 2)
        return cls(image_processor, video_processor, spatial_merge_size=merge)

    def bind_dummy_inputs(self, config: Qwen3VLVisionEncoderConfig, dtype: torch.dtype | None = None) -> None:
        """Training-only FSDP-anchor dummy — pure ``(config, dtype)``, no live model."""
        cfg = config.vision_config
        merge = cfg.spatial_merge_size
        t, h, w = 1, 2 * merge, 2 * merge
        pixel_row = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size
        self._dtype = dtype
        self._spatial_merge_size = int(merge)
        self._dummy_pixel_values = torch.zeros(t * h * w, pixel_row, dtype=dtype)
        self._dummy_grid = [t, h, w]

    def preprocess_conversations(
        self, conversation_list: list[list[ConversationItem]], inference: bool = False, **kwargs: Any
    ) -> None:
        del kwargs  # generation_kwargs unused: prep is kwarg-independent
        for sample in conversation_list:
            sample_image_items = [
                it
                for it in iter_desired_items([sample], types=["image"], exclude_roles=["assistant"])
                if not it.is_dummy
            ]
            sample_video_items = [
                it
                for it in iter_desired_items([sample], types=["video"], exclude_roles=["assistant"])
                if not it.is_dummy
            ]
            if sample_image_items or sample_video_items:
                if sample_image_items:
                    out = self._image_processor(images=[it.value for it in sample_image_items], return_tensors="pt")
                    self._store(sample_image_items, out["pixel_values"], out["image_grid_thw"])
                if sample_video_items:
                    # Frames only: Qwen3-VL has no audio modality, so a clip's
                    # ``VideoInputs.audio`` is not for this tower and is skipped.
                    # ``_store`` then replaces ``value`` with patches, so a
                    # module that does want the waveform has to run before this.
                    frames = [it.value.video for it in sample_video_items]
                    out = self._video_processor(
                        videos=frames,
                        video_metadata=_video_metadata(sample_video_items),
                        do_sample_frames=False,
                        return_tensors="pt",
                    )
                    self._store(sample_video_items, out["pixel_values_videos"], out["video_grid_thw"])
                continue
            if inference:
                continue
            if self._dummy_pixel_values is None:
                raise RuntimeError(
                    f"{type(self).__name__}: dummy inputs not bound — call bind_dummy_inputs() "
                    "before training use (pure inference never reaches this branch)."
                )
            # Per sample: this module's forward still runs on a step with no real
            # media so its FSDP collectives stay in step with the other ranks.
            t, h, w = self._dummy_grid
            sample.append(
                ConversationItem(
                    type="image",
                    value=self._dummy_pixel_values.clone(),
                    role="user",
                    is_dummy=True,
                    meta={
                        _OMNI_GRID: self._dummy_grid,
                        _IMG_TAG_KEY: "und",
                        _OMNI_TOKEN_LEN: int(t * h * w) // (self._spatial_merge_size**2),
                    },
                )
            )

    def _store(self, items: list, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> None:
        _store_patches(
            items,
            pixel_values,
            grid_thw,
            self._dtype,
            spatial_merge_size=self._spatial_merge_size,
        )


__all__ = [
    "Qwen3VLVisionImageProcessor",
    "Qwen3VLVisionVideoProcessor",
    "Qwen3VLVisionPreprocessor",
]
