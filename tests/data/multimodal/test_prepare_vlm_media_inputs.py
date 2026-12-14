import PIL.Image
import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.data_transform import _prepare_vlm_media_inputs


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _StubVideoProcessor:
    """Minimal Qwen-VL-style video processor exposing the temporal grid."""

    def __init__(self, temporal_patch_size=2, merge_size=2):
        self.temporal_patch_size = temporal_patch_size
        self.merge_size = merge_size
        self.received_videos = None

    def __call__(
        self, videos, video_metadata=None, do_sample_frames=False, return_tensors="pt", return_metadata=True, **kwargs
    ):
        self.received_videos = videos
        t = videos[0].shape[0]
        # Real HF processors echo the metadata; _prepare_vlm_media_inputs pops it.
        return {
            "video_grid_thw": torch.full((1, 3), t, dtype=torch.long),
            "video_metadata": video_metadata,
        }


class _StubProcessor:
    def __init__(self, video_processor=None):
        self.video_processor = video_processor


def _frames(count, width=16, height=16):
    return [PIL.Image.new("RGB", (width, height), color=(255, 0, 0)) for _ in range(count)]


def test_short_video_padded_to_temporal_grid():
    stub = _StubVideoProcessor()
    _, video_inputs, video_metadata = _prepare_vlm_media_inputs(
        {"videos": [_frames(1)]}, _StubProcessor(stub), fps=2.0
    )
    # temporal_patch_size(2): 1 frame is padded to 2 with the last frame.
    assert stub.received_videos[0].shape[0] == 2
    assert len(video_metadata[0]["frames_indices"]) == 2
    assert (video_metadata[0]["frames_indices"] == 0).all()
    assert "video_grid_thw" in video_inputs


def test_clip_already_on_grid_stays_unchanged():
    stub = _StubVideoProcessor()
    _prepare_vlm_media_inputs({"videos": [_frames(2)]}, _StubProcessor(stub), fps=2.0)
    assert stub.received_videos[0].shape[0] == 2


def test_explicit_frame_count_preserved():
    # An explicit frames value reaches the processor untouched; it pads odd
    # counts itself during patchification.
    stub = _StubVideoProcessor()
    _, _, video_metadata = _prepare_vlm_media_inputs({"videos": [_frames(3)]}, _StubProcessor(stub), frames=3)
    assert stub.received_videos[0].shape[0] == 3
    assert video_metadata[0]["frames_indices"].tolist() == [0, 1, 2]


def test_explicit_frame_factor_not_overridden():
    stub = _StubVideoProcessor()
    _prepare_vlm_media_inputs({"videos": [_frames(1)]}, _StubProcessor(stub), frame_factor=8)
    assert stub.received_videos[0].shape[0] == 8


def test_short_video_padded_for_real_qwen3_vl_processor():
    # End-to-end against the pinned transformers 5.16.1 processor: the 1-frame
    # clip is padded to 2 and patchifies to grid_t=1 instead of raising
    # "t:1 must be larger than temporal_factor:2".
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    class _RealProcessor:
        video_processor = Qwen3VLVideoProcessor()

    _, video_inputs, video_metadata = _prepare_vlm_media_inputs(
        {"videos": [_frames(1, width=64, height=64)]}, _RealProcessor(), fps=2.0
    )
    assert video_inputs["video_grid_thw"][0][0].item() == 1
    assert len(video_metadata[0]["frames_indices"]) == 2
    assert (video_metadata[0]["frames_indices"] == 0).all()


def test_processor_without_temporal_grid_keeps_behavior():
    # No temporal_patch_size: no injection, so the clip stays unpadded.
    stub = _StubVideoProcessor(temporal_patch_size=None, merge_size=None)
    _prepare_vlm_media_inputs({"videos": [_frames(1)]}, _StubProcessor(stub), fps=2.0)
    assert stub.received_videos[0].shape[0] == 1
