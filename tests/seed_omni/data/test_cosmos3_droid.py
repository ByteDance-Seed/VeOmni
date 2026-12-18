"""Each offline DROID window is a mapping sample referencing shared camera files."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from scripts.seed_omni.data.convert_cosmos3_droid import _window_rows, _write_shards
from scripts.seed_omni.data.convert_cosmos3_droid import main as convert_droid
from veomni.data import build_data_transform, build_dataset
from veomni.data.dataset import MappingDataset
from veomni.data.seed_omni.preprocess import conv_preprocess
from veomni.data.seed_omni.preprocess.cosmos3_droid import (
    _ACTION_DIM,
    _DYNAMICS_CHUNK,
    _EE_RAW_DIM,
    _JOINT_RAW_DIM,
    _POLICY_CHUNK,
    COSMOS3_DROID_DYNAMICS_VIDEO_FRAMES,
    COSMOS3_DROID_LEFT_CAMERA,
    COSMOS3_DROID_POLICY_VIDEO_FRAMES,
    COSMOS3_DROID_RIGHT_CAMERA,
    COSMOS3_DROID_WRIST_CAMERA,
    _ee_action,
    _joint_action,
)
from veomni.data.seed_omni.seedomni_transform import _build_conversation_list
from veomni.data.seed_omni.utils.action_meta import (
    ACTION_FPS_KEY,
    ACTION_MODE_KEY,
    ACTION_WINDOW_FRAMES_KEY,
    CAMERA_KEY,
    DOMAIN_ID_KEY,
    RAW_ACTION_DIM_KEY,
    STITCH_COL_KEY,
    STITCH_ROW_KEY,
    STITCH_SCALE_KEY,
    WAM_ACTION_MODE,
    configured_action_mode,
)
from veomni.data.seed_omni.utils.media import MEDIA_FETCHERS
from veomni.data.seed_omni.utils.video import VideoInputs
from veomni.models.seed_omni.modules.cosmos3.vae.stitch import stitch_camera_items


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def test_conversion_refuses_empty_input_before_creating_output(tmp_path: Path) -> None:
    output = tmp_path / "shards"
    with pytest.raises(ValueError, match="No eligible DROID episodes"):
        _write_shards([], output, 2)
    assert not output.exists()


def test_conversion_refuses_to_mix_shard_sets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("scripts.seed_omni.data.convert_cosmos3_droid._BATCH_ROWS", 3)
    rows = [_episode()]
    _write_shards(rows, tmp_path, 2)
    paths = sorted(tmp_path.rglob("*.parquet"))
    assert len(paths) == 4
    assert sorted(pq.read_table(tmp_path / "wam")["window_start"].to_pylist()) == list(range(8))
    before = [path.read_bytes() for path in paths]
    with pytest.raises(FileExistsError, match="already contains parquet"):
        _write_shards(rows, tmp_path, 1)
    assert [path.read_bytes() for path in paths] == before


def _frames(fill: int, count: int, height: int = 4, width: int = 4) -> VideoInputs:
    frame = torch.full((count, 3, height, width), fill, dtype=torch.uint8)
    return VideoInputs(video=frame)


def _episode(frames: int = 40, split: str = "success") -> dict[str, Any]:
    return {
        "source_name": "cosmos3_droid",
        "task": "pour the cup | pour the cup into the bowl",
        "fps": 15.0,
        "episode_index": 3,
        "split": split,
        "video_keys": [COSMOS3_DROID_RIGHT_CAMERA, COSMOS3_DROID_WRIST_CAMERA, COSMOS3_DROID_LEFT_CAMERA],
        "videos": [
            f"{split}/videos/observation.image.exterior_image_2_left/chunk-000/file-001.mp4",
            f"{split}/videos/observation.image.wrist_image_left/chunk-000/file-000.mp4",
            f"{split}/videos/observation.image.exterior_image_1_left/chunk-000/file-002.mp4",
        ],
        "video_from_timestamps": [0.0, 0.0, 0.0],
        "video_to_timestamps": [frames / 15.0, frames / 15.0, frames / 15.0],
        "vectors": {
            "action.joint_position": [[0.1 * index] * 7 for index in range(frames)],
            "action.gripper_position": [[0.25] for _ in range(frames)],
            "observation.state.joint_positions": [[10.0 + index] * 7 for index in range(frames)],
            "observation.state.gripper_position": [[0.25] for _ in range(frames)],
            "observation.state.cartesian_position": [
                [0.01 * index, 0.0, 0.0, 0.0, 0.0, 0.0] for index in range(frames)
            ],
        },
    }


def _window(steps: int = _POLICY_CHUNK, start: int = 0, split: str = "success") -> dict[str, Any]:
    return list(_window_rows(_episode(split=split), steps))[start]


def _preprocess(row: dict[str, Any], **kwargs: Any) -> tuple[list, dict[str, list]]:
    return conv_preprocess("cosmos3_droid", row, row, data_dir="/data/DROID_mini", **kwargs)


@pytest.mark.parametrize("custom_output", [False, True])
def test_conversion_shares_videos_and_stores_window_local_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, custom_output: bool
) -> None:
    local = tmp_path / "DROID"
    root = local / "success"
    payload = _episode()
    vectors = payload["vectors"]
    frames = len(vectors["action.joint_position"])
    vectors["action.gripper_position"] = [0.25] * frames
    features = {key: {"dtype": "float32"} for key in vectors}
    episode = {
        "episode_index": [3],
        "tasks": [payload["task"]],
        "length": [frames],
        "data/chunk_index": [0],
        "data/file_index": [0],
    }
    for key in payload["video_keys"]:
        features[key] = {"dtype": "video"}
        episode[f"videos/{key}/chunk_index"] = [0]
        episode[f"videos/{key}/file_index"] = [0]
        episode[f"videos/{key}/from_timestamp"] = [10.0]
        episode[f"videos/{key}/to_timestamp"] = [10.0 + frames / payload["fps"]]
        video = root / "videos" / key / "chunk-000" / "file-000.mp4"
        video.parent.mkdir(parents=True)
        video.touch()
    (root / "meta/episodes").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps({"features": features, "fps": payload["fps"]}), encoding="utf-8")
    pq.write_table(pa.table(episode), root / "meta/episodes/episodes.parquet")
    (root / "data/chunk-000").mkdir(parents=True)
    pq.write_table(pa.table({"episode_index": [3] * frames, **vectors}), root / "data/chunk-000/file-000.parquet")

    output = tmp_path / "scratch/shards" if custom_output else local / "seedomni"
    argv = ["convert_cosmos3_droid.py", "--local_dir", str(local)]
    if custom_output:
        argv.extend(["--output_dir", str(output)])
    monkeypatch.setattr(sys, "argv", argv)
    convert_droid()
    assert not list(output.rglob("*.mp4"))
    for directory, steps in (("wam", 32), ("dynamics", 16)):
        table = pq.read_table(output / directory)
        assert table.schema.field("joint_action").type == pa.list_(pa.list_(pa.float32()))
        rows = table.to_pylist()
        assert [row["window_start"] for row in rows] == list(range(frames - steps))
        assert all(row["videos"] == rows[0]["videos"] for row in rows)
        assert all(not Path(path).is_absolute() for path in rows[0]["videos"])
        assert rows[0]["joint_action"][1:] == rows[1]["joint_action"][:-1]
        assert len(rows[0]["joint_action"]) == len(rows[0]["gripper_action"]) == steps
        last = rows[-1]
        if directory == "wam":
            assert last["joint_state"] == [[17.0] * 7] and "cartesian_state" not in last
        else:
            assert len(last["cartesian_state"]) == 17 and "joint_state" not in last
            assert last["cartesian_state"][-1][0] == pytest.approx(0.39)
        mode = "wam" if directory == "wam" else "forward_dynamics"
        _, media = conv_preprocess(last["source_name"], last, last, data_dir=str(local), mode=mode)
        assert {Path(ref["path"]) for ref in media["video"]} == set(root.rglob("*.mp4"))
        for ref in media["video"]:
            assert ref["start"] == pytest.approx(10 + (frames - steps - 1) / 15)
            assert ref["end"] == pytest.approx(10 + frames / 15)


def test_joint_action_prepends_state_flips_the_gripper_and_pads():
    action, raw_dim = _joint_action(_window(), include_state=True)
    assert raw_dim == _JOINT_RAW_DIM
    assert action.shape == (_POLICY_CHUNK + 1, _ACTION_DIM)
    assert torch.count_nonzero(action[:, _JOINT_RAW_DIM:]) == 0
    torch.testing.assert_close(action[0, :7], torch.full((7,), 10.0))
    torch.testing.assert_close(action[0, 7], torch.tensor(0.75))
    torch.testing.assert_close(action[1, :7], torch.zeros(7))
    torch.testing.assert_close(action[1:, 7], torch.full((_POLICY_CHUNK,), 0.75))


def test_ee_action_is_the_opencv_corrected_frame_delta():
    action, raw_dim = _ee_action(_window(_DYNAMICS_CHUNK))
    assert raw_dim == _EE_RAW_DIM
    assert action.shape == (_DYNAMICS_CHUNK, _ACTION_DIM)
    # Identity euler, +1 cm along x each frame. The OpenCV correction rotates that step.
    torch.testing.assert_close(action[:, 0], torch.zeros(_DYNAMICS_CHUNK))
    torch.testing.assert_close(action[:, 1], torch.full((_DYNAMICS_CHUNK,), -0.01))
    torch.testing.assert_close(action[:, 2], torch.zeros(_DYNAMICS_CHUNK))
    torch.testing.assert_close(
        action[:, 3:9], torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).expand(_DYNAMICS_CHUNK, -1)
    )
    torch.testing.assert_close(action[:, 9], torch.full((_DYNAMICS_CHUNK,), 0.75))


def test_droid_row_orders_wrist_then_exteriors_and_joins_data_dir():
    constructed, media = _preprocess(_window())
    assert constructed[0][1] == ("text", "pour the cup")
    assert [turn[1][2][STITCH_ROW_KEY] for turn in constructed[1:4]] == [0, 1, 1]
    assert [turn[1][2][STITCH_COL_KEY] for turn in constructed[1:4]] == [0, 0, 1]
    assert [turn[1][2][STITCH_SCALE_KEY] for turn in constructed[1:4]] == [1.0, 0.5, 0.5]
    assert [turn[1][0] for turn in constructed[1:]] == ["video", "video", "video", "action"]
    assert [turn[1][2][CAMERA_KEY] for turn in constructed[1:4]] == [
        COSMOS3_DROID_WRIST_CAMERA,
        COSMOS3_DROID_LEFT_CAMERA,
        COSMOS3_DROID_RIGHT_CAMERA,
    ]
    span = COSMOS3_DROID_POLICY_VIDEO_FRAMES / 15.0
    assert media["video"][0]["path"] == (
        "/data/DROID_mini/success/videos/observation.image.wrist_image_left/chunk-000/file-000.mp4"
    )
    assert media["video"][0]["start"] == pytest.approx(0.0)
    assert media["video"][0]["end"] == pytest.approx(span)
    assert media["video"][1]["path"].endswith("exterior_image_1_left/chunk-000/file-002.mp4")
    assert media["video"][2]["path"].endswith("exterior_image_2_left/chunk-000/file-001.mp4")
    action = constructed[-1][1][1]
    meta = constructed[-1][1][2]
    assert tuple(action.shape) == (_POLICY_CHUNK + 1, _ACTION_DIM)
    assert meta[DOMAIN_ID_KEY] == 8
    assert meta[RAW_ACTION_DIM_KEY] == _JOINT_RAW_DIM
    assert meta[ACTION_FPS_KEY] == 15.0
    assert meta[ACTION_MODE_KEY] == WAM_ACTION_MODE


def test_unannotated_task_placeholder_is_an_empty_caption():
    payload = _window()
    payload["task"] = "|  |"
    constructed, _ = _preprocess(payload)
    assert constructed[0][1][1] == ""


def test_forward_dynamics_uses_the_ten_dimensional_delta():
    constructed, media = _preprocess(_window(_DYNAMICS_CHUNK, split="failure"), mode="forward_dynamics")
    assert constructed[-1][1][2][ACTION_MODE_KEY] == "forward_dynamics"
    assert constructed[-1][1][2][RAW_ACTION_DIM_KEY] == _EE_RAW_DIM
    assert tuple(constructed[-1][1][1].shape) == (_DYNAMICS_CHUNK, _ACTION_DIM)
    assert media["video"][0]["end"] == pytest.approx(COSMOS3_DROID_DYNAMICS_VIDEO_FRAMES / 15.0)


def test_policy_refuses_a_failure_episode():
    with pytest.raises(ValueError, match="success/"):
        _preprocess(_window(split="failure"))


def test_a_later_window_starts_at_that_frame():
    constructed, media = _preprocess(_window(start=2))
    assert media["video"][0]["start"] == pytest.approx(2 / 15.0)
    action = constructed[-1][1][1]
    torch.testing.assert_close(action[0, :7], torch.full((7,), 12.0))
    torch.testing.assert_close(action[1, :7], torch.full((7,), 0.2))


def test_relative_video_paths_require_data_dir() -> None:
    row = _window()
    with pytest.raises(ValueError, match="data.mm_configs.data_dir"):
        conv_preprocess("cosmos3_droid", row, row)


def test_rejects_episode_rows_and_mismatched_shards() -> None:
    with pytest.raises(ValueError, match="Reconvert"):
        _preprocess({"conversations": "{}"})
    with pytest.raises(ValueError, match="dynamics/"):
        _preprocess(_window(), mode="forward_dynamics")
    with pytest.raises(ValueError, match="wam/"):
        _preprocess(_window(_DYNAMICS_CHUNK))
    with pytest.raises(ValueError, match="concrete"):
        _preprocess(_window(), mode="joint")


def test_windows_cover_every_start_and_policy_skips_failure(tmp_path: Path) -> None:
    rows = [_episode(frames=33), _episode(frames=17), _episode(frames=40, split="failure")]
    _write_shards(rows, tmp_path, 1)
    policy = pq.read_table(tmp_path / "wam")
    assert policy["split"].to_pylist() == ["success"]
    assert policy["window_start"].to_pylist() == [0]
    dynamics = pq.read_table(tmp_path / "dynamics")
    assert dynamics["window_start"].to_pylist() == [*range(17), 0, *range(24)]


@pytest.mark.parametrize(
    ("mode", "override", "count", "steps", "width"),
    [
        ("wam", "forward_dynamics", 2 * (40 - 16), 16, 10),
        ("forward_dynamics", "wam", 40 - 32, 33, 8),
        ("inverse_dynamics", None, 2 * (40 - 16), 16, 8),
    ],
)
def test_mapping_loads_each_window_as_one_sample(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    override: str | None,
    count: int,
    steps: int,
    width: int,
) -> None:
    _write_shards([_episode(), _episode(split="failure")], tmp_path, 1)
    root = tmp_path / ("wam" if (override or mode) == "wam" else "dynamics")
    config = {"mode": mode, "modes": {"cosmos3_droid": override} if override else {}, "data_dir": str(tmp_path)}
    transform = build_data_transform("seedomni", **config)

    def fetch_views(refs: list[dict[str, Any]], **kwargs: Any) -> list[tuple[VideoInputs, dict]]:
        assert Path(refs[0]["path"]).is_relative_to(tmp_path)
        frames = 33 if (override or mode) == "wam" else 17
        assert refs[0]["start"] == pytest.approx((40 - frames) / 15)
        assert refs[0]["end"] == pytest.approx(40 / 15)
        return [(_frames(1, 1), {}) for _ in refs]

    monkeypatch.setitem(MEDIA_FETCHERS, "video", fetch_views)
    dataset = build_dataset("mapping", train_path=str(root), transform=transform, source_name="cosmos3_droid", seed=17)
    assert isinstance(dataset, MappingDataset)
    assert len(dataset) == count and dataset.seed == 17
    sample = dataset[-1][0]["conversation_list"]
    expected_frames = 33 if (override or mode) == "wam" else 17
    assert [item.meta[ACTION_WINDOW_FRAMES_KEY] for item in sample if item.type == "video"] == [expected_frames] * 3
    action = sample[-1]
    assert action.meta[ACTION_MODE_KEY] == (override or mode)
    assert action.meta[RAW_ACTION_DIM_KEY] == width
    assert action.value.shape == (steps, 64)


def test_concat_puts_the_wrist_above_the_exterior_row():
    constructed, _ = _preprocess(_window())
    decoded = {
        "video": [
            (_frames(1, COSMOS3_DROID_POLICY_VIDEO_FRAMES), {}),
            (_frames(2, COSMOS3_DROID_POLICY_VIDEO_FRAMES), {}),
            (_frames(3, COSMOS3_DROID_POLICY_VIDEO_FRAMES), {}),
        ]
    }
    items = stitch_camera_items(_build_conversation_list(constructed, decoded))
    assert [item.type for item in items] == ["text", "video", "action"]
    frames = items[1].value.video
    assert frames.shape == (COSMOS3_DROID_POLICY_VIDEO_FRAMES, 3, 6, 4)
    assert torch.all(frames[:, :, :4] == 1)
    assert torch.all(frames[:, :, 4:, :2] == 2)
    assert torch.all(frames[:, :, 4:, 2:] == 3)
    assert CAMERA_KEY not in items[1].meta
    assert items[2].meta[DOMAIN_ID_KEY] == 8


def test_a_source_entry_in_modes_overrides_the_shared_mode():
    assert configured_action_mode("cosmos3_droid", "wam", {"cosmos3_droid": "forward_dynamics"}) == "forward_dynamics"
    assert configured_action_mode("cosmos3_bridge_data_v2", "wam", {"cosmos3_droid": "forward_dynamics"}) == "wam"
