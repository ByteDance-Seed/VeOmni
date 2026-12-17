"""A Cosmos3-DROID episode row becomes one action window per valid start."""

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
from scripts.seed_omni.data.convert_cosmos3_droid import _write_shards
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
    index_droid_windows,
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


def test_conversion_refuses_to_mix_shard_sets(tmp_path: Path) -> None:
    rows = [{"videos": [f"{i}.mp4"]} for i in range(2)]
    paths = _write_shards(rows, tmp_path, 2)
    before = [Path(path).read_bytes() for path in paths]
    with pytest.raises(FileExistsError, match="already contains parquet"):
        _write_shards(rows, tmp_path, 1)
    assert [Path(path).read_bytes() for path in paths] == before


def _frames(fill: int, count: int, height: int = 4, width: int = 4) -> VideoInputs:
    frame = torch.full((count, 3, height, width), fill, dtype=torch.uint8)
    return VideoInputs(video=frame)


def _payload(frames: int = 40, split: str = "success") -> dict:
    return {
        "task": "pour the cup | pour the cup into the bowl",
        "fps": 15.0,
        "episode_index": 3,
        "split": split,
        "video_keys": [COSMOS3_DROID_RIGHT_CAMERA, COSMOS3_DROID_WRIST_CAMERA, COSMOS3_DROID_LEFT_CAMERA],
        "videos": [
            "../success/videos/observation.image.exterior_image_2_left/chunk-000/file-001.mp4",
            "../success/videos/observation.image.wrist_image_left/chunk-000/file-000.mp4",
            "../success/videos/observation.image.exterior_image_1_left/chunk-000/file-002.mp4",
        ],
        "video_from_timestamps": [0.0, 0.0, 0.0],
        "video_to_timestamps": [frames / 15.0, frames / 15.0, frames / 15.0],
        "action": {
            "action.joint_position": [[0.1 * index] * 7 for index in range(frames)],
            "action.gripper_position": [[0.25] for _ in range(frames)],
        },
        "state": {
            "observation.state.joint_positions": [[10.0 + index] * 7 for index in range(frames)],
            "observation.state.gripper_position": [[0.25] for _ in range(frames)],
            "observation.state.cartesian_position": [
                [0.01 * index, 0.0, 0.0, 0.0, 0.0, 0.0] for index in range(frames)
            ],
        },
    }


@pytest.mark.parametrize("custom_output", [False, True])
def test_conversion_resolves_videos_from_shard_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, custom_output: bool
) -> None:
    local = tmp_path / "DROID"
    root = local / "success"
    payload = _payload()
    vectors = {**payload["action"], **payload["state"]}
    frames = len(vectors["action.joint_position"])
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
        episode[f"videos/{key}/from_timestamp"] = [0.0]
        episode[f"videos/{key}/to_timestamp"] = [frames / payload["fps"]]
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
    row = pq.read_table(output / "shard-00000.parquet").to_pylist()[0]
    assert row["videos"] == json.loads(row["conversations"])["videos"]
    assert all(not Path(path).is_absolute() for path in row["videos"])
    _, media = conv_preprocess(row["source_name"], row["conversations"], {}, train_path=str(output))
    assert {Path(ref["path"]) for ref in media["video"]} == set(root.rglob("*.mp4"))


def test_joint_action_prepends_state_flips_the_gripper_and_pads():
    action, raw_dim = _joint_action(_payload(), 0, _POLICY_CHUNK, include_state=True)
    assert raw_dim == _JOINT_RAW_DIM
    assert action.shape == (_POLICY_CHUNK + 1, _ACTION_DIM)
    assert torch.count_nonzero(action[:, _JOINT_RAW_DIM:]) == 0
    torch.testing.assert_close(action[0, :7], torch.full((7,), 10.0))
    torch.testing.assert_close(action[0, 7], torch.tensor(0.75))
    torch.testing.assert_close(action[1, :7], torch.zeros(7))
    torch.testing.assert_close(action[1:, 7], torch.full((_POLICY_CHUNK,), 0.75))


def test_ee_action_is_the_opencv_corrected_frame_delta():
    action, raw_dim = _ee_action(_payload(), 0, _DYNAMICS_CHUNK)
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


def test_droid_row_orders_wrist_then_exteriors_and_joins_train_path():
    payload = _payload()
    train_path = "/data/DROID_mini/seedomni"
    constructed, media = conv_preprocess("cosmos3_droid", json.dumps(payload), {}, train_path=train_path)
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
    payload = _payload()
    payload["task"] = "|  |"
    constructed, _ = conv_preprocess("cosmos3_droid", json.dumps(payload), {}, train_path="/data/DROID_mini/seedomni")
    assert constructed[0][1][1] == ""


def test_forward_dynamics_uses_the_ten_dimensional_delta():
    constructed, media = conv_preprocess(
        "cosmos3_droid",
        _payload(split="failure"),
        {},
        train_path="/data/DROID_mini/seedomni",
        mode="forward_dynamics",
    )
    assert constructed[-1][1][2][ACTION_MODE_KEY] == "forward_dynamics"
    assert constructed[-1][1][2][RAW_ACTION_DIM_KEY] == _EE_RAW_DIM
    assert tuple(constructed[-1][1][1].shape) == (_DYNAMICS_CHUNK, _ACTION_DIM)
    assert media["video"][0]["end"] == pytest.approx(COSMOS3_DROID_DYNAMICS_VIDEO_FRAMES / 15.0)


def test_policy_refuses_a_failure_episode():
    with pytest.raises(ValueError, match="success/"):
        conv_preprocess("cosmos3_droid", _payload(split="failure"), {}, train_path="/data/DROID_mini/seedomni")


def test_a_later_window_starts_at_that_frame():
    constructed, media = conv_preprocess(
        "cosmos3_droid",
        _payload(),
        {"window_start": 2},
        train_path="/data/DROID_mini/seedomni",
    )
    assert media["video"][0]["start"] == pytest.approx(2 / 15.0)
    action = constructed[-1][1][1]
    torch.testing.assert_close(action[0, :7], torch.full((7,), 12.0))
    torch.testing.assert_close(action[1, :7], torch.full((7,), 0.2))


def test_relative_video_paths_require_train_path():
    with pytest.raises(ValueError, match="data.train_path"):
        conv_preprocess("cosmos3_droid", _payload(), {})


def test_windows_cover_every_start_and_policy_skips_failure():
    rows = [_payload(frames=40), _payload(frames=20), _payload(frames=40, split="failure")]

    class _Rows:
        def __len__(self) -> int:
            return len(rows)

        def __getitem__(self, index: int) -> dict:
            return {"conversations": rows[index]}

    policy = index_droid_windows(_Rows(), "wam")
    assert len(policy) == 40 - _POLICY_CHUNK
    assert policy[3]["window_start"] == 3
    dynamics = index_droid_windows(_Rows(), "forward_dynamics")
    assert len(dynamics) == (40 - _DYNAMICS_CHUNK) + (20 - _DYNAMICS_CHUNK) + (40 - _DYNAMICS_CHUNK)


@pytest.mark.parametrize(
    ("mode", "override", "count", "steps", "width"),
    [
        ("wam", "forward_dynamics", 2 * (40 - 16), 16, 10),
        ("forward_dynamics", "wam", 40 - 32, 33, 8),
        ("inverse_dynamics", None, 2 * (40 - 16), 16, 8),
    ],
)
def test_registered_builder_and_transform_use_the_same_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    override: str | None,
    count: int,
    steps: int,
    width: int,
) -> None:
    root = tmp_path / "seedomni"
    root.mkdir()
    rows = [json.dumps(_payload(split=split)) for split in ("success", "failure")]
    pq.write_table(pa.table({"conversations": rows, "source_name": ["cosmos3_droid"] * 2}), root / "data.parquet")
    config = {"mode": mode, "modes": {"cosmos3_droid": override} if override else {}}
    transform = build_data_transform("seedomni", **config)

    def fetch_views(refs: list[dict[str, Any]], **kwargs: Any) -> list[tuple[VideoInputs, dict]]:
        assert Path(refs[0]["path"]).is_relative_to(tmp_path)
        frames = 33 if (override or mode) == "wam" else 17
        assert refs[0]["start"] == pytest.approx((40 - frames) / 15)
        assert refs[0]["end"] == pytest.approx(40 / 15)
        return [(_frames(1, 1), {}) for _ in refs]

    monkeypatch.setitem(MEDIA_FETCHERS, "video", fetch_views)
    dataset = build_dataset("cosmos3_droid", train_path=str(root), transform=transform, mm_configs=config, seed=17)
    assert isinstance(dataset, MappingDataset)
    assert len(dataset) == count and dataset.seed == 17
    sample = dataset[-1][0]["conversation_list"]
    expected_frames = 33 if (override or mode) == "wam" else 17
    assert [item.meta[ACTION_WINDOW_FRAMES_KEY] for item in sample if item.type == "video"] == [expected_frames] * 3
    action = sample[-1]
    assert action.meta[ACTION_MODE_KEY] == (override or mode)
    assert action.meta[RAW_ACTION_DIM_KEY] == width
    assert action.value.shape == (steps, 64)

    episodes = build_dataset("mapping", train_path=str(root), source_name="cosmos3_droid", mm_configs=config)
    assert len(episodes) == 2
    with pytest.raises(ValueError, match="datasets_type=cosmos3_droid"):
        transform(episodes[0])


def test_droid_preprocessor_resolves_mode_without_a_dataset_builder() -> None:
    turns, _ = conv_preprocess(
        "cosmos3_droid",
        _payload(split="failure"),
        {"window_start": 1},
        train_path="/data/DROID_mini/seedomni",
        mode="wam",
        modes={"cosmos3_droid": "forward_dynamics"},
    )
    assert turns[-1][1][2][ACTION_MODE_KEY] == "forward_dynamics"


def test_concat_puts_the_wrist_above_the_exterior_row():
    constructed, _ = conv_preprocess("cosmos3_droid", _payload(), {}, train_path="/data/DROID_mini/seedomni")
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
    assert configured_action_mode("cosmos3_t2v", "wam", {"cosmos3_droid": "forward_dynamics"}) == "wam"
