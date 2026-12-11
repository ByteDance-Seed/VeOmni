"""A LIBERO LeRobot v3 episode row becomes one policy window."""

from __future__ import annotations

import json
import math

import pytest
import torch

from veomni.data.seed_omni.preprocess import conv_preprocess
from veomni.data.seed_omni.preprocess.cosmos3_libero_lerobot_v3 import (
    _POLICY_ACTION_DIM,
    _POLICY_CHUNK,
    _POLICY_RAW_DIM,
    COSMOS3_LIBERO_LEROBOT_V3_THIRD_PERSON_CAMERA,
    COSMOS3_LIBERO_LEROBOT_V3_VIDEO_FRAMES,
    COSMOS3_LIBERO_LEROBOT_V3_WRIST_CAMERA,
    _policy_action,
    _rot6d,
    configured_action_mode,
)
from veomni.data.seed_omni.seedomni_transform import _build_conversation_list
from veomni.data.seed_omni.utils.action_meta import (
    ACTION_FPS_KEY,
    ACTION_MODE_KEY,
    ACTION_MODES,
    CAMERA_KEY,
    DOMAIN_ID_KEY,
    RAW_ACTION_DIM_KEY,
    STITCH_COL_KEY,
    STITCH_ROW_KEY,
    STITCH_SIZE_KEY,
    WAM_ACTION_MODE,
)
from veomni.data.seed_omni.utils.video import VideoInputs
from veomni.models.seed_omni.modules.cosmos3.vae.stitch import stitch_camera_items
from veomni.models.seed_omni.utils.conversation import ConversationItem


def _frames(fill: int, size: int = 4) -> VideoInputs:
    frame = torch.full((COSMOS3_LIBERO_LEROBOT_V3_VIDEO_FRAMES, 3, size, size), fill, dtype=torch.uint8)
    return VideoInputs(video=frame)


def _payload() -> dict:
    action = [[0.01 * index, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] for index in range(24)]
    return {
        "task": "pick the mug",
        "fps": 20.0,
        "episode_index": 0,
        "split": "libero_10",
        "video_keys": [COSMOS3_LIBERO_LEROBOT_V3_WRIST_CAMERA, COSMOS3_LIBERO_LEROBOT_V3_THIRD_PERSON_CAMERA],
        "videos": [
            "/data/observation.images.wrist_image/chunk-000/file-000.mp4",
            "/data/observation.images.image/chunk-000/file-001.mp4",
        ],
        "video_from_timestamps": [1.5, 0.0],
        "video_to_timestamps": [2.7, 1.2],
        "action": {"action": action},
        "state": {"observation.state": [[0.5] * 8 for _ in action]},
    }


def test_zero_axis_angle_is_the_identity_columns():
    got = _rot6d(torch.zeros(2, 3))
    torch.testing.assert_close(got, torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]).expand(2, -1))


def test_quarter_turn_about_z_is_the_first_two_columns():
    axis_angle = torch.tensor([[0.0, 0.0, math.pi / 2]])
    torch.testing.assert_close(
        _rot6d(axis_angle),
        torch.tensor([[0.0, 1.0, 0.0, -1.0, 0.0, 0.0]]),
        atol=1e-6,
        rtol=0,
    )


def test_policy_action_pads_the_quantile_normalized_rot6d():
    raw = torch.zeros(_POLICY_CHUNK, 7)
    raw[:, 6] = 1.0
    action, meta = _policy_action({"action": raw.tolist()})
    assert action.shape == (_POLICY_CHUNK, _POLICY_ACTION_DIM)
    assert action.dtype == torch.float32
    assert meta == {DOMAIN_ID_KEY: 5, RAW_ACTION_DIM_KEY: _POLICY_RAW_DIM}
    assert torch.count_nonzero(action[:, _POLICY_RAW_DIM:]) == 0
    # Identity rot6d columns survive as the normalized rotation block, not zeros.
    assert torch.isfinite(action[:, :_POLICY_RAW_DIM]).all()
    assert not torch.equal(action[:, 3:9], torch.zeros_like(action[:, 3:9]))


def test_cosmos3_libero_lerobot_v3_row_cuts_one_policy_window():
    payload = _payload()
    constructed, media = conv_preprocess("cosmos3_libero_lerobot_v3", json.dumps(payload), {})
    assert constructed[0][0] == "user"
    assert constructed[0][1][0] == "text"
    assert constructed[0][1] == ("text", "pick the mug")
    assert constructed[1][1][2][STITCH_ROW_KEY] == 0
    assert constructed[1][1][2][STITCH_COL_KEY] == 0
    assert constructed[2][1][2][STITCH_ROW_KEY] == 0
    assert constructed[2][1][2][STITCH_COL_KEY] == 1
    assert constructed[1][1][2][STITCH_SIZE_KEY] == [256, 256]
    assert constructed[2][1][2][STITCH_SIZE_KEY] == [256, 256]
    assert [turn[1][0] for turn in constructed[1:]] == ["video", "video", "action"]
    span = COSMOS3_LIBERO_LEROBOT_V3_VIDEO_FRAMES / 20.0
    assert media["video"][0]["path"].endswith("observation.images.image/chunk-000/file-001.mp4")
    assert media["video"][0]["start"] == pytest.approx(0.0)
    assert media["video"][0]["end"] == pytest.approx(span)
    assert media["video"][1]["path"].endswith("observation.images.wrist_image/chunk-000/file-000.mp4")
    assert media["video"][1]["start"] == pytest.approx(1.5)
    assert media["video"][1]["end"] == pytest.approx(1.5 + span)
    action = constructed[-1][1][1]
    assert tuple(action.shape) == (_POLICY_CHUNK, _POLICY_ACTION_DIM)
    assert constructed[-1][1][2][DOMAIN_ID_KEY] == 5
    assert constructed[-1][1][2][RAW_ACTION_DIM_KEY] == _POLICY_RAW_DIM
    assert constructed[-1][1][2][ACTION_FPS_KEY] == 20.0
    assert constructed[-1][1][2][ACTION_MODE_KEY] == WAM_ACTION_MODE
    assert set(constructed[1][1][2]) == {CAMERA_KEY, STITCH_ROW_KEY, STITCH_COL_KEY, STITCH_SIZE_KEY}
    # The wrist was listed first in the shard. The turns put third-person first.
    assert constructed[1][1][2][CAMERA_KEY] == COSMOS3_LIBERO_LEROBOT_V3_THIRD_PERSON_CAMERA
    assert constructed[2][1][2][CAMERA_KEY] == COSMOS3_LIBERO_LEROBOT_V3_WRIST_CAMERA


def test_relative_video_paths_join_the_yaml_train_path():
    payload = _payload()
    payload["videos"] = [
        "../libero_10/videos/observation.images.wrist_image/chunk-000/file-000.mp4",
        "../libero_10/videos/observation.images.image/chunk-000/file-001.mp4",
    ]
    train_path = "/mnt/hdfs/user_dir/veomni_omni/datasets/cosmos3/LIBERO_LeRobot_v3/seedomni"
    _, media = conv_preprocess("cosmos3_libero_lerobot_v3", payload, {}, train_path=train_path)
    root = "/mnt/hdfs/user_dir/veomni_omni/datasets/cosmos3/LIBERO_LeRobot_v3"
    assert media["video"][0]["path"] == f"{root}/libero_10/videos/observation.images.image/chunk-000/file-001.mp4"
    assert media["video"][1]["path"] == (
        f"{root}/libero_10/videos/observation.images.wrist_image/chunk-000/file-000.mp4"
    )


def test_relative_video_paths_require_train_path():
    payload = _payload()
    payload["videos"] = ["../libero_10/videos/cam/chunk-000/file-000.mp4", payload["videos"][1]]
    with pytest.raises(ValueError, match="data.train_path"):
        conv_preprocess("cosmos3_libero_lerobot_v3", payload, {})


def test_concat_puts_the_third_person_view_on_the_left():
    payload = _payload()
    constructed, _ = conv_preprocess("cosmos3_libero_lerobot_v3", payload, {})
    for turn in constructed[1:3]:
        turn[1][2][STITCH_SIZE_KEY] = [4, 4]
    decoded = {
        "video": [
            (_frames(3), {}),
            (_frames(9), {}),
        ]
    }
    items = stitch_camera_items(_build_conversation_list(constructed, decoded))
    assert [item.type for item in items] == ["text", "video", "action"]
    frames = items[1].value.video
    assert frames.shape == (COSMOS3_LIBERO_LEROBOT_V3_VIDEO_FRAMES, 3, 4, 8)
    assert torch.all(frames[..., :4] == 3)
    assert torch.all(frames[..., 4:] == 9)
    assert CAMERA_KEY not in items[1].meta
    assert DOMAIN_ID_KEY not in items[1].meta
    assert items[2].meta[DOMAIN_ID_KEY] == 5
    assert items[2].meta[ACTION_MODE_KEY] == WAM_ACTION_MODE


def test_action_turn_is_built_without_a_media_fetcher():
    action = torch.zeros(_POLICY_CHUNK, _POLICY_ACTION_DIM)
    items = _build_conversation_list(
        [["user", ("text", "pick")], ["user", ("action", action, {DOMAIN_ID_KEY: 5})]],
        {},
    )
    assert isinstance(items[1], ConversationItem)
    assert items[1].type == "action"
    assert items[1].value is action


def test_mode_is_written_on_the_action_and_joint_is_stable():
    payload = _payload()
    forward, _ = conv_preprocess("cosmos3_libero_lerobot_v3", payload, {}, mode="forward_dynamics")
    assert forward[-1][1][2][ACTION_MODE_KEY] == "forward_dynamics"
    first, _ = conv_preprocess("cosmos3_libero_lerobot_v3", payload, {}, mode="joint", action_mode_seed=7)
    second, _ = conv_preprocess("cosmos3_libero_lerobot_v3", payload, {}, mode="joint", action_mode_seed=7)
    assert first[-1][1][2][ACTION_MODE_KEY] == second[-1][1][2][ACTION_MODE_KEY]
    assert first[-1][1][2][ACTION_MODE_KEY] in ACTION_MODES
    with pytest.raises(ValueError, match="action mode"):
        conv_preprocess("cosmos3_libero_lerobot_v3", payload, {}, mode="policy")


def test_modes_map_overrides_the_run_mode_for_this_source():
    assert configured_action_mode(
        "cosmos3_libero_lerobot_v3", "wam", {"cosmos3_libero_lerobot_v3": "inverse_dynamics"}
    ) == ("inverse_dynamics")
    assert configured_action_mode("cosmos3_t2v", "wam", {"cosmos3_libero_lerobot_v3": "inverse_dynamics"}) == "wam"
