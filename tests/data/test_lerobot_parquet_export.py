from io import BytesIO
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from scripts.ci.accelerator.launch_plan import LaunchSpec
from scripts.multimodal.convert_data.lerobot_to_parquet import export_lerobot_dataset
from veomni.data import build_dataset


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _RobotEpisode:
    meta = SimpleNamespace(
        features={
            "observation.state": {"dtype": "float32", "shape": (2,)},
            "observation.joint_vel": {"dtype": "float32", "shape": (3,)},
            "observation.eef_pos": {"dtype": "float32", "shape": (1,)},
            "action": {"dtype": "float32", "shape": (2,)},
            "timestamp": {"dtype": "float32", "shape": (1,)},
            "observation.images.front": {
                "dtype": "image",
                "shape": (2, 4, 3),
                "names": ["height", "width", "channels"],
            },
            "observation.images.wrist": {
                "dtype": "video",
                "shape": (3, 2, 4),
                "names": ["channel", "height", "width"],
            },
            "observation.images.overhead": {"dtype": "image", "shape": (3, 2, 4), "names": None},
        },
        camera_keys=["observation.images.front", "observation.images.wrist", "observation.images.overhead"],
    )

    def __init__(self, single_component):
        self.single_component = single_component
        if single_component:
            self.meta = SimpleNamespace(
                features={
                    **self.meta.features,
                    "observation.state": {"dtype": "float32", "shape": (1,)},
                    "action": {"dtype": "float32", "shape": (1,)},
                },
                camera_keys=self.meta.camera_keys,
            )

    def __len__(self):
        return 65

    def __getitem__(self, index):
        front = torch.full((3, 2, 4), index / 255, dtype=torch.float32)
        wrist = torch.full((3, 2, 4), (200 - index) / 255, dtype=torch.float32)
        overhead = torch.full((3, 2, 4), (100 + index) / 255, dtype=torch.float32)
        state = torch.tensor([0.5, index], dtype=torch.float32)
        action = torch.tensor([-index, 0.25], dtype=torch.float32)
        if self.single_component:
            # LeRobot 0.4.4 exposes a feature of shape (1,) as a scalar tensor.
            state = state[1]
            action = action[0]
        return {
            "index": torch.tensor(512 + index),
            "episode_index": torch.tensor(2),
            "frame_index": torch.tensor(index),
            "timestamp": torch.tensor(index / 20, dtype=torch.float32),
            "task": "Pick up the cube",
            "observation.state": state,
            "observation.joint_vel": torch.tensor([index, -index, 0.5], dtype=torch.float32),
            "observation.eef_pos": torch.tensor(index * 0.5, dtype=torch.float32),
            "action": action,
            "observation.images.front": front,
            "observation.images.wrist": wrist,
            "observation.images.overhead": overhead,
        }


@pytest.mark.parametrize("single_component", [False, True], ids=["multi-component", "single-component"])
def test_exported_lerobot_episode_loads_through_veomni(tmp_path, single_component):
    source = _RobotEpisode(single_component)
    output = tmp_path / "new" / "nested" / "episode.parquet"
    export_lerobot_dataset(source, output)

    dataset = build_dataset("mapping", train_path=str(output))
    assert len(dataset) == len(source)
    # Read across the Parquet row-group boundary, including the final partial group.
    for index in (0, 63, 64):
        row = dataset[index]
        expected = source[index]
        assert row["task"] == expected["task"]
        for key in ("index", "episode_index", "frame_index", "timestamp"):
            assert row[key] == expected[key].tolist()
        for key in ("observation.state", "action"):
            value = expected[key].tolist()
            assert row[key] == ([value] if single_component else value)
        assert row["observation.joint_vel"] == expected["observation.joint_vel"].tolist()
        assert row["observation.eef_pos"] == [expected["observation.eef_pos"].item()]
        for key in source.meta.camera_keys:
            with Image.open(BytesIO(row[key])) as image:
                torch.testing.assert_close(pil_to_tensor(image), expected[key].mul(255).round().to(torch.uint8))


@pytest.mark.parametrize(
    ("shape", "names", "info"),
    [
        ((8, 8, 1), ["height", "width", "channels"], {}),
        ((1, 8, 8), ["channels", "height", "width"], {}),
        ((8, 8, 3), ["height", "width", "channels"], {"video.is_depth_map": True}),
    ],
    ids=["grayscale", "channel-first", "depth"],
)
def test_non_rgb_camera_fails_before_reading_frames(tmp_path, shape, names, info):
    class MixedEpisode(_RobotEpisode):
        def __getitem__(self, index):
            pytest.fail("Camera metadata must be checked before reading frames")

    source = MixedEpisode(single_component=False)
    key = "observation.images.unsupported"
    source.meta = SimpleNamespace(
        features={**source.meta.features, key: {"dtype": "video", "shape": shape, "names": names, "info": info}},
        camera_keys=[*source.meta.camera_keys, key],
    )
    with pytest.raises(ValueError, match=r"observation\.images\.unsupported.*only three-channel RGB"):
        export_lerobot_dataset(source, tmp_path / "episode.parquet")
