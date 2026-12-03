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
        features={"observation.state": {}, "action": {}},
        camera_keys=["observation.images.front", "observation.images.wrist"],
    )

    def __len__(self):
        return 65

    def __getitem__(self, index):
        front = torch.full((3, 2, 3), index / 255, dtype=torch.float32)
        wrist = torch.full((3, 2, 3), (200 - index) / 255, dtype=torch.float32)
        return {
            "index": torch.tensor(512 + index),
            "episode_index": torch.tensor(2),
            "frame_index": torch.tensor(index),
            "timestamp": torch.tensor(index / 20, dtype=torch.float32),
            "task": "Pick up the cube",
            "observation.state": torch.tensor([0.5, index], dtype=torch.float32),
            "action": torch.tensor([-index, 0.25], dtype=torch.float32),
            "observation.images.front": front,
            "observation.images.wrist": wrist,
        }


def test_exported_lerobot_episode_loads_through_veomni(tmp_path):
    source = _RobotEpisode()
    output = tmp_path / "episode.parquet"
    export_lerobot_dataset(source, output)

    dataset = build_dataset("mapping", train_path=str(output))
    assert len(dataset) == len(source)
    # Read across the Parquet row-group boundary, including the final partial group.
    for index in (0, 63, 64):
        row = dataset[index]
        expected = source[index]
        assert row["task"] == expected["task"]
        for key in ("index", "episode_index", "frame_index", "timestamp", "observation.state", "action"):
            assert row[key] == expected[key].tolist()
        for key in source.meta.camera_keys:
            with Image.open(BytesIO(row[key])) as image:
                torch.testing.assert_close(pil_to_tensor(image), expected[key].mul(255).round().to(torch.uint8))
