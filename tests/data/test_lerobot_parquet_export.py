from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from scripts.ci.accelerator.launch_plan import LaunchSpec
from scripts.multimodal.convert_data.lerobot_to_parquet import export_lerobot_dataset, export_lerobot_episodes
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


def test_episode_export_keeps_sequences_and_references_shared_video(tmp_path):
    front = "observation.images.front"
    wrist = "observation.images.wrist"
    source_root = tmp_path / "source"
    video_reference = Path("videos") / "wrist.mp4"
    video_path = source_root / video_reference
    video_path.parent.mkdir(parents=True)
    video_path.touch()
    raw_rows = []
    for episode_index, start_index in enumerate((10, 12)):
        for frame_index in range(2):
            index = start_index + frame_index
            raw_rows.append(
                {
                    "episode_index": episode_index,
                    "index": index,
                    "frame_index": frame_index,
                    "timestamp": frame_index / 2,
                    "task_index": episode_index + frame_index,
                    "observation.state": float(index),
                    "action": [-index, 0.25],
                    "observation.joint_vel": [index, -index, 0.5],
                    "observation.eef_pos": index * 0.5,
                    front: torch.full((3, 2, 4), index / 255).tolist(),
                }
            )

    class Source:
        root = source_root
        meta = SimpleNamespace(
            features={**_RobotEpisode.meta.features, "observation.state": {"dtype": "float32", "shape": (1,)}},
            camera_keys=[front, wrist],
            episodes=[
                {"length": 2, f"videos/{wrist}/from_timestamp": start, f"videos/{wrist}/to_timestamp": start + 1}
                for start in (0.0, 1.0)
            ],
            get_video_file_path=lambda episode, camera: video_reference,
            tasks=SimpleNamespace(iloc=[SimpleNamespace(name=task) for task in ("Pick up", "Move", "Put down")]),
            fps=2,
        )
        hf_dataset = Dataset.from_list(raw_rows).with_format("torch")

        def __len__(self):
            return len(self.hf_dataset)

        def __getitem__(self, index):
            pytest.fail("Episode export should read video references without decoding video frames")

    source = Source()
    output = tmp_path / "export" / "episodes.parquet"
    export_lerobot_episodes(source, output)
    dataset = build_dataset("mapping", train_path=str(output))

    assert len(dataset) == 2
    for episode_index in (1, 0):
        episode = dataset[episode_index]
        start = 10 + 2 * episode_index
        assert episode["episode_index"] == episode_index
        assert episode["index"] == [start, start + 1]
        assert episode["frame_index"] == [0, 1]
        assert episode["timestamp"] == [0.0, 0.5]
        assert episode["task_index"] == [0, 1]
        assert episode["tasks"] == [task.name for task in source.meta.tasks.iloc[episode_index : episode_index + 2]]
        assert episode["state"] == [[float(start)], [float(start + 1)]]
        assert episode["action"] == [[-start, 0.25], [-start - 1, 0.25]]
        assert episode["observations"]["observation.joint_vel"][0] == [start, -start, 0.5]
        assert episode["video_keys"] == [wrist]
        assert episode["videos"] == [
            {"path": video_reference.as_posix(), "start": float(episode_index), "end": float(episode_index + 1)}
        ]
        for obsolete_key in ("video_from_timestamps", "video_to_timestamps"):
            assert obsolete_key not in episode
        with Image.open(BytesIO(episode["images"][front][1])) as image:
            assert image.getpixel((0, 0)) == (start + 1,) * 3

    # Reject partial episodes and preserve a previously published file.
    source.hf_dataset = source.hf_dataset.select(range(3))
    published = output.read_bytes()
    with pytest.raises(ValueError, match="Episode 1 is incomplete"):
        export_lerobot_episodes(source, output)
    assert output.read_bytes() == published

    relocated_root = source_root.rename(tmp_path / "relocated-source")
    assert (relocated_root / dataset[1]["videos"][0]["path"]).is_file()
