"""BridgeData2 training shards keep the original clip paths and structured captions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from scripts.ci.accelerator.launch_plan import LaunchSpec
from scripts.seed_omni.data.convert_cosmos3_bridge_data_v2 import convert
from veomni.data import build_dataset
from veomni.data.seed_omni.preprocess import conv_preprocess


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def test_bridge_data_v2_shards_and_recipes(tmp_path: Path) -> None:
    train = tmp_path / "sft_dataset_bridge/train"
    (train / "videos").mkdir(parents=True)
    rows = [
        {
            "vision_path": f"videos/{i}.mp4",
            "t2w_windows": [{"caption_json": {"subjects": [{"description": f"cup {i}"}], "actions": ["lift"]}}],
        }
        for i in range(5)
    ]
    (train / "video_dataset_file.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(FileNotFoundError, match="0.mp4"):
        convert(tmp_path)
    for row in rows:
        (train / row["vision_path"]).touch()
    convert(tmp_path, num_shards=2)
    output = tmp_path / "seedomni"
    assert len(list(output.glob("*.parquet"))) == 2
    with pytest.raises(FileExistsError):
        convert(tmp_path)

    dataset = build_dataset("mapping", train_path=str(output))
    assert len(dataset) == len(rows)
    for index, original in enumerate(rows):
        sample = dataset[index]
        assert sample["source_name"] == "cosmos3_bridge_data_v2"
        turns, media = conv_preprocess(sample["source_name"], sample, sample, data_dir=str(train))
        assert turns[0][1] == ("text", json.dumps(original["t2w_windows"][0]["caption_json"]))
        assert media == {"video": [str(train / original["vision_path"])]}


def test_bridge_data_v2_online_and_offline_read_the_same_clips() -> None:
    root = Path(__file__).resolve().parents[3] / "configs/seed_omni/Cosmos3/cosmos3_nano/train"
    online = yaml.safe_load((root / "online_t2v.yaml").read_text())["data"]
    embedding = yaml.safe_load((root / "offline_embedding_t2v.yaml").read_text())["data"]
    assert online["source_name"] == embedding["source_name"] == "cosmos3_bridge_data_v2"
    assert online["train_path"] == embedding["train_path"]
    assert online["mm_configs"] == embedding["mm_configs"]
    shards = Path(online["train_path"])
    assert shards.name == "seedomni"
    assert Path(online["mm_configs"]["data_dir"]) == shards.parent / "sft_dataset_bridge/train"
