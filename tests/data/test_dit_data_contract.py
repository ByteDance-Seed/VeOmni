"""DiT examples must reach the native parser and shared data transform."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments import parse_args
from veomni.data import build_data_transform
from veomni.data.multimodal.dit import data_transform
from veomni.models.auto import build_config
from veomni.trainer.dit_trainer import VeOmniDiTArguments


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("name", ["wan2.2_I2V_5B", "wan2.2_I2V_14B"])
def test_wan_i2v_yaml_uses_declared_arguments(name, monkeypatch):
    monkeypatch.chdir(ROOT)
    # Kernel availability is independent of the example's dataclass contract.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_dit.py",
            str(ROOT / "configs" / "dit" / f"{name}.yaml"),
            "--model.ops_implementation.load_balancing_loss_implementation",
            "eager",
        ],
    )
    args = parse_args(VeOmniDiTArguments)
    assert Path(args.model.config_path).is_file()
    config = build_config(args.model.config_path)
    assert config.model_type == "WanTransformer3DModel"
    assert args.model.accelerator.fsdp_config.fsdp_mode == "fsdp2"
    assert args.model.accelerator.fsdp_config.mixed_precision.param_dtype == "bfloat16"
    assert not args.model.accelerator.offload_config.enable_async_activation
    assert not args.model.accelerator.offload_config.enable_activation
    assert args.model.accelerator.gradient_checkpointing.enable
    assert args.train.training_task == "online_training"


def test_dit_online_disables_video_audio():
    frames = [Image.new("RGB", (8, 8))]
    sample = {"prompt": "test", "video_bytes": frames}
    source = "Tom-and-Jerry-VideoGeneration-Dataset"

    for options in ({}, {"use_audio_in_video": False}):
        transform = build_data_transform("dit_online", **options)
        with patch.object(data_transform, "fetch_videos", wraps=data_transform.fetch_videos) as fetch:
            transform(sample, source_name=source)
        fetch.assert_called_once_with([frames], use_audio_in_video=False)

    with pytest.raises(NotImplementedError, match="Audio in video"):
        build_data_transform("dit_online", use_audio_in_video=True)(sample, source_name=source)
