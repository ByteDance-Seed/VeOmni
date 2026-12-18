# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint upload staging is named after the output directory itself."""

import os

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.checkpoint import weights
from veomni.utils import helper


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.mark.parametrize(
    ("output_dir", "expected_name"),
    [
        ("hdfs://cluster/user/ckpt/Qwen3", "Qwen3"),
        ("hdfs://cluster/user/ckpt/Qwen2.5-7B", "Qwen2.5-7B"),
        ("hdfs://cluster/user/ckpt/Qwen2.5-7B/", "Qwen2.5-7B"),
        ("hdfs://cluster/user/ckpt/Llama-3.1-8B", "Llama-3.1-8B"),
        ("/data/out/Qwen2.5-7B", "Qwen2.5-7B"),
        ("./Qwen2.5-7B", "Qwen2.5-7B"),
    ],
)
def test_get_cache_dir_keeps_dotted_directory_names(monkeypatch, tmp_path, output_dir, expected_name):
    """A dot in a directory name is not a file extension; the cache directory is still named after it."""
    monkeypatch.setattr(helper, "CACHE_DIR", str(tmp_path))

    cache_dir = helper.get_cache_dir(output_dir)

    assert cache_dir == os.path.join(str(tmp_path), expected_name, "")
    assert cache_dir.endswith(os.sep)


def _save_to_hdfs(monkeypatch, tmp_path, output_dir):
    """Save one tensor for an HDFS output path and return the captured uploads as (src, dst)."""
    uploads = []
    monkeypatch.setattr(helper, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(weights, "copy", lambda src, dst: uploads.append((src, dst)))

    weights.save_model_weights(output_dir, {"model.weight": torch.arange(4, dtype=torch.float32)}, global_rank=0)

    return uploads


def test_save_model_weights_stages_a_dotted_output_dir_under_its_own_name(monkeypatch, tmp_path):
    uploads = _save_to_hdfs(monkeypatch, tmp_path, "hdfs://cluster/user/ckpt/Qwen2.5-7B")

    staged = os.path.join(str(tmp_path), "Qwen2.5-7B")
    assert os.path.isfile(os.path.join(staged, "model.safetensors"))
    assert uploads == [(os.path.join(staged, ""), "hdfs://cluster/user/ckpt")]


def test_save_model_weights_keeps_dotted_output_dirs_of_one_parent_apart(monkeypatch, tmp_path):
    _save_to_hdfs(monkeypatch, tmp_path, "hdfs://cluster/user/ckpt/Qwen2.5-7B")
    uploads = _save_to_hdfs(monkeypatch, tmp_path, "hdfs://cluster/user/ckpt/Llama-3.1-8B")

    assert sorted(os.listdir(str(tmp_path))) == ["Llama-3.1-8B", "Qwen2.5-7B"]
    assert uploads == [(os.path.join(str(tmp_path), "Llama-3.1-8B", ""), "hdfs://cluster/user/ckpt")]
