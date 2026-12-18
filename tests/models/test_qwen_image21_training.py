# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tiny real Qwen3-VL/RGBA-VAE fixtures exercising the native DiT training path."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import diffusers
import pytest
import torch
from datasets import Dataset
from PIL import Image
from tokenizers.pre_tokenizers import ByteLevel
from transformers import (
    Qwen2Tokenizer,
    Qwen2VLImageProcessor,
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_device_count
from tests.models.diffusers.test_qwen_image21 import sample_inputs, tiny_config, tiny_ops
from veomni.arguments import parse_args
from veomni.arguments.arguments_types import AcceleratorConfig
from veomni.data import build_data_transform, build_dataloader, build_dataset
from veomni.data.multimodal.dit.data_transform import resize_qwen_image21_training_image
from veomni.distributed import parallel_state
from veomni.models import build_foundation_model, save_model_weights
from veomni.models.diffusers.qwen_image21.qwen_image21_condition import modeling_qwen_image21_condition
from veomni.models.diffusers.qwen_image21.qwen_image21_condition.cache_metadata import (
    MANIFEST_NAME,
    snapshot_manifest,
)
from veomni.models.diffusers.qwen_image21.qwen_image21_condition.configuration_qwen_image21_condition import (
    QwenImage21ConditionModelConfig,
)
from veomni.models.diffusers.qwen_image21.qwen_image21_condition.modeling_qwen_image21_condition import (
    QwenImage21ConditionModel,
)
from veomni.models.diffusers.qwen_image21.qwen_image21_condition.vae_encoder import QwenImage21VAEEncoder
from veomni.models.diffusers.qwen_image21.qwen_image21_transformer.modeling_qwen_image21_transformer import (
    QwenImage21Transformer2DModel,
)
from veomni.optim import build_optimizer
from veomni.trainer.dit_trainer import DiTDataCollator, DiTTrainer, OfflineEmbeddingSaver, VeOmniDiTArguments
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE


ROOT = Path(__file__).resolve().parents[2]
_TWO_RANKS = LaunchSpec(nproc=2)
_SP_CPU = LaunchSpec(nproc=4, device="cpu")
_CPU_LAUNCH = LaunchSpec(device="cpu")


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
@pytest.mark.parametrize(
    ("name", "task"), [("sft", "online_training"), ("embedding", "offline_embedding"), ("offline", "offline_training")]
)
def test_example_configs_parse(monkeypatch, name, task):
    path = ROOT / "configs" / "dit" / f"qwen_image21_{name}.yaml"
    monkeypatch.setattr(sys, "argv", ["train_dit.py", str(path)])
    args = parse_args(VeOmniDiTArguments)
    assert args.train.training_task == task
    if task == "offline_embedding":
        shard_dir = Path(args.data.offline_embedding_save_dir)
        assert not Path(args.train.profile.trace_dir).is_relative_to(shard_dir)
        assert not Path(args.train.checkpoint.output_dir).is_relative_to(shard_dir)


@pytest.fixture(scope="module")
def cpu_rank(tmp_path_factory):
    """Real one-rank state for the framework loader, with CPU numerical components."""
    previous_threads = torch.get_num_threads()
    rendezvous = tmp_path_factory.mktemp("qwen21_gloo") / "rendezvous"
    with pytest.MonkeyPatch.context() as patch, torch.random.fork_rng(devices=[]):
        patch.setattr("diffusers.models.normalization.is_torch_npu_available", lambda: False, raising=False)
        patch.setattr(modeling_qwen_image21_condition, "get_device_type", lambda: "cpu")
        patch.setattr(parallel_state, "get_device_type", lambda: "cpu")
        torch.set_num_threads(1)
        torch.distributed.init_process_group("gloo", init_method=rendezvous.as_uri(), rank=0, world_size=1)
        parallel_state.init_parallel_state_from_config(AcceleratorConfig(), name="base")
        checkpoint_device = torch.utils.checkpoint.DefaultDeviceType.get_device_type()
        torch.utils.checkpoint.DefaultDeviceType.set_device_type("cpu")
        try:
            yield
        finally:
            torch.utils.checkpoint.DefaultDeviceType.set_device_type(checkpoint_device)
            torch.distributed.destroy_process_group()
            parallel_state.clear_parallel_state()
            torch.set_num_threads(previous_threads)


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory, cpu_rank):
    """No downloads: real tiny encoder and VAE with the released 64-channel latent contract."""
    root = tmp_path_factory.mktemp("qwen21_components")
    torch.manual_seed(123)
    special = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ]
    vocab = {token: index for index, token in enumerate(special + sorted(ByteLevel.alphabet()))}
    tokenizer = Qwen2Tokenizer(vocab=vocab, merges=[], pad_token=special[0], eos_token=special[2])
    tokenizer.add_special_tokens({"additional_special_tokens": special[1:]})
    # Match the official raw system/user/assistant template; no network tokenizer is used.
    template = (
        "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' }}"
        "{% if message['content'] is string %}{{ message['content'] }}"
        "{% else %}{% for content in message['content'] %}"
        "{% if content['type'] == 'text' %}{{ content['text'] }}{% endif %}"
        "{% endfor %}{% endif %}{{ '<|im_end|>\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
    )
    tokenizer.chat_template = template
    processor = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(
            patch_size=16, merge_size=2, temporal_patch_size=2, min_pixels=32 * 32, max_pixels=64 * 64
        ),
        video_processor=Qwen3VLVideoProcessor(patch_size=16, merge_size=2, temporal_patch_size=2),
        tokenizer=tokenizer,
        chat_template=template,
    )
    processor.save_pretrained(root / "processor")
    text = {
        "vocab_size": len(tokenizer),
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 512,
        "pad_token_id": 0,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0, "mrope_section": [1, 1, 2]},
    }
    vision = {
        "depth": 1,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_heads": 2,
        "out_hidden_size": 16,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "num_position_embeddings": 64,
        "deepstack_visual_indexes": [0],
    }
    config = Qwen3VLConfig(
        text_config=text,
        vision_config=vision,
        image_token_id=tokenizer.convert_tokens_to_ids("<|image_pad|>"),
        video_token_id=tokenizer.convert_tokens_to_ids("<|video_pad|>"),
        vision_start_token_id=tokenizer.convert_tokens_to_ids("<|vision_start|>"),
        vision_end_token_id=tokenizer.convert_tokens_to_ids("<|vision_end|>"),
    )
    config._attn_implementation = "eager"
    Qwen3VLForConditionalGeneration(config).save_pretrained(root / "text_encoder")
    vae = getattr(diffusers, "AutoencoderKLQwenImage21", QwenImage21VAEEncoder)(
        base_dim=4,
        z_dim=64,
        dim_mult=[1, 1, 1, 1, 1],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[False, True, True, True],
    )
    vae.register_to_config(latents_mean=[0.1] * 64, latents_std=[1.5] * 64, scale_factor_spatial=16)
    vae.save_pretrained(root / "vae")
    (root / MANIFEST_NAME).write_text(json.dumps({"files": snapshot_manifest(root)}), encoding="utf-8")
    return root


def condition_model(snapshot, *, edit=False, offline=False, steps=16, dtype="float32"):
    config = QwenImage21ConditionModelConfig(
        base_model_path=str(snapshot),
        height=32,
        width=32,
        num_train_timesteps=steps,
        enable_edit=edit,
        seed=77,
        text_encoder_dtype=dtype,
        vae_dtype=dtype,
    )
    return QwenImage21ConditionModel(config, meta_init=offline).requires_grad_(False).eval()


def raw_batch(tmp_path, edit=False):
    Image.new("RGBA", (32, 32), (200, 40, 10, 64)).save(tmp_path / "target.png")
    record = {"prompt": "a red square", "target_image": "target.png"}
    if edit:
        Image.new("RGBA", (32, 32), (0, 80, 180, 128)).save(tmp_path / "reference.png")
        record["source_images"] = ["reference.png"]
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(record) + "\n")
    dataset = build_dataset(
        "iterable",
        train_path=str(path),
        source_name="Qwen-Image-2.1-Edit" if edit else "Qwen-Image-2.1",
        transform=build_data_transform("qwen_image21_online", data_dir=str(tmp_path)),
        shuffle=False,
    )
    loader = build_dataloader(
        "native",
        dataset=dataset,
        micro_batch_size=1,
        global_batch_size=1,
        dataloader_batch_size=1,
        max_seq_len=512,
        train_steps=1,
        dyn_bsz=False,
        num_workers=0,
        prefetch_factor=None,
        pin_memory=False,
        shuffle=False,
        collate_fn=DiTDataCollator(),
    )
    return next(iter(loader))[0]


def assert_tree_equal(actual, expected):
    if torch.is_tensor(expected):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_tree_equal(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert_tree_equal(left, right)
    else:
        assert actual == expected


@pytest.mark.parametrize("edit", [False, True], ids=["text-to-image", "edit"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_rgba_cache_offline_and_rng_restore(snapshot, tmp_path, edit, dtype):
    batch = raw_batch(tmp_path, edit)
    assert all(image.mode == "RGBA" for image in batch["images"][0])
    assert batch["images"][0][-1].getpixel((0, 0))[3] == 64
    if edit:
        assert batch["images"][0][0].getpixel((0, 0))[3] == 128
    online = condition_model(snapshot, edit=edit, dtype=dtype)
    start_rng = online.rng_state_dict()
    encoded = online.get_condition(**batch)
    assert_tree_equal(online.rng_state_dict(), start_rng)
    assert encoded["latents"][0].shape == (1, 128, 1, 2, 2)
    assert encoded["latents"][0].dtype == encoded["encoder_hidden_states"][0].dtype == getattr(torch, dtype)
    assert int(encoded["img_mask"][0].sum()) == int(edit)
    # Alpha reaches the VAE: changing only transparency must change its posterior.
    opaque_batch = {**batch, "images": [[image.copy() for image in batch["images"][0]]]}
    opaque_batch["images"][0][-1].putalpha(255)
    opaque = online.get_condition(**opaque_batch)
    assert not torch.equal(encoded["latents"][0], opaque["latents"][0])
    assert_tree_equal(online.rng_state_dict(), start_rng)

    # Exercise the real parquet serializer and offline transform, including nested reference tensors.
    cache = tmp_path / "cache"
    saver = OfflineEmbeddingSaver(str(cache), dataset_length=1)
    saver.save({key: value[0] for key, value in encoded.items()})
    row = Dataset.from_parquet(str(cache / "rank_0_shard_0.parquet"))[0]
    restored = DiTDataCollator()(build_data_transform("dit_offline")(row))
    assert_tree_equal(restored, encoded)
    offline = condition_model(snapshot, edit=edit, offline=True, dtype=dtype)
    assert offline.vae is None and offline.text_encoder is None and offline.processor is None
    expected = online.process_condition(**encoded)
    actual = offline.process_condition(**restored)
    assert_tree_equal(actual, expected)
    next_rng = online.rng_state_dict()
    next_batch = online.process_condition(**encoded)
    assert not torch.equal(next_batch["hidden_states"][0], expected["hidden_states"][0])
    offline.load_rng_state_dict(next_rng)
    assert_tree_equal(offline.process_condition(**restored), next_batch)
    posterior_mode = encoded["latents"][0][:, :64]
    mean, std = posterior_mode.new_tensor(0.1), posterior_mode.new_tensor(1.5)
    normalized = ((posterior_mode - mean) / std).flatten(2).transpose(1, 2)
    torch.testing.assert_close(actual["latents"][0], normalized)
    assert actual["training_target"][0].shape == normalized.shape
    # Recreate DiffSynth's BF16 time lookup and BCHW noise draw with the saved RNG.
    noisy_target = actual["hidden_states"][0][:, -4:]
    sigmas, timesteps, weights = reference_schedule(16)
    index = torch.randint(16, (1,), generator=torch.Generator().set_state(start_rng["timestep_generator"]))
    time = timesteps[index].to(torch.bfloat16)
    nearest = (timesteps - time).abs().argmin()
    sigma = sigmas[nearest]
    clean = normalized.transpose(1, 2).unflatten(2, (2, 2))
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(start_rng["generator"])
        noise = torch.randn_like(clean)
    assert_tree_equal(noisy_target, ((1 - sigma) * clean + sigma * noise).flatten(2).transpose(1, 2))
    assert_tree_equal(actual["training_target"][0], (noise - clean).flatten(2).transpose(1, 2))
    assert_tree_equal(actual["timestep"][0], time / 1000)
    assert_tree_equal(actual["loss_weight"][0], weights[nearest])
    if edit:
        reference = ((encoded["edit_latents"][0][0][:, :64] - mean) / std).flatten(2).transpose(1, 2)
        torch.testing.assert_close(actual["hidden_states"][0][:, :4], reference)
    assert int(actual["img_mask"][0].sum()) * 4 == actual["hidden_states"][0].shape[1]


@pytest.mark.skipif(
    not hasattr(diffusers, "QwenImage21Pipeline"), reason="Optional Diffusers 0.41 reference comparison"
)
@pytest.mark.parametrize("edit", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_upstream_condition_encoding(snapshot, tmp_path, edit, dtype):
    batch = raw_batch(tmp_path, edit)
    online = condition_model(snapshot, edit=edit, dtype=dtype)
    encoded = online.get_condition(**batch)
    official = diffusers.AutoencoderKLQwenImage21.from_pretrained(
        snapshot, subfolder="vae", torch_dtype=getattr(torch, dtype)
    )
    pixels = torch.linspace(-1, 1, 4 * 32 * 64).reshape(1, 4, 1, 32, 64).to(getattr(torch, dtype))
    with torch.no_grad():
        torch.testing.assert_close(online.vae(pixels), official.encode(pixels).latent_dist.parameters, atol=0, rtol=0)
    # The published pipeline also extracts pre-norm features for short prompts.
    reference_pipeline = diffusers.QwenImage21Pipeline(
        scheduler=diffusers.FlowMatchEulerDiscreteScheduler(),
        vae=online.vae,
        text_encoder=online.text_encoder,
        processor=online.processor,
        transformer=None,
    )
    target_size = online._prepare_image(batch["images"][0][-1]).size
    references = [online._prepare_image(image, target_size=target_size) for image in batch["images"][0][:-1]]
    with torch.no_grad():
        reference_prompt = reference_pipeline.encode_prompt("a red square", image=references or None, device="cpu")
    assert_tree_equal(
        [encoded[key][0] for key in ("encoder_hidden_states", "encoder_hidden_states_mask", "img_mask")],
        reference_prompt,
    )


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_offline_needs_only_component_metadata(snapshot, tmp_path):
    (tmp_path / "vae").mkdir()
    shutil.copyfile(snapshot / "vae" / "config.json", tmp_path / "vae" / "config.json")
    shutil.copyfile(snapshot / MANIFEST_NAME, tmp_path / MANIFEST_NAME)
    offline = condition_model(tmp_path, offline=True)
    assert offline.text_encoder is None and offline.vae is None
    config_file = tmp_path / "config.json"
    config_file.write_text("{}", encoding="utf-8")
    explicit = QwenImage21ConditionModelConfig.from_pretrained(config_file)
    assert QwenImage21ConditionModel(explicit, meta_init=True).vae_config == offline.vae_config
    with pytest.raises(RuntimeError, match="offline_embedding"):
        offline.get_condition(inputs=["test"], images=[[Image.new("RGBA", (32, 32))]])
    online = condition_model(snapshot)
    cached = online.get_condition(inputs=["test"], images=[[Image.new("RGBA", (32, 32))]])
    assert_tree_equal(offline.process_condition(**cached), online.process_condition(**cached))
    for version in (None, [1]):
        with pytest.raises(ValueError, match="Regenerate it with offline_embedding"):
            offline.process_condition(**{**cached, "condition_version": version})
    with pytest.raises(ValueError, match="encoder or preprocessing mismatch"):
        offline.process_condition(**{**cached, "condition_fingerprint": None})


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_offline_rejects_changed_weights_before_sampling(snapshot, tmp_path):
    from safetensors.torch import load_file, save_file

    cached = condition_model(snapshot).get_condition(inputs=["test"], images=[[Image.new("RGBA", (32, 32))]])
    other = tmp_path / "other"
    shutil.copytree(snapshot, other)
    weights_file = next((other / "vae").glob("*.safetensors"))
    weights = load_file(weights_file)
    weights["quant_conv.bias"] = weights["quant_conv.bias"] + 1
    save_file(weights, str(tmp_path / "changed.safetensors"), metadata={"format": "pt"})
    del weights
    (tmp_path / "changed.safetensors").replace(weights_file)
    for reader in (condition_model(other, offline=True), condition_model(snapshot, offline=True, dtype="bfloat16")):
        rng = reader.rng_state_dict()
        with pytest.raises(ValueError, match="encoder or preprocessing mismatch"):
            reader.process_condition(**cached)
        assert_tree_equal(reader.rng_state_dict(), rng)


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_split_reference_fails_before_sampling_and_rotary(snapshot):
    # The second reference occupies two slots. Moving one past text preserves the total.
    inputs = sample_inputs(edit=True)
    inputs["img_mask"][0, 3:5] = torch.tensor([False, True])
    with pytest.raises(ValueError, match="contiguous"):
        QwenImage21Transformer2DModel(tiny_config())(**inputs)

    offline = condition_model(snapshot, edit=True, offline=True)
    first, second, target = inputs["img_shapes"][0]
    rng = offline.rng_state_dict()
    with pytest.raises(ValueError, match="contiguous"):
        offline.process_condition(
            latents=[torch.zeros(1, 128, *target)],
            encoder_hidden_states=[inputs["encoder_hidden_states"]],
            img_shapes=[[target]],
            img_mask=[inputs["img_mask"][:, : inputs["encoder_hidden_states"].shape[1]]],
            edit_latents=[[torch.zeros(1, 128, *shape) for shape in (first, second)]],
            edit_img_shapes=[[first, second]],
            condition_version=[modeling_qwen_image21_condition.QWEN_IMAGE21_CONDITION_VERSION],
            condition_fingerprint=[offline.condition_fingerprint],
        )
    assert_tree_equal(offline.rng_state_dict(), rng)


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_copied_hub_manifest_only_identifies_thin_offline_snapshots(snapshot, tmp_path):
    manifest = {"hub_commit": "b" * 40}
    (tmp_path / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "vae").mkdir()
    shutil.copyfile(snapshot / "vae" / "config.json", tmp_path / "vae" / "config.json")
    assert condition_model(tmp_path, offline=True).vae is None

    shutil.copytree(snapshot, tmp_path, dirs_exist_ok=True, ignore=shutil.ignore_patterns(MANIFEST_NAME))
    for offline in (False, True):
        with pytest.raises(ValueError, match="Generate a local condition manifest"):
            condition_model(tmp_path, offline=offline)
    manifest = tmp_path / MANIFEST_NAME
    manifest.unlink()
    expected = condition_model(snapshot).condition_fingerprint
    assert condition_model(tmp_path, offline=True).condition_fingerprint == expected
    assert not manifest.exists()
    manifest.write_text(json.dumps({"files": snapshot_manifest(tmp_path)}), encoding="utf-8")
    assert condition_model(tmp_path, offline=True).condition_fingerprint == expected


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_condition_rng_resume_requires_same_sp_group_size(snapshot):
    model = condition_model(snapshot, offline=True)
    state = model.rng_state_dict()
    model.load_rng_state_dict({key: value for key, value in state.items() if key != "sp_size"})
    with pytest.raises(ValueError, match="different sequence-parallel group size"):
        model.load_rng_state_dict({**state, "sp_size": 4})


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_condition_config_loader_validates_final_values(tmp_path):
    (tmp_path / "model_index.json").write_text("{}", encoding="utf-8")
    load = QwenImage21ConditionModelConfig.from_pretrained
    assert "training_recipe" not in load(tmp_path, training_recipe="diffsynth").to_dict()
    for key, value in (
        ("training_recipe", "diffusers"),
        ("num_train_timesteps", 1),
        ("max_sequence_length", 0),
        ("vae_dtype", "bad"),
        ("text_encoder_dtype", "bad"),
    ):
        with pytest.raises(ValueError, match=key):
            load(tmp_path, **{key: value})
    config_path = tmp_path / "config.json"
    config_path.write_text('{"num_train_timesteps": 1}', encoding="utf-8")
    assert load(tmp_path, num_train_timesteps=16).num_train_timesteps == 16
    config_path.write_text('{"height":', encoding="utf-8")
    with pytest.raises(OSError, match="valid JSON"):
        load(tmp_path)


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
@pytest.mark.parametrize("with_root_config", [False, True])
def test_condition_config_loads_cached_pipeline(tmp_path, snapshot, with_root_config):
    revision = "a" * 40
    repo = tmp_path / "models--test--qwen-image21"
    pipeline = repo / "snapshots" / revision / "pipeline"
    (pipeline / "vae").mkdir(parents=True)
    shutil.copyfile(snapshot / "vae" / "config.json", pipeline / "vae" / "config.json")
    if with_root_config:
        (pipeline / "config.json").write_text('{"num_train_timesteps": 32}', encoding="utf-8")
    else:
        (pipeline / "model_index.json").write_text("{}", encoding="utf-8")
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(revision, encoding="utf-8")
    config = QwenImage21ConditionModelConfig.from_pretrained(
        "test/qwen-image21", subfolder="pipeline", cache_dir=tmp_path, local_files_only=True
    )
    assert config._component_hub_kwargs["revision"] == revision
    assert config.num_train_timesteps == (32 if with_root_config else 1000)
    assert "_component_hub_kwargs" not in config.to_dict()
    offline = QwenImage21ConditionModel(config, meta_init=True)
    assert offline.vae is None and offline.text_encoder is None


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_qwen_image21_data_options_keep_the_target(tmp_path):
    transform = build_data_transform("qwen_image21_online")
    target = str(tmp_path / "target.png")
    Image.new("RGBA", (32, 32), (1, 2, 3, 4)).save(target)
    row = {"prompt": "a square", "image": target}
    sample = transform(row, source_name="Qwen-Image-2.1", use_audio_in_video=False, max_image_nums=1)[0]
    assert sample["images"][0].getpixel((0, 0)) == (1, 2, 3, 4)
    with pytest.raises(NotImplementedError, match="Audio"):
        transform(row, source_name="Qwen-Image-2.1", use_audio_in_video=True)
    with pytest.raises(ValueError, match="max_image_nums=0"):
        transform(row, source_name="Qwen-Image-2.1", max_image_nums=0)
    with pytest.raises(ValueError, match="3 images"):
        transform({**row, "edit_images": [target, target]}, source_name="Qwen-Image-2.1-Edit", max_image_nums=2)


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_fixed_crop_rejects_excessive_intermediate(monkeypatch):
    from torchvision.transforms import functional as TF

    monkeypatch.setattr(TF, "resize", lambda *args, **kwargs: pytest.fail("attempted oversized resize"))
    with pytest.raises(ValueError, match="too large"):
        resize_qwen_image21_training_image(Image.new("RGBA", (32000, 32)), height=1024, width=1024)


class _Runtime:
    def __init__(self, model, condition):
        self.model = model
        self.condition_model = condition
        self.parallel_state = parallel_state.get_parallel_state_by_name("base")

    def __call__(self, **kwargs):
        return self.model(**kwargs)


@pytest.mark.parametrize("edit", [False, True], ids=["text-to-image", "edit"])
@pytest.mark.parametrize("offline", [False, True], ids=["online", "offline"])
@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_native_trainer_updates_only_dit_and_roundtrips(snapshot, tmp_path, edit, offline):
    batch = raw_batch(tmp_path, edit)
    condition = condition_model(snapshot, edit=edit)
    if offline:
        batch = condition.get_condition(**batch)
        condition = condition_model(snapshot, edit=edit, offline=True)
    config = tiny_config()
    config.in_channels = config.out_channels = 64
    model = QwenImage21Transformer2DModel(config).train()
    model.gradient_checkpointing_enable()
    optimizer = build_optimizer(model, lr=1e-3)
    original = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    trainer = DiTTrainer.__new__(DiTTrainer)
    trainer.base = SimpleNamespace(
        num_micro_batches=1,
        model=_Runtime(model, condition),
        device=torch.device("cpu"),
        LOG_SAMPLE=False,
        model_fwd_context=nullcontext(),
        model_bwd_context=nullcontext(),
    )
    trainer.training_task = "offline_training" if offline else "online_training"
    loss, losses = trainer.forward_backward_step(batch)
    assert loss.ndim == 0 and torch.isfinite(loss)
    torch.testing.assert_close(loss, losses["mse_loss"])
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    assert sum(float(gradient.abs().sum()) for gradient in gradients) > 0
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in condition.parameters())
    optimizer.step()
    assert any(not torch.equal(parameter, original[name]) for name, parameter in model.named_parameters())
    model.eval()
    inputs = condition.process_condition(**(batch if offline else condition.get_condition(**batch)))
    with torch.no_grad():
        expected = model(**inputs).predictions[0]
    checkpoint = tmp_path / "transformer"
    save_model_weights(str(checkpoint), model.state_dict(), save_dtype="float32", model_assets=[model.config])
    reloaded = build_foundation_model(
        str(checkpoint),
        weights_path=str(checkpoint),
        init_device="cpu",
        torch_dtype="float32",
        ops_implementation=tiny_ops(),
    ).eval()
    with torch.no_grad():
        actual = reloaded(**inputs).predictions[0]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_fsdp_bf16_block_input_cast_preserves_rotary(cpu_rank):
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    sample = sample_inputs(edit=True, requires_grad=False)
    mesh = parallel_state.get_parallel_state().fsdp_mesh

    def run(cast_block_inputs):
        torch.manual_seed(427)
        model = QwenImage21Transformer2DModel(tiny_config()).train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, cast_forward_inputs=cast_block_inputs)
        for block in model.transformer_blocks:
            fully_shard(block, mesh=mesh, mp_policy=policy)
        fully_shard(model, mesh=mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16))
        prediction = model(**sample, return_dict=False)[0].float()
        prediction.square().mean().backward()
        return prediction.detach(), model.transformer_blocks[0].attn.to_q.weight.grad.full_tensor()

    expected = run(False)
    actual = run(True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def launch_qwen_image21_worker(tmp_path, mode, launch):
    environment = os.environ.copy()
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        environment.pop(key, None)
    if launch.device == "cpu":
        environment.update(
            {
                "CUDA_VISIBLE_DEVICES": "",
                "ASCEND_RT_VISIBLE_DEVICES": "",
                "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
                "OMP_NUM_THREADS": "1",
            }
        )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc-per-node={launch.nproc}",
            "-m",
            "tests.models.qwen_image21_fsdp_worker",
            str(tmp_path),
            mode,
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.launch_plan(provider=_SP_CPU)
def test_sp_cpu_predictions_gradients_and_updates(tmp_path):
    launch_qwen_image21_worker(tmp_path, "sp-cpu", _SP_CPU)


@pytest.mark.skipif(
    not (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE) or runner_device_count() < 2,
    reason="requires at least two accelerators for real FSDP2 gradient and update parity",
)
@pytest.mark.launch_plan(provider=_TWO_RANKS)
def test_accelerator_and_fsdp2_two_optimizer_steps(tmp_path):
    launch_qwen_image21_worker(tmp_path, "accelerator", _TWO_RANKS)


@pytest.mark.parametrize(
    ("resolution", "reference_size", "pixel_limits", "fixed", "expected_size"),
    [
        (64, (96, 32), (65536, 16777216), True, (256, 256)),
        (64, (96, 32), (65536, 16777216), False, (448, 160)),
        (512, (96, 64), (65536, 16777216), False, (640, 416)),
        (1024, (96, 32), (1024, 65536), False, (1760, 576)),
    ],
)
@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_reference_resize_uses_target_area_and_processor_minimum(
    snapshot, resolution, reference_size, pixel_limits, fixed, expected_size
):
    """DiffSynth first crops the reference, then resizes it against the target area."""
    model = condition_model(snapshot, edit=True)
    model.config.height = model.config.width = resolution if fixed else None
    model.processor.image_processor.size = {"shortest_edge": pixel_limits[0], "longest_edge": pixel_limits[1]}
    reference = Image.new("RGBA", reference_size, (100, 30, 20, 64))
    target = model._prepare_image(Image.new("RGBA", (resolution, resolution)))
    prepared = model._prepare_image(reference, target_size=target.size)
    assert prepared.mode == "RGBA"
    assert prepared.size == expected_size
    assert prepared.getchannel("A").getextrema() == (64, 64)
    assert target.size == (resolution, resolution)


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_overflow_prompt_preserves_image_slots_and_assistant_suffix(snapshot, monkeypatch):
    model = condition_model(snapshot, edit=True)
    references = [Image.new("RGBA", (32, 32), (30, 60, 90, alpha)) for alpha in (63, 127)]
    shapes = [(1, 2, 2)] * 2
    prompt = "a red boat near the reef " * 5
    recorded_inputs = []

    def record_inputs(_module, _args, kwargs):
        recorded_inputs.append((kwargs["input_ids"].clone(), kwargs["attention_mask"].clone()))

    with model.text_encoder.model.register_forward_pre_hook(record_inputs, with_kwargs=True):
        model._encode_prompt(prompt, references, shapes)
        monkeypatch.setattr(modeling_qwen_image21_condition, "_MAX_TEXT_POSITIONS", 64)
        embeddings, image_mask = model._encode_prompt(prompt, references, shapes)

    (full_ids, full_mask), (trimmed_ids, trimmed_mask) = recorded_inputs
    assert_tree_equal(trimmed_ids, full_ids)
    image_slots = full_ids.eq(model._image_token_id)
    assert int(image_mask.sum()) == int(image_slots.sum()) == len(references)
    assert trimmed_mask[image_slots].all()
    assert trimmed_mask[:, : model._system_tokens].all()
    tail_tokens = len(model.processor.tokenizer.encode(modeling_qwen_image21_condition._PROMPT_TAIL))
    assert trimmed_mask[:, -tail_tokens:].all()
    assert int(trimmed_mask.sum()) < int(full_mask.sum())
    assert embeddings.shape[1] - int(image_mask.sum()) == 64 - 1 - sum(max(h, w) for _, h, w in shapes)

    monkeypatch.setattr(modeling_qwen_image21_condition, "_MAX_TEXT_POSITIONS", 4)
    with pytest.raises(ValueError, match="fixed prompt tokens"):
        model._encode_prompt(prompt, references, shapes)


def reference_schedule(steps):
    """DiffSynth FlowMatchScheduler's qwen_image grid and training curve."""
    reference = torch.linspace(1, 0, steps + 1)[:-1]
    reference = math.exp(0.8) / (math.exp(0.8) + (1 / reference - 1))
    scale = (1 - reference[-1]) / 0.98
    reference = 1 - (1 - reference) / scale
    curve = torch.exp(-2 * ((reference * 1000 - 500) / 1000) ** 2)
    curve -= curve.min()
    weights = curve * (1000 / curve.sum())
    if steps != 1000:
        weights *= steps / 1000
        weights += weights[1].clone()
    return reference, reference * 1000, weights


@pytest.mark.parametrize("steps", [16, 1000])
@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_diffsynth_training_schedule_and_weight(snapshot, steps):
    model = condition_model(snapshot, offline=True, steps=steps)
    reference, timesteps, weights = reference_schedule(steps)
    torch.testing.assert_close(model._sigmas, reference, atol=0, rtol=0)
    torch.testing.assert_close(model._timesteps, timesteps, atol=0, rtol=0)
    torch.testing.assert_close(model._loss_weights, weights, atol=0, rtol=0)


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_diffsynth_bf16_timestep_lookup_and_noisy_latents(snapshot, monkeypatch):
    condition = condition_model(snapshot, offline=True, steps=1000)
    index = torch.tensor([100])
    monkeypatch.setattr(torch, "randint", lambda *args, **kwargs: index)
    clean = torch.linspace(-1, 1, 64 * 2 * 4).reshape(1, 64, 2, 4).to(torch.bfloat16)
    state = condition.generator.get_state()
    noisy, velocity, time, weight = condition._sample_training_inputs(clean.flatten(2).transpose(1, 2), (1, 2, 4))

    sigmas, times, weights = reference_schedule(1000)
    rounded_time = times[index].to(torch.bfloat16)
    nearest = (times - rounded_time).abs().argmin()
    assert nearest.item() != index.item()
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(state)
        noise = torch.randn_like(clean)
    sigma = sigmas[nearest]
    assert_tree_equal(noisy.transpose(1, 2).reshape_as(clean), (1 - sigma) * clean + sigma * noise)
    assert_tree_equal(velocity.transpose(1, 2).reshape_as(clean), noise - clean)
    assert_tree_equal(time, rounded_time / 1000)
    assert_tree_equal(weight, weights[nearest])


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_diffsynth_weight_flows_from_condition_to_training(snapshot):
    condition = condition_model(snapshot)
    encoded = condition.get_condition(inputs=["a boat"], images=[[Image.new("RGBA", (32, 32))]])
    inputs = condition.process_condition(**encoded)
    model = QwenImage21Transformer2DModel(tiny_config())
    # Use a matching tiny DiT input contract for the loss/gradient check below.
    from tests.models.diffusers.test_qwen_image21 import sample_inputs

    sample = sample_inputs()
    target = torch.randn(1, 8, 8)
    weight = inputs["loss_weight"][0]
    plain = model(**sample, training_target=target).loss["mse_loss"]
    weighted = model(**sample, training_target=target, loss_weight=weight).loss["mse_loss"]
    torch.testing.assert_close(weighted, plain * weight.squeeze())
    parameter = model.proj_out.weight
    plain_grad = torch.autograd.grad(plain, parameter)[0]
    weighted_grad = torch.autograd.grad(weighted, parameter)[0]
    torch.testing.assert_close(weighted_grad, plain_grad * weight.squeeze(), atol=1e-6, rtol=1e-5)
