# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.lora.config import LORA_MODULES_BY_MODEL_TYPE, VeOmniLoraConfig
from veomni.utils.count_flops import (
    FLOPS_FUNCTION_MAP,
    VeomniFlopsCounter,
    get_device_flops,
    has_flops_estimator,
    is_device_flops_known,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _to_namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _to_namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_to_namespace(item) for item in value]
    return value


def _load_toy_config(config_dir):
    with Path(config_dir, "config.json").open(encoding="utf-8") as fp:
        return _to_namespace(json.load(fp))


def _lora_config(rank, target_modules=None, target_parameters=None, moe_mode=None):
    return VeOmniLoraConfig(
        r=rank,
        lora_alpha=rank,
        target_modules=target_modules,
        target_parameters=target_parameters,
        moe_mode=moe_mode,
    )


def _default_lora_config(config, rank=8):
    return _lora_config(rank, list(LORA_MODULES_BY_MODEL_TYPE[config.model_type]))


ROUTED_EXPERT_TARGETS = ["*.mlp.experts.gate_up_proj", "*.mlp.experts.down_proj"]


def _routed_lora_config(rank, target_modules=None, moe_mode="independent"):
    return _lora_config(rank, target_modules, ROUTED_EXPERT_TARGETS, moe_mode)


@pytest.fixture
def mock_device_flops():
    with patch("veomni.utils.count_flops.get_device_flops", return_value=1000.0):
        yield


def test_b200_device_flops():
    with patch("veomni.utils.count_flops.get_device_name", return_value="NVIDIA B200"):
        assert get_device_flops() == 2382.0


def _minimax_h3_config():
    return SimpleNamespace(
        model_type="MiniMaxH3DiTModel",
        condition_model_type="MiniMaxH3ConditionModel",
        hidden_size=8,
        num_attention_heads=2,
        attention_head_dim=4,
        ffn_hidden_size=16,
        num_layers=2,
        token_refiner_num_layers=1,
    )


def _h3_packed(seq_len, text_len):
    import torch

    return {
        "seq_len": seq_len,
        "text_len": text_len,
        "text_pos": torch.arange(text_len),
        "img_pos": torch.arange(seq_len - text_len),
        "audio_pos": torch.empty(0, dtype=torch.long),
    }


def test_minimax_h3_flops_counts_each_packed_sequence(mock_device_flops):
    counter = VeomniFlopsCounter(_minimax_h3_config())
    flops, promised = counter.estimate_flops([4, 2], 2.0, model_metadata={"h3_text_seqlens": [2, 1]})
    # Main projections 46080, attention 3840, refiner 11520 + 480 FLOPs.
    assert flops == pytest.approx(30960 / 1e12)
    assert promised == 1000.0
    with_optional_arg, _ = counter.estimate_flops(
        [4, 2], 2.0, model_metadata={"h3_text_seqlens": [2, 1]}, freeze_vit=False
    )
    assert with_optional_arg == flops
    empty, _ = counter.estimate_flops([], 2.0, model_metadata={"h3_text_seqlens": []})
    assert empty == 0
    empty_without_metadata, _ = counter.estimate_flops([], 2.0)
    assert empty_without_metadata == 0
    with pytest.raises(ValueError, match="one text length"):
        counter.estimate_flops([4], 2.0)
    with pytest.raises(ValueError, match="one text length"):
        counter.estimate_flops([4, 2], 2.0, model_metadata={"h3_text_seqlens": [2]})
    with pytest.raises(ValueError, match="within packed"):
        counter.estimate_flops([4], 2.0, model_metadata={"h3_text_seqlens": [5]})
    with pytest.raises(ValueError, match="positive"):
        counter.estimate_flops([4], 0, model_metadata={"h3_text_seqlens": [2]})
    with patch("veomni.utils.count_flops.logger.warning_rank0"):
        unsupported, _ = counter.estimate_flops([4], 2.0, lora_config=_lora_config(8, ["q_proj"]))
    assert unsupported == 0


def test_minimax_h3_meter_excludes_legacy_tail_padding(monkeypatch, mock_device_flops):
    from veomni.models.diffusers.minimax_h3.minimax_h3_core.packed_sequence import build_packed_fl2va
    from veomni.utils import helper

    monkeypatch.setattr(helper.dist, "get_world_size", lambda *args, **kwargs: 1)
    monkeypatch.setattr(helper, "all_reduce", lambda values, **kwargs: values)
    monkeypatch.setattr(helper, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(helper, "compute_device_memory_metrics", lambda: {})
    meter = helper.EnvironMeter(
        config=_minimax_h3_config(),
        global_batch_size=1,
        empty_cache_steps=0,
        parallel_state=SimpleNamespace(dp_group=None, sp_enabled=False),
    )
    compact = build_packed_fl2va(text_len=3, latent_t=2, latent_h=4, latent_w=4, audio_t=2, keyframe_indices=[])
    legacy = dict(compact, seq_len=compact["seq_len"] + 28)
    meter.add({"packed": [compact]})
    compact_metrics = meter.step(delta_time=2.0, global_step=1)
    meter.add({"packed": [legacy]})
    legacy_metrics = meter.step(delta_time=2.0, global_step=2)
    assert legacy_metrics["mfu"] == pytest.approx(compact_metrics["mfu"])
    assert legacy_metrics["training/avg_sample_seq_len"] == compact["seq_len"]
    assert meter.consume_tokens == 2 * compact["seq_len"]


@pytest.mark.parametrize("with_references", [False, True], ids=["t2i", "with-references"])
def test_minimax_h3_image_meter_counts_offline_cache(monkeypatch, mock_device_flops, with_references):
    import torch

    from veomni.trainer.dit_trainer import DiTDataCollator
    from veomni.utils import helper

    monkeypatch.setattr(helper.dist, "get_world_size", lambda *args, **kwargs: 1)
    monkeypatch.setattr(helper, "all_reduce", lambda values, **kwargs: values)
    monkeypatch.setattr(helper, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(helper, "compute_device_memory_metrics", lambda: {})
    config = _minimax_h3_config()
    config.condition_model_type = "MiniMaxH3ImageConditionModel"
    config.audio_enabled = False
    meter = helper.EnvironMeter(
        config=config,
        global_batch_size=1,
        empty_cache_steps=0,
        parallel_state=SimpleNamespace(dp_group=None, sp_enabled=False),
    )
    row = {
        "prompt_embeds": torch.zeros(1, 3, 8),
        "text_token_tags": torch.ones(3, dtype=torch.long),
        "clean_latents": torch.zeros(1, 24, 4, 6),
    }
    if with_references:
        row["reference_latents"] = [torch.zeros(1, 24, 2, 4), torch.zeros(1, 24, 6, 4)]
    expected_tokens = 17 if with_references else 9

    meter.add(DiTDataCollator()([row]))
    assert meter.batch_seqlens == [expected_tokens]
    assert meter._model_metadata["h3_text_seqlens"] == [3]
    metrics = meter.step(delta_time=2.0, global_step=1)
    expected_flops, promised = VeomniFlopsCounter(config).estimate_flops(
        [expected_tokens], 2.0, model_metadata={"h3_text_seqlens": [3]}
    )
    assert expected_flops > 0
    assert metrics["mfu"] == pytest.approx(expected_flops / promised, rel=1e-6, abs=0)
    assert metrics["tokens_per_second(M)"] == pytest.approx(expected_tokens / 2e6)
    assert metrics["consumed_chunk_num"] == 1


@pytest.mark.parametrize("video_field", ["clean_latents", "reference_latents"])
def test_minimax_h3_image_meter_skips_video_latents(video_field):
    import torch

    from veomni.utils.flops_meter import get_flops_metadata_callback

    config = _minimax_h3_config()
    config.condition_model_type = "MiniMaxH3ImageConditionModel"
    image = torch.zeros(1, 24, 8, 12)
    video = torch.zeros(1, 24, 3, 8, 12)
    sample = {"prompt_embeds": [torch.zeros(1, 5, 16)], "clean_latents": [image], "reference_latents": [[image]]}
    invalid = dict(sample, **{video_field: [video] if video_field == "clean_latents" else [[video]]})
    assert get_flops_metadata_callback(config)([invalid, sample]) == ([53], {"h3_text_seqlens": [5]})


def test_minimax_h3_meter_accumulates_and_clears_packed_lengths(monkeypatch, mock_device_flops):
    from veomni.utils import helper

    monkeypatch.setattr(helper.dist, "get_world_size", lambda *args, **kwargs: 1)
    monkeypatch.setattr(helper, "all_reduce", lambda values, **kwargs: values)
    monkeypatch.setattr(helper, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(helper, "compute_device_memory_metrics", lambda: {})
    meter = helper.EnvironMeter(
        config=_minimax_h3_config(),
        global_batch_size=3,
        empty_cache_steps=0,
        parallel_state=SimpleNamespace(dp_group=None, sp_enabled=False),
    )
    meter.add({"packed": [_h3_packed(4, 2)]})
    meter.add([{"packed": _h3_packed(2, 1)}, {"packed": _h3_packed(3, 1)}])
    assert meter.batch_seqlens == [4, 2, 3]
    assert meter._model_metadata["h3_text_seqlens"] == [2, 1, 1]
    metrics = meter.step(delta_time=2.0, global_step=1)
    assert metrics["mfu"] > 0
    assert meter.batch_seqlens == [] and meter._model_metadata == {}
    meter.add({"packed": _h3_packed(5, 2)})
    assert meter.batch_seqlens == [5] and meter._model_metadata["h3_text_seqlens"] == [2]
    meter.add({})
    metrics = meter.step(delta_time=2.0, global_step=2)
    assert metrics["mfu"] > 0
    meter.add([{}, {"packed": _h3_packed(4, 2)}])
    assert meter.step(delta_time=2.0, global_step=3)["mfu"] > 0
    meter.add({})
    assert meter.step(delta_time=2.0, global_step=4)["mfu"] == 0


def test_minimax_h3_missing_remote_metadata_keeps_available_flops(monkeypatch, mock_device_flops):
    from veomni.utils import helper

    def fake_all_reduce(values, **kwargs):
        if isinstance(values, tuple):
            assert len(values) == 3
            return values  # The other rank contributes no lengths or FLOPs.
        return values

    monkeypatch.setattr(helper.dist, "get_world_size", lambda *args, **kwargs: 2)
    monkeypatch.setattr(helper, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(helper, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(helper, "compute_device_memory_metrics", lambda: {})
    meter = helper.EnvironMeter(
        config=_minimax_h3_config(),
        global_batch_size=2,
        empty_cache_steps=0,
        parallel_state=SimpleNamespace(dp_group=None, sp_enabled=False),
    )
    meter.add({"packed": _h3_packed(4, 2)})
    metrics = meter.step(delta_time=1.0, global_step=1)
    assert metrics["mfu"] > 0
    assert metrics["training/avg_sample_seq_len"] == 4


@pytest.mark.parametrize("missing_field", ["text_len", "seq_len"])
def test_minimax_h3_missing_length_defers_to_model(monkeypatch, mock_device_flops, missing_field):
    from veomni.models.diffusers.minimax_h3.minimax_h3_core.cfg_conditioning import packed_seq_params
    from veomni.utils import helper

    monkeypatch.setattr(helper.dist, "get_world_size", lambda *args, **kwargs: 1)
    monkeypatch.setattr(helper, "all_reduce", lambda values, **kwargs: values)
    monkeypatch.setattr(helper, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(helper, "compute_device_memory_metrics", lambda: {})
    meter = helper.EnvironMeter(
        config=_minimax_h3_config(),
        global_batch_size=2,
        empty_cache_steps=0,
        parallel_state=SimpleNamespace(dp_group=None, sp_enabled=False),
    )
    malformed = _h3_packed(4, 2)
    del malformed[missing_field]
    meter.add({"packed": [_h3_packed(4, 2), malformed]})
    assert meter.step(delta_time=1.0, global_step=1)["mfu"] == 0
    with pytest.raises(KeyError, match=missing_field):
        packed_seq_params(malformed, "cpu")
    meter.add({"packed": [_h3_packed(4, 2)]})
    assert meter.step(delta_time=1.0, global_step=2)["mfu"] > 0


@pytest.mark.parametrize("defect", ["missing_position", "none_position", "invalid_length", "invalid_item"])
def test_minimax_h3_invalid_packed_skips_mfu(monkeypatch, mock_device_flops, defect):
    from veomni.utils import helper

    monkeypatch.setattr(helper.dist, "get_world_size", lambda *args, **kwargs: 1)
    monkeypatch.setattr(helper, "all_reduce", lambda values, **kwargs: values)
    monkeypatch.setattr(helper, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(helper, "compute_device_memory_metrics", lambda: {})
    meter = helper.EnvironMeter(
        config=_minimax_h3_config(),
        global_batch_size=2,
        empty_cache_steps=0,
        parallel_state=SimpleNamespace(dp_group=None, sp_enabled=False),
    )
    malformed = _h3_packed(4, 2)
    if defect == "missing_position":
        del malformed["img_pos"]
    elif defect == "none_position":
        malformed["img_pos"] = None
    elif defect == "invalid_length":
        malformed["text_len"] = 5
    else:
        malformed = None
    meter.add({"packed": [_h3_packed(4, 2), malformed]})
    assert meter.step(delta_time=1.0, global_step=1)["mfu"] == 0
    meter.add({"packed": [_h3_packed(4, 2)]})
    assert meter.step(delta_time=1.0, global_step=2)["mfu"] > 0


def test_registered_flops_metadata_callback_handles_step(monkeypatch, mock_device_flops):
    from veomni.utils import flops_meter, helper

    def extract_metadata(batch):
        if "text_lengths" not in batch:
            return batch["lengths"], {}
        return batch["lengths"], {"text_lengths": batch["text_lengths"]}

    monkeypatch.setitem(flops_meter.FLOPS_METADATA_CALLBACKS, "ExampleDiT", extract_metadata)
    monkeypatch.setattr(helper.dist, "get_world_size", lambda *args, **kwargs: 1)
    monkeypatch.setattr(helper, "all_reduce", lambda values, **kwargs: values)
    monkeypatch.setattr(helper, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(helper, "compute_device_memory_metrics", lambda: {})
    meter = helper.EnvironMeter(
        config=SimpleNamespace(model_type="ExampleDiT", condition_model_type="ExampleCondition"),
        global_batch_size=1,
        empty_cache_steps=0,
        parallel_state=SimpleNamespace(dp_group=None, sp_enabled=False),
    )
    calls = []

    def estimate(tokens_sum, lengths, delta_time, model_metadata=None):
        text_lengths = None if model_metadata is None else list(model_metadata["text_lengths"])
        calls.append((tokens_sum, list(lengths), delta_time, text_lengths))
        return 0 if text_lengths is None else 100

    meter.estimate_flops.__self__.estimate_func["ExampleDiT"] = estimate
    meter.add({"lengths": [4], "text_lengths": [2]})
    meter.add({"lengths": [6], "text_lengths": [3]})
    assert meter.step(delta_time=1.0, global_step=1)["mfu"] == pytest.approx(0.1)
    assert calls == [(10, [4, 6], 1.0, [2, 3])]
    assert meter._model_metadata == {}
    meter.add({"lengths": [5], "text_lengths": [1]})
    assert meter.step(delta_time=2.0, global_step=2)["mfu"] == pytest.approx(0.1)
    assert calls[-1] == (5, [5], 2.0, [1])
    assert meter._model_metadata == {}
    meter.add({"lengths": []})
    assert meter.step(delta_time=1.0, global_step=3)["mfu"] == 0
    assert calls[-1] == (0, [], 1.0, None)
    assert meter._model_metadata == {}
    meter.add({"lengths": [7], "text_lengths": [4]})
    assert meter.step(delta_time=1.0, global_step=4)["mfu"] == pytest.approx(0.1)
    assert calls[-1] == (7, [7], 1.0, [4])


def test_hf_model_keeps_original_metadata_path(monkeypatch, mock_device_flops):
    import torch

    from veomni.utils import flops_meter, helper

    def extract_metadata(batch):
        pytest.fail("HF models should not use the DiT metadata callback")

    monkeypatch.setitem(flops_meter.FLOPS_METADATA_CALLBACKS, "ExampleHF", extract_metadata)
    monkeypatch.setattr(helper.dist, "get_world_size", lambda *args, **kwargs: 1)
    meter = helper.EnvironMeter(
        config=SimpleNamespace(model_type="ExampleHF"),
        global_batch_size=1,
        empty_cache_steps=0,
        parallel_state=SimpleNamespace(dp_group=None, sp_enabled=False),
    )
    meter.enable_multisource = True
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "labels": torch.tensor([[1, 2, 3, 4]]),
        "attention_mask": torch.tensor([[1, 1, 1, 0]]),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
        "ds_idx": 1,
        "source_name": "example",
    }
    meter.add(batch)
    assert meter.batch_seqlens == [3]
    assert meter._model_metadata == {}
    assert meter._flops_metadata_callback is None
    assert meter.images_seqlens == [4]
    assert len(meter._batch_token_stats) == 1
    assert meter.batch_ds_idx == [1]
    assert "ds_idx" not in batch and "source_name" not in batch


@pytest.mark.parametrize(
    "model_type", ["WanTransformer3DModel", "QwenImageTransformer2DModel", "LTXVideoTransformerModel", "OtherDiT"]
)
def test_unregistered_dit_uses_default_metadata_callback(monkeypatch, mock_device_flops, model_type):
    import torch

    from veomni.utils import flops_meter, helper

    monkeypatch.setattr(helper.dist, "get_world_size", lambda *args, **kwargs: 1)
    meter = helper.EnvironMeter(
        config=SimpleNamespace(model_type=model_type, condition_model_type="DiTCondition"),
        global_batch_size=1,
        empty_cache_steps=0,
        parallel_state=SimpleNamespace(dp_group=None, sp_enabled=False),
    )
    meter.add({"latents": [torch.zeros(1, 4, 8), torch.zeros(2, 4, 3, 8, 8)]})
    meter.add({})
    assert meter.batch_seqlens == [4, 96]
    assert meter._flops_metadata_callback is flops_meter._extract_default_dit_metadata


def test_gb200_device_flops():
    with patch("veomni.utils.count_flops.get_device_name", return_value="NVIDIA GB200"):
        assert get_device_flops() == 2565.0


def test_b300_device_flops():
    with patch("veomni.utils.count_flops.get_device_name", return_value="NVIDIA B300"):
        assert get_device_flops() == 2250.0


def test_gb300_device_flops():
    with patch("veomni.utils.count_flops.get_device_name", return_value="NVIDIA GB300"):
        assert get_device_flops() == 2500.0


@pytest.fixture
def qwen3_5_counter():
    config = _load_toy_config("tests/toy_config/qwen3_5_toy")
    return VeomniFlopsCounter(config)


@pytest.fixture
def qwen3_config():
    return _load_toy_config("tests/toy_config/qwen3_toy")


@pytest.fixture
def qwen3_counter(qwen3_config):
    return VeomniFlopsCounter(qwen3_config)


@pytest.fixture
def gemma3_config():
    return _load_toy_config("tests/toy_config/gemma3_toy")


@pytest.fixture
def qwen3_5_moe_counter():
    config = _load_toy_config("tests/toy_config/qwen3_5_moe_toy")
    return VeomniFlopsCounter(config)


@pytest.fixture
def qwen4_exp_counter():
    config = _load_toy_config("tests/toy_config/qwen4_exp_toy")
    return VeomniFlopsCounter(config)


@pytest.fixture
def gpt_oss_config():
    return _load_toy_config("tests/toy_config/gpt_oss_toy")


@pytest.fixture
def gpt_oss_counter(gpt_oss_config):
    return VeomniFlopsCounter(gpt_oss_config)


@pytest.fixture
def deepseek_v4_config():
    config = _load_toy_config("tests/toy_config/deepseek_v4_toy")
    config.compress_rates = vars(config.compress_rates)
    config.layer_types = [
        "heavily_compressed_attention",
        "heavily_compressed_attention",
        "heavily_compressed_attention",
        "compressed_sparse_attention",
    ]
    return config


@pytest.fixture
def deepseek_v4_counter(deepseek_v4_config):
    return VeomniFlopsCounter(deepseek_v4_config)


# Numerical snapshots use the canonical compact fixtures: H=256, four layers
# (three linear + one full attention), explicit head_dim=256 and vocab=248320.
# The two-layer ViT contributes 5_536_481_280 FLOPs for image lengths [256, 512].
class TestQwen35Flops:
    pytestmark = pytest.mark.usefixtures("mock_device_flops")

    def test_numerical(self, qwen3_5_counter):
        batch_seqlens = [1024, 1024, 1024, 1024]
        flops, _ = qwen3_5_counter.estimate_flops(batch_seqlens, delta_time=1.0)
        # Embedding lookup is not a matmul; only lm_head contributes vocab_size * hidden_size.
        assert flops == pytest.approx(1.729445756928, rel=1e-9)

    def test_numerical_with_vit(self, qwen3_5_counter):
        batch_seqlens = [1024, 1024, 1024, 1024]
        flops, _ = qwen3_5_counter.estimate_flops(batch_seqlens, delta_time=1.0, images_seqlens=[256, 512])
        # Embedding lookup is not a matmul; only lm_head contributes vocab_size * hidden_size.
        assert flops == pytest.approx(1.734982238208, rel=1e-9)


class TestQwen35LoraFlops:
    pytestmark = pytest.mark.usefixtures("mock_device_flops")

    @staticmethod
    def _expected_flops(config, batch_seqlens, delta_time, lora_rank, lora_modules):
        text_config = config.text_config if hasattr(config, "text_config") else config
        tokens_sum = sum(batch_seqlens)
        hidden_size = text_config.hidden_size
        head_dim = getattr(
            text_config,
            "head_dim",
            hidden_size // text_config.num_attention_heads,
        )
        q_size = text_config.num_attention_heads * head_dim
        kv_size = text_config.num_key_value_heads * head_dim
        linear_k_size = text_config.linear_num_key_heads * text_config.linear_key_head_dim
        linear_v_size = text_config.linear_num_value_heads * text_config.linear_value_head_dim
        num_full_layers = sum(layer_type == "full_attention" for layer_type in text_config.layer_types)
        num_linear_layers = sum(layer_type == "linear_attention" for layer_type in text_config.layer_types)

        module_shapes_and_counts = {
            "q_proj": ((hidden_size, 2 * q_size), num_full_layers),
            "k_proj": ((hidden_size, kv_size), num_full_layers),
            "v_proj": ((hidden_size, kv_size), num_full_layers),
            "o_proj": ((q_size, hidden_size), num_full_layers),
            "in_proj_qkv": ((hidden_size, 2 * linear_k_size + linear_v_size), num_linear_layers),
            "in_proj_z": ((hidden_size, linear_v_size), num_linear_layers),
            "in_proj_b": ((hidden_size, text_config.linear_num_value_heads), num_linear_layers),
            "in_proj_a": ((hidden_size, text_config.linear_num_value_heads), num_linear_layers),
            "out_proj": ((linear_v_size, hidden_size), num_linear_layers),
            "gate_proj": ((hidden_size, text_config.intermediate_size), text_config.num_hidden_layers),
            "up_proj": ((hidden_size, text_config.intermediate_size), text_config.num_hidden_layers),
            "down_proj": ((text_config.intermediate_size, hidden_size), text_config.num_hidden_layers),
        }

        full_attn_params = hidden_size * (2 * q_size + 2 * kv_size) + q_size * hidden_size
        gdn_params = hidden_size * (2 * linear_k_size + 3 * linear_v_size + 2 * text_config.linear_num_value_heads)
        gdn_params += text_config.linear_conv_kernel_dim * (2 * linear_k_size + linear_v_size)
        mlp_params = hidden_size * text_config.intermediate_size * 3 * text_config.num_hidden_layers
        lm_head_params = hidden_size * text_config.vocab_size
        base_params = full_attn_params * num_full_layers + gdn_params * num_linear_layers + mlp_params + lm_head_params

        lora_params = 0
        for module_name in lora_modules:
            (in_features, out_features), layer_count = module_shapes_and_counts[module_name]
            lora_params += lora_rank * (in_features + out_features) * layer_count
        linear_flops = (4 * base_params + 6 * lora_params) * tokens_sum

        attention_flops = (
            12
            * sum(seqlen * seqlen for seqlen in batch_seqlens)
            * head_dim
            * text_config.num_attention_heads
            * num_full_layers
        )
        gdn_flops = (
            15
            * text_config.linear_key_head_dim
            * text_config.linear_value_head_dim
            * text_config.linear_num_value_heads
            * tokens_sum
            * num_linear_layers
        )
        return (linear_flops + attention_flops + gdn_flops) / delta_time / 1e12

    def test_dense_hybrid_lora_arithmetic(self, qwen3_5_counter):
        batch_seqlens = [12, 5]
        lora_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_b",
            "in_proj_a",
            "out_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        flops, _ = qwen3_5_counter.estimate_flops(
            batch_seqlens,
            delta_time=2.0,
            lora_config=_lora_config(8, lora_modules),
        )

        expected = self._expected_flops(qwen3_5_counter.config, batch_seqlens, 2.0, 8, lora_modules)
        assert flops == pytest.approx(expected, rel=1e-9)

    def test_vision_flops_follow_input_and_lora_targets(self, qwen3_5_counter):
        batch_seqlens = [12, 5]
        images_seqlens = [16]
        rank = 8

        full_text, _ = qwen3_5_counter.estimate_flops(batch_seqlens, delta_time=2.0)
        full_vl, _ = qwen3_5_counter.estimate_flops(
            batch_seqlens,
            delta_time=2.0,
            images_seqlens=images_seqlens,
        )
        decoder_lora_config = _lora_config(rank, ["q_proj", "in_proj_qkv", "gate_proj"])
        lora_text, _ = qwen3_5_counter.estimate_flops(
            batch_seqlens,
            delta_time=2.0,
            lora_config=decoder_lora_config,
        )
        empty_image_flops, _ = qwen3_5_counter.estimate_flops(
            batch_seqlens,
            delta_time=2.0,
            lora_config=decoder_lora_config,
            images_seqlens=[],
        )
        lora_vl, _ = qwen3_5_counter.estimate_flops(
            batch_seqlens,
            delta_time=2.0,
            lora_config=decoder_lora_config,
            images_seqlens=images_seqlens,
        )

        # No vision tokens skip the ViT; decoder-only targets keep it forward-only.
        assert empty_image_flops == lora_text
        assert lora_vl - lora_text == pytest.approx((full_vl - full_text) / 3, rel=1e-9)

        text_flops, _ = qwen3_5_counter.estimate_flops(
            batch_seqlens,
            delta_time=2.0,
            lora_config=_lora_config(rank, ["qkv"]),
        )
        vl_flops, _ = qwen3_5_counter.estimate_flops(
            batch_seqlens,
            delta_time=2.0,
            lora_config=_lora_config(rank, ["qkv"]),
            images_seqlens=images_seqlens,
        )

        assert vl_flops - text_flops > lora_vl - lora_text

    def test_bias_only_vision_backward_is_not_counted_as_frozen(self, qwen3_5_counter):
        batch_seqlens = [12, 5]
        images_seqlens = [16]
        lora_config = VeOmniLoraConfig(r=8, target_modules=["q_proj"], bias="all")

        full_text, _ = qwen3_5_counter.estimate_flops(batch_seqlens, delta_time=2.0)
        full_vl, _ = qwen3_5_counter.estimate_flops(
            batch_seqlens,
            delta_time=2.0,
            images_seqlens=images_seqlens,
        )
        bias_text, _ = qwen3_5_counter.estimate_flops(
            batch_seqlens,
            delta_time=2.0,
            lora_config=lora_config,
        )
        bias_vl, _ = qwen3_5_counter.estimate_flops(
            batch_seqlens,
            delta_time=2.0,
            lora_config=lora_config,
            images_seqlens=images_seqlens,
        )

        vision_flops = bias_vl - bias_text
        assert vision_flops > (full_vl - full_text) / 3
        assert vision_flops < full_vl - full_text


class TestQwen35MoeFlops:
    pytestmark = pytest.mark.usefixtures("mock_device_flops")

    def test_numerical(self, qwen3_5_moe_counter):
        batch_seqlens = [1024, 1024, 1024, 1024]
        flops, _ = qwen3_5_moe_counter.estimate_flops(batch_seqlens, delta_time=1.0)
        text_config = qwen3_5_moe_counter.config.text_config
        shared_expert_gate_flops = (
            6 * text_config.hidden_size * text_config.num_hidden_layers * sum(batch_seqlens) / 1e12
        )
        # The embedding lookup is excluded. The shared-expert scalar gate is
        # an ordinary trainable linear and follows the FFT factor-six convention.
        assert flops == pytest.approx(1.749175762944 + shared_expert_gate_flops, rel=1e-9)

    def test_numerical_with_vit(self, qwen3_5_moe_counter):
        batch_seqlens = [1024, 1024, 1024, 1024]
        flops, _ = qwen3_5_moe_counter.estimate_flops(batch_seqlens, delta_time=1.0, images_seqlens=[256, 512])
        text_config = qwen3_5_moe_counter.config.text_config
        shared_expert_gate_flops = (
            6 * text_config.hidden_size * text_config.num_hidden_layers * sum(batch_seqlens) / 1e12
        )
        assert flops == pytest.approx(1.754712244224 + shared_expert_gate_flops, rel=1e-9)


class TestQwen4ExpFlops:
    pytestmark = pytest.mark.usefixtures("mock_device_flops")

    def test_numerical(self, qwen4_exp_counter):
        flops, promised_flops = qwen4_exp_counter.estimate_flops([12, 5], delta_time=1.0)

        assert flops == pytest.approx(10_515_264 / 1e12, rel=1e-9)
        assert promised_flops == 1000.0

    @pytest.mark.parametrize("normalized_type", ["qwen_sparse_attention", "indexed_attention"])
    def test_transformers_normalized_layer_types(self, qwen4_exp_counter, normalized_type):
        expected_flops, _ = qwen4_exp_counter.estimate_flops([12, 5], delta_time=1.0)
        config = deepcopy(qwen4_exp_counter.config)
        config.text_config.layer_types = [
            normalized_type if layer_type == "full_attention" else layer_type
            for layer_type in config.text_config.layer_types
        ]

        actual_flops, _ = VeomniFlopsCounter(config).estimate_flops([12, 5], delta_time=1.0)

        assert actual_flops == expected_flops

    def test_qsa_selected_token_budget(self, qwen4_exp_counter):
        counter = qwen4_exp_counter

        assert counter._compute_qsa_attention_score_sum([5], compress_ratio=2, token_budget=4) == 15
        assert counter._compute_qsa_attention_score_sum([8], compress_ratio=2, token_budget=4) == 28

    def test_ple_table_size_is_not_counted(self, qwen4_exp_counter):
        baseline, _ = qwen4_exp_counter.estimate_flops([12, 5], delta_time=1.0)
        qwen4_exp_counter.config.text_config.ngram_vocab_size_base *= 1_000_000
        enlarged_table, _ = qwen4_exp_counter.estimate_flops([12, 5], delta_time=1.0)

        assert enlarged_table == baseline

    def test_vision_flops_follow_input_and_freeze_state(self, qwen4_exp_counter):
        text_only, _ = qwen4_exp_counter.estimate_flops([12, 5], delta_time=2.0)
        full_vlm, _ = qwen4_exp_counter.estimate_flops(
            [12, 5], delta_time=2.0, images_seqlens=[8, 4], freeze_vit=False
        )
        frozen_vlm, _ = qwen4_exp_counter.estimate_flops(
            [12, 5], delta_time=2.0, images_seqlens=[8, 4], freeze_vit=True
        )

        assert text_only < frozen_vlm < full_vlm
        assert frozen_vlm - text_only == pytest.approx((full_vlm - text_only) / 3)


class TestQwen3Flops:
    pytestmark = pytest.mark.usefixtures("mock_device_flops")

    def test_uses_explicit_head_dim_for_projection_shapes(self, qwen3_counter):
        config = qwen3_counter.config
        batch_seqlens = [12, 5]
        tokens_sum = sum(batch_seqlens)
        q_size = config.num_attention_heads * config.head_dim
        kv_size = config.num_key_value_heads * config.head_dim

        mlp_N = config.hidden_size * config.intermediate_size * 3
        attn_linear_N = config.hidden_size * (2 * q_size + 2 * kv_size)
        lm_head_N = config.hidden_size * config.vocab_size
        dense_N = (mlp_N + attn_linear_N) * config.num_hidden_layers + lm_head_N
        expected_flops = 6 * dense_N * tokens_sum
        expected_flops += (
            12
            * sum(seqlen * seqlen for seqlen in batch_seqlens)
            * config.head_dim
            * config.num_attention_heads
            * config.num_hidden_layers
        )

        flops, _ = qwen3_counter.estimate_flops(batch_seqlens, delta_time=1.0)
        assert flops == pytest.approx(expected_flops / 1e12, rel=1e-9)


class TestGemma3Flops:
    pytestmark = pytest.mark.usefixtures("mock_device_flops")

    def test_text_flops_include_full_and_sliding_attention(self, gemma3_config):
        batch_seqlens = [12, 5]
        tokens_sum = sum(batch_seqlens)
        q_size = gemma3_config.num_attention_heads * gemma3_config.head_dim
        kv_size = gemma3_config.num_key_value_heads * gemma3_config.head_dim
        linear_params = (
            gemma3_config.hidden_size * gemma3_config.intermediate_size * 3
            + gemma3_config.hidden_size * (2 * q_size + 2 * kv_size)
        ) * gemma3_config.num_hidden_layers + gemma3_config.hidden_size * gemma3_config.vocab_size
        full_scores = sum(seqlen * seqlen for seqlen in batch_seqlens)
        sliding_scores = VeomniFlopsCounter._compute_sliding_attention_score_sum(
            batch_seqlens, gemma3_config.sliding_window
        )
        expected_flops = 6 * linear_params * tokens_sum
        expected_flops += (
            12 * (full_scores + sliding_scores) * gemma3_config.head_dim * gemma3_config.num_attention_heads
        )

        flops, _ = VeomniFlopsCounter(gemma3_config).estimate_flops(batch_seqlens, delta_time=1.0)

        assert flops == pytest.approx(expected_flops / 1e12, rel=1e-9)

    def test_vlm_dispatch_adds_vision_work_and_scales_with_time(self, gemma3_config):
        config = SimpleNamespace(
            model_type="gemma3",
            text_config=gemma3_config,
            vision_config=SimpleNamespace(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
            ),
            mm_tokens_per_image=4,
        )
        counter = VeomniFlopsCounter(config)

        text_flops, _ = VeomniFlopsCounter(gemma3_config).estimate_flops([12, 5], delta_time=1.0)
        wrapped_text_flops, _ = counter.estimate_flops([12, 5], delta_time=1.0)
        vlm_flops, _ = counter.estimate_flops([12, 5], delta_time=1.0, images_seqlens=[16, 16])
        slower_vlm_flops, _ = counter.estimate_flops([12, 5], delta_time=2.0, images_seqlens=[16, 16])

        vision_linear_params = 2 * (2 * 32 * 64 + 4 * 32**2)
        expected_vision_flops = 6 * vision_linear_params * 32
        expected_vision_flops += 12 * (16**2 + 16**2) * 8 * 4 * 2
        expected_vision_flops += 6 * (2 * 4) * 32 * gemma3_config.hidden_size

        assert wrapped_text_flops == pytest.approx(text_flops)
        assert vlm_flops - text_flops == pytest.approx(expected_vision_flops / 1e12)
        assert slower_vlm_flops == pytest.approx(vlm_flops / 2)


class TestQwen25VLFlops:
    def test_window_size_is_converted_from_pixels_to_tokens(self):
        config = _load_toy_config("tests/toy_config/qwen25vl_toy").vision_config
        images_seqlens = [128]
        counter = VeomniFlopsCounter(_load_toy_config("tests/toy_config/qwen25vl_toy"))

        window_flops = counter._estimate_qwen_vit_flop(images_seqlens, config)

        full_attention_config = deepcopy(config)
        full_attention_config.fullatt_block_indexes = list(range(config.depth))
        full_attention_flops = counter._estimate_qwen_vit_flop(images_seqlens, full_attention_config)

        head_dim = config.hidden_size // config.num_heads
        full_attention_layer_flops = 12 * sum(seqlen**2 for seqlen in images_seqlens) * head_dim * config.num_heads
        merger_window_size = config.window_size // config.spatial_merge_size // config.patch_size
        window_token_size = merger_window_size * config.spatial_merge_size
        window_attention_layer_flops = 12 * sum(images_seqlens) * window_token_size**2 * head_dim * config.num_heads
        window_layer_num = config.depth - len(config.fullatt_block_indexes)

        assert window_token_size == 8
        assert window_layer_num == 1
        assert window_flops == full_attention_flops + window_layer_num * (
            window_attention_layer_flops - full_attention_layer_flops
        )


class TestAllQwenLoraFlops:
    pytestmark = pytest.mark.usefixtures("mock_device_flops")

    def test_supported_qwen_family_dispatch(self, qwen3_5_moe_counter):
        configs = [
            _load_toy_config(f"tests/toy_config/{config_dir}")
            for config_dir in ("qwen2vl_toy", "qwen25vl_toy", "qwen3vl_toy", "qwen3_moe_toy", "qwen3vlmoe_toy")
        ]
        qwen3_next = deepcopy(qwen3_5_moe_counter.config.text_config)
        qwen3_next.model_type = "qwen3_next"
        configs.extend((qwen3_5_moe_counter.config, qwen3_5_moe_counter.config.text_config, qwen3_next))

        routed_moe_types = {"qwen3_moe", "qwen3_vl_moe", "qwen3_next", "qwen3_5_moe", "qwen3_5_moe_text"}
        for config in configs:
            counter = VeomniFlopsCounter(config)
            kwargs = {"images_seqlens": [16]} if hasattr(config, "vision_config") else {}
            modules = list(LORA_MODULES_BY_MODEL_TYPE[config.model_type])
            make_config = _routed_lora_config if config.model_type in routed_moe_types else _lora_config

            full_flops, _ = counter.estimate_flops([12, 5], 1.0, **kwargs)
            rank4, _ = counter.estimate_flops([12, 5], 1.0, lora_config=make_config(4, modules), **kwargs)
            rank8, _ = counter.estimate_flops([12, 5], 1.0, lora_config=make_config(8, modules), **kwargs)

            assert 0 < rank4 < rank8 < full_flops, config.model_type
            if kwargs:
                text_only, _ = counter.estimate_flops([12, 5], 1.0)
                frozen_fft, _ = counter.estimate_flops([12, 5], 1.0, freeze_vit=True, **kwargs)
                frozen_lora, _ = counter.estimate_flops(
                    [12, 5], 1.0, lora_config=make_config(4, modules), freeze_vit=True, **kwargs
                )
                assert frozen_fft - text_only == pytest.approx((full_flops - text_only) / 3), config.model_type
                assert frozen_lora == rank4, config.model_type

    def test_routed_moe_lora_modes_and_topk(self, qwen3_5_moe_counter):
        config = qwen3_5_moe_counter.config
        text_config = config.text_config
        batch_seqlens = [12, 5]

        for mode, adapter_uses in (
            ("independent", 3 * text_config.num_experts_per_tok),
            ("shared", 2 + text_config.num_experts_per_tok),
        ):
            rank4, _ = VeomniFlopsCounter(config).estimate_flops(
                batch_seqlens, 1.0, lora_config=_routed_lora_config(4, moe_mode=mode)
            )
            rank8, _ = VeomniFlopsCounter(config).estimate_flops(
                batch_seqlens, 1.0, lora_config=_routed_lora_config(8, moe_mode=mode)
            )
            params_per_rank = (
                (text_config.hidden_size + text_config.moe_intermediate_size)
                * text_config.num_hidden_layers
                * adapter_uses
            )
            expected_delta = 6 * (8 - 4) * params_per_rank * sum(batch_seqlens) / 1e12
            assert rank8 - rank4 == pytest.approx(expected_delta, rel=1e-9), mode

    def test_shared_and_routed_expert_adapters_are_additive(self, qwen3_5_moe_counter):
        counter = qwen3_5_moe_counter
        batch_seqlens = [12, 5]
        attention_modules = ["q_proj"]
        shared_modules = ["q_proj", "gate_proj", "up_proj", "down_proj"]

        attention, _ = counter.estimate_flops(
            batch_seqlens,
            1.0,
            lora_config=_lora_config(8, attention_modules),
        )
        shared, _ = counter.estimate_flops(
            batch_seqlens,
            1.0,
            lora_config=_lora_config(8, shared_modules),
        )
        routed, _ = counter.estimate_flops(
            batch_seqlens,
            1.0,
            lora_config=_routed_lora_config(8, attention_modules),
        )
        combined, _ = counter.estimate_flops(
            batch_seqlens,
            1.0,
            lora_config=_routed_lora_config(8, shared_modules),
        )

        assert combined - attention == pytest.approx((shared - attention) + (routed - attention), rel=1e-9)


class TestLoraValidationFlops:
    pytestmark = pytest.mark.usefixtures("mock_device_flops")

    def test_lora_validation_and_failure_behavior(self, qwen3_config, gpt_oss_config):
        invalid_cases = [
            (qwen3_config, _lora_config(8, ["q_proj", "q_proj"]), "must not contain duplicates"),
            (qwen3_config, _lora_config(8, ["unknown_proj"]), "Unsupported qwen3"),
            (qwen3_config, _lora_config(8, "q_proj"), "does not support regex-string"),
            (qwen3_config, {"r": 8}, "VeOmniLoraConfig"),
            (qwen3_config, _routed_lora_config(8), "not supported for non-MoE"),
            (
                _load_toy_config("tests/toy_config/qwen3_moe_toy"),
                _lora_config(8, target_parameters=["*.mlp.experts.router_weight"]),
                "fused routed-expert",
            ),
            (gpt_oss_config, _lora_config(8, ["q_proj"]), "supports Qwen model types"),
        ]
        for config, lora_config, error_match in invalid_cases:
            counter = VeomniFlopsCounter(config)
            with patch("veomni.utils.count_flops.logger.warning_rank0") as warning:
                flops, promised_flops = counter.estimate_flops([12, 5], 2.0, lora_config=lora_config)
            assert (flops, promised_flops) == (0, 1000.0), error_match
            assert error_match in warning.call_args.args[1]

        counter = VeomniFlopsCounter(qwen3_config)
        duplicate_warning = _lora_config(8, ["warning_once_unknown_proj"])
        with patch("veomni.utils.count_flops.logger.warning_rank0") as warning:
            counter.estimate_flops([12, 5], 2.0, lora_config=duplicate_warning)
            counter.estimate_flops([12, 5], 2.0, lora_config=duplicate_warning)
        warning.assert_called_once()

        with pytest.raises(TypeError, match="unexpected keyword argument"):
            counter.estimate_flops([12, 5], 2.0, lora_rank=8)

        baseline, _ = counter.estimate_flops([12, 5], 2.0, lora_config=_lora_config(8, ["q_proj"]))
        ignored_fields, _ = counter.estimate_flops(
            [12, 5],
            2.0,
            lora_config=VeOmniLoraConfig(
                r=8,
                lora_alpha=256,
                target_modules=["q_proj"],
                exclude_modules=["q_proj"],
                lora_dropout=0.5,
                bias="all",
                use_rslora=True,
                init_lora_weights=False,
                rank_pattern={".*q_proj": 64},
                alpha_pattern={".*q_proj": 512},
            ),
        )
        assert ignored_fields == baseline

        def fail_estimation(*args, **kwargs):
            raise RuntimeError("estimator failure")

        counter.estimate_func["qwen3"] = fail_estimation
        with pytest.raises(RuntimeError, match="estimator failure"):
            counter.estimate_flops([12, 5], 2.0, lora_config=_lora_config(8, ["q_proj"]))


class TestGptOssFlops:
    pytestmark = pytest.mark.usefixtures("mock_device_flops")

    def test_numerical(self, gpt_oss_counter):
        batch_seqlens = [12, 5]
        flops, promised_flops = gpt_oss_counter.estimate_flops(batch_seqlens, delta_time=1.0)
        assert flops == pytest.approx(0.000328366848, rel=1e-9)
        assert promised_flops == 1000.0

    def test_sliding_attention_reduces_quadratic_flops(self, gpt_oss_config):
        batch_seqlens = [12, 5]
        mixed_counter = VeomniFlopsCounter(gpt_oss_config)
        mixed_flops, _ = mixed_counter.estimate_flops(batch_seqlens, delta_time=1.0)

        full_config = deepcopy(gpt_oss_config)
        full_config.layer_types = ["full_attention"] * full_config.num_hidden_layers
        full_counter = VeomniFlopsCounter(full_config)
        full_flops, _ = full_counter.estimate_flops(batch_seqlens, delta_time=1.0)

        assert full_flops > mixed_flops


class TestDeepseekV4Flops:
    pytestmark = pytest.mark.usefixtures("mock_device_flops")

    def test_numerical(self, deepseek_v4_counter):
        flops, promised_flops = deepseek_v4_counter.estimate_flops([12, 5], delta_time=1.0)

        assert flops == pytest.approx(0.000264658944, rel=1e-9)
        assert promised_flops == 1000.0

    def test_csa_topk_caps_main_attention_but_not_indexer(self, deepseek_v4_config):
        batch_seqlens = [256]
        baseline_flops, _ = VeomniFlopsCounter(deepseek_v4_config).estimate_flops(batch_seqlens, delta_time=1.0)

        smaller_topk_config = deepcopy(deepseek_v4_config)
        smaller_topk_config.index_topk = 4
        smaller_topk_flops, _ = VeomniFlopsCounter(smaller_topk_config).estimate_flops(batch_seqlens, delta_time=1.0)

        assert smaller_topk_flops < baseline_flops

    def test_shared_experts_scale_moe_flops(self, deepseek_v4_config):
        batch_seqlens = [64]
        baseline_flops, _ = VeomniFlopsCounter(deepseek_v4_config).estimate_flops(batch_seqlens, delta_time=1.0)

        more_shared_config = deepcopy(deepseek_v4_config)
        more_shared_config.n_shared_experts = deepseek_v4_config.n_shared_experts + 1
        more_shared_flops, _ = VeomniFlopsCounter(more_shared_config).estimate_flops(batch_seqlens, delta_time=1.0)

        assert more_shared_flops > baseline_flops

    def test_hca_compression_rate_reduces_attention_flops(self, deepseek_v4_config):
        batch_seqlens = [256]
        baseline_flops, _ = VeomniFlopsCounter(deepseek_v4_config).estimate_flops(batch_seqlens, delta_time=1.0)

        compressed_config = deepcopy(deepseek_v4_config)
        compressed_config.compress_rates["heavily_compressed_attention"] = 64
        compressed_flops, _ = VeomniFlopsCounter(compressed_config).estimate_flops(batch_seqlens, delta_time=1.0)

        assert compressed_flops < baseline_flops


class TestDevicePeakFlopsTableAndHelpers:
    @pytest.mark.parametrize(
        ("device_name", "expected_tflops"),
        [
            # Substring collision pairs: specific SKUs must match before shorter prefixes
            ("NVIDIA H200", 989.0),
            ("NVIDIA H200 SXM", 989.0),
            ("NVIDIA H20", 148.0),
            ("NVIDIA H20-3e", 148.0),
            ("NVIDIA L40S", 362.0),
            ("NVIDIA L40", 181.05),
            ("NVIDIA GB200", 2565.0),
            ("NVIDIA B200", 2382.0),
            ("NVIDIA GB300", 2500.0),
            ("NVIDIA B300", 2250.0),
            ("Ascend910C", 750.0),
            ("Ascend 910C", 750.0),
            ("Ascend910B2", 354.0),
            # Other supported accelerators across vendors
            ("NVIDIA H100 80GB HBM3", 989.0),
            ("NVIDIA H800", 989.0),
            ("NVIDIA A100-SXM4-80GB", 312.0),
            ("NVIDIA A800-SXM4-80GB", 312.0),
            ("NVIDIA L20", 119.5),
            ("NVIDIA GeForce RTX 5090", 209.5),
            ("NVIDIA GeForce RTX 4090", 165.2),
            ("NVIDIA GeForce RTX 3070 Ti", 21.75),
            ("AMD Instinct MI355X", 2500.0),
            ("AMD Instinct MI350X", 2300.0),
            ("AMD Instinct MI325X", 1307.4),
            ("AMD Instinct MI300X", 1307.4),
            ("AMD Instinct MI300A", 980.6),
            ("AMD Instinct MI250X", 362.1),
            ("AMD Instinct MI250", 362.1),
            ("Cambricon MLU590", 314.0),
        ],
    )
    def test_hardware_peak_flops_lookup(self, monkeypatch, device_name, expected_tflops):
        monkeypatch.delenv("VEOMNI_DEVICE_PEAK_TFLOPS", raising=False)
        with patch("veomni.utils.count_flops.get_device_name", return_value=device_name):
            assert is_device_flops_known() is True
            assert get_device_flops() == pytest.approx(expected_tflops)

    def test_unknown_or_cpu_device_falls_back_cleanly(self, monkeypatch):
        monkeypatch.delenv("VEOMNI_DEVICE_PEAK_TFLOPS", raising=False)
        with patch("veomni.utils.count_flops.get_device_name", return_value="Generic Unknown Accelerator"):
            assert is_device_flops_known() is False
            assert get_device_flops() == float("inf")

        with patch("veomni.utils.count_flops.get_device_name", side_effect=AttributeError("no get_device_name")):
            assert is_device_flops_known() is False
            assert get_device_flops() == float("inf")

    def test_env_override_takes_precedence_and_validates(self, monkeypatch):
        monkeypatch.setenv("VEOMNI_DEVICE_PEAK_TFLOPS", "456.5")
        with patch("veomni.utils.count_flops.get_device_name", return_value="Generic Unknown Accelerator"):
            assert is_device_flops_known() is True
            assert get_device_flops("T") == pytest.approx(456.5)
            assert get_device_flops("G") == pytest.approx(456500.0)

        # Invalid or non-positive values are ignored and fall back to hardware table.
        for bad_val in ("0", "-100", "invalid"):
            monkeypatch.setenv("VEOMNI_DEVICE_PEAK_TFLOPS", bad_val)
            with patch("veomni.utils.count_flops.get_device_name", return_value="NVIDIA H200"):
                assert is_device_flops_known() is True
                assert get_device_flops() == pytest.approx(989.0)

    def test_has_flops_estimator(self):
        for model_type in ("qwen3", "qwen3_5_moe", "deepseek_v4", "MiniMaxH3DiTModel"):
            assert model_type in FLOPS_FUNCTION_MAP
            assert has_flops_estimator(SimpleNamespace(model_type=model_type)) is True

        assert has_flops_estimator(SimpleNamespace(model_type="unregistered_model_type")) is False
        assert has_flops_estimator(SimpleNamespace()) is False
        assert has_flops_estimator(None) is False
