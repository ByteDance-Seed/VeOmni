from types import SimpleNamespace

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools.training_utils import make_eager_ops_config, unbuilt_runtime
from veomni.models import build_foundation_model
from veomni.models.model_runtime import VeOmniModelRuntime
from veomni.trainer import vlm_trainer
from veomni.trainer.vlm_trainer import (
    VeOmniVLMArguments,
    VLMMDataArguments,
    VLMMModelArguments,
    VLMModelRuntime,
    _get_vlm_visual_module,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


_FREEZE_VIT_VLM_CASES = [
    pytest.param("./tests/toy_config/qwen2vl_toy/config.json", id="qwen2_vl"),
    pytest.param("./tests/toy_config/qwen3_5_toy/config.json", id="qwen3_5"),
    pytest.param("./tests/toy_config/qwen3_5_moe_toy/config.json", id="qwen3_5_moe"),
    pytest.param("./tests/toy_config/qwen25vl_toy/config.json", id="qwen2_5_vl"),
    pytest.param("./tests/toy_config/qwen3vl_toy/config.json", id="qwen3_vl"),
    pytest.param("./tests/toy_config/qwen3vlmoe_toy/config.json", id="qwen3_vl_moe"),
    pytest.param("./tests/toy_config/qwen4_exp_toy/config.json", id="qwen4_exp"),
    pytest.param("./tests/toy_config/minimax_m3_vl_toy/config.json", id="minimax_m3_vl"),
    pytest.param("./tests/toy_config/glm5_next_toy/config.json", id="glm5_next"),
]


class _Gemma3VLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.vision_tower = torch.nn.Linear(4, 4)
        self.model.language_model = torch.nn.Linear(4, 4)


def test_get_vlm_visual_module_finds_gemma3_vision_tower():
    model = _Gemma3VLM()

    assert _get_vlm_visual_module(model) is model.model.vision_tower


def test_freeze_vit_freezes_gemma3_vision_tower(monkeypatch):
    model = _Gemma3VLM()
    runtime = unbuilt_runtime(
        SimpleNamespace(lora_config=None),
        cls=VLMModelRuntime,
        train=SimpleNamespace(freeze_vit=True, freeze_audio_tower=False),
    )
    monkeypatch.setattr(vlm_trainer, "pretty_print_trainable_parameters", lambda _model: None)
    monkeypatch.setattr(vlm_trainer.helper, "print_device_mem_info", lambda _message: None)
    runtime.model = model
    runtime.model_config = SimpleNamespace(model_type="gemma3")

    runtime._freeze_model_module()

    assert all(not param.requires_grad for param in model.model.vision_tower.parameters())
    assert all(param.requires_grad for param in model.model.language_model.parameters())


def test_optimizer_uses_vit_lr_for_gemma3_vision_tower(monkeypatch):
    model = _Gemma3VLM()
    runtime = unbuilt_runtime(
        SimpleNamespace(optimizer=SimpleNamespace(lr=2e-4)),
        cls=VLMModelRuntime,
        train=SimpleNamespace(vit_lr=3e-5),
    )
    captured = {}

    def fake_build_optimizer(_runtime, param_groups=None):
        captured["param_groups"] = param_groups

    monkeypatch.setattr(VeOmniModelRuntime, "_build_optimizer", fake_build_optimizer)
    runtime.model = model
    runtime.model_config = SimpleNamespace(model_type="gemma3")

    runtime._build_optimizer()

    vision_param_ids = {id(param) for param in model.model.vision_tower.parameters()}
    vit_group, other_group = captured["param_groups"]
    assert vit_group["lr"] == runtime.train_args.vit_lr
    assert {id(param) for param in vit_group["params"]} == vision_param_ids
    assert not vision_param_ids.intersection(id(param) for param in other_group["params"])


@pytest.mark.parametrize("mm_configs, expected_key", [(None, "dialog"), ({"text_keys": "messages"}, "messages")])
def test_vlm_data_transform_receives_data_options(monkeypatch, mm_configs, expected_key):
    args = SimpleNamespace(data=SimpleNamespace(max_seq_len=16384, text_keys="dialog", mm_configs=mm_configs))
    processor = object()
    tokenizer = object()
    model = SimpleNamespace(
        model_config=SimpleNamespace(model_type="gemma3"),
        processor=processor,
        tokenizer=tokenizer,
        chat_template=object(),
        unwrapped_module=SimpleNamespace(get_position_id_func=lambda: object()),
    )
    trainer = object.__new__(vlm_trainer.VLMTrainer)
    trainer.base = SimpleNamespace(args=args, model=model)
    captured = {}

    def fake_build_data_transform(model_type, **kwargs):
        captured["model_type"] = model_type
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(vlm_trainer, "build_data_transform", fake_build_data_transform)

    trainer._build_data_transform()

    assert captured["model_type"] == "gemma3"
    assert captured["max_seq_len"] == 16384
    assert captured["text_keys"] == expected_key
    assert captured["processor"] is processor
    assert captured["tokenizer"] is tokenizer


def test_vlm_data_transform_derives_qwen_audio_jev_audio_geometry(monkeypatch):
    args = SimpleNamespace(data=SimpleNamespace(max_seq_len=512, text_keys="dialog", mm_configs={}))
    model = SimpleNamespace(
        model_config=SimpleNamespace(
            model_type="qwen_audio_jev",
            audio_config={"window_size": 32, "adaptor_downsample_rate": 2},
        ),
        processor=object(),
        tokenizer=object(),
        chat_template=object(),
        unwrapped_module=SimpleNamespace(get_position_id_func=lambda: object()),
    )
    trainer = object.__new__(vlm_trainer.VLMTrainer)
    trainer.base = SimpleNamespace(args=args, model=model)
    captured = {}

    def fake_build_data_transform(model_type, **kwargs):
        captured["model_type"] = model_type
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(vlm_trainer, "build_data_transform", fake_build_data_transform)

    trainer._build_data_transform()

    assert captured["window_size"] == 32
    assert captured["frames_per_token"] == 8
    args.data.mm_configs = {"window_size": 32, "frames_per_token": 16}
    with pytest.raises(ValueError, match="frames_per_token"):
        trainer._build_data_transform()


@pytest.mark.parametrize("freeze_vit", [False, True])
@pytest.mark.parametrize("config_path", _FREEZE_VIT_VLM_CASES)
def test_freeze_vit_on_vlm_model(config_path, freeze_vit):
    # This test only constructs the model on `meta` and verifies freeze
    # behaviour — it never runs forward. Use an all-eager ops config so the
    # build works everywhere: it pins every per-op field (including the
    # Qwen3.5 GatedDeltaNet trio that has no FLA backend on NPU and the
    # GPU-only liger/triton defaults that fail NPU validation). Eager paths
    # that raise only at forward time are fine because this test never
    # forwards.
    ops_implementation = make_eager_ops_config()
    model = build_foundation_model(
        config_path=config_path,
        weights_path=None,
        torch_dtype="float32",
        init_device="meta",
        ops_implementation=ops_implementation,
    )
    visual = _get_vlm_visual_module(model)
    assert visual is not None

    args = VeOmniVLMArguments(
        model=VLMMModelArguments(config_path=config_path, ops_implementation=ops_implementation),
        data=VLMMDataArguments(train_path="dummy"),
    )
    args.train.freeze_vit = freeze_vit
    runtime = unbuilt_runtime(args.model, cls=VLMModelRuntime, train=args.train)
    runtime.model = model
    runtime.model_config = model.config

    runtime._freeze_model_module()

    assert all(param.requires_grad is not freeze_vit for param in visual.parameters())
