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

"""Accelerator coverage for Qwen-Audio-3.1-Jev-Tiny on the configured backend ops.

CPU parity lives in ``test_qwen_audio_jev.py``; these cases build the tiny model
on the accelerator with the host-default kernel selection (only attention pinned
to portable SDPA) so the real linear-attention backends run on both the packed
collator path and the unpacked single-request fallback.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.tiny_configs import tiny_qwen_audio_jev_config as _tiny_config
from veomni.data.data_collator import MainCollator
from veomni.models.auto import build_foundation_model
from veomni.models.transformers.qwen_audio_jev.modeling_qwen_audio_jev import (
    AUDIO_INPUT_INDEX,
    IGNORE_INDEX,
)
from veomni.utils.device import empty_cache, get_device_type


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))


def _build_model(ops_overrides: dict | None = None):
    config = _tiny_config(layer_types=["linear_attention", "full_attention"], audio_config={"window_size": 64})
    config._set_ops_implementation({"attn_implementation": "sdpa", **(ops_overrides or {})})
    device = f"{get_device_type()}:0"
    model = build_foundation_model(
        config_path=config,
        weights_path=None,
        torch_dtype="float32",
        init_device=get_device_type(),
        ops_implementation=config.ops_config,
    )
    return model.to(device), device


def _to_device(batch: dict, device: str) -> dict:
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        elif isinstance(value, dict):
            moved[key] = {
                inner: inner_value.to(device) if isinstance(inner_value, torch.Tensor) else inner_value
                for inner, inner_value in value.items()
            }
        else:
            moved[key] = value
    return moved


def _row(
    task: str,
    audio_frames: int,
    sequence_length: int,
    offset: int,
    choice_label: int = IGNORE_INDEX,
    choice_count: int = 0,
    noul: float = float(IGNORE_INDEX),
    score: float = float(IGNORE_INDEX),
    score_count: int = 0,
) -> dict:
    mel = torch.randn(audio_frames, 8)
    input_ids = torch.randint(3, 120, (sequence_length,), dtype=torch.long)
    token_count = (audio_frames + 7) // 8
    input_ids[offset : offset + token_count] = AUDIO_INPUT_INDEX
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones(sequence_length, dtype=torch.long),
        "position_ids": torch.arange(sequence_length, dtype=torch.long),
        "labels": torch.full((sequence_length,), IGNORE_INDEX, dtype=torch.long),
        "jev_labels": torch.tensor([0], dtype=torch.long),
        "choice_labels": torch.tensor([choice_label], dtype=torch.long),
        "choice_counts": torch.tensor([choice_count], dtype=torch.long),
        "noul_labels": torch.tensor([noul], dtype=torch.float32),
        "score_labels": torch.tensor([score], dtype=torch.float32),
        "score_counts": torch.tensor([score_count], dtype=torch.long),
        "audio_features": mel,
        "audio_feature_lengths": torch.tensor([audio_frames], dtype=torch.long),
        "audio_spans": torch.tensor([[offset, token_count]], dtype=torch.long),
        "audio_num_attachments": torch.tensor([1], dtype=torch.long),
        "audio_sample_length": torch.tensor([sequence_length], dtype=torch.long),
    }


def test_qwen_audio_jev_accelerator_packed_and_unpacked_forward_backward(monkeypatch):
    torch.manual_seed(7)
    monkeypatch.setattr(
        "veomni.data.data_collator.get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=False, sp_size=1, sp_rank=0, cp_enabled=False, ulysses_enabled=False),
    )
    model, device = _build_model()
    model.train()
    collator = MainCollator(
        data_collate_info=model.get_extra_collate_infos(),
        metadata_collate_func=model.get_metadata_collate_func(),
    )
    first = _row("choice", 16, 20, 4, choice_label=2, choice_count=4)
    second = _row("noul", 8, 16, 3, noul=0.25)
    batch = _to_device(collator([first, second]), device)
    output = model(**batch)
    assert set(output.loss) == {"jev_loss"}
    assert torch.isfinite(output.loss["jev_loss"])
    output.loss["jev_loss"].backward()
    for name in (
        "audio_encoder.conv1.conv.weight",
        "audio_encoder.layers.0.self_attn.q_proj.weight",
        "audio_adaptor.linear1.weight",
        "language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "language_model.layers.1.self_attn.q_proj.weight",
        "jev_decision_head.choice.weight",
    ):
        parameter = dict(model.named_parameters())[name]
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    packed_state = output.decision_state[0].detach().clone()
    model.zero_grad(set_to_none=True)

    # Same sample through the unpacked single-request fallback (varlen quartet set internally).
    fallback = model(
        input_ids=first["input_ids"][None].to(device),
        speech=[first["audio_features"].to(device)],
        feature_beg=[4],
        fake_token_len=[2],
        decision_position=19,
        choice_labels=first["choice_labels"].to(device),
        choice_counts=first["choice_counts"].to(device),
    )
    torch.testing.assert_close(fallback.decision_state[0], packed_state, atol=2e-3, rtol=2e-3)
    assert torch.isfinite(fallback.loss["jev_loss"])
    fallback.loss["jev_loss"].backward()
    gate = dict(model.named_parameters())["language_model.layers.0.linear_attn.in_proj_qkv.weight"]
    assert gate.grad is not None and torch.isfinite(gate.grad).all()
    del model, batch, output, fallback
    empty_cache()


def test_qwen_audio_jev_accelerator_mixed_linear_attention_fallback(monkeypatch):
    torch.manual_seed(8)
    model, device = _build_model({"chunk_gated_delta_rule_implementation": "eager"})
    gdn = model.language_model.layers[0].linear_attn
    assert gdn.veomni_chunk_gated_delta_rule.impl == "eager"
    if gdn.veomni_causal_conv1d.impl == "eager":
        pytest.skip("host default causal-conv backend is eager; mixed selection needs a kernel conv backend")
    model.train()
    sample = _row("choice", 16, 20, 4, choice_label=1, choice_count=4)
    output = model(
        input_ids=sample["input_ids"][None].to(device),
        speech=[sample["audio_features"].to(device)],
        feature_beg=[4],
        fake_token_len=[2],
        decision_position=19,
        choice_labels=sample["choice_labels"].to(device),
        choice_counts=sample["choice_counts"].to(device),
    )
    assert torch.isfinite(output.loss["jev_loss"])
    output.loss["jev_loss"].backward()
    parameter = dict(model.named_parameters())["language_model.layers.0.linear_attn.in_proj_qkv.weight"]
    assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    del model, output
    empty_cache()
