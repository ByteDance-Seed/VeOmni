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

"""Accelerator mixed-backend coverage for Qwen-Audio-3.1-Jev-Tiny.

The CPU suite exercises eager linear attention through the collator. This test
keeps the one accelerator-only contract: a host kernel causal convolution paired
with an eager delta rule must still accept the collator's single-segment batch
(and match the kernel reference plus the unpacked fallback).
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
    model = build_foundation_model(
        config_path=config,
        weights_path=None,
        torch_dtype="float32",
        init_device=get_device_type(),
        ops_implementation=config.ops_config,
    )
    return model.to(f"{get_device_type()}:0"), f"{get_device_type()}:0"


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


def _row() -> dict:
    audio_frames, sequence_length, offset = 16, 20, 4
    input_ids = torch.randint(3, 120, (sequence_length,), dtype=torch.long)
    input_ids[offset : offset + 2] = AUDIO_INPUT_INDEX
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones(sequence_length, dtype=torch.long),
        "position_ids": torch.arange(sequence_length, dtype=torch.long),
        "labels": torch.full((sequence_length,), IGNORE_INDEX, dtype=torch.long),
        "jev_labels": torch.tensor([0], dtype=torch.long),
        "choice_labels": torch.tensor([1], dtype=torch.long),
        "choice_counts": torch.tensor([4], dtype=torch.long),
        "noul_labels": torch.tensor([float(IGNORE_INDEX)], dtype=torch.float32),
        "score_labels": torch.tensor([float(IGNORE_INDEX)], dtype=torch.float32),
        "score_counts": torch.tensor([0], dtype=torch.long),
        "audio_features": torch.randn(audio_frames, 8),
        "audio_feature_lengths": torch.tensor([audio_frames], dtype=torch.long),
        "audio_spans": torch.tensor([[offset, 2]], dtype=torch.long),
        "audio_num_attachments": torch.tensor([1], dtype=torch.long),
        "audio_sample_length": torch.tensor([sequence_length], dtype=torch.long),
    }


def _grads(model) -> dict[str, torch.Tensor]:
    return {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters()}


@pytest.mark.skipif(get_device_type() == "cpu", reason="requires accelerator")
def test_qwen_audio_jev_accelerator_mixed_linear_attention_collated_and_unpacked(monkeypatch):
    torch.manual_seed(8)
    mixed, device = _build_model({"chunk_gated_delta_rule_implementation": "eager"})
    gdn = mixed.language_model.layers[0].linear_attn
    assert gdn.veomni_chunk_gated_delta_rule.impl == "eager"
    if gdn.veomni_causal_conv1d.impl == "eager":
        pytest.skip("host default causal-conv backend is eager; mixed selection needs a kernel conv backend")
    reference, _ = _build_model()
    reference.load_state_dict(mixed.state_dict())
    monkeypatch.setattr(
        "veomni.data.data_collator.get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=False, sp_size=1, sp_rank=0, cp_enabled=False, ulysses_enabled=False),
    )
    sample = _row()
    collator = MainCollator(
        data_collate_info=mixed.get_extra_collate_infos(),
        metadata_collate_func=mixed.get_metadata_collate_func(),
    )
    batch = _to_device(collator([sample]), device)
    mixed.train()
    reference.train()
    mixed.zero_grad(set_to_none=True)
    reference.zero_grad(set_to_none=True)
    mixed_out = mixed(**batch)
    reference_out = reference(**batch)
    assert torch.isfinite(mixed_out.loss["jev_loss"])
    torch.testing.assert_close(mixed_out.decision_state, reference_out.decision_state, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(mixed_out.choice_logits, reference_out.choice_logits, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(mixed_out.loss["jev_loss"], reference_out.loss["jev_loss"], atol=2e-3, rtol=2e-3)
    mixed_out.loss["jev_loss"].backward()
    reference_out.loss["jev_loss"].backward()
    mixed_grads, reference_grads = _grads(mixed), _grads(reference)
    assert set(mixed_grads) == set(reference_grads)
    for name, reference_grad in reference_grads.items():
        assert torch.isfinite(mixed_grads[name]).all(), name
        torch.testing.assert_close(mixed_grads[name], reference_grad, atol=2e-3, rtol=2e-2, msg=name)

    packed_state = mixed_out.decision_state.detach().clone()
    packed_choice = mixed_out.choice_logits.detach().clone()
    mixed.eval()
    with torch.no_grad():
        unpacked = mixed(
            input_ids=sample["input_ids"][None].to(device),
            speech=[sample["audio_features"].to(device)],
            feature_beg=[4],
            fake_token_len=[2],
            decision_position=19,
        )
    torch.testing.assert_close(unpacked.decision_state, packed_state, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(unpacked.choice_logits, packed_choice, atol=2e-3, rtol=2e-3)
    del mixed, reference, batch, mixed_out, reference_out, unpacked
    empty_cache()
