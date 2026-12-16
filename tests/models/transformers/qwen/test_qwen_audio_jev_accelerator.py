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


def _unpacked_forward(model, sample: dict, device: str):
    offset = int(sample["audio_spans"][0, 0])
    count = int(sample["audio_spans"][0, 1])
    return model(
        input_ids=sample["input_ids"][None].to(device),
        speech=[sample["audio_features"].to(device)],
        feature_beg=[offset],
        fake_token_len=[count],
        decision_position=int(sample["input_ids"].numel() - 1),
        choice_labels=sample["choice_labels"].to(device),
        choice_counts=sample["choice_counts"].to(device),
        noul_labels=sample["noul_labels"].to(device),
        score_labels=sample["score_labels"].to(device),
        score_counts=sample["score_counts"].to(device),
    )


def _grads(model) -> dict[str, torch.Tensor]:
    return {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters()}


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
    packed_out = model(**batch)
    assert set(packed_out.loss) == {"jev_loss"}
    assert torch.isfinite(packed_out.loss["jev_loss"])
    packed_out.loss["jev_loss"].backward()
    packed_grads = _grads(model)
    for name in (
        "audio_encoder.conv1.conv.weight",
        "audio_encoder.layers.0.self_attn.q_proj.weight",
        "audio_adaptor.linear1.weight",
        "language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "language_model.layers.1.self_attn.q_proj.weight",
        "jev_decision_head.choice.weight",
    ):
        assert name in packed_grads, name
        assert torch.isfinite(packed_grads[name]).all(), name
    model.zero_grad(set_to_none=True)

    # Unpacked single-request fallback (varlen quartet set internally) for both samples.
    unpacked_first = _unpacked_forward(model, first, device)
    unpacked_second = _unpacked_forward(model, second, device)
    unpacked_loss = (unpacked_first.loss["jev_loss"] + unpacked_second.loss["jev_loss"]) / 2
    torch.testing.assert_close(unpacked_loss, packed_out.loss["jev_loss"], atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(unpacked_first.decision_state, packed_out.decision_state[0:1], atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(unpacked_second.decision_state, packed_out.decision_state[1:2], atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(unpacked_first.choice_logits, packed_out.choice_logits[0:1], atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(unpacked_second.noul_logits, packed_out.noul_logits[1:2], atol=2e-3, rtol=2e-3)
    unpacked_loss.backward()
    unpacked_grads = _grads(model)
    assert set(unpacked_grads) == set(packed_grads)
    for name, packed_grad in packed_grads.items():
        torch.testing.assert_close(unpacked_grads[name], packed_grad, atol=2e-3, rtol=2e-2, msg=name)
    del model, batch, packed_out, unpacked_first, unpacked_second
    empty_cache()


def test_qwen_audio_jev_accelerator_mixed_linear_attention_fallback(monkeypatch):
    torch.manual_seed(8)
    mixed, device = _build_model({"chunk_gated_delta_rule_implementation": "eager"})
    gdn = mixed.language_model.layers[0].linear_attn
    assert gdn.veomni_chunk_gated_delta_rule.impl == "eager"
    if gdn.veomni_causal_conv1d.impl == "eager":
        pytest.skip("host default causal-conv backend is eager; mixed selection needs a kernel conv backend")
    reference, _ = _build_model()
    reference.load_state_dict(mixed.state_dict())
    mixed.train()
    reference.train()

    torch.manual_seed(9)
    sample = _row("choice", 16, 20, 4, choice_label=1, choice_count=4)
    mixed.zero_grad(set_to_none=True)
    reference.zero_grad(set_to_none=True)
    mixed_out = _unpacked_forward(mixed, sample, device)
    reference_out = _unpacked_forward(reference, sample, device)
    torch.testing.assert_close(mixed_out.decision_state, reference_out.decision_state, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(mixed_out.choice_logits, reference_out.choice_logits, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(mixed_out.loss["jev_loss"], reference_out.loss["jev_loss"], atol=2e-3, rtol=2e-3)
    mixed_out.loss["jev_loss"].backward()
    reference_out.loss["jev_loss"].backward()
    mixed_grads = _grads(mixed)
    reference_grads = _grads(reference)
    assert set(mixed_grads) == set(reference_grads)
    for name, reference_grad in reference_grads.items():
        assert torch.isfinite(mixed_grads[name]).all(), name
        torch.testing.assert_close(mixed_grads[name], reference_grad, atol=2e-3, rtol=2e-2, msg=name)
    del mixed, reference, mixed_out, reference_out
    empty_cache()
