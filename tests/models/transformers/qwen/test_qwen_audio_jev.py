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

"""Qwen-Audio-3.1-Jev-Tiny registry, parity, loss and collate-hook tests.

Compares a tiny model against a test-local reference assembled from upstream
Transformers modules (``Qwen3_5TextModel``, ``Qwen3DecoderLayer``,
``Qwen3RMSNorm``) and the upstream supervised decision-loss math.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config as HFQwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer as HFQwen3DecoderLayer
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm as HFQwen3RMSNorm
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding as HFQwen3RotaryEmbedding
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel as HFQwen3_5TextModel

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import eager_ops_config
from tests.models.tiny_configs import (
    tiny_qwen_audio_jev_audio_config as _tiny_audio_config,
)
from tests.models.tiny_configs import (
    tiny_qwen_audio_jev_config as _tiny_config,
)
from tests.tools.gdn_reference import pin_hf_gdn_module_globals
from veomni.data.data_collator import MainCollator
from veomni.models.transformers.qwen_audio_jev.modeling_qwen_audio_jev import (
    AUDIO_INPUT_INDEX,
    IGNORE_INDEX,
    QwenAudioJevForAudioDecision,
    build_jev_metadata,
    collate_audio_jev_metadata,
    qwen_audio_jev_decision_loss,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _pin_hf_gdn(monkeypatch) -> None:
    import transformers.models.qwen3_5.modeling_qwen3_5 as hf_modeling

    pin_hf_gdn_module_globals(hf_modeling, monkeypatch)


def _build_ours(config):
    config._set_ops_implementation(eager_ops_config())
    return QwenAudioJevForAudioDecision(config)


# ---------------------------------------------------------------------------
# Test-local upstream reference (Transformers modules + official loss math)
# ---------------------------------------------------------------------------


class _ReferenceConv1d(nn.Module):
    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.conv = nn.Conv1d(input_size, output_size, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _ReferenceAudioEncoder(nn.Module):
    def __init__(self, audio_config: dict):
        super().__init__()
        size = audio_config["encoder_dim"]
        self.conv1 = _ReferenceConv1d(audio_config["input_size"], audio_config["conv_dim"])
        self.conv2 = _ReferenceConv1d(audio_config["conv_dim"], size)
        self.block_size = audio_config["block_causal_size"]
        encoder_config = HFQwen3Config(
            hidden_size=size,
            intermediate_size=audio_config["intermediate_size"],
            num_hidden_layers=audio_config["num_blocks"],
            num_attention_heads=audio_config["attention_heads"],
            num_key_value_heads=audio_config["kv_heads"],
            head_dim=audio_config["head_dim"],
            rms_norm_eps=audio_config["rms_norm_eps"],
            hidden_act="silu",
            attention_bias=False,
            attention_dropout=0.0,
            max_position_embeddings=audio_config["window_size"],
            rope_parameters={"rope_type": "default", "rope_theta": audio_config["rope_theta"]},
            use_cache=False,
            tie_word_embeddings=False,
            layer_types=["full_attention"] * audio_config["num_blocks"],
        )
        encoder_config._attn_implementation = "sdpa"
        self.rotary_emb = HFQwen3RotaryEmbedding(encoder_config)
        self.layers = nn.ModuleList(
            [HFQwen3DecoderLayer(encoder_config, index) for index in range(encoder_config.num_hidden_layers)]
        )
        self.norm = HFQwen3RMSNorm(size, eps=encoder_config.rms_norm_eps)

    def forward(self, speech: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.gelu(self.conv1(speech.transpose(1, 2)))
        x = F.gelu(self.conv2(x)).transpose(1, 2)
        lengths = ((lengths + 1) // 2 + 1) // 2
        valid = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        positions = torch.arange(x.shape[1], device=x.device)
        blocks = positions // self.block_size
        attention_mask = valid[:, None, None, :] & (blocks[None, :] <= blocks[:, None])
        position_embeddings = self.rotary_emb(x, positions[None, :])
        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask, position_embeddings=position_embeddings)
        return self.norm(x).masked_fill(~valid[..., None], 0), lengths


class _ReferenceAdaptor(nn.Module):
    def __init__(self, audio_config: dict, hidden_size: int):
        super().__init__()
        self.k = audio_config["adaptor_downsample_rate"]
        self.linear1 = nn.Linear(audio_config["encoder_dim"] * self.k, audio_config["adaptor_ffn_dim"])
        self.linear2 = nn.Linear(audio_config["adaptor_ffn_dim"], hidden_size)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, time, size = x.shape
        chunks = (time + self.k - 1) // self.k
        x = F.pad(x, (0, 0, 0, chunks * self.k - time)).reshape(batch, chunks, size * self.k)
        return self.linear2(F.relu(self.linear1(x))), (lengths + self.k - 1) // self.k


class _ReferenceHeads(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.choice = nn.Linear(config.hidden_size, config.max_choice_options)
        self.noul = nn.Linear(config.hidden_size, config.max_score_levels)
        self.score = nn.Linear(config.hidden_size, config.max_score_levels)


class _ReferenceJev(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.language_model = HFQwen3_5TextModel(config.text_config)
        self.audio_encoder = _ReferenceAudioEncoder(config.audio_config)
        self.audio_adaptor = _ReferenceAdaptor(config.audio_config, config.hidden_size)
        self.jev_decision_head = _ReferenceHeads(config)
        # noul has a single logit, matching the released checkpoint.
        self.jev_decision_head.noul = nn.Linear(config.hidden_size, 1)

    def encode_audio(self, speech_features, window_size: int, frames_per_token: int):
        outputs = []
        for features in speech_features:
            pieces = []
            for start in range(0, features.shape[0], window_size):
                chunk = features[start : start + window_size][None]
                lengths = torch.tensor([chunk.shape[1]])
                encoded, out_lengths = self.audio_encoder(chunk, lengths)
                adapted, _ = self.audio_adaptor(encoded, out_lengths)
                pieces.append(adapted[0])
            outputs.append(torch.cat(pieces, dim=0))
        return outputs

    def forward(self, input_ids, speech_features, feature_beg, feature_len, decision_positions):
        embeds = self.get_input_embeddings()(input_ids.clamp(min=0)).masked_fill(
            (input_ids == AUDIO_INPUT_INDEX)[..., None], 0
        )
        audio = self.config.audio_config
        acoustic = self.encode_audio(
            speech_features,
            window_size=audio["window_size"],
            frames_per_token=4 * audio["adaptor_downsample_rate"],
        )
        for value, begin, count in zip(acoustic, feature_beg, feature_len, strict=True):
            embeds[0, begin : begin + count] = value
        hidden = self.language_model(inputs_embeds=embeds, use_cache=False).last_hidden_state
        state = hidden[0, decision_positions]
        heads = self.jev_decision_head
        return state, heads.choice(state), heads.noul(state).squeeze(-1), heads.score(state)

    def get_input_embeddings(self):
        return self.language_model.embed_tokens


def _reference_choice_loss(logits: torch.Tensor, counts: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    losses = []
    for row in range(logits.shape[0]):
        losses.append(F.cross_entropy(logits[row : row + 1, : int(counts[row])].float(), labels[row : row + 1]))
    return torch.stack(losses).mean()


def _reference_noul_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits.flatten().float(), targets.float())


def _reference_score_loss(logits: torch.Tensor, counts: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    losses = []
    for row in range(logits.shape[0]):
        width = int(counts[row])
        value = targets[row].float()
        lower = value.floor()
        fraction = value - lower
        distribution = torch.zeros(width, dtype=torch.float32)
        distribution[int(lower.item())] += 1.0 - fraction
        distribution[int(value.ceil().item())] += fraction
        losses.append(-(distribution * F.log_softmax(logits[row, :width].float(), -1)).sum())
    return torch.stack(losses).mean()


def _sample_inputs(frames: int, sequence_length: int, audio_offset: int = 4):
    mel = torch.randn(frames, 8)
    text = torch.randint(3, 120, (sequence_length,))
    count = sum((min(64, frames - start) + 7) // 8 for start in range(0, frames, 64))
    input_ids = torch.cat(
        (
            text[:audio_offset],
            torch.full((count,), AUDIO_INPUT_INDEX, dtype=torch.long),
            text[audio_offset : sequence_length - count],
        )
    )
    return {"input_ids": input_ids[None], "speech": [mel]}


def _jev_row(
    audio_frames: int,
    sequence_length: int,
    offset: int,
    *,
    choice_label: int = IGNORE_INDEX,
    choice_count: int = 0,
    noul: float = float(IGNORE_INDEX),
    score: float = float(IGNORE_INDEX),
    score_count: int = 0,
    window_size: int = 64,
) -> dict:
    mel = torch.randn(audio_frames, 8)
    input_ids = torch.randint(3, 120, (sequence_length,), dtype=torch.long)
    token_count = sum(
        (min(window_size, audio_frames - start) + 7) // 8 for start in range(0, audio_frames, window_size)
    )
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


def _collate_batch() -> dict:
    return {
        "input_ids": torch.tensor([[1, 2, AUDIO_INPUT_INDEX, AUDIO_INPUT_INDEX, 5, AUDIO_INPUT_INDEX, 7]]),
        "audio_features": torch.cat([torch.randn(8, 8), torch.randn(4, 8)], dim=0),
        "audio_feature_lengths": torch.tensor([8, 4]),
        "audio_spans": torch.tensor([[2, 2], [1, 1]]),
        "audio_num_attachments": torch.tensor([1, 1]),
        "audio_sample_length": torch.tensor([4, 3]),
        "choice_labels": torch.tensor([IGNORE_INDEX, IGNORE_INDEX]),
        "choice_counts": torch.tensor([0, 0]),
        "score_labels": torch.tensor([IGNORE_INDEX, IGNORE_INDEX], dtype=torch.float32),
        "score_counts": torch.tensor([0, 0]),
    }


_NO_SP_PAD = {"pixel_values": 0, "pixel_values_videos": 0}


# ---------------------------------------------------------------------------
# Registry and configuration
# ---------------------------------------------------------------------------


def test_qwen_audio_jev_registry_and_config_roundtrip(tmp_path):
    from veomni.models import build_config, get_model_class

    config = _tiny_config(layer_types=["full_attention"])
    config._set_ops_implementation(None)
    config.save_pretrained(tmp_path)
    reloaded = build_config(str(tmp_path))
    assert type(reloaded).__name__ == "QwenAudioJevConfig"
    assert reloaded.variant == "tiny"
    assert reloaded.audio_config["encoder_dim"] == 16
    assert get_model_class(reloaded) is QwenAudioJevForAudioDecision


@pytest.mark.parametrize(
    ("overrides", "error", "match"),
    [
        ({"variant": "base"}, NotImplementedError, "tiny variant"),
        ({"audio_config": _tiny_audio_config(adaptor_num_layers=1)}, NotImplementedError, "adaptor_num_layers"),
        (
            {"audio_config": _tiny_audio_config(adaptor_downsample_rate=4, window_size=72)},
            ValueError,
            "window_size",
        ),
        ({"max_choice_options": 1}, ValueError, "decision-head dimensions"),
    ],
    ids=["base-variant", "adaptor-layers", "window-size", "head-width"],
)
def test_qwen_audio_jev_config_rejects_unsupported_layouts(overrides, error, match):
    from veomni.models.transformers.qwen_audio_jev.configuration_qwen_audio_jev import QwenAudioJevConfig

    with pytest.raises(error, match=match):
        QwenAudioJevConfig(**overrides)


def test_qwen_audio_jev_audio_encoder_falls_back_to_sdpa_for_flash_attention():
    from veomni.models.transformers.qwen_audio_jev.configuration_qwen_audio_jev import QwenAudioJevConfig

    config = QwenAudioJevConfig(
        audio_config=_tiny_audio_config(),
        attn_implementation="flash_attention_2",
    )
    audio_config = config.build_audio_encoder_config()
    assert audio_config.ops_config.attn_implementation == "sdpa"
    assert config.text_config.ops_config.attn_implementation == "veomni_flash_attention_2"


# ---------------------------------------------------------------------------
# Model parity against the Transformers reference
# ---------------------------------------------------------------------------


def test_qwen_audio_jev_matches_reference_single_request(monkeypatch):
    torch.manual_seed(0)
    _pin_hf_gdn(monkeypatch)
    config = _tiny_config(layer_types=["linear_attention", "full_attention"])
    ours = _build_ours(config)
    reference = _ReferenceJev(config)
    reference.load_state_dict(ours.state_dict(), strict=True)
    ours.train()
    reference.train()

    inputs = _sample_inputs(frames=16, sequence_length=24)
    feature_beg = [4]
    feature_len = [2]
    decision_position = 23
    ours_out = ours(
        input_ids=inputs["input_ids"],
        speech=inputs["speech"],
        feature_beg=feature_beg,
        fake_token_len=feature_len,
        decision_position=decision_position,
    )
    ref_state, ref_choice, ref_noul, ref_score = reference(
        inputs["input_ids"], inputs["speech"], feature_beg, feature_len, [decision_position]
    )
    torch.testing.assert_close(ours_out.decision_state, ref_state, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ours_out.choice_logits, ref_choice, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ours_out.noul_logits, ref_noul, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ours_out.score_logits, ref_score, atol=1e-5, rtol=1e-5)

    # Explicit-input fallback and collator metadata produce identical logits.
    metadata = build_jev_metadata(
        inputs["speech"],
        feature_beg,
        feature_len,
        [decision_position],
        window_size=config.audio_config["window_size"],
        frames_per_token=8,
    )
    with torch.no_grad():
        metadata_out = ours(input_ids=inputs["input_ids"], multimodal_metadata=metadata)
    torch.testing.assert_close(metadata_out.choice_logits, ours_out.choice_logits, atol=0, rtol=0)

    # Loss and gradients match the upstream supervised objective.
    choice_label = torch.tensor([2])
    choice_counts = torch.tensor([4])
    noul_target = torch.tensor([0.75])
    # 2.999 is not representable in BF16 (it rounds to 3.0), so this checks that the
    # Score interpolation sees the original FP32 target.
    score_target = torch.tensor([2.999])
    score_counts = torch.tensor([4])
    ours_losses, aux_metrics = qwen_audio_jev_decision_loss(
        ours_out.choice_logits,
        ours_out.noul_logits,
        ours_out.score_logits,
        choice_labels=choice_label,
        choice_counts=choice_counts,
        noul_labels=noul_target,
        score_labels=score_target,
        score_counts=score_counts,
    )
    ref_losses = {
        "choice_loss": _reference_choice_loss(ref_choice, choice_counts, choice_label),
        "noul_loss": _reference_noul_loss(ref_noul, noul_target),
        "score_loss": _reference_score_loss(ref_score, score_counts, score_target),
    }
    for key, ref_loss in ref_losses.items():
        torch.testing.assert_close(aux_metrics[key], ref_loss, atol=1e-6, rtol=1e-6)
    ref_total = sum(ref_losses.values())
    torch.testing.assert_close(ours_losses["jev_loss"], ref_total, atol=1e-6, rtol=1e-6)
    ours_losses["jev_loss"].backward()
    ref_total.backward()
    for name, parameter in ours.named_parameters():
        ref_parameter = dict(reference.named_parameters())[name]
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, ref_parameter.grad, atol=1e-5, rtol=1e-4, msg=name)


def test_qwen_audio_jev_matches_reference_with_two_audio_attachments(monkeypatch):
    torch.manual_seed(1)
    _pin_hf_gdn(monkeypatch)
    config = _tiny_config(layer_types=["full_attention"], audio_config={"window_size": 32})
    ours = _build_ours(config).eval()
    reference = _ReferenceJev(config).eval()
    reference.load_state_dict(ours.state_dict(), strict=True)

    speech = [torch.randn(16, 8), torch.randn(8, 8)]
    spans = [(3, 2), (9, 1)]
    input_ids = torch.randint(3, 120, (1, 20))
    for begin, count in spans:
        input_ids[0, begin : begin + count] = AUDIO_INPUT_INDEX
    feature_beg = [begin for begin, _ in spans]
    feature_len = [count for _, count in spans]
    with torch.no_grad():
        ours_out = ours(
            input_ids=input_ids,
            speech=speech,
            feature_beg=feature_beg,
            fake_token_len=feature_len,
            decision_positions=[19],
        )
        ref_state, ref_choice, *_ = reference(input_ids, speech, feature_beg, feature_len, [19])
    torch.testing.assert_close(ours_out.decision_state, ref_state, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ours_out.choice_logits, ref_choice, atol=1e-5, rtol=1e-5)


def test_qwen_audio_jev_audio_encoder_padded_batch_matches_separate():
    torch.manual_seed(2)
    config = _tiny_config(layer_types=["full_attention"])
    ours = _build_ours(config).eval()
    encoder, adaptor = ours.audio_encoder, ours.audio_adaptor
    frame_lengths = [16, 8, 6, 5]
    features = [torch.randn(length, 8) for length in frame_lengths]
    max_frames = max(frame_lengths)
    padded = torch.zeros(len(features), max_frames, 8)
    for index, item in enumerate(features):
        padded[index, : item.shape[0]] = item
    lengths = torch.tensor(frame_lengths)
    weights = torch.randn(len(features), (max_frames + 7) // 8, config.hidden_size)
    with torch.no_grad():
        encoded, encoded_lengths = encoder(padded, lengths)
        adapted, out_lengths = adaptor(encoded, encoded_lengths)
        assert out_lengths.tolist() == [2, 1, 1, 1]
        separate_outputs = []
        for index, item in enumerate(features):
            item_encoded, item_lengths = encoder(item[None], torch.tensor([item.shape[0]]))
            item_adapted, item_out_lengths = adaptor(item_encoded, item_lengths)
            separate_outputs.append(item_adapted[0])
            torch.testing.assert_close(adapted[index, : out_lengths[index]], item_adapted[0], atol=1e-6, rtol=1e-6)
        assert [out.shape[0] for out in separate_outputs] == [2, 1, 1, 1]
    # Gradients of the valid outputs also match the per-attachment runs.
    padded_input = padded.detach().clone().requires_grad_(True)
    encoded, encoded_lengths = encoder(padded_input, lengths)
    adapted, out_lengths = adaptor(encoded, encoded_lengths)
    batch_loss = sum(
        (adapted[index, : out_lengths[index]] * weights[index, : out_lengths[index]]).sum()
        for index in range(len(features))
    )
    batch_loss.backward()
    audio_params = [
        (name, parameter)
        for name, parameter in ours.named_parameters()
        if name.startswith(("audio_encoder.", "audio_adaptor."))
    ]
    batch_grads = {name: parameter.grad.clone() for name, parameter in audio_params}
    ours.zero_grad(set_to_none=True)
    separate_loss = 0
    for index, item in enumerate(features):
        item_input = item.detach().clone().requires_grad_(True)
        item_encoded, item_lengths = encoder(item_input[None], torch.tensor([item.shape[0]]))
        item_adapted, item_out_lengths = adaptor(item_encoded, item_lengths)
        separate_loss = separate_loss + (item_adapted[0] * weights[index, : item_out_lengths[0]]).sum()
    separate_loss.backward()
    for name, parameter in audio_params:
        torch.testing.assert_close(parameter.grad, batch_grads[name], atol=1e-5, rtol=1e-4, msg=name)


def test_qwen_audio_jev_packed_batch_matches_separate_and_reference_losses(monkeypatch):
    torch.manual_seed(3)
    _pin_hf_gdn(monkeypatch)
    monkeypatch.setattr(
        "veomni.data.data_collator.get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=False, sp_size=1, sp_rank=0, cp_enabled=False, ulysses_enabled=False),
    )
    config = _tiny_config(layer_types=["full_attention"], audio_config={"window_size": 32})
    ours = _build_ours(config)
    reference = _ReferenceJev(config)
    reference.load_state_dict(ours.state_dict(), strict=True)
    ours.train()
    reference.train()
    collator = MainCollator(
        data_collate_info=ours.get_extra_collate_infos(),
        metadata_collate_func=ours.get_metadata_collate_func(),
    )

    samples = [
        _jev_row(16, 20, 4, choice_label=2, choice_count=4, window_size=32),
        _jev_row(8, 18, 3, choice_label=0, choice_count=4, window_size=32),
        _jev_row(16, 22, 5, noul=0.75, window_size=32),
        _jev_row(8, 16, 2, score=1.25, score_count=4, window_size=32),
    ]
    batch = collator(samples)
    metadata = batch["multimodal_metadata"]
    assert metadata["decision_positions"] == [19, 37, 59, 75]
    assert metadata["feature_beg"] == [4, 20 + 3, 38 + 5, 60 + 2]
    assert metadata["feature_len"] == [2, 1, 2, 1]
    assert metadata["speech_features"].shape == (4, 16, 8)
    assert metadata["speech_lengths"].tolist() == [16, 8, 16, 8]

    out = ours(**batch)
    assert set(out.loss) == {"jev_loss"}
    assert set(out.aux_metrics) == {"choice_loss", "noul_loss", "score_loss"}
    assert batch["jev_labels"].tolist() == [0, 0, 0, 0]
    assert out.choice_logits.shape == (4, config.max_choice_options)
    assert out.noul_logits.shape == (4,)
    assert out.score_logits.shape == (4, config.max_score_levels)
    assert out.noul_logits[2].requires_grad

    # Reference losses per sample (2 choice, 1 noul, 1 score -> equal weight per question).
    ref_losses = []
    ref_audio = []
    for sample in samples:
        lengths = sample["audio_feature_lengths"].tolist()
        frames = sample["audio_features"].split(lengths, dim=0)
        state, choice_logits, noul_logits, score_logits = reference(
            sample["input_ids"][None],
            frames,
            [int(sample["audio_spans"][0, 0])],
            [int(sample["audio_spans"][0, 1])],
            [int(sample["input_ids"].numel() - 1)],
        )
        ref_audio.append(state)
        if sample["choice_labels"].item() != IGNORE_INDEX:
            ref_losses.append(_reference_choice_loss(choice_logits, sample["choice_counts"], sample["choice_labels"]))
        elif sample["noul_labels"].item() != IGNORE_INDEX:
            ref_losses.append(_reference_noul_loss(noul_logits, sample["noul_labels"]))
        else:
            ref_losses.append(_reference_score_loss(score_logits, sample["score_counts"], sample["score_labels"]))

    torch.testing.assert_close(out.decision_state, torch.cat(ref_audio, dim=0), atol=1e-5, rtol=1e-5)
    ref_total = torch.stack(ref_losses).mean()
    torch.testing.assert_close(out.loss["jev_loss"], ref_total, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        out.aux_metrics["choice_loss"], torch.stack(ref_losses[:2]).mean(), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(out.aux_metrics["noul_loss"], ref_losses[2], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out.aux_metrics["score_loss"], ref_losses[3], atol=1e-5, rtol=1e-5)

    out.loss["jev_loss"].backward()
    ref_total.backward()
    ours_params = dict(ours.named_parameters())
    for name, ref_parameter in reference.named_parameters():
        assert ours_params[name].grad is not None, name
        torch.testing.assert_close(ours_params[name].grad, ref_parameter.grad, atol=1e-4, rtol=1e-3, msg=name)


@pytest.mark.parametrize("pass_inactive_heads", [False, True], ids=["none", "ignore-index"])
def test_qwen_audio_jev_decision_loss_masks_inactive_heads(pass_inactive_heads):
    torch.manual_seed(5)
    choice_logits = torch.randn(3, 8, requires_grad=True)
    noul_logits = torch.randn(3, requires_grad=True)
    score_logits = torch.randn(3, 4, requires_grad=True)
    kwargs = {
        "choice_labels": torch.tensor([1, 0, IGNORE_INDEX]),
        "choice_counts": torch.tensor([3, 5, 0]),
    }
    if pass_inactive_heads:
        kwargs.update(
            noul_labels=torch.tensor([float(IGNORE_INDEX)] * 3, dtype=torch.float32),
            score_labels=torch.tensor([float(IGNORE_INDEX)] * 3, dtype=torch.float32),
            score_counts=torch.zeros(3, dtype=torch.long),
        )
    losses, aux_metrics = qwen_audio_jev_decision_loss(choice_logits, noul_logits, score_logits, **kwargs)
    expected = (
        F.cross_entropy(choice_logits[0:1, :3].float(), kwargs["choice_labels"][0:1])
        + F.cross_entropy(choice_logits[1:2, :5].float(), kwargs["choice_labels"][1:2])
    ) / 2
    torch.testing.assert_close(losses["jev_loss"], expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(aux_metrics["choice_loss"], expected, atol=1e-6, rtol=1e-6)
    assert aux_metrics["noul_loss"].item() == 0.0
    assert aux_metrics["score_loss"].item() == 0.0
    losses["jev_loss"].backward()
    assert torch.isfinite(choice_logits.grad).all()
    assert torch.equal(noul_logits.grad, torch.zeros_like(noul_logits))
    assert torch.equal(score_logits.grad, torch.zeros_like(score_logits))
    # Choice gradients only reach the first-count logits of active rows.
    assert torch.equal(choice_logits.grad[0, 3:], torch.zeros(5))
    assert torch.equal(choice_logits.grad[1, 5:], torch.zeros(3))
    assert torch.equal(choice_logits.grad[2], torch.zeros(8))
    with pytest.raises(ValueError, match="cast_forward_inputs: false"):
        qwen_audio_jev_decision_loss(
            choice_logits[:1].detach(),
            noul_logits[:1].detach(),
            score_logits[:1].detach(),
            score_labels=torch.tensor([1.5], dtype=torch.bfloat16),
            score_counts=torch.tensor([4]),
        )


# ---------------------------------------------------------------------------
# Collate hook
# ---------------------------------------------------------------------------


def test_build_jev_metadata_splits_windows_and_pads_chunks():
    features = [torch.arange(20 * 8, dtype=torch.float32).reshape(20, 8)]
    metadata = build_jev_metadata(
        features,
        feature_beg=[5],
        feature_len=[3],
        decision_positions=[17],
        window_size=8,
        frames_per_token=8,
    )
    # 20 frames -> windows [8, 8, 4] -> tokens [1, 1, 1] = 3 tokens.
    assert metadata["chunk_token_counts"] == [1, 1, 1]
    assert metadata["attachment_chunk_counts"] == [3]
    assert metadata["speech_features"].shape == (3, 8, 8)
    assert metadata["speech_lengths"].tolist() == [8, 8, 4]
    assert torch.equal(metadata["speech_features"][2, :4], features[0][16:20])
    assert torch.equal(metadata["speech_features"][2, 4:], torch.zeros(4, 8))
    assert metadata["decision_positions"] == [17]
    with pytest.raises(ValueError, match="placeholder span"):
        build_jev_metadata(features, [5], [9], [17], window_size=8, frames_per_token=8)


def test_collate_audio_jev_metadata_validates_and_removes_raw_fields():
    batch = _collate_batch()
    collate_audio_jev_metadata(batch, _NO_SP_PAD, window_size=64, frames_per_token=4)
    assert "audio_features" not in batch and "audio_spans" not in batch
    metadata = batch["multimodal_metadata"]
    assert metadata["decision_positions"] == [3, 6]
    assert metadata["feature_beg"] == [2, 5]
    assert metadata["feature_len"] == [2, 1]
    assert metadata["speech_lengths"].tolist() == [8, 4]

    # A pad_to_length tail is allowed; decision positions stay at real sample ends.
    padded_batch = _collate_batch()
    padded_batch["input_ids"] = torch.cat([padded_batch["input_ids"], torch.zeros(1, 3, dtype=torch.long)], dim=-1)
    collate_audio_jev_metadata(padded_batch, _NO_SP_PAD, window_size=64, frames_per_token=4)
    padded_metadata = padded_batch["multimodal_metadata"]
    assert padded_metadata["decision_positions"] == [3, 6]
    assert padded_metadata["feature_beg"] == [2, 5]


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("sp_pad", "sequence-parallel"),
        ("placeholder", "placeholder"),
        ("choice_width", "Choice questions need 2-8 options"),
        ("score_width", "Score questions need 2-4 levels"),
    ],
)
def test_collate_audio_jev_metadata_rejects_invalid_inputs(case, match):
    batch = _collate_batch()
    sp_pad = _NO_SP_PAD
    if case == "sp_pad":
        sp_pad = {"pixel_values": 1, "pixel_values_videos": 0}
    elif case == "placeholder":
        batch["input_ids"][0, 3] = 9
    elif case == "choice_width":
        batch["choice_labels"][0] = 1
        batch["choice_counts"][0] = 9
    else:
        batch["score_labels"][0] = 1.0
        batch["score_counts"][0] = 5
    with pytest.raises(ValueError, match=match):
        collate_audio_jev_metadata(
            batch,
            sp_pad,
            window_size=64,
            frames_per_token=4,
            max_choice_options=8,
            max_score_levels=4,
        )


def test_qwen_audio_jev_eager_linear_attention_collator_and_packed_requests(monkeypatch):
    torch.manual_seed(10)
    monkeypatch.setattr(
        "veomni.data.data_collator.get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=False, sp_size=1, sp_rank=0, cp_enabled=False, ulysses_enabled=False),
    )
    config = _tiny_config(layer_types=["linear_attention", "full_attention"], audio_config={"window_size": 32})
    model = _build_ours(config).eval()
    collator = MainCollator(
        data_collate_info=model.get_extra_collate_infos(),
        metadata_collate_func=model.get_metadata_collate_func(),
    )
    first = _jev_row(16, 20, 4, choice_label=1, choice_count=4, window_size=32)
    with torch.no_grad():
        collated = model(**collator([first]))
        unpacked = model(
            input_ids=first["input_ids"][None],
            speech=[first["audio_features"]],
            feature_beg=[4],
            fake_token_len=[2],
            decision_position=19,
            choice_labels=first["choice_labels"],
            choice_counts=first["choice_counts"],
        )
    torch.testing.assert_close(collated.decision_state, unpacked.decision_state, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(collated.choice_logits, unpacked.choice_logits, atol=1e-5, rtol=1e-5)

    zero_tail_batch = collator([first])
    zero_tail_batch["tail_padding_length"] = torch.tensor(0, dtype=torch.int32)
    with torch.no_grad():
        zero_tail = model(**zero_tail_batch)
    torch.testing.assert_close(zero_tail.decision_state, unpacked.decision_state, atol=1e-5, rtol=1e-5)

    # One real sample plus a padding-only tail segment stays supported for eager ops.
    padded_collator = MainCollator(
        data_collate_info=model.get_extra_collate_infos(),
        metadata_collate_func=model.get_metadata_collate_func(),
        pad_to_length=32,
    )
    padded_batch = padded_collator([first])
    assert padded_batch["cu_seq_lens_q"].tolist() == [0, 20, 32]
    assert int(padded_batch["tail_padding_length"]) == 12
    assert padded_batch["multimodal_metadata"]["has_tail_padding"] is True
    with torch.no_grad():
        padded = model(**padded_batch)
    torch.testing.assert_close(padded.decision_state, unpacked.decision_state, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(padded.choice_logits, unpacked.choice_logits, atol=1e-5, rtol=1e-5)

    # Eager GatedDeltaNet cannot consume multiple real packed segments.
    with pytest.raises(ValueError, match="varlen-capable GatedDeltaNet"):
        model(**collator([first, _jev_row(8, 16, 3, noul=0.5, window_size=32)]))


def test_qwen_audio_jev_packed_fallback_requires_boundaries_and_matches_separate():
    torch.manual_seed(11)
    config = _tiny_config(layer_types=["full_attention"], audio_config={"window_size": 32})
    model = _build_ours(config).eval()
    first = _jev_row(16, 20, 4, choice_label=1, choice_count=4, window_size=32)
    second = _jev_row(8, 16, 3, noul=0.5, window_size=32)
    first_len = first["input_ids"].numel()
    total_len = first_len + second["input_ids"].numel()
    packed_ids = torch.cat([first["input_ids"], second["input_ids"]])[None]
    speech = [first["audio_features"], second["audio_features"]]
    feature_beg = [4, first_len + 3]
    feature_len = [2, 1]
    decision_positions = [first_len - 1, total_len - 1]
    boundaries = {
        "cu_seq_lens_q": torch.tensor([0, first_len, total_len], dtype=torch.int32),
        "cu_seq_lens_k": torch.tensor([0, first_len, total_len], dtype=torch.int32),
        "max_length_q": first_len,
        "max_length_k": first_len,
    }
    with pytest.raises(ValueError, match="Packed qwen_audio_jev requests need explicit cu_seq_lens_q"):
        model(
            input_ids=packed_ids,
            speech=speech,
            feature_beg=feature_beg,
            fake_token_len=feature_len,
            decision_positions=decision_positions,
        )
    with torch.no_grad():
        packed = model(
            input_ids=packed_ids,
            speech=speech,
            feature_beg=feature_beg,
            fake_token_len=feature_len,
            decision_positions=decision_positions,
            **boundaries,
        )
        separate = [
            model(
                input_ids=row["input_ids"][None],
                speech=[row["audio_features"]],
                feature_beg=[begin],
                fake_token_len=[count],
                decision_position=int(row["input_ids"].numel() - 1),
            )
            for row, begin, count in ((first, 4, 2), (second, 3, 1))
        ]
    torch.testing.assert_close(
        packed.decision_state,
        torch.cat([out.decision_state for out in separate], dim=0),
        atol=1e-5,
        rtol=1e-5,
    )


def test_qwen_audio_jev_init_weights_initializes_qwen3_5_modules():
    from veomni.distributed.torch_parallelize import _reset_hf_initialized_flag, to_empty_preserving_spec_info

    torch.manual_seed(6)
    config = _tiny_config(layer_types=["linear_attention", "full_attention"])
    config._set_ops_implementation(eager_ops_config())
    model = QwenAudioJevForAudioDecision(config)
    language_model = model.language_model
    gdn = language_model.layers[0].linear_attn
    norm = language_model.layers[0].input_layernorm

    with torch.no_grad():
        gdn.dt_bias.zero_()
        gdn.A_log.fill_(99.0)
        norm.weight.fill_(1.0)
    to_empty_preserving_spec_info(model, "cpu")
    _reset_hf_initialized_flag(model)
    model.init_weights()

    assert torch.equal(gdn.dt_bias, torch.ones_like(gdn.dt_bias))
    assert bool((gdn.A_log >= torch.log(torch.tensor(0.01))).all())
    assert bool((gdn.A_log <= torch.log(torch.tensor(16.0))).all())
    assert torch.equal(norm.weight, torch.zeros_like(norm.weight))
    full_norm = language_model.layers[1].input_layernorm
    assert torch.equal(full_norm.weight, torch.zeros_like(full_norm.weight))


def test_qwen_audio_jev_save_and_reload_roundtrip(tmp_path, monkeypatch):
    torch.manual_seed(4)
    _pin_hf_gdn(monkeypatch)
    config = _tiny_config(layer_types=["full_attention"])
    ours = _build_ours(config).eval()
    ours.save_pretrained(tmp_path)
    reloaded = QwenAudioJevForAudioDecision.from_pretrained(tmp_path, attn_implementation="eager").eval()
    inputs = _sample_inputs(frames=16, sequence_length=24)
    with torch.no_grad():
        first = ours(
            input_ids=inputs["input_ids"],
            speech=inputs["speech"],
            feature_beg=[4],
            fake_token_len=[2],
            decision_position=23,
        )
        second = reloaded(
            input_ids=inputs["input_ids"],
            speech=inputs["speech"],
            feature_beg=[4],
            fake_token_len=[2],
            decision_position=23,
        )
    torch.testing.assert_close(first.choice_logits, second.choice_logits, atol=0, rtol=0)
    torch.testing.assert_close(first.noul_logits, second.noul_logits, atol=0, rtol=0)
    torch.testing.assert_close(first.score_logits, second.score_logits, atol=0, rtol=0)
