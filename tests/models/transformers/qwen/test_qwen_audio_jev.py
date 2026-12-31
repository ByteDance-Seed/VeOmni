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

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import eager_ops_config
from tests.models.tiny_configs import tiny_qwen_audio_jev_config as _tiny_config
from tests.models.transformers.qwen._qwen_audio_jev_reference import RefJev, reference_losses
from tests.tools.gdn_reference import pin_hf_gdn_module_globals
from veomni.data.data_collator import MainCollator
from veomni.models.transformers.qwen_audio_jev.modeling_qwen_audio_jev import (
    AUDIO_INPUT_INDEX,
    IGNORE_INDEX,
    QwenAudioJevForAudioDecision,
    qwen_audio_jev_decision_loss,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _build(config):
    config._set_ops_implementation(eager_ops_config())
    return QwenAudioJevForAudioDecision(config)


def _pin_hf_gdn(monkeypatch) -> None:
    import transformers.models.qwen3_5.modeling_qwen3_5 as hf_modeling

    pin_hf_gdn_module_globals(hf_modeling, monkeypatch)


def _row(
    frames=16,
    seq=20,
    offset=4,
    *,
    window=64,
    choice=IGNORE_INDEX,
    ccount=0,
    noul=float(IGNORE_INDEX),
    score=float(IGNORE_INDEX),
    scount=0,
):
    count = sum((min(window, frames - start) + 7) // 8 for start in range(0, frames, window))
    ids = torch.randint(3, 120, (seq,), dtype=torch.long)
    ids[offset : offset + count] = AUDIO_INPUT_INDEX
    return {
        "input_ids": ids,
        "attention_mask": torch.ones(seq, dtype=torch.long),
        "position_ids": torch.arange(seq, dtype=torch.long),
        "labels": torch.full((seq,), IGNORE_INDEX, dtype=torch.long),
        "jev_labels": torch.tensor([0]),
        "choice_labels": torch.tensor([choice]),
        "choice_counts": torch.tensor([ccount]),
        "noul_labels": torch.tensor([noul], dtype=torch.float32),
        "score_labels": torch.tensor([score], dtype=torch.float32),
        "score_counts": torch.tensor([scount]),
        "audio_features": torch.randn(frames, 8),
        "audio_feature_lengths": torch.tensor([frames]),
        "audio_spans": torch.tensor([[offset, count]]),
        "audio_num_attachments": torch.tensor([1]),
        "audio_sample_length": torch.tensor([seq]),
    }


def test_qwen_audio_jev_forward_backward_matches_reference(monkeypatch):
    torch.manual_seed(0)
    _pin_hf_gdn(monkeypatch)
    config = _tiny_config(layer_types=["linear_attention", "full_attention"])
    ours, ref = _build(config), RefJev(config)
    ref.load_state_dict(ours.state_dict(), strict=True)
    ours.train()
    ref.train()
    row = _row(16, 24, 4, choice=2, ccount=4, noul=0.75, score=2.999, scount=4)
    beg, count = row["audio_spans"][0].tolist()
    out = ours(
        input_ids=row["input_ids"][None],
        speech=[row["audio_features"]],
        feature_beg=[int(beg)],
        fake_token_len=[int(count)],
        decision_position=23,
    )
    state, choice, noul, score = ref(row["input_ids"][None], [row["audio_features"]], [int(beg)], [int(count)], [23])
    torch.testing.assert_close(out.decision_state, state, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out.choice_logits, choice, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out.noul_logits, noul, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out.score_logits, score, atol=1e-5, rtol=1e-5)
    losses, aux = qwen_audio_jev_decision_loss(
        out.choice_logits,
        out.noul_logits,
        out.score_logits,
        choice_labels=row["choice_labels"],
        choice_counts=row["choice_counts"],
        noul_labels=row["noul_labels"],
        score_labels=row["score_labels"],
        score_counts=row["score_counts"],
    )
    ref_choice = F.cross_entropy(choice[:, :4], row["choice_labels"])
    ref_noul = F.binary_cross_entropy_with_logits(noul, row["noul_labels"])
    dist = torch.zeros(4)
    dist[2], dist[3] = 0.001, 0.999
    ref_score = -(dist * F.log_softmax(score[0, :4], -1)).sum()
    torch.testing.assert_close(aux["choice_loss"], ref_choice, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(aux["noul_loss"], ref_noul, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(aux["score_loss"], ref_score, atol=1e-6, rtol=1e-6)
    ref_total = ref_choice + ref_noul + ref_score
    torch.testing.assert_close(losses["jev_loss"], ref_total, atol=1e-6, rtol=1e-6)
    losses["jev_loss"].backward()
    ref_total.backward()
    params = dict(ref.named_parameters())
    for name, param in ours.named_parameters():
        assert param.grad is not None, name
        torch.testing.assert_close(param.grad, params[name].grad, atol=1e-5, rtol=1e-4, msg=name)
    with pytest.raises(ValueError, match="cast_forward_inputs: false"):
        qwen_audio_jev_decision_loss(
            out.choice_logits[:1].detach(),
            out.noul_logits[:1].detach(),
            out.score_logits[:1].detach(),
            score_labels=torch.tensor([1.5], dtype=torch.bfloat16),
            score_counts=torch.tensor([4]),
        )


def test_qwen_audio_jev_packed_collator_matches_reference(monkeypatch):
    torch.manual_seed(3)
    _pin_hf_gdn(monkeypatch)
    monkeypatch.setattr(
        "veomni.data.data_collator.get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=False, sp_size=1, sp_rank=0, cp_enabled=False, ulysses_enabled=False),
    )
    config = _tiny_config(layer_types=["full_attention"], audio_config={"window_size": 32})
    ours, ref = _build(config), RefJev(config)
    ref.load_state_dict(ours.state_dict(), strict=True)
    rows = [
        _row(16, 20, 4, window=32, choice=2, ccount=4),
        _row(8, 18, 3, window=32, choice=0, ccount=4),
        _row(16, 22, 5, window=32, noul=0.75),
        _row(8, 16, 2, window=32, score=1.25, scount=4),
    ]
    collator = MainCollator(
        data_collate_info=ours.get_extra_collate_infos(),
        metadata_collate_func=ours.get_metadata_collate_func(),
    )
    batch = collator(rows)
    assert batch["multimodal_metadata"]["decision_positions"] == [19, 37, 59, 75]
    out = ours(**batch)
    states, ref_losses = zip(*(reference_losses(ref, row) for row in rows), strict=True)
    torch.testing.assert_close(out.decision_state, torch.cat(states), atol=1e-5, rtol=1e-5)
    ref_total = torch.stack(ref_losses).mean()
    torch.testing.assert_close(out.loss["jev_loss"], ref_total, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        out.aux_metrics["choice_loss"], torch.stack(ref_losses[:2]).mean(), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(out.aux_metrics["noul_loss"], ref_losses[2], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out.aux_metrics["score_loss"], ref_losses[3], atol=1e-5, rtol=1e-5)
    out.loss["jev_loss"].backward()
    ref_total.backward()
    params = dict(ref.named_parameters())
    for name, param in ours.named_parameters():
        assert param.grad is not None, name
        torch.testing.assert_close(param.grad, params[name].grad, atol=1e-4, rtol=1e-3, msg=name)


def test_qwen_audio_jev_audio_encoder_padded_batch_matches_separate():
    torch.manual_seed(2)
    ours = _build(_tiny_config(layer_types=["full_attention"])).eval()
    encoder, adaptor = ours.audio_encoder, ours.audio_adaptor
    lengths = [16, 8, 6, 5]
    features = [torch.randn(length, 8) for length in lengths]
    padded = torch.zeros(len(features), max(lengths), 8)
    for index, item in enumerate(features):
        padded[index, : item.shape[0]] = item
    with torch.no_grad():
        encoded, encoded_lengths = encoder(padded, torch.tensor(lengths))
        adapted, out_lengths = adaptor(encoded, encoded_lengths)
        assert out_lengths.tolist() == [2, 1, 1, 1]
        for index, item in enumerate(features):
            encoded, lengths_i = encoder(item[None], torch.tensor([item.shape[0]]))
            single, _ = adaptor(encoded, lengths_i)
            torch.testing.assert_close(adapted[index, : out_lengths[index]], single[0], atol=1e-6, rtol=1e-6)


def test_qwen_audio_jev_eager_collator_and_boundaries(monkeypatch):
    torch.manual_seed(10)
    monkeypatch.setattr(
        "veomni.data.data_collator.get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=False, sp_size=1, sp_rank=0, cp_enabled=False, ulysses_enabled=False),
    )
    config = _tiny_config(layer_types=["linear_attention", "full_attention"], audio_config={"window_size": 32})
    model = _build(config).eval()
    collator = MainCollator(
        data_collate_info=model.get_extra_collate_infos(),
        metadata_collate_func=model.get_metadata_collate_func(),
    )
    first = _row(16, 20, 4, window=32, choice=1, ccount=4)
    kwargs = dict(
        input_ids=first["input_ids"][None],
        speech=[first["audio_features"]],
        feature_beg=[4],
        fake_token_len=[2],
        decision_position=19,
        choice_labels=first["choice_labels"],
        choice_counts=first["choice_counts"],
    )
    with torch.no_grad():
        unpacked = model(**kwargs)
        collated = model(**collator([first]))
        padded_collator = MainCollator(
            data_collate_info=model.get_extra_collate_infos(),
            metadata_collate_func=model.get_metadata_collate_func(),
            pad_to_length=32,
        )
        padded_batch = padded_collator([first])
        assert padded_batch["multimodal_metadata"]["has_tail_padding"] is True
        padded = model(**padded_batch)
        zero_tail = collator([first])
        zero_tail["tail_padding_length"] = torch.tensor(0, dtype=torch.int32)
        zero_tail["multimodal_metadata"]["has_tail_padding"] = False
        zero_tail_out = model(**zero_tail)
    for out in (collated, padded, zero_tail_out):
        torch.testing.assert_close(out.decision_state, unpacked.decision_state, atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match="varlen-capable GatedDeltaNet"):
        model(**collator([first, _row(8, 16, 3, window=32, noul=0.5)]))


def test_qwen_audio_jev_packed_fallback_requires_boundaries():
    torch.manual_seed(11)
    model = _build(_tiny_config(layer_types=["full_attention"], audio_config={"window_size": 32})).eval()
    first, second = _row(16, 20, 4, window=32), _row(8, 16, 3, window=32, noul=0.5)
    first_len = first["input_ids"].numel()
    total = first_len + second["input_ids"].numel()
    kwargs = dict(
        input_ids=torch.cat([first["input_ids"], second["input_ids"]])[None],
        speech=[first["audio_features"], second["audio_features"]],
        feature_beg=[4, first_len + 3],
        fake_token_len=[2, 1],
        decision_positions=[first_len - 1, total - 1],
    )
    with pytest.raises(ValueError, match="Packed qwen_audio_jev requests need explicit cu_seq_lens_q"):
        model(**kwargs)
    with torch.no_grad():
        packed = model(
            **kwargs,
            cu_seq_lens_q=torch.tensor([0, first_len, total], dtype=torch.int32),
            cu_seq_lens_k=torch.tensor([0, first_len, total], dtype=torch.int32),
            max_length_q=first_len,
            max_length_k=first_len,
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
        packed.decision_state, torch.cat([o.decision_state for o in separate]), atol=1e-5, rtol=1e-5
    )


def test_qwen_audio_jev_save_and_reload_roundtrip(tmp_path, monkeypatch):
    torch.manual_seed(4)
    _pin_hf_gdn(monkeypatch)
    ours = _build(_tiny_config(layer_types=["full_attention"])).eval()
    ours.save_pretrained(tmp_path)
    reloaded = QwenAudioJevForAudioDecision.from_pretrained(tmp_path, attn_implementation="eager").eval()
    row = _row(16, 24, 4)
    kwargs = dict(
        input_ids=row["input_ids"][None],
        speech=[row["audio_features"]],
        feature_beg=[4],
        fake_token_len=[2],
        decision_position=23,
    )
    with torch.no_grad():
        first, second = ours(**kwargs), reloaded(**kwargs)
    for key in ("choice_logits", "noul_logits", "score_logits"):
        torch.testing.assert_close(getattr(first, key), getattr(second, key), atol=0, rtol=0)
