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

"""Qwen3-VL text, image, and video Hugging Face parity tests.

Direct-import the generated classes. Compare a toy model against Hugging Face on
the text-only, image+text, and video+text paths.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLConfig,
)
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration as HFQwen3VLForConditionalGeneration,
)

from tests.models.compare import (
    assert_eager_matches_hf,
    eager_ops_config,
    qwen_image_inputs,
    qwen_video_inputs,
)
from tests.models.tiny_configs import tiny_qwen3_vl_config as _tiny_config


IMAGE_TOKEN_ID = 120
VIDEO_TOKEN_ID = 121


def _qwen3_vl_cls():
    from veomni.models.transformers.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

    return Qwen3VLForConditionalGeneration


def _build_ours(config: Qwen3VLConfig, ops: SimpleNamespace | None = None):
    config._set_ops_implementation(ops if ops is not None else eager_ops_config())
    return _qwen3_vl_cls()(config)


def test_qwen3_vl_eager_matches_hf_text_only():
    torch.manual_seed(0)
    config = _tiny_config()
    hf = HFQwen3VLForConditionalGeneration(config)
    ours = _build_ours(config)
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, 100, (2, 8))
    assert_eager_matches_hf(hf, ours, input_ids=input_ids, logits_equal=True)


@pytest.mark.parametrize("modality", ["image", "video"])
def test_qwen3_vl_eager_matches_hf_vision_and_text(modality):
    torch.manual_seed(0)
    config = _tiny_config()
    hf = HFQwen3VLForConditionalGeneration(config)
    ours = _build_ours(config)
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, 100, (2, 20))
    vision_inputs = (
        qwen_image_inputs(config, input_ids)
        if modality == "image"
        else qwen_video_inputs(config, input_ids, split_frames=True)
    )
    ids = vision_inputs.pop("input_ids")
    labels = vision_inputs.pop("labels")
    # Vision embed / RoPE ULP (~2e-7); the text-only path above is bitwise.
    assert_eager_matches_hf(hf, ours, input_ids=ids, labels=labels, fwd_kwargs=vision_inputs)


def test_qwen3_vl_async_text_skips_ulysses_but_vision_stays_sync():
    """Text async gathers outside attention; vision must keep sync Ulysses."""
    import inspect

    from veomni.models.transformers.qwen3_vl import modeling_qwen3_vl
    from veomni.models.transformers.qwen3_vl_moe import modeling_qwen3_vl_moe

    assert "skip_ulysses=True" in inspect.getsource(modeling_qwen3_vl._qwen3_vl_async_ulysses_attention_forward)
    assert "rms_norm=self.q_norm.veomni_rms_norm" in inspect.getsource(
        modeling_qwen3_vl._qwen3_vl_async_ulysses_attention_forward
    )
    assert "skip_ulysses=True" not in inspect.getsource(modeling_qwen3_vl.Qwen3VLVisionAttention.forward)
    for module in (modeling_qwen3_vl, modeling_qwen3_vl_moe):
        source = inspect.getsource(module._qwen3_vl_async_ulysses_attention_forward)
        assert "skip_ulysses=True" in source
        assert "rms_norm=self.q_norm.veomni_rms_norm" in source


def test_qwen3_vl_async_helper_forwards_skip_ulysses(monkeypatch):
    from veomni.models.transformers.qwen3_vl import modeling_qwen3_vl as cfg

    captured = {}

    class _FakeOp:
        def __init__(self, op, variant, impl=None):
            self.op = op

        def __call__(self, *args, **kwargs):
            if self.op == "async_ulysses_qkv":
                captured["rms_norm"] = kwargs.get("rms_norm")
                hidden = kwargs["hidden_states"]
                batch, seq, _ = hidden.shape
                qkv = hidden.new_zeros(batch, seq * 2, 2, 4)
                return qkv, qkv.clone(), qkv.clone()
            return kwargs["hidden_states"]

    def fake_attn(module, query, key, value, attention_mask, **kwargs):
        captured["skip_ulysses"] = kwargs.get("skip_ulysses")
        captured["query_seq"] = query.shape[2]
        return query.transpose(1, 2), None

    monkeypatch.setattr(cfg, "VeomniOp", _FakeOp)
    monkeypatch.setattr(cfg, "gather_outputs", lambda tensor, **kwargs: tensor)
    monkeypatch.setattr(cfg, "get_ulysses_sequence_parallel_world_size", lambda: 2)
    monkeypatch.setattr(cfg, "get_parallel_state", lambda: SimpleNamespace(sp_group=object()))
    monkeypatch.setattr(cfg, "is_flash_attention_requested", lambda _config: True)

    rms_handle = object()
    module = SimpleNamespace(
        config=SimpleNamespace(_attn_implementation="flash_attention_2", rms_norm_eps=1e-6),
        q_proj=SimpleNamespace(weight=None, bias=None),
        k_proj=SimpleNamespace(weight=None, bias=None),
        v_proj=SimpleNamespace(weight=None, bias=None),
        o_proj=SimpleNamespace(weight=None, bias=None),
        q_norm=SimpleNamespace(weight=None, veomni_rms_norm=rms_handle),
        k_norm=SimpleNamespace(weight=None),
        veomni_rope=lambda q, k, cos, sin: (q, k),
        veomni_attn=fake_attn,
        training=False,
        attention_dropout=0.0,
        scaling=1.0,
        head_dim=4,
    )
    hidden = torch.zeros(1, 4, 8)
    cos = torch.zeros(1, 4, 4)
    cfg._qwen3_vl_async_ulysses_attention_forward(module, hidden, None, (cos, cos))
    assert captured["skip_ulysses"] is True
    assert captured["query_seq"] == 8
    assert captured["rms_norm"] is rms_handle


def test_qwen3_vl_npu_generated_attention_binds_ops_and_runs_eager_forward(monkeypatch):
    from veomni.models.transformers.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLForConditionalGeneration,
    )

    monkeypatch.setenv("MODELING_BACKEND", "veomni")
    torch.manual_seed(0)
    config = _tiny_config()
    config._set_ops_implementation(eager_ops_config())
    model = Qwen3VLForConditionalGeneration(config).eval()
    attn = model.model.language_model.layers[0].self_attn
    assert attn.veomni_rope.impl == "eager"
    assert attn.veomni_attn.impl == "veomni_eager"
    assert attn.q_norm.veomni_rms_norm.impl == "eager"
    assert attn.k_norm.veomni_rms_norm.impl == "eager"

    input_ids = torch.randint(3, 100, (1, 6))
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False)
    assert torch.isfinite(out.logits).all()


@pytest.mark.parametrize("modality", ["image", "video"])
def test_qwen3_vl_deepstack_sp_batch_indexing(monkeypatch, modality):
    from veomni.models.transformers.qwen3_vl import modeling_qwen3_vl as mod

    config = _tiny_config()
    config._set_ops_implementation(eager_ops_config())
    model = mod.Qwen3VLModel(config).eval()
    hidden_size = config.text_config.hidden_size

    # B=2, S=4, SP=2 => rank 0 owns cols [0, 2), rank 1 owns cols [2, 4).
    # Visual tokens at (0, 0), (0, 2), (1, 0), (1, 2) correspond to flattened indices 0, 1, 2, 3.
    # Rank 0 needs global indices [0, 2]; rank 1 needs global indices [1, 3].
    visual_mask = torch.tensor([[True, False, True, False], [True, False, True, False]])
    empty_mask = torch.zeros_like(visual_mask)
    input_ids = torch.full((2, 4), 10, dtype=torch.long)
    tok_id = config.image_token_id if modality == "image" else config.video_token_id
    input_ids[visual_mask] = tok_id

    pooler = torch.arange(4 * hidden_size, dtype=torch.float32).view(4, hidden_size)
    ds_layer = torch.arange(4, dtype=torch.float32).unsqueeze(-1).expand(4, hidden_size).clone()

    def fake_features(*_args, **_kwargs):
        return SimpleNamespace(pooler_output=pooler, deepstack_features=[ds_layer])

    monkeypatch.setattr(mod, "gather_outputs", lambda t, **_kwargs: t)
    if modality == "image":
        monkeypatch.setattr(model, "get_image_features", fake_features)
    else:
        monkeypatch.setattr(model, "get_video_features", fake_features)

    orig_embed = model.get_input_embeddings()

    class _FakeLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.captured = {}

        def get_input_embeddings(self):
            return orig_embed

        def forward(self, *_args, **kwargs):
            self.captured["visual_pos_masks"] = kwargs["visual_pos_masks"]
            self.captured["deepstack_visual_embeds"] = kwargs["deepstack_visual_embeds"]
            return SimpleNamespace(
                last_hidden_state=kwargs["inputs_embeds"],
                past_key_values=None,
                hidden_states=None,
                attentions=None,
            )

    fake_lm = _FakeLM()
    model.language_model = fake_lm

    for sp_rank, expected_ids in [(0, [0.0, 2.0]), (1, [1.0, 3.0])]:
        fake_lm.captured.clear()
        sp_state = SimpleNamespace(sp_enabled=True, sp_size=2, sp_rank=sp_rank, sp_group=object(), fsdp_enabled=False)
        monkeypatch.setattr(mod, "get_parallel_state", lambda _s=sp_state: _s)
        monkeypatch.setattr(
            mod,
            "slice_input_tensor",
            lambda t, dim=1, _r=sp_rank, **_kwargs: t.narrow(dim, _r * 2, 2),
        )

        fwd_kwargs = {
            "input_ids": input_ids,
            "position_ids": torch.arange(4).view(1, 1, 4).expand(3, 2, 4),
            "image_mask": visual_mask.clone() if modality == "image" else empty_mask.clone(),
            "video_mask": visual_mask.clone() if modality == "video" else empty_mask.clone(),
        }
        if modality == "image":
            fwd_kwargs["pixel_values"] = torch.zeros(4, 1)
            fwd_kwargs["image_grid_thw"] = torch.tensor([[1, 2, 2]])
        else:
            fwd_kwargs["pixel_values_videos"] = torch.zeros(4, 1)
            fwd_kwargs["video_grid_thw"] = torch.tensor([[1, 2, 2]])

        model(**fwd_kwargs)
        actual = fake_lm.captured["deepstack_visual_embeds"][0][:, 0].tolist()
        assert actual == expected_ids, f"modality={modality}, sp_rank={sp_rank}: got {actual}, expected {expected_ids}"
