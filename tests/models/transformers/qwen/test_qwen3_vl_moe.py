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

"""Qwen3-VL-MoE registry hooks, auxiliary-loss, and multimodal parity tests.

Direct-import the generated classes. Compare a toy model against Hugging Face on
both the text-only and image+text paths.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeConfig,
)
from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import (
    Qwen3VLMoeForConditionalGeneration as HFQwen3VLMoeForConditionalGeneration,
)

from tests.models.compare import (
    assert_eager_matches_hf,
    eager_ops_config,
    pin_eager_attn_implementation,
    qwen_image_inputs,
)
from tests.models.tiny_configs import tiny_qwen3_vl_moe_config as _tiny_config


IMAGE_TOKEN_ID = 120
VIDEO_TOKEN_ID = 121


def _qwen3_vl_moe_cls():
    from veomni.models.transformers.qwen3_vl_moe.modeling_qwen3_vl_moe import (
        Qwen3VLMoeForConditionalGeneration,
    )

    return Qwen3VLMoeForConditionalGeneration


def _build_ours(config: Qwen3VLMoeConfig, ops: SimpleNamespace | None = None):
    ops = ops if ops is not None else eager_ops_config()
    config._set_ops_implementation(ops)
    return _qwen3_vl_moe_cls()(config)


@torch.no_grad()
def test_qwen3_vl_moe_registry_installs_checkpoint_and_lora_hooks():
    from veomni.models import get_model_class

    cases = (
        ("Qwen3VLMoeForConditionalGeneration", "model.language_model."),
        ("Qwen3VLMoeModel", "language_model."),
        ("Qwen3VLMoeTextModel", ""),
    )
    for architecture, prefix in cases:
        model_cls = get_model_class(_tiny_config(architecture))
        assert callable(model_cls._create_checkpoint_tensor_converter)
        modules, parameters = model_cls._convert_lora_targets_to_parameters(
            None,
            ["q_proj", "gate_proj", "up_proj", "down_proj"],
            [],
        )
        assert modules == ["q_proj"]
        assert parameters == [
            f"{prefix}layers.*.mlp.experts.gate_up_proj",
            f"{prefix}layers.*.mlp.experts.down_proj",
        ]


def test_qwen3_vl_moe_eager_matches_hf_text_only():
    torch.manual_seed(0)
    config = _tiny_config()
    hf = HFQwen3VLMoeForConditionalGeneration(config)
    ours = _build_ours(config)
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, 100, (2, 8))
    assert_eager_matches_hf(hf, ours, input_ids=input_ids, logits_equal=True)


def test_qwen3_vl_moe_eager_matches_hf_image_and_text():
    torch.manual_seed(0)
    config = _tiny_config()
    hf = HFQwen3VLMoeForConditionalGeneration(config)
    ours = _build_ours(config)
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, 100, (2, 20))
    image = qwen_image_inputs(config, input_ids)
    ids = image.pop("input_ids")
    labels = image.pop("labels")
    # Vision embed / RoPE ULP (~2e-7); the text-only path above is bitwise.
    assert_eager_matches_hf(hf, ours, input_ids=ids, labels=labels, fwd_kwargs=image)


def test_qwen3_vl_moe_eager_matches_hf_aux_loss():
    torch.manual_seed(0)
    config = _tiny_config()
    config.text_config.output_router_logits = False
    hf = HFQwen3VLMoeForConditionalGeneration(config)
    ours = _build_ours(config)
    ours.load_state_dict(hf.state_dict())
    pin_eager_attn_implementation(hf)
    pin_eager_attn_implementation(ours)

    input_ids = torch.randint(3, 100, (2, 8))
    labels = input_ids.clone()
    hf_out = hf(input_ids=input_ids, labels=labels, use_cache=False, output_router_logits=True)
    ours_out = ours(input_ids=input_ids, labels=labels, use_cache=False, output_router_logits=True)
    assert ours_out.aux_loss is not None
    assert hf_out.aux_loss is not None
    torch.testing.assert_close(ours_out.aux_loss, hf_out.aux_loss, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ours_out.loss, hf_out.loss, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("with_labels", [True, False], ids=["with-labels", "without-labels"])
@pytest.mark.parametrize(
    "router_kwargs",
    [pytest.param({}, id="omitted"), pytest.param({"output_router_logits": None}, id="explicit-none")],
)
def test_qwen3_vl_moe_aux_loss_defaults_to_text_config(with_labels, router_kwargs):
    torch.manual_seed(0)
    config = _tiny_config()
    config.text_config.output_router_logits = True
    config.text_config.num_hidden_layers = 1
    hf = HFQwen3VLMoeForConditionalGeneration(config)
    ours = _build_ours(config)
    ours.load_state_dict(hf.state_dict())
    pin_eager_attn_implementation(hf)
    pin_eager_attn_implementation(ours)

    # Seven tokens routed to two of four experts cannot give equal expert counts.
    input_ids = torch.tensor([[3, 5, 7, 11, 13, 17, 19]])
    labels = input_ids.clone() if with_labels else None
    inputs = dict(input_ids=input_ids, labels=labels, use_cache=False)
    with torch.no_grad():
        hf_out = hf(**inputs, **router_kwargs)
        disabled_out = ours(**inputs, output_router_logits=False)
    ours_out = ours(**inputs, **router_kwargs)

    assert disabled_out.router_logits is None
    assert disabled_out.aux_loss is None
    assert ours_out.router_logits is not None
    assert ours_out.aux_loss is not None
    torch.testing.assert_close(ours_out.aux_loss, hf_out.aux_loss, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ours_out.router_logits, hf_out.router_logits, atol=1e-6, rtol=1e-6)

    if with_labels:
        torch.testing.assert_close(ours_out.loss, hf_out.loss, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(
            ours_out.loss,
            disabled_out.loss + config.text_config.router_aux_loss_coef * ours_out.aux_loss,
            atol=1e-6,
            rtol=1e-6,
        )
    else:
        assert ours_out.loss is None
        assert hf_out.loss is None
        assert disabled_out.loss is None
        ours_out.aux_loss.backward()
        router_grad = ours.model.language_model.layers[0].mlp.gate.weight.grad
        assert router_grad is not None
        assert torch.isfinite(router_grad).all()
        assert (router_grad != 0).any()


def test_qwen3_vl_moe_npu_generated_attention_binds_ops_and_runs_eager_forward(monkeypatch):
    from veomni.models.transformers.qwen3_vl_moe.modeling_qwen3_vl_moe import (
        Qwen3VLMoeForConditionalGeneration,
    )

    monkeypatch.setenv("MODELING_BACKEND", "veomni")
    torch.manual_seed(0)
    config = _tiny_config()
    config._set_ops_implementation(eager_ops_config())
    model = Qwen3VLMoeForConditionalGeneration(config).eval()
    attn = model.model.language_model.layers[0].self_attn
    assert attn.veomni_rope.impl == "eager"
    assert attn.veomni_attn.impl == "veomni_eager"
    assert attn.q_norm.veomni_rms_norm.impl == "eager"
    assert attn.k_norm.veomni_rms_norm.impl == "eager"

    input_ids = torch.randint(3, 100, (1, 6))
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False)
    assert torch.isfinite(out.logits).all()
