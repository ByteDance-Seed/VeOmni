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

import pytest
import torch
from transformers import AutoConfig

from tests.tools.training_utils import make_eager_ops_config
from veomni.models.configuration_base import as_veomni_config


@pytest.mark.parametrize(
    "router_kwargs",
    [pytest.param({}, id="omitted"), pytest.param({"output_router_logits": None}, id="none")],
)
def test_qwen4_exp_router_aux_loss_follows_text_config(router_kwargs):
    from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration

    config = AutoConfig.from_pretrained("tests/toy_config/qwen4_exp_toy/config.json")
    config.text_config.num_hidden_layers = 1
    config.text_config.layer_types = ["full_attention"]
    config.text_config.ple_layer_ids = []
    as_veomni_config(config, validate=False)._set_ops_implementation(make_eager_ops_config())
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = Qwen4ExpForConditionalGeneration(config)

    input_ids = torch.arange(3, 8).unsqueeze(0)
    position_ids = torch.arange(input_ids.shape[-1]).expand(4, 1, -1)
    model_inputs = {"input_ids": input_ids, "position_ids": position_ids, "use_cache": False}

    config.text_config.output_router_logits = False
    enabled = model(**model_inputs, labels=input_ids, output_router_logits=True)
    assert len(enabled.router_logits) == config.text_config.num_hidden_layers
    assert torch.isfinite(enabled.aux_loss) and enabled.aux_loss > 0

    config.text_config.output_router_logits = True
    disabled = model(**model_inputs, labels=input_ids, output_router_logits=False)
    assert disabled.router_logits is None
    assert disabled.aux_loss is None

    output = model(**model_inputs, labels=input_ids, **router_kwargs)
    assert output.router_logits is not None
    assert isinstance(output.aux_loss, torch.Tensor)
    torch.testing.assert_close(output.router_logits, enabled.router_logits)
    torch.testing.assert_close(output.aux_loss, enabled.aux_loss)
    torch.testing.assert_close(output.loss, disabled.loss + config.text_config.router_aux_loss_coef * output.aux_loss)

    unlabeled = model(**model_inputs, **router_kwargs)
    assert unlabeled.loss is None
    torch.testing.assert_close(unlabeled.aux_loss, output.aux_loss)
    gate_weight = model.model.language_model.layers[0].mlp.gate.weight
    unlabeled.aux_loss.backward()
    gradient = gate_weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0
