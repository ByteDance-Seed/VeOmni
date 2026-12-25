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

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.tiny_configs import tiny_qwen4_moe_config
from tests.tools.training_utils import make_eager_ops_config
from veomni.models import build_foundation_model
from veomni.models.frozen_ple import freeze_ple_embeddings, is_ple_table
from veomni.utils.moe_router_replay import get_active_replay, set_active_replay, validate_model_for_replay


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def test_qwen4_moe_rollout_replay_and_fp32_head(tmp_path):
    tiny_qwen4_moe_config().save_pretrained(tmp_path)
    model = build_foundation_model(
        str(tmp_path),
        torch_dtype="float32",
        init_device="cpu",
        ops_implementation=make_eager_ops_config(),
        config_kwargs={"head_dtype": "float32"},
    )
    validate_model_for_replay(model)
    model.config.text_config.use_cache = True
    assert freeze_ple_embeddings(model) > 0
    assert all(not p.requires_grad for name, p in model.named_parameters() if is_ple_table(name))
    routes = {}

    class Replay:
        def on_router_forward(self, module, scores, selected):
            routes[module] = (selected + 1) % scores.size(-1)
            return routes[module]

    model.eval()
    ids = torch.tensor([[1, 7, 8, 9]])
    with pytest.raises(ValueError, match="use_cache=False"):
        model(input_ids=ids)
    inputs = dict(input_ids=ids, position_ids=torch.arange(4).unsqueeze(0), use_cache=False)
    with torch.no_grad():
        baseline = model(**inputs).logits
    previous = get_active_replay()
    set_active_replay(Replay())
    try:
        output = model(**inputs)
        assert not torch.equal(output.logits, baseline)
        output.logits.square().mean().backward()
    finally:
        set_active_replay(previous)
    assert len(routes) == model.config.text_config.num_hidden_layers
    for gate in routes:
        assert gate.weight.grad is not None and torch.isfinite(gate.weight.grad).all()

    assert any(
        p.grad is not None for name, p in model.named_parameters() if ".ple." in name and not is_ple_table(name)
    )

    head = model.lm_head.bfloat16()
    hidden = torch.randn(4, head.in_features, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = head(hidden)
    torch.testing.assert_close(logits, torch.nn.functional.linear(hidden.float(), head.weight.float()))

    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        scores = model(**inputs).logits
        ce = model(**inputs, labels=ids).loss
        log_probs = model(**inputs, labels=ids, return_log_probs=True).fused_linear_aux.log_probs
        implicit = model(input_ids=ids, labels=ids, return_log_probs=True, use_cache=False)
    torch.testing.assert_close(implicit.fused_linear_aux.log_probs, log_probs)
    expected = scores[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    torch.testing.assert_close(ce, -expected.mean())
    torch.testing.assert_close(log_probs[:, :-1], expected)
