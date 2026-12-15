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

import torch

from tests.models.tiny_configs import tiny_qwen4_moe_config
from tests.tools.training_utils import make_eager_ops_config
from veomni.models import build_foundation_model
from veomni.utils.moe_router_replay import get_active_replay, set_active_replay, validate_model_for_replay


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
    routes = {}

    class Replay:
        def on_router_forward(self, module, scores, selected):
            routes[module] = (selected + 1) % scores.size(-1)
            return routes[module]

    previous = get_active_replay()
    set_active_replay(Replay())
    try:
        ids = torch.tensor([[1, 7, 8, 9]])
        output = model(input_ids=ids, position_ids=torch.arange(4).unsqueeze(0), use_cache=False)
        output.logits.square().mean().backward()
    finally:
        set_active_replay(previous)
    assert len(routes) == model.config.text_config.num_hidden_layers
    for gate in routes:
        assert gate.weight.grad is not None and torch.isfinite(gate.weight.grad).all()

    head = model.lm_head.bfloat16()
    hidden = torch.randn(4, head.in_features, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = head(hidden)
    torch.testing.assert_close(logits, torch.nn.functional.linear(hidden.float(), head.weight.float()))
