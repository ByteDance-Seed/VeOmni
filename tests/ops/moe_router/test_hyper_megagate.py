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

"""Opt-in Ascend numerical test for MegaGate."""

import os

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.utils.device import IS_NPU_AVAILABLE


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not IS_NPU_AVAILABLE or os.getenv("VEOMNI_RUN_HMC_NPU_TEST") != "1",
    reason="Opt in with VEOMNI_RUN_HMC_NPU_TEST=1 on Ascend with HyperMulticore.",
)
def test_hyper_multicore_megagate_forward_backward():
    pytest.importorskip("hyper_multicore")

    from tests.seed_omni.modules.deepseek_v41.test_deepseek_v41_modules import tiny_llm_config
    from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import DeepseekV41TopKRouter

    torch.manual_seed(42)
    config = tiny_llm_config(hidden_size=512, hc_sinkhorn_iters=20, n_routed_experts=32)
    router = DeepseekV41TopKRouter(config).to("npu")
    router.e_score_correction_bias_vl.uniform_(-0.05, 0.05)
    config._set_ops_implementation({"moe_router_implementation": "fused_hyper_megagate"})
    fused = DeepseekV41TopKRouter(config).to("npu")
    fused.load_state_dict(router.state_dict())
    x = torch.randn(1, 128, 512, device="npu", dtype=torch.bfloat16, requires_grad=True)
    mask = torch.arange(128, device=x.device).view(1, -1) % 2 == 0

    def route(module):
        logits, weights, ids = module(x, mask)
        ids, order = ids.sort(-1)
        weights = weights.gather(-1, order)
        grads = torch.autograd.grad(weights.square().sum(), (x, module.weight))
        return ids, logits, weights, *grads

    for uniform in (False, True):
        fused._uniform_route_image_mask = router._uniform_route_image_mask = uniform
        for actual, expected in zip(route(fused), route(router), strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-5)
