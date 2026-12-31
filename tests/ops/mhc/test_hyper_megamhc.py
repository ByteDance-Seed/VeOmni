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

"""Opt-in Ascend numerical test for MegaMHC."""

import importlib.util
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
def test_hyper_multicore_megamhc_forward_backward():
    pytest.importorskip("hyper_multicore")
    if importlib.util.find_spec("cann_ops_transformer") is None:
        pytest.skip("MegaMHC requires cann_ops_transformer.")

    from tests.seed_omni.modules.deepseek_v41.test_deepseek_v41_modules import tiny_llm_config
    from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import (
        DeepseekV4RMSNorm,
        DeepseekV41Backbone,
        DeepseekV41HyperConnection,
    )

    torch.manual_seed(42)
    config = tiny_llm_config(hidden_size=512, hc_sinkhorn_iters=20, n_routed_experts=32)
    x = torch.randn(1, 128, 512, device="npu", dtype=torch.bfloat16, requires_grad=True)
    hc = DeepseekV41HyperConnection(config).to("npu")
    norm = DeepseekV4RMSNorm(512, config.rms_norm_eps, config).to("npu", dtype=x.dtype)
    residual = torch.randn(1, 128, 4, 512, device=x.device, dtype=x.dtype, requires_grad=True)
    pre, post, comb = (t.detach().requires_grad_() for t in hc(residual))
    args = (x, residual, pre, post, comb, hc.fn, hc.scale, hc.base, norm.weight)
    updated = hc.veomni_mhc_post(x, residual, post, comb)
    next_pre, next_post, next_comb, collapsed = hc(updated, pre)
    expected = (updated, next_pre, next_post, next_comb, norm(collapsed))
    config._set_ops_implementation({**config.ops_implementation, "mhc_implementation": "fused_hyper_megamhc"})
    backbone = DeepseekV41Backbone(config)
    layer = backbone.layers[0]
    assert backbone.veomni_mhc_collapse.impl == "cann"
    assert layer.attn_hc.veomni_mhc_pre.impl == "cann"
    assert layer.veomni_mhc_post.impl == "cann"
    boundary = layer.veomni_boundary
    assert boundary.impl == "fused_hyper_megamhc"
    actual = boundary(*args, hc_eps=hc.hc_eps, norm_eps=config.rms_norm_eps)
    upstream = tuple(torch.randn_like(t) for t in expected)
    for left, right in zip(
        (*actual, *torch.autograd.grad(actual, args, upstream)),
        (*expected, *torch.autograd.grad(expected, args, upstream)),
        strict=True,
    ):
        error = (left.float() - right.float()).norm() / right.float().norm().clamp_min(1e-12)
        assert error < 0.03, error
