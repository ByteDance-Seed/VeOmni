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

"""DeepSeek-V3 registry-hook and Hugging Face parity tests.

Direct-import the generated class. Compare a toy CausalLM against Hugging Face.
"""

from __future__ import annotations

import pytest
import torch
from transformers.models.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config
from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3ForCausalLM as HFDeepseekV3ForCausalLM

from tests.models.compare import (
    assert_eager_matches_hf,
    eager_ops_config,
)
from tests.models.tiny_configs import tiny_deepseek_v3_config as _tiny_config
from veomni.arguments.arguments_types import OpsImplementationConfig


def _dsv3_cls():
    from veomni.models.transformers.deepseek_v3.modeling_deepseek_v3 import DeepseekV3ForCausalLM

    return DeepseekV3ForCausalLM


def _build_ours(config: DeepseekV3Config, ops: OpsImplementationConfig | None = None):
    config._set_ops_implementation(ops if ops is not None else eager_ops_config())
    return _dsv3_cls()(config)


def test_deepseek_v3_eager_matches_hf():
    """Patched DeepSeek-V3 eager forward matches upstream Hugging Face bitwise."""
    torch.manual_seed(0)
    config = _tiny_config()
    hf = HFDeepseekV3ForCausalLM(config)
    ours = _build_ours(config)
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    assert_eager_matches_hf(hf, ours, input_ids=input_ids, logits_equal=True)


@pytest.mark.parametrize("impl", ["eager", "fused_triton"])
def test_deepseek_v3_experts_routing_weight_dtype_follows_impl(impl: str):
    """Experts forward passes router scores through unchanged; ops own dtype conversion."""
    config = _tiny_config()
    model = _build_ours(config)
    experts = next(layer.mlp.experts for layer in model.model.layers if hasattr(layer.mlp, "experts"))
    hidden_states = (
        torch.linspace(-0.7, 0.8, steps=4 * config.hidden_size).reshape(4, config.hidden_size).to(torch.bfloat16)
    )
    selected_experts = torch.tensor([[0, 1], [2, 0], [1, 2], [0, 2]], dtype=torch.long)
    top_k_weights = torch.tensor(
        [[0.7, 0.3], [0.6, 0.4], [0.55, 0.45], [0.8, 0.2]],
        dtype=torch.float32,
    )
    captured = {}

    class _RecordingOp:
        def __call__(self, *args, **kwargs):
            """Record positional and keyword arguments passed to ``veomni_moe``."""
            captured["args"] = args
            captured["kwargs"] = kwargs
            return torch.zeros_like(hidden_states)

    recording_op = _RecordingOp()
    recording_op.impl = impl
    experts.veomni_moe = recording_op
    actual = experts(hidden_states, selected_experts, top_k_weights)
    args = captured["args"]

    assert args[0] is hidden_states
    assert args[1] is top_k_weights
    assert args[1].dtype == torch.float32
    torch.testing.assert_close(args[1], top_k_weights, rtol=0, atol=0)
    assert args[2] is selected_experts
    expected_kwargs = {"num_experts": experts.num_experts, "activation": config.hidden_act}
    assert captured["kwargs"] == expected_kwargs
    torch.testing.assert_close(actual, torch.zeros_like(hidden_states), rtol=0, atol=0)


def test_deepseek_v3_registry_installs_checkpoint_hooks():
    from veomni.models import get_model_class

    for architecture in (
        "DeepseekV3ForCausalLM",
        "DeepseekV3ForSequenceClassification",
        "DeepseekV3ForTokenClassification",
        "DeepseekV3Model",
    ):
        model_cls = get_model_class(_tiny_config(architecture))
        assert callable(model_cls._create_checkpoint_tensor_converter)
        assert callable(model_cls._convert_fqn_to_index_mapping)


def test_deepseek_v3_triton_bmm_k1_precision_and_edge_cases():
    """K==1 RoPE path avoids TF32 truncation at long positions and handles large/empty shapes."""
    pytest.importorskip("triton")
    from veomni.models.transformers.deepseek_v3.triton_bmm import triton_bmm
    from veomni.utils.device import get_device_type

    device = get_device_type()
    inv_freq = (1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64))).to(device)
    pos = torch.arange(8192, device=device, dtype=torch.float64)[None, None, :]
    a = inv_freq.float()[None, :, None].expand(2, -1, 1).contiguous()
    b = pos.float().expand(2, 1, -1).contiguous()

    freqs = triton_bmm(a, b)
    torch.testing.assert_close(freqs, a * b, atol=0.0, rtol=0.0)
    assert (torch.cos(freqs).double() - torch.cos(inv_freq[None, :, None] * pos)).abs().max() < 1e-3
    assert torch.equal(freqs, torch.cat([triton_bmm(a[:1], b[:1]), triton_bmm(a[1:], b[1:])], dim=0))

    # Large non-power-of-two M and empty shapes must work cleanly.
    a_big = torch.ones(1, 1025, 1, device=device)
    b_big = torch.ones(1, 1, 1024, device=device)
    assert triton_bmm(a_big, b_big).shape == (1, 1025, 1024)
    assert triton_bmm(torch.empty(2, 0, 1, device=device), torch.empty(2, 1, 8, device=device)).shape == (2, 0, 8)
    assert triton_bmm(torch.empty(2, 4, 1, device=device), torch.empty(2, 1, 0, device=device)).shape == (2, 4, 0)
