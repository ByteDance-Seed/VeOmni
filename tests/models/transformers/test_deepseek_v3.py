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

from types import SimpleNamespace

import pytest
import torch
from transformers.models.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config
from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3ForCausalLM as HFDeepseekV3ForCausalLM

from tests.models.compare import (
    assert_eager_matches_hf,
    eager_ops_config,
)
from tests.models.tiny_configs import tiny_deepseek_v3_config as _tiny_config


def _dsv3_cls():
    from veomni.models.transformers.deepseek_v3.modeling_deepseek_v3 import DeepseekV3ForCausalLM

    return DeepseekV3ForCausalLM


def _build_ours(config: DeepseekV3Config, ops: SimpleNamespace | None = None):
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


def test_deepseek_v3_triton_bmm_large_batch_pointer_no_int32_overflow():
    """_bmm_kernel casts pid_b to int64 when A_LARGE=True to avoid int32 batch-offset wrap."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 9 * 1024**3:
        pytest.skip("requires at least 9 GiB free CUDA memory")

    from veomni.models.transformers.deepseek_v3.triton_bmm import _bmm_kernel

    half = 1 << 31
    stride_ab = 1 << 30
    a_buf = torch.zeros((1 << 32) + 16, dtype=torch.bfloat16, device="cuda")
    a_buf[0] = 7.0  # int32-wrapped target for pid_b=2 from base offset 2**31
    a_buf[1 << 32] = 9.0  # true int64 target: 2**31 + 2 * 2**30 = 2**32
    a_view = a_buf[half:]

    b = torch.zeros((3, 16, 16), dtype=torch.bfloat16, device="cuda")
    b[:, 0, 0] = 1.0
    c = torch.zeros((3, 16, 16), dtype=torch.bfloat16, device="cuda")

    _bmm_kernel[(3, 1)](
        a_view,
        b,
        c,
        3,
        16,
        16,
        16,
        stride_ab,
        0,
        1,
        b.stride(0),
        b.stride(1),
        b.stride(2),
        c.stride(0),
        c.stride(1),
        c.stride(2),
        BLOCK_SIZE_M=16,
        BLOCK_SIZE_N=16,
        BLOCK_SIZE_K=16,
        A_LARGE=True,
        B_LARGE=False,
        C_LARGE=False,
    )
    torch.cuda.synchronize()
    assert c[2, 0, 0].item() == 9.0
