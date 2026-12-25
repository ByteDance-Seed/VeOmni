# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

import os
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_capabilities
from tests.ops.tol import GDN_NPU_ATOL, GDN_NPU_RTOL
from veomni.models.configuration_base import as_veomni_config
from veomni.models.transformers.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5GatedDeltaNet,
)
from veomni.models.transformers.qwen3_5.modeling_qwen3_5 import (
    get_parallel_state as qwen3_5_get_parallel_state,
)
from veomni.models.transformers.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeGatedDeltaNet,
)
from veomni.models.transformers.qwen3_5_moe.modeling_qwen3_5_moe import (
    get_parallel_state as qwen3_5_moe_get_parallel_state,
)
from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextGatedDeltaNet,
)
from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import (
    get_parallel_state as qwen4_exp_get_parallel_state,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _PassthroughConv1d:
    def __init__(self, impl: str):
        self.impl = impl

    def __call__(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return x


class _RecordingGdnOp:
    def __init__(self, impl: str, calls: list[dict[str, object]]):
        self.impl = impl
        self._calls = calls

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        *,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        cu_seqlens_list: list[int] | None = None,
        chunk_indices: dict | None = None,
        chunk_indices_list: dict | None = None,
    ):
        self._calls.append(
            {
                "q_shape": tuple(query.shape),
                "k_shape": tuple(key.shape),
                "v_shape": tuple(value.shape),
                "q_contiguous": query.is_contiguous(),
                "k_contiguous": key.is_contiguous(),
                "v_contiguous": value.is_contiguous(),
                "g_shape": tuple(g.shape),
                "beta_shape": tuple(beta.shape),
                "cu_seqlens": cu_seqlens,
                "output_final_state": output_final_state,
                "use_qk_l2norm_in_kernel": use_qk_l2norm_in_kernel,
            }
        )
        state = None
        if output_final_state:
            num_seqs = int(cu_seqlens.numel() - 1) if cu_seqlens is not None else query.shape[0]
            state = query.new_zeros((num_seqs, value.shape[2], query.shape[-1], value.shape[-1]))
        return value + (query.sum() + key.sum() + g.sum() + beta.sum()) * 0, state


def _make_config(model_name: str, *, value_heads: int = 16):
    common = dict(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        linear_num_key_heads=4,
        linear_num_value_heads=value_heads,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
    )
    if model_name == "qwen3_5":
        return Qwen3_5TextConfig(**common)
    if model_name == "qwen3_5_moe":
        return Qwen3_5MoeTextConfig(**common)
    if model_name == "qwen4_exp":
        return Qwen4ExpTextConfig(**common, moe_intermediate_size=64, num_experts=2, num_experts_per_tok=1)
    raise ValueError(f"Unsupported model_name={model_name!r}")


def _build_layer(model_name: str, impl: str, calls: list[dict[str, object]], *, value_heads: int = 16):
    from tests.models.compare import eager_ops_config

    config = _make_config(model_name, value_heads=value_heads)
    as_veomni_config(config, validate=False)._set_ops_implementation(eager_ops_config())
    if model_name == "qwen3_5":
        layer = Qwen3_5GatedDeltaNet(config, layer_idx=0)
    elif model_name == "qwen3_5_moe":
        layer = Qwen3_5MoeGatedDeltaNet(config, layer_idx=0)
    elif model_name == "qwen4_exp":
        layer = Qwen4ExpTextGatedDeltaNet(config, layer_idx=0)
    else:
        raise ValueError(f"Unsupported model_name={model_name!r}")

    layer.veomni_causal_conv1d = _PassthroughConv1d(impl=impl)
    layer.veomni_chunk_gated_delta_rule = _RecordingGdnOp(impl=impl, calls=calls)
    return layer


@pytest.mark.parametrize("model_name", ["qwen3_5", "qwen3_5_moe", "qwen4_exp"])
@pytest.mark.parametrize("impl", ["flash_qla", "fla_npu", "fla", "eager"])
@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("ulysses", [False, True])
def test_gdn_grouped_heads_dispatch_contract(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    impl: str,
    packed: bool,
    ulysses: bool,
):
    """Assert which q/k head count each backend is handed.

    The kernel handles are stubbed on purpose: this covers the modeling-side
    dispatch decision, so running on CPU says nothing about whether a backend
    can resolve there. ``fla_npu`` is a real NPU pairing for Qwen3.5 as well;
    only the Qwen4-Exp config keeps q/k grouped for it today.
    """
    if ulysses and not packed:
        pytest.skip("Ulysses sequence parallelism uses packed cu_seq_lens_q")
    if ulysses and model_name == "qwen4_exp" and impl == "eager":
        pytest.skip("Qwen4-Exp Ulysses/CP requires non-eager GatedDeltaNet kernels")

    calls: list[dict[str, object]] = []
    layer = _build_layer(model_name, impl, calls)

    if ulysses:
        fake_ps = SimpleNamespace(
            ulysses_enabled=True,
            ulysses_size=2,
            ulysses_rank=0,
            ulysses_group=object(),
            cp_enabled=False,
            cp_size=1,
            cp_rank=0,
            cp_group=None,
            sp_enabled=True,
            sp_size=2,
            sp_rank=0,
            sp_group=object(),
        )

        def scatter_heads(x, seq_dim, head_dim, group=None):
            return torch.chunk(x, 2, dim=head_dim)[0].repeat(1, 2, *([1] * (x.ndim - 2)))

        def scatter_seq(x, head_dim, seq_dim, group=None):
            return torch.chunk(x, 2, dim=seq_dim)[0].repeat(1, 1, 2, 1)

        coalesced_calls = []

        def coalesced_heads(q, k, v, beta, decay, group):
            coalesced_calls.append(True)
            return tuple(scatter_heads(value, seq_dim=1, head_dim=2, group=group) for value in (q, k, v, beta, decay))

        monkeypatch.setattr(
            f"veomni.models.transformers.{model_name}.modeling_{model_name}.coalesced_gather_aligned",
            coalesced_heads,
        )

        if model_name == "qwen3_5":
            monkeypatch.setattr(
                "veomni.models.transformers.qwen3_5.modeling_qwen3_5.get_parallel_state",
                lambda: fake_ps,
            )
            monkeypatch.setattr(
                "veomni.models.transformers.qwen3_5.modeling_qwen3_5.gather_seq_scatter_heads",
                scatter_heads,
            )
            monkeypatch.setattr(
                "veomni.models.transformers.qwen3_5.modeling_qwen3_5.gather_heads_scatter_seq",
                scatter_seq,
            )
        elif model_name == "qwen3_5_moe":
            monkeypatch.setattr(
                "veomni.models.transformers.qwen3_5_moe.modeling_qwen3_5_moe.get_parallel_state",
                lambda: fake_ps,
            )
            monkeypatch.setattr(
                "veomni.models.transformers.qwen3_5_moe.modeling_qwen3_5_moe.gather_seq_scatter_heads",
                scatter_heads,
            )
            monkeypatch.setattr(
                "veomni.models.transformers.qwen3_5_moe.modeling_qwen3_5_moe.gather_heads_scatter_seq",
                scatter_seq,
            )
        elif model_name == "qwen4_exp":
            monkeypatch.setattr(
                "veomni.models.transformers.qwen4_exp.modeling_qwen4_exp.get_parallel_state",
                lambda: fake_ps,
            )
            monkeypatch.setattr(
                "veomni.models.transformers.qwen4_exp.modeling_qwen4_exp.gather_seq_scatter_heads",
                scatter_heads,
            )
            monkeypatch.setattr(
                "veomni.models.transformers.qwen4_exp.modeling_qwen4_exp.gather_heads_scatter_seq",
                scatter_seq,
            )
    else:
        assert not qwen3_5_get_parallel_state().ulysses_enabled
        assert not qwen3_5_moe_get_parallel_state().ulysses_enabled
        assert not qwen4_exp_get_parallel_state().sp_enabled

    hidden_states = torch.randn(1, 3 if ulysses else 6, 64, requires_grad=True)
    cu_seq_lens_q = torch.tensor([0, 3, 6], dtype=torch.int32) if packed else None
    out = layer(hidden_states, cu_seq_lens_q=cu_seq_lens_q)
    if ulysses:
        assert len(coalesced_calls) == 1
    out.sum().backward()

    expected_calls = 2 if (model_name == "qwen4_exp" and packed and impl == "eager" and not ulysses) else 1
    assert len(calls) == expected_calls
    local_k_heads = 2 if ulysses else 4
    local_v_heads = 8 if ulysses else 16
    grouped_qk = impl == "flash_qla" or (impl == "fla_npu" and model_name == "qwen4_exp")
    expected_qk_heads = local_k_heads if grouped_qk else local_v_heads

    for call in calls:
        expected_seq_len = 3 if expected_calls == 2 else 6
        assert call["q_shape"] == (1, expected_seq_len, expected_qk_heads, 8)
        assert call["k_shape"] == (1, expected_seq_len, expected_qk_heads, 8)
        assert call["v_shape"] == (1, expected_seq_len, local_v_heads, 8)
        assert call["q_contiguous"] is True
        assert call["k_contiguous"] is True
        assert call["v_contiguous"] is True
        assert call["g_shape"] == (1, expected_seq_len, local_v_heads)
        assert call["beta_shape"] == (1, expected_seq_len, local_v_heads)


@pytest.mark.parametrize("ratio", [2, 4, 5, 8])
def test_qwen4_fla_npu_expands_unsupported_grouped_ratios(ratio):
    calls: list[dict[str, object]] = []
    layer = _build_layer("qwen4_exp", "fla_npu", calls, value_heads=4 * ratio)
    output = layer(torch.randn(1, 6, 64, requires_grad=True))
    output.sum().backward()
    assert len(calls) == 1
    expected_heads = 4 if ratio <= 4 else 4 * ratio
    assert calls[0]["q_shape"] == (1, 6, expected_heads, 8)
    assert calls[0]["k_shape"] == (1, 6, expected_heads, 8)
    assert calls[0]["v_shape"] == (1, 6, 4 * ratio, 8)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("ratio", [5, 8])
def test_qwen4_fla_npu_expanded_ratio_preserves_outputs_and_gradients(ratio, packed):
    class DifferentiableGdn:
        def __init__(self, impl):
            self.impl = impl
            self.query = None
            self.key = None

        def __call__(self, query, key, value, g, beta, *args, **kwargs):
            assert query.shape == key.shape == value.shape
            query.retain_grad()
            key.retain_grad()
            self.query, self.key = query, key
            return value + query * key + (g + beta).unsqueeze(-1), None

    candidate = _build_layer("qwen4_exp", "fla_npu", [], value_heads=4 * ratio)
    reference = _build_layer("qwen4_exp", "fla", [], value_heads=4 * ratio)
    reference.load_state_dict(candidate.state_dict())
    candidate.veomni_chunk_gated_delta_rule = DifferentiableGdn("fla_npu")
    reference.veomni_chunk_gated_delta_rule = DifferentiableGdn("fla")
    x = torch.randn(1, 6, 64)
    inputs = [x.clone().requires_grad_(), x.clone().requires_grad_()]
    boundaries = torch.tensor([0, 3, 6], dtype=torch.int32) if packed else None
    outputs = [layer(value, cu_seq_lens_q=boundaries) for layer, value in zip((candidate, reference), inputs)]
    torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
    for output in outputs:
        output.square().sum().backward()
    torch.testing.assert_close(inputs[0].grad, inputs[1].grad, atol=0, rtol=0)
    for actual, expected in zip(candidate.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, atol=0, rtol=0)
    assert candidate.veomni_chunk_gated_delta_rule.query.grad.abs().sum() > 0
    assert candidate.veomni_chunk_gated_delta_rule.key.grad.abs().sum() > 0


@pytest.mark.launch_plan(
    provider=lambda context: LaunchSpec(device="accelerator" if context.capabilities.backend == "npu" else "cpu")
)
@pytest.mark.parametrize("packed", [False, True])
def test_qwen4_native_fla_npu_expands_unsupported_ratio(packed):
    from tests.models.compare import eager_ops_config

    caps = runner_capabilities()
    if caps.backend != "npu" or not caps.devices:
        if os.environ.get("VEOMNI_REQUIRE_NPU_TESTS") == "1":
            pytest.fail("Qwen4-Exp fla_npu dispatch requires an Ascend NPU")
        pytest.skip("requires an Ascend NPU")
    if os.environ.get("VEOMNI_REQUIRE_NPU_TESTS") == "1":
        import fla_npu  # noqa: F401
    else:
        pytest.importorskip("fla_npu")

    torch.manual_seed(0)
    config = _make_config("qwen4_exp", value_heads=10)
    config.linear_num_key_heads = 2
    config.linear_key_head_dim = config.linear_value_head_dim = 128
    ops = eager_ops_config()
    ops.chunk_gated_delta_rule_implementation = "fla_npu"
    as_veomni_config(config, validate=False)._set_ops_implementation(ops)
    candidate = Qwen4ExpTextGatedDeltaNet(config, layer_idx=0).to("npu", dtype=torch.bfloat16)
    reference = deepcopy(candidate)
    native_op = candidate.veomni_chunk_gated_delta_rule

    class ExpandedReference:
        # Select the grouped modeling branch, then expand Q/K independently
        # before invoking the same real kernel as the candidate.
        impl = "flash_qla"

        def __call__(self, query, key, *args, **kwargs):
            assert query.shape[2] == key.shape[2] == 2
            expanded = [tensor.unsqueeze(3).expand(-1, -1, -1, 5, -1).flatten(2, 3) for tensor in (query, key)]
            return native_op(*expanded, *args, **kwargs)

    reference.veomni_chunk_gated_delta_rule = ExpandedReference()
    boundaries = torch.tensor([0, 128, 224], dtype=torch.int32, device="npu") if packed else None
    x = torch.randn(1, 224, config.hidden_size, dtype=torch.bfloat16, device="npu")
    x_candidate, x_reference = (x.clone().requires_grad_() for _ in range(2))
    actual = candidate(x_candidate, cu_seq_lens_q=boundaries)
    expected = reference(x_reference, cu_seq_lens_q=boundaries)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(x_candidate.grad, x_reference.grad, atol=GDN_NPU_ATOL, rtol=GDN_NPU_RTOL)
    for param, ref_param in zip(candidate.parameters(), reference.parameters(), strict=True):
        assert param.grad is not None and ref_param.grad is not None
        torch.testing.assert_close(param.grad, ref_param.grad, atol=GDN_NPU_ATOL, rtol=GDN_NPU_RTOL)
    for grad in candidate.in_proj_qkv.weight.grad[: 2 * candidate.key_dim].split(candidate.key_dim):
        assert torch.count_nonzero(grad) > 0


def test_gdn_precomputed_states_always_expand_qk_heads(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[dict[str, object]] = []
    layer = _build_layer("qwen4_exp", "flash_qla", calls)

    recurrent_calls: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

    def fake_recurrent(query, key, value, g, beta, initial_state, output_final_state, **kwargs):
        recurrent_calls.append((tuple(query.shape), tuple(key.shape), tuple(value.shape)))
        return value, initial_state

    monkeypatch.setattr(
        "veomni.models.transformers.qwen4_exp.modeling_qwen4_exp.causal_conv1d_update",
        lambda x, conv_state, weight, bias=None, activation=None: x,
    )
    monkeypatch.setattr(
        "veomni.models.transformers.qwen4_exp.modeling_qwen4_exp.torch_recurrent_gated_delta_rule",
        fake_recurrent,
    )

    cache_params = SimpleNamespace(
        has_previous_state=lambda layer_idx, state_idx=0: True,
        increase_count=lambda layer_idx, state_idx=0: None,
        update_recurrent_state=lambda state, layer_idx: None,
        layers=[
            SimpleNamespace(
                record_past=False,
                conv_states=[torch.zeros(1, 192, 4)],
                recurrent_states=[torch.zeros(1, 16, 8, 8)],
            )
        ],
    )
    hidden_states = torch.randn(1, 1, 64)
    _ = layer(
        hidden_states,
        cache_params=cache_params,
        cache_position=torch.tensor([1]),
        cu_seq_lens_q=None,
    )
    assert len(calls) == 0
    assert recurrent_calls == [((1, 1, 16, 8), (1, 1, 16, 8), (1, 1, 16, 8))]
