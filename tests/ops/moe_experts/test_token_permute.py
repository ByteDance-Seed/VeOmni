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

"""Tests for paired ``moe_token_permute`` / ``moe_token_unpermute`` ops and shared EP integration."""

from __future__ import annotations

import sys
import types
from unittest import mock

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.distributed.moe import moe_layer
from veomni.distributed.moe.moe_utils import generate_weights_idx, permute, unpermute
from veomni.ops import OP_REGISTRY, VeomniOp
from veomni.ops.kernels.moe_experts.shared import token_permute
from veomni.utils.device import IS_NPU_AVAILABLE


def _ref_npu_permute(tokens: torch.Tensor, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch behavioral model of ``torch_npu.npu_moe_token_permute`` for CPU tests."""
    num_tokens, top_k = indices.shape
    flat_indices = indices.reshape(-1)
    order = torch.argsort(flat_indices, stable=True)
    source_tokens = torch.div(order, top_k, rounding_mode="floor")
    permuted = tokens.index_select(0, source_tokens)
    row_ids_map = torch.empty(order.numel(), device=order.device, dtype=torch.int32)
    row_ids_map[order] = torch.arange(order.numel(), device=order.device, dtype=torch.int32)
    return permuted, row_ids_map


def _ref_npu_unpermute(permuted: torch.Tensor, row_ids_map: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch behavioral model of ``torch_npu.npu_moe_token_unpermute`` for CPU tests."""
    num_tokens, top_k = probs.shape
    gathered = permuted.index_select(0, row_ids_map.to(torch.long)).view(num_tokens, top_k, permuted.shape[1])
    return (gathered * probs.unsqueeze(-1)).float().sum(dim=1).to(permuted.dtype)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_token_permute_registration_and_requirement():
    """Both paired ops register ``eager`` and ``torch_npu`` and fail explicitly off NPU."""
    for op_name in ("moe_token_permute", "moe_token_unpermute"):
        assert {"eager", "torch_npu"} <= set(OP_REGISTRY.list_registered(op_name, "standard"))
        if not IS_NPU_AVAILABLE:
            with pytest.raises(RuntimeError):
                VeomniOp(op_name, "standard", "torch_npu")


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("duplicate_slots", [False, True], ids=["distinct", "duplicate-hash-slots"])
@pytest.mark.parametrize(
    "token_dtype,weight_dtype",
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ],
)
def test_token_permute_eager_matches_routing_map_reference(duplicate_slots, token_dtype, weight_dtype):
    """``moe_token_{permute,unpermute}(eager)`` reproduces ``moe_utils.{permute,unpermute}`` bit-for-bit."""
    torch.manual_seed(42)
    num_tokens, num_experts, top_k, hidden_dim = 19, 8, 4, 24
    logits = torch.randn(num_tokens, num_experts)
    _, selected = torch.topk(logits, top_k, dim=-1)
    if duplicate_slots:
        selected[::2, 1] = selected[::2, 0]
        selected[1::3, 3] = selected[1::3, 2]
    probs = torch.softmax(torch.randn(num_tokens, top_k), dim=-1).to(weight_dtype)
    hidden = torch.randn(num_tokens, hidden_dim, dtype=token_dtype)
    expert_scales = torch.randn(num_experts, hidden_dim, dtype=token_dtype)
    grad_out = torch.randn(num_tokens, hidden_dim, dtype=token_dtype)

    # Direct moe_utils reference
    ref_h = hidden.detach().clone().requires_grad_(True)
    ref_w = probs.detach().clone().requires_grad_(True)
    expert_mask = torch.nn.functional.one_hot(selected, num_classes=num_experts).permute(2, 1, 0)
    routing_map = expert_mask.sum(dim=1)
    ref_counts = expert_mask.any(dim=1).sum(dim=1)
    ref_perm, ref_map = permute(ref_h, routing_map, top_k)
    ref_expert_ids = torch.repeat_interleave(torch.arange(num_experts), ref_counts)
    ref_processed = ref_perm * expert_scales[ref_expert_ids]
    weights_idx = generate_weights_idx(ref_w, selected, num_experts)
    ref_out = unpermute(ref_processed, weights_idx, ref_h.shape, ref_map, routing_map, top_k)
    ref_out.backward(grad_out)

    # Registered moe_token_permute / moe_token_unpermute eager path
    act_h = hidden.detach().clone().requires_grad_(True)
    act_w = probs.detach().clone().requires_grad_(True)
    perm_op = VeomniOp("moe_token_permute", "standard", "eager")
    unperm_op = VeomniOp("moe_token_unpermute", "standard", "eager")
    act_perm, act_map, act_routing_map = perm_op(act_h, selected, num_experts=num_experts)
    act_processed = act_perm * expert_scales[ref_expert_ids]
    act_out = unperm_op(
        act_processed,
        act_map,
        act_w,
        selected_experts=selected,
        routing_map=act_routing_map,
        num_experts=num_experts,
    )
    act_out.backward(grad_out)

    assert act_out.dtype == token_dtype
    assert act_h.grad.dtype == token_dtype
    assert act_w.grad.dtype == weight_dtype
    torch.testing.assert_close(act_out, ref_out, rtol=0, atol=0)
    torch.testing.assert_close(act_h.grad, ref_h.grad, rtol=0, atol=0)
    torch.testing.assert_close(act_w.grad, ref_w.grad, rtol=0, atol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_token_permute_empty_and_validation():
    """Empty inputs preserve autograd and invalid shapes fail loudly."""
    perm_op = VeomniOp("moe_token_permute", "standard", "eager")
    unperm_op = VeomniOp("moe_token_unpermute", "standard", "eager")

    x0 = torch.empty(0, 8, dtype=torch.bfloat16, requires_grad=True)
    idx0 = torch.empty(0, 2, dtype=torch.int64)
    w0 = torch.empty(0, 2, dtype=torch.float32, requires_grad=True)
    p0, map0, rmap0 = perm_op(x0, idx0, num_experts=4)
    assert p0.shape == (0, 8) and map0.shape == (0,)
    out0 = unperm_op(p0, map0, w0, selected_experts=idx0, routing_map=rmap0, num_experts=4)
    assert out0.shape == (0, 8) and out0.dtype == torch.bfloat16 and out0.requires_grad
    out0.sum().backward()
    assert x0.grad is not None and w0.grad is not None

    with pytest.raises(ValueError, match="2-D"):
        perm_op(torch.zeros(4, 8), torch.zeros(4, dtype=torch.long), num_experts=4)
    with pytest.raises(ValueError, match="mismatch"):
        perm_op(torch.zeros(4, 8), torch.zeros(3, 2, dtype=torch.long), num_experts=4)
    with pytest.raises(ValueError, match="requires"):
        unperm_op(torch.zeros(6, 8), torch.zeros(6, dtype=torch.int32), torch.zeros(3, 2))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_torch_npu_wrappers_cast_indices_and_probs(monkeypatch):
    """``torch_npu`` wrappers cast indices to int32, align probs dtype, and handle empty inputs."""
    seen: dict[str, object] = {}
    npu_mod = types.ModuleType("torch_npu")

    def fake_permute(tokens, indices):
        seen["permute_idx_dtype"] = indices.dtype
        return _ref_npu_permute(tokens, indices)

    def fake_unpermute(permuted_tokens, row_ids_map, probs=None):
        seen["unpermute_probs_dtype"] = probs.dtype
        return _ref_npu_unpermute(permuted_tokens, row_ids_map, probs)

    npu_mod.npu_moe_token_permute = fake_permute
    npu_mod.npu_moe_token_unpermute = fake_unpermute
    monkeypatch.setitem(sys.modules, "torch_npu", npu_mod)

    x = torch.randn(5, 6, dtype=torch.bfloat16, requires_grad=True)
    idx = torch.randint(0, 4, (5, 2), dtype=torch.int64)
    w = torch.softmax(torch.randn(5, 2), dim=-1).requires_grad_(True)

    p, row_ids_map, routing_map = token_permute.permute_torch_npu(x, idx)
    assert routing_map is None
    out = token_permute.unpermute_torch_npu(p, row_ids_map, w)
    out.sum().backward()

    assert seen["permute_idx_dtype"] == torch.int32
    assert seen["unpermute_probs_dtype"] == torch.bfloat16
    assert out.dtype == torch.bfloat16
    assert x.grad is not None and x.grad.dtype == torch.bfloat16
    assert w.grad is not None and w.grad.dtype == torch.float32

    # Empty inputs skip vendor kernel calls while keeping autograd intact.
    npu_mod.npu_moe_token_permute = lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not run"))
    npu_mod.npu_moe_token_unpermute = lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not run"))
    x0 = torch.empty(0, 6, dtype=torch.bfloat16, requires_grad=True)
    idx0 = torch.empty(0, 2, dtype=torch.int64)
    w0 = torch.empty(0, 2, dtype=torch.float32, requires_grad=True)
    p0, map0, rmap0 = token_permute.permute_torch_npu(x0, idx0)
    assert rmap0 is None
    out0 = token_permute.unpermute_torch_npu(p0, map0, w0)
    out0.sum().backward()
    assert x0.grad is not None and w0.grad is not None


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_dispatch_to_ep_class_torch_npu_skips_one_hot_and_matches_eager(monkeypatch):
    """``dispatch_to_ep_class(..., token_permute_impl='torch_npu')`` uses bincount and matches default eager."""
    torch.manual_seed(7)
    num_experts, top_k, hidden_dim, num_tokens = 4, 2, 8, 6
    hidden = torch.randn(num_tokens, hidden_dim)
    # Includes repeated expert slots (hash routing) to verify bincount + unpermute parity.
    selected = torch.tensor([[0, 1], [1, 1], [2, 3], [0, 3], [2, 2], [3, 0]], dtype=torch.long)
    routing = torch.softmax(torch.randn(num_tokens, top_k), dim=-1)
    expert_scales = torch.randn(num_experts, hidden_dim)

    npu_mod = types.ModuleType("torch_npu")
    npu_mod.npu_moe_token_permute = _ref_npu_permute
    npu_mod.npu_moe_token_unpermute = lambda p, m, probs=None: _ref_npu_unpermute(p, m, probs)
    monkeypatch.setitem(sys.modules, "torch_npu", npu_mod)

    class _SingleRankGroup:
        def size(self):
            return 1

    def fake_all_gather(out, inp, group=None):
        out.copy_(inp.unsqueeze(0))

    def fake_all_to_all(group, x, output_splits, input_splits):
        assert sum(input_splits) == x.shape[0]
        assert sum(output_splits) == x.shape[0]
        return x

    def expert_math(tokens, cumsum, scales):
        counts = moe_layer.cumsum_to_counts(cumsum)
        expert_ids = torch.repeat_interleave(torch.arange(num_experts), counts)
        return tokens * scales[expert_ids]

    import veomni.ops as ops_pkg

    real_veomni_op = ops_pkg.VeomniOp

    def stub_veomni_op(op, variant, impl):
        if op == "moe_token_permute" and impl == "torch_npu":
            return token_permute.permute_torch_npu
        if op == "moe_token_unpermute" and impl == "torch_npu":
            return token_permute.unpermute_torch_npu
        return real_veomni_op(op, variant, impl)

    group = _SingleRankGroup()
    with (
        mock.patch.object(moe_layer, "get_parallel_state", lambda: mock.MagicMock(ep_group=group)),
        mock.patch.object(moe_layer.dist, "get_rank", lambda _g: 0),
        mock.patch.object(moe_layer.dist, "all_gather_into_tensor", fake_all_gather),
        mock.patch.object(moe_layer, "all_to_all", fake_all_to_all),
        mock.patch.object(ops_pkg, "VeomniOp", stub_veomni_op),
    ):
        # Default path (token_permute_impl='eager') must never call torch_npu ops.
        ref_h = hidden.clone().requires_grad_(True)
        ref_w = routing.clone().requires_grad_(True)
        with mock.patch.object(
            token_permute, "permute_torch_npu", side_effect=AssertionError("default path must not call torch_npu")
        ):
            ref_out = moe_layer.dispatch_to_ep_class(expert_math, num_experts, ref_w, selected, ref_h, expert_scales)
            grad = torch.randn_like(ref_out)
            ref_out.backward(grad)

        # torch_npu path must skip F.one_hot, use bincount, and match numerically.
        act_h = hidden.clone().requires_grad_(True)
        act_w = routing.clone().requires_grad_(True)
        with mock.patch.object(
            torch.nn.functional, "one_hot", side_effect=AssertionError("torch_npu path must skip one_hot")
        ):
            act_out = moe_layer.dispatch_to_ep_class(
                expert_math,
                num_experts,
                act_w,
                selected,
                act_h,
                expert_scales,
                token_permute_impl="torch_npu",
            )
            act_out.backward(grad)

    torch.testing.assert_close(act_out, ref_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(act_h.grad, ref_h.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(act_w.grad, ref_w.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_fused_npu_ep_callers_pass_torch_npu_token_permute_impl(monkeypatch):
    """All three Ascend ``fused_npu`` EP entry points opt into ``token_permute_impl='torch_npu'``."""
    from veomni.ops.kernels.moe_experts.kimi_k3 import npu_situ_gemm
    from veomni.ops.kernels.moe_experts.standard import npu as standard_npu
    from veomni.ops.kernels.moe_experts_lora import helper as lora_helper

    seen: list[str | None] = []

    def fake_dispatch(*args, **kwargs):
        seen.append(kwargs.get("token_permute_impl"))
        return args[4]

    import veomni.distributed.moe as moe_pkg

    monkeypatch.setattr(moe_layer, "dispatch_to_ep_class", fake_dispatch)
    monkeypatch.setattr(moe_pkg, "dispatch_to_ep_class", fake_dispatch)
    monkeypatch.setattr(standard_npu, "dispatch_to_ep_class", fake_dispatch)
    monkeypatch.setattr(npu_situ_gemm, "dispatch_to_ep_class", fake_dispatch)
    monkeypatch.setattr(moe_layer, "expert_parallel_size", lambda: 2)
    monkeypatch.setattr(moe_pkg, "expert_parallel_size", lambda: 2)

    hidden = torch.randn(4, 8, dtype=torch.bfloat16)
    routing = torch.softmax(torch.randn(4, 2), dim=-1)
    selected = torch.randint(0, 4, (4, 2))
    fc1 = torch.randn(2, 16, 8, dtype=torch.bfloat16)
    fc2 = torch.randn(2, 8, 8, dtype=torch.bfloat16)

    standard_npu.npu_ep_fused_moe_forward(4, routing, selected, hidden, None, None, fc2, fc1)
    npu_situ_gemm.npu_situ_ep_fused_moe_forward(4, routing, selected, hidden, None, None, fc2, fc1)
    lora_helper.npu_ep_forward(4, routing, selected, hidden, fc1, fc2, lambda x, c: x, lambda x, c: x)

    assert seen == ["torch_npu", "torch_npu", "torch_npu"]


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=1))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="Requires Ascend NPU runtime")
def test_token_permute_torch_npu_matches_eager_on_npu():
    """On Ascend NPU hardware, ``torch_npu`` matches ``eager`` forward and backward."""
    device = torch.device("npu")
    torch.manual_seed(123)
    num_tokens, num_experts, top_k, hidden_dim = 32, 8, 2, 64
    hidden = torch.randn(num_tokens, hidden_dim, device=device, dtype=torch.bfloat16)
    selected = torch.randint(0, num_experts, (num_tokens, top_k), device=device, dtype=torch.int64)
    probs = torch.softmax(torch.randn(num_tokens, top_k, device=device, dtype=torch.float32), dim=-1).to(
        torch.bfloat16
    )
    grad_out = torch.randn_like(hidden)

    npu_perm = VeomniOp("moe_token_permute", "standard", "torch_npu")
    npu_unperm = VeomniOp("moe_token_unpermute", "standard", "torch_npu")
    eager_perm = VeomniOp("moe_token_permute", "standard", "eager")
    eager_unperm = VeomniOp("moe_token_unpermute", "standard", "eager")

    x_npu = hidden.clone().requires_grad_(True)
    w_npu = probs.clone().requires_grad_(True)
    p_npu, m_npu, _ = npu_perm(x_npu, selected, num_experts=num_experts)
    out_npu = npu_unperm(p_npu, m_npu, w_npu, selected_experts=selected, num_experts=num_experts)
    out_npu.backward(grad_out)

    x_ref = hidden.clone().requires_grad_(True)
    w_ref = probs.clone().requires_grad_(True)
    p_ref, m_ref, rmap_ref = eager_perm(x_ref, selected, num_experts=num_experts)
    out_ref = eager_unperm(
        p_ref,
        m_ref,
        w_ref,
        selected_experts=selected,
        routing_map=rmap_ref,
        num_experts=num_experts,
    )
    out_ref.backward(grad_out)

    torch.testing.assert_close(out_npu, out_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(x_npu.grad, x_ref.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(w_npu.grad, w_ref.grad, rtol=2e-2, atol=2e-2)
