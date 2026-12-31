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

"""RoPE eager vs HF, and fused impls vs eager."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint
from transformers.models.deepseek_v3.modeling_deepseek_v3 import apply_rotary_pos_emb_interleave as hf_interleave_rope
from transformers.models.deepseek_v4.modeling_deepseek_v4 import apply_rotary_pos_emb as hf_dsv4_rope
from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_rotary_pos_emb as hf_apply_rope
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb as hf_full_rope
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb as hf_partial_rope
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision as hf_vision_rope

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.ops.tol import (
    EAGER_ATOL,
    EAGER_GRAD_ATOL,
    EAGER_GRAD_RTOL,
    EAGER_RTOL,
    ROPE_FUSED_ATOL,
    ROPE_FUSED_GRAD_ATOL,
    ROPE_FUSED_GRAD_RTOL,
    ROPE_FUSED_RTOL,
    ROPE_NPU_ATOL,
    ROPE_NPU_PROD_BF16_ATOL,
    ROPE_NPU_PROD_FP16_ATOL,
    ROPE_NPU_RTOL,
)
from tests.ops.utils import make_grad_leaves
from veomni.ops import resolve_op
from veomni.ops.registry import OpEntry
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE


def hf_mrope(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor, mrope_section, unsqueeze_dim: int = 1):
    """Reference multimodal RoPE, rebuilt from transformers 5.24.1 primitives.

    transformers 5.23.0 deleted ``apply_multimodal_rotary_pos_emb``. The T/H/W
    channel remix now lives in ``Qwen2VLRotaryEmbedding.recomposition_frequencies``
    (``cat([m[i % 3] for i, m in enumerate(freq.split(section, dim=-1))])``) and
    the rotation is the generic ``apply_rotary_pos_emb``. Composing exactly those
    two keeps this a parity check against upstream rather than a copy of the
    pre-5.23 helper.
    """
    # HF's ``mrope_section * 2`` repeats the three axis widths (4, 2, 2 -> 4, 2, 2, 4, 2, 2)
    # to cover the ``cat(freqs, freqs)`` last dim. It is repetition, not doubling of each width.
    sections = list(mrope_section) * 2
    mixed = torch.cat([m[i % 3] for i, m in enumerate(cos.split(sections, dim=-1))], dim=-1)
    mixed_sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(sections, dim=-1))], dim=-1)
    return hf_apply_rope(q, k, mixed, mixed_sin, unsqueeze_dim=unsqueeze_dim)


def _wan_reference_rope_apply(x: Tensor, freqs: Tensor, head_dim: int) -> Tensor:
    """Wan2.1 reference RoPE. transformers has no Wan.

    Copied from https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/model.py ``rope_apply``:
    ``view_as_complex(x.float64.reshape(..., 2)) * freqs`` then ``view_as_real``.
    Upstream already receives ``[S, N, D]`` per sample. This only unpacks VeOmni's
    packed ``[B, S, N*D]``.
    """
    x = x.reshape(*x.shape[:2], -1, head_dim)
    x_c = torch.view_as_complex(x.to(torch.float64).reshape(*x.shape[:3], -1, 2))
    return torch.view_as_real(x_c * freqs).flatten(2).to(x.dtype)


def _assert_pair(left: tuple[Tensor, Tensor], right: tuple[Tensor, Tensor], *, atol: float, rtol: float) -> None:
    assert torch.allclose(left[0], right[0], atol=atol, rtol=rtol)
    assert torch.allclose(left[1], right[1], atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    ("variant", "head_dim", "rotary_dim", "reference"),
    (
        ("full", 64, 64, hf_full_rope),
        ("partial", 128, 64, hf_partial_rope),
    ),
)
def test_text_eager_matches_hf(variant: str, head_dim: int, rotary_dim: int, reference):
    torch.manual_seed(0)
    q = torch.randn(2, 8, 16, head_dim, dtype=torch.float32, requires_grad=True)
    k = torch.randn(2, 4, 16, head_dim, dtype=torch.float32, requires_grad=True)
    cos = torch.randn(2, 16, rotary_dim, dtype=torch.float32)
    sin = torch.randn(2, 16, rotary_dim, dtype=torch.float32)

    q_h, k_h = make_grad_leaves(q, k)
    out_h = reference(q_h, k_h, cos, sin, unsqueeze_dim=1)

    q_e, k_e = make_grad_leaves(q, k)
    out_e = resolve_op("rope", variant, "eager").wrapper(q_e, k_e, cos, sin, unsqueeze_dim=1)
    _assert_pair(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = (torch.randn_like(out_e[0]), torch.randn_like(out_e[1]))
    torch.autograd.backward(out_h, go)
    torch.autograd.backward(out_e, go)
    assert torch.allclose(q_e.grad, q_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(k_e.grad, k_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_vision_eager_matches_hf(dtype: torch.dtype):
    torch.manual_seed(0)
    q = torch.randn(16, 8, 64, dtype=dtype, requires_grad=True)
    k = torch.randn(16, 8, 64, dtype=dtype, requires_grad=True)
    cos = torch.randn(16, 64, dtype=dtype)
    sin = torch.randn(16, 64, dtype=dtype)

    q_h, k_h = make_grad_leaves(q, k)
    out_h = hf_vision_rope(q_h, k_h, cos, sin)

    q_e, k_e = make_grad_leaves(q, k)
    out_e = resolve_op("rope", "full", "eager").wrapper(q_e, k_e, cos, sin)
    _assert_pair(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = (torch.randn_like(out_e[0]), torch.randn_like(out_e[1]))
    torch.autograd.backward(out_h, go)
    torch.autograd.backward(out_e, go)
    assert torch.allclose(q_e.grad, q_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(k_e.grad, k_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.parametrize("unsqueeze_dim", (1, 2))
def test_interleave_eager_matches_hf(unsqueeze_dim: int):
    torch.manual_seed(0)
    if unsqueeze_dim == 1:
        q = torch.randn(2, 8, 16, 64, dtype=torch.float32, requires_grad=True)
        k = torch.randn(2, 1, 16, 64, dtype=torch.float32, requires_grad=True)
        cos = torch.randn(2, 16, 64, dtype=torch.float32)
        sin = torch.randn(2, 16, 64, dtype=torch.float32)
    else:
        q = torch.randn(2, 16, 8, 64, dtype=torch.float32, requires_grad=True)
        k = torch.randn(2, 16, 1, 64, dtype=torch.float32, requires_grad=True)
        cos = torch.randn(2, 16, 64, dtype=torch.float32)
        sin = torch.randn(2, 16, 64, dtype=torch.float32)

    q_h, k_h = make_grad_leaves(q, k)
    out_h = hf_interleave_rope(q_h, k_h, cos, sin, unsqueeze_dim=unsqueeze_dim)

    q_e, k_e = make_grad_leaves(q, k)
    out_e = resolve_op("rope", "interleave", "eager").wrapper(q_e, k_e, cos, sin, unsqueeze_dim=unsqueeze_dim)
    _assert_pair(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = (torch.randn_like(out_e[0]), torch.randn_like(out_e[1]))
    torch.autograd.backward(out_h, go)
    torch.autograd.backward(out_e, go)
    assert torch.allclose(q_e.grad, q_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(k_e.grad, k_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_mrope_eager_matches_hf():
    torch.manual_seed(0)
    mrope_section = [4, 2, 2]
    q = torch.randn(2, 8, 16, 16, dtype=torch.float32, requires_grad=True)
    k = torch.randn(2, 4, 16, 16, dtype=torch.float32, requires_grad=True)
    cos = torch.randn(3, 2, 16, 16, dtype=torch.float32)
    sin = torch.randn(3, 2, 16, 16, dtype=torch.float32)

    q_h, k_h = make_grad_leaves(q, k)
    out_h = hf_mrope(q_h, k_h, cos, sin, mrope_section, unsqueeze_dim=1)

    q_e, k_e = make_grad_leaves(q, k)
    out_e = resolve_op("rope", "mrope", "eager").wrapper(
        q_e, k_e, cos, sin, unsqueeze_dim=1, mrope_section=mrope_section
    )
    _assert_pair(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = (torch.randn_like(out_e[0]), torch.randn_like(out_e[1]))
    torch.autograd.backward(out_h, go)
    torch.autograd.backward(out_e, go)
    assert torch.allclose(q_e.grad, q_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(k_e.grad, k_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.parametrize("kind", ("full", "partial", "vision", "interleave", "mrope"))
@pytest.mark.parametrize(
    ("cos_requires_grad", "sin_requires_grad"),
    ((True, False), (False, True), (True, True)),
)
def test_eager_rope_table_gradients_match_hf(kind: str, cos_requires_grad: bool, sin_requires_grad: bool):
    torch.manual_seed(1)
    if kind == "full":
        q = torch.randn(2, 3, 4, 8)
        k = torch.randn(2, 2, 4, 8)
        cos = torch.randn(2, 4, 8)
        sin = torch.randn(2, 4, 8)
        reference = hf_full_rope
        op = resolve_op("rope", "full", "eager").wrapper
        attrs = {"unsqueeze_dim": 1}
    elif kind == "partial":
        q = torch.randn(2, 3, 4, 12)
        k = torch.randn(2, 2, 4, 12)
        cos = torch.randn(2, 4, 8)
        sin = torch.randn(2, 4, 8)
        reference = hf_partial_rope
        op = resolve_op("rope", "partial", "eager").wrapper
        attrs = {"unsqueeze_dim": 1}
    elif kind == "interleave":
        q = torch.randn(2, 3, 4, 8)
        k = torch.randn(2, 2, 4, 8)
        cos = torch.randn(2, 4, 8)
        sin = torch.randn(2, 4, 8)
        reference = hf_interleave_rope
        op = resolve_op("rope", "interleave", "eager").wrapper
        attrs = {"unsqueeze_dim": 1}
    elif kind == "mrope":
        q = torch.randn(2, 3, 4, 16)
        k = torch.randn(2, 2, 4, 16)
        cos = torch.randn(3, 2, 4, 16)
        sin = torch.randn(3, 2, 4, 16)
        reference = hf_mrope
        op = resolve_op("rope", "mrope", "eager").wrapper
        attrs = {"unsqueeze_dim": 1, "mrope_section": [4, 2, 2]}
    else:
        q = torch.randn(4, 3, 8)
        k = torch.randn(4, 2, 8)
        cos = torch.randn(4, 8)
        sin = torch.randn(4, 8)
        reference = hf_vision_rope
        op = resolve_op("rope", "full", "eager").wrapper
        attrs = {}

    q_h, k_h = make_grad_leaves(q, k)
    q_e, k_e = make_grad_leaves(q, k)
    cos_h = cos.detach().clone().requires_grad_(cos_requires_grad)
    cos_e = cos.detach().clone().requires_grad_(cos_requires_grad)
    sin_h = sin.detach().clone().requires_grad_(sin_requires_grad)
    sin_e = sin.detach().clone().requires_grad_(sin_requires_grad)
    out_h = reference(q_h, k_h, cos_h, sin_h, **attrs)
    out_e = op(q_e, k_e, cos_e, sin_e, **attrs)

    grad = (torch.randn_like(out_h[0]), torch.randn_like(out_h[1]))
    torch.autograd.backward(out_h, grad)
    torch.autograd.backward(out_e, grad)

    torch.testing.assert_close(q_e.grad, q_h.grad)
    torch.testing.assert_close(k_e.grad, k_h.grad)
    assert (cos_e.grad is not None) == cos_requires_grad
    assert (sin_e.grad is not None) == sin_requires_grad
    if cos_requires_grad:
        torch.testing.assert_close(cos_e.grad, cos_h.grad)
    if sin_requires_grad:
        torch.testing.assert_close(sin_e.grad, sin_h.grad)


@pytest.mark.parametrize("kind", ("full", "partial", "vision", "interleave"))
def test_eager_rope_fixed_tables_do_not_save_inputs(kind: str):
    if kind == "vision":
        q = torch.randn(4, 3, 8, requires_grad=True)
        k = torch.randn(4, 2, 8, requires_grad=True)
        cos = torch.randn(4, 8)
        sin = torch.randn(4, 8)
        output = resolve_op("rope", "full", "eager").wrapper(q, k, cos, sin)
    else:
        head_dim = 12 if kind == "partial" else 8
        q = torch.randn(2, 3, 4, head_dim, requires_grad=True)
        k = torch.randn(2, 2, 4, head_dim, requires_grad=True)
        cos = torch.randn(2, 4, 8)
        sin = torch.randn(2, 4, 8)
        output = resolve_op("rope", kind, "eager").wrapper(q, k, cos, sin, unsqueeze_dim=1)

    saved_tensors = output[0].grad_fn.saved_tensors
    assert len(saved_tensors) == 2
    assert {id(tensor) for tensor in saved_tensors} == {id(cos), id(sin)}


@pytest.mark.parametrize("kind", ("full", "vision"))
def test_eager_full_rope_pins_saved_tables_to_q_dtype(kind: str):
    if kind == "vision":
        q = torch.randn(4, 3, 8, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(4, 2, 8, dtype=torch.bfloat16, requires_grad=True)
        cos = torch.randn(4, 8, dtype=torch.float32)
        sin = torch.randn(4, 8, dtype=torch.float32)
        output = resolve_op("rope", "full", "eager").wrapper(q, k, cos, sin)
    else:
        q = torch.randn(2, 3, 4, 8, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(2, 2, 4, 8, dtype=torch.bfloat16, requires_grad=True)
        cos = torch.randn(2, 4, 8, dtype=torch.float32)
        sin = torch.randn(2, 4, 8, dtype=torch.float32)
        output = resolve_op("rope", "full", "eager").wrapper(q, k, cos, sin, unsqueeze_dim=1)

    saved_cos, saved_sin = output[0].grad_fn.saved_tensors
    assert saved_cos.dtype == q.dtype
    assert saved_sin.dtype == q.dtype


@pytest.mark.parametrize("kind", ("full", "vision"))
def test_rope_accepts_compatible_optional_arguments(kind: str):
    position_ids = torch.arange(4).unsqueeze(0)
    if kind == "full":
        q = torch.randn(2, 3, 4, 8)
        k = torch.randn(2, 2, 4, 8)
        cos = torch.randn(2, 4, 8)
        sin = torch.randn(2, 4, 8)
        op = resolve_op("rope", "full", "eager").wrapper
    else:
        q = torch.randn(4, 3, 8)
        k = torch.randn(4, 2, 8)
        cos = torch.randn(4, 8)
        sin = torch.randn(4, 8)
        op = resolve_op("rope", "full", "eager").wrapper

    expected = op(q, k, cos, sin)
    keyword = op(q, k, cos, sin, position_ids=position_ids, unsqueeze_dim=1)
    positional = op(q, k, cos, sin, position_ids, 1)
    _assert_pair(keyword, expected, atol=0.0, rtol=0.0)
    _assert_pair(positional, expected, atol=0.0, rtol=0.0)


def test_partial_rope_accepts_positional_unsqueeze_dim():
    q = torch.randn(2, 3, 4, 12)
    k = torch.randn(2, 2, 4, 12)
    cos = torch.randn(2, 4, 8)
    sin = torch.randn(2, 4, 8)
    op = resolve_op("rope", "partial", "eager").wrapper
    _assert_pair(op(q, k, cos, sin, 1), op(q, k, cos, sin, unsqueeze_dim=1), atol=0.0, rtol=0.0)


@pytest.mark.parametrize(
    ("implementation", "layout"),
    (
        ("full_liger", "full"),
        ("full_npu", "full"),
        ("partial_liger", "partial"),
        ("partial_npu", "partial"),
        ("full_liger", "vision"),
        ("full_npu", "vision"),
    ),
)
def test_fused_rope_rows_fall_back_for_trainable_tables_before_vendor_import(implementation, layout):
    from veomni.ops.kernels.rope.full import eager as full_eager
    from veomni.ops.kernels.rope.full import liger_kernel as full_liger
    from veomni.ops.kernels.rope.full import torch_npu as full_npu
    from veomni.ops.kernels.rope.partial import eager as partial_eager
    from veomni.ops.kernels.rope.partial import liger_kernel as partial_liger
    from veomni.ops.kernels.rope.partial import torch_npu as partial_npu

    modules = {
        "full_liger": full_liger,
        "full_npu": full_npu,
        "partial_liger": partial_liger,
        "partial_npu": partial_npu,
    }
    eager_modules = {"full": full_eager, "partial": partial_eager, "vision": full_eager}
    module = modules[implementation]
    eager_module = eager_modules[layout]
    wrapper = OpEntry(
        op="rope_test",
        variant=layout,
        impl=implementation,
        description="Trainable-table fallback probe",
        forward=module.forward,
        backward=module.backward,
    ).wrapper
    eager_wrapper = OpEntry(
        op="rope_test",
        variant=layout,
        impl="eager",
        description="Eager fallback reference",
        forward=eager_module.forward,
        backward=eager_module.backward,
    ).wrapper
    assert wrapper is not None and eager_wrapper is not None

    torch.manual_seed(2)
    if layout == "vision":
        tensors = (
            torch.randn(4, 3, 8),
            torch.randn(4, 2, 8),
            torch.randn(4, 8),
            torch.randn(4, 8),
        )
        optional_args = (torch.arange(4).unsqueeze(0), 1)
    else:
        head_dim = 12 if layout == "partial" else 8
        tensors = (
            torch.randn(2, 3, 4, head_dim),
            torch.randn(2, 2, 4, head_dim),
            torch.randn(2, 4, 8),
            torch.randn(2, 4, 8),
        )
        optional_args = (1,) if layout == "partial" else (torch.arange(4).unsqueeze(0), 1)

    actual_inputs = tuple(tensor.detach().clone().requires_grad_(True) for tensor in tensors)
    expected_inputs = tuple(tensor.detach().clone().requires_grad_(True) for tensor in tensors)
    actual = wrapper(*actual_inputs, *optional_args)
    expected = eager_wrapper(*expected_inputs, *optional_args)
    _assert_pair(actual, expected, atol=0.0, rtol=0.0)

    gradients = tuple(torch.randn_like(output) for output in actual)
    torch.autograd.backward(actual, gradients)
    torch.autograd.backward(expected, gradients)
    for name, actual_input, expected_input in zip(
        ("query", "key", "cos", "sin"), actual_inputs, expected_inputs, strict=True
    ):
        torch.testing.assert_close(
            actual_input.grad,
            expected_input.grad,
            rtol=0,
            atol=0,
            msg=lambda message, tensor_name=name: f"{tensor_name}: {message}",
        )


@pytest.mark.parametrize("table_dtype", [torch.bfloat16, torch.float32])
def test_full_liger_routes_vision_layout_through_liger(monkeypatch, table_dtype):
    """Rank-3 vision is reshaped into Liger's 4D layout instead of falling back."""
    liger_rope = pytest.importorskip("liger_kernel.ops.rope")
    from veomni.ops.kernels.rope.full import liger_kernel as full_liger

    seen: dict[str, object] = {}

    def fake_forward(q, k, cos, sin):
        seen["q_shape"] = tuple(q.shape)
        seen["k_shape"] = tuple(k.shape)
        seen["cos_shape"] = tuple(cos.shape)
        seen["sin_shape"] = tuple(sin.shape)
        seen["cos_dtype"] = cos.dtype
        seen["sin_dtype"] = sin.dtype
        seen["q_ptr"] = q.data_ptr()
        seen["k_ptr"] = k.data_ptr()
        return q, k, cos, sin

    monkeypatch.setattr(liger_rope, "rope_forward", fake_forward)
    q = torch.randn(4, 3, 8, dtype=torch.bfloat16)
    k = torch.randn(4, 2, 8, dtype=torch.bfloat16)
    original_q = q.clone()
    cos = torch.randn(4, 8, dtype=table_dtype)
    sin = torch.randn(4, 8, dtype=table_dtype)
    actual, saved = full_liger.forward(q, k, cos, sin)

    assert seen["q_shape"] == (1, 3, 4, 8)
    assert seen["k_shape"] == (1, 2, 4, 8)
    assert seen["cos_shape"] == (1, 4, 8)
    assert seen["sin_shape"] == (1, 4, 8)
    assert seen["cos_dtype"] == table_dtype
    assert seen["sin_dtype"] == table_dtype
    assert seen["q_ptr"] != q.data_ptr()
    assert seen["k_ptr"] != k.data_ptr()
    assert torch.equal(q, original_q)
    assert actual[0].shape == q.shape
    assert actual[1].shape == k.shape
    assert saved.metadata.vision_layout is True
    assert saved.metadata.use_eager is False
    assert all(tensor.dtype == q.dtype for tensor in saved.tensors)


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="Liger RoPE checkpoint needs GPU")
@pytest.mark.parametrize("layout", ["vision", "full"])
@pytest.mark.parametrize("first_dtype", [torch.bfloat16, torch.float32])
def test_liger_rope_checkpoint_accepts_recomputed_table_dtype_change(layout, first_dtype):
    """FSDP can cast fixed tables only on the first pass of a checkpointed block."""
    pytest.importorskip("liger_kernel.ops.rope")
    op = resolve_op("rope", "full", "liger_kernel").wrapper
    torch.manual_seed(37)
    shape = (160, 2, 80) if layout == "vision" else (1, 2, 160, 80)
    q = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    # Keep table values identical across dtypes to isolate saved-state metadata.
    angle = torch.randn(160, 40, device="cuda")
    cos = torch.cat((angle.cos(), angle.cos()), dim=-1).to(torch.bfloat16)
    sin = torch.cat((angle.sin(), angle.sin()), dim=-1).to(torch.bfloat16)
    if layout == "full":
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    second_dtype = torch.float32 if first_dtype == torch.bfloat16 else torch.bfloat16
    table_dtypes = iter((first_dtype, second_dtype))

    def run(query, key):
        dtype = next(table_dtypes)
        return op(query, key, cos.to(dtype), sin.to(dtype))

    expected_q = q.detach().clone().requires_grad_()
    expected_k = k.detach().clone().requires_grad_()
    expected = op(expected_q, expected_k, cos.to(first_dtype), sin.to(first_dtype))
    actual = checkpoint(run, q, k, use_reentrant=False)
    grad_outputs = tuple(torch.randn_like(output) for output in expected)
    # Liger's text backward consumes its gradient buffers in place.
    torch.autograd.backward(expected, tuple(grad.clone() for grad in grad_outputs))
    torch.autograd.backward(actual, tuple(grad.clone() for grad in grad_outputs))
    for lhs, rhs in zip(actual, expected):
        torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
    torch.testing.assert_close(q.grad, expected_q.grad, rtol=0, atol=0)
    torch.testing.assert_close(k.grad, expected_k.grad, rtol=0, atol=0)


def test_full_liger_clones_aliased_text_inputs(monkeypatch):
    liger_rope = pytest.importorskip("liger_kernel.ops.rope")
    from veomni.ops.kernels.rope.full import liger_kernel as full_liger

    seen: dict[str, object] = {}

    def fake_forward(q, k, cos, sin):
        seen["aliased"] = q.data_ptr() == k.data_ptr()
        q.add_(1)
        k.add_(1)
        return q, k, cos, sin

    monkeypatch.setattr(liger_rope, "rope_forward", fake_forward)
    x = torch.randn(2, 4, 8, 16)
    original = x.clone()
    cos = torch.randn(2, 8, 16)
    sin = torch.randn(2, 8, 16)
    full_liger.forward(x, x, cos, sin, unsqueeze_dim=1)

    assert seen["aliased"] is False
    torch.testing.assert_close(x, original)


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger RoPE needs a GPU")
@pytest.mark.parametrize(
    ("seed", "unsqueeze_dim", "query_shape", "key_shape"),
    (
        pytest.param(0, 1, (2, 8, 16, 64), (2, 4, 16, 64), id="bhsd"),
        pytest.param(4, 2, (2, 16, 8, 64), (2, 16, 4, 64), id="bshd"),
    ),
)
def test_full_liger_matches_eager(
    seed: int, unsqueeze_dim: int, query_shape: tuple[int, ...], key_shape: tuple[int, ...]
):
    pytest.importorskip("liger_kernel")
    eager = resolve_op("rope", "full", "eager").wrapper
    other = resolve_op("rope", "full", "liger_kernel").wrapper
    torch.manual_seed(seed)
    q = torch.randn(query_shape, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(key_shape, device="cuda", dtype=torch.bfloat16)
    # Llama-style tables duplicate the first half. Liger only reads that half.
    cos_half = torch.randn(2, 16, 32, device="cuda", dtype=torch.bfloat16)
    sin_half = torch.randn(2, 16, 32, device="cuda", dtype=torch.bfloat16)
    cos = torch.cat((cos_half, cos_half), dim=-1)
    sin = torch.cat((sin_half, sin_half), dim=-1)

    q_e, k_e = make_grad_leaves(q, k)
    q_o, k_o = make_grad_leaves(q, k)
    out_e = eager(q_e, k_e, cos, sin, unsqueeze_dim=unsqueeze_dim)
    out_o = other(q_o, k_o, cos, sin, unsqueeze_dim=unsqueeze_dim)
    _assert_pair(out_e, out_o, atol=ROPE_FUSED_ATOL, rtol=ROPE_FUSED_RTOL)

    go = (torch.randn_like(out_e[0]), torch.randn_like(out_e[1]))
    torch.autograd.backward(out_e, go)
    torch.autograd.backward(out_o, go)
    assert torch.allclose(q_e.grad, q_o.grad, atol=ROPE_FUSED_GRAD_ATOL, rtol=ROPE_FUSED_GRAD_RTOL)
    assert torch.allclose(k_e.grad, k_o.grad, atol=ROPE_FUSED_GRAD_ATOL, rtol=ROPE_FUSED_GRAD_RTOL)


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger RoPE needs a GPU")
@pytest.mark.parametrize(
    ("seed", "unsqueeze_dim", "query_shape", "key_shape"),
    (
        pytest.param(0, 1, (2, 8, 16, 128), (2, 4, 16, 128), id="bhsd"),
        pytest.param(4, 2, (2, 16, 8, 128), (2, 16, 4, 128), id="bshd"),
    ),
)
def test_partial_liger_matches_eager(
    seed: int, unsqueeze_dim: int, query_shape: tuple[int, ...], key_shape: tuple[int, ...]
):
    pytest.importorskip("liger_kernel")
    eager = resolve_op("rope", "partial", "eager").wrapper
    other = resolve_op("rope", "partial", "liger_kernel").wrapper
    torch.manual_seed(seed)
    q = torch.randn(query_shape, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(key_shape, device="cuda", dtype=torch.bfloat16)
    # Llama-style tables duplicate the first half of the rotary prefix.
    cos_half = torch.randn(2, 16, 32, device="cuda", dtype=torch.bfloat16)
    sin_half = torch.randn(2, 16, 32, device="cuda", dtype=torch.bfloat16)
    cos = torch.cat((cos_half, cos_half), dim=-1)
    sin = torch.cat((sin_half, sin_half), dim=-1)

    q_e, k_e = make_grad_leaves(q, k)
    q_o, k_o = make_grad_leaves(q, k)
    out_e = eager(q_e, k_e, cos, sin, unsqueeze_dim=unsqueeze_dim)
    out_o = other(q_o, k_o, cos, sin, unsqueeze_dim=unsqueeze_dim)
    _assert_pair(out_e, out_o, atol=ROPE_NPU_PROD_BF16_ATOL, rtol=ROPE_FUSED_RTOL)
    assert torch.equal(out_o[0][..., 64:], q_o[..., 64:])
    assert torch.equal(out_o[1][..., 64:], k_o[..., 64:])

    go = (torch.randn_like(out_e[0]), torch.randn_like(out_e[1]))
    torch.autograd.backward(out_e, go)
    torch.autograd.backward(out_o, go)
    assert torch.allclose(q_e.grad, q_o.grad, atol=ROPE_NPU_PROD_BF16_ATOL, rtol=ROPE_FUSED_GRAD_RTOL)
    assert torch.allclose(k_e.grad, k_o.grad, atol=ROPE_NPU_PROD_BF16_ATOL, rtol=ROPE_FUSED_GRAD_RTOL)


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger RoPE needs a GPU")
def test_partial_liger_full_width_aliased_query_and_key_match_eager():
    """The Qwen4-Exp QSA indexer rotates one tensor by passing it as both q and k."""
    pytest.importorskip("liger_kernel")
    eager = resolve_op("rope", "partial", "eager").wrapper
    other = resolve_op("rope", "partial", "liger_kernel").wrapper
    torch.manual_seed(5)
    x = torch.randn(2, 16, 1, 64, device="cuda", dtype=torch.bfloat16)
    original = x.clone()
    cos_half = torch.randn(2, 16, 32, device="cuda", dtype=torch.bfloat16)
    sin_half = torch.randn(2, 16, 32, device="cuda", dtype=torch.bfloat16)
    cos = torch.cat((cos_half, cos_half), dim=-1)
    sin = torch.cat((sin_half, sin_half), dim=-1)

    expected, _ = eager(x, x, cos, sin, unsqueeze_dim=2)
    actual, _ = other(x, x, cos, sin, unsqueeze_dim=2)

    torch.testing.assert_close(actual, expected, atol=ROPE_NPU_PROD_BF16_ATOL, rtol=ROPE_FUSED_RTOL)
    torch.testing.assert_close(x, original, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU RoPE needs NPU")
@pytest.mark.parametrize("variant", ["full", "partial"])
def test_rope_npu_matches_eager(variant: str):
    eager = resolve_op("rope", variant, "eager").wrapper
    other = resolve_op("rope", variant, "torch_npu").wrapper
    torch.manual_seed(0)
    head_dim = 64 if variant == "full" else 128
    rotary_dim = 64
    q = torch.randn(2, 8, 16, head_dim, device="npu", dtype=torch.bfloat16)
    k = torch.randn(2, 4, 16, head_dim, device="npu", dtype=torch.bfloat16)
    cos = torch.randn(2, 16, rotary_dim, device="npu", dtype=torch.bfloat16)
    sin = torch.randn(2, 16, rotary_dim, device="npu", dtype=torch.bfloat16)

    q_e, k_e = make_grad_leaves(q, k)
    q_o, k_o = make_grad_leaves(q, k)
    out_e = eager(q_e, k_e, cos, sin, unsqueeze_dim=1)
    out_o = other(q_o, k_o, cos, sin, unsqueeze_dim=1)
    _assert_pair(
        (out_e[0].float(), out_e[1].float()),
        (out_o[0].float(), out_o[1].float()),
        atol=ROPE_NPU_ATOL,
        rtol=ROPE_NPU_RTOL,
    )

    go = (torch.randn_like(out_e[0]), torch.randn_like(out_e[1]))
    torch.autograd.backward(out_e, go)
    torch.autograd.backward(out_o, go)
    assert torch.allclose(q_e.grad.float(), q_o.grad.float(), atol=ROPE_NPU_ATOL, rtol=ROPE_NPU_RTOL)
    assert torch.allclose(k_e.grad.float(), k_o.grad.float(), atol=ROPE_NPU_ATOL, rtol=ROPE_NPU_RTOL)


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU vision RoPE needs NPU")
def test_vision_npu_matches_eager():
    eager = resolve_op("rope", "full", "eager").wrapper
    other = resolve_op("rope", "full", "torch_npu").wrapper
    torch.manual_seed(0)
    q = torch.randn(16, 8, 64, device="npu", dtype=torch.bfloat16)
    k = torch.randn(16, 8, 64, device="npu", dtype=torch.bfloat16)
    cos = torch.randn(16, 64, device="npu", dtype=torch.bfloat16)
    sin = torch.randn(16, 64, device="npu", dtype=torch.bfloat16)

    q_e, k_e = make_grad_leaves(q, k)
    q_o, k_o = make_grad_leaves(q, k)
    out_e = eager(q_e, k_e, cos, sin)
    out_o = other(q_o, k_o, cos, sin)
    _assert_pair(
        (out_e[0].float(), out_e[1].float()),
        (out_o[0].float(), out_o[1].float()),
        atol=ROPE_NPU_ATOL,
        rtol=ROPE_NPU_RTOL,
    )

    go = (torch.randn_like(out_e[0]), torch.randn_like(out_e[1]))
    torch.autograd.backward(out_e, go)
    torch.autograd.backward(out_o, go)
    assert torch.allclose(q_e.grad.float(), q_o.grad.float(), atol=ROPE_NPU_ATOL, rtol=ROPE_NPU_RTOL)
    assert torch.allclose(k_e.grad.float(), k_o.grad.float(), atol=ROPE_NPU_ATOL, rtol=ROPE_NPU_RTOL)


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU RoPE needs NPU")
@pytest.mark.parametrize("batch, heads, seqlen, head_dim", [(1, 8, 256, 128), (2, 16, 64, 64)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_full_npu_production_shape(batch: int, heads: int, seqlen: int, head_dim: int, dtype: torch.dtype):
    eager = resolve_op("rope", "full", "eager").wrapper
    other = resolve_op("rope", "full", "torch_npu").wrapper
    torch.manual_seed(3)
    q = torch.randn(batch, heads, seqlen, head_dim, device="npu", dtype=dtype)
    k = torch.randn(batch, heads, seqlen, head_dim, device="npu", dtype=dtype)
    half = torch.randn(batch, seqlen, head_dim // 2, device="npu", dtype=dtype)
    cos = torch.cat((half, half), dim=-1)
    half_s = torch.randn(batch, seqlen, head_dim // 2, device="npu", dtype=dtype)
    sin = torch.cat((half_s, half_s), dim=-1)
    atol = ROPE_NPU_PROD_BF16_ATOL if dtype == torch.bfloat16 else ROPE_NPU_PROD_FP16_ATOL
    out_e = eager(q, k, cos, sin, unsqueeze_dim=1)
    out_o = other(q, k, cos, sin, unsqueeze_dim=1)
    _assert_pair(
        (out_e[0].float(), out_e[1].float()),
        (out_o[0].float(), out_o[1].float()),
        atol=atol,
        rtol=atol,
    )


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU RoPE needs NPU")
@pytest.mark.parametrize("head_dim, rotary_dim", [(128, 64), (256, 128)])
def test_partial_npu_production_shape(head_dim: int, rotary_dim: int):
    eager = resolve_op("rope", "partial", "eager").wrapper
    other = resolve_op("rope", "partial", "torch_npu").wrapper
    torch.manual_seed(5)
    q = torch.randn(2, 4, 16, head_dim, device="npu", dtype=torch.bfloat16)
    k = torch.randn(2, 4, 16, head_dim, device="npu", dtype=torch.bfloat16)
    half = torch.randn(2, 16, rotary_dim // 2, device="npu", dtype=torch.bfloat16)
    cos = torch.cat((half, half), dim=-1)
    half_s = torch.randn(2, 16, rotary_dim // 2, device="npu", dtype=torch.bfloat16)
    sin = torch.cat((half_s, half_s), dim=-1)
    out_e = eager(q, k, cos, sin, unsqueeze_dim=1)
    out_o = other(q, k, cos, sin, unsqueeze_dim=1)
    _assert_pair(
        (out_e[0].float(), out_e[1].float()),
        (out_o[0].float(), out_o[1].float()),
        atol=ROPE_NPU_PROD_BF16_ATOL,
        rtol=ROPE_NPU_PROD_BF16_ATOL,
    )


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU RoPE needs NPU")
def test_partial_npu_pass_through_preserved():
    other = resolve_op("rope", "partial", "torch_npu").wrapper
    torch.manual_seed(6)
    rotary_dim = 32
    q = torch.randn(1, 2, 4, 64, device="npu", dtype=torch.bfloat16)
    k = torch.randn(1, 2, 4, 64, device="npu", dtype=torch.bfloat16)
    half = torch.randn(1, 4, rotary_dim // 2, device="npu", dtype=torch.bfloat16)
    cos = torch.cat((half, half), dim=-1)
    half_s = torch.randn(1, 4, rotary_dim // 2, device="npu", dtype=torch.bfloat16)
    sin = torch.cat((half_s, half_s), dim=-1)
    out_q, out_k = other(q, k, cos, sin, unsqueeze_dim=1)
    assert torch.equal(out_q[..., rotary_dim:], q[..., rotary_dim:])
    assert torch.equal(out_k[..., rotary_dim:], k[..., rotary_dim:])


def test_deepseek_v4_eager_matches_hf():
    torch.manual_seed(0)
    x = torch.randn(2, 4, 16, 128, dtype=torch.float32, requires_grad=True)
    angle = torch.randn(2, 16, 32, dtype=torch.float32)
    cos, sin = angle.cos(), angle.sin()

    x_h = x.detach().requires_grad_(True)
    x_e = x.detach().requires_grad_(True)
    out_h = hf_dsv4_rope(x_h, cos.repeat_interleave(2, dim=-1), sin.repeat_interleave(2, dim=-1), unsqueeze_dim=1)
    out_e = resolve_op("rope", "deepseek_v4", "eager").wrapper(x_e, cos, sin, unsqueeze_dim=1)
    assert torch.allclose(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = torch.randn_like(out_e)
    out_h.backward(go)
    out_e.backward(go)
    assert torch.allclose(x_e.grad, x_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.parametrize(
    ("cos_requires_grad", "sin_requires_grad"),
    ((True, False), (False, True), (True, True)),
)
def test_deepseek_v4_eager_table_gradients_match_hf(cos_requires_grad: bool, sin_requires_grad: bool):
    torch.manual_seed(1)
    x = torch.randn(2, 4, 8, 32, dtype=torch.float32)
    angle = torch.randn(2, 8, 8, dtype=torch.float32)
    cos, sin = angle.cos(), angle.sin()

    x_h = x.detach().clone().requires_grad_(True)
    x_e = x.detach().clone().requires_grad_(True)
    cos_h = cos.detach().clone().requires_grad_(cos_requires_grad)
    cos_e = cos.detach().clone().requires_grad_(cos_requires_grad)
    sin_h = sin.detach().clone().requires_grad_(sin_requires_grad)
    sin_e = sin.detach().clone().requires_grad_(sin_requires_grad)
    out_h = hf_dsv4_rope(x_h, cos_h.repeat_interleave(2, dim=-1), sin_h.repeat_interleave(2, dim=-1), unsqueeze_dim=1)
    out_e = resolve_op("rope", "deepseek_v4", "eager").wrapper(x_e, cos_e, sin_e, unsqueeze_dim=1)

    grad = torch.randn_like(out_h)
    out_h.backward(grad)
    out_e.backward(grad)

    torch.testing.assert_close(x_e.grad, x_h.grad)
    assert (cos_e.grad is not None) == cos_requires_grad
    assert (sin_e.grad is not None) == sin_requires_grad
    if cos_requires_grad:
        torch.testing.assert_close(cos_e.grad, cos_h.grad)
    if sin_requires_grad:
        torch.testing.assert_close(sin_e.grad, sin_h.grad)


# Mirrors the real DeepSeek-V4 RoPE call sites. ``transposed`` marks the ones
# that reach the op as a ``[B, S, H, D].transpose(1, 2)`` view (Q, MQA KV, the
# attention output) rather than a contiguous tensor (compressor entries).
_DSV4_ROPE_CALL_SITES = [
    pytest.param(1, 8, 37, 512, 64, True, id="query"),
    pytest.param(2, 1, 64, 512, 64, True, id="mqa_kv"),
    pytest.param(1, 1, 13, 512, 64, False, id="compressed_entries"),
    pytest.param(2, 4, 33, 128, 64, True, id="indexer_query"),
    pytest.param(1, 2, 16, 64, 64, False, id="rope_spans_full_head"),
    pytest.param(2, 3, 33, 48, 24, True, id="rope_dim_not_power_of_two"),
]


def _dsv4_rope_inputs(
    batch: int,
    heads: int,
    seqlen: int,
    head_dim: int,
    rope_dim: int,
    transposed: bool,
    dtype: torch.dtype,
    device: str = "cuda",
) -> tuple[Tensor, Tensor, Tensor]:
    if transposed:
        x = torch.randn(batch, seqlen, heads, head_dim, device=device, dtype=dtype).transpose(1, 2)
    else:
        x = torch.randn(batch, heads, seqlen, head_dim, device=device, dtype=dtype)
    angle = torch.randn(batch, seqlen, rope_dim // 2, device=device, dtype=dtype)
    return x, angle.cos(), angle.sin()


# The eager backward rounds each of its two branches to the activation dtype
# before summing them, so individual elements can cancel to exactly zero where
# the fused kernel's single rounding leaves a residue. That makes a relative
# comparison meaningless per element; bound the absolute error at ~2 ULP of the
# operand scale instead.
_DSV4_ROPE_GRAD_TOLERANCE = {
    torch.bfloat16: {"rtol": 1.6e-2, "atol": 1e-2},
    torch.float32: {"rtol": 1.3e-6, "atol": 1e-6},
}


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="DeepSeek-V4 Triton RoPE needs a GPU")
@pytest.mark.parametrize("batch, heads, seqlen, head_dim, rope_dim, transposed", _DSV4_ROPE_CALL_SITES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_deepseek_v4_triton_matches_eager(batch, heads, seqlen, head_dim, rope_dim, transposed, dtype):
    pytest.importorskip("triton")
    eager = resolve_op("rope", "deepseek_v4", "eager").wrapper
    other = resolve_op("rope", "deepseek_v4", "triton").wrapper
    torch.manual_seed(7)
    x, cos, sin = _dsv4_rope_inputs(batch, heads, seqlen, head_dim, rope_dim, transposed, dtype)
    grad = torch.randn(batch, heads, seqlen, head_dim, device="cuda", dtype=dtype)

    x_e = x.detach().clone().requires_grad_(True)
    x_o = x.detach().clone().requires_grad_(True)
    out_e = eager(x_e, cos, sin, unsqueeze_dim=1)
    out_o = other(x_o, cos, sin, unsqueeze_dim=1)
    assert out_o.shape == out_e.shape
    assert out_o.is_contiguous()
    torch.testing.assert_close(out_o, out_e)

    out_e.backward(grad)
    out_o.backward(grad)
    torch.testing.assert_close(x_o.grad, x_e.grad, **_DSV4_ROPE_GRAD_TOLERANCE[dtype])


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="DeepSeek-V4 Triton RoPE needs a GPU")
def test_deepseek_v4_triton_offsets_above_int32():
    pytest.importorskip("triton")
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 12 * 2**30:
        pytest.skip("Requires 12 GiB free for the large-address regression.")
    eager = resolve_op("rope", "deepseek_v4", "eager").wrapper
    other = resolve_op("rope", "deepseek_v4", "triton").wrapper
    torch.manual_seed(7)
    # A real 32769 * 128 * 512 view: its addresses pass 2^31 elements while the
    # seq stride (65536) is still passed as int32, so ``rm * stride_x_seqlen``
    # wraps at position 32768 (32768 * 65536 = 2^31). Only the last two
    # positions are checked.
    x, cos, sin = _dsv4_rope_inputs(1, 128, 2**31 // (128 * 512) + 1, 512, 64, True, torch.bfloat16)
    expected = eager(x[:, :, -2:].contiguous(), cos[:, -2:].contiguous(), sin[:, -2:].contiguous(), unsqueeze_dim=1)
    out = other(x, cos, sin, unsqueeze_dim=1)
    torch.testing.assert_close(out[:, :, -2:], expected)


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="DeepSeek-V4 Triton RoPE needs a GPU")
def test_deepseek_v4_triton_inverse_rotation_round_trips():
    pytest.importorskip("triton")
    rope = resolve_op("rope", "deepseek_v4", "triton").wrapper
    torch.manual_seed(7)
    x, cos, sin = _dsv4_rope_inputs(1, 4, 32, 512, 64, True, torch.float32)

    round_tripped = rope(rope(x, cos, sin, unsqueeze_dim=1), cos, -sin, unsqueeze_dim=1)

    torch.testing.assert_close(round_tripped, x.contiguous(), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="DeepSeek-V4 Triton RoPE needs a GPU")
def test_deepseek_v4_triton_saves_only_cos_sin():
    pytest.importorskip("triton")
    rope = resolve_op("rope", "deepseek_v4", "triton").wrapper
    torch.manual_seed(7)
    x, cos, sin = _dsv4_rope_inputs(1, 4, 32, 512, 64, True, torch.bfloat16)
    out = rope(x.detach().requires_grad_(True), cos, sin, unsqueeze_dim=1)
    saved_tensors = out.grad_fn.saved_tensors
    assert len(saved_tensors) == 2
    assert {id(tensor) for tensor in saved_tensors} == {id(cos), id(sin)}


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="DeepSeek-V4 Triton RoPE needs a GPU")
@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda x, cos, sin: (x, cos, sin, 2), id="unsqueeze_dim_not_one"),
        pytest.param(lambda x, cos, sin: (x[0], cos, sin, 1), id="x_not_4d"),
        pytest.param(lambda x, cos, sin: (x, cos.requires_grad_(True), sin, 1), id="cos_requires_grad"),
        pytest.param(lambda x, cos, sin: (x, cos[:, :-1], sin[:, :-1], 1), id="cos_seqlen_mismatch"),
        pytest.param(lambda x, cos, sin: (x[..., :-1], cos, sin, 1), id="odd_nope_dim"),
        pytest.param(lambda x, cos, sin: (x, cos[..., :0], sin[..., :0], 1), id="empty_rope_dim"),
        pytest.param(lambda x, cos, sin: (x, cos.cpu(), sin.cpu(), 1), id="cos_on_other_device"),
    ],
)
def test_deepseek_v4_triton_falls_back_when_unsupported(monkeypatch, mutate):
    pytest.importorskip("triton")
    from veomni.ops.kernels.rope.deepseek_v4 import triton as dsv4_triton
    from veomni.ops.registry import SavedState

    torch.manual_seed(7)
    x, cos, sin, unsqueeze_dim = mutate(*_dsv4_rope_inputs(1, 4, 32, 512, 64, True, torch.float32))

    monkeypatch.setattr(
        dsv4_triton,
        "_rotary_launch",
        lambda *a, **k: pytest.fail("unsupported input reached the Triton kernel"),
    )
    reached_eager = False

    def record_eager(tensor, *args, **kwargs):
        nonlocal reached_eager
        reached_eager = True
        return tensor, SavedState((cos, sin), dsv4_triton._Meta(False, unsqueeze_dim))

    monkeypatch.setattr(dsv4_triton._eager, "forward", record_eager)
    resolve_op("rope", "deepseek_v4", "triton").wrapper(x, cos, sin, unsqueeze_dim=unsqueeze_dim)
    assert reached_eager


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="DeepSeek-V4 Triton RoPE needs a GPU")
def test_deepseek_v4_triton_table_gradient_fallback_matches_hf():
    pytest.importorskip("triton")
    torch.manual_seed(8)
    x, cos, sin = _dsv4_rope_inputs(1, 4, 16, 128, 64, True, torch.float32)

    x_h = x.detach().clone().requires_grad_(True)
    x_o = x.detach().clone().requires_grad_(True)
    cos_h = cos.detach().clone().requires_grad_(True)
    cos_o = cos.detach().clone().requires_grad_(True)
    sin_h = sin.detach().clone().requires_grad_(True)
    sin_o = sin.detach().clone().requires_grad_(True)
    out_h = hf_dsv4_rope(x_h, cos_h.repeat_interleave(2, dim=-1), sin_h.repeat_interleave(2, dim=-1), unsqueeze_dim=1)
    out_o = resolve_op("rope", "deepseek_v4", "triton").wrapper(x_o, cos_o, sin_o, unsqueeze_dim=1)

    grad = torch.randn_like(out_h)
    out_h.backward(grad)
    out_o.backward(grad)

    torch.testing.assert_close(x_o.grad, x_h.grad)
    torch.testing.assert_close(cos_o.grad, cos_h.grad)
    torch.testing.assert_close(sin_o.grad, sin_h.grad)


def test_deepseek_v4_triton_fallback_matches_eager():
    from veomni.ops.kernels.rope.deepseek_v4 import eager as dsv4_eager
    from veomni.ops.kernels.rope.deepseek_v4 import triton as dsv4_triton

    torch.manual_seed(7)
    x, cos, sin = _dsv4_rope_inputs(1, 4, 32, 512, 64, True, torch.float32, device="cpu")
    out_e, _ = dsv4_eager.forward(x, cos, sin, unsqueeze_dim=1)
    out_o, _ = dsv4_triton.forward(x, cos, sin, unsqueeze_dim=1)
    torch.testing.assert_close(out_o, out_e)


def test_wan_eager_matches_reference():
    torch.manual_seed(0)
    head_dim = 64
    x = torch.randn(2, 16, 4 * head_dim, dtype=torch.float32, requires_grad=True)
    angle = torch.randn(16, 1, head_dim // 2, dtype=torch.float64)
    freqs = torch.polar(torch.ones_like(angle), angle)

    x_h = x.detach().requires_grad_(True)
    out_h = _wan_reference_rope_apply(x_h, freqs, head_dim)

    x_e = x.detach().requires_grad_(True)
    out_e = resolve_op("rope", "wan", "eager").wrapper(x_e, freqs, head_dim=head_dim)
    assert torch.allclose(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = torch.randn_like(out_e)
    out_h.backward(go)
    out_e.backward(go)
    assert torch.allclose(x_e.grad, x_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.parametrize("seqlen", (1, 16))
def test_wan_eager_real_pair_matches_complex_reference(seqlen: int):
    torch.manual_seed(0)
    head_dim = 64
    heads = 4
    x = torch.randn(2, seqlen, heads, head_dim, dtype=torch.float32, requires_grad=True)
    angle = torch.randn(seqlen, 1, head_dim // 2, dtype=torch.float64)
    freqs = torch.polar(torch.ones_like(angle), angle)
    freqs_cos = freqs.real.repeat_interleave(2, dim=-1).reshape(1, seqlen, 1, head_dim)
    freqs_sin = freqs.imag.repeat_interleave(2, dim=-1).reshape(1, seqlen, 1, head_dim)

    x_h = x.detach().reshape(2, seqlen, heads * head_dim).requires_grad_(True)
    out_h = _wan_reference_rope_apply(x_h, freqs, head_dim)

    x_e = x.detach().requires_grad_(True)
    out_e = resolve_op("rope", "wan", "eager").wrapper(x_e, (freqs_cos, freqs_sin), head_dim=head_dim)
    assert out_e.shape == (2, seqlen, heads * head_dim)
    assert torch.allclose(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = torch.randn_like(out_e)
    out_h.backward(go)
    out_e.backward(go)
    assert torch.allclose(x_e.grad.reshape_as(x_h.grad), x_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("seqlen", (1, 16))
def test_wan_npu_real_pair_backward_stays_real(monkeypatch, seqlen: int):
    from veomni.ops.kernels.rope.wan import torch_npu as wan_npu

    def fail_complex(*_args, **_kwargs):
        raise AssertionError("real-pair NPU RoPE must not construct a complex frequency table")

    torch.manual_seed(0)
    head_dim = 64
    heads = 4
    x = torch.randn(2, seqlen, heads, head_dim, dtype=torch.float32)
    angle = torch.randn(seqlen, 1, head_dim // 2, dtype=torch.float64)
    freqs = torch.polar(torch.ones_like(angle), angle)
    freqs_cos = freqs.real.repeat_interleave(2, dim=-1).reshape(1, seqlen, 1, head_dim)
    freqs_sin = freqs.imag.repeat_interleave(2, dim=-1).reshape(1, seqlen, 1, head_dim)
    x_e = x.detach().requires_grad_(True)
    out_e = resolve_op("rope", "wan", "eager").wrapper(x_e, (freqs_cos, freqs_sin), head_dim=head_dim)
    grad_output = torch.randn_like(out_e)
    out_e.backward(grad_output)

    monkeypatch.setattr(wan_npu.torch, "complex", fail_complex)
    saved_cos, saved_sin = wan_npu._saved_real_pair((freqs_cos, freqs_sin))
    assert saved_cos.dtype == torch.float32
    assert saved_sin.dtype == torch.float32
    assert not torch.is_complex(saved_cos)
    assert saved_cos.shape == (seqlen, 1, head_dim // 2)

    dx = wan_npu._real_pair_dx(grad_output, saved_cos, saved_sin, head_dim, tuple(x.shape))
    assert dx.shape == x.shape
    assert torch.allclose(dx, x_e.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)

    empty = torch.empty(2, 0, heads, head_dim)
    with pytest.raises(ValueError, match="contiguous FP32"):
        wan_npu.forward(x, (freqs_cos, freqs_sin), head_dim=head_dim, preinterleaved=True)
    packed = (freqs_cos.float(), freqs_sin.float())
    empty_out, saved = wan_npu.forward(empty, tuple(t[:, :0] for t in packed), head_dim=head_dim, preinterleaved=True)
    assert empty_out.shape == empty.shape
    assert wan_npu.backward(empty_out, saved)[0].shape == empty.shape
    empty_out, saved = wan_npu.forward(empty, (freqs_cos, freqs_sin), head_dim=head_dim)
    assert empty_out.shape == empty.shape
    assert all(not torch.is_complex(tensor) for tensor in saved.tensors)
    restored, grad_freqs = wan_npu.backward(empty_out, saved)
    assert restored.shape == empty.shape
    assert grad_freqs is None


@pytest.mark.parametrize(
    ("seqlen", "head_dim"),
    (
        pytest.param(1, 8, id="singleton-sequence"),
        pytest.param(16, 2, id="singleton-half-head"),
    ),
)
def test_wan_triton_preserves_singleton_frequency_axes(monkeypatch, seqlen: int, head_dim: int):
    from veomni.ops.kernels.rope.wan import triton as wan_triton

    expected_freq_shape = (seqlen, head_dim // 2)
    conjugate_calls = []

    def record_launch(shaped: Tensor, cos: Tensor, sin: Tensor, *, conjugate: bool = False) -> Tensor:
        assert cos.shape == expected_freq_shape
        assert sin.shape == expected_freq_shape
        conjugate_calls.append(conjugate)
        return shaped

    monkeypatch.setattr(wan_triton, "apply_rotary_interleaved", record_launch)
    x = torch.randn(2, seqlen, 4 * head_dim)
    angle = torch.randn(seqlen, 1, head_dim // 2, dtype=torch.float64)
    freqs = torch.polar(torch.ones_like(angle), angle)

    output, saved = wan_triton.forward(x, freqs, head_dim=head_dim)
    grad_output = torch.randn_like(output)
    grad_x, grad_freqs = wan_triton.backward(grad_output, saved)

    torch.testing.assert_close(output, x)
    torch.testing.assert_close(grad_x, grad_output)
    assert grad_freqs is None
    assert conjugate_calls == [False, True]


def test_wan_triton_real_pair_preserves_sequence_axis(monkeypatch):
    from veomni.ops.kernels.rope.wan import triton as wan_triton

    seqlen = 1
    head_dim = 8
    seen: list[tuple[int, ...]] = []

    def record_launch(shaped: Tensor, cos: Tensor, sin: Tensor, *, conjugate: bool = False) -> Tensor:
        seen.append(tuple(cos.shape))
        assert sin.shape == cos.shape
        return shaped

    monkeypatch.setattr(wan_triton, "apply_rotary_interleaved", record_launch)
    x = torch.randn(2, seqlen, 4 * head_dim)
    angle = torch.randn(seqlen, 1, head_dim // 2, dtype=torch.float64)
    freqs = torch.polar(torch.ones_like(angle), angle)
    freqs_cos = freqs.real.repeat_interleave(2, dim=-1).reshape(1, seqlen, 1, head_dim)
    freqs_sin = freqs.imag.repeat_interleave(2, dim=-1).reshape(1, seqlen, 1, head_dim)

    wan_triton.forward(x, (freqs_cos, freqs_sin), head_dim=head_dim)
    assert seen == [(seqlen, head_dim // 2)]


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="Wan Triton RoPE needs a GPU")
@pytest.mark.parametrize(
    ("seqlen", "head_dim"),
    (
        pytest.param(16, 64, id="standard"),
        pytest.param(1, 8, id="singleton-sequence"),
        pytest.param(16, 2, id="singleton-half-head"),
    ),
)
def test_wan_triton_matches_eager(seqlen: int, head_dim: int):
    pytest.importorskip("triton")
    eager = resolve_op("rope", "wan", "eager").wrapper
    other = resolve_op("rope", "wan", "triton").wrapper
    torch.manual_seed(0)
    x = torch.randn(2, seqlen, 4 * head_dim, device="cuda", dtype=torch.bfloat16)
    angle = torch.randn(seqlen, 1, head_dim // 2, device="cuda", dtype=torch.float64)
    freqs = torch.polar(torch.ones_like(angle), angle)

    x_e = x.detach().requires_grad_(True)
    x_o = x.detach().requires_grad_(True)
    out_e = eager(x_e, freqs, head_dim=head_dim)
    out_o = other(x_o, freqs, head_dim=head_dim)
    assert torch.allclose(out_e, out_o, atol=ROPE_FUSED_ATOL, rtol=ROPE_FUSED_RTOL)

    go = torch.randn_like(out_e)
    out_e.backward(go)
    out_o.backward(go)
    assert torch.allclose(x_e.grad, x_o.grad, atol=ROPE_FUSED_GRAD_ATOL, rtol=ROPE_FUSED_GRAD_RTOL)


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="Wan Triton RoPE needs a GPU")
@pytest.mark.parametrize("layout", ("dense", "varlen"))
def test_wan_triton_offsets_above_int32(layout: str):
    pytest.importorskip("triton")
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 10 * 2**30:
        pytest.skip("Requires 10 GiB free for the large-address regression.")
    torch.manual_seed(0)
    head_dim = 128
    seqlen = 2**31 // 4096 + 1
    # 524289 real rows of 4096 elements: the last row starts at
    # 524288 * 4096 = 2^31 while the row stride (4096) is still passed as int32.
    # Only the tail rows are checked.
    x = torch.randn(1, seqlen, 4096, device="cuda", dtype=torch.bfloat16)
    angle = torch.randn(seqlen, 1, head_dim // 2, device="cuda", dtype=torch.float32)
    freqs = torch.polar(torch.ones_like(angle), angle)
    eager = resolve_op("rope", "wan", "eager").wrapper
    if layout == "dense":
        out = resolve_op("rope", "wan", "triton").wrapper(x, freqs, head_dim=head_dim)
        expected = eager(x[:, -2:], freqs[-2:], head_dim=head_dim)
        assert torch.allclose(out[:, -2:], expected, atol=ROPE_FUSED_ATOL, rtol=ROPE_FUSED_RTOL)
    else:
        # The packed path reaches the same row through ``start_idx * stride_x_seqlen``:
        # the second sequence is the single last row.
        from veomni.ops.kernels.rope.wan.triton import apply_rotary_interleaved

        tail = x[0, -1].clone()
        cu_seqlens = torch.tensor([0, seqlen - 1, seqlen], dtype=torch.int32, device="cuda")
        apply_rotary_interleaved(
            x.view(seqlen, -1, head_dim),
            freqs.real.squeeze(1).contiguous(),
            freqs.imag.squeeze(1).contiguous(),
            cu_seqlens=cu_seqlens,
            max_seqlen=seqlen - 1,
            inplace=True,
        )
        # Positions restart at 0 inside a packed sequence, so the row takes freqs[0].
        expected = eager(tail.view(1, 1, 4096), freqs[:1], head_dim=head_dim)
        assert torch.allclose(x[0, -1], expected[0, 0], atol=ROPE_FUSED_ATOL, rtol=ROPE_FUSED_RTOL)


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU Wan RoPE needs NPU")
def test_wan_npu_matches_eager():
    eager = resolve_op("rope", "wan", "eager").wrapper
    other = resolve_op("rope", "wan", "torch_npu").wrapper
    torch.manual_seed(0)
    head_dim = 64
    x = torch.randn(2, 16, 4 * head_dim, device="npu", dtype=torch.bfloat16)
    # NPU polar rejects float64. Production Wan tables use CPU polar then .to(device).
    angle = torch.randn(16, 1, head_dim // 2, dtype=torch.float64)
    freqs = torch.polar(torch.ones_like(angle), angle).to("npu")

    x_e = x.detach().requires_grad_(True)
    x_o = x.detach().requires_grad_(True)
    out_e = eager(x_e, freqs, head_dim=head_dim)
    out_o = other(x_o, freqs, head_dim=head_dim)
    assert torch.allclose(out_e.float(), out_o.float(), atol=ROPE_NPU_ATOL, rtol=ROPE_NPU_RTOL)

    go = torch.randn_like(out_e)
    out_e.backward(go)
    out_o.backward(go)
    assert torch.allclose(x_e.grad.float(), x_o.grad.float(), atol=ROPE_NPU_ATOL, rtol=ROPE_NPU_RTOL)


def test_host_default_torch_npu_rope_accepts_cpu_tensors(monkeypatch):
    """Full and partial NPU defaults must keep CPU activations on eager."""
    from veomni.ops.kernels.rope.full import eager as full_eager
    from veomni.ops.kernels.rope.full import torch_npu as full_npu
    from veomni.ops.kernels.rope.partial import eager as partial_eager
    from veomni.ops.kernels.rope.partial import torch_npu as partial_npu

    def reject_fused(*args, **kwargs):
        raise AssertionError("npu_rotary_mul ran on a CPU tensor")

    try:
        import torch_npu
    except ImportError:
        pass
    else:
        monkeypatch.setattr(torch_npu, "npu_rotary_mul", reject_fused)

    torch.manual_seed(0)
    q = torch.randn(2, 2, 4, 8)
    k = torch.randn(2, 2, 4, 8)
    grad_q = torch.randn_like(q)
    grad_k = torch.randn_like(k)
    cases = (
        (full_npu, full_eager, torch.randn(2, 4, 8), torch.randn(2, 4, 8)),
        (partial_npu, partial_eager, torch.randn(2, 4, 4), torch.randn(2, 4, 4)),
    )
    for fused, eager, cos, sin in cases:
        (ref_q, ref_k), ref_saved = eager.forward(q, k, cos, sin)
        (out_q, out_k), saved = fused.forward(q, k, cos, sin)
        torch.testing.assert_close(out_q, ref_q)
        torch.testing.assert_close(out_k, ref_k)
        ref_grads = eager.backward((grad_q, grad_k), ref_saved)
        grads = fused.backward((grad_q, grad_k), saved)
        torch.testing.assert_close(grads[0], ref_grads[0])
        torch.testing.assert_close(grads[1], ref_grads[1])

        empty = torch.empty(0, 2, 4, 8)
        (empty_q, empty_k), empty_saved = fused.forward(empty, empty, cos, sin)
        assert empty_q.shape == empty.shape
        assert empty_k.shape == empty.shape
        empty_grads = fused.backward((torch.empty_like(empty_q), torch.empty_like(empty_k)), empty_saved)
        assert empty_grads[0].shape == empty.shape
        assert empty_grads[1].shape == empty.shape


def _npu_ready() -> bool:
    return bool(IS_NPU_AVAILABLE and torch.npu.is_available())


@pytest.mark.skipif(not _npu_ready(), reason="NPU Wan RoPE needs an available NPU")
def test_wan_npu_real_pair_matches_eager():
    eager = resolve_op("rope", "wan", "eager").wrapper
    other = resolve_op("rope", "wan", "torch_npu").wrapper
    torch.manual_seed(0)
    head_dim = 64
    heads = 4
    seqlen = 16
    x = torch.randn(2, seqlen, heads, head_dim, dtype=torch.bfloat16)
    angle = torch.randn(seqlen, 1, head_dim // 2, dtype=torch.float64)
    freqs = torch.polar(torch.ones_like(angle), angle)
    freqs_cos = freqs.real.repeat_interleave(2, dim=-1).reshape(1, seqlen, 1, head_dim)
    freqs_sin = freqs.imag.repeat_interleave(2, dim=-1).reshape(1, seqlen, 1, head_dim)

    x_e = x.detach().requires_grad_(True)
    out_e = eager(x_e, (freqs_cos, freqs_sin), head_dim=head_dim)
    x_o = x.to("npu").detach().requires_grad_(True)
    out_o = other(x_o, (freqs_cos.to("npu"), freqs_sin.to("npu")), head_dim=head_dim)
    assert out_o.shape == out_e.shape
    assert torch.allclose(out_o.float().cpu(), out_e.float(), atol=ROPE_NPU_ATOL, rtol=ROPE_NPU_RTOL)

    grad_output = torch.randn_like(out_e)
    out_e.backward(grad_output)
    out_o.backward(grad_output.to("npu"))
    assert torch.allclose(x_o.grad.float().cpu(), x_e.grad.float(), atol=ROPE_NPU_ATOL, rtol=ROPE_NPU_RTOL)

    packed = (freqs_cos.float().to("npu"), freqs_sin.float().to("npu"))
    x_p = x_o.detach().requires_grad_(True)
    out_p = other(x_p, packed, head_dim=head_dim, preinterleaved=True)
    out_p.backward(grad_output.to("npu"))
    torch.testing.assert_close(out_p, out_o, rtol=0, atol=0)
    torch.testing.assert_close(x_p.grad, x_o.grad, rtol=0, atol=0)
