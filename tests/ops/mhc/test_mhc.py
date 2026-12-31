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

"""mHC eager vs HuggingFace DeepSeek-V4, and fused backends vs eager."""

from __future__ import annotations

import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor
from transformers import DeepseekV4Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4HyperConnection, DeepseekV4HyperHead

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.ops.tol import (
    EAGER_ATOL,
    EAGER_GRAD_ATOL,
    EAGER_GRAD_RTOL,
    EAGER_RTOL,
    MHC_CANN_ATOL,
    MHC_CANN_RTOL,
    MHC_FUSED_ATOL,
    MHC_FUSED_GRAD_COSINE,
    MHC_FUSED_RTOL,
)
from tests.ops.utils import assert_gradient_direction_and_scale, is_nvidia_cuda_available, make_grad_leaves
from veomni.ops import OP_REGISTRY, resolve_op
from veomni.ops.kernels.mhc.head import triton as head_triton
from veomni.ops.kernels.mhc.post import triton as post_triton
from veomni.ops.kernels.mhc.pre import cann as pre_cann
from veomni.ops.kernels.mhc.pre import triton as pre_triton
from veomni.ops.kernels.mhc.vendor import npu_mhc
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE, get_device_type


# Installed Transformers classes used as the mHC eager reference.

_TILELANG_AVAILABLE = is_nvidia_cuda_available(min_cc=90) and importlib.util.find_spec("tile_kernels") is not None
_TRITON_ROCM_AVAILABLE = (
    IS_CUDA_AVAILABLE and torch.version.hip is not None and importlib.util.find_spec("triton") is not None
)
_CANN_AVAILABLE = IS_NPU_AVAILABLE and importlib.util.find_spec("cann_ops_transformer") is not None


def _tiny_dsv4_config(
    *,
    hidden_size: int,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
    rms_eps: float,
) -> DeepseekV4Config:
    return DeepseekV4Config(
        hidden_size=hidden_size,
        hc_mult=hc_mult,
        hc_sinkhorn_iters=sinkhorn_iters,
        hc_eps=hc_eps,
        rms_norm_eps=rms_eps,
        num_hidden_layers=1,
        num_attention_heads=2,
    )


def _hf_decoder_layer_post(output: Tensor, residual: Tensor, post: Tensor, comb: Tensor) -> Tensor:
    """HuggingFace decoder-layer residual mix. There is no standalone post module.

    This is the residual-mixing expression used by the installed
    ``DeepseekV4DecoderLayer.forward`` implementation.
    """
    dtype = residual.dtype
    return post.to(dtype).unsqueeze(-1) * output.unsqueeze(-2) + torch.matmul(
        comb.to(dtype).transpose(-1, -2), residual
    )


def test_mhc_pre_eager_matches_hf():
    torch.manual_seed(0)
    batch, seq_len, hc_mult, hidden = 2, 8, 4, 32
    norm_eps, hc_eps, sinkhorn_iters = 1e-6, 1e-6, 4
    mix = (2 + hc_mult) * hc_mult
    x = torch.randn(batch, seq_len, hc_mult, hidden)
    fn = torch.randn(mix, hc_mult * hidden) * 0.01
    scale = torch.randn(3) * 0.01
    base = torch.randn(mix) * 0.01

    hc = DeepseekV4HyperConnection(
        _tiny_dsv4_config(
            hidden_size=hidden,
            hc_mult=hc_mult,
            sinkhorn_iters=sinkhorn_iters,
            hc_eps=hc_eps,
            rms_eps=norm_eps,
        )
    )
    with torch.no_grad():
        hc.fn.copy_(fn)
        hc.base.copy_(base)
        hc.scale.copy_(scale)

    x_h = x.detach().requires_grad_(True)
    post_h, comb_h, collapsed_h = hc(x_h)

    x_e, fn_e, scale_e, base_e = make_grad_leaves(x, fn, scale, base)
    post_e, comb_e, collapsed_e = resolve_op("mhc", "pre", "eager").wrapper(
        x_e, fn_e, scale_e, base_e, norm_eps, hc_mult, sinkhorn_iters, hc_eps
    )
    assert torch.allclose(post_e, post_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    assert torch.allclose(comb_e, comb_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    assert torch.allclose(collapsed_e, collapsed_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    grad_outputs = tuple(torch.randn_like(output) for output in (post_e, comb_e, collapsed_e))
    hf_grads = torch.autograd.grad(
        (post_h, comb_h, collapsed_h),
        (x_h, hc.fn, hc.scale, hc.base),
        grad_outputs=grad_outputs,
    )
    eager_grads = torch.autograd.grad(
        (post_e, comb_e, collapsed_e),
        (x_e, fn_e, scale_e, base_e),
        grad_outputs=grad_outputs,
    )
    for actual, expected in zip(eager_grads, hf_grads, strict=True):
        torch.testing.assert_close(actual, expected, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_mhc_post_eager_matches_hf():
    torch.manual_seed(1)
    batch, seq_len, hc_mult, hidden = 2, 8, 4, 32
    residual = torch.randn(batch, seq_len, hc_mult, hidden)
    output = torch.randn(batch, seq_len, hidden)
    post = torch.randn(batch, seq_len, hc_mult)
    comb = torch.randn(batch, seq_len, hc_mult, hc_mult)

    out_h, res_h, post_h, comb_h = make_grad_leaves(output, residual, post, comb)
    y_h = _hf_decoder_layer_post(out_h, res_h, post_h, comb_h)
    out_e, res_e, post_e, comb_e = make_grad_leaves(output, residual, post, comb)
    y_e = resolve_op("mhc", "post", "eager").wrapper(out_e, res_e, post_e, comb_e)
    assert torch.allclose(y_e, y_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = torch.randn_like(y_e)
    y_h.backward(go)
    y_e.backward(go)
    assert torch.allclose(out_e.grad, out_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(res_e.grad, res_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(post_e.grad, post_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(comb_e.grad, comb_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_mhc_head_eager_matches_hf():
    torch.manual_seed(2)
    batch, seq_len, hc_mult, hidden = 2, 8, 4, 32
    norm_eps, hc_eps = 1e-6, 1e-6
    x = torch.randn(batch, seq_len, hc_mult, hidden)
    fn = torch.randn(hc_mult, hc_mult * hidden) * 0.01
    scale = torch.randn(1) * 0.01
    base = torch.randn(hc_mult) * 0.01

    head = DeepseekV4HyperHead(
        _tiny_dsv4_config(
            hidden_size=hidden,
            hc_mult=hc_mult,
            sinkhorn_iters=1,
            hc_eps=hc_eps,
            rms_eps=norm_eps,
        )
    )
    with torch.no_grad():
        head.hc_fn.copy_(fn)
        head.hc_base.copy_(base)
        head.hc_scale.copy_(scale)

    x_h = x.detach().requires_grad_(True)
    y_h = head(x_h)
    x_e, fn_e, scale_e, base_e = make_grad_leaves(x, fn, scale, base)
    y_e = resolve_op("mhc", "head", "eager").wrapper(x_e, fn_e, scale_e, base_e, norm_eps, hc_mult, hc_eps)
    assert torch.allclose(y_e, y_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = torch.randn_like(y_e)
    y_h.backward(go)
    y_e.backward(go)
    assert torch.allclose(x_e.grad, x_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(fn_e.grad, head.hc_fn.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(scale_e.grad, head.hc_scale.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(base_e.grad, head.hc_base.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.skipif(not _TILELANG_AVAILABLE, reason="TileKernels mHC requires an SM90+ NVIDIA CUDA GPU")
def test_mhc_tilelang_pre_post_matches_eager():
    torch.manual_seed(17)
    device = torch.device("cuda")
    batch, seq_len, hc_mult, hidden = 1, 32, 4, 256
    norm_eps, hc_eps, sinkhorn_iters = 1e-6, 1e-6, 20
    mix = (2 + hc_mult) * hc_mult
    x = torch.randn(batch, seq_len, hc_mult, hidden, device=device, dtype=torch.bfloat16)
    fn = torch.randn(mix, hc_mult * hidden, device=device, dtype=torch.float32) * 0.01
    scale = torch.randn(3, device=device, dtype=torch.float32) * 0.01
    base = torch.randn(mix, device=device, dtype=torch.float32) * 0.01
    eager_pre = resolve_op("mhc", "pre", "eager").wrapper
    other_pre = resolve_op("mhc", "pre", "tilelang").wrapper
    eager_post = resolve_op("mhc", "post", "eager").wrapper
    other_post = resolve_op("mhc", "post", "tilelang").wrapper

    with torch.no_grad():
        inference = other_pre(x, fn, scale, base, norm_eps, hc_mult, sinkhorn_iters, hc_eps)
        eager_inference = eager_pre(x, fn, scale, base, norm_eps, hc_mult, sinkhorn_iters, hc_eps)
    for actual, expected in zip(inference, eager_inference, strict=True):
        torch.testing.assert_close(actual, expected, rtol=MHC_FUSED_RTOL, atol=MHC_FUSED_ATOL)

    x_o, fn_o, scale_o, base_o = make_grad_leaves(x, fn, scale, base)
    x_e, fn_e, scale_e, base_e = make_grad_leaves(x, fn, scale, base)
    post_o, comb_o, collapsed_o = other_pre(x_o, fn_o, scale_o, base_o, norm_eps, hc_mult, sinkhorn_iters, hc_eps)
    post_e, comb_e, collapsed_e = eager_pre(x_e, fn_e, scale_e, base_e, norm_eps, hc_mult, sinkhorn_iters, hc_eps)
    y_o = other_post(collapsed_o * 0.75, x_o, post_o, comb_o)
    y_e = eager_post(collapsed_e * 0.75, x_e, post_e, comb_e)

    torch.testing.assert_close(post_o, post_e, rtol=MHC_FUSED_RTOL, atol=MHC_FUSED_ATOL)
    torch.testing.assert_close(comb_o, comb_e, rtol=MHC_FUSED_RTOL, atol=MHC_FUSED_ATOL)
    torch.testing.assert_close(collapsed_o, collapsed_e, rtol=MHC_FUSED_RTOL, atol=MHC_FUSED_ATOL)
    torch.testing.assert_close(y_o, y_e, rtol=MHC_FUSED_RTOL, atol=MHC_FUSED_ATOL)

    grad = torch.randn_like(y_o)
    other_grads = torch.autograd.grad((y_o * grad).sum(), (x_o, fn_o, scale_o, base_o))
    eager_grads = torch.autograd.grad((y_e * grad).sum(), (x_e, fn_e, scale_e, base_e))
    for actual, expected in zip(other_grads, eager_grads, strict=True):
        assert_gradient_direction_and_scale(
            actual,
            expected,
            min_cosine=MHC_FUSED_GRAD_COSINE,
            norm_rtol=0.25,
        )


@pytest.mark.skipif(not _TILELANG_AVAILABLE, reason="TileKernels mHC requires an SM90+ NVIDIA CUDA GPU")
def test_mhc_tilelang_head_matches_eager():
    torch.manual_seed(23)
    device = torch.device("cuda")
    batch, seq_len, hc_mult, hidden = 1, 32, 4, 256
    norm_eps, hc_eps = 1e-6, 1e-6
    x = torch.randn(batch, seq_len, hc_mult, hidden, device=device, dtype=torch.bfloat16)
    fn = torch.randn(hc_mult, hc_mult * hidden, device=device, dtype=torch.float32) * 0.01
    scale = torch.randn(1, device=device, dtype=torch.float32) * 0.01
    base = torch.randn(hc_mult, device=device, dtype=torch.float32) * 0.01
    eager = resolve_op("mhc", "head", "eager").wrapper
    other = resolve_op("mhc", "head", "tilelang").wrapper

    x_o, fn_o, scale_o, base_o = make_grad_leaves(x, fn, scale, base)
    x_e, fn_e, scale_e, base_e = make_grad_leaves(x, fn, scale, base)
    y_o = other(x_o, fn_o, scale_o, base_o, norm_eps, hc_mult, hc_eps)
    y_e = eager(x_e, fn_e, scale_e, base_e, norm_eps, hc_mult, hc_eps)
    torch.testing.assert_close(y_o, y_e, rtol=MHC_FUSED_RTOL, atol=MHC_FUSED_ATOL)

    grad = torch.randn_like(y_o)
    other_grads = torch.autograd.grad((y_o * grad).sum(), (x_o, fn_o, scale_o, base_o))
    eager_grads = torch.autograd.grad((y_e * grad).sum(), (x_e, fn_e, scale_e, base_e))
    for actual, expected in zip(other_grads, eager_grads, strict=True):
        assert_gradient_direction_and_scale(
            actual,
            expected,
            min_cosine=MHC_FUSED_GRAD_COSINE,
            norm_rtol=0.25,
        )


def _mhc_pre_inputs(batch: int, seq_len: int, hc_mult: int, hidden: int, seed: int):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    mix = (2 + hc_mult) * hc_mult
    x = torch.randn(batch, seq_len, hc_mult, hidden, device=device, dtype=torch.bfloat16)
    fn = torch.randn(mix, hc_mult * hidden, device=device, dtype=torch.float32) * 0.01
    scale = torch.randn(3, device=device, dtype=torch.float32) * 0.5
    base = torch.randn(mix, device=device, dtype=torch.float32) * 0.5
    return x, fn, scale, base


def _noncontiguous_last_dim(shape: tuple[int, ...], *, dtype: torch.dtype, seed: int) -> Tensor:
    torch.manual_seed(seed)
    storage = torch.randn(*shape[:-1], shape[-1] * 2, device="cuda", dtype=dtype)
    tensor = storage[..., ::2]
    assert tensor.shape == shape and not tensor.is_contiguous()
    return tensor


@pytest.mark.skipif(not _TRITON_ROCM_AVAILABLE, reason="Triton mHC requires an AMD ROCm GPU")
@pytest.mark.parametrize(("batch", "seq_len", "hidden"), [(1, 5, 1), (1, 32, 256), (2, 37, 320)])
def test_mhc_triton_pre_post_matches_eager(batch: int, seq_len: int, hidden: int):
    hc_mult = 4
    norm_eps, hc_eps, sinkhorn_iters = 1e-6, 1e-6, 20
    x, fn, scale, base = _mhc_pre_inputs(batch, seq_len, hc_mult, hidden, seed=17)
    eager_pre = resolve_op("mhc", "pre", "eager").wrapper
    triton_pre = resolve_op("mhc", "pre", "triton").wrapper
    eager_post = resolve_op("mhc", "post", "eager").wrapper
    triton_post = resolve_op("mhc", "post", "triton").wrapper

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        inference = triton_pre(x, fn, scale, base, norm_eps, hc_mult, sinkhorn_iters, hc_eps)
    with torch.no_grad():
        eager_inference = eager_pre(x, fn, scale, base, norm_eps, hc_mult, sinkhorn_iters, hc_eps)
    for actual, expected in zip(inference, eager_inference, strict=True):
        assert actual.dtype == expected.dtype
        torch.testing.assert_close(actual, expected, rtol=MHC_FUSED_RTOL, atol=MHC_FUSED_ATOL)

    x_t, fn_t, scale_t, base_t = make_grad_leaves(x, fn, scale, base)
    x_e, fn_e, scale_e, base_e = make_grad_leaves(x, fn, scale, base)
    post_t, comb_t, collapsed_t = triton_pre(x_t, fn_t, scale_t, base_t, norm_eps, hc_mult, sinkhorn_iters, hc_eps)
    post_e, comb_e, collapsed_e = eager_pre(x_e, fn_e, scale_e, base_e, norm_eps, hc_mult, sinkhorn_iters, hc_eps)
    # The FP32 mixes only differ from eager by reduction order.
    torch.testing.assert_close(post_t, post_e, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(comb_t, comb_e, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(collapsed_t, collapsed_e, rtol=MHC_FUSED_RTOL, atol=MHC_FUSED_ATOL)

    y_t = triton_post(collapsed_t * 0.75, x_t, post_t, comb_t)
    y_e = eager_post(collapsed_e * 0.75, x_e, post_e, comb_e)
    torch.testing.assert_close(y_t, y_e, rtol=MHC_FUSED_RTOL, atol=MHC_FUSED_ATOL)

    grad = torch.randn_like(y_t)
    triton_grads = torch.autograd.grad((y_t * grad).sum(), (x_t, fn_t, scale_t, base_t))
    eager_grads = torch.autograd.grad((y_e * grad).sum(), (x_e, fn_e, scale_e, base_e))
    for actual, expected in zip(triton_grads, eager_grads, strict=True):
        assert actual.dtype == expected.dtype
        assert_gradient_direction_and_scale(actual, expected, min_cosine=0.999, norm_rtol=0.01)


@pytest.mark.skipif(not _TRITON_ROCM_AVAILABLE, reason="Triton mHC requires an AMD ROCm GPU")
@pytest.mark.parametrize("sinkhorn_iters", [0, 1, 3])
def test_mhc_triton_pre_matches_eager_for_short_sinkhorn(sinkhorn_iters: int):
    hc_mult = 4
    x, fn, scale, base = _mhc_pre_inputs(1, 16, hc_mult, 128, seed=29)
    args = (1e-6, hc_mult, sinkhorn_iters, 1e-6)
    x_t, fn_t, scale_t, base_t = make_grad_leaves(x, fn, scale, base)
    x_e, fn_e, scale_e, base_e = make_grad_leaves(x, fn, scale, base)
    _, comb_t, _ = resolve_op("mhc", "pre", "triton").wrapper(x_t, fn_t, scale_t, base_t, *args)
    _, comb_e, _ = resolve_op("mhc", "pre", "eager").wrapper(x_e, fn_e, scale_e, base_e, *args)
    torch.testing.assert_close(comb_t, comb_e, rtol=1e-5, atol=1e-6)

    grad = torch.randn_like(comb_t)
    triton_grads = torch.autograd.grad((comb_t * grad).sum(), (fn_t, scale_t, base_t))
    eager_grads = torch.autograd.grad((comb_e * grad).sum(), (fn_e, scale_e, base_e))
    for actual, expected in zip(triton_grads, eager_grads, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)


@pytest.mark.skipif(not _TRITON_ROCM_AVAILABLE, reason="Triton mHC requires an AMD ROCm GPU")
def test_mhc_triton_head_matches_eager():
    torch.manual_seed(23)
    device = torch.device("cuda")
    batch, seq_len, hc_mult, hidden = 2, 37, 4, 320
    norm_eps, hc_eps = 1e-6, 1e-6
    x = torch.randn(batch, seq_len, hc_mult, hidden, device=device, dtype=torch.bfloat16)
    fn = torch.randn(hc_mult, hc_mult * hidden, device=device, dtype=torch.float32) * 0.01
    scale = torch.randn(1, device=device, dtype=torch.float32) * 0.5
    base = torch.randn(hc_mult, device=device, dtype=torch.float32) * 0.5
    eager = resolve_op("mhc", "head", "eager").wrapper
    triton_head = resolve_op("mhc", "head", "triton").wrapper

    x_t, fn_t, scale_t, base_t = make_grad_leaves(x, fn, scale, base)
    x_e, fn_e, scale_e, base_e = make_grad_leaves(x, fn, scale, base)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y_t = triton_head(x_t, fn_t, scale_t, base_t, norm_eps, hc_mult, hc_eps)
    y_e = eager(x_e, fn_e, scale_e, base_e, norm_eps, hc_mult, hc_eps)
    torch.testing.assert_close(y_t, y_e, rtol=MHC_FUSED_RTOL, atol=MHC_FUSED_ATOL)

    grad = torch.randn_like(y_t)
    triton_grads = torch.autograd.grad((y_t * grad).sum(), (x_t, fn_t, scale_t, base_t))
    eager_grads = torch.autograd.grad((y_e * grad).sum(), (x_e, fn_e, scale_e, base_e))
    for actual, expected in zip(triton_grads, eager_grads, strict=True):
        assert_gradient_direction_and_scale(actual, expected, min_cosine=0.999, norm_rtol=0.01)


@pytest.mark.skipif(not _TRITON_ROCM_AVAILABLE, reason="Triton mHC requires an AMD ROCm GPU")
@pytest.mark.parametrize(
    ("hc_mult", "hidden"),
    [(1, 33), (2, 33), (4, 7168), (8, 33), (16, 33)],
)
def test_mhc_triton_supported_stream_counts(hc_mult: int, hidden: int):
    def run(implementation: str, x: Tensor, fn: Tensor, scale: Tensor, base: Tensor) -> tuple[Tensor, ...]:
        post, comb, collapsed = resolve_op("mhc", "pre", implementation).wrapper(
            x, fn, scale, base, 1e-6, hc_mult, 3, 1e-6
        )
        mixed = resolve_op("mhc", "post", implementation).wrapper(collapsed * 0.75, x, post, comb)
        # The head reuses the leading rows of the pre parameters.
        head = resolve_op("mhc", "head", implementation).wrapper(
            x, fn[:hc_mult], scale[:1], base[:hc_mult], 1e-6, hc_mult, 1e-6
        )
        return post, comb, collapsed, mixed, head

    x, fn, scale, base = _mhc_pre_inputs(1, 9, hc_mult, hidden, seed=100 + hc_mult)
    leaves_t = make_grad_leaves(x, fn, scale, base)
    leaves_e = make_grad_leaves(x, fn, scale, base)
    values_t = run("triton", *leaves_t)
    values_e = run("eager", *leaves_e)
    for actual, expected in zip(values_t, values_e, strict=True):
        torch.testing.assert_close(actual, expected, rtol=MHC_FUSED_RTOL, atol=MHC_FUSED_ATOL)

    grad_outputs = tuple(torch.randn_like(value) for value in values_t)
    grads_t = torch.autograd.grad(values_t, leaves_t, grad_outputs=grad_outputs)
    grads_e = torch.autograd.grad(values_e, leaves_e, grad_outputs=grad_outputs)
    for actual, expected in zip(grads_t, grads_e, strict=True):
        assert_gradient_direction_and_scale(actual, expected, min_cosine=0.999, norm_rtol=0.01)


@pytest.mark.skipif(not _TRITON_ROCM_AVAILABLE, reason="Triton mHC requires an AMD ROCm GPU")
def test_mhc_triton_empty_sequence_backward():
    hc_mult, hidden = 4, 64
    x, fn, scale, base = _mhc_pre_inputs(1, 0, hc_mult, hidden, seed=37)
    leaves = make_grad_leaves(x, fn, scale, base)
    outputs = resolve_op("mhc", "pre", "triton").wrapper(*leaves, 1e-6, hc_mult, 20, 1e-6)
    sum(output.sum() for output in outputs).backward()
    for tensor in leaves:
        assert tensor.grad is not None
        assert tensor.grad.shape == tensor.shape


@pytest.mark.skipif(not _TRITON_ROCM_AVAILABLE, reason="Triton mHC requires an AMD ROCm GPU")
def test_mhc_triton_post_noncontiguous_direct_gradients():
    batch, seq_len, hc_mult, hidden = 1, 5, 4, 129
    residual = _noncontiguous_last_dim((batch, seq_len, hc_mult, hidden), dtype=torch.bfloat16, seed=41)
    output = _noncontiguous_last_dim((batch, seq_len, hidden), dtype=torch.bfloat16, seed=42)
    post = _noncontiguous_last_dim((batch, seq_len, hc_mult), dtype=torch.float32, seed=43)
    comb = _noncontiguous_last_dim((batch, seq_len, hc_mult, hc_mult), dtype=torch.float32, seed=44)
    grad = _noncontiguous_last_dim(tuple(residual.shape), dtype=torch.bfloat16, seed=45)
    inputs_t = make_grad_leaves(output, residual, post, comb)
    inputs_e = make_grad_leaves(*(tensor.contiguous() for tensor in (output, residual, post, comb)))
    y_t = resolve_op("mhc", "post", "triton").wrapper(*inputs_t)
    y_e = resolve_op("mhc", "post", "eager").wrapper(*inputs_e)
    torch.testing.assert_close(y_t, y_e, rtol=MHC_FUSED_RTOL, atol=MHC_FUSED_ATOL)

    grads_t = torch.autograd.grad(y_t, inputs_t, grad_outputs=grad)
    grads_e = torch.autograd.grad(y_e, inputs_e, grad_outputs=grad.contiguous())
    for actual, expected in zip(grads_t, grads_e, strict=True):
        assert_gradient_direction_and_scale(actual, expected, min_cosine=0.999, norm_rtol=0.01)


@pytest.mark.skipif(not _TRITON_ROCM_AVAILABLE, reason="Triton mHC requires an AMD ROCm GPU")
@pytest.mark.parametrize(
    ("residual_dtype", "output_dtype"),
    [(torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)],
)
def test_mhc_triton_post_promotes_mixed_precision_inputs(residual_dtype: torch.dtype, output_dtype: torch.dtype):
    torch.manual_seed(47)
    batch, seq_len, hc_mult, hidden = 2, 37, 4, 320
    output = torch.randn(batch, seq_len, hidden, device="cuda", dtype=output_dtype)
    residual = torch.randn(batch, seq_len, hc_mult, hidden, device="cuda", dtype=residual_dtype)
    post = torch.rand(batch, seq_len, hc_mult, device="cuda") * 2
    comb = torch.softmax(torch.randn(batch, seq_len, hc_mult, hc_mult, device="cuda"), dim=-1)
    inputs_t = make_grad_leaves(output, residual, post, comb)
    inputs_e = make_grad_leaves(output, residual, post, comb)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y_t = resolve_op("mhc", "post", "triton").wrapper(*inputs_t)
        y_e = resolve_op("mhc", "post", "eager").wrapper(*inputs_e)
    assert y_t.dtype == y_e.dtype == torch.float32
    torch.testing.assert_close(y_t, y_e, rtol=MHC_FUSED_RTOL, atol=MHC_FUSED_ATOL)

    grad = torch.randn_like(y_t)
    grads_t = torch.autograd.grad(y_t, inputs_t, grad_outputs=grad)
    grads_e = torch.autograd.grad(y_e, inputs_e, grad_outputs=grad)
    for actual, expected in zip(grads_t, grads_e, strict=True):
        assert actual.dtype == expected.dtype
        assert_gradient_direction_and_scale(actual, expected, min_cosine=0.999, norm_rtol=0.01)


@pytest.mark.skipif(not _TRITON_ROCM_AVAILABLE, reason="Triton mHC requires an AMD ROCm GPU")
def test_mhc_triton_rejects_invalid_contracts():
    hc_mult, hidden = 4, 64
    x, fn, scale, base = _mhc_pre_inputs(1, 8, hc_mult, hidden, seed=53)
    pre = resolve_op("mhc", "pre", "triton").wrapper
    post_op = resolve_op("mhc", "post", "triton").wrapper
    with pytest.raises(ValueError, match="scale shape"):
        pre(x, fn, scale.view(1, 3), base, 1e-6, hc_mult, 20, 1e-6)
    with pytest.raises(ValueError, match="base shape"):
        pre(x, fn, scale, base.view(1, -1), 1e-6, hc_mult, 20, 1e-6)
    with pytest.raises(ValueError, match="nonzero hidden"):
        pre(x[..., :0], fn[:, :0], scale, base, 1e-6, hc_mult, 20, 1e-6)

    output = torch.randn(1, 8, hidden, device="cuda", dtype=torch.float32)
    post = torch.randn(1, 8, hc_mult, device="cuda")
    comb = torch.randn(1, 8, hc_mult, hc_mult, device="cuda")
    with pytest.raises(TypeError, match="float16, bfloat16, or float32"):
        post_op(output.to(torch.int32), x.to(torch.int32), post, comb)


@pytest.mark.skipif(not _TRITON_ROCM_AVAILABLE, reason="Triton mHC requires an AMD ROCm GPU")
def test_mhc_triton_mix_tail_rejects_double_backward():
    from veomni.ops.kernels.mhc.vendor.triton_mhc import mhc_mix_tail

    hc_mult = 4
    channels = (2 + hc_mult) * hc_mult
    mixes = torch.ones(3, channels, device="cuda", requires_grad=True)
    scale = torch.full((3,), 2.0, device="cuda", requires_grad=True)
    base = torch.zeros(channels, device="cuda")
    _, post, _ = mhc_mix_tail(mixes, scale, base, hc_mult, 2.0, 1e-6)
    # A differentiable upstream gradient exercises once_differentiable's explicit error.
    upstream = torch.ones_like(post, requires_grad=True)
    (d_scale,) = torch.autograd.grad(post, scale, grad_outputs=upstream, create_graph=True)
    with pytest.raises(RuntimeError, match="once_differentiable"):
        d_scale.sum().backward()


@pytest.mark.parametrize("variant", ["pre", "post", "head"])
def test_mhc_explicit_triton_selection_rejects_cpu(variant: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("veomni.ops.registry.get_device_type", lambda: "cpu")
    with pytest.raises(RuntimeError, match="not registered for device 'cpu'"):
        resolve_op("mhc", variant, "triton")


def test_mhc_triton_validates_inputs_before_importing_the_kernels(monkeypatch: pytest.MonkeyPatch):
    vendor_module = "veomni.ops.kernels.mhc.vendor.triton_mhc"
    monkeypatch.delitem(sys.modules, vendor_module, raising=False)
    hc_mult, hidden = 4, 8
    mix = (2 + hc_mult) * hc_mult
    x = torch.randn(1, 3, hc_mult, hidden, dtype=torch.bfloat16)
    fn = torch.randn(mix, hc_mult * hidden)
    scale = torch.randn(3)
    base = torch.randn(mix)
    pre_args = (fn, scale, base, 1e-6, hc_mult, 20, 1e-6)

    with pytest.raises(TypeError, match="float16, bfloat16, or float32"):
        pre_triton.wrapper(x.double(), *pre_args)
    with pytest.raises(ValueError, match="batch, sequence, hc, hidden"):
        pre_triton.wrapper(x[0], *pre_args)
    with pytest.raises(ValueError, match="supports hc_mult"):
        pre_triton.wrapper(x[:, :, :3], fn, scale, base, 1e-6, 3, 20, 1e-6)
    with pytest.raises(ValueError, match="GPU tensor"):
        pre_triton.wrapper(x, *pre_args)
    with pytest.raises(ValueError, match="GPU tensor"):
        post_triton.wrapper(x[:, :, 0], x, torch.randn(1, 3, hc_mult), torch.randn(1, 3, hc_mult, hc_mult))
    with pytest.raises(ValueError, match="GPU tensor"):
        head_triton.wrapper(x, fn[:hc_mult], scale[:1], base[:hc_mult], 1e-6, hc_mult, 1e-6)
    assert vendor_module not in sys.modules


def test_mhc_cann_pre_passes_fp32_parameters_in_kernel_order(monkeypatch: pytest.MonkeyPatch):
    calls = []
    monkeypatch.setattr(pre_cann, "npu_mhc_pre_sinkhorn", lambda *args: calls.append(args) or args[:3])
    hc_mult, hidden = 4, 8
    mix = (2 + hc_mult) * hc_mult
    x = torch.randn(1, 3, hc_mult, hidden, dtype=torch.bfloat16)
    fn = torch.randn(hc_mult * hidden, mix, dtype=torch.bfloat16).t()
    scale = torch.randn(3, dtype=torch.bfloat16)
    base = torch.randn(mix, dtype=torch.bfloat16)

    pre_cann.wrapper(x, fn, scale, base, 1e-6, hc_mult, 20, 2e-3)

    ((kernel_x, kernel_fn, kernel_scale, kernel_base, *scalars),) = calls
    assert kernel_x is x
    assert all(tensor.dtype == torch.float32 for tensor in (kernel_fn, kernel_scale, kernel_base))
    assert kernel_fn.is_contiguous()
    # The kernel takes hc_eps before norm_eps, the reverse of the op contract.
    assert scalars == [hc_mult, 20, 2e-3, 1e-6]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_mhc_cann_pre_premix_passes_fp32_parameters_in_kernel_order(monkeypatch: pytest.MonkeyPatch):
    kernel_calls = []
    hc_mult, hidden = 4, 8

    def fake_kernel(x, phi, alpha, bias, *scalars, pre_mix=None):
        kernel_calls.append((x, phi, alpha, bias, scalars, pre_mix))
        shape = (1, 3, hidden)
        return (
            torch.zeros(*shape, dtype=torch.bfloat16),
            torch.zeros(*shape, dtype=torch.float32),
            torch.zeros(1, 3, hc_mult * hc_mult, dtype=torch.float32),
            torch.zeros(*shape, dtype=torch.float32),
        )

    # The real vendor adapter runs so its pre_mix.contiguous() is exercised.
    monkeypatch.setattr(npu_mhc, "_mhc_ops", lambda: SimpleNamespace(mhc_pre_sinkhorn=fake_kernel))
    monkeypatch.setattr(pre_cann, "premix_supported", lambda: True)
    collapse_calls = []
    monkeypatch.setattr(pre_cann, "npu_mhc_pre_sinkhorn", lambda *args: collapse_calls.append(args) or (args[0],) * 3)
    eager_calls = []
    monkeypatch.setattr(pre_cann._eager, "wrapper", lambda *args, **kwargs: eager_calls.append(kwargs) or (None,) * 3)
    mix = (2 + hc_mult) * hc_mult
    x = torch.randn(1, 3, hc_mult, hidden, dtype=torch.bfloat16, requires_grad=True)
    fn = torch.randn(hc_mult * hidden, mix, dtype=torch.bfloat16).t().requires_grad_(True)
    scale = torch.randn(3, dtype=torch.bfloat16, requires_grad=True)
    base = torch.randn(mix, dtype=torch.bfloat16, requires_grad=True)
    # A transposed size-1 axis would still be contiguous, so transpose the hidden axis instead.
    pre_mix = torch.rand(1, hc_mult, 3).transpose(1, 2).requires_grad_(True)  # [1, 3, hc_mult]
    assert not pre_mix.is_contiguous()

    # The fused kernel only runs when an input requires grad (training leaves here).
    out = pre_cann.wrapper(x, fn, scale, base, 1e-6, hc_mult, 20, 2e-3, collapse=False, pre_mix=pre_mix)

    assert len(out) == 4
    ((kernel_x, kernel_fn, kernel_scale, kernel_base, scalars, kernel_pre_mix),) = kernel_calls
    assert kernel_x is x
    assert all(tensor.dtype == torch.float32 for tensor in (kernel_fn, kernel_scale, kernel_base))
    assert kernel_fn.is_contiguous()
    assert kernel_pre_mix.is_contiguous()
    torch.testing.assert_close(kernel_pre_mix, pre_mix)
    # The kernel takes hc_eps before norm_eps, the reverse of the op contract.
    assert scalars == (hc_mult, 20, 2e-3, 1e-6)
    assert collapse_calls == []
    # Without pre_mix the three-tensor form is the eager pre transform, as before.
    pre_cann.wrapper(x, fn, scale, base, 1e-6, hc_mult, 20, 2e-3, collapse=False)
    assert eager_calls == [{"collapse": False, "pre_mix": None}]
    # Builds without the pre-mix kernel keep the eager pre transform for V4.1 too.
    monkeypatch.setattr(pre_cann, "premix_supported", lambda: False)
    out = pre_cann.wrapper(x, fn, scale, base, 1e-6, hc_mult, 20, 2e-3, collapse=False, pre_mix=pre_mix)
    assert len(out) == 3 and len(kernel_calls) == 1
    assert eager_calls[-1]["collapse"] is False and eager_calls[-1]["pre_mix"] is pre_mix
    # The DeepSeek-V4 collapsed form keeps the collapsed CANN kernel and its three-tensor contract.
    out = pre_cann.wrapper(x, fn, scale, base, 1e-6, hc_mult, 20, 2e-3, collapse=True, pre_mix=pre_mix)
    assert len(out) == 3 and len(collapse_calls) == 1


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_mhc_cann_pre_premix_routes_calls_without_gradients_to_eager(monkeypatch: pytest.MonkeyPatch):
    """The vendor omits ``h_pre`` when nothing requires grad; such calls keep the four-output eager pre-mix."""
    hc_mult, hidden = 4, 8
    kernel_calls = []

    def fake_kernel(x, phi, alpha, bias, *scalars, pre_mix=None):
        kernel_calls.append(scalars)
        pre = torch.zeros(1, 3, hidden, dtype=torch.float32)
        comb = torch.zeros(1, 3, hc_mult * hc_mult, dtype=torch.float32)
        if not (torch.is_grad_enabled() and any(t.requires_grad for t in (x, phi, alpha, bias, pre_mix))):
            return pre.to(torch.bfloat16), pre, comb
        return pre, pre, comb, pre

    monkeypatch.setattr(npu_mhc, "_mhc_ops", lambda: SimpleNamespace(mhc_pre_sinkhorn=fake_kernel))
    monkeypatch.setattr(pre_cann, "premix_supported", lambda: True)
    eager_calls = []
    monkeypatch.setattr(pre_cann._eager, "wrapper", lambda *args, **kwargs: eager_calls.append(kwargs) or (None,) * 4)
    mix = (2 + hc_mult) * hc_mult
    x = torch.randn(1, 3, hc_mult, hidden, dtype=torch.bfloat16)
    fn = torch.randn(hc_mult * hidden, mix, dtype=torch.bfloat16).t()
    scale = torch.randn(3, dtype=torch.bfloat16)
    base = torch.randn(mix, dtype=torch.bfloat16)
    pre_mix = torch.rand(1, 3, hc_mult)
    leaves = [t.detach().requires_grad_(True) for t in (x, fn, scale, base, pre_mix)]

    out = pre_cann.wrapper(*leaves[:4], 1e-6, hc_mult, 20, 2e-3, collapse=False, pre_mix=leaves[4])
    assert len(out) == 4 and kernel_calls == [(hc_mult, 20, 2e-3, 1e-6)] and eager_calls == []

    # Evaluation (``torch.no_grad()`` drops the gradient tracking of the FP32 parameter copies).
    with torch.no_grad():
        out = pre_cann.wrapper(x, fn, scale, base, 1e-6, hc_mult, 20, 2e-3, collapse=False, pre_mix=pre_mix)
    assert len(out) == 4 and len(kernel_calls) == 1
    assert eager_calls[-1] == {"collapse": False, "pre_mix": pre_mix}
    # A frozen block with grad enabled but every input detached.
    out = pre_cann.wrapper(x, fn, scale, base, 1e-6, hc_mult, 20, 2e-3, collapse=False, pre_mix=pre_mix)
    assert len(out) == 4 and len(kernel_calls) == 1 and len(eager_calls) == 2
    # The kernel validates 20 Sinkhorn iterations only; other counts keep eager pre and the requested count.
    out = pre_cann.wrapper(*leaves[:4], 1e-6, hc_mult, 4, 2e-3, collapse=False, pre_mix=leaves[4])
    assert len(out) == 4 and len(kernel_calls) == 1 and len(eager_calls) == 3


def test_mhc_pre_tilelang_no_grad_premix_keeps_the_collapse_adapter(monkeypatch: pytest.MonkeyPatch):
    """Evaluation computes the coefficients with eager pre and collapses ``pre_mix`` through the ``mhc/collapse`` adapter."""
    from veomni.ops.kernels.mhc.pre import tilelang as pre_tilelang

    eager_calls, collapse_calls = [], []
    monkeypatch.setattr(
        pre_tilelang._eager, "wrapper", lambda *args, **kwargs: eager_calls.append(kwargs) or (0, 1, 2)
    )
    monkeypatch.setattr(pre_tilelang._collapse, "wrapper", lambda *args: collapse_calls.append(args) or 3)
    hc_mult, hidden = 4, 8
    x = torch.randn(1, 3, hc_mult, hidden)
    fn, scale, base = torch.randn(1), torch.randn(3), torch.randn(1)
    pre_mix = torch.rand(1, 3, hc_mult)

    with torch.no_grad():
        out = pre_tilelang.wrapper(x, fn, scale, base, 1e-6, hc_mult, 20, 2e-3, collapse=False, pre_mix=pre_mix)

    assert out == (0, 1, 2, 3)
    assert eager_calls == [{"collapse": False}]
    assert collapse_calls == [(x, pre_mix)]


@pytest.mark.skipif(not _CANN_AVAILABLE, reason="CANN mHC requires Ascend NPU and cann_ops_transformer")
def test_mhc_cann_pre_post_matches_eager():
    torch.manual_seed(29)
    device = get_device_type()
    batch, seq_len, hc_mult, hidden = 1, 8, 4, 128
    norm_eps, hc_eps, sinkhorn_iters = 1e-6, 1e-6, 20
    mix = (2 + hc_mult) * hc_mult
    x = torch.randn(batch, seq_len, hc_mult, hidden, device=device, dtype=torch.bfloat16)
    fn = torch.randn(mix, hc_mult * hidden, device=device, dtype=torch.float32) * 0.01
    scale = torch.randn(3, device=device, dtype=torch.float32) * 0.01
    base = torch.randn(mix, device=device, dtype=torch.float32) * 0.01
    eager_pre = resolve_op("mhc", "pre", "eager").wrapper
    other_pre = resolve_op("mhc", "pre", "cann").wrapper
    eager_post = resolve_op("mhc", "post", "eager").wrapper
    other_post = resolve_op("mhc", "post", "cann").wrapper

    x_o, fn_o, scale_o, base_o = make_grad_leaves(x, fn, scale, base)
    x_e, fn_e, scale_e, base_e = make_grad_leaves(x, fn, scale, base)
    post_o, comb_o, collapsed_o = other_pre(x_o, fn_o, scale_o, base_o, norm_eps, hc_mult, sinkhorn_iters, hc_eps)
    post_e, comb_e, collapsed_e = eager_pre(x_e, fn_e, scale_e, base_e, norm_eps, hc_mult, sinkhorn_iters, hc_eps)
    y_o = other_post(collapsed_o * 0.75, x_o, post_o, comb_o)
    y_e = eager_post(collapsed_e * 0.75, x_e, post_e, comb_e)

    for actual, expected in ((post_o, post_e), (comb_o, comb_e), (collapsed_o, collapsed_e), (y_o, y_e)):
        torch.testing.assert_close(actual, expected, rtol=MHC_CANN_RTOL, atol=MHC_CANN_ATOL)

    grad = torch.randn_like(y_o)
    other_grads = torch.autograd.grad((y_o * grad).sum(), (x_o, fn_o, scale_o, base_o))
    eager_grads = torch.autograd.grad((y_e * grad).sum(), (x_e, fn_e, scale_e, base_e))
    for actual, expected in zip(other_grads, eager_grads, strict=True):
        assert_gradient_direction_and_scale(
            actual,
            expected,
            min_cosine=MHC_FUSED_GRAD_COSINE,
            norm_rtol=0.25,
        )


def test_mhc_cann_head_is_the_eager_math():
    cann_head = OP_REGISTRY._entries["mhc", "head", "cann", "npu"]
    assert cann_head.wrapper is resolve_op("mhc", "head", "eager").wrapper


@pytest.mark.skipif(
    not (_CANN_AVAILABLE and pre_cann.premix_supported()),
    reason="CANN mHC pre-mix requires Ascend NPU and cann_ops_transformer with mhc_pre_sinkhorn(pre_mix=...)",
)
def test_mhc_cann_pre_premix_matches_eager():
    torch.manual_seed(31)
    device = get_device_type()
    batch, seq_len, hc_mult, hidden = 1, 8, 4, 128
    norm_eps, hc_eps, sinkhorn_iters = 1e-6, 1e-6, 20
    mix = (2 + hc_mult) * hc_mult
    x = torch.randn(batch, seq_len, hc_mult, hidden, device=device, dtype=torch.bfloat16)
    fn = torch.randn(mix, hc_mult * hidden, device=device, dtype=torch.float32) * 0.01
    scale = torch.randn(3, device=device, dtype=torch.float32) * 0.01
    base = torch.randn(mix, device=device, dtype=torch.float32) * 0.01
    pre_mix = torch.rand(batch, seq_len, hc_mult, device=device, dtype=torch.float32)
    eager_pre = resolve_op("mhc", "pre", "eager").wrapper
    other_pre = resolve_op("mhc", "pre", "cann").wrapper

    x_o, fn_o, scale_o, base_o, pm_o = make_grad_leaves(x, fn, scale, base, pre_mix)
    x_e, fn_e, scale_e, base_e, pm_e = make_grad_leaves(x, fn, scale, base, pre_mix)
    outputs_o = other_pre(
        x_o, fn_o, scale_o, base_o, norm_eps, hc_mult, sinkhorn_iters, hc_eps, collapse=False, pre_mix=pm_o
    )
    outputs_e = eager_pre(
        x_e, fn_e, scale_e, base_e, norm_eps, hc_mult, sinkhorn_iters, hc_eps, collapse=False, pre_mix=pm_e
    )
    for actual, expected in zip(outputs_o, outputs_e, strict=True):
        torch.testing.assert_close(actual.float(), expected.float(), rtol=MHC_CANN_RTOL, atol=MHC_CANN_ATOL)
    # The next layer feeds `pre` back as `pre_mix`, which must stay fp32; `collapsed` joins the
    # residual stream in the hidden dtype, like the eager collapse.
    assert outputs_o[0].dtype == torch.float32
    assert outputs_o[3].dtype == outputs_e[3].dtype == x.dtype

    grad_outputs = tuple(torch.randn_like(t) for t in outputs_o)
    other_grads = torch.autograd.grad(outputs_o, (x_o, fn_o, scale_o, base_o, pm_o), grad_outputs)
    eager_grads = torch.autograd.grad(outputs_e, (x_e, fn_e, scale_e, base_e, pm_e), grad_outputs)
    for actual, expected in zip(other_grads, eager_grads, strict=True):
        assert_gradient_direction_and_scale(
            actual,
            expected,
            min_cosine=MHC_FUSED_GRAD_COSINE,
            norm_rtol=0.25,
        )


@pytest.mark.skipif(not _TILELANG_AVAILABLE, reason="TileKernels mHC requires an SM90+ NVIDIA CUDA GPU")
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("seq_len", [33, 95, 160])
def test_mhc_tilelang_matches_eager_at_unaligned_sequence_lengths(batch: int, seq_len: int):
    """The kernels tile the query axis without a length guard, so the row pads.

    A packed dynamic-batch step puts each sample's span wherever it lands, and
    ``cp_size > 1`` slices that span further, so ``seq_len % 128 != 0`` is the
    normal case rather than an edge. Before the row padded, the tail tile read
    and wrote past the tensor: on a 256k run that turned one step's gradient into
    NaN and the next step's ``optimizer.step()`` into NaN weights.

    Both directions are checked because they pad differently -- the fused
    inference collapse on 32, ``mhc_pre_norm_fn`` and its backward on 128.
    """
    torch.manual_seed(seq_len * 10 + batch)
    device = torch.device("cuda")
    hc_mult, hidden = 4, 256
    norm_eps, hc_eps, sinkhorn_iters = 1e-6, 1e-6, 20
    mix = (2 + hc_mult) * hc_mult
    x = torch.randn(batch, seq_len, hc_mult, hidden, device=device, dtype=torch.bfloat16)
    fn = torch.randn(mix, hc_mult * hidden, device=device, dtype=torch.float32) * 0.01
    scale = torch.randn(3, device=device, dtype=torch.float32) * 0.01
    base = torch.randn(mix, device=device, dtype=torch.float32) * 0.01
    eager_pre = resolve_op("mhc", "pre", "eager").wrapper
    other_pre = resolve_op("mhc", "pre", "tilelang").wrapper

    with torch.no_grad():
        inference = other_pre(x, fn, scale, base, norm_eps, hc_mult, sinkhorn_iters, hc_eps)
        eager_inference = eager_pre(x, fn, scale, base, norm_eps, hc_mult, sinkhorn_iters, hc_eps)
    for actual, expected in zip(inference, eager_inference, strict=True):
        torch.testing.assert_close(actual, expected, rtol=MHC_FUSED_RTOL, atol=MHC_FUSED_ATOL)
        assert actual.shape[1] == seq_len
        # ``batch=2`` is where a plain slice is not enough: the padded buffer leaves
        # a gap between the samples, so ``[:, :seq_len]`` of it is non-contiguous and
        # keeps the whole padded allocation alive. Each returned tensor has to be
        # contiguous in its own right.
        assert actual.is_contiguous(), f"batch={batch}: padded output must be trimmed to a contiguous tensor"

    x_o, fn_o, scale_o, base_o = make_grad_leaves(x, fn, scale, base)
    x_e, fn_e, scale_e, base_e = make_grad_leaves(x, fn, scale, base)
    post_o, comb_o, collapsed_o = other_pre(x_o, fn_o, scale_o, base_o, norm_eps, hc_mult, sinkhorn_iters, hc_eps)
    post_e, comb_e, collapsed_e = eager_pre(x_e, fn_e, scale_e, base_e, norm_eps, hc_mult, sinkhorn_iters, hc_eps)
    for actual, expected, name in (
        (post_o, post_e, "post"),
        (comb_o, comb_e, "comb"),
        (collapsed_o, collapsed_e, "collapsed"),
    ):
        assert actual.shape == expected.shape, (name, actual.shape, expected.shape)
        torch.testing.assert_close(actual, expected, rtol=MHC_FUSED_RTOL, atol=MHC_FUSED_ATOL)
        assert actual.is_contiguous(), f"batch={batch} {name}: gradient-carrying output must be contiguous"

    # All three outputs get a non-zero upstream gradient. Differentiating only
    # ``collapsed`` would leave ``post`` and ``comb`` at zero and never exercise
    # ``_mhc_sinkhorn_bwd`` or the ``post`` / ``comb`` branches of
    # ``_mhc_pre_split_mixes_bwd`` -- which tile at ``token_block_size=32`` with no
    # length guard, the same class of bug the forward padding fixes. The seed is
    # fixed so both rows see identical gradients.
    gen = torch.Generator(device=device).manual_seed(seq_len * 10 + batch)
    weights = {
        name: torch.randn(out.shape, device=device, dtype=out.dtype, generator=gen)
        for name, out in (("post", post_o), ("comb", comb_o), ("collapsed", collapsed_o))
    }

    def weighted_sum(post, comb, collapsed):
        return (
            (post * weights["post"]).sum() + (comb * weights["comb"]).sum() + (collapsed * weights["collapsed"]).sum()
        )

    other_grads = torch.autograd.grad(weighted_sum(post_o, comb_o, collapsed_o), (x_o, fn_o, scale_o, base_o))
    eager_grads = torch.autograd.grad(weighted_sum(post_e, comb_e, collapsed_e), (x_e, fn_e, scale_e, base_e))
    for actual, expected in zip(other_grads, eager_grads, strict=True):
        assert torch.isfinite(actual).all(), "padded backward must not read uninitialized memory"
        assert_gradient_direction_and_scale(actual, expected, min_cosine=MHC_FUSED_GRAD_COSINE, norm_rtol=0.25)


@pytest.mark.skipif(not _TILELANG_AVAILABLE, reason="TileKernels mHC requires an SM90+ NVIDIA CUDA GPU")
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("seq_len", [33, 95])
def test_mhc_tilelang_head_matches_eager_at_unaligned_sequence_lengths(batch: int, seq_len: int):
    """The final collapse runs the same unguarded tiling as ``pre``.

    ``batch=2`` is the case a single sample cannot check: padding leaves a gap
    between the samples, so the trim has to restore each one's own rows rather than
    a prefix of the flattened buffer.
    """
    torch.manual_seed(seq_len * 10 + batch + 1)
    device = torch.device("cuda")
    hc_mult, hidden = 4, 256
    norm_eps, hc_eps = 1e-6, 1e-6
    x = torch.randn(batch, seq_len, hc_mult, hidden, device=device, dtype=torch.bfloat16)
    fn = torch.randn(hc_mult, hc_mult * hidden, device=device, dtype=torch.float32) * 0.01
    scale = torch.randn(1, device=device, dtype=torch.float32) * 0.01
    base = torch.randn(hc_mult, device=device, dtype=torch.float32) * 0.01
    eager = resolve_op("mhc", "head", "eager").wrapper
    other = resolve_op("mhc", "head", "tilelang").wrapper

    x_o, fn_o, scale_o, base_o = make_grad_leaves(x, fn, scale, base)
    x_e, fn_e, scale_e, base_e = make_grad_leaves(x, fn, scale, base)
    y_o = other(x_o, fn_o, scale_o, base_o, norm_eps, hc_mult, hc_eps)
    y_e = eager(x_e, fn_e, scale_e, base_e, norm_eps, hc_mult, hc_eps)
    assert y_o.shape == y_e.shape
    torch.testing.assert_close(y_o, y_e, rtol=MHC_FUSED_RTOL, atol=MHC_FUSED_ATOL)
    assert y_o.is_contiguous(), f"batch={batch}: padded collapse output must be trimmed to a contiguous tensor"

    # ``make_grad_leaves`` above is only meaningful if a backward actually runs: the
    # head path goes through ``_mhc_pre_norm_fn_bwd_mul``, whose 128-token tiling has
    # the same missing length guard as the forward's 32-token one. Comparing against
    # eager is what pins the padded rows' gradients, and the finiteness check is what
    # catches a tail block reading uninitialized memory.
    gen = torch.Generator(device=device).manual_seed(seq_len * 10 + batch + 1)
    grad = torch.randn(y_o.shape, device=device, dtype=y_o.dtype, generator=gen)
    other_grads = torch.autograd.grad((y_o * grad).sum(), (x_o, fn_o, scale_o, base_o))
    eager_grads = torch.autograd.grad((y_e * grad).sum(), (x_e, fn_e, scale_e, base_e))
    for actual, expected in zip(other_grads, eager_grads, strict=True):
        assert torch.isfinite(actual).all(), "padded backward must not read uninitialized memory"
        assert_gradient_direction_and_scale(actual, expected, min_cosine=MHC_FUSED_GRAD_COSINE, norm_rtol=0.25)


def test_pad_token_axis_returns_row_major_contiguous():
    """``F.pad`` preserves ``channels_last``; the kernels ``view`` the result."""
    from veomni.ops.kernels.mhc.helper import TOKEN_ALIGN, pad_token_axis

    for seq_len in (33, TOKEN_ALIGN):
        x = torch.randn(2, seq_len, 4, 256).to(memory_format=torch.channels_last)
        padded, reported = pad_token_axis(x, TOKEN_ALIGN)
        assert reported == seq_len
        assert padded.is_contiguous(), seq_len
        assert padded.shape[1] % TOKEN_ALIGN == 0


def test_pad_token_axis_returns_a_new_tensor_for_aligned_but_strided_input():
    """An aligned input still comes back contiguous, so identity is not the trim test.

    This is the case that made ``hs is not hidden_streams`` wrong: a non-contiguous
    input of an already-aligned length is copied by ``.contiguous()``, so the
    identity check sees "changed" even though nothing was padded. Callers must
    compare shapes instead -- and then the trim is a no-op.
    """
    from veomni.ops.kernels.mhc.helper import TOKEN_ALIGN, pad_token_axis, trim_token_axis

    base = torch.randn(2, TOKEN_ALIGN, 4, 512)
    strided = base[..., ::2]  # aligned length, non-contiguous
    assert not strided.is_contiguous()
    padded, reported = pad_token_axis(strided, TOKEN_ALIGN)
    assert reported == TOKEN_ALIGN
    assert padded.shape[1] == TOKEN_ALIGN
    assert padded.is_contiguous()
    assert padded is not strided, "a copy here is expected; the trim must not rely on identity"

    trimmed = trim_token_axis(padded, reported)
    assert trimmed.shape[1] == reported
    assert trimmed.is_contiguous()


@pytest.mark.parametrize("batch", [1, 2])
def test_trim_token_axis_drops_padding_and_stays_contiguous(batch: int):
    """A slice of a padded ``[batch, aligned, ...]`` buffer is not contiguous for ``batch > 1``.

    The gap between samples is what a plain slice keeps: it both strides over the
    padding and pins the whole padded allocation. ``trim_token_axis`` has to return
    a fresh contiguous tensor, and a no-op when nothing was padded.
    """
    from veomni.ops.kernels.mhc.helper import trim_token_axis

    aligned, seq_len = 128, 33
    padded = torch.randn(batch, aligned, 4, 8)
    trimmed = trim_token_axis(padded, seq_len)
    assert trimmed.shape == (batch, seq_len, 4, 8)
    assert trimmed.is_contiguous()
    torch.testing.assert_close(trimmed, padded[:, :seq_len])
    if batch > 1:
        assert not padded[:, :seq_len].is_contiguous(), "the premise: a batch-2 slice is strided"

    # Nothing padded: same tensor back when it is already contiguous.
    whole = trim_token_axis(padded, aligned)
    assert whole.shape[1] == aligned
    assert whole.is_contiguous()


def test_mhc_pre_staggered_and_collapse_eager_match_pre_and_gradients():
    """Staggered ``mhc/pre(collapse=False)`` + ``mhc/collapse`` reproduce ``mhc/pre`` forward and backward."""
    torch.manual_seed(1)
    batch, seq_len, hc_mult, hidden = 2, 6, 4, 32
    norm_eps, hc_eps, sinkhorn_iters = 1e-6, 1e-6, 4
    mix = (2 + hc_mult) * hc_mult
    x = torch.randn(batch, seq_len, hc_mult, hidden)
    fn = torch.randn(mix, hc_mult * hidden) * 0.01
    scale = torch.randn(3) * 0.01
    base = torch.randn(mix) * 0.01

    x_pre, fn_pre, scale_pre, base_pre = make_grad_leaves(x, fn, scale, base)
    post_ref, comb_ref, collapsed_ref = resolve_op("mhc", "pre", "eager").wrapper(
        x_pre, fn_pre, scale_pre, base_pre, norm_eps, hc_mult, sinkhorn_iters, hc_eps
    )

    x_c, fn_c, scale_c, base_c = make_grad_leaves(x, fn, scale, base)
    pre_c, post_c, comb_c = resolve_op("mhc", "pre", "eager").wrapper(
        x_c, fn_c, scale_c, base_c, norm_eps, hc_mult, sinkhorn_iters, hc_eps, collapse=False
    )
    collapsed_c = resolve_op("mhc", "collapse", "eager").wrapper(x_c, pre_c)

    torch.testing.assert_close(post_c, post_ref, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(comb_c, comb_ref, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(collapsed_c, collapsed_ref, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    grad_outputs = tuple(torch.randn_like(t) for t in (post_c, comb_c, collapsed_c))
    ref_grads = torch.autograd.grad(
        (post_ref, comb_ref, collapsed_ref), (x_pre, fn_pre, scale_pre, base_pre), grad_outputs
    )
    got_grads = torch.autograd.grad((post_c, comb_c, collapsed_c), (x_c, fn_c, scale_c, base_c), grad_outputs)
    for got, ref in zip(got_grads, ref_grads, strict=True):
        torch.testing.assert_close(got, ref, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)

    # Unsupported non-CUDA input cleanly falls back to exact eager math in tilelang wrappers.
    from veomni.ops.kernels.mhc.collapse import tilelang as collapse_tilelang
    from veomni.ops.kernels.mhc.pre import tilelang as pre_tilelang

    x_fb, fn_fb, scale_fb, base_fb = make_grad_leaves(x, fn, scale, base)
    pre_fb, post_fb, comb_fb = pre_tilelang.wrapper(
        x_fb, fn_fb, scale_fb, base_fb, norm_eps, hc_mult, sinkhorn_iters, hc_eps, collapse=False
    )
    out_fb = collapse_tilelang.wrapper(x_fb, pre_fb)
    torch.testing.assert_close(post_fb, post_ref, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(comb_fb, comb_ref, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(out_fb, collapsed_ref, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    fb_grads = torch.autograd.grad((post_fb, comb_fb, out_fb), (x_fb, fn_fb, scale_fb, base_fb), grad_outputs)
    for got, ref in zip(fb_grads, ref_grads, strict=True):
        torch.testing.assert_close(got, ref, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)

    # Rank-3 [S, hc, D] inputs collapse along dim=-2 in both eager and tilelang-fallback paths.
    x_3d, pre_3d = x[0], pre_c[0].detach()
    c_eager_3d = resolve_op("mhc", "collapse", "eager").wrapper(x_3d, pre_3d)
    c_tl_3d = collapse_tilelang.wrapper(x_3d, pre_3d)
    assert c_eager_3d.shape == (seq_len, hidden)
    torch.testing.assert_close(c_eager_3d, collapsed_c[0].detach(), atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(c_tl_3d, c_eager_3d, atol=EAGER_ATOL, rtol=EAGER_RTOL)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_mhc_pre_eager_premix_matches_staggered_collapse():
    """``mhc/pre(collapse=False, pre_mix=...)`` fuses the staggered collapse and its ``pre_mix`` gradient."""
    torch.manual_seed(2)
    batch, seq_len, hc_mult, hidden = 2, 6, 4, 32
    norm_eps, hc_eps, sinkhorn_iters = 1e-6, 1e-6, 4
    mix = (2 + hc_mult) * hc_mult
    eager_pre = resolve_op("mhc", "pre", "eager").wrapper
    eager_collapse = resolve_op("mhc", "collapse", "eager").wrapper
    x = torch.randn(batch, seq_len, hc_mult, hidden)
    fn = torch.randn(mix, hc_mult * hidden) * 0.01
    scale = torch.randn(3) * 0.01
    base = torch.randn(mix) * 0.01
    pre_mix = torch.rand(batch, seq_len, hc_mult)

    x_f, fn_f, scale_f, base_f, pm_f = make_grad_leaves(x, fn, scale, base, pre_mix)
    outputs_f = eager_pre(
        x_f, fn_f, scale_f, base_f, norm_eps, hc_mult, sinkhorn_iters, hc_eps, collapse=False, pre_mix=pm_f
    )

    x_r, fn_r, scale_r, base_r, pm_r = make_grad_leaves(x, fn, scale, base, pre_mix)
    pre_r, post_r, comb_r = eager_pre(
        x_r, fn_r, scale_r, base_r, norm_eps, hc_mult, sinkhorn_iters, hc_eps, collapse=False
    )
    collapsed_r = eager_collapse(x_r, pm_r)

    for got, ref in zip(outputs_f, (pre_r, post_r, comb_r, collapsed_r), strict=True):
        torch.testing.assert_close(got, ref, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    grad_outputs = tuple(torch.randn_like(t) for t in outputs_f)
    ref_grads = torch.autograd.grad(
        (pre_r, post_r, comb_r, collapsed_r), (x_r, fn_r, scale_r, base_r, pm_r), grad_outputs
    )
    got_grads = torch.autograd.grad(outputs_f, (x_f, fn_f, scale_f, base_f, pm_f), grad_outputs)
    for got, ref in zip(got_grads, ref_grads, strict=True):
        torch.testing.assert_close(got, ref, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="deepinfer mHC Triton kernels require CUDA")
def test_mhc_deepinfer_matches_eager_and_rejects_grad():
    """``deepinfer`` mHC pre/collapse/post match eager on CUDA and refuse autograd."""
    pytest.importorskip("triton")
    torch.manual_seed(0)
    b, s, hc, d = 2, 5, 4, 64
    mix = (2 + hc) * hc
    x = torch.randn(b, s, hc, d, device="cuda", dtype=torch.bfloat16)
    fn = torch.randn(mix, hc * d, device="cuda", dtype=torch.bfloat16) * 0.05
    scale = torch.ones(3, device="cuda", dtype=torch.float32) * 0.1
    base = torch.randn(mix, device="cuda", dtype=torch.float32) * 0.1
    pre_mix = torch.rand(b, s, hc, device="cuda", dtype=torch.float32)
    out = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16)

    pre_e, pre_d = resolve_op("mhc", "pre", "eager").wrapper, resolve_op("mhc", "pre", "deepinfer").wrapper
    col_e, col_d = resolve_op("mhc", "collapse", "eager").wrapper, resolve_op("mhc", "collapse", "deepinfer").wrapper
    post_e, post_d = resolve_op("mhc", "post", "eager").wrapper, resolve_op("mhc", "post", "deepinfer").wrapper

    with torch.no_grad():
        outs_e = pre_e(x, fn, scale, base, 1e-6, hc, 4, 1e-6, collapse=False, pre_mix=pre_mix)
        outs_d = pre_d(x, fn, scale, base, 1e-6, hc, 4, 1e-6, collapse=False, pre_mix=pre_mix)
        for got, ref in zip(outs_d, outs_e, strict=True):
            torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(col_d(x, pre_mix), col_e(x, pre_mix), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(
            post_d(out, x, outs_e[1], outs_e[2]), post_e(out, x, outs_e[1], outs_e[2]), atol=2e-2, rtol=2e-2
        )

    x_grad = x.detach().clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="inference-only"):
        pre_d(x_grad, fn, scale, base, 1e-6, hc, 4, 1e-6, collapse=False)
    with pytest.raises(RuntimeError, match="inference-only"):
        col_d(x_grad, pre_mix)
    with pytest.raises(RuntimeError, match="inference-only"):
        post_d(out, x_grad, outs_e[1], outs_e[2])
    with pytest.raises(ValueError, match="hc_mult=4"):
        pre_d(x[:, :, :2, :], fn, scale, base, 1e-6, 2, 4, 1e-6, collapse=False)
    with pytest.raises(ValueError, match="hc_mult=4"):
        col_d(x[:, :, :2, :], pre_mix[:, :, :2])
    with pytest.raises(ValueError, match="hc_mult=4"):
        post_d(out, x[:, :, :2, :], outs_e[1][:, :, :2], outs_e[2][:, :, :2, :2])
