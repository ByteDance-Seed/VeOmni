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


"""Check the Cambricon Liger mHC backend against VeOmni eager."""

import pytest
import torch

from veomni.ops import VeomniOp, resolve_op
from veomni.ops.kernels.mhc import liger_mlu
from veomni.utils.device import IS_MLU_AVAILABLE


@pytest.mark.skipif(IS_MLU_AVAILABLE, reason="requires a non-MLU device")
@pytest.mark.parametrize("variant", ["pre", "post", "head"])
def test_mhc_liger_device_guard(variant):
    with pytest.raises(RuntimeError, match="not registered for device"):
        resolve_op("mhc", variant, "ligerkernel_mlu")


def test_mhc_liger_unsupported_inputs():
    x = torch.empty(1, 8, 4, 64, dtype=torch.bfloat16)
    args = (torch.empty(24, 256), torch.ones(3), torch.zeros(24), 1e-6, 4, 20, 1e-6)
    with pytest.raises(ValueError, match="BF16"):
        liger_mlu.pre(x.float(), *args)
    with pytest.raises(ValueError, match="hc_mult=4"):
        liger_mlu.pre(x[:, :, :2], *args)
    with pytest.raises(ValueError, match="staggered"):
        liger_mlu.pre(x, *args, collapse=False)


def _rand(*shape, dtype=torch.bfloat16):
    return torch.randn(*shape, device="mlu", dtype=dtype)


def _compare(reference, actual, inputs):
    def run(fn):
        xs = [x.detach().requires_grad_() for x in inputs]
        ys = fn(*xs)
        ys = (ys,) if isinstance(ys, torch.Tensor) else ys
        loss = sum((y.float() * torch.linspace(-0.7, 0.9, y.numel(), device=y.device).view_as(y)).sum() for y in ys)
        return (*ys, *torch.autograd.grad(loss, xs))

    for ref, got in zip(run(reference), run(actual), strict=True):
        torch.testing.assert_close(got, ref, atol=0.08, rtol=0.06)
        assert (got.float() - ref.float()).norm() <= 0.02 * ref.float().norm().clamp_min(1e-6)


@pytest.mark.skipif(not IS_MLU_AVAILABLE, reason="requires MLU")
def test_mhc_trainable_streams():
    pytest.importorskip("liger_kernel")
    torch.manual_seed(42)
    x = _rand(1, 32, 4, 64)

    def fp(*shape):
        return _rand(*shape, dtype=torch.float32) * 0.1

    for variant, inputs, options in [
        ("pre", (x, fp(24, 256), fp(3), fp(24)), (1e-6, 4, 20, 1e-6)),
        ("post", (_rand(1, 32, 64), x, fp(1, 32, 4), fp(1, 32, 4, 4)), ()),
        ("head", (x, fp(4, 256), fp(1), fp(4)), (1e-6, 4, 1e-6)),
    ]:
        eager = VeomniOp("mhc", variant, "eager")
        mlu = VeomniOp("mhc", variant, "ligerkernel_mlu")
        _compare(
            lambda *a, fn=eager, args=options: fn(*a, *args), lambda *a, fn=mlu, args=options: fn(*a, *args), inputs
        )


@pytest.mark.skipif(not IS_MLU_AVAILABLE, reason="requires MLU")
def test_mhc_pre_small_rms():
    """Expose whether the projection adds norm_eps inside the square root."""
    pytest.importorskip("liger_kernel")
    x = torch.full((1, 32, 4, 64), 1e-3, device="mlu", dtype=torch.bfloat16)
    fn = torch.full((24, 256), 1 / 256, device=x.device)
    args = (x, fn, torch.ones(3, device=x.device), torch.zeros(24, device=x.device), 1e-6, 4, 20, 1e-6)
    reference = VeomniOp("mhc", "pre", "eager")(*args)[0]
    actual = VeomniOp("mhc", "pre", "ligerkernel_mlu")(*args)[0]
    torch.testing.assert_close(actual, reference, atol=1e-3, rtol=1e-3)
