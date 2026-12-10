"""Regression tests for the linear lr schedule honoring lr_min and lr_decay_ratio."""

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.optim.lr_scheduler import build_lr_scheduler


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _lr_curve(train_steps, **scheduler_kwargs):
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=scheduler_kwargs["lr"])
    scheduler = build_lr_scheduler(optimizer, train_steps=train_steps, **scheduler_kwargs)
    lrs = []
    for _ in range(train_steps + 1):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return lrs


def test_linear_decays_to_lr_min():
    # Same values as the LTX-2 configs: lr_min is 10% of lr, i.e. LinearLR end_factor=0.1.
    lrs = _lr_curve(100, lr=1e-4, lr_min=1e-5, lr_decay_style="linear")

    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
    reference = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.1, total_iters=100)
    expected = []
    for _ in range(101):
        expected.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        reference.step()

    torch.testing.assert_close(lrs, expected, rtol=1e-6, atol=0)
    assert min(lrs) == pytest.approx(1e-5)


def test_linear_honors_lr_decay_ratio():
    lrs = _lr_curve(100, lr=1e-4, lr_min=1e-5, lr_decay_style="linear", lr_decay_ratio=0.5)

    assert lrs[25] == pytest.approx(5.5e-5)
    assert lrs[50:] == pytest.approx([1e-5] * 51)


def test_linear_warmup_then_decay():
    lrs = _lr_curve(100, lr=1e-4, lr_min=1e-5, lr_decay_style="linear", lr_warmup_ratio=0.1)

    assert lrs[:11] == pytest.approx([1e-5 * step for step in range(11)])
    assert lrs[55] == pytest.approx(5.5e-5)
    assert lrs[100] == pytest.approx(1e-5)
