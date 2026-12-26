"""Numerical checks for grouped PLE normalization and sharded lookup."""

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_grouped_offset_ple_norm_npu(dtype):
    from veomni.ops import VeomniOp
    from veomni.utils.device import IS_NPU_AVAILABLE

    if not IS_NPU_AVAILABLE:
        pytest.skip("requires native NPU")
    torch.manual_seed(247)
    x = torch.randn(1, 15, 10240, device="npu", dtype=dtype, requires_grad=True)
    w = torch.randn(10240, device="npu", dtype=dtype, requires_grad=True)
    op = VeomniOp("rms_norm", "offset", "torch_npu")
    actual = op(x, w, eps=1e-6, group_size=2560)
    z = x.float().unflatten(-1, (-1, 2560))
    expected = ((z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)).flatten(-2) * (1 + w.float())).to(x)
    dy = torch.randn_like(actual)
    rtol, atol = (0.015, 0.025) if dtype == torch.bfloat16 else (0.0001, 0.0001)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    for a, b in zip(torch.autograd.grad(actual, (x, w), dy), torch.autograd.grad(expected, (x, w), dy), strict=True):
        torch.testing.assert_close(a, b, rtol=rtol, atol=atol)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_ple_per_shard_lookup_with_empty_shard_and_duplicate_rows():
    from types import SimpleNamespace

    from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextNGramEmbedding

    mock = SimpleNamespace(ngram_embedding={f"shard_{i}": torch.nn.Embedding(40, 16) for i in range(5)})
    shards = torch.tensor([3, 2, 1, 3, 4, 1, 2, 2, 3])
    rows = torch.tensor([5, 7, 2, 6, 2, 2, 7, 3, 4])
    actual = Qwen4ExpTextNGramEmbedding._lookup_local_rows(mock, shards, rows, torch.bfloat16)
    weights = [x.weight for x in mock.ngram_embedding.values()]
    expected = torch.stack([weights[i][j] for i, j in zip(shards.tolist(), rows.tolist(), strict=True)]).to(actual)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    dy = torch.randn_like(actual)
    for a, b in zip(
        torch.autograd.grad(actual, weights[1:], dy), torch.autograd.grad(expected, weights[1:], dy), strict=True
    ):
        torch.testing.assert_close(a, b)
    empty = Qwen4ExpTextNGramEmbedding._lookup_local_rows(mock, shards[:0], rows[:0])
    assert empty.shape == (0, 16)
