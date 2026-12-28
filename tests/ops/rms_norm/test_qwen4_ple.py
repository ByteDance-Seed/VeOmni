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


def _ple_empty_owner_worker(rank, endpoint):
    """Both ranks request rows owned by rank zero, including a remote gradient."""
    from datetime import timedelta

    import torch.distributed as dist
    from torch.distributed.tensor import Shard, distribute_tensor
    from transformers import Qwen4ExpConfig

    from veomni.distributed.parallel_state import _init_parallel_state
    from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextNGramEmbedding

    dist.init_process_group("gloo", store=endpoint.connect(), rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        state = _init_parallel_state(
            dp_size=2, device_type="cpu", extra_parallel_names=("ple",), extra_parallel_sizes=(2,)
        )
        mesh = state.extra_parallel_fsdp_device_mesh["ple"]
        config = Qwen4ExpConfig.from_pretrained("tests/toy_config/qwen4_exp_toy").text_config
        config.seed = 42
        layer = Qwen4ExpTextNGramEmbedding(config, config.ple_embed_dim, layer_idx=0)
        for table in layer.ngram_embedding.values():
            table.weight = torch.nn.Parameter(distribute_tensor(table.weight.detach(), mesh, [Shard(1), Shard(0)]))

        # Rows 0 and 1 both live on rank 0. Rank 1 must still send back its gradient.
        shards, rows = torch.tensor([0]), torch.tensor([rank])
        result = layer._distributed_lookup(shards, rows)
        assert result.requires_grad
        result.sum().backward()
        weight = layer.ngram_embedding["shard_0"].weight
        if rank == 0:
            expected = torch.zeros_like(weight.to_local())
            expected[:2] = 0.5  # The 2D PLE path averages gradients over the two ranks.
            torch.testing.assert_close(weight.grad.to_local(), expected)
        else:
            assert all(param.grad is None for param in layer.parameters())

        layer.requires_grad_(False)
        assert not layer._distributed_lookup(shards, rows).requires_grad
    finally:
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="cpu"))
@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_ple_zero_incoming_requests_backward():
    from tests.tools.launch_utils import spawn_with_rendezvous

    spawn_with_rendezvous(_ple_empty_owner_worker, nprocs=2)
