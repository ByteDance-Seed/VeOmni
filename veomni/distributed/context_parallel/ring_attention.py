"""Bidirectional Ring Attention over contiguous context-parallel shards."""

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from ..sequence_parallel.ulysses import roll_with_sequence_parallel


_QUERY_TILE_SIZE = 128
_KEY_TILE_SIZE = 1024


def _tile_pairs(bounds, local_length, query_rank, key_rank):
    """Yield pairs of local slices for real rows of the same packed sample."""
    query_offset = query_rank * local_length
    key_offset = key_rank * local_length
    for start, stop in zip(bounds, bounds[1:]):
        query_start, query_stop = max(0, start - query_offset), min(local_length, stop - query_offset)
        key_start, key_stop = max(0, start - key_offset), min(local_length, stop - key_offset)
        for query_begin in range(query_start, query_stop, _QUERY_TILE_SIZE):
            query_rows = slice(query_begin, min(query_begin + _QUERY_TILE_SIZE, query_stop))
            for key_begin in range(key_start, key_stop, _KEY_TILE_SIZE):
                yield query_rows, slice(key_begin, min(key_begin + _KEY_TILE_SIZE, key_stop))


def _rotate(buffer, group):
    return roll_with_sequence_parallel(buffer, buffer.size(1), 1, group=group)


class _RingAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, bounds, scale, group):
        rank, world_size = dist.get_rank(group), dist.get_world_size(group)
        local_length = query.size(0)
        local_kv = kv = torch.stack((key, value))
        with torch.autocast(device_type=query.device.type, enabled=False):
            query_fp32 = query.transpose(0, 1).float()
            output = torch.zeros_like(query_fp32)
            lse = query_fp32.new_full((*query_fp32.shape[:-1], 1), float("-inf"))
            for step in range(world_size):
                owner = (rank - step) % world_size
                key_fp32, value_fp32 = kv.transpose(1, 2).float().unbind()
                for query_rows, key_rows in _tile_pairs(bounds, local_length, rank, owner):
                    scores = torch.bmm(query_fp32[:, query_rows], key_fp32[:, key_rows].transpose(1, 2)).mul_(scale)
                    previous_lse = lse[:, query_rows]
                    merged_lse = torch.logaddexp(previous_lse, scores.logsumexp(dim=-1, keepdim=True))
                    weights = scores.sub_(merged_lse).exp_()
                    output[:, query_rows].mul_((previous_lse - merged_lse).exp_()).add_(
                        torch.bmm(weights, value_fp32[:, key_rows])
                    )
                    previous_lse.copy_(merged_lse)
                if step + 1 < world_size:
                    kv = _rotate(kv, group)

        ctx.save_for_backward(query, local_kv, output, lse)
        ctx.bounds, ctx.scale, ctx.group = bounds, scale, group
        return output.transpose(0, 1).to(query.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        query, kv, output, lse = ctx.saved_tensors
        bounds, scale, group = ctx.bounds, ctx.scale, ctx.group
        rank, world_size = dist.get_rank(group), dist.get_world_size(group)
        local_length = query.size(0)
        kv_dtype = kv.dtype
        with torch.autocast(device_type=query.device.type, enabled=False):
            query_fp32 = query.transpose(0, 1).float()
            grad_output = grad_output.transpose(0, 1).float()
            output_dot = (grad_output * output).sum(dim=-1, keepdim=True)
            grad_query = torch.zeros_like(query_fp32)
            grad_kv = torch.zeros_like(kv, dtype=torch.float32)
            for step in range(world_size):
                owner = (rank - step) % world_size
                key_fp32, value_fp32 = kv.transpose(1, 2).float().unbind()
                grad_key, grad_value = grad_kv.transpose(1, 2).unbind()
                for query_rows, key_rows in _tile_pairs(bounds, local_length, rank, owner):
                    query_tile = query_fp32[:, query_rows]
                    key_tile = key_fp32[:, key_rows]
                    value_tile = value_fp32[:, key_rows]
                    grad_tile = grad_output[:, query_rows]
                    probs = torch.bmm(query_tile, key_tile.transpose(1, 2)).mul_(scale).sub_(lse[:, query_rows]).exp_()
                    grad_scores = torch.bmm(grad_tile, value_tile.transpose(1, 2)).sub_(output_dot[:, query_rows])
                    grad_scores.mul_(probs).mul_(scale)
                    grad_query[:, query_rows].add_(torch.bmm(grad_scores, key_tile))
                    grad_key[:, key_rows].add_(torch.bmm(grad_scores.transpose(1, 2), query_tile))
                    grad_value[:, key_rows].add_(torch.bmm(probs.transpose(1, 2), grad_tile))
                if step + 1 < world_size:
                    kv = _rotate(kv, group)
                if world_size > 1:
                    grad_kv = _rotate(grad_kv, group)

        grad_key, grad_value = grad_kv.to(kv_dtype).unbind()
        return grad_query.transpose(0, 1).to(query.dtype), grad_key, grad_value, None, None, None


def ring_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    bounds: tuple[int, ...],
    scale: float,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Attend within packed samples in rank order over equal ``[S_local, H, D]`` shards.

    ``bounds`` are global host offsets starting at zero and ending at the true
    sequence length. Padding outside those bounds has zero output and gradient.
    K/V shards travel one hop at a time. Backward recomputes score tiles and
    circulates the accumulated K/V gradients back to their owners.
    """
    return _RingAttention.apply(query, key, value, bounds, scale, group)
