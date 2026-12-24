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


from functools import lru_cache

import torch
import torch.distributed as dist


@lru_cache(maxsize=None)
def _npu_p2p_coalesces(device):
    from torch_npu import npu
    from torch_npu.distributed import distributed_c10d
    from torch_npu.utils import get_cann_version

    # Match TorchNPU's CANN gate. The base wheel compares version strings.
    cann_supported = getattr(distributed_c10d, "_CANN_VERSION", None)
    if cann_supported is None:
        cann_supported = (get_cann_version("CANN") or "") >= "9.0.0"
    if not cann_supported:
        return False

    name = npu.get_device_name(device)
    return "Ascend910B1" <= name <= "Ascend910B4_1" or "Ascend910_9362" <= name <= "Ascend910_9392"


def batch_ep_p2p(operations):
    """Submit EP P2P operations in the backend's supported batch layout."""
    device = operations[0].tensor.device
    if len(operations) == 1 or device.type != "npu" or _npu_p2p_coalesces(device):
        return dist.batch_isend_irecv(operations)

    # Native HCCL accepts one message per directed rank pair in a batch.
    # Both endpoints assign the nth message on a pair to the same round.
    batches = []
    next_round = {}
    for operation in operations:
        key = (operation.op, operation.peer)
        round_index = next_round.get(key, 0)
        if round_index == len(batches):
            batches.append([])
        batches[round_index].append(operation)
        next_round[key] = round_index + 1
    if len(batches) == 1:
        return dist.batch_isend_irecv(operations)
    return [work for batch in batches for work in dist.batch_isend_irecv(batch)]


class _AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, group, input, output_split_sizes, input_split_sizes):
        ctx.group = group
        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes

        world_size = dist.get_world_size(group=group)

        if world_size == 1:
            return input

        input = input.contiguous()

        if output_split_sizes is None:
            output = torch.empty_like(input)
        else:
            output = torch.empty(size=(sum(output_split_sizes), input.size(1)), dtype=input.dtype, device=input.device)
        dist.all_to_all_single(
            output,
            input,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
        )
        return output

    @staticmethod
    def backward(ctx, *grad_output):
        return (
            None,
            _AllToAll.apply(ctx.group, *grad_output, ctx.input_split_sizes, ctx.output_split_sizes),
            None,
            None,
        )


class _AllToAll_Async(torch.autograd.Function):
    @staticmethod
    def forward(ctx, group, input, output_split_sizes, input_split_sizes):
        ctx.group = group
        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes

        world_size = dist.get_world_size(group=group)

        if world_size == 1:
            return input

        input = input.contiguous()

        if output_split_sizes is None:
            output = torch.empty_like(input)
        else:
            output = torch.empty(size=(sum(output_split_sizes), input.size(1)), dtype=input.dtype, device=input.device)
        async_handle = dist.all_to_all_single(
            output,
            input,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
            async_op=True,
        )
        return output, async_handle

    @staticmethod
    def backward(ctx, *grad_output, grad_async_handle):
        return (
            None,
            _AllToAll_Async.apply(ctx.group, *grad_output, ctx.input_split_sizes, ctx.output_split_sizes),
            None,
            None,
        )


def all_to_all(group, input, output_split_size=None, input_split_size=None):
    return _AllToAll.apply(group, input, output_split_size, input_split_size)


def all_to_all_async(group, input, output_split_size, input_split_size):
    return _AllToAll_Async.apply(group, input, output_split_size, input_split_size)


def gather_ep_rank_token_counts(
    local_num_tokens: int,
    group: dist.ProcessGroup,
    device: torch.device,
) -> list[int]:
    """Gather each EP rank's local token count along dim 0."""
    world_size = dist.get_world_size(group=group)
    if world_size == 1:
        return [local_num_tokens]
    local_count = torch.tensor([local_num_tokens], dtype=torch.int64, device=device)
    gathered_counts = torch.empty(world_size, dtype=torch.int64, device=device)
    dist.all_gather_into_tensor(gathered_counts, local_count, group=group)
    return gathered_counts.cpu().tolist()


def _gather_along_first_dim(
    local_tokens: torch.Tensor,
    group: dist.ProcessGroup,
    token_counts: list[int] | None = None,
) -> torch.Tensor:
    """All-gather a tensor along dim 0, supporting equal or uneven per-rank lengths."""
    world_size = dist.get_world_size(group=group)
    if world_size == 1:
        return local_tokens

    local_tokens = local_tokens.contiguous()
    tail_shape = local_tokens.shape[1:]

    if token_counts is None or len(set(token_counts)) == 1:
        output = torch.empty(
            (local_tokens.shape[0] * world_size, *tail_shape),
            dtype=local_tokens.dtype,
            device=local_tokens.device,
        )
        dist.all_gather_into_tensor(output, local_tokens, group=group)
        return output

    max_tokens = max(token_counts)
    if max_tokens == 0:
        return local_tokens.new_empty((0, *tail_shape))

    if local_tokens.shape[0] < max_tokens:
        padded_local = torch.zeros(
            (max_tokens, *tail_shape),
            dtype=local_tokens.dtype,
            device=local_tokens.device,
        )
        if local_tokens.shape[0] > 0:
            padded_local[: local_tokens.shape[0]] = local_tokens
    else:
        padded_local = local_tokens

    padded_gathered = torch.empty(
        (world_size * max_tokens, *tail_shape),
        dtype=local_tokens.dtype,
        device=local_tokens.device,
    )
    dist.all_gather_into_tensor(padded_gathered, padded_local, group=group)
    chunks = [
        padded_gathered[rank_idx * max_tokens : rank_idx * max_tokens + count]
        for rank_idx, count in enumerate(token_counts)
        if count > 0
    ]
    return torch.cat(chunks, dim=0)


def _reduce_scatter_along_first_dim(
    full_tokens: torch.Tensor,
    group: dist.ProcessGroup,
    token_counts: list[int] | None = None,
) -> torch.Tensor:
    """Reduce-scatter (sum) a tensor along dim 0, supporting equal or uneven per-rank lengths."""
    world_size = dist.get_world_size(group=group)
    if world_size == 1:
        return full_tokens

    full_tokens = full_tokens.contiguous()
    tail_shape = full_tokens.shape[1:]

    if token_counts is None or len(set(token_counts)) == 1:
        local_size = full_tokens.shape[0] // world_size
        output = torch.empty(
            (local_size, *tail_shape),
            dtype=full_tokens.dtype,
            device=full_tokens.device,
        )
        dist.reduce_scatter_tensor(output, full_tokens, group=group)
        return output

    max_tokens = max(token_counts)
    rank = dist.get_rank(group=group)
    local_size = token_counts[rank]
    if max_tokens == 0:
        return full_tokens.new_empty((0, *tail_shape))

    padded_input = torch.zeros(
        (world_size * max_tokens, *tail_shape),
        dtype=full_tokens.dtype,
        device=full_tokens.device,
    )
    offset = 0
    for rank_idx, count in enumerate(token_counts):
        if count > 0:
            padded_input[rank_idx * max_tokens : rank_idx * max_tokens + count] = full_tokens[offset : offset + count]
            offset += count

    padded_output = torch.empty(
        (max_tokens, *tail_shape),
        dtype=full_tokens.dtype,
        device=full_tokens.device,
    )
    dist.reduce_scatter_tensor(padded_output, padded_input, group=group)
    return padded_output[:local_size].contiguous()


class _AllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, group, input, token_counts):
        ctx.group = group
        ctx.token_counts = token_counts
        return _gather_along_first_dim(input, group, token_counts)

    @staticmethod
    def backward(ctx, grad_output):
        return None, _ReduceScatter.apply(ctx.group, grad_output, ctx.token_counts), None


class _ReduceScatter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, group, input, token_counts):
        ctx.group = group
        ctx.token_counts = token_counts
        return _reduce_scatter_along_first_dim(input, group, token_counts)

    @staticmethod
    def backward(ctx, grad_output):
        return None, _AllGather.apply(ctx.group, grad_output, ctx.token_counts), None


def allgather_tokens_in_ep(
    tokens: torch.Tensor,
    group: dist.ProcessGroup,
    token_counts: list[int] | None = None,
) -> torch.Tensor:
    """All-gather tokens along dim 0 across ``group`` with reduce-scatter backward."""
    return _AllGather.apply(group, tokens, token_counts)


def reduce_scatter_tokens_in_ep(
    tokens: torch.Tensor,
    group: dist.ProcessGroup,
    token_counts: list[int] | None = None,
) -> torch.Tensor:
    """Reduce-scatter tokens along dim 0 across ``group`` with all-gather backward."""
    return _ReduceScatter.apply(group, tokens, token_counts)
