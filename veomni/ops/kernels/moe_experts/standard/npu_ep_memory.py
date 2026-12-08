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

"""NPU balanced GMM storage and canonical owner weight gradients."""

from itertools import accumulate

import torch
import torch.distributed as dist
import torch_npu

from .....distributed.moe.comm import batch_ep_p2p


def _owner_token_counts(host_counts, plan, rank):
    """Recover original owner demand without modifying physical execution counts."""
    counts = host_counts[: plan.num_local_experts].to(dtype=torch.int64).clone()
    for replica in plan.replicas:
        if replica.source_rank == rank:
            counts[replica.source_local_expert] += replica.moved_tokens
    return counts


def _restore_owner_wgrad_inputs_direct(tokens, grad_output, plan, group, offsets, device_counts):
    """Receive each replica prefix into the final logical owner inputs."""
    rank = dist.get_rank(group)
    local_experts = plan.num_local_experts
    local_rows = offsets[local_experts]
    incoming = [0] * local_experts
    for replica in plan.replicas:
        if replica.source_rank == rank:
            incoming[replica.source_local_expert] += replica.moved_tokens

    inputs = (tokens, grad_output)
    if any(incoming):
        counts = [offsets[i + 1] - offsets[i] + extra for i, extra in enumerate(incoming)]
        owner_offsets = list(accumulate(counts, initial=0))
        receive_offsets = owner_offsets[:-1]
        owner_inputs = tuple(tensor.new_empty((owner_offsets[-1], tensor.shape[1])) for tensor in inputs)
        if local_rows:
            positions = torch.tensor(
                [
                    row
                    for i, extra in enumerate(incoming)
                    for row in range(owner_offsets[i] + extra, owner_offsets[i + 1])
                ],
                dtype=torch.long,
            )
            if tokens.device.type == "npu":
                positions = positions.pin_memory()
            positions = positions.to(tokens.device, non_blocking=True)
            for output, tensor in zip(owner_inputs, inputs, strict=True):
                output.index_copy_(0, positions, tensor[:local_rows])
    else:
        owner_inputs = tuple(tensor[:local_rows].contiguous() for tensor in inputs)

    operations = []
    for replica in plan.replicas:
        if rank == replica.target_rank:
            slot = local_experts + replica.target_slot
            start, end = offsets[slot : slot + 2]
            rows = tuple(tensor[start:end].contiguous() for tensor in inputs)
            transfer, peer = dist.isend, replica.source_rank
        elif rank == replica.source_rank:
            expert = replica.source_local_expert
            start = receive_offsets[expert]
            end = start + replica.moved_tokens
            receive_offsets[expert] = end
            rows = tuple(tensor[start:end] for tensor in owner_inputs)
            transfer, peer = dist.irecv, replica.target_rank
        else:
            continue
        global_peer = dist.get_global_rank(group, peer)
        operations.extend(dist.P2POp(transfer, row, global_peer, group=group) for row in rows)
    pending = batch_ep_p2p(operations) if operations else []
    for work in pending:
        work.wait()
    return (*owner_inputs, device_counts)


def restore_owner_wgrad_inputs(tokens, grad_output, plan, group, device_counts=None, *, reuse_views=False):
    """Return replica prefixes to owners in the original logical token order.

    The planner allocates successive global sender-major prefixes, in replica
    order. Combining independently rounded partial wgrads cannot preserve the
    native OFF GMM's reduction, even when the partials themselves use FP32.
    Both receive layouts exchange X and dY separately in replica order.
    Local weight contiguity decides where to receive, never what to send.
    """
    counts = plan.tokens_per_local_physical_expert.sum(0).tolist()
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    if (
        reuse_views
        and device_counts is not None
        and not torch.is_grad_enabled()
        and tokens.dtype == grad_output.dtype == torch.bfloat16
    ):
        return _restore_owner_wgrad_inputs_direct(tokens, grad_output, plan, group, offsets, device_counts)
    rank = dist.get_rank(group)
    received = {}
    operations = []
    inputs = (tokens, grad_output)
    for replica in plan.replicas:
        if rank == replica.target_rank:
            slot = plan.num_local_experts + replica.target_slot
            start, end = offsets[slot : slot + 2]
            rows = tuple(tensor[start:end].contiguous() for tensor in inputs)
            transfer, peer = dist.isend, replica.source_rank
        elif rank == replica.source_rank:
            rows = tuple(tensor.new_empty((replica.moved_tokens, tensor.shape[1])) for tensor in inputs)
            received.setdefault(replica.source_local_expert, []).append(rows)
            transfer, peer = dist.irecv, replica.target_rank
        else:
            continue
        global_peer = dist.get_global_rank(group, peer)
        operations.extend(dist.P2POp(transfer, row, global_peer, group=group) for row in rows)
    pending = batch_ep_p2p(operations) if operations else []
    for work in pending:
        work.wait()

    # Without returned replica rows, original owner rows are already a prefix.
    if (
        reuse_views
        and not received
        and device_counts is not None
        and not torch.is_grad_enabled()
        and tokens.is_contiguous()
        and grad_output.is_contiguous()
    ):
        owner_rows = offsets[plan.num_local_experts]
        return tokens[:owner_rows], grad_output[:owner_rows], device_counts

    owner_tokens, owner_grad, owner_counts = [], [], []
    for expert in range(plan.num_local_experts):
        start, end = offsets[expert : expert + 2]
        prefixes = received.get(expert, ())
        owner_tokens.extend(prefix for prefix, _ in prefixes)
        owner_grad.extend(prefix for _, prefix in prefixes)
        owner_tokens.append(tokens[start:end])
        owner_grad.append(grad_output[start:end])
        owner_counts.append(end - start + sum(prefix.shape[0] for prefix, _ in prefixes))
    return (
        torch.cat(owner_tokens, dim=0),
        torch.cat(owner_grad, dim=0),
        device_counts
        if device_counts is not None
        else torch.tensor(owner_counts, dtype=torch.int64, device=tokens.device),
    )


class _BalancedGroupGemm(torch.autograd.Function):
    """Keep native wgrad and owner restoration inside one autograd boundary."""

    @staticmethod
    def forward(ctx, tokens, local_weight, replica_weight, counts, host_counts, plan, group, transfer, memory, gemm):
        """Run native grouped GEMM and retain the required expert inputs."""
        ctx.plan, ctx.group = plan, group
        # Legacy backward consumes the saved combined copy. Only Memory needs
        # the borrowed replica storage and its owner for the graph lifetime.
        ctx.transfer = transfer if memory else None
        ctx.memory, ctx.gemm = memory, gemm
        ctx.local_tokens = int(host_counts[: plan.num_local_experts].sum())
        host_owner_counts = owner_counts = None
        if ctx.needs_input_grad[1]:
            # These immutable counts are known before backward. Upload them
            # here rather than synchronizing after its P2P and activation cats.
            host_owner_counts = _owner_token_counts(host_counts, plan, dist.get_rank(group))
            if tokens.device.type == "npu":
                host_owner_counts = host_owner_counts.pin_memory()
            owner_counts = host_owner_counts.to(tokens.device, non_blocking=True)
        combined = None if memory else torch.cat((local_weight, replica_weight))
        # Retain the CPU source along with its asynchronous device copy.
        ctx.save_for_backward(
            tokens, local_weight, replica_weight if memory else None, counts, combined, host_owner_counts, owner_counts
        )
        # The enclosing MLP records both waited transfers in one finally block,
        # including when the first recording fails.
        if memory:
            return segmented_group_gemm(tokens, local_weight, replica_weight, counts, ctx.local_tokens, gemm)
        return (
            gemm(tokens, combined.transpose(1, 2), counts)
            if tokens.shape[0]
            else tokens.new_empty((0, local_weight.shape[1]))
        )

    @staticmethod
    def backward(ctx, grad_output):
        """Restore ordered owner rows for the native weight gradient."""
        tokens, local_weight, replica_weight, counts, combined, _host_owner_counts, device_owner_counts = (
            ctx.saved_tensors
        )
        grad_tokens = grad_weight = None
        try:
            if ctx.needs_input_grad[0]:
                if ctx.memory:
                    grad_tokens = segmented_group_gemm(
                        grad_output,
                        local_weight.transpose(1, 2),
                        replica_weight.transpose(1, 2),
                        counts,
                        ctx.local_tokens,
                        ctx.gemm,
                    )
                else:
                    grad_tokens = (
                        ctx.gemm(grad_output, combined, counts) if tokens.shape[0] else torch.empty_like(tokens)
                    )
            if ctx.needs_input_grad[1]:
                owner_tokens, owner_grad, owner_counts = restore_owner_wgrad_inputs(
                    tokens, grad_output, ctx.plan, ctx.group, device_counts=device_owner_counts, reuse_views=ctx.memory
                )
                if owner_tokens.shape[0]:
                    grad_weight = torch_npu.npu_grouped_matmul(
                        [owner_tokens.T],
                        [owner_grad],
                        bias=None,
                        group_list=owner_counts,
                        split_item=3,
                        group_type=2,
                        group_list_type=1,
                    )[0].transpose(1, 2)
                else:
                    grad_weight = torch.zeros_like(local_weight)
        finally:
            if ctx.transfer is not None:
                ctx.transfer.record_stream_use()
        return grad_tokens, grad_weight, None, None, None, None, None, None, None, None


def balanced_group_gemm(
    tokens, local_weight, replica_weight, counts, host_counts, plan, group, transfer, memory, gemm
):
    """Apply native balanced grouped GEMM to the local and replica rows."""
    return _BalancedGroupGemm.apply(
        tokens, local_weight, replica_weight, counts, host_counts, plan, group, transfer, memory, gemm
    )


class _EmptyGroupGemm(torch.autograd.Function):
    """Keep zero-token groups in autograd without invoking an empty native GMM."""

    @staticmethod
    def forward(ctx, tokens, weight):
        """Create an empty expert output with the weight output width."""
        ctx.layouts = [(tensor.shape, tensor.dtype, tensor.device) for tensor in (tokens, weight)]
        return tokens.new_empty((0, weight.shape[-1]))

    @staticmethod
    def backward(ctx, grad_output):
        """Return zero gradients for the inputs that require them."""
        return tuple(
            torch.zeros(shape, dtype=dtype, device=device) if needed else None
            for (shape, dtype, device), needed in zip(ctx.layouts, ctx.needs_input_grad, strict=True)
        )


def segmented_group_gemm(tokens, local_weight, replica_weight, counts, local_tokens, group_gemm):
    """Execute original and replica token segments using the existing NPU kernel."""
    groups = local_weight.shape[0]
    # Keep the empty weight's zero-gradient edge when recording a graph.
    skip_empty = (
        not torch.is_grad_enabled()
        and tokens.shape[0] > 0
        and tokens.dtype == local_weight.dtype == replica_weight.dtype
    )
    # The native M-split GMM accepts per-expert 2D views and returns one
    # output in physical expert order, avoiding the two result allocations
    # followed by a concatenation.
    if (
        skip_empty
        and tokens.device.type == "npu"
        and tokens.dtype == torch.bfloat16
        and tokens.is_contiguous()
        and 0 < local_tokens < tokens.shape[0]
        and groups + replica_weight.shape[0] <= 128
        and local_weight.stride()[1:] == replica_weight.stride()[1:]
        and (local_weight.is_contiguous() or local_weight.transpose(1, 2).is_contiguous())
        and (replica_weight.is_contiguous() or replica_weight.transpose(1, 2).is_contiguous())
        and counts.dtype == torch.int64
        and counts.is_contiguous()
    ):
        weights = [*local_weight.transpose(1, 2).unbind(), *replica_weight.transpose(1, 2).unbind()]
        return torch_npu.npu_grouped_matmul(
            [tokens], weights, group_list=counts, split_item=2, group_type=0, group_list_type=1
        )[0]

    outputs = []
    for segment, weight, segment_counts in (
        (tokens[:local_tokens], local_weight, counts[:groups]),
        (tokens[local_tokens:], replica_weight, counts[groups:]),
    ):
        transposed_weight = weight.transpose(1, 2)
        if segment.shape[0]:
            outputs.append(group_gemm(segment, transposed_weight, segment_counts))
        elif not skip_empty:
            outputs.append(_EmptyGroupGemm.apply(segment, transposed_weight))
    if len(outputs) == 1:
        return outputs[0].contiguous()
    return torch.cat(outputs, dim=0)
