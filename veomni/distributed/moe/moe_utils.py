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


import torch


def require_top_k_entries(num_entries: int, num_tokens: int, top_k: int) -> None:
    """Refuse an entry count no token could have produced under ``top_k`` slots.

    A shape comparison, so it costs nothing and needs no device sync -- and it catches
    what actually goes wrong in practice: a ``top_k`` that disagrees with the router, or
    a buffer that lost entries in transit. The bound is an upper one rather than an
    equality because hash routing (DeepSeek V4) can select the same expert twice, and
    that repeated slot collapses to one entry while its weights are summed into the same
    expert. So a token carries between one and ``top_k`` entries, and only a count outside
    that range contradicts the routing.
    """
    if not num_tokens <= num_entries <= num_tokens * top_k:
        raise ValueError(
            f"a token permutation of top_k={top_k} over {num_tokens} tokens covers {num_tokens}.."
            f"{num_tokens * top_k} entries, but this one has {num_entries}."
        )


def _use_triton_gather_sum(values: torch.Tensor, indices: torch.Tensor) -> bool:
    from ...utils.device import IS_CUDA_AVAILABLE, get_device_type

    return (
        IS_CUDA_AVAILABLE
        and torch.version.hip is None
        and values.device.type == get_device_type()
        and values.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and indices.dtype in (torch.int32, torch.int64)
    )


def sum_entries_per_token(
    values: torch.Tensor,
    permutation_mapping: torch.Tensor,
    num_tokens: int,
    top_k: int | None = None,
) -> torch.Tensor:
    """Add up each token's entries deterministically in FP32 without atomics.

    Letting autograd invert a duplicated ``index_select`` (in ``permute``'s backward)
    or running ``scatter_add_`` on duplicated token indices executes CUDA atomics in
    an arbitrary order. On BF16 gradients, atomic accumulation also rounds after every
    addition, causing large gradient drift across repeated runs on identical data even
    when ``torch.use_deterministic_algorithms(True)`` is set.

    Grouping entries by destination token via a stable sort makes the summation order
    a deterministic property of the routing layout and accumulates in FP32:
    - On NVIDIA CUDA, dispatches to a zero-atomic Triton gather-sum kernel with no
      ``[R, H]`` FP32 temporaries and no device-to-host sync.
    - On CPU, ROCm, or FP64, uses ``torch.segment_reduce`` over the sorted token
      runs in FP32; on NPU/MLU backends without ``segment_reduce``, falls back to
      unique-slot 2D ``index_put`` + ``sum(dim=1)`` in FP32.
    """
    if top_k is not None:
        require_top_k_entries(permutation_mapping.numel(), num_tokens, top_k)
        require_top_k_entries(values.shape[0], num_tokens, top_k)

    if num_tokens == 0:
        return values.new_empty((0, values.shape[1]))
    if values.shape[0] == 0:
        return torch.zeros((num_tokens, values.shape[1]), dtype=values.dtype, device=values.device)

    if _use_triton_gather_sum(values, permutation_mapping):
        from ...ops.kernels.moe_experts.shared.unpermute_triton import gather_sum_triton

        return gather_sum_triton(values, permutation_mapping, num_tokens, out_dtype=values.dtype)

    from ...ops.kernels.moe_experts.shared.unpermute import segment_sum_fp32_eager

    return segment_sum_fp32_eager(values, permutation_mapping, num_tokens).to(values.dtype)


class _PermuteTokens(torch.autograd.Function):
    """A gather forward whose backward sums per token in FP32 without atomics.

    ``index_select`` on indices carrying duplicates is a deterministic read, but
    autograd inverts it with an ``index_add`` into the token buffer, which runs
    nondeterministic low-precision CUDA atomics.
    """

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, permutation_mapping: torch.Tensor, top_k: int | None) -> torch.Tensor:
        ctx.save_for_backward(permutation_mapping)
        ctx.num_tokens, ctx.top_k = tokens.shape[0], top_k
        return tokens.index_select(0, permutation_mapping)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_entries: torch.Tensor):
        (permutation_mapping,) = ctx.saved_tensors
        grad_tokens = sum_entries_per_token(grad_entries, permutation_mapping, ctx.num_tokens, ctx.top_k)
        return grad_tokens, None, None


def compact_permute(tokens: torch.Tensor, selected_experts: torch.Tensor):
    """Stable expert-major dispatch without a dense expert/token mask.

    Native top-k and its replica aliases have unique physical IDs per token.
    Keep the flattened occurrence index so combine can recover its exact weight.
    """
    topk = selected_experts.shape[-1]
    if topk == 0:
        raise ValueError("Compact EP dispatch requires at least one selected expert.")
    order = torch.argsort(selected_experts.reshape(-1), stable=True)
    token_indices = torch.div(order, topk, rounding_mode="floor")
    return _PermuteTokens.apply(tokens, token_indices, topk), order


def _combine_routed_rows(tokens, weights, token_indices, num_tokens):
    from ...ops import VeomniOp

    # Both implementations use deterministic FP32 accumulation. CUDA can
    # fuse weighting and accumulation without an FP32 copy of the routed rows.
    supported_weights = weights.dtype in (torch.float16, torch.bfloat16, torch.float32)
    impl = "triton" if supported_weights and _use_triton_gather_sum(tokens, token_indices) else "eager"
    return VeomniOp("moe_unpermute", "standard", impl)(tokens, weights, token_indices, num_tokens=num_tokens)


def compact_unpermute(tokens, routing_weights, hidden_states_shape, occurrence_order):
    """Combine expert-major rows with the shared deterministic FP32 reduction."""
    weights = routing_weights.reshape(-1).index_select(0, occurrence_order)
    token_indices = torch.div(occurrence_order, routing_weights.shape[-1], rounding_mode="floor")
    return _combine_routed_rows(tokens, weights, token_indices, hidden_states_shape[0])


class _OrderedAliasGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, physical_indices, backward_rows):
        ctx.save_for_backward(backward_rows)
        return tokens.index_select(0, physical_indices)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gradient):
        (backward_rows,) = ctx.saved_tensors
        ordered = gradient.index_select(0, backward_rows.flatten())
        grouped = ordered.view(*backward_rows.shape, gradient.shape[1])
        return grouped.float().sum(dim=1).to(gradient.dtype), None, None


def alias_permute(tokens: torch.Tensor, physical_experts: torch.Tensor, logical_experts: torch.Tensor):
    """Dispatch physical rows while accumulating input gradients in logical order.

    The second gather is a one-to-one occurrence permutation, so its backward
    cannot add or round contributions. The first gather retains the unbalanced
    dispatch's logical expert-major accumulation order, independent of aliases.
    """
    if physical_experts.shape != logical_experts.shape:
        raise ValueError("Physical aliases must preserve the logical routing shape.")
    topk = physical_experts.shape[-1]
    if topk == 0:
        raise ValueError("Alias EP dispatch requires at least one selected expert.")
    logical_order = torch.argsort(logical_experts.reshape(-1), stable=True)
    physical_order = torch.argsort(physical_experts.reshape(-1), stable=True)
    inverse_logical = torch.empty_like(logical_order)
    positions = torch.arange(logical_order.numel(), device=logical_order.device)
    inverse_logical.scatter_(0, logical_order, positions)
    physical_to_logical = inverse_logical.index_select(0, physical_order)
    logical_to_physical = torch.empty_like(physical_to_logical)
    logical_to_physical.scatter_(0, physical_to_logical, positions)
    if logical_order.device != tokens.device:
        physical_token_indices = torch.div(physical_order, topk, rounding_mode="floor")
        # Each token has exactly topk occurrences. Keep their stable logical
        # order so backward needs only one gather and the same FP32 reduction.
        logical_rows = inverse_logical.view(-1, topk).sort(dim=1).values
        backward_rows = logical_to_physical[logical_rows]
        # Save only the backward map across the loss.
        backward_rows = backward_rows.pin_memory().to(tokens.device, non_blocking=True)
        indices = torch.stack((logical_order, physical_token_indices, logical_to_physical))
        logical_order, physical_token_indices, logical_to_physical = (
            indices.pin_memory().to(tokens.device, non_blocking=True).unbind()
        )
        physical_tokens = _OrderedAliasGather.apply(tokens, physical_token_indices, backward_rows)
        return physical_tokens, (logical_order, logical_to_physical)
    logical_token_indices = torch.div(logical_order, topk, rounding_mode="floor")
    logical_tokens = _PermuteTokens.apply(tokens, logical_token_indices, topk)
    return logical_tokens.index_select(0, physical_to_logical), (logical_order, logical_to_physical)


def build_routing_map(indices: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Build the 2-D ``[num_experts, num_tokens]`` routing map without a 3-D one-hot.

    Equivalent to ``F.one_hot(indices, num_classes=num_experts).permute(2, 1, 0).sum(dim=1)``,
    including repeated expert slots from hash routing, while allocating one 2-D
    ``int32`` tensor instead of a ``[num_tokens, top_k, num_experts]`` ``int64`` mask.
    The ``scatter_add_`` accumulates integers, so the counts are exact regardless
    of atomic addition order.
    """
    if indices.ndim != 2:
        raise ValueError(f"build_routing_map expects indices [N, top_k], got {tuple(indices.shape)}.")
    idx = indices.transpose(0, 1).contiguous()
    routing_map = torch.zeros((num_experts, indices.shape[0]), dtype=torch.int32, device=indices.device)
    routing_map.scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.int32))
    return routing_map


def permute(tokens: torch.Tensor, routing_map: torch.Tensor, top_k: int | None = None):
    """
    Permutes the tokens according to the routing map.

    Args:
        tokens (torch.Tensor): The input token tensor, [num_tokens, hidden_dim].
        routing_map (torch.Tensor): The sparse token to expert mapping, [num_experts, tokens].
        top_k (int | None): Optional routing width bound to validate early before all-to-all.

    """
    num_tokens, _ = tokens.shape
    num_experts = routing_map.shape[0]

    # mask [num_tokens, num_experts] -> [num_experts, num_tokens]
    routing_map = routing_map.bool()

    # Create a dense expert-to-token mapping from the sparse token-to-expert mapping
    token_indices = torch.arange(num_tokens, device=routing_map.device).unsqueeze(0).expand(num_experts, -1)
    sorted_indices = token_indices.masked_select(routing_map)

    # Validate before the expert forward and all-to-alls so a mismatch fails locally
    # instead of raising mid-backward while peers wait in a collective.
    if top_k is not None:
        require_top_k_entries(sorted_indices.numel(), num_tokens, top_k)

    # use the mapping to permute the tokens
    permuted_input = _PermuteTokens.apply(tokens, sorted_indices, top_k)

    return permuted_input, sorted_indices


def unpermute(
    tokens: torch.Tensor,
    routing_weights: torch.Tensor,
    hidden_states_shape: torch.Size,
    permutation_mapping: torch.Tensor,
    routing_map: torch.Tensor,
    top_k: int | None = None,
):
    """
    Unpermutes the tokens and apply the weight.

    Args:
        tokens (torch.Tensor): The routed expert output tensor, [num_entries, hidden_dim].
        routing_weights (torch.Tensor): The routing weights, [num_tokens, num_experts].
        hidden_states_shape (torch.Size): The shape of the hidden states, [num_tokens, hidden_dim].
        permutation_mapping (torch.Tensor): Destination token index for each routed row, [num_entries].
        routing_map (torch.Tensor): The sparse token to expert mapping, [num_experts, tokens].
        top_k (int | None): Optional routing width bound to validate entry count.

    Returns:
        torch.Tensor: The unpermuted token tensor, [num_tokens, hidden_dim].
    """
    out_dtype = tokens.dtype
    if top_k is not None:
        require_top_k_entries(permutation_mapping.numel(), hidden_states_shape[0], top_k)
        require_top_k_entries(tokens.shape[0], hidden_states_shape[0], top_k)

    tokens_weight = routing_weights.T.contiguous().masked_select(routing_map.bool())

    return _combine_routed_rows(tokens, tokens_weight, permutation_mapping, hidden_states_shape[0]).to(out_dtype)


def generate_weights_idx(routing_weights: torch.Tensor, selected_experts: torch.Tensor, num_experts) -> torch.Tensor:
    """
    Generate the weight index for the unpermute operation.

    Args:
        routing_weights (torch.Tensor): The routing weights. shape [num_tokens, topk].
        selected_experts (torch.Tensor): The selected experts. shape [num_tokens, topk].
        num_experts (int): The number of experts. shape [num_tokens, num_experts].

    Returns:
        torch.Tensor: The weight index.
    """
    num_tokens, topk = routing_weights.shape
    weights_idx = torch.zeros((num_tokens, num_experts), dtype=routing_weights.dtype, device=routing_weights.device)

    weights_idx.scatter_add_(1, selected_experts, routing_weights)

    return weights_idx


def sort_chunks_by_idxs(input: torch.Tensor, split_sizes: torch.Tensor, sorted_idxs: torch.Tensor):
    """Split and sort the input tensor based on the split_sizes and sorted indices."""
    input = torch.split(input, split_sizes.tolist(), dim=0)
    output = torch.cat([input[i] for i in sorted_idxs], dim=0)
    return output
