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

    from ...ops import VeomniOp
    from ...utils.device import IS_CUDA_AVAILABLE, get_device_type

    # Both `triton` and `eager` accumulate deterministically in FP32 without atomics,
    # so NVIDIA CUDA uses the fused Triton kernel even when deterministic algorithms
    # are enabled.
    impl = (
        "triton"
        if IS_CUDA_AVAILABLE and torch.version.hip is None and tokens.device.type == get_device_type()
        else "eager"
    )
    return VeomniOp("moe_unpermute", "standard", impl)(
        tokens, tokens_weight, permutation_mapping, num_tokens=hidden_states_shape[0]
    ).to(out_dtype)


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
