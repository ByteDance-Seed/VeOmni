# Fused MoE Op Notes

This note records implementation invariants for VeOmni's GPU fused MoE ops.
The DeepSeek-V4 hash-MoE CI failure exposed one of these invariants, but the
invariant itself is generic and applies to the non-EP `fused_triton` MoE path.

## Scatter/gather layout

The non-EP fused MoE path expands tokens by their top-k routes before running
per-expert grouped GEMMs:

```text
original hidden states: [tokens, hidden]
scattered activations: [tokens * topk, hidden]
```

`scatter_index` maps each `(token, topk_slot)` pair into the expert-grouped
scattered tensor. Later, `moe_gather()` sums the routed expert outputs back to
`[tokens, hidden]`.

## Merged forward activation

The CUDA merged-FC1 Triton path (`MergedFc1TritonFusedMoeExpertFunction` and
`EPMergedFc1GroupGemm`, via `shared/swiglu.py::merged_swiglu_forward`) fuses
`silu(gate) * up` into one pointwise kernel. It accepts the strided halves of
the merged FC1 output as well as the contiguous tensors produced by clamping.
The SiLU result is rounded to the activation dtype before multiplication,
preserving the staged ATen expression rather than rounding a full-precision
SiLU/product only once. The kernel writes only the final activation and does
not modify the FC1 inputs.

Routing weights remain applied after FC2. ROCm and MLU retain their ATen
activation inside `merged_swiglu_forward`.

## Fused weighted gather (non-EP)

Both `TritonFusedMoeExpertFunction` and `MergedFc1TritonFusedMoeExpertFunction`
fuse routing-weight scaling and top-k reduction in forward via
`shared/dispatch.py::moe_weighted_gather`, and fuse upstream gradient scattering,
routing-weight scaling, and router-weight gradient reduction in backward via
`shared/dispatch.py::moe_weighted_gather_backward`.

- **Forward** multiplies each scattered `fc2_output` row by its routing weight
  and rounds the product in the promoted dtype before FP32 reduction across
  top-k slots, eliminating the intermediate `scattered_gate_weight` and
  `[tokens * topk, hidden]` weighted output buffer.
- **Backward** launches one CTA per `(token, topk_slot)` flattened onto `grid.x`
  and loops over hidden chunks, avoiding register spilling at large hidden
  sizes and eliminating the `[tokens * topk, hidden]` unweighted scattered
  gradient buffer and intermediate router-gradient scatter. Each `(token,
  topk_slot)` maps to a unique row in `fc2_output`, so `grad_fc2_output` is
  written without atomics. Router-weight gradient reduction is skipped when
  `need_weights_grad=False` (when `ctx.needs_input_grad[1]` is `False`).
- **Backend scope**: The fused Triton kernels run on NVIDIA CUDA; ROCm and MLU
  retain the unfused `moe_scatter`/`moe_gather` fallback inside the shared
  helpers.

## Merged backward activation

The same two merged-FC1 autograd functions call
`shared/swiglu.py::merged_swiglu_backward` after FC2 input-gradient GEMM.
On NVIDIA CUDA, one pointwise kernel recomputes the activation used by FC2
weight gradients and writes both FC1 gradients directly into a contiguous
`[routed_tokens, 2 * intermediate]` tensor. This replaces SiLU recomputation,
separate products, SiLU backward, optional clamp masking, and concatenation.

The kernel preserves the activation-dtype rounding of the materialized SiLU
and of `grad_activation * up` before SiLU backward. It uses the original clamp
masks, including the inclusive clamp boundaries. Grouped GEMMs, routing weights,
saved tensors, and launch bounds are unchanged. ROCm and MLU retain the staged
ATen expressions through the shared helper. Split-FC1 and Quack keep their
existing backward implementations.

## EP tensor lifetimes

The shared EP dispatcher and the Quack EP path release the one-hot expert
mask after `token_pre_all2all` has produced the routing map. They also drop
their local reference to the dispatched tokens after the expert function;
autograd retains any input needed by backward.

Quack's split and merged EP backward functions unpack saved tensors, then
call `ctx.maybe_clear_saved_tensors()` before releasing intermediates at
their last use. This allows storage to be reclaimed during backward rather
than only when it returns. PyTorch preserves the saved state when
`retain_graph=True`. The GEMMs, activation rounding, routing weights and
FP32 combine accumulation are unchanged.

## Backward grouped-GEMM launch bound

For `group_gemm_same_nk`, `max_M` is a per-expert launch bound. It must cover
the largest expert group in the scattered tensor. The total scattered row count
is a conservative safe bound:

```python
grad_fc2_output, _ = moe_weighted_gather_backward(...)  # or moe_scatter(grad_output, scatter_index) in unfused paths
num_scattered_tokens = grad_fc2_output.shape[0]
```

With the shape-derived fallback, split-FC1 backward uses `num_scattered_tokens` for the downstream
`group_gemm_same_nk(..., max_M=...)` calls. The merged backward reuses its
forward's shape-derived bound: total routed rows by default, or original
tokens only when the caller explicitly guarantees distinct top-k routes.
The matching `group_gemm_same_mn(..., max_K=...)` value stays the total
scattered row count. Weight-gradient reduction dimensions are unchanged.

Only use the original token count when every expert group is guaranteed to
have at most `tokens` scattered rows.

## Device-side row-tile schedule

Eligible eager calls build one device prefix of each expert's
`ceil(expert_rows / 128)` output-row tiles. Standard split/merged FC1, their
EP-local counterparts, and shared/independent MoE-LoRA (with and without EP)
use the same schedule selection. EP builds its prefix from the local,
already-permuted rows and local expert boundaries.

The compact launch flattens row and column tiles into `grid.x`, with column
tiles varying fastest: `tile_id = program_id // ceil(N / BLOCK_N)` and
`n = program_id % ceil(N / BLOCK_N)`. Adjacent program IDs therefore share a
row tile, providing an opportunity to reuse its input block across output
columns. This is a logical traversal order, not a guarantee of physical
execution order or cache hits. The number of programs, prefix lookup and GEMM
arithmetic are unchanged. Keeping the grid one-dimensional avoids adding a
`grid.y` dimension limit. Shape-derived fallback traversal is unchanged.

The prefix is saved for backward. Split experts reuse it for three forward
and three input-gradient same-NK GEMMs; merged experts reuse it for two plus
two. Shared LoRA applies it to the base grouped GEMMs; its dense adapter
projections are unchanged. Independent LoRA also passes it through the
per-expert A/B projections and their input gradients, sharing one prefix
across eight forward and eight backward same-NK calls. Each forward owns
its prefix; equal shapes do not permit reuse across different routing inputs.

The host can bound the row-tile grid using tensor shapes:

```text
sum(ceil(expert_rows / 128)) <= ceil(total_routed_rows / 128) + experts - 1
```

The kernel checks the actual total in the device prefix, then binary-searches
the expert owning each valid tile. Row and column tile axes are flattened
into `grid.x`, preserving the original launch's supported column range.
The schedule may launch a few unused tail tiles but avoids repeating the
whole per-expert upper bound for every expert.

`same_nk_tile_schedule(cumsum, rows)` returns the optional prefix together
with its Python integer row total. Every `group_gemm_same_nk` consumer passes
both `tile_cumsum` and `tile_total_M`. With a prefix, the latter must match
`a.shape[0]`; a missing, tensor-valued or mismatched total is rejected before
output allocation or kernel launch. This checks the producer/consumer row
contract without copying the prefix's last value to the host. Consumers must
also preserve the original expert boundaries and row ordering.

The prefix applies to NVIDIA CUDA tensors, nonempty routed input and the
existing 128-row GEMM tiles. ROCm retains the shape-derived schedule. Expert
counts are limited by `_COMPACT_SCHEDULE_MAX_EXPERTS` (currently 256).

Building the prefix scans `next_power_of_2(experts)` positions in one program,
and each valid GEMM tile binary-searches that prefix. These costs are traded
against fewer empty GEMM programs; the net benefit depends on routed rows,
matrix shapes and expert load distribution. The cap is a conservative support
limit for this implementation, not a mathematical correctness bound or a
measured universal performance crossover. Raising it does not change the scan
size or lookup range for already-eligible calls: both use the actual expert
count. Eligible eager calls above the cap warn once and keep the shape-derived
bound before allocating or launching a prefix.

Compilation, stream capture, unavailable capture-state queries and unsupported
metadata retain each entry point's
original shape-derived bound. The unused schedule and its row total are both
`None`. Neither selection reads a device scalar. Existing EP preprocessing
and communication are unchanged. Weight-gradient same-MN reduction bounds,
GEMM tile parameters, routing weights and activation rounding are unchanged.

## Why ordinary top-k routing may hide the bug

Consider `tokens = 128` and `topk = 2`.

If each token routes to two different experts in a balanced pattern:

```text
token0 -> expert0, expert1
token1 -> expert0, expert1
...
token127 -> expert0, expert1
```

After grouping by expert:

```text
expert0: 128 rows
expert1: 128 rows
```

Each expert group has at most `tokens` rows, so a stale bound like
`max_M = tokens` may still cover every group. The implementation would still be
relying on the wrong invariant, but this routing pattern may not expose it.

## Duplicate top-k routes

Some routers can assign multiple top-k slots of the same token to the same
expert. DeepSeek-V4 hash-MoE can do this when the token-to-expert lookup maps
both slots to the same expert.

For `tokens = 128` and `topk = 2`:

```text
token0 -> expert0, expert0
token1 -> expert0, expert0
...
token127 -> expert0, expert0
```

After grouping by expert:

```text
expert0: 256 rows
```

With `BLOCK_M = 128`, a stale `max_M = 128` launches enough blocks for only the
first 128 rows of that expert group. Rows 128-255 can remain uncomputed or
stale, and later gather/gradient operations may consume arbitrary values,
including `inf` or `nan`. A visible symptom is a non-finite gradient norm such
as `gnorm = nan`.

## Regression test pattern

A focused regression test should explicitly construct duplicate top-k routes:

```text
selected_experts = zeros([tokens, topk])
routing_weights = full([tokens, topk], weight)
```

Then compare split-fc1 fused, merged-fc1 fused, and eager MoE backward results,
and assert all produced gradients are finite.
