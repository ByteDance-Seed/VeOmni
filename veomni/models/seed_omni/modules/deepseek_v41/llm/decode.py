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

"""The decode-step half of V4.1 attention: one query (or draft block) against cached KV.

Attention here runs through :func:`dense_sparse_attn` (which has a fused Triton
kernel on CUDA and a pure PyTorch fallback on CPU / non-bf16), keeping decode
checkable against the training sparse-attention kernel and independent of SM90
TileLang. :class:`CUDAGraphDecodeRunner` optionally captures and replays
:func:`decode_backbone_block` inside ``torch.cuda.CUDAGraph``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from ......ops.kernels.dsa.indexer.deepseek_v41.helper import select_candidate_blocks
from ......ops.kernels.linear import paired_linear
from ......utils.device import IS_CUDA_AVAILABLE, get_torch_device
from ......utils.import_utils import is_package_available
from ._deepinfer_kernels import try_sm100_mega_mhc
from .modeling import (
    CompressionPlan,
    DeepseekV41Attention,
    DeepseekV41AttentionCache,
    DeepseekV41RotaryEmbedding,
    SharedAttentionState,
    apply_interleaved_rope,
    dense_sparse_attn,
    dispatch_linear,
    expand_to_streams,
    identity_pre_mix,
    mhc_collapse,
    mhc_expand,
    round_compress_kv,
    round_index_act,
    round_window_kv,
)


_HAS_TRITON = is_package_available("triton")
if _HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _triton_indexer_score_kernel(
        Q_ptr,
        K_ptr,
        W_ptr,
        Cand_ptr,
        Out_ptr,
        S,
        C,
        Q_STRIDE_BS,
        K_STRIDE_B,
        W_SCALE,
        PREV_COMP_LEN,
        PREV_PEND_LEN,
        COMP_RATIO: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_VIS_MASK: tl.constexpr,
        HAS_CANDIDATES: tl.constexpr,
        MIN_FLOAT: tl.constexpr,
    ):
        pid_bs = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        b = pid_bs // S
        s = pid_bs % S

        offs_h = tl.arange(0, H)
        offs_d = tl.arange(0, D)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C

        q = tl.load(Q_ptr + pid_bs * Q_STRIDE_BS + offs_h[:, None] * D + offs_d[None, :])
        w_raw = tl.load(W_ptr + pid_bs * H + offs_h)
        w = (w_raw * W_SCALE).to(Q_ptr.dtype.element_ty).to(tl.float32)

        k_ptrs = K_ptr + b * K_STRIDE_B + offs_c[:, None].to(tl.int64) * D + offs_d[None, :]
        k = tl.load(k_ptrs, mask=mask_c[:, None], other=0.0)

        dot = tl.dot(q, tl.trans(k)).to(Q_ptr.dtype.element_ty).to(tl.float32)
        relu_dot = tl.maximum(dot, 0.0)
        score = tl.sum(relu_dot * w[:, None], axis=0)

        if HAS_VIS_MASK:
            vis_end = PREV_COMP_LEN + (PREV_PEND_LEN + s + 1) // COMP_RATIO
            is_vis = offs_c < vis_end
            score = tl.where(is_vis, score, -float("inf"))
            if HAS_CANDIDATES:
                cand = tl.load(Cand_ptr + pid_bs * C + offs_c, mask=mask_c, other=0).to(tl.int1)
                score = tl.where(is_vis & (~cand), MIN_FLOAT, score)
        elif HAS_CANDIDATES:
            cand = tl.load(Cand_ptr + pid_bs * C + offs_c, mask=mask_c, other=0).to(tl.int1)
            score = tl.where(cand, score, -float("inf"))

        tl.store(Out_ptr + pid_bs * C + offs_c, score, mask=mask_c)


if TYPE_CHECKING:
    from .modeling import DeepseekV41Backbone, DeepseekV41DecoderLayer


@dataclass
class DeepseekV41DecodeCache:
    """Every backbone layer's state, plus the position the next token will occupy.

    DSpark / MTP window caches live on ``deepseek_v41_mtp`` rather than here.
    """

    layers: list[DeepseekV41AttentionCache]
    position: int = 0

    @classmethod
    def empty(cls, config) -> DeepseekV41DecodeCache:
        return cls(
            layers=[
                DeepseekV41AttentionCache(
                    sliding_window=config.sliding_window,
                    compress_ratio=config.compress_ratios[idx],
                )
                for idx in range(config.num_hidden_layers)
            ],
        )

    def snapshot(self) -> dict[str, Any]:
        """Clone every layer so a rejected speculative token can roll the stack back."""
        return {
            "layers": [layer.snapshot() for layer in self.layers],
            "position": self.position,
        }

    def restore(self, snap: dict[str, Any]) -> None:
        for layer, layer_snap in zip(self.layers, snap["layers"]):
            layer.restore(layer_snap)
        self.position = snap["position"]


def _group_plan(ratio: int, first_position: int, device: torch.device, n_groups: int = 1) -> CompressionPlan:
    """A plan for ``n_groups`` consecutive groups starting at ``first_position``."""
    window_indices = torch.arange(n_groups * ratio, device=device, dtype=torch.long).view(n_groups, ratio)
    window_positions = first_position + torch.arange(n_groups, device=device, dtype=torch.long) * ratio
    return CompressionPlan(
        ratio=ratio,
        window_indices=window_indices,
        window_positions=window_positions,
        range_starts=torch.zeros(n_groups, device=device, dtype=torch.int32),
        range_ends=torch.arange(1, n_groups + 1, device=device, dtype=torch.int32),
    )


def _absorb(
    attn: DeepseekV41Attention,
    hidden_states: torch.Tensor,
    position: int,
    rotary_emb: DeepseekV41RotaryEmbedding,
    cache: DeepseekV41AttentionCache,
):
    """Feed ``S >= 1`` tokens to this layer's compressor, emitting completed groups."""
    ratio = cache.compress_ratio
    prev_pending = cache.pending
    prev_pending_len = 0 if prev_pending is None else int(prev_pending.shape[1])
    prev_compress_len = cache._compress_len
    prev_index_len = cache._index_len
    had_compress_buf = cache._compress_kv_buf is not None
    had_index_buf = cache._index_k_buf is not None

    combined = hidden_states if prev_pending is None else torch.cat([prev_pending, hidden_states], dim=1)
    total_len = int(combined.shape[1])
    n_groups = total_len // ratio
    rem = total_len % ratio
    cache.pending = None if rem == 0 else combined[:, total_len - rem :]

    if n_groups > 0:
        first_position = position - prev_pending_len
        plan = _group_plan(ratio, first_position, hidden_states.device, n_groups=n_groups)
        latent = attn.compressor(combined[:, : n_groups * ratio], plan)
        group_cos, group_sin = rotary_emb(plan.window_positions, compressed=True)
        if attn.indexer is not None:
            keys = attn.indexer.build_keys(latent, group_cos, group_sin)
            cache.append_index_k(keys)
        rotated = round_compress_kv(
            apply_interleaved_rope(latent, group_cos, group_sin, inplace=not torch.is_grad_enabled()),
            attn.compress_kv_dtype,
            training=attn.training,
            inplace=not torch.is_grad_enabled(),
            op_fp4=attn.veomni_kv_round_fp4,
            op_fp8=attn.veomni_kv_round_compress_fp8,
        )
        cache.append_compress_kv(rotated)

    seq_len = int(hidden_states.shape[1])
    visible_counts = tuple(prev_compress_len + (prev_pending_len + t) // ratio for t in range(1, seq_len + 1))

    def rollback(accepted: int) -> None:
        used = prev_pending_len + accepted
        keep_groups = used // ratio
        rem_accepted = used % ratio
        if not had_compress_buf and keep_groups == 0:
            cache._compress_len = 0
        else:
            cache._compress_len = prev_compress_len + keep_groups
        if attn.indexer is not None:
            if not had_index_buf and keep_groups == 0:
                cache._index_len = 0
            else:
                cache._index_len = prev_index_len + keep_groups
        cache.pending = None if rem_accepted == 0 else combined[:, used - rem_accepted : used]

    return rollback, visible_counts


def _decode_topk(
    attn: DeepseekV41Attention,
    hidden_states: torch.Tensor,
    q_residual: torch.Tensor,
    index_k: torch.Tensor,
    shared: SharedAttentionState,
    cos: torch.Tensor,
    sin: torch.Tensor,
    visible_counts: tuple[int, ...] | None = None,
    precomputed_query: torch.Tensor | None = None,
    prev_compress_len: int = 0,
    prev_pending_len: int = 0,
) -> torch.Tensor:
    """This step's ``[B, S, topk]`` selection into the compressed cache."""
    indexer = attn.indexer
    compressed_len = int(index_k.shape[1])
    seq_len = int(hidden_states.shape[1])
    can_inplace = not torch.is_grad_enabled()

    raw_q = (
        dispatch_linear(indexer.veomni_wq_b, indexer.wq_b, q_residual)
        if precomputed_query is None
        else precomputed_query
    )
    query = raw_q.unflatten(-1, (indexer.n_heads, indexer.head_dim))
    query = apply_interleaved_rope(query, cos.unsqueeze(-2), sin.unsqueeze(-2), inplace=can_inplace)
    query = round_index_act(
        query,
        training=indexer.training,
        inplace=can_inplace,
        op=indexer.veomni_kv_round_fp4,
    )
    w_scale = float(indexer.softmax_scale * indexer.n_heads**-0.5)
    has_vis_mask = not (seq_len == 1 or visible_counts is None or all(c == compressed_len for c in visible_counts))

    if (
        not torch.is_grad_enabled()
        and IS_CUDA_AVAILABLE
        and _HAS_TRITON
        and query.is_cuda
        and query.dtype == torch.bfloat16
        and index_k.dtype == torch.bfloat16
        and indexer.n_heads in (16, 32, 64)
        and indexer.head_dim in (64, 128)
        and compressed_len > 0
        and attn.compress_ratio > 0
    ):
        batch = query.shape[0]
        weights_raw = indexer.weights_proj(hidden_states).contiguous()
        has_cand = bool(indexer.uses_candidates)
        if has_cand and shared.candidates is None:
            raise RuntimeError(
                f"Layer {indexer.layer_idx} indexes inside the candidate blocks but none were published; "
                "candidate_source_layer_id must name a layer in index_source_layer_ids"
            )
        cand_tensor = shared.candidates.contiguous() if has_cand else weights_raw
        can_strided_q = (
            query.stride(-1) == 1 and query.stride(-2) == indexer.head_dim and (batch == 1 or query.is_contiguous())
        )
        q_c = query if can_strided_q else query.contiguous()
        q_stride_bs = q_c.stride(1) if (batch * seq_len > 1) else indexer.n_heads * indexer.head_dim
        k_c = index_k if (index_k.stride(-1) == 1 and index_k.stride(-2) == indexer.head_dim) else index_k.contiguous()
        ranked = torch.empty((batch, seq_len, compressed_len), dtype=torch.float32, device=query.device)
        block_c = 64
        with get_torch_device().device(query.device):
            _triton_indexer_score_kernel[(batch * seq_len, triton.cdiv(compressed_len, block_c))](
                q_c,
                k_c,
                weights_raw,
                cand_tensor,
                ranked,
                seq_len,
                compressed_len,
                q_stride_bs,
                k_c.stride(0),
                w_scale,
                int(prev_compress_len),
                int(prev_pending_len),
                COMP_RATIO=int(attn.compress_ratio),
                H=indexer.n_heads,
                D=indexer.head_dim,
                BLOCK_C=block_c,
                HAS_VIS_MASK=has_vis_mask,
                HAS_CANDIDATES=has_cand,
                MIN_FLOAT=float(torch.finfo(torch.float32).min),
                num_warps=4,
            )
        if not has_vis_mask:
            if indexer.is_candidate_source:
                range_ends = torch.full((batch, seq_len), compressed_len, device=ranked.device, dtype=torch.int32)
                shared.candidates = select_candidate_blocks(
                    ranked, range_ends, indexer.candidate_topk_blocks, indexer.candidate_block_size
                )
            topk = min(indexer.index_topk, compressed_len)
            return ranked.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values.to(torch.int32)

        vis_ends = prev_compress_len + torch.div(
            prev_pending_len + torch.arange(1, seq_len + 1, device=ranked.device, dtype=torch.int32),
            attn.compress_ratio,
            rounding_mode="floor",
        ).unsqueeze(0).expand(batch, -1)
        if indexer.is_candidate_source:
            shared.candidates = select_candidate_blocks(
                ranked, vis_ends, indexer.candidate_topk_blocks, indexer.candidate_block_size
            )
        topk = min(indexer.index_topk, compressed_len)
        selected = ranked.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
        reachable = selected < vis_ends.unsqueeze(-1)
        return selected.to(torch.int32).masked_fill(~reachable, -1)

    weights = indexer.weights_proj(hidden_states) * w_scale

    scores = torch.einsum("bshd,btd->bsht", query, index_k)
    scores = (scores.float().relu() * weights.float().unsqueeze(-1)).sum(dim=2)

    if seq_len == 1 or visible_counts is None or all(c == compressed_len for c in visible_counts):
        ranked = scores
        if indexer.is_candidate_source:
            range_ends = torch.full(
                (scores.shape[0], seq_len), compressed_len, device=scores.device, dtype=torch.int32
            )
            shared.candidates = select_candidate_blocks(
                scores, range_ends, indexer.candidate_topk_blocks, indexer.candidate_block_size
            )
        elif indexer.uses_candidates:
            if shared.candidates is None:
                raise RuntimeError(
                    f"Layer {indexer.layer_idx} indexes inside the candidate blocks but none were published; "
                    "candidate_source_layer_id must name a layer in index_source_layer_ids"
                )
            ranked = scores.masked_fill(~shared.candidates, -torch.inf)

        topk = min(indexer.index_topk, compressed_len)
        return ranked.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values.to(torch.int32)

    vis_ends = prev_compress_len + torch.div(
        prev_pending_len + torch.arange(1, seq_len + 1, device=scores.device, dtype=torch.int32),
        attn.compress_ratio,
        rounding_mode="floor",
    ).unsqueeze(0).expand(scores.shape[0], -1)
    col_idx = torch.arange(compressed_len, device=scores.device, dtype=torch.int32).view(1, 1, -1)
    visible_mask = col_idx < vis_ends.unsqueeze(-1)
    scores = scores.masked_fill(~visible_mask, -torch.inf)
    ranked = scores
    if indexer.is_candidate_source:
        shared.candidates = select_candidate_blocks(
            scores, vis_ends, indexer.candidate_topk_blocks, indexer.candidate_block_size
        )
    elif indexer.uses_candidates:
        if shared.candidates is None:
            raise RuntimeError(
                f"Layer {indexer.layer_idx} indexes inside the candidate blocks but none were published; "
                "candidate_source_layer_id must name a layer in index_source_layer_ids"
            )
        ranked = torch.where(
            visible_mask & ~shared.candidates,
            torch.finfo(scores.dtype).min,
            scores,
        )
    topk = min(indexer.index_topk, compressed_len)
    selected = ranked.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
    reachable = visible_mask.gather(-1, selected)
    return selected.to(torch.int32).masked_fill(~reachable, -1)


def decode_attention_block(
    attn: DeepseekV41Attention,
    hidden_states: torch.Tensor,
    position: int,
    rotary_emb: DeepseekV41RotaryEmbedding,
    shared: SharedAttentionState,
    cache: DeepseekV41AttentionCache,
):
    """One layer's attention for ``S >= 1`` tokens against its cached KV, plus an $O(1)$ rollback closure."""
    batch, seq_len, _ = hidden_states.shape
    device = hidden_states.device
    can_inplace = not torch.is_grad_enabled()
    rope_cache = getattr(shared, "rope_cache", None)
    if rope_cache is not None and attn.rope_is_compressed in rope_cache:
        cos, sin, position_ids = rope_cache[attn.rope_is_compressed]
    else:
        pos_vec = position + torch.arange(seq_len, device=device, dtype=torch.long)
        position_ids = pos_vec.unsqueeze(0).expand(batch, seq_len)
        cos, sin = rotary_emb(position_ids, compressed=attn.rope_is_compressed)
        if rope_cache is not None:
            rope_cache[attn.rope_is_compressed] = (cos, sin, position_ids)

    wq_a_out, wkv_out = paired_linear(hidden_states, attn.wq_a, attn.wkv, op_a=attn.veomni_wq_a, op_b=attn.veomni_wkv)
    q_residual = attn.q_norm(wq_a_out)
    index_q_raw = None
    if attn.compress_ratio and attn.indexer is not None:
        wq_b_out, index_q_raw = paired_linear(
            q_residual, attn.wq_b, attn.indexer.wq_b, op_a=attn.veomni_wq_b, op_b=attn.indexer.veomni_wq_b
        )
    else:
        wq_b_out = dispatch_linear(attn.veomni_wq_b, attn.wq_b, q_residual)
    query = wq_b_out.unflatten(-1, (attn.n_heads, attn.head_dim))
    query = apply_interleaved_rope(query, cos.unsqueeze(-2), sin.unsqueeze(-2), inplace=can_inplace)

    kv = attn.kv_norm(wkv_out)
    kv = apply_interleaved_rope(kv, cos, sin, inplace=can_inplace)

    cache._ensure_window_room(seq_len, kv)
    assert cache._window_buf is not None
    w_start_0 = cache._window_start
    w_end_0 = cache._window_end
    w_0 = w_end_0 - w_start_0
    win_dst = cache._window_buf[:, w_end_0 : w_end_0 + seq_len]
    round_window_kv(
        kv,
        training=attn.training,
        inplace=can_inplace,
        out=win_dst if can_inplace else None,
        op=attn.veomni_kv_round_fp8,
    )
    if not can_inplace:
        win_dst.copy_(
            round_window_kv(
                kv,
                training=attn.training,
                op=attn.veomni_kv_round_fp8,
            )
        )
    cache._window_end = w_end_0 + seq_len
    if cache._window_end - cache._window_start > cache.sliding_window:
        cache._window_start = cache._window_end - cache.sliding_window

    win_idx_cache = getattr(shared, "window_topk_cache", None)
    if seq_len == 1:
        window_len = cache.window_len
        pool = cache.window
        win_key = (1, window_len, batch)
        if win_idx_cache is not None and win_key in win_idx_cache:
            topk_idxs = win_idx_cache[win_key]
        else:
            topk_idxs = torch.arange(window_len, device=device, dtype=torch.int32).view(1, 1, -1).expand(batch, 1, -1)
            if win_idx_cache is not None:
                win_idx_cache[win_key] = topk_idxs
    else:
        pool = cache._window_buf[:, w_start_0 : w_end_0 + seq_len]
        window_len = int(pool.shape[1])
        win_key = (seq_len, w_0, window_len, attn.sliding_window, batch)
        if win_idx_cache is not None and win_key in win_idx_cache:
            topk_idxs = win_idx_cache[win_key]
        else:
            max_win = min(attn.sliding_window, window_len)
            q_idx = (w_0 + torch.arange(seq_len, device=device, dtype=torch.int32)).view(1, seq_len, 1)
            offsets = torch.arange(max_win - 1, -1, -1, device=device, dtype=torch.int32).view(1, 1, max_win)
            raw_idx = q_idx - offsets
            min_valid = torch.clamp(q_idx + 1 - attn.sliding_window, min=0)
            topk_idxs = raw_idx.masked_fill(raw_idx < min_valid, -1).expand(batch, seq_len, max_win)
            if win_idx_cache is not None:
                win_idx_cache[win_key] = topk_idxs

    rollback_compress = None
    if attn.compress_ratio:
        if attn.is_kv_source:
            shared.prev_compress_len = cache._compress_len
            shared.prev_pending_len = 0 if cache.pending is None else int(cache.pending.shape[1])
            rollback_compress, visible_counts = _absorb(attn, hidden_states, position, rotary_emb, cache)
            shared.visible_counts = visible_counts
            if cache.compress_kv is None:
                cache.compress_kv = hidden_states.new_zeros((batch, 0, attn.head_dim))
                if attn.indexer is not None:
                    cache.index_k = hidden_states.new_zeros((batch, 0, attn.indexer.head_dim))
            shared.compress_kv = cache.compress_kv
            if attn.indexer is not None:
                shared.index_k = cache.index_k
        if shared.compress_kv is None:
            raise RuntimeError(
                f"Layer {attn.layer_idx} attends over compressed KV but no source layer has published any; "
                "kv_source_layer_ids must contain a layer at or before it"
            )
        if shared.compress_kv.shape[1]:
            if attn.indexer is not None:
                if shared.index_k is None:
                    raise RuntimeError(
                        f"Layer {attn.layer_idx} runs an indexer but no index keys have been published; "
                        "every index source must be at or after a kv source"
                    )
                if rope_cache is not None and True in rope_cache:
                    index_cos, index_sin, _ = rope_cache[True]
                else:
                    index_cos, index_sin = rotary_emb(position_ids, compressed=True)
                    if rope_cache is not None:
                        rope_cache[True] = (index_cos, index_sin, position_ids)
                visible_counts = None if seq_len == 1 else getattr(shared, "visible_counts", None)
                shared.topk_idxs = _decode_topk(
                    attn,
                    hidden_states,
                    q_residual,
                    shared.index_k,
                    shared,
                    index_cos,
                    index_sin,
                    visible_counts=visible_counts,
                    precomputed_query=index_q_raw,
                    prev_compress_len=getattr(shared, "prev_compress_len", 0),
                    prev_pending_len=getattr(shared, "prev_pending_len", 0),
                )
                shared._combined_topk_cache = None
            elif shared.topk_idxs is None:
                raise RuntimeError(
                    f"Layer {attn.layer_idx} reuses a top-k selection but none has been published; "
                    "index_source_layer_ids must contain a layer at or before it"
                )
            compress_kv_extra = shared.compress_kv
            comb_cached = getattr(shared, "_combined_topk_cache", None)
            comb_key = (id(topk_idxs), id(shared.topk_idxs), window_len)
            if comb_cached is not None and comb_cached[0] == comb_key:
                topk_idxs = comb_cached[1]
            else:
                selection = torch.where(shared.topk_idxs >= 0, shared.topk_idxs + window_len, -1)
                topk_idxs = torch.cat([topk_idxs, selection], dim=-1)
                shared._combined_topk_cache = (comb_key, topk_idxs)
        else:
            compress_kv_extra = None
    else:
        compress_kv_extra = None

    output = dense_sparse_attn(
        query,
        pool,
        attn.attn_sink,
        topk_idxs,
        attn.softmax_scale,
        kv_extra=compress_kv_extra,
    )
    output = apply_interleaved_rope(output, cos.unsqueeze(-2), sin.unsqueeze(-2), inplace=can_inplace, conjugate=True)
    grouped = dispatch_linear(attn.veomni_wo_a, attn.wo_a, output.reshape(batch, seq_len, attn.n_groups, -1))
    out = dispatch_linear(attn.veomni_wo_b, attn.wo_b, grouped.flatten(2))

    def rollback_layer(accepted: int) -> None:
        cache._window_end = w_end_0 + accepted
        cache._window_start = max(w_start_0, cache._window_end - cache.sliding_window)
        if rollback_compress is not None:
            rollback_compress(accepted)

    return out, rollback_layer


def decode_attention_step(
    attn: DeepseekV41Attention,
    hidden_states: torch.Tensor,
    position: int,
    rotary_emb: DeepseekV41RotaryEmbedding,
    shared: SharedAttentionState,
    cache: DeepseekV41AttentionCache,
) -> torch.Tensor:
    """One layer's attention for one new token, against its cached KV."""
    if hidden_states.shape[1] != 1:
        raise ValueError(f"decode steps carry one token, got {hidden_states.shape[1]}")
    out, _ = decode_attention_block(attn, hidden_states, position, rotary_emb, shared, cache)
    return out


def decode_layer_block(
    layer: DeepseekV41DecoderLayer,
    hidden_streams: torch.Tensor,
    pre_mix: torch.Tensor,
    position: int,
    rotary_emb: DeepseekV41RotaryEmbedding,
    shared: SharedAttentionState,
    cache: DeepseekV41AttentionCache,
    image_mask: torch.Tensor | None = None,
    *,
    pending_expand: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    defer_final_expand: bool = False,
    draft_hiddens_out: list[torch.Tensor] | None = None,
):
    """One decoder layer for ``S >= 1`` tokens, returning ``(hidden_streams, ffn_pre, rollback_layer)``."""
    prev_out, prev_post, prev_comb = (None, None, None) if pending_expand is None else pending_expand
    mega_attn = try_sm100_mega_mhc(
        hidden_streams,
        pre_mix,
        layer.attn_hc,
        layer.input_layernorm,
        prev_sublayer_out=prev_out,
        prev_post=prev_post,
        prev_comb=prev_comb,
    )
    if mega_attn is not None:
        residual, attn_pre, attn_post, attn_comb, attn_normed = mega_attn
    else:
        if pending_expand is not None:
            hidden_streams = mhc_expand(prev_out, hidden_streams, prev_post, prev_comb, op=layer.veomni_mhc_post)
        residual = hidden_streams
        attn_pre, attn_post, attn_comb = layer.attn_hc(hidden_streams)
        collapsed = mhc_collapse(hidden_streams, pre_mix, op=layer.veomni_mhc_collapse)
        attn_normed = layer.input_layernorm(collapsed)

    if draft_hiddens_out is not None:
        draft_hiddens_out.append(residual.mean(dim=2))

    attn_out, rollback_layer = decode_attention_block(
        layer.self_attn, attn_normed, position, rotary_emb, shared, cache
    )

    mega_moe_target = layer.mlp.get_sm100_mega_moe_target(attn_out)
    mega_ffn = try_sm100_mega_mhc(
        residual,
        attn_pre,
        layer.ffn_hc,
        layer.post_attention_layernorm,
        prev_sublayer_out=attn_out,
        prev_post=attn_post,
        prev_comb=attn_comb,
        mega_moe_target=mega_moe_target,
    )
    if mega_ffn is not None:
        residual, ffn_pre, ffn_post, ffn_comb, ffn_normed = mega_ffn
    else:
        hidden_streams = mhc_expand(attn_out, residual, attn_post, attn_comb, op=layer.veomni_mhc_post)
        residual = hidden_streams
        ffn_pre, ffn_post, ffn_comb = layer.ffn_hc(hidden_streams)
        collapsed = mhc_collapse(hidden_streams, attn_pre, op=layer.veomni_mhc_collapse)
        ffn_normed = layer.post_attention_layernorm(collapsed)

    mlp_out, _ = layer.mlp(ffn_normed, image_mask)
    if defer_final_expand:
        return residual, ffn_pre, rollback_layer, (mlp_out, ffn_post, ffn_comb)
    hidden_streams = mhc_expand(mlp_out, residual, ffn_post, ffn_comb, op=layer.veomni_mhc_post)

    return hidden_streams, ffn_pre, rollback_layer


def decode_layer_step(
    layer: DeepseekV41DecoderLayer,
    hidden_streams: torch.Tensor,
    pre_mix: torch.Tensor,
    position: int,
    rotary_emb: DeepseekV41RotaryEmbedding,
    shared: SharedAttentionState,
    cache: DeepseekV41AttentionCache,
    image_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One decoder layer for one token: ``[B, 1, hc, D]`` in, that and the next ``pre``."""
    hidden_streams, ffn_pre, _ = decode_layer_block(
        layer, hidden_streams, pre_mix, position, rotary_emb, shared, cache, image_mask
    )
    return hidden_streams, ffn_pre


def decode_backbone_block(
    backbone: DeepseekV41Backbone,
    inputs_embeds: torch.Tensor,
    position: int,
    cache: DeepseekV41DecodeCache,
    ngram_embeds: list[torch.Tensor] | None = None,
    image_mask: torch.Tensor | None = None,
    *,
    return_draft_hiddens: bool = False,
):
    """The backbone for ``S >= 1`` tokens in one batched pass, plus an $O(1)$ rollback closure."""
    if ngram_embeds is None and backbone.has_engram:
        raise RuntimeError(
            "This backbone has Engram connections at layers "
            f"{list(backbone.config.engram_layer_ids)} but no ngram_embeds were passed. "
            "The deepseek_v41_ngram step must run before this one."
        )
    seq = int(inputs_embeds.shape[1])
    if seq < 1:
        raise ValueError(f"decode_backbone_block requires at least one token, got {seq}")
    if ngram_embeds is not None:
        for index, row in enumerate(ngram_embeds):
            if int(row.shape[1]) != seq:
                raise ValueError(
                    f"decode_backbone_step ngram_embeds[{index}] covers {row.shape[1]} "
                    f"positions but the token embed has {seq}"
                )

    token_mask = None if image_mask is None else ~image_mask
    shared = SharedAttentionState()
    shared.rope_cache = {}
    shared.window_topk_cache = {}
    hidden_streams = expand_to_streams(inputs_embeds, backbone.config.hc_mult)
    pre_mix = identity_pre_mix(hidden_streams, backbone.config.hc_mult)
    draft_targets = set(backbone.config.dspark_target_layer_ids)
    draft_inputs: dict[int, torch.Tensor] = {}
    layer_rollbacks = []
    n_layers = len(backbone.layers)
    pending_expand: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    for layer_idx, layer in enumerate(backbone.layers):
        if layer.engram is not None:
            if pending_expand is not None:
                prev_out, prev_post, prev_comb = pending_expand
                hidden_streams = mhc_expand(prev_out, hidden_streams, prev_post, prev_comb, op=layer.veomni_mhc_post)
                pending_expand = None
            hidden_streams = layer.engram(hidden_streams, ngram_embeds[layer.engram.layer_hash_index], token_mask)
        capture_draft: list[torch.Tensor] | None = (
            [] if (return_draft_hiddens and layer_idx in draft_targets) else None
        )
        can_defer_next = (layer_idx + 1 < n_layers) and (backbone.layers[layer_idx + 1].engram is None)
        if can_defer_next:
            hidden_streams, pre_mix, rollback_layer, pending_expand = decode_layer_block(
                layer,
                hidden_streams,
                pre_mix,
                position,
                backbone.rotary_emb,
                shared,
                cache.layers[layer_idx],
                image_mask,
                pending_expand=pending_expand,
                defer_final_expand=True,
                draft_hiddens_out=capture_draft,
            )
        else:
            hidden_streams, pre_mix, rollback_layer = decode_layer_block(
                layer,
                hidden_streams,
                pre_mix,
                position,
                backbone.rotary_emb,
                shared,
                cache.layers[layer_idx],
                image_mask,
                pending_expand=pending_expand,
                defer_final_expand=False,
                draft_hiddens_out=capture_draft,
            )
            pending_expand = None
        if capture_draft:
            draft_inputs[layer_idx] = capture_draft[0]
        layer_rollbacks.append(rollback_layer)

    if pending_expand is not None:
        prev_out, prev_post, prev_comb = pending_expand
        hidden_streams = mhc_expand(
            prev_out, hidden_streams, prev_post, prev_comb, op=backbone.layers[-1].veomni_mhc_post
        )

    def finalize_accepted(accepted: int) -> None:
        if accepted < seq:
            for rb in layer_rollbacks:
                rb(accepted)

    out = backbone.norm(mhc_collapse(hidden_streams, pre_mix, op=backbone.veomni_mhc_collapse))
    if return_draft_hiddens:
        draft_hiddens = [draft_inputs[idx] for idx in backbone.config.dspark_target_layer_ids]
        return out, finalize_accepted, draft_hiddens
    return out, finalize_accepted


def decode_backbone_step(
    backbone: DeepseekV41Backbone,
    inputs_embeds: torch.Tensor,
    position: int,
    cache: DeepseekV41DecodeCache,
    ngram_embeds: list[torch.Tensor] | None = None,
    image_mask: torch.Tensor | None = None,
    *,
    return_draft_hiddens: bool = False,
):
    """The backbone for one token: ``[B, 1, hidden]`` in, normed hidden states out."""
    seq = int(inputs_embeds.shape[1])
    if seq != 1:
        raise ValueError(f"decode_backbone_step carries one token, got {seq}")
    if return_draft_hiddens:
        out, _, draft_hiddens = decode_backbone_block(
            backbone,
            inputs_embeds,
            position,
            cache,
            ngram_embeds,
            image_mask,
            return_draft_hiddens=True,
        )
        return out, draft_hiddens
    out, _ = decode_backbone_block(backbone, inputs_embeds, position, cache, ngram_embeds, image_mask)
    return out


class CUDAGraphDecodeRunner:
    """Capture and replay ``decode_backbone_block`` inside ``torch.cuda.CUDAGraph``."""

    def __init__(self, backbone: DeepseekV41Backbone) -> None:
        if not IS_CUDA_AVAILABLE:
            raise RuntimeError(
                "CUDAGraphDecodeRunner requires an NVIDIA CUDA device; disable `enable_cudagraph` "
                "on this host. There is no CUDA-graph equivalent on other accelerators."
            )
        self.backbone = backbone
        self._graphs: dict[tuple[int, int, bool], dict[str, Any]] = {}

    def step_backbone(
        self,
        inputs_embeds: torch.Tensor,
        position: int,
        cache: DeepseekV41DecodeCache,
        ngram_embeds: list[torch.Tensor] | None = None,
        image_mask: torch.Tensor | None = None,
        *,
        return_draft_hiddens: bool = False,
    ):
        key = (int(inputs_embeds.shape[0]), int(inputs_embeds.shape[1]), bool(return_draft_hiddens))
        entry = self._graphs.get(key)
        if entry is None:
            static_in = inputs_embeds.clone()
            static_ng = None if ngram_embeds is None else [t.clone() for t in ngram_embeds]
            static_mask = None if image_mask is None else image_mask.clone()
            s = torch.cuda.Stream(device=inputs_embeds.device)
            s.wait_stream(torch.cuda.current_stream(inputs_embeds.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    res = decode_backbone_block(
                        self.backbone,
                        static_in,
                        position,
                        cache,
                        ngram_embeds=static_ng,
                        image_mask=static_mask,
                        return_draft_hiddens=return_draft_hiddens,
                    )
                    res[1](0)
            torch.cuda.current_stream(inputs_embeds.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                res = decode_backbone_block(
                    self.backbone,
                    static_in,
                    position,
                    cache,
                    ngram_embeds=static_ng,
                    image_mask=static_mask,
                    return_draft_hiddens=return_draft_hiddens,
                )
            res[1](0)
            entry = {
                "graph": g,
                "static_in": static_in,
                "static_ng": static_ng,
                "static_mask": static_mask,
                "static_out": res[0],
                "finalize": res[1],
                "static_draft": res[2] if return_draft_hiddens else None,
            }
            self._graphs[key] = entry

        entry["static_in"].copy_(inputs_embeds)
        if ngram_embeds is not None and entry["static_ng"] is not None:
            for dst, src in zip(entry["static_ng"], ngram_embeds):
                dst.copy_(src)
        if image_mask is not None and entry["static_mask"] is not None:
            entry["static_mask"].copy_(image_mask)
        entry["graph"].replay()
        if return_draft_hiddens:
            return entry["static_out"], entry["finalize"], entry["static_draft"]
        return entry["static_out"], entry["finalize"]


class CUDAGraphSpecRunner:
    """Capture and replay ``DeepseekV41MtpBackbone.forward_spec`` inside ``torch.cuda.CUDAGraph``."""

    def __init__(self, backbone: Any) -> None:
        if not IS_CUDA_AVAILABLE:
            raise RuntimeError(
                "CUDAGraphSpecRunner requires an NVIDIA CUDA device; disable `enable_cudagraph` "
                "on this host. There is no CUDA-graph equivalent on other accelerators."
            )
        self.backbone = backbone
        self._spec_graphs: dict[tuple[int, int], dict[str, Any]] = {}

    def step_spec(
        self,
        spec_embeds: torch.Tensor,
        start_pos: int,
        dspark_caches: list[DeepseekV41AttentionCache],
        dspark_main: torch.Tensor,
    ) -> torch.Tensor:
        key = (int(spec_embeds.shape[0]), int(spec_embeds.shape[1]))
        entry = self._spec_graphs.get(key)
        if entry is None:
            static_embeds = spec_embeds.clone()
            static_main = dspark_main.clone()
            snaps = [c.snapshot() for c in dspark_caches]
            s = torch.cuda.Stream(device=spec_embeds.device)
            s.wait_stream(torch.cuda.current_stream(spec_embeds.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    for c, snap in zip(dspark_caches, snaps):
                        c.restore(snap)
                    self.backbone.forward_spec(static_embeds, start_pos, dspark_caches, static_main)
            torch.cuda.current_stream(spec_embeds.device).wait_stream(s)
            for c, snap in zip(dspark_caches, snaps):
                c.restore(snap)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                static_out = self.backbone.forward_spec(static_embeds, start_pos, dspark_caches, static_main)
            for c, snap in zip(dspark_caches, snaps):
                c.restore(snap)
            entry = {
                "graph": g,
                "static_embeds": static_embeds,
                "static_main": static_main,
                "static_out": static_out,
            }
            self._spec_graphs[key] = entry

        entry["static_embeds"].copy_(spec_embeds)
        entry["static_main"].copy_(dspark_main)
        entry["graph"].replay()
        return entry["static_out"]


__all__ = [
    "CUDAGraphDecodeRunner",
    "CUDAGraphSpecRunner",
    "DeepseekV41AttentionCache",
    "DeepseekV41DecodeCache",
    "decode_attention_block",
    "decode_attention_step",
    "decode_backbone_block",
    "decode_backbone_step",
    "decode_layer_block",
    "decode_layer_step",
    "dense_sparse_attn",
]
