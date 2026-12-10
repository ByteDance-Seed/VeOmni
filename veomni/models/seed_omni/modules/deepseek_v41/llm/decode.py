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

"""Decode KV/indexer cache management for DeepSeek-V4.1-Flash.

Decode steps execute through the exact same ``DeepseekV41Backbone.forward`` ->
``DeepseekV41DecoderLayer.forward`` -> ``DeepseekV41Attention.forward`` path as
training and prefill; this module holds only the incremental cache structures,
cache update/rollback helpers, and thin convenience wrappers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from .modeling import (
    CompressionPlan,
    DeepseekV41Attention,
    DeepseekV41AttentionCache,
    DeepseekV41RotaryEmbedding,
    SharedAttentionState,
    apply_interleaved_rope,
    round_compress_kv,
    round_window_kv,
)


if TYPE_CHECKING:
    from .modeling import DeepseekV41Backbone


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

    can_inplace = not torch.is_grad_enabled()
    if n_groups > 0:
        first_position = position - prev_pending_len
        plan = _group_plan(ratio, first_position, hidden_states.device, n_groups=n_groups)
        latent = attn.compressor(combined[:, : n_groups * ratio], plan)
        group_cos, group_sin = rotary_emb(plan.window_positions, compressed=True)
        if attn.indexer is not None:
            keys = attn.indexer.build_keys(latent, group_cos, group_sin)
            cache.append_index_k(keys)
        rotated = round_compress_kv(
            apply_interleaved_rope(
                latent,
                group_cos,
                group_sin,
                inplace=can_inplace,
                op=attn.veomni_rope,
            ),
            attn.compress_kv_dtype,
            training=attn.training,
            inplace=can_inplace,
            op_fp4=attn.veomni_kv_round_fp4,
            op_fp8=attn.veomni_kv_round_compress_fp8,
        )
        cache.append_compress_kv(rotated)

    seq_len = int(hidden_states.shape[1])
    vis_ends = prev_compress_len + torch.div(
        prev_pending_len + torch.arange(1, seq_len + 1, device=hidden_states.device, dtype=torch.int32),
        ratio,
        rounding_mode="floor",
    )
    decode_plan = CompressionPlan(
        ratio=ratio,
        window_indices=torch.empty((0, ratio), device=hidden_states.device, dtype=torch.long),
        window_positions=torch.empty((0,), device=hidden_states.device, dtype=torch.long),
        range_starts=torch.zeros(seq_len, device=hidden_states.device, dtype=torch.int32),
        range_ends=vis_ends,
    )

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

    return rollback, decode_plan


def update_decode_cache_and_indices(
    attn: DeepseekV41Attention,
    hidden_states: torch.Tensor,
    q_residual: torch.Tensor,
    kv: torch.Tensor,
    position_ids: torch.Tensor,
    rotary_emb: DeepseekV41RotaryEmbedding,
    shared: SharedAttentionState,
    cache: DeepseekV41AttentionCache,
    *,
    can_inplace: bool,
    position: int | None = None,
):
    """Update window + compressed caches for ``S >= 1`` decode tokens and return ``(ori_kv, cmp_kv, topk_idxs, rollback)``."""
    batch, seq_len, _ = hidden_states.shape
    device = hidden_states.device
    if position is None:
        position = int(position_ids[0, 0].item())

    cache._ensure_window_room(seq_len, kv)
    assert cache._window_buf is not None
    w_start_0 = cache._window_start
    w_end_0 = cache._window_end
    w_0 = w_end_0 - w_start_0
    win_dst = cache._window_buf[:, w_end_0 : w_end_0 + seq_len]
    if can_inplace:
        round_window_kv(
            kv,
            training=attn.training,
            inplace=True,
            out=win_dst,
            op=attn.veomni_kv_round_fp8,
        )
    else:
        win_dst.copy_(round_window_kv(kv, training=attn.training, op=attn.veomni_kv_round_fp8))
    cache._window_end = w_end_0 + seq_len
    if cache._window_end - cache._window_start > cache.sliding_window:
        cache._window_start = cache._window_end - cache.sliding_window

    if seq_len == 1:
        window_len = cache.window_len
        pool = cache.window
        topk_idxs = torch.arange(window_len, device=device, dtype=torch.int32).view(1, 1, -1).expand(batch, 1, -1)
    else:
        pool = cache._window_buf[:, w_start_0 : w_end_0 + seq_len]
        window_len = int(pool.shape[1])
        max_win = min(attn.sliding_window, window_len)
        q_idx = (w_0 + torch.arange(seq_len, device=device, dtype=torch.int32)).view(1, seq_len, 1)
        offsets = torch.arange(max_win - 1, -1, -1, device=device, dtype=torch.int32).view(1, 1, max_win)
        raw_idx = q_idx - offsets
        min_valid = torch.clamp(q_idx + 1 - attn.sliding_window, min=0)
        topk_idxs = raw_idx.masked_fill(raw_idx < min_valid, -1).expand(batch, seq_len, max_win)

    rollback_compress = None
    compress_kv_extra: torch.Tensor | None = None
    if attn.compress_ratio:
        if attn.is_kv_source:
            rollback_compress, decode_plan = _absorb(attn, hidden_states, position, rotary_emb, cache)
            shared.decode_plan = decode_plan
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
                if shared.index_k is None or shared.decode_plan is None:
                    raise RuntimeError(
                        f"Layer {attn.layer_idx} runs an indexer but no index keys have been published; "
                        "every index source must be at or after a kv source"
                    )
                if shared.compress_rope_cos_sin is not None and shared.compress_rope_cos_sin[0].shape[1] == seq_len:
                    index_cos, index_sin = shared.compress_rope_cos_sin
                else:
                    index_cos, index_sin = rotary_emb(position_ids, compressed=True)
                shared.topk_idxs, _ = attn.indexer(
                    hidden_states,
                    q_residual,
                    shared.index_k,
                    shared.decode_plan,
                    shared,
                    index_cos,
                    index_sin,
                    return_scores=False,
                )
            elif shared.topk_idxs is None:
                raise RuntimeError(
                    f"Layer {attn.layer_idx} reuses a top-k selection but none has been published; "
                    "index_source_layer_ids must contain a layer at or before it"
                )
            compress_kv_extra = shared.compress_kv
            selection = torch.where(shared.topk_idxs >= 0, shared.topk_idxs + window_len, -1)
            topk_idxs = torch.cat([topk_idxs, selection], dim=-1)

    def rollback_layer(accepted: int) -> None:
        cache._window_end = w_end_0 + accepted
        cache._window_start = max(w_start_0, cache._window_end - cache.sliding_window)
        if rollback_compress is not None:
            rollback_compress(accepted)

    return pool, compress_kv_extra, topk_idxs, rollback_layer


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
    """Run ``S >= 1`` decode tokens through ``backbone.forward`` with ``decode_cache`` and return rollback closure."""
    batch, seq = inputs_embeds.shape[:2]
    if seq < 1:
        raise ValueError(f"decode_backbone_block requires at least one token, got {seq}")
    position_ids = (
        (position + torch.arange(seq, device=inputs_embeds.device, dtype=torch.long)).unsqueeze(0).expand(batch, seq)
    )
    outputs = backbone(
        inputs_embeds=inputs_embeds,
        position_ids=position_ids,
        ngram_embeds=ngram_embeds,
        image_mask=image_mask,
        decode_cache=cache,
        decode_position=position,
        return_draft_hiddens=return_draft_hiddens,
        return_rollback=True,
    )
    if return_draft_hiddens:
        return outputs["hidden_states"], outputs["finalize_accepted"], outputs["draft_hiddens"]
    return outputs["hidden_states"], outputs["finalize_accepted"]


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
    """Run one decode token through ``backbone.forward`` with ``decode_cache``."""
    seq = inputs_embeds.shape[1]
    if seq != 1:
        raise ValueError(f"decode_backbone_step carries one token, got {seq}")
    position_ids = torch.full((inputs_embeds.shape[0], 1), position, device=inputs_embeds.device, dtype=torch.long)
    outputs = backbone(
        inputs_embeds=inputs_embeds,
        position_ids=position_ids,
        ngram_embeds=ngram_embeds,
        image_mask=image_mask,
        decode_cache=cache,
        decode_position=position,
        return_draft_hiddens=return_draft_hiddens,
        return_rollback=False,
    )
    if return_draft_hiddens:
        return outputs["hidden_states"], outputs["draft_hiddens"]
    return outputs["hidden_states"]


__all__ = [
    "DeepseekV41DecodeCache",
    "decode_backbone_block",
    "decode_backbone_step",
    "update_decode_cache_and_indices",
]
