from functools import lru_cache
from itertools import accumulate
from typing import NamedTuple, Optional

import torch


_CUSTOM_OPS = None


def _custom_ops():
    global _CUSTOM_OPS
    if _CUSTOM_OPS is not None:
        return _CUSTOM_OPS
    try:
        import cann_ops_transformer.ops as custom_ops
    except ImportError:
        custom_ops = None
    _CUSTOM_OPS = custom_ops
    return _CUSTOM_OPS


@lru_cache(maxsize=8)
def get_sparse_attn_sharedkv_metadata(
    B,
    S1,
    S2,
    N1,
    D,
    N2,
    K,
    cmp_S2,
    has_cmp,
    cmp_ratio,
    ori_mask_mode,
    cmp_mask_mode,
    ori_win_left,
    ori_win_right,
    layout_q,
    layout_kv,
):
    cmp_residual_k = torch.full((B,), S2 % cmp_ratio, dtype=torch.int32, device="npu") if has_cmp else None

    metadata = _custom_ops().sparse_flash_mla_metadata(
        num_heads_q=N1,
        num_heads_kv=N2,
        head_dim=D,
        cmp_residual_kv=cmp_residual_k,
        ori_topk_length=None,
        cmp_topk_length=None,
        batch_size=B,
        max_seqlen_q=S1,
        max_seqlen_ori_kv=S2,
        max_seqlen_cmp_kv=cmp_S2,
        cmp_topk=K,
        cmp_ratio=cmp_ratio,
        ori_mask_mode=ori_mask_mode,
        cmp_mask_mode=cmp_mask_mode,
        ori_win_left=ori_win_left,
        ori_win_right=ori_win_right,
        layout_q=layout_q,
        layout_kv=layout_kv,
        has_ori_kv=True,
        has_cmp_kv=has_cmp,
    )
    return metadata


@lru_cache(maxsize=8)
def get_sparse_flash_mla_grad_metadata(
    ctx_N1,
    ctx_N2,
    ctx_D,
    ctx_B,
    ctx_S1,
    ctx_S2,
    cmp_S2,
    cmp_topk,
    ctx_has_cmp,
    ctx_cmp_ratio,
    ctx_ori_mask_mode,
    ctx_cmp_mask_mode,
    ctx_ori_win_left,
    ctx_ori_win_right,
    ctx_layout_q,
    ctx_layout_kv,
):
    cmp_residual_kv = (
        torch.full((ctx_B,), ctx_S2 % ctx_cmp_ratio, dtype=torch.int32, device="npu") if ctx_has_cmp else None
    )

    grad_metadata = _custom_ops().sparse_flash_mla_grad_metadata(
        cu_seqlens_q=None,
        cu_seqlens_ori_kv=None,
        cu_seqlens_cmp_kv=None,
        seqused_q=None,
        seqused_ori_kv=None,
        seqused_cmp_kv=None,
        cmp_residual_kv=cmp_residual_kv,
        ori_topk_length=None,
        cmp_topk_length=None,
        num_heads_q=ctx_N1,
        num_heads_kv=ctx_N2,
        head_dim=ctx_D,
        batch_size=ctx_B,
        max_seqlen_q=ctx_S1,
        max_seqlen_ori_kv=ctx_S2,
        max_seqlen_cmp_kv=cmp_S2,
        ori_topk=0,
        cmp_topk=cmp_topk if ctx_has_cmp else 0,
        cmp_ratio=ctx_cmp_ratio,
        ori_mask_mode=ctx_ori_mask_mode,
        cmp_mask_mode=ctx_cmp_mask_mode,
        ori_win_left=ctx_ori_win_left,
        ori_win_right=ctx_ori_win_right,
        layout_q=ctx_layout_q,
        layout_kv=ctx_layout_kv,
        has_ori_kv=True,
        has_cmp_kv=ctx_has_cmp,
    )
    return grad_metadata


class _TndPlan(NamedTuple):
    """The boundaries and mask metadata of one packed TND geometry.

    A packed call states its geometry as Python lengths, so everything here is
    built from the host: no boundary is read back off the device, and the
    metadata op runs once per geometry instead of once per layer.
    """

    cu_seqlens_q: torch.Tensor
    cu_seqlens_ori_kv: torch.Tensor
    cu_seqlens_cmp_kv: torch.Tensor
    cmp_residual_kv: Optional[torch.Tensor]
    metadata: object
    max_seqlen_q: int
    max_seqlen_ori_kv: int
    max_seqlen_cmp_kv: int
    q_lengths: tuple[int, ...]
    kv_lengths: tuple[int, ...]


@lru_cache(maxsize=8)
def get_sparse_flash_mla_tnd_plan(
    q_lengths: tuple[int, ...],
    kv_lengths: tuple[int, ...],
    cmp_ratio: int,
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    cmp_topk: int,
    has_cmp: bool,
    ori_mask_mode: int,
    cmp_mask_mode: int,
    ori_win_left: int,
    ori_win_right: int,
    device: torch.device,
) -> _TndPlan:
    """The TND boundaries, mask metadata and maxima one set of segments implies.

    ``kv_lengths`` are pre-compression, so a segment may be longer than its query
    segment: that prefix is what a context-parallel shard still attends to. Every
    tensor here is built from those host lengths, so even a cache miss reads
    nothing back off the device.
    """
    cu_seqlens_q = torch.tensor([0, *accumulate(q_lengths)], dtype=torch.int32, device=device)
    cu_seqlens_ori_kv = torch.tensor([0, *accumulate(kv_lengths)], dtype=torch.int32, device=device)
    compressed_lengths = [length // cmp_ratio for length in kv_lengths]
    cu_seqlens_cmp_kv = torch.tensor([0, *accumulate(compressed_lengths)], dtype=torch.int32, device=device)
    max_seqlen_cmp_kv = max(compressed_lengths)
    cmp_residual_kv = (
        torch.tensor([length % cmp_ratio for length in kv_lengths], dtype=torch.int32, device=device)
        if has_cmp
        else None
    )
    metadata = _custom_ops().sparse_flash_mla_metadata(
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim=head_dim,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_ori_kv=cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
        cmp_residual_kv=cmp_residual_kv,
        ori_topk_length=None,
        cmp_topk_length=None,
        batch_size=len(q_lengths),
        max_seqlen_q=max(q_lengths),
        max_seqlen_ori_kv=max(kv_lengths),
        max_seqlen_cmp_kv=max_seqlen_cmp_kv,
        cmp_topk=cmp_topk,
        cmp_ratio=cmp_ratio,
        ori_mask_mode=ori_mask_mode,
        cmp_mask_mode=cmp_mask_mode,
        ori_win_left=ori_win_left,
        ori_win_right=ori_win_right,
        layout_q="TND",
        layout_kv="TND",
        has_ori_kv=True,
        has_cmp_kv=has_cmp,
    )
    return _TndPlan(
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_ori_kv=cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
        cmp_residual_kv=cmp_residual_kv,
        metadata=metadata,
        max_seqlen_q=max(q_lengths),
        max_seqlen_ori_kv=max(kv_lengths),
        max_seqlen_cmp_kv=max_seqlen_cmp_kv,
        q_lengths=q_lengths,
        kv_lengths=kv_lengths,
    )


@lru_cache(maxsize=8)
def get_sparse_flash_mla_tnd_grad_metadata(
    q_lengths: tuple[int, ...],
    kv_lengths: tuple[int, ...],
    cmp_ratio: int,
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    cmp_topk: int,
    has_cmp: bool,
    ori_mask_mode: int,
    cmp_mask_mode: int,
    ori_win_left: int,
    ori_win_right: int,
    device: torch.device,
):
    """The gradient metadata of one packed TND geometry.

    It describes the same segments as the forward plan, so it is derived from the
    same host lengths and the two are cached and dropped together: a layer that
    repeats a geometry rebuilds neither on its next backward.
    """
    plan = get_sparse_flash_mla_tnd_plan(
        q_lengths,
        kv_lengths,
        cmp_ratio,
        num_heads_q,
        num_heads_kv,
        head_dim,
        cmp_topk,
        has_cmp,
        ori_mask_mode,
        cmp_mask_mode,
        ori_win_left,
        ori_win_right,
        device,
    )
    return _custom_ops().sparse_flash_mla_grad_metadata(
        cu_seqlens_q=plan.cu_seqlens_q,
        cu_seqlens_ori_kv=plan.cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv=plan.cu_seqlens_cmp_kv,
        cmp_residual_kv=plan.cmp_residual_kv,
        ori_topk_length=None,
        cmp_topk_length=None,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim=head_dim,
        batch_size=len(q_lengths),
        max_seqlen_q=plan.max_seqlen_q,
        max_seqlen_ori_kv=plan.max_seqlen_ori_kv,
        max_seqlen_cmp_kv=plan.max_seqlen_cmp_kv,
        ori_topk=0,
        cmp_topk=cmp_topk,
        cmp_ratio=cmp_ratio,
        ori_mask_mode=ori_mask_mode,
        cmp_mask_mode=cmp_mask_mode,
        ori_win_left=ori_win_left,
        ori_win_right=ori_win_right,
        layout_q="TND",
        layout_kv="TND",
        has_ori_kv=True,
        has_cmp_kv=has_cmp,
    )


class SparseFlashMlaFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        ori_kv: torch.Tensor,
        cmp_kv: torch.Tensor,
        cmp_sparse_indices: torch.Tensor,
        ori_block_table: torch.Tensor,
        cmp_block_table: torch.Tensor,
        cmp_residual_kv: Optional[torch.Tensor],
        plan: Optional[_TndPlan],
        sinks: torch.Tensor,
        softmax_scale: float,
        cmp_ratio: int,
        ori_mask_mode: int,
        cmp_mask_mode: int,
        ori_win_left: int,
        ori_win_right: int,
        layout_q: str,
        layout_kv: str,
    ):
        K = cmp_sparse_indices.shape[-1] if cmp_sparse_indices is not None else 0
        has_cmp = cmp_kv is not None

        if layout_q == "BSND":
            cu_seqlens_q = cu_seqlens_ori_kv = cu_seqlens_cmp_kv = None
            B, S1, N1, D = q.shape
            S2 = ori_kv.shape[1]
            N2 = ori_kv.shape[2]
            max_seqlen_q = S1
            max_seqlen_kv = S2
            max_seqlen_cmp_kv = S2 // cmp_ratio
            metadata = get_sparse_attn_sharedkv_metadata(
                B,
                S1,
                S2,
                N1,
                D,
                N2,
                K,
                max_seqlen_cmp_kv,
                has_cmp,
                cmp_ratio,
                ori_mask_mode,
                cmp_mask_mode,
                ori_win_left,
                ori_win_right,
                layout_q,
                layout_kv,
            )
        else:
            cu_seqlens_q = plan.cu_seqlens_q
            cu_seqlens_ori_kv = plan.cu_seqlens_ori_kv
            cu_seqlens_cmp_kv = plan.cu_seqlens_cmp_kv
            cmp_residual_kv = plan.cmp_residual_kv
            S1, N1, D = q.shape
            S2, N2, _ = ori_kv.shape
            B = len(cu_seqlens_q) - 1
            max_seqlen_q = plan.max_seqlen_q
            max_seqlen_kv = plan.max_seqlen_ori_kv
            max_seqlen_cmp_kv = plan.max_seqlen_cmp_kv
            metadata = plan.metadata

        result, softmax_lse = _custom_ops().sparse_flash_mla(
            q,
            ori_kv=ori_kv,
            cmp_kv=cmp_kv,
            cmp_sparse_indices=cmp_sparse_indices,
            ori_block_table=ori_block_table,
            cmp_block_table=cmp_block_table,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_ori_kv=cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
            cmp_residual_kv=cmp_residual_kv,
            sinks=sinks,
            metadata=metadata,
            softmax_scale=softmax_scale,
            cmp_ratio=cmp_ratio,
            ori_mask_mode=ori_mask_mode,
            cmp_mask_mode=cmp_mask_mode,
            ori_win_left=ori_win_left,
            ori_win_right=ori_win_right,
            layout_q=layout_q,
            layout_kv=layout_kv,
            return_softmax_lse=True,
        )

        ctx.save_for_backward(
            q,
            ori_kv,
            cmp_kv,
            result,
            softmax_lse,
            cmp_sparse_indices,
            cmp_residual_kv,
            sinks,
            cu_seqlens_q,
            cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv,
        )
        ctx.softmax_scale = softmax_scale
        ctx.cmp_ratio = cmp_ratio
        ctx.ori_mask_mode = ori_mask_mode
        ctx.cmp_mask_mode = cmp_mask_mode
        ctx.ori_win_left = ori_win_left
        ctx.ori_win_right = ori_win_right
        ctx.layout_q = layout_q
        ctx.layout_kv = layout_kv
        ctx.has_cmp = has_cmp
        ctx.B, ctx.S1, ctx.S2, ctx.N1, ctx.N2, ctx.D = B, S1, S2, N1, N2, D
        ctx.K = K
        ctx.tnd_plan = plan
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_ori_kv = max_seqlen_kv
        ctx.max_seqlen_cmp_kv = max_seqlen_cmp_kv
        ctx.mark_non_differentiable(softmax_lse)

        return result

    @staticmethod
    def backward(ctx, d_out):
        (
            q,
            ori_kv,
            cmp_kv,
            result,
            softmax_lse,
            cmp_sparse_indices,
            cmp_residual_kv,
            sinks,
            cu_seqlens_q,
            cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv,
        ) = ctx.saved_tensors

        if ctx.layout_q == "BSND":
            cmp_S2 = ctx.S2 // ctx.cmp_ratio
            grad_metadata = get_sparse_flash_mla_grad_metadata(
                ctx.N1,
                ctx.N2,
                ctx.D,
                ctx.B,
                ctx.S1,
                ctx.S2,
                cmp_S2,
                ctx.K,
                ctx.has_cmp,
                ctx.cmp_ratio,
                ctx.ori_mask_mode,
                ctx.cmp_mask_mode,
                ctx.ori_win_left,
                ctx.ori_win_right,
                ctx.layout_q,
                ctx.layout_kv,
            )
        else:
            grad_metadata = get_sparse_flash_mla_tnd_grad_metadata(
                ctx.tnd_plan.q_lengths,
                ctx.tnd_plan.kv_lengths,
                ctx.cmp_ratio,
                ctx.N1,
                ctx.N2,
                ctx.D,
                ctx.K,
                ctx.has_cmp,
                ctx.ori_mask_mode,
                ctx.cmp_mask_mode,
                ctx.ori_win_left,
                ctx.ori_win_right,
                q.device,
            )

        (
            dq,
            dori_kv,
            dcmp_kv,
            dsinks,
            ori_softmax_l1,
            cmp_softmax_l1,
        ) = _custom_ops().sparse_flash_mla_grad(
            q,
            d_out.contiguous(),
            result,
            softmax_lse,
            ori_kv=ori_kv,
            cmp_kv=cmp_kv,
            ori_sparse_indices=None,
            cmp_sparse_indices=cmp_sparse_indices,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_ori_kv=cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
            seqused_q=None,
            seqused_ori_kv=None,
            seqused_cmp_kv=None,
            cmp_residual_kv=cmp_residual_kv,
            ori_topk_length=None,
            cmp_topk_length=None,
            sinks=sinks,
            metadata=grad_metadata,
            softmax_scale=ctx.softmax_scale,
            cmp_ratio=ctx.cmp_ratio,
            ori_mask_mode=ctx.ori_mask_mode,
            cmp_mask_mode=ctx.cmp_mask_mode,
            ori_win_left=ctx.ori_win_left,
            ori_win_right=ctx.ori_win_right,
            layout_q=ctx.layout_q,
            layout_kv=ctx.layout_kv,
        )

        # ori/cmp_softmax_l1 are the attn_softmax_out for the kl_div side loss; export them via
        # an external channel (kl is computed outside this Function, not returned through autograd).

        return (
            dq,  # q
            dori_kv,  # ori_kv
            dcmp_kv if ctx.has_cmp else None,  # cmp_kv
            None,  # cmp_sparse_indices
            None,  # ori_block_table
            None,  # cmp_block_table
            None,  # cmp_residual_kv
            None,  # plan
            dsinks,  # sinks
            None,  # softmax_scale
            None,  # cmp_ratio
            None,  # ori_mask_mode
            None,  # cmp_mask_mode
            None,  # ori_win_left
            None,  # ori_win_right
            None,  # layout_q
            None,  # layout_kv
        )


def npu_sparse_flash_mla(
    q: torch.Tensor,
    ori_kv: torch.Tensor,
    cmp_kv: Optional[torch.Tensor],
    cmp_sparse_indices: Optional[torch.Tensor],
    *,
    softmax_scale: Optional[float] = None,
    cmp_ratio: int = 4,
    ori_mask_mode: int = 4,
    cmp_mask_mode: int = 3,
    ori_win_left: int = 127,
    ori_win_right: int = 0,
    sinks: Optional[torch.Tensor] = None,
    cmp_residual_kv: Optional[torch.Tensor] = None,
    packed_sequence_slices=None,
    packed_kv_lengths: Optional[tuple[int, ...]] = None,
) -> torch.Tensor:
    """Sparse shared-KV attention with BSND and packed TND dispatch.

    ``packed_kv_lengths`` optionally states each packed segment's KV extent as the
    Python lengths the adapter already knows. Left out, a packed call keeps the
    original contract where every segment's KV is exactly its query segment.
    Given, TND serves a query segment that is a suffix of a longer KV segment,
    which is the prefix a context-parallel shard still attends to. Because the
    extents stay on the host, the boundaries, the mask metadata and the
    per-segment pre-compression remainders are built once per geometry by
    ``get_sparse_flash_mla_tnd_plan`` instead of once per layer. On the TND
    layout that remainder is derived per segment from those lengths, so
    ``cmp_residual_kv`` applies to the BSND layout only.

    Only a packed call (more than one segment) can carry per-segment KV extents.
    A single-segment call runs the BSND layout, which expresses the same prefix by
    passing the longer KV buffer, so handing it ``packed_kv_lengths`` is refused
    instead of silently ignored.
    """
    if cmp_ratio == 0:
        cmp_ratio = 1
    batch, seq_len, _, head_dim = q.shape
    if softmax_scale is None:
        softmax_scale = head_dim**-0.5
    has_cmp = cmp_kv is not None

    if cmp_sparse_indices is not None and cmp_ratio != 4:
        raise ValueError(f"cmp_sparse_indices are supported only when cmp_ratio=4; got cmp_ratio={cmp_ratio}")
    if has_cmp and cmp_ratio == 4 and cmp_sparse_indices is not None:
        index_topk = cmp_sparse_indices.shape[-1]
        if index_topk > 1024:
            raise ValueError(f"index_topk={index_topk} exceeds sfmla K limit (1024)")
        padded_topk = 512 if index_topk <= 512 else 1024
        indices = cmp_sparse_indices.to(torch.int32)
        if index_topk < padded_topk:
            indices = torch.cat(
                (indices, indices.new_full((*indices.shape[:-1], padded_topk - index_topk), -1)), dim=-1
            )
    else:
        indices = None
    use_tnd = packed_sequence_slices is not None and len(packed_sequence_slices) > 1
    if packed_kv_lengths is not None and not use_tnd:
        segments = 0 if packed_sequence_slices is None else len(packed_sequence_slices)
        raise ValueError(
            "packed_kv_lengths describes per-segment KV extents, so it needs a packed TND call with "
            f"more than one segment; got {segments} segment(s). A single segment runs the BSND layout, "
            "which states its prefix by passing the longer KV buffer."
        )
    if _custom_ops() is None:
        raise ImportError("cann_ops_transformer is required for NPU sparse FlashMLA.")

    if use_tnd:
        if batch != 1:
            raise ValueError(f"Packed TND sparse FlashMLA expects batch size 1, got {batch}")
        # These checks are host arithmetic over the Python lengths, so they stay per
        # call and cost no device read; only the tensors and the metadata they derive
        # are cached, per geometry.
        q_lengths = tuple(end - start for start, end in packed_sequence_slices)
        if any(length <= 0 for length in q_lengths):
            raise ValueError(f"Packed sequence slices must each cover at least one query row; got {q_lengths}")
        if sum(q_lengths) != seq_len:
            raise ValueError("Packed sequence slices must span the complete attention sequence")
        kv_lengths = q_lengths if packed_kv_lengths is None else tuple(packed_kv_lengths)
        if len(kv_lengths) != len(q_lengths):
            raise ValueError(
                "packed_kv_lengths must hold one extent per packed sequence slice; "
                f"got {len(kv_lengths)} over {len(q_lengths)} slices"
            )
        if sum(kv_lengths) != ori_kv.shape[1]:
            raise ValueError(
                f"Packed KV extents must span the complete KV buffer; got {sum(kv_lengths)} rows over "
                f"{ori_kv.shape[1]}"
            )
        if any(kv < q_length for kv, q_length in zip(kv_lengths, q_lengths)):
            raise ValueError("Each packed KV segment must cover its query segment")
        if has_cmp and sum(length // cmp_ratio for length in kv_lengths) != cmp_kv.shape[1]:
            raise ValueError("Packed compressed boundaries do not match compressed KV length")
        plan = get_sparse_flash_mla_tnd_plan(
            q_lengths,
            kv_lengths,
            cmp_ratio,
            q.shape[2],
            ori_kv.shape[2],
            head_dim,
            0 if indices is None else indices.shape[-1],
            has_cmp,
            ori_mask_mode,
            cmp_mask_mode,
            ori_win_left,
            ori_win_right,
            q.device,
        )
        q_in = q[0].contiguous()
        ori_kv_in = ori_kv[0].contiguous()
        cmp_kv_in = cmp_kv[0].contiguous() if has_cmp else None
        indices_in = indices[0].unsqueeze(1).contiguous() if indices is not None else None
        layout = "TND"
    else:
        plan = None
        if cmp_residual_kv is None and has_cmp:
            # The compressed table is aligned to the KV extent, so the remainder comes
            # from that extent and not from the query length: the mask metadata derives
            # its own residual the same way, and a prefix buffer longer than the queries
            # would otherwise leave the two disagreeing.
            cmp_residual_kv = torch.full((batch,), ori_kv.shape[1] % cmp_ratio, dtype=torch.int32, device=q.device)
        q_in = q
        ori_kv_in = ori_kv
        cmp_kv_in = cmp_kv
        indices_in = indices.unsqueeze(2).contiguous() if indices is not None else None
        layout = "BSND"

    output = SparseFlashMlaFunction.apply(
        q_in,
        ori_kv_in,
        cmp_kv_in,
        indices_in,
        None,
        None,
        cmp_residual_kv,
        plan,
        sinks,
        softmax_scale,
        cmp_ratio,
        ori_mask_mode,
        cmp_mask_mode,
        ori_win_left,
        ori_win_right,
        layout,
        layout,
    )
    return output.unsqueeze(0) if use_tnd else output


_LN2 = 0.6931471805599453


def _left_pack_explicit_topk(topk_idxs: torch.Tensor, kv_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pack valid ``topk_idxs`` entries without host synchronization.

    CANN ``sparse_flash_mla`` with ``ori_mask_mode=0`` reads ``ori_sparse_indices[..., :ori_topk_length]``
    directly without bounds-checking ``-1`` sentinels inside the active prefix.
    """
    batch, seq_len, width = topk_idxs.shape
    valid = (topk_idxs >= 0) & (topk_idxs < kv_len)
    ori_topk_length = valid.sum(dim=-1, dtype=torch.int32).unsqueeze(-1).contiguous()
    pos = valid.to(torch.int64).cumsum(dim=-1) - 1
    dst_pos = torch.where(valid, pos, width)
    scratch = topk_idxs.new_zeros((batch, seq_len, width + 1), dtype=torch.int32)
    scratch.scatter_(-1, dst_pos, topk_idxs.to(torch.int32))
    packed = scratch[:, :, :width].unsqueeze(2).contiguous()
    return packed, ori_topk_length


class _ExplicitTopkSparseFlashMlaFn(torch.autograd.Function):
    """Autograd bridge for CANN ``sparse_flash_mla`` over explicit ``ori_sparse_indices``."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        ori_kv: torch.Tensor,
        ori_sparse_indices: torch.Tensor,
        ori_topk_length: torch.Tensor,
        sinks: torch.Tensor,
        softmax_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run CANN ``sparse_flash_mla`` with explicit left-packed ``ori_sparse_indices``."""
        ops = _custom_ops()
        batch, seq_len, num_heads_q, head_dim = q.shape
        kv_len = ori_kv.shape[1]
        num_heads_kv = ori_kv.shape[2]
        ori_topk = ori_sparse_indices.shape[-1]

        metadata = ops.sparse_flash_mla_metadata(
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            ori_topk_length=ori_topk_length,
            batch_size=batch,
            max_seqlen_q=seq_len,
            max_seqlen_ori_kv=kv_len,
            max_seqlen_cmp_kv=0,
            ori_topk=ori_topk,
            cmp_topk=0,
            cmp_ratio=1,
            ori_mask_mode=0,
            cmp_mask_mode=0,
            ori_win_left=-1,
            ori_win_right=-1,
            layout_q="BSND",
            layout_kv="BSND",
            has_ori_kv=True,
            has_cmp_kv=False,
        )
        out, softmax_lse = ops.sparse_flash_mla(
            q,
            ori_kv=ori_kv,
            ori_sparse_indices=ori_sparse_indices,
            ori_topk_length=ori_topk_length,
            sinks=sinks,
            metadata=metadata,
            softmax_scale=softmax_scale,
            cmp_ratio=1,
            ori_mask_mode=0,
            cmp_mask_mode=0,
            ori_win_left=-1,
            ori_win_right=-1,
            layout_q="BSND",
            layout_kv="BSND",
            return_softmax_lse=True,
        )
        ctx.save_for_backward(q, out, softmax_lse, ori_kv, ori_sparse_indices, ori_topk_length, sinks)
        ctx.softmax_scale = softmax_scale
        ctx.ori_topk = ori_topk
        # Base-2 LSE non-differentiable (matches ``dense_sparse_attn`` contract for indexer KL loss).
        lse_base2 = (softmax_lse.squeeze(1) / _LN2).detach()
        ctx.mark_non_differentiable(lse_base2)
        return out, lse_base2

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, grad_lse: torch.Tensor):
        """Compute ``(dq, dori_kv, dsinks)`` via CANN ``sparse_flash_mla_grad``."""
        del grad_lse
        ops = _custom_ops()
        q, out, softmax_lse, ori_kv, ori_sparse_indices, ori_topk_length, sinks = ctx.saved_tensors
        batch, seq_len, num_heads_q, head_dim = q.shape
        kv_len = ori_kv.shape[1]
        num_heads_kv = ori_kv.shape[2]

        grad_metadata = ops.sparse_flash_mla_grad_metadata(
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            ori_topk_length=ori_topk_length,
            batch_size=batch,
            max_seqlen_q=seq_len,
            max_seqlen_ori_kv=kv_len,
            max_seqlen_cmp_kv=0,
            ori_topk=ctx.ori_topk,
            cmp_topk=0,
            cmp_ratio=1,
            ori_mask_mode=0,
            cmp_mask_mode=0,
            ori_win_left=-1,
            ori_win_right=-1,
            layout_q="BSND",
            layout_kv="BSND",
            has_ori_kv=True,
            has_cmp_kv=False,
        )
        dq, dori_kv, _dcmp_kv, dsinks, _ori_l1, _cmp_l1 = ops.sparse_flash_mla_grad(
            q,
            _standard_layout(grad_out),
            out,
            softmax_lse,
            ori_kv=ori_kv,
            ori_sparse_indices=ori_sparse_indices,
            ori_topk_length=ori_topk_length,
            sinks=sinks,
            metadata=grad_metadata,
            softmax_scale=ctx.softmax_scale,
            cmp_ratio=1,
            ori_mask_mode=0,
            cmp_mask_mode=0,
            ori_win_left=-1,
            ori_win_right=-1,
            layout_q="BSND",
            layout_kv="BSND",
        )
        return dq, dori_kv, None, None, dsinks, None


def _standard_layout(x: torch.Tensor) -> torch.Tensor:
    """Return ``x`` with canonical row-major strides and a zero storage offset.

    ``contiguous()`` is a no-op on narrowed size-1 batch slices (e.g. CP-gathered
    KV windows ``kv[:, win_start:shard.end]`` with ``B=1``): PyTorch ignores
    strides of size-1 dimensions, leaving the parent buffer's leading stride and
    storage offset intact. CANN ``aclnnSparseFlashMla`` checks strides numerically
    and rejects such views with EZ0037.
    """
    expected_stride = 1
    for size, actual in zip(reversed(x.shape), reversed(x.stride())):
        if actual != expected_stride:
            break
        expected_stride *= size
    else:
        if x.storage_offset() == 0:
            return x
    return x.clone(memory_format=torch.contiguous_format)


def npu_sparse_flash_mla_explicit_topk(
    q: torch.Tensor,
    kv: torch.Tensor,
    topk_idxs: torch.Tensor,
    sinks: torch.Tensor,
    *,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run CANN ``sparse_flash_mla`` over explicit ``topk_idxs[B, S, K]`` into ``kv[B, S_kv, D]``."""
    if _custom_ops() is None:
        raise ImportError("cann_ops_transformer is required for NPU sparse FlashMLA.")
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5

    orig_dtype = q.dtype
    q_in = _standard_layout(q.to(torch.bfloat16))
    ori_kv_in = _standard_layout(kv.to(torch.bfloat16).unsqueeze(2))
    packed_indices, ori_topk_length = _left_pack_explicit_topk(topk_idxs, kv.shape[1])
    sinks_in = _standard_layout(sinks.to(torch.float32))

    out, lse_base2 = _ExplicitTopkSparseFlashMlaFn.apply(
        q_in,
        ori_kv_in,
        packed_indices,
        ori_topk_length,
        sinks_in,
        float(softmax_scale),
    )
    out = out.to(orig_dtype)
    if return_lse:
        return out, lse_base2
    return out
