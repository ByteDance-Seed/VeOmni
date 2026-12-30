# Copyright 2026 Huawei Technologies Co., Ltd.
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

# Changes for VeOmni: raw forward/backward pair, stream helpers and loss normalization.
"""Ascend tiled linear cross entropy, using the Cut Cross-Entropy algorithm."""

import torch
import triton
import triton.language as tl

from ......utils.device import create_event, create_stream, get_current_stream, switch_to_specified_stream


# Upper bound on the number of independent buffers in the pipeline.
NSLOT = 3

# Stream creation on Ascend is expensive (can introduce hundreds of ms bubbles per call).
# Cache streams globally; events are lightweight and created on demand.
_STREAMS = {}


def _get_streams(device):
    key = device.index if device.index is not None else -1
    if key not in _STREAMS:
        _STREAMS[key] = (create_stream(device), create_stream(device))
    return _STREAMS[key]


def _tile_ranges(V, vt):
    return [(v0, min(v0 + vt, V)) for v0 in range(0, V, vt)]


def _tile_buffers(hidden, tiles):
    """Map each tile to a contiguous view of one of the rotating buffers."""
    rows = hidden.shape[0]
    # Allocate on the caller stream and retain the storage through its final wait.
    slots = [hidden.new_empty((rows, v1 - v0)) for v0, v1 in tiles[:NSLOT]]
    buffers = [slots[i % NSLOT] for i in range(len(tiles))]
    v0, v1 = tiles[-1]
    width = v1 - v0
    # A column slice of a reused full slot would retain its original row stride.
    if width < buffers[-1].size(1):
        buffers[-1] = buffers[-1].view(-1)[: rows * width].view(rows, width)
    return buffers


@triton.jit
def _fwd_tile_kernel(
    TILE,
    Y,
    M,
    S,
    COR,
    N,
    vt,
    V0,
    stride_tn,
    IGNORE_INDEX: tl.constexpr,
    BR: tl.constexpr,
    BV: tl.constexpr,
):
    """Forward tile kernel: single-pass online softmax + correct-class logit extraction.

    Each program handles a block of BR tokens and BV vocabulary entries.
    """
    # The row stride product can exceed the signed 32-bit address range.
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BR + tl.arange(0, BR)
    rmask = rows < N
    m_in = tl.load(M + rows, mask=rmask, other=-float("inf"))
    s_in = tl.load(S + rows, mask=rmask, other=0.0)
    y = tl.load(Y + rows, mask=rmask, other=IGNORE_INDEX).to(tl.int32)

    mt = tl.full((BR,), -float("inf"), tl.float32)
    st = tl.zeros((BR,), tl.float32)
    cor = tl.zeros((BR,), tl.float32)
    y_loc = y - V0
    # Single-pass online softmax + correct-class logit extraction
    for v0 in range(0, vt, BV):
        offs = v0 + tl.arange(0, BV)
        x = tl.load(
            TILE + rows[:, None] * stride_tn + offs[None, :],
            mask=rmask[:, None] & (offs < vt)[None, :],
            other=-float("inf"),
        ).to(tl.float32)
        nm = tl.maximum(mt, tl.max(x, axis=1))
        st = st * tl.exp(mt - nm) + tl.sum(tl.exp(x - nm[:, None]), axis=1)
        mt = nm
        cor += tl.sum(tl.where(offs[None, :] == y_loc[:, None], x, 0.0), axis=1)

    # Merge (m, s) across tiles
    new_m = tl.maximum(m_in, mt)
    s_new = s_in * tl.exp(m_in - new_m) + st * tl.exp(mt - new_m)
    tl.store(M + rows, new_m, mask=rmask)
    tl.store(S + rows, s_new, mask=rmask)
    valid = (y != IGNORE_INDEX) & (y_loc >= 0) & (y_loc < vt)
    tl.store(COR + rows, tl.load(COR + rows, mask=rmask, other=0.0) + tl.where(valid, cor, 0.0), mask=rmask)


@triton.jit
def _bwd_tile_kernel(
    TILE,
    Y,
    LSE,
    N,
    vt,
    V0,
    stride_tn,
    IGNORE_INDEX: tl.constexpr,
    BR: tl.constexpr,
    BV: tl.constexpr,
):
    """Backward tile kernel: single-pass p=softmax-onehot, write back in-place (bf16).

    Note: on triton-ascend, (vector bool) & (scalar bool) triggers a vector core
    exception. Use 2D where or split where expressions (the valid[:, None] pattern below).
    In-place kernels cannot use triton.autotune -- autotune runs the kernel multiple times,
    and subsequent reads will see already-overwritten gradients.
    """
    # The row stride product can exceed the signed 32-bit address range.
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BR + tl.arange(0, BR)
    rmask = rows < N
    y = tl.load(Y + rows, mask=rmask, other=IGNORE_INDEX).to(tl.int32)
    lse = tl.load(LSE + rows, mask=rmask, other=0.0)
    y_loc = y - V0
    valid = (y != IGNORE_INDEX) & rmask

    for v0 in range(0, vt, BV):
        offs = v0 + tl.arange(0, BV)
        lm = rmask[:, None] & (offs < vt)[None, :]
        x = tl.load(TILE + rows[:, None] * stride_tn + offs[None, :], mask=lm, other=-float("inf")).to(tl.float32)
        p = tl.exp(x - lse[:, None])
        p = tl.where(offs[None, :] == y_loc[:, None], p - 1.0, p)
        p = tl.where(valid[:, None], p, 0.0)
        tl.store(TILE + rows[:, None] * stride_tn + offs[None, :], p.to(TILE.dtype.element_ty), mask=lm)


def forward(hidden_states, head_weight, shift_labels, vt, ignore_index=-100):
    """Return the summed loss and per-row log-sum-exp over BF16 vocabulary tiles."""
    hidden = hidden_states.contiguous()
    weight = head_weight.contiguous()
    labels = shift_labels.contiguous()
    N, D = hidden.shape
    V = weight.shape[0]
    device = hidden.device

    m = torch.full((N,), -float("inf"), dtype=torch.float32, device=device)
    s = torch.zeros(N, dtype=torch.float32, device=device)
    correct = torch.zeros(N, dtype=torch.float32, device=device)

    tiles = _tile_ranges(V, vt)
    T = len(tiles)
    cur = get_current_stream()
    s_cube, s_vec = _get_streams(device)
    ev_start = create_event()

    buffers = _tile_buffers(hidden, tiles)
    ev_mm = [create_event() for _ in range(T)]
    ev_k = [create_event() for _ in range(T)]
    ev_start.record(cur)

    # Critical: the two loops must be interleaved on the host side.
    # wait_event before record is a no-op. If the cube loop finishes first,
    # then the vec loop runs, all slot-reuse waits become no-ops, and matmul
    # will overwrite slots still being read by the kernel (loss wrong, grad correct).
    for i, (v0, v1) in enumerate(tiles):
        # Cube stream: matmul, wait for kernel(i-NSLOT) before reusing the slot
        with switch_to_specified_stream(s_cube):
            if i == 0:
                s_cube.wait_event(ev_start)
            if i >= NSLOT:
                s_cube.wait_event(ev_k[i - NSLOT])
            torch.mm(hidden, weight[v0:v1].t(), out=buffers[i])
            ev_mm[i].record(s_cube)
        # Vector stream: ordered tile kernel execution (online softmax state is sequential)
        with switch_to_specified_stream(s_vec):
            if i == 0:
                s_vec.wait_event(ev_start)
            s_vec.wait_event(ev_mm[i])
            tile = buffers[i]
            _fwd_tile_kernel[(triton.cdiv(N, 32),)](
                tile,
                labels,
                m,
                s,
                correct,
                N,
                v1 - v0,
                v0,
                tile.stride(0),
                IGNORE_INDEX=ignore_index,
                BR=32,
                BV=256,
                num_warps=8,
            )
            ev_k[i].record(s_vec)

    cur.wait_event(ev_k[-1])
    lse = m + torch.log(s)
    valid = labels != ignore_index
    loss = torch.where(valid, lse - correct, torch.zeros_like(lse)).sum()

    return loss, lse


def backward(hidden, weight, labels, lse, vt, ignore_index, *, factor: torch.Tensor, dx_needed: bool, dw_needed: bool):
    """Rebuild vocabulary tiles and compute only the requested hidden and weight gradients."""
    N, D = hidden.shape
    V = weight.shape[0]
    device = hidden.device

    tiles = _tile_ranges(V, vt)
    T = len(tiles)
    cur = get_current_stream()
    s_cube, s_vec = _get_streams(device)
    ev_start = create_event()

    grad_e = torch.zeros(N, D, dtype=torch.float32, device=device) if dx_needed else None
    grad_c = torch.empty(V, D, dtype=weight.dtype, device=device) if dw_needed else None
    buffers = _tile_buffers(hidden, tiles)
    ev_mm = [create_event() for _ in range(T)]
    ev_k = [create_event() for _ in range(T)]
    ev_start.record(cur)
    ev_g = [create_event() for _ in range(T)]

    # Prefetch tile 0's recompute matmul
    with switch_to_specified_stream(s_cube):
        s_cube.wait_event(ev_start)
        v0, v1 = tiles[0]
        torch.mm(hidden, weight[v0:v1].t(), out=buffers[0])
        ev_mm[0].record(s_cube)

    with switch_to_specified_stream(s_vec):
        s_vec.wait_event(ev_start)

    for i, (v0, v1) in enumerate(tiles):
        # Prefetch tile i+1's recompute matmul (wait for the slot's kernel(i+1-NSLOT))
        if i + 1 < T:
            nv0, nv1 = tiles[i + 1]
            with switch_to_specified_stream(s_cube):
                if i + 1 >= NSLOT:
                    # The slot's previous user is tile(i+1-NSLOT)'s dC/dE matmul.
                    # Must wait on ev_g (after kernel), not ev_k.
                    s_cube.wait_event(ev_g[i + 1 - NSLOT])
                torch.mm(hidden, weight[nv0:nv1].t(), out=buffers[i + 1])
                ev_mm[i + 1].record(s_cube)

        # Vector stream: tile kernel writes p in-place into the slot
        with switch_to_specified_stream(s_vec):
            s_vec.wait_event(ev_mm[i])
            tile = buffers[i]
            _bwd_tile_kernel[(triton.cdiv(N, 32),)](
                tile,
                labels,
                lse,
                N,
                v1 - v0,
                v0,
                tile.stride(0),
                IGNORE_INDEX=ignore_index,
                BR=32,
                BV=256,
                num_warps=8,
            )
            ev_k[i].record(s_vec)

        # Record completion after the last requested gradient so the slot can be reused safely.
        with switch_to_specified_stream(s_cube):
            s_cube.wait_event(ev_k[i])
            if grad_c is not None:
                # Tiles write disjoint vocabulary rows directly in the weight dtype.
                torch.mm(tile.t(), hidden, out=grad_c[v0:v1])
            if grad_e is not None:
                torch.addmm(grad_e, tile, weight[v0:v1], out=grad_e)
            ev_g[i].record(s_cube)

    cur.wait_event(ev_g[-1])
    if grad_e is not None:
        # Scale the FP32 accumulator before the only cast to the hidden dtype.
        grad_e = grad_e.mul_(factor).to(hidden.dtype)
    return grad_e, grad_c
