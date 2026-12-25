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

"""standard chunk_gated_delta_rule eager math (HF torch path)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ...optional import optional_tensor


def _l2norm(x: Tensor, dim: int = -1, eps: float = 1e-6) -> Tensor:
    """Match the FLA / HF ``l2norm`` used inside the chunk kernel."""
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def wrapper(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    initial_state: Tensor | None = None,
    cu_seqlens: Tensor | None = None,
    *,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    chunk_size: int = 64,
    cu_seqlens_list: list[int] | None = None,
    chunk_indices: object = None,
    chunk_indices_list: object = None,
    scale: float | None = None,
) -> tuple[Tensor, Tensor | None]:
    """HF ``torch_chunk_gated_delta_rule``. Empty or omitted *initial_state* is unused.

    Layout is FLA ``[B, T, H, D]``. Nonempty *cu_seqlens* is unsupported.
    NPU-only varlen tables are accepted and ignored.
    """
    del cu_seqlens_list, chunk_indices, chunk_indices_list
    if optional_tensor(cu_seqlens) is not None:
        raise ValueError("chunk_gated_delta_rule eager does not support cu_seqlens")

    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1, eps=1e-6)
        key = _l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = (
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    )

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    if scale is None:
        scale = query.shape[-1] ** -0.5
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = (
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    )
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    seed_state = optional_tensor(initial_state)
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if seed_state is None
        else seed_state.to(value)
    )
    # Unbind once to avoid a full-sequence gradient scatter for each chunk during backward.
    outputs = []
    for q_i, k_i, v_i, decayed_k, g_i, decay in zip(
        query.unbind(2),
        key.unbind(2),
        value.unbind(2),
        k_cumdecay.unbind(2),
        g.unbind(2),
        decay_mask.unbind(2),
        strict=True,
    ):
        attn = q_i @ k_i.transpose(-1, -2) * decay
        v_new = v_i - decayed_k @ last_recurrent_state
        attn_inter = (q_i * g_i[..., None].exp()) @ last_recurrent_state
        outputs.append(attn_inter + attn @ v_new)
        last_recurrent_state = (
            last_recurrent_state * g_i[..., -1, None, None].exp()
            + (k_i * (g_i[..., -1:] - g_i).exp()[..., None]).transpose(-1, -2) @ v_new
        )
    core_attn_out = torch.stack(outputs, dim=2) if outputs else torch.zeros_like(value)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state
