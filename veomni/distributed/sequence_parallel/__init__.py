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


from .comm import (
    get_context_parallel_group,
    get_context_parallel_rank,
    get_context_parallel_world_size,
    get_data_parallel_group,
    get_data_parallel_rank,
    get_ulysses_sequence_parallel_group,
    get_ulysses_sequence_parallel_rank,
    get_ulysses_sequence_parallel_world_size,
    get_unified_sequence_parallel_group,
    get_unified_sequence_parallel_rank,
    get_unified_sequence_parallel_world_size,
)
from .data import (
    gather_outputs,
    slice_input_tensor,
    slice_input_tensor_scale_grad,
    sp_gather_seqs,
    sp_pad,
    sp_pad_and_slice,
    sp_take_own_seq,
    undo_zigzag_for_batch,
    zigzag_reorder,
    zigzag_undo,
    zigzag_undo_varlen,
)
from .loss import reduce_sequence_parallel_loss
from .ulysses import (
    all_to_all_images,
    gather_heads_scatter_seq,
    gather_seq_scatter_heads,
    roll_with_sequence_parallel,
)
from .utils import pad_tensor, unpad_tensor, vlm_images_a2a_meta


_RING_EXPORTS = []
try:
    from .ring_attention import (
        ring_flash_attn_func,
        zigzag_ring_flash_attn_func,
        zigzag_ring_flash_attn_varlen_func,
    )

    _RING_EXPORTS = [
        "ring_flash_attn_func",
        "zigzag_ring_flash_attn_func",
        "zigzag_ring_flash_attn_varlen_func",
    ]
except Exception:  # pragma: no cover - optional ring backend unavailable on non-CUDA hosts
    pass


__all__ = [
    "get_data_parallel_group",
    "get_data_parallel_rank",
    "get_ulysses_sequence_parallel_world_size",
    "get_ulysses_sequence_parallel_rank",
    "get_ulysses_sequence_parallel_group",
    "get_context_parallel_group",
    "get_context_parallel_rank",
    "get_context_parallel_world_size",
    "get_unified_sequence_parallel_group",
    "get_unified_sequence_parallel_rank",
    "get_unified_sequence_parallel_world_size",
    "slice_input_tensor",
    "slice_input_tensor_scale_grad",
    "sp_gather_seqs",
    "sp_take_own_seq",
    "sp_pad",
    "sp_pad_and_slice",
    "undo_zigzag_for_batch",
    "zigzag_reorder",
    "zigzag_undo",
    "zigzag_undo_varlen",
    "gather_heads_scatter_seq",
    "gather_seq_scatter_heads",
    "all_to_all_images",
    "gather_outputs",
    "vlm_images_a2a_meta",
    "pad_tensor",
    "unpad_tensor",
    "reduce_sequence_parallel_loss",
    *_RING_EXPORTS,
]
