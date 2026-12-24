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

"""DSA adapter contracts, eager/reference parity, and fused-backend parity."""

from __future__ import annotations

import importlib
import importlib.util
import math
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers.models.deepseek_v4.modeling_deepseek_v4 import eager_attention_forward

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.ops.tol import (
    ATTN_ATOL,
    ATTN_BF16_GRAD_ATOL,
    ATTN_GRAD_RTOL,
    ATTN_RTOL,
    EAGER_ATOL,
    EAGER_GRAD_ATOL,
    EAGER_GRAD_RTOL,
    EAGER_RTOL,
)
from tests.ops.utils import (
    assert_gradient_direction_and_scale,
    cosine_similarity,
    is_nvidia_cuda_available,
    make_grad_leaves,
)
from veomni.ops import resolve_op
from veomni.ops.kernels.dsa.attention.deepseek_v4 import tilelang as deepseek_v4_fused_attention
from veomni.ops.kernels.dsa.attention.glm import flashmla_cudnn as glm_fused_attention
from veomni.ops.kernels.dsa.indexer.deepseek_v4 import tilelang as deepseek_v4_fused_indexer
from veomni.ops.kernels.dsa.indexer.glm import cudnn as glm_fused_indexer
from veomni.ops.kernels.dsa.mask import (
    CUSTOM,
    STANDARD_CAUSAL,
    copy_dsa_mask_provenance,
    create_standard_causal_mask,
    dsa_mask_provenance,
    is_standard_causal_mask,
    mark_custom_dsa_mask,
    mark_standard_causal_mask,
    translate_fused_dsa_mask,
)
from veomni.ops.kernels.dsa.sparse_indices import CompressedCandidates
from veomni.ops.kernels.dsa.topk import mask_unselectable_topk_indices
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_MLU_AVAILABLE, IS_NPU_AVAILABLE
from veomni.utils.import_utils import is_flash_mla_mlu_available


# Installed Transformers implementations provide the DeepSeek-V4 and GLM eager references.

_TILELANG_AVAILABLE = is_nvidia_cuda_available(min_cc=90) and importlib.util.find_spec("tilelang") is not None
_GLM_FUSED_HARDWARE_AVAILABLE = is_nvidia_cuda_available(min_cc=90)


def _require_glm_fused_dependencies() -> None:
    """Skip real GLM fused tests unless both vendor runtimes can be loaded."""
    for package in ("cudnn", "flash_mla"):
        try:
            importlib.import_module(package)
        except Exception as exc:
            pytest.skip(f"GLM fused DSA requires {package}: {exc}")


class _HFAttentionModule(nn.Module):
    """HF ``eager_attention_forward`` needs ``sinks`` and ``num_key_value_groups``."""

    def __init__(self, sinks: Tensor, num_key_value_groups: int) -> None:
        super().__init__()
        self.sinks = sinks
        self.num_key_value_groups = num_key_value_groups


def _dsv4_attention_over(op, q: Tensor, kv: Tensor, sink: Tensor, indices: Tensor, **kwargs):
    """Call a DeepSeek-V4 attention row with ``indices`` as its whole candidate list.

    An empty full-resolution buffer leaves no sliding window, so every slot is an
    explicit compressed selection that addresses ``kv`` directly.
    """
    position_ids = torch.zeros(indices.shape[:2], dtype=torch.long, device=indices.device)
    return op(
        q,
        kv[:, :0],
        kv,
        sink,
        position_ids,
        sliding_window=1,
        compress_ratio=1,
        candidates=CompressedCandidates(topk_indices=indices),
        **kwargs,
    )


def _official_topk_additive_mask(topk_idxs: Tensor, kv_len: int, dtype: torch.dtype) -> Tensor:
    """Official HF additive mask: 0 at selected keys, ``finfo.min`` elsewhere.

    ``-1`` is not a selected key. Write selected positions directly so a
    sentinel cannot overwrite key 0 the way ``scatter_(safe, valid)`` does.
    """
    batch, q_len, _ = topk_idxs.shape
    min_value = torch.finfo(dtype).min
    mask = torch.full((batch, 1, q_len, kv_len), min_value, dtype=dtype, device=topk_idxs.device)
    valid = (topk_idxs >= 0) & (topk_idxs < kv_len)
    if valid.any():
        batch_i, query_i, slot_i = valid.nonzero(as_tuple=True)
        mask[batch_i, 0, query_i, topk_idxs[batch_i, query_i, slot_i].long()] = 0
    return mask


def _hf_dsv4_indexer_scores(
    q_bshd: Tensor,
    compressed_kv: Tensor,
    weights: Tensor,
    compress_ratio: int,
    topk: int,
) -> tuple[Tensor, Tensor]:
    """Oracle from the installed ``DeepseekV4Indexer.forward`` implementation."""
    scores = torch.matmul(q_bshd.float(), compressed_kv.transpose(-1, -2).float().unsqueeze(1))
    scores = F.relu(scores) * (q_bshd.shape[-1] ** -0.5)
    index_scores = (scores * weights.float().unsqueeze(-1)).sum(dim=2)
    batch, seq_len, _ = index_scores.shape
    compressed_len = compressed_kv.shape[1]
    position_ids = torch.arange(seq_len, device=q_bshd.device).unsqueeze(0).expand(batch, -1)
    causal_threshold = (position_ids + 1) // compress_ratio
    if compressed_len > 0:
        entry_indices = torch.arange(compressed_len, device=index_scores.device)
        future_mask = entry_indices.view(1, 1, -1) >= causal_threshold.unsqueeze(-1)
        index_scores = index_scores.masked_fill(future_mask, float("-inf"))
        top_k = min(topk, compressed_len)
        top_k_indices = index_scores.topk(top_k, dim=-1).indices
        invalid = top_k_indices >= causal_threshold.unsqueeze(-1)
        top_k_indices = torch.where(invalid, torch.full_like(top_k_indices, -1), top_k_indices)
        return index_scores, top_k_indices
    top_k_indices = index_scores.topk(min(topk, compressed_len), dim=-1).indices
    return index_scores, top_k_indices


def _hf_glm_indexer_indices(
    q: Tensor,
    k: Tensor,
    w: Tensor,
    top_k: int,
    sm_scale: float,
    position_ids: Tensor,
) -> Tensor:
    """Oracle from ``GlmMoeDsaIndexer.forward`` (transformers glm_moe_dsa)."""
    scores = torch.einsum("bshd,btd->bsht", q.float(), k.float()) * sm_scale
    scores = F.relu(scores)
    index_scores = torch.einsum("bsht,bsh->bst", scores, w.float())
    future = torch.arange(k.shape[1], device=k.device).view(1, 1, -1) > position_ids.unsqueeze(-1)
    index_scores = index_scores.masked_fill(future, float("-inf"))
    topk_out = index_scores.topk(min(top_k, index_scores.shape[-1]), dim=-1)
    return mask_unselectable_topk_indices(topk_out.values, topk_out.indices).to(torch.int32)


def _additive_causal(batch: int, seq_len: int) -> Tensor:
    blocked = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    mask = torch.zeros(batch, 1, seq_len, seq_len)
    return mask.masked_fill(blocked, float("-inf"))


def test_translate_fused_dsa_mask_drops_standard_causal_and_rejects_padding():
    seq_len = 8
    causal = _additive_causal(1, seq_len)
    assert is_standard_causal_mask(None, q_len=seq_len, kv_len=seq_len)
    assert is_standard_causal_mask(causal, q_len=seq_len, kv_len=seq_len)
    assert translate_fused_dsa_mask(causal, q_len=seq_len, kv_len=seq_len, fused=True, what="x") is None
    assert translate_fused_dsa_mask(causal, q_len=seq_len, kv_len=seq_len, fused=False, what="x") is causal

    padded = causal.clone()
    padded[..., :, -1] = float("-inf")
    assert not is_standard_causal_mask(padded, q_len=seq_len, kv_len=seq_len)
    with pytest.raises(ValueError, match="eager implementation"):
        translate_fused_dsa_mask(padded, q_len=seq_len, kv_len=seq_len, fused=True, what="x")
    assert translate_fused_dsa_mask(padded, q_len=seq_len, kv_len=seq_len, fused=False, what="x") is padded


def test_translate_fused_dsa_mask_rejects_custom_head_and_additive_bias():
    """Fused rows must not drop a custom head or a nonzero allowed-region bias."""
    seq_len = 8
    causal = _additive_causal(1, seq_len)
    assert is_standard_causal_mask(causal[:, 0], q_len=seq_len, kv_len=seq_len)
    twin_heads = causal.expand(1, 2, seq_len, seq_len).contiguous()
    assert not is_standard_causal_mask(twin_heads, q_len=seq_len, kv_len=seq_len)
    custom_head = causal.expand(1, 2, seq_len, seq_len).clone()
    custom_head[:, 1, 0, -1] = 0
    assert not is_standard_causal_mask(custom_head, q_len=seq_len, kv_len=seq_len)
    with pytest.raises(ValueError, match="eager implementation"):
        translate_fused_dsa_mask(custom_head, q_len=seq_len, kv_len=seq_len, fused=True, what="x")
    assert translate_fused_dsa_mask(custom_head, q_len=seq_len, kv_len=seq_len, fused=False, what="x") is custom_head

    biased = causal.clone()
    biased[..., 1, 0] = 0.5
    assert not is_standard_causal_mask(biased, q_len=seq_len, kv_len=seq_len)
    with pytest.raises(ValueError, match="eager implementation"):
        translate_fused_dsa_mask(biased, q_len=seq_len, kv_len=seq_len, fused=True, what="x")
    assert translate_fused_dsa_mask(biased, q_len=seq_len, kv_len=seq_len, fused=False, what="x") is biased

    bool_allowed = torch.tril(torch.ones(1, 1, seq_len, seq_len, dtype=torch.bool))
    bool_blocked = ~bool_allowed
    assert is_standard_causal_mask(bool_allowed, q_len=seq_len, kv_len=seq_len)
    assert is_standard_causal_mask(bool_blocked, q_len=seq_len, kv_len=seq_len)
    assert translate_fused_dsa_mask(bool_allowed, q_len=seq_len, kv_len=seq_len, fused=True, what="x") is None

    finite_neg = torch.tensor([[[[0.0, -0.1], [0.0, 0.0]]]])
    assert not is_standard_causal_mask(finite_neg, q_len=2, kv_len=2)
    with pytest.raises(ValueError, match="eager implementation"):
        translate_fused_dsa_mask(finite_neg, q_len=2, kv_len=2, fused=True, what="x")
    assert translate_fused_dsa_mask(finite_neg, q_len=2, kv_len=2, fused=False, what="x") is finite_neg

    finfo_causal = torch.zeros(1, 1, 2, 2)
    finfo_causal[..., 0, 1] = torch.finfo(finfo_causal.dtype).min
    assert is_standard_causal_mask(finfo_causal, q_len=2, kv_len=2)
    assert translate_fused_dsa_mask(finfo_causal, q_len=2, kv_len=2, fused=True, what="x") is None


def test_create_standard_causal_mask_marks_only_when_attention_mask_is_none():
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig

    seq_len = 8
    config = GlmMoeDsaConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        attn_implementation="eager",
    )
    embeds = torch.randn(1, seq_len, config.hidden_size)
    position_ids = torch.arange(seq_len).unsqueeze(0)
    unmarked_padding = torch.ones(1, seq_len, dtype=torch.long)
    unmarked_padding[:, -2:] = 0
    marked = create_standard_causal_mask(
        config=config,
        inputs_embeds=embeds,
        attention_mask=None,
        past_key_values=None,
        position_ids=position_ids,
    )
    padded = create_standard_causal_mask(
        config=config,
        inputs_embeds=embeds,
        attention_mask=unmarked_padding,
        past_key_values=None,
        position_ids=position_ids,
    )
    assert marked is not None
    assert dsa_mask_provenance(marked) == STANDARD_CAUSAL
    assert padded is not None
    assert dsa_mask_provenance(padded) is None
    assert translate_fused_dsa_mask(marked, q_len=seq_len, kv_len=seq_len, fused=True, what="x") is None
    with pytest.raises(ValueError, match="eager implementation"):
        translate_fused_dsa_mask(padded, q_len=seq_len, kv_len=seq_len, fused=True, what="x")


def _overlay_false(batch_idx, head_idx, q_idx, kv_idx):
    """HF overlay that returns a 0-d bool tensor on the query device."""
    del batch_idx, head_idx
    index = q_idx if torch.is_tensor(q_idx) else kv_idx
    if torch.is_tensor(index):
        return index.new_zeros((), dtype=torch.bool)
    return torch.zeros((), dtype=torch.bool)


def test_create_standard_causal_mask_marks_packed_and_overlay_as_custom(monkeypatch):
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig

    from veomni.ops.kernels.dsa import mask as mask_mod

    def unexpected_scan(*args, **kwargs):
        pytest.fail("packed or overlay DSA masks must not scan tensor values")

    monkeypatch.setattr(mask_mod, "is_standard_causal_mask", unexpected_scan)
    seq_len = 4
    config = GlmMoeDsaConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        attn_implementation="eager",
    )
    embeds = torch.randn(1, seq_len, config.hidden_size)
    position_ids = torch.tensor([[0, 1, 0, 1]])
    packed = create_standard_causal_mask(
        config=config,
        inputs_embeds=embeds,
        attention_mask=None,
        past_key_values=None,
        position_ids=position_ids,
    )
    gapped = create_standard_causal_mask(
        config=config,
        inputs_embeds=embeds,
        attention_mask=None,
        past_key_values=None,
        position_ids=torch.tensor([[0, 1, 4, 5]]),
    )
    overlay = create_standard_causal_mask(
        config=config,
        inputs_embeds=embeds,
        attention_mask=None,
        past_key_values=None,
        position_ids=torch.arange(seq_len).unsqueeze(0),
        or_mask_function=_overlay_false,
    )
    positional_overlay = create_standard_causal_mask(
        config,
        embeds,
        None,
        None,
        torch.arange(seq_len).unsqueeze(0),
        _overlay_false,
    )
    bidirectional_config = GlmMoeDsaConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        attn_implementation="eager",
    )
    bidirectional_config.is_causal = False
    bidirectional = create_standard_causal_mask(
        config=bidirectional_config,
        inputs_embeds=embeds,
        attention_mask=None,
        past_key_values=None,
        position_ids=torch.arange(seq_len).unsqueeze(0),
    )
    assert packed is not None and dsa_mask_provenance(packed) == CUSTOM
    assert gapped is not None and dsa_mask_provenance(gapped) == CUSTOM
    assert overlay is not None and dsa_mask_provenance(overlay) == CUSTOM
    assert positional_overlay is not None and dsa_mask_provenance(positional_overlay) == CUSTOM
    assert bidirectional is not None and dsa_mask_provenance(bidirectional) == CUSTOM
    with pytest.raises(ValueError, match="eager implementation"):
        translate_fused_dsa_mask(packed, q_len=seq_len, kv_len=seq_len, fused=True, what="x")
    with pytest.raises(ValueError, match="eager implementation"):
        translate_fused_dsa_mask(gapped, q_len=seq_len, kv_len=seq_len, fused=True, what="x")
    with pytest.raises(ValueError, match="eager implementation"):
        translate_fused_dsa_mask(overlay, q_len=seq_len, kv_len=seq_len, fused=True, what="x")
    with pytest.raises(ValueError, match="eager implementation"):
        translate_fused_dsa_mask(positional_overlay, q_len=seq_len, kv_len=seq_len, fused=True, what="x")
    with pytest.raises(ValueError, match="eager implementation"):
        translate_fused_dsa_mask(bidirectional, q_len=seq_len, kv_len=seq_len, fused=True, what="x")


def test_copy_dsa_mask_provenance_survives_head_slice(monkeypatch):
    from veomni.ops.kernels.dsa import mask as mask_mod

    def unexpected_scan(*args, **kwargs):
        pytest.fail("sliced marked DSA masks must not scan tensor values")

    monkeypatch.setattr(mask_mod, "is_standard_causal_mask", unexpected_scan)
    marked = mark_standard_causal_mask(torch.full((1, 1, 4, 4), 7.0))
    sliced = copy_dsa_mask_provenance(marked, marked[:, 0, :, :])
    assert dsa_mask_provenance(marked[:, 0, :, :]) is None
    assert translate_fused_dsa_mask(sliced, q_len=4, kv_len=4, fused=True, what="x") is None


def test_translate_fused_dsa_mask_honors_provenance_without_scanning(monkeypatch):
    """Marked masks must not scan GPU values. Unmarked masks still fall back."""
    from veomni.ops.kernels.dsa import mask as mask_mod

    def unexpected_scan(*args, **kwargs):
        pytest.fail("marked DSA masks must not scan tensor values")

    monkeypatch.setattr(mask_mod, "is_standard_causal_mask", unexpected_scan)
    garbage = torch.full((1, 1, 4, 4), 7.0)
    assert (
        translate_fused_dsa_mask(mark_standard_causal_mask(garbage), q_len=4, kv_len=4, fused=True, what="x") is None
    )
    with pytest.raises(ValueError, match="eager implementation"):
        translate_fused_dsa_mask(mark_custom_dsa_mask(garbage.clone()), q_len=4, kv_len=4, fused=True, what="x")


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="sync-debug for a materialized CUDA causal mask")
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype feature")
def test_marked_standard_causal_fused_translate_does_not_synchronize():
    """A provenance-marked causal mask must drop to None without a host sync."""
    seq_len = 8
    causal = mark_standard_causal_mask(_additive_causal(1, seq_len).cuda())
    torch.cuda.synchronize()
    previous_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        assert translate_fused_dsa_mask(causal, q_len=seq_len, kv_len=seq_len, fused=True, what="x") is None
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)


def test_glm_fused_rows_reject_attention_mask_before_vendor_import(monkeypatch):
    """Unsupported masks must not be silently ignored by fused GLM rows."""
    vendor_module = "veomni.ops.kernels.dsa.vendor.flashmla_cudnn"
    monkeypatch.delitem(sys.modules, vendor_module, raising=False)
    tensor = torch.empty(0)
    attention_mask = torch.ones(1, 1, 1, 1)

    with pytest.raises(ValueError, match="does not support attention_mask"):
        glm_fused_attention.wrapper(
            tensor,
            tensor,
            tensor,
            tensor,
            tensor,
            attention_mask=attention_mask,
        )
    with pytest.raises(ValueError, match="does not support attention_mask"):
        glm_fused_indexer.wrapper(tensor, tensor, tensor, 1, attention_mask=attention_mask)

    assert vendor_module not in sys.modules


def test_glm_fused_attention_rejects_dropout_and_output_attentions_before_vendor_import(monkeypatch):
    vendor_module = "veomni.ops.kernels.dsa.vendor.flashmla_cudnn"
    monkeypatch.delitem(sys.modules, vendor_module, raising=False)
    tensor = torch.empty(0)
    with pytest.raises(ValueError, match="attention_dropout=0"):
        glm_fused_attention.wrapper(tensor, tensor, tensor, tensor, tensor, training=True, attention_dropout=0.5)
    with pytest.raises(ValueError, match="output_attentions=True"):
        glm_fused_attention.wrapper(tensor, tensor, tensor, tensor, tensor, return_attn_weights=True)
    assert vendor_module not in sys.modules


def test_deepseek_v4_fused_attention_rejects_dropout_and_output_attentions_before_vendor_import(monkeypatch):
    vendor_module = "veomni.ops.kernels.dsa.vendor.tilelang_sparse_mla"
    monkeypatch.delitem(sys.modules, vendor_module, raising=False)
    tensor = torch.empty(0)
    contract = {"sliding_window": 1, "compress_ratio": 1}
    with pytest.raises(ValueError, match="dropout=0"):
        deepseek_v4_fused_attention.wrapper(tensor, tensor, None, tensor, tensor, **contract, dropout=0.5)
    with pytest.raises(ValueError, match="output_attentions=True"):
        deepseek_v4_fused_attention.wrapper(tensor, tensor, None, tensor, tensor, **contract, return_attn_weights=True)
    assert vendor_module not in sys.modules


def _fake_vendor(monkeypatch, module_name: str, symbol: str, return_value: object) -> Mock:
    module = ModuleType(module_name)
    function = Mock(return_value=return_value)
    setattr(module, symbol, function)
    monkeypatch.setitem(sys.modules, module_name, module)
    return function


def test_deepseek_v4_tilelang_attention_adapter_delegates_to_dsa_vendor(monkeypatch):
    sentinel = object()
    vendor = _fake_vendor(
        monkeypatch,
        "veomni.ops.kernels.dsa.vendor.tilelang_sparse_mla",
        "sparse_attn_tilelang",
        sentinel,
    )
    q = torch.randn(1, 3, 2, 4)
    ori_kv = torch.randn(1, 3, 4)
    cmp_kv = torch.randn(1, 1, 4)
    sink = torch.randn(2, dtype=torch.bfloat16)
    topk = torch.tensor([[[-1], [-1], [0]]], dtype=torch.int32)

    actual = deepseek_v4_fused_attention.wrapper(
        q,
        ori_kv,
        cmp_kv,
        sink,
        torch.arange(3).view(1, 3),
        sliding_window=2,
        compress_ratio=4,
        candidates=CompressedCandidates(topk_indices=topk),
        sm_scale=0.25,
        return_lse=True,
    )

    assert actual is sentinel
    (vendor_q, vendor_kv, vendor_sink, vendor_indices, scale, return_lse), _ = vendor.call_args
    torch.testing.assert_close(vendor_q, q)
    torch.testing.assert_close(vendor_kv, torch.cat((ori_kv, cmp_kv), dim=1))
    assert vendor_sink.dtype == torch.float32
    # Two sliding slots per query, then the compressed selection lifted past the
    # three full-resolution rows.
    assert vendor_indices.tolist() == [[[-1, 0, -1], [0, 1, -1], [1, 2, 3]]]
    assert (scale, return_lse) == (0.25, True)


def test_glm_flashmla_cudnn_attention_adapter_delegates_to_dsa_vendor(monkeypatch):
    tensor = torch.empty(0)
    sentinel = object()
    vendor = _fake_vendor(
        monkeypatch,
        "veomni.ops.kernels.dsa.vendor.flashmla_cudnn",
        "flash_mla_sparse_attention_with_cudnn_backward",
        sentinel,
    )

    actual = glm_fused_attention.wrapper(tensor, tensor, tensor, tensor, tensor, softmax_scale=0.25)

    assert actual is sentinel
    vendor.assert_called_once_with(tensor, tensor, tensor, tensor, tensor, softmax_scale=0.25)


def test_deepseek_v4_tilelang_indexer_adapter_delegates_to_dsa_vendor(monkeypatch):
    tensor = torch.empty(0)
    sentinel = object()
    vendor = _fake_vendor(
        monkeypatch,
        "veomni.ops.kernels.dsa.vendor.tilelang_indexer",
        "v4_lighting_indexer",
        sentinel,
    )

    actual = deepseek_v4_fused_indexer.wrapper(tensor, tensor, tensor, 2, 3, tensor, tensor, tensor)

    assert actual is sentinel
    vendor.assert_called_once_with(tensor, tensor, tensor, 2, 3, tensor, tensor, tensor)


def test_glm_cudnn_indexer_adapter_delegates_to_dsa_vendor(monkeypatch):
    tensor = torch.empty(0)
    vendor_output = torch.tensor([3], dtype=torch.int64)
    vendor = _fake_vendor(
        monkeypatch,
        "veomni.ops.kernels.dsa.vendor.flashmla_cudnn",
        "indexer_select_topk",
        vendor_output,
    )

    actual = glm_fused_indexer.wrapper(
        tensor,
        tensor,
        tensor,
        4,
        ratio=2,
        qhead_per_kv_head=8,
        sm_scale=0.25,
    )

    torch.testing.assert_close(actual, vendor_output.to(torch.int32))
    vendor.assert_called_once_with(
        tensor,
        tensor,
        tensor,
        4,
        ratio=2,
        qhead_per_kv_head=8,
        sm_scale=0.25,
    )


def test_dense_sparse_attn_detaches_requested_lse():
    from veomni.ops.kernels.dsa.attention.deepseek_v4.eager import dense_sparse_attn

    torch.manual_seed(0)
    q = torch.randn(1, 2, 2, 4, requires_grad=True)
    kv = torch.randn(1, 3, 4, requires_grad=True)
    sink = torch.zeros(2)
    topk_idxs = torch.tensor([[[0, 1], [1, 2]]], dtype=torch.int32)
    out, lse = dense_sparse_attn(q, kv, sink, topk_idxs, return_lse=True)
    assert out.requires_grad
    assert not lse.requires_grad
    out.sum().backward()
    assert q.grad is not None and kv.grad is not None


def test_dsa_attention_deepseek_v4_eager_matches_hf():
    """Eager sparse MQA matches HF ``eager_attention_forward`` plus sink."""
    torch.manual_seed(0)
    batch, seq_len, heads, dim, kv_len, topk = 2, 4, 4, 8, 6, 3
    q = torch.randn(batch, seq_len, heads, dim)
    kv = torch.randn(batch, kv_len, dim)
    sink = torch.randn(heads)
    indices = torch.empty(batch, seq_len, topk, dtype=torch.int32)
    indices[..., 0] = 0
    indices[..., 1] = torch.randint(1, kv_len, (batch, seq_len), dtype=torch.int32)
    indices[..., 2] = -1
    scale = dim**-0.5

    q_h, kv_h, sink_h = make_grad_leaves(q, kv, sink)
    query = q_h.transpose(1, 2).contiguous()
    key = kv_h.unsqueeze(1).contiguous()
    mask = _official_topk_additive_mask(indices, kv_len, query.dtype)
    hf_out, _ = eager_attention_forward(
        _HFAttentionModule(sink_h, heads),
        query,
        key,
        key,
        mask,
        scale,
        dropout=0.0,
    )

    q_e, kv_e, sink_e = make_grad_leaves(q, kv, sink)
    eager = resolve_op("dsa_attention", "deepseek_v4", "eager").wrapper
    ours = _dsv4_attention_over(eager, q_e, kv_e, sink_e, indices, sm_scale=scale)
    assert torch.allclose(ours, hf_out, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = torch.randn_like(ours)
    hf_out.backward(go)
    ours.backward(go)
    assert torch.allclose(q_e.grad, q_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(kv_e.grad, kv_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(sink_e.grad, sink_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_dsa_attention_deepseek_v4_eager_dropout_seed_and_eval_and_grads():
    def _inputs(requires_grad: bool):
        torch.manual_seed(0)
        q = torch.randn(2, 4, 2, 8)
        kv = torch.randn(2, 6, 8)
        sink = torch.randn(2)
        indices = torch.arange(3, dtype=torch.int32).view(1, 1, 3).expand(2, 4, 3).contiguous()
        if requires_grad:
            q, kv, sink = (tensor.requires_grad_(True) for tensor in (q, kv, sink))
        return q, kv, sink, indices

    def eager(q, kv, sink, indices, **kwargs):
        op = resolve_op("dsa_attention", "deepseek_v4", "eager").wrapper
        return _dsv4_attention_over(op, q, kv, sink, indices, **kwargs)

    q, kv, sink, indices = _inputs(False)
    torch.manual_seed(1)
    train_a = eager(q, kv, sink, indices, sm_scale=0.5, dropout=0.5)
    torch.manual_seed(2)
    train_b = eager(q, kv, sink, indices, sm_scale=0.5, dropout=0.5)
    assert not torch.allclose(train_a, train_b)
    eval_out = eager(q, kv, sink, indices, sm_scale=0.5, dropout=0.0)
    torch.manual_seed(3)
    still_eval = eager(q, kv, sink, indices, sm_scale=0.5, dropout=0.0)
    torch.testing.assert_close(eval_out, still_eval)
    q, kv, sink, indices = _inputs(True)
    torch.manual_seed(4)
    dropped, weights = eager(q, kv, sink, indices, sm_scale=0.5, dropout=0.5, return_attn_weights=True)
    grads = torch.autograd.grad(dropped.sum(), (q, kv, sink))
    assert all(grad is not None and torch.isfinite(grad).all() for grad in grads)
    assert weights.shape == (2, 2, 4, 6)

    q_h, kv_h, sink_h, indices = _inputs(True)
    module = _HFAttentionModule(sink_h, 2)
    module.train()
    query = q_h.transpose(1, 2).contiguous()
    key = kv_h.unsqueeze(1).contiguous()
    mask = _official_topk_additive_mask(indices, kv_h.shape[1], query.dtype)
    torch.manual_seed(5)
    hf_out, hf_weights = eager_attention_forward(module, query, key, key, mask, 0.5, dropout=0.5)
    q_e, kv_e, sink_e, _ = _inputs(True)
    torch.manual_seed(5)
    ours, ours_weights = eager(q_e, kv_e, sink_e, indices, sm_scale=0.5, dropout=0.5, return_attn_weights=True)
    torch.testing.assert_close(ours, hf_out, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(ours_weights, hf_weights, atol=EAGER_ATOL, rtol=EAGER_RTOL)


def test_dsa_attention_deepseek_v4_eager_preserves_repeated_candidate_slots():
    """Repeated candidates carry repeated softmax mass, as in the fused kernel."""
    q = torch.zeros(1, 1, 1, 1)
    kv = torch.tensor([[[0.0], [2.0]]])
    sink = torch.tensor([-1.0])
    indices = torch.tensor([[[0, 0, 1]]], dtype=torch.int32)

    q_ref, kv_ref, sink_ref = make_grad_leaves(q, kv, sink)
    gathered = kv_ref[:, None, :, :].expand(-1, q.shape[1], -1, -1)
    gathered = gathered.gather(2, indices.long().unsqueeze(-1).expand(-1, -1, -1, kv.shape[-1]))
    logits = torch.einsum("bmhd,bmkd->bmhk", q_ref, gathered)
    combined_logits = torch.cat((logits, sink_ref.reshape(1, 1, 1, 1)), dim=-1)
    probs = combined_logits.softmax(dim=-1)
    expected = torch.einsum("bmhk,bmkd->bmhd", probs[..., :-1], gathered)
    expected_lse = torch.logsumexp(combined_logits, dim=-1) / math.log(2)

    q_eager, kv_eager, sink_eager = make_grad_leaves(q, kv, sink)
    actual, actual_lse = _dsv4_attention_over(
        resolve_op("dsa_attention", "deepseek_v4", "eager").wrapper,
        q_eager,
        kv_eager,
        sink_eager,
        indices,
        sm_scale=1.0,
        return_lse=True,
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_lse, expected_lse)

    grad = torch.randn_like(actual)
    expected.backward(grad)
    actual.backward(grad)
    for actual_input, expected_input in zip((q_eager, kv_eager, sink_eager), (q_ref, kv_ref, sink_ref), strict=True):
        torch.testing.assert_close(actual_input.grad, expected_input.grad)


def test_dsa_attention_deepseek_v4_eager_matches_official_hf_sliding_mask():
    """The structured sliding window must match official HF sliding-window attention.

    Query 0 only keeps key 0, so its window is mostly ``-1``: the overwrite case
    the eager mask helper has to survive.
    """
    from transformers.masking_utils import create_sliding_window_causal_mask
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

    torch.manual_seed(5)
    batch, seq_len, heads, dim = 2, 8, 2, 16
    config = DeepseekV4Config(
        vocab_size=32,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=heads,
        num_key_value_heads=1,
        head_dim=dim,
        sliding_window=3,
        attn_implementation="eager",
    )
    embeds = torch.randn(batch, seq_len, config.hidden_size)
    position_ids = torch.arange(seq_len).unsqueeze(0)
    mask = create_sliding_window_causal_mask(
        config=config,
        inputs_embeds=embeds,
        attention_mask=None,
        past_key_values=None,
        position_ids=position_ids,
    )
    q = torch.randn(batch, heads, seq_len, dim)
    kv = torch.randn(batch, 1, seq_len, dim)
    sinks = torch.randn(heads)
    scale = dim**-0.5
    hf_out, _ = eager_attention_forward(
        _HFAttentionModule(sinks, heads),
        q,
        kv,
        kv,
        mask,
        scale,
        dropout=0.0,
    )

    ours = resolve_op("dsa_attention", "deepseek_v4", "eager").wrapper(
        q.transpose(1, 2),
        kv[:, 0],
        None,
        sinks,
        position_ids,
        sliding_window=config.sliding_window,
        compress_ratio=1,
        sm_scale=scale,
    )
    torch.testing.assert_close(ours, hf_out, atol=EAGER_ATOL, rtol=EAGER_RTOL)


def test_dsa_indexer_deepseek_v4_eager_matches_hf():
    """Eager indexer matches ``DeepseekV4Indexer.forward`` scores and top-k."""
    torch.manual_seed(1)
    seq_len, batch, heads, dim, compress, topk = 8, 2, 4, 16, 2, 3
    q_sbhd = torch.randn(seq_len, batch, heads, dim)
    k_tbd = torch.randn(seq_len // compress, batch, dim)
    weights = torch.randn(seq_len, batch, heads) * 0.01
    softmax_scale = dim**-0.5

    q_h, k_h, weights_h = make_grad_leaves(q_sbhd, k_tbd, weights)
    hf_scores, hf_indices = _hf_dsv4_indexer_scores(
        q_h.permute(1, 0, 2, 3).contiguous(),
        k_h.transpose(0, 1).contiguous(),
        weights_h.permute(1, 0, 2).contiguous(),
        compress,
        topk,
    )
    q_e, k_e, weights_e = make_grad_leaves(q_sbhd, k_tbd, weights)
    ours_scores, ours_indices = resolve_op("dsa_indexer", "deepseek_v4", "eager").wrapper(
        q_e,
        k_e,
        weights_e * softmax_scale,
        compress,
        topk,
    )
    torch.testing.assert_close(ours_indices, hf_indices.to(torch.int32))
    valid = hf_indices >= 0
    safe = hf_indices.clamp(min=0).long()
    hf_topk_scores = torch.gather(hf_scores, dim=-1, index=safe)
    hf_topk_scores = torch.where(valid, hf_topk_scores, float("-inf"))
    torch.testing.assert_close(ours_scores, hf_topk_scores, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    grad_output = torch.randn_like(ours_scores).masked_fill(~valid, 0)
    hf_grads = torch.autograd.grad(
        (hf_topk_scores.masked_fill(~valid, 0) * grad_output).sum(),
        (q_h, k_h, weights_h),
    )
    eager_grads = torch.autograd.grad(
        (ours_scores.masked_fill(~valid, 0) * grad_output).sum(),
        (q_e, k_e, weights_e),
    )
    for actual, expected in zip(eager_grads, hf_grads, strict=True):
        torch.testing.assert_close(actual, expected, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.parametrize("packed", (False, True))
def test_dsa_indexer_deepseek_v4_eager_empty_compressed_kv(packed):
    """Sequences shorter than the compression window return empty selections."""
    seq_len, batch, heads, dim = 3, 2, 2, 4
    q = torch.randn(seq_len, batch, heads, dim, requires_grad=True)
    k = torch.empty(0, batch, dim, requires_grad=True)
    weights = torch.randn(seq_len, batch, heads, requires_grad=True)
    ranges = torch.zeros(seq_len, dtype=torch.int32) if packed else None

    scores, indices = resolve_op("dsa_indexer", "deepseek_v4", "eager").wrapper(
        q,
        k,
        weights,
        4,
        2,
        cu_seqlen_ks=ranges,
        cu_seqlen_ke=ranges,
    )

    assert scores.shape == (batch, seq_len, 0)
    assert indices.shape == (batch, seq_len, 0)
    assert indices.dtype == torch.int32
    scores.sum().backward()
    assert q.grad is not None
    assert k.grad is not None
    assert weights.grad is not None


def test_mask_unselectable_topk_indices_replaces_non_finite_scores():
    values = torch.tensor([[0.0, float("-inf"), float("nan")]])
    indices = torch.tensor([[0, 2, 1]])
    assert torch.equal(mask_unselectable_topk_indices(values, indices), torch.tensor([[0, -1, -1]]))


def test_dsa_indexer_glm_eager_matches_hf():
    """Eager GLM indexer matches the causal ReLU / weighted-sum top-k contract."""
    torch.manual_seed(3)
    batch, seq_len, heads, dim, kv_len, topk = 2, 6, 4, 8, 6, 2
    q = torch.randn(batch, seq_len, heads, dim)
    k = torch.randn(batch, kv_len, dim)
    w = torch.randn(batch, seq_len, heads)
    position_ids = torch.arange(seq_len).expand(batch, -1)
    sm_scale = 0.5
    hf = _hf_glm_indexer_indices(q, k, w, topk, sm_scale, position_ids)
    ours = resolve_op("dsa_indexer", "glm", "eager").wrapper(
        q,
        k,
        w,
        topk,
        ratio=1,
        sm_scale=sm_scale,
        position_ids=position_ids,
    )
    torch.testing.assert_close(ours, hf)


def test_dsa_indexer_glm_eager_underfull_topk_does_not_select_future():
    """When fewer than K keys are visible, leftover top-k slots are ``-1``."""
    seq_len = 4
    q = torch.zeros(1, seq_len, 1, 1)
    k = torch.zeros(1, seq_len, 1)
    w = torch.ones(1, seq_len, 1)
    position_ids = torch.arange(seq_len).unsqueeze(0)
    indices = resolve_op("dsa_indexer", "glm", "eager").wrapper(
        q,
        k,
        w,
        seq_len,
        position_ids=position_ids,
    )
    first = indices[0, 0]
    assert (first >= 0).sum() == 1
    assert first[first >= 0].tolist() == [0]
    assert (first < 0).sum() == seq_len - 1
    assert not (first > 0).any()


@pytest.mark.parametrize("blocked", (False, float("-inf"), torch.finfo(torch.float16).min), ids=["bool", "inf", "min"])
def test_dsa_indexer_glm_eager_excludes_masked_keys(blocked):
    q = torch.ones(1, 2, 1, 1)
    k = torch.tensor([[[1.0], [8.0], [4.0]]])
    w = torch.ones(1, 2, 1)
    # Include a trailing padded KV slot to verify mask slicing to kv_len.
    mask = torch.tensor([[[True, False, True, True], [False, False, False, True]]])
    if blocked is not False:
        dtype = torch.float32 if blocked == float("-inf") else torch.float16
        mask = torch.zeros_like(mask, dtype=dtype).masked_fill(~mask, blocked)

    indexer = resolve_op("dsa_indexer", "glm", "eager").wrapper
    indices = indexer(q, k, w, top_k=3, attention_mask=mask)

    assert indices.tolist() == [[[2, 0, -1], [-1, -1, -1]]]


def test_dsa_indexer_glm_eager_neginf_mask_blocks_overflowing_score():
    q = torch.full((1, 1, 1, 1), 1e10)
    k = torch.tensor([[[1.0], [1e38], [4.0]]])
    w = torch.ones(1, 1, 1)
    mask = torch.tensor([[[0.0, float("-inf"), 0.0]]])

    indexer = resolve_op("dsa_indexer", "glm", "eager").wrapper
    indices = indexer(q, k, w, top_k=2, attention_mask=mask)

    assert indices.tolist() == [[[2, 0]]]


def test_dsa_glm_indexer_attention_early_query_has_zero_future_kv_grad():
    """Indexer → attention: first query sees only KV 0, not the later values."""
    seq_len = 4
    values = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float32)
    q = torch.zeros(1, seq_len, 1, 1)
    k = torch.zeros(1, seq_len, 1)
    w = torch.ones(1, seq_len, 1)
    position_ids = torch.arange(seq_len).unsqueeze(0)
    indices = resolve_op("dsa_indexer", "glm", "eager").wrapper(
        q,
        k,
        w,
        seq_len,
        position_ids=position_ids,
    )

    q_pe = torch.zeros(1, seq_len, 1, 1)
    k_pe = torch.zeros(1, seq_len, 1, 1)
    q_nope = torch.zeros(1, seq_len, 1, 1)
    kv_cache = values.view(1, seq_len, 1, 1).detach().clone().requires_grad_(True)
    out = resolve_op("dsa_attention", "glm", "eager").wrapper(
        q_pe,
        k_pe,
        kv_cache,
        q_nope,
        indices,
        softmax_scale=0.0,
    )
    # Sparse softmax over the one visible key. A raw top-k of future slots
    # would average V=[0,1,2,3] to 1.5.
    torch.testing.assert_close(out[0, 0], torch.zeros(1, 1), atol=EAGER_ATOL, rtol=EAGER_RTOL)
    assert not torch.allclose(out[0, 0], out.new_tensor(1.5))

    out[0, 0].sum().backward()
    future_grad = kv_cache.grad[0, 1:, 0, 0]
    torch.testing.assert_close(future_grad, torch.zeros_like(future_grad), atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    torch.testing.assert_close(
        kv_cache.grad[0, 0, 0, 0], kv_cache.new_tensor(1.0), atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL
    )


def test_dsa_attention_glm_eager_matches_hf_mask_path():
    """Eager GLM attention matches the official top-k mask softmax path."""
    torch.manual_seed(2)
    batch, seq_len, heads, d_pe, d_nope, kv_len, topk = 2, 4, 2, 8, 16, 6, 3
    q_pe = torch.randn(batch, seq_len, heads, d_pe)
    q_nope = torch.randn(batch, seq_len, heads, d_nope)
    k_pe = torch.randn(batch, kv_len, 1, d_pe)
    kv_cache = torch.randn(batch, kv_len, 1, d_nope)
    indices = torch.randint(kv_len, (batch, seq_len, topk), dtype=torch.int32)
    scale = 0.1
    q_pe_h, k_pe_h, kv_h, q_nope_h = make_grad_leaves(q_pe, k_pe, kv_cache, q_nope)
    query = torch.cat((q_nope_h, q_pe_h), dim=-1)
    key = torch.cat((kv_h.squeeze(2), k_pe_h.squeeze(2)), dim=-1)
    value = kv_h.squeeze(2)
    # Official GlmMoeDsaAttention.forward: fill -inf, scatter 0 at top-k.
    index_mask = torch.full((batch, seq_len, kv_len), float("-inf"), dtype=query.dtype)
    index_mask.scatter_(-1, indices.long(), 0.0)
    index_mask = index_mask.unsqueeze(1)
    query_h = query.transpose(1, 2)
    key_h = key.unsqueeze(1).expand(-1, heads, -1, -1)
    value_h = value.unsqueeze(1).expand(-1, heads, -1, -1)
    attn_weights = torch.matmul(query_h, key_h.transpose(2, 3)) * scale + index_mask
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(value_h.dtype)
    hf_out = torch.matmul(attn_weights, value_h).transpose(1, 2).contiguous()

    q_pe_e, k_pe_e, kv_e, q_nope_e = make_grad_leaves(q_pe, k_pe, kv_cache, q_nope)
    ours = resolve_op("dsa_attention", "glm", "eager").wrapper(
        q_pe_e, k_pe_e, kv_e, q_nope_e, indices, softmax_scale=scale
    )
    torch.testing.assert_close(ours, hf_out, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    grad_output = torch.randn_like(ours)
    hf_grads = torch.autograd.grad(hf_out, (q_pe_h, k_pe_h, kv_h, q_nope_h), grad_outputs=grad_output)
    eager_grads = torch.autograd.grad(ours, (q_pe_e, k_pe_e, kv_e, q_nope_e), grad_outputs=grad_output)
    for actual, expected in zip(eager_grads, hf_grads, strict=True):
        torch.testing.assert_close(actual, expected, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.parametrize("blocked", (False, float("-inf"), torch.finfo(torch.float32).min), ids=["bool", "inf", "min"])
def test_dsa_attention_glm_eager_intersects_topk_with_mask(blocked):
    q_pe = torch.tensor([[[[0.5]], [[-0.25]]]], requires_grad=True)
    q_nope = torch.tensor([[[[0.75]], [[1.25]]]], requires_grad=True)
    k_pe = torch.tensor([[[[0.5]], [[1.5]], [[-0.5]]]], requires_grad=True)
    kv_cache = torch.tensor([[[[1.0]], [[8.0]], [[4.0]]]], requires_grad=True)
    indices = torch.tensor([[[0, 1], [0, 1]]], dtype=torch.int32)
    mask = torch.tensor([[[[True, False, True], [False, False, False]]]])
    if blocked is not False:
        mask = torch.zeros_like(mask, dtype=torch.float32).masked_fill(~mask, blocked)

    attention = resolve_op("dsa_attention", "glm", "eager").wrapper
    out, weights = attention(q_pe, k_pe, kv_cache, q_nope, indices, attention_mask=mask, return_attn_weights=True)

    assert torch.equal(weights, torch.tensor([[[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]]))
    assert torch.equal(out, torch.tensor([[[[1.0]], [[0.0]]]]))
    out.sum().backward()
    assert all(torch.isfinite(tensor.grad).all() for tensor in (q_pe, q_nope, k_pe, kv_cache))
    assert torch.equal(kv_cache.grad.flatten(), torch.tensor([1.0, 0.0, 0.0]))
    assert torch.equal(k_pe.grad[:, 1], torch.zeros_like(k_pe.grad[:, 1]))
    assert all(torch.equal(tensor.grad, torch.zeros_like(tensor)) for tensor in (q_pe, q_nope, k_pe))


def test_dsa_attention_glm_eager_training_dropout_zeros_output_and_grads():
    """HF-style post-softmax dropout: p=1 trains to zero, eval keeps the mass."""
    ones = torch.ones(1, 1, 1, 1)
    indices = torch.zeros(1, 1, 1, dtype=torch.int32)
    q_pe, k_pe, kv_cache, q_nope = make_grad_leaves(ones, ones, ones, ones)

    dropped = resolve_op("dsa_attention", "glm", "eager").wrapper(
        q_pe,
        k_pe,
        kv_cache,
        q_nope,
        indices,
        softmax_scale=1.0,
        training=True,
        attention_dropout=1.0,
    )
    assert torch.equal(dropped, torch.zeros_like(dropped))
    grads = torch.autograd.grad(dropped, (q_pe, k_pe, kv_cache, q_nope), torch.ones_like(dropped), allow_unused=True)
    for grad in grads:
        assert grad is not None
        assert torch.equal(grad, torch.zeros_like(grad))

    kept = resolve_op("dsa_attention", "glm", "eager").wrapper(
        ones,
        ones,
        ones,
        ones,
        indices,
        softmax_scale=1.0,
        training=False,
        attention_dropout=1.0,
    )
    assert torch.equal(kept, ones)


def test_dsa_attention_glm_eager_dropout_seed_and_eval_and_grads():
    def _inputs(requires_grad: bool):
        torch.manual_seed(0)
        tensors = [
            torch.randn(1, 4, 2, 4),
            torch.randn(1, 4, 1, 4),
            torch.randn(1, 4, 1, 4),
            torch.randn(1, 4, 2, 4),
        ]
        if requires_grad:
            tensors = [tensor.requires_grad_(True) for tensor in tensors]
        indices = torch.arange(4, dtype=torch.int32).view(1, 1, 4).expand(1, 4, 4).contiguous()
        return *tensors, indices

    eager = resolve_op("dsa_attention", "glm", "eager").wrapper
    q_pe, k_pe, kv_cache, q_nope, indices = _inputs(False)
    torch.manual_seed(1)
    train_a = eager(q_pe, k_pe, kv_cache, q_nope, indices, softmax_scale=0.5, training=True, attention_dropout=0.5)
    torch.manual_seed(2)
    train_b = eager(q_pe, k_pe, kv_cache, q_nope, indices, softmax_scale=0.5, training=True, attention_dropout=0.5)
    assert not torch.allclose(train_a, train_b)
    eval_out = eager(q_pe, k_pe, kv_cache, q_nope, indices, softmax_scale=0.5, training=False, attention_dropout=0.5)
    no_drop = eager(q_pe, k_pe, kv_cache, q_nope, indices, softmax_scale=0.5, training=False, attention_dropout=0.0)
    torch.testing.assert_close(eval_out, no_drop)
    q_pe, k_pe, kv_cache, q_nope, indices = _inputs(True)
    torch.manual_seed(3)
    dropped, weights = eager(
        q_pe,
        k_pe,
        kv_cache,
        q_nope,
        indices,
        softmax_scale=0.5,
        training=True,
        attention_dropout=0.5,
        return_attn_weights=True,
    )
    grads = torch.autograd.grad(dropped.sum(), (q_pe, k_pe, kv_cache, q_nope))
    assert all(grad is not None and torch.isfinite(grad).all() for grad in grads)
    assert weights.shape == (1, 2, 4, 4)


def test_dsa_attention_glm_eager_out_of_range_index_does_not_cross_batch():
    """A local index >= kv_len is dropped instead of attending into the next batch."""
    q_pe = torch.ones(2, 1, 1, 1)
    k_pe = torch.ones(2, 2, 1, 1)
    kv_cache = torch.tensor([[[[1.0]], [[2.0]]], [[[100.0]], [[200.0]]]])
    q_nope = torch.ones(2, 1, 1, 1)
    # Batch 0 selects local 0 (value 1) and OOB 2, which would be batch 1 key 0 if flattened.
    indices = torch.tensor([[[0, 2]], [[0, 1]]], dtype=torch.int32)
    out = resolve_op("dsa_attention", "glm", "eager").wrapper(q_pe, k_pe, kv_cache, q_nope, indices, softmax_scale=0.0)
    assert torch.equal(out[0], torch.ones(1, 1, 1))
    assert torch.equal(out[1], torch.full((1, 1, 1), 150.0))


@pytest.mark.skipif(
    not _GLM_FUSED_HARDWARE_AVAILABLE,
    reason="GLM fused DSA requires an SM90+ NVIDIA GPU",
)
def test_dsa_indexer_glm_cudnn_matches_eager():
    """Run the public cuDNN indexer adapter and compare its causal top-k."""
    _require_glm_fused_dependencies()
    torch.manual_seed(23)
    batch, seq_len, heads, dim, topk = 1, 128, 32, 128, 8
    q = torch.randn(batch, seq_len, heads, dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, seq_len, dim, device="cuda", dtype=torch.bfloat16)
    weights = torch.rand(batch, seq_len, heads, device="cuda", dtype=torch.bfloat16)
    position_ids = torch.arange(seq_len, device="cuda").expand(batch, -1)
    scale = dim**-0.5

    expected = resolve_op("dsa_indexer", "glm", "eager").wrapper(
        q,
        k,
        weights,
        topk,
        ratio=1,
        qhead_per_kv_head=heads,
        sm_scale=scale,
        position_ids=position_ids,
    )
    actual = resolve_op("dsa_indexer", "glm", "cudnn").wrapper(
        q,
        k,
        weights,
        topk,
        ratio=1,
        qhead_per_kv_head=heads,
        sm_scale=scale,
        position_ids=position_ids,
    )

    assert actual.dtype == torch.int32
    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(
    not _GLM_FUSED_HARDWARE_AVAILABLE,
    reason="GLM fused DSA requires an SM90+ NVIDIA GPU",
)
def test_dsa_attention_glm_flashmla_cudnn_matches_eager_forward_and_backward():
    """Run FlashMLA forward/cuDNN backward through the public GLM adapter."""
    _require_glm_fused_dependencies()
    torch.manual_seed(29)
    batch, q_len, heads, pe_dim, nope_dim, kv_len, topk = 1, 64, 128, 64, 512, 128, 128
    tensors = (
        torch.randn(batch, q_len, heads, pe_dim, device="cuda", dtype=torch.bfloat16),
        torch.randn(batch, kv_len, 1, pe_dim, device="cuda", dtype=torch.bfloat16),
        torch.randn(batch, kv_len, 1, nope_dim, device="cuda", dtype=torch.bfloat16),
        torch.randn(batch, q_len, heads, nope_dim, device="cuda", dtype=torch.bfloat16),
    )
    q_pe_e, k_pe_e, kv_e, q_nope_e = make_grad_leaves(*tensors)
    q_pe_f, k_pe_f, kv_f, q_nope_f = make_grad_leaves(*tensors)
    indices = (
        torch.arange(kv_len, device="cuda", dtype=torch.int32).view(1, 1, topk).expand(batch, q_len, -1).contiguous()
    )
    scale = (pe_dim + nope_dim) ** -0.5

    expected = resolve_op("dsa_attention", "glm", "eager").wrapper(
        q_pe_e,
        k_pe_e,
        kv_e,
        q_nope_e,
        indices,
        softmax_scale=scale,
        training=True,
    )
    actual = resolve_op("dsa_attention", "glm", "flashmla_cudnn").wrapper(
        q_pe_f,
        k_pe_f,
        kv_f,
        q_nope_f,
        indices,
        softmax_scale=scale,
        training=True,
    )
    torch.testing.assert_close(actual.float(), expected.float(), atol=ATTN_ATOL, rtol=ATTN_RTOL)

    grad_output = torch.randn_like(actual)
    expected.backward(grad_output)
    actual.backward(grad_output)
    for actual_input, expected_input in zip(
        (q_pe_f, k_pe_f, kv_f, q_nope_f),
        (q_pe_e, k_pe_e, kv_e, q_nope_e),
        strict=True,
    ):
        assert actual_input.grad is not None and torch.isfinite(actual_input.grad).all()
        assert cosine_similarity(actual_input.grad, expected_input.grad) > 0.95
        torch.testing.assert_close(
            actual_input.grad.float(),
            expected_input.grad.float(),
            atol=ATTN_BF16_GRAD_ATOL,
            rtol=ATTN_GRAD_RTOL,
        )


def test_dsa_attention_glm_eager_matches_official_hf_causal_plus_scatter():
    """GLM kernel matches official scatter top-k plus official causal additive mask."""
    from transformers.masking_utils import create_causal_mask
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig

    torch.manual_seed(6)
    batch, seq_len, heads, d_pe, d_nope, topk = 2, 8, 2, 8, 16, 4
    config = GlmMoeDsaConfig(
        vocab_size=32,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=heads,
        num_key_value_heads=heads,
        qk_rope_head_dim=d_pe,
        qk_nope_head_dim=d_nope,
        v_head_dim=d_nope,
        attn_implementation="eager",
    )
    embeds = torch.randn(batch, seq_len, config.hidden_size)
    position_ids = torch.arange(seq_len).unsqueeze(0)
    causal = create_causal_mask(
        config=config,
        inputs_embeds=embeds,
        attention_mask=None,
        past_key_values=None,
        position_ids=position_ids,
    )
    q_pe = torch.randn(batch, seq_len, heads, d_pe)
    q_nope = torch.randn(batch, seq_len, heads, d_nope)
    k_pe = torch.randn(batch, seq_len, 1, d_pe)
    kv_cache = torch.randn(batch, seq_len, 1, d_nope)
    indices = torch.randint(seq_len, (batch, seq_len, topk), dtype=torch.int32)
    indices[..., 0] = 0
    scale = 0.1
    q_pe_h, k_pe_h, kv_h, q_nope_h = make_grad_leaves(q_pe, k_pe, kv_cache, q_nope)
    query = torch.cat((q_nope_h, q_pe_h), dim=-1)
    key = torch.cat((kv_h.squeeze(2), k_pe_h.squeeze(2)), dim=-1)
    value = kv_h.squeeze(2)
    index_mask = torch.full((batch, seq_len, seq_len), float("-inf"), dtype=query.dtype)
    index_mask.scatter_(-1, indices.long(), 0.0)
    combined = index_mask.unsqueeze(1) + causal[..., :seq_len]
    query_h = query.transpose(1, 2)
    key_h = key.unsqueeze(1).expand(-1, heads, -1, -1)
    value_h = value.unsqueeze(1).expand(-1, heads, -1, -1)
    attn_weights = torch.matmul(query_h, key_h.transpose(2, 3)) * scale + combined
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(value_h.dtype)
    hf_out = torch.matmul(attn_weights, value_h).transpose(1, 2).contiguous()

    q_pe_e, k_pe_e, kv_e, q_nope_e = make_grad_leaves(q_pe, k_pe, kv_cache, q_nope)
    ours = resolve_op("dsa_attention", "glm", "eager").wrapper(
        q_pe_e,
        k_pe_e,
        kv_e,
        q_nope_e,
        indices,
        softmax_scale=scale,
        attention_mask=causal,
    )
    torch.testing.assert_close(ours, hf_out, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    grad_output = torch.randn_like(ours)
    hf_grads = torch.autograd.grad(hf_out, (q_pe_h, k_pe_h, kv_h, q_nope_h), grad_outputs=grad_output)
    eager_grads = torch.autograd.grad(ours, (q_pe_e, k_pe_e, kv_e, q_nope_e), grad_outputs=grad_output)
    for actual, expected in zip(eager_grads, hf_grads, strict=True):
        torch.testing.assert_close(actual, expected, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.skipif(not _TILELANG_AVAILABLE, reason="DeepSeek V4 TileLang requires SM90+ NVIDIA CUDA")
def test_dsa_attention_tilelang_matches_eager():
    """TileLang sparse MQA matches eager, including repeated candidate slots."""
    torch.manual_seed(4)
    device = torch.device("cuda")
    batch, seq_len, heads, dim, kv_len, topk = 1, 32, 8, 512, 48, 64
    q = torch.randn(batch, seq_len, heads, dim, device=device, dtype=torch.bfloat16)
    kv = torch.randn(batch, kv_len, dim, device=device, dtype=torch.bfloat16)
    sink = torch.randn(heads, device=device)
    indices = torch.randint(kv_len, (batch, seq_len, topk), device=device, dtype=torch.int32)
    indices[..., -1] = -1
    scale = dim**-0.5
    q_e, kv_e, sink_e = make_grad_leaves(q, kv, sink)
    q_t, kv_t, sink_t = make_grad_leaves(q, kv, sink)
    eager = resolve_op("dsa_attention", "deepseek_v4", "eager").wrapper
    fused = resolve_op("dsa_attention", "deepseek_v4", "tilelang").wrapper
    expected = _dsv4_attention_over(eager, q_e, kv_e, sink_e, indices, sm_scale=scale)
    actual = _dsv4_attention_over(fused, q_t, kv_t, sink_t, indices, sm_scale=scale)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)
    grad = torch.randn_like(actual)
    expected.backward(grad)
    actual.backward(grad)
    for actual_grad, expected_grad in zip((q_t.grad, kv_t.grad, sink_t.grad), (q_e.grad, kv_e.grad, sink_e.grad)):
        assert actual_grad is not None and expected_grad is not None
        assert_gradient_direction_and_scale(actual_grad, expected_grad, min_cosine=0.95, norm_rtol=0.25)
    # dAttnSink is accumulated by an atomic under a replicated T.Parallel loop, so a
    # lost replication guard would scale it by the warp count -- which cosine, being
    # scale-invariant, cannot see.
    torch.testing.assert_close(sink_t.grad, sink_e.grad, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not _TILELANG_AVAILABLE, reason="DeepSeek V4 TileLang requires SM90+ NVIDIA CUDA")
def test_dsa_indexer_tilelang_matches_eager():
    """TileLang indexer matches the HF-aligned eager row."""
    torch.manual_seed(5)
    device = torch.device("cuda")
    seq_len, batch, heads, dim, compress, topk = 64, 2, 8, 128, 4, 7
    q = torch.randn(seq_len, batch, heads, dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(seq_len // compress, batch, dim, device=device, dtype=torch.bfloat16)
    weights = torch.randn(seq_len, batch, heads, device=device) * 0.01
    q_e, k_e, w_e = make_grad_leaves(q, k, weights)
    q_t, k_t, w_t = make_grad_leaves(q, k, weights)
    eager = resolve_op("dsa_indexer", "deepseek_v4", "eager").wrapper
    fused = resolve_op("dsa_indexer", "deepseek_v4", "tilelang").wrapper
    expected_scores, expected_indices = eager(q_e, k_e, w_e, compress, topk)
    actual_scores, actual_indices = fused(q_t, k_t, w_t, compress, topk)
    torch.testing.assert_close(actual_scores, expected_scores, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual_indices, expected_indices)
    valid = actual_indices >= 0
    grad = torch.randn_like(actual_scores).masked_fill(~valid, 0)
    expected_scores.backward(grad)
    actual_scores.backward(grad)
    for actual_grad, expected_grad in zip((q_t.grad, k_t.grad, w_t.grad), (q_e.grad, k_e.grad, w_e.grad)):
        assert actual_grad is not None and expected_grad is not None
        assert_gradient_direction_and_scale(actual_grad, expected_grad, min_cosine=0.95, norm_rtol=0.25)


_requires_flashmla_mlu = pytest.mark.skipif(
    not IS_MLU_AVAILABLE or not is_flash_mla_mlu_available(), reason="requires the MLU build of FlashMLA"
)


@_requires_flashmla_mlu
def test_dsa_attention_flashmla_mlu_matches_eager():
    """Compare attention and gradients with repeated candidates and more slots than KV rows."""
    torch.manual_seed(4)
    q = torch.randn(1, 32, 64, 512, device="mlu", dtype=torch.bfloat16)
    kv = torch.randn(1, 48, 512, device="mlu", dtype=torch.bfloat16)
    sink = torch.randn(64, device="mlu")
    indices = torch.randint(kv.shape[1], (1, 32, 64), device="mlu", dtype=torch.int32)
    indices[..., -1] = -1
    indices[:, 0] = -1

    inputs = make_grad_leaves(q, kv, sink)
    eager = resolve_op("dsa_attention", "deepseek_v4", "eager").wrapper
    fused = resolve_op("dsa_attention", "deepseek_v4", "flashmla_mlu").wrapper
    expected, expected_lse = _dsv4_attention_over(eager, *inputs, indices, return_lse=True)
    actual, actual_lse = _dsv4_attention_over(fused, *inputs, indices, return_lse=True)
    torch.testing.assert_close(actual_lse, expected_lse, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)
    grad = torch.randn_like(actual)
    expected_grads = torch.autograd.grad(expected, inputs, grad)
    actual_grads = torch.autograd.grad(actual, inputs, grad)
    for got, ref in zip(actual_grads, expected_grads, strict=True):
        assert_gradient_direction_and_scale(got, ref, min_cosine=0.95, norm_rtol=0.25)
    torch.testing.assert_close(actual_grads[-1], expected_grads[-1], rtol=2e-2, atol=2e-2)


@_requires_flashmla_mlu
@pytest.mark.parametrize("shards,split", [(1, None), (1, 512), (2, None), (2, 511)])
def test_dsa_indexer_flashmla_mlu_matches_eager(shards, split):
    """Compare full and Ulysses-sharded selections with global eager top-k pairs."""
    torch.manual_seed(5)
    seq_len, heads, dim, compress, topk = 768, 64, 128, 4, 96
    q = torch.randn(seq_len, 1, heads, dim, device="mlu", dtype=torch.bfloat16)
    slices = ((0, split), (split, seq_len)) if split else None
    positions = torch.arange(seq_len, device=q.device, dtype=torch.int32)
    starts = torch.zeros_like(positions)
    ends = (positions + 1) // compress
    key_count = seq_len // compress
    if split:
        starts[split:] = split // compress
        ends[split:] = split // compress + (positions[split:] - split + 1) // compress
        key_count = split // compress + (seq_len - split) // compress
    k = torch.randn(key_count, 1, dim, device="mlu", dtype=torch.bfloat16)
    weights = (torch.randn(seq_len, 1, heads, device="mlu") * 0.01).bfloat16().float() * (heads * dim) ** -0.5
    inputs = make_grad_leaves(q, k, weights)
    eager = resolve_op("dsa_indexer", "deepseek_v4", "eager").wrapper
    fused = resolve_op("dsa_indexer", "deepseek_v4", "flashmla_mlu").wrapper
    ranges = dict(cu_seqlen_ks=starts, cu_seqlen_ke=ends) if split else {}
    expected_scores, expected_indices = eager(*inputs, compress, topk, **ranges)
    outputs = []
    for start in range(0, seq_len, seq_len // shards):
        rows = slice(start, start + seq_len // shards)
        if shards > 1:
            ranges = dict(cu_seqlen_ks=starts[rows], cu_seqlen_ke=ends[rows])
        outputs.append(
            fused(inputs[0][rows], inputs[1], inputs[2][rows], compress, topk, packed_sequence_slices=slices, **ranges)
        )
    actual_scores, actual_indices = (torch.cat(parts, dim=1) for parts in zip(*outputs))
    assert not actual_scores.requires_grad
    expected_ids, expected_order = expected_indices.sort()
    actual_ids, actual_order = actual_indices.sort()
    torch.testing.assert_close(actual_ids, expected_ids)
    torch.testing.assert_close(
        actual_scores.gather(-1, actual_order), expected_scores.gather(-1, expected_order), rtol=2e-2, atol=2e-2
    )
    with pytest.raises(ValueError, match="compressed causal ranges"):
        fused(*inputs, compress, topk, packed_sequence_slices=((0, 256), (256, seq_len)))


def test_dsa_indexer_deepseek_v41_eager_two_stage_and_gradients():
    """DeepSeek-V4.1 ``dsa_indexer`` eager row handles candidate source/consumer, gradients, and empty keys."""
    torch.manual_seed(7)
    batch, seq_len, heads, dim, comp_len, topk = 1, 8, 4, 16, 6, 3
    q = torch.randn(batch, seq_len, heads, dim)
    k = torch.randn(batch, comp_len, dim)
    w = torch.randn(batch, seq_len, heads) * 0.1
    range_starts = torch.zeros(seq_len, dtype=torch.int32)
    range_ends = torch.tensor([1, 2, 3, 4, 5, 6, 6, 6], dtype=torch.int32)

    op = resolve_op("dsa_indexer", "deepseek_v41", "eager").wrapper
    q1, k1, w1 = make_grad_leaves(q, k, w)
    idxs_src, scores_src, cand_mask = op(
        q1,
        k1,
        w1,
        range_starts,
        range_ends,
        topk,
        return_scores=True,
        candidate_block_size=2,
        candidate_topk_blocks=1,
        is_candidate_source=True,
    )
    assert idxs_src.shape == (batch, seq_len, topk) and idxs_src.dtype == torch.int32
    assert scores_src is not None and scores_src.shape == (batch, seq_len, topk)
    assert cand_mask is not None and cand_mask.shape == (batch, seq_len, 3) and cand_mask.dtype == torch.bool
    # Valid scores backprop into q, k, w; masked -1 slots have -inf scores.
    valid = idxs_src >= 0
    assert torch.isfinite(scores_src[valid]).all()
    assert torch.isneginf(scores_src[~valid]).all()
    scores_src[valid].sum().backward()
    assert q1.grad is not None and k1.grad is not None and w1.grad is not None

    # Consumer layer restricts selection strictly to the emitted candidate block mask.
    idxs_cons, scores_cons, emitted = op(
        q,
        k,
        w,
        range_starts,
        range_ends,
        topk,
        return_scores=True,
        candidate_block_size=2,
        candidates=cand_mask,
    )
    assert emitted is None and scores_cons is not None
    expanded = cand_mask.repeat_interleave(2, dim=-1)[..., :comp_len]
    valid_cons = idxs_cons >= 0
    assert expanded.gather(-1, idxs_cons.clamp_min(0).long())[valid_cons].all()

    # Empty compressed KV returns empty tensors without crashing.
    empty_idxs, empty_scores, empty_cand = op(
        q,
        torch.empty(batch, 0, dim),
        w,
        range_starts,
        torch.zeros(seq_len, dtype=torch.int32),
        0,
        return_scores=True,
        is_candidate_source=True,
    )
    assert empty_idxs.shape == (batch, seq_len, 0)
    assert empty_scores is not None and empty_scores.shape == (batch, seq_len, 0)
    assert empty_cand is not None and empty_cand.shape == (batch, seq_len, 0)

    # Direct callers passing topk > compressed_len clamp cleanly to compressed_len.
    clamped_idxs, clamped_scores, _ = op(q, k, w, range_starts, range_ends, comp_len + 10, return_scores=True)
    assert clamped_idxs.shape == (batch, seq_len, comp_len)
    assert clamped_scores is not None and clamped_scores.shape == (batch, seq_len, comp_len)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_dsa_indexer_deepseek_v41_bounded_matches_eager_and_handles_empty_seq(monkeypatch):
    """Chunked ``_bounded_indexer`` matches unchunked eager across query/key chunks and finite masks."""
    from veomni.ops.kernels.dsa.indexer.deepseek_v41 import eager as v41_eager
    from veomni.ops.kernels.dsa.indexer.deepseek_v41 import helper as v41_helper

    torch.manual_seed(11)
    monkeypatch.setattr(v41_eager, "INDEXER_QUERY_CHUNK", 5)
    monkeypatch.setattr(v41_eager, "INDEXER_KEY_CHUNK", 7)

    batch, seq_len, heads, dim, comp_len, topk = 2, 12, 4, 16, 20, 4
    q = torch.randn(batch, seq_len, heads, dim)
    k = torch.randn(batch, comp_len, dim)
    w = torch.randn(batch, seq_len, heads) * 0.2
    range_starts = torch.zeros(seq_len, dtype=torch.int32)
    range_ends = torch.arange(1, seq_len + 1, dtype=torch.int32).clamp_max(comp_len)

    # Candidate-source stage: indices, emitted block mask, student scores, and gradients match eager.
    q_ref, k_ref, w_ref = make_grad_leaves(q, k, w)
    idxs_ref, scores_ref, cand_ref = v41_eager.wrapper(
        q_ref,
        k_ref,
        w_ref,
        range_starts,
        range_ends,
        topk,
        return_scores=True,
        candidate_block_size=4,
        candidate_topk_blocks=2,
        is_candidate_source=True,
    )
    q_chk, k_chk, w_chk = make_grad_leaves(q, k, w)
    idxs_chk, scores_chk, cand_chk = v41_eager._bounded_indexer(
        q_chk,
        k_chk,
        w_chk,
        range_starts,
        range_ends,
        topk,
        return_scores=True,
        candidate_block_size=4,
        candidate_topk_blocks=2,
        is_candidate_source=True,
    )
    assert torch.equal(idxs_chk, idxs_ref)
    assert cand_chk is not None and cand_ref is not None and torch.equal(cand_chk, cand_ref)
    assert scores_chk is not None and scores_ref is not None
    valid = idxs_ref >= 0
    assert torch.allclose(scores_chk[valid], scores_ref[valid], atol=1e-5, rtol=1e-5)
    assert torch.isneginf(scores_chk[~valid]).all()
    scores_ref[valid].sum().backward()
    scores_chk[valid].sum().backward()
    for g_chk, g_ref in zip((q_chk.grad, k_chk.grad, w_chk.grad), (q_ref.grad, k_ref.grad, w_ref.grad)):
        assert g_chk is not None and g_ref is not None
        assert torch.allclose(g_chk, g_ref, atol=1e-5, rtol=1e-5)

    # Consumer stage with finite NPU sentinel mask still marks filtered-out slots as -1.
    monkeypatch.setattr(v41_helper, "_use_npu_topk_workaround", lambda _t: True)
    sparse_cand = torch.zeros_like(cand_ref)
    sparse_cand[..., 0] = True
    idxs_cons, scores_cons, emitted = v41_eager._bounded_indexer(
        q,
        k,
        w,
        range_starts,
        range_ends,
        topk=6,
        return_scores=True,
        candidate_block_size=4,
        candidates=sparse_cand,
    )
    assert emitted is None and scores_cons is not None
    # Only block 0 (keys 0..3) is unmasked, so at least 2 of the 6 topk slots must be -1.
    assert (idxs_cons == -1).sum(dim=-1).ge(2).all()
    assert (idxs_cons[idxs_cons >= 0] < 4).all()

    # Empty query sequence returns cleanly without triggering empty torch.cat.
    empty_q = torch.empty(batch, 0, heads, dim)
    empty_w = torch.empty(batch, 0, heads)
    empty_bounds = torch.empty(0, dtype=torch.int32)
    e_idxs, e_scores, e_cand = v41_eager.wrapper(
        empty_q,
        k,
        empty_w,
        empty_bounds,
        empty_bounds,
        topk,
        return_scores=True,
        candidate_block_size=4,
        candidate_topk_blocks=2,
        is_candidate_source=True,
    )
    assert e_idxs.shape == (batch, 0, topk)
    assert e_scores is not None and e_scores.shape == (batch, 0, topk)
    assert e_cand is not None and e_cand.shape == (batch, 0, 5)

    # Zero topk with non-empty query/key returns zero-width emitted mask (no uninitialized bools).
    z_idxs, z_scores, z_cand = v41_eager.wrapper(
        q,
        k,
        w,
        range_starts,
        range_ends,
        topk=0,
        return_scores=True,
        candidate_block_size=4,
        candidate_topk_blocks=2,
        is_candidate_source=True,
    )
    assert z_idxs.shape == (batch, seq_len, 0)
    assert z_scores is not None and z_scores.shape == (batch, seq_len, 0)
    assert z_cand is not None and z_cand.shape == (batch, seq_len, 0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_chunked_dense_sparse_attn_matches_dense_sparse_attn_forward_and_backward():
    """Chunked checkpointed ``_chunked_dense_sparse_attn`` matches ``dense_sparse_attn`` fwd/bwd."""
    from veomni.ops.kernels.dsa.attention.deepseek_v4.eager import (
        _chunked_dense_sparse_attn,
        dense_sparse_attn,
    )

    torch.manual_seed(13)
    batch, seq_len, heads, dim, kv_len, topk = 2, 15, 4, 16, 20, 6
    q = torch.randn(batch, seq_len, heads, dim)
    kv = torch.randn(batch, kv_len, dim)
    sink = torch.randn(heads) * 0.2
    topk_idxs = torch.randint(-1, kv_len, (batch, seq_len, topk), dtype=torch.int32)

    q_ref, kv_ref, sink_ref = make_grad_leaves(q, kv, sink)
    out_ref, lse_ref = dense_sparse_attn(q_ref, kv_ref, sink_ref, topk_idxs, return_lse=True)

    q_chk, kv_chk, sink_chk = make_grad_leaves(q, kv, sink)
    out_chk, lse_chk = _chunked_dense_sparse_attn(
        q_chk, kv_chk, sink_chk, topk_idxs, return_lse=True, query_chunk_size=4
    )

    assert torch.allclose(out_chk, out_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lse_chk, lse_ref, atol=1e-5, rtol=1e-5)
    assert not lse_chk.requires_grad

    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)
    out_chk.backward(grad_out)
    for g_chk, g_ref in zip((q_chk.grad, kv_chk.grad, sink_chk.grad), (q_ref.grad, kv_ref.grad, sink_ref.grad)):
        assert g_chk is not None and g_ref is not None
        assert torch.allclose(g_chk, g_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("return_block_mask", [False, True])
def test_select_candidate_blocks_npu_finite_sentinel_and_tail_pad_match_reference(monkeypatch, return_block_mask):
    """NPU finite-sentinel clamping and 2-block tail padding preserve exact candidate masks."""
    from veomni.ops.kernels.dsa.indexer.deepseek_v41 import helper as v41_helper

    width, block_size, topk_blocks = 70, 8, 4  # unaligned width (9 blocks)
    ids = torch.arange(width)
    # Cover empty row (end=0), sparse tail row, packed boundary row, and full row.
    starts = torch.tensor([0, 0, width - 5, 16, 0])
    ends = torch.tensor([0, 3, width, width - 3, width])
    base = torch.randperm(width, generator=torch.Generator().manual_seed(29)).float() - 10.0
    scores = base.expand(1, starts.numel(), -1).clone()
    scores = scores.masked_fill((ids < starts[:, None]) | (ids >= ends[:, None]), -torch.inf)

    expected = v41_helper.select_candidate_blocks(
        scores, ends, topk_blocks, block_size, return_block_mask=return_block_mask
    )
    monkeypatch.setattr(v41_helper, "_use_npu_topk_workaround", lambda _t: True)
    actual = v41_helper.select_candidate_blocks(
        scores, ends, topk_blocks, block_size, return_block_mask=return_block_mask
    )

    assert torch.equal(actual, expected)
    assert not actual[0, 0].any()

    # ``select_topk_from_scores`` also clamps caller-supplied -inf scores on NPU.
    monkeypatch.setattr(v41_helper, "_use_npu_topk_workaround", lambda _t: False)
    ref_sel, ref_reach, ref_idxs, _ = v41_helper.select_topk_from_scores(
        scores, starts, ends, topk=4, inplace_mask=False
    )
    monkeypatch.setattr(v41_helper, "_use_npu_topk_workaround", lambda _t: True)
    npu_sel, npu_reach, npu_idxs, _ = v41_helper.select_topk_from_scores(
        scores, starts, ends, topk=4, inplace_mask=False
    )
    assert torch.equal(npu_idxs, ref_idxs)
    assert torch.equal(npu_reach, ref_reach)
    assert torch.equal(npu_sel[ref_reach], ref_sel[ref_reach])


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU DSA device smoke test requires Ascend NPU")
def test_dsa_deepseek_v41_npu_device_smoke():
    """Real NPU tensors exercise NPU dispatch in v41 indexer and chunked sparse attention."""
    from veomni.ops.kernels.dsa.attention.deepseek_v4 import eager as dsa_attn_eager
    from veomni.ops.kernels.dsa.indexer.deepseek_v41 import eager as v41_eager

    torch.manual_seed(31)
    # Use seq_len > SPARSE_QUERY_CHUNK (128) so NPU wrapper enters _chunked_dense_sparse_attn.
    # Use strictly positive queries/weights and distinct per-key scales so every key and
    # candidate block has a unique positive score (no ReLU zero ties across CPU vs NPU topk).
    batch, seq_len, heads, dim, comp_len, topk = 1, 140, 4, 16, 48, 8
    q_idx = torch.full((batch, seq_len, heads, dim), 0.25)
    key_ranks = torch.randperm(comp_len, generator=torch.Generator().manual_seed(31)).float() + 1.0
    k_idx = (key_ranks * 0.1).view(1, comp_len, 1).expand(batch, comp_len, dim).contiguous()
    w_idx = torch.linspace(0.2, 0.5, heads).view(1, 1, heads).expand(batch, seq_len, heads).contiguous()
    range_starts = torch.zeros(seq_len, dtype=torch.int32)
    range_ends = torch.arange(1, seq_len + 1, dtype=torch.int32).clamp_max(comp_len)

    idxs_cpu, scores_cpu, cand_cpu = v41_eager.wrapper(
        q_idx,
        k_idx,
        w_idx,
        range_starts,
        range_ends,
        topk,
        return_scores=True,
        candidate_block_size=8,
        candidate_topk_blocks=4,
        is_candidate_source=True,
    )
    idxs_npu, scores_npu, cand_npu = v41_eager.wrapper(
        q_idx.to("npu"),
        k_idx.to("npu"),
        w_idx.to("npu"),
        range_starts.to("npu"),
        range_ends.to("npu"),
        topk,
        return_scores=True,
        candidate_block_size=8,
        candidate_topk_blocks=4,
        is_candidate_source=True,
    )
    assert torch.equal(idxs_npu.cpu(), idxs_cpu)
    assert cand_npu is not None and cand_cpu is not None and torch.equal(cand_npu.cpu(), cand_cpu)
    valid = idxs_cpu >= 0
    assert scores_npu is not None and scores_cpu is not None
    assert torch.allclose(scores_npu.cpu()[valid], scores_cpu[valid], atol=1e-4, rtol=1e-4)

    q_attn = torch.randn(batch, seq_len, heads, dim)
    kv_attn = torch.randn(batch, comp_len, dim)
    sink = torch.randn(heads) * 0.2
    position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(batch, -1)
    out_cpu, lse_cpu = dsa_attn_eager.wrapper(
        q_attn,
        kv_attn,
        None,
        sink,
        position_ids,
        sliding_window=1,
        compress_ratio=1,
        topk_idxs=idxs_cpu,
        return_lse=True,
    )
    out_npu, lse_npu = dsa_attn_eager.wrapper(
        q_attn.to("npu"),
        kv_attn.to("npu"),
        None,
        sink.to("npu"),
        position_ids.to("npu"),
        sliding_window=1,
        compress_ratio=1,
        topk_idxs=idxs_npu,
        return_lse=True,
    )
    assert torch.allclose(out_npu.cpu(), out_cpu, atol=1e-4, rtol=1e-4)
    assert torch.allclose(lse_npu.cpu(), lse_cpu, atol=1e-4, rtol=1e-4)
