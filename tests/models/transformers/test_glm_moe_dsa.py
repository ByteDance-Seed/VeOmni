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

"""GLM-MoE-DSA registry, parallel-plan, MoE-monitor, and Hugging Face parity tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers.cache_utils import StaticCache
from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaForCausalLM as HFGlmMoeDsaForCausalLM
from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaModel as HFGlmMoeDsaModel

from tests.models.compare import (
    assert_eager_matches_hf,
    assert_outputs_and_grads_match,
    eager_ops_config,
    pin_eager_attn_implementation,
)
from tests.models.tiny_configs import tiny_glm_moe_dsa_config as _tiny_config
from tests.ops.tol import EAGER_ATOL, EAGER_RTOL
from tests.tools.training_utils import make_eager_ops_config
from veomni.arguments.arguments_types import OpsImplementationConfig
from veomni.models.auto import build_foundation_model
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE, get_device_type, get_torch_device
from veomni.utils.moe_monitor import MoERouterMonitor, attach_moe_router_monitor, set_active_monitor


def _glm_cls(architecture: str):
    from veomni.models.transformers.glm_moe_dsa import modeling_glm_moe_dsa as gen

    return getattr(gen, architecture)


def _build_hf(config: GlmMoeDsaConfig, architecture: str = "GlmMoeDsaForCausalLM"):
    """Construct an isolated upstream HF reference model pinned to ``eager``."""
    import copy

    hf_cls = HFGlmMoeDsaForCausalLM if architecture == "GlmMoeDsaForCausalLM" else HFGlmMoeDsaModel
    model = hf_cls(copy.deepcopy(config))
    pin_eager_attn_implementation(model)
    return model


def _build_ours(
    config: GlmMoeDsaConfig,
    ops: OpsImplementationConfig | None = None,
    architecture: str = "GlmMoeDsaForCausalLM",
    *,
    modeling_backend: str | None = None,
):
    config._set_ops_implementation(
        ops if ops is not None else eager_ops_config(),
        modeling_backend=modeling_backend,
    )
    return _glm_cls(architecture)(config)


def _assert_dsa_wiring(attn) -> None:
    """DSA attention and the GLM indexer both go through VeomniOp.

    NPU has no cuDNN GLM indexer, so this eager config resolves to the
    ``eager`` row. That row is the Hugging Face ReLU scoring path.
    """
    from veomni.utils.device import IS_NPU_AVAILABLE

    assert attn.veomni_dsa_attention.variant == "glm"
    assert attn.indexer is not None
    assert attn.indexer.veomni_rope.variant == "interleave"
    assert attn.indexer.veomni_dsa_indexer.variant == "glm"
    if IS_NPU_AVAILABLE:
        assert attn.indexer.veomni_dsa_indexer.impl == "eager"


def test_glm_moe_dsa_eager_topk_rejects_ulysses(monkeypatch):
    """Local top-k masks cannot be applied after Ulysses gathers Q/K/V."""
    from veomni.models.transformers.glm_moe_dsa import modeling_glm_moe_dsa as gen

    monkeypatch.setattr(gen, "should_apply_ulysses", lambda *, skip_ulysses=False: True)
    torch.manual_seed(0)
    config = _tiny_config()
    model = _build_ours(config).eval()
    input_ids = torch.randint(3, config.vocab_size, (1, 4))
    with pytest.raises(ValueError, match="does not support Ulysses"):
        model(input_ids=input_ids, use_cache=False)


def test_glm_moe_dsa_eager_matches_hf():
    torch.manual_seed(0)
    config = _tiny_config()
    hf = HFGlmMoeDsaForCausalLM(config)
    ours = _build_ours(config)
    _assert_dsa_wiring(ours.model.layers[0].self_attn)
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    assert_eager_matches_hf(hf, ours, input_ids=input_ids, logits_equal=True)


@pytest.fixture(params=("sdpa", "veomni_sdpa"))
def sdpa_mask_models(request, index_topk):
    # Keep the HF and VeOmni SDPA names distinct while constructing the VeOmni model directly.
    torch.manual_seed(0)

    def build(implementation):
        config = _tiny_config()
        config.index_topk = index_topk
        # Changing unrelated tokens can change MoE expert batch sizes and linear rounding.
        config.mlp_layer_types = ["dense"] * config.num_hidden_layers
        ops = eager_ops_config()
        ops.attn_implementation = implementation
        model = _build_ours(config, ops, modeling_backend="hf").eval()
        assert model.config._attn_implementation == implementation
        assert model.model.layers[0].self_attn.veomni_attn.impl == implementation
        return model

    eager = build("eager")
    sdpa = build(request.param)
    sdpa.load_state_dict(eager.state_dict())
    return eager, sdpa


def _logits_and_first_layer_topk(model, input_ids, **kwargs):
    captured = []
    indexer = model.model.layers[0].self_attn.indexer
    with indexer.register_forward_hook(lambda _module, _args, output: captured.append(output)):
        logits = model(input_ids=input_ids, **kwargs).logits
    (indices,) = captured
    return logits, indices


@pytest.mark.parametrize("index_topk", (2, 8))
@torch.no_grad()
def test_glm_moe_dsa_sdpa_padding_and_causality(sdpa_mask_models, index_topk):
    eager, sdpa = sdpa_mask_models
    input_ids = torch.tensor([[0, 5, 6, 7, 8, 0]])
    attention_mask = torch.tensor([[0, 1, 1, 1, 1, 0]])
    kwargs = {"attention_mask": attention_mask, "use_cache": False}
    eager_logits = eager(input_ids=input_ids, **kwargs).logits
    logits, indices = _logits_and_first_layer_topk(sdpa, input_ids, **kwargs)
    torch.testing.assert_close(logits, eager_logits, rtol=EAGER_RTOL, atol=EAGER_ATOL)

    changed_padding = torch.tensor([[9, 5, 6, 7, 8, 10]])
    padding_logits = sdpa(input_ids=changed_padding, **kwargs).logits
    torch.testing.assert_close(padding_logits[:, 1:5], logits[:, 1:5], rtol=0.0, atol=0.0)

    changed_future = torch.tensor([[0, 5, 6, 11, 12, 0]])
    future_logits = sdpa(input_ids=changed_future, **kwargs).logits
    torch.testing.assert_close(future_logits[:, 1:3], logits[:, 1:3], rtol=0.0, atol=0.0)

    expected_counts = torch.tensor([[0, 1, 2, 3, 4, 4]]).clamp(max=index_topk)
    torch.testing.assert_close(indices.ne(-1).sum(dim=-1), expected_counts)


@pytest.mark.parametrize("index_topk", (2, 8))
@torch.no_grad()
def test_glm_moe_dsa_sdpa_packed_document_isolation(sdpa_mask_models, index_topk):
    eager, sdpa = sdpa_mask_models
    input_ids = torch.tensor([[5, 6, 7, 8, 9, 10]])
    position_ids = torch.tensor([[0, 1, 2, 0, 1, 2]])
    kwargs = {"position_ids": position_ids, "use_cache": False}
    eager_logits = eager(input_ids=input_ids, **kwargs).logits
    logits, indices = _logits_and_first_layer_topk(sdpa, input_ids, **kwargs)
    torch.testing.assert_close(logits, eager_logits, rtol=EAGER_RTOL, atol=EAGER_ATOL)

    changed_first_document = torch.tensor([[11, 12, 13, 8, 9, 10]])
    first_changed_logits = sdpa(input_ids=changed_first_document, **kwargs).logits
    torch.testing.assert_close(first_changed_logits[:, 3:], logits[:, 3:], rtol=0.0, atol=0.0)

    changed_second_document = torch.tensor([[5, 6, 7, 14, 15, 16]])
    second_changed_logits = sdpa(input_ids=changed_second_document, **kwargs).logits
    torch.testing.assert_close(second_changed_logits[:, :3], logits[:, :3], rtol=0.0, atol=0.0)

    expected_counts = torch.tensor([[1, 2, 3, 1, 2, 3]]).clamp(max=index_topk)
    torch.testing.assert_close(indices.ne(-1).sum(dim=-1), expected_counts)


@pytest.mark.parametrize("index_topk", (2, 8))
@torch.no_grad()
def test_glm_moe_dsa_sdpa_shifted_position_ids_stays_causal(sdpa_mask_models, index_topk):
    eager, sdpa = sdpa_mask_models
    input_ids = torch.tensor([[5, 6, 7, 8]])
    position_ids = torch.tensor([[5, 6, 7, 8]])
    kwargs = {"position_ids": position_ids, "use_cache": False}
    eager_logits = eager(input_ids=input_ids, **kwargs).logits
    logits, indices = _logits_and_first_layer_topk(sdpa, input_ids, **kwargs)
    torch.testing.assert_close(logits, eager_logits, rtol=EAGER_RTOL, atol=EAGER_ATOL)

    changed_future = torch.tensor([[5, 6, 11, 12]])
    future_logits = sdpa(input_ids=changed_future, **kwargs).logits
    torch.testing.assert_close(future_logits[:, :2], logits[:, :2], rtol=0.0, atol=0.0)

    expected_counts = torch.tensor([[1, 2, 3, 4]]).clamp(max=index_topk)
    torch.testing.assert_close(indices.ne(-1).sum(dim=-1), expected_counts)


@pytest.mark.parametrize("index_topk", (2, 8))
@torch.no_grad()
def test_glm_moe_dsa_sdpa_static_cache_prefill_and_decode(sdpa_mask_models, index_topk):
    eager, sdpa = sdpa_mask_models
    prefill_ids = torch.tensor([[5, 6]])
    eager_cache = StaticCache(config=eager.config, max_cache_len=8)
    sdpa_cache = StaticCache(config=sdpa.config, max_cache_len=8)

    eager_prefill = eager(input_ids=prefill_ids, past_key_values=eager_cache, use_cache=True).logits
    sdpa_prefill, prefill_indices = _logits_and_first_layer_topk(
        sdpa, prefill_ids, past_key_values=sdpa_cache, use_cache=True
    )
    torch.testing.assert_close(sdpa_prefill, eager_prefill, rtol=EAGER_RTOL, atol=EAGER_ATOL)
    expected_prefill_counts = torch.tensor([[1, 2]]).clamp(max=index_topk)
    torch.testing.assert_close(prefill_indices.ne(-1).sum(dim=-1), expected_prefill_counts)
    assert prefill_indices[0, 0, 0].item() == 0
    assert (prefill_indices[0, 0, 1:] == -1).all()

    changed_prefill_cache = StaticCache(config=sdpa.config, max_cache_len=8)
    changed_prefill = sdpa(
        input_ids=torch.tensor([[5, 11]]), past_key_values=changed_prefill_cache, use_cache=True
    ).logits
    torch.testing.assert_close(changed_prefill[:, :1], sdpa_prefill[:, :1], rtol=0.0, atol=0.0)

    chunk_ids = torch.tensor([[7, 8]])
    eager_chunk = eager(input_ids=chunk_ids, past_key_values=eager_cache, use_cache=True).logits
    # Pass a pre-built None mask mapping (as generate() can) to exercise the non-empty StaticCache fallback.
    sdpa_chunk, chunk_indices = _logits_and_first_layer_topk(
        sdpa,
        chunk_ids,
        attention_mask={"indexed_attention": None},
        past_key_values=sdpa_cache,
        use_cache=True,
    )
    torch.testing.assert_close(sdpa_chunk, eager_chunk, rtol=EAGER_RTOL, atol=EAGER_ATOL)
    expected_chunk_counts = torch.tensor([[3, 4]]).clamp(max=index_topk)
    torch.testing.assert_close(chunk_indices.ne(-1).sum(dim=-1), expected_chunk_counts)

    decode_ids = torch.tensor([[9]])
    eager_decode = eager(input_ids=decode_ids, past_key_values=eager_cache, use_cache=True).logits
    sdpa_decode, decode_indices = _logits_and_first_layer_topk(
        sdpa, decode_ids, past_key_values=sdpa_cache, use_cache=True
    )
    torch.testing.assert_close(sdpa_decode, eager_decode, rtol=EAGER_RTOL, atol=EAGER_ATOL)
    expected_decode_counts = torch.tensor([[5]]).clamp(max=index_topk)
    torch.testing.assert_close(decode_indices.ne(-1).sum(dim=-1), expected_decode_counts)


@pytest.mark.skipif(
    not (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE),
    reason="Accelerator SDPA bool-mask regression requires CUDA or NPU",
)
@pytest.mark.parametrize("index_topk", (2,))
@torch.no_grad()
def test_glm_moe_dsa_sdpa_masks_on_accelerator(sdpa_mask_models, index_topk):
    device = get_device_type()
    dtype = torch.bfloat16
    eager, sdpa = (model.to(device=device, dtype=dtype) for model in sdpa_mask_models)

    input_ids = torch.tensor([[0, 5, 6, 7, 8, 0]], device=device)
    attention_mask = torch.tensor([[0, 1, 1, 1, 1, 0]], device=device)
    padded_kwargs = {"attention_mask": attention_mask, "use_cache": False}
    eager_logits = eager(input_ids=input_ids, **padded_kwargs).logits
    logits, indices = _logits_and_first_layer_topk(sdpa, input_ids, **padded_kwargs)
    assert torch.isfinite(logits).all()
    if IS_NPU_AVAILABLE:
        # Ascend FlashAttentionScore does not zero fully-masked rows (token 0 has no visible keys),
        # unlike eager's _softmax_without_fully_blocked_rows; check parity on all valid tokens.
        torch.testing.assert_close(logits[:, 1:5], eager_logits[:, 1:5], rtol=5e-2, atol=5e-2)
    else:
        torch.testing.assert_close(logits, eager_logits, rtol=5e-2, atol=5e-2)

    changed_padding = torch.tensor([[9, 5, 6, 7, 8, 10]], device=device)
    padding_logits = sdpa(input_ids=changed_padding, **padded_kwargs).logits
    torch.testing.assert_close(padding_logits[:, 1:5], logits[:, 1:5], rtol=0.0, atol=0.0)

    changed_future = torch.tensor([[0, 5, 6, 11, 12, 0]], device=device)
    future_logits = sdpa(input_ids=changed_future, **padded_kwargs).logits
    torch.testing.assert_close(future_logits[:, 1:3], logits[:, 1:3], rtol=0.0, atol=0.0)

    expected_padded = torch.tensor([[0, 1, 2, 3, 4, 4]], device=device).clamp(max=index_topk)
    torch.testing.assert_close(indices.ne(-1).sum(dim=-1), expected_padded)

    packed_ids = torch.tensor([[5, 6, 7, 8, 9, 10]], device=device)
    packed_pos = torch.tensor([[0, 1, 2, 0, 1, 2]], device=device)
    packed_kwargs = {"position_ids": packed_pos, "use_cache": False}
    eager_packed = eager(input_ids=packed_ids, **packed_kwargs).logits
    packed_logits, packed_indices = _logits_and_first_layer_topk(sdpa, packed_ids, **packed_kwargs)
    assert torch.isfinite(packed_logits).all()
    torch.testing.assert_close(packed_logits, eager_packed, rtol=5e-2, atol=5e-2)

    changed_first = torch.tensor([[11, 12, 13, 8, 9, 10]], device=device)
    torch.testing.assert_close(
        sdpa(input_ids=changed_first, **packed_kwargs).logits[:, 3:],
        packed_logits[:, 3:],
        rtol=0.0,
        atol=0.0,
    )
    expected_packed = torch.tensor([[1, 2, 3, 1, 2, 3]], device=device).clamp(max=index_topk)
    torch.testing.assert_close(packed_indices.ne(-1).sum(dim=-1), expected_packed)


def test_glm_moe_dsa_base_model_eager_matches_hf():
    torch.manual_seed(0)
    config = _tiny_config("GlmMoeDsaModel")
    hf = _build_hf(config, architecture="GlmMoeDsaModel")
    ours = _build_ours(config, architecture="GlmMoeDsaModel")
    _assert_dsa_wiring(ours.layers[0].self_attn)
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    gradient_weights = torch.randn(2, 8, config.hidden_size)
    # Isolated ``rms_norm`` / ``standard`` matches HF (fwd exact, dx ~5e-7).
    # This probe backprops a random cotangent through last_hidden_state, so
    # DSA ULP plus that RMS backward ULP shows up on embed_tokens (~4.6e-5).
    assert_outputs_and_grads_match(
        hf,
        ours,
        lambda model: model(input_ids=input_ids, use_cache=False).last_hidden_state * gradient_weights,
        grad_atol=1e-4,
        grad_rtol=1e-4,
    )


def test_glm_moe_dsa_chunked_prefill_and_independent_decode_matches_hf():
    """Compressed DSA KV lives on past_key_values, not module buffers."""
    torch.manual_seed(0)
    config = _tiny_config()
    hf = _build_hf(config).eval()
    ours = _build_ours(config).eval()
    _assert_dsa_wiring(ours.model.layers[0].self_attn)
    ours.load_state_dict(hf.state_dict())
    assert not hasattr(ours.model.layers[0].self_attn, "_cached_k_pe")
    assert not hasattr(ours.model.layers[0].self_attn, "_cached_kv")

    input_ids = torch.randint(3, config.vocab_size, (2, 6))
    prefix = input_ids[:, :4]
    suffix = input_ids[:, 4:]
    independent_ids = torch.randint(3, config.vocab_size, (2, 1))

    with torch.no_grad():
        hf_prefix = hf(input_ids=prefix, use_cache=True)
        ours_prefix = ours(input_ids=prefix, use_cache=True)
        hf_chunk = hf(input_ids=suffix, past_key_values=hf_prefix.past_key_values, use_cache=True)
        ours_chunk = ours(input_ids=suffix, past_key_values=ours_prefix.past_key_values, use_cache=True)
        hf_full = hf(input_ids=input_ids, use_cache=False)
        ours_full = ours(input_ids=input_ids, use_cache=False)
        hf_independent = hf(input_ids=independent_ids, use_cache=True)
        ours_independent = ours(input_ids=independent_ids, use_cache=True)

    torch.testing.assert_close(ours_chunk.logits, hf_chunk.logits, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(ours_chunk.logits, ours_full.logits[:, -2:], atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(hf_chunk.logits, hf_full.logits[:, -2:], atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(ours_independent.logits, hf_independent.logits, atol=EAGER_ATOL, rtol=EAGER_RTOL)


def test_glm_moe_dsa_cache_reorder_matches_hf():
    torch.manual_seed(1)
    config = _tiny_config()
    hf = _build_hf(config).eval()
    ours = _build_ours(config).eval()
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, config.vocab_size, (2, 4))
    decode_ids = torch.randint(3, config.vocab_size, (2, 1))
    beam_idx = torch.tensor([1, 0])

    with torch.no_grad():
        hf_prefix = hf(input_ids=input_ids, use_cache=True)
        ours_prefix = ours(input_ids=input_ids, use_cache=True)
        hf_prefix.past_key_values.reorder_cache(beam_idx)
        ours_prefix.past_key_values.reorder_cache(beam_idx)
        reordered_decode_ids = decode_ids[beam_idx]
        hf_decode = hf(
            input_ids=reordered_decode_ids,
            past_key_values=hf_prefix.past_key_values,
            use_cache=True,
        )
        ours_decode = ours(
            input_ids=reordered_decode_ids,
            past_key_values=ours_prefix.past_key_values,
            use_cache=True,
        )
        hf_swapped = hf(input_ids=input_ids[beam_idx], use_cache=True)
        hf_swapped_decode = hf(
            input_ids=reordered_decode_ids,
            past_key_values=hf_swapped.past_key_values,
            use_cache=True,
        )

    torch.testing.assert_close(ours_decode.logits, hf_decode.logits, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(ours_decode.logits, hf_swapped_decode.logits, atol=EAGER_ATOL, rtol=EAGER_RTOL)


def test_glm_moe_dsa_static_cache_prefill_and_decode_matches_hf():
    torch.manual_seed(0)
    config = _tiny_config()
    hf = _build_hf(config).eval()
    ours = _build_ours(config).eval()
    ours.load_state_dict(hf.state_dict())

    hf_cache = StaticCache(config=config, max_cache_len=8)
    ours_cache = StaticCache(config=config, max_cache_len=8)
    steps = [
        torch.tensor([[1, 2]]),
        torch.tensor([[3]]),
        torch.tensor([[4, 5]]),
    ]
    with torch.no_grad():
        for ids in steps:
            hf_out = hf(input_ids=ids, past_key_values=hf_cache, use_cache=True).logits
            ours_out = ours(input_ids=ids, past_key_values=ours_cache, use_cache=True).logits
            torch.testing.assert_close(ours_out, hf_out, atol=EAGER_ATOL, rtol=EAGER_RTOL)


@pytest.mark.skipif(
    not (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE),
    reason="Accelerator StaticCache sync regression requires CUDA or NPU",
)
@torch.no_grad()
def test_glm_moe_dsa_static_cache_and_packed_forward_have_no_host_sync():
    """GlmMoeDsaModel.forward and GlmMoeDsaIndexer StaticCache writes must trigger zero host syncs."""
    device = get_device_type()
    torch.manual_seed(0)
    config = _tiny_config()
    # Avoid eager MoE `.nonzero()` syncs so strict sync mode guards GlmMoeDsaModel + Indexer end-to-end.
    config.mlp_layer_types = ["dense"] * config.num_hidden_layers
    ours = _build_ours(config).to(device).eval()
    cache = StaticCache(config=config, max_cache_len=8)

    prefill_ids = torch.tensor([[1, 2, 3, 4]], device=device)
    prefill_mask = torch.tensor([[0, 1, 1, 1]], device=device)
    cu_packed = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
    decode_ids = torch.tensor([[5]], device=device)
    decode_mask = torch.tensor([[0, 1, 1, 1, 1]], device=device)
    cu_decode = torch.tensor([0, 1], dtype=torch.int32, device=device)

    # One-time prefill initializes StaticCache storage (HF lazy_initialization copies cumulative_length to device).
    ours.model(
        input_ids=prefill_ids,
        attention_mask=prefill_mask,
        past_key_values=cache,
        use_cache=True,
        cu_seq_lens_q=cu_packed,
    )

    torch_device = get_torch_device()
    has_sync_debug = hasattr(torch_device, "get_sync_debug_mode")

    def _run_no_sync(fn):
        if not has_sync_debug:
            return fn()
        prev_mode = torch_device.get_sync_debug_mode()
        torch_device.set_sync_debug_mode("error")
        try:
            return fn()
        finally:
            torch_device.set_sync_debug_mode(prev_mode)

    # Decode with initialized StaticCache + 2D mask + cu_seq_lens_q (omitting attention_mask_is_all_ones)
    # guards bool(attention_mask.all()), _is_cache_empty(), and GlmMoeDsaIndexer write_offset.
    decode_out = _run_no_sync(
        lambda: ours.model(
            input_ids=decode_ids,
            attention_mask=decode_mask,
            past_key_values=cache,
            use_cache=True,
            cu_seq_lens_q=cu_decode,
        )
    )
    assert decode_out.last_hidden_state.shape == (1, 1, config.hidden_size)

    # No-cache packed 2D mask forward (omitting attention_mask_is_all_ones) guards searchsorted doc_ids.
    packed_out = _run_no_sync(
        lambda: ours.model(
            input_ids=prefill_ids,
            attention_mask=prefill_mask,
            use_cache=False,
            cu_seq_lens_q=cu_packed,
        )
    )
    assert packed_out.last_hidden_state.shape == (1, 4, config.hidden_size)

    compressed = cache.layers[0].compressed_states["indexer"]
    assert compressed.device.type == device
    assert compressed.shape == (1, 8, config.index_head_dim)
    assert compressed[:, :5].abs().sum() > 0
    assert (compressed[:, 5:] == 0).all()

    # Padded batch_size=2 forward with multi-doc cu_seq_lens_q and no cache must build doc_ids with zero host sync.
    batch2_ids = torch.randint(3, config.vocab_size, (2, 4), device=device)
    batch2_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], device=device)
    batch2_pos = torch.tensor([[0, 1, 0, 1], [0, 1, 2, 3]], device=device)
    batch2_cu = torch.tensor([0, 2, 3, 5], dtype=torch.int32, device=device)
    batch2_out = _run_no_sync(
        lambda: ours.model(
            input_ids=batch2_ids,
            attention_mask=batch2_mask,
            position_ids=batch2_pos,
            use_cache=False,
            cu_seq_lens_q=batch2_cu,
        )
    )
    assert batch2_out.last_hidden_state.shape == (2, 4, config.hidden_size)

    # Reusing StaticCache after reset() must also run packed prefill with zero host sync.
    cache.reset()
    reset_out = _run_no_sync(
        lambda: ours.model(
            input_ids=prefill_ids,
            attention_mask=prefill_mask,
            cache=cache,
            use_cache=True,
            cu_seq_lens_q=cu_packed,
        )
    )
    assert reset_out.last_hidden_state.shape == (1, 4, config.hidden_size)


def test_glm_moe_dsa_padded_2d_mask_with_cu_seq_lens_preserves_padding():
    """Single-doc, multi-doc, all-ones, mask=None, and static-cache packed cu_seq_lens must isolate docs."""
    torch.manual_seed(0)
    config = _tiny_config()
    config.mlp_layer_types = ["dense"] * config.num_hidden_layers
    ours = _build_ours(config).eval()

    ids_a = torch.tensor([[5, 6, 7]])
    ids_a_alt = torch.tensor([[11, 12, 13]])
    mask_a = torch.tensor([[0, 1, 1]])
    pos_a = torch.tensor([[0, 1, 2]])
    ids_b = torch.tensor([[8, 9, 10]])
    mask_b = torch.tensor([[0, 1, 1]])
    pos_b = torch.tensor([[0, 1, 2]])

    packed_ids = torch.cat([ids_a, ids_b], dim=1)
    packed_ids_alt = torch.cat([ids_a_alt, ids_b], dim=1)
    packed_mask = torch.cat([mask_a, mask_b], dim=1)
    packed_pos = torch.cat([pos_a, pos_b], dim=1)
    all_ones_mask = torch.ones_like(packed_ids)
    cu_single = torch.tensor([0, 3], dtype=torch.int32)
    cu_packed = torch.tensor([0, 3, 6], dtype=torch.int32)

    with torch.no_grad():
        separate_a = ours(input_ids=ids_a, attention_mask=mask_a, position_ids=pos_a, use_cache=False).logits
        separate_b = ours(input_ids=ids_b, attention_mask=mask_b, position_ids=pos_b, use_cache=False).logits
        single_with_cu = ours(
            input_ids=ids_a,
            attention_mask=mask_a,
            position_ids=pos_a,
            cu_seq_lens_q=cu_single,
            cu_seq_lens_k=cu_single,
            max_length_q=3,
            max_length_k=3,
            use_cache=False,
        ).logits
        packed_out = ours(
            input_ids=packed_ids,
            attention_mask=packed_mask,
            position_ids=packed_pos,
            cu_seq_lens_q=cu_packed,
            cu_seq_lens_k=cu_packed,
            max_length_q=3,
            max_length_k=3,
            use_cache=False,
        ).logits
        static_cache = StaticCache(config=config, max_cache_len=8)
        packed_static_out = ours(
            input_ids=packed_ids,
            attention_mask=packed_mask,
            position_ids=packed_pos,
            cu_seq_lens_q=cu_packed,
            cu_seq_lens_k=cu_packed,
            max_length_q=3,
            max_length_k=3,
            past_key_values=static_cache,
            use_cache=True,
        ).logits
        # Omitting position_ids with attention_mask=None or all-ones 2D mask must still isolate packed docs.
        for extra_kwargs in (
            {"attention_mask": None},
            {"attention_mask": all_ones_mask},
            {"attention_mask": all_ones_mask, "attention_mask_is_all_ones": True},
        ):
            out_orig = ours(
                input_ids=packed_ids,
                cu_seq_lens_q=cu_packed,
                cu_seq_lens_k=cu_packed,
                use_cache=False,
                **extra_kwargs,
            ).logits
            out_alt = ours(
                input_ids=packed_ids_alt,
                cu_seq_lens_q=cu_packed,
                cu_seq_lens_k=cu_packed,
                use_cache=False,
                **extra_kwargs,
            ).logits
            torch.testing.assert_close(out_orig[:, 3:], out_alt[:, 3:], atol=EAGER_ATOL, rtol=EAGER_RTOL)
        # Asymmetric packed docs with explicit reset position_ids + attention_mask=None + cu_seq_lens_q:
        # physical doc_ids must not be remapped through position_ids (e.g. q=4, kv=2 both live in doc 1).
        asym_a = torch.tensor([[5, 6]])
        asym_b = torch.tensor([[8, 9, 10, 11]])
        asym_packed_ids = torch.cat([asym_a, asym_b], dim=1)
        asym_packed_pos = torch.tensor([[0, 1, 0, 1, 2, 3]])
        asym_cu = torch.tensor([0, 2, 6], dtype=torch.int32)
        asym_sep_a = ours(input_ids=asym_a, position_ids=torch.tensor([[0, 1]]), use_cache=False).logits
        asym_sep_b = ours(input_ids=asym_b, position_ids=torch.tensor([[0, 1, 2, 3]]), use_cache=False).logits
        asym_packed_out = ours(
            input_ids=asym_packed_ids,
            attention_mask=None,
            position_ids=asym_packed_pos,
            cu_seq_lens_q=asym_cu,
            cu_seq_lens_k=asym_cu,
            use_cache=False,
        ).logits
        torch.testing.assert_close(asym_packed_out[:, :2], asym_sep_a, atol=EAGER_ATOL, rtol=EAGER_RTOL)
        torch.testing.assert_close(asym_packed_out[:, 2:], asym_sep_b, atol=EAGER_ATOL, rtol=EAGER_RTOL)
        # Reusing a StaticCache after reset() with omitted position_ids must still isolate packed docs.
        static_cache.reset()
        reset_orig = ours(
            input_ids=packed_ids,
            attention_mask=packed_mask,
            cu_seq_lens_q=cu_packed,
            cu_seq_lens_k=cu_packed,
            past_key_values=static_cache,
            use_cache=True,
        ).logits
        static_cache.reset()
        reset_alt = ours(
            input_ids=packed_ids_alt,
            attention_mask=packed_mask,
            cu_seq_lens_q=cu_packed,
            cu_seq_lens_k=cu_packed,
            past_key_values=static_cache,
            use_cache=True,
        ).logits
        torch.testing.assert_close(reset_orig[:, 4:6], reset_alt[:, 4:6], atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(single_with_cu, separate_a, atol=0.0, rtol=0.0)
    torch.testing.assert_close(packed_out[:, 1:3], separate_a[:, 1:3], atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(packed_out[:, 4:6], separate_b[:, 1:3], atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(packed_static_out[:, 1:3], separate_a[:, 1:3], atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(packed_static_out[:, 4:6], separate_b[:, 1:3], atol=EAGER_ATOL, rtol=EAGER_RTOL)


class _FusedAttentionSpy:
    impl = "flashmla_cudnn"

    def __init__(self):
        self.kwargs = None

    def __call__(self, *args, **kwargs):
        self.kwargs = kwargs
        return torch.zeros_like(args[3])


class _FusedIndexerSpy:
    impl = "cudnn"

    def __init__(self, topk: int):
        self.topk = topk
        self.kwargs = None

    def __call__(self, *args, **kwargs):
        self.kwargs = kwargs
        query = args[0]
        return torch.zeros(query.shape[0], query.shape[1], self.topk, dtype=torch.int32, device=query.device)


def test_glm_moe_dsa_fused_drops_standard_causal_mask_and_rejects_padding():
    from veomni.utils.device import IS_NPU_AVAILABLE

    if IS_NPU_AVAILABLE:
        pytest.skip("NPU GLM indexer runs the eager row")
    config = _tiny_config()
    model = _build_ours(config)
    model.eval()
    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    attn_spy = _FusedAttentionSpy()
    indexer_spy = _FusedIndexerSpy(config.index_topk)
    model.model.layers[0].self_attn.veomni_dsa_attention = attn_spy
    model.model.layers[0].self_attn.indexer.veomni_dsa_indexer = indexer_spy
    model(input_ids=input_ids, use_cache=False)
    assert attn_spy.kwargs is not None and attn_spy.kwargs["attention_mask"] is None
    assert indexer_spy.kwargs is not None and indexer_spy.kwargs["attention_mask"] is None

    padded = torch.ones(2, 8, dtype=torch.long)
    padded[:, -2:] = 0
    with pytest.raises(ValueError, match="eager implementation"):
        model(input_ids=input_ids, attention_mask=padded, use_cache=False)


def test_glm_moe_dsa_fused_forward_uses_marked_causal_mask(monkeypatch):
    """The generated GLM path must drop a no-padding causal mask without scanning."""
    from veomni.ops.kernels.dsa import mask as mask_mod
    from veomni.utils.device import IS_NPU_AVAILABLE

    if IS_NPU_AVAILABLE:
        pytest.skip("NPU GLM indexer runs the eager row")

    def unexpected_scan(*args, **kwargs):
        pytest.fail("GLM fused forward must drop a marked standard causal mask without scanning")

    monkeypatch.setattr(mask_mod, "is_standard_causal_mask", unexpected_scan)
    config = _tiny_config()
    model = _build_ours(config)
    model.eval()
    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    attn_spy = _FusedAttentionSpy()
    indexer_spy = _FusedIndexerSpy(config.index_topk)
    model.model.layers[0].self_attn.veomni_dsa_attention = attn_spy
    model.model.layers[0].self_attn.indexer.veomni_dsa_indexer = indexer_spy
    model(input_ids=input_ids, use_cache=False)
    assert attn_spy.kwargs is not None and attn_spy.kwargs["attention_mask"] is None
    assert indexer_spy.kwargs is not None and indexer_spy.kwargs["attention_mask"] is None


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="CUDA GLM fused forward provenance")
def test_glm_moe_dsa_fused_cuda_forward_does_not_scan_standard_causal(monkeypatch):
    """GPU modeling must drop the generated causal mask without scanning it.

    HuggingFace ``create_causal_mask`` still does a packed-sequence ``.all()``
    host check. That is a separate HF-verbatim sync, not the DSA mask scan.
    """
    from veomni.ops.kernels.dsa import mask as mask_mod
    from veomni.utils.device import IS_NPU_AVAILABLE

    if IS_NPU_AVAILABLE:
        pytest.skip("NPU GLM indexer runs the eager row")

    def unexpected_scan(*args, **kwargs):
        pytest.fail("GLM fused CUDA forward must drop a marked standard causal mask without scanning")

    monkeypatch.setattr(mask_mod, "is_standard_causal_mask", unexpected_scan)
    config = _tiny_config()
    device = get_device_type()
    model = _build_ours(config).to(device)
    model.eval()
    input_ids = torch.randint(3, config.vocab_size, (2, 8), device=device)
    attn_spy = _FusedAttentionSpy()
    indexer_spy = _FusedIndexerSpy(config.index_topk)
    model.model.layers[0].self_attn.veomni_dsa_attention = attn_spy
    model.model.layers[0].self_attn.indexer.veomni_dsa_indexer = indexer_spy
    model(input_ids=input_ids, use_cache=False)
    assert attn_spy.kwargs is not None and attn_spy.kwargs["attention_mask"] is None
    assert indexer_spy.kwargs is not None and indexer_spy.kwargs["attention_mask"] is None


def test_glm_moe_dsa_eager_dropout_train_eval_seed_and_grads():
    config = _tiny_config()
    config.attention_dropout = 0.5
    model = _build_ours(config)
    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    model.train()
    torch.manual_seed(1)
    train_a = model(input_ids=input_ids, use_cache=False).logits
    torch.manual_seed(2)
    train_b = model(input_ids=input_ids, use_cache=False).logits
    assert not torch.allclose(train_a, train_b)
    model.eval()
    with torch.no_grad():
        torch.manual_seed(1)
        eval_a = model(input_ids=input_ids, use_cache=False).logits
        torch.manual_seed(2)
        eval_b = model(input_ids=input_ids, use_cache=False).logits
    torch.testing.assert_close(eval_a, eval_b)
    model.train()
    torch.manual_seed(3)
    logits = model(input_ids=input_ids, use_cache=False).logits
    grads = torch.autograd.grad(
        logits.sum(),
        [param for param in model.parameters() if param.requires_grad],
        allow_unused=True,
    )
    assert any(grad is not None and grad.abs().sum() > 0 for grad in grads)


def test_glm_moe_dsa_eager_output_attentions_matches_hf():
    torch.manual_seed(0)
    config = _tiny_config()
    hf = _build_hf(config)
    ours = _build_ours(config)
    ours.load_state_dict(hf.state_dict())
    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    hf_out = hf(input_ids=input_ids, use_cache=False, output_attentions=True)
    ours_out = ours(input_ids=input_ids, use_cache=False, output_attentions=True)
    assert ours_out.attentions is not None and ours_out.attentions != ()
    assert len(ours_out.attentions) == config.num_hidden_layers
    assert len(hf_out.attentions) == config.num_hidden_layers
    for ours_weights, hf_weights in zip(ours_out.attentions, hf_out.attentions, strict=True):
        assert ours_weights.shape == hf_weights.shape
        torch.testing.assert_close(ours_weights, hf_weights, atol=EAGER_ATOL, rtol=EAGER_RTOL)


def test_glm_moe_dsa_fused_rejects_output_attentions():
    from veomni.utils.device import IS_NPU_AVAILABLE

    if IS_NPU_AVAILABLE:
        pytest.skip("NPU GLM indexer runs the eager row")
    config = _tiny_config()
    model = _build_ours(config)
    model.model.layers[0].self_attn.veomni_dsa_attention = _FusedAttentionSpy()
    with pytest.raises(ValueError, match="output_attentions=True"):
        model(input_ids=torch.randint(3, config.vocab_size, (2, 8)), use_cache=False, output_attentions=True)


def test_glm_moe_dsa_fused_rejects_packed_position_ids():
    from veomni.utils.device import IS_NPU_AVAILABLE

    if IS_NPU_AVAILABLE:
        pytest.skip("NPU GLM indexer runs the eager row")
    config = _tiny_config()
    model = _build_ours(config).eval()
    attn_spy = _FusedAttentionSpy()
    indexer_spy = _FusedIndexerSpy(config.index_topk)
    model.model.layers[0].self_attn.veomni_dsa_attention = attn_spy
    model.model.layers[0].self_attn.indexer.veomni_dsa_indexer = indexer_spy
    input_ids = torch.randint(3, config.vocab_size, (1, 8))
    position_ids = torch.tensor([[0, 1, 0, 1, 0, 1, 0, 1]])
    with pytest.raises(ValueError, match="eager implementation"):
        model(input_ids=input_ids, position_ids=position_ids, use_cache=False)
    assert attn_spy.kwargs is None
    assert indexer_spy.kwargs is None


def test_glm_moe_dsa_fused_rejects_gapped_position_ids():
    from veomni.utils.device import IS_NPU_AVAILABLE

    if IS_NPU_AVAILABLE:
        pytest.skip("NPU GLM indexer runs the eager row")
    config = _tiny_config()
    model = _build_ours(config).eval()
    attn_spy = _FusedAttentionSpy()
    indexer_spy = _FusedIndexerSpy(config.index_topk)
    model.model.layers[0].self_attn.veomni_dsa_attention = attn_spy
    model.model.layers[0].self_attn.indexer.veomni_dsa_indexer = indexer_spy
    input_ids = torch.randint(3, config.vocab_size, (1, 4))
    position_ids = torch.tensor([[0, 1, 4, 5]])
    with pytest.raises(ValueError, match="eager implementation"):
        model(input_ids=input_ids, position_ids=position_ids, use_cache=False)
    assert attn_spy.kwargs is None
    assert indexer_spy.kwargs is None


_TOY_CONFIG = Path(__file__).resolve().parents[2] / "toy_config" / "glm_moe_dsa_toy"


@pytest.fixture
def build_toy():
    def build(init_device):
        return build_foundation_model(
            config_path=str(_TOY_CONFIG),
            weights_path=None,
            torch_dtype="float32",
            init_device=init_device,
            ops_implementation=make_eager_ops_config(),
        )

    yield build


def _sparse_layers(config):
    return [i for i, layer_type in enumerate(config.mlp_layer_types) if layer_type == "sparse"]


def test_glm_moe_dsa_ep_plan_owns_only_the_routed_experts_of_sparse_layers(build_toy):
    """Dense-MLP layers have no experts to shard."""
    model = build_toy("meta")
    sparse_layers = _sparse_layers(model.config)
    assert 0 < len(sparse_layers) < model.config.num_hidden_layers

    owners = model.get_parallel_plan().get_extra_parallel_fsdp_no_shard_info(model, "ep")
    assert sorted(owners) == [f"model.layers.{i}.mlp.experts" for i in sparse_layers]


def test_glm_moe_dsa_moe_block_reports_router_indices_to_the_monitor(build_toy):
    model = build_toy("cpu")
    config = model.config
    sparse_layers = _sparse_layers(config)

    monitor = MoERouterMonitor(num_experts=config.n_routed_experts)
    assert attach_moe_router_monitor(model, monitor) == len(sparse_layers)

    moe = model.model.layers[sparse_layers[0]].mlp
    generator = torch.Generator().manual_seed(0)
    moe.load_state_dict({name: torch.randn(t.shape, generator=generator) for name, t in moe.state_dict().items()})

    num_tokens = 5
    set_active_monitor(monitor)
    try:
        moe(torch.randn(1, num_tokens, config.hidden_size, generator=generator))
        counts = monitor._stack_and_reduce()
    finally:
        set_active_monitor(None)

    assert counts.shape == (len(sparse_layers), config.n_routed_experts)
    assert counts[0].sum().item() == num_tokens * config.num_experts_per_tok


def test_glm_moe_dsa_generate_static_cache_matches_hf():
    """``generate(..., cache_implementation='static')`` matches HF 5.27.0 bitwise."""
    torch.manual_seed(0)
    config = _tiny_config()
    hf = _build_hf(config).eval()
    ours = _build_ours(config).eval()
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, config.vocab_size, (1, 5))
    with torch.no_grad():
        hf_ids = hf.generate(input_ids, max_new_tokens=3, do_sample=False, cache_implementation="static")
        ours_ids = ours.generate(input_ids, max_new_tokens=3, do_sample=False, cache_implementation="static")
    assert torch.equal(hf_ids, ours_ids)


def test_glm_moe_dsa_packed_empty_cache_batch_isolation():
    """Batch>1 packed inputs with an empty cache and attention_mask=None keep documents isolated."""
    from transformers import DynamicCache

    torch.manual_seed(0)
    config = _tiny_config()
    model = _build_ours(config).eval()

    # Mutate document 1 while holding document 2 fixed so causal attention would leak if isolation failed.
    ids_a = torch.tensor([[1, 2, 3, 10, 11], [4, 5, 6, 20, 21]])
    ids_b = torch.tensor([[30, 31, 32, 10, 11], [40, 41, 42, 20, 21]])
    pos = torch.tensor([[0, 1, 2, 0, 1], [0, 1, 2, 0, 1]])
    cu_seq_lens_q = torch.tensor([0, 3, 5, 8, 10], dtype=torch.int32)
    with torch.no_grad():
        logits_doc2 = model(input_ids=ids_a[:, 3:], position_ids=pos[:, 3:], use_cache=False).logits
        for attention_mask in (None, torch.ones_like(ids_a)):
            logits_a = model(
                input_ids=ids_a,
                attention_mask=attention_mask,
                position_ids=pos,
                cu_seq_lens_q=cu_seq_lens_q,
                cache=DynamicCache(config=config),
                use_cache=True,
            ).logits
            logits_b = model(
                input_ids=ids_b,
                attention_mask=attention_mask,
                position_ids=pos,
                cu_seq_lens_q=cu_seq_lens_q,
                cache=DynamicCache(config=config),
                use_cache=True,
            ).logits
            torch.testing.assert_close(logits_a[:, 3:], logits_b[:, 3:], atol=EAGER_ATOL, rtol=EAGER_RTOL)
            torch.testing.assert_close(logits_a[:, 3:], logits_doc2, atol=EAGER_ATOL, rtol=EAGER_RTOL)
