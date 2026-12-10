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

from __future__ import annotations

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

from tests.models.compare import eager_ops_config
from veomni.models.configuration_base import as_veomni_config
from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextModel


def _tiny_qwen4_text_config() -> Qwen4ExpTextConfig:
    cfg = Qwen4ExpTextConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=2,
        eos_token_id=1,
        output_gate_type="sigmoid",
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=2,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.5,
            "rope_theta": 10000.0,
            "rope_type": "default",
        },
        partial_rotary_factor=0.5,
        attention_dropout=0.0,
        use_cache=True,
    )
    as_veomni_config(cfg, validate=False)._set_ops_implementation(eager_ops_config())
    return cfg


def _init_deterministic_model(cfg: Qwen4ExpTextConfig) -> Qwen4ExpTextModel:
    torch.manual_seed(42)
    model = Qwen4ExpTextModel(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.02)
    return model


def test_external_ple_embeddings_matches_internal():
    cfg = _tiny_qwen4_text_config()
    model = _init_deterministic_model(cfg)
    input_ids = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=torch.long)

    with torch.no_grad():
        ref = model(input_ids=input_ids, use_cache=False)

        inputs_embeds = model.embed_tokens(input_ids)
        ple_emb = model.layers[1].ple.ple_embedding(
            input_ids,
            None,
            output_dtype=inputs_embeds.dtype,
        )
        # Replace embed_tokens & internal ple_embedding with Identity to guarantee
        # external ple_embeddings_by_layer is actually used (no reverse_embedding).
        model.embed_tokens = torch.nn.Identity()
        model.layers[1].ple.ple_embedding = torch.nn.Identity()
        out = model(
            inputs_embeds=inputs_embeds,
            ple_embeddings_by_layer={1: ple_emb},
            use_cache=False,
        )

    assert torch.allclose(out.last_hidden_state, ref.last_hidden_state, atol=0.0, rtol=0.0)


def test_return_pre_mixer_hidden_states():
    cfg = _tiny_qwen4_text_config()
    model = _init_deterministic_model(cfg)
    input_ids = torch.tensor([[5, 6, 7, 8, 9, 10]], dtype=torch.long)

    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            use_cache=False,
            return_pre_mixer_hidden_states=True,
        )

    assert out.pre_mixer_hidden_states is not None
    assert out.pre_mixer_hidden_states.shape == (1, 6, cfg.hc_count * cfg.hidden_size)
    recomputed = model.hyper_connection_mixer(out.pre_mixer_hidden_states)
    assert torch.allclose(recomputed, out.last_hidden_state, atol=0.0, rtol=0.0)


def test_prefill_and_decode_cache_parity():
    cfg = _tiny_qwen4_text_config()
    model = _init_deterministic_model(cfg)
    input_ids = torch.tensor([[11, 22, 33, 44, 55, 66, 77, 88, 99, 100]], dtype=torch.long)

    with torch.no_grad():
        full_out = model(input_ids=input_ids, use_cache=False).last_hidden_state

        cache = DynamicCache(config=cfg)
        prefill_out = model(
            input_ids=input_ids[:, :6],
            past_key_values=cache,
            use_cache=True,
        ).last_hidden_state
        assert torch.allclose(prefill_out, full_out[:, :6], atol=1e-4, rtol=1e-4)

        decode_steps = []
        for pos in range(6, input_ids.shape[1]):
            step_out = model(
                input_ids=input_ids[:, pos : pos + 1],
                past_key_values=cache,
                use_cache=True,
            ).last_hidden_state
            decode_steps.append(step_out)
        decoded = torch.cat(decode_steps, dim=1)
        assert torch.allclose(decoded, full_out[:, 6:], atol=1e-4, rtol=1e-4)


def test_cached_qsa_batched_packed_rejection_ple_source_guard_and_empty_lookup_grad():
    import pytest

    cfg = _tiny_qwen4_text_config()
    model = _init_deterministic_model(cfg)
    model.train()

    # 1. Batched (B=2) cached QSA prefill + decode matches uncached forward once compression blocks are complete.
    input_ids_b2 = torch.tensor(
        [[11, 22, 33, 44, 55, 66, 77, 88], [15, 25, 35, 45, 55, 65, 75, 85]],
        dtype=torch.long,
    )
    with torch.no_grad():
        full_b2 = model(input_ids=input_ids_b2, use_cache=False).last_hidden_state
        cache_b2 = DynamicCache(config=cfg)
        prefill_b2 = model(input_ids=input_ids_b2[:, :6], past_key_values=cache_b2, use_cache=True).last_hidden_state
        dec1_b2 = model(input_ids=input_ids_b2[:, 6:7], past_key_values=cache_b2, use_cache=True).last_hidden_state
        dec2_b2 = model(input_ids=input_ids_b2[:, 7:8], past_key_values=cache_b2, use_cache=True).last_hidden_state
        assert torch.allclose(torch.cat([prefill_b2, dec1_b2, dec2_b2], dim=1), full_b2, atol=1e-4, rtol=1e-4)

    # 2. Packed multi-segment cached QSA request raises NotImplementedError before mutating cache.
    def _clone_state(obj: object) -> object:
        if isinstance(obj, torch.Tensor):
            return obj.clone()
        if isinstance(obj, list):
            return [_clone_state(x) for x in obj]
        if isinstance(obj, tuple):
            return tuple(_clone_state(x) for x in obj)
        if isinstance(obj, dict):
            return {k: _clone_state(v) for k, v in obj.items()}
        return obj

    def _assert_state_equal(before: object, after: object, path: str = "cache") -> None:
        assert type(before) is type(after), f"{path}: type changed {type(before)} -> {type(after)}"
        if isinstance(before, torch.Tensor):
            assert torch.equal(before, after), f"{path}: tensor mutated"
        elif isinstance(before, (list, tuple)):
            assert len(before) == len(after), f"{path}: length changed {len(before)} -> {len(after)}"
            for i, (b, a) in enumerate(zip(before, after)):
                _assert_state_equal(b, a, f"{path}[{i}]")
        elif isinstance(before, dict):
            assert set(before.keys()) == set(after.keys()), f"{path}: keys changed"
            for k in before:
                _assert_state_equal(before[k], after[k], f"{path}.{k}")
        else:
            assert before == after, f"{path}: value changed {before!r} -> {after!r}"

    def _snapshot_cache(cache: DynamicCache) -> dict[str, object]:
        return {
            "seq_length": cache.get_seq_length(),
            "position_ids": _clone_state(getattr(cache, "position_ids", None)),
            "ple_sources": _clone_state(getattr(cache, "_qwen4_ple_sources", {})),
            "layers": [_clone_state(vars(layer)) for layer in cache.layers],
        }

    def _assert_cache_unchanged(before: dict[str, object], after: dict[str, object]) -> None:
        _assert_state_equal(before, after)

    qsa_layer = next(layer.self_attn for layer in model.layers if hasattr(layer, "self_attn"))
    packed_cache = DynamicCache(config=cfg)
    h = torch.randn(1, 4, cfg.hidden_size)
    pos = torch.arange(4, dtype=torch.long).view(1, 1, 4).expand(3, 1, 4)
    pos_emb = model.rotary_emb(h, pos)
    with pytest.raises(NotImplementedError, match="packed multi-segment"):
        qsa_layer.indexer(
            h,
            position_embeddings=pos_emb,
            attention_mask=None,
            past_key_values=packed_cache,
            packed_seq_lens=[2, 2],
        )

    # Model-level rejection: packed multi-segment request on a reused cache leaves cache completely intact.
    with torch.no_grad():
        reused_cache = DynamicCache(config=cfg)
        prefill_1 = model(
            input_ids=input_ids_b2[:1, :6], past_key_values=reused_cache, use_cache=True
        ).last_hidden_state
        before_packed = _snapshot_cache(reused_cache)
        with pytest.raises(NotImplementedError, match="packed multi-segment"):
            model(
                input_ids=input_ids_b2[:1, 6:8],
                past_key_values=reused_cache,
                use_cache=True,
                packed_seq_lens=[1, 1],
            )
        _assert_cache_unchanged(before_packed, _snapshot_cache(reused_cache))
        with pytest.raises(NotImplementedError, match="packed multi-segment"):
            model(
                input_ids=input_ids_b2[:1, 6:8],
                past_key_values=reused_cache,
                use_cache=True,
                cu_seq_lens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
            )
        _assert_cache_unchanged(before_packed, _snapshot_cache(reused_cache))
        # Valid decode after rejected requests still matches full uncached output.
        dec_after_reject = model(
            input_ids=input_ids_b2[:1, 6:7],
            past_key_values=reused_cache,
            use_cache=True,
        ).last_hidden_state
        assert torch.allclose(prefill_1, full_b2[:1, :6], atol=1e-4, rtol=1e-4)
        assert torch.allclose(dec_after_reject, full_b2[:1, 6:7], atol=1e-4, rtol=1e-4)

    # 3. Switching between external and internal PLE sources on the same cache is rejected before any cache mutation.
    ple_layer = model.layers[1].ple
    ple_cache = DynamicCache(config=cfg)
    ext = torch.zeros(1, 4, cfg.ple_embed_dim)
    ple_h = torch.zeros(1, 4, cfg.hc_count * cfg.hidden_size)
    with torch.no_grad():
        ple_layer(ple_h, input_ids=None, past_key_values=ple_cache, ple_embeddings=ext)
    with pytest.raises(ValueError, match="cannot switch between 'external' and 'internal'"):
        ple_layer(ple_h, input_ids=input_ids_b2[:1, :4], past_key_values=ple_cache, ple_embeddings=None)

    # Model-level rejection across multiple PLE layers (layers 1 and 2, with earlier layer 0 and QSA layer 3).
    cfg_two_ple = _tiny_qwen4_text_config()
    cfg_two_ple.ple_layer_ids = [2, 3]
    model_two_ple = _init_deterministic_model(cfg_two_ple)
    with torch.no_grad():
        ids_1 = input_ids_b2[:1, :8]
        full_two_ple = model_two_ple(input_ids=ids_1, use_cache=False).last_hidden_state
        ext_ple_all = {
            idx: model_two_ple.layers[idx].ple.ple_embedding(ids_1, None, output_dtype=full_two_ple.dtype)
            for idx in (1, 2)
        }
        embeds_all = model_two_ple.embed_tokens(ids_1)
        model_ple_cache = DynamicCache(config=cfg_two_ple)
        model_two_ple(
            inputs_embeds=embeds_all[:, :6],
            ple_embeddings_by_layer={idx: val[:, :6] for idx, val in ext_ple_all.items()},
            past_key_values=model_ple_cache,
            use_cache=True,
        )
        before_switch = _snapshot_cache(model_ple_cache)
        # Switching all PLE layers from external -> internal is rejected before any cache mutation.
        with pytest.raises(ValueError, match="cannot switch between 'external' and 'internal'"):
            model_two_ple(
                input_ids=ids_1[:, 6:7],
                past_key_values=model_ple_cache,
                use_cache=True,
            )
        _assert_cache_unchanged(before_switch, _snapshot_cache(model_ple_cache))
        # Switching only a later PLE layer (layer 2) also leaves earlier layers' cache state untouched.
        with pytest.raises(ValueError, match="PLE layer 2 cannot switch between 'external' and 'internal'"):
            model_two_ple(
                inputs_embeds=embeds_all[:, 6:7],
                ple_input_ids=ids_1[:, 6:7],
                ple_embeddings_by_layer={1: ext_ple_all[1][:, 6:7]},
                past_key_values=model_ple_cache,
                use_cache=True,
            )
        _assert_cache_unchanged(before_switch, _snapshot_cache(model_ple_cache))
        # Retry with valid external PLE embeddings succeeds with exact parity.
        valid_step = model_two_ple(
            inputs_embeds=embeds_all[:, 6:7],
            ple_embeddings_by_layer={idx: val[:, 6:7] for idx, val in ext_ple_all.items()},
            past_key_values=model_ple_cache,
            use_cache=True,
        ).last_hidden_state
        assert torch.allclose(valid_step, full_two_ple[:, 6:7], atol=1e-4, rtol=1e-4)

    # 4. Empty local lookup on a trainable PLE table retains a zero-valued autograd edge.
    ngram_mod = ple_layer.ple_embedding
    empty_ids = torch.empty(0, dtype=torch.long)
    out_empty = ngram_mod._lookup_local_rows(empty_ids, empty_ids)
    assert out_empty.shape == (0, ngram_mod.ngram_embedding["shard_0"].weight.shape[1])
    assert out_empty.requires_grad


def test_decode_cpu_and_eager_bypasses_hub_triton_wrappers(monkeypatch):
    import functools
    import inspect

    from veomni.models.transformers.qwen4_exp import modeling_qwen4_exp

    raw_recurrent = inspect.unwrap(modeling_qwen4_exp.torch_recurrent_gated_delta_rule)
    raw_conv_update = inspect.unwrap(modeling_qwen4_exp.causal_conv1d_update)

    @functools.wraps(raw_recurrent)
    def _boom_recurrent(*args, **kwargs):
        raise ValueError("Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)")

    @functools.wraps(raw_conv_update)
    def _boom_conv_update(*args, **kwargs):
        raise ValueError("CUDA causal_conv1d_update called on CPU")

    monkeypatch.setattr(modeling_qwen4_exp, "torch_recurrent_gated_delta_rule", _boom_recurrent)
    monkeypatch.setattr(modeling_qwen4_exp, "causal_conv1d_update", _boom_conv_update)

    cfg = _tiny_qwen4_text_config()
    model = _init_deterministic_model(cfg)
    input_ids = torch.tensor([[11, 22, 33, 44, 55, 66, 77, 88]], dtype=torch.long)
    with torch.no_grad():
        full_out = model(input_ids=input_ids, use_cache=False).last_hidden_state
        cache = DynamicCache(config=cfg)
        prefill = model(input_ids=input_ids[:, :6], past_key_values=cache, use_cache=True).last_hidden_state
        dec1 = model(input_ids=input_ids[:, 6:7], past_key_values=cache, use_cache=True).last_hidden_state
        dec2 = model(input_ids=input_ids[:, 7:8], past_key_values=cache, use_cache=True).last_hidden_state
        assert torch.allclose(torch.cat([prefill, dec1, dec2], dim=1), full_out, atol=1e-4, rtol=1e-4)
