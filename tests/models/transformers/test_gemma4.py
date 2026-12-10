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

"""Gemma 4 text eager, soft-cap, proportional RoPE, cached decode, and shared-KV tests.

Direct-import the generated CausalLM. Compare a toy model against Hugging Face.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4ForCausalLM as HFGemma4ForCausalLM,
)
from transformers.models.gemma4.modeling_gemma4 import (
    apply_rotary_pos_emb as hf_apply_rotary_pos_emb,
)

from tests.models.compare import (
    assert_eager_matches_hf,
    eager_ops_config,
    named_trainable,
)
from tests.models.tiny_configs import tiny_gemma4_text_config as _tiny_config
from tests.ops.tol import EAGER_ATOL, EAGER_GRAD_ATOL, EAGER_GRAD_RTOL, EAGER_RTOL


def _build_ours(config: Gemma4TextConfig, ops: SimpleNamespace | None = None):
    from veomni.models.transformers.gemma4.modeling_gemma4 import (
        Gemma4ForCausalLM,
    )

    ops = ops if ops is not None else eager_ops_config()
    config._set_ops_implementation(ops)
    return Gemma4ForCausalLM(config)


def _shared_kv_config() -> Gemma4TextConfig:
    """Eight layers whose last two reuse the KV of the two storing layers.

    ``kv_sharing_modes`` is derived from ``num_kv_shared_layers`` and requires a
    producer of every layer type before the cut, which the default 5:1 toy of six
    layers cannot provide (its only full-attention layer is the last one).
    """
    layer_types = ["sliding_attention"] * 3 + ["full_attention"] + ["sliding_attention"] * 3 + ["full_attention"]
    return _tiny_config(layer_types=layer_types, num_kv_shared_layers=2)


def test_gemma4_eager_matches_hf():
    torch.manual_seed(0)
    config = _tiny_config(final_logit_softcapping=None)
    hf = HFGemma4ForCausalLM(config)
    ours = _build_ours(config)
    assert ours.model.layers[0].input_layernorm.veomni_rms_norm.variant == "deepseek_v4"
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    assert_eager_matches_hf(hf, ours, input_ids=input_ids, logits_equal=True)


def test_gemma4_eager_matches_hf_softcap():
    """Softcap-on labeled path keeps logits. The helper sees `logits=`, not fused hidden+weight."""
    torch.manual_seed(1)
    config = _tiny_config(final_logit_softcapping=30.0)
    hf = HFGemma4ForCausalLM(config)
    ours = _build_ours(config)
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    hf_logits = hf(input_ids=input_ids, use_cache=False).logits
    ours_logits = ours(input_ids=input_ids, use_cache=False).logits
    torch.testing.assert_close(ours_logits, hf_logits, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    labels = input_ids.clone()
    hf_out = hf(input_ids=input_ids, labels=labels, use_cache=False)
    ours_out = ours(input_ids=input_ids, labels=labels, use_cache=False)
    torch.testing.assert_close(ours_out.loss, hf_out.loss, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    assert ours_out.logits is not None
    torch.testing.assert_close(ours_out.logits, hf_out.logits, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    hf_out.loss.backward()
    ours_out.loss.backward()
    hf_grads = named_trainable(hf)
    ours_grads = named_trainable(ours)
    assert hf_grads.keys() == ours_grads.keys()
    for name, param in hf_grads.items():
        if param.grad is None:
            assert ours_grads[name].grad is None, name
            continue
        assert ours_grads[name].grad is not None, name
        torch.testing.assert_close(
            ours_grads[name].grad,
            param.grad,
            atol=EAGER_GRAD_ATOL,
            rtol=EAGER_GRAD_RTOL,
            msg=name,
        )


def test_gemma4_structure_binds_per_layer_geometry():
    config = _tiny_config()
    ours = _build_ours(config)
    sliding, full = ours.model.layers[0], ours.model.layers[-1]

    # per-layer head_dim and KV head count resolved through `per_layer_config`
    assert (sliding.self_attn.head_dim, full.self_attn.head_dim) == (16, 32)
    assert sliding.self_attn.num_key_value_groups == 2
    assert full.self_attn.num_key_value_groups == 4
    # `attention_k_eq_v` drops `v_proj` on full-attention layers only
    assert sliding.self_attn.v_proj is not None
    assert full.self_attn.v_proj is None
    # `q_norm` / `k_norm` replace the `1/sqrt(d)` scaling
    assert sliding.self_attn.scaling == 1.0
    # op bindings: offset-0 fp32 norm, full-channel rope, GeGLU dense MLP, standard MoE
    assert sliding.self_attn.v_norm.veomni_rms_norm.variant == "unweighted"
    assert sliding.self_attn.veomni_rope.variant == "full"
    assert sliding.mlp.veomni_gated_mlp.variant == "geglu"
    assert sliding.experts.veomni_moe.variant == "standard"
    assert sliding.router.norm.veomni_rms_norm.variant == "unweighted"
    # `layer_scalar` is a persistent buffer, so the checkpoint carries one per layer
    assert len([k for k in ours.state_dict() if k.endswith("layer_scalar")]) == config.num_hidden_layers


def test_gemma4_proportional_rope_matches_hf():
    """Proportional RoPE returns a `head_dim`-wide table padded with zeros; only 25% rotates."""
    config = _tiny_config()
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4TextRotaryEmbedding as HFGemma4TextRotaryEmbedding,
    )

    from veomni.models.transformers.gemma4.modeling_gemma4 import (
        Gemma4TextRotaryEmbedding,
    )
    from veomni.ops import VeomniOp

    hf_rope = HFGemma4TextRotaryEmbedding(config)
    ours_rope = Gemma4TextRotaryEmbedding(config)
    for layer_type in sorted(set(config.layer_types)):
        hf_inv = getattr(hf_rope, f"{layer_type}_inv_freq")
        our_inv = getattr(ours_rope, f"{layer_type}_inv_freq")
        torch.testing.assert_close(our_inv, hf_inv, atol=0, rtol=0, msg=layer_type)
        assert our_inv.numel() == config.per_layer_config[layer_type].head_dim // 2

    rope_full = VeomniOp("rope", "full", "eager")
    position_ids = torch.arange(0, 7).unsqueeze(0)
    for layer_type in sorted(set(config.layer_types)):
        head_dim = config.per_layer_config[layer_type].head_dim
        # HF rotates `[batch, seq, heads, head]`, the rope rows `[batch, heads, seq, head]`
        q = torch.randn(2, 7, 3, head_dim)
        k = torch.randn(2, 7, 3, head_dim)
        cos, sin = ours_rope(torch.zeros(2, 7, 1), position_ids, layer_type)

        q_hf = hf_apply_rotary_pos_emb(q, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        k_hf = hf_apply_rotary_pos_emb(k, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        q_our, k_our = rope_full(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
        torch.testing.assert_close(q_our, q_hf, atol=EAGER_ATOL, rtol=EAGER_RTOL, msg=layer_type)
        torch.testing.assert_close(k_our, k_hf, atol=EAGER_ATOL, rtol=EAGER_RTOL, msg=layer_type)

        # `rotate_half` pairs `(i, i + head_dim // 2)`, so the un-rotated channels are those
        # whose angle is zero -- not simply the second half.
        idle = (cos[0, 6].abs() == 1) & (sin[0, 6].abs() == 0)
        rope_angles = head_dim // 2 if layer_type == "sliding_attention" else int(0.25 * head_dim // 2)
        assert int((~idle).sum()) == 2 * rope_angles, (layer_type, idle)
        torch.testing.assert_close(
            q_our[:, :, :, idle.nonzero().flatten()],
            q.transpose(1, 2)[:, :, :, idle.nonzero().flatten()],
            atol=0,
            rtol=0,
            msg=layer_type,
        )


def test_gemma4_sliding_window_cached_decode_matches_hf():
    torch.manual_seed(0)
    config = _tiny_config()
    assert config.sliding_window == 8
    assert config.layer_types == ["sliding_attention"] * 5 + ["full_attention"]

    hf = HFGemma4ForCausalLM(config).eval()
    ours = _build_ours(config).eval()
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, config.vocab_size, (2, 10))
    prefill_ids = input_ids[:, :9]
    decode_ids = input_ids[:, 9:]

    with torch.no_grad():
        hf_prefill = hf(input_ids=prefill_ids, use_cache=True)
        ours_prefill = ours(input_ids=prefill_ids, use_cache=True)
        hf_decode = hf(input_ids=decode_ids, past_key_values=hf_prefill.past_key_values, use_cache=True)
        ours_decode = ours(input_ids=decode_ids, past_key_values=ours_prefill.past_key_values, use_cache=True)
        hf_full = hf(input_ids=input_ids, use_cache=False)
        ours_full = ours(input_ids=input_ids, use_cache=False)

    torch.testing.assert_close(ours_decode.logits, hf_decode.logits, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(hf_decode.logits, hf_full.logits[:, -1:], atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(ours_decode.logits, ours_full.logits[:, -1:], atol=EAGER_ATOL, rtol=EAGER_RTOL)


def test_gemma4_shared_kv_store_and_reuse_matches_hf():
    torch.manual_seed(2)
    config = _shared_kv_config()
    assert list(config.kv_sharing_modes) == [
        None,
        None,
        None,
        "store",
        None,
        "store",
        "reuse",
        "reuse",
    ]

    hf = HFGemma4ForCausalLM(config)
    ours = _build_ours(config)
    ours.load_state_dict(hf.state_dict())

    reuse_layer = ours.model.layers[-1]
    assert reuse_layer.self_attn.is_kv_shared_layer
    assert not hasattr(reuse_layer.self_attn, "k_proj")
    assert not hasattr(reuse_layer.self_attn, "v_proj")
    assert ours.model.layers[5].self_attn.store_full_length_kv

    input_ids = torch.randint(3, config.vocab_size, (2, 12))
    labels = input_ids.clone()
    # HF upstream bug: with shared KV and no PLE, `_maybe_slice_kv_shared_inputs` still slices
    # `per_layer_inputs` (None) because `logits_to_keep=0` counts as optimizable. Asking for
    # hidden states sets `can_optimize=False` and takes the untouched path.
    hf_out = hf(input_ids=input_ids, labels=labels, use_cache=False, output_hidden_states=True)
    ours_out = ours(input_ids=input_ids, labels=labels, use_cache=False)
    torch.testing.assert_close(ours_out.logits, hf_out.logits, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(ours_out.loss, hf_out.loss, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    hf_out.loss.backward()
    ours_out.loss.backward()
    hf_grads = named_trainable(hf)
    ours_grads = named_trainable(ours)
    assert hf_grads.keys() == ours_grads.keys()
    for name, param in hf_grads.items():
        if param.grad is None:
            assert ours_grads[name].grad is None, name
            continue
        assert ours_grads[name].grad is not None, name
        torch.testing.assert_close(
            ours_grads[name].grad,
            param.grad,
            atol=EAGER_GRAD_ATOL,
            rtol=EAGER_GRAD_RTOL,
            msg=name,
        )


def test_gemma4_rejects_per_layer_embeddings():
    """PLE has no VeOmni implementation; a config that asks for it must raise, not approximate."""
    config = _tiny_config()
    config.hidden_size_per_layer_input = 8
    with pytest.raises(NotImplementedError, match="Per-Layer Embeddings"):
        _build_ours(config)


def test_gemma4_softcap_rejects_fused_linear_cross_entropy():
    """Softcap is nonlinear in the logits, so a fused-linear-only CE backend cannot serve it.

    ``chunk_loss`` is the NPU default, and without this guard the failure would
    surface inside the kernel as "chunk_loss requires a nonempty weight" with no
    mention of the model or the softcap.
    """
    config = _tiny_config(final_logit_softcapping=30.0)
    ops = eager_ops_config()
    ops.cross_entropy_loss_implementation = "chunk_loss"
    with pytest.raises(ValueError, match="final_logit_softcapping"):
        _build_ours(config, ops)


def test_gemma4_softcap_accepts_logits_cross_entropy():
    config = _tiny_config(final_logit_softcapping=30.0)
    ours = _build_ours(config, eager_ops_config())
    assert ours.veomni_ce.impl == "eager"


def test_gemma4_derive_layer_types_matches_released_layout():
    """The 5:1 rule must reproduce the released 30-layer checkpoint's layer types.

    ``google/gemma-4-26B-A4B`` ships an explicit 30-entry ``layer_types`` whose
    full-attention layers are exactly 5, 11, 17, 23 and 29. A reduction to a
    shorter depth is only faithful if it uses the same rule, so the rule itself is
    pinned here rather than trusted.
    """
    from veomni.models.transformers.gemma4.configuration_gemma4 import derive_layer_types

    released = derive_layer_types(30)
    assert len(released) == 30
    assert [index for index, kind in enumerate(released) if kind == "full_attention"] == [5, 11, 17, 23, 29]
    # 6 layers keeps exactly one full-attention layer, the last one.
    assert derive_layer_types(6) == ["sliding_attention"] * 5 + ["full_attention"]


def _registered_config_class():
    """The class ``get_model_config`` actually uses for a released Gemma 4 text config.

    ``get_veomni_config_class`` (what ``tiny_gemma4_text_config`` goes through)
    builds an ad-hoc subclass whose ``__init__`` is the upstream one, so it does
    not see this module's ``from_dict`` override. Asserting against the registry
    entry is what pins the *training* path, which is the one that matters.

    ``MODEL_CONFIG_REGISTRY[key]`` is a factory, so the extra call yields the
    class itself -- the same value ``get_model_config`` assigns to ``config_class``.
    """
    from veomni.models.registry import MODEL_CONFIG_REGISTRY

    return MODEL_CONFIG_REGISTRY["gemma4_text"]()


def test_gemma4_registry_maps_released_text_config_to_local_class():
    """A config dir declaring ``gemma4_text`` must resolve to the class with the override."""
    from veomni.models.transformers.gemma4.configuration_gemma4 import Gemma4TextConfig

    assert _registered_config_class() is Gemma4TextConfig


def test_gemma4_config_depth_override_rebuilds_per_depth_state():
    """Overriding ``num_hidden_layers`` must rebuild ``layer_types`` and the per-layer geometry.

    Without ``from_dict`` folding the override into the constructor, the released
    30-entry list survives a 6-layer override and upstream raises
    ``ValueError: per_layer_config keys must be integer layer indices in the range
    [0, 6); got [11, 17, 23, 29]`` when the per-layer view is built.
    """
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig as HFGemma4TextConfig

    from veomni.models.transformers.gemma4.configuration_gemma4 import derive_layer_types

    released = _tiny_config(layer_types=derive_layer_types(30))
    assert released.num_hidden_layers == 30
    payload = released.to_dict()

    # Baseline: the upstream class validates derived per-layer indices against the
    # depth at construction time, so the stale released list is rejected outright.
    with pytest.raises(ValueError, match="keys must be integer layer indices"):
        HFGemma4TextConfig(**{**payload, "num_hidden_layers": 6})

    config = _registered_config_class().from_dict(payload, num_hidden_layers=6)

    assert config.num_hidden_layers == 6
    assert config.layer_types == derive_layer_types(6)
    assert len(config.layer_types) == 6
    # The per-layer view is rebuilt for the new depth, and the full-attention
    # layer still carries *this* model's wide geometry (32), not the 26B class
    # default (512): the geometry only exists inside the serialized
    # ``per_layer_config`` after ``to_dict()``, so re-deriving without carrying
    # it over would silently build a model with a different attention width.
    assert [index for index in range(6) if config.per_layer_config[index].head_dim == 32] == [5]
    assert config.per_layer_config[0].head_dim == 16
    assert config.per_layer_config[5].num_key_value_heads == 1


def test_gemma4_config_override_keeps_explicit_layer_types():
    """An explicit list of matching length is a deliberate layout, not a stale one."""
    from veomni.models.transformers.gemma4.configuration_gemma4 import derive_layer_types

    released = _tiny_config(layer_types=derive_layer_types(6))
    explicit = ["full_attention"] + ["sliding_attention"] * 5

    config = _registered_config_class().from_dict(released.to_dict(), layer_types=explicit, num_hidden_layers=6)

    assert config.layer_types == explicit
