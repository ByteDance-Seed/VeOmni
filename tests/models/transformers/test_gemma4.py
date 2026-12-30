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

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers.cache_utils import DynamicCache
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4ForCausalLM as HFGemma4ForCausalLM,
)
from transformers.models.gemma4.modeling_gemma4 import (
    apply_rotary_pos_emb as hf_apply_rotary_pos_emb,
)

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import (
    assert_eager_matches_hf,
    eager_ops_config,
    named_trainable,
)
from tests.models.tiny_configs import tiny_gemma4_text_config as _tiny_config
from tests.ops.tol import EAGER_ATOL, EAGER_GRAD_ATOL, EAGER_GRAD_RTOL, EAGER_RTOL
from tests.tools.common_utils import ieee_fp32_matmul
from tests.tools.training_utils import make_eager_ops_config
from veomni.models import build_config, build_foundation_model, get_model_class
from veomni.models.checkpoint.convert import (
    checkpoint_converter_should_skip_without_loading,
    get_checkpoint_tensor_converter,
    maybe_convert_fqn_to_index_mapping,
    parse_fqn_to_index_mapping_from_json,
    resolve_fqn_to_index_mapping_for_save,
)
from veomni.models.checkpoint.weights import load_model_weights
from veomni.utils.device import IS_CUDA_AVAILABLE, get_device_type


_CPU = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.fixture(autouse=True)
def _exact_fp32_matmul():
    """Keep fp32 HF parity tests on IEEE matmuls when the host enables TF32."""
    if not IS_CUDA_AVAILABLE:
        yield
        return
    with ieee_fp32_matmul():
        yield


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
    device = get_device_type()
    hf = HFGemma4ForCausalLM(config).to(device)
    ours = _build_ours(config).to(device)
    assert ours.model.layers[0].input_layernorm.veomni_rms_norm.variant == "deepseek_v4"
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, config.vocab_size, (2, 8), device=device)
    assert_eager_matches_hf(hf, ours, input_ids=input_ids, logits_equal=True)


def test_gemma4_eager_matches_hf_softcap():
    """Softcap-on labeled path keeps logits. The helper sees `logits=`, not fused hidden+weight."""
    torch.manual_seed(1)
    config = _tiny_config(final_logit_softcapping=30.0)
    device = get_device_type()
    hf = HFGemma4ForCausalLM(config).to(device)
    ours = _build_ours(config).to(device)
    ours.load_state_dict(hf.state_dict())

    _assert_softcap_parity(hf, ours)


def test_gemma4_mask_creation_uses_cache_without_deprecated_warning():
    import warnings

    torch.manual_seed(1)
    config = _tiny_config()
    device = get_device_type()
    model = _build_ours(config).eval().to(device)
    ids = torch.randint(3, config.vocab_size, (1, 4), device=device)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    assert not [
        warning
        for warning in caught
        if "create_masks_for_generate" in str(warning.message) and "past_key_values" in str(warning.message)
    ]


def test_gemma4_bf16_layer_scalar_keeps_hidden_dtype():
    """FSDP2 BF16 mixed precision leaves the persistent layer_scalar buffer in fp32."""
    torch.manual_seed(4)
    config = _tiny_config(final_logit_softcapping=None)
    device = get_device_type()
    model = _build_ours(config).eval().to(device)
    model.to(torch.bfloat16)
    for layer in model.model.layers:
        layer.layer_scalar = layer.layer_scalar.float()
    input_ids = torch.randint(3, config.vocab_size, (2, 8), device=device)
    out = model(input_ids=input_ids, labels=input_ids, use_cache=False)
    assert out.logits is None
    assert torch.isfinite(out.loss)


@_CPU
def test_gemma4_softcap_chunk_loss_matches_eager():
    """Gemma4 softcap can use chunk_loss without materializing full logits; loss/grads match eager."""
    torch.manual_seed(2)
    config = _tiny_config(final_logit_softcapping=30.0)
    eager = _build_ours(config)
    chunk_ops = eager_ops_config()
    chunk_ops.cross_entropy_loss_implementation = "chunk_loss"
    chunk = _build_ours(config, chunk_ops)
    chunk.load_state_dict(eager.state_dict())
    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    labels = input_ids.clone()
    labels[:, :2] = -100
    out_e = eager(input_ids=input_ids, labels=labels, use_cache=False)
    out_c = chunk(input_ids=input_ids, labels=labels, use_cache=False)
    assert out_e.logits is not None
    assert out_c.logits is None
    torch.testing.assert_close(out_c.loss, out_e.loss, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    out_e.loss.backward()
    out_c.loss.backward()
    eager_params = dict(eager.named_parameters())
    for name, param in chunk.named_parameters():
        ref = eager_params[name]
        if ref.grad is None:
            assert param.grad is None
        else:
            assert param.grad is not None
            torch.testing.assert_close(param.grad, ref.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@_CPU
def test_gemma4_softcap_ce_guard_rejects_liger_but_allows_chunk_loss():
    from veomni.models.transformers.gemma4.modeling_gemma4 import Gemma4ForCausalLM

    dummy = SimpleNamespace(config=SimpleNamespace(final_logit_softcapping=30.0))
    with pytest.raises(ValueError, match="liger_kernel"):
        Gemma4ForCausalLM._check_softcap_cross_entropy(dummy, "liger_kernel")
    Gemma4ForCausalLM._check_softcap_cross_entropy(dummy, "eager")
    Gemma4ForCausalLM._check_softcap_cross_entropy(dummy, "chunk_loss")
    dummy.config.final_logit_softcapping = None
    Gemma4ForCausalLM._check_softcap_cross_entropy(dummy, "liger_kernel")


@_CPU
def test_gemma4_softcap_chunk_loss_matches_eager_with_activation_checkpointing():
    torch.manual_seed(3)
    config = _tiny_config(final_logit_softcapping=30.0)
    eager = _build_ours(config)
    chunk_ops = eager_ops_config()
    chunk_ops.cross_entropy_loss_implementation = "chunk_loss"
    chunk = _build_ours(config, chunk_ops)
    chunk.load_state_dict(eager.state_dict())
    chunk.activation_checkpointing_enable({})
    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    labels = input_ids.clone()
    labels[:, :2] = -100
    out_e = eager(input_ids=input_ids, labels=labels, use_cache=False)
    out_c = chunk(input_ids=input_ids, labels=labels, use_cache=False)
    torch.testing.assert_close(out_c.loss, out_e.loss, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    out_e.loss.backward()
    out_c.loss.backward()
    eager_params = dict(eager.named_parameters())
    for name, param in chunk.named_parameters():
        ref = eager_params[name]
        if ref.grad is None:
            assert param.grad is None, name
        else:
            assert param.grad is not None, name
            torch.testing.assert_close(param.grad, ref.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@_CPU
def test_gemma4_softcap_chunk_loss_return_log_probs_and_distill_contract():
    torch.manual_seed(4)
    config = _tiny_config(final_logit_softcapping=30.0)
    eager = _build_ours(config)
    chunk_ops = eager_ops_config()
    chunk_ops.cross_entropy_loss_implementation = "chunk_loss"
    chunk = _build_ours(config, chunk_ops)
    chunk.load_state_dict(eager.state_dict())
    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    labels = input_ids.clone()
    labels[:, :2] = -100

    out_e = eager(input_ids=input_ids, labels=labels, use_cache=False, return_log_probs=True)
    out_c = chunk(input_ids=input_ids, labels=labels, use_cache=False, return_log_probs=True)
    assert out_c.logits is None and out_c.loss is None
    torch.testing.assert_close(out_c.log_probs, out_e.log_probs, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(out_c.entropy, out_e.entropy, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    teacher_ids = torch.zeros(2, 8, 2, dtype=torch.long)
    teacher_log_probs = torch.zeros(2, 8, 2)
    with pytest.raises(NotImplementedError, match="distillation or logits bias"):
        chunk(
            input_ids=input_ids,
            labels=labels,
            use_cache=False,
            return_log_probs=True,
            teacher_topk_ids=teacher_ids,
            teacher_topk_log_probs=teacher_log_probs,
        )
    with pytest.raises(NotImplementedError, match="softcapping is not supported with distillation"):
        chunk(
            input_ids=input_ids,
            labels=labels,
            use_cache=False,
            teacher_topk_ids=teacher_ids,
            teacher_topk_log_probs=teacher_log_probs,
        )


@_CPU
@pytest.mark.parametrize("softcap", [30.0, None], ids=["softcap", "no-softcap"])
def test_gemma4_lora_wrapped_lm_head_rejected_for_fused_linear_loss(softcap):
    from veomni.lora import LoraLinear

    torch.manual_seed(6)
    config = _tiny_config(final_logit_softcapping=softcap)
    chunk_ops = eager_ops_config()
    chunk_ops.cross_entropy_loss_implementation = "chunk_loss"
    model = _build_ours(config, chunk_ops)
    model.lm_head = LoraLinear(model.lm_head, "default", r=2, lora_alpha=4)
    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    labels = input_ids.clone()
    labels[:, :2] = -100
    with pytest.raises(NotImplementedError, match="LoRA-wrapped lm_head"):
        model(input_ids=input_ids, labels=labels, use_cache=False)


@_CPU
def test_gemma4_lora_wrapped_lm_head_works_with_softcap_eager_logits_path():
    from veomni.lora import LoraLinear

    torch.manual_seed(7)
    config = _tiny_config(final_logit_softcapping=30.0)
    model = _build_ours(config, eager_ops_config())
    model.lm_head = LoraLinear(model.lm_head, "default", r=2, lora_alpha=4)
    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    labels = input_ids.clone()
    labels[:, :2] = -100
    out = model(input_ids=input_ids, labels=labels, use_cache=False)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert model.lm_head.lora_B["default"].weight.grad is not None


def _assert_softcap_parity(hf, ours):
    device = next(hf.parameters()).device
    input_ids = torch.randint(3, hf.config.vocab_size, (2, 8), device=device)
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


@_CPU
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
    assert sliding.self_attn.v_norm.veomni_rms_norm.variant == "gemma4"
    assert sliding.self_attn.veomni_rope.variant == "full"
    assert sliding.mlp.veomni_gated_mlp.variant == "geglu"
    assert sliding.experts.veomni_moe.variant == "standard"
    assert sliding.router.norm.veomni_rms_norm.variant == "gemma4"
    # `layer_scalar` is a persistent buffer, so the checkpoint carries one per layer
    assert len([k for k in ours.state_dict() if k.endswith("layer_scalar")]) == config.num_hidden_layers
    # Expert projections participate in the text model's EP plan.
    assert "layers.*.experts.down_proj" in ours.model.get_parallel_plan().extra_parallel_plan["ep"]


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

    device = get_device_type()
    hf_rope = HFGemma4TextRotaryEmbedding(config).to(device)
    ours_rope = Gemma4TextRotaryEmbedding(config).to(device)
    for layer_type in sorted(set(config.layer_types)):
        hf_inv = getattr(hf_rope, f"{layer_type}_inv_freq")
        our_inv = getattr(ours_rope, f"{layer_type}_inv_freq")
        torch.testing.assert_close(our_inv, hf_inv, atol=0, rtol=0, msg=layer_type)
        assert our_inv.numel() == config.per_layer_config[layer_type].head_dim // 2

    rope_full = VeomniOp("rope", "full", "eager")
    position_ids = torch.arange(0, 7, device=device).unsqueeze(0)
    for layer_type in sorted(set(config.layer_types)):
        head_dim = config.per_layer_config[layer_type].head_dim
        # HF rotates `[batch, seq, heads, head]`, the rope rows `[batch, heads, seq, head]`
        q = torch.randn(2, 7, 3, head_dim, device=device)
        k = torch.randn(2, 7, 3, head_dim, device=device)
        cos, sin = ours_rope(torch.zeros(2, 7, 1, device=device), position_ids, layer_type)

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

    device = get_device_type()
    hf = HFGemma4ForCausalLM(config).eval().to(device)
    ours = _build_ours(config).eval().to(device)
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, config.vocab_size, (2, 10), device=device)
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

    device = get_device_type()
    hf = HFGemma4ForCausalLM(config).to(device)
    ours = _build_ours(config).to(device)
    ours.load_state_dict(hf.state_dict())

    reuse_layer = ours.model.layers[-1]
    assert reuse_layer.self_attn.is_kv_shared_layer
    assert not hasattr(reuse_layer.self_attn, "k_proj")
    assert not hasattr(reuse_layer.self_attn, "v_proj")
    assert ours.model.layers[5].self_attn.store_full_length_kv

    input_ids = torch.randint(3, config.vocab_size, (2, 12), device=device)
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


def test_gemma4_shared_kv_states_returned():
    torch.manual_seed(2)
    config = _shared_kv_config()
    device = get_device_type()
    model = _build_ours(config).eval().to(device)
    input_ids = torch.randint(3, config.vocab_size, (1, 6), device=device)
    default = model(input_ids=input_ids, use_cache=False)
    assert default.shared_kv_states is None

    out = model(input_ids=input_ids, use_cache=False, return_shared_kv_states=True)
    assert set(out.shared_kv_states) == {"sliding_attention", "full_attention"}
    for key_states, value_states in out.shared_kv_states.values():
        assert key_states.shape == value_states.shape
        assert key_states.shape[0] == 1
        assert key_states.shape[2] == input_ids.shape[1]

    backbone = model.model(input_ids=input_ids, use_cache=False, return_shared_kv_states=True)
    assert set(backbone.shared_kv_states) == set(out.shared_kv_states)


@_CPU
def test_gemma4_shared_kv_checkpoint_ignores_redundant_shared_weights(tmp_path):
    torch.manual_seed(2)
    hf = HFGemma4ForCausalLM(_shared_kv_config())
    source = hf.state_dict()
    extra = {}
    for shared_idx, producer_idx in ((6, 5), (7, 3)):
        for module in ("k_proj", "v_proj", "k_norm", "v_norm"):
            producer_key = f"model.layers.{producer_idx}.self_attn.{module}.weight"
            key = f"model.language_model.layers.{shared_idx}.self_attn.{module}.weight"
            extra[key] = source[producer_key].clone() if producer_key in source else torch.ones(2, 4)

    raw = _write_gemma4_input(tmp_path, hf, composite=True, overrides=extra)
    model = _load_text_model(tmp_path, raw)
    torch.testing.assert_close(model.state_dict(), source, atol=0, rtol=0)

    expected = {
        key.replace("model.language_model.", "model.", 1): shard
        for key, shard in raw.items()
        if not key.startswith(("model.vision_tower.", "model.embed_vision.")) and key not in extra
    }
    assert resolve_fqn_to_index_mapping_for_save(model, raw) == expected
    with pytest.raises(ValueError, match="unexpected=.*k_proj.bias"):
        maybe_convert_fqn_to_index_mapping(
            {**raw, "model.language_model.layers.0.self_attn.k_proj.bias": torch.ones(1)}, model
        )


@_CPU
def test_gemma4_rejects_unsupported_config():
    """PLE is unimplemented; unsupported configs must raise."""
    config = _tiny_config()
    config.hidden_size_per_layer_input = 8
    with pytest.raises(NotImplementedError, match="Per-Layer Embeddings"):
        _build_ours(config, eager_ops_config())


@_CPU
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
    # Depths that are not a multiple of 6 still force the final layer to full attention.
    assert derive_layer_types(4) == ["sliding_attention"] * 3 + ["full_attention"]
    assert derive_layer_types(8) == [
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
    ]
    assert derive_layer_types(0) == []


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


@_CPU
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

    explicit = _registered_config_class().from_dict(payload, num_hidden_layers=6, per_layer_config={})
    assert explicit.layer_types == derive_layer_types(6)
    assert [explicit.per_layer_config[i].head_dim for i in range(6)] == [16] * 6


@_CPU
def test_gemma4_config_overrides_keep_explicit_layer_types_and_geometry():
    """Explicit layouts and geometry overrides survive reload; derived fields follow overrides."""
    from veomni.models.transformers.gemma4.configuration_gemma4 import Gemma4TextConfig, derive_layer_types

    released = _tiny_config(layer_types=derive_layer_types(6))
    expected = ["full_attention"] + ["sliding_attention"] * 4 + ["full_attention"]
    config = _registered_config_class().from_dict(released.to_dict(), layer_types=list(expected))
    assert config.layer_types == expected
    assert [config.per_layer_config[i].head_dim for i in range(6)] == [32, 16, 16, 16, 16, 32]

    payload = _tiny_config().to_dict()
    cfg = _registered_config_class().from_dict(payload, global_head_dim=48, num_global_key_value_heads=2)
    assert cfg.per_layer_config[0].head_dim == 16
    assert cfg.per_layer_config[5].head_dim == 48
    assert cfg.per_layer_config[5].num_key_value_heads == 2

    bidirectional = Gemma4TextConfig.from_dict(payload, use_bidirectional_attention="all")
    saved = bidirectional.to_dict()
    assert saved["is_causal"] is False
    causal = Gemma4TextConfig.from_dict(saved, use_bidirectional_attention=None)
    assert causal.use_bidirectional_attention is None
    assert getattr(causal, "is_causal", True) is True

    reloaded = Gemma4TextConfig.from_dict(payload, attention_k_eq_v=False)
    fresh = Gemma4TextConfig.from_dict(
        {key: value for key, value in payload.items() if key != "per_layer_config"}, attention_k_eq_v=False
    )
    assert reloaded.per_layer_config[5].head_dim == 32
    assert reloaded.per_layer_config[5].num_key_value_heads == fresh.per_layer_config[5].num_key_value_heads == 2


def test_gemma4_generation_and_optional_outputs():
    torch.manual_seed(3)
    cfg = _tiny_config()
    cfg.use_cache = True
    device = get_device_type()
    model = _build_ours(cfg).eval().to(device)
    assert get_model_class(cfg) is type(model)
    ids = torch.tensor([[3, 4, 5, 6]], device=device)
    with torch.no_grad():
        out = model(ids, output_attentions=True, output_hidden_states=True)
        assert out.past_key_values.get_seq_length() == ids.shape[1]
        assert len(out.hidden_states) == cfg.num_hidden_layers + 1
        assert len(out.attentions) == cfg.num_hidden_layers
        assert out.attentions[0].shape[-2:] == (4, 4)
        generated = model.generate(
            ids, attention_mask=torch.ones_like(ids), max_new_tokens=3, do_sample=False, eos_token_id=None
        )
        for _ in range(3):
            step = model(ids, use_cache=False)
            assert step.past_key_values is None
            ids = torch.cat([ids, step.logits[:, -1].argmax(dim=-1, keepdim=True)], dim=-1)
        torch.testing.assert_close(generated, ids)


def test_gemma4_packed_samples_are_isolated():
    torch.manual_seed(3)
    device = get_device_type()
    model = _build_ours(_tiny_config()).eval().to(device)
    ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10]], device=device)
    embeds = model.get_input_embeddings()(ids).detach().requires_grad_()
    cu = torch.tensor([0, 4, 8], dtype=torch.int32, device=device)
    result = model(inputs_embeds=embeds, cu_seq_lens_q=cu, position_ids=torch.arange(4, device=device).repeat(1, 2))
    assert result.past_key_values is None
    with torch.no_grad():
        standalone = model(ids[:, 4:], use_cache=False).logits
    torch.testing.assert_close(result.logits[:, 4:], standalone, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    result.logits[:, 4:].sum().backward()
    assert embeds.grad[:, :4].count_nonzero() == 0
    assert embeds.grad[:, 4:].count_nonzero() > 0


@pytest.mark.parametrize("prebuilt_mask", [False, True])
@pytest.mark.parametrize("use_cache", [False, True])
@_CPU
def test_gemma4_packed_rejects_cache(prebuilt_mask, use_cache):
    model = _build_ours(_tiny_config()).eval()
    mask = dict.fromkeys(model.config.layer_types, torch.zeros(1, 1, 4, 4)) if prebuilt_mask else None
    cache = None if use_cache else DynamicCache(config=model.config)
    with pytest.raises(ValueError, match="Packed Gemma 4"):
        model(
            torch.tensor([[3, 4, 5, 6]]),
            attention_mask=mask,
            cu_seq_lens_q=torch.tensor([0, 2, 4], dtype=torch.int32),
            use_cache=use_cache,
            cache=cache,
        )


def test_gemma4_shared_kv_checkpointing():
    torch.manual_seed(2)
    device = get_device_type()
    model = _build_ours(_shared_kv_config()).train().to(device)
    ids = torch.tensor([[3, 4, 5, 6]], device=device)
    producers = [layer.self_attn.k_proj.weight for layer in model.model.layers if layer.self_attn.store_full_length_kv]
    assert len(producers) == 2
    model(ids, labels=ids, use_cache=False).loss.backward()
    expected = [weight.grad for weight in producers]
    model.zero_grad(set_to_none=True)

    with pytest.raises(ValueError, match="reentrant"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    with pytest.raises(ValueError, match="reentrant"):
        model.activation_checkpointing_enable({"use_reentrant": True})
    # An empty kwargs dict falls back to reentrant in torch; shared KV must still force non-reentrant.
    model.activation_checkpointing_enable({})
    model(ids, labels=ids, use_cache=False).loss.backward()
    for weight, grad in zip(producers, expected, strict=True):
        assert grad is not None and weight.grad is not None
        torch.testing.assert_close(weight.grad, grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model(ids, labels=ids, use_cache=False).loss.backward()
    for weight, grad in zip(producers, expected, strict=True):
        assert grad is not None and weight.grad is not None
        torch.testing.assert_close(weight.grad, grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.parametrize("pre_shifted", [False, True])
def test_gemma4_softcap_token_log_probs(pre_shifted):
    torch.manual_seed(5)
    device = get_device_type()
    model = _build_ours(_tiny_config(final_logit_softcapping=0.1)).to(device)
    ids = torch.tensor([[3, 4, 5, 6]], device=device)
    labels = torch.tensor([[3, -100, 5, 6]], device=device)
    targets = labels if pre_shifted else torch.tensor([[-100, 5, 6, -100]], device=device)
    kwargs = {"shift_labels": labels} if pre_shifted else {}
    output = model(ids, labels=labels, use_cache=False, return_log_probs=True, temperature=0.7, **kwargs)
    logits = model(ids, use_cache=False).logits.float() / 0.7
    lp = logits.log_softmax(-1)
    expected = lp.gather(-1, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1).masked_fill(targets == -100, 0)
    entropy = -(lp.exp() * lp).sum(-1).masked_fill(targets == -100, 0)
    assert output.logits is None and output.loss is None
    torch.testing.assert_close(output.log_probs, expected)
    torch.testing.assert_close(output.entropy, entropy)
    actual_grad = torch.autograd.grad(output.log_probs.sum(), model.lm_head.weight)[0]
    expected_grad = torch.autograd.grad(expected.sum(), model.lm_head.weight)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_gemma4_dynamic_rope_updates_and_resets():
    config = _tiny_config()
    config.rope_parameters["sliding_attention"] = {"rope_type": "dynamic", "rope_theta": 10000.0, "factor": 2.0}
    device = get_device_type()
    rope = _build_ours(config).model.rotary_emb.to(device)
    original = rope.sliding_attention_inv_freq.clone()
    x = torch.zeros(1, 1, config.hidden_size, device=device)
    rope(x, torch.tensor([[128]], device=device), layer_type="sliding_attention")
    assert not torch.equal(rope.sliding_attention_inv_freq, original)
    rope(x, torch.tensor([[0]], device=device), layer_type="sliding_attention")
    torch.testing.assert_close(rope.sliding_attention_inv_freq, original)


def _write_gemma4_input(path, hf, *, composite=True, missing=None, overrides=None):
    """Build two tiny input shards, keeping the same tied-head omission as the release."""
    config = hf.config.to_dict()
    config["architectures"] = ["Gemma4ForCausalLM"]
    state = dict(hf.state_dict())
    del state["lm_head.weight"]
    if missing:
        del state[missing]
    if composite:
        config = {
            "model_type": "gemma4",
            "architectures": ["Gemma4ForConditionalGeneration"],
            "text_config": config,
        }
        state = {k.replace("model.", "model.language_model.", 1): v for k, v in state.items()}
        state["model.vision_tower.patch_embedder.weight"] = torch.ones(1)
        state["model.embed_vision.embedding_projection.weight"] = torch.ones(1)

    state.update(overrides or {})
    (path / "config.json").write_text(json.dumps(config))
    weight_map = {}
    for shard in (1, 2):
        filename = f"model-{shard:05d}-of-00002.safetensors"
        records = {key: state[key] for key in sorted(state)[shard - 1 :: 2]}
        save_file(records, path / filename)
        weight_map.update(dict.fromkeys(records, filename))
    index = path / "model.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    return parse_fqn_to_index_mapping_from_json(str(index))


def _load_text_model(path, mapping):
    model = build_foundation_model(
        config_path=str(path),
        config_kwargs={"text_only": True},
        weights_path=str(path),
        init_device="meta",
        torch_dtype="float32",
        ops_implementation=make_eager_ops_config(),
    )
    load_model_weights(model, str(path), init_device="cpu", fqn_to_index_mapping=mapping)
    return model


@pytest.mark.parametrize("composite", [True, False], ids=["multimodal", "text"])
@_CPU
def test_gemma4_text_checkpoint(tmp_path, composite):
    torch.manual_seed(1)
    config = _tiny_config()
    if composite:
        config.use_bidirectional_attention = "vision"
    hf = HFGemma4ForCausalLM(config)
    hf.model.layers[0].layer_scalar.fill_(0.75)
    raw = _write_gemma4_input(tmp_path, hf, composite=composite)
    model = _load_text_model(tmp_path, raw)
    assert model.config.model_type == "gemma4_text"
    assert model.config.architectures == ["Gemma4ForCausalLM"]
    assert "text_only" not in model.config.to_dict()
    assert model.lm_head.weight is model.model.embed_tokens.weight
    torch.testing.assert_close(model.state_dict(), hf.state_dict(), atol=0, rtol=0)
    _assert_softcap_parity(hf, model)

    expected = {
        k.replace("model.language_model.", "model.", 1): shard
        for k, shard in raw.items()
        if not k.startswith(("model.vision_tower.", "model.embed_vision."))
    }
    assert resolve_fqn_to_index_mapping_for_save(model, raw) == expected
    assert maybe_convert_fqn_to_index_mapping(expected, model) == expected
    if composite:
        converter = get_checkpoint_tensor_converter(model)
        assert {k for k in raw if checkpoint_converter_should_skip_without_loading(converter, k)} == {
            "model.vision_tower.patch_embedder.weight",
            "model.embed_vision.embedding_projection.weight",
        }
        with pytest.raises(ValueError, match="Duplicate"):
            maybe_convert_fqn_to_index_mapping({**raw, "model.embed_tokens.weight": 1}, model)
        with pytest.raises(ValueError, match="unexpected=.*unknown"):
            maybe_convert_fqn_to_index_mapping({**raw, "model.unknown.weight": 1}, model)


@_CPU
def test_gemma4_depth_override_skips_dropped_layers_in_unreduced_checkpoint(tmp_path):
    from tests.models.tiny_configs import tiny_gemma4_text_config
    from veomni.models.transformers.gemma4.configuration_gemma4 import Gemma4Config as VGemma4Config
    from veomni.models.transformers.gemma4.configuration_gemma4 import derive_layer_types

    torch.manual_seed(3)
    full_config = tiny_gemma4_text_config(layer_types=derive_layer_types(12))
    full_config.use_bidirectional_attention = "vision"
    hf = HFGemma4ForCausalLM(full_config)
    raw = _write_gemma4_input(tmp_path, hf, composite=True)

    payload = json.loads((tmp_path / "config.json").read_text())
    config = VGemma4Config.from_dict(payload, text_only=True, num_hidden_layers=6)
    config._set_ops_implementation(make_eager_ops_config())
    model = get_model_class(config)(config)
    load_model_weights(model, str(tmp_path), init_device="cpu", fqn_to_index_mapping=raw)

    source = hf.state_dict()
    loaded = model.state_dict()
    for name, tensor in loaded.items():
        if name == "lm_head.weight":
            continue
        torch.testing.assert_close(tensor, source[name], atol=0, rtol=0, msg=name)

    dropped_prefixes = tuple(f"model.language_model.layers.{index}." for index in range(6, 12))
    expected = {
        key.replace("model.language_model.", "model.", 1): shard
        for key, shard in raw.items()
        if not key.startswith(("model.vision_tower.", "model.embed_vision.", *dropped_prefixes))
    }
    assert resolve_fqn_to_index_mapping_for_save(model, raw) == expected
    with pytest.raises(ValueError, match="unexpected=.*unknown"):
        maybe_convert_fqn_to_index_mapping({**raw, "model.unknown.weight": 1}, model)

    converter = get_checkpoint_tensor_converter(model)
    missing_key = "model.layers.0.self_attn.q_proj.weight"
    for name in expected:
        if name != missing_key:
            converter.can_handle(name)
    converter.can_handle("model.layers.6.self_attn.q_proj.weight")
    with pytest.raises(ValueError, match="missing=.*q_proj"):
        converter.finalize()


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("missing", "missing=.*q_proj"),
        ("shape mismatch", "shape mismatch"),
        ("duplicate", "Duplicate"),
    ],
)
@_CPU
def test_gemma4_text_checkpoint_validation(tmp_path, case, match):
    hf = HFGemma4ForCausalLM(_tiny_config())
    if case == "missing":
        _write_gemma4_input(tmp_path, hf, missing="model.layers.0.self_attn.q_proj.weight")
    else:
        key = "model.language_model.norm.weight" if case == "shape mismatch" else "model.norm.weight"
        tensor = torch.ones(1 if case == "shape mismatch" else hf.config.hidden_size)
        _write_gemma4_input(tmp_path, hf, overrides={key: tensor})
    # Read the shards without passing an export index to exercise the loader itself.
    with pytest.raises(ValueError, match=match):
        _load_text_model(tmp_path, None)


@pytest.mark.parametrize(
    ("case", "match"),
    [("invalid_shape", "shape mismatch"), ("duplicate", "Duplicate")],
)
@_CPU
def test_gemma4_expert_checkpoint_validation(tmp_path, case, match):
    hf = HFGemma4ForCausalLM(_tiny_config())
    key = "model.layers.0.experts.down_proj"
    tensor = hf.state_dict()[key]
    if case == "invalid_shape":
        overrides = {key: torch.ones(tensor.shape[0], tensor.shape[1], 1)}
    else:
        overrides = {"model.language_model.layers.0.experts.down_proj": tensor.clone()}
    _write_gemma4_input(tmp_path, hf, composite=False, overrides=overrides)
    model = _build_ours(_tiny_config())
    with pytest.raises(ValueError, match=match):
        load_model_weights(model, str(tmp_path), init_device="cpu")


def test_gemma4_router_logits_captured():
    device = get_device_type()
    model = _build_ours(_tiny_config()).eval().to(device)
    ids = torch.tensor([[3, 4, 5, 6]], device=device)
    out = model(ids, output_router_logits=True, use_cache=False)
    assert out.router_logits is not None
    assert len(out.router_logits) == sum(layer.enable_moe_block for layer in model.model.layers)
    assert out.router_logits[0].shape == (4, model.config.num_experts)
    assert model(ids, use_cache=False).router_logits is None


@_CPU
def test_gemma4_composite_without_vision_still_requires_text_weights():
    from veomni.models.transformers.gemma4.configuration_gemma4 import Gemma4Config

    config = Gemma4Config.from_dict({"model_type": "gemma4", "text_config": _tiny_config().to_dict()}, text_only=True)
    assert "_from_composite_checkpoint" not in config.to_dict()
    model = _build_ours(config)
    converter = get_checkpoint_tensor_converter(model)
    missing = "model.layers.0.self_attn.q_proj.weight"
    for name in model.state_dict():
        if name not in (missing, "lm_head.weight"):
            converter.can_handle(name)
    with pytest.raises(ValueError, match="missing=.*q_proj"):
        converter.finalize()
    converter.can_handle(missing)
    assert converter.finalize() == []


@_CPU
def test_gemma4_composite_config_requires_explicit_text_selection(tmp_path):
    root = {"model_type": "gemma4", "text_config": _tiny_config().to_dict()}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(root))
    ops = make_eager_ops_config()
    composite = build_config(str(tmp_path), ops_implementation=ops)
    assert composite.model_type == "gemma4"
    assert get_model_class(composite).__name__ == "Gemma4ForConditionalGeneration"
    config = build_config(str(tmp_path), text_only=True, num_hidden_layers=3, ops_implementation=ops)
    assert config.model_type == "gemma4_text"
    assert config.num_hidden_layers == len(config.layer_types) == 3
    path.write_text(json.dumps({"model_type": "gemma4", "text_config": {"model_type": "other"}}))
    with pytest.raises(ValueError, match="gemma4_text"):
        build_config(str(tmp_path), text_only=True, ops_implementation=ops)
