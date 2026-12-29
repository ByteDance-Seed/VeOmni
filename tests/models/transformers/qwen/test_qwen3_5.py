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

"""Qwen3.5 full, linear, mixed-attention, and multimodal parity tests.

Direct-import the generated classes. Compare a toy model against Hugging Face on
full-attention text, linear-attention (GDN) text, and image+text.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import (
    Qwen3_5Config,
    Qwen3_5TextConfig,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM as HFQwen3_5ForCausalLM
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForConditionalGeneration as HFQwen3_5ForConditionalGeneration,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNormGated

from tests.models.compare import (
    assert_eager_matches_hf,
    eager_ops_config,
    qwen_image_inputs,
)
from tests.models.tiny_configs import (
    tiny_qwen3_5_config as _tiny_vl_config,
)
from tests.models.tiny_configs import (
    tiny_qwen3_5_text_config as _tiny_text_config,
)
from tests.tools.gdn_reference import pin_hf_gdn_module_globals


IMAGE_TOKEN_ID = 120
VIDEO_TOKEN_ID = 121


def _qwen3_5_classes():
    from veomni.models.transformers.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForCausalLM,
        Qwen3_5ForConditionalGeneration,
    )

    return Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration


def _build_causal(config: Qwen3_5TextConfig, ops: SimpleNamespace | None = None):
    ops = ops if ops is not None else eager_ops_config()
    config._set_ops_implementation(ops)
    causal_cls, _ = _qwen3_5_classes()
    return causal_cls(config)


def _build_vlm(config: Qwen3_5Config, ops: SimpleNamespace | None = None):
    ops = ops if ops is not None else eager_ops_config()
    config._set_ops_implementation(ops)
    _, vlm_cls = _qwen3_5_classes()
    return vlm_cls(config)


def _empty_cu_seq_lens() -> torch.Tensor:
    return torch.empty(0, dtype=torch.int32)


def _sdpa_ops():
    ops = eager_ops_config()
    ops.attn_implementation = "sdpa"
    return ops


def _hf_decoder_layers(model: torch.nn.Module) -> list:
    """Decoder layers of an HF text/VL model, across the 5.23 `language_model` split."""
    layers = model.model.layers if hasattr(model, "model") and hasattr(model.model, "layers") else []
    language = getattr(getattr(model, "model", None), "language_model", None)
    if language is not None:
        return language.layers
    return layers


def _hf_qwen3_5_modeling_module():
    """The HF module whose globals the GatedDeltaNet forward resolves."""
    from transformers.models.qwen3_5 import modeling_qwen3_5

    return modeling_qwen3_5


def _pin_hf_gdn_to_torch(model: torch.nn.Module, monkeypatch) -> None:
    """Force HF GatedDeltaNet onto the torch path our eager kernels match.

    transformers 5.22+ resolves `chunk_gated_delta_rule` to FLA when `fla` is
    installed, where 5.16 silently kept the torch implementation. FLA rounds
    differently, so comparing against it is not a parity test of VeOmni's eager
    math. `Qwen3_5GatedDeltaNet.forward` looks the name up in its module globals
    on each call, so the undecorated implementation has to be written back
    there — assigning the decorated function to the instance (as this helper
    used to) leaves the FLA dispatch in place and pins nothing.
    """
    pin_hf_gdn_module_globals(_hf_qwen3_5_modeling_module(), monkeypatch)

    for layer in _hf_decoder_layers(model):
        gdn = getattr(layer, "linear_attn", None)
        if gdn is None:
            continue
        gdn.causal_conv1d_fn = None
        if not isinstance(gdn.norm, Qwen3_5RMSNormGated):
            device = gdn.out_proj.weight.device
            replacement = Qwen3_5RMSNormGated(gdn.head_v_dim, eps=gdn.layer_norm_epsilon).to(device)
            replacement.weight.data.copy_(gdn.norm.weight.detach().to(device))
            gdn.norm = replacement


def test_qwen3_5_eager_matches_hf_full_attention():
    torch.manual_seed(0)
    config = _tiny_text_config(layer_types=["full_attention", "full_attention"])
    hf = HFQwen3_5ForCausalLM(config)
    ours = _build_causal(config)
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    assert_eager_matches_hf(
        hf,
        ours,
        input_ids=input_ids,
        fwd_kwargs={"cu_seq_lens_q": torch.tensor([0, 8], dtype=torch.int32)},
        logits_equal=True,
    )


def test_qwen3_5_eager_matches_hf_linear_attention(monkeypatch):
    torch.manual_seed(0)
    config = _tiny_text_config(layer_types=["linear_attention", "linear_attention"])
    hf = HFQwen3_5ForCausalLM(config)
    ours = _build_causal(config)
    ours.load_state_dict(hf.state_dict())

    _pin_hf_gdn_to_torch(hf, monkeypatch)
    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    assert_eager_matches_hf(
        hf,
        ours,
        input_ids=input_ids,
        ours_fwd_kwargs={"cu_seq_lens_q": _empty_cu_seq_lens()},
        # GDN is not bitwise: the eager chunked recurrence reassociates the
        # same products HF's torch reference computes, so the result lands
        # within ~1e-7 rather than exactly. Full-attention layers above are
        # bitwise; this drops to the documented 1e-6 close bound.
        logits_equal=False,
    )


def test_qwen3_5_eager_matches_hf_mixed_attention(monkeypatch):
    torch.manual_seed(0)
    config = _tiny_text_config(layer_types=["linear_attention", "linear_attention", "full_attention"])
    hf = HFQwen3_5ForCausalLM(config)
    ours = _build_causal(config)
    assert ours.model.layers[0].input_layernorm.veomni_rms_norm.variant == "offset"
    ours.load_state_dict(hf.state_dict())

    _pin_hf_gdn_to_torch(hf, monkeypatch)
    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    assert_eager_matches_hf(
        hf,
        ours,
        input_ids=input_ids,
        ours_fwd_kwargs={"cu_seq_lens_q": _empty_cu_seq_lens()},
        # Mixed GDN + full attention: same ~1e-7 reassociation as the GDN-only
        # case, so this is a close-bound compare, not a bitwise one.
        logits_equal=False,
    )


def test_qwen3_5_eager_matches_hf_image_and_text(monkeypatch):
    torch.manual_seed(0)
    config = _tiny_vl_config(layer_types=["linear_attention", "linear_attention", "full_attention"])
    hf = HFQwen3_5ForConditionalGeneration(config)
    ours = _build_vlm(config)
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, 100, (2, 20))
    image = qwen_image_inputs(config, input_ids)
    ids = image.pop("input_ids")
    labels = image.pop("labels")
    _pin_hf_gdn_to_torch(hf, monkeypatch)
    # Vision masked_scatter ULP (~2e-7), and the GDN layers are not bitwise either.
    assert_eager_matches_hf(
        hf,
        ours,
        input_ids=ids,
        labels=labels,
        fwd_kwargs=image,
        ours_fwd_kwargs={"cu_seq_lens_q": _empty_cu_seq_lens()},
    )


def test_qwen3_5_sdpa_full_attention_accepts_single_sequence_cu_seq_lens_q():
    ops = eager_ops_config()
    ops.attn_implementation = "sdpa"
    config = _tiny_text_config(layer_types=["full_attention", "full_attention"])
    ours = _build_causal(config, ops).eval()
    input_ids = torch.randint(3, config.vocab_size, (1, 32))
    with torch.no_grad():
        output = ours(
            input_ids=input_ids,
            use_cache=False,
            cu_seq_lens_q=torch.tensor([0, 32], dtype=torch.int32),
        )
    assert torch.isfinite(output.logits).all()


def test_qwen3_5_sdpa_packed_sequences_are_isolated():
    torch.manual_seed(0)
    ops = _sdpa_ops()
    config = _tiny_text_config(layer_types=["full_attention", "full_attention"])
    model = _build_causal(config, ops).eval()
    first_input_ids = torch.tensor([[5, 6, 7, 8]])
    second_input_ids = torch.tensor([[9, 10, 11, 12]])
    packed_input_ids = torch.cat((first_input_ids, second_input_ids), dim=1)
    packed_position_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
    packed_cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    with torch.no_grad():
        packed_logits = model(
            input_ids=packed_input_ids,
            attention_mask=torch.ones_like(packed_input_ids),
            position_ids=packed_position_ids,
            cu_seq_lens_q=packed_cu,
            use_cache=False,
        ).logits
        first_logits = model(
            input_ids=first_input_ids,
            attention_mask=torch.ones_like(first_input_ids),
            position_ids=torch.arange(4).unsqueeze(0),
            cu_seq_lens_q=torch.tensor([0, 4], dtype=torch.int32),
            use_cache=False,
        ).logits
        second_logits = model(
            input_ids=second_input_ids,
            attention_mask=torch.ones_like(second_input_ids),
            position_ids=torch.arange(4).unsqueeze(0),
            cu_seq_lens_q=torch.tensor([0, 4], dtype=torch.int32),
            use_cache=False,
        ).logits
    torch.testing.assert_close(packed_logits[:, :4], first_logits, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(packed_logits[:, 4:], second_logits, rtol=1e-5, atol=1e-5)


def test_qwen3_5_sdpa_editing_first_packed_sample_does_not_move_second():
    torch.manual_seed(0)
    ops = _sdpa_ops()
    config = _tiny_text_config(layer_types=["full_attention", "full_attention"])
    model = _build_causal(config, ops).eval()
    packed_input_ids = torch.tensor([[5, 6, 7, 8, 9, 10, 11, 12]])
    edited_input_ids = packed_input_ids.clone()
    edited_input_ids[0, 0] = 20
    packed_position_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
    packed_cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    attention_mask = torch.ones_like(packed_input_ids)
    with torch.no_grad():
        base_logits = model(
            input_ids=packed_input_ids,
            attention_mask=attention_mask,
            position_ids=packed_position_ids,
            cu_seq_lens_q=packed_cu,
            use_cache=False,
        ).logits
        edited_logits = model(
            input_ids=edited_input_ids,
            attention_mask=attention_mask,
            position_ids=packed_position_ids,
            cu_seq_lens_q=packed_cu,
            use_cache=False,
        ).logits
    torch.testing.assert_close(base_logits[:, 4:], edited_logits[:, 4:], rtol=1e-5, atol=1e-5)
    assert not torch.equal(base_logits[:, :4], edited_logits[:, :4])


@pytest.mark.parametrize(
    "ops_factory",
    [eager_ops_config, _sdpa_ops],
    ids=["eager", "sdpa"],
)
def test_qwen3_5_packed_padding_matches_separate_logits_and_grads(ops_factory):
    torch.manual_seed(0)
    ops = ops_factory()
    config = _tiny_text_config(layer_types=["full_attention", "full_attention"])
    packed_model = _build_causal(config, ops).float()
    separate_model = copy.deepcopy(packed_model)
    first_input_ids = torch.tensor([[5, 6, 7, 8]])
    second_input_ids = torch.tensor([[9, 10, 11, 12]])
    packed_input_ids = torch.cat((first_input_ids, second_input_ids), dim=1)
    first_attention_mask = torch.tensor([[1, 0, 1, 1]])
    second_attention_mask = torch.ones(1, 4, dtype=torch.long)
    packed_attention_mask = torch.cat((first_attention_mask, second_attention_mask), dim=1)
    packed_position_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
    packed_cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    packed_logits = packed_model(
        input_ids=packed_input_ids,
        attention_mask=packed_attention_mask,
        position_ids=packed_position_ids,
        cu_seq_lens_q=packed_cu,
        use_cache=False,
    ).logits
    first_logits = separate_model(
        input_ids=first_input_ids,
        attention_mask=first_attention_mask,
        position_ids=torch.arange(4).unsqueeze(0),
        cu_seq_lens_q=torch.tensor([0, 4], dtype=torch.int32),
        use_cache=False,
    ).logits
    second_logits = separate_model(
        input_ids=second_input_ids,
        attention_mask=second_attention_mask,
        position_ids=torch.arange(4).unsqueeze(0),
        cu_seq_lens_q=torch.tensor([0, 4], dtype=torch.int32),
        use_cache=False,
    ).logits
    separate_logits = torch.cat((first_logits, second_logits), dim=1)
    torch.testing.assert_close(packed_logits, separate_logits, rtol=1e-5, atol=1e-5)
    loss_weights = torch.randn_like(packed_logits)
    (packed_logits * loss_weights).sum().backward()
    (separate_logits * loss_weights).sum().backward()
    packed_grads = {name: parameter.grad for name, parameter in packed_model.named_parameters()}
    separate_grads = {name: parameter.grad for name, parameter in separate_model.named_parameters()}
    assert packed_grads.keys() == separate_grads.keys()
    for name in packed_grads:
        assert (packed_grads[name] is None) == (separate_grads[name] is None), name
        if packed_grads[name] is None:
            continue
        torch.testing.assert_close(packed_grads[name], separate_grads[name], rtol=1e-4, atol=1e-5)


def test_qwen3_5_attention_binds_ops_and_runs_eager_forward_without_npu_varlen_hook(monkeypatch):
    from veomni.models.transformers.qwen3_5 import modeling_qwen3_5 as modeling
    from veomni.ops.kernels.gated_delta_rule.chunk_gated_delta_rule.standard import fla_npu

    recorded: list[dict[str, object]] = []

    def fake_precompute(**kwargs):
        recorded.append(kwargs)
        return ([0, 6], None, None)

    monkeypatch.setenv("MODELING_BACKEND", "veomni")
    monkeypatch.setattr(fla_npu, "precompute_varlen_metadata", fake_precompute)
    torch.manual_seed(0)
    config = _tiny_text_config(layer_types=["full_attention", "full_attention"])
    config._set_ops_implementation(eager_ops_config())
    model = modeling.Qwen3_5ForCausalLM(config).eval()
    attn = model.model.layers[0].self_attn
    assert attn.veomni_rope.impl == "eager"
    assert attn.veomni_attn.impl == "veomni_eager"
    assert attn.q_norm.veomni_rms_norm.impl == "eager"
    assert attn.k_norm.veomni_rms_norm.impl == "eager"

    input_ids = torch.randint(3, config.vocab_size, (1, 6))
    cu_seq_lens_q = torch.tensor([0, 3, 6], dtype=torch.int32)
    linear_cu_seq_lens_q = torch.tensor([0, 6], dtype=torch.int32)
    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            cu_seq_lens_q=cu_seq_lens_q,
            linear_attn_cu_seq_lens_q=linear_cu_seq_lens_q,
            use_cache=False,
        )
    assert torch.isfinite(out.logits).all()
    assert recorded == []


def test_qwen3_5_dynamic_cache_prefill_and_continuation():
    """GatedDeltaNet supports 1-token and multi-token DynamicCache continuation and rejects packed cached inputs."""
    torch.manual_seed(0)
    config = _tiny_text_config(layer_types=["linear_attention", "full_attention"])
    model = _build_causal(config).eval()
    with torch.no_grad():
        out1 = model(input_ids=torch.randint(3, config.vocab_size, (1, 5)), use_cache=True)
        out_one = model(input_ids=torch.randint(3, config.vocab_size, (1, 1)), cache=out1.cache, use_cache=True)
        out_two = model(input_ids=torch.randint(3, config.vocab_size, (1, 2)), cache=out_one.cache, use_cache=True)
    assert out1.cache is not None and out1.cache.has_previous_state(0, state_idx=0)
    assert out_one.logits.shape == (1, 1, config.vocab_size) and torch.isfinite(out_one.logits).all()
    assert out_two.logits.shape == (1, 2, config.vocab_size) and torch.isfinite(out_two.logits).all()

    # Left-padded single sequence with zeroed padding position_ids is valid with cache.
    with torch.no_grad():
        padded_out = model(
            input_ids=torch.randint(3, config.vocab_size, (1, 4)),
            attention_mask=torch.tensor([[0, 0, 1, 1]]),
            position_ids=torch.tensor([[0, 0, 0, 1]]),
            use_cache=True,
        )
    assert torch.isfinite(padded_out.logits).all()

    with pytest.raises(ValueError, match="Packed multi-segment"), torch.no_grad():
        model(
            input_ids=torch.randint(3, config.vocab_size, (1, 4)),
            position_ids=torch.tensor([[0, 1, 0, 1]]),
            cu_seq_lens_q=torch.tensor([0, 2, 4], dtype=torch.int32),
            use_cache=True,
        )

    # Also reject packed position_ids without cu_seq_lens_q on accelerator (or CPU fallback),
    # both eagerly and under torch.compile (whole model and compiled decoder layer).
    from veomni.utils.device import get_device_type

    dev = torch.device(get_device_type())
    dev_model = model.to(dev)
    packed_ids = torch.randint(3, config.vocab_size, (1, 4), device=dev)
    packed_pos = torch.tensor([[0, 1, 0, 1]], device=dev)
    with pytest.raises(ValueError, match="Packed multi-segment"), torch.no_grad():
        dev_model(input_ids=packed_ids, position_ids=packed_pos, use_cache=True)

    torch.compiler.reset()
    try:
        compiled_model = torch.compile(dev_model, backend="eager")
        with pytest.raises(ValueError, match="Packed multi-segment"), torch.no_grad():
            compiled_model(input_ids=packed_ids, position_ids=packed_pos, use_cache=True)

        # Compiled decoder block rejects direct packed cached calls as well.
        from transformers.cache_utils import DynamicCache

        compiled_layer = torch.compile(dev_model.model.layers[0], backend="eager")
        hidden = torch.randn(1, 4, config.hidden_size, device=dev)
        pos_emb = dev_model.model.rotary_emb(hidden, packed_pos[None, ...].expand(3, 1, 4))
        with pytest.raises(ValueError, match="Packed multi-segment"), torch.no_grad():
            compiled_layer(
                hidden,
                position_embeddings=pos_emb,
                position_ids=packed_pos,
                cache=DynamicCache(config=config),
            )
    finally:
        torch.compiler.reset()


def test_qwen3_5_vlm_three_row_position_ids_cache_guard():
    """All-linear VLM rejects packed 3-row positions with cache while allowing spatial/padding zeros."""
    from veomni.utils.device import get_device_type

    devices = ["cpu"]
    accel = get_device_type()
    if accel != "cpu":
        devices.append(accel)

    vl_config = _tiny_vl_config(layer_types=["linear_attention", "linear_attention"])
    for dev_name in devices:
        dev = torch.device(dev_name)
        torch.manual_seed(0)
        vlm = _build_vlm(vl_config).to(dev).eval()
        ids = torch.randint(3, vl_config.text_config.vocab_size, (1, 4), device=dev)

        # Collated (B, 3, S) packed multi-segment positions must raise even without cu_seq_lens_q.
        packed_3d = torch.tensor([[[0, 1, 0, 1], [0, 1, 0, 1], [0, 1, 0, 1]]], device=dev)
        with pytest.raises(ValueError, match="Packed multi-segment"), torch.no_grad():
            vlm(input_ids=ids, position_ids=packed_3d, use_cache=True)

        # Ordinary 2x2 image patch coordinates starting at start_position=0 have zeros in individual
        # axes (T/H/W) after token 0, which must NOT be treated as a document restart.
        spatial_zero_3d = torch.tensor([[[0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 0, 1]]], device=dev)
        with torch.no_grad():
            out = vlm(input_ids=ids, position_ids=spatial_zero_3d, use_cache=True)
        assert torch.isfinite(out.logits).all()

        # Left-padded 3-row single sequence with masked leading zeros is valid with cache.
        left_pad_3d = torch.tensor([[[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]]], device=dev)
        with torch.no_grad():
            padded_out = vlm(
                input_ids=ids,
                attention_mask=torch.tensor([[0, 0, 1, 1]], device=dev),
                position_ids=left_pad_3d,
                use_cache=True,
            )
        assert torch.isfinite(padded_out.logits).all()
