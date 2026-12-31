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

"""Qwen3.5-MoE parallel-plan, auxiliary-loss, and multimodal parity tests.

Direct-import the generated classes. Compare a toy model against Hugging Face on
full-attention text, linear-attention (GDN) text, and image+text.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig,
)
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeForCausalLM as HFQwen3_5MoeForCausalLM,
)
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeForConditionalGeneration as HFQwen3_5MoeForConditionalGeneration,
)
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeRMSNormGated,
)

from tests.models.compare import (
    assert_eager_matches_hf,
    eager_ops_config,
    pin_eager_attn_implementation,
    qwen_image_inputs,
)
from tests.models.tiny_configs import (
    tiny_qwen3_5_moe_config as _tiny_vl_config,
)
from tests.models.tiny_configs import (
    tiny_qwen3_5_moe_text_config as _tiny_text_config,
)
from tests.tools.gdn_reference import pin_hf_gdn_module_globals
from veomni.arguments.arguments_types import OpsImplementationConfig


IMAGE_TOKEN_ID = 120
VIDEO_TOKEN_ID = 121


def _qwen3_5_moe_classes():
    from veomni.models.transformers.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeForCausalLM,
        Qwen3_5MoeForConditionalGeneration,
    )

    return Qwen3_5MoeForCausalLM, Qwen3_5MoeForConditionalGeneration


def _build_causal(config: Qwen3_5MoeTextConfig, ops: OpsImplementationConfig | None = None):
    ops = ops if ops is not None else eager_ops_config()
    config._set_ops_implementation(ops)
    causal_cls, _ = _qwen3_5_moe_classes()
    return causal_cls(config)


def _build_vlm(config: Qwen3_5MoeConfig, ops: OpsImplementationConfig | None = None):
    ops = ops if ops is not None else eager_ops_config()
    config._set_ops_implementation(ops)
    _, vlm_cls = _qwen3_5_moe_classes()
    return vlm_cls(config)


def _empty_cu_seq_lens() -> torch.Tensor:
    return torch.empty(0, dtype=torch.int32)


def _hf_decoder_layers(model: torch.nn.Module) -> list:
    """Decoder layers of an HF text/VL model, across the 5.23 `language_model` split."""
    layers = model.model.layers if hasattr(model, "model") and hasattr(model.model, "layers") else []
    language = getattr(getattr(model, "model", None), "language_model", None)
    if language is not None:
        return language.layers
    return layers


def _hf_qwen3_5_moe_modeling_module():
    """The HF module whose globals the GatedDeltaNet forward resolves."""
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe

    return modeling_qwen3_5_moe


def _pin_hf_gdn_to_torch(model: torch.nn.Module, monkeypatch) -> None:
    """Force HF GatedDeltaNet onto the torch path our eager kernels match.

    transformers 5.22+ resolves `chunk_gated_delta_rule` to FLA when `fla` is
    installed, where 5.16 silently kept the torch implementation. FLA rounds
    differently, so comparing against it is not a parity test of VeOmni's math.
    `Qwen3_5MoeGatedDeltaNet.forward` looks the name up in its module globals on
    each call, so the undecorated implementation has to be written back there —
    assigning the decorated function to the instance (as this helper used to)
    leaves the FLA dispatch in place and pins nothing.
    """
    pin_hf_gdn_module_globals(_hf_qwen3_5_moe_modeling_module(), monkeypatch)

    for layer in _hf_decoder_layers(model):
        gdn = getattr(layer, "linear_attn", None)
        if gdn is None:
            continue
        gdn.causal_conv1d_fn = None
        if not isinstance(gdn.norm, Qwen3_5MoeRMSNormGated):
            device = gdn.out_proj.weight.device
            replacement = Qwen3_5MoeRMSNormGated(gdn.head_v_dim, eps=gdn.layer_norm_epsilon).to(device)
            replacement.weight.data.copy_(gdn.norm.weight.detach().to(device))
            gdn.norm = replacement


def test_qwen3_5_moe_parallel_plans_cover_multimodal_and_text_wrappers():
    causal_cls, conditional_cls = _qwen3_5_moe_classes()

    conditional_ep_plan = conditional_cls.get_parallel_plan(None).extra_parallel_plan["ep"]
    causal_ep_plan = causal_cls.get_parallel_plan(None).extra_parallel_plan["ep"]

    assert set(conditional_ep_plan) == {
        "model.language_model.layers.*.mlp.experts.gate_up_proj",
        "model.language_model.layers.*.mlp.experts.down_proj",
        "mtp.layers.*.mlp.experts.gate_up_proj",
        "mtp.layers.*.mlp.experts.down_proj",
    }
    assert set(causal_ep_plan) == {
        "model.layers.*.mlp.experts.gate_up_proj",
        "model.layers.*.mlp.experts.down_proj",
    }


def test_qwen3_5_moe_eager_matches_hf_full_attention():
    torch.manual_seed(0)
    config = _tiny_text_config(layer_types=["full_attention", "full_attention"])
    hf = HFQwen3_5MoeForCausalLM(config)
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


def test_qwen3_5_moe_causal_aux_loss_matches_hf_and_backpropagates():
    torch.manual_seed(0)
    config = _tiny_text_config(layer_types=["full_attention"])
    hf = HFQwen3_5MoeForCausalLM(config)
    ours = _build_causal(config)
    ours.load_state_dict(hf.state_dict())
    pin_eager_attn_implementation(hf)
    pin_eager_attn_implementation(ours)

    input_ids = torch.tensor([[3, 5, 7, 11, 13, 17, 19]])
    cu_seq_lens_q = torch.tensor([0, input_ids.numel()], dtype=torch.int32)
    with torch.no_grad():
        hf_out = hf(input_ids=input_ids, labels=input_ids, use_cache=False, output_router_logits=True)
        disabled = ours(
            input_ids=input_ids,
            labels=input_ids,
            use_cache=False,
            output_router_logits=False,
            cu_seq_lens_q=cu_seq_lens_q,
        )
    assert disabled.router_logits is None and disabled.aux_loss is None

    # Explicit True and config.output_router_logits=True fallback both match HF and populate router grads.
    ours_out = ours(
        input_ids=input_ids, labels=input_ids, use_cache=False, output_router_logits=True, cu_seq_lens_q=cu_seq_lens_q
    )
    torch.testing.assert_close(ours_out.aux_loss, hf_out.aux_loss, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ours_out.router_logits, hf_out.router_logits, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ours_out.loss, hf_out.loss, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        ours_out.loss, disabled.loss + config.router_aux_loss_coef * ours_out.aux_loss, atol=1e-6, rtol=1e-6
    )

    config.output_router_logits = True
    unlabeled = ours(input_ids=input_ids, use_cache=False, cu_seq_lens_q=cu_seq_lens_q)
    assert unlabeled.loss is None
    torch.testing.assert_close(unlabeled.aux_loss, hf_out.aux_loss, atol=1e-6, rtol=1e-6)
    unlabeled.aux_loss.backward()
    router_grad = ours.model.layers[0].mlp.gate.weight.grad
    assert router_grad is not None and torch.isfinite(router_grad).all() and (router_grad != 0).any()


def test_qwen3_5_moe_eager_matches_hf_linear_attention(monkeypatch):
    torch.manual_seed(0)
    config = _tiny_text_config(layer_types=["linear_attention", "linear_attention"])
    hf = HFQwen3_5MoeForCausalLM(config)
    ours = _build_causal(config)
    ours.load_state_dict(hf.state_dict())

    _pin_hf_gdn_to_torch(hf, monkeypatch)
    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    assert_eager_matches_hf(
        hf,
        ours,
        input_ids=input_ids,
        ours_fwd_kwargs={"cu_seq_lens_q": _empty_cu_seq_lens()},
        # GDN is not bitwise: the eager chunked recurrence reassociates the same
        # products HF's torch reference computes, landing within ~1e-7. This is
        # the documented 1e-6 close bound, while the full-attention test above
        # keeps the bitwise claim.
        logits_equal=False,
    )


def test_qwen3_5_moe_eager_matches_hf_mixed_attention(monkeypatch):
    torch.manual_seed(0)
    config = _tiny_text_config(layer_types=["linear_attention", "linear_attention", "full_attention"])
    hf = HFQwen3_5MoeForCausalLM(config)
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
        # Mixed GDN + full attention: the same ~1e-7 GDN reassociation, so a
        # close-bound compare rather than a bitwise one.
        logits_equal=False,
    )


def test_qwen3_5_moe_eager_matches_hf_image_and_text(monkeypatch):
    torch.manual_seed(0)
    config = _tiny_vl_config(layer_types=["linear_attention", "linear_attention", "full_attention"])
    hf = HFQwen3_5MoeForConditionalGeneration(config)
    ours = _build_vlm(config)
    ours.load_state_dict(hf.state_dict())

    input_ids = torch.randint(3, 100, (2, 20))
    image = qwen_image_inputs(config, input_ids)
    ids = image.pop("input_ids")
    labels = image.pop("labels")
    _pin_hf_gdn_to_torch(hf, monkeypatch)
    # Vision embed / RoPE ULP (~2e-7); the text-only paths above are bitwise.
    assert_eager_matches_hf(
        hf,
        ours,
        input_ids=ids,
        labels=labels,
        fwd_kwargs=image,
        ours_fwd_kwargs={"cu_seq_lens_q": _empty_cu_seq_lens()},
    )


def test_qwen3_5_moe_eager_matches_hf_aux_loss(monkeypatch):
    torch.manual_seed(0)
    config = _tiny_vl_config(layer_types=["linear_attention", "linear_attention", "full_attention"])
    hf = HFQwen3_5MoeForConditionalGeneration(config)
    ours = _build_vlm(config)
    ours.load_state_dict(hf.state_dict())

    _pin_hf_gdn_to_torch(hf, monkeypatch)
    pin_eager_attn_implementation(hf)
    pin_eager_attn_implementation(ours)
    input_ids = torch.randint(3, 100, (2, 8))
    labels = input_ids.clone()
    hf_out = hf(input_ids=input_ids, labels=labels, use_cache=False, output_router_logits=True)
    ours_out = ours(
        input_ids=input_ids,
        labels=labels,
        use_cache=False,
        output_router_logits=True,
        cu_seq_lens_q=_empty_cu_seq_lens(),
    )
    assert ours_out.aux_loss is not None
    assert hf_out.aux_loss is not None
    torch.testing.assert_close(ours_out.aux_loss, hf_out.aux_loss, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ours_out.loss, hf_out.loss, atol=1e-6, rtol=1e-6)


def test_qwen3_5_moe_attention_binds_ops_and_runs_eager_forward_without_npu_varlen_hook(monkeypatch):
    from veomni.models.transformers.qwen3_5_moe import modeling_qwen3_5_moe as modeling
    from veomni.ops.kernels.gated_delta_rule.chunk_gated_delta_rule.standard import fla_npu

    recorded: list[dict[str, object]] = []

    def fake_precompute(**kwargs):
        recorded.append(kwargs)
        return ([0, 6], None, None)

    monkeypatch.setattr(fla_npu, "precompute_varlen_metadata", fake_precompute)
    torch.manual_seed(0)
    config = _tiny_text_config(layer_types=["full_attention", "full_attention"])
    config._set_ops_implementation(eager_ops_config())
    model = modeling.Qwen3_5MoeForCausalLM(config).eval()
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


def test_qwen3_5_moe_causal_aux_loss_sp_and_non_2d_mask(monkeypatch):
    import torch.distributed as dist
    from transformers.modeling_outputs import MoeModelOutputWithPast

    from veomni.models.transformers.qwen3_5_moe import modeling_qwen3_5_moe as modeling

    torch.manual_seed(0)
    config = _tiny_text_config(layer_types=["full_attention"])
    config.output_router_logits = True
    model = _build_causal(config)
    pin_eager_attn_implementation(model)

    full_mask = torch.tensor([[1, 1, 0, 0, 0, 1, 1, 0]])
    local_hidden = torch.randn(1, 4, config.hidden_size)
    local_router_logits = (torch.randn(4, config.num_experts),)
    monkeypatch.setattr(
        model.model,
        "forward",
        lambda **kwargs: MoeModelOutputWithPast(last_hidden_state=local_hidden, router_logits=local_router_logits),
    )
    monkeypatch.setattr(modeling, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=True, sp_group=object()))
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)

    rank_losses = []
    for rank, expected_mask in ((0, full_mask[:, :4]), (1, full_mask[:, 4:])):
        monkeypatch.setattr(dist, "get_rank", lambda group=None, r=rank: r)
        sp_out = model(
            input_ids=torch.randint(3, config.vocab_size, (1, 4)), attention_mask=full_mask, use_cache=False
        )
        expected = model.load_balancing_loss(
            local_router_logits, config.num_experts, config.num_experts_per_tok, expected_mask
        )
        torch.testing.assert_close(sp_out.aux_loss, expected, atol=1e-6, rtol=1e-6)
        rank_losses.append(sp_out.aux_loss)
    assert not torch.allclose(rank_losses[0], rank_losses[1])

    # Non-2D (dict / 4D) attention masks bypass 2D router-mask slicing cleanly.
    monkeypatch.undo()
    ids = torch.randint(3, config.vocab_size, (1, 4))
    for mask in ({"full_attention": None}, torch.zeros((1, 1, 4, 4))):
        out = model(input_ids=ids, attention_mask=mask, use_cache=False, cu_seq_lens_q=_empty_cu_seq_lens())
        assert out.aux_loss is not None and torch.isfinite(out.aux_loss)


def test_qwen3_5_moe_dynamic_cache_prefill_and_continuation():
    """GatedDeltaNet MoE supports 1-token and multi-token DynamicCache continuation and rejects packed cached inputs."""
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


def test_qwen3_5_moe_vlm_three_row_position_ids_cache_guard():
    """All-linear MoE VLM rejects packed 3-row positions with cache while allowing spatial/padding zeros."""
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
