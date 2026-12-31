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

"""GLM-5.3-Flash registry, EP plan, and Hugging Face text parity tests."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextMLP as HFGlm5NextTextMLP
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel as HFGlm5NextTextModel

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import assert_outputs_and_grads_match, eager_ops_config
from tests.models.tiny_configs import tiny_glm5_next_config as _tiny_mm_config
from tests.models.tiny_configs import tiny_glm5_next_text_config as _tiny_config
from veomni.models.auto import build_foundation_model
from veomni.models.transformers.glm5_next.modeling_glm5_next import (
    Glm5NextForCausalLM,
    Glm5NextForConditionalGeneration,
    Glm5NextModel,
    Glm5NextTextLinearAttention,
    Glm5NextTextMLP,
    Glm5NextTextModel,
)
from veomni.utils.device import IS_NPU_AVAILABLE, get_device_type


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _glm5_cls(architecture: str):
    if architecture == "Glm5NextForConditionalGeneration":
        return Glm5NextForConditionalGeneration
    if architecture == "Glm5NextForCausalLM":
        return Glm5NextForCausalLM
    if architecture == "Glm5NextModel":
        return Glm5NextModel
    return Glm5NextTextModel


def _build_ours(config, ops: SimpleNamespace | None = None, architecture: str = "Glm5NextTextModel"):
    config._set_ops_implementation(ops if ops is not None else eager_ops_config())
    return _glm5_cls(architecture)(config)


def _freeze_dsa_indexers(model: torch.nn.Module) -> None:
    """Match VeOmni's indexer freeze (no indexer_loss / @torch.no_grad forward)."""
    for module in model.modules():
        if module.__class__.__name__ == "Glm5NextTextIndexer":
            for param in module.parameters():
                param.requires_grad_(False)


def test_glm5_next_text_mlp_bf16_matches_hf():
    """Dense and shared MLPs clamp and activate in bf16, matching Hugging Face."""
    torch.manual_seed(0)
    config = _tiny_config()
    config._set_ops_implementation(eager_ops_config())
    widths = (None, config.moe_intermediate_size * config.n_shared_experts)
    for intermediate_size in widths:
        hf = HFGlm5NextTextMLP(config, intermediate_size=intermediate_size).to(dtype=torch.bfloat16)
        ours = Glm5NextTextMLP(config, intermediate_size=intermediate_size).to(dtype=torch.bfloat16)
        ours.load_state_dict(hf.state_dict())
        x = torch.randn(2, 4, config.hidden_size, dtype=torch.bfloat16)
        x_hf = x.detach().clone().requires_grad_(True)
        x_ours = x.detach().clone().requires_grad_(True)
        out_hf = hf(x_hf)
        out_ours = ours(x_ours)
        assert torch.equal(out_hf, out_ours)
        out_hf.sum().backward()
        out_ours.sum().backward()
        assert torch.equal(x_hf.grad, x_ours.grad)
        for hf_param, our_param in zip(hf.parameters(), ours.parameters(), strict=True):
            assert torch.equal(hf_param.grad, our_param.grad)


def test_glm5_next_keeps_hf_fp32_modules_under_bf16(monkeypatch):
    """BF16 init must retain HF's FP32-strict modules (conv1d, router, mHC, forget-gate)."""
    monkeypatch.setenv("MODELING_BACKEND", "veomni")
    model = build_foundation_model(
        config_path=_tiny_mm_config(),
        weights_path=None,
        init_device="cpu",
        torch_dtype="bfloat16",
        attn_implementation="sdpa",
        ops_implementation=eager_ops_config(),
    )
    text = model.model.language_model
    linear = next(layer.self_attn for layer in text.layers if layer.block_type == "linear_attention")
    sparse = next(layer.mlp for layer in text.layers if layer.mlp.__class__.__name__ == "Glm5NextTextMoE")
    assert linear.conv1d.weight.dtype == torch.float32
    assert linear.forget_gate.A_log.dtype == torch.float32
    assert linear.forget_gate.dt_bias.dtype == torch.float32
    assert sparse.gate.weight.dtype == torch.float32
    assert sparse.gate.e_score_correction_bias.dtype == torch.float32
    assert text.layers[0].attn_hc.base.dtype == torch.float32
    assert text.layers[0].attn_hc.scale.dtype == torch.float32
    assert text.layers[0].ffn_hc.base.dtype == torch.float32
    assert text.layers[0].ffn_hc.scale.dtype == torch.float32
    assert model.get_ignore_modules_in_mixed_precision() == (type(sparse.gate),)


def _extract_hub_kernel_torch_impl(fn):
    """Extract the pure-PyTorch fallback from ``@use_kernel_func_from_hub_with_fallback``."""
    if fn is None:
        return None
    if hasattr(fn, "__wrapped__"):
        return inspect.unwrap(fn)
    fwd = getattr(fn, "forward", None)
    if callable(fwd):
        captured = inspect.getclosurevars(fwd).nonlocals.get("func")
        if captured is not None and hasattr(captured, "__wrapped__"):
            return inspect.unwrap(captured)
    return fn


def _unwrap_glm5_next_cpu_kernels(monkeypatch):
    import transformers.models.glm5_next.modeling_glm5_next as hf_glm5_next

    import veomni.models.transformers.glm5_next.modeling_glm5_next as veomni_glm5_next

    for mod in (hf_glm5_next, veomni_glm5_next):
        for fn_name in (
            "chunk_kimi_delta_attention",
            "recurrent_kimi_delta_attention",
            "causal_conv1d_fn",
            "causal_conv1d_update",
        ):
            fn = getattr(mod, fn_name, None)
            if fn is not None:
                monkeypatch.setattr(mod, fn_name, _extract_hub_kernel_torch_impl(fn))


def test_glm5_next_text_eager_matches_hf(monkeypatch):
    # Under transformers>=5.27.0, @use_kernel_func_from_hub_with_fallback wraps
    # KDA/conv1d in a kernels Func; unwrap both HF and VeOmni to compare pure-PyTorch
    # eager parity on CPU.
    _unwrap_glm5_next_cpu_kernels(monkeypatch)
    torch.manual_seed(0)
    config = _tiny_config()
    hf = HFGlm5NextTextModel(config)
    ours = _build_ours(config)
    assert hasattr(ours.layers[0].mlp, "veomni_gated_mlp")
    assert hasattr(ours.layers[2].mlp.shared_experts, "veomni_gated_mlp")
    assert hasattr(ours.layers[2].mlp.experts, "veomni_moe")
    assert ours.layers[1].self_attn.next_skip_topk
    assert ours.layers[2].self_attn.skip_topk
    assert ours.layers[1].self_attn.veomni_dsa_attention.impl == "eager"
    assert ours.layers[1].self_attn.veomni_dsa_attention.op == "dsa_attention"
    assert ours.layers[1].self_attn.veomni_dsa_attention.variant == "glm"
    assert ours.layers[1].self_attn.indexer.veomni_indexer_selection.impl == "eager"
    assert ours.layers[1].self_attn.indexer.veomni_indexer_selection.op == "dsa_indexer"
    assert ours.layers[1].self_attn.indexer.veomni_indexer_selection.variant == "glm5_next"
    ours.load_state_dict(hf.state_dict())
    # HF keeps indexer params trainable; VeOmni freezes them (no training objective).
    _freeze_dsa_indexers(hf)

    input_ids = torch.randint(3, config.vocab_size, (2, 8))
    gradient_weights = torch.randn(2, 8, config.hidden_size)
    assert_outputs_and_grads_match(
        hf,
        ours,
        lambda model: model(input_ids=input_ids, use_cache=False).last_hidden_state * gradient_weights,
        grad_atol=1e-4,
        grad_rtol=1e-4,
    )


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_glm5_next_fused_dsa_rejects_dense_mask():
    from veomni.models.transformers.glm5_next.modeling_glm5_next import _reject_fused_dsa_dense_mask

    config = _tiny_config()
    config._set_ops_implementation(eager_ops_config())
    model = Glm5NextTextModel(config)
    # Select a fused row at the boundary without resolving the NPU-only row on
    # this device; the boundary validation must reject before any layer runs.
    model.config.ops_config.dsa_attention_implementation = "cann"
    input_ids = torch.randint(3, config.vocab_size, (1, 5))
    dense_mask = torch.ones(1, 1, 5, 5, dtype=torch.bool)
    dense_mask[0, 0, 4, 0] = False  # blocks an otherwise causal key
    with pytest.raises(ValueError, match="2-D"):
        model(input_ids=input_ids, attention_mask=dense_mask, use_cache=False)
    # Unset (None) DSA selections resolve to eager and remain mask-compatible.
    _reject_fused_dsa_dense_mask(dense_mask, None, None)
    with pytest.raises(ValueError, match="2-D"):
        _reject_fused_dsa_dense_mask(dense_mask, None, "cann")


def test_glm5_next_text_ep_plan_shards_routed_experts():
    config = _tiny_config("Glm5NextTextModel")
    ours = _build_ours(config, architecture="Glm5NextTextModel")
    plan = ours.get_parallel_plan()
    ep = plan.extra_parallel_plan["ep"]
    assert "layers.*.mlp.experts.gate_up_proj" in ep
    assert "layers.*.mlp.experts.down_proj" in ep


def test_glm5_next_causal_ep_plan_shards_routed_experts():
    config = _tiny_config()
    ours = _build_ours(config, architecture="Glm5NextForCausalLM")
    plan = ours.get_parallel_plan()
    ep = plan.extra_parallel_plan["ep"]
    assert "model.layers.*.mlp.experts.gate_up_proj" in ep
    assert "model.layers.*.mlp.experts.down_proj" in ep
    assert hasattr(ours.model.layers[0].attn_hc, "veomni_mhc_pre")
    assert hasattr(ours.model.layers[0], "veomni_mhc_post")


def test_glm5_next_forcg_ep_plan_shards_routed_experts():
    config = _tiny_mm_config()
    ours = _build_ours(config, architecture="Glm5NextForConditionalGeneration")
    plan = ours.get_parallel_plan()
    ep = plan.extra_parallel_plan["ep"]
    assert "model.language_model.layers.*.mlp.experts.gate_up_proj" in ep
    assert "model.language_model.layers.*.mlp.experts.down_proj" in ep


def test_glm5_next_model_ep_plan_shards_routed_experts():
    config = _tiny_mm_config()
    ours = _build_ours(config, architecture="Glm5NextModel")
    plan = ours.get_parallel_plan()
    ep = plan.extra_parallel_plan["ep"]
    assert "language_model.layers.*.mlp.experts.gate_up_proj" in ep
    assert "language_model.layers.*.mlp.experts.down_proj" in ep


def test_glm5_next_registry_builds_text_and_conditional(monkeypatch):
    monkeypatch.setenv("MODELING_BACKEND", "veomni")
    text = build_foundation_model(
        config_path=_tiny_config(),
        weights_path=None,
        init_device="cpu",
        torch_dtype="float32",
        ops_implementation=eager_ops_config(),
    )
    assert text.__class__.__name__ == "Glm5NextForCausalLM"
    assert hasattr(text, "veomni_ce")
    assert hasattr(text.model.layers[2].mlp.experts, "veomni_moe")

    tower = build_foundation_model(
        config_path=_tiny_config("Glm5NextTextModel"),
        weights_path=None,
        init_device="cpu",
        torch_dtype="float32",
        ops_implementation=eager_ops_config(),
    )
    assert tower.__class__.__name__ == "Glm5NextTextModel"

    cg = build_foundation_model(
        config_path=_tiny_mm_config(),
        weights_path=None,
        init_device="cpu",
        torch_dtype="float32",
        ops_implementation=eager_ops_config(),
    )
    assert cg.__class__.__name__ == "Glm5NextForConditionalGeneration"
    assert hasattr(cg, "veomni_ce")
    assert hasattr(cg.model.language_model.layers[2].mlp.experts, "veomni_moe")


def test_glm5_next_vlm_hooks_and_vision_ops():
    config = _tiny_mm_config()
    ours = _build_ours(config, architecture="Glm5NextForConditionalGeneration")
    assert callable(ours.get_position_id_func())
    assert callable(ours.get_metadata_collate_func())
    assert hasattr(ours.model.visual, "dummy_forward")
    vision_attn = ours.model.visual.blocks[0].attn
    assert hasattr(vision_attn, "veomni_attn")
    assert hasattr(vision_attn.q_norm, "veomni_rms_norm")
    pos = ours.get_position_id_func()(input_ids=torch.ones(1, 8, dtype=torch.long))
    assert pos["position_ids"].shape == (1, 8)
    batch = {"image_grid_thw": torch.tensor([[1, 4, 4]], dtype=torch.long)}
    ours.get_metadata_collate_func()(batch, {"pixel_values": 0, "pixel_values_videos": 0})
    assert "multimodal_metadata" in batch
    assert batch["multimodal_metadata"]["vit_image_max_seqlen"] == 16


def test_glm5_next_beam_expansion_rebuilds_multimodal_metadata():
    config = _tiny_mm_config()
    model = _build_ours(config, architecture="Glm5NextForConditionalGeneration")
    input_ids = torch.tensor([[config.image_start_token_id, config.image_token_id, config.image_end_token_id]])
    model_kwargs = {
        "pixel_values": torch.randn(4, 8),
        "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
    }
    model.get_metadata_collate_func()(model_kwargs, {})
    assert model_kwargs["multimodal_metadata"]["vit_image_cu_seqlens"].tolist() == [0, 4]

    expanded_ids, expanded = model._expand_inputs_for_generation(
        expand_size=2,
        input_ids=input_ids,
        **model_kwargs,
    )

    assert expanded_ids.shape[0] == 2
    assert expanded["pixel_values"].shape[0] == 8
    assert expanded["image_grid_thw"].tolist() == [[1, 2, 2], [1, 2, 2]]
    metadata = expanded["multimodal_metadata"]
    assert metadata["image_grid_thw_list"] == [[1, 2, 2], [1, 2, 2]]
    assert metadata["vit_image_cu_seqlens"].tolist() == [0, 4, 8]
    assert metadata["vit_image_max_seqlen"] == 4


def test_glm5_next_shared_dsa_and_attn_ops_sync():
    config = _tiny_config()
    ours = _build_ours(config)
    assert config._attn_implementation == config.ops_config.attn_implementation
    assert ours.layers[1].block_type == "indexed_attention"
    assert ours.layers[2].block_type == "indexed_attention"
    assert ours.layers[1].self_attn.indexer is not None
    assert ours.layers[2].self_attn.indexer is None
    assert ours.layers[1].self_attn.next_skip_topk
    assert not any(p.requires_grad for p in ours.layers[1].self_attn.indexer.parameters())


def test_glm5_next_rejects_packed_multi_sample():
    config = _tiny_config()
    ours = _build_ours(config)
    input_ids = torch.randint(3, config.vocab_size, (1, 8))
    try:
        ours(
            input_ids=input_ids,
            use_cache=False,
            cu_seq_lens_q=torch.tensor([0, 3, 8], dtype=torch.long),
        )
    except ValueError as exc:
        assert "packed multi-sample" in str(exc)
    else:
        raise AssertionError("expected packed multi-sample rejection")


def test_glm5_next_lora_targets_keep_dense_mlp_names():
    from veomni.models.transformers.glm5_next import (
        _convert_causal_lora_targets_to_parameters,
        _convert_text_lora_targets_to_parameters,
    )

    modules, patterns = _convert_causal_lora_targets_to_parameters(
        None, ["q_proj", "gate_proj", "up_proj", "down_proj"], []
    )
    assert modules == ["q_proj", "gate_proj", "up_proj", "down_proj"]
    assert "model.layers.*.mlp.experts.gate_up_proj" in patterns
    assert "model.layers.*.mlp.experts.down_proj" in patterns

    modules, patterns = _convert_text_lora_targets_to_parameters(None, ["gate_proj", "down_proj"], [])
    assert modules == ["gate_proj", "down_proj"]
    assert "layers.*.mlp.experts.gate_up_proj" in patterns


def test_glm5_next_text_registry_binds_checkpoint_hooks():
    from veomni.models.transformers import glm5_next as glm5_pkg

    # Force the text registration path (also exercised by build_foundation_model).
    glm5_pkg.register_glm5_next_text_modeling("Glm5NextTextModel")
    assert callable(Glm5NextTextModel._create_checkpoint_tensor_converter)
    assert callable(Glm5NextTextModel._convert_fqn_to_index_mapping)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="Requires Ascend NPU")
@pytest.mark.parametrize("impl", ["triton", "ascendc"])
def test_glm5_next_kda_gate_gradients(impl):
    """Compare internal and external gates, including gradients on a partial final chunk."""
    pytest.importorskip("triton_ascend_kernels")
    if impl == "ascendc":
        pytest.importorskip("fla_npu")
    torch.manual_seed(1234)
    config = _tiny_config()
    config.linear_head_dim = 128
    config.linear_lower_bound = -5.0
    ops = eager_ops_config()
    config._set_ops_implementation(ops)
    ref = Glm5NextTextLinearAttention(config, 0)
    ops.chunk_kda_implementation = impl
    config._set_ops_implementation(ops)
    layer = Glm5NextTextLinearAttention(config, 0)
    assert layer.veomni_chunk_kda.impl == impl
    gate = layer.forget_gate.to(get_device_type())
    with torch.no_grad():
        gate.A_log.zero_()
        gate.dt_bias.uniform_(-5, -2)
    shape = (1, 67, config.linear_num_heads, config.linear_head_dim)
    inputs = [torch.randn(shape, device=get_device_type(), dtype=torch.bfloat16) for _ in range(3)]
    inputs += [
        torch.randn(shape, device=get_device_type(), dtype=torch.bfloat16),
        torch.rand(shape[:-1], device=get_device_type(), dtype=torch.bfloat16),
    ]
    inputs = [x.requires_grad_() for x in inputs]
    dy = torch.randn_like(inputs[0])

    def run(module):
        q, k, v, raw, beta = inputs
        g = raw
        if not module.use_ascendc_kda:
            g = -5.0 * torch.sigmoid(gate.A_log.exp()[:, None] * (raw.float() + gate.dt_bias.view(shape[2:])))
        y, _ = module._chunk_kda(
            q, k, v, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True
        )
        return (y, *torch.autograd.grad(y, [*inputs, gate.A_log, gate.dt_bias], dy))

    for actual, expected in zip(run(layer), run(ref), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.01)


def test_chunk_kda_full_chunk_keeps_finite_grads():
    from veomni.models.transformers.glm5_next.modeling_glm5_next import chunk_kimi_delta_attention

    chunk_kda_eager = inspect.unwrap(chunk_kimi_delta_attention)

    torch.manual_seed(0)
    batch, seq, heads, dim = 1, 64, 2, 4
    query = torch.randn(batch, seq, heads, dim, requires_grad=True)
    key = torch.randn(batch, seq, heads, dim, requires_grad=True)
    value = torch.randn(batch, seq, heads, dim, requires_grad=True)
    # Near the supported lower-bound gate so future decay terms would overflow
    # if exponentiated before masking.
    g = torch.full((batch, seq, heads, dim), -2.5, requires_grad=True)
    beta = torch.ones(batch, seq, heads)

    out, _ = chunk_kda_eager(
        query,
        key,
        value,
        g=g,
        beta=beta,
        chunk_size=64,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
    )
    out.sum().backward()
    assert torch.isfinite(out).all()
    assert torch.isfinite(query.grad).all()
    assert torch.isfinite(key.grad).all()
    assert torch.isfinite(value.grad).all()
    assert torch.isfinite(g.grad).all()


def test_vision_position_ids_from_host_grid_match_fallback():
    from transformers.vision_utils import get_vision_position_ids

    from veomni.models.transformers.glm5_next.modeling_glm5_next import _vision_position_ids_from_grid_list

    grid = torch.tensor([[2, 4, 4], [1, 2, 2]], dtype=torch.long)
    merge = 2
    host = _vision_position_ids_from_grid_list(grid.tolist(), merge, device=torch.device("cpu"))
    fallback = get_vision_position_ids(grid, merge)
    assert torch.equal(host, fallback)


def test_glm5_next_vision_honors_explicit_position_ids_over_host_grid(monkeypatch):
    """Explicit kwargs position_ids must win even when vit_metadata supplies a host grid."""
    from veomni.models.transformers.glm5_next import modeling_glm5_next as gen

    host_calls = {"n": 0}
    real_host = gen._vision_position_ids_from_grid_list

    def counting_host(*args, **kwargs):
        host_calls["n"] += 1
        return real_host(*args, **kwargs)

    monkeypatch.setattr(gen, "_vision_position_ids_from_grid_list", counting_host)

    config = _tiny_mm_config()
    ours = _build_ours(config, architecture="Glm5NextForConditionalGeneration")
    visual = ours.model.visual.eval()
    merge = visual.spatial_merge_size
    h = w = merge * 2
    grid = torch.tensor([[1, h, w]], dtype=torch.long)
    n_tokens = int(grid.prod(dim=-1).sum().item())
    feat = visual.config.in_channels * visual.config.temporal_patch_size * visual.config.patch_size**2
    pixels = torch.randn(n_tokens, feat)
    explicit = torch.full((n_tokens, 2), 7, dtype=torch.long)

    captured = {}
    orig_rotary = visual.rotary_pos_emb.forward

    def capture_rotary(position_ids):
        captured["ids"] = position_ids.detach().clone()
        return orig_rotary(position_ids)

    monkeypatch.setattr(visual.rotary_pos_emb, "forward", capture_rotary)

    with torch.no_grad():
        visual(
            pixels,
            grid_thw=grid,
            vit_metadata={"grid_thw_list": grid.tolist()},
            position_ids=explicit,
        )

    assert "ids" in captured
    assert torch.equal(captured["ids"], explicit)
    assert host_calls["n"] == 0


def test_glm5_next_rejects_switch_style_router_aux():
    config = _tiny_config()
    ours = _build_ours(config, architecture="Glm5NextForCausalLM")
    input_ids = torch.randint(3, config.vocab_size, (1, 8))
    try:
        ours(input_ids=input_ids, use_cache=False, output_router_logits=True)
    except ValueError as exc:
        assert "router auxiliary loss is disabled" in str(exc)
    else:
        raise AssertionError("expected Switch-style router aux rejection")

    cg = _build_ours(_tiny_mm_config(), architecture="Glm5NextForConditionalGeneration")
    try:
        cg(input_ids=input_ids, use_cache=False, output_router_logits=True)
    except ValueError as exc:
        assert "router auxiliary loss is disabled" in str(exc)
    else:
        raise AssertionError("expected Switch-style router aux rejection on CG")


def test_eager_topk_indexed_attention_matches_dense_mask():
    from veomni.models.transformers.glm5_next.modeling_glm5_next import (
        eager_attention_forward,
        eager_topk_indexed_attention,
    )

    module = SimpleNamespace(num_key_value_groups=1, training=False)
    torch.manual_seed(0)
    query = torch.randn(2, 2, 4, 8)
    key = torch.randn(2, 2, 4, 8)
    value = torch.randn(2, 2, 4, 8)
    topk = torch.tensor(
        [
            [[0, 1, -1], [0, 2, 3], [1, -1, -1], [0, 1, 2]],
            [[0, -1, -1], [1, 2, -1], [0, 1, 3], [2, 3, -1]],
        ],
        dtype=torch.int32,
    )
    attn_idx, _ = eager_topk_indexed_attention(module, query, key, value, topk, scaling=0.5, dropout=0.0)

    # Build the same additive mask the non-SP DSA path uses and compare.
    kv_len = key.shape[2]
    valid = topk.ge(0) & topk.lt(kv_len)
    safe = topk.clamp(0, kv_len - 1)
    counts = torch.zeros(2, 4, kv_len, dtype=torch.int32)
    counts.scatter_add_(-1, safe, valid.to(torch.int32))
    min_dtype = torch.finfo(query.dtype).min
    mask = torch.where(counts.ne(0).unsqueeze(1), torch.zeros((), dtype=query.dtype), min_dtype)
    attn_dense, _ = eager_attention_forward(module, query, key, value, mask, scaling=0.5, dropout=0.0)
    assert torch.allclose(attn_idx, attn_dense, atol=1e-5, rtol=1e-5)


def test_eager_topk_indexed_attention_supports_narrower_v():
    from veomni.models.transformers.glm5_next.modeling_glm5_next import eager_topk_indexed_attention

    module = SimpleNamespace(num_key_value_groups=1, training=False)
    torch.manual_seed(1)
    query = torch.randn(1, 2, 4, 16)
    key = torch.randn(1, 2, 4, 16)
    value = torch.randn(1, 2, 4, 8)
    topk = torch.tensor([[[0, 1, -1], [0, 2, 3], [1, -1, -1], [0, 1, 2]]], dtype=torch.int32)
    attn, _ = eager_topk_indexed_attention(module, query, key, value, topk, scaling=0.5, dropout=0.0)
    assert attn.shape == (1, 4, 2, 8)
    assert torch.isfinite(attn).all()


def test_glm5_next_ulysses_requires_divisible_heads(monkeypatch):
    from veomni.models.transformers.glm5_next import modeling_glm5_next as gen

    monkeypatch.setattr(
        gen,
        "get_parallel_state",
        lambda: SimpleNamespace(
            sp_enabled=True,
            ulysses_enabled=True,
            ulysses_size=3,
            ulysses_rank=0,
            ulysses_group=None,
            cp_size=1,
            sp_group=None,
            sp_size=3,
        ),
    )
    config = _tiny_config()  # linear_num_heads=4, not divisible by 3
    ours = _build_ours(config)
    input_ids = torch.randint(3, config.vocab_size, (1, 6))
    position_ids = torch.arange(6).unsqueeze(0)
    try:
        ours(input_ids=input_ids, position_ids=position_ids, use_cache=False)
    except ValueError as exc:
        assert "divisible by ulysses_size" in str(exc)
    else:
        raise AssertionError("expected Ulysses head-divisibility rejection")


def test_glm5_next_kda_ulysses_rejects_cache(monkeypatch):
    from veomni.models.transformers.glm5_next import modeling_glm5_next as gen

    monkeypatch.setattr(
        gen,
        "get_parallel_state",
        lambda: SimpleNamespace(
            sp_enabled=True,
            ulysses_enabled=True,
            ulysses_size=2,
            ulysses_rank=0,
            ulysses_group=None,
            cp_size=1,
            sp_group=None,
            sp_size=2,
        ),
    )
    config = _tiny_config()
    layer = gen.Glm5NextTextLinearAttention(config, layer_idx=0)
    hidden = torch.randn(1, 4, config.hidden_size)
    try:
        layer(hidden_states=hidden, cache_params=object(), attention_mask=torch.ones(1, 4, dtype=torch.bool))
    except RuntimeError as exc:
        assert "does not support KV-cache decode" in str(exc)
    else:
        raise AssertionError("expected KDA Ulysses cache rejection")


def test_glm5_next_rejects_packed_via_host_slices():
    from veomni.models.transformers.glm5_next.modeling_glm5_next import _reject_packed_multi_sample_batch

    try:
        _reject_packed_multi_sample_batch({"packed_sequence_slices": ((0, 3), (3, 8))})
    except ValueError as exc:
        assert "packed multi-sample" in str(exc)
    else:
        raise AssertionError("expected packed multi-sample rejection from host slices")

    # Prefer host int so a known pad tail does not require reading device tensors.
    _reject_packed_multi_sample_batch(
        {
            "packed_sequence_slices": ((0, 3), (3, 8)),
            "tail_padding_length_host": 5,
            "tail_padding_length": torch.tensor(5, dtype=torch.int32),
        }
    )

    # CPU int / CPU tensor still work for direct callers without the host field.
    _reject_packed_multi_sample_batch({"packed_sequence_slices": ((0, 3), (3, 8)), "tail_padding_length": 5})
    _reject_packed_multi_sample_batch(
        {"packed_sequence_slices": ((0, 3), (3, 8)), "tail_padding_length": torch.tensor(5, dtype=torch.int32)}
    )


def test_glm5_next_packing_guard_ignores_accelerator_tail_without_sync():
    from veomni.models.transformers.glm5_next.modeling_glm5_next import _reject_packed_multi_sample_batch

    class _AccelTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, torch.as_tensor(data, dtype=torch.int32), require_grad=False)

        @property
        def device(self):
            return torch.device("meta")

        def item(self):
            raise AssertionError("packing guard must not synchronize via .item() on accelerator tensors")

        def __int__(self):
            raise AssertionError("packing guard must not synchronize via int() on accelerator tensors")

    accel = _AccelTensor(5)
    # Without a host pad length, the pad segment still counts — and must not sync.
    try:
        _reject_packed_multi_sample_batch({"packed_sequence_slices": ((0, 3), (3, 8)), "tail_padding_length": accel})
    except ValueError as exc:
        assert "packed multi-sample" in str(exc)
    else:
        raise AssertionError("expected rejection when accelerator pad length is ignored")

    _reject_packed_multi_sample_batch(
        {
            "packed_sequence_slices": ((0, 3), (3, 8)),
            "tail_padding_length": accel,
            "tail_padding_length_host": 5,
        }
    )


def test_glm5_next_rejects_accelerator_cu_without_host_slices():
    from veomni.models.transformers.glm5_next.modeling_glm5_next import _reject_packed_multi_sample_batch

    class _AccelCu(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, torch.as_tensor(data, dtype=torch.int32), require_grad=False)

        @property
        def device(self):
            return torch.device("meta")

        def item(self):
            raise AssertionError("packing guard must not synchronize via .item() on accelerator cu_seq_lens_q")

        def __int__(self):
            raise AssertionError("packing guard must not synchronize via int() on accelerator cu_seq_lens_q")

    # Single sample stays allowed without reading values.
    _reject_packed_multi_sample_batch({"cu_seq_lens_q": _AccelCu([0, 8])})
    # numel>2 is ambiguous without host slices: a host pad length alone cannot
    # prove the last segment is padding without syncing segment lengths.
    for kwargs in (
        {"cu_seq_lens_q": _AccelCu([0, 3, 8])},
        {"cu_seq_lens_q": _AccelCu([0, 3, 8]), "tail_padding_length_host": 5},
        {"cu_seq_lens_q": _AccelCu([0, 3, 8]), "tail_padding_length_host": 2},
    ):
        try:
            _reject_packed_multi_sample_batch(kwargs)
        except ValueError as exc:
            assert "packed multi-sample" in str(exc)
            assert "packed_sequence_slices" in str(exc)
        else:
            raise AssertionError("expected rejection for accelerator multi-boundary cu without host slices")
    # Collator host slices still allow the one-sample + pad layout.
    _reject_packed_multi_sample_batch(
        {
            "cu_seq_lens_q": _AccelCu([0, 3, 8]),
            "packed_sequence_slices": ((0, 3), (3, 8)),
            "tail_padding_length_host": 5,
        }
    )


def test_eager_dsa_zeros_empty_query_rows():
    from veomni.models.transformers.glm5_next.modeling_glm5_next import eager_attention_forward

    module = SimpleNamespace(num_key_value_groups=1, training=False)
    query = torch.ones(1, 1, 2, 4)
    key = torch.ones(1, 1, 2, 4)
    value = torch.ones(1, 1, 2, 4)
    min_dtype = torch.finfo(torch.float32).min
    # First query selects nothing; second query selects both keys.
    attention_mask = torch.tensor([[[[min_dtype, min_dtype], [0.0, 0.0]]]], dtype=torch.float32)
    attn_output, attn_weights = eager_attention_forward(
        module, query, key, value, attention_mask, scaling=1.0, dropout=0.0
    )
    assert torch.equal(attn_weights[0, 0, 0], torch.zeros(2))
    assert torch.allclose(attn_weights[0, 0, 1].sum(), torch.tensor(1.0))
    assert attn_output.shape == (1, 2, 1, 4)


def test_glm5_next_sdpa_backends_zero_only_empty_dsa_query_rows(monkeypatch):
    hidden_states = torch.randn(1, 4, 64)
    attention_mask = torch.ones(1, 4, dtype=torch.bool)

    for impl in ("sdpa", "veomni_sdpa"):
        ops = eager_ops_config()
        ops.attn_implementation = impl
        config = _tiny_config()
        model = _build_ours(config, ops=ops)
        attention = model.layers[1].self_attn

        def one_invalid_topk_row(_topk=config.index_topk, **kwargs):
            batch, seq = kwargs["hidden_states"].shape[:2]
            topk = torch.zeros(
                (batch, seq, _topk),
                dtype=torch.int32,
                device=kwargs["hidden_states"].device,
            )
            topk[:, 0] = -1
            return topk

        monkeypatch.setattr(attention.indexer, "forward", one_invalid_topk_row)
        projected = {}

        def capture_o_proj_input(module, args, _projected=projected):
            _projected["hidden_states"] = args[0]

        hook = attention.o_proj.register_forward_pre_hook(capture_o_proj_input)
        attention(hidden_states, attention_mask=attention_mask)
        hook.remove()

        assert torch.equal(projected["hidden_states"][:, 0], torch.zeros_like(projected["hidden_states"][:, 0]))
        assert torch.count_nonzero(projected["hidden_states"][:, 1:]) > 0


def test_glm5_next_rejects_context_parallel(monkeypatch):
    from veomni.models.transformers.glm5_next import modeling_glm5_next as gen

    monkeypatch.setattr(
        gen,
        "get_parallel_state",
        lambda: SimpleNamespace(
            sp_enabled=True,
            ulysses_enabled=False,
            ulysses_size=1,
            cp_size=2,
            sp_group=None,
            sp_size=2,
        ),
    )
    config = _tiny_config()
    ours = _build_ours(config, architecture="Glm5NextForCausalLM")
    input_ids = torch.randint(3, config.vocab_size, (1, 8))
    try:
        ours(input_ids=input_ids, use_cache=False)
    except ValueError as exc:
        assert "does not support context parallelism" in str(exc)
    else:
        raise AssertionError("expected context-parallel rejection")


def test_glm5_next_rejects_orphan_shared_indexer():
    config = _tiny_config()
    config.layer_types = [
        "linear_attention",
        "indexed_attention",
        "linear_attention",
        "indexed_attention",
    ]
    config.indexer_types = ["full", "full", "full", "shared"]
    try:
        _build_ours(config)
    except ValueError as exc:
        assert "shared requires the previous layer" in str(exc)
    else:
        raise AssertionError("expected orphan shared indexer rejection")


def test_glm5_next_vlm_sp_slices_dict_attention_mask(monkeypatch):
    """Under Ulysses SP2, Glm5NextModel.forward slices full-seq dict masks without crashing."""
    from types import SimpleNamespace

    from veomni.models.transformers.glm5_next import modeling_glm5_next as mod

    class _FakeTextTower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_mask = None
            self.seen_embeds_shape = None

        def forward(self, *, inputs_embeds=None, attention_mask=None, **kwargs):
            self.seen_embeds_shape = tuple(inputs_embeds.shape)
            self.seen_mask = attention_mask
            return SimpleNamespace(
                last_hidden_state=inputs_embeds,
                cache=None,
                hidden_states=None,
                attentions=None,
            )

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                image_token_id=1,
                video_token_id=2,
                return_dict=True,
                output_attentions=False,
                output_hidden_states=False,
                use_cache=False,
            )
            self.language_model = _FakeTextTower()
            self.embed = torch.nn.Embedding(32, 8)

        def get_input_embeddings(self):
            return self.embed

        def get_placeholder_mask(self, input_ids, inputs_embeds=None):
            shape = input_ids.shape if input_ids is not None else inputs_embeds.shape[:2]
            empty = torch.zeros(shape, dtype=torch.bool)
            return empty, empty

    fake_model = _FakeModel()
    fake_ps = SimpleNamespace(
        cp_enabled=False,
        cp_size=1,
        sp_enabled=False,
        ulysses_enabled=True,
        sp_group="sp2",
        fsdp_enabled=False,
    )
    monkeypatch.setattr(mod, "get_parallel_state", lambda: fake_ps)
    monkeypatch.setattr(
        mod,
        "slice_input_tensor",
        lambda tensor, dim, group=None: tensor.chunk(2, dim=dim)[0],
    )

    full_mask = torch.ones(1, 8, dtype=torch.bool)
    presliced_mask = torch.ones(1, 4, dtype=torch.bool)
    mask_dict = {
        "indexed_attention": full_mask,
        "linear_attention": presliced_mask,
    }
    mod.Glm5NextModel.forward(
        fake_model,
        input_ids=torch.full((1, 8), 5, dtype=torch.long),
        attention_mask=mask_dict,
        position_ids=torch.arange(8, dtype=torch.long).view(1, 8),
    )

    assert fake_model.language_model.seen_embeds_shape == (1, 4, 8)
    assert isinstance(fake_model.language_model.seen_mask, dict)
    assert fake_model.language_model.seen_mask["indexed_attention"].shape == (1, 4)
    assert fake_model.language_model.seen_mask["linear_attention"].shape == (1, 4)


def test_glm5_next_cached_decode_matches_hf(monkeypatch):
    """DynamicCache and StaticCache prefill, decode, and reset match HF 5.27.0."""
    import warnings

    from transformers import DynamicCache, StaticCache

    _unwrap_glm5_next_cpu_kernels(monkeypatch)
    torch.manual_seed(42)
    config = _tiny_config()
    hf = HFGlm5NextTextModel(config).eval()
    ours = _build_ours(config).eval()
    ours.load_state_dict(hf.state_dict())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)

        for cache_kind in ("dynamic", "static"):
            for padded in (False, True):
                hf_cache = (
                    DynamicCache(config=config)
                    if cache_kind == "dynamic"
                    else StaticCache(config=config, max_cache_len=16)
                )
                our_cache = (
                    DynamicCache(config=config)
                    if cache_kind == "dynamic"
                    else StaticCache(config=config, max_cache_len=16)
                )

                input_ids = torch.randint(0, config.vocab_size, (2, 6))
                attn_mask = torch.ones_like(input_ids)
                if padded:
                    attn_mask[0, :2] = 0

                with torch.no_grad():
                    out_hf = hf(input_ids=input_ids, attention_mask=attn_mask, cache=hf_cache, use_cache=True)
                    out_ours = ours(input_ids=input_ids, attention_mask=attn_mask, cache=our_cache, use_cache=True)
                    torch.testing.assert_close(
                        out_ours.last_hidden_state, out_hf.last_hidden_state, atol=1e-5, rtol=1e-5
                    )
                    assert int(our_cache.get_seq_length(0)) == int(our_cache.get_seq_length(1)) == 6

                    for step in range(3):
                        nxt = torch.randint(0, config.vocab_size, (2, 1))
                        attn_mask = torch.cat([attn_mask, torch.ones((2, 1), dtype=attn_mask.dtype)], dim=1)
                        out_hf = hf(input_ids=nxt, attention_mask=attn_mask, cache=hf_cache, use_cache=True)
                        out_ours = ours(input_ids=nxt, attention_mask=attn_mask, cache=our_cache, use_cache=True)
                        torch.testing.assert_close(
                            out_ours.last_hidden_state, out_hf.last_hidden_state, atol=1e-5, rtol=1e-5
                        )
                        assert int(our_cache.get_seq_length(0)) == int(our_cache.get_seq_length(1)) == 7 + step

                if cache_kind == "static" and not padded:
                    hf_cache.reset()
                    our_cache.reset()
                    ids2 = torch.randint(0, config.vocab_size, (2, 5))
                    m2 = torch.ones_like(ids2)
                    with torch.no_grad():
                        out_hf = hf(input_ids=ids2, attention_mask=m2, cache=hf_cache, use_cache=True)
                        out_ours = ours(input_ids=ids2, attention_mask=m2, cache=our_cache, use_cache=True)
                        torch.testing.assert_close(
                            out_ours.last_hidden_state, out_hf.last_hidden_state, atol=1e-5, rtol=1e-5
                        )
                        nxt = torch.randint(0, config.vocab_size, (2, 1))
                        m2 = torch.cat([m2, torch.ones((2, 1), dtype=m2.dtype)], dim=1)
                        out_hf = hf(input_ids=nxt, attention_mask=m2, cache=hf_cache, use_cache=True)
                        out_ours = ours(input_ids=nxt, attention_mask=m2, cache=our_cache, use_cache=True)
                        torch.testing.assert_close(
                            out_ours.last_hidden_state, out_hf.last_hidden_state, atol=1e-5, rtol=1e-5
                        )

    assert not caught, f"Unexpected FutureWarnings during cached decode: {[str(w.message) for w in caught]}"


def test_glm5_next_generate_dynamic_and_static_matches_hf(monkeypatch):
    """VLM and CausalLM generate() work under transformers 5.27.0 dynamic and static caches."""
    from transformers.models.glm5_next.modeling_glm5_next import (
        Glm5NextForConditionalGeneration as HFGlm5NextForConditionalGeneration,
    )

    _unwrap_glm5_next_cpu_kernels(monkeypatch)
    torch.manual_seed(11)
    mm_config = _tiny_mm_config()
    hf_vlm = HFGlm5NextForConditionalGeneration(mm_config).eval()
    ours_vlm = _build_ours(mm_config, architecture="Glm5NextForConditionalGeneration").eval()
    ours_vlm.load_state_dict(hf_vlm.state_dict())

    prompt = torch.randint(0, mm_config.text_config.vocab_size, (2, 5))
    mask = torch.ones_like(prompt)
    mask[0, :1] = 0
    for cache_impl in ("dynamic", "static"):
        with torch.no_grad():
            g_hf = hf_vlm.generate(
                input_ids=prompt,
                attention_mask=mask,
                max_new_tokens=4,
                do_sample=False,
                cache_implementation=cache_impl,
            )
            g_ours = ours_vlm.generate(
                input_ids=prompt,
                attention_mask=mask,
                max_new_tokens=4,
                do_sample=False,
                cache_implementation=cache_impl,
            )
        assert torch.equal(g_hf, g_ours), f"VLM generate mismatch for cache_implementation={cache_impl!r}"

    text_config = _tiny_config()
    ours_clm = _build_ours(text_config, architecture="Glm5NextForCausalLM").eval()
    prompt_t = torch.randint(0, text_config.vocab_size, (2, 5))
    mask_t = torch.ones_like(prompt_t)
    with torch.no_grad():
        g_dyn = ours_clm.generate(
            input_ids=prompt_t,
            attention_mask=mask_t,
            max_new_tokens=4,
            do_sample=False,
            cache_implementation="dynamic",
        )
        g_sta = ours_clm.generate(
            input_ids=prompt_t,
            attention_mask=mask_t,
            max_new_tokens=4,
            do_sample=False,
            cache_implementation="static",
        )
    assert torch.equal(g_dyn, g_sta)
