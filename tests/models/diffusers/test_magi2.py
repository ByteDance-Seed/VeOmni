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

"""Coverage for the MAGI-2 checkpoint layout and training path."""

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.tiny_configs import tiny_magi2_config
from tests.ops.tol import EAGER_ATOL, EAGER_GRAD_ATOL, EAGER_GRAD_RTOL, EAGER_RTOL
from veomni.arguments import OpsImplementationConfig
from veomni.models import build_foundation_model, load_model_weights
from veomni.models.diffusers.magi2.attention import FourierRope, apply_rope
from veomni.models.diffusers.magi2.configuration_magi2 import Magi2Config, Magi2MoEConfig
from veomni.models.diffusers.magi2.modeling_magi2 import Magi2Transformer
from veomni.models.diffusers.magi2.moe import Magi2Experts
from veomni.ops import VeomniOp
from veomni.utils.device import get_device_type


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _build(config, dtype="float32", device="cpu"):
    return build_foundation_model(
        config,
        torch_dtype=dtype,
        init_device=device,
        ops_implementation=OpsImplementationConfig(attn_implementation="eager", rms_norm_implementation="eager"),
    )


def _sample():
    # Interleaved modalities. Row 5 is a video reference, row 6 is text padding.
    return dict(
        x=torch.randn(7, 8, requires_grad=True),
        text=torch.randn(3, 12, requires_grad=True),
        coords=torch.tensor([[i, i / 2, 0, 1, 3, 1, 4, 3, 1, 2] for i in range(7)]),
        modality=torch.tensor([2, 0, 1, 0, 2, 0, 2]),
        time_features=torch.randn(7, 8),
        valid=6,
        training_target=torch.randn(7, 8),
        loss_mask=torch.tensor([1, 1, 1, 1, 1, 0, 1]),
    )


def test_magi2_joint_training(tmp_path):
    torch.manual_seed(73)
    tiny_magi2_config().save_pretrained(tmp_path)
    model = _build(str(tmp_path))
    model.activation_checkpointing_enable({"use_reentrant": False})
    experts = model.block.layers[1].mlp.moe_mlp
    model.freeze_routed_experts()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    sample = _sample()
    sample["coords"][-1] = torch.nan
    out = model(**sample)
    pred = out.predictions[0]
    target = sample["training_target"]
    torch.testing.assert_close(out.loss["mse_video"], F.mse_loss(pred[[1, 3], :4], target[[1, 3], :4]))
    torch.testing.assert_close(out.loss["mse_audio"], F.mse_loss(pred[2], target[2]))
    assert not pred[[0, 4, 6]].count_nonzero() and not pred[[1, 3, 5], 4:].count_nonzero()
    sum(out.loss.values()).backward()
    assert experts.W_gate_up.grad is None and experts.W_down.grad is None
    assert sample["text"].grad[-1].count_nonzero() == 0
    projection = model.block.layers[0].attention.linear_qkv.weight
    for tensor in (projection, experts.router.weight, sample["text"], sample["x"]):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0
    before = projection.detach().clone()
    optimizer.step()
    assert not torch.equal(before, projection)


def test_magi2_safetensors_and_microbatch(tmp_path):
    torch.manual_seed(47)
    model = _build(tiny_magi2_config(), "bfloat16")
    model.block.layers[1].mlp.moe_mlp.router.expert_bias.normal_()
    save_file(model.state_dict(), tmp_path / "model.safetensors")
    loaded = _build(tiny_magi2_config(), "bfloat16", "meta")
    assert all(tensor.is_meta for tensor in loaded.state_dict().values())
    load_model_weights(loaded, str(tmp_path), init_device="cpu")
    torch.testing.assert_close(loaded.state_dict(), model.state_dict(), atol=0, rtol=0)

    first, second = _sample(), _sample()
    # Omit the audio row from the shorter sample.
    second["valid"] -= 1
    for key in ("x", "coords", "modality", "time_features", "training_target", "loss_mask"):
        second[key] = second[key][[0, 1, 3, 4, 5, 6]]
    batch = {key: [first[key], second[key]] for key in first}
    out = loaded(**batch, modality_sizes=[(3, 1, 3), (3, 0, 3)])
    a, b = model(**first), model(**second)
    assert b.loss["mse_audio"] == 0
    torch.testing.assert_close(out.predictions, a.predictions + b.predictions)
    for key, loss in out.loss.items():
        torch.testing.assert_close(loss, (a.loss[key] + b.loss[key]) / 2)
    sum(out.loss.values()).backward()
    assert torch.isfinite(loaded.block.layers[0].attention.sinks.grad).all()


def _check_fsdp_coordinates(weights_path):
    from collections import Counter
    from copy import deepcopy
    from functools import partial

    from veomni.arguments.arguments_types import AcceleratorConfig, MixedPrecisionConfig
    from veomni.distributed.parallel_state import init_parallel_state_from_config, use_parallel_state
    from veomni.distributed.torch_parallelize import build_parallelize_model

    state = init_parallel_state_from_config(AcceleratorConfig(dp_shard_size=2, dp_replicate_size=1), name="magi2")
    with use_parallel_state(state):
        model = build_parallelize_model(
            _build(tiny_magi2_config(), device="meta"),
            weights_path=str(weights_path),
            init_device="meta",
            mixed_precision=MixedPrecisionConfig(enable=True, param_dtype="bfloat16"),
            enable_gradient_checkpointing=True,
            enable_reentrant=False,
        )
        reference = _build(tiny_magi2_config(), "bfloat16", "meta")
        load_model_weights(reference, str(weights_path), init_device="cpu")
        expected_state = reference.state_dict()
        calls = Counter()

        # Read the actual unsharded values, including both FP32 and BF16 projections.
        def check_weights(path, module, _):
            for name, tensor in (*module.named_parameters(recurse=False), *module.named_buffers(recurse=False)):
                key = f"{path}.{name}"
                torch.testing.assert_close(tensor, expected_state[key], rtol=0, atol=0, msg=key)
                calls[key] += 1

        for path, module in model.named_modules():
            module.register_forward_pre_hook(partial(check_weights, path))

        torch.manual_seed(177)
        sample = _sample()
        coords = sample["coords"]
        coords[4] = coords[0]
        coords[0, 0], coords[4, 0] = 256, 257
        expected = reference.pre_adapter.rope(coords)
        assert not torch.equal(expected[0], expected[4])

        def check_inputs(_, inputs):
            x, table, _ = inputs
            assert x.dtype == torch.bfloat16
            torch.testing.assert_close(table, expected, rtol=0, atol=0)

        for block in model.block.layers:
            block.attention.register_forward_pre_hook(check_inputs)
        ref_sample = deepcopy(sample)
        ref = reference(**ref_sample)
        out = model(**sample)
        torch.testing.assert_close(out.predictions, ref.predictions, rtol=0, atol=0)
        sum(ref.loss.values()).backward()
        sum(out.loss.values()).backward()
        assert calls.keys() == expected_state.keys()
        for i in range(len(model.block.layers)):
            assert calls[f"block.layers.{i}.attention.sinks"] == 2  # Forward and recompute.
        for key in ("x", "text"):
            assert torch.isfinite(sample[key].grad).all()
            torch.testing.assert_close(sample[key].grad, ref_sample[key].grad, rtol=0, atol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="cpu"))
def test_magi2_fsdp_preserves_rotary_coordinates(tmp_path):
    from tests.tools.launch_utils import torchrun

    torch.manual_seed(73)
    save_file(_build(tiny_magi2_config()).state_dict(), tmp_path / "model.safetensors")
    torchrun(_check_fsdp_coordinates, 2, tmp_path)


def test_magi2_attention_selection():
    model = Magi2Transformer(tiny_magi2_config(), attn_implementation="eager")
    assert all(layer.attention.veomni_attn.impl == "eager" for layer in model.block.layers)
    with pytest.raises(ValueError, match="MAGI-2 requires eager"):
        Magi2Transformer(tiny_magi2_config(), attn_implementation="sdpa")


def test_magi2_rejects_unsupported_expert_quantization():
    ops = OpsImplementationConfig(
        attn_implementation="eager", moe_implementation={"name": "qat", "kwargs": {"dtype": "fp8"}}
    )
    with pytest.raises(ValueError, match="MAGI-2.*moe_implementation"):
        build_foundation_model(tiny_magi2_config(), init_device="meta", ops_implementation=ops)


def test_magi2_base_meta():
    # sand-ai/MAGI-2@b2622a9, 41 safetensors headers. No checkpoint data needed.
    with torch.device("meta"):
        model = _build(Magi2Config(), "bfloat16", "meta")
    state = model.state_dict()
    assert all(tensor.is_meta for tensor in state.values())
    assert len(state) == 856
    assert sum(p.numel() for p in model.parameters()) == 482_259_313_024
    assert sum(v.nbytes for v in state.values()) == 965_086_119_424
    assert state["block.layers.0.attention.linear_qkv.weight"].shape == (30720, 6144)
    assert state["block.layers.37.mlp.moe_mlp.W_gate_up"].shape == (4096, 4096, 512)
    assert state["block.layers.37.mlp.moe_mlp.W_down"].shape == (4096, 512, 2048)


def test_gqa_sinks_match_explicit_zero_value_token():
    rng = torch.Generator().manual_seed(43)
    inputs = [
        torch.randn(*shape, generator=rng, requires_grad=True) for shape in ((6, 4, 8), (6, 2, 8), (6, 2, 8), (4,))
    ]
    q, k, v, sinks = inputs
    valid = 5
    attention = VeomniOp("attention", "bidirectional_sink", "eager")
    with pytest.raises(ValueError, match="one sink"):
        attention(q, k, v, sinks[None])
    actual = attention(q[:valid], k, v, sinks)

    # Independent oracle: append one key logit and one zero value to every head, then use a single softmax.
    keys, values = (t.repeat_interleave(2, dim=1).transpose(0, 1) for t in (k, v))
    logits = (q[:valid].transpose(0, 1) @ keys.transpose(1, 2)) / 8**0.5
    weights = torch.cat((logits, sinks[:, None, None].expand(-1, valid, 1)), dim=-1).softmax(-1)
    expected = (weights @ F.pad(values, (0, 0, 0, 1))).transpose(0, 1)
    torch.testing.assert_close(actual, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    grad = torch.randn(actual.shape, generator=rng)
    actual_grads = torch.autograd.grad(actual, inputs, grad)
    expected_grads = torch.autograd.grad(expected, inputs, grad)
    torch.testing.assert_close(actual_grads, expected_grads, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_four_axis_rope_rotates_only_first_96_channels():
    coords = torch.tensor([[3, 1.5, 0, 7, 3, 5, 9, 5, 3, 5], [4, 2, 0, 0, 1, 1, 1, 1, 1, 1]])
    rope = FourierRope(96, multimodal=True).bfloat16()(coords)
    x = torch.randn(2, 3, 128, generator=torch.Generator().manual_seed(7))
    actual = apply_rope(x, rope)

    positions = torch.tensor([[3, 3, -1, 1.5], [4, 2, 0, 0]])
    angles = (positions[..., None] * 10000 ** (-torch.arange(12) / 12)).flatten(1)
    rotated = torch.complex(x[..., :48], x[..., 48:96]) * torch.polar(torch.ones_like(angles), angles)[:, None]
    expected = torch.cat((rotated.real, rotated.imag, x[..., 96:]), dim=-1)
    torch.testing.assert_close(actual, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)


def _all_experts(module, config, inputs):
    outputs = []
    for head, x in enumerate(inputs.chunk(config.num_heads, dim=-1)):
        start = head * config.num_experts
        bank = slice(start, start + config.num_experts)
        scores = F.linear(x, module.router.weight[bank]).sigmoid()
        rank = (scores + module.router.expert_bias[bank]).argsort(descending=True)
        mask = torch.zeros_like(scores).scatter_(1, rank[:, : config.top_k], 1)
        active = scores * mask
        weights = active / active.sum(-1, keepdim=True) * config.route_scale
        values = []
        for expert in range(start, start + config.num_experts):
            gate, up = F.linear(x, module.W_gate_up[expert]).chunk(2, dim=-1)
            gate = gate.clamp(max=7)
            hidden = gate * (gate * 1.702).sigmoid() * (up.clamp(-7, 7) + 1)
            values.append(F.linear(hidden, module.W_down[expert]))
        outputs.append((torch.stack(values, dim=1) * weights.unsqueeze(-1)).sum(1))
    return torch.cat(outputs, dim=-1)


@pytest.mark.parametrize("frozen", [False, True])
def test_magi2_routed_experts(frozen):
    torch.manual_seed(532)
    config = tiny_magi2_config().moe_config
    # Exercise both padded grouped GEMMs in the frozen case.
    if frozen:
        config.expert_intermediate_size = 6
    width = 6 * config.num_heads if frozen else config.split_merge_intermediate_size
    module = Magi2Experts(width, config)
    module.W_gate_up.requires_grad_(not frozen)
    module.W_down.requires_grad_(not frozen)
    # Force one selected and one unused expert per head, regardless of their uncorrected scores.
    bias = module.router.expert_bias.view(config.num_heads, -1)
    bias[:, 0] = 2.0
    bias[:, -1] = -2.0
    x = torch.randn(7, width, requires_grad=True)
    # Exercise both clamp directions on the selected expert.
    with torch.no_grad():
        x[0, 0] = 1.0
        module.W_gate_up[0, 0, 0] = 12.0
        module.W_gate_up[0, -1, 0] = -12.0
    actual = module(x)
    expected = _all_experts(module, config, x)
    torch.testing.assert_close(actual, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    wrt = [x, *(p for p in module.parameters() if p.requires_grad)]
    probe = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, wrt, probe)
    reference = torch.autograd.grad(expected, wrt, probe)
    assert grads[0].abs().sum() > 0
    torch.testing.assert_close(grads, reference, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
def test_magi2_top8_input_gradient_preserves_small_contributions():
    device = get_device_type()
    config = Magi2MoEConfig(num_heads=1, num_experts=8, top_k=8, route_scale=8, expert_intermediate_size=16)
    module = Magi2Experts(16, config).bfloat16().requires_grad_(False)
    module.router.float()
    module.router.weight.zero_()
    module.router.expert_bias.copy_(torch.arange(8))
    module.W_gate_up.zero_()
    module.W_down.zero_()
    # With uniform weights and a zero gate, the gate derivative is 1/2. Each expert contributes
    # its down-projection coefficient to dx. BF16 additions can lose the units next to either sign of 512.
    module.W_gate_up[:, 0, 0] = 2
    module.W_down[:, 0, 0] = torch.tensor([512, 1, 1, 1, 1, 1, 1, -512])
    module.to(device)
    x = torch.zeros(1, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
    module(x)[0, 0].backward()
    assert x.grad[0, 0] == 6
