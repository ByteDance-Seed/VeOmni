"""Packed-boundary contracts for Qwen4-Exp's internal text submodule.

The modeling registry rejects standalone ``Qwen4ExpTextModel``
(``qwen4_exp_text``). These tests construct that class directly because QSA,
GDN, and PLE packing live on the text stack inside the registered
``Qwen4ExpForConditionalGeneration``.
"""

import importlib

import pytest
import torch
from transformers import Qwen4ExpConfig

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools.training_utils import make_eager_ops_config
from veomni.models.configuration_base import as_veomni_config
from veomni.utils.seqlen_pos_transform_utils import packed_sequence_slices_from_cu_seqlens


def _load_text_model_class():
    module = importlib.import_module("veomni.models.transformers.qwen4_exp.modeling_qwen4_exp")
    return module.Qwen4ExpTextModel


def _forward_varlen(model, input_ids: torch.Tensor, packed_seq_lens: tuple[int, ...]) -> torch.Tensor:
    text_positions = torch.cat([torch.arange(length) for length in packed_seq_lens]).view(1, -1)
    position_ids = text_positions.unsqueeze(0).expand(4, -1, -1)
    cu_seq_lens_q = torch.tensor(
        [0, *torch.tensor(packed_seq_lens).cumsum(dim=0).tolist()],
        dtype=torch.int32,
        device=input_ids.device,
    )
    return model(
        input_ids=input_ids,
        position_ids=position_ids,
        attention_mask=None,
        use_cache=False,
        cu_seq_lens_q=cu_seq_lens_q,
        packed_sequence_slices=packed_sequence_slices_from_cu_seqlens(cu_seq_lens_q),
    ).last_hidden_state


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_packed_seq_lens_use_host_slices_without_reading_device_values():
    from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import _qwen4_exp_packed_seq_lens

    # Meta tensors have shape but no values. A device-to-host read would fail.
    cu = torch.empty(3, device="meta", dtype=torch.int32)
    assert _qwen4_exp_packed_seq_lens(cu, ((0, 5), (5, 12)), 1, 12) == (5, 7)
    assert _qwen4_exp_packed_seq_lens(torch.tensor([0, 5, 12]), None, 1, 12) == (5, 7)
    with pytest.raises(ValueError, match="number of segments"):
        _qwen4_exp_packed_seq_lens(cu, ((0, 12),), 1, 12)
    with pytest.raises(ValueError, match="contiguous"):
        _qwen4_exp_packed_seq_lens(cu, ((0, 5), (6, 13)), 1, 12)
    with pytest.raises(ValueError, match="complete sequence"):
        _qwen4_exp_packed_seq_lens(cu, ((0, 5), (5, 11)), 1, 12)


def test_qwen4_exp_packed_matches_separate_outputs_and_gradients():
    """QSA, GDN, and PLE must reset state at every explicit packed boundary."""
    torch.manual_seed(0)

    config = Qwen4ExpConfig.from_pretrained("tests/toy_config/qwen4_exp_toy/config.json").text_config
    as_veomni_config(config, validate=False)._set_ops_implementation(make_eager_ops_config())
    config.use_cache = False
    text_model_cls = _load_text_model_class()
    packed_model = text_model_cls(config).float().eval()
    assert packed_model.layers[0].linear_attn.veomni_rms_norm_gated.op == "rms_norm_gated"
    assert packed_model.layers[1].self_attn.q_norm.veomni_rms_norm.variant == "offset"
    assert packed_model.layers[1].self_attn.q_norm.group_size is None
    grouped_norm = next(
        module
        for module in packed_model.modules()
        if type(module).__name__ == "Qwen4ExpTextRMSNorm" and module.group_size is not None
    )
    assert grouped_norm.veomni_rms_norm.variant == "offset"
    assert grouped_norm.group_size == config.hidden_size
    separate_model = text_model_cls(config).float().eval()
    separate_model.load_state_dict(packed_model.state_dict())

    packed_seq_lens = (5, 7)
    input_ids = torch.randint(0, config.vocab_size, (1, sum(packed_seq_lens)))
    packed_output = _forward_varlen(packed_model, input_ids, packed_seq_lens)
    separate_output = torch.cat(
        [
            _forward_varlen(separate_model, segment, (segment.shape[1],))
            for segment in input_ids.split(packed_seq_lens, dim=1)
        ],
        dim=1,
    )

    torch.testing.assert_close(packed_output, separate_output, rtol=1e-5, atol=1e-6)

    loss_weights = torch.randn_like(packed_output)
    (packed_output * loss_weights).sum().backward()
    (separate_output * loss_weights).sum().backward()
    packed_grads = {name: parameter.grad for name, parameter in packed_model.named_parameters()}
    separate_grads = {name: parameter.grad for name, parameter in separate_model.named_parameters()}
    assert packed_grads.keys() == separate_grads.keys()
    for name in packed_grads:
        assert (packed_grads[name] is None) == (separate_grads[name] is None), name
        if packed_grads[name] is None:
            continue
        torch.testing.assert_close(packed_grads[name], separate_grads[name], rtol=1e-4, atol=1e-5)


def test_qwen4_exp_text_model_accepts_explicit_packing_metadata():
    config = Qwen4ExpConfig.from_pretrained("tests/toy_config/qwen4_exp_toy/config.json").text_config
    as_veomni_config(config, validate=False)._set_ops_implementation(make_eager_ops_config())
    config.use_cache = False
    model = _load_text_model_class()(config).float().eval()
    input_ids = torch.randint(0, config.vocab_size, (1, 4))
    position_ids = torch.arange(4).view(1, 1, -1).expand(4, -1, -1)

    output = model(
        input_ids=input_ids,
        position_ids=position_ids,
        attention_mask=None,
        use_cache=False,
        cu_seq_lens_q=torch.tensor([0, input_ids.shape[1]], dtype=torch.int32, device=input_ids.device),
    )
    assert output.last_hidden_state.shape[:2] == input_ids.shape
