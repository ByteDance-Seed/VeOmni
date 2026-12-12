"""Qwen4-Exp storage rounding: NVFP4 QSA K/V and the FP8 QSA indexer operands.

The released checkpoint is trained for vLLM's ``--kv-cache-dtype nvfp4`` and serves the QSA
indexer with ``--attention-config.indexer_kv_dtype fp8``. These tests check that
``kv_round_implementation`` makes training see the same stored values, and that the FP4 row is
bit-identical to an emulation of vLLM's QSA NVFP4 store.
"""

import importlib

import pytest
import torch
from transformers import Qwen4ExpConfig

from tests.tools.training_utils import make_eager_ops_config
from veomni.models.configuration_base import as_veomni_config
from veomni.ops import OP_REGISTRY
from veomni.ops.kernels.kv_round.fp4.eager import fp4_roundtrip
from veomni.ops.kernels.kv_round.plain_e4m3.eager import e4m3_roundtrip
from veomni.utils.device import get_device_type


_FP4_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def vllm_qsa_nvfp4_store_emulation(x: torch.Tensor) -> torch.Tensor:
    """Torch restatement of vLLM's QSA NVFP4 store (``qsa_nvfp4._store_qat_row``) plus dequant.

    16-wide groups, scale = clamp(amax * fp32(1/6), 2**-9, 448) rounded to E4M3, codes picked by
    comparing |x| with the scaled E2M1 midpoints (ties at .25/1.25/2.5/5 round down, at
    .75/1.75/3.5 round up), no global scale.
    """
    x = x.float()
    groups = x.reshape(*x.shape[:-1], -1, 16)
    mag = groups.abs()
    amax = mag.amax(-1, keepdim=True)
    scale = (amax * torch.tensor(1.0 / 6.0)).clamp(2.0**-9, 448.0).to(torch.float8_e4m3fn).float()
    code = (
        (mag > 0.25 * scale).int()
        + (mag >= 0.75 * scale).int()
        + (mag > 1.25 * scale).int()
        + (mag >= 1.75 * scale).int()
        + (mag > 2.5 * scale).int()
        + (mag >= 3.5 * scale).int()
        + (mag > 5.0 * scale).int()
    )
    out = _FP4_VALUES[code] * scale
    return torch.where(torch.signbit(groups), -out, out).reshape_as(x)


def test_fp4_row_matches_vllm_qsa_nvfp4_store_on_bf16_inputs():
    torch.manual_seed(0)
    for _ in range(8):
        # Per-row dynamic range spans many binades, as post-RoPE K/V rows do.
        x = (torch.randn(1024, 256) * torch.exp(torch.randn(1024, 1) * 3)).bfloat16()
        ours = fp4_roundtrip(x.float(), block_size=16, scale_fmt="e4m3")
        assert torch.equal(ours, vllm_qsa_nvfp4_store_emulation(x))


def test_fp4_row_matches_vllm_at_rounding_midpoints():
    # Every positive finite E4M3 value ``s`` as a block's scale: an amax of ``6 * s`` gives exactly ``s``.
    scales = torch.arange(1, 127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()[:, None]
    ties = scales * torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    blocks = torch.zeros(len(scales), 3, 16)
    blocks[:, 0, :7] = ties.nextafter(torch.zeros_like(ties))
    blocks[:, 1, :7] = ties
    blocks[:, 2, :7] = ties.nextafter(torch.full_like(ties, torch.inf))
    blocks[..., -1] = 6.0 * scales
    for signed in (blocks, -blocks):
        assert torch.equal(fp4_roundtrip(signed, 16, "e4m3"), vllm_qsa_nvfp4_store_emulation(signed))
    # The middle row really sits on the ties: each resolves to the even E2M1 code.
    ties_to_even = scales * torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0])
    assert torch.equal(fp4_roundtrip(blocks, 16, "e4m3")[:, 1, :7], ties_to_even)


# ``eager`` on CPU is the reference. ``triton`` is the row an accelerator host resolves; it runs on
# device tensors in BF16, the operand dtype of training, and is skipped where the registry has no
# such row (no CUDA, or NVIDIA below SM89).
_ROUNDING_ROWS = [
    pytest.param("eager", "cpu", torch.float32, id="eager"),
    pytest.param("triton", get_device_type(), torch.bfloat16, id="triton-bf16"),
]


def _require_rows(impl: str, device: str) -> None:
    """Skip unless this host can run ``impl`` for both rounding variants the model uses."""
    if impl == "eager":
        return
    if device == "cpu":
        pytest.skip(f"the {impl} rounding rows need an accelerator")
    for variant in ("fp4", "plain_e4m3"):
        if impl not in OP_REGISTRY.list_available("kv_round", variant):
            pytest.skip(f"the registry reports no usable kv_round {variant} {impl} row on this device")


def _text_model(kv_round_implementation, *, device="cpu", dtype=torch.float32):
    module = importlib.import_module("veomni.models.transformers.qwen4_exp.modeling_qwen4_exp")
    config = Qwen4ExpConfig.from_pretrained("tests/toy_config/qwen4_exp_toy/config.json").text_config
    ops = make_eager_ops_config(kv_round_implementation=kv_round_implementation)
    as_veomni_config(config, validate=False)._set_ops_implementation(ops)
    config.use_cache = False
    return module.Qwen4ExpTextModel(config).to(device=device, dtype=dtype)


def _record_qsa_inputs(model):
    """Record the K/V reaching QSA attention, each indexer rounding call and the indexer's scores."""
    records = {"kv": [], "index": [], "scores": []}
    for layer in model.layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        qsa = attn.veomni_qsa_attn

        def record_qsa(q, k, v, *args, _qsa=qsa, **kwargs):
            records["kv"].append((k.detach().clone(), v.detach().clone()))
            return _qsa(q, k, v, *args, **kwargs)

        attn.veomni_qsa_attn = record_qsa
        index_round = attn.indexer.veomni_kv_round_index

        def record_index(x, _round=index_round):
            out = _round(x)
            records["index"].append((x.detach().clone(), out.detach().clone()))
            return out

        attn.indexer.veomni_kv_round_index = record_index
        indexer = attn.indexer.veomni_qsa_indexer

        def record_scores(scores, *args, _indexer=indexer, **kwargs):
            records["scores"].append(scores.detach().clone())
            return _indexer(scores, *args, **kwargs)

        attn.indexer.veomni_qsa_indexer = record_scores
    return records


def _indexer_scores(q, pooled_keys):
    """The indexer's block scores, restated from ``Qwen4ExpTextQSAIndexer.forward``."""
    scores = torch.einsum("blhd,nd->blnh", q.float(), pooled_keys[0].float())
    return torch.relu(scores).sum(dim=-1) / q.shape[-1] ** 0.5


def _forward(model, input_ids):
    device = input_ids.device
    seq_len = input_ids.shape[1]
    position_ids = torch.arange(seq_len, device=device).view(1, 1, -1).expand(4, 1, -1)
    cu_seq_lens_q = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
    return model(
        input_ids=input_ids,
        position_ids=position_ids,
        attention_mask=None,
        use_cache=False,
        cu_seq_lens_q=cu_seq_lens_q,
    ).last_hidden_state


@pytest.mark.parametrize("impl,device,dtype", _ROUNDING_ROWS)
def test_qsa_kv_and_indexer_operands_are_rounded(impl, device, dtype):
    _require_rows(impl, device)
    torch.manual_seed(0)
    reference = _text_model("none", device=device, dtype=dtype).eval()
    rounded = _text_model(impl, device=device, dtype=dtype).eval()
    rounded.load_state_dict(reference.state_dict())
    input_ids = torch.randint(0, reference.config.vocab_size, (1, 12), device=device)

    # The model's handles dispatch to the requested rows rather than to another implementation.
    rows = {
        (layer.self_attn.veomni_kv_round_fp4.impl, layer.self_attn.indexer.veomni_kv_round_index.impl)
        for layer in rounded.layers
        if getattr(layer, "self_attn", None) is not None
    }
    assert rows == {(impl, impl)}

    ref_records = _record_qsa_inputs(reference)
    new_records = _record_qsa_inputs(rounded)
    with torch.no_grad():
        _forward(reference, input_ids)
        _forward(rounded, input_ids)

    assert ref_records["kv"] and len(ref_records["kv"]) == len(new_records["kv"])
    for (k_ref, v_ref), (k_new, v_new) in zip(ref_records["kv"], new_records["kv"]):
        # Same weights and inputs, so the rounded run sees exactly the reference K/V rounded to NVFP4.
        assert torch.equal(k_new, fp4_roundtrip(k_ref, 16, "e4m3"))
        assert torch.equal(v_new, fp4_roundtrip(v_ref, 16, "e4m3"))
        assert not torch.equal(k_new, k_ref)

    assert ref_records["index"]
    for x, out in ref_records["index"]:
        assert torch.equal(out, x)  # "none" leaves the indexer operands alone
    for x, out in new_records["index"]:
        assert torch.equal(out, e4m3_roundtrip(x))

    # Each indexer rounds its query and then its pooled keys, and scores with both rounded results.
    assert new_records["scores"] and len(new_records["index"]) == 2 * len(new_records["scores"])
    operands = zip(new_records["index"][::2], new_records["index"][1::2], new_records["scores"])
    for (q, _), (pooled_keys, _), scores in operands:
        assert torch.equal(scores, _indexer_scores(e4m3_roundtrip(q), e4m3_roundtrip(pooled_keys)))
        assert not torch.equal(scores, _indexer_scores(q, pooled_keys))


def test_indexer_rounding_can_be_turned_off_by_site():
    """The README's override for serving the indexer cache in BF16."""
    selection = {"name": "eager", "overrides": [{"site": r".*\.qsa_indexer", "name": "none"}]}
    model = _text_model(selection)
    rows = {
        (layer.self_attn.veomni_kv_round_fp4.impl, layer.self_attn.indexer.veomni_kv_round_index.impl)
        for layer in model.layers
        if getattr(layer, "self_attn", None) is not None
    }

    assert rows == {("eager", "none")}


@pytest.mark.parametrize("impl,device,dtype", _ROUNDING_ROWS)
def test_rounding_is_straight_through_in_backward(impl, device, dtype):
    _require_rows(impl, device)
    torch.manual_seed(0)
    model = _text_model(impl, device=device, dtype=dtype).train()
    input_ids = torch.randint(0, model.config.vocab_size, (1, 12), device=device)
    _forward(model, input_ids).float().pow(2).mean().backward()
    for layer in model.layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        for proj in (attn.k_proj, attn.v_proj):
            assert proj.weight.grad is not None
            assert torch.isfinite(proj.weight.grad).all()
            assert proj.weight.grad.abs().sum() > 0
