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

"""USP must preserve existing CP layouts and reject unsupported objectives."""

from types import SimpleNamespace

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments import AcceleratorConfig
from veomni.models import auto
from veomni.ops.kernels.attention.standard import flash
from veomni.trainer.text_dpo_trainer import TextDPOTrainer

from ..tools.training_utils import make_eager_ops_config


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def test_usp_layout_is_explicit(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    with pytest.raises(NotImplementedError, match="cannot be combined"):
        AcceleratorConfig(cp_size=2, ulysses_size=2)
    config = AcceleratorConfig(cp_size=2, ulysses_size=2, cp_layout="zigzag")
    assert config.dp_size == 1


@pytest.mark.parametrize(
    "model_type,layout,backend,allowed",
    [
        ("deepseek_v4", "contiguous", "eager", True),
        ("deepseek_v4", "zigzag", "veomni_flash_attention_2", False),
        ("qwen3", "contiguous", "veomni_flash_attention_2", False),
        ("qwen3", "zigzag", "veomni_flash_attention_2", True),
        ("qwen3", "zigzag", "veomni_flash_attention_4", True),
        ("qwen3", "zigzag", "flash_attention_2", False),
        ("qwen3", "zigzag", "flash_attention_4", False),
        ("qwen3", "zigzag", "veomni_flex_attention", False),
        ("qwen3_next", "zigzag", "veomni_flash_attention_2", False),
    ],
)
def test_cp_model_and_backend_gate(monkeypatch, model_type, layout, backend, allowed):
    monkeypatch.setattr(auto, "is_parallel_state_initialized", lambda: True)
    monkeypatch.setattr(auto, "IS_NPU_AVAILABLE", False)
    monkeypatch.setattr(
        auto, "get_parallel_state", lambda: SimpleNamespace(cp_enabled=True, cp_layout=layout, device_type="cuda")
    )
    config = SimpleNamespace(model_type=model_type, _attn_implementation=backend)
    if allowed:
        auto.check_context_parallel_supported(config)
    else:
        with pytest.raises(NotImplementedError):
            auto.check_context_parallel_supported(config)


@pytest.mark.parametrize(
    "modifier",
    [
        {"dropout": 0.1},
        {"deterministic": True},
        {"sliding_window": 4},
        {"softcap": 1.0},
        {"s_aux": torch.ones(2)},
    ],
)
def test_usp_rejects_attention_modifiers_before_collectives(monkeypatch, modifier):
    monkeypatch.setattr(
        flash, "get_parallel_state", lambda: SimpleNamespace(cp_enabled=True, cp_layout="zigzag", ulysses_enabled=True)
    )

    def forbidden(*args, **kwargs):
        pytest.fail("unsupported attention entered an Ulysses collective")

    monkeypatch.setattr(flash, "prepare_ulysses_qkv", forbidden)
    module = SimpleNamespace(config=SimpleNamespace(_attn_implementation="veomni_flash_attention_2"), is_causal=True)
    q = torch.zeros(1, 2, 8, 4, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="not support"):
        flash.flash_attention_forward(module, q, q, q, None, **modifier)


def test_dpo_rejects_zigzag_before_setup():
    args = SimpleNamespace(model=SimpleNamespace(accelerator=SimpleNamespace(cp_size=2, cp_layout="zigzag")))
    with pytest.raises(NotImplementedError, match="DPO"):
        TextDPOTrainer(args)


@pytest.mark.parametrize("extra_outputs", [(), (None, None)])
def test_fa4_forward_accepts_auxiliary_outputs(monkeypatch, extra_outputs):
    from veomni.distributed.sequence_parallel import ring_attention as ring

    q = torch.zeros(1, 8, 2, 4)
    lse = torch.zeros(1, 2, 8)
    monkeypatch.setattr(ring, "FA_BACKEND", "fa4")
    monkeypatch.setattr(ring, "_fa4_fwd", lambda *args, **kwargs: (q, lse, *extra_outputs), raising=False)
    out, actual_lse = ring._fa_forward(q, q, q, 0.5, True)
    assert out is q and actual_lse is lse
    cu = torch.tensor([0, 8], dtype=torch.int32)
    out, actual_lse = ring._fa_varlen_forward(q, q, q, cu, cu, 8, 8, 0.5, True)
    assert out is q and actual_lse is lse


def test_rl_postforward_restores_zigzag_order(monkeypatch):
    import veomni.data.data_collator as dc
    import veomni.distributed.sequence_parallel.data as sp_data
    from veomni.trainer import base_rl_trainer
    from veomni.utils.constants import IGNORE_INDEX

    cp_size = 2
    vocab = 8
    features = [
        {
            "input_ids": torch.tensor([1, 2, 3]),
            "labels": torch.tensor([1, 2, 3]),
            "attention_mask": torch.ones(3, dtype=torch.long),
            "position_ids": torch.arange(3),
        },
        {
            "input_ids": torch.tensor([4, 5]),
            "labels": torch.tensor([4, 5]),
            "attention_mask": torch.ones(2, dtype=torch.long),
            "position_ids": torch.arange(2),
        },
    ]
    batches = []
    for cp_rank in range(cp_size):
        state = SimpleNamespace(
            cp_enabled=True,
            cp_layout="zigzag",
            cp_size=cp_size,
            cp_rank=cp_rank,
            ulysses_size=1,
            ulysses_rank=0,
            sp_size=cp_size,
            sp_rank=cp_rank,
            sp_enabled=True,
            sp_group="fake_sp_group",
        )
        monkeypatch.setattr(dc, "get_parallel_state", lambda s=state: s)
        batches.append(dc.MainCollator()(features))

    torch.manual_seed(0)
    token_logits = torch.randn(vocab, vocab)
    per_rank_logits = [token_logits[b["input_ids"].view(-1)] for b in batches]
    per_rank_labels = [b["labels"] for b in batches]
    state0 = SimpleNamespace(
        cp_enabled=True,
        cp_layout="zigzag",
        cp_size=cp_size,
        cp_rank=0,
        ulysses_size=1,
        ulysses_rank=0,
        sp_size=cp_size,
        sp_rank=0,
        sp_enabled=True,
        sp_group="fake_sp_group",
    )
    monkeypatch.setattr(base_rl_trainer, "get_parallel_state", lambda: state0)
    monkeypatch.setattr(sp_data, "get_parallel_state", lambda: state0)
    monkeypatch.setattr(dc, "get_parallel_state", lambda: state0)
    monkeypatch.setattr(dc, "gather_outputs", lambda t, gather_dim=0, group=None: torch.cat(per_rank_logits, dim=0))
    monkeypatch.setattr(
        base_rl_trainer, "gather_outputs", lambda t, gather_dim=-1, group=None: torch.cat(per_rank_labels, dim=-1)
    )

    monkeypatch.setattr(base_rl_trainer.BaseTrainer, "postforward", lambda self, outputs, micro_batch: outputs)
    trainer = base_rl_trainer.BaseRLTrainer.__new__(base_rl_trainer.BaseRLTrainer)
    trainer._build_preforward_postforward()
    outputs = SimpleNamespace(logits=per_rank_logits[0])
    trainer.postforward(outputs, batches[0])

    # Expected original un-zigzagged sequence: [1, 2, 3, 0, 4, 5, 0, 0] with shifted labels [2, 3, -100, -100, 5, -100, -100, -100]
    expected_logits = token_logits[torch.tensor([1, 2, 3, 0, 4, 5, 0, 0])]
    expected_labels = torch.tensor([2, 3, IGNORE_INDEX, IGNORE_INDEX, 5, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX])
    expected_loss = torch.nn.functional.cross_entropy(expected_logits, expected_labels, ignore_index=IGNORE_INDEX)
    torch.testing.assert_close(outputs.logits, expected_logits)
    torch.testing.assert_close(outputs.loss, expected_loss)


def test_usp_rejects_upstream_modeling_backend(monkeypatch):
    monkeypatch.setenv("MODELING_BACKEND", "hf")
    monkeypatch.setattr(auto, "is_parallel_state_initialized", lambda: True)
    monkeypatch.setattr(auto, "get_parallel_state", lambda: SimpleNamespace(cp_enabled=True, cp_layout="zigzag"))
    with pytest.raises(NotImplementedError, match="MODELING_BACKEND"):
        auto.check_context_parallel_supported(SimpleNamespace(model_type="qwen3"), "flash_attention_2")


@pytest.mark.parametrize("env_value", ["1", "true"])
@pytest.mark.parametrize("packed", [False, True])
def test_usp_rejects_deterministic_environment_before_collectives(monkeypatch, env_value, packed):
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", env_value)
    monkeypatch.setattr(flash, "get_parallel_state", lambda: SimpleNamespace(cp_enabled=True, cp_layout="zigzag"))

    def forbidden(*args, **kwargs):
        pytest.fail("deterministic USP entered an Ulysses collective")

    monkeypatch.setattr(flash, "prepare_ulysses_qkv", forbidden)
    module = SimpleNamespace(config=SimpleNamespace(_attn_implementation="veomni_flash_attention_2"), is_causal=True)
    q = torch.zeros(1, 2, 8, 4, dtype=torch.bfloat16)
    kwargs = {"cu_seq_lens_q": torch.tensor([0, 8, 16], dtype=torch.int32)} if packed else {}
    with pytest.raises(NotImplementedError, match="deterministic"):
        flash.flash_attention_forward(module, q, q, q, None, **kwargs)


def test_usp_rejects_missing_impl_and_incomplete_varlen_metadata_before_collectives(monkeypatch):
    from veomni.distributed.sequence_parallel import ring_attention as ring

    monkeypatch.setattr(ring, "FA_BACKENDS", frozenset({"fa2"}))
    monkeypatch.setattr(flash, "get_parallel_state", lambda: SimpleNamespace(cp_enabled=True, cp_layout="zigzag"))

    def forbidden(*args, **kwargs):
        pytest.fail("invalid USP call entered an Ulysses collective")

    monkeypatch.setattr(flash, "prepare_ulysses_qkv", forbidden)
    q = torch.zeros(1, 2, 8, 4, dtype=torch.bfloat16)

    none_impl_module = SimpleNamespace(config=SimpleNamespace(_attn_implementation=None), is_causal=True)
    with pytest.raises(NotImplementedError, match="None"):
        flash.flash_attention_forward(none_impl_module, q, q, q, None)

    valid_module = SimpleNamespace(
        config=SimpleNamespace(_attn_implementation="veomni_flash_attention_2"), is_causal=True
    )
    with pytest.raises(ValueError, match="Packed USP requires"):
        flash.flash_attention_forward(
            valid_module, q, q, q, None, usp_cu_seqlens=torch.tensor([0, 4, 8], dtype=torch.int32)
        )


def test_zigzag_ring_rejects_odd_local_seqlen_before_collectives(monkeypatch):
    from veomni.distributed.sequence_parallel import ring_attention as ring

    monkeypatch.setattr(ring, "FA_BACKENDS", frozenset({"fa2"}))
    monkeypatch.setattr(ring, "FA_BACKEND", "fa2")

    def forbidden(*args, **kwargs):
        pytest.fail("odd-length zigzag ring call entered collectives")

    monkeypatch.setattr(ring._RingFlashAttn, "apply", staticmethod(forbidden))
    q = torch.zeros(1, 7, 2, 4, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="even local sequence length"):
        ring.zigzag_ring_flash_attn_func(q, q, q, group=object(), backend="fa2")


def test_usp_rejects_sequence_classification(monkeypatch):
    monkeypatch.setattr(auto, "is_parallel_state_initialized", lambda: True)
    monkeypatch.setattr(auto, "IS_NPU_AVAILABLE", False)
    monkeypatch.setattr(
        auto, "get_parallel_state", lambda: SimpleNamespace(cp_enabled=True, cp_layout="zigzag", device_type="cuda")
    )
    config = SimpleNamespace(model_type="qwen3", architectures=["Qwen3ForSequenceClassification"])
    with pytest.raises(NotImplementedError, match="sequence classification"):
        auto.check_context_parallel_supported(config, "veomni_flash_attention_2")


@pytest.mark.parametrize("layout", [{"cp_layout": "contiguous"}, {}])
def test_contiguous_cp_keeps_standard_flash_path(monkeypatch, layout):
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "1")
    monkeypatch.setattr(flash, "get_parallel_state", lambda: SimpleNamespace(cp_enabled=True, **layout))
    monkeypatch.setattr(flash, "should_apply_ulysses", lambda **kwargs: False)
    calls = []

    def standard(query, key, value, mask, **kwargs):
        calls.append(kwargs["attn_implementation"])
        return query

    monkeypatch.setattr(flash, "_flash_attention_forward", standard)
    module = SimpleNamespace(config=SimpleNamespace(_attn_implementation="veomni_flash_attention_2"), is_causal=True)
    q = torch.zeros(1, 2, 8, 4, dtype=torch.bfloat16)
    out, _ = flash.flash_attention_forward(module, q, q, q, None)
    torch.testing.assert_close(out, q.transpose(1, 2))
    assert calls == ["flash_attention_2"]


@pytest.mark.parametrize("backend", ["flash_attention_2", "flash_attention_4"])
def test_model_ops_cannot_bypass_usp_with_plain_attention(monkeypatch, backend):
    monkeypatch.setenv("MODELING_BACKEND", "veomni")
    monkeypatch.setattr(auto, "is_parallel_state_initialized", lambda: True)
    monkeypatch.setattr(auto, "IS_NPU_AVAILABLE", False)
    monkeypatch.setattr(
        auto, "get_parallel_state", lambda: SimpleNamespace(cp_enabled=True, cp_layout="zigzag", device_type="cuda")
    )
    config = auto.PretrainedConfig()
    config.model_type = "qwen3"
    with pytest.raises(NotImplementedError, match="VeOmni FlashAttention"):
        auto.build_foundation_model(
            config,
            ops_implementation=make_eager_ops_config(attn_implementation="veomni_flash_attention_2"),
            attn_implementation=backend,
            init_device="meta",
        )


@pytest.mark.parametrize("kind", ["plain", "zigzag", "varlen"])
def test_ring_pins_backend_through_interleaved_backward(monkeypatch, kind):
    from veomni.distributed.sequence_parallel import ring_attention as ring

    monkeypatch.setattr(ring, "FA_BACKENDS", frozenset({"fa2", "fa4"}))
    monkeypatch.setattr(ring, "FA_BACKEND", "fa2")
    calls = []

    def forward(group, q, k, v, *args, backend):
        calls.append(("forward", backend))
        return q + k + v, torch.zeros(1)

    def backward(group, dout, q, k, v, *args, backend):
        calls.append(("backward", backend))
        return dout, dout, dout

    prefix = {"plain": "_ring", "zigzag": "_zigzag_ring", "varlen": "_zigzag_ring_varlen"}[kind]
    monkeypatch.setattr(ring, prefix + "_forward", forward)
    monkeypatch.setattr(ring, prefix + "_backward", backward)
    func = {
        "plain": ring.ring_flash_attn_func,
        "zigzag": ring.zigzag_ring_flash_attn_func,
        "varlen": ring.zigzag_ring_flash_attn_varlen_func,
    }[kind]
    shape = (8, 2, 4) if kind == "varlen" else (1, 8, 2, 4)
    inputs = [torch.ones(shape, requires_grad=True) for _ in range(3)]
    args = (torch.tensor([0, 8], dtype=torch.int32), 8) if kind == "varlen" else ()
    first = func(*inputs, *args, group=object(), backend="fa4")
    second = func(*inputs, *args, group=object(), backend="fa2")
    monkeypatch.setattr(ring, "FA_BACKEND", "fa4")
    second.sum().backward()
    first.sum().backward()
    assert calls == [("forward", "fa4"), ("forward", "fa2"), ("backward", "fa2"), ("backward", "fa4")]
    for tensor in inputs:
        torch.testing.assert_close(tensor.grad, torch.full_like(tensor, 2.0))


@pytest.mark.parametrize("packed", [False, True])
def test_flash_selects_explicit_fa4_when_both_backends_exist(monkeypatch, packed):
    from veomni.distributed.sequence_parallel import ring_attention as ring

    monkeypatch.setattr(ring, "FA_BACKENDS", frozenset({"fa2", "fa4"}))
    monkeypatch.setattr(ring, "FA_BACKEND", "fa2")
    monkeypatch.setattr(
        flash, "get_parallel_state", lambda: SimpleNamespace(cp_enabled=True, cp_layout="zigzag", cp_group=object())
    )
    monkeypatch.setattr(flash, "should_apply_ulysses", lambda **kwargs: False)
    calls = []

    def selected(query, *args, backend, **kwargs):
        calls.append(backend)
        return query

    monkeypatch.setattr(ring, "zigzag_ring_flash_attn_func", selected)
    monkeypatch.setattr(ring, "zigzag_ring_flash_attn_varlen_func", selected)
    module = SimpleNamespace(config=SimpleNamespace(_attn_implementation="veomni_flash_attention_2"), is_causal=True)
    q = torch.zeros(1, 2, 8, 4, dtype=torch.bfloat16)
    kwargs = {}
    if packed:
        from veomni.distributed.sequence_parallel.data import prepare_usp_metadata

        cu = torch.tensor([0, 8, 16], dtype=torch.int32)
        kwargs.update(prepare_usp_metadata(cu, cp_size=2), cu_seq_lens_q=cu)
    flash.flash_attention_forward(module, q, q, q, None, implementation="veomni_flash_attention_4", **kwargs)
    assert calls == ["fa4"]


@pytest.mark.parametrize("primitive", ["forward", "backward"])
@pytest.mark.parametrize("missing", ["window_size_left", "window_size_right", "cu_seqlens_k", "max_seqlen_k"])
def test_fa4_probe_rejects_missing_wrapper_arguments(primitive, missing):
    import inspect

    from veomni.distributed.sequence_parallel import ring_attention as ring

    shared = {
        "softmax_scale",
        "causal",
        "window_size_left",
        "window_size_right",
        "cu_seqlens_q",
        "cu_seqlens_k",
        "max_seqlen_q",
        "max_seqlen_k",
    }

    def forward():
        pass

    def backward():
        pass

    parameters = {"forward": shared | {"return_lse"}, "backward": shared | {"dq", "dk", "dv"}}

    def set_signatures():
        for name, function in (("forward", forward), ("backward", backward)):
            function.__signature__ = inspect.Signature(
                inspect.Parameter(key, inspect.Parameter.KEYWORD_ONLY) for key in sorted(parameters[name])
            )

    set_signatures()
    assert ring._supports_fa4_interface(forward, backward)
    parameters[primitive].remove(missing)
    set_signatures()
    assert not ring._supports_fa4_interface(forward, backward)


@pytest.mark.parametrize("layout", ["contiguous", "zigzag"])
@pytest.mark.parametrize("entry", ["arguments", "state"])
def test_async_cp_is_rejected_before_mesh_initialization(monkeypatch, layout, entry):
    from veomni.distributed.parallel_state import ParallelState

    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(NotImplementedError, match="async"):
        if entry == "arguments":
            AcceleratorConfig(cp_size=2, cp_layout=layout, enable_async=True)
        else:
            ParallelState(cp_size=2, cp_layout=layout, async_enabled=True)


def test_async_without_cp_remains_supported(monkeypatch):
    from veomni.distributed.parallel_state import ParallelState

    monkeypatch.setenv("WORLD_SIZE", "1")
    assert AcceleratorConfig(enable_async=True).enable_async
    assert ParallelState(async_enabled=True).async_enabled
