"""Unit tests for LLaDA-MoE's SeedOmni split (``llada_text_encoder`` + ``llada_moe_llm``).

Covers the Expert Parallel plan on ``LladaMoeLlmAccelerated``, the checkpoint
tensor converter factory reading ``num_experts`` off ``config.text_config``,
``emits_loss = False`` on the backbone vs ``loss_is_step_mean = True`` on
``LladaTextEncoderAccelerated``, and the router ``aux_loss`` joining *after* the
sample-count division inside ``llada_text_encoder.decode_post``.
"""

from __future__ import annotations

import pytest
import torch
from torch.distributed._tensor import Shard

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.modules.llada.text_encoder.accelerated import LladaTextEncoderAccelerated
from veomni.models.seed_omni.modules.llada_moe.llm.accelerated import LladaMoeLlmAccelerated
from veomni.models.seed_omni.modules.llada_moe.llm.configuration import LladaMoeLlmConfig
from veomni.models.seed_omni.modules.llada_moe.llm.modeling import LladaMoeLlm


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def test_the_expert_weights_are_sharded_over_the_ep_group():
    """EP shards the fused expert tensors on their leading (expert) axis."""
    plan = LladaMoeLlmAccelerated.get_parallel_plan(LladaMoeLlmAccelerated.__new__(LladaMoeLlmAccelerated))

    ep_plan = plan.extra_parallel_plan["ep"]
    assert ep_plan == {
        "language_model.layers.*.mlp.experts.gate_up_proj": Shard(0),
        "language_model.layers.*.mlp.experts.down_proj": Shard(0),
    }


def test_checkpoint_converter_reads_num_experts_from_text_config():
    cfg = LladaMoeLlmConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "moe_intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_experts": 4,
            "num_experts_per_tok": 2,
        },
        attn_implementation="eager",
    )
    model = LladaMoeLlm(cfg)
    converter = LladaMoeLlm._create_checkpoint_tensor_converter(model)
    assert converter.num_experts == 4


def test_the_router_term_joins_after_the_sample_count_division(monkeypatch):
    """``aux_loss`` is a per-token mean, so ``llada_text_encoder.decode_post``
    divides the CE sum by the global sample count first and adds
    ``coef * aux_loss / _num_micro_batches`` afterwards."""
    from veomni.models.seed_omni.modules.llada.text_encoder.accelerated import accelerated as mod

    encoder = LladaTextEncoderAccelerated.__new__(LladaTextEncoderAccelerated)
    encoder.micro_batches_num_samples = 4
    encoder._num_micro_batches = 2
    encoder._pending_aux = (None, 0.0)

    ce_sum = torch.tensor(8.0)
    aux_loss = torch.tensor(1.0)
    captured = {}

    def fake_global_loss(loss, num_samples, **kwargs):
        captured["ce"] = float(loss)
        captured["samples"] = num_samples
        captured["kwargs"] = kwargs
        return loss / num_samples

    monkeypatch.setattr(mod, "dllm_mean_global_loss", fake_global_loss)

    encoder.decode_pre(
        hidden_states=torch.zeros(1, 2, 4),
        labels=torch.zeros(1, 2, dtype=torch.long),
        loss_weight=torch.ones(1, 2),
        aux_loss=aux_loss,
        router_aux_loss_coef=0.5,
    )
    out = encoder.decode_post(loss=ce_sum)

    assert captured["ce"] == 8.0
    assert captured["samples"] == 4
    assert "sum_spans_sp_group" not in captured["kwargs"]
    assert float(out["_loss"]) == 8.0 / 4 + 0.5 * 1.0 / 2
    assert "aux_loss" not in out


def test_loss_emission_flags_across_the_split():
    """The encoder emits the step-mean loss; the sparse backbone emits none."""
    assert LladaTextEncoderAccelerated.loss_is_step_mean is True
    assert LladaMoeLlmAccelerated.emits_loss is False
