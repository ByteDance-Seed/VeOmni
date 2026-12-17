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

"""Qwen3 dense prefix-tree equivalence against packed training."""

from __future__ import annotations

import copy

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import eager_ops_config
from tests.models.tiny_configs import tiny_qwen3_config
from tests.ops.tol import EAGER_ATOL, EAGER_GRAD_ATOL, EAGER_GRAD_RTOL, EAGER_RTOL
from veomni.data.prefix_tree import build_prefix_tree_plan


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _build_model():
    from veomni.models.transformers.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    torch.manual_seed(0)
    config = tiny_qwen3_config()
    config._set_ops_implementation(eager_ops_config())
    model = Qwen3ForCausalLM(config)
    model.eval()
    return model


def _packed_batch():
    first = torch.tensor([[5, 6, 7, 8]])
    second = torch.tensor([[5, 6, 9, 10]])
    input_ids = torch.cat((first, second), dim=1)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    position_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
    return input_ids, cu, position_ids


def _packed_labels(input_ids, cu):
    labels = input_ids.clone()
    labels[0, int(cu[1])] = -100
    return labels


def _grads(model):
    return {name: param.grad.detach().clone() for name, param in model.named_parameters() if param.grad is not None}


def test_prefix_tree_matches_packed_logits_loss_and_grads():
    model = _build_model()
    reference = copy.deepcopy(model)
    input_ids, cu, position_ids = _packed_batch()
    labels = _packed_labels(input_ids, cu)
    plan = build_prefix_tree_plan(input_ids, cu, position_ids=position_ids)
    assert plan is not None
    assert plan.saved_tokens == 2

    packed_logits = reference(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        position_ids=position_ids,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        use_cache=False,
    ).logits
    tree_logits = model(input_ids=input_ids, prefix_tree=plan, use_cache=False).logits
    torch.testing.assert_close(tree_logits, packed_logits, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    reference.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    packed_loss = reference(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        position_ids=position_ids,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        labels=labels,
        use_cache=False,
    ).loss
    tree_loss = model(input_ids=input_ids, labels=labels, prefix_tree=plan, use_cache=False).loss
    torch.testing.assert_close(tree_loss, packed_loss, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    packed_loss.backward()
    tree_loss.backward()
    packed_grads = _grads(reference)
    tree_grads = _grads(model)
    assert tree_grads.keys() == packed_grads.keys()
    for name, grad in packed_grads.items():
        torch.testing.assert_close(tree_grads[name], grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL, msg=name)


def test_prefix_tree_log_probs_match_packed():
    model = _build_model()
    reference = copy.deepcopy(model)
    input_ids, cu, position_ids = _packed_batch()
    labels = _packed_labels(input_ids, cu)
    shift_labels = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
    valid = shift_labels.reshape(-1) != -100
    num_items_in_batch = valid.sum()
    plan = build_prefix_tree_plan(input_ids, cu, position_ids=position_ids)
    assert plan is not None

    packed = reference(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        position_ids=position_ids,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        labels=labels,
        return_log_probs=True,
        num_items_in_batch=num_items_in_batch,
        use_cache=False,
    )
    tree = model(
        input_ids=input_ids,
        labels=labels,
        prefix_tree=plan,
        return_log_probs=True,
        num_items_in_batch=num_items_in_batch,
        use_cache=False,
    )
    torch.testing.assert_close(
        tree.fused_linear_aux.log_probs.reshape(-1),
        packed.fused_linear_aux.log_probs.reshape(-1),
        atol=EAGER_ATOL,
        rtol=EAGER_RTOL,
    )
    packed_loss = -packed.fused_linear_aux.log_probs.reshape(-1)[valid].sum() / valid.sum()
    torch.testing.assert_close(tree.loss, packed_loss, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    reference.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    packed_loss.backward()
    tree.loss.backward()
    packed_grads = _grads(reference)
    tree_grads = _grads(model)
    assert tree_grads.keys() == packed_grads.keys()
    for name, grad in packed_grads.items():
        torch.testing.assert_close(tree_grads[name], grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL, msg=name)


def test_prefix_tree_restores_padded_output_length():
    model = _build_model()
    input_ids, cu, position_ids = _packed_batch()
    plan = build_prefix_tree_plan(input_ids, cu, position_ids=position_ids)
    padded_input_ids = torch.nn.functional.pad(input_ids, (0, 2), value=0)
    output = model(input_ids=padded_input_ids, prefix_tree=plan, use_cache=False)
    assert output.logits.shape[1] == padded_input_ids.shape[1]


def test_prefix_tree_padded_log_probs_keep_valid_loss_indexing():
    model = _build_model()
    input_ids, cu, position_ids = _packed_batch()
    plan = build_prefix_tree_plan(input_ids, cu, position_ids=position_ids)
    padded_input_ids = torch.nn.functional.pad(input_ids, (0, 2), value=0)
    padded_labels = torch.nn.functional.pad(_packed_labels(input_ids, cu), (0, 2), value=-100)
    output = model(
        input_ids=padded_input_ids,
        labels=padded_labels,
        prefix_tree=plan,
        return_log_probs=True,
        use_cache=False,
    )
    assert output.fused_linear_aux.log_probs.shape[-1] == padded_input_ids.shape[-1]
    assert output.loss.requires_grad
    output.loss.backward()


def test_prefix_tree_log_prob_loss_uses_caller_denominator():
    model = _build_model()
    input_ids, cu, position_ids = _packed_batch()
    labels = _packed_labels(input_ids, cu)
    plan = build_prefix_tree_plan(input_ids, cu, position_ids=position_ids)
    output = model(
        input_ids=input_ids,
        labels=labels,
        prefix_tree=plan,
        return_log_probs=True,
        num_items_in_batch=12,
        use_cache=False,
    )
    shift_labels = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
    valid = shift_labels.reshape(-1) != -100
    flat_log_probs = output.fused_linear_aux.log_probs.reshape(-1)[: valid.numel()]
    expected = -(flat_log_probs * valid.to(flat_log_probs.dtype)).sum() / 12
    torch.testing.assert_close(output.loss, expected)


def test_prefix_tree_rejects_resolved_use_cache():
    model = _build_model()
    input_ids, cu, position_ids = _packed_batch()
    plan = build_prefix_tree_plan(input_ids, cu, position_ids=position_ids)
    model.config.use_cache = True
    with pytest.raises(ValueError, match="KV cache"):
        model(input_ids=input_ids, prefix_tree=plan)


def test_prefix_tree_rejects_in_sequence_attention_mask():
    model = _build_model()
    input_ids, cu, position_ids = _packed_batch()
    plan = build_prefix_tree_plan(input_ids, cu, position_ids=position_ids)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[0, 2] = 0
    with pytest.raises(ValueError, match="in-sequence attention mask"):
        model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prefix_tree=plan,
            use_cache=False,
        )


def test_prefix_tree_all_ignored_loss_is_backward_safe():
    model = _build_model()
    input_ids, cu, position_ids = _packed_batch()
    plan = build_prefix_tree_plan(input_ids, cu, position_ids=position_ids)
    labels = torch.full_like(input_ids, -100)
    output = model(
        input_ids=input_ids,
        labels=labels,
        prefix_tree=plan,
        return_log_probs=True,
        use_cache=False,
    )
    assert output.loss.requires_grad
    output.loss.backward()


def test_prefix_tree_rejects_caller_inputs_embeds():
    model = _build_model()
    input_ids, cu, position_ids = _packed_batch()
    plan = build_prefix_tree_plan(input_ids, cu, position_ids=position_ids)
    with pytest.raises(NotImplementedError, match="inputs_embeds"):
        model(
            inputs_embeds=model.model.embed_tokens(input_ids),
            prefix_tree=plan,
            use_cache=False,
        )


def test_prefix_tree_rejects_sliding_attention():
    model = _build_model()
    model.model.has_sliding_layers = True
    input_ids, cu, _ = _packed_batch()
    plan = build_prefix_tree_plan(input_ids, cu)
    try:
        model(input_ids=input_ids, prefix_tree=plan, use_cache=False)
    except NotImplementedError:
        pass
    else:
        raise AssertionError("prefix tree should reject sliding-attention layers")
