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

"""Llama full-attention prefix-tree parity against packed training."""

from __future__ import annotations

import copy

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import eager_ops_config
from tests.models.tiny_configs import tiny_llama_config
from tests.ops.tol import EAGER_ATOL, EAGER_GRAD_ATOL, EAGER_GRAD_RTOL, EAGER_RTOL
from veomni.data.prefix_tree import build_prefix_tree_plan


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _build_model():
    from veomni.models.transformers.llama.modeling_llama import LlamaForCausalLM

    torch.manual_seed(0)
    config = tiny_llama_config()
    config._set_ops_implementation(eager_ops_config())
    model = LlamaForCausalLM(config)
    model.eval()
    return model


def _packed_batch():
    input_ids = torch.tensor([[5, 6, 7, 8, 5, 6, 9, 10]])
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    position_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
    labels = input_ids.clone()
    labels[0, int(cu[1])] = -100
    return input_ids, cu, position_ids, labels


def _grads(model):
    return {name: param.grad.detach().clone() for name, param in model.named_parameters() if param.grad is not None}


def test_llama_prefix_tree_matches_packed_logits_loss_and_grads():
    model = _build_model()
    reference = copy.deepcopy(model)
    input_ids, cu, position_ids, labels = _packed_batch()
    plan = build_prefix_tree_plan(input_ids, cu, position_ids=position_ids)
    assert plan is not None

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
