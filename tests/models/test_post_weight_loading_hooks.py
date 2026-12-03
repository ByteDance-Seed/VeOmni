# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

"""Model-class hooks run by ``post_process_after_weight_loading``."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from veomni.models.checkpoint.weights import post_process_after_weight_loading


class _ValidatingModel(nn.Module):
    def __init__(self, tie_word_embeddings=False):
        super().__init__()
        self.config = SimpleNamespace(tie_word_embeddings=tie_word_embeddings)
        self.decoder = nn.Linear(4, 4)
        self.encoder = nn.Linear(4, 4)
        self.missing_seen = None

    @classmethod
    def _validate_checkpoint_missing_parameters(cls, model, missing):
        model.missing_seen = set(missing)

    def _init_weights(self, module):
        pass

    def get_input_embeddings(self):
        return self.decoder

    def get_output_embeddings(self):
        return None


def test_the_missing_parameter_validator_sees_the_missing_names_before_they_are_initialized():
    model = _ValidatingModel()

    post_process_after_weight_loading(model, buffer_dict={}, parameter_names_left={"encoder.bias"})

    assert model.missing_seen == {"encoder.bias"}


def test_a_validator_can_refuse_the_checkpoint():
    class Strict(_ValidatingModel):
        @classmethod
        def _validate_checkpoint_missing_parameters(cls, model, missing):
            if missing:
                raise RuntimeError(f"missing {sorted(missing)}")

    with pytest.raises(RuntimeError, match="encoder.bias"):
        post_process_after_weight_loading(Strict(), buffer_dict={}, parameter_names_left={"encoder.bias"})


def test_hooks_are_looked_up_on_the_class_not_forwarded_attributes():
    class Forwarding(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.config = SimpleNamespace()
            self.inner = inner

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.inner, name)

    inner = _ValidatingModel()
    post_process_after_weight_loading(Forwarding(inner), buffer_dict={}, parameter_names_left={"encoder.bias"})

    assert inner.missing_seen is None


def test_tied_embeddings_without_an_output_projection_are_left_alone():
    model = _ValidatingModel(tie_word_embeddings=True)
    before = model.decoder.weight

    post_process_after_weight_loading(model, buffer_dict={})

    assert model.decoder.weight is before
    assert isinstance(model.decoder.weight, torch.nn.Parameter)
