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

import pytest
from torch import nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.mixins.training_module_mixin import TrainingModuleMixin


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _Native(nn.Module):
    def forward(self, **kwargs):
        return {"path": ["native"], **kwargs}


class _Mid(TrainingModuleMixin, _Native):
    def forward(self, **kwargs):
        outputs = super().forward(**kwargs)
        outputs["path"] = ["mid", *outputs["path"]]
        return outputs


class _Leaf(_Mid):
    pass


class _NoNative(TrainingModuleMixin, nn.Module):
    pass


def test_default_forward_delegates_to_the_native_forward_below_the_mixin():
    class _Plain(TrainingModuleMixin, _Native):
        pass

    assert _Plain().forward(x=1) == {"path": ["native"], "x": 1}


def test_a_subclass_forward_calling_super_reaches_the_native_forward_once():
    assert _Mid().forward(x=1) == {"path": ["mid", "native"], "x": 1}
    assert _Leaf().forward(x=1) == {"path": ["mid", "native"], "x": 1}


def test_default_forward_without_a_native_forward_is_not_implemented():
    with pytest.raises(NotImplementedError, match="_NoNative.forward"):
        _NoNative().forward()


def test_all_registered_classes_are_module_mixins():
    """Every registered module carries its own graph hooks.

    A module is one class: the ``BaseMixin`` hook registry and the training
    hooks the graph dispatches to live on the class the registry returns, so a
    registered module is always ready to take part in a training graph.
    """
    from veomni.models.seed_omni import OMNI_MODEL_REGISTRY, BaseMixin
    from veomni.models.seed_omni.mixins.training_module_mixin import TrainingModuleMixin
    from veomni.models.seed_omni.modules.module_modeling_base import PretrainedOmniModule

    for name in OMNI_MODEL_REGISTRY.valid_keys():
        module_cls = OMNI_MODEL_REGISTRY[name]()
        assert issubclass(module_cls, PretrainedOmniModule), f"{name} must inherit PretrainedOmniModule"
        assert issubclass(module_cls, BaseMixin), f"{name} must inherit BaseMixin"
        assert issubclass(module_cls, TrainingModuleMixin), f"{name} must inherit TrainingModuleMixin"
        no_split = getattr(module_cls, "_no_split_modules", None) or ()
        assert module_cls.__name__ not in no_split, (
            f"{name} ({module_cls.__name__}) must not list itself in _no_split_modules "
            "(parallelize_model_fsdp2 shards _no_split_modules entries and then shards the root again)"
        )


def test_custom_hook_prefix_registration_dispatch_and_validation():
    from veomni.models.seed_omni.mixins.training_module_mixin import (
        module_supports_hook_prefix,
        packed_post_forward,
        packed_pre_forward,
        post_forward,
        pre_forward,
        run_post_forward,
        run_pre_forward,
    )

    class _MultiPrefixModule(TrainingModuleMixin, nn.Module):
        @pre_forward("forward")
        def _carrier_pre(self, **kwargs):
            return {"tag": "carrier", **kwargs}

        @packed_pre_forward("forward")
        def _packed_pre(self, **kwargs):
            return {"tag": "packed", **kwargs}

        @packed_post_forward("forward")
        def _packed_post(self, **outputs):
            return {"post": "packed", **outputs}

        @pre_forward("forward", prefix="streaming")
        def _streaming_pre(self, **kwargs):
            return {"tag": "streaming", **kwargs}

        @post_forward("forward", prefix="streaming")
        def _streaming_post(self, **outputs):
            return {"post": "streaming", **outputs}

        @pre_forward("forward", prefix="dispatch")
        def _dispatch_pre(self, **kwargs):
            return {"tag": "dispatch", **kwargs}

        @post_forward("forward", prefix="dispatch")
        def _dispatch_post(self, **outputs):
            return {"post": "dispatch", **outputs}

    class _PassThroughModule(TrainingModuleMixin, nn.Module):
        supported_hook_prefixes = ("carrier", "streaming")

    class _CarrierOnlyModule(TrainingModuleMixin, nn.Module):
        @pre_forward("forward")
        def _carrier_pre(self, **kwargs):
            return kwargs

    class _LegacyOverrideModule(TrainingModuleMixin, nn.Module):
        def pre_forward(self, method: str, **kwargs):
            return {"legacy_pre": method, **kwargs}

        def post_forward(self, method: str, **outputs):
            return {"legacy_post": method, **outputs}

    mod = _MultiPrefixModule()
    assert run_pre_forward(mod, "carrier", "forward", {"x": 1}) == {"tag": "carrier", "x": 1}
    assert run_pre_forward(mod, "packed", "forward", {"x": 1}) == {"tag": "packed", "x": 1}
    assert run_post_forward(mod, "packed", "forward", {"y": 2}) == {"post": "packed", "y": 2}
    assert run_pre_forward(mod, "streaming", "forward", {"x": 1}) == {"tag": "streaming", "x": 1}
    assert run_post_forward(mod, "streaming", "forward", {"y": 2}) == {"post": "streaming", "y": 2}
    assert run_pre_forward(mod, "dispatch", "forward", {"x": 1}) == {"tag": "dispatch", "x": 1}
    assert run_post_forward(mod, "dispatch", "forward", {"y": 2}) == {"post": "dispatch", "y": 2}

    legacy = _LegacyOverrideModule()
    assert run_pre_forward(legacy, "carrier", "forward", {"x": 1}) == {"legacy_pre": "forward", "x": 1}
    assert run_post_forward(legacy, "carrier", "forward", {"y": 2}) == {"legacy_post": "forward", "y": 2}

    assert module_supports_hook_prefix(_MultiPrefixModule, "carrier", "forward")
    assert module_supports_hook_prefix(_MultiPrefixModule, "packed", "forward")
    assert module_supports_hook_prefix(_MultiPrefixModule, "streaming", "forward")
    assert not module_supports_hook_prefix(_MultiPrefixModule, "streaming", "decode")
    assert module_supports_hook_prefix(_PassThroughModule, "streaming", "forward")
    assert not module_supports_hook_prefix(_PassThroughModule, "packed", "forward")
    assert module_supports_hook_prefix(_CarrierOnlyModule, "carrier", "forward")
    assert not module_supports_hook_prefix(_CarrierOnlyModule, "packed", "forward")
