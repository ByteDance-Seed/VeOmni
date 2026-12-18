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

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.utils.registry import Registry


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def test_missing_key_raises_keyerror_and_valueerror():
    reg = Registry("dummy")

    with pytest.raises(KeyError) as exc_info:
        _ = reg["missing"]

    assert isinstance(exc_info.value, ValueError)
    assert str(exc_info.value) == "Unknown dummy name: missing. No dummy registered for this source."


def test_membership_and_get_with_missing_key():
    reg = Registry("dummy")
    reg.register("present", lambda: 1)

    assert "present" in reg
    assert "missing" not in reg
    assert reg.get("present") is not None
    assert reg.get("missing") is None
    assert reg.get("missing", "fallback") == "fallback"


def test_delete_and_pop_registered_and_overridden_entries():
    reg = Registry("dummy")
    orig = object()
    override = object()

    reg.register("a", orig)
    assert reg.pop("a") is orig
    assert "a" not in reg
    assert reg.pop("a", None) is None

    # Local override on top of a registered entry: deleting must remove from both stores
    reg.register("b", orig)
    reg["b"] = override
    assert reg["b"] is override
    del reg["b"]
    assert "b" not in reg
    assert len(reg) == 0

    # Local-only entry
    reg["c"] = override
    del reg["c"]
    assert "c" not in reg

    # Deleting a missing key raises KeyError (also ValueError for compatibility)
    with pytest.raises(KeyError) as exc_info:
        del reg["nonexistent"]
    assert isinstance(exc_info.value, ValueError)


def test_setdefault_and_clear():
    reg = Registry("dummy")
    val = object()
    reg.register("registered", val)

    assert reg.setdefault("registered", object()) is val
    fallback = object()
    assert reg.setdefault("added", fallback) is fallback
    assert reg["added"] is fallback

    reg.clear()
    assert len(reg) == 0
    assert list(reg) == []
