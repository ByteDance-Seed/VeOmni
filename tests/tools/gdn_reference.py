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

"""Helpers for tests that compare against HF's GatedDeltaNet reference.

transformers 5.22.0 added a nested-package lookup to
``use_kernel_func_from_hub_with_fallback``. Before it, resolving
``chunk_gated_delta_rule`` against ``fla`` failed at the package root
(``hasattr(fla, "chunk_gated_delta_rule")`` is False) and the pure-torch
implementation was kept; from 5.22 it falls through to
``fla.ops.gated_delta_rule`` and binds the Triton kernel. So whether
``torch_chunk_gated_delta_rule`` executes torch or FLA is decided at import
time, by the environment — not by anything the tests do.

Two consequences matter here:

* The decorated function is not the torch reference. Comparing VeOmni's eager
  kernel against it compares against whatever the environment happened to bind,
  which is a moving target and, with FLA bound, carries FLA's own rounding
  (~1e-3 at float32 against ``EAGER_ATOL = 1e-6``).
* A hook installed on the module-global name still fires, because the forward
  resolves it per call. ``pin_hf_gdn_to_torch`` relies on that.
"""

from __future__ import annotations

import inspect

from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule


def _unwrap_hub_kernel_torch_impl(fn, *, expected_name: str | None = None):
    """Extract the undecorated HF pure-torch callable from a hub-kernel fallback wrapper.

    ``transformers`` decorates ``torch_chunk_gated_delta_rule``, ``causal_conv1d_fn``,
    and ``causal_conv1d_update`` in-place with ``@use_kernel_func_from_hub_with_fallback``
    without exposing a separate public pure-torch symbol. That decorator wraps the
    pure-torch function with ``@functools.wraps`` and passes it to
    ``use_kernel_forward_from_hub``. When ``kernels>=0.19`` is installed, the outer
    object is a ``Func(nn.Module)`` whose ``forward`` captures that wrapper in its
    ``func`` nonlocal rather than setting ``__wrapped__`` on the module instance.
    """
    if fn is None:
        return None
    candidate = None
    if hasattr(fn, "__wrapped__"):
        candidate = inspect.unwrap(fn)
    else:
        fwd = getattr(fn, "forward", None)
        if callable(fwd):
            captured = inspect.getclosurevars(fwd).nonlocals.get("func")
            if captured is not None and hasattr(captured, "__wrapped__"):
                candidate = inspect.unwrap(captured)
    if not callable(candidate):
        return None
    if not getattr(candidate, "__module__", "").startswith("transformers."):
        return None
    if expected_name is not None and getattr(candidate, "__name__", None) != expected_name:
        return None
    return candidate


def torch_gdn_reference():
    """Return HF's pure-torch chunk gated-delta-rule, regardless of the FLA binding.

    ``functools.wraps`` in the fallback decorator leaves the undecorated
    implementation on ``__wrapped__`` (directly or on the ``func`` nonlocal of
    ``kernels``'s ``Func.forward``). Using it keeps these comparisons pinned to
    the reference math HF defines, which is what the eager and fused kernels are
    supposed to match, instead of to whichever kernel the environment resolved.
    """
    reference = _unwrap_hub_kernel_torch_impl(
        torch_chunk_gated_delta_rule, expected_name="torch_chunk_gated_delta_rule"
    )
    assert reference is not None, (
        "torch_chunk_gated_delta_rule has no __wrapped__ transformers callable; "
        "transformers/kernels changed how the hub-kernel fallback exposes its torch implementation"
    )
    return reference


def pin_hf_gdn_module_globals(modeling_module, monkeypatch) -> None:
    """Point an HF modeling module's kernel globals at their torch implementations.

    The layer's ``forward`` reads these names from module globals on every call,
    so this is the only assignment that takes effect. Setting the same names on
    a *layer instance* does nothing — the call site never resolves them through
    ``self`` — which is how a "pin to torch" helper can silently keep calling
    FLA.

    Restoration is done through ``monkeypatch``, not by hand: the FLA binding is an
    import-time property of the environment, and leaving the pin in place for the
    rest of the process would make a later test that means to exercise the FLA
    path silently run torch instead.
    """
    monkeypatch.setattr(modeling_module, "torch_chunk_gated_delta_rule", torch_gdn_reference())
    for name in ("causal_conv1d_fn", "causal_conv1d_update"):
        torch_impl = _unwrap_hub_kernel_torch_impl(getattr(modeling_module, name, None), expected_name=name)
        if torch_impl is not None:
            monkeypatch.setattr(modeling_module, name, torch_impl)
