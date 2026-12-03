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

from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

from veomni.utils.device import IS_CUDA_AVAILABLE


def hf_gdn_bound_to_fla() -> bool:
    """Whether HF's GatedDeltaNet reference resolved to FLA rather than torch.

    The binding is resolved when the function is decorated, so it is only
    readable from the closure. Identify it by the *implementation's* module:
    the decorator also closes over the literal package name and over an
    ``is_new_implementation`` flag, and both are present whether or not the
    import succeeded. Matching on the package string therefore reports FLA on a
    host without FLA, silently skipping parity tests that could have run.
    """
    closure = getattr(torch_chunk_gated_delta_rule, "__closure__", None) or ()
    for cell in closure:
        try:
            content = cell.cell_contents
        except ValueError:
            continue
        if callable(content) and getattr(content, "__module__", "").split(".", 1)[0] == "fla":
            return True
    return False


def torch_gdn_reference():
    """Return HF's pure-torch chunk gated-delta-rule, regardless of the FLA binding.

    ``functools.wraps`` in the fallback decorator leaves the undecorated
    implementation on ``__wrapped__``. Using it keeps these comparisons pinned to
    the reference math VeOmni implements, which is what the eager and fused
    kernels are supposed to match, instead of to whichever kernel the
    environment resolved.
    """
    reference = getattr(torch_chunk_gated_delta_rule, "__wrapped__", None)
    assert reference is not None, (
        "torch_chunk_gated_delta_rule has no __wrapped__; transformers changed how the "
        "hub-kernel fallback exposes its torch implementation"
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
        torch_impl = getattr(getattr(modeling_module, name, None), "__wrapped__", None)
        if torch_impl is not None:
            monkeypatch.setattr(modeling_module, name, torch_impl)


HF_GDN_BOUND_TO_FLA = hf_gdn_bound_to_fla()

# The decorator itself needs no accelerator: the torch reference runs anywhere
# and FLA's binding is only evaluated on call. What FLA cannot do is *run*
# without Triton, so that is the condition worth skipping on.
HF_GDN_REFERENCE_NEEDS_ACCELERATOR = HF_GDN_BOUND_TO_FLA and not IS_CUDA_AVAILABLE

HF_GDN_SKIP_REASON = (
    "HF GatedDeltaNet resolved to FLA, which requires Triton; "
    "FLA 0.4.1 fails on CPU with 'torch.cpu has no attribute device'"
)
