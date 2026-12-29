"""Implicit CUDA-sync gate for VeOmni-patched v5 modeling code.

Runs each model's forward under ``torch.cuda.set_sync_debug_mode("warn")``
and fails if any new implicit host<->device sync site shows up in
first-party ``veomni/models/`` or ``veomni/ops/`` reached by that forward.

``vendor/`` is ignored. First-party files use
``(veomni-relative path, qualname)``.

The principle — two axes
------------------------
For each surfaced sync site, decide along two independent axes:

  1. **Owner** — VeOmni-patched (the line differs from the upstream model)
     vs HF-verbatim (the line is unchanged from upstream HF, in the
     standalone modeling file).
  2. **Path** — production (code runs every real training/inference step,
     no override above it) vs eager-only fallback (code only runs under a
     specific dev/fallback setting; production bypasses it via a ``VeomniOp``
     or other VeOmni override above).

The rule:

  - Production-path + VeOmni-patched  →  fix the patch (derive host-side,
    precompute in the collator, etc.).
  - Production-path + HF-verbatim     →  fix the local modeling method. **Don't leave a production sync in
    just because the line originated upstream** — that's an unreasonable
    cost in our hot path.
  - Eager-only fallback + HF-verbatim (production bypasses via ``VeomniOp``/
    override)                          →  leave alone, allowlist if needed.
  - Algorithm-essential (EP dispatch sizes, variable per-rank counts) →
    accept.

``_ALLOWED_SYNCS`` therefore holds two flavours of entries, distinguished
by a tag prefix in the reason string:

  - ``"HF-eager-only: ..."``          — accepted long-term; production
                                        bypasses this code.
  - ``"HF-prod-pending-fix: ..."``    — production-path HF-verbatim site
                                        currently tracked for a fix
                                        (follow-up PR named in the reason).
  - ``"algorithm-essential: ..."``    — accepted by design.
  - ``"public-entry-fallback: ..."``  — allowed only when host metadata is
                                        missing (for example GPU ``cu_seq_lens_q``
                                        on the public DSV4 entry).

The dead-entry detection ensures the pending-fix entries get cleaned up
when the fix lands.

Why this matters
----------------
Patched modeling can quietly serialise the host against the device by
turning a 0-D GPU scalar into a Python int (``.item()`` / ``int(t)``),
slicing with a GPU tensor, calling ``repeat_interleave(GPU_repeats)``,
``if gpu_tensor:``, etc. Invisible during compute-heavy steps; expensive
under SP/EP and small micro-batches, and can cascade into NCCL watchdog
timeouts.

This test is the *unit-level ratchet*: it runs on toy configs (so only
catches sync sites reachable from a tiny forward) and is cheap enough
to gate PRs.

Extending to more models
------------------------
Append a ``ForwardCase`` to ``SYNC_FORWARD_CASES`` in ``_forward_cases.py``.
Add a
``_MOE_IMPL_BY_CASE`` entry to override the default ``"eager"``
backend for MoE cases.

When a new model's first run surfaces sync sites, classify each per the
two-axis rule above:

- VeOmni-specific line → fix the local implementation.
- HF-verbatim line on a production path (code runs unconditionally, no
  VeOmni override above) → fix the local modeling method;
  in the meantime allowlist with ``"HF-prod-pending-fix: ..."`` and
  reference the follow-up.
- HF-verbatim line on an eager-only fallback path that production
  bypasses (e.g. inside the eager experts loop, when production
  dispatches to the fused MoE op) → allowlist with
  ``"HF-eager-only: ..."``.

The allowlist is keyed by ``(veomni-relative path, function qualname)``: each
sync warning's line number is resolved to its enclosing function via AST,
so edits that shift lines preserve the key. Dead
allowlist entries (a function that no longer issues a sync) still fail
the test, so a landed fix can't silently leave a stale entry behind.
"""

import ast
import importlib.util
import os
import re
import warnings
from functools import lru_cache

import pytest
import torch

from tests.models.transformers._forward_cases import (
    DTYPE_MAP as _DTYPE_MAP,
)
from tests.models.transformers._forward_cases import (
    SYNC_FORWARD_CASES as CASES,
)
from tests.models.transformers._forward_cases import ForwardCase
from tests.models.transformers._forward_cases import (
    deterministic_backend_flags as _deterministic_backend_flags,
)
from tests.models.transformers._forward_cases import (
    forward_target as _forward_target,
)
from tests.models.transformers._forward_cases import (
    make_config as _make_config,
)
from tests.models.transformers._forward_cases import (
    make_inputs as _make_inputs,
)
from tests.models.transformers._forward_cases import (
    release_device_memory as _release,
)
from tests.tools.training_utils import make_eager_ops_config
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE, get_device_type, get_torch_device, synchronize


# Per-case ``moe_implementation``. Defaults to ``"eager"``. Set to
# ``"fused_triton"`` for production-path coverage
# (A100/SM80+); the fused dispatch in ``patched_modeling_*_moe_gpu.py``
# short-circuits the eager expert loop and replaces it with a single
# Triton kernel call — no Python-level sync sites.
_MOE_IMPL_BY_CASE: dict[str, str] = {
    "qwen3_5_moe-text-fa2-fused": "fused_triton",
    "qwen3_vl_moe-fa2-fused": "fused_triton",
    "qwen3_omni_moe-fa2-fused": "fused_triton",
    "minimax_m3_vl-fa2-fused": "fused_triton",
}


@pytest.fixture(autouse=True)
def _scope_deterministic_backend_flags():
    if not IS_CUDA_AVAILABLE:
        yield
        return
    with _deterministic_backend_flags():
        yield


# The case metadata and multimodal input construction live in
# ``_forward_cases.py``. Eager-MoE cases stay absent because production uses
# the fused expert op; the three fused cases above cover that path.

# Acknowledged sync sites in first-party code. Keyed by ``ForwardCase.case_id``;
# value maps ``(veomni-relative path, qualname)`` -> one-line reason.
#
# Reasons MUST start with one of the category tags below — see the
# module docstring's "principle" section for the two-axis triage. The
# gate's pass/fail behaviour is the same across categories; the tags
# encode follow-up state:
#
#   "HF-eager-only: ..."           accepted long-term; production
#                                  bypasses this code via a ``VeomniOp`` or
#                                  override above.
#   "HF-prod-pending-fix: ..."     production-path HF-verbatim site
#                                  currently tracked for a fix; the
#                                  reason names the follow-up branch /
#                                  PR. Dead-entry detection forces
#                                  cleanup once the fix lands.
#   "algorithm-essential: ..."     accepted by design (EP dispatch
#                                  sizes, variable per-rank counts).
#   "public-entry-fallback: ..."   allowed when host metadata is missing
#                                  and the public entry must read GPU
#                                  ``cu_seq_lens_q``.
#
# Entries for qwen3_vl{,_moe} + qwen3_omni_moe populated by this commit.
# qwen3_5 / qwen3_5_moe entries (the previous ``HF-prod-pending-fix`` ones
# for ``_update_linear_attn_mask``) were cleared by the override_method
# patch in PR #762; that method is now VeOmni-patched and host-side.
#
# ``get_rope_index`` in qwen3_vl{,_moe} (called unconditionally from
# ``Model.forward`` when ``image_grid_thw`` is present, production path).
# The method itself is HF-verbatim, but the syncs it issues are inherent to
# the algorithm — per-sample padding strip (``input_ids[attention_mask[i] ==
# 1]`` GPU boolean indexing, variable-size output), ``torch.argwhere`` for
# vision_start positions (variable-size), and a one-shot ``input_ids.tolist()``
# for the inner Python loop. An in-place ``override_method`` doesn't help:
# trying it (see commit history) actually *increased* the reported sync site
# count because PyTorch's ``set_sync_debug_mode("warn")`` over-reports inside
# multi-line Python override bodies (warnings land on comment / blank / pure
# Python lines), giving more allowlist noise than wins.
#
# The clean fix is **out-of-scope for this PR**: precompute the mrope
# position_ids in the data transform (``get_position_id_func`` already runs
# there) and short-circuit the ``self.get_rope_index(...)`` call in
# ``Model.forward`` when position_ids is provided. (rope_deltas is NOT needed
# — it is generation-only; the training forward never reads it.)
# Tracked as follow-up: requires transform + forward signature changes
# across qwen3_vl / qwen3_vl_moe (GPU + NPU).
_ALG_ESSENTIAL_VL_GET_ROPE_INDEX = (
    "algorithm-essential: get_rope_index does per-sample padding strip (GPU boolean indexing) + "
    "argwhere for vision_start positions + a one-shot input_ids.tolist() — intrinsic to the "
    "variable-shape mrope algorithm. Clean fix is to precompute position_ids in the data "
    "transform and skip the call; out-of-scope for this PR."
)
# Keyed by ``(veomni-relative path, enclosing-function qualname)`` — NOT a
# raw line number. The qualname is resolved from the sync warning's line via
# AST (`_enclosing_qualname`), so line shifts no longer rot the
# allowlist, and each entry reads as the function it accepts. One entry
# therefore covers *all* the sync sites inside that function.
_ALLOWED_SYNCS: dict[str, dict[tuple[str, str], str]] = {
    # qwen3_5_vl-sdpa: like qwen3_vl-fa2 below, the ViT forward consumes the
    # precomputed multimodal metadata (fast path) — so the ViT's own
    # `.tolist()` + host-side cu_seqlens build do not appear here, and the
    # single-segment SDPA wrapper drops single-segment `cu_seqlens` without
    # splitting or `.tolist()`-syncing. What remains:
    #  - get_rope_index / get_vision_position_ids: the HF-verbatim mrope algorithm.
    "qwen3_5_vl-sdpa": {
        (
            "veomni/models/transformers/qwen3_5/modeling_qwen3_5.py",
            "Qwen3_5Model.get_rope_index",
        ): _ALG_ESSENTIAL_VL_GET_ROPE_INDEX,
        (
            "veomni/models/transformers/qwen3_5/modeling_qwen3_5.py",
            "Qwen3_5Model.get_vision_position_ids",
        ): _ALG_ESSENTIAL_VL_GET_ROPE_INDEX,
    },
    # qwen3_vl-fa2: the ViT forward consumes the precomputed multimodal
    # metadata — Model.forward selects the per-modality `vit_metadata` sub-dict
    # from `multimodal_metadata` (which the toy test injects via
    # _attach_multimodal_metadata above) and threads it to the ViT. So this
    # case runs the precompute *fast path* and skips the fallback `.tolist()`
    # + host-side cu_seqlens build that would otherwise fire ~4 syncs. The
    # entries below are therefore the residual syncs that survive even on the
    # fast path — not eliminable by precompute:
    #  - rot_pos_emb: an algorithm-essential `rot_pos_ids(...).to(device)` H2D
    #    copy (CPU-side lru_cached helper output, over-reported by sync-debug).
    #  - get_rope_index: the HF-verbatim mrope algorithm; see the long comment
    #    above _ALG_ESSENTIAL_VL_GET_ROPE_INDEX for why the in-place override
    #    was reverted and the collator-side fix tracked as follow-up.
    "qwen3_vl-fa2": {
        ("veomni/models/transformers/qwen3_vl/modeling_qwen3_vl.py", "Qwen3VLVisionModel.rot_pos_emb"): (
            "algorithm-essential: `rot_pos_ids(...).to(device)` H2D copy of a CPU tensor "
            "returned by the lru_cached helper; over-reported by torch sync-debug mode."
        ),
        (
            "veomni/models/transformers/qwen3_vl/modeling_qwen3_vl.py",
            "Qwen3VLModel.get_rope_index",
        ): _ALG_ESSENTIAL_VL_GET_ROPE_INDEX,
        (
            "veomni/models/transformers/qwen3_vl/modeling_qwen3_vl.py",
            "Qwen3VLModel.get_vision_position_ids",
        ): _ALG_ESSENTIAL_VL_GET_ROPE_INDEX,
    },
    # qwen3_vl_moe-fa2-fused: mirrors qwen3_vl.
    "qwen3_vl_moe-fa2-fused": {
        ("veomni/models/transformers/qwen3_vl_moe/modeling_qwen3_vl_moe.py", "Qwen3VLMoeVisionModel.rot_pos_emb"): (
            "algorithm-essential: see qwen3_vl-fa2 (rot_pos_ids H2D copy)."
        ),
        (
            "veomni/models/transformers/qwen3_vl_moe/modeling_qwen3_vl_moe.py",
            "Qwen3VLMoeModel.get_rope_index",
        ): _ALG_ESSENTIAL_VL_GET_ROPE_INDEX,
        (
            "veomni/models/transformers/qwen3_vl_moe/modeling_qwen3_vl_moe.py",
            "Qwen3VLMoeModel.get_vision_position_ids",
        ): _ALG_ESSENTIAL_VL_GET_ROPE_INDEX,
    },
    # qwen3_omni_moe-fa2-fused: clean — Stage 2 (multimodal_metadata_precompute)
    # wired the omni ViT forward to consume the precomputed cu_seqlens /
    # max_seqlen from the collator, and this PR's transformers 5.9 port
    # replaced the deprecated `rot_pos_emb` shim with a host-driven
    # `position_ids` build (no `grid_thw.tolist()` left). The toy test
    # pre-supplies `position_ids` so the patched `get_rope_index` /
    # upstream `get_vision_position_ids` are not exercised either.
    "qwen3_omni_moe-fa2-fused": {},
    # qwen2_vl-fa2: the (non-window) ViT forward consumes the precomputed
    # multimodal metadata — Model.forward selects the per-modality
    # `vit_metadata` sub-dict and threads it to the ViT, so the fallback
    # `.tolist()` + host-side cu_seqlens build do not fire. The patched ViT
    # forward also builds rotary `position_ids` host-driven from
    # `grid_thw_list` (mirroring upstream's `get_vision_position_ids`), so
    # the 5.9-deprecated `self.rot_pos_emb(...)` shim is bypassed entirely —
    # no rotary-path syncs remain. Residual sync: the HF-verbatim mrope
    # algorithm in `get_rope_index` (same as qwen3_vl).
    "qwen2_vl-fa2": {
        (
            "veomni/models/transformers/qwen2_vl/modeling_qwen2_vl.py",
            "Qwen2VLModel.get_rope_index",
        ): _ALG_ESSENTIAL_VL_GET_ROPE_INDEX,
        (
            "veomni/models/transformers/qwen2_vl/modeling_qwen2_vl.py",
            "Qwen2VLModel.get_vision_position_ids",
        ): _ALG_ESSENTIAL_VL_GET_ROPE_INDEX,
    },
    # qwen2_5_vl-fa2: the window-attention ViT forward consumes the
    # precomputed metadata (cu_seqlens + cu_window_seqlens + the
    # get_window_index permutation, all collator-derived), so the in-forward
    # `get_window_index` (`grid_thw.tolist()` + per-image `cu.tolist()`) and
    # the two `.max().cpu()` reductions do not fire. The rotary path is
    # host-driven (same approach as qwen2_vl), so the 5.9-deprecated
    # `rot_pos_emb` shim is bypassed. The patched Model.forward now threads
    # the caller-supplied `mm_token_type_ids` into `compute_3d_position_ids`
    # (previously it was silently dropped, leaving position_ids=None via
    # upstream's `can_compute_mrope` short-circuit), so the M-RoPE branch
    # now actually runs in this test and exposes the HF-verbatim mrope
    # algorithm in `get_rope_index` / `get_vision_position_ids`, same as
    # qwen2_vl.
    "qwen2_5_vl-fa2": {
        (
            "veomni/models/transformers/qwen2_5vl/modeling_qwen2_5_vl.py",
            "Qwen2_5_VLModel.get_rope_index",
        ): _ALG_ESSENTIAL_VL_GET_ROPE_INDEX,
        (
            "veomni/models/transformers/qwen2_5vl/modeling_qwen2_5_vl.py",
            "Qwen2_5_VLModel.get_vision_position_ids",
        ): _ALG_ESSENTIAL_VL_GET_ROPE_INDEX,
    },
    # qwen2_5_omni-fa2: shares the window-attention ViT layout with
    # qwen2_5_vl — the precompute consumer eliminates the same get_window_index
    # / cu_seqlens syncs, and the rotary path is host-driven (no deprecated
    # `rot_pos_emb` call). The omni ViT computes its varlen `.max()` seqlen
    # on-device (no sync) and the omni `get_rope_index` is VeOmni-patched and
    # host-side, so no syncs remain on the production path.
    "qwen2_5_omni-fa2": {},
    # MiniMax's collator hook supplies image/video grid lists, so the patched
    # 3D RoPE path does not call ``grid_thw.tolist()`` on the accelerator.
    "minimax_m3_vl-fa2-fused": {},
    # glm5_next-eager: multimodal metadata is wired (vision cu_seqlens fast
    # path). Residual sync is the shared eager MoE expert loop forced by this
    # case's ops config; production fused MoE bypasses it (same as DSV4 packed).
    "glm5_next-eager": {
        (
            "veomni/ops/kernels/moe_experts/shared/act_fn_experts.py",
            "merged_experts_act_fn_forward",
        ): (
            "HF-eager-only: the reference expert loop uses nonzero()/item() to iterate "
            "hit experts. This case forces eager MoE; production fused MoE bypasses "
            "the loop."
        ),
    },
}

# Cases that are *declared* in CASES but skipped at runtime because they
# currently surface VeOmni-touched sync sites we haven't fixed yet.
# Under the gate's principle (VeOmni-patched syncs get fixed, not
# allowlisted), it would be misleading to add these to ``_ALLOWED_SYNCS``;
# the skip keeps the case visible in pytest output as a reminder. The
# skip reason should name the offending functions and the follow-up.
_PENDING_FIX_CASES: dict[str, str] = {}


# Cases that have been wired to consume ``multimodal_metadata`` via the
# patched ViT / Model forwards (see
# .agents/knowledge/multimodal_metadata.md). For these, the test attaches
# a metadata dict to ``fwd_kwargs`` mirroring what VeOmni's MainCollator
# would emit in real training, so the consumer fast path is exercised
# and the corresponding fallback-path syncs disappear from the allowlist.
_MM_METADATA_WIRED_CASES: set[str] = {
    "qwen3_5_vl-sdpa",
    "qwen3_vl-fa2",
    "qwen3_vl_moe-fa2-fused",
    "qwen3_omni_moe-fa2-fused",
    "qwen2_vl-fa2",
    "qwen2_5_vl-fa2",
    "qwen2_5_omni-fa2",
    "minimax_m3_vl-fa2-fused",
    "glm5_next-eager",
}


def _attach_multimodal_metadata(model, case: ForwardCase, fwd_kwargs: dict) -> None:
    """Inject ``multimodal_metadata`` by running the model's real collate hook.

    Calls ``model.get_metadata_collate_func()`` — the exact picklable hook the
    VeOmni collator invokes in real training — on a synthetic packed batch of
    the toy ``*_grid_thw`` tensors. So the test feeds the model precisely what
    production would, and the precompute consumer path is exercised with the
    real per-model metadata derivation rather than a test reimplementation
    (which would be circular — a bug shared by both would pass silently).

    No-op for cases not in ``_MM_METADATA_WIRED_CASES`` or models without the
    hook. The toy test has no SP, so the sp-pad counts are zero.
    """
    if case.case_id not in _MM_METADATA_WIRED_CASES:
        return
    get_hook = getattr(model, "get_metadata_collate_func", None)
    if get_hook is None:
        return
    hook = get_hook()
    if hook is None:
        return
    batch = {k: fwd_kwargs[k] for k in ("image_grid_thw", "video_grid_thw") if k in fwd_kwargs}
    if not batch:
        return
    hook(batch, {"pixel_values": 0, "pixel_values_videos": 0})
    md = batch.get("multimodal_metadata")
    if md is not None:
        fwd_kwargs["multimodal_metadata"] = md


# torch's implicit-sync warning message; emitted by
# ``set_sync_debug_mode("warn")`` from various ATen ops.
_SYNC_RE = re.compile(r"called a synchronizing")


def _veomni_relpath(filename: str) -> str | None:
    """Repo-relative ``veomni/...`` path, or ``None`` if the file is outside VeOmni."""
    norm = filename.replace(os.sep, "/")
    marker = "/veomni/"
    idx = norm.rfind(marker)
    if idx >= 0:
        return "veomni/" + norm[idx + len(marker) :]
    if norm.startswith("veomni/"):
        return norm
    return None


def _sync_site_key(filename: str, lineno: int) -> tuple[str, str] | None:
    """Allowlist key for a sync warning, or ``None`` to ignore the site.

    Watches first-party ``veomni/models/`` and ``veomni/ops/``. Skips
    ``vendor/``.
    """
    rel = _veomni_relpath(filename)
    if rel is None or "/vendor/" in rel:
        return None
    qualname = _enclosing_qualname(filename, lineno)
    if rel.startswith("veomni/models/") or rel.startswith("veomni/ops/"):
        return (rel, qualname)
    return None


@lru_cache(maxsize=None)
def _def_spans(path: str) -> tuple[tuple[int, int, str], ...]:
    """``(start_lineno, end_lineno, qualname)`` for every def in a Python file.

    AST-parsed once per file (lru_cached). Used to map a sync warning's raw
    line number onto the *qualified name* of the function/method that
    contains it — a key that survives line shifts, unlike the line
    number itself.
    """
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    spans: list[tuple[int, int, str]] = []

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualname = prefix + child.name
                # ``lineno`` is the ``def`` line, not the decorator line: a
                # sync warning on a decorator *above* the def would resolve to
                # the enclosing scope. None of the allowlisted functions are
                # decorated, so this is not a live concern — revisit if a
                # patched/HF def with a sync ever gains a decorator.
                spans.append((child.lineno, child.end_lineno, qualname))
                walk(child, qualname + ".")  # nested defs / closures
            elif isinstance(child, ast.ClassDef):
                walk(child, prefix + child.name + ".")
            else:
                # Recurse through non-def blocks (``if`` / ``try`` / ``with``
                # version gates, etc.) keeping the same prefix — a def inside
                # them is still at the enclosing scope, and missing it would
                # misattribute its syncs to ``<module>``.
                walk(child, prefix)

    walk(tree, "")
    return tuple(spans)


def _enclosing_qualname(path: str, lineno: int) -> str:
    """Qualified name of the innermost def at ``lineno`` (``"<module>"`` if none).

    "Innermost" = the smallest line span covering ``lineno``, so a sync inside
    a nested helper resolves to the helper, not its parent.
    """
    best, best_span = "<module>", None
    for start, end, qualname in _def_spans(path):
        if start <= lineno <= end and (best_span is None or end - start < best_span):
            best, best_span = qualname, end - start
    return best


def test_enclosing_qualname_resolution(tmp_path):
    """`_enclosing_qualname` maps a line onto its innermost def — the property
    the line-shift-proof allowlist keying depends on. CPU-only, no GPU."""
    src = (
        "import torch\n"  # 1  module-level
        "\n"  # 2
        "def helper():\n"  # 3
        "    x = 1\n"  # 4  helper
        "    return x\n"  # 5  helper
        "\n"  # 6
        "class Foo:\n"  # 7
        "    def bar(self):\n"  # 8  Foo.bar
        "        def inner():\n"  # 9  Foo.bar.inner
        "            return 0\n"  # 10 Foo.bar.inner
        "        return inner()\n"  # 11 Foo.bar
        "\n"  # 12
        "if True:\n"  # 13
        "    def gated():\n"  # 14 gated (def inside an `if` block)
        "        return 1\n"  # 15 gated
    )
    f = str(tmp_path / "m.py")
    with open(f, "w", encoding="utf-8") as fh:
        fh.write(src)
    assert _enclosing_qualname(f, 1) == "<module>"
    assert _enclosing_qualname(f, 4) == "helper"
    assert _enclosing_qualname(f, 10) == "Foo.bar.inner"  # innermost def wins
    assert _enclosing_qualname(f, 11) == "Foo.bar"
    # def inside an `if` block: still resolved (not misattributed to <module>).
    assert _enclosing_qualname(f, 15) == "gated"


def test_sync_site_key_watches_first_party_models_and_ops(tmp_path):
    """Vendor is ignored; models/ops are watched by relative path + qualname."""
    model_dir = tmp_path / "veomni" / "models" / "transformers" / "toy"
    model_dir.mkdir(parents=True)
    model_file = model_dir / "modeling_toy.py"
    model_file.write_text("def forward():\n    return 0\n", encoding="utf-8")
    ops_file = tmp_path / "veomni" / "ops" / "kernels" / "dsa" / "attention.py"
    ops_file.parent.mkdir(parents=True)
    ops_file.write_text("def wrapper():\n    return 0\n", encoding="utf-8")
    vendor_file = tmp_path / "veomni" / "ops" / "kernels" / "dsa" / "vendor" / "kernel.py"
    vendor_file.parent.mkdir(parents=True)
    vendor_file.write_text("def kernel():\n    return 0\n", encoding="utf-8")

    assert _sync_site_key(str(model_file), 2) == ("veomni/models/transformers/toy/modeling_toy.py", "forward")
    assert _sync_site_key(str(ops_file), 2) == ("veomni/ops/kernels/dsa/attention.py", "wrapper")
    assert _sync_site_key(str(vendor_file), 2) is None
    assert _sync_site_key("/usr/lib/python/torch/cuda.py", 1) is None


# NCCL bootstrap env so this module is runnable on its own. The fixture below
# no-ops if a process group is already initialised.
os.environ.setdefault("RANK", "0")
os.environ.setdefault("LOCAL_RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("MASTER_ADDR", "localhost")
os.environ.setdefault("MASTER_PORT", "12357")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


@pytest.fixture(scope="module", autouse=True)
def _single_rank_process_group():
    """1-rank NCCL group for VeOmni's SP-aware attention wrappers.

    Only initialize and tear down the group when this module owns it.
    """
    from veomni.utils.device import get_dist_comm_backend

    if not IS_CUDA_AVAILABLE:
        yield
        return

    import torch.distributed as dist

    we_initialised = False
    if not dist.is_initialized():
        get_torch_device().set_device(int(os.environ.get("LOCAL_RANK", "0")))
        dist.init_process_group(backend=get_dist_comm_backend(), rank=0, world_size=1)
        we_initialised = True
    try:
        yield
    finally:
        if we_initialised and dist.is_initialized():
            dist.destroy_process_group()


def _build_veomni_model(case, config):
    """Random-init VeOmni model — we only need forward to run, not match HF."""
    from veomni.models import build_foundation_model

    ops_implementation = make_eager_ops_config(
        attn_implementation=case.attn_implementation,
        moe_implementation=_MOE_IMPL_BY_CASE.get(case.case_id, "eager"),
    )

    torch.manual_seed(0)
    get_torch_device().manual_seed_all(0)
    return build_foundation_model(
        config_path=config,
        weights_path=None,
        torch_dtype=case.dtype,
        init_device=get_device_type(),
        ops_implementation=ops_implementation,
    ).eval()


@pytest.mark.parametrize("case", CASES, ids=[c.case_id for c in CASES])
def test_no_implicit_sync_in_generated_forward(case):
    """No implicit CUDA sync should originate from first-party VeOmni code during forward."""
    if not IS_CUDA_AVAILABLE:
        pytest.skip("CUDA required.")
    if not os.path.isdir(case.toy_config_dir):
        pytest.skip(f"Path not found: {case.toy_config_dir}")
    if case.attn_implementation == "flash_attention_2" and importlib.util.find_spec("flash_attn") is None:
        pytest.skip("flash_attn package not installed.")
    if _MOE_IMPL_BY_CASE.get(case.case_id) == "fused_triton":
        from veomni.utils.import_utils import is_fused_moe_available

        if not is_fused_moe_available():
            pytest.skip("fused_triton MoE requires Triton + CUDA SM70+.")
    if case.case_id in _PENDING_FIX_CASES:
        pytest.skip(f"Pending fix: {_PENDING_FIX_CASES[case.case_id]}")

    device = get_device_type()
    dtype = _DTYPE_MAP[case.dtype]
    config = _make_config(case)
    input_ids, fwd_kwargs = _make_inputs(case, config, device, dtype)

    model = _build_veomni_model(case, config)
    target = _forward_target(model, case)

    # Augment toy inputs with the multimodal_metadata that VeOmni's
    # MainCollator would produce in real training (built by the model's own
    # collate hook). This exercises the precompute consumer path in patched
    # Model.forward / ViT.forward, mirroring the contract documented in
    # .agents/knowledge/multimodal_metadata.md. Cases that opt in here have
    # their ViT-side fallback syncs removed from the allowlist below; cases
    # not yet wired keep the fallback entries in ``_ALLOWED_SYNCS``.
    _attach_multimodal_metadata(model, case, fwd_kwargs)

    # Warmup outside debug mode: rotary cos/sin cache fill, kernel
    # autotuning, lazy buffer materialisation — these fire once and
    # aren't relevant to steady-state.
    with torch.no_grad():
        target(input_ids=input_ids.clone(), use_cache=False, **fwd_kwargs)
    synchronize()

    # ``torch.cuda.{get,set}_sync_debug_mode`` are the actual API for the
    # debug knob this test relies on — no ``veomni.utils.device`` helper
    # exists for it. CUDA-only by design; the ``IS_CUDA_AVAILABLE`` skip
    # above gates the whole test, so this isn't an NPU-compat hazard.
    prev_mode = torch.cuda.get_sync_debug_mode()
    captured: list[tuple[str, int, str]] = []
    try:
        torch.cuda.set_sync_debug_mode("warn")
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            with torch.no_grad():
                target(input_ids=input_ids.clone(), use_cache=False, **fwd_kwargs)
        for w in wlist:
            # Filter by message text only — the regex is specific to torch's
            # sync warning, and an exact-category check would silently drop
            # the warning if torch ever switches to a UserWarning subclass.
            if _SYNC_RE.search(str(w.message)):
                captured.append((w.filename, w.lineno, str(w.message)))
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    del model
    _release()

    allowed = _ALLOWED_SYNCS.get(case.case_id, {})

    # Resolve each watched sync warning to the *qualified name* of the
    # function it fired in and its veomni-relative path.
    observed: dict[tuple[str, str], tuple[int, str]] = {}
    for f, ln, msg in captured:
        key = _sync_site_key(f, ln)
        if key is None:
            continue
        observed.setdefault(key, (ln, msg.splitlines()[0]))

    offending = sorted(k for k in observed if k not in allowed)
    # Dead allowlist entries: a function that no longer issues any sync.
    # Means the patch was fixed (good — delete the entry); line shifts can
    # no longer cause this, since the key is the qualname.
    dead = sorted(k for k in allowed if k not in observed)

    if offending or dead:
        problems: list[str] = []
        if offending:
            formatted = "\n".join(
                f"  {bn} :: {qn}  (e.g. line {observed[bn, qn][0]})  ::  {observed[bn, qn][1]}" for bn, qn in offending
            )
            problems.append(
                f"{len(offending)} new implicit CUDA sync site(s) in first-party veomni/models or veomni/ops:\n"
                f"{formatted}\n"
                f"Each entry is the function the sync fires in. Triage along two axes (owner + path):\n"
                f"  1. Compare the flagged call site with the corresponding upstream HF module.\n"
                f"     Code is *added/modified by VeOmni* -> ours.\n"
                f"     Code is *unchanged from HF* -> HF-verbatim.\n"
                f"  2. Check whether the code is on the production path or only on an\n"
                f"     eager/fallback path that production bypasses (e.g. via a VeomniOp).\n"
                f"Then act:\n"
                f"  - Production + VeOmni-patched -> fix the patch (derive host-side,\n"
                f"    precompute in the collator).\n"
                f"  - Production + HF-verbatim -> fix the local modeling method\n"
                f"    to avoid the production sync.\n"
                f"    In the meantime, allowlist with reason 'HF-prod-pending-fix: ...'.\n"
                f"  - Eager-only fallback + HF-verbatim -> allowlist with reason\n"
                f"    'HF-eager-only: ...'.\n"
                f"  - Public entry that must read GPU metadata when the collator did not\n"
                f"    precompute it -> allowlist with reason 'public-entry-fallback: ...'.\n"
                f"Add the (veomni-relative path, qualname) to _ALLOWED_SYNCS[{case.case_id!r}] with the\n"
                f"appropriate tag prefix."
            )
        if dead:
            dead_fmt = "\n".join(f"  {bn} :: {qn}" for bn, qn in dead)
            problems.append(
                f"{len(dead)} dead _ALLOWED_SYNCS entr{'y' if len(dead) == 1 else 'ies'} "
                f"for {case.case_id!r} (allowlisted but no longer observed):\n"
                f"{dead_fmt}\n"
                f"That function no longer issues a sync — drop the entry."
            )
        raise AssertionError(f"[{case.case_id}]\n" + "\n\n".join(problems))


@pytest.mark.parametrize("lengths", [(4, 4), (4, 4, 8)])
def test_gemma4_packed_masks_have_no_implicit_sync(lengths, monkeypatch):
    """Check the collator path independently of the eager expert loop."""
    if not (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE):
        pytest.skip("Requires CUDA or NPU sync debug mode.")
    from tests.models.tiny_configs import tiny_gemma4_text_config
    from veomni.data.data_collator import add_flash_attention_kwargs_from_position_ids
    from veomni.models.transformers.gemma4.modeling_gemma4 import create_gemma4_masks

    config = tiny_gemma4_text_config()
    config.sliding_window = 2
    device = get_device_type()
    api = get_torch_device()
    batch = {"position_ids": torch.cat([torch.arange(n) for n in lengths]).view(-1, 8)}
    add_flash_attention_kwargs_from_position_ids(batch)
    kwargs = dict(
        config=config,
        inputs_embeds=torch.zeros(*batch["position_ids"].shape, config.hidden_size, device=device),
        attention_mask=None,
        past_key_values=None,
        position_ids=batch["position_ids"].to(device),
        cu_seq_lens_q=batch["cu_seq_lens_q"].to(device),
        attention_impl="veomni_eager",
    )
    reference = create_gemma4_masks(**kwargs)
    kwargs["packed_sequence_slices"] = batch["packed_sequence_slices"]
    create_gemma4_masks(**kwargs)
    synchronize()
    if IS_NPU_AVAILABLE:
        # NPU sync debug mode misses the CPU fallback for this operator.
        def unexpected_assert(*args, **kwargs):
            pytest.fail("Ascend packed masks must validate collator boundaries on the host")

        monkeypatch.setattr(torch, "_assert_async", unexpected_assert)

    previous = api.get_sync_debug_mode()
    try:
        api.set_sync_debug_mode("error")
        masks = create_gemma4_masks(**kwargs)
    finally:
        api.set_sync_debug_mode(previous)
    for name, mask in masks.items():
        torch.testing.assert_close(mask, reference[name], atol=0, rtol=0)
        assert torch.isneginf(mask[0, 0, 4:, :4]).all()
        assert mask[0, 0, 5, 4] == 0
    assert masks["full_attention"][0, 0, 7, 4] == 0
    assert masks["sliding_attention"][0, 0, 7, 4] < 0


def test_minimax_m3_vl_vision_rope_grid_list_has_no_implicit_sync():
    """Host grid metadata must not cause a GPU readback or blocking coordinate upload."""
    if not IS_CUDA_AVAILABLE:
        pytest.skip("CUDA required.")
    from veomni.models.transformers.minimax_m3_vl import modeling_minimax_m3_vl as modeling

    device = get_device_type()
    grid_list = [[1, 4, 6], [3, 6, 4]]
    grid = torch.tensor(grid_list, device=device)
    rope = modeling.MiniMaxM3VL3DRotaryEmbedding(80, spatial_merge_size=2)
    expected = rope(grid, device, torch.float32)
    synchronize()
    prev_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        actual = rope(grid, device, torch.float32, grid_thw_list=grid_list)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)
    for result, ref in zip(actual, expected):
        torch.testing.assert_close(result, ref, rtol=0, atol=0)


# Cases the equivalence test below covers: every multimodal-metadata-wired
# case. Built once so the parametrize id list and the body agree.
_MM_EQUIV_CASES = [c for c in CASES if c.case_id in _MM_METADATA_WIRED_CASES]


@pytest.mark.parametrize("case", _MM_EQUIV_CASES, ids=[c.case_id for c in _MM_EQUIV_CASES])
def test_multimodal_metadata_path_matches_fallback(case):
    """The precompute fast path must be bitwise-equal to the runtime fallback.

    Runs the *same* model on the *same* inputs twice — once with
    ``multimodal_metadata`` injected (the collator-precompute consumer path),
    once without (the in-forward fallback derivation) — and asserts the logits
    are identical.

    This is the numeric gate on each model's collate hook. The metadata is
    produced by the model's real ``get_metadata_collate_func`` hook (see
    ``_attach_multimodal_metadata``), so a silent bug in e.g. qwen2_5_vl's
    ported ``get_window_index`` — which feeds a ``window_index`` permutation
    that reorders ``hidden_states`` — would make the precompute-path logits
    diverge from the fallback and fail here. The sync gate above only checks
    *that* the fast path is sync-free, not that it is *correct*; this test
    closes that gap.
    """
    if not IS_CUDA_AVAILABLE:
        pytest.skip("CUDA required.")
    if not os.path.isdir(case.toy_config_dir):
        pytest.skip(f"Path not found: {case.toy_config_dir}")
    if case.attn_implementation == "flash_attention_2" and importlib.util.find_spec("flash_attn") is None:
        pytest.skip("flash_attn package not installed.")
    if _MOE_IMPL_BY_CASE.get(case.case_id) == "fused_triton":
        from veomni.utils.import_utils import is_fused_moe_available

        if not is_fused_moe_available():
            pytest.skip("fused_triton MoE requires Triton + CUDA SM70+.")
    if case.case_id in _PENDING_FIX_CASES:
        pytest.skip(f"Pending fix: {_PENDING_FIX_CASES[case.case_id]}")

    device = get_device_type()
    dtype = _DTYPE_MAP[case.dtype]
    config = _make_config(case)
    input_ids, fwd_kwargs = _make_inputs(case, config, device, dtype)

    model = _build_veomni_model(case, config)
    target = _forward_target(model, case)

    # Fallback path: no multimodal_metadata → ViT derives cu_seqlens / window
    # metadata in-forward.
    with torch.no_grad():
        out_fallback = target(input_ids=input_ids.clone(), use_cache=False, **fwd_kwargs)

    # Precompute path: the model's own collate hook builds multimodal_metadata.
    fwd_precompute = dict(fwd_kwargs)
    _attach_multimodal_metadata(model, case, fwd_precompute)
    assert "multimodal_metadata" in fwd_precompute, (
        f"[{case.case_id}] get_metadata_collate_func produced no multimodal_metadata — "
        f"the case is in _MM_METADATA_WIRED_CASES but the hook is missing or returned nothing."
    )
    with torch.no_grad():
        out_precompute = target(input_ids=input_ids.clone(), use_cache=False, **fwd_precompute)

    del model
    _release()

    # Bitwise-equal: both forwards run the same weights; the only difference is
    # where the ViT metadata came from. Any mismatch means the collate hook's
    # derivation diverged from the model's in-forward derivation.
    torch.testing.assert_close(
        out_precompute.logits,
        out_fallback.logits,
        rtol=0,
        atol=0,
        msg=lambda m: (
            f"[{case.case_id}] precompute-path logits differ from the fallback path — "
            f"the collate hook's metadata derivation does not match the in-forward "
            f"derivation.\n{m}"
        ),
    )


_PACKED_DSV4_FAST_PATH_ID = "deepseek_v4-packed-host-slices"
_ALLOWED_SYNCS[_PACKED_DSV4_FAST_PATH_ID] = {
    (
        "veomni/models/transformers/deepseek_v4/packed_utils.py",
        "build_packed_compression_metadata",
    ): (
        "algorithm-essential: packed window starts are host-derived from collator "
        "slices, then copied once onto the device. This is not a GPU cu_seq_lens "
        "or attention_mask reduction."
    ),
    (
        "veomni/ops/kernels/moe_experts/shared/act_fn_experts.py",
        "merged_experts_act_fn_forward",
    ): (
        "HF-eager-only: the reference loop copies route counts to the host to iterate hit "
        "experts. This packed case forces eager_ops_config; production fused MoE "
        "bypasses the loop."
    ),
}

# Gemma 4 has no fused GELU expert row, so its `moe_implementation` resolves to a
# row that delegates to the same reference expert loop. The sync site is that
# loop, keyed exactly like the DeepSeek-V4 packed entry above.
_ALLOWED_SYNCS["gemma4-text-eager"] = {
    (
        "veomni/ops/kernels/moe_experts/shared/act_fn_experts.py",
        "merged_experts_act_fn_forward",
    ): (
        "HF-prod-pending-fix: the unsharded loop copies counts to the host once to iterate "
        "experts. The Ascend GELU fallback also executes this loop (PR #1601, discussion_r4911741272)."
    ),
}

_PACKED_DSV4_FORBIDDEN_QUALS = {
    "DeepseekV4Model.forward",
    "resolve_packed_sequence_slices",
    "ensure_unmasked_packed_attention",
}


def test_no_implicit_sync_in_packed_deepseek_v4_fast_path():
    """Collator-provided slices must not recopy GPU cu_seq_lens or reduce the mask.

    CUDA saves those two host syncs on the training fast path. The public entry
    may still copy GPU ``cu_seq_lens_q`` when slices are missing.
    """
    if not IS_CUDA_AVAILABLE:
        pytest.skip("CUDA required.")

    from tests.models.compare import eager_ops_config
    from tests.models.tiny_configs import tiny_deepseek_v4_config
    from veomni.models.transformers.deepseek_v4 import modeling_deepseek_v4 as dsv4

    device = get_device_type()
    dtype = torch.bfloat16
    seq_len = 16
    slices = ((0, 8), (8, 16))
    config = tiny_deepseek_v4_config("DeepseekV4Model")
    config._set_ops_implementation(eager_ops_config())
    torch.manual_seed(0)
    model = dsv4.DeepseekV4Model(config).to(device=device, dtype=dtype).eval()

    input_ids = torch.randint(0, config.vocab_size, (1, seq_len), device=device)
    position_ids = torch.cat([torch.arange(8, device=device), torch.arange(8, device=device)]).view(1, seq_len)
    attention_mask = torch.ones(1, seq_len, device=device, dtype=torch.long)
    cu_seq_lens_q = torch.tensor([0, 8, 16], device=device, dtype=torch.int32)
    fwd_kwargs = {
        "position_ids": position_ids,
        "attention_mask": attention_mask,
        "cu_seq_lens_q": cu_seq_lens_q,
        "packed_sequence_slices": slices,
        "attention_mask_is_all_ones": True,
        "use_cache": False,
    }

    with torch.no_grad():
        model(input_ids=input_ids.clone(), **fwd_kwargs)
    synchronize()

    prev_mode = torch.cuda.get_sync_debug_mode()
    captured: list[tuple[str, int, str]] = []
    try:
        torch.cuda.set_sync_debug_mode("warn")
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            with torch.no_grad():
                model(input_ids=input_ids.clone(), **fwd_kwargs)
        for w in wlist:
            if _SYNC_RE.search(str(w.message)):
                captured.append((w.filename, w.lineno, str(w.message)))
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    del model
    _release()

    allowed = _ALLOWED_SYNCS[_PACKED_DSV4_FAST_PATH_ID]
    observed: dict[tuple[str, str], tuple[int, str]] = {}
    for f, ln, msg in captured:
        key = _sync_site_key(f, ln)
        if key is None:
            continue
        observed.setdefault(key, (ln, msg.splitlines()[0]))

    forbidden = sorted(k for k in observed if k[1] in _PACKED_DSV4_FORBIDDEN_QUALS)
    offending = sorted(k for k in observed if k not in allowed and k[1] not in _PACKED_DSV4_FORBIDDEN_QUALS)
    dead = sorted(k for k in allowed if k not in observed)
    if forbidden or offending or dead:
        problems: list[str] = []
        if forbidden:
            formatted = "\n".join(
                f"  {bn} :: {qn}  (e.g. line {observed[bn, qn][0]})  ::  {observed[bn, qn][1]}" for bn, qn in forbidden
            )
            problems.append(
                f"packed DSV4 fast path still synchronized while resolving slices or dropping the mask:\n{formatted}"
            )
        if offending:
            formatted = "\n".join(
                f"  {bn} :: {qn}  (e.g. line {observed[bn, qn][0]})  ::  {observed[bn, qn][1]}" for bn, qn in offending
            )
            problems.append(
                f"{len(offending)} new implicit CUDA sync site(s) on the packed DSV4 fast path:\n{formatted}\n"
                f"Allowlist with a tagged reason in _ALLOWED_SYNCS[{_PACKED_DSV4_FAST_PATH_ID!r}] "
                f"or move the work to the collator."
            )
        if dead:
            dead_fmt = "\n".join(f"  {bn} :: {qn}" for bn, qn in dead)
            problems.append(f"{len(dead)} dead _ALLOWED_SYNCS entries for {_PACKED_DSV4_FAST_PATH_ID!r}:\n{dead_fmt}")
        raise AssertionError("\n\n".join(problems))


# MiniMax H3 (native diffusion model): gate a training step through the
# ordinary condition/model interface, single-sample and packed, with inputs already on
# device as ``DiTTrainer.preforward`` leaves them. Keyed by ``(basename, qualname)``.
_H3_CONDITION_SYNC = (
    "algorithm-essential: per-sample timestep draw (`randint(...).item()`) and device index writes "
    "of the noised layout; segment bounds are built separately in `_packed_seq_params`."
)
_H3_ALLOWED_SYNCS: dict[str, dict[tuple[str, str], str]] = {
    "single": {
        ("modeling_minimax_h3_condition.py", "MiniMaxH3ConditionModel._process_single_condition"): _H3_CONDITION_SYNC,
    },
    "packed": {
        ("modeling_minimax_h3_condition.py", "MiniMaxH3ConditionModel._process_single_condition"): _H3_CONDITION_SYNC,
        ("batch_packing.py", "pack_samples"): (
            "algorithm-essential: one H2D upload each of the host-built main/refiner cu_seqlens, "
            "which varlen kernels read on device; the DiT itself slices with the host copies."
        ),
    },
    "image": {},
}


def _to_device_recursive(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _to_device_recursive(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_device_recursive(item, device) for item in value]
    return value


def _is_minimax_h3_path(filename: str) -> bool:
    relpath = _veomni_relpath(filename)
    return relpath is not None and relpath.startswith(
        ("veomni/models/diffusers/minimax_h3/", "veomni/models/diffusers/minimax_h3_image/")
    )


def _assert_no_minimax_h3_step_syncs(model, step, mode, attention):
    step()
    model.zero_grad(set_to_none=True)
    synchronize()

    prev_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("warn")
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            step()
        captured = [(w.filename, w.lineno) for w in wlist if _SYNC_RE.search(str(w.message))]
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    observed = {(os.path.basename(f), _enclosing_qualname(f, ln)): ln for f, ln in captured if _is_minimax_h3_path(f)}
    allowed = _H3_ALLOWED_SYNCS[mode]
    offending = sorted(k for k in observed if k not in allowed)
    dead = sorted(k for k in allowed if k not in observed)
    assert not offending, f"New implicit CUDA sync(s) in MiniMax H3 {mode} ({attention}): {offending}"
    assert not dead, f"Dead MiniMax H3 sync allowlist entries for {mode}: {dead}"


@pytest.mark.parametrize("attention", ["sdpa", "veomni_flash_attention_2"])
@pytest.mark.parametrize("mode", ["single", "packed"])
@pytest.mark.parametrize("cfg_mode", ["off", "per_sample"])
def test_no_implicit_sync_in_minimax_h3_forward_backward(mode, attention, cfg_mode):
    """No implicit CUDA sync from MiniMax H3 modeling during a training step."""
    if not IS_CUDA_AVAILABLE:
        pytest.skip("CUDA required.")
    if attention != "sdpa" and importlib.util.find_spec("flash_attn") is None:
        pytest.skip("flash_attn package not installed.")

    from tests.models.test_minimax_h3_packing import cfg_condition, cfg_raw, condition_model, raw_sample, tiny_model
    from veomni.trainer.dit_trainer import DiTDataCollator

    fused = attention != "sdpa"
    dtype = torch.bfloat16 if fused else torch.float32
    device = get_device_type()
    torch.manual_seed(0)
    config = tiny_model().config
    config._attn_implementation = attention
    model = type(tiny_model())(config).to(device=device, dtype=dtype)
    # Recompute the blocks through the run's own entry point, so the replayed forward is under test too.
    model.gradient_checkpointing_enable({"use_reentrant": False})
    make_sample = cfg_raw if cfg_mode == "per_sample" else raw_sample
    raws = [make_sample(3, "fl2va"), make_sample(5, "ref2va")][: 1 if mode == "single" else 2]
    for row in raws:
        for key in ("input_latents", "audio_input_latents", "prompt_embeds"):
            row[key] = row[key].to(dtype)
    condition = condition_model() if cfg_mode == "off" else cfg_condition()
    collated = _to_device_recursive(dict(DiTDataCollator()(raws)), device)
    condition = condition.to(device)

    def step():
        sum(model(**condition.process_condition(**collated)).loss.values()).backward()

    _assert_no_minimax_h3_step_syncs(model, step, mode, attention)


@pytest.mark.parametrize(
    "condition_source", ["cached_references", "cached_packed", "post_encode_t2i", "online_raw_t2i", "online_raw_i2i"]
)
def test_no_implicit_sync_in_minimax_h3_image_forward_backward(condition_source, monkeypatch):
    """Gate cached, post-encode and raw-input H3-Image training steps."""
    if not IS_CUDA_AVAILABLE:
        pytest.skip("CUDA required.")

    from tests.models.diffusers.test_minimax_h3_image_condition_training import _cached_batch, _condition_model
    from tests.models.tiny_configs import tiny_minimax_h3_config
    from veomni.models.diffusers.minimax_h3.minimax_h3_transformer.modeling_minimax_h3_transformer import (
        MiniMaxH3DiTModel,
    )

    device = get_device_type()
    torch.manual_seed(0)
    condition = _condition_model().to(device)
    batch = dict(_cached_batch())
    raw_inputs = None
    latents_dim = batch["clean_latents"][0].shape[1]
    text_dim = batch["prompt_embeds"][0].shape[-1]
    if condition_source == "cached_references":
        batch["reference_latents"] = [batch["clean_latents"]]
        batch = _to_device_recursive(batch, device)
    elif condition_source == "cached_packed":
        references = batch["clean_latents"]
        batch = {name: values * 2 for name, values in batch.items()}
        batch["reference_latents"] = [None, references]
        batch = _to_device_recursive(batch, device)
    elif condition_source == "post_encode_t2i":
        for name in ("prompt_embeds", "clean_latents"):
            batch[name] = _to_device_recursive(batch[name], device)
    else:
        from PIL import Image

        from tests.models.diffusers.test_minimax_h3_image import _tiny_vae

        class TinyTextEncoder(torch.nn.Embedding):
            def forward(self, input_ids, attention_mask, **vision):
                assert bool(vision) == (condition_source == "online_raw_i2i")
                assert all(value.device == input_ids.device for value in vision.values())
                return super().forward(input_ids[0])

        condition._tokenizer = lambda *args, **kwargs: {"input_ids": [0, 1, 2]}
        condition._text_encoder = TinyTextEncoder(3, text_dim, device=device, dtype=torch.bfloat16).eval()
        condition._vae = _tiny_vae().to(device).eval()
        latents_dim = condition.vae.config.latent_channels
        raw_inputs = {"inputs": ["A rectangle"], "images": [[Image.new("RGB", (70, 20), (96, 128, 192))]]}
        if condition_source == "online_raw_i2i":
            from types import SimpleNamespace

            from veomni.models.diffusers.minimax_h3_image.minimax_h3_image_condition import (
                modeling_minimax_h3_image_condition as image_condition,
            )

            class TinyImageProcessor:
                merge_size = 1

                def __call__(self, images, return_tensors):
                    assert len(images) == 2 and return_tensors == "pt"
                    return {"pixel_values": torch.ones(2, 3), "image_grid_thw": torch.ones(2, 3, dtype=torch.long)}

            condition._tokenizer.convert_tokens_to_ids = {
                "<|vision_start|>": 0,
                "<|image_pad|>": 1,
                "<|vision_end|>": 2,
            }.get
            condition._processor = SimpleNamespace(image_processor=TinyImageProcessor())
            monkeypatch.setattr(image_condition, "resize_reference", lambda image, *_args: image)
            raw_inputs["reference_images"] = [[Image.new("RGB", (64, 32)), Image.new("RGB", (32, 64))]]
    config = tiny_minimax_h3_config(
        audio_enabled=False,
        num_pdd_heads=condition.config.num_pdd_heads,
        condition_model_type=condition.config.model_type,
        latents_dim=latents_dim,
        patch_size=(1, 2, 2),
        text_dim=text_dim,
    )
    config._set_ops_implementation(make_eager_ops_config(attn_implementation="sdpa"))
    model = MiniMaxH3DiTModel(config).to(device)
    model.freeze_model()
    model.gradient_checkpointing_enable({"use_reentrant": False})

    def step():
        conditions = condition.get_condition(**raw_inputs) if raw_inputs is not None else batch
        loss = model(**condition.process_condition(**conditions)).loss["mse_image"]
        loss.backward()

    _assert_no_minimax_h3_step_syncs(model, step, "image", "sdpa")


def test_gemma4_vlm_precomputed_forward_no_sync():
    """Exercise both visual modalities with device-side Triton GELU experts."""
    if not IS_CUDA_AVAILABLE:
        pytest.skip("CUDA required.")
    from tests.models.tiny_configs import tiny_gemma4_config
    from tests.models.transformers.test_gemma4_vlm import _feature, _sample
    from veomni.data import MainCollator
    from veomni.models import build_foundation_model
    from veomni.utils.import_utils import is_fused_moe_available

    if not is_fused_moe_available():
        pytest.skip("fused_triton MoE requires Triton + CUDA SM70+.")
    model = build_foundation_model(
        config_path=tiny_gemma4_config(),
        weights_path=None,
        torch_dtype="bfloat16",
        init_device=get_device_type(),
        ops_implementation=make_eager_ops_config(moe_implementation="fused_triton"),
    ).eval()
    collate = MainCollator(
        data_collate_info=model.get_extra_collate_infos(), metadata_collate_func=model.get_metadata_collate_func()
    )
    packed = collate([_feature(_sample("both"))])
    packed.pop("labels")
    packed = _to_device_recursive(packed, get_device_type())
    with torch.no_grad():
        warm = model(**packed, use_cache=False)
        synchronize()
        api = get_torch_device()
        old = api.get_sync_debug_mode()
        try:
            api.set_sync_debug_mode("error")
            out = model(**packed, use_cache=False)
        finally:
            api.set_sync_debug_mode(old)
        torch.testing.assert_close(out.logits, warm.logits, rtol=0, atol=0)
        packed.pop("multimodal_metadata")
        direct = model(**packed, use_cache=False)
        torch.testing.assert_close(out.logits, direct.logits, rtol=0, atol=0)
