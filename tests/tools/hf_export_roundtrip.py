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

"""Assert a released HuggingFace checkpoint spelling survives an HF export.

transformers 5.23.0 inserted the ``*ThinkerModel`` hop, so a checkpoint released
before it spells the thinker's towers as ``thinker.audio_tower.*`` /
``thinker.visual.*`` and the text backbone as ``thinker.model.layers.*``, while
the live model now holds ``thinker.model.audio_tower.*`` and
``thinker.model.language_model.layers.*``.

Both directions need the rename, and they use different hooks:
``_checkpoint_conversion_mapping`` on load, ``_convert_fqn_to_index_mapping`` on
export. ``save_hf_safetensor`` filters the export mapping against the live
``state_dict`` and only *logs* what it drops, so a missing export-side rename
produces a near-empty checkpoint with one info line and no error. That is why
the guard has to count tensors on disk rather than trust the mapping.
"""

from __future__ import annotations

import glob
import json
import os
import tempfile


def _flatten_name(name: str, thinker_prefix: str = "thinker.") -> str:
    """Map one live parameter name onto its pre-5.23 spelling."""
    prefixed = name.startswith(thinker_prefix)
    rest = name[len(thinker_prefix) :] if prefixed else name
    rest = rest.replace("model.language_model.", "model.")
    rest = rest.replace("model.audio_tower.", "audio_tower.")
    rest = rest.replace("model.visual.", "visual.")
    return (thinker_prefix if prefixed else "") + rest


def released_index_keys(model, thinker_prefix: str = "thinker.") -> dict[str, int]:
    """Rebuild the pre-5.23 flat index spelling from a live omni model.

    Returns a ``{fqn: shard_index}`` mapping shaped like a
    ``model.safetensors.index.json`` ``weight_map``, with the fused MoE expert
    parameters expanded back into per-expert ``gate_proj`` / ``up_proj`` /
    ``down_proj`` entries — the form a released checkpoint actually ships.
    """
    released: dict[str, int] = {}

    for name, parameter in model.named_parameters():
        if ".experts.gate_up_proj" not in name and ".experts.down_proj" not in name:
            released[_flatten_name(name, thinker_prefix)] = 1
            continue
        # One fused tensor per rank-shaped expert stack; a released file keeps them apart.
        base, leaf = _flatten_name(name, thinker_prefix).rsplit(".", 1)
        for expert in range(parameter.shape[0]):
            if leaf == "gate_up_proj":
                released[f"{base}.{expert}.gate_proj.weight"] = 1
                released[f"{base}.{expert}.up_proj.weight"] = 1
            else:
                released[f"{base}.{expert}.down_proj.weight"] = 1

    return released


def export_all_tensors(model) -> dict:
    """Run the production HF export path and return every tensor written.

    ``save_hf_safetensor`` with ``ckpt_manager="dcp"`` is the route training
    takes whenever ``checkpoint.save_hf_weights`` is enabled, so exercising it
    here also covers the mapping resolution and the post-filter. On NPU or
    PyTorch < 2.9 ``should_use_distributed_hf_safetensor_save`` routes to the
    legacy rank-0 checkpoint converter, which requires a saved DCP directory on
    disk; callers on those platforms skip the live-model write path.
    """
    import pytest
    from safetensors.torch import load_file

    from veomni.utils.save_safetensor_utils import save_hf_safetensor, should_use_distributed_hf_safetensor_save

    if not should_use_distributed_hf_safetensor_save("dcp"):
        pytest.skip("Distributed HF safetensor export from a live model is disabled on NPU / PyTorch < 2.9")

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "hf_export")
        save_hf_safetensor(
            save_hf_safetensor_path=out,
            ckpt_manager="dcp",
            model_assets=None,
            model=model,
            is_rank_0=True,
        )
        written: dict = {}
        for path in glob.glob(os.path.join(out, "*.safetensors")):
            written.update(load_file(path))

        index_path = os.path.join(out, "model.safetensors.index.json")
        index_keys = set()
        if os.path.exists(index_path):
            with open(index_path) as handle:
                index_keys = set(json.load(handle)["weight_map"])

    assert set(written) == index_keys or not index_keys, (
        f"export wrote {len(written)} tensors but the index names {len(index_keys)} keys"
    )
    return written


def assert_released_checkpoint_exports_completely(model, thinker_prefix: str = "thinker.") -> None:
    """Every live parameter must reach the exported files under a released key."""
    from veomni.models.checkpoint import prepare_fqn_to_index_mapping_for_model, resolve_fqn_to_index_mapping_for_save
    from veomni.utils.save_safetensor_utils import should_use_distributed_hf_safetensor_save

    released = released_index_keys(model, thinker_prefix)
    prepare_fqn_to_index_mapping_for_model(model, dict(released))

    live = set(model.state_dict())
    resolved = resolve_fqn_to_index_mapping_for_save(model, None)
    assert resolved is not None, "resolve_fqn_to_index_mapping_for_save returned None after preparing released index"
    unmapped = live - set(resolved)
    assert not unmapped, (
        f"Export mapping resolution dropped {len(unmapped)} of {len(live)} live parameters; "
        f"the export-side key rename is missing or stale. First dropped: {sorted(unmapped)[:5]}"
    )

    if not should_use_distributed_hf_safetensor_save("dcp"):
        return

    written = export_all_tensors(model)

    missing = live - set(written)
    assert not missing, (
        f"HF export dropped {len(missing)} of {len(live)} live parameters; the export-side key "
        f"rename is missing or stale. First dropped: {sorted(missing)[:5]}"
    )
    # A near-empty export is the exact symptom of the mapping being filtered away,
    # and it is the failure mode that reports success in the logs.
    assert len(written) == len(live), f"exported {len(written)} tensors for {len(live)} live parameters"


def released_checkpoint_tensors(model, thinker_prefix: str = "thinker.") -> dict:
    """Build a released-format checkpoint's contents from a live model.

    Same spelling as :func:`released_index_keys`, but carrying the tensors so the
    result can be written to disk and loaded back. The fused MoE parameters are
    split into per-expert ``gate``/``up``/``down`` tensors.
    """
    tensors: dict = {}
    for name, tensor in model.state_dict().items():
        flat = _flatten_name(name, thinker_prefix)
        if ".experts.gate_up_proj" in name:
            base = flat.rsplit(".", 1)[0]
            gate, up = tensor.chunk(2, dim=-2)
            for expert in range(tensor.shape[0]):
                tensors[f"{base}.{expert}.gate_proj.weight"] = gate[expert].clone()
                tensors[f"{base}.{expert}.up_proj.weight"] = up[expert].clone()
        elif ".experts.down_proj" in name:
            base = flat.rsplit(".", 1)[0]
            for expert in range(tensor.shape[0]):
                tensors[f"{base}.{expert}.down_proj.weight"] = tensor[expert].clone()
        else:
            tensors[flat] = tensor.clone()
    return tensors


def assert_released_checkpoint_loads_completely(model, build_model, thinker_prefix: str = "thinker.") -> None:
    """Every tensor of a released checkpoint must land in a freshly built model.

    This is the mirror of :func:`assert_released_checkpoint_exports_completely`
    and the more dangerous direction: ``load_model_weights`` logs missing keys and
    then initialises them, so an incomplete ``_checkpoint_conversion_mapping``
    yields a model that trains on random towers and random LLM layers without
    raising anything.
    """
    import torch
    from safetensors.torch import save_file

    from veomni.models.checkpoint.weights import load_model_weights

    expected = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    released = released_checkpoint_tensors(model, thinker_prefix)

    # `load_model_weights`' third parameter is `init_device`, which defaults to
    # the accelerator; pass `"cpu"` explicitly so CPU-planned tests stay on CPU
    # (a `device=` kwarg would be swallowed by `**kwargs` and silently ignored).
    with tempfile.TemporaryDirectory() as tmp:
        save_file(released, os.path.join(tmp, "model.safetensors"), metadata={"format": "pt"})
        fresh = build_model()
        load_model_weights(fresh, tmp, init_device="cpu")
        actual = fresh.state_dict()

    missing = [name for name in expected if name not in actual]
    assert not missing, f"{len(missing)} live parameters are absent from the reloaded model. First: {missing[:5]}"
    differing = [
        name for name, tensor in expected.items() if not torch.equal(actual[name].detach().cpu(), tensor.cpu())
    ]
    assert not differing, (
        f"{len(differing)} of {len(expected)} parameters did not load from the released checkpoint; "
        f"the load-side key mapping is missing or stale. First: {differing[:5]}"
    )


def assert_mapping_preserves_current_spelling(model) -> None:
    """The conversion mapping must be a no-op on a checkpoint that is already 5.23+.

    `_convert_weight_key` applies the first matching pattern unconditionally, so a
    catch-all like ``^thinker\\.model\\.`` also rewrites keys that are *already*
    nested: ``thinker.model.audio_tower.*`` becomes
    ``thinker.model.language_model.audio_tower.*``, which matches no parameter and
    is dropped with a log line. A model saved by this very version then fails to
    reload. Callers should run this on both the outer wrapper and the standalone
    thinker model, because their tower prefixes differ.
    """
    from veomni.models.checkpoint.weights import _convert_weight_key

    assert hasattr(model, "_checkpoint_conversion_mapping"), (
        f"{type(model).__name__} must declare _checkpoint_conversion_mapping"
    )
    for name in model.state_dict():
        converted = _convert_weight_key(name, model)
        assert converted == name, (
            f"{type(model).__name__} rewrites an already-current key: {name!r} -> {converted!r}. "
            "The conversion mapping must only rename pre-5.23 spellings."
        )
