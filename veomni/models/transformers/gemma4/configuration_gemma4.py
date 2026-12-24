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

"""Gemma 4 text config that keeps per-depth state consistent under a depth override.

``model.model_config`` (the reduction recipe used by the Kimi-K3 onboarding) lets
a training YAML override ``num_hidden_layers`` on top of a released checkpoint
config. Gemma 4 derives per-layer attention state from that depth, and the
released ``google/gemma-4-26B-A4B`` config pins one of those derivations:

* ``layer_types`` — the released text config carries an explicit 30-entry list.
  Overriding only the depth leaves the list at length 30.
* ``per_layer_config`` — built by enumerating ``layer_types`` inside the
  upstream post-init. With ``head_dim=256`` on sliding layers and
  ``global_head_dim=512`` / ``num_global_key_value_heads=2`` on full layers, the
  stale list produces layer indices [11, 17, 23, 29] for a 6-layer model, which
  upstream rejects:

      ValueError: `per_layer_config` keys must be integer layer indices in the
      range [0, 6); got [11, 17, 23, 29].

  So the plain depth override fails loudly rather than training a different
  model, which is the right failure mode; it just is not actionable.
* ``kv_sharing_modes`` — derived from ``num_hidden_layers`` and ``layer_types``
  and raises a cache-producer error when the two disagree.

The released layout is 5:1: full attention on every 6th layer, which for 30
layers is exactly indices 5, 11, 17, 23 and 29. Re-deriving with the same rule
for a shorter depth gives one full-attention layer at index 5 for 6 layers, and
keeps the final layer full attention, which is the invariant upstream enforces.
That is what this config does when the two disagree.
"""

from dataclasses import fields
from typing import Any

from transformers.models.gemma4.configuration_gemma4 import (
    Gemma4Config as _Gemma4Config,
)
from transformers.models.gemma4.configuration_gemma4 import (
    Gemma4TextConfig as _Gemma4TextConfig,
)

from veomni.models.configuration_base import VeOmniPretrainedConfig
from veomni.utils import logging


logger = logging.get_logger(__name__)


# Full attention every 6th layer, matching the released 30-layer checkpoint.
_FULL_ATTENTION_PERIOD = 6


def derive_layer_types(num_hidden_layers: int) -> list[str]:
    """Return Gemma 4's 5:1 attention layout for ``num_hidden_layers`` layers."""
    layer_types = [
        "sliding_attention" if (index + 1) % _FULL_ATTENTION_PERIOD else "full_attention"
        for index in range(num_hidden_layers)
    ]
    if layer_types:
        # Match HF's post-init invariant: the final layer always uses full attention.
        layer_types[-1] = "full_attention"
    return layer_types


class Gemma4Config(VeOmniPretrainedConfig, _Gemma4Config):
    """Select the text schema before HF builds the composite config and its towers."""

    _hf_config_class = _Gemma4Config

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any], **kwargs: Any):
        text = config_dict.get("text_config")
        if isinstance(text, dict) and "is_causal" in text:
            # is_causal is derived from use_bidirectional_attention in __post_init__; drop the stale value.
            text = {k: v for k, v in text.items() if k != "is_causal"}
            config_dict = {**config_dict, "text_config": text}
        if kwargs.pop("text_only", False) is not True:
            text_override = kwargs.pop("text_config", None)
            if isinstance(text, dict) and isinstance(text_override, dict):
                # Nested overrides must go through the local loader so derived depth/layout fields follow them.
                normalized = Gemma4TextConfig.from_dict(text, **text_override)
                config_dict = {**config_dict, "text_config": normalized.to_dict()}
            elif text_override is not None:
                kwargs["text_config"] = text_override
            return super().from_dict(config_dict, **kwargs)

        text = config_dict.get("text_config")
        if not isinstance(text, dict) or text.get("model_type") != "gemma4_text":
            raise ValueError("Gemma4 text_only requires a gemma4_text text_config.")
        result = Gemma4TextConfig.from_dict({**text, "architectures": ["Gemma4ForCausalLM"]}, **kwargs)
        # Key normalization erases the language_model prefix before conversion.
        config = result[0] if isinstance(result, tuple) else result
        config._from_composite_checkpoint = True
        return result


class Gemma4TextConfig(VeOmniPretrainedConfig, _Gemma4TextConfig):
    """Gemma 4 text config whose per-depth state follows a depth override."""

    _hf_config_class = _Gemma4TextConfig

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any], **kwargs: Any) -> "Gemma4TextConfig":
        """Apply field overrides during construction so the post-init sees them.

        ``PreTrainedConfig.from_dict`` constructs the config and only then
        ``setattr``s the caller's overrides, which leaves every derived field
        describing the checkpoint's depth rather than the requested one.
        """
        field_names = {field.name for field in fields(cls)}
        geometry = {"global_head_dim", "num_global_key_value_heads"}
        merged = dict(config_dict)
        # is_causal is derived from use_bidirectional_attention in __post_init__; drop the stale serialized value.
        merged.pop("is_causal", None)
        attention_k_eq_v_changed = "attention_k_eq_v" in kwargs and kwargs["attention_k_eq_v"] != merged.get(
            "attention_k_eq_v"
        )
        if "per_layer_config" not in kwargs and (
            geometry.intersection(kwargs)
            or ("layer_types" in kwargs and kwargs["layer_types"] != merged.get("layer_types"))
            or attention_k_eq_v_changed
        ):
            # Rebuild serialized full-attention overrides even if the depth is unchanged.
            cls._carry_over_full_attention_geometry(merged.pop("per_layer_config", None), merged)
        passthrough = {}
        for key, value in kwargs.items():
            if key in field_names or key in geometry or key == "per_layer_config":
                merged[key] = value
            else:
                passthrough[key] = value
        if merged.get("layer_types") is not None:
            # HF normalizes the final layer in place.
            merged["layer_types"] = list(merged["layer_types"])
            if (
                "per_layer_config" in kwargs
                and "num_hidden_layers" in merged
                and len(merged["layer_types"]) != merged["num_hidden_layers"]
            ):
                # Rebuild stale layer types before post-init can discard the caller's explicit overrides.
                merged["layer_types"] = derive_layer_types(merged["num_hidden_layers"])
        return super().from_dict(merged, **passthrough)

    def to_dict(self):
        output = super().to_dict()
        output.pop("_from_composite_checkpoint", None)
        return output

    def __post_init__(self, **kwargs: Any) -> None:
        layer_types = getattr(self, "layer_types", None)
        num_hidden_layers = getattr(self, "num_hidden_layers", None)
        if layer_types is not None and num_hidden_layers is not None and len(layer_types) != num_hidden_layers:
            derived = derive_layer_types(num_hidden_layers)
            logger.warning(
                "gemma4_text: the supplied `layer_types` has %d entries but `num_hidden_layers` is %d; "
                "re-deriving the released 5:1 layout (full attention at %s). Pass an explicit "
                "`layer_types` of matching length if a different layout is intended.",
                len(layer_types),
                num_hidden_layers,
                [index for index, kind in enumerate(derived) if kind == "full_attention"],
            )
            self.layer_types = derived
            # A serialized `per_layer_config` describes the previous depth; drop
            # it so the upstream post-init rebuilds it from the list above. While
            # dropping it, hand its geometry back as `global_head_dim` /
            # `num_global_key_value_heads`: those are not dataclass fields, so a
            # config that went through `to_dict()` carries the full-attention
            # geometry *only* in the serialized per-layer view, and the rebuild
            # would otherwise fall back to the 26B class defaults (512 / 2).
            self._carry_over_full_attention_geometry(kwargs.pop("per_layer_config", None), kwargs)
        super().__post_init__(**kwargs)

    @staticmethod
    def _carry_over_full_attention_geometry(per_layer_config: Any, kwargs: dict[str, Any]) -> None:
        """Re-seed the global attention geometry from a stale per-layer view.

        Every upstream ``per_layer_config`` entry describes a ``full_attention``
        layer, so a homogeneous map is a faithful source for the two global
        values. Anything heterogeneous is left alone: guessing there would hide a
        real disagreement behind a warning.
        """
        if not per_layer_config:
            return
        entries = [dict(value) for value in per_layer_config.values()]
        head_dims = {entry.get("head_dim") for entry in entries}
        kv_heads = {entry.get("num_key_value_heads") for entry in entries}
        if len(head_dims) == 1 and None not in head_dims:
            kwargs.setdefault("global_head_dim", head_dims.pop())
            if len(kv_heads) == 1 and None not in kv_heads:
                kwargs.setdefault("num_global_key_value_heads", kv_heads.pop())
