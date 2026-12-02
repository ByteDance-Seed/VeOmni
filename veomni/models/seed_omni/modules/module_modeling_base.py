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

"""HF-native base for every SeedOmni sub-module ``modeling.py``."""

from __future__ import annotations

import os
from typing import Any

from veomni.models.modeling_base import VeOmniPreTrainedModel as PreTrainedModel


#: HF ``from_pretrained`` load options that are *not* module config fields.
#:
#: ``PretrainedOmniModule.from_pretrained`` forwards its ``**kwargs`` to
#: ``bind_module_assets`` as ``config_overrides`` so a launcher's ``model_config``
#: reaches the CPU preprocessor. But the same ``**kwargs`` also carries what the
#: caller told HF (``torch_dtype`` / ``device_map`` / …), and a preprocessor builds
#: its worker by splatting those overrides into the constructor — so an unknown key
#: is a ``TypeError``. Training swallows it as a ``warning_once`` and silently loses
#: the module's tokenizer; inference raises. Filtering at the one place that builds
#: ``config_overrides`` keeps both honest, and it replaces the per-family
#: ``del kwargs`` each new preprocessor would otherwise have to remember.
_HF_LOAD_ONLY_KWARGS = frozenset(
    {
        "torch_dtype",
        "dtype",
        "device_map",
        "max_memory",
        "offload_folder",
        "offload_state_dict",
        "low_cpu_mem_usage",
        "use_safetensors",
        "trust_remote_code",
        "attn_implementation",
        "attn_implementation_internal",
        "experts_implementation",
        "weights_only",
        "force_download",
        "local_files_only",
        "cache_dir",
        "revision",
        "token",
        "subfolder",
        "variant",
        "use_auth_token",
        "ignore_mismatched_sizes",
        "output_loading_info",
        "_fast_init",
        "_adapter_model_path",
        "_is_quantized",
    }
)


class PretrainedOmniModule(PreTrainedModel):
    """Base for every ``modules/<family>/<sub>/modeling.py`` class.

    Subclasses hold weights, ``forward``, and FSM ``generate`` endpoints only.
    """

    #: Whether this module can hand its sequence-parallel shard straight to the
    #: next module in the graph instead of all-gathering it back to the full
    #: sequence (``ParallelState.skip_sp_gather_between_modules``).
    #:
    #: ``False`` by default. A module that implements the handoff sets
    #: ``supports_sp_sharded_handoff = True`` on its own class, beside its other
    #: class attributes; a family whose reason is not obvious says why in a
    #: comment next to it.
    #:
    #: What ``True`` claims: once ``pre_forward`` has sliced this rank's
    #: ``1 / sp_size`` chunk and ``forward`` has run, ``post_forward`` writes, item
    #: by item and in carrier order, exactly this rank's slice of the packed
    #: backbone sequence onto ``item.value`` -- no gather, no reordering, and no
    #: padding left on the last item beyond the SP pad tail, which the consumer
    #: recomputes from the same lengths. A module that gathers unconditionally, or
    #: whose outputs are not a plain concatenation of the carrier items (a packed
    #: MoT scattering through a dense two-stream mask, an image-batch-dim VAE),
    #: leaves this ``False``. A module that never moves sequence activations
    #: through the carrier (an n-gram table lookup) satisfies it trivially and may
    #: say ``True``.
    #:
    #: :func:`~veomni.models.seed_omni.accelerated.omni_model.omni_model_runtime.build_omni_model_runtime`
    #: rejects a run that turns the switch on while any participating module
    #: leaves this ``False``, so the two sides of a handoff can never disagree.
    supports_sp_sharded_handoff: bool = False

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Any, *args: Any, **kwargs: Any):
        """Load weights, then bind module-owned processor / tokenizer sidecars."""
        from .module_processing_base import bind_module_assets

        model = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        # ``kwargs`` may carry an HF ``config=<PretrainedConfig>`` (the loaded
        # module config, forwarded by ``OmniModel._load_modules``) — that's a
        # different "config" than the launcher/runtime overrides dict
        # ``config_overrides`` represents. Strip the HF ``config`` key before
        # binding so it cannot collide with a preprocessor helper that also
        # takes a positional ``config``.
        config_overrides = {k: v for k, v in kwargs.items() if k != "config" and k not in _HF_LOAD_ONLY_KWARGS}
        bind_module_assets(
            model,
            checkpoint_path=str(pretrained_model_name_or_path),
            config_overrides=config_overrides,
        )
        return model

    def save_pretrained(
        self,
        save_directory: str | os.PathLike,
        *args: Any,
        save_module_weights: bool = True,
        **kwargs: Any,
    ) -> None:
        """Write this module's config and its processor / tokenizer sidecars.

        ``save_module_weights=False`` skips the weight files. The sidecars are
        written either way, so a weights-free export can still preprocess.
        Weights go last so this module's ``config.json`` is the one that remains.
        """
        save_directory = str(save_directory)
        os.makedirs(save_directory, exist_ok=True)
        for attr in ("_processor", "_image_processor", "_video_processor", "_tokenizer"):
            asset = getattr(self, attr, None)
            if asset is not None and hasattr(asset, "save_pretrained"):
                asset.save_pretrained(save_directory)
        # A module that holds no parameters at all -- `llada2_uni_decoder` loads its
        # DiT and VAE on demand from `asset_dir` -- takes the same path as
        # `save_module_weights=False`: HF's `save_pretrained` reads `model.dtype`
        # off the first floating-point parameter and raises `StopIteration` on an
        # empty `parameters()`, so there is nothing to write and no dtype to infer.
        # The config and assets still land, which is everything such a module owns.
        holds_no_weights = not any(True for _ in self.parameters())
        if not save_module_weights or holds_no_weights:
            self.config.save_pretrained(save_directory)
            return
        super().save_pretrained(save_directory, *args, **kwargs)

    def get_assets(self) -> list[Any]:
        """Module-owned auxiliary artefacts to save alongside the weights."""
        return []

    def generate(self, generation_kwargs: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        """Default FSM endpoint: same as training ``forward``. Override when inference differs.

        :class:`~veomni.models.seed_omni.modeling_omni.OmniModel` calls
        ``generate(**ctx, generation_kwargs=...)`` for every generation-graph
        node. Bare endpoints resolve to this method.
        """
        del generation_kwargs
        return self.forward(**kwargs)

    def reset_local_inference_state(self) -> None:
        """Reset per-turn state inside an ongoing generation request."""
        return None

    def reset_global_inference_state(self) -> None:
        """Reset the full request-level inference state."""
        self.reset_local_inference_state()

    def finalize(self, *, ctx: dict[str, Any]) -> dict[str, Any]:
        """Abort-only flush of leftover buffers into a one-shot ``generated`` payload.

        Invoked when generation hits ``max_new_tokens`` before ``done``, not
        after a normal FSM completion.
        """
        del ctx
        return {}


__all__ = ["PretrainedOmniModule"]
