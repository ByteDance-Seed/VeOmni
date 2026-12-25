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

import math
from typing import Any

from transformers.models.deepseek_v4.configuration_deepseek_v4 import (
    DeepseekV4Config as _DeepseekV4Config,
)

from veomni.models.configuration_base import VeOmniPretrainedConfig
from veomni.utils import logging


logger = logging.get_logger(__name__)


def _qat_kwargs_for_sites(selection, sites: list[str]) -> list[dict]:
    if hasattr(selection, "resolve"):
        resolved = (selection.resolve(site) for site in sites)
    else:
        resolved = ((selection, {}) for _site in sites)
    return [kwargs for name, kwargs in resolved if name == "qat"]


def _deepseek_v4_qat_kwargs(config) -> tuple[list[dict], list[dict], list[dict]]:
    num_nextn_predict_layers = getattr(config, "num_nextn_predict_layers", 0)
    num_dspark_layers = num_nextn_predict_layers if getattr(config, "dspark_block_size", 0) > 0 else 0
    total_layers = config.num_hidden_layers + num_dspark_layers
    linear_sites = [
        f"layers.{layer_idx}.{name}"
        for layer_idx in range(total_layers)
        for name in ("q_a_proj", "q_b_proj", "kv_proj", "o_a_proj", "o_b_proj")
    ]
    linear_sites.extend(
        f"layers.{layer_idx}.indexer_q_b_proj"
        for layer_idx, layer_type in enumerate(config.layer_types or ())
        if layer_type == "compressed_sparse_attention"
    )
    if num_dspark_layers > 0:
        linear_sites.append("mtp.0.main_proj")
    gated_mlp_sites = [f"layers.{layer_idx}.mlp" for layer_idx in range(total_layers)]
    moe_sites = [f"layers.{layer_idx}.experts" for layer_idx in range(total_layers)]
    ops = config.ops_config
    return (
        _qat_kwargs_for_sites(ops.linear_implementation, linear_sites),
        _qat_kwargs_for_sites(ops.gated_mlp_implementation, gated_mlp_sites),
        _qat_kwargs_for_sites(ops.moe_implementation, moe_sites),
    )


def _effective_moe_qat_dtypes(config, checkpoint_dtype: str) -> set[str]:
    if not hasattr(config, "ops_config"):
        return set()
    _linear_qat, _gated_mlp_qat, moe_qat = _deepseek_v4_qat_kwargs(config)
    return {kwargs.get("dtype", checkpoint_dtype) for kwargs in moe_qat}


class DeepseekV4Config(VeOmniPretrainedConfig, _DeepseekV4Config):
    """DeepSeek-V4 config with Lightning Indexer KL and DSpark MTP fields.

    The objectives and DSpark draft-stage shape are configured on the model
    config rather than on the ops config: ``output_router_logits`` /
    ``router_aux_loss_coef`` are fields of the model config, folded into the
    loss in ``DeepseekV4ForCausalLM.forward`` from ``self.config``, and
    ``dsa_indexer_loss`` / ``dsa_indexer_loss_coef`` as well as the DSpark
    ``mtp.*`` fields sit beside them and are read the same way. The neighbouring
    ``dsa_indexer_implementation`` / ``dsa_attention_implementation`` stay on
    the ops config, which is implementation selection and nothing else.

    Being *declared* here is load-bearing rather than tidiness. Overrides from
    ``model.model_config`` reach the config as ``**kwargs`` to
    ``PreTrainedConfig.from_dict``, which applies only those keys the
    constructed config already answers ``hasattr`` for and drops the rest
    silently -- no error, no warning. Declaring the fields here is what makes
    both ``config.json`` entries and ``model.model_config`` YAML overrides reach
    the model.

    Validated in ``validate_build_prerequisites`` below rather than in
    ``__post_init__``: ``from_dict`` runs ``__post_init__`` on the on-disk values
    and only then ``setattr``s the overrides, so a bound checked there would see
    ``config.json`` and never the YAML that contradicts it.
    """

    dsa_indexer_loss: bool = False
    dsa_indexer_loss_coef: float = 1.0
    dspark_block_size: int = 0
    dspark_noise_token_id: int = 128799
    dspark_target_layer_ids: list[int] | None = None
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int | None = None
    dspark_num_experts_per_tok: int | None = None
    mtp_loss_coef: float = 1.0
    freeze_mtp: bool = False

    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        if "num_nextn_predict_layers" in kwargs:
            object.__setattr__(instance, "_explicit_num_nextn_predict_layers", True)
        return instance

    def __post_init__(self, **kwargs):
        explicit_num_nextn = bool(self.__dict__.pop("_explicit_num_nextn_predict_layers", False))
        legacy_compress_ratios = kwargs.get("compress_ratios")
        legacy_n_mtp_layers = kwargs.pop("n_mtp_layers", None)
        super().__post_init__(**kwargs)
        if legacy_n_mtp_layers is not None:
            self.num_nextn_predict_layers = legacy_n_mtp_layers
        elif (
            legacy_compress_ratios is not None
            and len(legacy_compress_ratios) > self.num_hidden_layers
            and not explicit_num_nextn
        ):
            # Released DeepSeek-V4-Flash checkpoints ship 43+3 entries in
            # ``compress_ratios`` (3 trailing zeros for ``mtp.0..2``) while leaving
            # ``num_nextn_predict_layers`` at the upstream default of 1.
            self.num_nextn_predict_layers = len(legacy_compress_ratios) - self.num_hidden_layers

        if self.dspark_target_layer_ids is None and self.num_hidden_layers > 0:
            self.dspark_target_layer_ids = list(range(max(0, self.num_hidden_layers - 3), self.num_hidden_layers))
        elif self.dspark_target_layer_ids is not None:
            self.dspark_target_layer_ids = list(self.dspark_target_layer_ids)

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any], **kwargs):
        config_dict = dict(config_dict)
        on_disk_n = config_dict.get("num_hidden_layers", cls.num_hidden_layers)
        on_disk_default_targets = (
            list(range(max(0, on_disk_n - 3), on_disk_n)) if isinstance(on_disk_n, int) and on_disk_n > 0 else None
        )
        raw_on_disk_targets = config_dict.get("dspark_target_layer_ids")
        used_default_targets = raw_on_disk_targets is None or (
            isinstance(raw_on_disk_targets, (list, tuple)) and list(raw_on_disk_targets) == on_disk_default_targets
        )
        compress_ratios = kwargs.get("compress_ratios", config_dict.get("compress_ratios"))
        n_hidden = kwargs.get("num_hidden_layers", on_disk_n)
        if (
            compress_ratios is not None
            and isinstance(n_hidden, int)
            and len(compress_ratios) > n_hidden
            and config_dict.get("num_nextn_predict_layers") == 1
            and "num_nextn_predict_layers" not in kwargs
            and "n_mtp_layers" not in config_dict
            and "n_mtp_layers" not in kwargs
        ):
            # Released DeepSeek-V4-Flash config.json files store the upstream
            # placeholder ``"num_nextn_predict_layers": 1`` alongside 43+3
            # ``compress_ratios`` entries; strip the on-disk placeholder when the
            # caller did not explicitly override ``num_nextn_predict_layers``.
            config_dict.pop("num_nextn_predict_layers", None)

        result = super().from_dict(config_dict, **kwargs)
        config = result[0] if isinstance(result, tuple) else result
        if "num_hidden_layers" in kwargs:
            if "layer_types" not in kwargs and config.layer_types is not None:
                if len(config.layer_types) < config.num_hidden_layers:
                    raise ValueError(
                        "Pass layer_types explicitly when the num_hidden_layers override increases the layer count."
                    )
                config.layer_types = list(config.layer_types[: config.num_hidden_layers])
            if "mlp_layer_types" not in kwargs and config.mlp_layer_types is not None:
                if len(config.mlp_layer_types) < config.num_hidden_layers:
                    raise ValueError(
                        "Pass mlp_layer_types explicitly when the num_hidden_layers override increases the layer count."
                    )
                config.mlp_layer_types = list(config.mlp_layer_types[: config.num_hidden_layers])
            if "dspark_target_layer_ids" not in kwargs and used_default_targets:
                config.dspark_target_layer_ids = (
                    list(range(max(0, config.num_hidden_layers - 3), config.num_hidden_layers))
                    if config.num_hidden_layers > 0
                    else None
                )
        return result

    def moe_config_for_layer(self, layer_idx: int) -> tuple[int, int]:
        """Return ``(n_routed_experts, num_experts_per_tok)`` for backbone or DSpark layer ``layer_idx``."""
        if layer_idx < self.num_hidden_layers:
            return self.n_routed_experts, self.num_experts_per_tok
        return (
            self.dspark_n_routed_experts or self.n_routed_experts,
            self.dspark_num_experts_per_tok or self.num_experts_per_tok,
        )

    def _validate_mtp_prerequisites(self) -> None:
        if not isinstance(self.freeze_mtp, bool):
            raise TypeError(f"freeze_mtp must be a bool, got {self.freeze_mtp!r} ({type(self.freeze_mtp).__name__}).")
        mtp_coef = self.mtp_loss_coef
        if isinstance(mtp_coef, bool) or not isinstance(mtp_coef, (int, float)):
            raise TypeError(f"mtp_loss_coef must be a number, got {mtp_coef!r} ({type(mtp_coef).__name__}).")
        if not math.isfinite(mtp_coef) or mtp_coef < 0:
            raise ValueError(
                f"mtp_loss_coef={mtp_coef!r} must be finite and non-negative. Use 0.0 to switch the term off."
            )
        if self.num_nextn_predict_layers > 0 and self.dspark_block_size > 0:
            if not self.dspark_target_layer_ids:
                raise ValueError("dspark_target_layer_ids must be non-empty when DSpark MTP stages are enabled.")
            for layer_idx in self.dspark_target_layer_ids:
                if (
                    isinstance(layer_idx, bool)
                    or not isinstance(layer_idx, int)
                    or not (0 <= layer_idx < self.num_hidden_layers)
                ):
                    raise ValueError(
                        f"dspark_target_layer_ids contains {layer_idx!r}, outside [0, {self.num_hidden_layers})."
                    )

    def _validate_qat_prerequisites(self) -> None:
        linear_qat, gated_mlp_qat, moe_qat = _deepseek_v4_qat_kwargs(self)
        dense_qat_dtypes = {kwargs.get("dtype", "fp8") for kwargs in (*linear_qat, *gated_mlp_qat)}
        if dense_qat_dtypes - {"fp8"}:
            raise ValueError(f"DeepSeek-V4 linear/gated-MLP QAT supports only dtype='fp8', got {dense_qat_dtypes!r}.")
        qat_blocks = {kwargs.get("block_size", 128) for kwargs in (*linear_qat, *gated_mlp_qat, *moe_qat)}
        if not qat_blocks:
            return
        if any(
            isinstance(block_size, bool)
            or not isinstance(block_size, int)
            or block_size <= 0
            or block_size & (block_size - 1)
            for block_size in qat_blocks
        ):
            raise ValueError(f"DeepSeek-V4 QAT block_size values must be positive powers of two, got {qat_blocks}.")

        raw_quant_config = getattr(self, "quantization_config", None)
        quant_config = raw_quant_config or {}
        if not isinstance(quant_config, dict):
            quant_config = quant_config.to_dict() if hasattr(quant_config, "to_dict") else vars(quant_config)
        raw_weight_block_size = quant_config.get("weight_block_size")
        if raw_weight_block_size is None:
            raw_weight_block_size = (128, 128)
        if not isinstance(raw_weight_block_size, (list, tuple)) or len(raw_weight_block_size) != 2:
            raise ValueError(
                "DeepSeek-V4 quantization_config.weight_block_size must contain two dimensions, "
                f"got {raw_weight_block_size!r}."
            )
        weight_block_size = tuple(raw_weight_block_size)
        expected_tiles = {(block_size, block_size) for block_size in qat_blocks}
        if expected_tiles != {weight_block_size}:
            raise ValueError(
                f"DeepSeek-V4 QAT rows train with weight tiles {sorted(expected_tiles)}, "
                f"but quantization_config.weight_block_size is {weight_block_size}."
            )

        if not moe_qat:
            return
        top_level_expert_dtype = getattr(self, "expert_dtype", None)
        metadata_expert_dtype = quant_config.get("expert_dtype")
        inherits_checkpoint_dtype = any("dtype" not in kwargs for kwargs in moe_qat)
        if (
            inherits_checkpoint_dtype
            and top_level_expert_dtype is not None
            and metadata_expert_dtype is not None
            and top_level_expert_dtype != metadata_expert_dtype
        ):
            raise ValueError(
                "DeepSeek-V4 QAT requires expert_dtype to agree between the top-level config and "
                f"quantization_config, got {top_level_expert_dtype!r} and {metadata_expert_dtype!r}."
            )
        if top_level_expert_dtype is not None:
            expert_dtype = top_level_expert_dtype
        elif metadata_expert_dtype is not None:
            expert_dtype = metadata_expert_dtype
        else:
            expert_dtype = "fp8"
        effective_dtypes = {kwargs.get("dtype", expert_dtype) for kwargs in moe_qat}
        if any(dtype not in ("fp8", "fp4") for dtype in effective_dtypes):
            raise ValueError(f"DeepSeek-V4 QAT supports expert_dtype 'fp8' or 'fp4', got {effective_dtypes!r}.")
        if inherits_checkpoint_dtype and expert_dtype not in ("fp8", "fp4"):
            raise ValueError(f"DeepSeek-V4 QAT supports expert_dtype 'fp8' or 'fp4', got {expert_dtype!r}.")
        if len(effective_dtypes) == 1:
            effective_dtype = next(iter(effective_dtypes))
            self.expert_dtype = effective_dtype
            quant_config["expert_dtype"] = effective_dtype
            if raw_quant_config is not None and not isinstance(raw_quant_config, dict):
                try:
                    raw_quant_config.expert_dtype = effective_dtype
                except (AttributeError, TypeError):
                    self.quantization_config = quant_config

        if "fp4" in effective_dtypes:
            import torch

            if torch.version.hip is not None:
                raise ValueError(
                    "DeepSeek-V4 FP4 expert QAT requires NVIDIA TileLang; AMD ROCm supports FP8 experts only."
                )

    def validate_build_prerequisites(self) -> None:
        """Refuse an invalid DSpark MTP or Lightning Indexer KL configuration before weight loading."""
        self._validate_mtp_prerequisites()
        self._validate_qat_prerequisites()

        enabled = self.dsa_indexer_loss
        if not isinstance(enabled, bool):
            # Checked before the early return, because the failure it catches is a
            # *truthy* one: YAML quotes make ``dsa_indexer_loss: "false"`` the string
            # "false", which switches the objective on and would sail through the
            # falsiness test below on its way to a run nobody asked for. Values under
            # ``model_config`` are an untyped ``Dict`` the whole way down and nothing
            # between the YAML and here coerces them.
            raise TypeError(
                f"dsa_indexer_loss must be a bool, got {enabled!r} ({type(enabled).__name__}). "
                "Values under model.model_config are passed through as written, so quote nothing: "
                "write dsa_indexer_loss: false, not dsa_indexer_loss: 'false'."
            )
        if not enabled:
            return

        # The weight is checked before the prerequisites, not after: a user who
        # switched the term off with the coefficient has not asked for a TileLang
        # indexer, and refusing their run over the configuration of a feature they
        # just disabled would be advice about the wrong thing. Same ordering as
        # ``_indexer_loss_enabled`` in the patched forward, for the same reason.
        coef = self.dsa_indexer_loss_coef
        if isinstance(coef, bool) or not isinstance(coef, (int, float)):
            raise TypeError(
                f"dsa_indexer_loss_coef must be a number, got {coef!r} ({type(coef).__name__}). "
                "Values under model.model_config are passed through as written, so quote nothing: "
                "write dsa_indexer_loss_coef: 0.5, not dsa_indexer_loss_coef: '0.5'."
            )
        if not math.isfinite(coef) or coef < 0:
            raise ValueError(
                f"dsa_indexer_loss_coef={coef!r} must be finite and non-negative: a negative weight "
                "flips the sign of the indexer KL and trains the Lightning Indexer away from its "
                "teacher, and a non-finite one destroys every other term in the total loss. Both "
                "surface as a loss curve rather than as an error. Use 0.0 to switch the term off."
            )
        if coef == 0:
            # A legitimate way to disable the objective without editing the flag, so not
            # an error -- but a run whose config says ``dsa_indexer_loss: true`` and which
            # then reports no indexer metric at all is the sort of thing someone spends an
            # afternoon on, and this is the only place that can say so once rather than
            # once per layer per forward.
            logger.warning_rank0(
                "dsa_indexer_loss is enabled but dsa_indexer_loss_coef is 0.0, so the indexer KL is "
                "switched off entirely: no teacher is computed, the Lightning Indexer receives no "
                "gradient, and no indexer metric is reported. Set a positive coefficient to train it."
            )
            return

        kernels_config = self.ops_config
        indexer_selection = kernels_config.dsa_indexer_implementation
        attention_selection = kernels_config.dsa_attention_implementation

        def _resolve_impl(selection: Any, site: str | None) -> Any:
            if hasattr(selection, "resolve"):
                name, _ = selection.resolve(site)
                return name
            return selection

        all_layers = list(range(self.num_hidden_layers))
        sparse_layers = [
            layer_idx
            for layer_idx, layer_type in enumerate(self.layer_types or ())
            if layer_type == "compressed_sparse_attention"
        ]
        if not sparse_layers:
            sparse_layers = all_layers

        indexer_sites = [f"layers.{layer_idx}.indexer" for layer_idx in sparse_layers] or [None]
        attention_sites = [f"layers.{layer_idx}.attn" for layer_idx in all_layers] or [None]

        for site in indexer_sites:
            value = _resolve_impl(indexer_selection, site)
            if value not in ("tilelang", "triton"):
                raise ValueError(
                    f"dsa_indexer_loss requires dsa_indexer_implementation='tilelang' or 'triton', got {value!r}: "
                    "the eager indexer discards the per-slot scores the KL trains against. "
                    "Set it under model.ops_implementation, or switch the objective off with "
                    "dsa_indexer_loss: false / dsa_indexer_loss_coef: 0.0 under model.model_config."
                )
        for site in attention_sites:
            value = _resolve_impl(attention_selection, site)
            if value not in ("tilelang", "triton"):
                raise ValueError(
                    f"dsa_indexer_loss requires dsa_attention_implementation='tilelang' or 'triton', got {value!r}: "
                    "the teacher distribution requires the full base-2 log-sum-exp returned by the fused attention. "
                    "Set it under model.ops_implementation, or switch the objective off with "
                    "dsa_indexer_loss: false / dsa_indexer_loss_coef: 0.0 under model.model_config."
                )
        pair_sites = (
            [(f"layers.{layer_idx}.indexer", f"layers.{layer_idx}.attn") for layer_idx in sparse_layers]
            if sparse_layers
            else [(None, None)]
        )
        for indexer_site, attn_site in pair_sites:
            indexer_implementation = _resolve_impl(indexer_selection, indexer_site)
            attention_implementation = _resolve_impl(attention_selection, attn_site)
            if indexer_implementation != attention_implementation:
                raise ValueError(
                    "dsa_indexer_loss requires a matched DSA backend pair: "
                    "(dsa_indexer_implementation, dsa_attention_implementation) must be "
                    "('tilelang', 'tilelang') or ('triton', 'triton'), got "
                    f"({indexer_implementation!r}, {attention_implementation!r})."
                )


__all__ = ["DeepseekV4Config"]
