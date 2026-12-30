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

"""Monolithic DeepSeek-V4.1 multimodal configuration reusing seed_omni sub-configs."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from transformers import PretrainedConfig

from ...configuration_base import VeOmniPretrainedConfig
from ...seed_omni.modules.deepseek_v41.llm.configuration import (
    DeepseekV41LlmConfig,
    shrink_layer_schedule,
)
from ...seed_omni.modules.deepseek_v41.ngram.configuration import DeepseekV41NgramConfig
from ...seed_omni.modules.deepseek_v41.vision.configuration import DeepseekV41VisionEncoderConfig


_TEXT_OVERRIDE_KEYS = frozenset(
    {
        "vocab_size",
        "hidden_size",
        "moe_intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "qk_rope_head_dim",
        "q_lora_rank",
        "o_lora_rank",
        "o_groups",
        "n_routed_experts",
        "n_shared_experts",
        "num_experts_per_tok",
        "n_group",
        "topk_group",
        "routed_scaling_factor",
        "first_k_dense_replace",
        "max_position_embeddings",
        "rms_norm_eps",
        "rope_theta",
        "compress_ratios",
        "kv_source_layer_ids",
        "index_source_layer_ids",
        "candidate_source_layer_id",
        "engram_layer_ids",
        "engram_num_embeddings",
        "engram_head_dim",
        "engram_num_heads",
        "engram_ngram_orders",
        "engram_kernel_size",
        "engram_pad_id",
        "num_nextn_predict_layers",
        "dspark_block_size",
        "dspark_target_layer_ids",
        "dsa_indexer_loss",
        "dsa_indexer_loss_coef",
        "dsa_indexer_uniform_coef",
        "hc_mult",
        "hc_sinkhorn_iters",
        "hc_eps",
        "index_n_heads",
        "index_head_dim",
        "index_topk",
        "index_candidate_block_size",
        "index_candidate_topk_blocks",
        "sliding_window",
        "aux_loss_alpha",
        "bias_update_speed",
        "moe_layer_overrides",
        "emit_draft_hiddens",
    }
)


def _as_dict(cfg: PretrainedConfig | dict[str, Any] | None) -> dict[str, Any]:
    if cfg is None:
        return {}
    if isinstance(cfg, PretrainedConfig):
        return cfg.to_dict()
    return deepcopy(dict(cfg))


class DeepseekV41Config(VeOmniPretrainedConfig):
    """Monolithic transformers-style config for DeepSeek-V4.1 multimodal checkpoints.

    Wraps :class:`DeepseekV41LlmConfig` and :class:`DeepseekV41VisionEncoderConfig`
    from ``veomni.models.seed_omni.modules.deepseek_v41`` so that the released
    ``DeepSeek-V4.1-Flash`` checkpoint can be loaded and trained as a single
    ``PreTrainedModel`` without duplicating any core architecture code.
    """

    model_type = "deepseek_v41"
    is_composition = True
    _supports_context_parallel = True
    sub_configs = {
        "text_config": DeepseekV41LlmConfig,
        "vision_config": DeepseekV41VisionEncoderConfig,
    }

    def __init__(
        self,
        text_config: dict[str, Any] | DeepseekV41LlmConfig | None = None,
        vision_config: dict[str, Any] | DeepseekV41VisionEncoderConfig | None = None,
        ngram_config: dict[str, Any] | DeepseekV41NgramConfig | None = None,
        quantization_config: dict[str, Any] | None = None,
        image_token_id: int = 129264,
        bos_token_id: int | None = 0,
        eos_token_id: int | None = 1,
        pad_token_id: int | None = 2,
        tie_word_embeddings: bool = False,
        enable_vision: bool = True,
        enable_engram: bool = False,
        freeze_engram: bool = True,
        engram_quantized: bool = True,
        freeze_vision: bool = False,
        freeze_aligner: bool = False,
        **kwargs: Any,
    ) -> None:
        text_dict = _as_dict(text_config)
        vision_dict = _as_dict(vision_config)
        ngram_dict = _as_dict(ngram_config) if ngram_config is not None else None

        # Pull any top-level text overrides (e.g. from verl model.override_config).
        override_num_layers = kwargs.pop("num_hidden_layers", None)
        explicit_text_overrides: dict[str, Any] = {}
        for key in list(kwargs.keys()):
            if key in _TEXT_OVERRIDE_KEYS:
                explicit_text_overrides[key] = kwargs.pop(key)

        # Pop model_type from sub-dicts so sub-config classes set their own model_type.
        text_dict.pop("model_type", None)
        vision_dict.pop("model_type", None)
        if ngram_dict is not None:
            ngram_dict.pop("model_type", None)

        # Capture the released Engram metadata before shrink_layer_schedule remaps
        # text_dict["engram_layer_ids"] onto the shrunk layer stack. Hash multipliers
        # and checkpoint table keys always use the released layer IDs (e.g. [1, 14]).
        released_engram_layer_ids = list(text_dict.get("engram_layer_ids") or [1, 14])
        released_engram_num_embeddings = text_dict.get("engram_num_embeddings")
        released_engram_max_ngram_size = text_dict.get("engram_max_ngram_size", 4)
        released_engram_n_heads = text_dict.get("engram_n_heads", 8)
        released_engram_head_dim = text_dict.get("engram_head_dim", 256)
        released_engram_vocab_size = text_dict.get("engram_vocab_size", 16000000)
        released_engram_compressed_vocab_size = text_dict.get("engram_compressed_vocab_size", 99092)
        released_engram_pad_token_id = text_dict.get(
            "engram_pad_token_id", pad_token_id if pad_token_id is not None else 2
        )

        # Optional layer shrinking (e.g. fast smoke tests with num_hidden_layers < 40)
        # using seed_omni's official CED schedule remapper.
        kept_layer_ids: list[int] | None = kwargs.pop("kept_layer_ids", None)
        base_num_layers = text_dict.get("num_hidden_layers")
        if override_num_layers is not None and override_num_layers != base_num_layers:
            if "compress_ratios" not in explicit_text_overrides:
                n_draft = int(
                    explicit_text_overrides.get(
                        "num_nextn_predict_layers", text_dict.get("num_nextn_predict_layers", 3)
                    )
                )
                schedule = shrink_layer_schedule(int(override_num_layers), n_draft=n_draft)
                kept_layer_ids = schedule.pop("kept_layer_ids")
                text_dict.update(schedule)
            else:
                text_dict["num_hidden_layers"] = int(override_num_layers)
        elif override_num_layers is not None:
            text_dict["num_hidden_layers"] = int(override_num_layers)

        text_dict.update(explicit_text_overrides)

        # Monolithic BF16/FP32 training shell: always clear static weight_quantization
        # on text_config so parameters allocate in BF16/FP32 and the release checkpoint's
        # FP8/FP4 tensors are dequantized on load by DeepseekV41LlmConverter.
        ckpt_text_quant = (
            deepcopy(quantization_config)
            if quantization_config is not None
            else deepcopy(text_dict.get("weight_quantization"))
        )
        text_dict["weight_quantization"] = None
        if not enable_engram:
            text_dict["engram_layer_ids"] = []
        text_dict.setdefault("dsa_indexer_loss", False)
        text_dict.setdefault("emit_draft_hiddens", False)

        # Ensure compress_ratios length matches num_hidden_layers + num_nextn_predict_layers
        # when callers construct tiny synthetic configs without explicit compress_ratios.
        if "compress_ratios" not in text_dict and "num_hidden_layers" in text_dict:
            n_layers = int(text_dict["num_hidden_layers"])
            n_draft = int(text_dict.get("num_nextn_predict_layers", 3))
            if n_layers != 40:
                text_dict["compress_ratios"] = [0] * (n_layers + n_draft)
                text_dict.setdefault("kv_source_layer_ids", [])
                text_dict.setdefault("index_source_layer_ids", [])
                if n_layers > 0:
                    text_dict.setdefault("candidate_source_layer_id", 0)
                text_dict.setdefault("dspark_target_layer_ids", [])

        self.text_config = DeepseekV41LlmConfig(**text_dict)
        if ckpt_text_quant is not None:
            self.text_config._checkpoint_weight_quantization = ckpt_text_quant

        vision_dict.setdefault("out_hidden_size", self.text_config.hidden_size)
        vision_dict["enable_vision"] = enable_vision
        vision_dict["freeze"] = freeze_vision
        vision_dict["freeze_aligner"] = freeze_aligner
        self.vision_config = DeepseekV41VisionEncoderConfig(**vision_dict)

        self.quantization_config = deepcopy(quantization_config) if quantization_config is not None else None
        self.image_token_id = int(image_token_id)
        self.enable_vision = bool(enable_vision)
        self.enable_engram = bool(enable_engram)
        self.freeze_engram = bool(freeze_engram)
        self.engram_quantized = bool(engram_quantized)
        self.freeze_vision = bool(freeze_vision)
        self.freeze_aligner = bool(freeze_aligner)

        if self.enable_engram and self.text_config.engram_layer_ids:
            if ngram_dict is not None:
                ngram_dict["freeze"] = self.freeze_engram
                if not self.engram_quantized:
                    ngram_dict["weight_quantization"] = None
                self.ngram_config = DeepseekV41NgramConfig(**ngram_dict)
            else:
                ngram_quant = (
                    deepcopy(self.quantization_config)
                    if (self.engram_quantized and self.quantization_config)
                    else None
                )
                self.ngram_config = DeepseekV41NgramConfig(
                    layer_ids=released_engram_layer_ids,
                    num_embeddings=list(released_engram_num_embeddings)
                    if released_engram_num_embeddings is not None
                    else None,
                    max_ngram_size=int(released_engram_max_ngram_size),
                    n_heads=int(released_engram_n_heads),
                    head_dim=int(released_engram_head_dim),
                    vocab_size=int(self.text_config.vocab_size),
                    hash_vocab_size=int(released_engram_vocab_size),
                    compressed_vocab_size=int(released_engram_compressed_vocab_size),
                    pad_token_id=int(released_engram_pad_token_id),
                    freeze=self.freeze_engram,
                    weight_quantization=ngram_quant,
                )
        else:
            self.ngram_config = None

        self.kept_layer_ids = (
            list(kept_layer_ids) if kept_layer_ids is not None else list(range(self.text_config.num_hidden_layers))
        )

        # Populate standard LLM fields on the root config so frameworks that inspect
        # hf_config directly (verl HFModelConfig, FlopsCounter, etc.) find them.
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @property
    def vocab_size(self) -> int:
        return self.text_config.vocab_size

    @vocab_size.setter
    def vocab_size(self, value: int) -> None:
        self.text_config.vocab_size = value

    @property
    def hidden_size(self) -> int:
        return self.text_config.hidden_size

    @hidden_size.setter
    def hidden_size(self, value: int) -> None:
        self.text_config.hidden_size = value

    @property
    def intermediate_size(self) -> int:
        return self.text_config.moe_intermediate_size

    @property
    def moe_intermediate_size(self) -> int:
        return self.text_config.moe_intermediate_size

    @moe_intermediate_size.setter
    def moe_intermediate_size(self, value: int) -> None:
        self.text_config.moe_intermediate_size = value

    @property
    def num_hidden_layers(self) -> int:
        return self.text_config.num_hidden_layers

    @num_hidden_layers.setter
    def num_hidden_layers(self, value: int) -> None:
        value = int(value)
        if value == self.text_config.num_hidden_layers:
            return
        if value < 40 and self.text_config.num_hidden_layers == 40:
            n_draft = int(getattr(self.text_config, "num_nextn_predict_layers", 3))
            schedule = shrink_layer_schedule(value, n_draft=n_draft)
            self.kept_layer_ids = schedule.pop("kept_layer_ids")
            if not self.enable_engram:
                schedule["engram_layer_ids"] = []
            for k, v in schedule.items():
                setattr(self.text_config, k, v)
        else:
            self.text_config.num_hidden_layers = value
            self.kept_layer_ids = list(range(value))

    @property
    def num_attention_heads(self) -> int:
        return self.text_config.num_attention_heads

    @num_attention_heads.setter
    def num_attention_heads(self, value: int) -> None:
        self.text_config.num_attention_heads = value

    @property
    def num_key_value_heads(self) -> int:
        return self.text_config.num_key_value_heads

    @num_key_value_heads.setter
    def num_key_value_heads(self, value: int) -> None:
        self.text_config.num_key_value_heads = value

    @property
    def head_dim(self) -> int:
        return self.text_config.head_dim

    @head_dim.setter
    def head_dim(self, value: int) -> None:
        self.text_config.head_dim = value

    @property
    def max_position_embeddings(self) -> int:
        return self.text_config.max_position_embeddings

    @max_position_embeddings.setter
    def max_position_embeddings(self, value: int) -> None:
        self.text_config.max_position_embeddings = value

    @property
    def n_routed_experts(self) -> int:
        return self.text_config.n_routed_experts

    @n_routed_experts.setter
    def n_routed_experts(self, value: int) -> None:
        self.text_config.n_routed_experts = value

    @property
    def num_experts_per_tok(self) -> int:
        return self.text_config.num_experts_per_tok

    @num_experts_per_tok.setter
    def num_experts_per_tok(self, value: int) -> None:
        self.text_config.num_experts_per_tok = value

    @property
    def rms_norm_eps(self) -> float:
        return self.text_config.rms_norm_eps

    @rms_norm_eps.setter
    def rms_norm_eps(self, value: float) -> None:
        self.text_config.rms_norm_eps = value

    @property
    def rope_theta(self) -> float:
        return self.text_config.rope_theta

    @rope_theta.setter
    def rope_theta(self, value: float) -> None:
        self.text_config.rope_theta = value

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any], **kwargs: Any):
        merged = dict(config_dict)
        for key in (
            "num_hidden_layers",
            "enable_vision",
            "enable_engram",
            "freeze_engram",
            "engram_quantized",
            "freeze_vision",
            "freeze_aligner",
            "kept_layer_ids",
        ):
            if key in kwargs:
                merged[key] = kwargs.pop(key)
        return super().from_dict(merged, **kwargs)

    def validate_build_prerequisites(self) -> None:
        self.text_config.validate_build_prerequisites()


__all__ = ["DeepseekV41Config"]
