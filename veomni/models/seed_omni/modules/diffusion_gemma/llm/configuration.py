# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright 2026 the HuggingFace Team. All rights reserved.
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

"""Config for :class:`DiffusionGemmaLlm` and its nested :class:`DiffusionGemmaConfig`."""

from __future__ import annotations

from typing import Any, Literal

from huggingface_hub.dataclasses import strict
from transformers.configuration_utils import PreTrainedConfig
from transformers.models.auto import CONFIG_MAPPING, AutoConfig
from transformers.utils import logging

from .....configuration_base import VeOmniPretrainedConfig
from ...module_configuration_base import OmniModuleConfig


logger = logging.get_logger(__name__)


@strict
class DiffusionGemmaTextConfig(VeOmniPretrainedConfig, PreTrainedConfig):
    """Text backbone configuration for DiffusionGemma (Gemma 4 MoE + VeOmni kernel flags)."""

    model_type = "diffusion_gemma_text"
    keys_to_ignore_at_inference = ["past_key_values"]
    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.q_norm": "replicated_with_grad_allreduce",
        "layers.*.self_attn.k_norm": "replicated_with_grad_allreduce",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
        "layers.*.experts.gate_up_proj": "packed_colwise",
        "layers.*.experts.down_proj": "rowwise",
        "layers.*.experts": "moe_tp_experts",
    }
    base_model_ep_plan = {
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
        "layers.*.router": "ep_router",
        "layers.*.experts.gate_up_proj": "grouped_gemm",
        "layers.*.experts.down_proj": "grouped_gemm",
        "layers.*.experts": "moe_tp_experts",
    }
    base_model_pp_plan = {
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    vocab_size: int = 262_144
    hidden_size: int = 2304
    intermediate_size: int = 9216
    num_hidden_layers: int = 30
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    head_dim: int = 256
    hidden_activation: str = "gelu_pytorch_tanh"
    max_position_embeddings: int = 131_072
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    pad_token_id: int | None = 0
    eos_token_id: int | list[int] | None = 1
    bos_token_id: int | None = 2
    tie_word_embeddings: bool = True
    rope_parameters: dict | None = None
    attention_bias: bool = False
    attention_dropout: int | float | None = 0.0
    sliding_window: int = 512
    layer_types: list[str] | None = None
    final_logit_softcapping = 30.0
    use_bidirectional_attention: Literal["all", "vision"] | None = None
    num_global_key_value_heads: int | None = None
    global_head_dim: int = 512
    attn_dg_prefix: bool = False
    num_experts: int | None = None
    top_k_experts: int | None = None
    moe_intermediate_size: int | None = None

    def __post_init__(self, **kwargs):
        self._raw_sliding_window = self.sliding_window
        self._base_is_causal = getattr(self, "is_causal", True)
        if self.use_bidirectional_attention == "all":
            self.is_causal = False
            self.sliding_window = (self.sliding_window // 2) + 1

        if self.layer_types is None:
            sliding_window_pattern = 6
            self.layer_types = [
                "sliding_attention" if bool((i + 1) % sliding_window_pattern) else "full_attention"
                for i in range(self.num_hidden_layers)
            ]

        if self.layer_types and (last_layer_type := self.layer_types[-1]) != "full_attention":
            logger.warning(
                f"Last layer must use `full_attention`, but got `{last_layer_type}`. Forcing last layer to `full_attention`."
            )
            self.layer_types[-1] = "full_attention"

        default_rope_params: dict[Literal["full_attention", "sliding_attention"] : dict[str, Any]] = {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
            "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1_000_000.0},
        }
        if self.rope_parameters is None:
            self.rope_parameters = default_rope_params

        super().__post_init__(**kwargs)

    def convert_rope_params_to_dict(self, **kwargs):
        return kwargs

    def to_dict(self) -> dict[str, Any]:
        output = super().to_dict()
        raw = output.pop("_raw_sliding_window", None)
        output.pop("_base_is_causal", None)
        if self.use_bidirectional_attention == "all" and raw is not None and self.sliding_window == (raw // 2) + 1:
            output["sliding_window"] = raw
        return output

    def update(self, config_dict: dict[str, Any]) -> None:
        incoming = dict(config_dict)
        if "is_causal" in incoming:
            self._base_is_causal = incoming["is_causal"]
        if "sliding_window" in incoming or "use_bidirectional_attention" in incoming:
            raw = incoming.get("sliding_window", getattr(self, "_raw_sliding_window", self.sliding_window))
            super().update(incoming)
            self._raw_sliding_window = raw
            if self.use_bidirectional_attention == "all":
                self.is_causal = False
                self.sliding_window = (raw // 2) + 1
            else:
                self.is_causal = getattr(self, "_base_is_causal", True)
                self.sliding_window = raw
        else:
            super().update(incoming)

    @property
    def _attn_implementation(self) -> str | None:
        selected = self.ops_implementation.get("attn_implementation")
        if selected is not None:
            return selected
        return "sdpa"

    @_attn_implementation.setter
    def _attn_implementation(self, value: str | dict[str, Any] | None) -> None:
        VeOmniPretrainedConfig._attn_implementation.fset(self, value)


@strict
class DiffusionGemmaConfig(VeOmniPretrainedConfig, PreTrainedConfig):
    """Top-level HuggingFace configuration for DiffusionGemma block-diffusion models."""

    model_type = "diffusion_gemma"
    sub_configs = {
        "text_config": DiffusionGemmaTextConfig,
        "vision_config": AutoConfig,
    }

    text_config: DiffusionGemmaTextConfig | dict[str, Any] | None = None
    vision_config: PreTrainedConfig | dict[str, Any] | None = None
    boi_token_id: int | None = 255_999
    eoi_token_id: int | None = 258_882
    image_token_id: int | None = 258_880
    initializer_range: float | None = 0.02
    tie_word_embeddings: bool = True
    canvas_length: int | None = 256
    max_canvases: int = 8
    canvas_start: int = 0
    self_conditioning_prob: float = 0.5
    training_noise_eps: float = 1e-3
    freeze_router: bool = False
    encoder_ar_loss: bool = True
    mask_prompt_ar_loss: bool = False
    mask_other_tail_eos: bool = True
    compute_all_canvas_df_loss: bool = False
    canvas_batching: Literal["flat_batch", "flat_seq", "flat_seq_pack"] = "flat_seq"

    def __post_init__(self, **kwargs):
        if self.text_config is None:
            self.text_config = DiffusionGemmaTextConfig()
            logger.info("text_config is None. Using default DiffusionGemmaTextConfig.")
        elif isinstance(self.text_config, dict):
            self.text_config = DiffusionGemmaTextConfig(**self.text_config)

        if self.vision_config is None:
            logger.info("vision_config is None. DiffusionGemma vision tower will not be initialized.")
        if isinstance(self.vision_config, dict):
            self.vision_config["model_type"] = self.vision_config.get("model_type", "gemma4_vision")
            self.vision_config = CONFIG_MAPPING[self.vision_config["model_type"]](**self.vision_config)

        super().__post_init__(**kwargs)

    def _validate_build_prerequisites(self) -> None:
        if self.text_config is not None:
            self.text_config.validate_build_prerequisites()

    validate_build_prerequisites = _validate_build_prerequisites

    @property
    def _attn_implementation(self) -> str | None:
        selected = self.ops_implementation.get("attn_implementation")
        if selected is not None:
            return selected
        return "sdpa"

    @_attn_implementation.setter
    def _attn_implementation(self, value: str | dict[str, Any] | None) -> None:
        VeOmniPretrainedConfig._attn_implementation.fset(self, value)


DiffusionGemmaTextConfig.__class_validators__ = [
    v for v in DiffusionGemmaTextConfig.__class_validators__ if v.__name__ != "_validate_build_prerequisites"
]
DiffusionGemmaConfig.__class_validators__ = [
    v for v in DiffusionGemmaConfig.__class_validators__ if v.__name__ != "_validate_build_prerequisites"
]


_FORWARDED_BACKBONE_KEYS = (
    "canvas_length",
    "canvas_batching",
    "self_conditioning_prob",
    "encoder_ar_loss",
    "mask_prompt_ar_loss",
    "mask_other_tail_eos",
    "freeze_router",
    "tie_word_embeddings",
)


class DiffusionGemmaLlmConfig(OmniModuleConfig):
    """Top-level config for the shared encoder/decoder DiffusionGemma transformer backbone."""

    model_type = "diffusion_gemma_llm"
    sub_configs = {"backbone_config": DiffusionGemmaConfig}

    def __init__(
        self,
        backbone_config: dict[str, Any] | DiffusionGemmaConfig | None = None,
        freeze: bool = False,
        **kwargs: Any,
    ):
        forwarded: dict[str, Any] = {}
        for key in _FORWARDED_BACKBONE_KEYS:
            if key in kwargs:
                forwarded[key] = kwargs.pop(key)

        if isinstance(backbone_config, DiffusionGemmaConfig):
            cfg_dict = backbone_config.to_dict()
        else:
            cfg_dict = dict(backbone_config or {})

        cfg_dict["vision_config"] = None
        cfg_dict.update(forwarded)
        self.backbone_config = DiffusionGemmaConfig(**cfg_dict)
        self.freeze = bool(freeze)
        self.tie_word_embeddings = bool(self.backbone_config.tie_word_embeddings)
        self.canvas_length = int(self.backbone_config.canvas_length)
        self.canvas_batching = self.backbone_config.canvas_batching
        super().__init__(tie_word_embeddings=self.tie_word_embeddings, **kwargs)

    def _sync_backbone_config(self) -> None:
        """Propagate top-level forwarded overrides into ``self.backbone_config``."""
        if isinstance(self.backbone_config, dict):
            cfg_dict = dict(self.backbone_config)
            cfg_dict["vision_config"] = None
            self.backbone_config = DiffusionGemmaConfig(**cfg_dict)
        for key in _FORWARDED_BACKBONE_KEYS:
            if key in self.__dict__:
                setattr(self.backbone_config, key, self.__dict__[key])
        self.tie_word_embeddings = bool(self.backbone_config.tie_word_embeddings)
        self.canvas_length = int(self.backbone_config.canvas_length)
        self.canvas_batching = self.backbone_config.canvas_batching

    def _refresh_mirrors_from_backbone(self) -> None:
        """Refresh top-level forwarded mirrors from ``self.backbone_config``."""
        for key in _FORWARDED_BACKBONE_KEYS:
            if hasattr(self.backbone_config, key):
                setattr(self, key, getattr(self.backbone_config, key))
        self.tie_word_embeddings = bool(self.backbone_config.tie_word_embeddings)
        self.canvas_length = int(self.backbone_config.canvas_length)
        self.canvas_batching = self.backbone_config.canvas_batching

    def update(self, config_dict: dict[str, Any]) -> None:
        incoming = dict(config_dict)
        nested = incoming.pop("backbone_config", None)
        if isinstance(nested, dict):
            self._sync_backbone_config()
            for key, value in nested.items():
                if key == "text_config" and isinstance(value, dict) and hasattr(self.backbone_config, "text_config"):
                    self.backbone_config.text_config.update(value)
                elif key != "vision_config":
                    setattr(self.backbone_config, key, value)
            self._refresh_mirrors_from_backbone()
        elif isinstance(nested, DiffusionGemmaConfig):
            self.backbone_config = nested
            self.backbone_config.vision_config = None
            self._refresh_mirrors_from_backbone()
        super().update(incoming)
        self._sync_backbone_config()


__all__ = ["DiffusionGemmaConfig", "DiffusionGemmaLlmConfig", "DiffusionGemmaTextConfig"]
