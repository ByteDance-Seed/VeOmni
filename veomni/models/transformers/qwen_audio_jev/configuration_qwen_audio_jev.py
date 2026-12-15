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

"""Configuration for the Qwen-Audio-3.1-Jev-Tiny audio decision model."""

from __future__ import annotations

from typing import Any

from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from veomni.models.configuration_base import VeOmniPretrainedConfig, as_veomni_config


TINY_TEXT_CONFIG = {
    "vocab_size": 248320,
    "hidden_size": 1024,
    "intermediate_size": 3584,
    "num_hidden_layers": 24,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 262144,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 16,
    "full_attention_interval": 4,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000000.0,
        "partial_rotary_factor": 0.25,
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
    },
}

# The released "base" audio encoder fields are the shared defaults; the tiny
# variant overrides the encoder stack with Qwen3 blocks.
TINY_AUDIO_CONFIG = {
    "input_size": 128,
    "encoder_dim": 1536,
    "conv_dim": 1280,
    "attention_heads": 16,
    "kv_heads": 8,
    "head_dim": 128,
    "num_blocks": 5,
    "intermediate_size": 4608,
    "block_causal_size": 4,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "adaptor_downsample_rate": 4,
    "adaptor_ffn_dim": 2048,
    "adaptor_num_layers": 0,
    "window_size": 6000,
}


class QwenAudioJevConfig(VeOmniPretrainedConfig):
    """Config of the audio encoder, Qwen3.5 text backbone and decision heads.

    Only the ``tiny`` variant (``Qwen-Audio-3.1-Jev-Tiny``) is supported. The
    checkpoint stores ``text_config`` as a nested config; ``audio_config`` stays
    a plain dict so it round-trips unchanged into the upstream checkpoint layout.
    """

    model_type = "qwen_audio_jev"
    sub_configs = {"text_config": Qwen3_5TextConfig}

    def __init__(
        self,
        text_config: dict[str, Any] | Qwen3_5TextConfig | None = None,
        audio_config: dict[str, Any] | None = None,
        max_choice_options: int = 64,
        max_score_levels: int = 10,
        variant: str = "tiny",
        **kwargs: Any,
    ):
        kwargs.pop("tie_word_embeddings", None)
        if variant != "tiny":
            raise NotImplementedError(
                f"qwen_audio_jev only supports the tiny variant, got {variant!r}. "
                "The base variant uses a Qwen3.5-MoE backbone and audio encoder that are not ported yet."
            )
        self.variant = variant
        if isinstance(text_config, Qwen3_5TextConfig):
            self.text_config = text_config
        else:
            self.text_config = Qwen3_5TextConfig(**(TINY_TEXT_CONFIG if text_config is None else text_config))
        self.text_config.use_cache = False
        self.audio_config = {**TINY_AUDIO_CONFIG, **(audio_config or {})}
        self.max_choice_options = max_choice_options
        self.max_score_levels = max_score_levels
        self.hidden_size = self.text_config.hidden_size
        if not 2 <= max_choice_options <= 64 or not 2 <= max_score_levels <= 10:
            raise ValueError("Unsupported Jev decision-head dimensions")
        self.validate_audio_config()
        super().__init__(tie_word_embeddings=False, **kwargs)

    def validate_audio_config(self) -> None:
        audio = self.audio_config
        if audio["adaptor_num_layers"] != 0:
            raise NotImplementedError(
                "qwen_audio_jev only supports the tiny audio adaptor (adaptor_num_layers == 0), "
                f"got {audio['adaptor_num_layers']}."
            )
        if audio["adaptor_downsample_rate"] < 1 or audio["window_size"] < 1:
            raise ValueError("adaptor_downsample_rate and window_size must be positive.")
        frames_per_token = 4 * audio["adaptor_downsample_rate"]
        if audio["window_size"] % frames_per_token != 0:
            raise ValueError(
                f"window_size must be divisible by 4 * adaptor_downsample_rate ({frames_per_token}), "
                f"got {audio['window_size']}."
            )

    def build_audio_encoder_config(self, attn_implementation: str | None = None) -> Qwen3Config:
        """Build the Qwen3 block config shared by the audio encoder layers.

        The audio encoder attention uses a block-causal mask, which neither
        varlen flash attention nor its kernels accept, so it runs through the
        portable ``sdpa``/``eager`` attention ops by default.
        """
        audio = self.audio_config
        config = Qwen3Config(
            hidden_size=audio["encoder_dim"],
            intermediate_size=audio["intermediate_size"],
            num_hidden_layers=audio["num_blocks"],
            num_attention_heads=audio["attention_heads"],
            num_key_value_heads=audio["kv_heads"],
            head_dim=audio["head_dim"],
            rms_norm_eps=audio["rms_norm_eps"],
            hidden_act="silu",
            attention_bias=False,
            attention_dropout=0.0,
            max_position_embeddings=audio["window_size"],
            rope_parameters={"rope_type": "default", "rope_theta": audio["rope_theta"]},
            use_cache=False,
            tie_word_embeddings=False,
        )
        as_veomni_config(config, validate=False)
        config._apply_ops_overrides(ops_implementation=self.ops_config, _validate=False)
        if attn_implementation is None:
            selected = config.ops_config.attn_implementation
            attn_implementation = selected if selected in ("eager", "sdpa", "veomni_eager", "veomni_sdpa") else "sdpa"
        config._attn_implementation = attn_implementation
        return config

    def validate_build_prerequisites(self) -> None:
        from veomni.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized

        if not is_parallel_state_initialized():
            return
        parallel_state = get_parallel_state()
        if parallel_state.sp_enabled or parallel_state.ulysses_enabled or parallel_state.cp_enabled:
            raise NotImplementedError(
                "qwen_audio_jev does not support sequence or context parallelism yet: packed audio "
                "placeholder spans and audio features are not sharded across SP ranks. Keep "
                "ulysses_size=1 and cp_size=1."
            )
