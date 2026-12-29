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

"""Config for :class:`DiffusionGemmaTextEncoder`."""

from __future__ import annotations

from typing import Any

from ...module_configuration_base import OmniModuleConfig


class DiffusionGemmaTextEncoderConfig(OmniModuleConfig):
    """Vocabulary + chunked soft-embedding + dual-path Eq. 13 loss config for DiffusionGemma."""

    model_type = "diffusion_gemma_text_encoder"

    def __init__(
        self,
        *,
        vocab_size: int = 262144,
        hidden_size: int = 3840,
        pad_token_id: int = 0,
        eos_token_id: int | list[int] = 1,
        image_token_id: int = 258880,
        tie_word_embeddings: bool = True,
        final_logit_softcapping: float = 30.0,
        canvas_length: int = 256,
        max_canvases: int = 8,
        canvas_start: int = 0,
        canvas_batching: str = "flat_seq",
        compute_all_canvas_df_loss: bool = False,
        self_conditioning_prob: float = 0.0,
        encoder_ar_loss: bool = True,
        mask_prompt_ar_loss: bool = False,
        mask_other_tail_eos: bool = False,
        noise_eps: float = 1e-3,
        corruption_seed: int = 0,
        freeze: bool = False,
        **kwargs: Any,
    ):
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.pad_token_id = int(pad_token_id) if pad_token_id is not None else 0
        self.eos_token_id = eos_token_id
        self.image_token_id = int(image_token_id)
        self.tie_word_embeddings = bool(tie_word_embeddings)
        self.final_logit_softcapping = float(final_logit_softcapping) if final_logit_softcapping is not None else None
        self.canvas_length = int(canvas_length)
        self.max_canvases = int(max_canvases)
        self.canvas_start = int(canvas_start)
        self.canvas_batching = str(canvas_batching)
        self.compute_all_canvas_df_loss = bool(compute_all_canvas_df_loss)
        self.self_conditioning_prob = float(self_conditioning_prob)
        self.encoder_ar_loss = bool(encoder_ar_loss)
        self.mask_prompt_ar_loss = bool(mask_prompt_ar_loss)
        self.mask_other_tail_eos = bool(mask_other_tail_eos)
        self.noise_eps = float(noise_eps)
        self.corruption_seed = int(corruption_seed)
        self.freeze = bool(freeze)
        super().__init__(
            pad_token_id=self.pad_token_id,
            eos_token_id=self.eos_token_id,
            tie_word_embeddings=self.tie_word_embeddings,
            **kwargs,
        )


__all__ = ["DiffusionGemmaTextEncoderConfig"]
