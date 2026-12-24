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

"""Config for :class:`Qwen4PLEModule` (separated PLE n-gram embedding tables)."""

from __future__ import annotations

from typing import Any, List, Optional

from ...module_configuration_base import OmniModuleConfig


class Qwen4PLEConfig(OmniModuleConfig):
    """SeedOmni config for the Qwen4 Per-Layer Embedding (PLE) n-gram lookup tables."""

    model_type = "qwen4_ple"

    def __init__(
        self,
        vocab_size: int = 248320,
        hidden_size: int = 2048,
        ple_embed_dim: int = 2048,
        ple_layer_ids: Optional[List[int]] = None,
        ngram_size: int = 3,
        heads_per_ngram: int = 8,
        ngram_vocab_size_base: int = 10000000,
        make_ngram_vocab_size_divisible_by: int = 512,
        split_ngram_parts: int = 128,
        seed: int = 1234,
        eos_token_id: int = 248044,
        image_token_id: int = 248056,
        video_token_id: int = 248057,
        freeze: bool = False,
        frozen_dtype: Optional[str] = None,
        **kwargs: Any,
    ):
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.ple_embed_dim = int(ple_embed_dim)
        self.ple_layer_ids = sorted({int(idx) for idx in ple_layer_ids}) if ple_layer_ids is not None else [2]
        self.ngram_size = int(ngram_size)
        self.heads_per_ngram = int(heads_per_ngram)
        self.ngram_vocab_size_base = int(ngram_vocab_size_base)
        self.make_ngram_vocab_size_divisible_by = int(make_ngram_vocab_size_divisible_by)
        self.split_ngram_parts = int(split_ngram_parts)
        self.seed = int(seed)
        self.eos_token_id = eos_token_id
        self.image_token_id = int(image_token_id)
        self.video_token_id = int(video_token_id)
        self.freeze = bool(freeze)
        if frozen_dtype is not None and (not self.freeze or frozen_dtype not in ("float32", "bfloat16")):
            raise ValueError("Qwen4PLEConfig.frozen_dtype requires freeze=True and must be 'float32' or 'bfloat16'.")
        self.frozen_dtype = frozen_dtype
        super().__init__(**kwargs)

    @property
    def zero_indexed_ple_layer_ids(self) -> List[int]:
        """Convert 1-indexed HF ``ple_layer_ids`` (e.g. ``[2]``) to 0-indexed layer indices (``[1]``)."""
        return [int(idx) - 1 for idx in self.ple_layer_ids]
