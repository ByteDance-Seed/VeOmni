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

"""Config for :class:`LladaVTextEncoder`."""

from __future__ import annotations

from typing import Any

from ...llada.text_encoder.configuration import LladaTextEncoderConfig


class LladaVTextEncoderConfig(LladaTextEncoderConfig):
    """Vocabulary + masked-diffusion head config for LLaDA-V.

    Extends :class:`LladaTextEncoderConfig` with ``image_seq_len`` so the CPU
    preprocessor can read the per-image token slot count from this module's
    ``config.json`` without touching ``llada_v_vision``.
    """

    model_type = "llada_v_text_encoder"

    def __init__(
        self,
        *,
        image_seq_len: int = 756,
        **kwargs: Any,
    ):
        self.image_seq_len = int(image_seq_len)
        super().__init__(**kwargs)


__all__ = ["LladaVTextEncoderConfig"]
