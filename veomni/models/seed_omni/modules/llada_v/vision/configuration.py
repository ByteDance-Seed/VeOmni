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

"""Config for the LLaDA-V SigLIP tower as its own SeedOmni module.

This is the ``vision_config`` half of the family's upstream config, plus the two
projector settings the tower cannot answer on its own: the width it projects to
(``hidden_size`` of the backbone) and which hidden state to read
(``mm_vision_select_layer``). They stay here rather than on the backbone module
because the projection happens *before* the rows leave this node.
"""

from __future__ import annotations

from typing import Any

from ...module_configuration_base import OmniModuleConfig


class LladaVVisionConfig(OmniModuleConfig):
    """Omni-module config for the LLaDA-V vision tower (SigLIP + projector)."""

    model_type = "llada_v_vision"

    def __init__(
        self,
        vision_config: Any = None,
        mm_hidden_size: int | None = None,
        hidden_size: int | None = None,
        mm_vision_select_layer: int = -1,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        # Kept as the dict the upstream config carries; the modeling class turns it
        # into a `SiglipVisionConfig` exactly the way the vendored tower does, so the
        # two cannot drift on a field this wrapper does not name.
        self.vision_config = vision_config
        self.mm_hidden_size = mm_hidden_size
        self.hidden_size = hidden_size
        self.mm_vision_select_layer = mm_vision_select_layer

    def update(self, config_dict: dict[str, Any]) -> None:
        incoming = dict(config_dict)
        vision_override = incoming.get("vision_config")
        if isinstance(vision_override, dict):
            current = self.vision_config
            if isinstance(current, dict):
                incoming["vision_config"] = {**current, **vision_override}
            elif current is not None and hasattr(current, "update"):
                current.update(vision_override)
                incoming.pop("vision_config")
        super().update(incoming)


__all__ = ["LladaVVisionConfig"]
