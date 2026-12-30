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

"""Public model construction, registration, and checkpoint interfaces.

Use ``build_config`` to load a configuration and ``build_foundation_model``
to construct a model with explicit ops selection and initialization/weight
loading settings. ``get_model_class`` exposes architecture resolution for
callers that need the class itself. Importing this package registers the
supported Transformers families and, when available, Diffusers families.

Model implementations consume instance-local ``VeomniOp`` handles. This
package also exports tokenizer/processor builders and checkpoint weight I/O.
"""

from ..utils.import_utils import is_diffusers_available
from . import transformers
from .auto import (
    build_config,
    build_foundation_model,
    build_processor,
    build_tokenizer,
    check_context_parallel_supported,
    check_model_build_prerequisites,
)
from .checkpoint import ModelCheckpointManager
from .checkpoint.weights import (
    init_empty_weights,
    load_model_weights,
    load_model_weights_ep_sharded,
    rank0_load_and_broadcast_weights,
    save_model_assets,
    save_model_weights,
)
from .configuration_base import VeOmniPretrainedConfig, as_veomni_config, get_veomni_config_class
from .registry import (
    MODEL_CONFIG_REGISTRY,
    MODEL_PROCESSOR_REGISTRY,
    MODELING_REGISTRY,
    get_model_class,
)


__all__ = [
    "MODEL_CONFIG_REGISTRY",
    "MODEL_PROCESSOR_REGISTRY",
    "MODELING_REGISTRY",
    "ModelCheckpointManager",
    "VeOmniPretrainedConfig",
    "as_veomni_config",
    "get_veomni_config_class",
    "build_config",
    "build_foundation_model",
    "build_processor",
    "build_tokenizer",
    "check_context_parallel_supported",
    "check_model_build_prerequisites",
    "get_model_class",
    "init_empty_weights",
    "load_model_weights",
    "load_model_weights_ep_sharded",
    "rank0_load_and_broadcast_weights",
    "save_model_assets",
    "save_model_weights",
    "transformers",
]

if is_diffusers_available():
    try:
        from . import diffusers
    except ModuleNotFoundError as exc:
        root = (exc.name or "").split(".", 1)[0]
        if not root or root in {"veomni", "torch", "transformers", "safetensors", "accelerate", "numpy"}:
            raise
    else:
        __all__.append("diffusers")
