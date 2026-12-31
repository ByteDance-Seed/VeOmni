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

"""Registered kernel families.

Importing this package registers every family on ``OP_REGISTRY``.
Callers resolve rows through ``veomni.ops``, not this package.
"""

from . import async_ulysses as _async_ulysses  # noqa: F401
from . import attention as _attention  # noqa: F401
from . import compressor as _compressor  # noqa: F401
from . import dllm_hole_attention as _dllm_hole_attention  # noqa: F401
from . import dsa as _dsa  # noqa: F401
from . import engram as _engram  # noqa: F401
from . import gated_delta_rule as _gated_delta_rule  # noqa: F401
from . import gated_mlp as _gated_mlp  # noqa: F401
from . import kda as _kda  # noqa: F401
from . import kv_round as _kv_round  # noqa: F401
from . import layer_norm as _layer_norm  # noqa: F401
from . import linear as _linear  # noqa: F401
from . import loss as _loss  # noqa: F401
from . import mhc as _mhc  # noqa: F401
from . import minimax_sparse_attention as _minimax_sparse_attention  # noqa: F401
from . import moe_experts as _moe_experts  # noqa: F401
from . import moe_experts_lora as _moe_experts_lora  # noqa: F401
from . import moe_router as _moe_router  # noqa: F401
from . import qhc as _qhc  # noqa: F401
from . import qhc_inject as _qhc_inject  # noqa: F401
from . import qsa_attention as _qsa_attention  # noqa: F401
from . import qsa_indexer as _qsa_indexer  # noqa: F401
from . import rms_norm as _rms_norm  # noqa: F401
from . import rope as _rope  # noqa: F401
from . import situ_and_mul as _situ_and_mul  # noqa: F401
from . import wide_varlen_attention as _wide_varlen_attention  # noqa: F401
