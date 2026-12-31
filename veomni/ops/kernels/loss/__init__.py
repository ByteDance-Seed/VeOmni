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

"""Loss kernels.

``load_balancing_loss`` has ``standard`` eager / triton rows. Callers
``torch.cat`` the per-layer tuple to ``[N, num_experts]``. An empty
``attention_mask`` means every token counts.

``cross_entropy_loss`` ``standard`` is token-level CE. Empty ``weight`` means
the first tensor is already logits; that path is eager-only.
``liger_kernel`` and ``chunk_loss`` require a projection weight. ``chunk_loss``
accepts an optional ``softcapping`` applied per chunk in the LM-head output
dtype before the fp32 CE cast. Label shift and SP reduction stay in the caller.

``cross_entropy_loss`` ``weighted`` is per-token weighted CE (no label shift,
optional logit softcapping), with ``eager`` (logits or fused linear+CE) and
``chunk_loss`` (chunked fused linear+CE) rows.

``token_logprobs`` ``standard`` computes per-token ``log p(y_t)`` from
already-projected logits and target labels, with device-separated rows for
PyTorch ``eager``, GPU ``flash_attn`` Triton cross-entropy, and Ascend NPU
``torch_npu`` cross-entropy. The chunked fused-linear RL log-probs and
top-k distillation autograd Functions live in ``token_logprobs/chunked.py``.
"""

from ...platform import GpuKernelRequirement, MluKernelRequirement, NpuKernelRequirement
from ...registry import register_op
from .cross_entropy_loss.standard import cce as ce_cce
from .cross_entropy_loss.standard import chunk_loss as ce_chunk
from .cross_entropy_loss.standard import eager as ce_eager
from .cross_entropy_loss.standard import liger_kernel as ce_liger
from .cross_entropy_loss.weighted import chunk_loss as ce_weighted_chunk
from .cross_entropy_loss.weighted import eager as ce_weighted_eager
from .load_balancing_loss.standard import eager as lb_eager
from .load_balancing_loss.standard import triton as lb_triton
from .token_logprobs.standard import eager as tlp_eager
from .token_logprobs.standard import flash_attn as tlp_flash_attn
from .token_logprobs.standard import torch_npu as tlp_torch_npu


_GPU = GpuKernelRequirement()
_MLU = MluKernelRequirement()
_NPU = NpuKernelRequirement()


register_op(
    "load_balancing_loss",
    "standard",
    "eager",
    lb_eager.forward,
    lb_eager.backward,
    description="PyTorch token-level MoE load-balancing loss",
)

register_op(
    "load_balancing_loss",
    "standard",
    "triton",
    lb_triton.forward,
    lb_triton.backward,
    description="Triton token-level MoE load-balancing loss",
    requirement=_GPU,
    requires=("triton",),
    default=True,
)

register_op(
    "cross_entropy_loss",
    "standard",
    "eager",
    ce_eager.forward,
    ce_eager.backward,
    description="PyTorch token-level cross-entropy loss",
)

register_op(
    "cross_entropy_loss",
    "standard",
    "liger_kernel",
    ce_liger.forward,
    ce_liger.backward,
    description="Liger Kernel token-level cross-entropy loss",
    requirement=_GPU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "cross_entropy_loss",
    "standard",
    "liger_kernel",
    ce_liger.forward,
    ce_liger.backward,
    description="Liger Kernel token-level cross-entropy loss",
    requirement=_MLU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "cross_entropy_loss",
    "standard",
    "chunk_loss",
    ce_chunk.forward,
    ce_chunk.backward,
    description="Chunked token-level cross-entropy loss",
)

register_op(
    "cross_entropy_loss",
    "standard",
    "chunk_loss",
    ce_chunk.forward,
    ce_chunk.backward,
    description="Chunked token-level cross-entropy loss",
    requirement=_NPU,
    default=True,
)

register_op(
    "cross_entropy_loss",
    "standard",
    "cce",
    ce_cce.forward,
    ce_cce.backward,
    description="Ascend BF16 vocabulary-tiled linear cross entropy for supervised tokens",
    requirement=_NPU,
    requires=("triton",),
)

register_op(
    "cross_entropy_loss",
    "weighted",
    "eager",
    ce_weighted_eager.forward,
    ce_weighted_eager.backward,
    description="PyTorch per-token weighted cross-entropy loss",
)

register_op(
    "cross_entropy_loss",
    "weighted",
    "chunk_loss",
    ce_weighted_chunk.forward,
    ce_weighted_chunk.backward,
    description="Chunked per-token weighted cross-entropy loss",
)

register_op(
    "token_logprobs",
    "standard",
    "eager",
    wrapper=tlp_eager.wrapper,
    description="PyTorch token-level log-probabilities from logits",
)

register_op(
    "token_logprobs",
    "standard",
    "flash_attn",
    wrapper=tlp_flash_attn.wrapper,
    description="FlashAttention Triton cross-entropy token-level log-probabilities",
    requirement=_GPU,
    requires=("flash_attn.ops.triton.cross_entropy",),
    default=True,
)

register_op(
    "token_logprobs",
    "standard",
    "torch_npu",
    wrapper=tlp_torch_npu.wrapper,
    description="Ascend torch_npu cross-entropy token-level log-probabilities",
    requirement=_NPU,
    default=True,
)
