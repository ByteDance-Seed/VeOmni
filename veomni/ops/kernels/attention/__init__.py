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

"""Attention family.

Standard rows forward to ``ALL_ATTENTION_FUNCTIONS``. ``veomni_*`` adapters
are registered on that dict by ``apply_ops_patch``.
Mask builders live under ``mask/`` and are not kernel rows.
"""

from collections.abc import Callable
from typing import Optional

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from ...platform import (
    NVIDIA_GPU,
    NVIDIA_SM90_PLUS,
    NVIDIA_SM100_PLUS,
    ROCM_GPU,
    GpuKernelRequirement,
    KernelRequirement,
    MluKernelRequirement,
    NpuKernelRequirement,
    NvidiaGpuPlatform,
    XpuKernelRequirement,
)
from ...registry import register_op
from .bidirectional_sink import eager_attention_with_sinks, npu_attention_with_sinks
from .helper import (
    ensure_npu_host_cu_seqlens,
    extract_packed_varlen_cu_seqlens,
    packed_split_attention_forward,
)
from .ulysses import should_apply_ulysses


_RAW_NON_SP_IMPLS = frozenset(
    {
        "eager",
        "sdpa",
        "flash_attention_2",
        "flash_attention_3",
        "flash_attention_4",
    }
)


def lookup(impl: str) -> Callable:
    """Return a wrapper that dispatches ``impl`` through the HF attention dict."""

    def wrapper(
        module: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        dropout: float = 0.0,
        scaling: Optional[float] = None,
        sliding_window: Optional[int] = None,
        softcap: Optional[float] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Dispatch one attention call through the selected Transformers interface."""
        interface = "veomni_eager" if impl == "eager" else impl
        if impl in _RAW_NON_SP_IMPLS:
            skip_ulysses = bool(kwargs.pop("skip_ulysses", False))
            if should_apply_ulysses(skip_ulysses=skip_ulysses):
                raise ValueError(
                    f"Attention implementation {impl!r} does not perform Ulysses sequence-parallel exchanges; "
                    "use a 'veomni_*' attention implementation (such as 'veomni_sdpa') or pass skip_ulysses=True "
                    "when Q/K/V are already gathered."
                )
            if interface == "veomni_eager":
                kwargs["skip_ulysses"] = True

        packed_cu_seqlens = None
        if interface == "sdpa":
            kwargs, packed_cu_seqlens = extract_packed_varlen_cu_seqlens(
                kwargs,
                batch_size=query.shape[0],
                attention_mask=attention_mask,
            )

        forward = ALL_ATTENTION_FUNCTIONS.get_interface(interface, None)
        if forward is None:
            raise KeyError(f"attention impl {interface!r} is not registered")

        if packed_cu_seqlens is not None:
            cu_seqlens_q, cu_seqlens_k = packed_cu_seqlens
            return packed_split_attention_forward(
                forward,
                module,
                query,
                key,
                value,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                dropout=dropout,
                scaling=scaling,
                sliding_window=sliding_window,
                softcap=softcap,
                **kwargs,
            )

        if interface == "flash_attention_2":
            # standard/flash.py calls the same helper for the bound veomni_* rows.
            # A later NPU flash entry has to call it too; skipping it only drops the cache.
            kwargs = ensure_npu_host_cu_seqlens(kwargs, query.device.type)

        return forward(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            sliding_window=sliding_window,
            softcap=softcap,
            **kwargs,
        )

    wrapper.__name__ = f"attention_{impl}"
    wrapper.__qualname__ = wrapper.__name__
    return wrapper


_NVIDIA_SM80_PLUS = NvidiaGpuPlatform(min_cc=80)
_FA2_ROWS: tuple[tuple[KernelRequirement, tuple[str, ...]], ...] = (
    (
        GpuKernelRequirement(platforms=(_NVIDIA_SM80_PLUS, ROCM_GPU)),
        ("flash_attn",),
    ),
    (NpuKernelRequirement(), ()),
    (MluKernelRequirement(), ("flash_attn",)),
)
_FA2_HUB_ROWS: tuple[tuple[KernelRequirement, tuple[str, ...]], ...] = (
    (GpuKernelRequirement(platforms=(_NVIDIA_SM80_PLUS,)), ("kernels",)),
    (XpuKernelRequirement(), ("kernels",)),
)
_FA3_ROWS: tuple[tuple[KernelRequirement, tuple[str, ...]], ...] = (
    (GpuKernelRequirement(platforms=(NVIDIA_SM90_PLUS,)), ("flash_attn_interface",)),
)
_FA3_HUB_ROWS: tuple[tuple[KernelRequirement, tuple[str, ...]], ...] = (
    (GpuKernelRequirement(platforms=(NVIDIA_SM90_PLUS,)), ("kernels",)),
)
_FA4_ROWS: tuple[tuple[KernelRequirement, tuple[str, ...]], ...] = (
    (GpuKernelRequirement(platforms=(NVIDIA_SM90_PLUS,)), ("flash_attn.cute",)),
)
_AITER_ROWS: tuple[tuple[KernelRequirement, tuple[str, ...]], ...] = (
    (GpuKernelRequirement(platforms=(ROCM_GPU,)), ("aiter",)),
)
_FLEX_ROWS: tuple[tuple[KernelRequirement, tuple[str, ...]], ...] = (
    (GpuKernelRequirement(platforms=(NVIDIA_GPU,)), ()),
)
_MAGI_ROWS: tuple[tuple[KernelRequirement, tuple[str, ...]], ...] = (
    (
        GpuKernelRequirement(platforms=(NVIDIA_SM100_PLUS,)),
        ("magi_attention", "flash_attn_cute", "debugpy"),
    ),
)
_SAGE_ROWS: tuple[tuple[KernelRequirement, tuple[str, ...]], ...] = (
    (GpuKernelRequirement(platforms=(_NVIDIA_SM80_PLUS,)), ("sageattention",)),
)
_ANY_ROW: tuple[tuple[KernelRequirement | None, tuple[str, ...]], ...] = ((None, ()),)


def _register_attention(
    impl: str,
    description: str,
    *,
    rows: tuple[tuple[KernelRequirement | None, tuple[str, ...]], ...] = _ANY_ROW,
    interface: str | None = None,
) -> None:
    """Register one public attention name with its static availability rows."""
    wrapper = lookup(interface or impl)
    for requirement, requires in rows:
        register_op(
            "attention",
            "standard",
            impl,
            description=description,
            wrapper=wrapper,
            requirement=requirement,
            requires=requires,
        )


_register_attention(
    "eager",
    "VeOmni pure-PyTorch eager attention without Ulysses sequence-parallel exchanges",
)
_register_attention("sdpa", "PyTorch scaled dot-product attention through Transformers")
_register_attention("flash_attention_2", "FlashAttention 2 through Transformers", rows=_FA2_ROWS)
_register_attention(
    "flash_attention_2_hub",
    "FlashAttention 2 from kernels-community/flash-attn2",
    rows=_FA2_HUB_ROWS,
    interface="veomni_flash_attention_2_hub",
)
_register_attention("flash_attention_3", "FlashAttention 3 through Transformers", rows=_FA3_ROWS)
_register_attention(
    "flash_attention_3_hub",
    "FlashAttention 3 from kernels-community/flash-attn3",
    rows=_FA3_HUB_ROWS,
    interface="veomni_flash_attention_3_hub",
)
_register_attention("flash_attention_4", "FlashAttention 4 through Transformers", rows=_FA4_ROWS)
_register_attention(
    "flex_attention",
    "PyTorch FlexAttention short-name alias to the VeOmni adapter",
    rows=_FLEX_ROWS,
    interface="veomni_flex_attention",
)
_register_attention(
    "magi_attention",
    "MagiAttention short-name alias to the VeOmni adapter",
    rows=_MAGI_ROWS,
    interface="veomni_magi_attention",
)
_register_attention("veomni_eager", "VeOmni pure-PyTorch eager attention adapter through Transformers")
_register_attention(
    "veomni_flash_attention_2",
    "VeOmni FlashAttention 2 adapter through Transformers",
    rows=_FA2_ROWS,
)
_register_attention(
    "veomni_flash_attention_2_hub",
    "VeOmni FlashAttention 2 adapter from kernels-community/flash-attn2",
    rows=_FA2_HUB_ROWS,
)
_register_attention(
    "veomni_flash_attention_3",
    "VeOmni FlashAttention 3 adapter through Transformers",
    rows=_FA3_ROWS,
)
_register_attention(
    "veomni_flash_attention_3_hub",
    "VeOmni FlashAttention 3 adapter from kernels-community/flash-attn3",
    rows=_FA3_HUB_ROWS,
)
_register_attention(
    "veomni_flash_attention_4",
    "VeOmni FlashAttention 4 adapter through Transformers",
    rows=_FA4_ROWS,
)
_register_attention(
    "veomni_flash_attention_aiter",
    "VeOmni AITER FlashAttention adapter for AMD ROCm",
    rows=_AITER_ROWS,
)
_register_attention(
    "veomni_flex_attention",
    "VeOmni FlexAttention adapter; SM90+ FLASH / otherwise Triton",
    rows=_FLEX_ROWS,
)
_register_attention(
    "veomni_magi_attention",
    "VeOmni MagiAttention adapter through Transformers",
    rows=_MAGI_ROWS,
)
_register_attention(
    "veomni_sage_attention",
    "VeOmni SageAttention adapter through Transformers",
    rows=_SAGE_ROWS,
)
_register_attention("veomni_sdpa", "VeOmni scaled dot-product attention adapter through Transformers")

# A single unpadded TND sequence, without the HF mask or packed-batch interface.
register_op(
    "attention",
    "bidirectional_sink",
    "eager",
    description="Bidirectional grouped-query attention with trainable sink logits",
    wrapper=eager_attention_with_sinks,
)
register_op(
    "attention",
    "bidirectional_sink",
    "torch_npu",
    description="Ascend fused bidirectional grouped-query attention with trainable sink logits",
    wrapper=npu_attention_with_sinks,
    requirement=NpuKernelRequirement(),
)
