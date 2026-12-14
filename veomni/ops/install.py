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

"""Install process-wide integrations required by VeOmni operations."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from types import SimpleNamespace
from typing import Any


try:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from .kernels.attention.mask.eager import eager_attention_mask_builder
    from .kernels.attention.mask.flash import flash_attention_mask_builder
    from .kernels.attention.mask.flex import flex_attention_mask_builder
    from .kernels.attention.mask.magi import magi_attention_mask_builder
    from .kernels.attention.mask.sdpa import sdpa_attention_mask_builder
    from .kernels.attention.standard.eager import eager_attention_forward
    from .kernels.attention.standard.flash import bind_flash_attention_forward
    from .kernels.attention.standard.flex import flex_attention_forward
    from .kernels.attention.standard.magi import magi_attention_forward
    from .kernels.attention.standard.sage import sage_attention_forward
    from .kernels.attention.standard.sdpa import sdpa_attention_forward
except ImportError:
    ALL_MASK_ATTENTION_FUNCTIONS = None
    ALL_ATTENTION_FUNCTIONS = None

from ..utils import logging
from ..utils.device import IS_XPU_AVAILABLE
from ..utils.env import get_env


logger = logging.get_logger(__name__)

# Every ``veomni_*`` attention name has a matching mask builder. Flash and
# Sage preserve 2D padding metadata, while causal stays in ``is_causal``.
_VEOMNI_HF_PATCHES: tuple[tuple[str, Callable[..., Any], Callable[..., Any]], ...] = (
    (
        ("veomni_eager", eager_attention_forward, eager_attention_mask_builder),
        (
            "veomni_flash_attention_2",
            bind_flash_attention_forward("veomni_flash_attention_2"),
            flash_attention_mask_builder,
        ),
        (
            "veomni_flash_attention_2_hub",
            bind_flash_attention_forward("veomni_flash_attention_2_hub"),
            flash_attention_mask_builder,
        ),
        (
            "veomni_flash_attention_3",
            bind_flash_attention_forward("veomni_flash_attention_3"),
            flash_attention_mask_builder,
        ),
        (
            "veomni_flash_attention_3_hub",
            bind_flash_attention_forward("veomni_flash_attention_3_hub"),
            flash_attention_mask_builder,
        ),
        (
            "veomni_flash_attention_4",
            bind_flash_attention_forward("veomni_flash_attention_4"),
            flash_attention_mask_builder,
        ),
        (
            "veomni_flash_attention_aiter",
            bind_flash_attention_forward("veomni_flash_attention_aiter"),
            flash_attention_mask_builder,
        ),
        ("veomni_flex_attention", flex_attention_forward, flex_attention_mask_builder),
        ("veomni_magi_attention", magi_attention_forward, magi_attention_mask_builder),
        ("veomni_sage_attention", sage_attention_forward, flash_attention_mask_builder),
        ("veomni_sdpa", sdpa_attention_forward, sdpa_attention_mask_builder),
    )
    if ALL_MASK_ATTENTION_FUNCTIONS is not None and ALL_ATTENTION_FUNCTIONS is not None
    else ()
)

VEOMNI_FLASH_ATTN_IMPL_MAPPING = {
    "veomni_flash_attention_2": "flash_attention_2",
    "veomni_flash_attention_2_hub": "flash_attention_2_hub",
    "veomni_flash_attention_3": "flash_attention_3",
    "veomni_flash_attention_3_hub": "flash_attention_3_hub",
    "veomni_flash_attention_4": "flash_attention_4",
    "veomni_flash_attention_aiter": "aiter",
}

_HUB_FLASH_REPOS = {
    "flash_attention_2_hub": "kernels-community/flash-attn2",
    "veomni_flash_attention_2_hub": "kernels-community/flash-attn2",
    "flash_attention_3_hub": "kernels-community/flash-attn3",
    "veomni_flash_attention_3_hub": "kernels-community/flash-attn3",
}

_original_load_and_register_attn_kernel: Callable | None = None
_veomni_hub_kernel_loader_patch_applied = False


_HUB_FLASH_KERNEL_DEFAULT_VERSION = 1


def _hub_flash_kernel_version(repository: str) -> int:
    """Major Hub version of ``repository`` to load.

    CUDA keeps the pinned default: a newer artifact has not been validated on SM90/SM100 or with the
    pinned ``kernels`` release. Intel XPU follows Transformers' own routing for Hub attention kernels
    so the artifact matches the installed torch and XPU builds. The default is also used when the
    installed Transformers does not expose the resolver or the resolver returns no version.
    """
    if not IS_XPU_AVAILABLE:
        return _HUB_FLASH_KERNEL_DEFAULT_VERSION
    try:
        from transformers.integrations.hub_kernels import get_attn_kernel_version
    except ImportError:
        return _HUB_FLASH_KERNEL_DEFAULT_VERSION
    version = get_attn_kernel_version(repository)
    return _HUB_FLASH_KERNEL_DEFAULT_VERSION if version is None else version


@lru_cache(maxsize=None)
def _load_hub_flash_kernel(repository: str):
    """Load a Hub FlashAttention artifact through ``kernels`` at the version ``_hub_flash_kernel_version`` picks."""
    try:
        from kernels import get_kernel
    except ImportError as e:
        raise ImportError("VeOmni Hub FlashAttention implementations require `kernels` to be installed.") from e

    return get_kernel(repository, version=_hub_flash_kernel_version(repository))


def _load_veomni_local_flash_kernel(implementation: str) -> SimpleNamespace | object:
    """Build a local or Hub kernel-like object for VeOmni flash attention names.

    Mimics the minimal interface expected by Transformers ``_lazy_imports``:
    ``flash_attn_func`` and ``flash_attn_varlen_func``.
    """
    hub_repo = _HUB_FLASH_REPOS.get(implementation)
    if hub_repo is not None:
        return _load_hub_flash_kernel(hub_repo)

    stock = VEOMNI_FLASH_ATTN_IMPL_MAPPING.get(implementation)
    if stock == "flash_attention_2":
        try:
            from flash_attn import flash_attn_func, flash_attn_varlen_func
        except ImportError as e:
            raise ImportError(
                f"VeOmni attention implementation `{implementation}` requires `flash_attn` (FA2) to be importable."
            ) from e
    elif stock == "flash_attention_3":
        try:
            from flash_attn_interface import flash_attn_func, flash_attn_varlen_func
        except ImportError as e:
            raise ImportError(
                f"VeOmni attention implementation `{implementation}` requires "
                "`flash_attn_interface` (FA3) to be importable."
            ) from e
    elif stock == "flash_attention_4":
        try:
            from flash_attn.cute import flash_attn_func, flash_attn_varlen_func
        except ImportError as e:
            raise ImportError(
                f"VeOmni attention implementation `{implementation}` requires `flash_attn.cute` (FA4) to be importable."
            ) from e
    elif stock == "aiter":
        from .kernels.attention.standard.aiter import build_aiter_flash_kernels

        return build_aiter_flash_kernels()
    else:
        raise ValueError(f"Unknown VeOmni flash attention implementation: {implementation}")

    return SimpleNamespace(
        flash_attn_func=flash_attn_func,
        flash_attn_varlen_func=flash_attn_varlen_func,
    )


def patch_transformers_hub_kernel_loader_for_veomni() -> None:
    """Intercept VeOmni flash names before Transformers treats them as hub ids.

    FA2 and FA3 have explicit ``_lazy_imports`` branches. Hub FA2/FA3, FA4,
    and AITER
    keep their VeOmni names, so this patch loads a pinned Hub artifact or
    local vendor module instead of treating those names as hub ids.
    """
    global _veomni_hub_kernel_loader_patch_applied
    global _original_load_and_register_attn_kernel

    if _veomni_hub_kernel_loader_patch_applied:
        return

    try:
        import transformers.integrations.hub_kernels as hub_kernels
    except ImportError as e:
        logger.warning_rank0(f"Failed to patch Transformers hub kernel loader for VeOmni attention: {e}")
        return

    _original_load_and_register_attn_kernel = getattr(hub_kernels, "load_and_register_attn_kernel", None)
    if not callable(_original_load_and_register_attn_kernel):
        logger.warning_rank0("Transformers hub kernel loader is unavailable; VeOmni attention loader patch skipped.")
        return

    def _veomni_load_and_register_attn_kernel(
        attn_implementation: str,
        attention_wrapper: Callable | None = None,
        allow_all_kernels: bool = False,
    ) -> SimpleNamespace | object:
        """Load VeOmni FlashAttention locally or from a pinned Hub artifact."""
        if attn_implementation in VEOMNI_FLASH_ATTN_IMPL_MAPPING or attn_implementation in _HUB_FLASH_REPOS:
            return _load_veomni_local_flash_kernel(attn_implementation)

        return _original_load_and_register_attn_kernel(
            attn_implementation, attention_wrapper, allow_all_kernels=allow_all_kernels
        )

    hub_kernels.load_and_register_attn_kernel = _veomni_load_and_register_attn_kernel
    _veomni_hub_kernel_loader_patch_applied = True


def apply_veomni_attention_patch() -> None:
    """Register Ulysses-aware ``veomni_*`` keys on HF dicts.

    Safe to call more than once. Overwrites the same names.
    """
    if ALL_MASK_ATTENTION_FUNCTIONS is None or ALL_ATTENTION_FUNCTIONS is None:
        logger.warning_rank0("Transformers attention registries unavailable; skipping VeOmni attention patch.")
        return

    patch_transformers_hub_kernel_loader_for_veomni()
    for name, _, mask_builder in _VEOMNI_HF_PATCHES:
        ALL_MASK_ATTENTION_FUNCTIONS.register(name, mask_builder)
    for name, forward, _ in _VEOMNI_HF_PATCHES:
        ALL_ATTENTION_FUNCTIONS.register(name, forward)


def apply_ops_patch() -> None:
    """Install the process-wide integrations used by registered operations.

    No-op when ``MODELING_BACKEND=hf``. Safe to call more than once.
    """
    if get_env("MODELING_BACKEND") == "hf":
        logger.info_rank0("Skip applying ops patch. Using huggingface transformers backend.")
        return

    apply_veomni_attention_patch()


__all__ = ["apply_ops_patch", "apply_veomni_attention_patch"]
