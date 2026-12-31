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

"""FlashAttention backend loading and SP-aware adapter implementation."""

import os
from collections.abc import Callable
from typing import Optional

import torch
from transformers.modeling_flash_attention_utils import _flash_attention_forward

from .....distributed.parallel_state import get_parallel_state
from .....utils import logging
from ..helper import ensure_npu_host_cu_seqlens
from ..ulysses import (
    prepare_ulysses_qkv,
    restore_ulysses_output,
    should_apply_ulysses,
    slice_ulysses_head_auxiliary,
)


def _flash_deterministic_env() -> Optional[bool]:
    raw = os.environ.get("FLASH_ATTENTION_DETERMINISTIC")
    if raw is None:
        return None
    return raw.strip().lower() not in ("", "0", "false", "no")


def _flash_deterministic(kwargs: dict) -> Optional[bool]:
    """The ``deterministic`` value to hand FlashAttention for this call.

    A caller may supply it explicitly -- ``wan`` resolves the flag itself and
    puts it in ``kwargs`` -- so that value wins and the key is popped, because
    passing it both explicitly and through ``**kwargs`` is a duplicate-keyword
    ``TypeError``. Otherwise the env var decides, which is how
    ``enable_full_determinism`` reaches this path.

    The env route is not merely redundant with Transformers':
    ``_flash_attention_forward`` reads ``FLASH_ATTENTION_DETERMINISTIC`` only
    when its ``deterministic`` argument is ``None``, and it compares the raw
    string with ``== "1"`` -- so ``"true"`` would silently mean "off", which is
    the spelling ``enable_full_determinism`` uses on Ascend. One lenient parser
    here covers both paths.

    ``None`` when the caller said nothing and the variable is unset, leaving
    Transformers' own default in place.
    """
    explicit = kwargs.pop("deterministic", None)
    if explicit is not None:
        return bool(explicit)
    return _flash_deterministic_env()


logger = logging.get_logger(__name__)


def flash_kernel_implementation(implementation: str) -> str:
    """Map a selected VeOmni or Transformers flash name to the vendor token.

    FA2 and FA3 have dedicated branches in Transformers' ``_lazy_imports``, so
    the plain names resolve without the hub-kernel path. Hub FA2/FA3, FA4,
    and AITER
    keep their VeOmni names so the ``load_and_register_attn_kernel``
    monkey-patch can load a pinned Hub artifact or local vendor module.
    """
    if "flash_attention_2_hub" in implementation:
        return "veomni_flash_attention_2_hub"
    if "flash_attention_3_hub" in implementation:
        return "veomni_flash_attention_3_hub"
    if "flash_attention_2" in implementation:
        return "flash_attention_2"
    if "flash_attention_3" in implementation:
        return "flash_attention_3"
    if "flash_attention_4" in implementation:
        return implementation
    if "flash_attention_aiter" in implementation:
        return "veomni_flash_attention_aiter"
    raise ValueError(f"unknown attn_implementation for veomni_flash_attention: {implementation}")


def bind_flash_attention_forward(implementation: str) -> Callable[..., tuple[torch.Tensor, None]]:
    """Return an adapter that always dispatches the selected flash row."""

    def bound_flash_attention_forward(
        module: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        dropout: float = 0.0,
        scaling: Optional[float] = None,
        sliding_window: Optional[int] = None,
        softcap: Optional[float] = None,
        skip_ulysses: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, None]:
        """Run the shared flash adapter with a pinned implementation name."""
        return flash_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            sliding_window=sliding_window,
            softcap=softcap,
            skip_ulysses=skip_ulysses,
            implementation=implementation,
            **kwargs,
        )

    bound_flash_attention_forward.__name__ = f"flash_attention_forward_{implementation}"
    bound_flash_attention_forward.__qualname__ = bound_flash_attention_forward.__name__
    return bound_flash_attention_forward


def flash_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    sliding_window: Optional[int] = None,
    softcap: Optional[float] = None,
    skip_ulysses: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """
    VeOmni unified flash-attention forward, registered in Transformers'
    ``ALL_ATTENTION_FUNCTIONS`` for all three ``veomni_flash_attention_*``
    implementation names.

    Differences from the stock Transformers flash-attention forward:

    1. ``use_top_left_mask`` is always ``False`` — VeOmni models handle masking
       via ``cu_seqlens`` (varlen path) and do not need the top-left causal mask
       workaround required by some older Transformers models.

    2. **Ulysses sequence-parallelism** — when Ulysses SP is on, the full
       Q/K/V sequence is gathered across SP ranks before the kernel call
       and the output is scattered back afterwards. ``ulysses_size == 1``
       leaves the layout unchanged. ``skip_ulysses`` opts out a call that
       already gathered, or whose tokens are not on the SP mesh, such as
       Wan cross-attn or Qwen3-VL text async.

    3. **FA backend selection** — the selected registry / HF name is mapped to
       the token that Transformers' ``lazy_import_flash_attention`` expects.
       Bound wrappers from ``bind_flash_attention_forward`` pin that name so a
       mismatched ``module.config._attn_implementation`` cannot rewrite it.

       * FA2/FA3 → plain name (``"flash_attention_2"`` / ``"flash_attention_3"``)
         because ``_lazy_imports`` has an explicit branch for each and resolves
         them without touching the hub-kernel path.
       * Hub FA2/FA3, FA4, and AITER keep their VeOmni names so Transformers v5's
         hub-kernel fallback is intercepted by VeOmni's monkey-patch of
         ``load_and_register_attn_kernel``. Hub names load a pinned
         ``kernels-community`` artifact; FA4 and AITER load their local
         vendor modules.
    """
    if kwargs.get("output_attentions", False) or kwargs.get("head_mask") is not None:
        logger.warning_once(
            "`flash_attention_2` does not support `output_attentions=True` or `head_mask`."
            " Please set your attention to `eager` if you want any of these features."
        )

    if kwargs.get("indices") is not None:
        raise ValueError(
            "VeOmni flash attention cannot consume sparse `indices`; ignoring them would compute dense "
            "attention with the wrong objective. Use eager/SDPA with a sparse mask or a DSA-specific backend."
        )

    # This is before the transpose
    seq_len = query.shape[2]

    if any(dim == 0 for dim in query.shape):
        raise ValueError(
            "Tensor query has shape  with a zero dimension.\n"
            "FlashAttention does not support inputs with dim=0.\n"
            "Please check your input shapes or use SDPA instead."
        )
    # FA2 uses non-transposed inputs
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)

    # In PEFT, usually we cast the layer norms in float32 for training stability reasons
    # therefore the input hidden states gets silently casted in float32. Hence, we need
    # cast them back in the correct dtype just to be sure everything works as expected.
    # This might slowdown training & inference so it is recommended to not cast the LayerNorms
    # in fp32. (usually our RMSNorm modules handle it correctly)
    target_dtype = None
    if query.dtype == torch.float32:
        if torch.is_autocast_enabled(query.device.type):
            target_dtype = torch.get_autocast_dtype(query.device.type)
        # Handle the case where the model is quantized
        elif hasattr(module.config, "_pre_quantization_dtype"):
            target_dtype = module.config._pre_quantization_dtype
        else:
            target_dtype = next(layer for layer in module.modules() if isinstance(layer, torch.nn.Linear)).weight.dtype

    # Instead of relying on the value set in the module directly, we use the is_causal passed in kwargs if it is presented
    is_causal = kwargs.pop("is_causal", None)
    if is_causal is None:
        is_causal = module.is_causal

    cp_state = get_parallel_state()
    ring_enabled = (
        getattr(cp_state, "cp_enabled", False)
        and getattr(cp_state, "cp_layout", "contiguous") == "zigzag"
        and not skip_ulysses
    )
    if ring_enabled:
        if (
            kwargs.get("deterministic", False)
            or torch.are_deterministic_algorithms_enabled()
            or bool(_flash_deterministic_env())
        ):
            raise NotImplementedError("USP deterministic backward is not supported yet.")
        if not is_causal or attention_mask is not None:
            raise NotImplementedError("USP requires causal attention without an explicit attention mask.")
        if dropout or sliding_window is not None or softcap not in (None, 0.0) or kwargs.get("s_aux") is not None:
            raise NotImplementedError(
                "USP does not support attention dropout, sliding windows, softcap, or attention sinks."
            )
        if kwargs.get("output_attentions", False) or kwargs.get("head_mask") is not None:
            raise NotImplementedError("USP does not support attention weights or head masks.")
        from .....distributed.sequence_parallel.ring_attention import resolve_ring_backend

        selected_ring_impl = kwargs.get("implementation") or module.config._attn_implementation
        expected_backend = {"flash_attention_2": "fa2", "flash_attention_4": "fa4"}.get(
            (selected_ring_impl or "").removeprefix("veomni_")
        )
        if expected_backend is None:
            raise NotImplementedError(f"USP does not support {selected_ring_impl!r}.")
        ring_backend = resolve_ring_backend(expected_backend)
        cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
        if (cu_seq_lens_q is not None and cu_seq_lens_q.numel() > 2) or kwargs.get("usp_cu_seqlens") is not None:
            if query.shape[0] != 1 or any(
                kwargs.get(name) is None for name in ("usp_cu_seqlens", "usp_max_seqlen", "usp_half0", "usp_half1")
            ):
                raise ValueError("Packed USP requires batch size 1 and precomputed collator USP metadata.")

    # Ulysses patch
    parallel_state = get_parallel_state()
    ulysses_enabled = should_apply_ulysses(skip_ulysses=skip_ulysses)
    if ulysses_enabled:
        query, key, value, query_head_count = prepare_ulysses_qkv(
            query,
            key,
            value,
            group=parallel_state.ulysses_group,
            ulysses_size=parallel_state.ulysses_size,
        )

        # Only after all_to_all we got the full seq_len
        seq_len = query.shape[1]
        if "s_aux" in kwargs:
            kwargs["s_aux"] = slice_ulysses_head_auxiliary(
                kwargs["s_aux"],
                query_head_count=query_head_count,
                local_query_head_count=query.shape[2],
                group=parallel_state.ulysses_group,
            )

    selected = kwargs.pop("implementation", None)
    if selected is None:
        selected = module.config._attn_implementation
    fa_kernel_implementation = flash_kernel_implementation(selected)
    s_aux = kwargs.get("s_aux")
    if (
        s_aux is not None
        and torch.is_tensor(s_aux)
        and s_aux.requires_grad
        and "flash_attention_4" in fa_kernel_implementation
    ):
        logger.warning_once(
            "FlashAttention 4 applies learnable sinks in the forward pass but its CuteDSL "
            "backward only returns dQ/dK/dV. Sink parameters will not receive gradients."
        )

    # MLA models can use a smaller value head than their Q/K head. Transformers
    # handles this in its stock wrapper; this replacement must preserve it.
    head_dim, value_head_dim = query.shape[-1], value.shape[-1]
    if value_head_dim > head_dim:
        raise ValueError(
            f"value head dim ({value_head_dim}) exceeds query head dim ({head_dim}); "
            "flash attention cannot pad it to a compatible shape."
        )
    if value_head_dim < head_dim:
        value = torch.nn.functional.pad(value, (0, head_dim - value_head_dim))

    if ring_enabled:
        from .....distributed.sequence_parallel.ring_attention import (
            zigzag_ring_flash_attn_func,
            zigzag_ring_flash_attn_varlen_func,
        )

        if target_dtype is not None:
            query, key, value = (tensor.to(target_dtype) for tensor in (query, key, value))
        if kwargs.get("usp_cu_seqlens") is not None:
            attn_output = zigzag_ring_flash_attn_varlen_func(
                query.squeeze(0),
                key.squeeze(0),
                value.squeeze(0),
                kwargs["usp_cu_seqlens"],
                kwargs["usp_max_seqlen"],
                softmax_scale=scaling,
                group=cp_state.cp_group,
                half_indices=(kwargs["usp_half0"], kwargs["usp_half1"]),
                backend=ring_backend,
            ).unsqueeze(0)
        else:
            attn_output = zigzag_ring_flash_attn_func(
                query,
                key,
                value,
                softmax_scale=scaling,
                group=cp_state.cp_group,
                backend=ring_backend,
            )
    else:
        # The bare ``flash_attention_2`` name in attention/__init__.py calls this too.
        kwargs = ensure_npu_host_cu_seqlens(kwargs, query.device.type)
        # Popped, not read: a caller (`wan`) may already have set it, and passing it
        # both explicitly and through ``**kwargs`` raises a duplicate-keyword TypeError.
        deterministic = _flash_deterministic(kwargs)

        attn_output = _flash_attention_forward(
            query,
            key,
            value,
            attention_mask,
            query_length=seq_len,
            is_causal=is_causal,
            dropout=dropout,
            softmax_scale=scaling,
            sliding_window=sliding_window,
            softcap=softcap,
            use_top_left_mask=False,
            target_dtype=target_dtype,
            deterministic=deterministic,
            attn_implementation=fa_kernel_implementation,
            layer_idx=module.layer_idx if hasattr(module, "layer_idx") else None,
            **kwargs,
        )

    if value_head_dim < head_dim:
        attn_output = attn_output[..., :value_head_dim]

    # Ulysses patch
    if ulysses_enabled:
        attn_output = restore_ulysses_output(attn_output, group=parallel_state.ulysses_group)

    return attn_output, None
