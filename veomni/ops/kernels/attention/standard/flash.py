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
from .....utils.device import IS_NPU_AVAILABLE
from ..helper import ensure_npu_host_cu_seqlens
from ..ulysses import (
    prepare_ulysses_qkv,
    restore_ulysses_output,
    should_apply_ulysses,
    slice_ulysses_head_auxiliary,
)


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
    raw = os.environ.get("FLASH_ATTENTION_DETERMINISTIC")
    if raw is None:
        return None
    return raw.strip().lower() not in ("", "0", "false", "no")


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


def prepare_gemma4_npu_sliding_layout(
    attention_mask: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
    batch: int,
    device: torch.device,
    kwargs: dict,
) -> tuple[tuple[int, ...], Optional[torch.Tensor]]:
    """Build host segment ends and device gather indices once, outside checkpointed layers."""
    from transformers.modeling_flash_attention_utils import (
        _get_unpad_data,
        _is_packed_sequence,
        prepare_fa_kwargs_from_position_ids,
    )

    host = ensure_npu_host_cu_seqlens(kwargs, device.type)
    cu_seq_lens_q, cu_seq_lens_k = host.get("cu_seq_lens_q"), host.get("cu_seq_lens_k")
    indices = None
    if attention_mask is not None:
        if attention_mask.ndim != 2 or cu_seq_lens_q is not None or cu_seq_lens_k is not None:
            raise ValueError("Expected a 2D padding mask or packed sequence lengths, never both.")
        # Direct calls without collator metadata require one host read. Run nonzero and max on CPU.
        indices, cu_seq_lens_q, _ = _get_unpad_data(attention_mask.cpu())
        indices = indices.to(device, non_blocking=True)
    elif cu_seq_lens_q is not None or cu_seq_lens_k is not None:
        if cu_seq_lens_q is None or cu_seq_lens_k is None or not torch.equal(cu_seq_lens_q, cu_seq_lens_k):
            raise ValueError("Gemma4 NPU sliding attention requires matching Q and KV segment boundaries.")
    elif position_ids is not None and batch == 1 and position_ids.shape[-1] > 1:
        positions = position_ids.cpu()
        if _is_packed_sequence(positions, batch):
            (cu_seq_lens_q, _), _ = prepare_fa_kwargs_from_position_ids(positions)

    if cu_seq_lens_q is None:
        return (), None
    boundaries = cu_seq_lens_q.tolist()
    if len(boundaries) < 2 or boundaries[0] != 0 or any(a >= b for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError("Expected non-empty segments covering the flattened Gemma4 tokens.")
    return tuple(boundaries[1:]), indices


def _gemma4_npu_sliding_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    *,
    sliding_window: int,
    is_causal: bool,
    dropout: float,
    softmax_scale: Optional[float],
    softcap: Optional[float],
    target_dtype: Optional[torch.dtype],
    position_ids: Optional[torch.Tensor] = None,
    gemma4_sliding_layout: Optional[tuple[tuple[int, ...], Optional[torch.Tensor]]] = None,
    **kwargs,
) -> torch.Tensor:
    """Ascend Band attention for Gemma4 causal self-attention after Ulysses redistribution."""
    from torch_npu import npu_fusion_attention
    from transformers.integrations.npu_flash_attention import get_attn_mask_npu
    from transformers.modeling_flash_attention_utils import _pad_input, fa_peft_integration_check

    batch, length, heads, dim = query.shape
    if not is_causal or sliding_window < 1 or softcap is not None or kwargs.get("block_table") is not None:
        raise ValueError("Gemma4 NPU sliding attention requires causal, non-paged attention without softcap.")
    if query.shape[:2] != key.shape[:2] or key.shape != value.shape:
        raise ValueError("Gemma4 NPU sliding attention requires equal query and KV sequence lengths.")
    q, k, v = fa_peft_integration_check(query, key, value, target_dtype)
    if attention_mask is not None and attention_mask.shape != (batch, length):
        raise ValueError("Expected a 2D padding mask matching the Gemma4 tokens.")
    if gemma4_sliding_layout is None:
        # Standalone attention calls do not pass through Gemma4TextModel.
        gemma4_sliding_layout = prepare_gemma4_npu_sliding_layout(
            attention_mask, position_ids, batch, query.device, kwargs
        )
    ends, indices = gemma4_sliding_layout
    packed = {}
    if ends:
        q, k, v = (x.flatten(0, 1) for x in (q, k, v))
        if indices is not None:
            q, k, v = (x.index_select(0, indices) for x in (q, k, v))
        if ends[-1] != q.shape[0]:
            raise ValueError("Expected non-empty segments covering the flattened Gemma4 tokens.")
        packed = dict(actual_seq_qlen=ends, actual_seq_kvlen=ends)
    # HF's NPU FA2 causal path ignores window_size. Band counts preceding tokens
    # while the Gemma4 window includes the current token.
    out = npu_fusion_attention(
        q,
        k,
        v,
        heads,
        "TND" if packed else "BSND",
        scale=dim**-0.5 if softmax_scale is None else softmax_scale,
        keep_prob=1.0 - dropout,
        atten_mask=get_attn_mask_npu(q.device),
        sparse_mode=4,
        pre_tockens=sliding_window - 1,
        next_tockens=0,
        **packed,
    )[0]
    if indices is not None:
        return _pad_input(out, indices, batch, length)
    return out.reshape(batch, length, heads, dim)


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

    # The bare ``flash_attention_2`` name in attention/__init__.py calls this too.
    kwargs = ensure_npu_host_cu_seqlens(kwargs, query.device.type)
    # Popped, not read: a caller (`wan`) may already have set it, and passing it
    # both explicitly and through ``**kwargs`` raises a duplicate-keyword TypeError.
    deterministic = _flash_deterministic(kwargs)

    forward = _flash_attention_forward
    if (
        IS_NPU_AVAILABLE
        and query.device.type == "npu"
        and fa_kernel_implementation == "flash_attention_2"
        and sliding_window is not None
        and getattr(getattr(module, "config", None), "model_type", None) == "gemma4_text"
        # Uncached evaluation (e.g. a DPO reference) must use the same window as training.
        and query.shape[1] == key.shape[1]
    ):
        forward = _gemma4_npu_sliding_attention
    else:
        kwargs.pop("gemma4_sliding_layout", None)

    attn_output = forward(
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
