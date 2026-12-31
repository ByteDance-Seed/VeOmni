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


def prepare_gemma4_padding(attention_mask: torch.Tensor) -> dict:
    """Prepare a standalone Gemma4 FA2 padded batch before transfer, preserving the 2D mask.

    Move the tensors in the returned kwargs with the batch. The standard padding-free
    collator already supplies host slices and does not need this helper. Padding
    masks and explicit packed lengths describe mutually exclusive layouts.
    """
    return {
        "attention_mask": dict.fromkeys(("sliding_attention", "full_attention"), attention_mask),
        "padding_metadata": _padding_layout(attention_mask),
    }


def _padding_layout(attention_mask: torch.Tensor) -> dict:
    """CPU collate helper for standalone padded FA2 batches without explicit packed lengths."""
    from transformers.modeling_flash_attention_utils import _get_unpad_data

    if attention_mask.device.type != "cpu" or attention_mask.ndim != 2:
        raise ValueError("Expected a CPU 2D padding mask.")
    indices, cu, _ = _get_unpad_data(attention_mask)
    return {"indices": indices, "ends": tuple(cu.tolist()[1:]), "shape": tuple(attention_mask.shape)}


def _gemma4_layout(mask, positions, batch, device, kwargs):
    """Use the collator's host slices. Only standalone calls lack CPU metadata."""
    from transformers.modeling_flash_attention_utils import _is_packed_sequence, prepare_fa_kwargs_from_position_ids

    q, k = kwargs.get("cu_seq_lens_q"), kwargs.get("cu_seq_lens_k")
    slices = kwargs.get("packed_sequence_slices")
    if mask is not None:
        if q is not None or k is not None:
            raise ValueError("Expected a 2D padding mask or packed sequence lengths, never both.")
        layout = _padding_layout(mask.cpu())
        layout["indices"] = layout["indices"].to(device, non_blocking=True)
        return layout
    if q is not None or k is not None:
        if k is None:
            k = q  # Self-attention permits Q-only segment boundaries.
        if q is None or q.shape != k.shape:
            raise ValueError("Gemma4 NPU sliding attention requires matching Q and KV segment boundaries.")
        if slices is not None and (q is k or kwargs.get("packed_sequence_slices_k") == slices):
            if not slices or q.shape != (len(slices) + 1,):
                raise ValueError("Expected one host slice per Q/K segment.")
            starts, ends = zip(*slices, strict=True)
            if starts != (0, *ends[:-1]):
                raise ValueError("Expected contiguous Gemma4 segments starting at zero.")
            return {"ends": ends}
        host = ensure_npu_host_cu_seqlens(kwargs, device.type)
        q = host["cu_seq_lens_q"]
        if host.get("cu_seq_lens_k") is not None and not torch.equal(q, host["cu_seq_lens_k"]):
            raise ValueError("Gemma4 NPU sliding attention requires matching Q and KV segment boundaries.")
    elif positions is not None and batch == 1 and positions.shape[-1] > 1:
        positions = positions.cpu()
        if _is_packed_sequence(positions, batch):
            (q, _), _ = prepare_fa_kwargs_from_position_ids(positions)
    if q is None:
        return {"ends": ()}
    boundaries = q.tolist()
    if len(boundaries) < 2 or boundaries[0] != 0:
        raise ValueError("Expected non-empty segments starting at zero.")
    return {"ends": tuple(boundaries[1:])}


def _gemma4_npu_layout(mask, batch, length, device, kwargs):
    """Resolve boundaries once per forward, before either global FA2 or Band."""
    metadata = kwargs.pop("attention_metadata", {})
    padding = kwargs.pop("padding_metadata", None)
    # Prebuilt local and global masks may differ within the same forward.
    layout = metadata.get(id(mask))
    if layout is not None:
        return layout
    if mask is not None and mask.shape != (batch, length):
        raise ValueError("Expected a 2D padding mask matching the Gemma4 tokens.")
    if padding is not None:
        if mask is None or kwargs.get("cu_seq_lens_q") is not None or kwargs.get("cu_seq_lens_k") is not None:
            raise ValueError("Expected padding metadata with a matching mask and no packed lengths.")
        layout = dict(padding)
    else:
        positions = kwargs.get("position_ids") if metadata.get("has_positions", True) else None
        layout = _gemma4_layout(mask, positions, batch, device, kwargs)
    ends, indices = layout["ends"], layout.get("indices")
    if indices is not None and (layout["shape"] != (batch, length) or indices.device != device):
        raise ValueError("Padding layout does not match the Gemma4 tokens.")
    if batch > 1 and indices is None and len(ends) > 1 and ends[-1] == length:
        ends = tuple(row * length + end for row in range(batch) for end in ends)
    if ends:
        total = indices.numel() if indices is not None else batch * length
        if ends[-1] != total or any(a >= b for a, b in zip((0, *ends), ends)):
            raise ValueError("Expected non-empty segments covering the flattened Gemma4 tokens.")
        layout["ends"] = ends
        layout["cu"] = torch.tensor((0, *ends), dtype=torch.int32, device="cpu")
        layout["maximum"] = max(b - a for a, b in zip((0, *ends), ends))
    metadata[id(mask)] = layout
    return layout


def _gemma4_npu_sliding_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    *,
    sliding_window: int,
    dropout: float,
    softmax_scale: Optional[float],
    softcap: Optional[float],
    target_dtype: Optional[torch.dtype],
    segment_ends: tuple[int, ...],
    **kwargs,
) -> torch.Tensor:
    """Apply the Gemma4 causal window after Ulysses redistribution."""
    from torch_npu import npu_fusion_attention
    from transformers.integrations.npu_flash_attention import get_attn_mask_npu
    from transformers.modeling_flash_attention_utils import fa_peft_integration_check

    batch, length, heads, dim = query.shape
    if sliding_window < 1 or softcap is not None or kwargs.get("block_table") is not None:
        raise ValueError("Gemma4 NPU sliding attention requires non-paged attention without softcap.")
    if query.shape[:2] != key.shape[:2] or key.shape != value.shape:
        raise ValueError("Gemma4 NPU sliding attention requires equal query and KV sequence lengths.")
    q, k, v = fa_peft_integration_check(query, key, value, target_dtype)
    ends = segment_ends
    packed = {}
    if ends:
        q, k, v = (x.flatten(0, 1) for x in (q, k, v))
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
    # Popped, not read: a caller (`wan`) may already have set it, and passing it
    # both explicitly and through ``**kwargs`` raises a duplicate-keyword TypeError.
    deterministic = _flash_deterministic(kwargs)

    forward = _flash_attention_forward
    indices = None
    if (
        IS_NPU_AVAILABLE
        and is_causal
        and query.device.type == "npu"
        and fa_kernel_implementation == "flash_attention_2"
        and getattr(getattr(module, "config", None), "model_type", None) == "gemma4_text"
        # Uncached evaluation (e.g. a DPO reference) must use the same window as training.
        and query.shape[1] == key.shape[1]
        and (sliding_window is not None or "attention_metadata" in kwargs)
    ):
        batch, length = query.shape[:2]
        layout = _gemma4_npu_layout(attention_mask, batch, length, query.device, kwargs)
        indices = layout.get("indices")
        if indices is not None:
            query, key, value = (x.flatten(0, 1).index_select(0, indices).unsqueeze(0) for x in (query, key, value))
            seq_len = query.shape[1]
            attention_mask = None
        kwargs.pop("position_ids", None)
        if sliding_window is not None:
            forward = _gemma4_npu_sliding_attention
            kwargs["segment_ends"] = layout["ends"]
        elif layout["ends"]:
            kwargs.update(
                cu_seq_lens_q=layout["cu"],
                cu_seq_lens_k=layout["cu"],
                max_length_q=layout["maximum"],
                max_length_k=layout["maximum"],
            )
    else:
        kwargs = ensure_npu_host_cu_seqlens(kwargs, query.device.type)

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

    if indices is not None:
        from transformers.modeling_flash_attention_utils import _pad_input

        attn_output = _pad_input(attn_output.squeeze(0), indices, batch, length)

    if value_head_dim < head_dim:
        attn_output = attn_output[..., :value_head_dim]

    # Ulysses patch
    if ulysses_enabled:
        attn_output = restore_ulysses_output(attn_output, group=parallel_state.ulysses_group)

    return attn_output, None
