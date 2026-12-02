"""Checkpoint compatibility for accelerated BAGEL fused QKV projections.

Eager attention owns official split ``q_proj`` / ``k_proj`` / ``v_proj``
parameters. Accelerated attention stores one merged ``qkv_proj_und`` or
``qkv_proj_gen`` parameter per MoT branch. Existing checkpoints keep their
separate Q/K/V keys, so only the accelerated runtime needs an adapter:
PyTorch state-dict hooks, Transformers weight converters, or VeOmni's streaming
checkpoint converter.
"""

from __future__ import annotations

import re
from collections.abc import Generator
from typing import Any

import torch
from transformers.conversion_mapping import register_checkpoint_conversion_mapping
from transformers.core_model_loading import ConversionOps, WeightConverter

from ......models.checkpoint.convert import ConvertedCheckpointTensor, export_weights


_QKV_COMPONENTS = ("q", "k", "v")
_QKV_BRANCHES = (
    ("qkv_proj_und", ("q_proj", "k_proj", "v_proj")),
    ("qkv_proj_gen", ("q_proj_moe_gen", "k_proj_moe_gen", "v_proj_moe_gen")),
)
_QKV_BRANCH_TARGETS = dict(_QKV_BRANCHES)
_QKV_CHECKPOINT_RE = re.compile(
    r"^(?P<prefix>.*\.self_attn\.)"
    r"(?P<projection>[qkv]_proj(?:_moe_gen)?)\."
    r"(?P<kind>weight|bias)$"
)
_QKV_FUSED_RE = re.compile(
    r"^(?P<prefix>.*\.self_attn\.)"
    r"(?P<fused>qkv_proj_(?:und|gen))\."
    r"(?P<kind>weight|bias)$"
)


def combine_qkv_state_dict_pre_hook(
    module: torch.nn.Module,
    state_dict: dict[str, torch.Tensor],
    prefix: str,
    local_metadata: dict[str, Any],
    strict: bool,
    missing_keys: list[str],
    unexpected_keys: list[str],
    error_msgs: list[str],
) -> None:
    """Accept the legacy split Q/K/V schema in direct PyTorch and DCP loads."""
    del module, local_metadata, strict, missing_keys, unexpected_keys
    for combined_name, checkpoint_names in _QKV_BRANCHES:
        for kind in ("weight", "bias"):
            combined_key = f"{prefix}{combined_name}.{kind}"
            checkpoint_keys = [f"{prefix}{name}.{kind}" for name in checkpoint_names]
            if combined_key in state_dict or not any(key in state_dict for key in checkpoint_keys):
                continue
            if not all(key in state_dict for key in checkpoint_keys):
                present = [key for key in checkpoint_keys if key in state_dict]
                error_msgs.append(
                    f"Incomplete BAGEL QKV checkpoint group for {combined_key}: found {present}, "
                    f"expected {checkpoint_keys}."
                )
                continue

            state_dict[combined_key] = torch.cat([state_dict.pop(key) for key in checkpoint_keys], dim=0)


class _ConcatenateQKV(ConversionOps):
    """Concatenate checkpoint Q/K/V tensors along the projection dimension."""

    @torch.no_grad()
    def convert(
        self,
        input_dict: dict[str, list[torch.Tensor]],
        source_patterns: list[str],
        target_patterns: list[str],
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Concatenate ``source_patterns`` tensors into a single fused target tensor."""
        del kwargs
        if len(target_patterns) != 1:
            raise ValueError("Combined BAGEL QKV conversion requires one target pattern.")

        tensors: list[torch.Tensor] = []
        for source_pattern in source_patterns:
            values = input_dict.pop(source_pattern)
            tensors.extend(values if isinstance(values, list) else [values])
        return {target_patterns[0]: torch.cat(tensors, dim=0)}

    @property
    def reverse_op(self) -> ConversionOps:
        return _SplitQKV()


class _SplitQKV(ConversionOps):
    """Restore combined QKV tensors to BAGEL's external checkpoint schema."""

    @torch.no_grad()
    def convert(
        self,
        input_dict: dict[str, list[torch.Tensor]],
        source_patterns: list[str],
        target_patterns: list[str],
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Split a fused QKV tensor into separate Q, K, and V checkpoint tensors."""
        del source_patterns
        if len(input_dict) != 1 or len(target_patterns) != 3:
            raise ValueError("BAGEL QKV export requires one combined source and three target patterns.")

        values = next(iter(input_dict.values()))
        tensor = values[0] if isinstance(values, list) else values
        config = kwargs["config"]
        head_dim = config.hidden_size // config.num_attention_heads
        split_sizes = (
            config.num_attention_heads * head_dim,
            config.num_key_value_heads * head_dim,
            config.num_key_value_heads * head_dim,
        )
        return {
            target: chunk.clone()
            for target, chunk in zip(target_patterns, tensor.split(split_sizes, dim=0), strict=True)
        }

    @property
    def reverse_op(self) -> ConversionOps:
        return _ConcatenateQKV()


def _qkv_weight_converters() -> list[WeightConverter]:
    """Build Transformers ``WeightConverter`` rules for both MoT QKV branches."""
    converters: list[WeightConverter] = []
    for branch, source_suffix in (("und", ""), ("gen", "_moe_gen")):
        for kind in ("weight", "bias"):
            converters.append(
                WeightConverter(
                    source_patterns=[
                        f"self_attn.{component}_proj{source_suffix}.{kind}" for component in _QKV_COMPONENTS
                    ],
                    target_patterns=f"self_attn.qkv_proj_{branch}.{kind}",
                    operations=[_ConcatenateQKV()],
                )
            )
    return converters


def register_accelerated_qkv_conversion_mapping() -> None:
    """Register the fused-QKV converters for :class:`BagelQwen2MoT`.

    The module keeps one fused ``qkv_proj_{und,gen}`` projection per MoT branch
    while the released checkpoint stores split ``q``/``k``/``v`` keys, so the
    converter is registered on the class name that the load/export path walks.
    """
    register_checkpoint_conversion_mapping(
        "BagelQwen2MoT",
        _qkv_weight_converters(),
        overwrite=True,
    )


class BagelQwen2MoTCheckpointTensorConverter:
    """Stream legacy Q/K/V tensors into accelerated combined runtime parameters.

    VeOmni's ``load_model_weights`` assigns tensors directly instead of calling
    ``load_state_dict``, so the PyTorch pre-hook cannot perform this merge.
    """

    def __init__(self) -> None:
        self._pending: dict[tuple[str, str, str], dict[str, torch.Tensor]] = {}

    def can_handle(self, name: str) -> bool:
        return _QKV_CHECKPOINT_RE.fullmatch(name) is not None

    def convert(self, name: str, tensor: torch.Tensor) -> ConvertedCheckpointTensor | None:
        """Buffer split Q/K/V tensors and emit the fused ``qkv_proj_{und,gen}`` tensor once complete."""
        match = _QKV_CHECKPOINT_RE.fullmatch(name)
        if match is None:
            return ConvertedCheckpointTensor(name=name, tensor=tensor)

        projection = match.group("projection")
        component = projection[0]
        branch = "gen" if projection.endswith("_moe_gen") else "und"
        group_key = (match.group("prefix"), branch, match.group("kind"))
        group = self._pending.setdefault(group_key, {})
        if component in group:
            raise ValueError(f"Duplicate BAGEL QKV checkpoint tensor: {name}.")
        group[component] = tensor
        if group.keys() != set(_QKV_COMPONENTS):
            return None

        self._pending.pop(group_key)
        combined = torch.cat([group[component] for component in _QKV_COMPONENTS], dim=0)
        prefix, branch, kind = group_key
        return ConvertedCheckpointTensor(
            name=f"{prefix}qkv_proj_{branch}.{kind}",
            tensor=combined,
        )

    def finalize(self) -> list[ConvertedCheckpointTensor]:
        """Verify no partial QKV groups remain buffered at the end of checkpoint loading."""
        if self._pending:
            incomplete = ", ".join(
                f"{prefix}qkv_proj_{branch}.{kind}" for prefix, branch, kind in sorted(self._pending)
            )
            raise ValueError(f"Incomplete BAGEL QKV checkpoint groups: {incomplete}.")
        return []

    def export_weights(self, model: torch.nn.Module) -> Generator[tuple[str, torch.Tensor]]:
        """Export model parameters in HF checkpoint format with fused ``qkv_proj_{und,gen}`` split into ``{q,k,v}_proj``."""
        base_model = model
        while isinstance(getattr(base_model, "module", None), torch.nn.Module):
            base_model = base_model.module
        config = base_model.config
        head_dim = config.hidden_size // config.num_attention_heads
        split_sizes = (
            config.num_attention_heads * head_dim,
            config.num_key_value_heads * head_dim,
            config.num_key_value_heads * head_dim,
        )
        for name, tensor in export_weights(base_model):
            if tensor.dtype == torch.float32:
                tensor = tensor.to(torch.bfloat16)
            match = _QKV_FUSED_RE.fullmatch(name)
            if match is None:
                yield name, tensor
                continue
            prefix = match.group("prefix")
            fused = match.group("fused")
            kind = match.group("kind")
            for target_proj, chunk in zip(_QKV_BRANCH_TARGETS[fused], tensor.split(split_sizes, dim=0), strict=True):
                yield f"{prefix}{target_proj}.{kind}", chunk.clone()
