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

"""Qwen4 Per-Layer Embedding (PLE) n-gram lookup table module for SeedOmni.

Separates the ~41 GB (BF16) checkpoint-native 128-shard n-gram lookup tables
from the 40-layer ``qwen4_llm`` backbone so they can be independently frozen,
offloaded, or sharded with persistent 2D ``ple_fsdp × ple`` parallelism.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from veomni.distributed.parallel_state import get_parallel_state
from veomni.distributed.sequence_parallel import slice_input_tensor, sp_pad
from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextNGramEmbedding,
    _build_layer_multipliers,
)

from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem
from ...base.llm_packing import item_token_len
from ...module_modeling_base import PretrainedOmniModule
from ..carrier import (
    QWEN4_INPUT_IDS,
    QWEN4_PLE_EMBEDS,
    get_infer_state,
    get_training_meta_anchor,
)
from .configuration import Qwen4PLEConfig
from .parallel_plan import create_qwen4_ple_checkpoint_tensor_converter, get_ple_parallel_plan


def _extract_sample_token_ids(
    sample: List[ConversationItem],
    *,
    image_token_id: int,
    video_token_id: int,
    eos_token_id: int,
) -> List[int]:
    """Reconstruct the exact flat token ID stream for one conversation sample."""
    ids: List[int] = []
    for part in sample:
        if part.is_dummy:
            continue
        if part.type == "text":
            raw = part.meta.get(QWEN4_INPUT_IDS)
            if (
                raw is None
                and isinstance(part.value, torch.Tensor)
                and part.value.dtype
                in (
                    torch.int32,
                    torch.int64,
                    torch.long,
                )
            ):
                raw = part.value
            if raw is None:
                raise ValueError(
                    f"qwen4_ple: text ConversationItem carries neither meta[{QWEN4_INPUT_IDS!r}] nor integer value."
                )
            ids.extend(raw.reshape(-1).tolist())
        elif part.type == "image":
            ids.extend([image_token_id] * item_token_len(part))
        elif part.type == "video":
            ids.extend([video_token_id] * item_token_len(part))
        else:
            ids.extend([eos_token_id] * item_token_len(part))
    return ids


def _infer_carrier_embed_dtype(conversations: List[List[ConversationItem]], fallback: torch.dtype) -> torch.dtype:
    for sample in conversations:
        for part in sample:
            if not part.is_dummy and isinstance(part.value, torch.Tensor) and part.value.is_floating_point():
                return part.value.dtype
    return fallback


class InferenceMixin:
    """Streaming FSM ``generate`` + ``rollback`` for Qwen4 PLE n-gram lookup."""

    config: Qwen4PLEConfig

    def reset_local_inference_state(self) -> None:
        self._token_history: List[int] = []

    def reset_global_inference_state(self) -> None:
        self.reset_local_inference_state()

    def _eos_id(self) -> int:
        eos = self.config.eos_token_id
        return int(eos[0] if isinstance(eos, list) else eos)

    def _lookup_streaming(
        self,
        new_tokens: List[int],
        *,
        output_dtype: torch.dtype,
    ) -> Dict[int, torch.Tensor]:
        """Compute PLE embeddings for ``new_tokens`` given ``self._token_history`` and append them."""
        if not new_tokens:
            return {}
        context_len = max(0, self.config.ngram_size - 1)
        eos_id = self._eos_id()
        if context_len > 0:
            hist = self._token_history[-context_len:]
            if len(hist) < context_len:
                hist = [eos_id] * (context_len - len(hist)) + hist
            window = hist + new_tokens
        else:
            window = list(new_tokens)

        k = len(new_tokens)
        window_tensor = torch.tensor([window], dtype=torch.long, device=self.device)
        full_ple = self.forward(input_ids=window_tensor, output_dtype=output_dtype)["ple_embeddings_by_layer"]
        ple_by_layer = {layer_idx: full_out[:, -k:, :].contiguous() for layer_idx, full_out in full_ple.items()}

        self._token_history.extend(int(t) for t in new_tokens)
        return ple_by_layer

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if not conversation_list:
            return {"conversation_list": conversation_list}
        state = get_infer_state(conversation_list)
        if state.get("text_done"):
            return {"conversation_list": conversation_list}

        out_dtype = _infer_carrier_embed_dtype([conversation_list], fallback=self.dtype)
        if not self._token_history:
            new_tokens = _extract_sample_token_ids(
                conversation_list,
                image_token_id=self.config.image_token_id,
                video_token_id=self.config.video_token_id,
                eos_token_id=self._eos_id(),
            )
        else:
            new_tokens = [int(t) for t in state.get("pending_token_ids", [])]

        state["ple_embeddings_by_layer"] = self._lookup_streaming(new_tokens, output_dtype=out_dtype)
        return {"conversation_list": conversation_list}

    def rollback(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Pop ``state['rollback_tokens']`` rejected speculative tokens from n-gram history."""
        del kwargs
        if not conversation_list:
            return {"conversation_list": conversation_list}
        state = get_infer_state(conversation_list)
        if state.get("text_done"):
            return {"conversation_list": conversation_list}
        n = int(state.get("rollback_tokens", 0))
        if n > 0:
            if n > len(self._token_history):
                raise RuntimeError(
                    f"qwen4_ple.rollback({n}) exceeds current token history length ({len(self._token_history)})."
                )
            del self._token_history[-n:]
        return {"conversation_list": conversation_list}


class TrainingMixin(TrainingModuleMixin):
    config: Qwen4PLEConfig
    device: torch.device

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None
        self._sp_own_len: Optional[int] = None

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: Optional[List[List[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        self._conversation_carrier = conversation_list
        eos_id = self.config.eos_token_id
        eos_id = int(eos_id[0] if isinstance(eos_id, list) else eos_id)

        flat_ids: List[int] = []
        packed_seq_lens: List[int] = []
        cu_seqlens: List[int] = [0]
        for sample in conversation_list or []:
            s_ids = _extract_sample_token_ids(
                sample,
                image_token_id=self.config.image_token_id,
                video_token_id=self.config.video_token_id,
                eos_token_id=eos_id,
            )
            if not s_ids:
                continue
            flat_ids.extend(s_ids)
            packed_seq_lens.append(len(s_ids))
            cu_seqlens.append(cu_seqlens[-1] + len(s_ids))

        self.metric_meter_set_seqlens("forward", packed_seq_lens)
        output_dtype = _infer_carrier_embed_dtype(conversation_list or [], fallback=self.dtype)

        input_ids = torch.tensor([flat_ids], dtype=torch.long, device=self.device)
        ps = get_parallel_state()
        if ps.sp_enabled and ps.sp_size > 1:
            total_len = input_ids.shape[1]
            self._sp_own_len = total_len
            input_ids = sp_pad(input_ids, dim=1, pad_value=eos_id)
            padded_total = input_ids.shape[1]
            if padded_total > total_len:
                pad_len = padded_total - total_len
                packed_seq_lens.append(pad_len)
                cu_seqlens.append(padded_total)
            input_ids = slice_input_tensor(input_ids, dim=1, padding=False, group=ps.sp_group)
        else:
            self._sp_own_len = None

        cu_seq_lens_q = torch.tensor(cu_seqlens, dtype=torch.int32, device=self.device)
        return {
            "input_ids": input_ids,
            "cu_seq_lens_q": cu_seq_lens_q,
            "packed_seq_lens": packed_seq_lens,
            "output_dtype": output_dtype,
        }

    @post_forward("forward")
    def forward_post(
        self,
        ple_embeddings_by_layer: Dict[int, torch.Tensor],
    ) -> Dict[str, Any]:
        conversation = self._conversation_carrier
        self._conversation_carrier = None
        self._sp_own_len = None
        anchor = get_training_meta_anchor(conversation)
        anchor[QWEN4_PLE_EMBEDS] = ple_embeddings_by_layer
        return {"conversation_list": conversation}


class Qwen4PLEModule(TrainingMixin, MetricMeterMixin, BaseMixin, InferenceMixin, PretrainedOmniModule):
    """Separated Qwen4 Per-Layer Embedding (PLE) n-gram lookup module."""

    config_class = Qwen4PLEConfig
    base_model_prefix = "qwen4_ple"
    main_input_name = "input_ids"
    supports_sp_sharded_handoff = True
    _no_split_modules = ["Qwen4ExpTextNGramEmbedding"]

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        return attn_implementation

    def __init__(self, config: Qwen4PLEConfig):
        super().__init__(config)
        self.config: Qwen4PLEConfig = config
        self.ple_embeddings = nn.ModuleDict(
            {
                str(layer_idx): Qwen4ExpTextNGramEmbedding(
                    config,
                    config.ple_embed_dim,
                    layer_idx=layer_idx,
                    ple_layer_index=ple_idx,
                )
                for ple_idx, layer_idx in enumerate(config.zero_indexed_ple_layer_ids)
            }
        )
        self._token_history: List[int] = []
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        if isinstance(module, Qwen4ExpTextNGramEmbedding):
            module.layer_multipliers.copy_(
                _build_layer_multipliers(
                    module.unigram_vocab_size, module.ngram_size, module.ple_layer_index, module.seed
                )
            )
            module.ngram_heads_vocab_sizes.copy_(torch.tensor(module.head_vocab_sizes, dtype=torch.long))
            module.ngram_heads_offsets.copy_(torch.tensor(module.head_offsets, dtype=torch.long))

    def get_parallel_plan(self):
        return get_ple_parallel_plan()

    @staticmethod
    def _create_checkpoint_tensor_converter(model: PretrainedOmniModule):
        return create_qwen4_ple_checkpoint_tensor_converter(model)

    def apply_frozen_dtype(self) -> None:
        """Apply ``config.frozen_dtype`` to frozen PLE parameters (safe after ``model.float()`` and on DTensors)."""
        if not self.config.freeze or self.config.frozen_dtype is None:
            return
        target = getattr(torch, self.config.frozen_dtype)
        for param in self.parameters():
            if param.dtype != target:
                # Swap implementation so DTensor local shards also adopt the target dtype.
                converted = torch.nn.Parameter(param.to(dtype=target), requires_grad=False)
                if hasattr(param, "spec_info"):
                    converted.spec_info = param.spec_info
                torch.utils.swap_tensors(param, converted)

    def freeze_model(self) -> None:
        if not self.config.freeze:
            return
        self.requires_grad_(False)
        for param in self.parameters():
            param.grad = None
        self.apply_frozen_dtype()

    def post_parallelize_model(self) -> None:
        """Reapply ``frozen_dtype`` after parallelization/loading in case mixed precision upcast to FP32."""
        self.apply_frozen_dtype()

    def estimate_flops(self, seqlens: List[int]) -> float:
        # Pure table lookup; negligible FLOPs compared to backbone matmuls.
        del seqlens
        return 0.0

    def forward(
        self,
        input_ids: torch.Tensor,
        cu_seq_lens_q: Optional[torch.Tensor] = None,
        packed_seq_lens: Optional[List[int]] = None,
        output_dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, Any]:
        ple_by_layer: Dict[int, torch.Tensor] = {}
        for layer_key, table in self.ple_embeddings.items():
            ple_by_layer[int(layer_key)] = table(
                input_ids,
                past_key_values=None,
                output_dtype=output_dtype or self.dtype,
                cu_seq_lens_q=cu_seq_lens_q,
                packed_seq_lens=packed_seq_lens,
            )
        return {"ple_embeddings_by_layer": ple_by_layer}


__all__ = ["Qwen4PLEModule"]
