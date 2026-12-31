"""BAGEL Qwen2 MoT backbone."""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import BlockMask
from torch.nn.functional import scaled_dot_product_attention
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
from transformers.utils import ModelOutput

from veomni.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from veomni.distributed.sequence_parallel import gather_outputs, slice_input_tensor, sp_pad
from veomni.models.transformers.qwen2.modeling_qwen2 import Qwen2MLP, Qwen2RMSNorm
from veomni.ops import VeomniOp
from veomni.ops.mask import MagiAttentionMask
from veomni.utils.device import IS_CUDA_AVAILABLE, get_device_type

from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem, iter_desired_items
from ...module_modeling_base import PretrainedOmniModule
from ..sources import (
    BAGEL_CONTEXT_KEY,
    BAGEL_FLOW_HIDDEN,
    BAGEL_FLOW_QUERY,
    BAGEL_FLOW_VELOCITY,
    BAGEL_PHASE_KEY,
    BAGEL_SIGLIP_CONTEXT,
    BAGEL_START_TOKEN,
    BAGEL_VAE_CONTEXT,
    bagel_context,
    bagel_phase,
    get_tail_phase_item,
)
from .checkpoint_conversion import (
    BagelQwen2MoTCheckpointTensorConverter,
    combine_qkv_state_dict_pre_hook,
    register_qkv_conversion_mapping,
)
from .configuration import BagelQwen2MoTConfig
from .generation_state import MotGenerationState
from .masking import (
    build_mot_block_mask,
    build_mot_magi_mask,
    build_mot_sdpa_mask,
    pad_mot_attention_metadata,
)
from .processing import PackedConversation, PackedSpan, preprocess_mot_inputs


# Emitted when prompt prefill ends on an assistant start token. infer_gen uses it
# to sample a planning span before denoising. infer_und also prefills that token
# and ignores this signal, falling through to its own text loop.
SIGNAL_THINK = "think"


_FLEX_ATTN_IMPLEMENTATIONS = frozenset({"flex_attention", "veomni_flex_attention"})


class InferenceMixin:
    """FSM ``generate`` / serial denoise / velocity-collection — HF ``GenerationMixin`` analog.

    Listed *before* :class:`BagelQwen2MoTCore` (and therefore before
    :class:`~...module_modeling_base.PretrainedOmniModule`): the pretrained
    base ships a no-op ``reset_local_inference_state``, and MRO resolves
    left-to-right — put second, that no-op would shadow the real one below.
    """

    def forward_inference(
        self,
        packed_query_sequence: torch.Tensor,
        query_lens: torch.Tensor,
        packed_query_position_ids: torch.Tensor,
        packed_query_indexes: torch.Tensor,
        past_key_values: Optional["NaiveCache"] = None,
        key_values_lens: Optional[torch.Tensor] = None,
        packed_key_value_indexes: Optional[torch.Tensor] = None,
        update_past_key_values: bool = True,
        is_causal: bool = True,
        mode: str = "und",
        packed_attention_metadata: Optional[torch.Tensor] = None,
        packed_vae_token_indexes: Optional[torch.Tensor] = None,
        packed_text_indexes: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Run one packed inference step through the MoT backbone and return hidden states and KV cache."""
        call_kwargs: Dict[str, Any] = {
            "packed_query_sequence": packed_query_sequence,
            "query_lens": query_lens,
            "packed_query_position_ids": packed_query_position_ids,
            "packed_query_indexes": packed_query_indexes,
            "past_key_values": past_key_values,
            "key_values_lens": key_values_lens,
            "packed_key_value_indexes": packed_key_value_indexes,
            "update_past_key_values": update_past_key_values,
            "is_causal": is_causal,
            "mode": mode,
            "packed_attention_metadata": packed_attention_metadata,
        }

        is_gen = _check_packed_inference_mode(mode)
        if is_gen:
            call_kwargs["packed_vae_token_indexes"] = packed_vae_token_indexes
            call_kwargs["packed_text_indexes"] = packed_text_indexes

        output = self.model.forward_packed_inference(**call_kwargs)

        return {
            "hidden_states": output.packed_query_sequence,
            "past_key_values": output.past_key_values,
        }

    def reset_local_inference_state(self) -> None:
        self._generation_state.reset()

    def generate(
        self,
        conversation_list: list[ConversationItem] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Prefill prompt caches or decode the next understanding token in the generation FSM."""
        del kwargs
        if conversation_list is None:
            raise ValueError("BAGEL Qwen2-MoT generate requires conversation_list.")

        generation_kwargs = generation_kwargs or {}
        tail = conversation_list[-1]
        is_start_token = bagel_phase(tail) == BAGEL_START_TOKEN
        # Prefill the full conversation_list (including the assistant start token
        # on understanding requests). The first text_ar pass returns the prefilled
        # start-token hidden state; subsequent AR steps decode the tail output item.
        if self._generation_state.main.cache is None or tail.type != "output":
            hidden_states = self._prefill_prompt(conversation_list, generation_kwargs)
            if is_start_token:
                if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
                    hidden_states = hidden_states.squeeze(0)
                if hidden_states.dim() != 2:
                    raise ValueError(
                        f"BAGEL Qwen2-MoT expected packed hidden states, got {tuple(hidden_states.shape)}."
                    )
                tail.type = "output"
                tail.value = hidden_states[-1:].contiguous()
            outputs = {"conversation_list": conversation_list}
            if is_start_token:
                outputs[FSM_SIGNAL_KEY] = SIGNAL_THINK
            return outputs

        if is_start_token:
            tail.meta.pop(BAGEL_PHASE_KEY, None)
            return {"conversation_list": conversation_list}

        hidden_states = self._decode_next_token(conversation_list)
        if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
            hidden_states = hidden_states.squeeze(0)
        if hidden_states.dim() != 2:
            raise ValueError(f"BAGEL Qwen2-MoT expected packed hidden states, got {tuple(hidden_states.shape)}.")
        tail.value = hidden_states[-1:].contiguous()
        return {"conversation_list": conversation_list}

    def commit_generated_text(
        self,
        conversation_list: list[ConversationItem] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Append the finished assistant token embedding to the main KV cache.

        Text sampling seals that token as ``text`` when it emits ``text_done``,
        so the embed is not yet in the cache. Image denoising attends to this
        cache, including the closing ``<|im_end|>``.
        """
        del generation_kwargs, kwargs
        if not conversation_list:
            raise ValueError("BAGEL Qwen2-MoT commit_generated_text requires conversation_list.")
        tail = conversation_list[-1]
        if not torch.is_tensor(tail.value):
            raise ValueError("BAGEL Qwen2-MoT commit_generated_text expects the tail to hold a token embedding.")
        sealed_type = tail.type
        tail.type = "output"
        try:
            self._decode_next_token(conversation_list)
        finally:
            tail.type = sealed_type
        return {"conversation_list": conversation_list}

    def _prepare_denoise_query(
        self,
        conversation_list: list[ConversationItem] | None,
        generation_kwargs: dict[str, Any] | None,
    ) -> tuple[ConversationItem, torch.Tensor]:
        """Validate CFG parameters and extract the tail ``flow_query`` tensor."""
        if conversation_list is None:
            raise ValueError("BAGEL Qwen2-MoT denoise_branch requires conversation_list.")

        self._generation_state.validate_cfg_request(generation_kwargs or {})
        self._generation_state.main.require_ready()
        tail = get_tail_phase_item(conversation_list, BAGEL_FLOW_QUERY)
        if tail is None or not torch.is_tensor(tail.value):
            raise ValueError(f"BAGEL Qwen2-MoT denoise branch requires an output in phase {BAGEL_FLOW_QUERY!r}.")

        query = tail.value
        if query.dim() == 3 and query.shape[0] == 1:
            query = query.squeeze(0)
        if query.dim() != 2:
            raise ValueError(f"BAGEL Qwen2-MoT denoise branch expects rank-2 query tensor, got {tuple(query.shape)}.")
        if int(query.shape[-1]) != int(self.config.hidden_size):
            raise ValueError(
                "BAGEL Qwen2-MoT denoise branch hidden-size mismatch: "
                f"got {query.shape[-1]}, expected {self.config.hidden_size}."
            )
        if int(query.shape[0]) < 3:
            raise ValueError("BAGEL Qwen2-MoT denoise query must include start/end marker embeddings.")
        return tail, query

    def denoise_branch(
        self,
        conversation_list: list[ConversationItem] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run one stacked CFG denoise forward across all active branches."""
        del kwargs
        tail, query = self._prepare_denoise_query(conversation_list, generation_kwargs)
        inputs = self._generation_state.preprocess_parallel_denoise_inputs(
            query,
            generation_kwargs or {},
            timestep=tail.meta.get("timestep"),
            empty_cache_factory=self._new_empty_cache,
            device=self.device,
            dtype=self.dtype,
        )
        outputs = self.forward_inference(
            **inputs,
            update_past_key_values=False,
            is_causal=False,
            mode="gen",
        )
        tail.meta[BAGEL_PHASE_KEY] = BAGEL_FLOW_HIDDEN
        tail.value = outputs["hidden_states"].to(device=self.device, dtype=self.dtype)
        return {"conversation_list": conversation_list}

    def collect_velocity(
        self,
        conversation_list: list[ConversationItem] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Strip marker rows from ``flow_velocity`` and apply CFG combination."""
        del kwargs
        if conversation_list is None:
            raise ValueError("BAGEL Qwen2-MoT collect_velocity requires conversation_list.")

        self._generation_state.validate_cfg_request(generation_kwargs or {})
        tail = get_tail_phase_item(conversation_list, BAGEL_FLOW_VELOCITY)
        if tail is None or not torch.is_tensor(tail.value):
            raise ValueError(
                f"BAGEL Qwen2-MoT velocity collection requires an output in phase {BAGEL_FLOW_VELOCITY!r}."
            )

        velocity = tail.value
        if velocity.dim() == 3 and velocity.shape[0] == 1:
            velocity = velocity.squeeze(0)
        if velocity.dim() != 2:
            raise ValueError(
                f"BAGEL Qwen2-MoT velocity collection expects rank-2 velocity, got {tuple(velocity.shape)}."
            )

        # Restore branch identity from the layout recorded by denoise_branch,
        # strip marker rows, and replace the stacked tensor with guided velocity.
        tail.value = self._generation_state.collect_velocity(
            velocity,
            generation_kwargs or {},
            device=self.device,
            dtype=self.dtype,
        )
        return {"conversation_list": conversation_list}

    def _prefill_prompt(
        self,
        conversation_list: list[ConversationItem],
        generation_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        """Pack and prefill the main prompt and optional CFG branch caches."""
        main_packed = preprocess_mot_inputs(
            [conversation_list],
            device=self.device,
            dtype=self.dtype,
            hidden_size=int(self.config.hidden_size),
        )
        if main_packed is None:
            raise ValueError("BAGEL Qwen2-MoT generate requires at least one embedded text/image item.")

        state = self._generation_state
        state.main.reset()
        state.cfg_text.reset()
        state.cfg_img.reset()

        # Text CFG reuses the latest valid prefix of the main prompt: its cache
        # boundary is before a text span and after an image span.
        cfg_text_slice, cfg_text_next_position_id = self._cfg_text_prefix_slice(main_packed)
        use_cfg_img = state.cfg_img_requested(generation_kwargs)

        # Image CFG keeps logical text spans only. Inspect the grouped spans so
        # marker tokens belonging to image triplets are not treated as text.
        cfg_img_items = []
        if use_cfg_img:
            cfg_img_items = [item for span in main_packed.spans if self._is_cfg_text_span(span) for item in span.items]

        # Pack main and cfg_img as independent logical documents. The attention
        # metadata prevents cross-document attention inside the Flex kernel.
        packed = main_packed
        if cfg_img_items:
            packed = preprocess_mot_inputs(
                [conversation_list, cfg_img_items],
                device=self.device,
                dtype=self.dtype,
                hidden_size=int(self.config.hidden_size),
            )
            if packed is None:
                raise RuntimeError("BAGEL Qwen2-MoT CFG prompt packing produced no tokens.")

        main_length = sum(main_packed.sample_splits[0])
        total_length = int(packed.packed_sequence.shape[0])
        main_slice = slice(0, main_length)
        cfg_img_slice = slice(main_length, total_length)

        # This is a fresh-cache prefill: forward_inference allocates the cache,
        # while packed attention metadata selects FlexAttention.
        outputs = self.forward_packed_prefill(packed)
        packed_cache = outputs["past_key_values"]

        # Detach main and cfg_img from the temporary packed cache allocation.
        # cfg_text is a read-only prefix view of main and can share its storage.
        main_cache = self._slice_prefill_cache(packed_cache, main_slice, clone=True)
        cfg_text_cache = self._slice_prefill_cache(main_cache, cfg_text_slice, clone=False)

        state.main.install_cache(
            cache=main_cache,
            cache_len=main_length,
            next_position_id=self._next_position_id(packed.packed_position_ids[main_slice]),
            device=self.device,
        )
        state.cfg_text.install_cache(
            cache=cfg_text_cache,
            cache_len=cfg_text_slice.stop,
            next_position_id=cfg_text_next_position_id,
            device=self.device,
        )
        if use_cfg_img:
            cfg_img_cache = self._slice_prefill_cache(packed_cache, cfg_img_slice, clone=True)
            state.cfg_img.install_cache(
                cache=cfg_img_cache,
                cache_len=cfg_img_slice.stop - cfg_img_slice.start,
                next_position_id=self._next_position_id(packed.packed_position_ids[cfg_img_slice]),
                device=self.device,
            )

        # cfg_img is an auxiliary packed document; graph consumers should only
        # observe hidden states from the main prompt.
        hidden_states = outputs["hidden_states"]
        if int(hidden_states.shape[0]) != total_length:
            raise RuntimeError(
                "BAGEL Qwen2-MoT FlexAttention prefill returned an unexpected sequence length: "
                f"expected {total_length}, got {hidden_states.shape[0]}."
            )
        return hidden_states[main_slice]

    def forward_packed_prefill(self, packed: PackedConversation) -> dict[str, Any]:
        """Run one fresh-cache Flex prefill over all logical documents."""
        total_length = int(packed.packed_sequence.shape[0])
        document_lens = [sum(split_lens) for split_lens in packed.sample_splits]
        query_lens = torch.tensor(document_lens, device=self.device, dtype=torch.int32)

        # A packed prefill may contain both understanding and generation expert
        # tokens even though it executes as one model forward.
        packed_gen_token_indexes = torch.nonzero(
            packed.packed_token_type_ids == 1,
            as_tuple=False,
        ).flatten()
        mode = "gen" if int(packed_gen_token_indexes.numel()) > 0 else "und"
        call_kwargs: dict[str, Any] = {
            "packed_query_sequence": packed.packed_sequence,
            "query_lens": query_lens,
            "packed_query_position_ids": packed.packed_position_ids,
            "packed_query_indexes": torch.arange(total_length, device=self.device, dtype=torch.long),
            "update_past_key_values": True,
            "is_causal": False,
            "mode": mode,
            "packed_attention_metadata": packed.packed_attention_metadata,
        }
        if mode == "gen":
            call_kwargs["packed_text_indexes"] = torch.nonzero(
                packed.packed_token_type_ids == 0,
                as_tuple=False,
            ).flatten()
            call_kwargs["packed_vae_token_indexes"] = packed_gen_token_indexes
        return self.forward_inference(**call_kwargs)

    def _decode_next_token(self, conversation_list: list[ConversationItem]) -> torch.Tensor:
        """Run one AR decode step against the cached ``main`` prompt context."""
        # AR has one query token and an existing contiguous cache, so the
        # dedicated FlashAttention path is preferable to rebuilding a packed mask.
        main_context = self._generation_state.main
        main_context.require_ready()
        tail = conversation_list[-1]
        if tail.type != "output":
            raise ValueError(f"BAGEL Qwen2-MoT decode expects tail output item, got {tail.type!r}.")

        packed_query_sequence = tail.value
        if not torch.is_tensor(packed_query_sequence):
            raise ValueError("BAGEL Qwen2-MoT decode expects tail output.value to be an embedding tensor.")
        if packed_query_sequence.dim() == 3 and packed_query_sequence.shape[0] == 1:
            packed_query_sequence = packed_query_sequence.squeeze(0)
        if packed_query_sequence.dim() != 2:
            raise ValueError(
                f"BAGEL Qwen2-MoT expected tail output embedding rank 2, got {tuple(packed_query_sequence.shape)}."
            )
        packed_query_sequence = packed_query_sequence[-1:].contiguous().to(device=self.device, dtype=self.dtype)

        query_lens, packed_query_indexes, packed_position_ids = main_context.packed_query_args(
            1,
            device=self.device,
        )
        outputs = self.forward_inference(
            packed_query_sequence=packed_query_sequence,
            query_lens=query_lens,
            packed_query_position_ids=packed_position_ids,
            packed_query_indexes=packed_query_indexes,
            past_key_values=main_context.cache,
            key_values_lens=main_context.key_values_lens,
            packed_key_value_indexes=main_context.packed_key_value_indexes,
            update_past_key_values=True,
            is_causal=True,
            mode="und",
        )
        main_context.append_packed_query(
            cache=outputs["past_key_values"],
            query_lens=query_lens,
            device=self.device,
        )

        return outputs["hidden_states"]

    def _cfg_text_prefix_slice(self, packed: PackedConversation) -> tuple[slice, torch.Tensor]:
        """Compute the ``main`` cache prefix slice and next position ID for text CFG."""
        # Moving across an image keeps the image in text-CFG conditioning;
        # encountering text moves the boundary to just before that text span.
        prefix_end = 0
        next_position_id = torch.zeros(1, device=self.device, dtype=torch.long)
        for span in packed.spans:
            span_end = span.start + span.length
            if span.item.type == "text":
                # The assistant ``<|im_start|>`` opens the planning span. Official
                # text CFG is snapshotted before the user caption, so this token
                # must not pull the boundary forward onto that caption.
                if not self._is_cfg_text_span(span):
                    continue
                prefix_end = span.start
                next_position_id = packed.packed_position_ids[span.start].reshape(1)
            elif span.item.type == "image":
                prefix_end = span_end
                next_position_id = self._next_position_id(packed.packed_position_ids[:span_end])
        return slice(0, prefix_end), next_position_id

    @staticmethod
    def _is_cfg_text_span(span: PackedSpan) -> bool:
        """Text that participates in CFG. The generation start token does not."""
        return span.item.type == "text" and bagel_phase(span.item) != BAGEL_START_TOKEN

    def _slice_prefill_cache(self, packed_cache: Any, rows: slice, *, clone: bool) -> Any:
        """Extract a row slice from ``packed_cache`` into a standalone ``NaiveCache``."""
        # main/cfg_img outlive the temporary packed cache and own their storage.
        # cfg_text is an immutable prefix of main, so it may use cheap views.
        cache = self._new_empty_cache()
        if rows.stop <= rows.start:
            return cache
        for layer_idx in cache.key_cache:
            key = packed_cache.key_cache[layer_idx][rows]
            value = packed_cache.value_cache[layer_idx][rows]
            cache.key_cache[layer_idx] = key.clone() if clone else key
            cache.value_cache[layer_idx] = value.clone() if clone else value
        return cache

    def _next_position_id(self, position_ids: torch.Tensor) -> torch.Tensor:
        """Return ``max(position_ids) + 1`` or ``0`` when ``position_ids`` is empty."""
        if int(position_ids.numel()) == 0:
            return torch.zeros(1, device=self.device, dtype=torch.long)
        return position_ids.max().reshape(1).to(device=self.device, dtype=torch.long) + 1

    def _new_empty_cache(self) -> Any:
        return NaiveCache(len(self.model.layers))


class TrainingMixin(TrainingModuleMixin):
    """Training-graph hooks — depends on :class:`BagelQwen2MoTCore` modeling APIs."""

    config: BagelQwen2MoTConfig
    device: torch.device
    dtype: torch.dtype

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: list[list[ConversationItem]] | None = None
        self._packed_training: PackedConversation | None = None
        self._sp_full_sequence_length: int | None = None
        self._validated_ulysses_size: int | None = None

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: list[list[ConversationItem]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Pack multimodal conversation items into MoT training tensors and slice for Ulysses SP."""
        del kwargs
        self._conversation_carrier = conversation_list
        self._packed_training = preprocess_mot_inputs(
            conversation_list,
            device=self.device,
            dtype=self.dtype,
            hidden_size=int(self.config.hidden_size),
        )
        if self._packed_training is None:
            raise ValueError(
                "BAGEL Qwen2-MoT forward requires a non-empty conversation_list with real tokens; "
                "got no packable tokens across the whole batch."
            )

        # Meter the full replicated batch before SP slices its packed sequence.
        self.metric_meter_set_seqlens(
            "forward",
            [int(sum(splits)) for splits in self._packed_training.sample_splits],
        )

        packed_sequence = self._fold_dummy_anchors(self._packed_training.packed_sequence, conversation_list)
        sequence_length = int(packed_sequence.shape[0])
        attention_metadata = self._packed_training.packed_attention_metadata
        expected_metadata_shape = (3, sequence_length)
        if tuple(attention_metadata.shape) != expected_metadata_shape:
            raise ValueError(
                "BAGEL Qwen2-MoT attention metadata must match the full packed sample: "
                f"expected {expected_metadata_shape}, got {tuple(attention_metadata.shape)}."
            )

        ps = get_parallel_state()
        if ps.sp_size == 1:
            self._sp_full_sequence_length = None
            return {
                "packed_sequence": packed_sequence,
                "packed_position_ids": self._packed_training.packed_position_ids,
                "packed_token_type_ids": self._packed_training.packed_token_type_ids,
                "packed_attention_metadata": attention_metadata,
            }

        if ps.cp_size != 1:
            raise ValueError(
                f"BAGEL Qwen2-MoT training supports Ulysses sequence parallelism only; got cp_size={ps.cp_size}."
            )
        if self._validated_ulysses_size != ps.ulysses_size:
            num_heads = int(self.config.num_attention_heads)
            num_key_value_heads = int(self.config.num_key_value_heads)
            if num_heads % ps.ulysses_size != 0:
                raise ValueError(
                    "BAGEL Qwen2-MoT attention heads must be divisible by "
                    f"ulysses_size: num_heads={num_heads}, ulysses_size={ps.ulysses_size}."
                )
            if num_key_value_heads % ps.ulysses_size != 0:
                raise ValueError(
                    "BAGEL Qwen2-MoT KV heads must be divisible by "
                    f"ulysses_size for native GQA: num_key_value_heads={num_key_value_heads}, "
                    f"ulysses_size={ps.ulysses_size}."
                )
            self._validated_ulysses_size = ps.ulysses_size

        # Tensor inputs are padded then sliced for Ulysses. Attention metadata
        # stays full because the Flex adapter reconstructs the full sequence
        # before building/using its BlockMask.
        self._sp_full_sequence_length = sequence_length
        packed_sequence = sp_pad(packed_sequence, dim=0, pad_value=0)
        packed_position_ids = sp_pad(self._packed_training.packed_position_ids, dim=0, pad_value=0)
        packed_token_type_ids = sp_pad(self._packed_training.packed_token_type_ids, dim=0, pad_value=-1)
        attention_metadata = pad_mot_attention_metadata(
            attention_metadata,
            padded_length=int(packed_sequence.shape[0]),
        )
        packed_sequence = slice_input_tensor(packed_sequence, dim=0, padding=False, group=ps.sp_group)
        packed_position_ids = slice_input_tensor(
            packed_position_ids,
            dim=0,
            padding=False,
            group=ps.sp_group,
        )
        packed_token_type_ids = slice_input_tensor(
            packed_token_type_ids,
            dim=0,
            padding=False,
            group=ps.sp_group,
        )

        return {
            "packed_sequence": packed_sequence,
            "packed_position_ids": packed_position_ids,
            "packed_token_type_ids": packed_token_type_ids,
            # FlexAttention's generic Ulysses adapter reconstructs the complete
            # padded sequence, so every rank keeps the same full metadata.
            "packed_attention_metadata": attention_metadata,
        }

    @post_forward("forward")
    def forward_post(self, hidden_states: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        """Gather SP sequence shards if active and scatter MoT hidden states onto carrier items."""
        del kwargs
        ps = get_parallel_state()
        if ps.sp_size > 1:
            if self._sp_full_sequence_length is None:
                raise RuntimeError("BAGEL Qwen2-MoT SP sequence length was not initialized.")
            hidden_states = gather_outputs(hidden_states, gather_dim=0, group=ps.sp_group)
            hidden_states = hidden_states.narrow(0, 0, self._sp_full_sequence_length)

        conversation = self._conversation_carrier
        packed = self._packed_training
        self._conversation_carrier = None
        self._packed_training = None
        self._sp_full_sequence_length = None

        for span in packed.spans:
            span_hidden = hidden_states[span.start : span.start + span.length].to(device=self.device)
            offset = 0
            for item, length in zip(span.items, span.lengths, strict=True):
                item.value = span_hidden[offset : offset + length]
                offset += length
        return {"conversation_list": conversation}

    def _fold_dummy_anchors(
        self,
        packed_sequence: torch.Tensor,
        conversation_list: list[list[ConversationItem]] | None,
    ) -> torch.Tensor:
        """Fold zero-valued FSDP dummy anchors from upstream SigLIP and flow encoders."""
        # Dummy encoder outputs must still touch MoT on ranks where another rank
        # has the real branch, otherwise FSDP sees different gradient buckets.
        anchor = packed_sequence.new_zeros(())
        has_anchor = False
        include_siglip_dummy, include_flow_dummy = self._has_valid_upstream_embeddings(conversation_list)

        for item in iter_desired_items(conversation_list or []):
            if not item.is_dummy or not torch.is_tensor(item.value):
                continue

            # The flow connector hands its embedded VAE placeholder on as an
            # ``output`` row; a VAE placeholder still of type ``image`` never
            # reached the flow connector and holds no MoT-width embedding.
            context = bagel_context(item)
            is_flow_dummy = item.type == "output" and context == BAGEL_VAE_CONTEXT
            if not is_flow_dummy and context != BAGEL_SIGLIP_CONTEXT:
                continue
            if is_flow_dummy and not include_flow_dummy:
                continue
            if context == BAGEL_SIGLIP_CONTEXT and not include_siglip_dummy:
                continue

            has_anchor = True
            anchor = (
                anchor
                + item.value.to(
                    device=packed_sequence.device,
                    dtype=packed_sequence.dtype,
                ).sum()
                * 0.0
            )

        if not has_anchor:
            return packed_sequence
        return packed_sequence + anchor

    def _has_valid_upstream_embeddings(
        self,
        conversation_list: list[list[ConversationItem]] | None,
    ) -> tuple[bool, bool]:
        """Return whether any rank in the distributed group has real SigLIP or flow embeddings."""
        has_siglip = int(
            self._has_valid_upstream_embedding(
                conversation_list,
                label="SigLIP",
                types=["image"],
                meta={BAGEL_CONTEXT_KEY: [BAGEL_SIGLIP_CONTEXT]},
            )
        )
        has_flow = int(
            self._has_valid_upstream_embedding(
                conversation_list,
                label="flow",
                types=["image"],
                meta={BAGEL_CONTEXT_KEY: [BAGEL_VAE_CONTEXT]},
                meta_keys=["flow_velocity_target"],
            )
        )

        if not dist.is_available() or not dist.is_initialized():
            return bool(has_siglip), bool(has_flow)
        flags = torch.tensor([has_siglip, has_flow], device=self.device, dtype=torch.int32)
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
        return bool(flags[0].item()), bool(flags[1].item())

    def _has_valid_upstream_embedding(
        self,
        conversation_list: list[list[ConversationItem]] | None,
        *,
        label: str,
        types: list[str],
        meta: dict[str, list[Any]] | None = None,
        meta_keys: list[str] | None = None,
    ) -> bool:
        """Check whether ``conversation_list`` contains a non-dummy rank-2 embedding matching the filter."""
        for item in iter_desired_items(
            conversation_list or [],
            types=types,
            exclude_roles=["system"],
            meta_keys=meta_keys,
            meta=meta,
        ):
            if item.is_dummy:
                continue
            value = item.value
            if not torch.is_tensor(value):
                continue
            if value.dim() == 3 and value.shape[0] == 1:
                value = value.squeeze(0)
            if value.dim() != 2:
                raise ValueError(
                    f"BAGEL Qwen2-MoT {label} alignment expects rank-2 embeddings, got {tuple(value.shape)}."
                )
            if int(value.shape[-1]) != int(self.config.hidden_size):
                raise ValueError(
                    f"BAGEL Qwen2-MoT {label} alignment hidden-size mismatch: "
                    f"got {value.shape[-1]}, expected {self.config.hidden_size}."
                )
            return True
        return False


class MeterMixin(MetricMeterMixin):
    """Per-module training meter for BAGEL's Qwen2-MoT backbone (transformer layers only)."""

    config: BagelQwen2MoTConfig

    def estimate_flops(self, seqlens: list[int]) -> float:
        """Estimate TFLOPs for the Qwen2-MoT transformer layers over ``seqlens``."""
        cfg = self.config
        hidden = cfg.hidden_size
        num_layers = cfg.num_hidden_layers
        num_heads = cfg.num_attention_heads
        num_kv_heads = cfg.num_key_value_heads
        # Attention uses head_dim = hidden // num_heads (see BagelQwen2MoTAttention).
        head_dim = hidden // num_heads

        # SwiGLU MLP (gate/up/down) + attention projections (q, o over num_heads;
        # k, v over num_kv_heads). Biases are O(hidden) → negligible, ignored.
        mlp_n = hidden * cfg.intermediate_size * 3
        attn_linear_n = hidden * head_dim * (num_heads * 2 + num_kv_heads * 2)
        dense_n = (mlp_n + attn_linear_n) * num_layers

        tokens = sum(seqlens)
        seqlen_sq = sum(s * s for s in seqlens)
        dense_flops = 6 * dense_n * tokens
        attn_flops = 12 * seqlen_sq * head_dim * num_heads * num_layers
        return (dense_flops + attn_flops) / 1e12


class BagelQwen2MoTCore(PretrainedOmniModule):
    """Shared weights, packed train/infer forward, and generation-state shell.

    The registered ``BagelQwen2MoT`` mixes its inference and training mixins
    onto this core. It is not registered on ``OMNI_*_REGISTRY`` itself.
    """

    config_class = BagelQwen2MoTConfig
    base_model_prefix = "bagel_qwen2_mot"
    main_input_name = "inputs_embeds"
    _no_split_modules = ["BagelQwen2MoTDecoderLayer"]
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flex_attn = True

    def __init__(self, config: BagelQwen2MoTConfig):
        super().__init__(config)
        self.model = BagelQwen2MoTBackbone(
            config,
            attention_cls=type(self).attention_cls,
            mlp_cls=type(self).mlp_cls,
            rms_norm_cls=type(self).rms_norm_cls,
        )
        self._generation_state = MotGenerationState()
        self.post_init()

    def forward(  # type: ignore[override]
        self,
        packed_sequence: torch.Tensor,
        packed_position_ids: torch.Tensor,
        packed_token_type_ids: torch.Tensor,
        packed_attention_metadata: torch.Tensor,
    ) -> Dict[str, Any]:
        packed_und_token_indexes = torch.nonzero(packed_token_type_ids == 0, as_tuple=False).flatten()
        packed_gen_token_indexes = torch.nonzero(packed_token_type_ids == 1, as_tuple=False).flatten()
        output = self.model(
            packed_sequence=packed_sequence,
            packed_position_ids=packed_position_ids,
            packed_attention_metadata=packed_attention_metadata,
            packed_und_token_indexes=packed_und_token_indexes,
            packed_gen_token_indexes=packed_gen_token_indexes,
        )
        return {"hidden_states": output.packed_query_sequence}


class BagelQwen2MoT(TrainingMixin, MeterMixin, InferenceMixin, BaseMixin, BagelQwen2MoTCore):
    """Unified BAGEL Qwen2-MoT module with fused QKV, packed training hooks, and stacked CFG denoise."""


class NaiveCache:
    """Official BAGEL packed KV cache."""

    def __init__(self, num_layers: int):
        self.key_cache = dict.fromkeys(range(num_layers))
        self.value_cache = dict.fromkeys(range(num_layers))


@dataclass
class BaseNavitOutputWithPast(ModelOutput):
    packed_query_sequence: torch.FloatTensor | None = None
    past_key_values: Optional[NaiveCache] = None


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
    *,
    rope_op: VeomniOp | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed RoPE dispatched through the instance-local ``VeomniOp``."""
    if rope_op is None:
        rope_op = VeomniOp("rope", "full", "eager")
    if unsqueeze_dim != 1:
        raise NotImplementedError("BAGEL packed fused RoPE requires unsqueeze_dim=1.")
    if q.ndim != 3 or k.ndim != 3 or cos.ndim != 2 or sin.ndim != 2:
        raise NotImplementedError(
            "BAGEL fused RoPE requires packed q/k tensors shaped [tokens, heads, head_dim] "
            "and cos/sin tensors shaped [tokens, head_dim]."
        )
    if not (q.shape[0] == k.shape[0] == cos.shape[0] == sin.shape[0]):
        raise ValueError("BAGEL packed q/k/cos/sin tensors must share the token dimension.")
    if not (q.shape[-1] == k.shape[-1] == cos.shape[-1] == sin.shape[-1]):
        raise NotImplementedError("Liger full RoPE does not support partial rotary dimensions.")

    # The shared full-RoPE kernels consume [batch, heads, sequence, head_dim]
    # for LLM-dtype arithmetic (whereas 3-D [S, H, D] triggers vision FP32 promotion).
    # BAGEL stores packed Q/K as [tokens, heads, head_dim], so adapt through
    # a synthetic batch dimension and restore the packed layout afterwards.
    q_embed, k_embed = rope_op(
        q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0),
        cos.unsqueeze(0),
        sin.unsqueeze(0),
        unsqueeze_dim=1,
    )
    return (
        q_embed.squeeze(0).transpose(0, 1).contiguous(),
        k_embed.squeeze(0).transpose(0, 1).contiguous(),
    )


def _sdpa_context(device: torch.device):
    """Pin mem-efficient SDPA on CUDA, matching official dense-train Bagel.

    Official 2D-mask training forces ``SDPBackend.EFFICIENT_ATTENTION`` so the
    dispatcher cannot pick MATH (OOM) or a newer CUDNN kernel. CPU/NPU keep the
    default dispatcher because Efficient is CUDA-only.
    """
    if IS_CUDA_AVAILABLE and device.type == get_device_type():
        return sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION])
    return nullcontext()


def _repeat_kv_heads(packed_states: torch.Tensor, num_query_heads: int) -> torch.Tensor:
    """Expand packed KV from ``[tokens, kv_heads, dim]`` to query heads.

    Official dense-train Bagel repeats KV before Efficient SDPA. The CUDA
    Efficient kernel does not accept ``enable_gqa`` with a 2D mask.
    """
    num_kv_heads = int(packed_states.shape[1])
    if num_kv_heads == num_query_heads:
        return packed_states
    if num_query_heads % num_kv_heads != 0:
        raise ValueError(
            "BAGEL Qwen2-MoT GQA requires query heads divisible by KV heads: "
            f"num_query_heads={num_query_heads}, num_kv_heads={num_kv_heads}."
        )
    groups = num_query_heads // num_kv_heads
    packed_states = packed_states[:, :, None, :].repeat(1, 1, groups, 1)
    return packed_states.reshape(-1, num_query_heads, packed_states.shape[-1])


def _sdpa_packed_attention(
    packed_query_states: torch.Tensor,
    packed_key_states: torch.Tensor,
    packed_value_states: torch.Tensor,
    *,
    attention_mask: Optional[torch.Tensor] = None,
    is_causal: bool = False,
    cu_seq_lens_q: Optional[torch.Tensor] = None,
    cu_seq_lens_k: Optional[torch.Tensor] = None,
    scale: float,
    enable_gqa: bool,
) -> torch.Tensor:
    """Packed SDPA returning ``[tokens, heads, head_dim]``.

    The 2D-mask path pins Efficient SDPA on CUDA. The varlen / ``is_causal``
    path is left unpinned: official inference uses ``flash_attn_varlen``, not
    Efficient.
    """
    if packed_query_states.shape[0] == 0:
        return packed_query_states.new_zeros(packed_query_states.shape)

    if attention_mask is not None:
        if enable_gqa:
            num_query_heads = int(packed_query_states.shape[1])
            packed_key_states = _repeat_kv_heads(packed_key_states, num_query_heads)
            packed_value_states = _repeat_kv_heads(packed_value_states, num_query_heads)
        query = packed_query_states.transpose(0, 1).unsqueeze(0)
        key = packed_key_states.transpose(0, 1).unsqueeze(0)
        value = packed_value_states.transpose(0, 1).unsqueeze(0)
        with _sdpa_context(packed_query_states.device):
            output = scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
                scale=scale,
            )
        return output.squeeze(0).transpose(0, 1).contiguous()

    if cu_seq_lens_q is None or cu_seq_lens_k is None:
        raise ValueError("BAGEL Qwen2-MoT SDPA without an attention mask requires cu_seq_lens_q/k.")

    outputs: list[torch.Tensor] = []
    for seq_idx in range(int(cu_seq_lens_q.shape[0]) - 1):
        query_start = int(cu_seq_lens_q[seq_idx].item())
        query_end = int(cu_seq_lens_q[seq_idx + 1].item())
        key_start = int(cu_seq_lens_k[seq_idx].item())
        key_end = int(cu_seq_lens_k[seq_idx + 1].item())
        if query_end <= query_start:
            continue

        query = packed_query_states[query_start:query_end].transpose(0, 1).unsqueeze(0)
        key = packed_key_states[key_start:key_end].transpose(0, 1).unsqueeze(0)
        value = packed_value_states[key_start:key_end].transpose(0, 1).unsqueeze(0)

        query_length = query_end - query_start
        key_length = key_end - key_start
        causal_mask = None
        sdpa_is_causal = is_causal
        if is_causal and query_length != key_length:
            # FlashAttention varlen uses bottom-right causal alignment. PyTorch
            # SDPA's ``is_causal=True`` is upper-left aligned when Q and K have
            # different lengths, which makes a one-token cached decode see only
            # the first key. The common Q=1 case needs no mask because the final
            # logical query can see the entire cache; use an explicit lower-right
            # mask only for multi-token cached decode.
            sdpa_is_causal = False
            if query_length != 1:
                causal_mask = torch.ones(
                    (query_length, key_length),
                    dtype=torch.bool,
                    device=query.device,
                ).tril(diagonal=key_length - query_length)

        output = scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=causal_mask,
            dropout_p=0.0,
            is_causal=sdpa_is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )
        outputs.append(output.squeeze(0).transpose(0, 1))
    if not outputs:
        return packed_query_states.new_zeros(packed_query_states.shape)
    return torch.cat(outputs, dim=0)


def _fold_zero_anchors(target: torch.Tensor, *anchors: torch.Tensor) -> torch.Tensor:
    """Add ``0 * sum(anchor)`` to ``target`` so empty-route parameters remain in the autograd graph."""
    # When a packed batch has no generation tokens, the MoT "gen" expert weights still
    # run on an empty slice and produce zero-sized outputs. Folding ``sum() * 0.0`` of
    # those outputs into ``target`` keeps the gen-expert parameters in the autograd graph
    # (with zero gradient) so FSDP/DP gradient reduction sees the same parameter set on
    # every rank regardless of which modalities a micro-batch contains.
    anchor = target.new_zeros(())
    has_anchor = False
    for value in anchors:
        if torch.is_tensor(value):
            anchor = anchor + value.sum() * 0.0
            has_anchor = True
    if not has_anchor:
        return target
    return target + anchor


def _scatter_moe(
    packed: torch.Tensor,
    packed_und_token_indexes: torch.Tensor,
    packed_gen_token_indexes: torch.Tensor,
    und_value: torch.Tensor,
    gen_value: torch.Tensor,
    *,
    extra_und_anchors: tuple[torch.Tensor, ...] = (),
    extra_gen_anchors: tuple[torch.Tensor, ...] = (),
) -> torch.Tensor:
    """Write MoT und/gen expert outputs into a packed buffer and keep empty-route FSDP anchors."""
    packed[packed_und_token_indexes] = und_value
    packed[packed_gen_token_indexes] = gen_value
    if int(packed_und_token_indexes.numel()) == 0:
        packed = _fold_zero_anchors(packed, und_value, *extra_und_anchors)
    if int(packed_gen_token_indexes.numel()) == 0:
        packed = _fold_zero_anchors(packed, gen_value, *extra_gen_anchors)
    return packed


def _check_packed_inference_mode(
    mode: str,
) -> bool:
    """Validate ``mode`` (``'und'`` or ``'gen'``) and return ``True`` for ``'gen'``."""
    if mode == "und":
        return False
    if mode == "gen":
        return True
    raise ValueError(f"Unsupported BAGEL Qwen2 MoT inference mode: {mode!r}")


class BagelQwen2RotaryEmbedding(Qwen2RotaryEmbedding):
    """Qwen2 RoPE preserving fp32 inverse frequencies across dtype casts and meta materialization."""

    def _apply(self, fn: Any, recurse: bool = True) -> nn.Module:
        # Rebuild the true fp32 table after ``fn`` so ``.to(bfloat16)`` does not
        # quantize rotary buffers and ``to_empty(device=...)`` from ``meta``
        # materializes valid fp32 inverse frequencies on the target device.
        module = super()._apply(fn, recurse=recurse)
        device = self.inv_freq.device
        if device.type == "meta":
            return module
        # transformers 5.23.0 dropped the ``device`` parameter from
        # ``compute_default_rope_parameters``; it now returns a CPU tensor and
        # accepts (and silently ignores) ``device`` via ``**kwargs``. Move the
        # result explicitly, otherwise materializing from meta leaves the table
        # on CPU.
        inv_freq, _ = self.compute_default_rope_parameters(self.config)
        inv_freq = inv_freq.to(device)
        self.inv_freq = inv_freq
        self.original_inv_freq = inv_freq.clone()
        return module


def _build_rms_norm(
    rms_norm_cls: type[Qwen2RMSNorm],
    hidden_size: int,
    config: BagelQwen2MoTConfig,
) -> Qwen2RMSNorm:
    """Instantiate ``rms_norm_cls``, forwarding ``config`` when the subclass accepts it."""
    try:
        return rms_norm_cls(hidden_size, eps=config.rms_norm_eps, config=config)
    except TypeError:
        return rms_norm_cls(hidden_size, eps=config.rms_norm_eps)


_FLASH_ATTENTION_2 = "veomni_flash_attention_2"

_PACKED_FUSED_ATTN_IMPLEMENTATIONS = (
    "veomni_flex_attention",
    "veomni_magi_attention",
)

_MAGI_ATTN_IMPLEMENTATIONS = frozenset({"magi_attention", "veomni_magi_attention"})


def _normalize_packed_attn_impl(attn_implementation: str | None) -> str | None:
    """Normalize Flex/Magi attention aliases to their canonical ``veomni_*`` names."""
    if attn_implementation in _FLEX_ATTN_IMPLEMENTATIONS:
        return "veomni_flex_attention"
    if attn_implementation in _MAGI_ATTN_IMPLEMENTATIONS:
        return "veomni_magi_attention"
    return attn_implementation


class BagelQwen2MoTAttention(nn.Module):
    def __init__(
        self,
        config: BagelQwen2MoTConfig,
        layer_idx: int,
        *,
        rms_norm_cls: type[Qwen2RMSNorm] = Qwen2RMSNorm,
    ):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = self.hidden_size // self.num_heads

        self.query_size = self.num_heads * self.head_dim
        self.key_value_size = self.num_key_value_heads * self.head_dim
        self.qkv_split_sizes = (self.query_size, self.key_value_size, self.key_value_size)

        self._build_qkv_proj()
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.q_norm = _build_rms_norm(rms_norm_cls, self.head_dim, config)
        self.k_norm = _build_rms_norm(rms_norm_cls, self.head_dim, config)
        self.o_proj_moe_gen = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.q_norm_moe_gen = _build_rms_norm(rms_norm_cls, self.head_dim, config)
        self.k_norm_moe_gen = _build_rms_norm(rms_norm_cls, self.head_dim, config)
        self.veomni_rms_norm = VeomniOp("rms_norm", "standard", config.ops_config.rms_norm_implementation)
        self.veomni_rope = VeomniOp("rope", "full", config.ops_config.rotary_pos_emb_implementation)
        self.veomni_async_ulysses_qkv = VeomniOp("async_ulysses_qkv", "bagel")
        self.veomni_async_ulysses_o = VeomniOp("async_ulysses_o", "bagel")
        attn_impl = _normalize_packed_attn_impl(
            config.ops_config.attn_implementation
            if "attn_implementation" in config.ops_implementation
            else "veomni_flex_attention"
        )
        self.veomni_attn_impl = attn_impl
        if attn_impl in _PACKED_FUSED_ATTN_IMPLEMENTATIONS:
            try:
                self.veomni_attn: VeomniOp | None = VeomniOp("attention", "standard", attn_impl)
            except RuntimeError:
                self.veomni_attn = None
                if attn_impl in _FLEX_ATTN_IMPLEMENTATIONS:
                    # FlexAttention is unavailable (e.g. CPU-only host): record
                    # SDPA as the effective backend so mask building and
                    # attention agree. Explicit Magi selections are kept as-is.
                    self.veomni_attn_impl = "sdpa"
        else:
            self.veomni_attn = None
        try:
            self.veomni_denoise_attn: VeomniOp | None = VeomniOp("attention", "standard", _FLASH_ATTENTION_2)
        except RuntimeError:
            self.veomni_denoise_attn = None
        self.register_load_state_dict_pre_hook(combine_qkv_state_dict_pre_hook)

    def _build_qkv_proj(self) -> None:
        qkv_size = sum(self.qkv_split_sizes)
        self.qkv_proj_und = torch.nn.Linear(self.hidden_size, qkv_size, bias=True)
        self.qkv_proj_gen = torch.nn.Linear(self.hidden_size, qkv_size, bias=True)

    def _project_qkv(
        self,
        hidden: torch.Tensor,
        *,
        is_gen: bool,
        split: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project ``hidden`` through the fused und or gen QKV linear layer."""
        projected = (self.qkv_proj_gen if is_gen else self.qkv_proj_und)(hidden)
        if split:
            return projected.split(self.qkv_split_sizes, dim=-1)
        return projected

    @staticmethod
    def build_attention_mask(
        packed_attention_metadata: torch.Tensor,
        *,
        attn_implementation: str | None = None,
    ) -> torch.Tensor | BlockMask | MagiAttentionMask:
        """Materialize the attention mask this implementation consumes.

        Flex / Magi take their own packed mask objects; every other backend
        (``sdpa`` / ``eager``, which is what a CPU or all-eager run binds) takes a
        dense boolean mask.
        """
        if attn_implementation in _MAGI_ATTN_IMPLEMENTATIONS:
            return build_mot_magi_mask(packed_attention_metadata)
        if attn_implementation in _FLEX_ATTN_IMPLEMENTATIONS or attn_implementation is None:
            return build_mot_block_mask(packed_attention_metadata)
        return build_mot_sdpa_mask(packed_attention_metadata)

    def apply_rotary_pos_emb(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim, rope_op=self.veomni_rope)

    def project_qkv(
        self,
        packed_sequence: torch.Tensor,
        packed_und_token_indexes: torch.Tensor,
        packed_gen_token_indexes: torch.Tensor,
        packed_position_cos: torch.Tensor,
        packed_position_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        packed_qkv_states = _scatter_moe(
            packed_sequence.new_zeros((packed_sequence.shape[0], sum(self.qkv_split_sizes))),
            packed_und_token_indexes,
            packed_gen_token_indexes,
            self._project_qkv(packed_sequence[packed_und_token_indexes], is_gen=False),
            self._project_qkv(packed_sequence[packed_gen_token_indexes], is_gen=True),
        )
        packed_query_states, packed_key_states, packed_value_states = packed_qkv_states.split(
            self.qkv_split_sizes, dim=-1
        )
        packed_query_states = packed_query_states.view(-1, self.num_heads, self.head_dim)
        packed_key_states = packed_key_states.view(-1, self.num_key_value_heads, self.head_dim)
        packed_value_states = packed_value_states.view(-1, self.num_key_value_heads, self.head_dim)

        packed_query_states = _scatter_moe(
            packed_query_states.new_zeros(packed_query_states.shape),
            packed_und_token_indexes,
            packed_gen_token_indexes,
            self.q_norm(packed_query_states[packed_und_token_indexes]),
            self.q_norm_moe_gen(packed_query_states[packed_gen_token_indexes]),
        )
        packed_key_states = _scatter_moe(
            packed_key_states.new_zeros(packed_key_states.shape),
            packed_und_token_indexes,
            packed_gen_token_indexes,
            self.k_norm(packed_key_states[packed_und_token_indexes]),
            self.k_norm_moe_gen(packed_key_states[packed_gen_token_indexes]),
        )
        packed_query_states, packed_key_states = self.apply_rotary_pos_emb(
            packed_query_states,
            packed_key_states,
            packed_position_cos,
            packed_position_sin,
            unsqueeze_dim=1,
        )
        return packed_query_states, packed_key_states, packed_value_states

    def attend(
        self,
        packed_query_states: torch.Tensor,
        packed_key_states: torch.Tensor,
        packed_value_states: torch.Tensor,
        attention_mask: torch.Tensor | BlockMask | MagiAttentionMask,
    ) -> torch.Tensor:
        """Packed training attention.

        Flex / Magi take their own packed mask objects; any other backend (what a
        CPU or all-eager run binds) goes through packed SDPA with a dense mask.
        """
        if isinstance(attention_mask, (BlockMask, MagiAttentionMask)):
            attn_op = self._resolve_packed_attn_op(context="training")
            packed_attn_output, _ = attn_op(
                self,
                packed_query_states.transpose(0, 1).unsqueeze(0),
                packed_key_states.transpose(0, 1).unsqueeze(0),
                packed_value_states.transpose(0, 1).unsqueeze(0),
                attention_mask,
                dropout=0.0,
                scaling=self.head_dim**-0.5,
            )
            packed_attn_output = packed_attn_output.squeeze(0)
            return packed_attn_output.reshape(-1, self.num_heads * self.head_dim)

        packed_attn_output = _sdpa_packed_attention(
            packed_query_states,
            packed_key_states,
            packed_value_states,
            attention_mask=attention_mask,
            scale=self.head_dim**-0.5,
            enable_gqa=self.num_heads != self.num_key_value_heads,
        )
        return packed_attn_output.reshape(-1, self.num_heads * self.head_dim)

    def project_o(
        self,
        packed_attn_output: torch.Tensor,
        packed_und_token_indexes: torch.Tensor,
        packed_gen_token_indexes: torch.Tensor,
    ) -> torch.Tensor:
        return _scatter_moe(
            packed_attn_output.new_zeros(packed_attn_output.shape),
            packed_und_token_indexes,
            packed_gen_token_indexes,
            self.o_proj(packed_attn_output[packed_und_token_indexes]),
            self.o_proj_moe_gen(packed_attn_output[packed_gen_token_indexes]),
        )

    def forward_packed_train(
        self,
        packed_sequence: torch.Tensor,
        attention_mask: BlockMask | MagiAttentionMask,
        packed_position_cos: torch.Tensor,
        packed_position_sin: torch.Tensor,
        packed_und_token_indexes: torch.Tensor,
        packed_gen_token_indexes: torch.Tensor,
    ) -> torch.Tensor:
        """Run packed training attention, using async Ulysses when enabled on the active parallel state."""
        parallel_state = get_parallel_state() if is_parallel_state_initialized() else None
        use_async_ulysses = (
            parallel_state is not None
            and parallel_state.ulysses_enabled
            and bool(parallel_state.async_enabled)
            and self._has_plain_linear_projections()
        )
        if not use_async_ulysses:
            return self._forward_packed_train_eager(
                packed_sequence,
                attention_mask,
                packed_position_cos,
                packed_position_sin,
                packed_und_token_indexes,
                packed_gen_token_indexes,
            )
        attn_op = self._resolve_packed_attn_op(context="training")

        q_weight_und, k_weight_und, v_weight_und = self.qkv_proj_und.weight.split(self.qkv_split_sizes, dim=0)
        q_bias_und, k_bias_und, v_bias_und = (
            (None, None, None)
            if self.qkv_proj_und.bias is None
            else self.qkv_proj_und.bias.split(self.qkv_split_sizes, dim=0)
        )
        q_weight_gen, k_weight_gen, v_weight_gen = self.qkv_proj_gen.weight.split(self.qkv_split_sizes, dim=0)
        q_bias_gen, k_bias_gen, v_bias_gen = (
            (None, None, None)
            if self.qkv_proj_gen.bias is None
            else self.qkv_proj_gen.bias.split(self.qkv_split_sizes, dim=0)
        )
        rms_norm_op = getattr(self.q_norm, "veomni_rms_norm", self.veomni_rms_norm)
        packed_query_states, packed_key_states, packed_value_states = self.veomni_async_ulysses_qkv(
            hidden_states=packed_sequence,
            route_0_indices=packed_und_token_indexes,
            route_1_indices=packed_gen_token_indexes,
            position_cos=packed_position_cos,
            position_sin=packed_position_sin,
            q_weight_0=q_weight_und,
            q_bias_0=q_bias_und,
            k_weight_0=k_weight_und,
            k_bias_0=k_bias_und,
            v_weight_0=v_weight_und,
            v_bias_0=v_bias_und,
            q_norm_weight_0=self.q_norm.weight,
            k_norm_weight_0=self.k_norm.weight,
            q_weight_1=q_weight_gen,
            q_bias_1=q_bias_gen,
            k_weight_1=k_weight_gen,
            k_bias_1=k_bias_gen,
            v_weight_1=v_weight_gen,
            v_bias_1=v_bias_gen,
            q_norm_weight_1=self.q_norm_moe_gen.weight,
            k_norm_weight_1=self.k_norm_moe_gen.weight,
            head_dim=self.head_dim,
            rms_norm_eps=self.config.rms_norm_eps,
            # The SP pre-hook already pads the packed sequence and builds a
            # BlockMask for that full padded length. Keep those padding rows
            # through attention; the module post-hook removes them after the
            # local output shards have been gathered.
            unpadded_dim_size=packed_sequence.shape[0] * parallel_state.ulysses_size,
            group=parallel_state.ulysses_group,
            rms_norm=rms_norm_op,
            rope=self.veomni_rope,
        )
        packed_attn_output, _ = attn_op(
            self,
            packed_query_states.transpose(0, 1).unsqueeze(0),
            packed_key_states.transpose(0, 1).unsqueeze(0),
            packed_value_states.transpose(0, 1).unsqueeze(0),
            attention_mask,
            dropout=0.0,
            scaling=self.head_dim**-0.5,
            skip_ulysses=True,
        )
        return self.veomni_async_ulysses_o(
            hidden_states=packed_attn_output.squeeze(0),
            route_0_indices=packed_und_token_indexes,
            route_1_indices=packed_gen_token_indexes,
            proj_weight_0=self.o_proj.weight,
            proj_bias_0=self.o_proj.bias,
            proj_weight_1=self.o_proj_moe_gen.weight,
            proj_bias_1=self.o_proj_moe_gen.bias,
            group=parallel_state.ulysses_group,
        )

    def _forward_packed_train_eager(
        self,
        packed_sequence: torch.Tensor,
        attention_mask: torch.Tensor,
        packed_position_cos: torch.Tensor,
        packed_position_sin: torch.Tensor,
        packed_und_token_indexes: torch.Tensor,
        packed_gen_token_indexes: torch.Tensor,
    ) -> torch.Tensor:
        """Synchronous packed training attention (no async Ulysses all-to-all)."""
        packed_query_states, packed_key_states, packed_value_states = self.project_qkv(
            packed_sequence,
            packed_und_token_indexes,
            packed_gen_token_indexes,
            packed_position_cos,
            packed_position_sin,
        )
        packed_attn_output = self.attend(
            packed_query_states,
            packed_key_states,
            packed_value_states,
            attention_mask,
        )
        return self.project_o(
            packed_attn_output,
            packed_und_token_indexes,
            packed_gen_token_indexes,
        )

    def project_qkv_inference(
        self,
        packed_query_sequence: torch.Tensor,
        *,
        is_gen: bool,
        packed_text_indexes: Optional[torch.Tensor],
        packed_vae_token_indexes: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project packed inference tokens through the matching MoT attention expert."""
        if not is_gen:
            packed_query_states, packed_key_states, packed_value_states = self._project_qkv(
                packed_query_sequence, is_gen=False, split=True
            )
            packed_query_states = packed_query_states.view(-1, self.num_heads, self.head_dim)
            packed_key_states = packed_key_states.view(-1, self.num_key_value_heads, self.head_dim)
            packed_value_states = packed_value_states.view(-1, self.num_key_value_heads, self.head_dim)
            packed_query_states = self.q_norm(packed_query_states)
            packed_key_states = self.k_norm(packed_key_states)
            return packed_query_states, packed_key_states, packed_value_states

        packed_qkv_states = packed_query_sequence.new_zeros(
            (packed_query_sequence.shape[0], sum(self.qkv_split_sizes))
        )
        packed_qkv_states[packed_text_indexes] = self._project_qkv(
            packed_query_sequence[packed_text_indexes], is_gen=False
        )
        packed_qkv_states[packed_vae_token_indexes] = self._project_qkv(
            packed_query_sequence[packed_vae_token_indexes], is_gen=True
        )
        packed_query_states, packed_key_states, packed_value_states = packed_qkv_states.split(
            self.qkv_split_sizes, dim=-1
        )
        packed_query_states = packed_query_states.view(-1, self.num_heads, self.head_dim)
        packed_key_states = packed_key_states.view(-1, self.num_key_value_heads, self.head_dim)
        packed_value_states = packed_value_states.view(-1, self.num_key_value_heads, self.head_dim)
        normed_query_states = packed_query_states.new_zeros(packed_query_states.shape)
        normed_query_states[packed_text_indexes] = self.q_norm(packed_query_states[packed_text_indexes])
        normed_query_states[packed_vae_token_indexes] = self.q_norm_moe_gen(
            packed_query_states[packed_vae_token_indexes]
        )
        normed_key_states = packed_key_states.new_zeros(packed_key_states.shape)
        normed_key_states[packed_text_indexes] = self.k_norm(packed_key_states[packed_text_indexes])
        normed_key_states[packed_vae_token_indexes] = self.k_norm_moe_gen(packed_key_states[packed_vae_token_indexes])
        return normed_query_states, normed_key_states, packed_value_states

    def merge_kv_cache(
        self,
        packed_key_states: torch.Tensor,
        packed_value_states: torch.Tensor,
        *,
        packed_query_indexes: torch.Tensor,
        past_key_values: Optional[NaiveCache],
        key_values_lens: Optional[torch.Tensor],
        packed_key_value_indexes: Optional[torch.Tensor],
        total_key_value_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Merge the current query span with this layer's packed KV cache."""
        if past_key_values is None or past_key_values.key_cache[self.layer_idx] is None:
            return packed_key_states, packed_value_states
        if key_values_lens is None or packed_key_value_indexes is None:
            raise ValueError("key_values_lens and packed_key_value_indexes are required when cache is non-empty.")

        past_key_states = past_key_values.key_cache[self.layer_idx]
        past_value_states = past_key_values.value_cache[self.layer_idx]
        merged_key_states = past_key_states.new_zeros(
            (total_key_value_tokens, self.num_key_value_heads, self.head_dim)
        )
        merged_value_states = past_key_states.new_zeros(
            (total_key_value_tokens, self.num_key_value_heads, self.head_dim)
        )
        merged_key_states[packed_query_indexes] = packed_key_states
        merged_key_states[packed_key_value_indexes] = past_key_states
        merged_value_states[packed_query_indexes] = packed_value_states
        merged_value_states[packed_key_value_indexes] = past_value_states
        return merged_key_states, merged_value_states

    def attend_inference(
        self,
        packed_query_states: torch.Tensor,
        merged_key_states: torch.Tensor,
        merged_value_states: torch.Tensor,
        *,
        attention_mask: BlockMask | MagiAttentionMask | None,
        is_causal: bool,
        cu_seq_lens_q: torch.Tensor,
        cu_seq_lens_k: torch.Tensor,
        max_length_q: int,
        max_length_k: int,
    ) -> torch.Tensor:
        """Run packed inference attention using Flex/Magi for prefill and FlashAttention-2 for decode/denoise.

        A *dense* mask means an ``sdpa`` / ``eager`` backend: it must reach packed
        SDPA, because FlashAttention-2 takes a varlen ``cu_seqlens`` contract and
        ignores a dense mask. Only a maskless decode/denoise step may use FA2.
        """
        if isinstance(attention_mask, (BlockMask, MagiAttentionMask)):
            attn_op = self._resolve_packed_attn_op(context="packed prefill")
            packed_attn_output, _ = attn_op(
                self,
                packed_query_states.transpose(0, 1).unsqueeze(0),
                merged_key_states.transpose(0, 1).unsqueeze(0),
                merged_value_states.transpose(0, 1).unsqueeze(0),
                attention_mask,
                dropout=0.0,
                scaling=self.head_dim**-0.5,
                # Inference packs complete logical documents locally and does
                # not enter the training-only Ulysses redistribution.
                skip_ulysses=True,
            )
            return packed_attn_output.squeeze(0)

        fa2_dtype = (
            torch.get_autocast_dtype(packed_query_states.device.type)
            if torch.is_autocast_enabled(packed_query_states.device.type)
            else packed_query_states.dtype
        )
        if (
            self.veomni_denoise_attn is not None
            and attention_mask is None
            and fa2_dtype in (torch.float16, torch.bfloat16)
        ):
            packed_attn_output, _ = self.veomni_denoise_attn(
                self,
                packed_query_states.transpose(0, 1).unsqueeze(0),
                merged_key_states.transpose(0, 1).unsqueeze(0),
                merged_value_states.transpose(0, 1).unsqueeze(0),
                attention_mask=None,
                dropout=0.0,
                is_causal=is_causal,
                cu_seq_lens_q=cu_seq_lens_q,
                cu_seq_lens_k=cu_seq_lens_k,
                max_length_q=max_length_q,
                max_length_k=max_length_k,
                # Inference owns its packed KV-cache layout and does not enter the
                # training-only module Ulysses redistribution.
                skip_ulysses=True,
            )
            return packed_attn_output.squeeze(0)

        # No FlashAttention-2 kernel on this device (CPU / all-eager run): fall
        # back to packed SDPA, which is what the non-fused path always used.
        return _sdpa_packed_attention(
            packed_query_states,
            merged_key_states,
            merged_value_states,
            attention_mask=attention_mask,
            is_causal=is_causal,
            cu_seq_lens_q=cu_seq_lens_q,
            cu_seq_lens_k=cu_seq_lens_k,
            scale=self.head_dim**-0.5,
            enable_gqa=self.num_heads != self.num_key_value_heads,
        )

    def project_o_inference(
        self,
        packed_attn_output: torch.Tensor,
        *,
        is_gen: bool,
        packed_text_indexes: Optional[torch.Tensor],
        packed_vae_token_indexes: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Project packed attention outputs through the matching MoT output expert."""
        packed_attn_output = packed_attn_output.reshape(-1, self.hidden_size)
        if not is_gen:
            return self.o_proj(packed_attn_output)

        output = packed_attn_output.new_zeros(packed_attn_output.shape)
        output[packed_text_indexes] = self.o_proj(packed_attn_output[packed_text_indexes])
        output[packed_vae_token_indexes] = self.o_proj_moe_gen(packed_attn_output[packed_vae_token_indexes])
        return output

    def forward_packed_inference(
        self,
        packed_query_sequence: torch.Tensor,
        query_lens: torch.Tensor,
        packed_query_position_embeddings: tuple[torch.Tensor, torch.Tensor],
        packed_query_indexes: torch.Tensor,
        past_key_values: Optional[NaiveCache] = None,
        key_values_lens: Optional[torch.Tensor] = None,
        packed_key_value_indexes: Optional[torch.Tensor] = None,
        update_past_key_values: bool = True,
        is_causal: bool = True,
        mode: str = "und",
        attention_mask: Optional[torch.Tensor] = None,
        packed_vae_token_indexes: Optional[torch.Tensor] = None,
        packed_text_indexes: Optional[torch.Tensor] = None,
        *,
        cu_seq_lens_q: torch.Tensor,
        cu_seq_lens_k: torch.Tensor,
        max_length_q: int,
        max_length_k: int,
        total_key_value_tokens: int,
    ) -> tuple[torch.Tensor, Optional[NaiveCache]]:
        is_gen = _check_packed_inference_mode(mode)
        compute_dtype = packed_query_sequence.dtype
        packed_query_states, packed_key_states, packed_value_states = self.project_qkv_inference(
            packed_query_sequence,
            is_gen=is_gen,
            packed_text_indexes=packed_text_indexes,
            packed_vae_token_indexes=packed_vae_token_indexes,
        )

        packed_cos, packed_sin = packed_query_position_embeddings
        packed_query_states, packed_key_states = self.apply_rotary_pos_emb(
            packed_query_states,
            packed_key_states,
            packed_cos,
            packed_sin,
            unsqueeze_dim=1,
        )

        packed_query_states = packed_query_states.to(compute_dtype)
        packed_key_states = packed_key_states.to(compute_dtype)
        packed_value_states = packed_value_states.to(compute_dtype)

        merged_key_states, merged_value_states = self.merge_kv_cache(
            packed_key_states,
            packed_value_states,
            packed_query_indexes=packed_query_indexes,
            past_key_values=past_key_values,
            key_values_lens=key_values_lens,
            packed_key_value_indexes=packed_key_value_indexes,
            total_key_value_tokens=total_key_value_tokens,
        )
        packed_attn_output = self.attend_inference(
            packed_query_states,
            merged_key_states,
            merged_value_states,
            attention_mask=attention_mask,
            is_causal=is_causal,
            cu_seq_lens_q=cu_seq_lens_q,
            cu_seq_lens_k=cu_seq_lens_k,
            max_length_q=max_length_q,
            max_length_k=max_length_k,
        )
        packed_attn_output = self.project_o_inference(
            packed_attn_output.to(compute_dtype),
            is_gen=is_gen,
            packed_text_indexes=packed_text_indexes,
            packed_vae_token_indexes=packed_vae_token_indexes,
        )

        if update_past_key_values:
            if past_key_values is None:
                raise ValueError("past_key_values is required when update_past_key_values=True.")
            past_key_values.key_cache[self.layer_idx] = merged_key_states
            past_key_values.value_cache[self.layer_idx] = merged_value_states

        return packed_attn_output, past_key_values

    def forward(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, Optional[NaiveCache]]:
        if self.training:
            return self.forward_packed_train(*args, **kwargs), None
        return self.forward_packed_inference(*args, **kwargs)

    def _has_plain_linear_projections(self) -> bool:
        """Whether async Ulysses may read this layer's projection weights directly.

        A wrapped projection such as ``LoraLinear`` has no ``weight`` and must run
        its own forward, so attention falls back to the synchronous projection path.
        """
        return all(
            isinstance(getattr(self, name), torch.nn.Linear)
            for name in ("qkv_proj_und", "qkv_proj_gen", "o_proj", "o_proj_moe_gen")
        )

    def _resolve_packed_attn_op(self, *, context: str) -> VeomniOp:
        """Resolve the packed fused attention ``VeomniOp`` bound at initialization for ``context``."""
        if self.veomni_attn is not None:
            return self.veomni_attn
        if self.veomni_attn_impl not in _PACKED_FUSED_ATTN_IMPLEMENTATIONS:
            raise ValueError(
                f"BAGEL Qwen2-MoT {context} requires packed fused attention "
                f"({', '.join(_PACKED_FUSED_ATTN_IMPLEMENTATIONS)}), got "
                f"{self.veomni_attn_impl!r}."
            )
        return VeomniOp("attention", "standard", self.veomni_attn_impl)


class BagelQwen2MoTDecoderLayer(nn.Module):
    def __init__(
        self,
        config: BagelQwen2MoTConfig,
        layer_idx: int,
        *,
        attention_cls: type[BagelQwen2MoTAttention] = BagelQwen2MoTAttention,
        mlp_cls: type[Qwen2MLP] = Qwen2MLP,
        rms_norm_cls: type[Qwen2RMSNorm] = Qwen2RMSNorm,
    ):
        super().__init__()
        self.self_attn = attention_cls(config, layer_idx, rms_norm_cls=rms_norm_cls)
        self.mlp = mlp_cls(config)
        self.mlp_moe_gen = mlp_cls(config)
        self.input_layernorm = _build_rms_norm(rms_norm_cls, config.hidden_size, config)
        self.input_layernorm_moe_gen = _build_rms_norm(rms_norm_cls, config.hidden_size, config)
        self.post_attention_layernorm = _build_rms_norm(rms_norm_cls, config.hidden_size, config)
        self.post_attention_layernorm_moe_gen = _build_rms_norm(rms_norm_cls, config.hidden_size, config)

    def _apply_moe_norm(
        self,
        packed_sequence: torch.Tensor,
        packed_und_token_indexes: torch.Tensor,
        packed_gen_token_indexes: torch.Tensor,
        und_norm: nn.Module,
        gen_norm: nn.Module,
    ) -> torch.Tensor:
        return _scatter_moe(
            packed_sequence.new_zeros(packed_sequence.shape),
            packed_und_token_indexes,
            packed_gen_token_indexes,
            und_norm(packed_sequence[packed_und_token_indexes]),
            gen_norm(packed_sequence[packed_gen_token_indexes]),
        )

    def forward_packed_train(
        self,
        packed_sequence: torch.Tensor,
        attention_mask: torch.Tensor,
        packed_position_cos: torch.Tensor,
        packed_position_sin: torch.Tensor,
        packed_und_token_indexes: torch.Tensor,
        packed_gen_token_indexes: torch.Tensor,
    ) -> torch.Tensor:
        residual = packed_sequence
        packed_sequence = self._apply_moe_norm(
            packed_sequence,
            packed_und_token_indexes,
            packed_gen_token_indexes,
            self.input_layernorm,
            self.input_layernorm_moe_gen,
        )
        packed_sequence, _ = self.self_attn(
            packed_sequence=packed_sequence,
            attention_mask=attention_mask,
            packed_position_cos=packed_position_cos,
            packed_position_sin=packed_position_sin,
            packed_und_token_indexes=packed_und_token_indexes,
            packed_gen_token_indexes=packed_gen_token_indexes,
        )
        packed_sequence = residual + packed_sequence

        residual = packed_sequence
        post_attn_und = self.post_attention_layernorm(packed_sequence[packed_und_token_indexes])
        post_attn_gen = self.post_attention_layernorm_moe_gen(packed_sequence[packed_gen_token_indexes])
        packed_sequence = _scatter_moe(
            packed_sequence.new_zeros(packed_sequence.shape),
            packed_und_token_indexes,
            packed_gen_token_indexes,
            self.mlp(post_attn_und),
            self.mlp_moe_gen(post_attn_gen),
            extra_und_anchors=(post_attn_und,),
            extra_gen_anchors=(post_attn_gen,),
        )
        return residual + packed_sequence

    def _apply_inference_input_norm(
        self,
        packed_query_sequence: torch.Tensor,
        *,
        is_gen: bool,
        packed_text_indexes: Optional[torch.Tensor],
        packed_vae_token_indexes: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Normalize inference tokens with the matching MoT expert."""
        if not is_gen:
            return self.input_layernorm(packed_query_sequence)

        normed_sequence = torch.zeros_like(packed_query_sequence)
        normed_sequence[packed_text_indexes] = self.input_layernorm(packed_query_sequence[packed_text_indexes])
        normed_sequence[packed_vae_token_indexes] = self.input_layernorm_moe_gen(
            packed_query_sequence[packed_vae_token_indexes]
        )
        return normed_sequence

    def _apply_inference_mlp(
        self,
        packed_query_sequence: torch.Tensor,
        *,
        is_gen: bool,
        packed_text_indexes: Optional[torch.Tensor],
        packed_vae_token_indexes: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Apply the inference MLP with text and VAE tokens routed independently."""
        if not is_gen:
            return self.mlp(self.post_attention_layernorm(packed_query_sequence))

        packed_text_query_sequence = self.post_attention_layernorm(packed_query_sequence[packed_text_indexes])
        packed_vae_query_sequence = self.post_attention_layernorm_moe_gen(
            packed_query_sequence[packed_vae_token_indexes]
        )
        mlp_output = torch.zeros_like(packed_query_sequence)
        mlp_output[packed_text_indexes] = self.mlp(packed_text_query_sequence)
        mlp_output[packed_vae_token_indexes] = self.mlp_moe_gen(packed_vae_query_sequence)
        return mlp_output

    def forward_packed_inference(
        self,
        packed_query_sequence: torch.Tensor,
        query_lens: torch.Tensor,
        packed_query_position_embeddings: tuple[torch.Tensor, torch.Tensor],
        packed_query_indexes: torch.Tensor,
        past_key_values: Optional[NaiveCache] = None,
        key_values_lens: Optional[torch.Tensor] = None,
        packed_key_value_indexes: Optional[torch.Tensor] = None,
        update_past_key_values: bool = True,
        is_causal: bool = True,
        mode: str = "und",
        attention_mask: Optional[torch.Tensor] = None,
        packed_vae_token_indexes: Optional[torch.Tensor] = None,
        packed_text_indexes: Optional[torch.Tensor] = None,
        *,
        cu_seq_lens_q: torch.Tensor,
        cu_seq_lens_k: torch.Tensor,
        max_length_q: int,
        max_length_k: int,
        total_key_value_tokens: int,
    ) -> tuple[torch.Tensor, Optional[NaiveCache]]:
        is_gen = _check_packed_inference_mode(mode)
        residual = packed_query_sequence
        packed_query_sequence = self._apply_inference_input_norm(
            packed_query_sequence,
            is_gen=is_gen,
            packed_text_indexes=packed_text_indexes,
            packed_vae_token_indexes=packed_vae_token_indexes,
        )
        packed_query_sequence, past_key_values = self.self_attn(
            packed_query_sequence=packed_query_sequence,
            query_lens=query_lens,
            packed_query_position_embeddings=packed_query_position_embeddings,
            packed_query_indexes=packed_query_indexes,
            past_key_values=past_key_values,
            key_values_lens=key_values_lens,
            packed_key_value_indexes=packed_key_value_indexes,
            update_past_key_values=update_past_key_values,
            is_causal=is_causal,
            mode=mode,
            attention_mask=attention_mask,
            packed_vae_token_indexes=packed_vae_token_indexes,
            packed_text_indexes=packed_text_indexes,
            cu_seq_lens_q=cu_seq_lens_q,
            cu_seq_lens_k=cu_seq_lens_k,
            max_length_q=max_length_q,
            max_length_k=max_length_k,
            total_key_value_tokens=total_key_value_tokens,
        )
        packed_query_sequence = residual + packed_query_sequence

        residual = packed_query_sequence
        packed_query_sequence = self._apply_inference_mlp(
            packed_query_sequence,
            is_gen=is_gen,
            packed_text_indexes=packed_text_indexes,
            packed_vae_token_indexes=packed_vae_token_indexes,
        )
        packed_query_sequence = residual + packed_query_sequence

        return packed_query_sequence, past_key_values

    def forward(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, Optional[NaiveCache]]:
        if self.training:
            return self.forward_packed_train(*args, **kwargs), None
        return self.forward_packed_inference(*args, **kwargs)


class BagelQwen2MoTBackbone(nn.Module):
    def __init__(
        self,
        config: BagelQwen2MoTConfig,
        *,
        attention_cls: type[BagelQwen2MoTAttention] = BagelQwen2MoTAttention,
        mlp_cls: type[Qwen2MLP] = Qwen2MLP,
        rms_norm_cls: type[Qwen2RMSNorm] = Qwen2RMSNorm,
    ):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self.layers = nn.ModuleList(
            [
                BagelQwen2MoTDecoderLayer(
                    config,
                    layer_idx,
                    attention_cls=attention_cls,
                    mlp_cls=mlp_cls,
                    rms_norm_cls=rms_norm_cls,
                )
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = _build_rms_norm(rms_norm_cls, config.hidden_size, config)
        self.norm_moe_gen = _build_rms_norm(rms_norm_cls, config.hidden_size, config)
        self.rotary_emb = BagelQwen2RotaryEmbedding(config=config)
        self.use_moe = "Mo" in config.layer_module
        self.attention_cls = attention_cls

    def _bound_attn_implementation(self) -> str | None:
        """Return the attention implementation bound onto the decoder layers at initialization."""
        if len(self.layers) > 0:
            bound = getattr(self.layers[0].self_attn, "veomni_attn_impl", None)
            if bound is not None:
                return bound
        return self.config._attn_implementation

    def _build_inference_attention_mask(
        self,
        packed_query_sequence: torch.Tensor,
        packed_attention_metadata: Optional[torch.Tensor],
        *,
        cache_has_values: bool,
    ) -> Any:
        """Validate packed-prefill invariants and materialize its attention mask."""
        if packed_attention_metadata is None:
            return None
        if cache_has_values:
            raise ValueError("BAGEL packed prefill requires an empty KV cache.")

        expected_metadata_shape = (3, int(packed_query_sequence.shape[0]))
        if tuple(packed_attention_metadata.shape) != expected_metadata_shape:
            raise ValueError(
                "BAGEL packed prefill metadata must match the packed query sequence: "
                f"expected {expected_metadata_shape}, got {tuple(packed_attention_metadata.shape)}."
            )
        return self.attention_cls.build_attention_mask(
            packed_attention_metadata.to(device=packed_query_sequence.device),
            attn_implementation=self._bound_attn_implementation(),
        )

    def _apply_inference_final_norm(
        self,
        packed_query_sequence: torch.Tensor,
        *,
        is_gen: bool,
        packed_text_indexes: Optional[torch.Tensor],
        packed_vae_token_indexes: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Apply the final backbone norm with the matching MoT expert."""
        if not is_gen:
            return self.norm(packed_query_sequence)

        normed_sequence = torch.zeros_like(packed_query_sequence)
        normed_sequence[packed_text_indexes] = self.norm(packed_query_sequence[packed_text_indexes])
        normed_sequence[packed_vae_token_indexes] = self.norm_moe_gen(packed_query_sequence[packed_vae_token_indexes])
        return normed_sequence

    def forward_packed_train(
        self,
        packed_sequence: torch.Tensor,
        packed_position_ids: torch.Tensor,
        packed_attention_metadata: torch.Tensor,
        packed_und_token_indexes: Optional[torch.Tensor] = None,
        packed_gen_token_indexes: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run packed training forward across all MoT decoder layers and final expert norms."""
        bound_attn_impl = self._bound_attn_implementation()
        if (
            is_parallel_state_initialized()
            and get_parallel_state().sp_size > 1
            and bound_attn_impl not in _PACKED_FUSED_ATTN_IMPLEMENTATIONS
        ):
            raise ValueError(
                "BAGEL Qwen2-MoT Ulysses sequence parallelism requires a fused packed attention backend "
                f"({', '.join(_PACKED_FUSED_ATTN_IMPLEMENTATIONS)}), got {bound_attn_impl!r}."
            )
        attention_mask = self.attention_cls.build_attention_mask(
            packed_attention_metadata,
            attn_implementation=bound_attn_impl,
        )
        cos, sin = self.rotary_emb(packed_sequence, packed_position_ids.unsqueeze(0))
        packed_position_cos = cos.squeeze(0)
        packed_position_sin = sin.squeeze(0)

        if self.use_moe:
            if packed_und_token_indexes is None:
                raise ValueError("packed_und_token_indexes is required for BAGEL MoT training.")
            if packed_gen_token_indexes is None:
                packed_gen_token_indexes = packed_und_token_indexes.new_ones(size=[0])
        else:
            packed_und_token_indexes = torch.arange(packed_sequence.shape[0], device=packed_sequence.device)
            packed_gen_token_indexes = packed_und_token_indexes.new_ones(size=[0])

        for decoder_layer in self.layers:
            if self.gradient_checkpointing and self.training:
                packed_sequence, _ = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    packed_sequence,
                    attention_mask,
                    packed_position_cos,
                    packed_position_sin,
                    packed_und_token_indexes,
                    packed_gen_token_indexes,
                )
            else:
                packed_sequence, _ = decoder_layer(
                    packed_sequence=packed_sequence,
                    attention_mask=attention_mask,
                    packed_position_cos=packed_position_cos,
                    packed_position_sin=packed_position_sin,
                    packed_und_token_indexes=packed_und_token_indexes,
                    packed_gen_token_indexes=packed_gen_token_indexes,
                )

        if self.use_moe:
            return _scatter_moe(
                packed_sequence.new_zeros(packed_sequence.shape),
                packed_und_token_indexes,
                packed_gen_token_indexes,
                self.norm(packed_sequence[packed_und_token_indexes]),
                self.norm_moe_gen(packed_sequence[packed_gen_token_indexes]),
            )
        return self.norm(packed_sequence)

    def forward_packed_inference(
        self,
        packed_query_sequence: torch.Tensor,
        query_lens: torch.Tensor,
        packed_query_position_ids: torch.Tensor,
        packed_query_indexes: torch.Tensor,
        past_key_values: Optional[NaiveCache] = None,
        key_values_lens: Optional[torch.Tensor] = None,
        packed_key_value_indexes: Optional[torch.Tensor] = None,
        update_past_key_values: bool = True,
        is_causal: bool = True,
        mode: str = "und",
        packed_attention_metadata: Optional[torch.Tensor] = None,
        packed_vae_token_indexes: Optional[torch.Tensor] = None,
        packed_text_indexes: Optional[torch.Tensor] = None,
    ) -> BaseNavitOutputWithPast:
        """Execute all MoT decoder layers for packed inference prefill, decode, or denoise."""
        is_gen = _check_packed_inference_mode(mode)
        query_device = packed_query_sequence.device
        packed_query_indexes = packed_query_indexes.to(device=query_device)
        packed_query_position_ids = packed_query_position_ids.to(device=query_device)
        if packed_key_value_indexes is not None:
            packed_key_value_indexes = packed_key_value_indexes.to(device=query_device)
        if packed_vae_token_indexes is not None:
            packed_vae_token_indexes = packed_vae_token_indexes.to(device=query_device)
        if packed_text_indexes is not None:
            packed_text_indexes = packed_text_indexes.to(device=query_device)
        if past_key_values is None:
            past_key_values = NaiveCache(len(self.layers))

        cos, sin = self.rotary_emb(packed_query_sequence, packed_query_position_ids.unsqueeze(0))
        packed_query_position_embeddings = (cos.squeeze(0), sin.squeeze(0))

        cache_has_values = past_key_values.key_cache[0] is not None
        if cache_has_values and key_values_lens is None:
            raise ValueError("key_values_lens is required when cache is non-empty.")
        attention_mask = self._build_inference_attention_mask(
            packed_query_sequence,
            packed_attention_metadata,
            cache_has_values=cache_has_values,
        )

        effective_key_values_lens = key_values_lens + query_lens if cache_has_values else query_lens
        cu_seq_lens_q = torch.nn.functional.pad(torch.cumsum(query_lens, dim=0), (1, 0)).to(torch.int32)
        cu_seq_lens_k = torch.nn.functional.pad(torch.cumsum(effective_key_values_lens, dim=0), (1, 0)).to(torch.int32)
        max_length_q = int(query_lens.max().item())
        max_length_k = int(effective_key_values_lens.max().item())
        total_key_value_tokens = int(effective_key_values_lens.sum().item())

        for decoder_layer in self.layers:
            packed_query_sequence, past_key_values = decoder_layer(
                packed_query_sequence=packed_query_sequence,
                query_lens=query_lens,
                packed_query_position_embeddings=packed_query_position_embeddings,
                packed_query_indexes=packed_query_indexes,
                past_key_values=past_key_values,
                key_values_lens=key_values_lens,
                packed_key_value_indexes=packed_key_value_indexes,
                update_past_key_values=update_past_key_values,
                is_causal=is_causal,
                mode=mode,
                attention_mask=attention_mask,
                packed_vae_token_indexes=packed_vae_token_indexes,
                packed_text_indexes=packed_text_indexes,
                cu_seq_lens_q=cu_seq_lens_q,
                cu_seq_lens_k=cu_seq_lens_k,
                max_length_q=max_length_q,
                max_length_k=max_length_k,
                total_key_value_tokens=total_key_value_tokens,
            )

        packed_query_sequence = self._apply_inference_final_norm(
            packed_query_sequence,
            is_gen=is_gen,
            packed_text_indexes=packed_text_indexes,
            packed_vae_token_indexes=packed_vae_token_indexes,
        )
        return BaseNavitOutputWithPast(
            packed_query_sequence=packed_query_sequence,
            past_key_values=past_key_values,
        )

    def forward(self, *args: Any, **kwargs: Any) -> BaseNavitOutputWithPast:
        if self.training:
            return BaseNavitOutputWithPast(packed_query_sequence=self.forward_packed_train(*args, **kwargs))
        return self.forward_packed_inference(*args, **kwargs)


def _create_bagel_qwen2_mot_checkpoint_tensor_converter(model: "BagelQwen2MoTCore"):
    """Stream legacy split Q/K/V tensors into the fused ``qkv_proj_{und,gen}`` parameters.

    The released checkpoint stores ``q_proj`` / ``k_proj`` / ``v_proj``; this module
    keeps one fused projection per MoT branch, so the loader needs the adapter.
    """
    del model
    return BagelQwen2MoTCheckpointTensorConverter()


BagelQwen2MoTCore._create_checkpoint_tensor_converter = staticmethod(
    _create_bagel_qwen2_mot_checkpoint_tensor_converter
)
BagelQwen2MoTCore.attention_cls = BagelQwen2MoTAttention
# VeOmni's patched MLP / RMSNorm dispatch their kernels through ``VeomniOp``; the
# upstream classes they replace are the eager fallback.
BagelQwen2MoTCore.mlp_cls = Qwen2MLP
BagelQwen2MoTCore.rms_norm_cls = Qwen2RMSNorm
BagelQwen2MoTCore._supports_magi_attn = True

register_qkv_conversion_mapping()


__all__ = [
    "BaseNavitOutputWithPast",
    "BagelQwen2MoT",
    "BagelQwen2MoTCore",
    "InferenceMixin",
    "NaiveCache",
    "SIGNAL_THINK",
]
