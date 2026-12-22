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

"""DuplexOmni Talker + MTP Code Predictor as a SeedOmni module.

Implements upstream ``MuyeHuang/DuplexOmni``'s exact full-duplex Talker math:

1. **Assistant-only cross-slice interleaved conditioning** (training & inference):
   For each supervised assistant turn ``i`` spanning ``[start_i, end_i)`` in the
   Thinker token sequence:

   * Conditioning scaffold ``C_i`` over ``[start_i, end_i - 1)`` (omitting the
     final token to match the streaming decode boundary):
     ``C_i = text_projection(thinker_embed[:, start_i:end_i-1])
             + hidden_projection(thinker_top_hidden[:, start_i:end_i-1])``
   * Target codec span for ``Q_i`` of shape ``(1, G, K)`` (``G=16, K=6``):
     ``[emb(codec_BOS), sum_codec_embeds(Q_i), emb(codec_EOS)]``
   * Labels per turn:
     ``[-100 * len(C_i), -100 (BOS), Q_i[:, 0, :] (K), codec_EOS (1)]``
   * Full Talker input is the concatenation across turns ``i = 0..N-1``, using
     **1D sequential RoPE** (``arange(seq_len)`` broadcast across the 3 M-RoPE
     axes).

2. **Exact MTP (Code Predictor) residual loss**:
   Slices the ``K`` predicting hidden states per turn at
   ``[hidden_start .. hidden_start + K)`` (positions ``[BOS, Q_sum[0..K-2]]``)
   and predicts residual codebooks ``1..G-1``. Supports both ``single_pass``
   (exact single causal pass over length ``G``) and ``sequential`` (upstream
   per-layer loop).

3. **Tick-Driven Streaming Inference with Live KV-Cache + Dual-Channel History**:
   Maintains a persistent ``DynamicCache`` across 480 ms ticks plus explicit
   dual-channel history blocks (token channel + embedding channel, matching
   upstream ``server_talker.py``). Each tick appends ``[C_t, emb(BOS)]``
   incrementally, generates ``K`` frames (layer-0 AR + ``G-1`` MTP residual
   layers), closes the span with ``emb(EOS)``, and suppresses audio emission
   (``SIGNAL_SKIP_VOCODE``) on ``[STOP]`` / ``[CUT]`` barge-in slices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeTalkerForConditionalGeneration

from ......utils.constants import IGNORE_INDEX
from .....transformers.qwen3_omni_moe.checkpoint_tensor_converter import (
    Qwen3OmniMoeCheckpointTensorConverter,
    convert_qwen3_omni_moe_fqn_to_index_mapping,
)
from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ....mixins.base_mixin import BaseMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem
from ...module_modeling_base import PretrainedOmniModule
from ...qwen3omni.talker.modeling import (
    SIGNAL_CODES_DONE,
    _agree_on_the_batch,
    _cross_entropy_sum,
    _reduce_across_ranks,
    _talker_prompt,
    _thinker_traces,
)
from ..carrier import (
    DUPLEX_CONTROL_SIGNALS_KEY,
    TALKER_CODES_KEY,
    extract_duplex_codec_targets,
)
from .configuration import DuplexOmniTalkerConfig


SIGNAL_SKIP_VOCODE = "skip_vocode"


@dataclass
class TalkerHistoryBlock:
    """One 480 ms tick's dual-channel history record (matching upstream ``server_talker.py``).

    * ``token_channel_ids``: ``[codec_pad_id] * len(C_t) + [codec_bos_id, layer0_0..K-1, codec_eos_id]``
    * ``embedding_channel_embeds``: ``cat([C_t, emb(BOS), sum_codec_embeds(Q_t), emb(EOS)], dim=1)``
    """

    tick_idx: int
    conditioning_embeds: torch.Tensor  # (1, L_c, D)
    codes: torch.Tensor  # (G, K)
    token_channel_ids: torch.Tensor  # (L_c + K + 2,)
    embedding_channel_embeds: torch.Tensor  # (1, L_c + K + 2, D)


class _DuplexTurnInfo(NamedTuple):
    assistant_idx: int
    local_assistant_idx: int
    hidden_start: int
    codec_len: int
    codes: torch.Tensor  # (1, G, K)


class _DuplexSampleLosses(NamedTuple):
    ar_sum: torch.Tensor
    ar_count: int
    mtp_sum: torch.Tensor
    mtp_count: int
    talker_logits: Optional[torch.Tensor] = None
    mtp_logits: Optional[torch.Tensor] = None


def collect_assistant_segments(
    input_ids: torch.Tensor,
    im_start_token_id: int,
    assistant_token_id: int,
) -> List[Dict[str, int]]:
    """Collect ``[{"assistant_idx": i, "start": s, "end": e}, ...]`` from a 1-D or (1, S) sequence.

    Matches upstream ``Qwen3OmniE2EModel._collect_assistant_segments`` verbatim.
    """
    ids = input_ids[0] if input_ids.dim() == 2 else input_ids.reshape(-1)
    seq_len = int(ids.shape[0])
    im_start_positions = torch.nonzero(ids == im_start_token_id, as_tuple=False).reshape(-1)
    boundaries = torch.cat((im_start_positions, ids.new_tensor([seq_len])), dim=0)
    segments: List[Dict[str, int]] = []
    assistant_idx = 0
    for i in range(int(boundaries.numel()) - 1):
        start = int(boundaries[i].item())
        end = int(boundaries[i + 1].item())
        if start + 1 >= seq_len:
            continue
        if int(ids[start + 1].item()) == assistant_token_id:
            segments.append({"assistant_idx": assistant_idx, "start": start, "end": end})
            assistant_idx += 1
    return segments


def _1d_talker_positions(start: int, length: int, batch_size: int, device: torch.device) -> torch.Tensor:
    """1D sequential positions broadcast to ``(3, B, length)`` (matches upstream M-RoPE stripping)."""
    pos = torch.arange(start, start + length, device=device, dtype=torch.long)
    return pos.view(1, 1, length).expand(3, batch_size, length).contiguous()


def _sample_from_logits(
    logits: torch.Tensor,
    *,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.8,
    suppress_tokens: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Sample or argmax a token id from ``(B, V)`` logits with optional suppression & top-k/top-p."""
    scores = logits.float().clone()
    if suppress_tokens:
        scores[:, suppress_tokens] = float("-inf")
    if not do_sample or temperature <= 0.0:
        return torch.argmax(scores, dim=-1)
    scores = scores / float(temperature)
    if top_k is not None and 0 < top_k < scores.size(-1):
        kth = torch.topk(scores, top_k, dim=-1).values[:, -1:]
        scores = scores.masked_fill(scores < kth, float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_scores, sorted_indices = torch.sort(scores, descending=True, dim=-1)
        probs = F.softmax(sorted_scores, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_scores = sorted_scores.masked_fill(remove, float("-inf"))
        scores = torch.empty_like(scores).scatter(-1, sorted_indices, sorted_scores)
    probs = F.softmax(scores, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


class InferenceMixin:
    """Tick-Driven FSM ``generate`` — incremental live KV-Cache + dual-channel Talker history."""

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        thinker_embed: Optional[torch.Tensor] = None,
        thinker_hidden: Optional[torch.Tensor] = None,
        talker_prompt: Optional[Dict[str, Any]] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del talker_prompt
        if conversation_list is None:
            raise ValueError("duplexomni_talker: conversation_list is required in generate().")

        # Check barge-in / `[STOP]` suppression signal emitted by the Thinker.
        signals = kwargs.get(DUPLEX_CONTROL_SIGNALS_KEY)
        if signals is not None and getattr(signals, "is_stop", False):
            return {
                "conversation_list": conversation_list,
                FSM_SIGNAL_KEY: SIGNAL_SKIP_VOCODE,
            }

        if thinker_embed is None or thinker_hidden is None:
            raise ValueError("duplexomni_talker: thinker_embed and thinker_hidden must be flushed before talker_ar.")

        gen_kwargs = generation_kwargs or {}
        codes, step_logits = self.generate_tick_codes(
            thinker_embed=thinker_embed,
            thinker_hidden=thinker_hidden,
            generation_kwargs=gen_kwargs,
        )
        conversation_list.append(
            ConversationItem(
                type="output",
                value=codes,
                role="assistant",
                meta={TALKER_CODES_KEY: True, "duplex_tick_idx": len(self._history_blocks) - 1},
            )
        )
        return {
            "conversation_list": conversation_list,
            FSM_SIGNAL_KEY: SIGNAL_CODES_DONE,
            "duplex_talker_step_logits": step_logits,
        }


class TrainingMixin(TrainingModuleMixin):
    """Training-graph hooks for DuplexOmni cross-slice interleaved Talker + MTP."""

    config: DuplexOmniTalkerConfig
    device: torch.device

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: Optional[List[List[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        self._conversation_carrier = conversation_list
        samples = conversation_list or []
        thinker_embeds: List[torch.Tensor] = []
        thinker_hiddens: List[torch.Tensor] = []
        talker_prompts: List[Dict[str, Any]] = []
        codec_targets: List[Dict[str, Any]] = []
        failure: Optional[str] = None

        for sample in samples:
            targets = extract_duplex_codec_targets(sample)
            if targets is None:
                failure = (
                    "a sample in this micro-batch carries no duplex codec targets "
                    "(neither precomputed `codec` nor online-encoded assistant audio)."
                )
                break
            embed, hidden = _thinker_traces(sample)
            prompt_view = _talker_prompt(sample)
            thinker_embeds.append(embed)
            thinker_hiddens.append(hidden)
            talker_prompts.append(prompt_view)
            codec_targets.append(targets)

        if not samples and failure is None:
            failure = "micro-batch is empty."

        _agree_on_the_batch(0 if failure else len(codec_targets), failure, self.device)
        return {
            "thinker_embeds": thinker_embeds,
            "thinker_hiddens": thinker_hiddens,
            "talker_prompts": talker_prompts,
            "codec_targets": codec_targets,
        }

    @post_forward("forward")
    def forward_post(self, **outputs: Any) -> Dict[str, Any]:
        conversation = self._conversation_carrier
        self._conversation_carrier = None
        result: Dict[str, Any] = {"conversation_list": conversation}
        if "loss" in outputs and outputs["loss"] is not None:
            result["_loss"] = outputs["loss"]
        return result


class DuplexOmniTalker(InferenceMixin, PretrainedOmniModule, TrainingMixin, BaseMixin):
    """DuplexOmni Talker (MoE backbone + Code Predictor MTP) SeedOmni module."""

    config_class = DuplexOmniTalkerConfig
    base_model_prefix = "duplexomni_talker"
    main_input_name = "inputs_embeds"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3OmniMoeTalkerDecoderLayer"]

    def __init__(self, config: DuplexOmniTalkerConfig):
        super().__init__(config)
        self.talker = Qwen3OmniMoeTalkerForConditionalGeneration(config.talker_config)
        # Live cross-tick KV-cache & dual-channel history for Tick-Driven inference.
        self._kv_cache: Optional[DynamicCache] = None
        self._seen_tokens: int = 0
        self._history_blocks: List[TalkerHistoryBlock] = []
        self.post_init()
        # Upstream ``Qwen3OmniMoeTalkerTextExperts`` allocates fused ``gate_up_proj``
        # and ``down_proj`` with ``torch.empty`` and marks ``_is_hf_initialized=True``
        # without initializing them in transformers 5.x, leaving uninitialized memory
        # (including NaN) on fresh/toy instantiation. Initialize them explicitly here
        # whenever the parameters live on a real (non-meta) device.
        std = float(getattr(self.config.talker_config.text_config, "initializer_range", 0.02))
        with torch.no_grad():
            for name, param in self.talker.named_parameters():
                if name.endswith(("experts.gate_up_proj", "experts.down_proj")) and param.device.type != "meta":
                    param.normal_(mean=0.0, std=std)
        # DuplexOmniTalker consumes SP-gathered per-sample Thinker traces and runs on
        # unsharded Talker / Code Predictor sequences. Native HF attention backends
        # (``eager`` / ``sdpa`` / ``flash_attention_2``) avoid unintended Ulysses
        # all-to-all inside Talker when the Thinker runs with ``ulysses_size > 1``.
        self._pin_non_sp_talker_attention()

    def _pin_non_sp_talker_attention(self) -> None:
        _map = {
            "veomni_eager": "eager",
            "veomni_sdpa": "sdpa",
            "veomni_flash_attention_2": "flash_attention_2",
            "veomni_flash_attention_3": "flash_attention_3",
            "veomni_flash_attention_4": "flash_attention_4",
        }
        for cfg in (
            self.talker.config,
            self.talker.model.config,
            self.talker.code_predictor.config,
            self.talker.code_predictor.model.config,
        ):
            cur = getattr(cfg, "_attn_implementation", None)
            if cur in _map:
                cfg._attn_implementation = _map[cur]

    @property
    def compute_dtype(self) -> torch.dtype:
        return self.talker.codec_head.weight.dtype

    def reset_global_inference_state(self) -> None:
        super().reset_global_inference_state()
        self._kv_cache = None
        self._seen_tokens = 0
        self._history_blocks = []

    def reset_local_inference_state(self) -> None:
        # Local reset fires between FSM phases; keep `_kv_cache`, `_seen_tokens`,
        # and `_history_blocks` LIVE across 480 ms ticks!
        super().reset_local_inference_state()

    @property
    def history_blocks(self) -> List[TalkerHistoryBlock]:
        """Dual-channel (token + embedding) per-tick history blocks accumulated so far."""
        return self._history_blocks

    def freeze_model(self) -> None:
        if self.config.freeze:
            self.requires_grad_(False)

    def _build_codec_sum_embeds(self, rvq_codes: torch.Tensor) -> torch.Tensor:
        """Sum layer-0 Talker codec embeddings and layers 1..G-1 Code Predictor embeddings.

        Matches upstream ``Qwen3OmniE2EModel._build_codec_sum_embeds`` verbatim.
        Input ``rvq_codes`` has shape ``(B, G, K)``; returns ``(B, K, D)``.
        """
        talker = self.talker
        code_predictor = talker.code_predictor
        num_groups = self.config.talker_config.num_code_groups
        if rvq_codes.dim() == 2:
            rvq_codes = rvq_codes.unsqueeze(0)
        if rvq_codes.shape[1] != num_groups:
            raise ValueError(
                f"duplexomni_talker: expected rvq_codes with {num_groups} code groups, got {tuple(rvq_codes.shape)}."
            )
        dtype = self.compute_dtype
        summed = talker.get_input_embeddings()(rvq_codes[:, 0, :]).to(dtype)
        predictor_embeds = code_predictor.get_input_embeddings()
        for group_idx in range(1, num_groups):
            summed = summed + predictor_embeds[group_idx - 1](rvq_codes[:, group_idx, :]).to(dtype)
        return summed

    def build_assistant_scaffold(
        self,
        thinker_embed: torch.Tensor,
        thinker_top_hidden: torch.Tensor,
    ) -> torch.Tensor:
        """Project ``(thinker_embed, thinker_top_hidden)`` into Talker conditioning ``C_i``.

        ``C_i = text_projection(E) + hidden_projection(H)``.
        """
        dtype = self.compute_dtype
        emb_proj = self.talker.text_projection(thinker_embed.to(device=self.device, dtype=dtype)).to(dtype)
        hid_proj = self.talker.hidden_projection(thinker_top_hidden.to(device=self.device, dtype=dtype)).to(dtype)
        return emb_proj + hid_proj

    def _build_target_codec_inputs(self, turn_codes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build ``[emb(BOS), sum_codec_embeds(Q_i), emb(EOS)]`` and labels ``[-100, Q_i[0], EOS]``."""
        talker = self.talker
        cfg = self.config.talker_config
        dtype = self.compute_dtype
        device = turn_codes.device
        batch_size = turn_codes.shape[0]

        codec_sum_embeds = self._build_codec_sum_embeds(turn_codes)
        bos_ids = torch.full((batch_size, 1), cfg.codec_bos_id, dtype=torch.long, device=device)
        eos_ids = torch.full((batch_size, 1), cfg.codec_eos_token_id, dtype=torch.long, device=device)
        bos_embed = talker.get_input_embeddings()(bos_ids).to(dtype)
        eos_embed = talker.get_input_embeddings()(eos_ids).to(dtype)

        inputs_embeds = torch.cat((bos_embed, codec_sum_embeds, eos_embed), dim=1)
        bos_labels = torch.full((batch_size, 1), IGNORE_INDEX, dtype=torch.long, device=device)
        labels = torch.cat((bos_labels, turn_codes[:, 0, :], eos_ids), dim=1)
        return inputs_embeds, labels

    def _resolve_talker_max_seq_len(self) -> int:
        if self.config.talker_max_seq_len > 0:
            return int(self.config.talker_max_seq_len)
        return int(getattr(self.config.talker_config.text_config, "max_position_embeddings", 0) or 0)

    def build_interleaved_sequence(
        self,
        *,
        thinker_embed: torch.Tensor,
        thinker_hidden: torch.Tensor,
        talker_prompt: Dict[str, Any],
        codec_targets: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor, List[_DuplexTurnInfo]]:
        """Assemble the assistant-only cross-slice interleaved Talker sequence for one sample.

        Matches upstream ``Qwen3OmniE2EModel._build_talker_interleaved_batch`` verbatim:
        * Finds all ChatML assistant segments ``[start, end)`` via ``im_start_token_id``
          and ``assistant_token_id``.
        * Applies truncation-safe ``assistant_shift = max(0, assistant_total_count - len(segments))``.
        * For each supervised turn ``i``, omits the last token of the assistant segment
          (``visible_end = end - 1``) when projecting ``C_i = text_proj(E) + hidden_proj(H)``.
        * Appends ``[emb(BOS), sum_codec_embeds(Q_i), emb(EOS)]`` with labels
          ``[-100 * len(C_i), -100, Q_i[0], codec_EOS]``.
        * Evicts earliest turns if total sequence length exceeds ``talker_max_seq_len``.
        """
        input_ids = talker_prompt["input_ids"]
        im_start_id = int(talker_prompt["im_start_token_id"])
        assistant_id = int(talker_prompt["role_token_ids"]["assistant"])
        assistant_total_count = talker_prompt.get("assistant_total_count")

        assistant_segments = collect_assistant_segments(input_ids, im_start_id, assistant_id)
        if not assistant_segments:
            raise ValueError("duplexomni_talker: no assistant segments found in talker_prompt['input_ids'].")
        segments_by_idx = {seg["assistant_idx"]: seg for seg in assistant_segments}

        assistant_shift = 0
        if assistant_total_count is not None and int(assistant_total_count) > len(assistant_segments):
            assistant_shift = int(assistant_total_count) - len(assistant_segments)

        rvq_codes = torch.as_tensor(codec_targets["codes"], dtype=torch.long, device=self.device)
        if rvq_codes.dim() == 2:
            rvq_codes = rvq_codes.unsqueeze(0)
        turn_boundaries = torch.as_tensor(codec_targets["turn_boundaries"], dtype=torch.long).reshape(-1)
        assistant_turn_indices = torch.as_tensor(codec_targets["assistant_turn_indices"], dtype=torch.long).reshape(-1)

        turn_specs: List[Dict[str, Any]] = []
        total_seq_len = 0

        for turn_idx in range(int(assistant_turn_indices.numel())):
            assistant_idx = int(assistant_turn_indices[turn_idx].item())
            if assistant_idx < 0:
                raise ValueError(f"duplexomni_talker: negative assistant_idx={assistant_idx} at turn {turn_idx}.")
            local_idx = assistant_idx - assistant_shift
            if local_idx < 0:
                continue
            seg = segments_by_idx.get(local_idx)
            if seg is None:
                raise ValueError(
                    f"duplexomni_talker: codec turn references missing assistant segment "
                    f"assistant_idx={assistant_idx}, local_idx={local_idx}, available={sorted(segments_by_idx)}."
                )

            start, end = seg["start"], seg["end"]
            if end - start < 2:
                raise ValueError(
                    f"duplexomni_talker: assistant segment [{start}, {end}) must have >= 2 tokens for assist[:-1]."
                )
            visible_end = end - 1

            code_start = int(turn_boundaries[turn_idx].item())
            code_end = int(turn_boundaries[turn_idx + 1].item())
            if code_end <= code_start:
                raise ValueError(
                    f"duplexomni_talker: empty codec span [{code_start}, {code_end}) for assistant_idx={assistant_idx}."
                )
            turn_codes = rvq_codes[:, :, code_start:code_end]
            scaffold_embeds = self.build_assistant_scaffold(
                thinker_embed[:, start:visible_end, :],
                thinker_hidden[:, start:visible_end, :],
            )
            target_inputs, target_labels = self._build_target_codec_inputs(turn_codes)
            scaffold_len = int(scaffold_embeds.shape[1])
            labels_prefix = torch.full((1, scaffold_len), IGNORE_INDEX, dtype=torch.long, device=self.device)
            turn_labels = torch.cat((labels_prefix, target_labels), dim=1)
            turn_len = scaffold_len + int(target_inputs.shape[1])

            turn_specs.append(
                {
                    "assistant_idx": assistant_idx,
                    "local_assistant_idx": local_idx,
                    "scaffold_embeds": scaffold_embeds,
                    "target_inputs": target_inputs,
                    "labels": turn_labels,
                    "scaffold_len": scaffold_len,
                    "codec_len": int(turn_codes.shape[2]),
                    "codes": turn_codes,
                    "input_len": turn_len,
                }
            )
            total_seq_len += turn_len

        if not turn_specs:
            raise ValueError("duplexomni_talker: no valid talker turns remained after assistant/codec alignment.")

        max_seq_len = self._resolve_talker_max_seq_len()
        while turn_specs and max_seq_len > 0 and total_seq_len > max_seq_len:
            removed = turn_specs.pop(0)
            total_seq_len -= removed["input_len"]
        if not turn_specs:
            raise ValueError("duplexomni_talker: all talker turns were dropped by talker_max_seq_len filtering.")

        embeds_list: List[torch.Tensor] = []
        labels_list: List[torch.Tensor] = []
        turn_infos: List[_DuplexTurnInfo] = []
        seq_cursor = 0
        for turn in turn_specs:
            embeds_list.extend((turn["scaffold_embeds"], turn["target_inputs"]))
            labels_list.append(turn["labels"])
            turn_infos.append(
                _DuplexTurnInfo(
                    assistant_idx=turn["assistant_idx"],
                    local_assistant_idx=turn["local_assistant_idx"],
                    hidden_start=seq_cursor + turn["scaffold_len"],
                    codec_len=turn["codec_len"],
                    codes=turn["codes"],
                )
            )
            seq_cursor += turn["input_len"]

        full_inputs_embeds = torch.cat(embeds_list, dim=1)
        talker_labels = torch.cat(labels_list, dim=1)
        return full_inputs_embeds, talker_labels, turn_infos

    def _compute_mtp_loss(
        self,
        codec_hidden: torch.Tensor,
        rvq_codes: torch.Tensor,
        *,
        return_logits: bool = False,
    ) -> Tuple[torch.Tensor, int, Optional[torch.Tensor]]:
        """Compute exact Code Predictor residual CE over groups ``1..G-1``.

        ``codec_hidden`` has shape ``(1, T_total, D)`` (the hidden states at
        ``[BOS, Q_sum[0..K-2]]`` per turn); ``rvq_codes`` has shape ``(1, G, T_total)``.
        """
        code_predictor = self.talker.code_predictor
        predictor_embeds = code_predictor.get_input_embeddings()
        dtype = self.compute_dtype
        num_groups = int(rvq_codes.shape[1])
        num_mtp_layers = num_groups - 1
        hidden_dim = int(codec_hidden.shape[-1])

        hidden_flat = codec_hidden.reshape(-1, 1, hidden_dim).to(dtype)
        layer0_embed = self.talker.get_input_embeddings()(rvq_codes[:, 0, :]).reshape(-1, 1, hidden_dim).to(dtype)

        if self.config.mtp_mode == "sequential":
            # Upstream reference loop (`qwen3_omni_e2e.py:1077-1099`).
            total_sum = codec_hidden.new_zeros((), dtype=torch.float32)
            total_count = 0
            logits_per_layer: List[torch.Tensor] = []
            for mtp_layer_idx in range(num_mtp_layers):
                embed_list = [hidden_flat, layer0_embed]
                for prev_layer in range(mtp_layer_idx):
                    prev_codes = rvq_codes[:, prev_layer + 1, :]
                    embed_list.append(predictor_embeds[prev_layer](prev_codes).reshape(-1, 1, hidden_dim).to(dtype))
                mtp_inputs = torch.cat(embed_list, dim=1)
                mtp_out = code_predictor(
                    input_ids=None,
                    inputs_embeds=mtp_inputs,
                    generation_steps=mtp_layer_idx,
                    use_cache=False,
                )
                step_logits = mtp_out.logits[:, -1, :]
                target = rvq_codes[:, mtp_layer_idx + 1, :].reshape(-1)
                ce_sum, count = _cross_entropy_sum(step_logits, target)
                total_sum = total_sum + ce_sum
                total_count += count
                if return_logits:
                    logits_per_layer.append(step_logits)
            stacked_logits = torch.stack(logits_per_layer, dim=1) if return_logits else None
            return total_sum, total_count, stacked_logits

        # Fast mathematically identical single causal pass over length `G`.
        rows = [hidden_flat, layer0_embed]
        for prev_layer in range(num_mtp_layers - 1):
            prev_codes = rvq_codes[:, prev_layer + 1, :]
            rows.append(predictor_embeds[prev_layer](prev_codes).reshape(-1, 1, hidden_dim).to(dtype))
        mtp_inputs = torch.cat(rows, dim=1)
        predictor_hidden = code_predictor.model(
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=mtp_inputs,
            use_cache=False,
        ).last_hidden_state

        logits = torch.stack(
            [
                code_predictor.lm_head[layer_idx](predictor_hidden[:, layer_idx + 1, :])
                for layer_idx in range(num_mtp_layers)
            ],
            dim=1,
        )  # (T_total, G - 1, V_code)
        labels = rvq_codes[:, 1:, :].permute(0, 2, 1).reshape(-1, num_mtp_layers)
        ce_sum, count = _cross_entropy_sum(logits, labels)
        return ce_sum, count, (logits if return_logits else None)

    def score_sample(
        self,
        *,
        thinker_embed: torch.Tensor,
        thinker_hidden: torch.Tensor,
        talker_prompt: Dict[str, Any],
        codec_targets: Dict[str, Any],
        return_logits: bool = False,
    ) -> _DuplexSampleLosses:
        """Compute unreduced (sum, count) Talker AR and MTP losses for one time-sliced sample."""
        full_inputs_embeds, talker_labels, turn_infos = self.build_interleaved_sequence(
            thinker_embed=thinker_embed,
            thinker_hidden=thinker_hidden,
            talker_prompt=talker_prompt,
            codec_targets=codec_targets,
        )
        seq_len = int(full_inputs_embeds.shape[1])
        position_ids = _1d_talker_positions(0, seq_len, int(full_inputs_embeds.shape[0]), self.device)

        talker_out = self.talker.model(
            input_ids=None,
            attention_mask=None,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=full_inputs_embeds,
            use_cache=False,
        )
        talker_hidden = talker_out.last_hidden_state
        talker_logits = self.talker.codec_head(talker_hidden)

        # Causal shifted Talker AR cross entropy (`logits[:, :-1]` predicts `labels[:, 1:]`).
        shift_logits = talker_logits[:, :-1, :]
        shift_labels = talker_labels[:, 1:]
        ar_sum, ar_count = _cross_entropy_sum(shift_logits, shift_labels)

        # Gather predicting hidden states `[hidden_start .. hidden_start + codec_len)` per turn.
        mtp_hidden_chunks: List[torch.Tensor] = []
        mtp_code_chunks: List[torch.Tensor] = []
        for info in turn_infos:
            mtp_hidden_chunks.append(talker_hidden[:, info.hidden_start : info.hidden_start + info.codec_len, :])
            mtp_code_chunks.append(info.codes)
        codec_hidden = torch.cat(mtp_hidden_chunks, dim=1)
        mtp_codes = torch.cat(mtp_code_chunks, dim=2)

        mtp_sum, mtp_count, mtp_logits = self._compute_mtp_loss(codec_hidden, mtp_codes, return_logits=return_logits)
        return _DuplexSampleLosses(
            ar_sum=ar_sum,
            ar_count=ar_count,
            mtp_sum=mtp_sum,
            mtp_count=mtp_count,
            talker_logits=talker_logits if return_logits else None,
            mtp_logits=mtp_logits if return_logits else None,
        )

    def forward(
        self,
        *,
        thinker_embeds: Sequence[torch.Tensor],
        thinker_hiddens: Sequence[torch.Tensor],
        talker_prompts: Sequence[Dict[str, Any]],
        codec_targets: Sequence[Dict[str, Any]],
        ar_loss_weight: Optional[float] = None,
        mtp_loss_weight: Optional[float] = None,
        return_details: bool = False,
    ) -> Dict[str, Any]:
        """Teacher-forced cross-slice Talker AR + MTP training forward."""
        lengths = {
            "thinker_embeds": len(thinker_embeds),
            "thinker_hiddens": len(thinker_hiddens),
            "talker_prompts": len(talker_prompts),
            "codec_targets": len(codec_targets),
        }
        if len(set(lengths.values())) != 1:
            raise ValueError(f"duplexomni_talker: mismatched input lengths: {lengths}.")
        if not codec_targets:
            raise ValueError("duplexomni_talker: empty micro-batch.")

        ar_sum: Any = 0.0
        mtp_sum: Any = 0.0
        ar_count = 0
        mtp_count = 0
        last_parts: Optional[_DuplexSampleLosses] = None

        for embed, hidden, prompt_view, targets in zip(
            thinker_embeds, thinker_hiddens, talker_prompts, codec_targets, strict=True
        ):
            parts = self.score_sample(
                thinker_embed=embed,
                thinker_hidden=hidden,
                talker_prompt=prompt_view,
                codec_targets=targets,
                return_logits=return_details,
            )
            ar_sum = ar_sum + parts.ar_sum
            mtp_sum = mtp_sum + parts.mtp_sum
            ar_count += parts.ar_count
            mtp_count += parts.mtp_count
            last_parts = parts

        ar_loss = _reduce_across_ranks(ar_sum / max(ar_count, 1), ar_count)
        mtp_loss = _reduce_across_ranks(mtp_sum / max(mtp_count, 1), mtp_count)
        w_ar = self.config.ar_loss_weight if ar_loss_weight is None else float(ar_loss_weight)
        w_mtp = self.config.mtp_loss_weight if mtp_loss_weight is None else float(mtp_loss_weight)
        total_loss = w_ar * ar_loss + w_mtp * mtp_loss

        out: Dict[str, Any] = {"loss": total_loss}
        if return_details and last_parts is not None:
            out.update(
                ar_loss=ar_loss.detach(),
                mtp_loss=mtp_loss.detach(),
                talker_logits=last_parts.talker_logits,
                mtp_logits=last_parts.mtp_logits,
            )
        return out

    @torch.no_grad()
    def _predict_residual_groups(
        self,
        talker_hidden: torch.Tensor,
        layer0_code: torch.Tensor,
        *,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.8,
    ) -> torch.Tensor:
        """Autoregressively predict residual codebooks ``1..G-1`` for one frame.

        Returns ``(1, G, 1)`` full RVQ codes for the frame.
        """
        code_predictor = self.talker.code_predictor
        predictor_embeds = code_predictor.get_input_embeddings()
        num_groups = self.config.talker_config.num_code_groups
        dtype = self.compute_dtype

        layer0_embed = self.talker.get_input_embeddings()(layer0_code.view(1, 1)).to(dtype)
        seq = torch.cat((talker_hidden.to(dtype), layer0_embed), dim=1)  # (1, 2, D)
        frame_codes = [layer0_code.view(1)]

        cp_cache = DynamicCache()
        for layer_idx in range(num_groups - 1):
            step_in = seq if layer_idx == 0 else predictor_embeds[layer_idx - 1](frame_codes[-1].view(1, 1)).to(dtype)
            cp_out = code_predictor.model(
                input_ids=None,
                attention_mask=None,
                position_ids=None,
                past_key_values=cp_cache,
                inputs_embeds=step_in,
                use_cache=True,
            )
            cp_cache = cp_out.past_key_values
            logits = code_predictor.lm_head[layer_idx](cp_out.last_hidden_state[:, -1, :])
            next_code = _sample_from_logits(
                logits,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            frame_codes.append(next_code.view(1))

        return torch.stack(frame_codes, dim=1).unsqueeze(-1)  # (1, G, 1)

    @torch.no_grad()
    def generate_tick_codes(
        self,
        *,
        thinker_embed: torch.Tensor,
        thinker_hidden: torch.Tensor,
        generation_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Incrementally generate ``K`` RVQ frames for one 480 ms tick using persistent live KV-Cache.

        Appends ``[C_t, emb(BOS)]`` -> generates ``K`` frames (feeding each frame's
        ``sum_codec_embeds`` into the live KV-Cache) -> closes the tick with
        ``emb(EOS)``.

        Returns
        -------
        codes:
            ``LongTensor[G, K]`` generated RVQ codes for this tick.
        step_logits:
            ``FloatTensor[K, V_codec]`` layer-0 logits at each of the ``K`` frame
            steps (useful for KV-cache vs full-recomputation numerical parity checks).
        """
        gen_kwargs = generation_kwargs or {}
        cfg = self.config.talker_config
        dtype = self.compute_dtype
        num_frames = int(gen_kwargs.get("talker_frames_per_tick", self.config.real_codec_tokens_per_turn))
        do_sample = bool(gen_kwargs.get("talker_do_sample", False))
        temperature = float(gen_kwargs.get("talker_temperature", 1.0))
        top_k = int(gen_kwargs.get("talker_top_k", 50))
        top_p = float(gen_kwargs.get("talker_top_p", 0.8))
        cp_do_sample = bool(gen_kwargs.get("talker_code_predictor_do_sample", do_sample))

        vocab_size = int(cfg.text_config.vocab_size)
        suppress_tokens = [i for i in range(max(0, vocab_size - 1024), vocab_size) if i != cfg.codec_eos_token_id]
        # During the fixed K-frame window of a 480 ms slice, also prevent premature EOS
        # so the tick emits a complete 480 ms audio chunk (matches upstream `server_talker.py`).
        if cfg.codec_eos_token_id not in suppress_tokens:
            frame_suppress = [*suppress_tokens, cfg.codec_eos_token_id]
        else:
            frame_suppress = suppress_tokens

        if self._kv_cache is None:
            self._kv_cache = DynamicCache()

        # 1. Project current tick's conditioning scaffold `C_t` + prepend `BOS`.
        c_t = self.build_assistant_scaffold(thinker_embed, thinker_hidden)  # (1, L_c, D)
        bos_id = torch.tensor([[cfg.codec_bos_id]], dtype=torch.long, device=self.device)
        eos_id = torch.tensor([[cfg.codec_eos_token_id]], dtype=torch.long, device=self.device)
        bos_embed = self.talker.get_input_embeddings()(bos_id).to(dtype)
        eos_embed = self.talker.get_input_embeddings()(eos_id).to(dtype)

        prefill_embeds = torch.cat((c_t, bos_embed), dim=1)  # (1, L_c + 1, D)
        prefill_len = int(prefill_embeds.shape[1])
        pos = _1d_talker_positions(self._seen_tokens, prefill_len, 1, self.device)
        out = self.talker.model(
            input_ids=None,
            attention_mask=None,
            position_ids=pos,
            past_key_values=self._kv_cache,
            inputs_embeds=prefill_embeds,
            use_cache=True,
        )
        self._kv_cache = out.past_key_values
        self._seen_tokens += prefill_len
        last_hidden = out.last_hidden_state[:, -1:, :]  # hidden at BOS -> predicts frame 0

        # 2. Autoregressively generate `num_frames` RVQ frames, advancing live KV-Cache.
        frame_codes_list: List[torch.Tensor] = []
        frame_sum_embeds_list: List[torch.Tensor] = []
        step_logits_list: List[torch.Tensor] = []

        for _ in range(num_frames):
            logits = self.talker.codec_head(last_hidden[:, 0, :])  # (1, V_codec)
            step_logits_list.append(logits[0].float().detach())
            layer0_code = _sample_from_logits(
                logits,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                suppress_tokens=frame_suppress if vocab_size > 2048 else [cfg.codec_eos_token_id],
            )
            frame_codes = self._predict_residual_groups(
                last_hidden,
                layer0_code,
                do_sample=cp_do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )  # (1, G, 1)
            frame_sum_embed = self._build_codec_sum_embeds(frame_codes)  # (1, 1, D)
            frame_codes_list.append(frame_codes)
            frame_sum_embeds_list.append(frame_sum_embed)

            step_pos = _1d_talker_positions(self._seen_tokens, 1, 1, self.device)
            step_out = self.talker.model(
                input_ids=None,
                attention_mask=None,
                position_ids=step_pos,
                past_key_values=self._kv_cache,
                inputs_embeds=frame_sum_embed,
                use_cache=True,
            )
            self._kv_cache = step_out.past_key_values
            self._seen_tokens += 1
            last_hidden = step_out.last_hidden_state[:, -1:, :]

        # 3. Close the tick with `emb(EOS)` in the live KV-Cache so next tick sees `[..., C_t, BOS, Q_t, EOS]`.
        eos_pos = _1d_talker_positions(self._seen_tokens, 1, 1, self.device)
        eos_out = self.talker.model(
            input_ids=None,
            attention_mask=None,
            position_ids=eos_pos,
            past_key_values=self._kv_cache,
            inputs_embeds=eos_embed,
            use_cache=True,
        )
        self._kv_cache = eos_out.past_key_values
        self._seen_tokens += 1

        # 4. Record dual-channel history block (token channel + embedding channel).
        tick_codes = torch.cat(frame_codes_list, dim=2).squeeze(0)  # (G, K)
        tick_sum_embeds = torch.cat(frame_sum_embeds_list, dim=1)  # (1, K, D)
        embedding_channel = torch.cat((c_t, bos_embed, tick_sum_embeds, eos_embed), dim=1).detach()
        token_channel = torch.cat(
            (
                torch.full((int(c_t.shape[1]),), cfg.codec_pad_id, dtype=torch.long, device=self.device),
                torch.tensor([cfg.codec_bos_id], dtype=torch.long, device=self.device),
                tick_codes[0],
                torch.tensor([cfg.codec_eos_token_id], dtype=torch.long, device=self.device),
            ),
            dim=0,
        )
        self._history_blocks.append(
            TalkerHistoryBlock(
                tick_idx=len(self._history_blocks),
                conditioning_embeds=c_t.detach(),
                codes=tick_codes.detach(),
                token_channel_ids=token_channel.detach(),
                embedding_channel_embeds=embedding_channel,
            )
        )
        return tick_codes, torch.stack(step_logits_list, dim=0)


def _create_duplexomni_talker_checkpoint_tensor_converter(model: "DuplexOmniTalker"):
    return Qwen3OmniMoeCheckpointTensorConverter(num_experts=model.config.talker_config.text_config.num_experts)


DuplexOmniTalker._create_checkpoint_tensor_converter = staticmethod(
    _create_duplexomni_talker_checkpoint_tensor_converter
)
DuplexOmniTalker._convert_fqn_to_index_mapping = staticmethod(convert_qwen3_omni_moe_fqn_to_index_mapping)


__all__ = [
    "DuplexOmniTalker",
    "SIGNAL_CODES_DONE",
    "SIGNAL_SKIP_VOCODE",
    "TalkerHistoryBlock",
    "collect_assistant_segments",
]
