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
#
# Upstream-Module: Qwen-Audio-Jev (FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) modeling_jev.py and audio_jev.py
# Base-Transformers-Version: 5.24.1

"""Qwen-Audio-3.1-Jev-Tiny audio decision model for VeOmni training.

The released model combines a Qwen3.5 dense text backbone with a Qwen3-block
audio encoder, an audio adaptor that projects encoded frames into the text
embedding space, and three linear decision heads (Choice, Noul, Score) that
read the hidden state at the final ``<decide>`` token. The upstream
``JevForAudioDecision.forward`` is inference-only (one question, no
gradients); this port keeps the same module layout and state-dict names while
adding a packed, batched training forward with the upstream per-head
supervised loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import initialization as init
from transformers.modeling_outputs import ModelOutput

from veomni.models.modeling_base import VeOmniPreTrainedModel
from veomni.utils.constants import AUDIO_INPUT_INDEX, IGNORE_INDEX

from ..qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding
from ..qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet, Qwen3_5RMSNorm, Qwen3_5TextModel
from .configuration_qwen_audio_jev import QwenAudioJevConfig


__all__ = [
    "QwenAudioJevAudioAdaptor",
    "QwenAudioJevAudioEncoder",
    "QwenAudioJevDecisionHeads",
    "QwenAudioJevForAudioDecision",
    "QwenAudioJevOutput",
    "collate_audio_jev_metadata",
    "qwen_audio_jev_decision_loss",
    "qwen_audio_jev_position_ids",
]


# ============================================================================
# Data hooks (module-level so they stay picklable for DataLoader workers)
# ============================================================================


def qwen_audio_jev_position_ids(input_ids: torch.Tensor | None = None, **kwargs: Any) -> dict[str, torch.Tensor]:
    """Position ids for text-only prompts: one flat sequence per sample."""
    if input_ids is None:
        raise ValueError("qwen_audio_jev_position_ids requires input_ids.")
    length = input_ids.shape[-1]
    return {"position_ids": torch.arange(length, dtype=torch.long)}


def build_jev_metadata(
    speech_features: list[torch.Tensor],
    feature_beg: list[int],
    feature_len: list[int],
    decision_positions: list[int],
    *,
    window_size: int,
    frames_per_token: int,
) -> dict[str, Any]:
    """Pad audio attachments into encoder chunks and record their token spans.

    ``speech_features`` holds one ``[frames, mel_bins]`` tensor per attachment.
    Long attachments are split into ``window_size``-frame windows, matching the
    upstream encoder that encodes each window independently and concatenates
    the results. All values are CPU tensors or Python lists so the forward pass
    reads them without a host-device sync.
    """
    if not speech_features or len(speech_features) != len(feature_beg) or len(feature_beg) != len(feature_len):
        raise ValueError("Audio attachments, feature spans and placeholder counts must align.")
    if len(decision_positions) == 0:
        raise ValueError("At least one decision position is required.")

    chunk_starts: list[tuple[int, int]] = []
    attachment_chunk_counts: list[int] = []
    attachment_feature_start = 0
    for features in speech_features:
        if features.ndim != 2:
            raise ValueError(f"Expected audio features [frames, mel_bins], got {tuple(features.shape)}.")
        frames = features.shape[0]
        count = 0
        for window_start in range(0, frames, window_size):
            chunk_starts.append((attachment_feature_start + window_start, min(window_size, frames - window_start)))
            count += 1
        if count == 0:
            raise ValueError("Audio attachments must contain at least one frame.")
        attachment_chunk_counts.append(count)
        attachment_feature_start += frames

    all_features = torch.cat(speech_features, dim=0).float()
    max_frames = max(length for _, length in chunk_starts)
    padded_features = all_features.new_zeros((len(chunk_starts), max_frames, all_features.shape[-1]))
    chunk_lengths = torch.empty(len(chunk_starts), dtype=torch.long)
    for index, (start, length) in enumerate(chunk_starts):
        padded_features[index, :length] = all_features[start : start + length]
        chunk_lengths[index] = length

    chunk_token_counts = [(length + frames_per_token - 1) // frames_per_token for _, length in chunk_starts]
    token_cursor = 0
    for attachment, chunks in enumerate(attachment_chunk_counts):
        tokens = sum(chunk_token_counts[token_cursor : token_cursor + chunks])
        token_cursor += chunks
        if tokens != feature_len[attachment]:
            raise ValueError(
                f"Audio attachment {attachment} encodes to {tokens} tokens, but its placeholder span has "
                f"{feature_len[attachment]} tokens."
            )

    return {
        "speech_features": padded_features,
        "speech_lengths": chunk_lengths,
        "chunk_token_counts": chunk_token_counts,
        "attachment_chunk_counts": attachment_chunk_counts,
        "feature_beg": [int(begin) for begin in feature_beg],
        "feature_len": [int(count) for count in feature_len],
        "decision_positions": [int(position) for position in decision_positions],
    }


def _validate_jev_head_widths(
    batch: dict[str, Any],
    *,
    max_choice_options: int,
    max_score_levels: int,
) -> None:
    """Reject CPU-side requests whose candidates exceed the configured decision head."""
    choice_counts = batch.get("choice_counts")
    choice_labels = batch.get("choice_labels")
    if choice_counts is not None and choice_labels is not None:
        active = choice_labels != IGNORE_INDEX
        invalid = active & ((choice_counts > max_choice_options) | (choice_counts < 2))
        if bool(invalid.any()):
            raise ValueError(
                f"Choice questions need 2-{max_choice_options} options for this checkpoint; "
                f"got {choice_counts[active].tolist()}."
            )
    score_counts = batch.get("score_counts")
    score_labels = batch.get("score_labels")
    if score_counts is not None and score_labels is not None:
        active = score_labels != IGNORE_INDEX
        invalid = active & ((score_counts > max_score_levels) | (score_counts < 2))
        if bool(invalid.any()):
            raise ValueError(
                f"Score questions need 2-{max_score_levels} levels for this checkpoint; "
                f"got {score_counts[active].tolist()}."
            )


def _has_eager_linear_attention(modules: list[nn.Module]) -> bool:
    return any(
        module.veomni_causal_conv1d.impl == "eager" or module.veomni_chunk_gated_delta_rule.impl == "eager"
        for module in modules
    )


def _single_request_varlen_kwargs(
    linear_attn_modules: list[nn.Module], sequence_length: int, device: torch.device
) -> dict[str, Any]:
    """Varlen kwargs for one unpacked request (a single segment over the whole row).

    Full attention always receives the complete quartet. The Qwen3.5 linear-attention
    eager implementations only accept a dense single sequence (empty table); other
    backends (FLA/Triton/Ascend) take the real single-segment boundaries.
    """
    cu_seq_lens_q = torch.tensor([0, sequence_length], dtype=torch.int32, device=device)
    return {
        "cu_seq_lens_q": cu_seq_lens_q,
        "cu_seq_lens_k": cu_seq_lens_q,
        "max_length_q": sequence_length,
        "max_length_k": sequence_length,
        "linear_attn_cu_seq_lens_q": (
            torch.empty(0, dtype=torch.int32, device=device)
            if _has_eager_linear_attention(linear_attn_modules)
            else cu_seq_lens_q
        ),
    }


def _prepare_varlen_kwargs(
    provided: dict[str, Any],
    linear_attn_modules: list[nn.Module],
    *,
    sequence_length: int,
    device: torch.device,
    decision_positions: list[int],
    has_tail_padding: bool = False,
) -> dict[str, Any]:
    """Resolve attention/varlen kwargs, rejecting ambiguous or unsupported layouts.

    An unpacked request (single decision position, no explicit boundaries) gets a
    single ``[0, T]`` segment. Multiple decision positions are a packed row and
    require explicit cumulative boundaries; otherwise linear attention and the
    causal convolution would carry state across sample boundaries. Eager
    GatedDeltaNet ops only support one real segment, so a single collated sample
    (optionally followed by the collator's proven padding-only tail segment)
    passes them the empty sentinel while multiple real segments are rejected.
    """
    text_kwargs = dict(provided)
    if "cu_seq_lens_q" not in text_kwargs:
        if len(decision_positions) != 1:
            raise ValueError(
                "Packed qwen_audio_jev requests need explicit cu_seq_lens_q boundaries; "
                "use the collator metadata or pass cu_seq_lens_q/cu_seq_lens_k/max_length_q/max_length_k."
            )
        text_kwargs.update(_single_request_varlen_kwargs(linear_attn_modules, sequence_length, device))
        return text_kwargs
    if _has_eager_linear_attention(linear_attn_modules):
        cu_seq_lens_q = text_kwargs["cu_seq_lens_q"]
        # A trailing pad_to_length tail arrives as one extra padding-only segment
        # after the real sample boundaries; keep those full-attention boundaries.
        unpadded_single_segment = cu_seq_lens_q.numel() == 2 and len(decision_positions) == 1
        if not unpadded_single_segment:
            real_segment_count = cu_seq_lens_q.numel() - 1 - int(has_tail_padding)
            if real_segment_count != 1 or len(decision_positions) != 1:
                raise ValueError(
                    "Packed multi-segment qwen_audio_jev batches need a varlen-capable GatedDeltaNet backend; "
                    "eager causal_conv1d/chunk_gated_delta_rule only supports one real segment. Use micro_batch_size=1 "
                    "or select kernel-backed causal_conv1d_implementation/chunk_gated_delta_rule_implementation."
                )
        text_kwargs["linear_attn_cu_seq_lens_q"] = torch.empty(0, dtype=torch.int32, device=cu_seq_lens_q.device)
    return text_kwargs


def collate_audio_jev_metadata(
    batch: dict[str, Any],
    sp_pad: dict[str, int],
    *,
    window_size: int = 6000,
    frames_per_token: int = 16,
    max_choice_options: int = 64,
    max_score_levels: int = 10,
) -> None:
    """Model-owned collator hook: turn packed per-sample audio fields into metadata.

    Runs CPU-side in the collator after packing. It validates decision-head widths
    and that every audio placeholder span in ``input_ids`` matches the encoded
    token count, then writes ``batch["multimodal_metadata"]`` and drops the raw
    audio fields. ``input_ids`` may carry a trailing ``pad_to_length`` padding
    tail; decision positions stay at the ends of the real samples.
    """
    if any(value for value in sp_pad.values()):
        raise ValueError("qwen_audio_jev does not support sequence-parallel padding.")
    _validate_jev_head_widths(batch, max_choice_options=max_choice_options, max_score_levels=max_score_levels)

    audio_features = batch.pop("audio_features")
    feature_lengths = batch.pop("audio_feature_lengths").tolist()
    spans = batch.pop("audio_spans")
    num_attachments = batch.pop("audio_num_attachments").tolist()
    sample_lengths = batch.pop("audio_sample_length").tolist()

    input_ids = batch["input_ids"]
    if input_ids.dim() != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"Packed qwen_audio_jev batches need input_ids [1, T], got {tuple(input_ids.shape)}.")
    if len(num_attachments) != len(sample_lengths) or sum(num_attachments) != len(feature_lengths):
        raise ValueError("Packed audio attachment counts do not match the packed samples.")
    if spans.shape != (len(feature_lengths), 2):
        raise ValueError(f"Expected audio_spans [{len(feature_lengths)}, 2], got {tuple(spans.shape)}.")
    if sum(sample_lengths) > input_ids.shape[-1]:
        raise ValueError(
            f"Packed sample lengths sum to {sum(sample_lengths)}, more than input_ids' {input_ids.shape[-1]} tokens."
        )

    speech_features = []
    cursor = 0
    for length in feature_lengths:
        speech_features.append(audio_features[cursor : cursor + length])
        cursor += length
    if cursor != audio_features.shape[0]:
        raise ValueError(f"Packed audio features have {audio_features.shape[0]} frames, expected {cursor}.")

    sample_starts = []
    running = 0
    for length in sample_lengths:
        sample_starts.append(running)
        running += length
    attachment_samples = [sample_index for sample_index, count in enumerate(num_attachments) for _ in range(count)]
    feature_beg = [
        sample_starts[sample] + int(local_beg)
        for sample, local_beg in zip(attachment_samples, spans[:, 0].tolist(), strict=True)
    ]
    feature_len = spans[:, 1].tolist()
    decision_positions = [start + length - 1 for start, length in zip(sample_starts, sample_lengths, strict=True)]

    placeholder_mask = input_ids[0] == AUDIO_INPUT_INDEX
    if int(placeholder_mask.sum()) != sum(feature_len):
        raise ValueError(
            f"Packed audio placeholders ({int(placeholder_mask.sum())}) do not match the audio spans ({sum(feature_len)})."
        )
    for begin, count in zip(feature_beg, feature_len, strict=True):
        if not bool(placeholder_mask[begin : begin + count].all()):
            raise ValueError(f"Audio placeholder span [{begin}, {begin + count}) is not fully placed in input_ids.")

    metadata = build_jev_metadata(
        speech_features,
        feature_beg,
        feature_len,
        decision_positions,
        window_size=window_size,
        frames_per_token=frames_per_token,
    )
    # Host-side presence of a pad_to_length tail, so the forward pass never
    # has to extract the tail length scalar from a device tensor.
    metadata["has_tail_padding"] = sum(sample_lengths) < input_ids.shape[-1]
    batch["multimodal_metadata"] = metadata


# ============================================================================
# Decision loss (upstream supervised_loss, batched)
# ============================================================================


def _zero_loss(logits: torch.Tensor) -> torch.Tensor:
    """Graph-connected zero so unused heads still report a differentiable loss."""
    return (logits.float() * 0.0).sum()


def qwen_audio_jev_decision_loss(
    choice_logits: torch.Tensor,
    noul_logits: torch.Tensor,
    score_logits: torch.Tensor,
    *,
    choice_labels: torch.Tensor | None = None,
    choice_counts: torch.Tensor | None = None,
    noul_labels: torch.Tensor | None = None,
    score_labels: torch.Tensor | None = None,
    score_counts: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Supervised Jev loss over the active rows of a micro batch.

    Returns ``({"jev_loss": loss}, aux_metrics)``. ``jev_loss`` is the sum of the
    active per-row losses divided by the number of supervised rows (a row has
    any active head, i.e. a label other than ``IGNORE_INDEX``), so VeOmni's
    ``mean_global_loss`` reweights it by the global supervised-row count
    (``jev_labels``) across micro batches and DP ranks and yields the global mean
    over all supervised questions. The per-head means in ``aux_metrics`` are
    diagnostic only.

    Per-row math avoids boolean row selection, whose nonzero index build forces
    a host-device sync on CUDA. Inactive rows use safe target indices and are
    masked out before reduction; every head yields an exact differentiable zero
    when it has no active rows, and targets are validated by the data transform.
    """
    for name, labels in (("noul_labels", noul_labels), ("score_labels", score_labels)):
        if labels is not None and labels.is_floating_point() and labels.dtype != torch.float32:
            raise ValueError(
                f"qwen_audio_jev {name} must stay float32 to preserve fractional targets (got {labels.dtype}); "
                "under FSDP2 mixed precision set "
                "accelerator.fsdp_config.mixed_precision.cast_forward_inputs: false."
            )
    device = choice_logits.device
    batch_size = choice_logits.shape[0]

    if choice_labels is None or choice_counts is None:
        active_choice = torch.zeros(batch_size, dtype=torch.bool, device=device)
        choice_sum = _zero_loss(choice_logits)
    else:
        active_choice = choice_labels != IGNORE_INDEX
        option_counts = torch.where(active_choice, choice_counts, torch.zeros_like(choice_counts)).long()
        targets = torch.where(active_choice, choice_labels, torch.zeros_like(choice_labels)).long()
        logits = choice_logits.float()
        option_mask = torch.arange(logits.shape[-1], device=device)[None, :] < option_counts[:, None]
        log_probs = F.log_softmax(logits.masked_fill(~option_mask, torch.finfo(logits.dtype).min), dim=-1)
        row_loss = -log_probs.gather(-1, targets[:, None]).squeeze(-1)
        choice_sum = (row_loss * active_choice.float()).sum()

    if noul_labels is None:
        active_noul = torch.zeros(batch_size, dtype=torch.bool, device=device)
        noul_sum = _zero_loss(noul_logits)
    else:
        active_noul = noul_labels != IGNORE_INDEX
        targets = torch.where(active_noul, noul_labels, torch.zeros_like(noul_labels)).float()
        row_loss = F.binary_cross_entropy_with_logits(noul_logits.float(), targets, reduction="none")
        noul_sum = (row_loss * active_noul.float()).sum()

    if score_labels is None or score_counts is None:
        active_score = torch.zeros(batch_size, dtype=torch.bool, device=device)
        score_sum = _zero_loss(score_logits)
    else:
        active_score = score_labels != IGNORE_INDEX
        level_counts = torch.where(active_score, score_counts, torch.zeros_like(score_counts)).long()
        targets = torch.where(active_score, score_labels, torch.zeros_like(score_labels)).float()
        lower = targets.floor()
        fraction = targets - lower
        levels = torch.arange(score_logits.shape[-1], device=device)[None, :]
        distribution = (levels == lower.long()[:, None]).float() * (1.0 - fraction)[:, None]
        distribution = distribution + (levels == targets.ceil().long()[:, None]).float() * fraction[:, None]
        level_mask = levels < level_counts[:, None]
        logits = score_logits.float()
        log_probs = F.log_softmax(logits.masked_fill(~level_mask, torch.finfo(logits.dtype).min), dim=-1)
        row_loss = -(distribution * log_probs).sum(dim=-1)
        score_sum = (row_loss * active_score.float()).sum()

    supervised = (active_choice | active_noul | active_score).float().sum().clamp_min(1.0)
    losses = {"jev_loss": (choice_sum + noul_sum + score_sum) / supervised}
    aux_metrics = {
        "choice_loss": choice_sum / active_choice.float().sum().clamp_min(1.0),
        "noul_loss": noul_sum / active_noul.float().sum().clamp_min(1.0),
        "score_loss": score_sum / active_score.float().sum().clamp_min(1.0),
    }
    return losses, aux_metrics


# ============================================================================
# Audio encoder, adaptor and decision heads
# ============================================================================


class JevAudioConv1d(nn.Module):
    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.conv = nn.Conv1d(input_size, output_size, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class QwenAudioJevAudioEncoder(nn.Module):
    """Qwen3 audio blocks with bidirectional attention inside each causal block."""

    def __init__(self, config: QwenAudioJevConfig):
        super().__init__()
        audio = config.audio_config
        size = audio["encoder_dim"]
        self.conv1 = JevAudioConv1d(audio["input_size"], audio["conv_dim"])
        self.conv2 = JevAudioConv1d(audio["conv_dim"], size)
        self.block_size = audio["block_causal_size"]
        encoder_config = config.build_audio_encoder_config()
        self.rotary_emb = Qwen3RotaryEmbedding(encoder_config)
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(encoder_config, layer_idx) for layer_idx in range(encoder_config.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(size, eps=audio["rms_norm_eps"], config=encoder_config)

    def forward(self, speech: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.gelu(self.conv1(speech.transpose(1, 2)))
        # conv1's bias keeps rows past the valid length non-zero; zero them so
        # conv2 pads with zeros exactly like a single-clip (unpadded) encode,
        # keeping batched audio features independent of the longest peer.
        conv1_lengths = (lengths + 1) // 2
        conv1_valid = torch.arange(x.shape[-1], device=x.device)[None, :] < conv1_lengths[:, None]
        x = x.masked_fill(~conv1_valid[:, None, :], 0)
        x = F.gelu(self.conv2(x)).transpose(1, 2)
        lengths = (conv1_lengths + 1) // 2
        valid = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        positions = torch.arange(x.shape[1], device=x.device)
        blocks = positions // self.block_size
        # Bidirectional within a block, causal across blocks, padded keys masked.
        # Padded query rows attend to the visible keys instead of a fully blocked
        # row; their outputs are zeroed below, as in the upstream encoder.
        attention_mask = valid[:, None, None, :] & ((blocks[None, :] <= blocks[:, None]) | ~valid[:, None, None, :])
        position_embeddings = self.rotary_emb(x, positions[None, :])
        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask, position_embeddings=position_embeddings)
        return self.norm(x).masked_fill(~valid[..., None], 0), lengths


class QwenAudioJevAudioAdaptor(nn.Module):
    def __init__(self, config: QwenAudioJevConfig):
        super().__init__()
        audio = config.audio_config
        self.k = audio["adaptor_downsample_rate"]
        self.linear1 = nn.Linear(audio["encoder_dim"] * self.k, audio["adaptor_ffn_dim"])
        self.linear2 = nn.Linear(audio["adaptor_ffn_dim"], config.hidden_size)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, time, size = x.shape
        chunks = (time + self.k - 1) // self.k
        x = F.pad(x, (0, 0, 0, chunks * self.k - time)).reshape(batch, chunks, size * self.k)
        x = self.linear2(F.relu(self.linear1(x)))
        return x, (lengths + self.k - 1) // self.k


class QwenAudioJevDecisionHeads(nn.Module):
    def __init__(self, config: QwenAudioJevConfig):
        super().__init__()
        self.choice = nn.Linear(config.hidden_size, config.max_choice_options)
        self.noul = nn.Linear(config.hidden_size, 1)
        self.score = nn.Linear(config.hidden_size, config.max_score_levels)


@dataclass
class QwenAudioJevOutput(ModelOutput):
    loss: dict[str, torch.Tensor] | None = None
    aux_metrics: dict[str, torch.Tensor] | None = None
    choice_logits: torch.Tensor | None = None
    noul_logits: torch.Tensor | None = None
    score_logits: torch.Tensor | None = None
    decision_state: torch.Tensor | None = None


class QwenAudioJevForAudioDecision(VeOmniPreTrainedModel):
    config_class = QwenAudioJevConfig
    base_model_prefix = "language_model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3_5DecoderLayer", "Qwen3DecoderLayer"]
    _supports_sdpa = True

    def __init__(self, config: QwenAudioJevConfig):
        super().__init__(config)
        self.language_model = Qwen3_5TextModel(config.text_config)
        self.audio_encoder = QwenAudioJevAudioEncoder(config)
        self.audio_adaptor = QwenAudioJevAudioAdaptor(config)
        self.jev_decision_head = QwenAudioJevDecisionHeads(config)
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module):
        """Mirror ``Qwen3_5PreTrainedModel._init_weights`` for the embedded backbone.

        ``init_weights()`` dispatches through the root model's method, so the
        Qwen3.5 GatedDeltaNet scales and offset RMSNorm weights must be
        initialized here as well as on the standalone text model.
        """
        super()._init_weights(module)
        if isinstance(module, Qwen3_5GatedDeltaNet):
            init.ones_(module.dt_bias)
            init.copy_(
                module.A_log,
                torch.empty(module.num_v_heads, device=module.A_log.device).uniform_(0.01, 16).log_(),
            )
        elif isinstance(module, Qwen3_5RMSNorm):
            init.zeros_(module.weight)

    def get_input_embeddings(self):
        return self.language_model.embed_tokens

    def get_position_id_func(self):
        return qwen_audio_jev_position_ids

    def get_extra_collate_infos(self):
        # Concatenate along dim 0 so a packed micro batch keeps per-sample rows.
        # ``jev_labels`` marks each supervised question (one active row per
        # question) for the trainer's global loss normalization.
        return {
            "jev_labels": (0, False, None, None),
            "choice_labels": (0, False, None, None),
            "choice_counts": (0, False, None, None),
            "noul_labels": (0, False, None, None),
            "score_labels": (0, False, None, None),
            "score_counts": (0, False, None, None),
            "audio_features": (0, False, None, None),
            "audio_feature_lengths": (0, False, None, None),
            "audio_spans": (0, False, None, None),
            "audio_num_attachments": (0, False, None, None),
            "audio_sample_length": (0, False, None, None),
        }

    def get_metadata_collate_func(self):
        audio = self.config.audio_config
        frames_per_token = 4 * audio["adaptor_downsample_rate"]
        return partial(
            collate_audio_jev_metadata,
            window_size=audio["window_size"],
            frames_per_token=frames_per_token,
            max_choice_options=self.config.max_choice_options,
            max_score_levels=self.config.max_score_levels,
        )

    def encode_audio(self, speech_features: torch.Tensor, speech_lengths: torch.Tensor) -> torch.Tensor:
        """Encode padded audio chunks into per-chunk adapted embedding sequences."""
        dtype = self.audio_encoder.conv1.conv.weight.dtype
        encoded, lengths = self.audio_encoder(speech_features.to(dtype), speech_lengths)
        adapted, _ = self.audio_adaptor(encoded, lengths)
        return adapted

    def _resolve_metadata(
        self,
        multimodal_metadata: dict[str, Any] | None,
        speech: list[torch.Tensor] | None,
        feature_beg: list[int] | None,
        fake_token_len: list[int] | None,
        decision_positions: torch.Tensor | list[int] | None,
        decision_position: int | None,
    ) -> dict[str, Any]:
        if multimodal_metadata is not None:
            return dict(multimodal_metadata)
        # Runtime fallback for single-request input and third-party collators.
        if speech is None or feature_beg is None or fake_token_len is None:
            raise ValueError(
                "Provide `multimodal_metadata` (collator-precomputed) or `speech`, `feature_beg` and `fake_token_len`."
            )
        if (decision_position is None) == (decision_positions is None):
            raise ValueError("Provide one decision_position or decision_positions.")
        if isinstance(decision_positions, torch.Tensor):
            decision_positions = decision_positions.tolist()
        if isinstance(feature_beg, torch.Tensor):
            feature_beg = feature_beg.tolist()
        if isinstance(fake_token_len, torch.Tensor):
            fake_token_len = fake_token_len.tolist()
        positions = [int(decision_position)] if decision_positions is None else [int(p) for p in decision_positions]
        audio = self.config.audio_config
        return build_jev_metadata(
            list(speech),
            [int(begin) for begin in feature_beg],
            [int(count) for count in fake_token_len],
            positions,
            window_size=audio["window_size"],
            frames_per_token=4 * audio["adaptor_downsample_rate"],
        )

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        multimodal_metadata: dict[str, Any] | None = None,
        speech: list[torch.Tensor] | None = None,
        feature_beg: list[int] | None = None,
        fake_token_len: list[int] | None = None,
        decision_positions: torch.Tensor | list[int] | None = None,
        decision_position: int | None = None,
        choice_labels: torch.Tensor | None = None,
        choice_counts: torch.Tensor | None = None,
        noul_labels: torch.Tensor | None = None,
        score_labels: torch.Tensor | None = None,
        score_counts: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> QwenAudioJevOutput:
        if input_ids is None or input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError(
                f"qwen_audio_jev expects packed input_ids [1, T], got {None if input_ids is None else tuple(input_ids.shape)}."
            )
        metadata = self._resolve_metadata(
            multimodal_metadata, speech, feature_beg, fake_token_len, decision_positions, decision_position
        )
        provided_kwargs = {
            key: kwargs[key]
            for key in (
                "cu_seq_lens_q",
                "cu_seq_lens_k",
                "max_length_q",
                "max_length_k",
                "linear_attn_cu_seq_lens_q",
                "cu_seqlens_list_q",
                "chunk_indices_q",
                "chunk_indices_list_q",
                "attention_mask_is_all_ones",
            )
            if kwargs.get(key) is not None
        }
        gdn_layers = [layer.linear_attn for layer in self.language_model.layers if hasattr(layer, "linear_attn")]
        has_tail_padding = metadata.get("has_tail_padding")
        if has_tail_padding is None:
            tail_padding_length = kwargs.get("tail_padding_length")
            if isinstance(tail_padding_length, torch.Tensor):
                has_tail_padding = tail_padding_length.device.type == "cpu" and int(tail_padding_length) > 0
            else:
                has_tail_padding = tail_padding_length is not None and int(tail_padding_length) > 0
        text_kwargs = _prepare_varlen_kwargs(
            provided_kwargs,
            gdn_layers,
            sequence_length=input_ids.shape[-1],
            device=input_ids.device,
            decision_positions=metadata["decision_positions"],
            has_tail_padding=bool(has_tail_padding),
        )

        embeds = self.get_input_embeddings()(input_ids.clamp(min=0)).masked_fill(
            (input_ids == AUDIO_INPUT_INDEX)[..., None], 0
        )
        adapted = self.encode_audio(
            metadata["speech_features"].to(embeds.device), metadata["speech_lengths"].to(embeds.device)
        )
        chunk_starts = []
        cursor = 0
        for chunks in metadata["attachment_chunk_counts"]:
            chunk_starts.append((cursor, cursor + chunks))
            cursor += chunks
        chunk_token_counts = metadata["chunk_token_counts"]
        for attachment, (begin, count) in enumerate(
            zip(metadata["feature_beg"], metadata["feature_len"], strict=True)
        ):
            first, last = chunk_starts[attachment]
            pieces = [adapted[chunk, : chunk_token_counts[chunk]] for chunk in range(first, last)]
            value = torch.cat(pieces, dim=0) if len(pieces) > 1 else pieces[0]
            if value.shape[0] != count or begin < 0 or begin + count > input_ids.shape[1]:
                raise ValueError(
                    f"Audio attachment {attachment} embeds {value.shape[0]} tokens, expected {count} at [{begin}, {begin + count})."
                )
            embeds[0, begin : begin + count] = value.to(embeds.dtype)

        hidden = self.language_model(
            inputs_embeds=embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            **text_kwargs,
        ).last_hidden_state

        positions = torch.tensor(metadata["decision_positions"], dtype=torch.long, device=hidden.device)
        state = hidden[0, positions]
        heads = self.jev_decision_head
        choice_logits = heads.choice(state)
        noul_logits = heads.noul(state).squeeze(-1)
        score_logits = heads.score(state)

        loss = None
        aux_metrics = None
        if any(tensor is not None for tensor in (choice_labels, noul_labels, score_labels)):
            loss, aux_metrics = qwen_audio_jev_decision_loss(
                choice_logits,
                noul_logits,
                score_logits,
                choice_labels=choice_labels,
                choice_counts=choice_counts,
                noul_labels=noul_labels,
                score_labels=score_labels,
                score_counts=score_counts,
            )
        return QwenAudioJevOutput(
            loss=loss,
            aux_metrics=aux_metrics,
            choice_logits=choice_logits,
            noul_logits=noul_logits,
            score_logits=score_logits,
            decision_state=state,
        )
