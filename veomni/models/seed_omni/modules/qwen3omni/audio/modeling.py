"""Qwen3-Omni audio tower as a SeedOmni encoder module."""

from typing import Any, Dict, List, Optional

import torch

from veomni.distributed.parallel_state import get_parallel_state
from veomni.distributed.sequence_parallel import gather_outputs, sp_pad_and_slice
from veomni.models.transformers.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

from ....mixins.base_mixin import BaseMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem, iter_desired_items
from ...module_modeling_base import PretrainedOmniModule
from .configuration import Qwen3OmniAudioEncoderConfig
from .processing import (
    _OMNI_MEL_LEN,
    UPSTREAM_CHUNK_FRAMES,
    Qwen3OmniAudioPreprocessor,
    audio_output_lengths,
)


def encode_qwen3omni_audio_items(
    module: "Qwen3OmniAudioEncoder",
    items: List[ConversationItem],
) -> None:
    """Run the tower over ``items`` and overwrite each ``value`` with its embeds.

    Items arrive holding ``(mel_len, num_mel_bins)`` features from the CPU
    preprocessor. The tower consumes one flat concatenation of every clip plus
    the per-clip lengths, so the split on the way out has to be derived rather
    than observed.
    """
    if not items:
        return
    mel_lengths = torch.tensor(
        [int(item.meta[_OMNI_MEL_LEN]) for item in items],
        dtype=torch.long,
        device=module.device,
    )
    input_features = torch.cat([item.value.to(device=module.device) for item in items], dim=0)
    embeds = module.forward(input_features=input_features, feature_lens=mel_lengths)["audio_embeds"]
    sizes = audio_output_lengths(mel_lengths, module.config.audio_config.n_window).tolist()
    for item, chunk in zip(items, torch.split(embeds, sizes, dim=0), strict=True):
        item.value = chunk


class InferenceMixin:
    """FSM ``generate`` — encodes standalone audio items in place.

    Listed *before* :class:`~...module_modeling_base.PretrainedOmniModule` in
    :class:`Qwen3OmniAudioEncoder`'s bases so MRO resolves this concrete
    ``generate``. This module keeps no state across FSM steps.
    """

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        items = [p for p in conversation_list if p.type == "audio" and p.role != "assistant"]
        encode_qwen3omni_audio_items(self, items)
        return {"conversation_list": conversation_list}


class TrainingMixin(TrainingModuleMixin):
    """Graph hooks for the audio tower.

    The tower takes one flat concatenation of every clip in the micro-batch plus
    the per-clip mel lengths, so ``forward_pre`` builds that and remembers the
    items in order while ``forward_post`` splits the flat output back. The split
    sizes are derived from :func:`audio_output_lengths`, not observed, because
    the tower returns a single unsegmented tensor.

    Dummy items exist for the same reason as in the vision tower: on a
    micro-batch with no real audio, the worker appends one zero-feature
    ``is_dummy=True`` clip per sample so this FSDP unit still runs exactly one
    forward per step and produces a gradient anchor.
    """

    config: Qwen3OmniAudioEncoderConfig
    device: torch.device
    dtype: torch.dtype

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._audio_items: Optional[List[ConversationItem]] = None
        self._conversation_carrier: Any = None
        # Row count of the tower's output before this rank's SP slice, so
        # ``forward_post`` can drop the all-gathered pad tail.
        self._sp_own_len: Optional[int] = None

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        # The graph hands a node the whole batch; this hook owns only the carrier.
        # Swallowing the rest keeps framework metadata and sibling keys from
        # failing the call.
        del kwargs
        self._conversation_carrier = conversation_list
        # When real user clips are present, encode only those; fall back to the
        # worker-injected ``is_dummy=True`` anchors only on all-dummy batches so
        # the encoder's ordering matches SP producer regathering.
        items = list(iter_desired_items(conversation_list, types=["audio"], exclude_roles=["assistant"]))
        real_items = [item for item in items if not item.is_dummy]
        if real_items:
            items = real_items
        self._audio_items = items
        if not items:
            # PyTorch FSDP2's ``_root_pre_forward`` calls ``_to_kwargs(args, kwargs, ...)``
            # on CUDA and indexes ``args_tuple[0]``, which raises ``IndexError`` when both
            # ``args`` and ``kwargs`` are empty. Pass a non-empty sentinel for the no-op forward.
            return {"input_features": None}
        feature_lens = torch.tensor(
            [int(item.meta[_OMNI_MEL_LEN]) for item in items],
            dtype=torch.long,
            device=self.device,
        )
        # Device only: ``forward`` owns the dtype. A pre-hook runs before FSDP2
        # unshards, so ``self.dtype`` here is the fp32 master shard, not the
        # bf16 weight the conv will actually meet.
        input_features = torch.cat([item.value.to(device=self.device) for item in items], dim=0)
        # The tower slices its own hidden states to this rank's Ulysses shard and
        # returns the shard, so remember the full row count for the gather.
        self._sp_own_len = int(sum(audio_output_lengths(feature_lens.cpu(), self.config.audio_config.n_window)))
        if get_parallel_state().sp_size > 1:
            # ``Qwen3OmniMoeAudioEncoder.forward`` all-gathers ``input_features``
            # across the SP group before splitting into conv chunks, assuming each
            # rank holds its own SP slice.
            input_features = sp_pad_and_slice(input_features, dim=0, pad_value=0)
        return {"input_features": input_features, "feature_lens": feature_lens}

    @post_forward("forward")
    def forward_post(self, **outputs: Any) -> Dict[str, Any]:
        items = self._audio_items or []
        embeds = outputs.get("audio_embeds")
        ps = get_parallel_state()
        if embeds is not None and ps.sp_size > 1 and ps.skip_sp_gather_between_modules:
            # Shard handoff: each item takes its intersection with this rank's
            # window, and the backbone concatenates those slices straight into its
            # own row — nothing is gathered here.
            carrier = self._conversation_carrier
            self._audio_items = None
            self._conversation_carrier = None
            self._sp_own_len = None
            _scatter_audio_window(
                items,
                embeds,
                n_window=self.config.audio_config.n_window,
                sp_rank=ps.sp_rank,
                sp_size=ps.sp_size,
            )
            return {"conversation_list": carrier}
        if embeds is not None and get_parallel_state().sp_size > 1:
            # The tower hands back only this rank's shard: gather it (autograd-
            # aware, so backward sums across the SP group) and strip the pad tail
            # before splitting by the full-clip lengths below. Without this the
            # split sizes do not sum to the local row count and ``torch.split``
            # raises inside the post hook.
            embeds = gather_outputs(embeds, gather_dim=0, group=get_parallel_state().sp_group)
            embeds = embeds.narrow(0, 0, self._sp_own_len)
        self._sp_own_len = None
        if items and embeds is not None:
            mel_lengths = torch.tensor([int(item.meta[_OMNI_MEL_LEN]) for item in items], dtype=torch.long)
            sizes = audio_output_lengths(mel_lengths, self.config.audio_config.n_window).tolist()
            for item, chunk in zip(items, torch.split(embeds, sizes, dim=0), strict=True):
                item.value = chunk
        self._audio_items = None
        carrier = self._conversation_carrier
        self._conversation_carrier = None
        return {"conversation_list": carrier}


class Qwen3OmniAudioEncoder(TrainingMixin, BaseMixin, InferenceMixin, PretrainedOmniModule):
    """Qwen3-Omni audio tower — waveform mel features to LLM-space embeds."""

    config_class = Qwen3OmniAudioEncoderConfig
    preprocessor_class = Qwen3OmniAudioPreprocessor
    base_model_prefix = "qwen3omni_audio"
    main_input_name = "input_features"
    # The tower's output rows are a plain per-clip concatenation, and each clip's
    # output length is derivable from its mel length, so ``forward_post`` can hand
    # the backbone this rank's window item by item.
    supports_sp_sharded_handoff = True
    _no_split_modules = ["Qwen3OmniMoeAudioEncoderLayer"]
    supports_gradient_checkpointing = True

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        return attn_implementation

    def __init__(self, config: Qwen3OmniAudioEncoderConfig):
        super().__init__(config)
        self.config = config
        chunk = config.audio_config.n_window * 2
        if chunk != UPSTREAM_CHUNK_FRAMES:
            raise ValueError(
                f"qwen3omni_audio: n_window={config.audio_config.n_window} gives a {chunk}-frame chunk, but the "
                f"upstream audio tower hardcodes {UPSTREAM_CHUNK_FRAMES} frames when building its attention "
                f"cu_seqlens. Only n_window={UPSTREAM_CHUNK_FRAMES // 2} (as shipped) is consistent; anything "
                "else crashes inside attention with a split_with_sizes mismatch."
            )
        self.audio_tower = Qwen3OmniMoeAudioEncoder._from_config(self.config.audio_config)
        self.post_init()

    def freeze_model(self) -> None:
        """Freeze the whole tower when ``config.freeze`` (talker training)."""
        if self.config.freeze:
            self.audio_tower.requires_grad_(False)

    @property
    def compute_dtype(self) -> torch.dtype:
        """The dtype the mel features must be in to meet the tower's first conv.

        Read off the weight itself, and read *here* rather than in the caller,
        because neither of the obvious answers is right under FSDP2 mixed
        precision. ``PreTrainedModel.dtype`` reports the first parameter it
        finds, which is an fp32 *shard* while the all-gather a forward body sees
        is bf16; and a pre-forward hook that read this weight would read it
        before the unshard, getting the same fp32 answer. By the time this
        property runs, ``forward`` has been entered through ``__call__``, so the
        unshard has happened and ``conv2d1`` is a real tensor.

        ``conv2d1`` speaks for the tower: only ``Qwen3OmniMoeAudioEncoderLayer``
        is in ``_no_split_modules``, so the conv stack shares this module's root
        unit and one precision policy.
        """
        return self.audio_tower.conv2d1.weight.dtype

    def forward(  # type: ignore[override]
        self,
        input_features: Optional[torch.FloatTensor] = None,
        feature_lens: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        del kwargs
        if input_features is None:
            return {"audio_embeds": None}
        input_features = input_features.to(dtype=self.compute_dtype)
        outputs = self.audio_tower(input_features, feature_lens=feature_lens)
        return {"audio_embeds": outputs.last_hidden_state}


def _scatter_audio_window(
    items: List[ConversationItem],
    embeds: torch.Tensor,
    *,
    n_window: int,
    sp_rank: int,
    sp_size: int,
) -> None:
    """Split this rank's audio window into per-clip slices.

    Lengths are the tower's *output* rows per clip, derived from the mel lengths
    rather than observed, because the tower returns one unsegmented tensor. The
    same derivation the gather path uses, so both paths agree on the segment
    boundaries by construction.
    """
    from ...base.sp_shard import split_sp_sharded_tensor

    if not items:
        return
    mel_lengths = torch.tensor([int(item.meta[_OMNI_MEL_LEN]) for item in items], dtype=torch.long)
    sizes = audio_output_lengths(mel_lengths, n_window).tolist()
    for item, chunk in zip(items, split_sp_sharded_tensor(embeds, sizes, sp_rank, sp_size), strict=True):
        item.value = chunk


__all__ = [
    "Qwen3OmniAudioEncoder",
    "audio_output_lengths",
    "encode_qwen3omni_audio_items",
]
