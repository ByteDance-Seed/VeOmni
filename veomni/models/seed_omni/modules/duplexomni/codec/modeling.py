"""DuplexOmni audio codec — precomputed Mimi RVQ pass-through + online fallback + streaming Code2Wav."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
from transformers import MimiModel
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeCode2Wav

from ......data.seed_omni.utils.duplex_time_slice import (
    DUPLEX_PRECOMPUTED_CODEC_KEY,
    DUPLEX_SLICE_META_KEY,
    decode_codec_payload,
)
from ....mixins.training_module_mixin import post_forward, pre_forward
from ....utils.conversation import ConversationItem
from ...qwen3omni.codec.modeling import Qwen3OmniCodec
from ..carrier import DUPLEX_CODEC_TARGETS_KEY, is_thinker_input
from .configuration import DuplexOmniCodecConfig
from .processing import DuplexOmniCodecPreprocessor


class DuplexOmniCodec(Qwen3OmniCodec):
    """DuplexOmni audio codec module.

    * **Training (``encode``)**:
      - **Precomputed pass-through**: when ``DUPLEX_PRECOMPUTED_CODEC_KEY`` is
        attached to a sample (e.g. from ``train_e2e_codec_*.parquet``), passes
        ``{codes, turn_boundaries, assistant_turn_indices}`` directly into
        ``DUPLEX_CODEC_TARGETS_KEY`` without running Mimi.
      - **Online fallback**: when precomputed codes are absent and raw
        ``(role="assistant", type="audio")`` waveforms exist on the sample,
        encodes each waveform with ``self.mimi`` at 24 kHz and assembles the
        exact same ``{codes, turn_boundaries, assistant_turn_indices}`` payload.
    * **Tick-Driven Inference (``generate``)**:
      Inherits ``Qwen3OmniCodec.generate`` to decode each tick's 6-frame RVQ
      codes into a 480 ms 24 kHz waveform via ``Qwen3OmniMoeCode2Wav.chunked_decode``.
    """

    config_class = DuplexOmniCodecConfig
    base_model_prefix = "duplexomni_codec"
    preprocessor_class = DuplexOmniCodecPreprocessor

    def __init__(self, config: DuplexOmniCodecConfig):
        # Bypass Qwen3OmniCodec's hard error when Mimi weights are omitted and
        # `allow_missing_mimi_encoder=True` (precomputed codec training / inference).
        if not getattr(config, "encoder_from_checkpoint", True) and getattr(
            config, "allow_missing_mimi_encoder", True
        ):
            # Call PretrainedOmniModule.__init__ via super(Qwen3OmniCodec, self)
            super(Qwen3OmniCodec, self).__init__(config)
            self.code2wav = Qwen3OmniMoeCode2Wav(config.code2wav_config)
            self.mimi: Optional[MimiModel] = None
            self.post_init()
        else:
            super().__init__(config)

    def freeze_model(self) -> None:
        self.requires_grad_(False)

    @pre_forward("encode")
    def encode_pre(
        self,
        conversation_list: Optional[List[List[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        self._conversation_carrier = conversation_list
        samples = conversation_list or []
        precomputed_per_sample: list[Optional[dict[str, torch.Tensor]]] = []
        online_waveforms: list[Any] = []
        online_rates: list[int] = []
        online_sample_turn_map: list[tuple[int, int]] = []

        for s_idx, sample in enumerate(samples):
            precomp = None
            for item in sample:
                if DUPLEX_PRECOMPUTED_CODEC_KEY in item.meta:
                    precomp = decode_codec_payload(item.meta[DUPLEX_PRECOMPUTED_CODEC_KEY])
                    break
            precomputed_per_sample.append(precomp)
            if precomp is not None:
                continue

            # Online fallback: collect assistant waveforms for this sample.
            a_items = [
                item for item in sample if item.type == "audio" and item.role == "assistant" and not item.is_dummy
            ]
            for local_i, item in enumerate(a_items):
                slice_meta = item.meta.get(DUPLEX_SLICE_META_KEY) or {}
                assistant_idx = int(slice_meta.get("assistant_idx", local_i))
                online_waveforms.append(item.value)
                online_rates.append(self._rate_of(item))
                online_sample_turn_map.append((s_idx, assistant_idx))

        self._duplex_precomputed = precomputed_per_sample
        self._duplex_online_map = online_sample_turn_map
        return {"waveforms": online_waveforms, "sampling_rates": online_rates}

    def encode(
        self,
        waveforms: List[Any],
        sampling_rates: List[int],
    ) -> Dict[str, Any]:
        if not waveforms:
            return {"codes": []}
        if self.mimi is None:
            raise NotImplementedError(
                "duplexomni_codec: online waveform encoding was requested (no precomputed `codec` payload "
                "found on the sample), but this codec was built without Mimi encoder weights. Either provide "
                "precomputed Mimi codes (`codec` column) or convert with `--extra mimi_path=kyutai/mimi`."
            )
        return super().encode(waveforms=waveforms, sampling_rates=sampling_rates)

    @post_forward("encode")
    def encode_post(self, **outputs: Any) -> Dict[str, Any]:
        conversation = self._conversation_carrier
        precomputed_per_sample = getattr(self, "_duplex_precomputed", [])
        online_map = getattr(self, "_duplex_online_map", [])
        self._conversation_carrier = None
        self._duplex_precomputed = []
        self._duplex_online_map = []

        online_codes = outputs.get("codes", [])
        per_sample_online: dict[int, list[tuple[int, torch.Tensor]]] = {}
        for (s_idx, assistant_idx), code_tensor in zip(online_map, online_codes, strict=True):
            per_sample_online.setdefault(s_idx, []).append((assistant_idx, code_tensor))

        for s_idx, sample in enumerate(conversation or []):
            payload = precomputed_per_sample[s_idx] if s_idx < len(precomputed_per_sample) else None
            if payload is None and s_idx in per_sample_online:
                turns = sorted(per_sample_online[s_idx], key=lambda x: x[0])
                code_chunks = []
                boundaries = [0]
                turn_indices = []
                for assistant_idx, c in turns:
                    code_chunks.append(c)
                    boundaries.append(boundaries[-1] + int(c.shape[1]))
                    turn_indices.append(assistant_idx)
                payload = {
                    "codes": torch.cat(code_chunks, dim=1),
                    "turn_boundaries": torch.tensor(boundaries, dtype=torch.long),
                    "assistant_turn_indices": torch.tensor(turn_indices, dtype=torch.long),
                }
            if payload is not None:
                host = next((item for item in sample if is_thinker_input(item)), None)
                if host is not None:
                    host.meta[DUPLEX_CODEC_TARGETS_KEY] = payload

        return {"conversation_list": conversation}


__all__ = ["DuplexOmniCodec"]
