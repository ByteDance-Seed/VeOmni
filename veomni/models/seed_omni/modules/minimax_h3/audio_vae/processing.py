"""CPU preprocessor for the MiniMax-H3 Audio VAE module (32 kHz stereo)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from veomni.data.seed_omni.utils.media_metadata import AUDIO_METADATA_KEY

from ....utils.conversation import _OMNI_TOKEN_LEN, ConversationItem
from ...module_processing_base import ModulePreprocessorBase
from ..item_meta import AUDIO_LATENT_KEY, AUDIO_PREPARED_KEY, NUM_FRAMES_KEY
from .configuration import MiniMaxH3AudioVaeConfig


def _prepare_stereo_waveform(
    value: Any,
    source_rate: int,
    *,
    target_rate: int,
    target_num_frames: int | None,
    fps: float,
) -> torch.Tensor:
    waveform = torch.as_tensor(value, dtype=torch.float32)
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    elif waveform.ndim == 3:
        waveform = waveform.squeeze(0)
    if waveform.ndim != 2:
        raise ValueError(f"Expected 1-D or 2-D audio waveform, got shape {tuple(waveform.shape)}.")

    # Trim or zero-pad at the ORIGINAL sample rate to match minimax_h3_online exactly.
    if target_num_frames is not None:
        target_samples = int((target_num_frames / fps) * source_rate)
        current_samples = int(waveform.shape[-1])
        if current_samples > target_samples:
            waveform = waveform[..., :target_samples]
        elif current_samples < target_samples:
            waveform = F.pad(waveform, (0, target_samples - current_samples))

    # Duplicate mono to stereo; keep first two channels for multi-channel tracks.
    if waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)
    else:
        waveform = waveform[:2]

    if source_rate != target_rate:
        import torchaudio

        waveform = torchaudio.functional.resample(waveform, source_rate, target_rate)
    return waveform.contiguous()


class MiniMaxH3AudioVaePreprocessor(ModulePreprocessorBase):
    """Trim/pad, stereo-convert, and resample audio waveforms to 32 kHz on CPU."""

    def __init__(self, config: MiniMaxH3AudioVaeConfig, **kwargs: Any) -> None:
        del kwargs
        self.config = config

    @classmethod
    def from_pretrained(
        cls,
        module_path: str,
        *,
        config_overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> MiniMaxH3AudioVaePreprocessor:
        config = MiniMaxH3AudioVaeConfig.from_pretrained(module_path, model_config=config_overrides)
        return cls(config, **kwargs)

    def preprocess_conversations(
        self,
        conversation_list: list[list[ConversationItem]],
        inference: bool = False,
        **kwargs: Any,
    ) -> None:
        del inference, kwargs
        for sample in conversation_list or []:
            video_frames: int | None = None
            for item in sample:
                if item.role == "assistant" and item.type == "video" and not item.is_dummy:
                    if NUM_FRAMES_KEY in item.meta:
                        video_frames = int(item.meta[NUM_FRAMES_KEY])
                        break

            for item in sample:
                if item.is_dummy or item.type != "audio":
                    continue
                if item.meta.get(AUDIO_LATENT_KEY):
                    continue
                if item.meta.get(AUDIO_PREPARED_KEY) and torch.is_tensor(item.value):
                    continue

                audio_meta = item.meta.get(AUDIO_METADATA_KEY)
                source_rate = int(getattr(audio_meta, "sampling_rate", self.config.sample_rate))
                target_frames = (
                    video_frames
                    if item.role == "assistant" and video_frames is not None
                    else (self.config.min_frames if item.role == "assistant" else None)
                )
                waveform = _prepare_stereo_waveform(
                    item.value,
                    source_rate,
                    target_rate=self.config.sample_rate,
                    target_num_frames=target_frames,
                    fps=self.config.fps,
                )
                item.value = waveform
                item.meta[AUDIO_PREPARED_KEY] = True
                duration_s = float(waveform.shape[-1]) / float(self.config.sample_rate)
                est_steps = max(1, round(duration_s * self.config.audio_latent_rate))
                item.meta[_OMNI_TOKEN_LEN] = int(self.config.output_channel) * est_steps
