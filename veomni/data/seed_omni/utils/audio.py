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

"""Minimal audio IO for the SeedOmni data layer.

**Loads at the source's own rate and reports it.** That is the whole design, and
it is the opposite of ``veomni/data/multimodal/audio_utils.py``, which resamples
to 16 kHz and returns the samples alone. Two reasons the rate cannot be dropped
here, and neither is about audio quality:

* **There is no single right rate.** One conversation can carry audio bound for
  two modules that disagree: a Qwen3-Omni thinker's tower wants 16 kHz, and the
  codec that tokenises the assistant's speech into talker targets wants 24 kHz.
  Picking one in the data layer makes the other module resample back, and
  upsampling cannot restore the band the first conversion removed.
* **The rate is what puts a clip on the shared clock.** Under TMRoPE an audio
  token costs one position id and a video's temporal row advances by wall-clock
  seconds, so a clip whose declared duration is wrong drifts against the video
  track — 22.05 kHz read as 16 kHz makes a 4 s clip claim 5.54 s, a 38% error.

So the samples travel with ``meta["audio_metadata"]`` and each module converts
to what it needs (``Qwen3OmniAudioPreprocessor._to_encoder_rate``,
``Qwen3OmniCodecPreprocessor``). Resampling is a module decision because the
target rate is a module property.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from io import BytesIO
from typing import Any, ByteString, Union

import numpy as np
import torch

from .media_metadata import AUDIO_METADATA_KEY, AudioMetadata


AudioInput = Union[np.ndarray, ByteString, str, Mapping[str, Any]]


def load_audio(
    audio: AudioInput,
    audio_sampling_rate: int | None = None,
    audio_mono: bool = True,
) -> tuple[np.ndarray, int]:
    """Load one clip as float32 samples at its native rate.

    When ``audio_mono=True`` (default), returns ``(mono 1-D float32, rate)``.
    When ``audio_mono=False``, preserves multi-channel layout as
    ``((channels, samples) float32, rate)`` so stereo audio codecs receive both
    channels intact.

    ``audio_sampling_rate`` is *not* a resample request — it is the rate of a
    bare sample array, which carries none. A path or bytes stream states its own
    and this argument is ignored for them. HF ``Audio`` feature dicts
    (``{"bytes": ...}``, ``{"array": ..., "sampling_rate": N}``, or
    ``{"path": ...}``) are unwrapped at their declared/native rate too.
    """
    if isinstance(audio, Mapping):
        if audio.get("bytes") is not None:
            return load_audio(audio["bytes"], audio_sampling_rate=audio_sampling_rate, audio_mono=audio_mono)
        if audio.get("array") is not None:
            raw = np.asarray(audio["array"])
            if np.issubdtype(raw.dtype, np.integer):
                raise ValueError(
                    f"load_audio: integer waveform of dtype {raw.dtype}: expected float samples in [-1, 1]"
                )
            declared_rate = audio.get("sampling_rate")
            rate = audio_sampling_rate if declared_rate is None else declared_rate
            return load_audio(raw, audio_sampling_rate=rate, audio_mono=audio_mono)
        if audio.get("path"):
            return load_audio(audio["path"], audio_sampling_rate=audio_sampling_rate, audio_mono=audio_mono)
        raise ValueError(f"load_audio: unsupported audio dict keys: {sorted(audio)}")

    if isinstance(audio, np.ndarray):
        if audio_sampling_rate is None:
            raise ValueError(
                "load_audio: a raw sample array declares no rate, so one must be passed as "
                "audio_sampling_rate. Downstream modules resample to what they need and cannot guess."
            )
        if isinstance(audio_sampling_rate, bool) or not isinstance(audio_sampling_rate, (int, np.integer)):
            raise ValueError(
                f"load_audio: audio_sampling_rate must be a positive integer, got {audio_sampling_rate!r}"
            )
        rate_int = int(audio_sampling_rate)
        if rate_int <= 0:
            raise ValueError(f"load_audio: audio_sampling_rate must be positive, got {rate_int}")
        if audio_mono:
            return _to_mono_float32(audio), rate_int
        return _to_channels_first_float32(audio), rate_int

    if isinstance(audio, (bytes, bytearray)):
        source: object = BytesIO(bytes(audio))
    elif isinstance(audio, str):
        if audio.startswith(("http://", "https://")):
            # Fetched here rather than handed to a decoder, so that a URL means
            # the same thing it does in ``fetch_images``.
            import requests

            # Timeout, because this runs on a dataloader worker: a server that
            # accepts and then stalls would stop the training loop producing
            # batches with no exception to name the cause.
            response = requests.get(audio, timeout=(5, 30))
            response.raise_for_status()
            source = BytesIO(response.content)
        elif not os.path.exists(audio):
            raise FileNotFoundError(f"Audio path does not exist: {audio}")
        else:
            source = audio
    else:
        raise NotImplementedError(f"Unsupported audio input type: {type(audio).__name__}")

    import soundfile

    try:
        # ``always_2d=False`` keeps a mono file 1-D; ``dtype="float32"`` is the
        # only conversion done here, and ``sf.read`` never resamples.
        samples, rate = soundfile.read(source, dtype="float32", always_2d=False)
    except soundfile.LibsndfileError:
        # libsndfile covers wav / flac / ogg / mp3 but not the ffmpeg-only
        # containers (m4a, aac, wma, mp4), which fall back to PyAV / librosa.
        return _decode_via_audioread(source, audio_mono=audio_mono)

    # ``sf.read`` is documented to give ``(frames, channels)``, so the axis is
    # known rather than guessed.
    if audio_mono:
        return _to_mono_float32(samples, channel_axis=1), int(rate)
    return _to_channels_first_float32(samples, channel_axis=1), int(rate)


def _decode_via_audioread(source: str | BytesIO, *, audio_mono: bool = True) -> tuple[np.ndarray, int]:
    """Second-chance decode for a container libsndfile does not know."""
    if not audio_mono:
        from ...multimodal.audio_utils import extract_audio_from_video

        raw_input: str | bytes = source.getvalue() if isinstance(source, BytesIO) else source
        samples, rate = extract_audio_from_video(raw_input, mono=False)
        if samples is not None and rate is not None:
            return _to_channels_first_float32(samples, channel_axis=0), int(rate)

    import librosa

    if isinstance(source, str):
        samples, rate = librosa.load(source, sr=None, mono=audio_mono)
        return (_to_mono_float32(samples) if audio_mono else _to_channels_first_float32(samples, channel_axis=0)), int(
            rate
        )

    source.seek(0)
    with tempfile.NamedTemporaryFile(suffix=".audio") as spill:
        spill.write(source.read())
        spill.flush()
        samples, rate = librosa.load(spill.name, sr=None, mono=audio_mono)
    return (_to_mono_float32(samples) if audio_mono else _to_channels_first_float32(samples, channel_axis=0)), int(
        rate
    )


def _to_channels_first_float32(samples: np.ndarray, channel_axis: int | None = None) -> np.ndarray:
    """Normalize 1-D or 2-D waveform to ``(channels, samples)`` float32."""
    array = np.asarray(samples, dtype=np.float32)
    if array.size == 0:
        raise ValueError("load_audio: clip is empty — it carries no samples to encode or score against.")
    if array.ndim == 1:
        return array[None, :]
    if array.ndim != 2:
        raise ValueError(f"load_audio: expected 1-D or 2-D samples, got shape {tuple(array.shape)}")
    axis = channel_axis if channel_axis is not None else int(array.shape[0] >= array.shape[1])
    if axis == 1:
        return np.ascontiguousarray(array.T)
    return np.ascontiguousarray(array)


def _to_mono_float32(samples: np.ndarray, channel_axis: int | None = None) -> np.ndarray:
    """Mono float32, averaging channels.

    Downmixing here rather than downstream because this is the layer that knows
    the file's channel layout. The modules take mono and reject anything else
    (they have no basis for choosing a mix), so a stereo file that reached them
    unmixed would simply fail.

    ``channel_axis`` is passed when the layout is known and guessed otherwise —
    the guess assumes the channel axis is the shorter one, which is true of any
    clip longer than a handful of samples.
    """
    array = np.asarray(samples, dtype=np.float32)
    if array.size == 0:
        # Averaging an empty axis yields NaN with only a warning, and NaN
        # samples surface much later as a NaN loss with nothing pointing back
        # to the file that produced them.
        raise ValueError("load_audio: clip is empty — it carries no samples to encode or score against.")
    if array.ndim == 1:
        return array
    if array.ndim != 2:
        raise ValueError(f"load_audio: expected 1-D or 2-D samples, got shape {tuple(array.shape)}")
    # The guess: average over whichever axis is *not* the shorter one, since a
    # real clip has far more frames than channels. Getting this backwards
    # collapses the clip to one value per channel in both orientations, which
    # the empty-clip guard above would not catch.
    axis = channel_axis if channel_axis is not None else int(array.shape[0] >= array.shape[1])
    return array.mean(axis=axis).astype(np.float32, copy=False)


def fetch_audios(audios: list[AudioInput], **kwargs) -> list[tuple[np.ndarray, dict[str, Any]]]:
    """Load a list of clips, each as ``(samples, meta)`` at its own native rate.

    ``meta`` is the entries the data layer states about the clip, ready to merge
    into the item's ``ConversationItem.meta`` — the same shape ``fetch_videos``
    returns, so ``_build_conversation_list`` handles every modality the same way.

    A repeated ref is decoded once and copied on reuse, as ``fetch_images``
    does. The copy is not redundant: the two rows holding one clip can be
    ``role="user"`` and ``role="assistant"``, which are read by different
    modules, and the alternative — one shared array — makes the first in-place
    write anyone adds corrupt the other module's input silently.
    """
    audio_sampling_rate = kwargs.get("audio_sampling_rate")
    audio_mono = bool(kwargs.get("audio_mono", True))
    cache: dict = {}
    out: list[tuple[np.ndarray, dict[str, Any]]] = []
    for audio in audios:
        key = (audio if isinstance(audio, (str, bytes)) else id(audio), audio_mono)
        if key in cache:
            samples, rate = cache[key]
            samples = samples.copy()
        else:
            samples, rate = cache[key] = load_audio(
                audio, audio_sampling_rate=audio_sampling_rate, audio_mono=audio_mono
            )
        num_samples = int(samples.shape[-1])
        out.append((samples, {AUDIO_METADATA_KEY: AudioMetadata(sampling_rate=rate, num_samples=num_samples)}))
    return out


def save_audio(
    path: str,
    waveform: torch.Tensor,
    meta: Mapping[str, Any] | None = None,
) -> None:
    """Write one generated waveform, however the emitting module shaped it.

    ``meta`` is the item's whole ``ConversationItem.meta``, not a rate pulled out
    of it: every saver takes the same ``(path, value, meta)`` so the caller can
    hand each item over without knowing what its modality reads, and this one
    reads ``meta[AUDIO_METADATA_KEY].sampling_rate``.

    The inverse of :func:`load_audio`, and it keeps that function's contract on
    both counts. The rate must come from the module that produced the samples —
    a default here would write a file that plays at the wrong speed, which is
    indistinguishable from a model that generated it wrong. And an empty clip is
    refused rather than written, the same way ``_to_mono_float32`` refuses one on
    the way in: a 44-byte header-only wav looks like a file that was written.

    ``soundfile`` picks the container from ``path``'s extension, and for ``.wav``
    the default subtype is ``PCM_16``. Samples outside ``[-1, 1]`` are therefore
    hard-clipped on write, so a vocoder that returns unnormalised audio produces
    a file that is quietly distorted rather than one that fails.

    The two conversions before the checks:

    * ``squeeze`` — a vocoder hands back ``(batch, channel, samples)`` and
      soundfile takes only 1-D or 2-D, so this is what lets a caller pass the
      tensor through unshaped. It is a convenience, not a guard: a real clip
      left unsqueezed raises rather than writing anything.
    * ``float()`` — under mixed precision the waveform arrives ``bfloat16``,
      which numpy has no dtype for: ``Tensor.numpy()`` raises
      ``TypeError: Got unsupported ScalarType BFloat16``.
    """
    import soundfile

    audio_meta = (meta or {}).get(AUDIO_METADATA_KEY)
    sampling_rate = getattr(audio_meta, "sampling_rate", None)
    if sampling_rate is None:
        raise ValueError(
            f"save_audio: the audio item for {path} carries no meta[{AUDIO_METADATA_KEY!r}] rate; the emitting "
            f"module must declare the rate it generated at."
        )
    if not torch.is_tensor(waveform):
        raise TypeError(f"save_audio: the audio item for {path} is a {type(waveform).__name__}, expected a tensor.")
    samples = waveform.detach().float().cpu().squeeze()
    # ``squeeze`` takes a one-sample clip down to a scalar; it is still mono, and
    # reporting it as a batching problem below would send the reader hunting for
    # a bug that is not there.
    if samples.ndim == 0:
        samples = samples.reshape(1)
    declared_channels = int(getattr(audio_meta, "num_channels", 1) or 1)
    if declared_channels > 1 and samples.ndim == 2 and samples.shape[0] == declared_channels:
        if samples.numel() == 0:
            raise ValueError(
                f"save_audio: the audio item for {path} carries no samples. The emitting module produced an empty "
                f"waveform — writing it would leave a playable-looking file with nothing in it."
            )
        # Emit declared multi-channel waveforms shaped (channels, samples) as (samples, channels) for soundfile.
        soundfile.write(path, samples.transpose(0, 1).numpy(), int(sampling_rate))
        return
    if samples.ndim != 1:
        raise ValueError(
            f"save_audio: the audio item for {path} has shape {tuple(waveform.shape)}, which is not a single "
            f"mono waveform. Emit one item per utterance."
        )
    if samples.numel() == 0:
        raise ValueError(
            f"save_audio: the audio item for {path} carries no samples. The emitting module produced an empty "
            f"waveform — writing it would leave a playable-looking file with nothing in it."
        )
    soundfile.write(path, samples.numpy(), int(sampling_rate))


__all__ = ["AUDIO_METADATA_KEY", "AudioInput", "AudioMetadata", "fetch_audios", "load_audio", "save_audio"]
