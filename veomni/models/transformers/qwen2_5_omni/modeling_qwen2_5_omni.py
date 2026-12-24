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
# Upstream-Module: transformers.models.qwen2_5_omni.modeling_qwen2_5_omni
# Base-Transformers-Version: 5.27.0

import copy
import math
import warnings
from collections.abc import Callable
from functools import partial
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Parameter
from transformers import initialization as init
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
    Qwen2_5OmniAudioEncoderConfig,
    Qwen2_5OmniConfig,
    Qwen2_5OmniTextConfig,
    Qwen2_5OmniThinkerConfig,
    Qwen2_5OmniVisionEncoderConfig,
)
from transformers.processing_utils import Unpack
from transformers.utils import (
    TransformersKwargs,
    auto_docstring,
    can_return_tuple,
    check_torch_load_is_safe,
    logging,
    torch_compilable_check,
)
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import (
    accepts_precomputed_kwargs,
    is_flash_attention_requested,
    maybe_autocast,
    merge_with_config_defaults,
)
from transformers.utils.hub import cached_file
from transformers.utils.output_capturing import capture_outputs
from transformers.vision_utils import get_vision_position_ids, get_vision_window_index

from veomni.distributed.parallel_state import get_parallel_state
from veomni.distributed.sequence_parallel import gather_outputs, pad_tensor, slice_input_tensor, unpad_tensor
from veomni.models.loss_utils import ForCausalLMLoss

# Additional imports for patches
from veomni.models.modeling_base import VeOmniPreTrainedModel as PreTrainedModel
from veomni.models.utils.mask_utils import create_causal_mask, create_sliding_window_causal_mask
from veomni.ops import VeomniOp
from veomni.utils.constants import AUDIO_INPUT_INDEX, IGNORE_INDEX, IMAGE_INPUT_INDEX, VIDEO_INPUT_INDEX
from veomni.utils.model_outputs import Qwen2_5OmniThinkerCausalLMOutputWithLogProbs


# Additional import blocks for patches
def get_position_id(main_func, self, **kwargs):
    """Per-sample position-ids for VeOmni dataloader workers.

    Invoked inside the data pipeline (bs=1 per sample). Wraps the HF
    get_rope_index so it can be partial-bound with a SimpleNamespace carrying
    the model config and helpers, then shipped across multiprocessing workers.
    """
    position_ids, rope_deltas = main_func(self, **kwargs)
    assert len(position_ids.shape) == 3 and position_ids.shape[1] == 1
    assert len(rope_deltas.shape) == 2 and rope_deltas.shape[0] == 1
    return {"position_ids": position_ids.squeeze(1), "rope_deltas": rope_deltas.squeeze(0)}


# ======================================================================
# [HELPERS] Module-level helpers injected via config.add_helper
# ======================================================================


def _qwen2_5_vit_metadata(grid_list, sp_padding_size, window_size, spatial_merge_size, patch_size):
    """Host-side port of the qwen2.5-omni window-attention ViT metadata.

    Returns the per-modality `vit_metadata` sub-dict (grid_thw_list,
    cu_seqlens, cu_window_seqlens, window_index, max_seqlen, win_max_seqlen)
    for a list of ``(t, h, w)`` grids. Shared by ``collate_multimodal_metadata``
    (collator path) and ``dummy_forward`` (FSDP path). Pure CPU — the
    window-index loop is a line-for-line port of
    ``Qwen2_5OmniVisionEncoder.get_window_index`` (which otherwise runs in the
    forward and syncs on ``grid_thw.tolist()`` / ``cu_seqlens_tmp.tolist()``).
    Every value it produces is consumed by the ViT forward without a
    host-device sync. ``max_seqlen`` / ``win_max_seqlen`` are emitted for
    contract parity with qwen2.5-VL; the omni ViT doesn't read them (its
    vision attention computes ``.max()`` on-device, no host sync).
    """
    spatial_merge_unit = spatial_merge_size * spatial_merge_size
    vit_merger_window_size = window_size // spatial_merge_size // patch_size

    # Plain varlen cu_seqlens — temporal unroll: each (t, h, w) expands to
    # ``t`` cu steps of ``h * w``.
    cu = [0]
    max_hw = 0
    for t, h, w in grid_list:
        hw = h * w
        max_hw = max(max_hw, hw)
        for _ in range(t):
            cu.append(cu[-1] + hw)

    # Window-attention metadata — host-side port of get_window_index.
    window_index_parts = []
    cu_window = [0]
    window_index_id = 0
    for t, h, w in grid_list:
        llm_grid_h = h // spatial_merge_size
        llm_grid_w = w // spatial_merge_size
        index = torch.arange(t * llm_grid_h * llm_grid_w).reshape(t, llm_grid_h, llm_grid_w)
        pad_h = vit_merger_window_size - llm_grid_h % vit_merger_window_size
        pad_w = vit_merger_window_size - llm_grid_w % vit_merger_window_size
        num_windows_h = (llm_grid_h + pad_h) // vit_merger_window_size
        num_windows_w = (llm_grid_w + pad_w) // vit_merger_window_size
        index_padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
        index_padded = index_padded.reshape(
            t, num_windows_h, vit_merger_window_size, num_windows_w, vit_merger_window_size
        )
        index_padded = index_padded.permute(0, 1, 3, 2, 4).reshape(
            t, num_windows_h * num_windows_w, vit_merger_window_size, vit_merger_window_size
        )
        seqlens = (index_padded != -100).sum([2, 3]).reshape(-1)
        index_padded = index_padded.reshape(-1)
        index_new = index_padded[index_padded != -100]
        window_index_parts.append(index_new + window_index_id)
        cu_seqlens_tmp = seqlens.cumsum(0) * spatial_merge_unit + cu_window[-1]
        cu_window.extend(cu_seqlens_tmp.tolist())
        window_index_id += t * llm_grid_h * llm_grid_w
    window_index = torch.cat(window_index_parts, dim=0)

    # unique_consecutive drops zero-length window segments (HF parity); the
    # forward applies it to the device tensor — do it host-side here instead.
    cu_window = torch.unique_consecutive(torch.tensor(cu_window, dtype=torch.int32, device="cpu")).tolist()
    win_max = 0
    for i in range(1, len(cu_window)):
        win_max = max(win_max, cu_window[i] - cu_window[i - 1])

    # SP-pad tail: the collator zero-pads pixel_values to SP-divisible; those
    # patches become one synthetic sequence so both the full-attention and
    # window-attention varlen paths treat them independently. ``pad > 0``
    # always extends strictly, so no unique_consecutive duplicate is created.
    # Discarded after the per-rank slice.
    if sp_padding_size > 0:
        cu.append(cu[-1] + sp_padding_size)
        max_hw = max(max_hw, sp_padding_size)
        cu_window.append(cu_window[-1] + sp_padding_size)
        win_max = max(win_max, sp_padding_size)

    # device='cpu': this runs in CPU dataloader workers — pin to CPU so a
    # global torch.set_default_device('cuda') can't misallocate it.
    return {
        "grid_thw_list": grid_list,
        "cu_seqlens": torch.tensor(cu, dtype=torch.int32, device="cpu"),
        "max_seqlen": max_hw,
        "cu_window_seqlens": torch.tensor(cu_window, dtype=torch.int32, device="cpu"),
        "win_max_seqlen": win_max,
        "window_index": window_index,
    }


def collate_multimodal_metadata(batch, sp_pad, window_size, spatial_merge_size, patch_size):
    """Derive ``multimodal_metadata`` for the Qwen2.5-omni window-attention ViT.

    Module-level so ``get_metadata_collate_func`` can hand it (``partial``-
    closed over the vision-config dims) to VeOmni's collator as a picklable
    callable. Runs purely on CPU inside the collator after SP padding — every
    value it produces is consumed by the ViT forward without a host-device
    sync.

    ``batch`` is the packed (+ SP-padded) batch dict; ``sp_pad`` maps
    ``pixel_values`` / ``pixel_values_videos`` to the number of patch rows the
    SP collator appended. Mutates ``batch`` in place, writing
    ``batch["multimodal_metadata"]``.
    """
    md = {}
    for modality, grid_key, pad_key in (
        ("image", "image_grid_thw", "pixel_values"),
        ("video", "video_grid_thw", "pixel_values_videos"),
    ):
        grid = batch.get(grid_key)
        if grid is None:
            continue
        grid_list = grid.tolist() if torch.is_tensor(grid) else grid
        if not grid_list:
            continue
        sub = _qwen2_5_vit_metadata(
            grid_list,
            sp_pad.get(pad_key, 0),
            window_size,
            spatial_merge_size,
            patch_size,
        )
        md[f"{modality}_grid_thw_list"] = sub["grid_thw_list"]
        md[f"vit_{modality}_cu_seqlens"] = sub["cu_seqlens"]
        md[f"vit_{modality}_cu_window_seqlens"] = sub["cu_window_seqlens"]
        md[f"vit_{modality}_window_index"] = sub["window_index"]
        # The full-attention and window-attention blocks read a different
        # ``cu_seqlens``, so each needs its own host maximum. Emitting both here is
        # what keeps the ViT off the per-block
        # ``(cu_seqlens[1:] - cu_seqlens[:-1]).max()``, a device tensor that
        # FlashAttention turns into a Python int with ``.item()``.
        md[f"vit_{modality}_max_seqlen"] = sub["max_seqlen"]
        md[f"vit_{modality}_win_max_seqlen"] = sub["win_max_seqlen"]

    if md:
        batch["multimodal_metadata"] = md


logger = logging.get_logger(__name__)


def kaiser_sinc_filter1d(cutoff, half_width, kernel_size):
    """Generates a 1D Kaiser-windowed sinc filter.

    Args:
        cutoff (float): Normalized cutoff frequency (0 to 0.5).
        half_width (float): Transition bandwidth.
        kernel_size (int): Number of filter taps.

    Returns:
        torch.Tensor: A tensor of shape (1, 1, kernel_size) representing the filter.
    """
    is_even = kernel_size % 2 == 0
    half_size = kernel_size // 2

    # Compute Kaiser window parameters
    delta_f = 4 * half_width
    attenuation = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95

    if attenuation > 50.0:
        beta = 0.1102 * (attenuation - 8.7)
    elif attenuation >= 21.0:
        beta = 0.5842 * (attenuation - 21) ** 0.4 + 0.07886 * (attenuation - 21.0)
    else:
        beta = 0.0

    kaiser_window = torch.kaiser_window(kernel_size, beta=beta, periodic=False, dtype=torch.float32)

    # Compute time indices
    if is_even:
        time_indices = torch.arange(-half_size, half_size) + 0.5
    else:
        time_indices = torch.arange(kernel_size) - half_size

    # Compute sinc filter
    if cutoff == 0:
        return torch.zeros((1, 1, kernel_size), dtype=torch.float32)  # Ensures correct shape

    sinc_filter = torch.sinc(2 * cutoff * time_indices)
    normalized_filter = 2 * cutoff * kaiser_window * sinc_filter

    # Normalize to ensure sum = 1 (avoid leakage of constant component)
    normalized_filter /= normalized_filter.sum()

    return normalized_filter.view(1, 1, kernel_size)


# ======================================================================
# [MODIFIED CLASS] Qwen2_5OmniPreTrainedModel
# Methods patched: _init_weights
# ======================================================================


@auto_docstring
class Qwen2_5OmniPreTrainedModel(PreTrainedModel):
    config: Qwen2_5OmniConfig
    base_model_prefix = "model"
    input_modalities = ("image", "video", "audio", "text")
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen2_5OmniDecoderLayer", "Qwen2_5OmniVisionBlock"]
    _skip_keys_device_placement = ["cache"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _can_compile_fullgraph = False
    _supports_attention_backend = True

    # ================================================================
    # Patch: Qwen2_5OmniPreTrainedModel._init_weights
    # Upstream branches on `isinstance(module, UpSample1d)` and
    # `isinstance(module, DownSample1d)`; both classes are excluded from the
    # generated file (training never instantiates the BigVGAN vocoder), so
    # those name lookups would fail at runtime during `post_init`. Drop the
    # UpSample1d / DownSample1d branches — everything else matches upstream
    # verbatim.
    # ================================================================
    # These names (`init`, `np`, `SinusoidsPositionEmbedding`,
    # `Qwen2_5_VisionRotaryEmbedding`) are resolved from the generated file's
    # module namespace at import time, not from this patch config — patchgen
    # lifts the function body verbatim into the generated class.
    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, SinusoidsPositionEmbedding):
            log_timescale_increment = np.log(module.max_timescale) / (module.channels // 2 - 1)
            inv_timescales = torch.exp(-log_timescale_increment * torch.arange(module.channels // 2).float())
            scaled_time = torch.arange(module.length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
            init.copy_(module.positional_embedding, torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1))
        elif isinstance(module, Qwen2_5_VisionRotaryEmbedding):
            inv_freq = 1.0 / (module.theta ** (torch.arange(0, module.dim, 2, dtype=torch.float) / module.dim))
            init.copy_(module.inv_freq, inv_freq)


# ======================================================================
# [MODIFIED CLASS] Qwen2_5OmniPreTrainedModelForConditionalGeneration
# Methods patched: get_rope_index
# ======================================================================


class Qwen2_5OmniPreTrainedModelForConditionalGeneration(Qwen2_5OmniPreTrainedModel):
    input_modalities = ("image", "video", "audio", "text")

    def get_llm_pos_ids_for_vision(
        self,
        start_idx: int,
        vision_idx: int,
        spatial_merge_size: int,
        t_index: list[int],
        grid_hs: list[int],
        grid_ws: list[int],
    ):
        llm_pos_ids_list = []
        llm_grid_h = grid_hs[vision_idx] // spatial_merge_size
        llm_grid_w = grid_ws[vision_idx] // spatial_merge_size
        h_index = torch.arange(llm_grid_h).view(1, -1, 1).expand(len(t_index), -1, llm_grid_w).flatten()
        w_index = torch.arange(llm_grid_w).view(1, 1, -1).expand(len(t_index), llm_grid_h, -1).flatten()
        t_index = torch.Tensor(t_index).view(-1, 1).expand(-1, llm_grid_h * llm_grid_w).flatten().long()
        _llm_pos_ids = torch.stack([t_index, h_index, w_index])
        llm_pos_ids_list.append(_llm_pos_ids + start_idx)  # + 1 ) # 12.09 by malinhan
        llm_pos_ids = torch.cat(llm_pos_ids_list, dim=1)
        return llm_pos_ids

    def get_chunked_index(
        self, token_indices: torch.Tensor, tokens_per_chunk: int, remove_index: int
    ) -> list[tuple[int, int]]:
        """
        Splits token index list into chunks based on token value ranges.

        Given a list of token indices, returns a list of (start, end) index tuples representing
        slices of the list where the token values fall within successive ranges of `t_ntoken_per_chunk`.

        For example, if `t_ntoken_per_chunk` is 1000, the function will create chunks such that:
        - the first chunk contains token values < 1000,
        - the second chunk contains values >= 1000 and < 2000, and so on.

        Parameters:
            token_indices (`torch.Tensor` of shape `(seq_len, )`): A monotonically increasing list of
                                token index values.
            t_ntoken_per_chunk (`int`): Number of tokens per chunk (used as the chunk size threshold).
            remove_index (`int`) An index id to subtract from `token_indices` before chunking

        Returns:
            `list[tuple[int, int]]`: A list of tuples, each representing the start (inclusive)
                                and end (exclusive) indices of a chunk in `token_indices`.
        """

        def _iter():
            i, start_idx = 0, 0  # skip bos token
            current_chunk = 1
            while i < len(token_indices):  # skip eos token
                if token_indices[i] - remove_index >= current_chunk * tokens_per_chunk:
                    yield (start_idx, i)
                    start_idx = i
                    current_chunk += 1
                i += 1
            yield (start_idx, len(token_indices))

        return list(_iter())

    # ================================================================
    # Patch: Qwen2_5OmniPreTrainedModelForConditionalGeneration.get_rope_index
    # 1. [PosID] support interleaved video-with-audio vs video-without-audio in
    #    one batch. v5 upstream uses a single `use_audio_in_video` boolean flag
    #    applied globally; we use `audio_seqlens[audio_idx] == 0` (inherited
    #    from the v4 Qwen2.5-Omni convention and matches qwen3_omni_moe) to
    #    decide per-video, consuming the zero placeholder to keep `audio_idx`
    #    aligned.
    # 2. [Mask] tolerate `attention_mask=None` at the data boundary.
    # ================================================================
    def get_rope_index(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_audio_in_video: bool | None = None,
        audio_seqlens: Optional[torch.LongTensor] = None,
        second_per_grids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        spatial_merge_size = self.spatial_merge_size
        image_token_id = self.config.image_token_id
        video_token_id = self.config.video_token_id
        audio_token_id = self.config.audio_token_id
        vision_start_token_id = self.config.vision_start_token_id
        audio_start_token_id = self.config.audio_start_token_id
        position_id_per_seconds = self.config.position_id_per_seconds
        seconds_per_chunk = self.config.seconds_per_chunk
        mrope_position_deltas = []
        if input_ids is not None and (image_grid_thw is not None or video_grid_thw is not None):
            total_input_ids = input_ids
            # --- Patch.2 ---
            if attention_mask is None:
                attention_mask = torch.ones_like(total_input_ids)
            # --- Patch.2 ---
            attention_mask = attention_mask == 1
            position_ids = torch.ones(
                3,
                input_ids.shape[0],
                input_ids.shape[1],
                dtype=input_ids.dtype,
                device=input_ids.device,
            )
            image_idx, video_idx, audio_idx = 0, 0, 0
            for i, input_ids in enumerate(total_input_ids):
                # --- Patch.2 ---
                input_ids = input_ids[attention_mask[i]]
                # --- Patch.2 ---
                image_nums, video_nums, audio_nums = 0, 0, 0
                vision_start_indices = torch.argwhere(input_ids == vision_start_token_id).squeeze(1)

                # --- Patch.1 ---
                audio_start_indices = torch.argwhere(input_ids == audio_start_token_id).squeeze(1)
                vision_tokens = input_ids[vision_start_indices + 1]
                audio_nums = torch.sum(
                    input_ids[audio_start_indices - 1] != vision_start_token_id
                )  # audio but not in <video><audio>
                image_nums = (vision_tokens == image_token_id).sum()
                video_nums = (vision_tokens == video_token_id).sum() + (vision_tokens == audio_start_token_id).sum()
                # --- Patch.1 ---

                input_tokens = input_ids.tolist()
                llm_pos_ids_list: list = []
                st = 0
                remain_images, remain_videos, remain_audios = image_nums, video_nums, audio_nums
                multimodal_nums = image_nums + video_nums + audio_nums

                for _ in range(multimodal_nums):
                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    if image_token_id in input_tokens and remain_images > 0:
                        ed_image = input_tokens.index(image_token_id, st)
                    else:
                        ed_image = len(input_tokens) + 1
                    if video_token_id in input_tokens and remain_videos > 0:
                        ed_video = input_tokens.index(video_token_id, st)
                    else:
                        ed_video = len(input_tokens) + 1
                    if audio_token_id in input_tokens and remain_audios > 0:
                        ed_audio = input_tokens.index(audio_token_id, st)
                    else:
                        ed_audio = len(input_tokens) + 1
                    min_ed = min(ed_image, ed_video, ed_audio)
                    if min_ed == ed_audio:
                        text_len = min_ed - st - 1
                        if text_len != 0:
                            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                            llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        bos_len = 1
                        llm_pos_ids_list.append(torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        audio_len = ((audio_seqlens[audio_idx] - 1) // 2 + 1 - 2) // 2 + 1
                        llm_pos_ids = torch.arange(audio_len).view(1, -1).expand(3, -1) + st_idx
                        llm_pos_ids_list.append(llm_pos_ids)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        eos_len = 1
                        llm_pos_ids_list.append(torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx)

                        st += text_len + bos_len + audio_len + eos_len
                        audio_idx += 1
                        remain_audios -= 1

                    elif min_ed == ed_image:
                        text_len = min_ed - st - 1
                        if text_len != 0:
                            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                            llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        bos_len = 1
                        llm_pos_ids_list.append(torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        grid_t = image_grid_thw[image_idx][0]
                        grid_hs = image_grid_thw[:, 1]
                        grid_ws = image_grid_thw[:, 2]
                        t_index = (torch.arange(grid_t) * 1 * position_id_per_seconds).long()
                        llm_pos_ids = self.get_llm_pos_ids_for_vision(
                            st_idx, image_idx, spatial_merge_size, t_index, grid_hs, grid_ws
                        )
                        image_len = image_grid_thw[image_idx].prod() // (spatial_merge_size**2)
                        llm_pos_ids_list.append(llm_pos_ids)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        eos_len = 1
                        llm_pos_ids_list.append(torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx)

                        st += text_len + bos_len + image_len + eos_len
                        image_idx += 1
                        remain_images -= 1

                    elif min_ed == ed_video:
                        # --- Patch.1 ---
                        # ``None`` selects VeOmni's per-video placeholder convention;
                        # explicit booleans retain HF generation's global contract.
                        video_has_audio = use_audio_in_video
                        if video_has_audio is None:
                            video_has_audio = audio_seqlens[audio_idx] != 0
                            if not video_has_audio:
                                audio_idx += 1  # consume zero-length placeholder
                        # --- Patch.1 ---

                        if not video_has_audio:
                            text_len = min_ed - st - 1
                            if text_len != 0:
                                st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                                llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

                            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                            bos_len = 1
                            llm_pos_ids_list.append(torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx)

                            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                            grid_t = video_grid_thw[video_idx][0]
                            grid_hs = video_grid_thw[:, 1]
                            grid_ws = video_grid_thw[:, 2]
                            t_index = (
                                torch.arange(grid_t)
                                * second_per_grids[video_idx].cpu().float()
                                * position_id_per_seconds
                            ).long()
                            llm_pos_ids = self.get_llm_pos_ids_for_vision(
                                st_idx, video_idx, spatial_merge_size, t_index, grid_hs, grid_ws
                            )
                            video_len = video_grid_thw[video_idx].prod() // (spatial_merge_size**2)
                            llm_pos_ids_list.append(llm_pos_ids)

                            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                            eos_len = 1
                            llm_pos_ids_list.append(torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx)

                            st += text_len + bos_len + video_len + eos_len
                            video_idx += 1
                            remain_videos -= 1

                        else:
                            text_len = min_ed - st - 2
                            if text_len != 0:
                                st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                                llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

                            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                            bos_len = 1
                            llm_pos_ids_list.append(torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx)
                            llm_pos_ids_list.append(torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx)

                            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                            audio_len = ((audio_seqlens[audio_idx] - 1) // 2 + 1 - 2) // 2 + 1
                            audio_llm_pos_ids = torch.arange(audio_len).view(1, -1).expand(3, -1) + st_idx
                            grid_t = video_grid_thw[video_idx][0]
                            grid_hs = video_grid_thw[:, 1]
                            grid_ws = video_grid_thw[:, 2]

                            t_index = (
                                torch.arange(grid_t)
                                * second_per_grids[video_idx].cpu().float()
                                * position_id_per_seconds
                            ).long()
                            video_llm_pos_ids = self.get_llm_pos_ids_for_vision(
                                st_idx, video_idx, spatial_merge_size, t_index, grid_hs, grid_ws
                            )

                            t_ntoken_per_chunk = int(position_id_per_seconds * seconds_per_chunk)
                            video_chunk_indexes = self.get_chunked_index(
                                video_llm_pos_ids[0], t_ntoken_per_chunk, st_idx
                            )
                            audio_chunk_indexes = self.get_chunked_index(
                                audio_llm_pos_ids[0], t_ntoken_per_chunk, st_idx
                            )
                            sub_len = 0
                            for j in range(max(len(video_chunk_indexes), len(audio_chunk_indexes))):
                                video_chunk_index = video_chunk_indexes[j] if j < len(video_chunk_indexes) else None
                                audio_chunk_index = audio_chunk_indexes[j] if j < len(audio_chunk_indexes) else None
                                if video_chunk_index is not None:
                                    sub_len += video_chunk_index[1] - video_chunk_index[0]
                                    llm_pos_ids_list.append(
                                        video_llm_pos_ids[:, video_chunk_index[0] : video_chunk_index[1]]
                                    )
                                if audio_chunk_index is not None:
                                    sub_len += audio_chunk_index[1] - audio_chunk_index[0]
                                    llm_pos_ids_list.append(
                                        audio_llm_pos_ids[:, audio_chunk_index[0] : audio_chunk_index[1]]
                                    )
                            video_len = video_grid_thw[video_idx].prod() // (spatial_merge_size**2)

                            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                            eos_len = 1
                            llm_pos_ids_list.append(torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx)
                            llm_pos_ids_list.append(torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx)

                            st += text_len + bos_len * 2 + audio_len + video_len + eos_len * 2

                            audio_idx += 1
                            video_idx += 1
                            remain_videos -= 1

                if st < len(input_tokens):
                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    text_len = len(input_tokens) - st
                    llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

                llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
                # --- Patch.2 ---
                position_ids[..., i, attention_mask[i]] = llm_positions.to(position_ids.device)
                # --- Patch.2 ---
                mrope_position_deltas.append(llm_positions.max() + 1 - len(input_ids))
            mrope_position_deltas = torch.tensor(mrope_position_deltas).unsqueeze(1).to(device=input_ids.device)

            return position_ids, mrope_position_deltas
        else:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).to(attention_mask.device)
            max_position_ids = position_ids.max(0, keepdim=False)[0].max(-1, keepdim=True)[0]
            mrope_position_deltas = max_position_ids + 1 - torch.sum(attention_mask, dim=-1, keepdim=True)

            return position_ids, mrope_position_deltas


############################
#      Start Thinker       #
############################


# ======================================================================
# [MODIFIED CLASS] Qwen2_5OmniAudioAttention
# Methods patched: forward, __init__
# ======================================================================


class Qwen2_5OmniAudioAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    # [modified __init__] Bind instance-local attention VeomniOp
    def __init__(
        self,
        config: Qwen2_5OmniAudioEncoderConfig,
    ):
        super().__init__()
        self.embed_dim = config.d_model
        self.num_heads = config.encoder_attention_heads
        self.dropout = config.attention_dropout
        self.head_dim = self.embed_dim // self.num_heads
        self.num_key_value_groups = 1  # needed for eager attention
        self.config = config

        if (self.head_dim * self.num_heads) != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = 0.0
        self.is_decoder = False
        self.is_causal = False

        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        # Bind instance-local attention VeomniOp
        self.veomni_attn = VeomniOp("attention", "standard", self.config.ops_config.attn_implementation)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        seq_length, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
        key_states = self.k_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
        value_states = self.v_proj(hidden_states).reshape(seq_length, self.num_heads, -1)

        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        if max_seqlen is None:
            max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
        attn_output, _ = self.veomni_attn(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask=None,
            scaling=self.scaling,
            dropout=0.0 if not self.training else self.attention_dropout,
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=max_seqlen,
            max_length_k=max_seqlen,
            is_causal=False,
            **kwargs,
        )

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        attn_output = self.out_proj(attn_output)
        return attn_output


class Qwen2_5OmniAudioEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen2_5OmniAudioEncoderConfig):
        super().__init__()
        self.embed_dim = config.d_model
        self.self_attn = Qwen2_5OmniAudioAttention(config)
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.dropout = config.dropout
        self.activation_fn = ACT2FN[config.activation_function]
        self.activation_dropout = config.activation_dropout
        self.fc1 = nn.Linear(self.embed_dim, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`): attention mask of size
                `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
        """
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            cu_seqlens=cu_seqlens,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states = self.fc2(hidden_states)
        hidden_states = residual + hidden_states

        if hidden_states.dtype == torch.float16:
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)

        outputs = (hidden_states,)

        return outputs


class SinusoidsPositionEmbedding(nn.Module):
    def __init__(self, length, channels, max_timescale=10000):
        super().__init__()
        self.length = length
        self.channels = channels
        self.max_timescale = max_timescale
        if channels % 2 != 0:
            raise ValueError("SinusoidsPositionEmbedding needs even channels input")
        position_embedding = self.compute_default_singular_positional_embedding()
        self.positional_embedding = nn.Buffer(position_embedding, persistent=False)

    def compute_default_singular_positional_embedding(self):
        log_timescale_increment = np.log(self.max_timescale) / (self.channels // 2 - 1)
        inv_timescales = torch.exp(-log_timescale_increment * torch.arange(self.channels // 2).float())
        scaled_time = torch.arange(self.length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
        return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)

    def forward(self, seqlen: int):
        return self.positional_embedding[:seqlen, :]


def chunk_and_pad_features(
    input_features: torch.Tensor, feature_lens: torch.Tensor, n_window: int, kwargs: dict | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split audio features into fixed-size chunks and pad to uniform length, or pop precomputed pair from `kwargs`.

    Each audio sample is split into chunks of `n_window * 2` frames (the last
    chunk may be shorter), then all chunks are right-padded to the longest chunk.

    Args:
        input_features: `(feature_dim, total_frames)` concatenated audio features.
        feature_lens: `(batch_size,)` per-sample frame counts.
        n_window: half the target chunk size in frames.
        kwargs: optional caller kwargs — if it contains both `"padded_feature"` and `"chunk_lengths"` they are popped and returned.

    Returns:
        `padded_feature`: `(num_chunks, feature_dim, max_chunk_len)` padded chunks.
        `chunk_lengths`: `(num_chunks,)` actual length of each chunk before padding.
    """
    if kwargs is not None:
        padded_feature = kwargs.pop("padded_feature", None)
        chunk_lengths = kwargs.pop("chunk_lengths", None)
        if padded_feature is not None and chunk_lengths is not None:
            return padded_feature, chunk_lengths

    chunk_num = torch.ceil(feature_lens / (n_window * 2)).long()
    chunk_lengths = torch.full((chunk_num.sum(),), n_window * 2, dtype=torch.long, device=feature_lens.device)
    tail_chunk_index = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
    chunk_lengths[tail_chunk_index] = feature_lens % (n_window * 2)
    chunk_lengths = torch.where(chunk_lengths == 0, n_window * 2, chunk_lengths)

    chunk_list = input_features.T.split(chunk_lengths.tolist(), dim=0)
    padded_feature = nn.utils.rnn.pad_sequence(chunk_list, batch_first=True).transpose(1, 2)
    return padded_feature, chunk_lengths


def get_audio_cu_seqlens(chunk_lengths: torch.Tensor, kwargs: dict | None = None) -> torch.Tensor:
    """Compute cumulative sequence lengths for audio attention, or pop `"cu_seqlens"` from `kwargs` if precomputed.

    Applies one stride-2 convolution length reduction, then returns cumulative
    boundaries for flash-attention-style sequence packing.

    Args:
        chunk_lengths: `(num_chunks,)` pre-CNN chunk lengths.
        kwargs: optional caller kwargs — if it contains `"cu_seqlens"` it is popped and returned.

    Returns:
        `(num_chunks + 1,)` int32 cumulative sequence boundaries.
    """
    if kwargs is not None and (cu_seqlens := kwargs.pop("cu_seqlens", None)) is not None:
        return cu_seqlens
    after_conv1 = (chunk_lengths - 1) // 2 + 1
    return F.pad(after_conv1.cumsum(0), (1, 0), value=0).to(torch.int32)


def get_valid_indices(chunk_lengths: torch.Tensor, kwargs: dict | None = None) -> torch.Tensor:
    """Compute flat indices of valid (non-padding) positions after one stride-2 conv, or pop `"valid_indices"` from `kwargs` if precomputed.

    Args:
        chunk_lengths: `(num_chunks,)` pre-CNN chunk lengths.
        kwargs: optional caller kwargs — if it contains `"valid_indices"` it is popped and returned.

    Returns:
        `(total_valid,)` flat indices into the `(num_chunks * max_len_after_conv)` grid.
    """
    if kwargs is not None and (valid_indices := kwargs.pop("valid_indices", None)) is not None:
        return valid_indices
    after_conv1 = (chunk_lengths - 1) // 2 + 1
    max_len = after_conv1.max().item()
    mask = torch.arange(max_len, device=chunk_lengths.device) < after_conv1.unsqueeze(1)
    return mask.flatten().nonzero().squeeze(-1)


def get_pool_indices(feature_lens: torch.Tensor, kwargs: dict | None = None) -> torch.Tensor:
    """Compute indices for post-encoder stride-2 average pooling, or pop `"pool_indices"` from `kwargs` if precomputed.

    Args:
        feature_lens: `(batch_size,)` mel spectrogram lengths.
        kwargs: optional caller kwargs — if it contains `"pool_indices"` it is popped and returned.

    Returns:
        `(total_pooled,)` flat index of first element of each stride-2 pair.
    """
    if kwargs is not None and (pool_indices := kwargs.pop("pool_indices", None)) is not None:
        return pool_indices
    after_conv1 = (feature_lens - 1) // 2 + 1
    num_pooled = (after_conv1 - 2) // 2 + 1
    offsets = F.pad(after_conv1[:-1].cumsum(0), (1, 0), value=0)
    pair_offsets = torch.repeat_interleave(offsets, num_pooled)
    local_indices = torch.arange(num_pooled.sum(), device=feature_lens.device)
    local_indices -= torch.repeat_interleave(F.pad(num_pooled[:-1].cumsum(0), (1, 0), value=0), num_pooled)
    return pair_offsets + local_indices * 2


# ======================================================================
# [MODIFIED CLASS] Qwen2_5OmniAudioEncoder
# Methods patched: forward, dummy_forward
# ======================================================================


@auto_docstring(
    custom_intro="""
    Transformer encoder consisting of *config.encoder_layers* self attention layers. Each layer is a
    [`Qwen2_5OmniAudioEncoderLayer`].
    """
)
class Qwen2_5OmniAudioEncoder(Qwen2_5OmniPreTrainedModel):
    config: Qwen2_5OmniAudioEncoderConfig
    main_input_name = "input_features"
    input_modalities = "audio"
    _no_split_modules = ["Qwen2_5OmniAudioEncoderLayer"]
    _supports_sdpa = True
    _can_record_outputs = {
        "hidden_states": Qwen2_5OmniAudioEncoderLayer,
        "attentions": Qwen2_5OmniAudioAttention,
    }

    def __init__(self, config: Qwen2_5OmniAudioEncoderConfig):
        super().__init__(config)
        self.dropout = config.dropout

        embed_dim = config.d_model
        self.num_mel_bins = config.num_mel_bins
        self.max_source_positions = config.max_source_positions
        self.embed_scale = math.sqrt(embed_dim) if config.scale_embedding else 1.0
        self.n_window = config.n_window
        self.conv1 = nn.Conv1d(self.num_mel_bins, embed_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1)
        self.positional_embedding = SinusoidsPositionEmbedding(self.max_source_positions, embed_dim)
        self.audio_bos_eos_token = nn.Embedding(2, config.output_dim)
        self.layers = nn.ModuleList([Qwen2_5OmniAudioEncoderLayer(config) for _ in range(config.encoder_layers)])
        self.ln_post = nn.LayerNorm(config.d_model)
        self.avg_pooler = nn.AvgPool1d(2, stride=2)
        self.proj = nn.Linear(config.d_model, config.output_dim)
        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    def _freeze_parameters(self):
        for param in self.parameters():
            param.requires_grad = False
        self._requires_grad = False

    def get_input_embeddings(self) -> nn.Module:
        return self.conv1

    def set_input_embeddings(self, value: nn.Module):
        self.conv1 = value

    # ================================================================
    # Patch: Qwen2_5OmniAudioEncoder.forward
    # 1. [Data] VeOmni ships input_features as (len, num_mel_bins); permute to
    #    (num_mel_bins, len) to match the HF contract.
    # 2. [SP] Gather along time, strip SP-padding so chunking is deterministic.
    # 3. [SP] Slice hidden_states along seq dim before encoder layers; extend
    #    cu_seqlens for the padded tail on the last rank.
    # 4. [SP] Gather token_audio output, strip residual SP-padding, then re-slice
    #    so the caller receives an SP-sharded tensor with consistent layout.
    # ================================================================
    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    @auto_docstring
    def forward(self, input_features, feature_lens=None, aftercnn_lens=None, **kwargs):
        r"""
        feature_lens (`torch.LongTensor` of shape `(batch_size,)`):
            mel length
        aftercnn_lens (`torch.LongTensor` of shape `(batch_size,)`):
            mel length after cnn
        """
        # The LM-level FlashAttentionKwargs (``cu_seq_lens_q/k``, ``max_length_q/k``)
        # are injected by the data collator for packed-sequence attention and ride
        # through Thinker.forward's ``**kwargs``. They must not reach the audio
        # encoder layers — upstream's ``Qwen2_5OmniAudioAttention.forward`` passes
        # vision-local ``cu_seq_lens_q=cu_seqlens`` explicitly AND forwards
        # ``**kwargs``, which would otherwise raise ``TypeError: got multiple
        # values for keyword argument 'cu_seq_lens_q'`` (mirrors the strip we do
        # in the qwen3_vl / qwen2_5_vl / qwen3_omni_moe ViT forwards). The
        # collator's host ``packed_sequence_slices`` / ``packed_sequence_slices_k``
        # describe the LM sequence the same way and are stripped here too.
        for key in [
            "cu_seq_lens_q",
            "cu_seq_lens_k",
            "max_length_q",
            "max_length_k",
            "packed_sequence_slices",
            "packed_sequence_slices_k",
        ]:
            kwargs.pop(key, None)

        # --- Patch.1 ---
        input_features = input_features.permute(1, 0)  # (len, num_mel_bins) -> (num_mel_bins, len)
        # --- Patch.1 ---

        chunk_num = torch.ceil(feature_lens / (self.n_window * 2)).long()

        chunk_lengths = torch.tensor(
            [self.n_window * 2] * chunk_num.sum(),
            dtype=torch.long,
            device=feature_lens.device,
        )
        tail_chunk_index = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
        chunk_lengths[tail_chunk_index] = feature_lens % (self.n_window * 2)
        chunk_lengths = torch.where(chunk_lengths == 0, self.n_window * 2, chunk_lengths)

        # --- Patch.2 ---
        if get_parallel_state().sp_enabled:
            unpadded_dim_len = torch.sum(chunk_lengths)
            input_features = gather_outputs(input_features, gather_dim=1, group=get_parallel_state().sp_group)
            sp_padding_size = input_features.size(1) - unpadded_dim_len
            if sp_padding_size > 0:
                input_features = unpad_tensor(input_features, dim=1, padding_size=sp_padding_size)
        # --- Patch.2 ---

        chunk_list = input_features.split(chunk_lengths.tolist(), dim=1)
        padded_feature, padded_mask, padded_mask_after_cnn = self.padded_and_mask_function(
            chunk_list, chunk_lengths, padding_value=0, padding_side="right"
        )
        padded_embed = nn.functional.gelu(self.conv1(padded_feature)) * padded_mask
        padded_embed = nn.functional.gelu(self.conv2(padded_embed)).transpose(1, 2)

        padded_embed = padded_embed + self.positional_embedding.positional_embedding[
            : padded_embed.shape[1], :
        ].unsqueeze(0).to(padded_embed.dtype)
        hidden_states = padded_embed[padded_mask_after_cnn]
        cu_seqlens = torch.cat(
            (
                torch.zeros(1, device=padded_mask_after_cnn.device, dtype=torch.int32),
                padded_mask_after_cnn.sum(1).cumsum(0),
            )
        ).to(torch.int32)
        # ``chunk_lengths`` is already read back as a host list for the split above,
        # so the varlen segment lengths — and their maximum — are known here without
        # a device read. Each chunk's after-conv length is ``(L - 1) // 2 + 1``:
        # ``conv1`` keeps the length and ``conv2`` has stride 2.
        #
        # Forwarding this keeps the per-layer attention off
        # ``(cu_seqlens[1:] - cu_seqlens[:-1]).max()``, a device tensor that
        # FlashAttention turns into a Python int with ``.item()``. That ``.item()``
        # is an unconditional sync: the compiled forward measured 1.70ms with it
        # against 0.30ms without, because it stalls every kernel enqueued before it.
        max_seqlen = max((length - 1) // 2 + 1 for length in chunk_lengths.tolist())
        # --- Patch.3 ---
        if get_parallel_state().sp_enabled:
            unpadded_dim_len = cu_seqlens[-1]
            hidden_states = slice_input_tensor(hidden_states, dim=0, group=get_parallel_state().sp_group)
            pad_seq_len = hidden_states.size(0) * get_parallel_state().sp_size - unpadded_dim_len
            if pad_seq_len > 0:
                # Add this extra sequence to cu_seqlens with the padding length so the
                # varlen kernel attends within the padding chunk rather than across
                # samples on the last rank.
                new_cumsum = cu_seqlens[-1] + pad_seq_len
                cu_seqlens = torch.cat([cu_seqlens, new_cumsum.unsqueeze(0)], dim=0)
                # The padded tail becomes its own segment, so the host maximum has to
                # account for it exactly as the layer's fallback would.
                max_seqlen = max(max_seqlen, pad_seq_len.item())
        # --- Patch.3 ---

        for encoder_layer in self.layers:
            # NB: ``attention_mask`` is intentionally not forwarded here. The
            # audio attention path is varlen (cu_seqlens-driven, flash-attn)
            # and does not consume an explicit 4D mask; upstream encoder_layer
            # in 5.9 also calls ``encoder_layer(hidden_states, cu_seqlens=...)``
            # without an ``attention_mask`` kwarg. Passing it here used to
            # work pre-5.9 but now collides with ``attention_mask=None``
            # explicitly passed by ``*VisionAttention.forward`` in
            # ``attention_interface(..., attention_mask=None, ..., **kwargs)``,
            # raising ``TypeError: got multiple values for keyword argument
            # 'attention_mask'``.
            # The layer forwards ``**kwargs`` straight to attention, so a caller
            # that already put ``max_seqlen`` there would collide with the explicit
            # argument below.
            kwargs.pop("max_seqlen", None)
            layer_outputs = encoder_layer(
                hidden_states,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                **kwargs,
            )
            hidden_states = layer_outputs[0]

        # --- Patch.4 ---
        if get_parallel_state().sp_enabled:
            hidden_states = gather_outputs(hidden_states, gather_dim=0, group=get_parallel_state().sp_group)
            sp_padding_size = hidden_states.size(0) - unpadded_dim_len
            if sp_padding_size > 0:
                hidden_states = unpad_tensor(hidden_states, dim=0, padding_size=sp_padding_size)
        # --- Patch.4 ---

        hidden_states_list = hidden_states.split(aftercnn_lens.tolist(), dim=0)
        token_audio_list = []
        for each_audio_states in hidden_states_list:
            each_audio_states = self.avg_pooler(each_audio_states.transpose(0, 1)).transpose_(0, 1)
            each_audio_states = self.ln_post(each_audio_states)
            each_audio_states = self.proj(each_audio_states)
            token_audio_list.append(each_audio_states)
        token_audio = torch.cat(token_audio_list, dim=0)

        # --- Patch.4 ---
        if get_parallel_state().sp_enabled:
            token_audio = slice_input_tensor(token_audio, dim=0, group=get_parallel_state().sp_group)
        # --- Patch.4 ---

        return BaseModelOutputWithPooling(last_hidden_state=token_audio)

    # Ignore copy
    def _get_feat_extract_output_lengths(self, input_lengths: torch.LongTensor):
        """
        Computes the output length of the convolutional layers and the output length of the audio encoder
        """
        input_lengths = (input_lengths - 1) // 2 + 1
        output_lengths = (input_lengths - 2) // 2 + 1
        return input_lengths, output_lengths

    def padded_and_mask_function(self, tensor_list, tensor_len, padding_value=0, padding_side="right"):
        """
        Pads a sequence of tensors to their maximum length on indicated `padding_side`.
        Then prepares a mask so that pad tokens are not attended to.
        """
        warnings.warn(
            f"`{self.__class__.__name__}.padded_and_mask_function` is deprecated and will be removed in v5.11. Use `chunk_and_pad_features` and `get_audio_cu_seqlens` helpers instead.",
            FutureWarning,
            stacklevel=2,
        )
        max_len = tensor_len.max()
        dim = tensor_list[0].shape[0]
        padded_tensor = torch.full(
            size=(len(tensor_list), dim, max_len),
            fill_value=padding_value,
            dtype=self.dtype,
            device=tensor_list[0].device,
        )

        batch_mask = torch.zeros(
            (len(tensor_len), max_len),
            dtype=torch.long,
            device=padded_tensor.device,
        )
        for i, length in enumerate(tensor_len):
            batch_mask[i, :length] = 1
            padded_tensor[i, :, :length] = tensor_list[i]

        feature_lens_after_cnn = (tensor_len - 1) // 2 + 1
        max_len_after_cnn = feature_lens_after_cnn.max()
        batch_mask_after_cnn = torch.zeros(
            (len(tensor_len), max_len_after_cnn),
            dtype=torch.long,
            device=padded_tensor.device,
        )
        for i, length in enumerate(feature_lens_after_cnn):
            batch_mask_after_cnn[i, :length] = 1
        return (
            padded_tensor,
            batch_mask.unsqueeze(1),
            batch_mask_after_cnn.bool(),
        )

    # ================================================================
    # Patch: Qwen2_5OmniAudioEncoder.dummy_forward (NEW method)
    # [FSDP] Drive a synthetic forward so reduce-scatter stays in sync on ranks
    # with no audio data. Dtype is pulled from `self.conv1.weight.dtype` at call
    # time — under FSDP2 + MixedPrecision, `self.dtype` (via
    # `next(self.parameters()).dtype`) may still report the sharded full
    # precision (fp32) while the per-module compute dtype has already been cast
    # to bf16; using the conv weight's live dtype keeps the dummy inputs matched
    # to whatever the conv actually runs in. We do NOT cache (`_dummy_data`)
    # because the cached tensor would stay at first-call dtype and break on
    # subsequent calls that enter a different mixed-precision context.
    # ================================================================
    def dummy_forward(self):
        # Minimum valid length is one chunk (n_window * 2 mel frames).
        min_len = self.n_window * 2
        dtype = self.conv1.weight.dtype
        input_features = torch.zeros((min_len, self.config.num_mel_bins), dtype=dtype, device=self.device)
        feature_lens = torch.tensor([min_len], dtype=torch.long, device=self.device)
        aftercnn_lens, _ = self._get_feat_extract_output_lengths(feature_lens)
        return self(input_features=input_features, feature_lens=feature_lens, aftercnn_lens=aftercnn_lens)


# ======================================================================
# [MODIFIED CLASS] Qwen2_5OmniVisionAttention
# Methods patched: forward, __init__
# ======================================================================


class Qwen2_5OmniVisionAttention(nn.Module):
    # [modified __init__] Bind instance-local rope and attention VeomniOps
    def __init__(self, config: Qwen2_5OmniVisionEncoderConfig = None) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.q = nn.Linear(self.dim, self.dim, bias=True)
        self.k = nn.Linear(self.dim, self.dim, bias=True)
        self.v = nn.Linear(self.dim, self.dim, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5
        self.num_key_value_groups = 1  # needed for eager attention
        self.config = config
        self.attention_dropout = 0.0
        self.is_causal = False
        # Bind instance-local rope and attention VeomniOps
        self.veomni_rope = VeomniOp("rope", "full", self.config.ops_config.rotary_pos_emb_vision_implementation)
        self.veomni_attn = VeomniOp("attention", "standard", self.config.ops_config.attn_implementation)

    @deprecate_kwarg("rotary_pos_emb", version="v5.20", new_name="position_embeddings")
    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        query_states = self.q(hidden_states).reshape(seq_length, self.num_heads, -1)
        key_states = self.k(hidden_states).reshape(seq_length, self.num_heads, -1)
        value_states = self.v(hidden_states).reshape(seq_length, self.num_heads, -1)
        cos, sin = position_embeddings
        query_states, key_states = self.veomni_rope(query_states, key_states, cos, sin)

        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        # --- Patch.1 ---
        if max_seqlen is None:
            max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
        attn_output, _ = self.veomni_attn(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask=None,
            scaling=self.scaling,
            dropout=0.0 if not self.training else self.attention_dropout,
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=max_seqlen,
            max_length_k=max_seqlen,
            is_causal=False,
            **kwargs,
        )
        # --- Patch.1 ---

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        attn_output = self.proj(attn_output)
        return attn_output


# ======================================================================
# [MODIFIED CLASS] Qwen2_5OmniRMSNorm
# Methods patched: __init__, forward
# ======================================================================


class Qwen2_5OmniRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6, config=None) -> None:
        nn.Module.__init__(self)
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        rms_norm_impl = config.ops_config.rms_norm_implementation if config is not None else "eager"
        self.veomni_rms_norm = VeomniOp("rms_norm", "standard", rms_norm_impl)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.veomni_rms_norm(hidden_states, self.weight, eps=self.variance_epsilon)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


# ======================================================================
# [MODIFIED CLASS] Qwen2_5OmniMLP
# Methods patched: __init__, forward
# ======================================================================


class Qwen2_5OmniMLP(nn.Module):
    def __init__(self, config, bias: bool = False):
        nn.Module.__init__(self)
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias)
        self.act_fn = ACT2FN[config.hidden_act]
        self.veomni_gated_mlp = VeomniOp("gated_mlp", "standard", config.ops_config.gated_mlp_implementation)

    def forward(self, hidden_state):
        return self.veomni_gated_mlp(self, hidden_state, activation=self.config.hidden_act)


# ======================================================================
# [MODIFIED CLASS] Qwen2_5OmniVisionBlock
# Methods patched: __init__
# ======================================================================


class Qwen2_5OmniVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config) -> None:
        nn.Module.__init__(self)
        self.norm1 = Qwen2_5OmniRMSNorm(config.hidden_size, eps=1e-6, config=config)
        self.norm2 = Qwen2_5OmniRMSNorm(config.hidden_size, eps=1e-6, config=config)
        self.attn = Qwen2_5OmniVisionAttention(config=config)
        self.mlp = Qwen2_5OmniMLP(config, bias=True)

    @deprecate_kwarg("rotary_pos_emb", version="v5.20", new_name="position_embeddings")
    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        r"""
        cu_seqlens (`torch.Tensor`):
            Cumulative sequence lengths used for packed variable-length attention in Flash Attention kernels.
        """
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class Qwen2_5_VisionRotaryEmbedding(nn.Module):
    """Axial 2D vision RoPE returning a ``(cos, sin)`` pair.

    transformers 5.23.0 moved the ``cos``/``sin`` evaluation and the
    ``cat([freq_hw, freq_hw])`` duplication into the rotary module itself, so
    attention consumers now receive ready-to-use tables instead of raw angles.
    This mirrors that split: the math is unchanged, only where it happens moved.
    """

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.inv_freq = nn.Buffer(inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        angles = (position_ids.unsqueeze(-1) * self.inv_freq).flatten(1)
        return torch.cat((angles.cos(), angles.cos()), dim=-1), torch.cat((angles.sin(), angles.sin()), dim=-1)


class Qwen2_5_VisionPatchEmbed(nn.Module):
    def __init__(
        self,
        patch_size: int | list[int] | tuple[int, int] = 14,
        temporal_patch_size: int | list[int] | tuple[int, int] = 2,
        in_channels: int = 3,
        embed_dim: int = 1152,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        kernel_size = [temporal_patch_size, patch_size, patch_size]
        self.proj = nn.Conv3d(in_channels, embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states


# ======================================================================
# [MODIFIED CLASS] Qwen2_5OmniPatchMerger
# Methods patched: __init__
# ======================================================================


class Qwen2_5OmniPatchMerger(nn.Module):
    def __init__(self, dim: int, context_dim: int, spatial_merge_size: int = 2, config=None) -> None:
        nn.Module.__init__(self)
        self.hidden_size = context_dim * (spatial_merge_size**2)
        self.ln_q = Qwen2_5OmniRMSNorm(context_dim, eps=1e-6, config=config)
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(self.ln_q(x).view(-1, self.hidden_size))
        return x


# ======================================================================
# [MODIFIED CLASS] Qwen2_5OmniVisionEncoder
# Methods patched: __init__, forward, dummy_forward
# ======================================================================


class Qwen2_5OmniVisionEncoder(Qwen2_5OmniPreTrainedModel):
    config: Qwen2_5OmniVisionEncoderConfig
    _no_split_modules = ["Qwen2_5OmniVisionBlock"]
    _input_embed_layer = "patch_embed"
    _can_record_outputs = {
        "hidden_states": Qwen2_5OmniVisionBlock,
        "attentions": Qwen2_5OmniVisionAttention,
    }
    input_modalities = ("image", "video")

    def __init__(self, config, *inputs, **kwargs) -> None:
        super(Qwen2_5OmniVisionEncoder, self).__init__(config, *inputs, **kwargs)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.fullatt_block_indexes = config.fullatt_block_indexes
        self.window_size = config.window_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen2_5_VisionPatchEmbed(
            patch_size=config.patch_size,
            temporal_patch_size=config.temporal_patch_size,
            in_channels=config.in_channels,
            embed_dim=config.hidden_size,
        )

        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Qwen2_5_VisionRotaryEmbedding(head_dim // 2)
        self.blocks = nn.ModuleList([Qwen2_5OmniVisionBlock(config) for _ in range(config.depth)])
        self.merger = Qwen2_5OmniPatchMerger(
            dim=config.out_hidden_size,
            context_dim=config.hidden_size,
            spatial_merge_size=config.spatial_merge_size,
            config=config,
        )
        self.gradient_checkpointing = False
        self.post_init()

    def rot_pos_emb(self, grid_thw):
        warnings.warn(
            f"`{self.__class__.__name__}.rot_pos_emb` is deprecated and will be removed in v5.11. Use `get_vision_position_ids` from `transformers.vision_utils` and apply the rotary embedding module.",
            FutureWarning,
            stacklevel=2,
        )
        position_ids = get_vision_position_ids(grid_thw, self.spatial_merge_size)
        # Deprecated helper keeps returning raw angles for compatibility; the
        # `(cos, sin)` pair comes from the rotary module.
        return (position_ids.unsqueeze(-1) * self.rotary_pos_emb.inv_freq).flatten(1)

    def get_window_index(self, grid_thw):
        warnings.warn(
            f"`{self.__class__.__name__}.get_window_index` is deprecated and will be removed in v5.11. Use `get_vision_window_index` from `transformers.vision_utils` instead.",
            FutureWarning,
            stacklevel=2,
        )
        window_index, cu_window_seqlens = get_vision_window_index(
            grid_thw,
            spatial_merge_size=self.spatial_merge_size,
            window_size=self.window_size,
            patch_size=self.patch_size,
        )
        return window_index, cu_window_seqlens.tolist()

    # ================================================================
    # Patch: Qwen2_5OmniVisionEncoder.forward
    # 1. [SP] all_gather hidden_states / rotary_pos_emb across the SP group so
    #    window indexing operates on the full sequence, strip the SP pad, then
    #    re-slice the post-window tensors so each rank holds its shard for the
    #    encoder loop.
    # 2. [SP] Extend `cu_seqlens` / `cu_window_seqlens` with the padded tail on
    #    the last rank, so the varlen kernel attends within the padding chunk
    #    rather than spanning sample boundaries.
    # 3. [SP] After the encoder loop, gather merged hidden_states, strip pad,
    #    apply reverse_indices, then slice back to the per-rank shard.
    # ================================================================
    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        Args:
            hidden_states (`torch.Tensor` of shape `(seq_len, hidden_size)`):
                The final hidden states of the model.
            grid_thw (`torch.Tensor` of shape `(num_images_or_videos, 3)`):
                The temporal, height and width of feature shape of each image in LLM.

        Returns:
            `BaseModelOutputWithPooling`: last_hidden_state and pooler_output.
        """
        # Precomputed ViT metadata — a per-modality sub-dict the Thinker forward
        # selects from `multimodal_metadata` and passes as the single
        # `vit_metadata` kwarg. qwen2.5-omni's window-attention ViT consumes
        # cu_seqlens / cu_window_seqlens / window_index (the get_window_index
        # permutation) — all derived host-side by the collator hook — plus
        # max_seqlen / win_max_seqlen, which are forwarded into the blocks. Without
        # those a block recomputes `.max()` on-device, costing a device sync per
        # batch and a graph break on torch builds without
        # `capture_scalar_outputs`. All .get() below fall back to None for callers
        # bypassing MainCollator, in which case the in-forward derivation runs
        # unchanged. See .agents/knowledge/multimodal_metadata.md.
        vit_metadata = kwargs.pop("vit_metadata", None) or {}
        precomputed_grid_thw_list = vit_metadata.get("grid_thw_list")
        precomputed_cu_seqlens = vit_metadata.get("cu_seqlens")
        precomputed_cu_window_seqlens = vit_metadata.get("cu_window_seqlens")
        precomputed_window_index = vit_metadata.get("window_index")
        precomputed_max_seqlen = vit_metadata.get("max_seqlen")
        precomputed_win_max_seqlen = vit_metadata.get("win_max_seqlen")
        use_precompute = precomputed_cu_seqlens is not None

        hidden_states = self.patch_embed(hidden_states)

        # `grid_thw_list` — host-side list reused for rotary position-id
        # construction, unpadded_dim_size, and the cu_seqlens fallback below.
        # Materialise once here so the rotary path shares the same tolist sync.
        grid_thw_list = precomputed_grid_thw_list
        if grid_thw_list is None:
            grid_thw_list = grid_thw.tolist()

        # Build ``position_ids`` host-driven, mirroring upstream's
        # ``get_vision_position_ids``. Replaces ``self.rot_pos_emb(grid_thw)`` which
        # in transformers 5.9 is a deprecated shim that (a) emits a per-forward
        # ``FutureWarning`` and (b) re-runs ``grid_thw.tolist()`` internally.
        ms = self.spatial_merge_size
        device = hidden_states.device
        position_ids_list = []
        for t, h, w in grid_thw_list:
            hpos_ids = torch.arange(h, device=device).reshape(h, 1).expand(h, w)
            hpos_ids = hpos_ids.reshape(h // ms, ms, w // ms, ms).transpose(1, 2).flatten()
            wpos_ids = torch.arange(w, device=device).reshape(1, w).expand(h, w)
            wpos_ids = wpos_ids.reshape(h // ms, ms, w // ms, ms).transpose(1, 2).flatten()
            position_ids_list.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
        rotary_pos_emb = self.rotary_pos_emb(torch.cat(position_ids_list, dim=0))

        if use_precompute:
            # Collator-precomputed: window_index / cu_seqlens / cu_window_seqlens
            # are CPU tensors (the latter two already carry any SP-pad tail and
            # are unique_consecutive'd). Move to device non-blocking — an H2D
            # copy, not a host-device sync. FA2 needs int32; tracing needs grid's.
            window_index = precomputed_window_index.to(hidden_states.device, non_blocking=True)
            cu_seqlens = precomputed_cu_seqlens.to(
                hidden_states.device,
                dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
                non_blocking=True,
            )
            cu_window_seqlens = precomputed_cu_window_seqlens.to(
                hidden_states.device,
                dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
                non_blocking=True,
            )
        else:
            window_index, cu_window_seqlens = self.get_window_index(grid_thw)
            cu_window_seqlens = torch.tensor(
                cu_window_seqlens,
                device=hidden_states.device,
                dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
            )
            cu_window_seqlens = torch.unique_consecutive(cu_window_seqlens)

            cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
                dim=0,
                # Select dtype based on the following factors:
                #  - FA2 requires that cu_seqlens_q must have dtype int32
                #  - torch.onnx.export requires that cu_seqlens_q must have same dtype as grid_thw
                # See https://github.com/huggingface/transformers/pull/34852 for more information
                dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
            )
            cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        # `unpadded_dim_size` (pre-SP-pad patch count) — derived host-side from
        # the `grid_thw_list` materialised above so the SP padding math stays a
        # Python int and doesn't read `cu_seqlens[-1]` (a 0-D GPU scalar → sync).
        # Precomputed `cu_seqlens` already carries the SP-pad tail, so
        # `cu_seqlens[-1]` is no longer the unpadded count anyway.
        unpadded_dim_size = sum(t * h * w for t, h, w in grid_thw_list)

        # --- Patch.1 ---
        # all_gather hidden_states across SP ranks: window-indexing assumes the
        # full per-image sequence is present locally.
        if get_parallel_state().sp_enabled:
            hidden_states = gather_outputs(hidden_states, gather_dim=0, group=get_parallel_state().sp_group)
            sp_padding_size = hidden_states.size(0) - unpadded_dim_size
            if sp_padding_size > 0:
                hidden_states = unpad_tensor(hidden_states, dim=0, padding_size=sp_padding_size)
        # --- Patch.1 ---

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
        hidden_states = hidden_states[window_index, :, :]
        hidden_states = hidden_states.reshape(seq_len, -1)
        # `rotary_pos_emb` is a `(cos, sin)` pair since the 5.23.0 split; both tables
        # need the same window permutation and SP slicing as the hidden states.
        rotary_pos_emb = tuple(
            table.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)[window_index, :, :].reshape(
                seq_len, -1
            )
            for table in rotary_pos_emb
        )

        # --- Patch.1 ---
        # Re-pad + slice along seq dim so each rank holds an evenly-sized shard
        # heading into the encoder loop. Extend the cu_seqlens lists so the
        # varlen kernel treats the pad as its own chunk on the last rank.
        if get_parallel_state().sp_enabled:
            if sp_padding_size > 0:
                hidden_states = pad_tensor(hidden_states, dim=0, padding_size=sp_padding_size)
                rotary_pos_emb = tuple(
                    pad_tensor(table, dim=0, padding_size=sp_padding_size) for table in rotary_pos_emb
                )
                # Precomputed cu_seqlens / cu_window_seqlens already carry the
                # SP-pad tail entry; only the fallback path extends them here.
                if not use_precompute:
                    new_cumsum = cu_seqlens[-1] + sp_padding_size
                    cu_seqlens = torch.cat([cu_seqlens, new_cumsum.unsqueeze(0)], dim=0)
                    cu_window_seqlens = torch.cat([cu_window_seqlens, new_cumsum.unsqueeze(0)], dim=0)

            hidden_states = slice_input_tensor(hidden_states, dim=0, group=get_parallel_state().sp_group)
            rotary_pos_emb = tuple(slice_input_tensor(table, dim=0) for table in rotary_pos_emb)
        # --- Patch.1 ---

        for layer_num, blk in enumerate(self.blocks):
            if layer_num in self.fullatt_block_indexes:
                cu_seqlens_now = cu_seqlens
                max_seqlen_now = precomputed_max_seqlen
            else:
                cu_seqlens_now = cu_window_seqlens
                max_seqlen_now = precomputed_win_max_seqlen

            # The blocks take ``**kwargs`` straight through to attention, so a
            # caller that already put ``max_seqlen`` there would collide with the
            # explicit argument below.
            kwargs.pop("max_seqlen", None)
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens_now,
                position_embeddings=rotary_pos_emb,
                max_seqlen=max_seqlen_now,
                **kwargs,
            )

        merged_hidden_states = self.merger(hidden_states)
        reverse_indices = torch.argsort(window_index)

        # --- Patch.3 ---
        if get_parallel_state().sp_enabled:
            sp_padding_size = merged_hidden_states.size(0) - unpadded_dim_size
            merged_hidden_states = gather_outputs(
                merged_hidden_states, gather_dim=0, group=get_parallel_state().sp_group
            )
            if sp_padding_size > 0:
                merged_hidden_states = unpad_tensor(merged_hidden_states, dim=0, padding_size=sp_padding_size)
        # --- Patch.3 ---

        merged_hidden_states = merged_hidden_states[reverse_indices, :]

        # --- Patch.3 ---
        if get_parallel_state().sp_enabled:
            if sp_padding_size > 0:
                merged_hidden_states = pad_tensor(merged_hidden_states, dim=0, padding_size=sp_padding_size)
            merged_hidden_states = slice_input_tensor(merged_hidden_states, dim=0, group=get_parallel_state().sp_group)
        # --- Patch.3 ---

        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
        )

    # ================================================================
    # Patch: Qwen2_5OmniVisionEncoder.dummy_forward (NEW method)
    # [FSDP] Drive a synthetic forward so reduce-scatter stays in sync on ranks
    # with no pixel_values. See the audio counterpart above for the dtype
    # rationale.
    # ================================================================
    def dummy_forward(self):
        # Build the `vit_metadata` sub-dict host-side from the Python-int dummy
        # grid: dummy_forward runs inside the Thinker forward (FSDP path for ranks
        # with no real images), so the collator can't precompute it — but the
        # dummy grid is plain ints here, so the host-side derivation runs
        # sync-free. The dummy grid is SP-divisible, so there is no sp-pad tail.
        def _dummy_vit_metadata(t, h, w):
            return _qwen2_5_vit_metadata(
                [[t, h, w]],
                0,
                self.window_size,
                self.spatial_merge_size,
                self.patch_size,
            )

        dtype = self.patch_embed.proj.weight.dtype
        if get_parallel_state().sp_enabled:
            sp_size = get_parallel_state().sp_size
            pixel_values = torch.zeros((16, 3 * 2 * 14 * 14), dtype=dtype, device=self.device)
            grid_thw = torch.tensor([[1, 4 * sp_size, 4]], dtype=torch.int32, device=self.device)
            vit_metadata = _dummy_vit_metadata(1, 4 * sp_size, 4)
        else:
            pixel_values = torch.zeros((16, 3 * 2 * 14 * 14), dtype=dtype, device=self.device)
            grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.int32, device=self.device)
            vit_metadata = _dummy_vit_metadata(1, 4, 4)
        return self(hidden_states=pixel_values, grid_thw=grid_thw, vit_metadata=vit_metadata)


class Qwen2_5OmniRotaryEmbedding(nn.Module):
    @deprecate_kwarg("device", version="5.18")
    def __init__(self, config: Qwen2_5OmniConfig, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn: Callable = self.compute_default_rope_parameters
        if self.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config, device)

        self.inv_freq = nn.Buffer(inv_freq, persistent=False)
        self.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)

    @staticmethod
    @deprecate_kwarg("device", version="5.18")
    def compute_default_rope_parameters(
        config: Qwen2_5OmniConfig, device=None, **kwargs
    ) -> tuple[torch.Tensor, float]:
        """
        Computes the inverse frequencies according to the original RoPE implementation
        Args:
            config ([`~transformers.PreTrainedConfig`]):
                The model configuration.
        Returns:
            Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
            post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
        """
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads

        attention_factor = 1.0  # Unused in this type of RoPE
        # Compute the inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        return inv_freq.to(device), attention_factor

    # Ignore copy
    def forward(self, x, position_ids):
        # In contrast to other models, Qwen2_5Omni has different position ids for the grids
        # So we expand the inv_freq to shape (3, ...)
        inv_freq_expanded = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        position_ids_expanded = position_ids[:, :, None, :].float()  # shape (3, bs, 1, positions)

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# ======================================================================
# [MODIFIED CLASS] Qwen2_5OmniAttention
# Methods patched: forward, __init__
# ======================================================================


class Qwen2_5OmniAttention(nn.Module):
    """
    Multi-headed attention from 'Attention Is All You Need' paper. Modified to use sliding window attention: Longformer
    and "Generating Long Sequences with Sparse Transformers".
    """

    # [modified __init__] Bind instance-local rope and attention VeomniOps
    def __init__(self, config: Qwen2_5OmniConfig, layer_idx: int | None = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing `layer_idx` is not recommended and will "
                "to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.is_causal = True
        self.attention_dropout = config.attention_dropout
        self.rope_parameters = config.rope_parameters
        self.scaling = self.head_dim**-0.5

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.layer_type = config.layer_types[layer_idx] if hasattr(config, "layer_types") else None
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None
        # Bind instance-local rope and attention VeomniOps
        self.veomni_rope = VeomniOp("rope", "mrope", "eager")
        self.veomni_attn = VeomniOp("attention", "standard", self.config.ops_config.attn_implementation)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor] | None]:
        del output_attentions, use_cache
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = self.veomni_rope(
            query_states,
            key_states,
            cos,
            sin,
            mrope_section=self.config.rope_parameters["mrope_section"],
        )

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx)

        attn_output, attn_weights = self.veomni_attn(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            position_ids=position_ids,
            **kwargs,
        )

        attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


# ======================================================================
# [MODIFIED CLASS] Qwen2MLP
# Methods patched: __init__, forward
# ======================================================================


class Qwen2MLP(nn.Module):
    def __init__(self, config, bias: bool = False):
        nn.Module.__init__(self)
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias)
        self.act_fn = ACT2FN[config.hidden_act]
        self.veomni_gated_mlp = VeomniOp("gated_mlp", "standard", config.ops_config.gated_mlp_implementation)

    def forward(self, hidden_state):
        return self.veomni_gated_mlp(self, hidden_state, activation=self.config.hidden_act)


# ======================================================================
# [MODIFIED CLASS] Qwen2_5OmniDecoderLayer
# Methods patched: __init__
# ======================================================================


class Qwen2_5OmniDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx: int):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size

        if config.use_sliding_window and not is_flash_attention_requested(config):
            logger.warning_once(
                f"Sliding Window Attention is enabled but not implemented for `{config.ops_config.attn_implementation}`; "
                "unexpected results may be encountered."
            )
        self.self_attn = Qwen2_5OmniAttention(config, layer_idx)
        self.mlp = Qwen2MLP(config)
        self.input_layernorm = Qwen2_5OmniRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.post_attention_layernorm = Qwen2_5OmniRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.veomni_rms_norm_residual_add = VeomniOp(
            "rms_norm", "residual_add", config.ops_config.rms_norm_implementation
        )

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> torch.Tensor:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*): attention mask of size
                `(batch, sequence_length)` where padding elements are indicated by 0.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_values (`Cache`, *optional*): cached past key and value projection states
            position_embeddings (`tuple[torch.FloatTensor, torch.FloatTensor]`, *optional*):
                Tuple containing the cosine and sine positional embeddings of shape `(batch_size, seq_len, head_dim)`,
                with `head_dim` being the embedding dimension of each attention head.
            kwargs (`dict`, *optional*):
                Arbitrary kwargs to be ignored, used for FSDP and other methods that injects code
                into the model
        """

        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        # Fully Connected
        hidden_states, residual = self.veomni_rms_norm_residual_add(
            hidden_states,
            residual,
            self.post_attention_layernorm.weight,
            eps=self.post_attention_layernorm.variance_epsilon,
        )
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


# ======================================================================
# [MODIFIED CLASS] Qwen2_5OmniThinkerTextModel
# Methods patched: __init__, forward
# ======================================================================


@auto_docstring
class Qwen2_5OmniThinkerTextModel(Qwen2_5OmniPreTrainedModel):
    config: Qwen2_5OmniTextConfig
    input_modalities = ("text",)
    _can_record_outputs = {
        "hidden_states": Qwen2_5OmniDecoderLayer,
        "attentions": Qwen2_5OmniAttention,
    }
    _no_split_modules = ["Qwen2_5OmniDecoderLayer"]

    def __init__(self, config):
        super(Qwen2_5OmniThinkerTextModel, self).__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen2_5OmniDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self._attn_implementation = config.ops_config.attn_implementation
        self.norm = Qwen2_5OmniRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.has_sliding_layers = "sliding_attention" in self.config.layer_types
        self.rotary_emb = Qwen2_5OmniRotaryEmbedding(config=config)

        self.gradient_checkpointing = False
        self.post_init()

    # ================================================================
    # Patch: Qwen2_5OmniThinkerTextModel.forward
    # 1. forward ``**kwargs`` (carrying ``cu_seq_lens_q`` / ``cu_seq_lens_k``)
    #    into ``veomni.models.utils.mask_utils.{create_causal_mask,
    #    create_sliding_window_causal_mask}`` so packed sequences build an
    #    isolated mask once in the model forward
    # ================================================================
    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        # torch.jit.trace() doesn't support cache objects in the output
        if use_cache and cache is None and not torch.jit.is_tracing():
            cache = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        # the hard coded `3` is for temporal, height and width.
        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            # If inputs are not packed (usual 3D positions), do not prepare mask from position_ids
            text_position_ids = None

        # It may already have been prepared by e.g. `generate`
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            # --- Patch.1 ---
            # Prepare mask arguments
            mask_kwargs = {
                **kwargs,
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": text_position_ids,
            }
            # Create the masks
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            # The sliding window alternating layers are not always activated depending on the config
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
            # --- Patch.1 ---

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for i, decoder_layer in enumerate(self.layers):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_embeddings=position_embeddings,
                position_ids=text_position_ids,
                cache=cache,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache,
        )


# ======================================================================
# [MODIFIED CLASS] Qwen2_5OmniThinkerForConditionalGeneration
# Methods patched: get_image_features, get_video_features, get_audio_features, get_position_id_func, __init__, forward, get_metadata_collate_func
# ======================================================================


# ======================================================================
# [NEW CLASS] Qwen2_5OmniThinkerModel
# ======================================================================
@auto_docstring(
    custom_intro="""
    The Qwen2.5OmniThinker model which consists of an audio backbone and a language model.
    """
)
class Qwen2_5OmniThinkerModel(Qwen2_5OmniPreTrainedModelForConditionalGeneration):
    """Container for the thinker's modality towers plus the text backbone.

    transformers 5.23.0 hoisted ``audio_tower`` / ``visual`` / ``language_model``
    out of ``Qwen2_5OmniThinkerForConditionalGeneration`` into this intermediate
    module, which prefixes every one of their parameters with ``model.``. VeOmni
    mirrors that layout so checkpoints round-trip with upstream; existing
    checkpoints in the pre-5.23 shape are remapped by
    ``_checkpoint_conversion_mapping`` on the conditional-generation class.

    Feature extraction and 3D position ids intentionally stay on the
    conditional-generation class, which already implements VeOmni's patched
    versions; this class only owns the module tree and forwards to the text
    backbone.
    """

    config: Qwen2_5OmniThinkerConfig
    _keys_to_ignore_on_load_unexpected = [r"^talker", r"^token2wav"]
    # Use leaf block classes rather than the parent encoder containers:
    # `PreTrainedModel.post_init()` merges children's `_no_split_modules` into
    # `Qwen2_5OmniThinkerForConditionalGeneration`, and selecting both a parent
    # encoder and its checkpointed child blocks breaks FSDP2 / async-offload
    # wrapping invariants.
    _no_split_modules = [
        "Qwen2_5OmniAudioEncoderLayer",
        "Qwen2_5OmniVisionBlock",
        "Qwen2_5OmniDecoderLayer",
    ]
    # Copied from upstream, which sets this and no `_can_record_outputs`: the
    # backbone propagates `hidden_states` on its own, so recording would be
    # redundant here. Kept for parity so `torch.compile` fullgraph eligibility
    # matches the module tree this class mirrors.
    _can_compile_fullgraph = True

    def __init__(self, config: Qwen2_5OmniThinkerConfig):
        super().__init__(config)
        self.audio_tower = Qwen2_5OmniAudioEncoder._from_config(config.audio_config)
        self.visual = Qwen2_5OmniVisionEncoder._from_config(config.vision_config)
        self.language_model = Qwen2_5OmniThinkerTextModel._from_config(config.text_config)
        self.spatial_merge_size = config.vision_config.spatial_merge_size
        self.rope_deltas = None
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def get_decoder(self):
        return self.language_model

    def forward(self, *args, **kwargs):
        return self.language_model(*args, **kwargs)


@auto_docstring(
    custom_intro="""
    The Qwen2.5OmniThinker model which consists of an audio backbone and a language model.
    """
)
class Qwen2_5OmniThinkerForConditionalGeneration(Qwen2_5OmniPreTrainedModelForConditionalGeneration, GenerationMixin):
    config: Qwen2_5OmniThinkerConfig
    base_model_prefix = "thinker"
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    # transformers 5.23.0 moved the modality towers and the text backbone under
    # `model.` and the text backbone from `model.<layer>` to
    # `model.language_model.<layer>`. These patterns remap checkpoints written in
    # the pre-5.23 flat layout (`audio_tower.*`, `visual.*`, `model.layers.*`) onto
    # the current one; `_convert_weight_key` applies the first pattern that matches.
    _checkpoint_conversion_mapping = {
        r"^audio_tower\.": "model.audio_tower.",
        r"^visual\.": "model.visual.",
        r"^model\.(?!language_model\.|audio_tower\.|visual\.)": "model.language_model.",
    }
    _no_split_modules = [
        "Qwen2_5OmniAudioEncoderLayer",
        "Qwen2_5OmniVisionBlock",
        "Qwen2_5OmniDecoderLayer",
    ]
    _can_compile_fullgraph = True

    # ================================================================
    # Patch: Qwen2_5OmniThinkerForConditionalGeneration.forward
    # 1. [Mask] Pop pre-computed image/video/audio masks from kwargs (set by
    #    VeOmni's process_sample) — avoids extra all_gather for full-mask
    #    information when using SP.
    # 2. [SP] gather_outputs on input/image/video/audio embeddings to perform
    #    the multimodal fill-back on the full sequence, then slice back.
    # 3. [FSDP] dummy ViT/audio forward on ranks where the modality input is
    #    None so reduce-scatter stays in sync.
    # 4. [PosIDs] Transpose precomputed position_ids from (bs, 3, L) to
    #    (3, bs, L) so the model layer's mrope handler sees the canonical axis
    #    order.
    # 5. [Loss] Always call `self.loss_function` (ForCausalLMLoss + VeomniOp).
    # 6. [Data] Filter zero-length audio_feature_lengths (placeholder entries
    #    for videos without audio) before forwarding the audio tower.
    # 7. [LogProbs] Return Qwen2_5OmniThinkerCausalLMOutputWithLogProbs so
    #    per-token log-probs / entropy ride along as constructor fields —
    #    mutating after the constructor would break FSDP2's lm_head unshard hook
    #    on backward.
    # ================================================================
    def __init__(self, config):
        super().__init__(config)
        self.vocab_size = config.text_config.vocab_size
        self.model = Qwen2_5OmniThinkerModel._from_config(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.spatial_merge_size = config.vision_config.spatial_merge_size
        impl = config.ops_config.cross_entropy_loss_implementation
        self.veomni_ce = VeomniOp("cross_entropy_loss", "standard", impl)
        self.loss_function = partial(ForCausalLMLoss, op=self.veomni_ce)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_decoder(self):
        # `base_model_prefix = "thinker"` means `self.base_model` falls back to `self`, so
        # the default `get_decoder` can't find the LLM. The text model lives on
        # `self.model.language_model`.
        return self.model.language_model

    @property
    def rope_deltas(self):
        """Proxy the rope delta cache owned by the inner thinker model.

        transformers 5.23.0 moved ``rope_deltas`` onto ``Qwen2_5OmniThinkerModel``;
        generation helpers on this class still read and write it directly. The
        property tolerates being touched before ``self.model`` exists, which happens
        inside ``nn.Module.__setattr__`` during construction.
        """
        model = self.__dict__.get("_modules", {}).get("model")
        return None if model is None else model.rope_deltas

    @rope_deltas.setter
    def rope_deltas(self, value):
        model = self.__dict__.get("_modules", {}).get("model")
        if model is None:
            return
        model.rope_deltas = value

    # ================================================================
    # Patch: Qwen2_5OmniThinkerForConditionalGeneration.get_video_features
    # Keep the visual output flat for the same reason as get_image_features.
    # ================================================================
    @accepts_precomputed_kwargs(modality="video")
    @can_return_tuple
    @auto_docstring
    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        pixel_values_videos (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
            The tensors corresponding to the input videos.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        """
        pixel_values_videos = pixel_values_videos.type(self.model.visual.dtype)
        return self.model.visual(pixel_values_videos, grid_thw=video_grid_thw, **kwargs)

    # ================================================================
    # Patch: Qwen2_5OmniThinkerForConditionalGeneration.get_image_features
    # Keep the visual output flat for VeOmni's SP gather/scatter path instead of
    # the per-image list introduced by transformers 5.16.
    # ================================================================
    @accepts_precomputed_kwargs(modality="image")
    @can_return_tuple
    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        pixel_values (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
            The tensors corresponding to the input images.
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        """
        pixel_values = pixel_values.type(self.model.visual.dtype)
        return self.model.visual(pixel_values, grid_thw=image_grid_thw, **kwargs)

    # ================================================================
    # Patch: Qwen2_5OmniThinkerForConditionalGeneration.get_audio_features
    # Simplified to the VeOmni training path: input_features is already the flat
    # (len, num_mel_bins) tensor (after the collator strips feature padding),
    # and feature_attention_mask is not carried in training. Return the raw
    # last_hidden_state to keep the forward body terse.
    # ================================================================
    @can_return_tuple
    @auto_docstring
    def get_audio_features(
        self,
        input_features,
        audio_feature_lengths=None,
    ):
        r"""
        audio_feature_lengths (`torch.LongTensor` of shape `(num_audios)`, *optional*):
            The length of feature shape of each audio in LLM.
        """
        audio_feat_lengths, _audio_output_lengths = self.model.audio_tower._get_feat_extract_output_lengths(
            audio_feature_lengths
        )
        audio_outputs = self.model.audio_tower(
            input_features,
            feature_lens=audio_feature_lengths,
            aftercnn_lens=audio_feat_lengths,
        )
        return audio_outputs.last_hidden_state

    def get_placeholder_mask(
        self,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.FloatTensor,
        image_features: torch.FloatTensor | None = None,
        video_features: torch.FloatTensor | None = None,
    ):
        """
        Obtains multimodal placeholder mask from `input_ids` or `inputs_embeds`, and checks that the placeholder token count is
        equal to the length of multimodal features. If the lengths are different, an error is raised.
        """
        if input_ids is None:
            special_image_mask = inputs_embeds == self.get_input_embeddings()(
                torch.full((), self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_image_mask = special_image_mask.all(-1)
            special_video_mask = inputs_embeds == self.get_input_embeddings()(
                torch.full((), self.config.video_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_video_mask = special_video_mask.all(-1)
            special_audio_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.full((), self.config.audio_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            ).all(-1)
        else:
            special_image_mask = input_ids == self.config.image_token_id
            special_video_mask = input_ids == self.config.video_token_id
            special_audio_mask = input_ids == self.config.audio_token_id

        n_image_tokens = special_image_mask.sum()
        special_image_mask = special_image_mask.unsqueeze(-1).to(inputs_embeds.device)
        if image_features is not None:
            torch_compilable_check(
                n_image_tokens * inputs_embeds.shape[-1] == image_features.numel(),
                f"Image features and image tokens do not match, tokens: {n_image_tokens}, features: {image_features.shape[0]}",
            )

        n_video_tokens = special_video_mask.sum()
        special_video_mask = special_video_mask.unsqueeze(-1).to(inputs_embeds.device)
        if video_features is not None:
            torch_compilable_check(
                n_video_tokens * inputs_embeds.shape[-1] == video_features.numel(),
                f"Video features and video tokens do not match, tokens: {n_video_tokens}, features: {video_features.shape[0]}",
            )

        special_audio_mask = special_audio_mask.unsqueeze(-1).to(inputs_embeds.device)
        return special_image_mask, special_video_mask, special_audio_mask

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def compute_3d_position_ids(
        self,
        input_ids: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
        video_grid_thw: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        cache: Cache | None,
        use_audio_in_video: bool | None = None,
        audio_feature_lengths: torch.LongTensor | None = None,
        video_second_per_grid: torch.LongTensor | None = None,
    ) -> torch.Tensor | None:
        past_key_values_length = 0 if cache is None else cache.get_seq_length()
        can_compute_mrope = input_ids is not None and attention_mask is not None

        if can_compute_mrope and (self.rope_deltas is None or past_key_values_length == 0):
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw,
                video_grid_thw,
                attention_mask,
                use_audio_in_video or False,
                audio_feature_lengths,
                video_second_per_grid,
            )
            self.rope_deltas = rope_deltas
        # Reuse the cached rope-deltas while decoding, or when only `inputs_embeds` is given. Recomputing above
        # instead avoids stale deltas (e.g. a training forward right after generation).
        elif self.rope_deltas is not None and (past_key_values_length > 0 or input_ids is None):
            batch_size, seq_length = inputs_embeds.shape[:2]
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids = position_ids.masked_fill(attention_mask == 0, 0)
                position_ids = position_ids.view(1, batch_size, -1).repeat(3, 1, 1).to(inputs_embeds.device)
            else:
                position_ids = torch.arange(past_key_values_length, past_key_values_length + seq_length)
                position_ids = position_ids.view(1, 1, -1).expand(3, batch_size, -1).to(inputs_embeds.device)
            delta = self.rope_deltas.repeat_interleave(batch_size // self.rope_deltas.shape[0], dim=0)
            position_ids = position_ids + delta.to(device=position_ids.device)
        else:
            # Can't build correct 3D positions. Let the model infer it
            position_ids = None
        return position_ids

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        input_features: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        # --- Patch.1 ---
        # feature_attention_mask removed: VeOmni's collator already produces flat
        # audio_feature_lengths so this signature drops the redundant mask.
        # --- Patch.1 ---
        audio_feature_lengths: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        cache=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        # --- Patch.1 ---
        # use_audio_in_video removed: handled per-video in get_rope_index via
        # the audio_seqlens[audio_idx] == 0 convention.
        # --- Patch.1 ---
        cache_position: Optional[torch.LongTensor] = None,
        video_second_per_grid: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Qwen2_5OmniThinkerCausalLMOutputWithLogProbs:
        r"""
        cache_position (`torch.LongTensor`, *optional*):
            Indices describing the positions of the input sequence tokens in the cache.
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        audio_feature_lengths (`torch.LongTensor` of shape `(num_audios)`, *optional*):
            The length of feature shape of each audio in LLM.
        rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
            The rope index difference between sequence length and multimodal rope.
        video_second_per_grid (`torch.LongTensor` of shape `(num_videos)`, *optional*):
            Number of seconds per grid for each video, used for temporal feature mapping.
        """
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        # --- Patch.1 ---
        assert "image_mask" in kwargs, "image_mask should have already been computed in process_sample"
        assert "video_mask" in kwargs, "video_mask should have already been computed in process_sample"
        assert "audio_mask" in kwargs, "audio_mask should have already been computed in process_sample"
        image_mask = kwargs.pop("image_mask")
        video_mask = kwargs.pop("video_mask")
        audio_mask = kwargs.pop("audio_mask")
        # --- Patch.1 ---

        # --- Patch.7 ---
        # Bundle the per-modality ViT metadata from `multimodal_metadata`
        # (collator-precomputed; see .agents/knowledge/multimodal_metadata.md)
        # into one `vit_metadata` sub-dict per `get_*_features` call. The patched
        # window-attention ViT.forward reads grid_thw_list / cu_seqlens /
        # cu_window_seqlens / window_index from it, with runtime fallback when
        # absent.
        multimodal_metadata = kwargs.pop("multimodal_metadata", None) or {}
        image_vit_kwargs = {
            "vit_metadata": {
                "grid_thw_list": multimodal_metadata.get("image_grid_thw_list"),
                "cu_seqlens": multimodal_metadata.get("vit_image_cu_seqlens"),
                "cu_window_seqlens": multimodal_metadata.get("vit_image_cu_window_seqlens"),
                "window_index": multimodal_metadata.get("vit_image_window_index"),
                "max_seqlen": multimodal_metadata.get("vit_image_max_seqlen"),
                "win_max_seqlen": multimodal_metadata.get("vit_image_win_max_seqlen"),
            }
        }
        video_vit_kwargs = {
            "vit_metadata": {
                "grid_thw_list": multimodal_metadata.get("video_grid_thw_list"),
                "cu_seqlens": multimodal_metadata.get("vit_video_cu_seqlens"),
                "cu_window_seqlens": multimodal_metadata.get("vit_video_cu_window_seqlens"),
                "window_index": multimodal_metadata.get("vit_video_window_index"),
                "max_seqlen": multimodal_metadata.get("vit_video_max_seqlen"),
                "win_max_seqlen": multimodal_metadata.get("vit_video_win_max_seqlen"),
            }
        }
        # --- Patch.7 ---

        # --- Patch.2 ---
        if self.training and get_parallel_state().sp_enabled:
            inputs_embeds = gather_outputs(inputs_embeds, gather_dim=1, group=get_parallel_state().sp_group)
        # --- Patch.2 ---

        # --- Patch.6 ---
        if input_features is not None:
            valid_mask = audio_feature_lengths != 0
            audio_feature_lengths = audio_feature_lengths[valid_mask]
            if input_features.shape[0] == 0:
                # input_features is (0, dim) when no audio in all videos; skip the
                # audio tower entirely.
                input_features = None
        # --- Patch.6 ---

        if input_features is not None:
            audio_features = self.get_audio_features(
                input_features,
                audio_feature_lengths=audio_feature_lengths,
            )
            audio_features = audio_features.to(inputs_embeds.device, inputs_embeds.dtype)
            # --- Patch.2 ---
            if self.training and get_parallel_state().sp_enabled:
                audio_features = gather_outputs(audio_features, gather_dim=0, group=get_parallel_state().sp_group)
            # --- Patch.2 ---
            audio_features = audio_features[: audio_mask.sum()]
            audio_mask = audio_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            inputs_embeds = inputs_embeds.masked_scatter(audio_mask, audio_features)
        elif get_parallel_state().fsdp_enabled:
            # --- Patch.3 ---
            fake_audio = self.model.audio_tower.dummy_forward().last_hidden_state.mean() * 0.0
            fake_audio = fake_audio.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds + fake_audio
            # --- Patch.3 ---

        if pixel_values is not None:
            image_embeds = self.get_image_features(
                pixel_values, image_grid_thw, return_dict=True, **image_vit_kwargs
            ).pooler_output
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            # --- Patch.2 ---
            if self.training and get_parallel_state().sp_enabled:
                image_embeds = gather_outputs(image_embeds, gather_dim=0, group=get_parallel_state().sp_group)
            # --- Patch.2 ---
            # `masked_scatter` consumes exactly `image_mask.sum()` leading rows of
            # `image_embeds`; image-placeholder positions are in vision-token order
            # and the collator pads the vision sequence only at the end, so padded
            # rows are trailing and unused. No `[:n]` slice — drops a host sync.
            image_mask = image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
        elif get_parallel_state().fsdp_enabled:
            # --- Patch.3 ---
            fake_embeds = self.model.visual.dummy_forward().pooler_output.mean() * 0.0
            fake_embeds = fake_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds + fake_embeds
            # --- Patch.3 ---

        if pixel_values_videos is not None:
            video_embeds = self.get_video_features(
                pixel_values_videos, video_grid_thw, return_dict=True, **video_vit_kwargs
            ).pooler_output
            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            # --- Patch.2 ---
            if self.training and get_parallel_state().sp_enabled:
                video_embeds = gather_outputs(video_embeds, gather_dim=0, group=get_parallel_state().sp_group)
            # --- Patch.2 ---
            # As with the image branch: masked_scatter uses exactly
            # `video_mask.sum()` leading rows — no `[:n]` slice, no host sync.
            video_mask = video_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
        elif get_parallel_state().fsdp_enabled:
            # --- Patch.3 ---
            fake_embeds = self.model.visual.dummy_forward().pooler_output.mean() * 0.0
            fake_embeds = fake_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds + fake_embeds
            # --- Patch.3 ---

        # --- Patch.2 ---
        if self.training and get_parallel_state().sp_enabled:
            inputs_embeds = slice_input_tensor(inputs_embeds, dim=1, group=get_parallel_state().sp_group)
        # --- Patch.2 ---

        if attention_mask is not None and position_ids is None:
            past_length = cache.get_seq_length() if cache is not None else 0
            if (past_length == 0 and (cache_position is None or cache_position[0] == 0)) or self.rope_deltas is None:
                delta0 = (1 - attention_mask).sum(dim=-1).unsqueeze(1)
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids=input_ids,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    attention_mask=attention_mask,
                    audio_seqlens=audio_feature_lengths,
                    second_per_grids=video_second_per_grid,
                )
                rope_deltas = rope_deltas - delta0
                self.rope_deltas = rope_deltas
            else:
                batch_size, seq_length = input_ids.shape
                offset = cache_position[0] if cache_position is not None else past_length
                delta = offset + self.rope_deltas
                position_ids = torch.arange(seq_length, device=input_ids.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        elif position_ids is not None:
            # --- Patch.4 ---
            if position_ids.ndim == 3 and position_ids.shape[1] == 3:
                position_ids = position_ids.transpose(0, 1).contiguous()
            # --- Patch.4 ---

        outputs = self.model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = outputs[0]

        # --- Patch.5 ---
        loss = None
        logits = None
        fused_linear_aux = None
        if labels is not None:
            loss, logits, fused_linear_aux = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.get_text_config().vocab_size,
                hidden_states=hidden_states,
                weights=self.lm_head.weight,
                ignore_index=IGNORE_INDEX,
                **kwargs,
            )
        else:
            logits = self.lm_head(hidden_states)
        # --- Patch.5 ---

        # --- Patch.7 ---
        return Qwen2_5OmniThinkerCausalLMOutputWithLogProbs(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
            fused_linear_aux=fused_linear_aux,
        )
        # --- Patch.7 ---

    def _expand_inputs_for_generation(
        self,
        expand_size: int = 1,
        is_encoder_decoder: bool = False,
        input_ids: torch.LongTensor | None = None,
        **model_kwargs,
    ) -> tuple[torch.LongTensor, dict[str, Any]]:
        # Overwritten -- position ids are packed as `[4, batch_size, seq_len]`, so the batch dim is not `0`
        position_ids = model_kwargs.pop("position_ids", None)
        input_ids, model_kwargs = super()._expand_inputs_for_generation(
            expand_size=expand_size,
            is_encoder_decoder=is_encoder_decoder,
            input_ids=input_ids,
            **model_kwargs,
        )
        if position_ids is not None:
            batch_dim = 1 if position_ids.ndim == 3 else 0
            model_kwargs["position_ids"] = position_ids.repeat_interleave(expand_size, dim=batch_dim)
        return input_ids, model_kwargs

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        # Overwritten -- requires 3D position ids

        text_positions = super()._prepare_position_ids_for_generation(inputs_tensor, model_kwargs)

        # Early exit in case we are continuing generation from past kv
        past_length = 0
        if (cache := model_kwargs.get("cache")) is not None:
            past_length = cache.get_seq_length()
        if past_length != 0 and self.rope_deltas is not None:
            position_ids = text_positions[None, ...] + self.rope_deltas
            return position_ids

        # Otherwise compute 3d position ids for audio/vision tokens and concat with text position ids
        if "input_ids" in model_kwargs and model_kwargs["input_ids"].shape[1] > 0:
            inputs_tensor = model_kwargs["input_ids"]

        is_input_ids = len(inputs_tensor.shape) == 2 and inputs_tensor.dtype in [torch.int, torch.long]
        attention_mask = model_kwargs.get("attention_mask")
        if is_input_ids and attention_mask is not None:
            audio_feature_lengths = model_kwargs.get("audio_feature_lengths")
            if (feature_attention_mask := model_kwargs.get("feature_attention_mask")) is not None:
                audio_feature_lengths = feature_attention_mask.sum(dim=-1)
            vision_positions, rope_deltas = self.get_rope_index(
                inputs_tensor,
                image_grid_thw=model_kwargs.get("image_grid_thw"),
                video_grid_thw=model_kwargs.get("video_grid_thw"),
                attention_mask=attention_mask,
                use_audio_in_video=model_kwargs.get("use_audio_in_video") or False,
                audio_seqlens=audio_feature_lengths,
                second_per_grids=model_kwargs.get("video_second_per_grid"),
            )
            self.rope_deltas = rope_deltas
        else:
            vision_positions = text_positions.unsqueeze(0).expand(3, -1, -1)
            self.rope_deltas = torch.zeros(inputs_tensor.shape[0], 1, dtype=torch.long, device=inputs_tensor.device)

        # Concatenate "text + vision" positions into [4, bs, seq-len]
        text_positions = text_positions[None, ...]
        position_ids = torch.cat([text_positions, vision_positions], dim=0)

        return position_ids

    # ================================================================
    # Patch: Qwen2_5OmniThinkerForConditionalGeneration.get_position_id_func (NEW)
    # Returns a per-sample closure that converts VeOmni's multimodal tokens
    # (IMAGE_INPUT_INDEX / VIDEO_INPUT_INDEX / AUDIO_INPUT_INDEX) into 3D
    # position_ids at data-preprocessing time. SimpleNamespace + unbound
    # methods avoid pickling the full model across dataloader workers.
    # get_llm_pos_ids_for_vision / get_chunked_index live on the
    # Qwen2_5OmniPreTrainedModelForConditionalGeneration parent, so we walk
    # the MRO via `type(self)` (which resolves to the Thinker class).
    # ================================================================
    def get_position_id_func(self):
        fake_config = copy.copy(self.config)
        fake_config.image_token_id = IMAGE_INPUT_INDEX
        fake_config.video_token_id = VIDEO_INPUT_INDEX
        fake_config.audio_token_id = AUDIO_INPUT_INDEX
        fake_model = SimpleNamespace(
            config=fake_config,
            spatial_merge_size=self.spatial_merge_size,
            get_llm_pos_ids_for_vision=partial(type(self).get_llm_pos_ids_for_vision, None),
            get_chunked_index=partial(type(self).get_chunked_index, None),
        )
        return partial(
            get_position_id,
            type(self).get_rope_index,
            fake_model,
        )

    # ================================================================
    # Patch: Qwen2_5OmniThinkerForConditionalGeneration.get_metadata_collate_func
    # (NEW) Expose the window-attention ViT metadata derivation (cu_seqlens /
    # cu_window_seqlens / window_index) to VeOmni's collator as a picklable
    # callable. The collator invokes it after SP padding; deriving the metadata
    # CPU-side off the GPU critical path eliminates the host-device syncs the
    # ViT.forward would otherwise pay (grid_thw.tolist(), cu_window tolist()).
    # `partial` binds the vision-config dims, so the returned callable takes only
    # (batch, sp_pad). See .agents/knowledge/multimodal_metadata.md.
    # ================================================================
    def get_metadata_collate_func(self):
        vc = self.config.vision_config
        # collate_multimodal_metadata is a module-level helper (via add_helper);
        # partial over plain-int config dims keeps the callable picklable for the
        # multiprocessing DataLoader workers.
        return partial(
            collate_multimodal_metadata,
            window_size=vc.window_size,
            spatial_merge_size=vc.spatial_merge_size,
            patch_size=vc.patch_size,
        )


def deinterleave_head_dim(x: torch.Tensor) -> torch.Tensor:
    """Reorder the head dim from interleaved RoPE layout `(x0, x1, x2, x3, ...)` to the standard half-split layout
    `(x0, x2, ..., x1, x3, ...)` so the kernelized `apply_rotary_pos_emb` can be used.
    """
    return torch.cat((x[..., 0::2], x[..., 1::2]), dim=-1)


class Qwen2_5OmniSnakeBeta(nn.Module):
    """
    A modified Snake function which uses separate parameters for the magnitude of the periodic components
    Shape:
        - Input: (B, C, T)
        - Output: (B, C, T), same shape as the input
    Parameters:
        - alpha - trainable parameter that controls frequency
        - beta - trainable parameter that controls magnitude
    References:
        - This activation function is a modified version based on this paper by Liu Ziyin, Tilman Hartwig, Masahito Ueda:
        https://huggingface.co/papers/2006.08195
    """

    def __init__(self, in_features, alpha=1.0):
        super().__init__()
        self.in_features = in_features

        # initialize alpha
        self.alpha = Parameter(torch.zeros(in_features) * alpha)
        self.beta = Parameter(torch.zeros(in_features) * alpha)

        self.no_div_by_zero = 0.000000001

    def forward(self, hidden_states):
        """
        Forward pass of the function.
        Applies the function to the input elementwise.
        SnakeBeta ∶= x + 1/b * sin^2 (xa)
        """
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)  # line up with x to [B, C, T]
        beta = self.beta.unsqueeze(0).unsqueeze(-1)
        alpha = torch.exp(alpha)
        beta = torch.exp(beta)
        hidden_states = hidden_states + (1.0 / (beta + self.no_div_by_zero)) * torch.pow(
            torch.sin(hidden_states * alpha), 2
        )

        return hidden_states


class Qwen2_5OmniUpSample1d(nn.Module):
    def __init__(self, ratio=2, kernel_size=None):
        super().__init__()
        self.ratio = ratio
        self.kernel_size = int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        self.stride = ratio
        self.pad = self.kernel_size // ratio - 1
        self.pad_left = self.pad * self.stride + (self.kernel_size - self.stride) // 2
        self.pad_right = self.pad * self.stride + (self.kernel_size - self.stride + 1) // 2

        filter = kaiser_sinc_filter1d(cutoff=0.5 / ratio, half_width=0.6 / ratio, kernel_size=self.kernel_size)
        self.filter = nn.Buffer(filter, persistent=False)

    def forward(self, hidden_states):
        channels = hidden_states.shape[1]

        hidden_states = F.pad(hidden_states, (self.pad, self.pad), mode="replicate")
        hidden_states = self.ratio * F.conv_transpose1d(
            hidden_states, self.filter.expand(channels, -1, -1), stride=self.stride, groups=channels
        )
        hidden_states = hidden_states[..., self.pad_left : -self.pad_right]

        return hidden_states


class Qwen2_5OmniDownSample1d(nn.Module):
    def __init__(self, ratio=2, kernel_size=None):
        super().__init__()
        cutoff = 0.5 / ratio
        half_width = 0.6 / ratio
        self.cutoff = cutoff
        self.half_width = half_width
        self.kernel_size = kernel_size

        if cutoff < 0.0:
            raise ValueError("Minimum cutoff must be larger than zero.")
        if cutoff > 0.5:
            raise ValueError("A cutoff above 0.5 does not make sense.")

        self.even = kernel_size % 2 == 0
        self.pad_left = kernel_size // 2 - int(self.even)
        self.pad_right = kernel_size // 2
        self.stride = ratio
        filter = kaiser_sinc_filter1d(cutoff, half_width, kernel_size)
        self.filter = nn.Buffer(filter, persistent=False)

    def forward(self, hidden_states):
        channels = hidden_states.shape[1]
        hidden_states = F.pad(hidden_states, (self.pad_left, self.pad_right), mode="replicate")
        out = F.conv1d(hidden_states, self.filter.expand(channels, -1, -1), stride=self.stride, groups=channels)
        return out


class Qwen2_5OmniAntiAliasedActivation1d(nn.Module):
    def __init__(
        self,
        activation,
        up_ratio: int = 2,
        down_ratio: int = 2,
        up_kernel_size: int = 12,
        down_kernel_size: int = 12,
    ):
        super().__init__()
        if not callable(activation):
            raise TypeError("Activation function must be callable")
        self.act = activation
        self.upsample = Qwen2_5OmniUpSample1d(up_ratio, up_kernel_size)
        self.downsample = Qwen2_5OmniDownSample1d(down_ratio, down_kernel_size)

    def forward(self, hidden_states):
        hidden_states = self.upsample(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.downsample(hidden_states)

        return hidden_states


class Qwen2_5OmniAMPBlock(torch.nn.Module):
    def __init__(
        self,
        channels,
        kernel_size=3,
        dilation=(1, 3, 5),
    ):
        super().__init__()

        self.convs1 = nn.ModuleList(
            [
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=dilation[0],
                    padding=self._get_padding(kernel_size, dilation[0]),
                ),
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=dilation[1],
                    padding=self._get_padding(kernel_size, dilation[1]),
                ),
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=dilation[2],
                    padding=self._get_padding(kernel_size, dilation[2]),
                ),
            ]
        )

        self.convs2 = nn.ModuleList(
            [
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=1,
                    padding=self._get_padding(kernel_size, 1),
                ),
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=1,
                    padding=self._get_padding(kernel_size, 1),
                ),
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=1,
                    padding=self._get_padding(kernel_size, 1),
                ),
            ]
        )

        self.num_layers = len(self.convs1) + len(self.convs2)  # total number of conv layers

        self.activations = nn.ModuleList(
            [
                Qwen2_5OmniAntiAliasedActivation1d(activation=Qwen2_5OmniSnakeBeta(channels))
                for _ in range(self.num_layers)
            ]
        )

    def _get_padding(self, kernel_size, dilation=1):
        return int((kernel_size * dilation - dilation) / 2)

    def forward(self, hidden_states):
        acts1, acts2 = self.activations[::2], self.activations[1::2]
        for conv1, conv2, act1, act2 in zip(self.convs1, self.convs2, acts1, acts2):
            residual = hidden_states
            hidden_states = act1(hidden_states)
            hidden_states = conv1(hidden_states)
            hidden_states = act2(hidden_states)
            hidden_states = conv2(hidden_states)
            hidden_states = residual + hidden_states

        return hidden_states


# Alias for BC
class Activation1d(Qwen2_5OmniAntiAliasedActivation1d):
    """Deprecated alias for `Qwen2_5OmniAntiAliasedActivation1d`; will be removed in a future release."""

    def __init__(self, *args, **kwargs):
        logger.warning_once("`Activation1d` is deprecated; please use `Qwen2_5OmniAntiAliasedActivation1d` instead.")
        super().__init__(*args, **kwargs)


# ======================================================================
# [MODIFIED CLASS] Qwen2_5OmniForConditionalGeneration
# Methods patched: __init__, enable_talker, generate, forward, get_position_id_func, get_extra_collate_infos, get_metadata_collate_func
# ======================================================================


############################
#    Start Qwen2.5Omni     #
############################


@auto_docstring(
    custom_intro="""
    The full Qwen2.5Omni model, a multimodal model composed of 3 sub-models:
    - [`Qwen2_5OmniThinkerForConditionalGeneration`]:
    a causal auto-regressive transformer takes text, audio, image, video as input and predict text tokens.
    - [`Qwen2_5OmniTalkerForConditionalGeneration`]:
    a causal auto-regressive transformer takes thinker hidden states and response as input and predict speech tokens.
    - [`Qwen2_5OmniToken2WavModel`]:
    a DiT model take speech tokens as input and predict mel spectrogram and a BigVGAN vocoder take mel spectrogram as input and predict waveform.
    """
)
class Qwen2_5OmniForConditionalGeneration(Qwen2_5OmniPreTrainedModel, GenerationMixin):
    config: Qwen2_5OmniConfig
    output_modalities = ("audio", "text")
    _no_split_modules = [
        "Qwen2_5OmniTalkerForConditionalGeneration",
        "Qwen2_5OmniToken2WavModel",
    ]
    # transformers 5.23.0 inserted `*ThinkerModel` between the thinker and its
    # towers/backbone. A pre-5.23 checkpoint uses `thinker.audio_tower.*`,
    # `thinker.visual.*` and `thinker.model.layers.*`; the model now expects the
    # `model.`-rooted forms. Mapping lives on this outer class because that is what
    # `build_foundation_model()` instantiates and what `load_model_weights()`
    # receives, with `thinker.`-prefixed keys.
    _checkpoint_conversion_mapping = {
        r"^thinker\.audio_tower\.": "thinker.model.audio_tower.",
        r"^thinker\.visual\.": "thinker.model.visual.",
        r"^thinker\.model\.(?!language_model\.|audio_tower\.|visual\.)": "thinker.model.language_model.",
    }

    # ================================================================
    # Patch: Qwen2_5OmniForConditionalGeneration.__init__
    # 1. [Talker] Force `has_talker=False` — VeOmni's training path only forwards
    #    through `thinker` (see the patched `forward` below), so constructing
    #    the talker and token2wav would only add unused parameters and drag
    #    talker / token2wav layers into the FSDP `_no_split_modules`
    #    aggregation (HF recursively merges children's `_no_split_modules` at
    #    `post_init`, see transformers `modeling_utils.PreTrainedModel.post_init`).
    #    Unused talker / token2wav layers FSDP-wrapped but never forwarded cause
    #    a rank-desync hang during asymmetric-modality forward.
    # 2. [FSDP] After `post_init`, replace the aggregated `_no_split_modules`
    #    with the exact VeOmni target set. The upstream top-level
    #    `_no_split_modules = ["Qwen2_5OmniTalkerForConditionalGeneration",
    #    "Qwen2_5OmniToken2WavModel"]` is now empty after Step 1; we replace it
    #    with the three real training-targets so FSDP keeps decoder / vision /
    #    audio layers as the unsplittable boundaries.
    # 3. [State-dict] Drop talker / token2wav keys on state-dict load.
    # ================================================================
    def __init__(self, config):
        super().__init__(config)
        self.thinker = Qwen2_5OmniThinkerForConditionalGeneration(config.thinker_config)
        # --- Patch.1 ---
        self.has_talker = False
        # --- Patch.1 ---
        self.speaker_map = {}
        self.post_init()
        # --- Patch.2 ---
        self._no_split_modules = [
            "Qwen2_5OmniDecoderLayer",
            "Qwen2_5OmniVisionBlock",
            "Qwen2_5OmniAudioEncoderLayer",
        ]
        # --- Patch.2 ---

        # --- Patch.3 ---
        # Training builds the model with ``has_talker=False`` and excludes
        # ``Qwen2_5OmniTalker*`` / ``Qwen2_5OmniToken2Wav*`` classes from the
        # generated module entirely. Full pretrained checkpoints and HF-backend
        # state_dicts still carry ``talker.*`` / ``token2wav.*`` keys, and the
        # default strict load_state_dict raises on them. Strip those keys at the
        # top-level prefix before the strict check fires — the rest of the
        # state_dict (thinker.*) loads unchanged.
        def _drop_talker_and_token2wav_keys(
            module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        ):
            if prefix:  # only filter at the top-level module
                return
            for k in list(state_dict.keys()):
                if k.startswith("talker.") or k.startswith("token2wav."):
                    del state_dict[k]

        self.register_load_state_dict_pre_hook(_drop_talker_and_token2wav_keys)
        # --- Patch.3 ---

    # ================================================================
    # Patch: Qwen2_5OmniForConditionalGeneration.enable_talker
    # The talker + token2wav classes are excluded from the generated file
    # (training never instantiates them), so the upstream body
    # ``self.talker = Qwen2_5OmniTalkerForConditionalGeneration(...)`` would
    # fail at import-time static analysis and at call time. Replace with an
    # explicit NotImplementedError so the reason is clear if anything reaches
    # here.
    # ================================================================
    def enable_talker(self):
        raise NotImplementedError(
            "talker / token2wav are not available in the VeOmni training modeling. "
            "Use the upstream transformers implementation for TTS generation."
        )

    def load_speakers(self, path):
        check_torch_load_is_safe()
        for key, value in torch.load(path, weights_only=True).items():
            self.speaker_map[key] = value
        logger.info(f"Speaker {list(self.speaker_map.keys())} loaded")

    def disable_talker(self):
        if hasattr(self, "talker"):
            del self.talker
        if hasattr(self, "token2wav"):
            del self.token2wav
        self.has_talker = False

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        *model_args,
        config=None,
        cache_dir=None,
        ignore_mismatched_sizes=False,
        force_download=False,
        local_files_only=False,
        token=None,
        revision="main",
        use_safetensors=None,
        weights_only=True,
        **kwargs,
    ):
        model = super().from_pretrained(
            pretrained_model_name_or_path,
            *model_args,
            config=config,
            cache_dir=cache_dir,
            ignore_mismatched_sizes=ignore_mismatched_sizes,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
            revision=revision,
            use_safetensors=use_safetensors,
            weights_only=weights_only,
            **kwargs,
        )
        spk_path = cached_file(
            pretrained_model_name_or_path,
            "spk_dict.pt",
            subfolder=kwargs.pop("subfolder", None),
            cache_dir=kwargs.pop("cache_dir", None),
            force_download=kwargs.pop("force_download", False),
            proxies=kwargs.pop("proxies", None),
            local_files_only=kwargs.pop("local_files_only", False),
            token=token,
            revision=kwargs.pop("revision", None),
        )
        if spk_path is None:
            raise ValueError(f"""{pretrained_model_name_or_path}/{spk_path} not exists""")
        model.load_speakers(spk_path)

        return model

    # ================================================================
    # Patch: Qwen2_5OmniForConditionalGeneration.generate
    # Upstream's body unconditionally instantiates the talker / token2wav and
    # walks `self.speaker_map`, both of which are absent in the VeOmni training
    # build (has_talker=False, no enable_talker call). It also carries a
    # mutable default arg `talker_eos_token_id: list[int] = [8292, 8294]` that
    # trips B006 once the body is regenerated in our generated file. Replace
    # with an explicit NotImplementedError so anyone calling generate from the
    # training entry-point sees a clear message (and to silence B006).
    # ================================================================
    @torch.no_grad()
    @deprecate_kwarg("return_audio", version="v5", new_name="generation_mode")
    # TODO: raushan, defaults should be saved in generation config
    def generate(self, *args, **kwargs):
        raise NotImplementedError(
            "Qwen2_5OmniForConditionalGeneration.generate is disabled in the VeOmni training modeling "
            "(talker / token2wav are excluded). Use the upstream transformers implementation for TTS generation."
        )

    # ================================================================
    # Patch: Qwen2_5OmniForConditionalGeneration.forward (NEW)
    # Simplified training path: only forward through thinker; talker +
    # token2wav are skipped (only used in the TTS generate path).
    # ================================================================
    def forward(
        self,
        **kwargs,
    ) -> tuple | Qwen2_5OmniThinkerCausalLMOutputWithLogProbs:
        return self.thinker(**kwargs)

    # ================================================================
    # Patch: Qwen2_5OmniForConditionalGeneration.get_position_id_func (NEW)
    # Delegate to the thinker's closure; the data pipeline calls the top-level
    # model's get_position_id_func.
    # ================================================================
    def get_position_id_func(self):
        return self.thinker.get_position_id_func()

    # ================================================================
    # Patch: Qwen2_5OmniForConditionalGeneration.get_extra_collate_infos (NEW)
    # Declare the omni-specific collate rules (audio feature tensors) so the
    # trainer doesn't hardcode them by model_type — the model owns its own
    # modality-specific collate topology. Tuples are
    # (pack_dim, sp_slice, sp_pad_value, sp_pad_scale); MainCollator coerces them.
    # ================================================================
    def get_extra_collate_infos(self):
        return {
            "audio_feature_lengths": (0, False, None, None),
            "input_features": (0, True, 0, 1),
            "audio_mask": (-1, False, 0, 1),
        }

    # ================================================================
    # Patch: Qwen2_5OmniForConditionalGeneration.get_metadata_collate_func (NEW)
    # Delegate to the thinker's closure; the data pipeline calls the top-level
    # model's get_metadata_collate_func (mirrors get_position_id_func).
    # ================================================================
    def get_metadata_collate_func(self):
        return self.thinker.get_metadata_collate_func()


__all__ = [
    "Qwen2_5OmniForConditionalGeneration",
    "Qwen2_5OmniThinkerTextModel",
    "Qwen2_5OmniThinkerForConditionalGeneration",
    "Qwen2_5OmniPreTrainedModel",
    "Qwen2_5OmniPreTrainedModelForConditionalGeneration",
]
