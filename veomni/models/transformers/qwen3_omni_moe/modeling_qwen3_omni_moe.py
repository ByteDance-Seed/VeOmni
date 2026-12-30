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
# Upstream-Module: transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe
# Base-Transformers-Version: 5.27.0

import copy
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import Parameter
from torch.nn import functional as F
from transformers import initialization as init
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPooling,
    MoeModelOutputWithPast,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderConfig,
    Qwen3OmniMoeConfig,
    Qwen3OmniMoeTextConfig,
    Qwen3OmniMoeThinkerConfig,
    Qwen3OmniMoeVisionEncoderConfig,
)
from transformers.processing_utils import Unpack
from transformers.utils import auto_docstring, can_return_tuple, logging, torch_compilable_check
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import (
    TransformersKwargs,
    accepts_precomputed_kwargs,
    maybe_autocast,
    merge_with_config_defaults,
)
from transformers.utils.output_capturing import OutputRecorder, capture_outputs
from transformers.vision_utils import (
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

from veomni.distributed.parallel_state import get_parallel_state
from veomni.distributed.sequence_parallel import gather_outputs, slice_input_tensor, sp_pad_and_slice, unpad_tensor
from veomni.distributed.sequence_parallel.ulysses import _Gather
from veomni.models.loss_utils import ForCausalLMLoss, load_balancing_loss

# Additional imports for patches
from veomni.models.modeling_base import VeOmniPreTrainedModel as PreTrainedModel
from veomni.models.utils.mask_utils import create_causal_mask
from veomni.ops import VeomniOp
from veomni.utils.constants import AUDIO_INPUT_INDEX, IGNORE_INDEX, IMAGE_INPUT_INDEX, VIDEO_INPUT_INDEX
from veomni.utils.model_outputs import Qwen3OmniMoeThinkerCausalLMOutputWithLogProbs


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


def collate_multimodal_metadata(batch, sp_pad):
    """Derive ``multimodal_metadata`` for the Qwen3-Omni-MoE ViT.

    Module-level so ``get_metadata_collate_func`` can hand it to VeOmni's
    collator as a picklable callable (mirrors ``get_position_id``). Runs
    purely on CPU inside the collator after SP padding — every value it
    produces (CPU int tensors / Python ints / lists) is consumed by the ViT
    forward without a host-device sync.

    ``batch`` is the packed (+ SP-padded) batch dict; ``sp_pad`` maps
    ``pixel_values`` / ``pixel_values_videos`` to the number of patch rows
    the SP collator appended. Mutates ``batch`` in place, writing
    ``batch["multimodal_metadata"]``. Audio metadata is not covered here
    (audio uses feature lengths, not a grid_thw); see the design doc.
    """
    md = {}
    # ViT varlen-attention metadata, derived from the HF processor's
    # ``*_grid_thw`` CPU LongTensor (packed across the batch by the collator
    # via DataCollateInfo pack_dim=0). ``.tolist()`` here is a pure-CPU op —
    # the collator runs in dataloader workers, no host-device sync.
    # Temporal unroll: each (t, h, w) expands to ``t`` cu steps of ``h * w``.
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
        md[f"{modality}_grid_thw_list"] = grid_list
        cu = [0]
        max_hw = 0
        for t, h, w in grid_list:
            hw = h * w
            max_hw = max(max_hw, hw)
            for _ in range(t):
                cu.append(cu[-1] + hw)
        # SP-pad tail: the collator zero-pads pixel_values to SP-divisible;
        # those patches become one synthetic "image" so varlen attention
        # treats them as an independent sequence. Discarded after the slice.
        pad = sp_pad.get(pad_key, 0)
        if pad > 0:
            cu.append(cu[-1] + pad)
            max_hw = max(max_hw, pad)
        # device='cpu': runs in CPU dataloader workers — pin to CPU so a
        # global torch.set_default_device('cuda') can't misallocate it.
        md[f"vit_{modality}_cu_seqlens"] = torch.tensor(cu, dtype=torch.int32, device="cpu")
        md[f"vit_{modality}_max_seqlen"] = max_hw

    if md:
        batch["multimodal_metadata"] = md


logger = logging.get_logger(__name__)


@auto_docstring
@dataclass
class BaseModelOutputWithDeepstackFeatures(BaseModelOutputWithPooling):
    r"""
    deepstack_features (`List[torch.FloatTensor]`, *optional*):
        List of hidden-states (feature maps) from deepstack layers.
    """

    deepstack_features: list[torch.FloatTensor] | None = None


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


# ======================================================================
# [MODIFIED CLASS] Qwen3OmniMoePreTrainedModel
# Methods patched: _init_weights
# ======================================================================


@auto_docstring
class Qwen3OmniMoePreTrainedModel(PreTrainedModel):
    config: Qwen3OmniMoeConfig
    base_model_prefix = "model"
    input_modalities = ("image", "video", "audio", "text")
    supports_gradient_checkpointing = True
    _no_split_modules = [
        "Qwen3OmniMoeThinkerTextDecoderLayer",
        "Qwen3OmniMoeAudioEncoderLayer",
        "Qwen3OmniMoeVisionBlock",
        "Qwen3OmniMoeTalkerDecoderLayer",
        "Qwen3OmniMoeTalkerCodePredictorModelForConditionalGeneration",
    ]
    _skip_keys_device_placement = ["cache"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _can_compile_fullgraph = False
    _supports_attention_backend = True

    # ================================================================
    # Patch: Qwen3OmniMoePreTrainedModel._init_weights
    # Upstream branches on `isinstance(module, Qwen3OmniMoeCode2Wav)`; that
    # class is excluded from the generated file (training never instantiates
    # code2wav), so the name lookup fails at runtime during `post_init`. Drop
    # the Code2Wav branch — everything else matches upstream verbatim.
    # ================================================================
    # These names (`init`, `np`, `SinusoidsPositionEmbedding`,
    # `Qwen3OmniMoeThinkerTextExperts`, `Qwen3OmniMoeThinkerTextTopKRouter`,
    # `Qwen3OmniMoeVisionRotaryEmbedding`)
    # are resolved from the generated file's module namespace at import time,
    # not from this patch config — patchgen lifts the function body verbatim
    # into the generated class.
    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        std = self.config.initializer_range
        if isinstance(module, Qwen3OmniMoeThinkerTextExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=std)
            init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, Qwen3OmniMoeThinkerTextTopKRouter):
            init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, SinusoidsPositionEmbedding):
            log_timescale_increment = np.log(module.max_timescale) / (module.channels // 2 - 1)
            inv_timescales = torch.exp(-log_timescale_increment * torch.arange(module.channels // 2).float())
            scaled_time = torch.arange(module.length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
            init.copy_(module.positional_embedding, torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1))
        elif isinstance(module, Qwen3OmniMoeVisionRotaryEmbedding):
            inv_freq = 1.0 / (module.theta ** (torch.arange(0, module.dim, 2, dtype=torch.float) / module.dim))
            init.copy_(module.inv_freq, inv_freq)


def _get_feat_extract_output_lengths(input_lengths, n_window=50):
    """
    Computes the output length of the convolutional layers and the output length of the audio encoder
    """
    chunk_len = n_window * 2
    input_lengths_leave = input_lengths % chunk_len
    feat_lengths = (input_lengths_leave - 1) // 2 + 1
    return ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // chunk_len) * 13


# ======================================================================
# [MODIFIED CLASS] Qwen3OmniMoePreTrainedModelForConditionalGeneration
# Methods patched: get_rope_index
# ======================================================================


class Qwen3OmniMoePreTrainedModelForConditionalGeneration(Qwen3OmniMoePreTrainedModel):
    input_modalities = ("image", "video", "audio", "text")

    def get_llm_pos_ids_for_vision(
        self,
        start_idx: int,
        vision_idx: int,
        spatial_merge_size: int,
        t_index: list[torch.Tensor],
        grid_hs: list[torch.Tensor],
        grid_ws: list[torch.Tensor],
    ):
        llm_pos_ids_list = []
        llm_grid_h = grid_hs[vision_idx] // spatial_merge_size
        llm_grid_w = grid_ws[vision_idx] // spatial_merge_size
        h_index = torch.arange(llm_grid_h).view(1, -1, 1).expand(len(t_index), -1, llm_grid_w).flatten().float()
        w_index = torch.arange(llm_grid_w).view(1, 1, -1).expand(len(t_index), llm_grid_h, -1).flatten().float()
        t_index = torch.Tensor(t_index).view(-1, 1).expand(-1, llm_grid_h * llm_grid_w).flatten().float()
        _llm_pos_ids = torch.stack([t_index, h_index, w_index])
        llm_pos_ids_list.append(_llm_pos_ids + start_idx)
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
    # Patch: Qwen3OmniMoePreTrainedModelForConditionalGeneration.get_rope_index
    # 1. [PosID] support interleaved video-with-audio vs video-without-audio in
    #    one batch. v5 upstream uses a single `use_audio_in_video` boolean flag
    #    applied globally; we use `audio_seqlens[audio_idx] == 0` (inherited from
    #    the Qwen2.5-Omni convention) to decide per-video, consuming the zero
    #    placeholder to keep `audio_idx` aligned.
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

        mrope_position_deltas = []
        if input_ids is not None and (image_grid_thw is not None or video_grid_thw is not None):
            total_input_ids = input_ids
            # --- Patch.2 ---
            if attention_mask is None:
                attention_mask = torch.ones_like(total_input_ids)
            attention_mask = attention_mask == 1
            # --- Patch.2 ---
            position_ids = torch.zeros(
                3,
                input_ids.shape[0],
                input_ids.shape[1],
                dtype=torch.float,
                device=input_ids.device,
            )
            image_idx, video_idx, audio_idx = 0, 0, 0
            for i, input_ids_i in enumerate(total_input_ids):
                # --- Patch.2 ---
                input_ids_i = input_ids_i[attention_mask[i]]
                # --- Patch.2 ---
                image_nums, video_nums, audio_nums = 0, 0, 0
                vision_start_indices = torch.argwhere(input_ids_i == vision_start_token_id).squeeze(1)
                vision_tokens = input_ids_i[vision_start_indices + 1]

                # --- Patch.1 ---
                audio_start_indices = torch.argwhere(input_ids_i == audio_start_token_id).squeeze(1)
                audio_nums = torch.sum(
                    input_ids_i[audio_start_indices - 1] != vision_start_token_id
                )  # audio but not in <video><audio>
                # --- Patch.1 ---

                image_nums = (vision_tokens == image_token_id).sum()
                # --- Patch.1 ---
                video_nums = (vision_tokens == audio_start_token_id).sum() + (vision_tokens == video_token_id).sum()
                # --- Patch.1 ---

                input_tokens = input_ids_i.tolist()
                llm_pos_ids_list: list = []
                st = 0
                remain_images, remain_videos, remain_audios = image_nums, video_nums, audio_nums

                # --- Patch.1 ---
                multimodal_nums = image_nums + video_nums + audio_nums
                # --- Patch.1 ---

                for _ in range(multimodal_nums):
                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    if (image_token_id in input_tokens or video_token_id in input_tokens) and (
                        remain_videos > 0 or remain_images > 0
                    ):
                        ed_vision_start = input_tokens.index(vision_start_token_id, st)
                    else:
                        ed_vision_start = len(input_tokens) + 1
                    if audio_token_id in input_tokens and remain_audios > 0:
                        ed_audio_start = input_tokens.index(audio_start_token_id, st)
                    else:
                        ed_audio_start = len(input_tokens) + 1
                    min_ed = min(ed_vision_start, ed_audio_start)

                    text_len = min_ed - st
                    if text_len != 0:
                        llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)
                        st_idx += text_len
                    # audio-in-video shares bos (vision_start immediately followed by audio_start)
                    if min_ed == ed_vision_start and input_ids_i[ed_vision_start + 1] == audio_start_token_id:
                        bos_len, eos_len = 2, 2
                    else:
                        bos_len, eos_len = 1, 1
                    llm_pos_ids_list.append(torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx)
                    st_idx += bos_len
                    # Audio only
                    if min_ed == ed_audio_start:
                        audio_len = _get_feat_extract_output_lengths(audio_seqlens[audio_idx])
                        llm_pos_ids = torch.arange(audio_len).view(1, -1).expand(3, -1) + st_idx
                        llm_pos_ids_list.append(llm_pos_ids)

                        st += int(text_len + bos_len + audio_len + eos_len)
                        audio_idx += 1
                        remain_audios -= 1

                    # Image only
                    elif min_ed == ed_vision_start and input_ids_i[ed_vision_start + 1] == image_token_id:
                        grid_t = image_grid_thw[image_idx][0]
                        grid_hs = image_grid_thw[:, 1]
                        grid_ws = image_grid_thw[:, 2]
                        t_index = (torch.arange(grid_t) * 1 * position_id_per_seconds).float()
                        llm_pos_ids = self.get_llm_pos_ids_for_vision(
                            st_idx, image_idx, spatial_merge_size, t_index, grid_hs, grid_ws
                        )
                        image_len = image_grid_thw[image_idx].prod() // (spatial_merge_size**2)
                        llm_pos_ids_list.append(llm_pos_ids)

                        st += int(text_len + bos_len + image_len + eos_len)
                        image_idx += 1
                        remain_images -= 1

                    # Video only — audio track determined per-video via audio_seqlens
                    elif min_ed == ed_vision_start:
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
                            assert input_ids_i[ed_vision_start + 1] == video_token_id

                            grid_t = video_grid_thw[video_idx][0]
                            grid_hs = video_grid_thw[:, 1]
                            grid_ws = video_grid_thw[:, 2]
                            t_index = (
                                torch.arange(grid_t)
                                * second_per_grids[video_idx].cpu().float()
                                * position_id_per_seconds
                            ).float()
                            llm_pos_ids = self.get_llm_pos_ids_for_vision(
                                st_idx, video_idx, spatial_merge_size, t_index, grid_hs, grid_ws
                            )
                            video_len = video_grid_thw[video_idx].prod() // (spatial_merge_size**2)
                            llm_pos_ids_list.append(llm_pos_ids)

                            st += int(text_len + bos_len + video_len + eos_len)
                            video_idx += 1
                            remain_videos -= 1
                        else:
                            assert input_ids_i[ed_vision_start + 1] == audio_start_token_id
                            audio_len = _get_feat_extract_output_lengths(audio_seqlens[audio_idx])
                            audio_llm_pos_ids = torch.arange(audio_len).view(1, -1).expand(3, -1) + st_idx
                            grid_t = video_grid_thw[video_idx][0]
                            grid_hs = video_grid_thw[:, 1]
                            grid_ws = video_grid_thw[:, 2]
                            t_index = (
                                torch.arange(grid_t)
                                * second_per_grids[video_idx].cpu().float()
                                * position_id_per_seconds
                            ).float()
                            video_llm_pos_ids = self.get_llm_pos_ids_for_vision(
                                st_idx, video_idx, spatial_merge_size, t_index, grid_hs, grid_ws
                            )
                            video_data_index, audio_data_index = 0, 0
                            while (
                                video_data_index < video_llm_pos_ids.shape[-1]
                                and audio_data_index < audio_llm_pos_ids.shape[-1]
                            ):
                                if video_llm_pos_ids[0][video_data_index] <= audio_llm_pos_ids[0][audio_data_index]:
                                    llm_pos_ids_list.append(
                                        video_llm_pos_ids[:, video_data_index : video_data_index + 1]
                                    )
                                    video_data_index += 1
                                else:
                                    llm_pos_ids_list.append(
                                        audio_llm_pos_ids[:, audio_data_index : audio_data_index + 1]
                                    )
                                    audio_data_index += 1
                            if video_data_index < video_llm_pos_ids.shape[-1]:
                                llm_pos_ids_list.append(
                                    video_llm_pos_ids[:, video_data_index : video_llm_pos_ids.shape[-1]]
                                )
                            if audio_data_index < audio_llm_pos_ids.shape[-1]:
                                llm_pos_ids_list.append(
                                    audio_llm_pos_ids[:, audio_data_index : audio_llm_pos_ids.shape[-1]]
                                )
                            video_len = video_grid_thw[video_idx].prod() // (spatial_merge_size**2)

                            st += int(text_len + bos_len + audio_len + video_len + eos_len)
                            audio_idx += 1
                            video_idx += 1
                            remain_videos -= 1

                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    llm_pos_ids_list.append(torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx)

                if st < len(input_tokens):
                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    text_len = len(input_tokens) - st
                    llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

                llm_positions = torch.cat([item.float() for item in llm_pos_ids_list], dim=1).reshape(3, -1)

                position_ids[..., i, attention_mask[i] == 1] = llm_positions.to(position_ids.device)
                mrope_position_deltas.append(llm_positions.max() + 1 - len(input_ids_i))
            mrope_position_deltas = torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)

            return position_ids, mrope_position_deltas
        else:
            position_ids = attention_mask.float().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).to(attention_mask.device)
            max_position_ids = position_ids.max(0, keepdim=False)[0].max(-1, keepdim=True)[0]
            mrope_position_deltas = max_position_ids + 1 - torch.sum(attention_mask, dim=-1, keepdim=True)

            return position_ids, mrope_position_deltas


# ======================================================================
# [MODIFIED CLASS] Qwen3OmniMoeAudioAttention
# Methods patched: forward, __init__
# ======================================================================


class Qwen3OmniMoeAudioAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    # [modified __init__] Bind instance-local attention VeomniOp
    def __init__(self, config):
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
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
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


class Qwen3OmniMoeAudioEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen3OmniMoeAudioEncoderConfig):
        super().__init__()
        self.embed_dim = config.d_model
        self.self_attn = Qwen3OmniMoeAudioAttention(config)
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


def get_valid_indices(chunk_lengths: torch.Tensor, n_window: int, kwargs: dict | None = None) -> torch.Tensor:
    """Compute flat indices of valid (non-padding) positions after CNN extraction, or pop `"valid_indices"` from `kwargs` if precomputed.

    Args:
        chunk_lengths: `(num_chunks,)` pre-CNN chunk lengths.
        n_window: half the chunk size (in raw frames).
        kwargs: optional caller kwargs — if it contains `"valid_indices"` it is popped and returned.

    Returns:
        `(total_valid,)` flat indices into the `(num_chunks * max_len_after_cnn)` grid.
    """
    if kwargs is not None and (valid_indices := kwargs.pop("valid_indices", None)) is not None:
        return valid_indices
    feature_lens_after_cnn = _get_feat_extract_output_lengths(chunk_lengths, n_window)
    max_len_after_cnn = feature_lens_after_cnn.max().item()
    mask = torch.arange(max_len_after_cnn, device=chunk_lengths.device) < feature_lens_after_cnn.unsqueeze(1)
    return mask.flatten().nonzero().squeeze(-1)


def get_audio_cu_seqlens(
    chunk_lengths: torch.Tensor,
    feature_lens: torch.Tensor,
    n_window_infer: int,
    n_window: int,
    kwargs: dict | None = None,
) -> torch.Tensor:
    """Compute cumulative sequence lengths for audio attention windowing, or pop `"cu_seqlens"` from `kwargs` if precomputed.

    Splits each sample's post-CNN features into inference windows and returns
    cumulative boundaries for flash-attention-style sequence packing.

    Args:
        chunk_lengths: `(num_chunks,)` pre-CNN chunk lengths.
        feature_lens: `(batch_size,)` per-sample frame counts.
        n_window_infer: inference window size (in raw frames).
        n_window: half the chunk size (in raw frames).
        kwargs: optional caller kwargs — if it contains `"cu_seqlens"` it is popped and returned.

    Returns:
        `(num_windows + 1,)` int32 cumulative sequence boundaries.
    """
    if kwargs is not None and (cu_seqlens := kwargs.pop("cu_seqlens", None)) is not None:
        return cu_seqlens

    aftercnn_lens = _get_feat_extract_output_lengths(feature_lens, n_window)
    feature_lens_after_cnn = _get_feat_extract_output_lengths(chunk_lengths, n_window)
    max_len_after_cnn = feature_lens_after_cnn.max().item()

    n_window_ratio = n_window_infer // (n_window * 2)
    window_aftercnn = max_len_after_cnn * n_window_ratio

    cu_chunk_lens = [0]
    for cnn_len in aftercnn_lens:
        cu_chunk_lens += [window_aftercnn] * (cnn_len // window_aftercnn)
        remainder = cnn_len % window_aftercnn
        if remainder != 0:
            cu_chunk_lens += [remainder]

    return torch.tensor(cu_chunk_lens, device=feature_lens.device).cumsum(-1, dtype=torch.int32)


# ======================================================================
# [MODIFIED CLASS] Qwen3OmniMoeAudioEncoder
# Methods patched: forward, dummy_forward
# ======================================================================


@auto_docstring(
    custom_intro="""
    Transformer encoder consisting of *config.encoder_layers* self attention layers. Each layer is a
    [`Qwen3OmniMoeAudioEncoderLayer`].
    """
)
class Qwen3OmniMoeAudioEncoder(Qwen3OmniMoePreTrainedModel):
    config: Qwen3OmniMoeAudioEncoderConfig
    main_input_name = "input_features"
    input_modalities = "audio"
    _no_split_modules = ["Qwen3OmniMoeAudioEncoderLayer"]
    _supports_sdpa = True
    _can_record_outputs = {
        "hidden_states": Qwen3OmniMoeAudioEncoderLayer,
        "attentions": Qwen3OmniMoeAudioAttention,
    }

    def __init__(self, config: Qwen3OmniMoeAudioEncoderConfig):
        super().__init__(config)
        self.dropout = config.dropout

        embed_dim = config.d_model
        self.num_mel_bins = config.num_mel_bins
        self.max_source_positions = config.max_source_positions
        self.embed_scale = math.sqrt(embed_dim) if config.scale_embedding else 1.0
        self.n_window = config.n_window
        self.positional_embedding = SinusoidsPositionEmbedding(self.max_source_positions, embed_dim)
        self.layers = nn.ModuleList([Qwen3OmniMoeAudioEncoderLayer(config) for _ in range(config.encoder_layers)])
        self.ln_post = nn.LayerNorm(config.d_model)
        self.gradient_checkpointing = False
        self.conv2d1 = nn.Conv2d(1, config.downsample_hidden_size, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(config.downsample_hidden_size, config.downsample_hidden_size, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(config.downsample_hidden_size, config.downsample_hidden_size, 3, 2, padding=1)
        self.conv_out = nn.Linear(
            config.downsample_hidden_size * ((((config.num_mel_bins + 1) // 2 + 1) // 2 + 1) // 2),
            config.d_model,
            bias=False,
        )
        self.proj1 = nn.Linear(config.d_model, config.d_model)
        self.act = ACT2FN[config.activation_function]
        self.proj2 = nn.Linear(config.d_model, config.output_dim)
        self.n_window_infer = self.config.n_window_infer
        self.conv_chunksize = self.config.conv_chunksize
        # Initialize weights and apply final processing
        self.post_init()

    def _freeze_parameters(self):
        for param in self.parameters():
            param.requires_grad = False
        self._requires_grad = False

    def get_input_embeddings(self) -> nn.Module:
        return self.conv2d1

    def set_input_embeddings(self, value):
        self.conv2d1 = value

    # ================================================================
    # Patch: Qwen3OmniMoeAudioEncoder.forward
    # 1. [data] VeOmni ships input_features as (len, num_mel_bins); permute to
    #    (num_mel_bins, len) to match the HF contract.
    # 2. [SP] Gather along time, strip SP-padding so chunking is deterministic.
    # 3. [SP] Slice hidden_states along seq dim before encoder layers; extend
    #    cu_seqlens for the padded tail on the last rank.
    # ================================================================
    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    @auto_docstring
    def forward(
        self,
        input_features,
        feature_lens=None,
        aftercnn_lens=None,
        **kwargs,
    ):
        r"""
        feature_lens (`torch.LongTensor` of shape `(batch_size,)`):
            mel length
        aftercnn_lens (`torch.LongTensor` of shape `(batch_size,)`):
            mel length after cnn
        """
        # The LM-level FlashAttentionKwargs (``cu_seq_lens_q/k``, ``max_length_q/k``)
        # are injected by the data collator for packed-sequence attention and ride
        # through Thinker.forward's ``**kwargs``. They must not reach the audio
        # encoder layers — upstream's ``Qwen3OmniMoeAudioAttention.forward`` passes
        # vision-local ``cu_seq_lens_q=cu_seqlens`` explicitly AND forwards
        # ``**kwargs``, which would otherwise raise ``TypeError: got multiple
        # values for keyword argument 'cu_seq_lens_q'`` (mirrors the strip we do
        # in the qwen3_vl / qwen2_5_vl / qwen3_omni_moe ViT forwards).
        for key in ["cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"]:
            kwargs.pop(key, None)

        # --- Patch.1 ---
        input_features = input_features.permute(1, 0)  # (len, num_mel_bins) -> (num_mel_bins, len)
        # --- Patch.1 ---

        aftercnn_lens = _get_feat_extract_output_lengths(feature_lens)
        chunk_num = torch.ceil(feature_lens / (self.n_window * 2)).long()

        chunk_lengths = torch.full((chunk_num.sum(),), self.n_window * 2, dtype=torch.long, device=feature_lens.device)
        tail_chunk_index = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
        chunk_lengths[tail_chunk_index] = feature_lens % (self.n_window * 2)
        chunk_lengths[chunk_lengths == 0] = self.n_window * 2

        # --- Patch.2 ---
        if get_parallel_state().sp_enabled:
            unpadded_input_len = torch.sum(chunk_lengths)
            input_features = gather_outputs(input_features, gather_dim=1, group=get_parallel_state().sp_group)
            sp_input_padding = input_features.size(1) - unpadded_input_len
            if sp_input_padding > 0:
                input_features = unpad_tensor(input_features, dim=1, padding_size=sp_input_padding)
        # --- Patch.2 ---

        chunk_list = input_features.T.split(chunk_lengths.tolist(), dim=0)
        padded_feature = nn.utils.rnn.pad_sequence(chunk_list, batch_first=True).transpose(1, 2)
        feature_lens_after_cnn = _get_feat_extract_output_lengths(chunk_lengths)
        padded_mask_after_cnn = nn.utils.rnn.pad_sequence(
            [torch.ones(length, dtype=torch.bool, device=padded_feature.device) for length in feature_lens_after_cnn],
            batch_first=True,
        )
        padded_feature = padded_feature.unsqueeze(1)
        padded_embeds = []
        for chunk in padded_feature.split(self.conv_chunksize, dim=0):
            padded_embed = F.gelu(self.conv2d1(chunk))
            padded_embed = F.gelu(self.conv2d2(padded_embed))
            padded_embed = F.gelu(self.conv2d3(padded_embed))
            padded_embeds.append(padded_embed)
        padded_embed = torch.cat(padded_embeds, dim=0)
        b, c, f, t = padded_embed.size()
        padded_embed = self.conv_out(padded_embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))

        positional_embedding = (
            self.positional_embedding.positional_embedding[: padded_embed.shape[1], :]
            .unsqueeze(0)
            .to(padded_embed.dtype)
        )
        padded_embed = padded_embed + positional_embedding
        hidden_states = padded_embed[padded_mask_after_cnn]
        # ``aftercnn_lens`` is a tensor, so iterating it yields 0-dim tensors: the
        # ``[window_aftercnn] * (cnn_len // window_aftercnn)`` repeat already
        # forces an implicit sync there, and the ``remainder`` it appends would
        # stay a tensor. Read the lengths out once as Python ints instead, which
        # both avoids the per-element sync and keeps ``cu_chunk_lens`` a list of
        # ints — otherwise ``max()`` below returns a tensor for any short clip
        # (and for ``dummy_forward``, whose single chunk is always a remainder).
        aftercnn_lens = aftercnn_lens.tolist()
        cu_chunk_lens = [0]
        window_aftercnn = int(padded_mask_after_cnn.shape[-1] * (self.n_window_infer // (self.n_window * 2)))
        for cnn_len in aftercnn_lens:
            cu_chunk_lens += [window_aftercnn] * (cnn_len // window_aftercnn)
            remainder = cnn_len % window_aftercnn
            if remainder != 0:
                cu_chunk_lens += [remainder]
        cu_seqlens = torch.tensor(cu_chunk_lens, device=padded_mask_after_cnn.device).cumsum(-1, dtype=torch.int32)
        # ``cu_chunk_lens`` is a plain Python list of segment lengths, so the
        # maximum is available here without touching the device. Build it now and
        # hand it to every layer: the attention otherwise recomputes
        # ``(cu_seqlens[1:] - cu_seqlens[:-1]).max()`` as a device tensor that
        # FlashAttention has to ``.item()``, which is one device sync per audio
        # batch and a graph break on torch builds without
        # ``capture_scalar_outputs``.
        max_seqlen = max(cu_chunk_lens[1:]) if len(cu_chunk_lens) > 1 else 0

        # --- Patch.3 ---
        if get_parallel_state().sp_enabled:
            unpadded_hidden_len = cu_seqlens[-1]
            hidden_states = slice_input_tensor(hidden_states, dim=0, group=get_parallel_state().sp_group)
            pad_seq_len = hidden_states.size(0) * get_parallel_state().sp_size - unpadded_hidden_len
            if pad_seq_len > 0:
                cu_seqlens = torch.cat([cu_seqlens, (cu_seqlens[-1] + pad_seq_len).unsqueeze(0)], dim=0)
                # The padded tail becomes its own segment, so the host maximum has
                # to account for it exactly as the attention's fallback would.
                max_seqlen = max(max_seqlen, pad_seq_len.item())
        # --- Patch.3 ---

        for encoder_layer in self.layers:
            layer_outputs = encoder_layer(
                hidden_states,
                cu_seqlens,
                max_seqlen=max_seqlen,
            )
            hidden_states = layer_outputs[0]

        hidden_states = self.ln_post(hidden_states)
        hidden_states = self.proj1(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.proj2(hidden_states)
        return BaseModelOutputWithPooling(last_hidden_state=hidden_states)

    # ================================================================
    # Patch: Qwen3OmniMoeAudioEncoder.dummy_forward (NEW method)
    # [FSDP] Synthetic forward so reduce-scatter stays in sync on ranks with
    # no audio data. Minimum valid shape is one chunk of length n_window*2.
    # Dtype is looked up from `self.conv2d1.weight.dtype` at call time — under
    # FSDP2 + MixedPrecision, `self.dtype` (via `next(self.parameters()).dtype`)
    # may still report the sharded full precision (fp32) while the per-module
    # compute dtype has already been cast to bf16; using the conv weight's
    # live dtype keeps the dummy inputs matched to whatever the conv actually
    # runs in. We do NOT cache (`_dummy_data`) because the cached tensor
    # would stay at first-call dtype and break on subsequent calls that
    # enter a different mixed-precision context.
    # ================================================================
    def dummy_forward(self):
        min_len = self.n_window * 2
        dtype = self.conv2d1.weight.dtype
        input_features = torch.zeros((min_len, self.num_mel_bins), dtype=dtype, device=self.device)
        feature_lens = torch.tensor([min_len], dtype=torch.long, device=self.device)
        return self(input_features=input_features, feature_lens=feature_lens)


# ======================================================================
# [MODIFIED CLASS] Qwen3OmniMoeVisionAttention
# Methods patched: forward, __init__
# ======================================================================


class Qwen3OmniMoeVisionAttention(nn.Module):
    # [modified __init__] Bind instance-local rope and attention VeomniOps
    def __init__(self, config: Qwen3OmniMoeVisionEncoderConfig) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1  # needed for eager attention
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5
        self.config = config
        self.attention_dropout = 0.0
        self.is_causal = False
        # Bind instance-local rope and attention VeomniOps
        self.veomni_rope = VeomniOp("rope", "full", self.config.ops_config.rotary_pos_emb_vision_implementation)
        self.veomni_attn = VeomniOp("attention", "standard", self.config.ops_config.attn_implementation)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        max_seqlen: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        )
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


class Qwen3OmniMoeVisionPatchMerger(nn.Module):
    def __init__(self, config: Qwen3OmniMoeVisionEncoderConfig, use_postshuffle_norm=False) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.ln_q = nn.LayerNorm(self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6)
        self.mlp = nn.ModuleList(
            [
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.GELU(),
                nn.Linear(self.hidden_size, config.out_hidden_size),
            ]
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = self.ln_q(hidden.view(-1, self.hidden_size) if self.use_postshuffle_norm else hidden).view(
            -1, self.hidden_size
        )
        for layer in self.mlp:
            hidden = layer(hidden)
        return hidden


class Qwen3OmniMoeVisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.inv_freq = nn.Buffer(inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        return (position_ids.unsqueeze(-1) * self.inv_freq).flatten(1)


class Qwen3OmniMoeTextTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))

    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)  # (seq_len, num_experts)
        router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)  # (seq_len, top_k)
        router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        router_top_value = router_top_value.to(router_logits.dtype)
        router_scores = router_top_value
        return router_logits, router_scores, router_indices


class Qwen3OmniMoeVisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


class Qwen3OmniMoeVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config, attn_implementation: str = "sdpa") -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3OmniMoeVisionAttention(config=config)
        self.mlp = Qwen3OmniMoeVisionMLP(config=config)

    @auto_docstring
    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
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


class Qwen3OmniMoeVisionPatchEmbed(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states


# ======================================================================
# [MODIFIED CLASS] Qwen3OmniMoeVisionEncoder
# Methods patched: forward, dummy_forward
# ======================================================================


class Qwen3OmniMoeVisionEncoder(Qwen3OmniMoePreTrainedModel):
    config: Qwen3OmniMoeVisionEncoderConfig
    input_modalities = ("image", "video")
    _can_record_outputs = {
        "router_logits": OutputRecorder(Qwen3OmniMoeTextTopKRouter, layer_name="mlp.gate", index=0),
        "hidden_states": Qwen3OmniMoeVisionBlock,
        "attentions": Qwen3OmniMoeVisionAttention,
    }

    def __init__(self, config, *inputs, **kwargs) -> None:
        super().__init__(config, *inputs, **kwargs)
        self.merger_list = nn.ModuleList(
            [
                Qwen3OmniMoeVisionPatchMerger(
                    config=config,
                    use_postshuffle_norm=True,
                )
                for _ in range(len(config.deepstack_visual_indexes))
            ]
        )
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen3OmniMoeVisionPatchEmbed(
            config=config,
        )

        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        # How the (square) learned position grid is resampled to each image's grid.
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)
        self.interpolation_align_corners = True
        self.interpolation_mode = "bilinear"

        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Qwen3OmniMoeVisionRotaryEmbedding(head_dim // 2)

        self.blocks = nn.ModuleList([Qwen3OmniMoeVisionBlock(config) for _ in range(config.depth)])
        self.merger = Qwen3OmniMoeVisionPatchMerger(
            config=config,
            use_postshuffle_norm=False,
        )

        self.deepstack_visual_indexes = config.deepstack_visual_indexes

        self.gradient_checkpointing = False

        self.post_init()

    def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
        warnings.warn(
            f"`{self.__class__.__name__}.rot_pos_emb` is deprecated and will be removed in v5.11. Use `get_vision_position_ids` from `transformers.vision_utils` and apply the rotary embedding module.",
            FutureWarning,
            stacklevel=2,
        )
        position_ids = get_vision_position_ids(grid_thw, self.spatial_merge_size)
        rotary_pos_emb = self.rotary_pos_emb(position_ids)
        return rotary_pos_emb

    def fast_pos_embed_interpolate(self, grid_thw):
        warnings.warn(
            f"`{self.__class__.__name__}.fast_pos_embed_interpolate` is deprecated and will be removed in v5.11. Use `get_vision_interpolation_indices_and_weights` from `transformers.vision_utils` and apply `self.pos_embed`.",
            FutureWarning,
            stacklevel=2,
        )
        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=self.num_grid_per_side,
            mode=self.interpolation_mode,
            align_corners=self.interpolation_align_corners,
            spatial_merge_size=self.config.spatial_merge_size,
        )
        return (self.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)

    # ================================================================
    # Patch: Qwen3OmniMoeVisionEncoder.forward
    # 1. [SP] Slice pos_embeds and rotary cos/sin to match the SP-sharded
    #    hidden_states (pad_scale=4 matches the patch-embed's padding scale).
    # 2. [SP] Append an extra cu_seqlens entry for the padded tail when the
    #    total seq length is not divisible by sp_size, so the varlen kernel
    #    attends within the padding chunk rather than across samples.
    # 3. Return v5 BaseModelOutputWithDeepstackFeatures (with pooler_output =
    #    merged_hidden_states and deepstack_features list).
    # ================================================================
    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithDeepstackFeatures:
        # Precomputed ViT metadata — a per-modality sub-dict Thinker.forward
        # selects from `multimodal_metadata` and passes as the single
        # `vit_metadata` kwarg. All .get() below fall back to None for callers
        # that bypass MainCollator. See .agents/knowledge/multimodal_metadata.md.
        vit_metadata = kwargs.pop("vit_metadata", None) or {}
        precomputed_grid_thw_list = vit_metadata.get("grid_thw_list")
        precomputed_cu_seqlens = vit_metadata.get("cu_seqlens")
        precomputed_max_seqlen = vit_metadata.get("max_seqlen")

        hidden_states = self.patch_embed(hidden_states)

        grid_thw_list = precomputed_grid_thw_list
        if grid_thw_list is None:
            grid_thw_list = grid_thw.tolist()

        # transformers 5.9's upstream ViT forward (see ``Qwen3OmniMoeVisionEncoder.forward``)
        # casts the interpolated positional embedding back to ``hidden_states.dtype`` — the
        # ``self.pos_embed(...) * bilinear_weights`` product promotes bf16 weights × fp32
        # bilinear weights to fp32, which would then break the bf16 LayerNorm inside each
        # vision block. Match the upstream cast here too; otherwise the patched ViT
        # crashes with ``expected scalar type Float but found BFloat16`` at the first
        # ``norm1(hidden_states)``.
        pos_embeds = self.fast_pos_embed_interpolate(grid_thw).to(hidden_states.dtype)

        sp_group = get_parallel_state().sp_group if get_parallel_state().sp_enabled else None

        # --- Patch.1 ---
        if sp_group is not None:
            pos_embeds = sp_pad_and_slice(pos_embeds, dim=0, pad_value=0, pad_scale=4)
        # --- Patch.1 ---
        hidden_states = hidden_states + pos_embeds

        # total_seq_len (pre-sp-pad) — host int, used for the rotary reshape below.
        total_seq_len = sum(t * h * w for t, h, w in grid_thw_list)

        # Prefer precomputed cu_seqlens (already includes sp-pad tail via collator).
        # Fallback builds host-side and handles sp-pad inline below.
        if precomputed_cu_seqlens is not None:
            cu_seqlens = precomputed_cu_seqlens.to(
                hidden_states.device,
                dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
                non_blocking=True,
            )
        else:
            cu_seqlens_list = [0]
            for t, h, w in grid_thw_list:
                frame_len = h * w
                for _ in range(t):
                    cu_seqlens_list.append(cu_seqlens_list[-1] + frame_len)
            cu_seqlens = torch.tensor(
                cu_seqlens_list,
                device=hidden_states.device,
                dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
            )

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
        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)
        # total_seq_len is already a Python int — no sync to use as a shape arg.
        rotary_pos_emb = rotary_pos_emb.reshape(total_seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        # --- Patch.1 ---
        if sp_group is not None:
            cos, sin = position_embeddings
            cos = sp_pad_and_slice(cos, dim=0, pad_value=0, pad_scale=4)
            sin = sp_pad_and_slice(sin, dim=0, pad_value=0, pad_scale=4)
            position_embeddings = (cos, sin)
        # --- Patch.1 ---

        # --- Patch.2 ---
        if sp_group is not None:
            sp_size = getattr(get_parallel_state(), "sp_size", 1)
            pad_seq_len = seq_len * sp_size - total_seq_len  # already host int
            # Precomputed cu_seqlens already has the sp-pad tail entry; only the
            # fallback path needs to extend it here.
            if pad_seq_len > 0 and precomputed_cu_seqlens is None:
                new_cumsum = cu_seqlens[-1] + pad_seq_len
                cu_seqlens = torch.cat([cu_seqlens, new_cumsum.unsqueeze(0)], dim=0)
        # --- Patch.2 ---

        # ``precomputed_max_seqlen`` is the collator's host-computed maximum
        # segment length. Forward it into every block: without it a block falls
        # back to ``(cu_seqlens[1:] - cu_seqlens[:-1]).max()``, a device tensor
        # that FlashAttention must ``.item()`` — one device sync per image batch,
        # and a graph break on torch builds without ``capture_scalar_outputs``.
        # The value is already a Python int, computed on CPU by
        # ``collate_multimodal_metadata``.
        deepstack_feature_lists = []
        for layer_num, blk in enumerate(self.blocks):
            # The blocks forward ``**kwargs`` straight to attention, so a caller
            # that already put ``max_seqlen`` there would collide with the explicit
            # argument below.
            kwargs.pop("max_seqlen", None)
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                max_seqlen=precomputed_max_seqlen,
                **kwargs,
            )
            if layer_num in self.deepstack_visual_indexes:
                deepstack_feature = self.deepstack_merger_list[self.deepstack_visual_indexes.index(layer_num)](
                    hidden_states
                )
                deepstack_feature_lists.append(deepstack_feature)

        # --- Patch.3 ---
        merged_hidden_states = self.merger(hidden_states)
        return BaseModelOutputWithDeepstackFeatures(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
            deepstack_features=deepstack_feature_lists,
        )
        # --- Patch.3 ---

    @property
    def deepstack_merger_list(self):
        return self.merger_list

    # ================================================================
    # Patch: Qwen3OmniMoeVisionEncoder.dummy_forward (NEW method)
    # [FSDP] Drive a synthetic forward so reduce-scatter stays in sync when
    # some ranks get pixel_values=None.
    # ================================================================
    def dummy_forward(self):
        # Pull dtype from a live parameter rather than `self.dtype`: under FSDP2 +
        # MixedPrecision the module's reported dtype may lag the per-call compute
        # cast, causing float/bf16 mismatches when the real-data rank runs in bf16.
        dtype = self.patch_embed.proj.weight.dtype
        pixel_values = torch.zeros((16, 3 * 2 * 16 * 16), dtype=dtype, device=self.device)
        if get_parallel_state().sp_enabled:
            # grid_thw describes the *global* pre-sharded vision grid (H scaled by sp_size).
            t, h, w = 1, 4 * get_parallel_state().sp_size, 4
        else:
            t, h, w = 1, 4, 4
        grid_thw = torch.tensor([[t, h, w]], dtype=torch.int32, device=self.device)

        # Precompute the ViT metadata host-side and pass it straight to forward:
        # dummy_forward runs inside Thinker.forward, so the collator can't
        # precompute it — but t / h / w are Python ints here, so the dummy ViT
        # forward skips the `grid_thw.tolist()` + cu_seqlens build it would
        # otherwise sync on.
        cu = [0]
        for _ in range(t):
            cu.append(cu[-1] + h * w)
        vit_metadata = {
            "grid_thw_list": [[t, h, w]],
            "cu_seqlens": torch.tensor(cu, dtype=torch.int32, device="cpu"),
            "max_seqlen": h * w,
        }
        return self(hidden_states=pixel_values, grid_thw=grid_thw, vit_metadata=vit_metadata)


class Qwen3OmniMoeThinkerTextRotaryEmbedding(nn.Module):
    @deprecate_kwarg("device", version="5.18")
    def __init__(self, config: Qwen3OmniMoeTextConfig, device=None):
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
        self.mrope_section = config.rope_parameters.get("mrope_section", [24, 20, 20])

    @staticmethod
    @deprecate_kwarg("device", version="5.18")
    def compute_default_rope_parameters(
        config: Qwen3OmniMoeTextConfig, device=None, **kwargs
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

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        # In contrast to other models, Qwen3OmniMoeThinker has different position ids for the grids
        # So we expand the inv_freq to shape (3, ...)
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        inv_freq_expanded = (
            self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1).to(x.device)
        )
        position_ids_expanded = position_ids[:, :, None, :].float()  # shape (3, bs, 1, positions)

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    def apply_interleaved_mrope(self, freqs, mrope_section):
        """Apply interleaved MRoPE to 3D rotary embeddings.
        Reorganizes frequency layout from chunked [TTT...HHH...WWW] to
        interleaved [THWTHWTHW...TT], preserving frequency continuity.
        args:
            x: (3, bs, seq_len, head_dim // 2)
            mrope_section: (3,)
        returns:
            x_t: (bs, seq_len, head_dim // 2)
        """
        freqs_t = freqs[0]  # just overwrite the first dimension T
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t


# ======================================================================
# [PATCHED CLASS] Qwen3OmniMoeThinkerTextExperts
# Original class replaced with: PatchedQwen3OmniMoeThinkerTextExperts
# Reason: Always call moe_experts VeomniOp on v5 gate_up_proj weights
# ======================================================================
# ================================================================
# Patch: Qwen3OmniMoeThinkerTextExperts (replace_class)
# Drop the upstream `@use_experts_implementation` decorator and always
# call moe_experts. Pass `gate_up_proj` as `fc1_1_2_weight` (v5 already
# stores it in the fused `[E, 2*I, H]` layout).
# ================================================================
class Qwen3OmniMoeThinkerTextExperts(nn.Module):
    """Collection of expert weights stored as 3D tensors with VeomniOp dispatch."""

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]
        self.activation = config.hidden_act
        self.veomni_moe = VeomniOp("moe_experts", "standard", config.ops_config.moe_implementation)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        unused = self.gate_up_proj.new_empty(0)
        return self.veomni_moe(
            hidden_states,
            top_k_weights,
            top_k_index,
            unused,
            unused,
            self.down_proj,
            self.gate_up_proj,
            num_experts=self.num_experts,
            activation=self.activation,
        )


class Qwen3OmniMoeThinkerTextTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.norm_topk_prob = config.norm_topk_prob
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))

    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)  # (seq_len, num_experts)
        router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)  # (seq_len, top_k)
        if self.norm_topk_prob:
            router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        router_top_value = router_top_value.to(router_logits.dtype)
        router_scores = router_top_value
        return router_logits, router_scores, router_indices


class Qwen3OmniMoeThinkerTextSparseMoeBlock(nn.Module):
    def __init__(self, config: Qwen3OmniMoeThinkerConfig):
        super().__init__()
        self.experts = Qwen3OmniMoeThinkerTextExperts(config)
        self.gate = Qwen3OmniMoeThinkerTextTopKRouter(config)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_reshaped = hidden_states.view(-1, hidden_dim)
        _, routing_weights, selected_experts = self.gate(hidden_states_reshaped)
        final_hidden_states = self.experts(hidden_states_reshaped, selected_experts, routing_weights)
        return final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)


# ======================================================================
# [MODIFIED CLASS] Qwen3OmniMoeThinkerTextRMSNorm
# Methods patched: __init__, forward
# ======================================================================


class Qwen3OmniMoeThinkerTextRMSNorm(nn.Module):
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
# [MODIFIED CLASS] Qwen3OmniMoeThinkerTextAttention
# Methods patched: __init__, forward
# ======================================================================


class Qwen3OmniMoeThinkerTextAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen3OmniMoeThinkerTextRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, config=config
        )  # unlike olmo, only on the head dim!
        self.k_norm = Qwen3OmniMoeThinkerTextRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, config=config
        )  # thus post q_norm does not need reshape
        self.sliding_window = None
        self.veomni_rope = VeomniOp("rope", "full", self.config.ops_config.rotary_pos_emb_implementation)
        self.veomni_attn = VeomniOp("attention", "standard", self.config.ops_config.attn_implementation)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache: Cache | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = self.veomni_rope(query_states, key_states, cos, sin)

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
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


# ======================================================================
# [MODIFIED CLASS] Qwen3OmniMoeThinkerTextMLP
# Methods patched: __init__, forward
# ======================================================================


class Qwen3OmniMoeThinkerTextMLP(nn.Module):
    def __init__(self, config, intermediate_size=None):
        nn.Module.__init__(self)
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]
        self.veomni_gated_mlp = VeomniOp("gated_mlp", "standard", config.ops_config.gated_mlp_implementation)

    def forward(self, x):
        return self.veomni_gated_mlp(self, x, activation=self.config.hidden_act)


# ======================================================================
# [MODIFIED CLASS] Qwen3OmniMoeThinkerTextDecoderLayer
# Methods patched: __init__
# ======================================================================


class Qwen3OmniMoeThinkerTextDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.self_attn = Qwen3OmniMoeThinkerTextAttention(config, layer_idx)
        if (layer_idx not in config.mlp_only_layers) and (
            config.num_experts > 0 and (layer_idx + 1) % config.decoder_sparse_step == 0
        ):
            self.mlp = Qwen3OmniMoeThinkerTextSparseMoeBlock(config)
        else:
            self.mlp = Qwen3OmniMoeThinkerTextMLP(config, intermediate_size=config.intermediate_size)
        self.input_layernorm = Qwen3OmniMoeThinkerTextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, config=config
        )
        self.post_attention_layernorm = Qwen3OmniMoeThinkerTextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, config=config
        )
        self.veomni_rms_norm_residual_add = VeomniOp(
            "rms_norm", "residual_add", config.ops_config.rms_norm_implementation
        )
        self.hidden_size = config.hidden_size

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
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


@auto_docstring
class Qwen3OmniMoeThinkerTextPreTrainedModel(PreTrainedModel):
    config: Qwen3OmniMoeTextConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3OmniMoeThinkerTextDecoderLayer"]
    _skip_keys_device_placement = ["cache"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "router_logits": OutputRecorder(Qwen3OmniMoeThinkerTextTopKRouter, index=0),
        "hidden_states": Qwen3OmniMoeThinkerTextDecoderLayer,
        "attentions": Qwen3OmniMoeThinkerTextAttention,
    }
    config_class = Qwen3OmniMoeTextConfig

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        std = self.config.initializer_range
        if isinstance(module, Qwen3OmniMoeThinkerTextExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=std)
            init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, Qwen3OmniMoeThinkerTextTopKRouter):
            init.normal_(module.weight, mean=0.0, std=std)


# ======================================================================
# [MODIFIED CLASS] Qwen3OmniMoeTextRMSNorm
# Methods patched: __init__, forward
# ======================================================================


class Qwen3OmniMoeTextRMSNorm(nn.Module):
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
# [MODIFIED CLASS] Qwen3OmniMoeThinkerTextModel
# Methods patched: __init__, forward, _deepstack_process, get_parallel_plan
# ======================================================================


@auto_docstring(
    custom_intro=(
        "Text part of Qwen3OmniMoeThinker, "
        "not a pure text-only model, as DeepStack integrates visual features into the early hidden states."
    )
)
class Qwen3OmniMoeThinkerTextModel(Qwen3OmniMoePreTrainedModel):
    config: Qwen3OmniMoeTextConfig
    input_modalities = ("text",)
    config_class = Qwen3OmniMoeTextConfig
    _can_record_outputs = {
        "hidden_states": Qwen3OmniMoeThinkerTextDecoderLayer,
        "attentions": Qwen3OmniMoeThinkerTextAttention,
        "router_logits": OutputRecorder(Qwen3OmniMoeThinkerTextTopKRouter, index=0),
    }

    def __init__(self, config):
        super(Qwen3OmniMoeThinkerTextModel, self).__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen3OmniMoeThinkerTextDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3OmniMoeTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.rotary_emb = Qwen3OmniMoeThinkerTextRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    # ================================================================
    # Patch: Qwen3OmniMoeThinkerTextModel.forward
    # Same outer shape as v5 upstream but:
    # 1. Preserve v4's explicit 4-axis position_ids handling (`[4, bs, L]` where
    #    index 0 is the text_position_ids used for the causal mask).
    # 2. Return MoeModelOutputWithPast so @capture_outputs can inject
    #    router_logits via the registered OutputRecorder.
    # 3. Forward ``**kwargs`` (carrying ``cu_seq_lens_q`` / ``cu_seq_lens_k``) into
    #    ``veomni.models.utils.mask_utils.create_causal_mask`` so packed sequences
    #    build an isolated mask once in the model forward.
    # NOTE: the @merge_with_config_defaults / @capture_outputs / @auto_docstring
    # decorators on the upstream method are preserved by patchgen.
    # ================================================================
    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        cache=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple | MoeModelOutputWithPast:
        r"""
        cache_position (`torch.LongTensor` of shape `(sequence_length)`, *optional*):
            Indices depicting the position of the input sequence tokens in the sequence. Retained in the
            signature for callers that pass it positionally; transformers 5.16 moved it into `**kwargs`.
        visual_pos_masks (`torch.Tensor` of shape `(batch_size, seqlen)`, *optional*):
            The mask of the visual positions.
        deepstack_visual_embeds (`list[torch.Tensor]`, *optional*):
            The deepstack visual embeddings. The shape is (num_layers, visual_seqlen, embed_dim).
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if use_cache and cache is None and not torch.jit.is_tracing():
            cache = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids[0]

        # --- Patch.3 ---
        # transformers 5.9 dropped ``cache_position`` from ``create_causal_mask``
        # ("Deprecated and unused" — see masking_utils.py:917).
        attention_mask = create_causal_mask(
            **{
                **kwargs,
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": text_position_ids,
            }
        )
        # --- Patch.3 ---

        hidden_states = inputs_embeds

        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=text_position_ids,
                cache=cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            hidden_states = layer_outputs

            if deepstack_visual_embeds is not None and layer_idx in range(len(deepstack_visual_embeds)):
                hidden_states = self._deepstack_process(
                    hidden_states,
                    visual_pos_masks,
                    deepstack_visual_embeds[layer_idx],
                )

        hidden_states = self.norm(hidden_states)

        return MoeModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache,
        )

    # ================================================================
    # Patch: Qwen3OmniMoeThinkerTextModel._deepstack_process
    # 1. [FSDP] If visual_pos_masks is None (no visual input on this rank) still
    #    touch visual_embeds so FSDP reduce-scatter stays in sync across ranks.
    # 2. [Mask] Squeeze the trailing dimension for a 3D input mask.
    # ================================================================
    def _deepstack_process(
        self,
        hidden_states,
        visual_pos_masks,
        visual_embeds,
    ):
        # --- Patch.1 ---
        if visual_pos_masks is None:
            visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
            hidden_states = hidden_states + visual_embeds.mean() * 0.0
            return hidden_states
        # --- Patch.1 ---

        # --- Patch.2 ---
        visual_pos_masks = visual_pos_masks.to(hidden_states.device)
        if visual_pos_masks.ndim == 3:
            visual_pos_masks = visual_pos_masks[..., 0]
        # --- Patch.2 ---
        visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
        local_this = hidden_states[visual_pos_masks, :].clone() + visual_embeds
        hidden_states[visual_pos_masks, :] = local_this
        return hidden_states

    def get_parallel_plan(self):
        from .parallel_plan import get_text_parallel_plan as _get_text_parallel_plan

        return _get_text_parallel_plan()


def load_balancing_loss_func(
    gate_logits: torch.Tensor | tuple[torch.Tensor] | None,
    num_experts: int | None = None,
    top_k=2,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | int:
    r"""
    Computes auxiliary load balancing loss as in Switch Transformer - implemented in Pytorch.

    See Switch Transformer (https://huggingface.co/papers/2101.03961) for more details. This function implements the loss
    function presented in equations (4) - (6) of the paper. It aims at penalizing cases where the routing between
    experts is too unbalanced.

    Args:
        gate_logits:
            Logits from the `gate`, should be a tuple of model.config.num_hidden_layers tensors of
            shape [batch_size X sequence_length, num_experts].
        num_experts:
            Number of experts
        top_k:
            The number of experts to route per-token, can be also interpreted as the `top-k` routing
            parameter.
        attention_mask (`torch.Tensor`, *optional*):
            The attention_mask used in forward function
            shape [batch_size X sequence_length] if not None.

    Returns:
        The auxiliary loss.
    """
    if gate_logits is None or not isinstance(gate_logits, tuple):
        return 0

    # Accumulate assignment counts and probability sums layer by layer, normalizing at the end,
    # so peak memory stays O(seq_len * num_experts) regardless of the number of layers.
    compute_device = gate_logits[0].device
    tokens_per_expert_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
    router_prob_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
    total_rows = 0.0

    if attention_mask is not None:
        # The same flat mask applies to every layer's [batch_size * sequence_length] rows.
        flat_mask = attention_mask.reshape(-1).to(device=compute_device, dtype=torch.float32)

    for layer_gate in gate_logits:
        routing_weights = torch.nn.functional.softmax(layer_gate.to(compute_device), dim=-1)
        _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
        if attention_mask is None:
            # Count of top-k assignments per expert
            tokens_per_expert_sum = (
                tokens_per_expert_sum + torch.bincount(selected_experts.reshape(-1), minlength=num_experts).float()
            )
            # Sum of routing probabilities per expert
            router_prob_sum = router_prob_sum + routing_weights.float().sum(dim=0)
            total_rows = total_rows + routing_weights.shape[0]
        else:
            # Same reductions, weighted by the attention mask to exclude padding tokens
            tokens_per_expert_sum = tokens_per_expert_sum + torch.zeros(
                num_experts, dtype=torch.float32, device=compute_device
            ).scatter_add_(0, selected_experts.reshape(-1), flat_mask.repeat_interleave(top_k))
            router_prob_sum = router_prob_sum + (routing_weights.float() * flat_mask.unsqueeze(-1)).sum(dim=0)
            total_rows = total_rows + flat_mask.sum()

    tokens_per_expert = tokens_per_expert_sum / total_rows
    router_prob_per_expert = router_prob_sum / total_rows

    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))
    return overall_loss * num_experts


# ======================================================================
# [NEW CLASS] Qwen3OmniMoeThinkerModel
# ======================================================================
@auto_docstring(
    custom_intro="""
    The Qwen3OmniMoe thinker's modality towers plus the text backbone.
    """
)
class Qwen3OmniMoeThinkerModel(Qwen3OmniMoePreTrainedModelForConditionalGeneration):
    """Container for the thinker's modality towers plus the MoE text backbone.

    transformers 5.23.0 hoisted ``audio_tower`` / ``visual`` / ``language_model``
    out of ``Qwen3OmniMoeThinkerForConditionalGeneration`` into this intermediate
    module, prefixing all of their parameters with ``model.``. VeOmni mirrors that
    layout so checkpoints round-trip with upstream; older flat checkpoints are
    remapped by ``_checkpoint_conversion_mapping`` on the conditional-generation
    class.

    Feature extraction, 3D position ids and the MoE auxiliary loss stay on the
    conditional-generation class, which owns VeOmni's patched implementations.
    This class only owns the module tree and forwards to the text backbone.
    """

    config: Qwen3OmniMoeThinkerConfig
    _keys_to_ignore_on_load_unexpected = [r"^talker", r"^code2wav"]
    # Use leaf block classes rather than the parent encoder containers:
    # `PreTrainedModel.post_init()` merges children's `_no_split_modules` into
    # `Qwen3OmniMoeThinkerForConditionalGeneration`, and selecting both a parent
    # encoder and its checkpointed child blocks breaks FSDP2 / async-offload
    # wrapping invariants.
    _no_split_modules = [
        "Qwen3OmniMoeAudioEncoderLayer",
        "Qwen3OmniMoeVisionBlock",
        "Qwen3OmniMoeThinkerTextDecoderLayer",
    ]
    # Copied from upstream so nothing silently changes here relative to the
    # checkpoint this class mirrors. Neither is required by this class today —
    # the backbone propagates `hidden_states` / `router_logits` on its own — but
    # omitting them would drop `torch.compile` fullgraph eligibility for a
    # container that is otherwise the same module tree as upstream's.
    _can_compile_fullgraph = True
    _can_record_outputs = {
        "hidden_states": Qwen3OmniMoeThinkerTextDecoderLayer,
        "attentions": Qwen3OmniMoeThinkerTextAttention,
        "router_logits": OutputRecorder(Qwen3OmniMoeThinkerTextTopKRouter, index=0),
    }

    def __init__(self, config: Qwen3OmniMoeThinkerConfig):
        super().__init__(config)
        self.audio_tower = Qwen3OmniMoeAudioEncoder._from_config(config.audio_config)
        self.visual = Qwen3OmniMoeVisionEncoder._from_config(config.vision_config)
        self.language_model = Qwen3OmniMoeThinkerTextModel._from_config(config.text_config)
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


# ======================================================================
# [MODIFIED CLASS] Qwen3OmniMoeThinkerForConditionalGeneration
# Methods patched: __init__, get_image_features, get_video_features, get_audio_features, get_position_id_func, forward, get_parallel_plan
# ======================================================================


@auto_docstring(
    custom_intro="""
    The Qwen2.5OmniThinker model which consists of an audio backbone and a language model.
    """
)
class Qwen3OmniMoeThinkerForConditionalGeneration(
    Qwen3OmniMoePreTrainedModelForConditionalGeneration, GenerationMixin
):
    config: Qwen3OmniMoeThinkerConfig
    base_model_prefix = "thinker"
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    # transformers 5.23.0 moved the towers and text backbone under `model.` and the
    # text backbone under `model.language_model.`. Remap pre-5.23 flat checkpoints;
    # the first pattern that matches wins.
    _checkpoint_conversion_mapping = {
        r"^audio_tower\.": "model.audio_tower.",
        r"^visual\.": "model.visual.",
        r"^model\.(?!language_model\.|audio_tower\.|visual\.)": "model.language_model.",
    }
    _no_split_modules = [
        "Qwen3OmniMoeAudioEncoderLayer",
        "Qwen3OmniMoeVisionBlock",
        "Qwen3OmniMoeThinkerTextDecoderLayer",
    ]
    _can_compile_fullgraph = True
    _can_record_outputs = {
        "hidden_states": Qwen3OmniMoeThinkerTextDecoderLayer,
        "attentions": Qwen3OmniMoeThinkerTextAttention,
        "router_logits": OutputRecorder(Qwen3OmniMoeThinkerTextTopKRouter, index=0),
    }

    def __init__(self, config):
        super().__init__(config)
        self.vocab_size = config.text_config.vocab_size
        self.model = Qwen3OmniMoeThinkerModel._from_config(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.spatial_merge_size = config.vision_config.spatial_merge_size
        self.num_experts = config.text_config.num_experts
        self.num_experts_per_tok = config.text_config.num_experts_per_tok
        self.router_aux_loss_coef = config.text_config.router_aux_loss_coef
        impl = config.ops_config.cross_entropy_loss_implementation
        self.veomni_ce = VeomniOp("cross_entropy_loss", "standard", impl)
        self.loss_function = partial(ForCausalLMLoss, op=self.veomni_ce)
        self.veomni_lb = VeomniOp(
            "load_balancing_loss",
            "standard",
            config.ops_config.load_balancing_loss_implementation,
        )
        self.load_balancing_loss = partial(load_balancing_loss, op=self.veomni_lb)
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
        """Proxy the rope delta cache owned by the inner thinker model (5.23.0 layout).

        Tolerates being touched before ``self.model`` exists, which happens inside
        ``nn.Module.__setattr__`` during construction.
        """
        model = self.__dict__.get("_modules", {}).get("model")
        return None if model is None else model.rope_deltas

    @rope_deltas.setter
    def rope_deltas(self, value):
        model = self.__dict__.get("_modules", {}).get("model")
        if model is None:
            return
        model.rope_deltas = value

    @accepts_precomputed_kwargs(modality="video")
    @can_return_tuple
    @auto_docstring
    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithDeepstackFeatures:
        r"""
        pixel_values_videos (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
            The tensors corresponding to the input videos.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        """
        pixel_values_videos = pixel_values_videos.type(self.model.visual.dtype)
        return self.model.visual(pixel_values_videos, grid_thw=video_grid_thw, **kwargs)

    # ================================================================
    # Patch: Qwen3OmniMoeThinkerForConditionalGeneration visual features
    # Keep the output flat for VeOmni's SP gather/scatter path instead of the
    # per-item lists introduced by transformers 5.16.
    # ================================================================
    @accepts_precomputed_kwargs(modality="image")
    @can_return_tuple
    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithDeepstackFeatures:
        r"""
        pixel_values (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
            The tensors corresponding to the input images.
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        """
        pixel_values = pixel_values.type(self.model.visual.dtype)
        return self.model.visual(pixel_values, grid_thw=image_grid_thw, **kwargs)

    # ================================================================
    # Patch: Qwen3OmniMoeThinkerForConditionalGeneration.get_audio_features
    # Simplified to the VeOmni training path: input_features is already the
    # flat (len, num_mel_bins) tensor (after the collator strips feature
    # padding), and feature_attention_mask is not carried in training.
    # Return the raw last_hidden_state to keep the forward body terse.
    # ================================================================
    @can_return_tuple
    @auto_docstring
    def get_audio_features(
        self,
        input_features,
        audio_feature_lengths=None,
        **kwargs,
    ):
        r"""
        audio_feature_lengths (`torch.LongTensor` of shape `(num_audios)`, *optional*):
            The length of feature shape of each audio in LLM.
        """
        audio_outputs = self.model.audio_tower(
            input_features,
            feature_lens=audio_feature_lengths,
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

    # ================================================================
    # Patch: Qwen3OmniMoeThinkerForConditionalGeneration.forward
    # 1. [Constants] Use VeOmni data constants for multimodal token indices (via
    #    get_position_id_func); precomputed masks arrive via kwargs.
    # 2. [Mask] Pop pre-computed image/video/audio masks — avoids extra all_gather
    #    for full mask information when using SP.
    # 3. [ViT] Pop flash-attention kwargs before ViT forward so ViT computes its
    #    own cu_seqlens from grid_thw.
    # 4. [SP] gather_outputs on input/image/video/audio embeddings to
    #    do the multimodal fill-back on the full sequence.
    # 5. [FSDP] Dummy ViT/audio forward when pixel_values/input_features is None
    #    on this rank.
    # 6. [SP] slice_input_tensor to restore seq-parallel layout.
    # 7. [SP] all_gather deepstack embeddings then select per-rank slice.
    # 8. [Loss] Delegate loss to `self.loss_function` for fused CE.
    # 9. [PosIDs] Transpose precomputed position_ids from (bs, 3, L) to (3, bs, L).
    # 10.[Data] Filter zero-length audio_feature_lengths (placeholder entries for
    #    videos without audio) before forwarding the audio tower.
    # ================================================================
    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids=None,
        input_features=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        audio_feature_lengths=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        rope_deltas=None,
        labels=None,
        use_cache=None,
        output_router_logits: Optional[bool] = None,
        use_audio_in_video=None,
        cache_position=None,
        video_second_per_grid=None,
        **kwargs,
    ) -> tuple | Qwen3OmniMoeThinkerCausalLMOutputWithLogProbs:
        r"""
        cache_position (`torch.LongTensor` of shape `(sequence_length)`, *optional*):
            Indices depicting the position of the input sequence tokens in the sequence. Retained in the
            signature for callers that pass it positionally; transformers 5.16 moved it into `**kwargs`.
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        audio_feature_lengths (`torch.LongTensor` of shape `(num_audios)`, *optional*):
            The length of feature shape of each audio in LLM.
        rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
            The rope index difference between sequence length and multimodal rope.
        use_audio_in_video (`bool`, *optional*):
            Whether or not use audio track in video, should same as the parameter in `process_audio_info`.
        video_second_per_grid (`torch.LongTensor` of shape `(num_videos)`, *optional*):
            Number of seconds per grid for each video, used for temporal feature mapping.
        """
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.text_config.output_router_logits
        )

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        # --- Patch.2 ---
        assert "image_mask" in kwargs, "image_mask should have already been computed in process_sample"
        assert "video_mask" in kwargs, "video_mask should have already been computed in process_sample"
        assert "audio_mask" in kwargs, "audio_mask should have already been computed in process_sample"
        image_mask = kwargs.pop("image_mask")
        video_mask = kwargs.pop("video_mask")
        audio_mask = kwargs.pop("audio_mask")
        # --- Patch.2 ---

        # --- Patch.11 ---
        # Mirror of qwen3_vl: unpack per-modality ViT kwargs from
        # `multimodal_metadata` (collator-precomputed) so the patched ViT
        # forward can skip the in-forward .tolist() / cu_seqlens build.
        # See .agents/knowledge/multimodal_metadata.md.
        multimodal_metadata = kwargs.pop("multimodal_metadata", None) or {}
        image_vit_kwargs = {
            "vit_metadata": {
                "grid_thw_list": multimodal_metadata.get("image_grid_thw_list"),
                "cu_seqlens": multimodal_metadata.get("vit_image_cu_seqlens"),
                "max_seqlen": multimodal_metadata.get("vit_image_max_seqlen"),
            }
        }
        video_vit_kwargs = {
            "vit_metadata": {
                "grid_thw_list": multimodal_metadata.get("video_grid_thw_list"),
                "cu_seqlens": multimodal_metadata.get("vit_video_cu_seqlens"),
                "max_seqlen": multimodal_metadata.get("vit_video_max_seqlen"),
            }
        }
        # --- Patch.11 ---

        # --- Patch.3 ---
        flash_attn_kwargs = {}
        for key in ["cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"]:
            if key in kwargs:
                flash_attn_kwargs[key] = kwargs.pop(key)
        # --- Patch.3 ---

        # --- Patch.4 ---
        if self.training and get_parallel_state().sp_enabled:
            inputs_embeds = gather_outputs(inputs_embeds, gather_dim=1, group=get_parallel_state().sp_group)
        # --- Patch.4 ---

        # --- Patch.10 ---
        if input_features is not None:
            valid_mask = audio_feature_lengths != 0
            audio_feature_lengths = audio_feature_lengths[valid_mask]
            if input_features.shape[0] == 0:
                input_features = None
        # --- Patch.10 ---

        if input_features is not None:
            audio_features = self.get_audio_features(
                input_features,
                audio_feature_lengths=audio_feature_lengths,
            )
            audio_features = audio_features.to(inputs_embeds.device, inputs_embeds.dtype)
            # --- Patch.4 ---
            if self.training and get_parallel_state().sp_enabled:
                audio_features = gather_outputs(audio_features, gather_dim=0, group=get_parallel_state().sp_group)
            # --- Patch.4 ---
            # `masked_scatter` consumes exactly `audio_mask.sum()` leading rows; padded audio rows are
            # trailing and unused — no `[:n]` slice / `.item()` sync needed (mirrors qwen3_5 fix).
            audio_mask_expanded = audio_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            inputs_embeds = inputs_embeds.masked_scatter(audio_mask_expanded, audio_features)
        elif get_parallel_state().fsdp_enabled:
            # --- Patch.5 ---
            fake_audio = self.model.audio_tower.dummy_forward().last_hidden_state.mean() * 0.0
            fake_audio = fake_audio.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds + fake_audio
            # --- Patch.5 ---

        fake_deepstack = None

        if pixel_values is not None:
            image_outputs: BaseModelOutputWithDeepstackFeatures = self.get_image_features(
                pixel_values, image_grid_thw, return_dict=True, **image_vit_kwargs
            )
            image_embeds = image_outputs.pooler_output
            deepstack_image_embeds = image_outputs.deepstack_features
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            # --- Patch.4 ---
            if self.training and get_parallel_state().sp_enabled:
                image_embeds = gather_outputs(image_embeds, gather_dim=0, group=get_parallel_state().sp_group)
            # --- Patch.4 ---

            image_mask = image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device, non_blocking=True)

            # `masked_scatter` consumes exactly `image_mask.sum()` leading rows; padded rows are
            # trailing and unused — no `[:n]` slice / `.item()` sync needed. The previous
            # `n_image_tokens != n_image_features` assertion was a debug guard that also forced the
            # sync; masked_scatter's own size mismatch already raises with a clear message if the
            # underlying invariant is violated.
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
        elif get_parallel_state().fsdp_enabled:
            # --- Patch.5 ---
            fake_vision = self.model.visual.dummy_forward()
            fake_embeds = fake_vision.pooler_output.mean() * 0.0
            fake_embeds = fake_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds + fake_embeds
            fake_deepstack = fake_vision.deepstack_features
            # --- Patch.5 ---

        if pixel_values_videos is not None:
            video_outputs: BaseModelOutputWithDeepstackFeatures = self.get_video_features(
                pixel_values_videos, video_grid_thw, return_dict=True, **video_vit_kwargs
            )
            video_embeds = video_outputs.pooler_output
            deepstack_video_embeds = video_outputs.deepstack_features
            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            # --- Patch.4 ---
            if self.training and get_parallel_state().sp_enabled:
                video_embeds = gather_outputs(video_embeds, gather_dim=0, group=get_parallel_state().sp_group)
            # --- Patch.4 ---

            video_mask = video_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device, non_blocking=True)

            # Same as image branch above: drop the `[:n]` slice, the `.item()` sync, and the debug
            # assertion (masked_scatter raises on size mismatch).
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
        elif get_parallel_state().fsdp_enabled:
            # --- Patch.5 ---
            fake_vision = self.model.visual.dummy_forward()
            fake_embeds = fake_vision.pooler_output.mean() * 0.0
            fake_embeds = fake_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds + fake_embeds
            fake_deepstack = fake_vision.deepstack_features
            # --- Patch.5 ---

        rank_image_mask = None
        rank_video_mask = None

        # --- Patch.6 ---
        if self.training and get_parallel_state().sp_enabled:
            inputs_embeds = slice_input_tensor(inputs_embeds, dim=1, group=get_parallel_state().sp_group)

            sp_size = get_parallel_state().sp_size
            sp_rank = get_parallel_state().sp_rank

            # --- Patch.7 ---
            if pixel_values is not None:
                deepstack_image_embeds = [
                    _Gather.apply(get_parallel_state().sp_group, embed, 0, False) for embed in deepstack_image_embeds
                ]
                image_mask_1d = image_mask[..., 0]
                seq_len = image_mask_1d.shape[1]
                seq_per_rank = seq_len // sp_size
                rank_start = sp_rank * seq_per_rank
                rank_end = rank_start + seq_per_rank
                rank_image_mask = image_mask_1d[:, rank_start:rank_end]
                offset = image_mask_1d[:, :rank_start].sum().item()
                num_visual_tokens = rank_image_mask.sum().item()
                deepstack_image_embeds = [
                    embed[offset : offset + num_visual_tokens] for embed in deepstack_image_embeds
                ]

            if pixel_values_videos is not None:
                deepstack_video_embeds = [
                    _Gather.apply(get_parallel_state().sp_group, embed, 0, False) for embed in deepstack_video_embeds
                ]
                video_mask_1d = video_mask[..., 0]
                seq_len = video_mask_1d.shape[1]
                seq_per_rank = seq_len // sp_size
                rank_start = sp_rank * seq_per_rank
                rank_end = rank_start + seq_per_rank
                rank_video_mask = video_mask_1d[:, rank_start:rank_end]
                offset = video_mask_1d[:, :rank_start].sum().item()
                num_visual_tokens = rank_video_mask.sum().item()
                deepstack_video_embeds = [
                    embed[offset : offset + num_visual_tokens] for embed in deepstack_video_embeds
                ]
            # --- Patch.7 ---
        # --- Patch.6 ---

        visual_pos_masks = None
        deepstack_visual_embeds = None

        if pixel_values is not None and pixel_values_videos is not None:
            image_mask = rank_image_mask if rank_image_mask is not None else image_mask[..., 0]
            video_mask = rank_video_mask if rank_video_mask is not None else video_mask[..., 0]
            visual_pos_masks = image_mask | video_mask
            deepstack_visual_embeds = []
            image_mask_joint = image_mask[visual_pos_masks]
            video_mask_joint = video_mask[visual_pos_masks]
            for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
                embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1]).to(img_embed.device)
                embed_joint[image_mask_joint, :] = img_embed
                embed_joint[video_mask_joint, :] = vid_embed
                deepstack_visual_embeds.append(embed_joint)
        elif pixel_values is not None:
            image_mask = rank_image_mask if rank_image_mask is not None else image_mask[..., 0]
            visual_pos_masks = image_mask
            deepstack_visual_embeds = deepstack_image_embeds
        elif pixel_values_videos is not None:
            video_mask = rank_video_mask if rank_video_mask is not None else video_mask[..., 0]
            visual_pos_masks = video_mask
            deepstack_visual_embeds = deepstack_video_embeds
        else:
            # --- Patch.5 ---
            if fake_deepstack is not None:
                deepstack_visual_embeds = fake_deepstack
            # --- Patch.5 ---

        if attention_mask is not None and position_ids is None:
            past_length = cache.get_seq_length() if cache is not None else 0
            if (past_length == 0 and (cache_position is None or cache_position[0] == 0)) or self.rope_deltas is None:
                delta0 = (1 - attention_mask).sum(dim=-1).unsqueeze(1)
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids=input_ids,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    attention_mask=attention_mask,
                    use_audio_in_video=use_audio_in_video,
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
            # --- Patch.9 ---
            if position_ids.ndim == 3 and position_ids.shape[1] == 3:
                position_ids = position_ids.transpose(0, 1).contiguous()
            # --- Patch.9 ---

        # --- Patch.3 ---
        kwargs.update(flash_attn_kwargs)
        # --- Patch.3 ---

        outputs = self.model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            cache_position=cache_position,
            deepstack_visual_embeds=deepstack_visual_embeds,
            visual_pos_masks=visual_pos_masks,
            **kwargs,
        )

        hidden_states = outputs[0]
        # --- Patch.8 ---
        loss = None
        logits = None
        fused_linear_aux = None
        if labels is not None:
            loss, logits, fused_linear_aux = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.text_config.vocab_size,
                hidden_states=hidden_states,
                weights=self.lm_head.weight,
                ignore_index=IGNORE_INDEX,
                **kwargs,
            )
        else:
            logits = self.lm_head(hidden_states)
        # --- Patch.8 ---

        aux_loss = None
        if output_router_logits:
            aux_loss = self.load_balancing_loss(
                outputs.router_logits,
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask,
                gather_sequence_parallel=True,
                tail_padding_length=kwargs.get("tail_padding_length_host", 0),
            )
            if isinstance(loss, torch.Tensor) and isinstance(aux_loss, torch.Tensor):
                loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)

        return Qwen3OmniMoeThinkerCausalLMOutputWithLogProbs(
            loss=loss,
            logits=logits,
            aux_loss=aux_loss,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            cache=outputs.cache,
            router_logits=getattr(outputs, "router_logits", None),
            rope_deltas=self.rope_deltas,
            fused_linear_aux=fused_linear_aux,
        )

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
    # Patch: Qwen3OmniMoeThinkerForConditionalGeneration.get_position_id_func
    # Returns a per-sample closure that converts VeOmni's multimodal tokens
    # (IMAGE_INPUT_INDEX / VIDEO_INPUT_INDEX / AUDIO_INPUT_INDEX) into 3D
    # position_ids at data-preprocessing time. SimpleNamespace + unbound
    # methods avoid pickling the full model across dataloader workers.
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

    def get_parallel_plan(self):
        from .parallel_plan import get_thinker_parallel_plan as _get_thinker_parallel_plan

        return _get_thinker_parallel_plan()


class Qwen3OmniMoeSnakeBeta(nn.Module):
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


# ======================================================================
# [MODIFIED CLASS] Qwen3OmniMoeForConditionalGeneration
# Methods patched: __init__, enable_talker, forward, get_position_id_func, get_metadata_collate_func, get_extra_collate_infos, get_parallel_plan
# ======================================================================


class Qwen3OmniMoeForConditionalGeneration(Qwen3OmniMoePreTrainedModel, GenerationMixin):
    config_class = Qwen3OmniMoeConfig
    output_modalities = ("text", "audio")

    # transformers 5.23.0 inserted `*ThinkerModel` between the thinker and its
    # towers/backbone, so a flat pre-5.23 checkpoint uses `thinker.audio_tower.*`,
    # `thinker.visual.*` and `thinker.model.layers.*` where the model now expects
    # `thinker.model.audio_tower.*`, `thinker.model.visual.*` and
    # `thinker.model.language_model.layers.*`.
    #
    # This mapping lives on the *outer* class, not the thinker: the outer class is
    # what `build_foundation_model()` instantiates and what `load_model_weights()`
    # receives, and its keys carry the `thinker.` prefix. Mapping on the thinker
    # class alone would never fire. `_convert_weight_key()` applies the first
    # matching pattern.
    #
    # The last entry is a catch-all mirroring upstream's
    # `WeightRenaming(r"^model(?!\.(language_model|visual|audio_tower))",
    # "model.language_model")`. Enumerating the backbone's children instead
    # (`layers.` / `embed_tokens.` / `norm.`) works today but drops any child a
    # future transformers adds, and `weights.py` logs missing keys rather than
    # raising, so the failure is a silently half-random model. The negative
    # lookahead keeps the already-nested forms and the two towers out.
    _checkpoint_conversion_mapping = {
        r"^thinker\.audio_tower\.": "thinker.model.audio_tower.",
        r"^thinker\.visual\.": "thinker.model.visual.",
        r"^thinker\.model\.(?!language_model\.|audio_tower\.|visual\.)": "thinker.model.language_model.",
    }

    # ================================================================
    # Patch: Qwen3OmniMoeForConditionalGeneration.__init__
    # 1. [Talker] Force `has_talker=False` — VeOmni's training path only
    #    forwards through `thinker` (see the patched `forward` below), so
    #    constructing the talker and code2wav would only add unused
    #    parameters and drag `Qwen3OmniMoeTalker*Layer` into the FSDP
    #    `_no_split_modules` aggregation (HF recursively merges children's
    #    `_no_split_modules` at `post_init`, see transformers
    #    `modeling_utils.PreTrainedModel.post_init`). Unused talker layers
    #    FSDP-wrapped but never forwarded cause a rank-desync hang during
    #    asymmetric-modality forward.
    # 2. [FSDP] After `post_init`, replace the aggregated
    #    `self._no_split_modules` with the exact VeOmni target set. The
    #    upstream top-level `Qwen3OmniMoePreTrainedModel._no_split_modules`
    #    lists `Qwen3OmniMoeDecoderLayer` (a typo — no such class exists),
    #    which `post_init` seeds into the aggregation. Resetting here
    #    removes the phantom entry and pins the set to the three real
    #    training targets.
    # 3. [State-dict] Drop talker/code2wav keys on state-dict load.
    # ================================================================
    def __init__(self, config):
        super().__init__(config)
        self.thinker = Qwen3OmniMoeThinkerForConditionalGeneration._from_config(config.thinker_config)
        # --- Patch.1 ---
        self.has_talker = False
        # --- Patch.1 ---
        self.post_init()
        # --- Patch.2 ---
        self._no_split_modules = {
            "Qwen3OmniMoeThinkerTextDecoderLayer",
            "Qwen3OmniMoeVisionBlock",
            "Qwen3OmniMoeAudioEncoderLayer",
        }
        # --- Patch.2 ---

        # --- Patch.3 ---
        # Training builds the model with ``has_talker=False`` and excludes
        # ``Qwen3OmniMoeTalker*`` / ``Qwen3OmniMoeCode2Wav*`` classes from the
        # generated module entirely. Full pretrained checkpoints and HF-backend
        # state_dicts (e.g. the bitwise-equal patch test deep-copies the HF
        # model.state_dict() before handing it to VeOmni's load_state_dict)
        # still carry ``talker.*`` / ``code2wav.*`` keys, and the default
        # strict load_state_dict raises on them. Strip those keys at the
        # top-level prefix before the strict check fires — the rest of the
        # state_dict (thinker.*) loads unchanged.
        def _drop_talker_and_code2wav_keys(
            module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        ):
            if prefix:  # only filter at the top-level module
                return
            for k in list(state_dict.keys()):
                if k.startswith("talker.") or k.startswith("code2wav."):
                    del state_dict[k]

        self.register_load_state_dict_pre_hook(_drop_talker_and_code2wav_keys)
        # --- Patch.3 ---

    # ================================================================
    # Patch: Qwen3OmniMoeForConditionalGeneration.enable_talker
    # The talker + code2wav classes are excluded from the generated file
    # (training never instantiates them), so the upstream body
    # `self.talker = Qwen3OmniMoeTalkerForConditionalGeneration._from_config(...)`
    # would fail at import-time static analysis and at call time. Replace
    # with an explicit NotImplementedError so the reason is clear if anything
    # reaches here.
    # ================================================================
    def enable_talker(self):
        raise NotImplementedError(
            "talker / code2wav are not available in the VeOmni training modeling. "
            "Use the upstream transformers implementation for TTS generation."
        )

    def disable_talker(self):
        if hasattr(self, "talker"):
            del self.talker
        if hasattr(self, "code2wav"):
            del self.code2wav
        self.has_talker = False

    def _get_talker_user_parts(
        self, im_start_index, segment_end_index, multimodal_mask, thinker_hidden, thinker_embed
    ):
        batch_size = thinker_hidden.shape[0]
        user_talker_part = torch.empty(
            (batch_size, segment_end_index - im_start_index, self.config.talker_config.text_config.hidden_size),
            device=thinker_hidden.device,
            dtype=self.talker.dtype,
        )

        user_mm_mask = multimodal_mask[:, im_start_index:segment_end_index]

        # Multimodal data exists
        if user_mm_mask.any():
            user_thinker_hidden_mm = thinker_hidden[:, im_start_index:segment_end_index][user_mm_mask]
            mm_hidden = self.talker.hidden_projection(user_thinker_hidden_mm).to(thinker_hidden.device)
            user_talker_part[user_mm_mask] = mm_hidden
        user_thinker_embed = thinker_embed[:, im_start_index:segment_end_index][~user_mm_mask]
        user_text_hidden = self.talker.text_projection(user_thinker_embed).to(thinker_hidden.device)
        user_talker_part[~user_mm_mask] = user_text_hidden
        return user_talker_part

    def _get_talker_assistant_parts(
        self, im_start_index, segment_end_index, speaker_id, thinker_embed, tts_pad_embed, tts_bos_embed, tts_eos_embed
    ):
        batch_size = thinker_embed.shape[0]
        assistant_hidden = self.talker.text_projection(thinker_embed[:, im_start_index:segment_end_index]).to(
            tts_pad_embed.device
        )  # [batch_size, sequence_length, hidden_size]
        assistant_text_hidden = torch.cat(
            (
                assistant_hidden[:, :3],
                tts_pad_embed.expand(batch_size, 4, -1),
                tts_bos_embed.expand(batch_size, -1, -1),
                assistant_hidden[:, 3:4],  # First text
            ),
            dim=1,
        )
        codec_special_tokens = torch.tensor(
            [
                [
                    self.config.talker_config.codec_nothink_id,
                    self.config.talker_config.codec_think_bos_id,
                    self.config.talker_config.codec_think_eos_id,
                    speaker_id,
                    self.config.talker_config.codec_pad_id,
                    self.config.talker_config.codec_bos_id,
                ]
            ],
            device=tts_pad_embed.device,
            dtype=torch.long,
        ).expand(batch_size, -1)
        assistant_codec_hidden = torch.cat(
            (
                torch.zeros(
                    (batch_size, 3, self.config.talker_config.text_config.hidden_size),
                    device=tts_pad_embed.device,
                    dtype=self.talker.dtype,
                ),
                self.talker.get_input_embeddings()(codec_special_tokens).to(tts_pad_embed.device),
            ),
            dim=1,
        )
        trailing_text_hidden = torch.cat(
            (
                assistant_hidden[:, 4:],
                tts_eos_embed.expand(batch_size, -1, -1),
            ),
            dim=1,
        )

        inputs_embeds = assistant_text_hidden + assistant_codec_hidden
        input_ids = torch.full(
            (batch_size, assistant_text_hidden.shape[1]),
            fill_value=self.config.tts_pad_token_id,
            dtype=torch.long,
            device=assistant_text_hidden.device,
        )
        return inputs_embeds, input_ids, trailing_text_hidden

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor | None = None,
        speaker: str = "Ethan",
        use_audio_in_video: bool = False,
        return_audio: bool | None = None,
        thinker_max_new_tokens: int = 1024,
        thinker_eos_token_id: int | list[int] | None = 151645,
        talker_max_new_tokens: int = 4096,
        talker_do_sample: bool = True,
        talker_top_k: int = 50,
        talker_top_p: float = 1.0,
        talker_temperature: float = 0.9,
        talker_repetition_penalty: float = 1.05,
        **kwargs,
    ):
        if return_audio and not self.has_talker:
            raise ValueError(
                "Cannot use talker when talker module not initialized. Use `enable_talker` method or set enable_talker in config to enable talker."
            )
        if return_audio is None:
            return_audio = self.has_talker

        shared_kwargs = {"use_audio_in_video": use_audio_in_video}
        thinker_kwargs = {
            "max_new_tokens": thinker_max_new_tokens,
            "eos_token_id": thinker_eos_token_id,
        }

        talker_kwargs = {}
        token2wav_kwargs = {}
        if return_audio:
            speaker_id = self.config.talker_config.speaker_id.get(speaker.lower())
            if speaker_id is None:
                raise NotImplementedError(f"Speaker {speaker} not implemented")
            talker_suppressed_tokens = [
                i
                for i in range(
                    self.config.talker_config.text_config.vocab_size - 1024,
                    self.config.talker_config.text_config.vocab_size,
                )
                if i != self.config.talker_config.codec_eos_token_id
            ]  # Suppress additional special tokens, should not be predicted
            talker_kwargs = {
                "max_new_tokens": talker_max_new_tokens,
                "do_sample": talker_do_sample,
                "top_k": talker_top_k,
                "top_p": talker_top_p,
                "temperature": talker_temperature,
                "eos_token_id": self.config.talker_config.codec_eos_token_id,
                "repetition_penalty": talker_repetition_penalty,
                "suppress_tokens": talker_suppressed_tokens,
                "output_hidden_states": True,
                "return_dict_in_generate": True,
            }
            token2wav_kwargs = {}

        for key, value in kwargs.items():
            if key.startswith("thinker_"):
                thinker_kwargs[key[len("thinker_") :]] = value
            elif key.startswith("talker_"):
                talker_kwargs[key[len("talker_") :]] = value
            elif key.startswith("token2wav_"):
                token2wav_kwargs[key[len("token2wav_") :]] = value
            # Process special input values
            elif key == "feature_attention_mask":
                thinker_kwargs[key] = value
                talker_kwargs["audio_feature_lengths"] = torch.sum(value, dim=1)
            elif key in ("input_features", "attention_mask"):
                thinker_kwargs[key] = value
            # Put other key to shared kwargs
            else:
                shared_kwargs[key] = value

        # Merge kwargs
        for key, value in shared_kwargs.items():
            if key not in thinker_kwargs:
                thinker_kwargs[key] = value
            if key not in talker_kwargs and key in ["image_grid_thw", "video_grid_thw", "video_second_per_grid"]:
                talker_kwargs[key] = value
            if key not in token2wav_kwargs:
                token2wav_kwargs[key] = value

        # 1. Generate from thinker module
        generate_audio = return_audio and self.has_talker
        if generate_audio:
            thinker_kwargs["output_hidden_states"] = True
            thinker_kwargs["return_dict_in_generate"] = True

        thinker_result = self.thinker.generate(input_ids=input_ids, **thinker_kwargs)

        if not generate_audio:
            return thinker_result

        # 2. Prepare talker input
        thinker_embed = torch.cat([hidden_states[0] for hidden_states in thinker_result.hidden_states], dim=1).to(
            input_ids.device
        )  # [batch_size, sequence_length, hidden_size]
        thinker_hidden = torch.cat(
            [
                hidden_states[self.config.talker_config.accept_hidden_layer]
                for hidden_states in thinker_result.hidden_states
            ],
            dim=1,
        ).to(input_ids.device)  # [batch_size, sequence_length, hidden_size]
        multimodal_mask = (
            (thinker_result.sequences == self.config.thinker_config.audio_token_id) |
            (thinker_result.sequences == self.config.thinker_config.image_token_id) |
            (thinker_result.sequences == self.config.thinker_config.video_token_id)
        ).to(input_ids.device)  # [1 t] # fmt: skip

        input_attention_mask = kwargs.get("attention_mask")
        if input_attention_mask is None:
            input_attention_mask = input_ids.new_ones(input_ids.shape)
        else:
            input_attention_mask = input_attention_mask.to(input_ids.device)

        sequence_length = input_ids.shape[1]
        token_positions = torch.arange(sequence_length, device=input_ids.device).unsqueeze(0).expand_as(input_ids)
        im_start_positions = torch.where(
            input_ids == self.config.im_start_token_id, token_positions, token_positions.new_full((), -1)
        )
        previous_im_start = torch.cummax(im_start_positions, dim=-1).values.clamp_min(0)
        role_token_ids = input_ids.gather(1, (previous_im_start + 1).clamp_max(sequence_length - 1))
        user_mask = (role_token_ids == self.config.user_token_id) & input_attention_mask.bool()
        user_lengths = user_mask.sum(dim=-1)
        max_user_length = user_lengths.max().item()
        # Sorting sends the user positions last (they are offset by `sequence_length`), so the trailing
        # `max_user_length` columns hold them in order, right-aligned to match `talker_user_attention_mask`.
        user_indices = torch.where(user_mask, sequence_length + token_positions, token_positions).argsort(dim=-1)[
            :, -max_user_length:
        ]

        full_user_embeds = self._get_talker_user_parts(
            0, sequence_length, multimodal_mask, thinker_hidden, thinker_embed
        )
        talker_user_embeds = full_user_embeds.gather(
            1, user_indices.unsqueeze(-1).expand(-1, -1, full_user_embeds.shape[-1])
        )
        talker_user_ids = thinker_result.sequences[:, :sequence_length].gather(1, user_indices)
        talker_user_attention_mask = (
            torch.arange(max_user_length, device=input_ids.device).unsqueeze(0)
            >= (max_user_length - user_lengths).unsqueeze(1)
        ).to(input_attention_mask.dtype)

        assistant_start_mask = (input_ids[:, :-1] == self.config.im_start_token_id) & (
            input_ids[:, 1:] == self.config.assistant_token_id
        )
        assistant_start_index = torch.nonzero(assistant_start_mask[0], as_tuple=False).flatten()[-1].item()

        talker_special_tokens = torch.tensor(
            [[self.config.tts_bos_token_id, self.config.tts_eos_token_id, self.config.tts_pad_token_id]],
            device=self.thinker.device,
            dtype=input_ids.dtype,
        )
        tts_bos_embed, tts_eos_embed, tts_pad_embed = (
            self.talker.text_projection(self.thinker.get_input_embeddings()(talker_special_tokens))
            .to(input_ids.device)
            .chunk(3, dim=1)
        )  # 3 * [1 1 d]

        talker_assistant_embeds, talker_assistant_ids, trailing_text_hidden = self._get_talker_assistant_parts(
            assistant_start_index,
            thinker_result.sequences.shape[-1],
            speaker_id,
            thinker_embed,
            tts_pad_embed,
            tts_bos_embed,
            tts_eos_embed,
        )

        # The talker consumes one entry of `trailing_text_hidden` per step, so it is what tells it how much text is
        # left to speak. In a batch, rows whose text finished early keep being forwarded with pad tokens, so past
        # their own EOS those entries are meaningless and the `tts_eos` marker only lands at the end of the longest
        # row. Move each row's marker to just after its last real token and pad the rest, otherwise the talker never
        # learns its text ended and keeps vocalizing. Entry `j` holds generated token `j + 1`, so a row whose EOS is
        # generated token `e` has that token at `j = e - 1` and takes the marker at `j = e`. For the longest row
        # this is exactly what `_get_talker_assistant_parts` already built, keeping single-sample behavior unchanged.
        thinker_eos_token_id = thinker_kwargs.get("eos_token_id")
        if thinker_eos_token_id is not None:
            thinker_generate_ids = thinker_result.sequences[:, sequence_length:]
            thinker_eos_token_ids = torch.as_tensor(thinker_eos_token_id, device=input_ids.device).flatten()
            is_thinker_eos = (thinker_generate_ids.unsqueeze(-1) == thinker_eos_token_ids).any(dim=-1)
            generated_length = thinker_generate_ids.shape[1]
            generated_positions = torch.arange(generated_length, device=input_ids.device)
            first_eos_positions = torch.where(is_thinker_eos, generated_positions, generated_length).min(dim=-1).values
            trailing_positions = torch.arange(trailing_text_hidden.shape[1], device=input_ids.device).unsqueeze(0)
            pad_positions_mask = (trailing_positions > first_eos_positions.unsqueeze(1)).unsqueeze(-1)
            eos_positions_mask = (trailing_positions == first_eos_positions.unsqueeze(1)).unsqueeze(-1)
            trailing_text_hidden = torch.where(
                pad_positions_mask, tts_pad_embed.to(trailing_text_hidden.dtype), trailing_text_hidden
            )
            trailing_text_hidden = torch.where(
                eos_positions_mask, tts_eos_embed.to(trailing_text_hidden.dtype), trailing_text_hidden
            )

        talker_input_embed = torch.cat((talker_user_embeds, talker_assistant_embeds), dim=1)
        talker_input_id = torch.cat((talker_user_ids, talker_assistant_ids), dim=1)
        talker_attention_mask = torch.cat(
            (
                talker_user_attention_mask,
                input_attention_mask.new_ones((input_ids.shape[0], talker_assistant_embeds.shape[1])),
            ),
            dim=1,
        )
        talker_result = self.talker.generate(
            inputs_embeds=talker_input_embed,
            trailing_text_hidden=trailing_text_hidden,
            tts_pad_embed=tts_pad_embed.expand(input_ids.shape[0], -1, -1),
            talker_input_ids=talker_input_id,  # Not use input_ids to prevent repetition penalty out of bound
            attention_mask=talker_attention_mask,
            **talker_kwargs,
        )
        talker_codes = (
            torch.stack([hid[-1] for hid in talker_result.hidden_states if hid[-1] is not None], dim=1)
            .transpose(1, 2)
            .to(talker_result.hidden_states[-1][-1].device)
        )

        if talker_codes.shape[0] == 1:
            # A single sequence stops at its own EOS, so it has no trailing codes to drop: decode everything and
            # return a `[1, 1, num_samples]` tensor, exactly as this model did before batched generation existed.
            talker_wavs = self.code2wav.chunked_decode(talker_codes, chunk_size=300, left_context_size=25)
            return thinker_result.sequences, talker_wavs.float()

        # In a batch, generation only stops once every sample has emitted EOS, so shorter samples keep producing
        # codes past their own EOS. Those are not valid codec ids and would index outside the codebook, so they are
        # zeroed before decoding and their audio is dropped afterwards.
        num_codes = talker_codes.shape[-1]
        talker_sequences = talker_result.sequences[:, :num_codes]
        eos_token_ids = torch.as_tensor(talker_kwargs["eos_token_id"], device=talker_sequences.device).flatten()
        eos_mask = (talker_sequences.unsqueeze(-1) == eos_token_ids).any(dim=-1)
        code_positions = torch.arange(num_codes, device=talker_sequences.device)
        talker_code_lengths = torch.where(eos_mask, code_positions, num_codes).min(dim=-1).values
        talker_codes = talker_codes.masked_fill((code_positions >= talker_code_lengths.unsqueeze(-1)).unsqueeze(1), 0)

        # `code2wav` is causal, so decoding the batch and then cutting each sample at its own length matches
        # decoding that sample alone. A chunk of `n` codes yields slightly fewer than `n * total_upsample` samples,
        # because the causal transposed convolutions drop a fixed number of trailing samples per chunk; that loss is
        # derived from this decode rather than hardcoded, so it holds for any `code2wav` configuration.
        chunk_size = 300
        talker_wavs = self.code2wav.chunked_decode(talker_codes, chunk_size=chunk_size, left_context_size=25)
        samples_per_code = int(self.code2wav.total_upsample)
        num_chunks = (num_codes + chunk_size - 1) // chunk_size
        samples_lost_per_chunk = (num_codes * samples_per_code - talker_wavs.shape[-1]) // num_chunks
        chunks_per_sample = (talker_code_lengths + chunk_size - 1) // chunk_size
        waveform_lengths = talker_code_lengths * samples_per_code - samples_lost_per_chunk * chunks_per_sample

        talker_wavs = [
            wav[..., :length].reshape(-1).float() for wav, length in zip(talker_wavs, waveform_lengths.tolist())
        ]

        return thinker_result.sequences, talker_wavs

    # ================================================================
    # Patch: Qwen3OmniMoeForConditionalGeneration.forward
    # Simplified training path: only forward through thinker; talker +
    # code2wav are skipped (only used in the TTS generate path).
    # ================================================================
    def forward(
        self,
        **kwargs,
    ) -> tuple | Qwen3OmniMoeThinkerCausalLMOutputWithLogProbs:
        return self.thinker(**kwargs)

    # ================================================================
    # Patch: Qwen3OmniMoeForConditionalGeneration.get_position_id_func (NEW)
    # Delegate to the thinker's closure; data pipeline calls the top-level
    # model's get_position_id_func.
    # ================================================================
    def get_position_id_func(self):
        return self.thinker.get_position_id_func()

    # ================================================================
    # Patch: Qwen3OmniMoeForConditionalGeneration.get_metadata_collate_func (NEW)
    # Expose the ViT metadata derivation (cu_seqlens / max_seqlen) to VeOmni's
    # collator as a picklable callable, mirroring get_position_id_func.
    # See .agents/knowledge/multimodal_metadata.md.
    # ================================================================
    def get_metadata_collate_func(self):
        # collate_multimodal_metadata is a module-level helper (defined via
        # add_post_import_block) — a bare function reference is picklable for the
        # DataLoader workers; the temporal-unroll formula needs no model config.
        return collate_multimodal_metadata

    # ================================================================
    # Patch: Qwen3OmniMoeForConditionalGeneration.get_extra_collate_infos (NEW)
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
    # Patch: Qwen3OmniMoeForConditionalGeneration.get_parallel_plan (NEW)
    # Register the VeOmni EP plan for thinker.model.language_model.layers.*.mlp.experts.*
    # on the generated v5 modeling.
    # ================================================================
    def get_parallel_plan(self):
        from .parallel_plan import get_parallel_plan as _get_parallel_plan

        return _get_parallel_plan()


__all__ = [
    "Qwen3OmniMoeForConditionalGeneration",
    "Qwen3OmniMoeThinkerTextModel",
    "Qwen3OmniMoeThinkerForConditionalGeneration",
    "Qwen3OmniMoePreTrainedModel",
    "Qwen3OmniMoePreTrainedModelForConditionalGeneration",
    "Qwen3OmniMoeThinkerTextPreTrainedModel",
]
