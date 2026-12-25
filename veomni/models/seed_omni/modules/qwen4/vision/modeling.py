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

"""Qwen4 vision tower (ViT + patch merger) as a SeedOmni module."""

from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import torch

from veomni.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from veomni.distributed.sequence_parallel import gather_outputs, sp_pad_and_slice
from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel

from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem, iter_desired_items
from ...module_modeling_base import PretrainedOmniModule
from .configuration import Qwen4VisionEncoderConfig
from .processing import (
    _OMNI_GRID,
    Qwen4VisionImageProcessor,
    Qwen4VisionPreprocessor,
    Qwen4VisionVideoProcessor,
)


class _VisualOutputSlot(NamedTuple):
    item: ConversationItem
    grid: torch.Tensor
    num_merged: int


def pixels_and_grid_from_items(items: list[ConversationItem]) -> Tuple[torch.Tensor, list[list[int]]]:
    pixel_values = torch.cat([it.value for it in items], dim=0)
    grids = [it.meta.get(_OMNI_GRID) for it in items]
    missing = [i for i, grid in enumerate(grids) if grid is None]
    if missing:
        raise ValueError(
            f"pixels_and_grid_from_items: item(s) {missing} carry no {_OMNI_GRID!r}; the vision CPU "
            "preprocessor did not run before this forward."
        )
    return pixel_values, grids


def process_qwen4_visual_items(
    image_items: list[ConversationItem],
    video_items: list[ConversationItem],
    *,
    device: torch.device,
    dtype: torch.dtype,
    spatial_merge_size: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], List[List[int]], List[_VisualOutputSlot]]:
    if not image_items and not video_items:
        return None, None, [], []

    pv_list: list[torch.Tensor] = []
    grid_rows: list[list[int]] = []
    output_slots: List[_VisualOutputSlot] = []
    merge_area = spatial_merge_size**2

    def _add(items: list[ConversationItem]) -> None:
        pixel_values, grids = pixels_and_grid_from_items(items)
        pv_list.append(pixel_values)
        for it, g in zip(items, grids):
            grid_row = [int(x) for x in g]
            grid_rows.append(grid_row)
            output_slots.append(
                _VisualOutputSlot(
                    item=it,
                    grid=torch.tensor(grid_row, dtype=torch.long),
                    num_merged=int(grid_row[0] * grid_row[1] * grid_row[2]) // merge_area,
                )
            )

    if image_items:
        _add(image_items)
    if video_items:
        _add(video_items)

    pixel_values = torch.cat(pv_list, dim=0).to(device=device, dtype=dtype)
    grid_thw = torch.tensor(grid_rows, dtype=torch.long, device=device)
    return pixel_values, grid_thw, grid_rows, output_slots


def build_qwen4_vit_metadata(
    grid_thw_list: list[list[int]],
    spatial_merge_size: int,
) -> Dict[str, Any]:
    cu: list[int] = [0]
    for t, h, w in grid_thw_list:
        frame_len = h * w
        for _ in range(t):
            cu.append(cu[-1] + frame_len)
    max_seqlen = max((c2 - c1 for c1, c2 in zip(cu, cu[1:])), default=0)
    ps = get_parallel_state()
    if ps.sp_enabled:
        merge_area = spatial_merge_size**2
        total = cu[-1]
        scale = ps.sp_size * merge_area
        padded_total = ((total + scale - 1) // scale) * scale
        sp_pad_seq_len = padded_total - total
        if sp_pad_seq_len > 0:
            cu.append(padded_total)
            max_seqlen = max(max_seqlen, sp_pad_seq_len)
    return {
        "grid_thw_list": grid_thw_list,
        "cu_seqlens": torch.tensor(cu, dtype=torch.int32, device="cpu"),
        "max_seqlen": max_seqlen,
    }


def scatter_qwen4_visual_embeds(
    output_slots: List[_VisualOutputSlot],
    embeds: torch.Tensor,
    *,
    sp_rank: int = 0,
    sp_size: int = 1,
) -> None:
    sizes = [slot.num_merged for slot in output_slots]
    if sp_size > 1:
        from ...base.sp_shard import split_sp_sharded_tensor

        embeds_split = split_sp_sharded_tensor(embeds, sizes, sp_rank, sp_size)
    else:
        embeds_split = torch.split(embeds, sizes, dim=0)
    for idx, slot in enumerate(output_slots):
        slot.item.value = embeds_split[idx]
        slot.item.meta["grid_thw"] = slot.grid


class InferenceMixin:
    """FSM ``generate`` for Qwen4 vision tower."""

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if not conversation_list:
            return {"conversation_list": conversation_list}
        image_items = [p for p in conversation_list if p.type == "image" and p.role == "user"]
        video_items = [p for p in conversation_list if p.type == "video" and p.role == "user"]
        if not image_items and not video_items:
            return {"conversation_list": conversation_list}

        merge = self.config.vision_config.spatial_merge_size
        pixel_values, grid_thw, grid_rows, output_slots = process_qwen4_visual_items(
            image_items,
            video_items,
            device=self.device,
            dtype=self.dtype,
            spatial_merge_size=merge,
        )
        vit_metadata = build_qwen4_vit_metadata(grid_rows, merge)
        ps = get_parallel_state()
        sp_enabled = ps.sp_enabled and ps.sp_size > 1
        if sp_enabled:
            merge_area = merge * merge
            own_tokens = pixel_values.shape[0] // merge_area
            pixel_values = sp_pad_and_slice(pixel_values, dim=0, pad_value=0, pad_scale=merge_area)
        image_embeds = self.forward(
            pixel_values=pixel_values,
            image_grid_thw=grid_thw,
            vit_metadata=vit_metadata,
        )["image_embeds"]
        if sp_enabled:
            image_embeds = gather_outputs(image_embeds, gather_dim=0, group=ps.sp_group).narrow(0, 0, own_tokens)
        scatter_qwen4_visual_embeds(output_slots, image_embeds)
        return {"conversation_list": conversation_list}


class TrainingMixin(TrainingModuleMixin):
    config: Qwen4VisionEncoderConfig
    device: torch.device
    dtype: torch.dtype

    def _merged_tokens_per_item(self, item: ConversationItem) -> int:
        grid = (item.meta or {}).get(_OMNI_GRID) or (item.meta or {}).get("grid_thw")
        if grid is None:
            return 0
        values = grid.tolist() if isinstance(grid, torch.Tensor) else list(grid)
        t, h, w = (int(x) for x in values)
        merge_area = int(self.config.vision_config.spatial_merge_size) ** 2
        return int(t * h * w) // merge_area

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None
        self._visual_output_slots: Optional[List[_VisualOutputSlot]] = None
        self._sp_own_len: Optional[int] = None

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        self._conversation_carrier = conversation_list
        image_items = list(iter_desired_items(conversation_list, types=["image"], roles=["user"]))
        video_items = list(iter_desired_items(conversation_list, types=["video"], roles=["user"]))
        real_image_items = [it for it in image_items if not it.is_dummy]
        self.metric_meter_set_seqlens(
            "forward",
            [self._merged_tokens_per_item(it) for it in (*real_image_items, *video_items) if not it.is_dummy],
        )
        dummy = not (real_image_items or video_items)
        if not dummy:
            image_items = real_image_items
        merge = self.config.vision_config.spatial_merge_size
        pixel_values, grid_thw, grid_rows, output_slots = process_qwen4_visual_items(
            image_items,
            video_items,
            device=self.device,
            dtype=self.dtype,
            spatial_merge_size=merge,
        )
        self._visual_output_slots = output_slots
        if pixel_values is None:
            if self.training and is_parallel_state_initialized() and get_parallel_state().fsdp_enabled:
                dummy_in = self.dummy_inputs()
                pixel_values = dummy_in["pixel_values"].to(device=self.device, dtype=self.dtype)
                grid_thw = dummy_in["image_grid_thw"].to(device=self.device)
                vit_metadata = dummy_in["vit_metadata"]
                grid_rows = vit_metadata["grid_thw_list"]
            else:
                return {
                    "pixel_values": None,
                    "image_grid_thw": None,
                    "vit_metadata": None,
                    "is_dummy": True,
                }
        else:
            vit_metadata = build_qwen4_vit_metadata(grid_rows, merge)

        if get_parallel_state().sp_size > 1:
            merge_area = self.config.vision_config.spatial_merge_size**2
            assert merge_area == 4, (
                f"qwen4_vision SP requires spatial_merge_size**2 == 4 to match the ViT pad_scale, got {merge_area}."
            )
            self._sp_own_len = sum(t * h * w for t, h, w in grid_rows) // merge_area
            pixel_values = sp_pad_and_slice(pixel_values, dim=0, pad_value=0, pad_scale=merge_area)
            return {
                "pixel_values": pixel_values,
                "image_grid_thw": grid_thw,
                "vit_metadata": vit_metadata,
            }
        return {
            "pixel_values": pixel_values,
            "image_grid_thw": grid_thw,
            "vit_metadata": vit_metadata,
            "is_dummy": dummy,
        }

    @post_forward("forward")
    def forward_post(
        self,
        image_embeds: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> Dict[str, Any]:
        del image_grid_thw
        ps = get_parallel_state()
        conversation = self._conversation_carrier
        output_slots = self._visual_output_slots
        self._conversation_carrier = None
        self._visual_output_slots = None
        if not output_slots or image_embeds is None:
            return {"conversation_list": conversation}
        if ps.sp_size > 1:
            if ps.skip_sp_gather_between_modules:
                self._sp_own_len = None
                scatter_qwen4_visual_embeds(
                    output_slots,
                    image_embeds,
                    sp_rank=ps.sp_rank,
                    sp_size=ps.sp_size,
                )
                return {"conversation_list": conversation}
            group = ps.sp_group
            image_embeds = gather_outputs(image_embeds, gather_dim=0, group=group)
            image_embeds = image_embeds.narrow(0, 0, self._sp_own_len)
            self._sp_own_len = None

        scatter_qwen4_visual_embeds(output_slots, image_embeds)
        return {"conversation_list": conversation}

    def dummy_inputs(self) -> Dict[str, Any]:
        cfg = self.config.vision_config
        merge = cfg.spatial_merge_size
        t, h, w = 1, 2 * merge, 2 * merge
        pixel_row = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size
        pixel_values = torch.zeros(t * h * w, pixel_row, device=self.device, dtype=self.dtype)
        image_grid_thw = torch.tensor([[t, h, w]], dtype=torch.long, device=self.device)
        vit_metadata = build_qwen4_vit_metadata([[t, h, w]], merge)
        return {"pixel_values": pixel_values, "image_grid_thw": image_grid_thw, "vit_metadata": vit_metadata}


class VisionMeterMixin(MetricMeterMixin):
    config: Qwen4VisionEncoderConfig

    def estimate_flops(self, seqlens: List[int]) -> float:
        cfg = self.config.vision_config
        hidden = cfg.hidden_size
        depth = cfg.depth
        merge_area = int(cfg.spatial_merge_size) ** 2
        num_heads = cfg.num_heads
        head_dim = hidden // num_heads

        raw_seqlens = [max(0, int(s)) * merge_area for s in seqlens]
        raw_tokens = sum(raw_seqlens)
        raw_sq = sum(s * s for s in raw_seqlens)
        merged_tokens = sum(max(0, int(s)) for s in seqlens)

        mlp_n = hidden * cfg.intermediate_size * 2
        attn_linear_n = hidden * (3 * hidden + hidden)
        dense_n = (mlp_n + attn_linear_n) * depth
        dense_flops = 6 * dense_n * raw_tokens
        attn_flops = 12 * raw_sq * head_dim * num_heads * depth

        patch_n = hidden * cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size**2
        patch_flops = 6 * patch_n * raw_tokens

        merged_width = hidden * merge_area
        fc1_n = merged_width * merged_width
        fc2_n = merged_width * cfg.out_hidden_size
        merger_flops = 6 * (fc1_n + fc2_n) * merged_tokens

        return (dense_flops + attn_flops + patch_flops + merger_flops) / 1e12


class Qwen4VisionEncoder(TrainingMixin, VisionMeterMixin, BaseMixin, InferenceMixin, PretrainedOmniModule):
    """Qwen4 vision tower (27-layer ViT + patch merger)."""

    config_class = Qwen4VisionEncoderConfig
    supports_sp_sharded_handoff = True
    image_processor_class = Qwen4VisionImageProcessor
    video_processor_class = Qwen4VisionVideoProcessor
    preprocessor_class = Qwen4VisionPreprocessor
    base_model_prefix = "qwen4_vision"
    main_input_name = "pixel_values"
    _no_split_modules = ["Qwen4ExpVisionBlock"]
    supports_gradient_checkpointing = True
    _supports_sdpa = True

    def __init__(self, config: Qwen4VisionEncoderConfig):
        super().__init__(config)
        self.config = config
        if config.out_hidden_size is not None:
            config.vision_config.out_hidden_size = config.out_hidden_size
        self.visual = Qwen4ExpVisionModel._from_config(self.config.vision_config)
        self._image_processor: Optional[Any] = None
        self._video_processor: Optional[Any] = None
        self.post_init()

    def freeze_model(self) -> None:
        if self.config.freeze:
            self.visual.requires_grad_(False)
            if self.config.out_hidden_size is not None:
                self.visual.merger.requires_grad_(True)

    def _encode(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        vit_metadata: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        out = self.visual(pixel_values.type(self.visual.dtype), grid_thw=image_grid_thw, vit_metadata=vit_metadata)
        return out.pooler_output

    def _dummy_outputs(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        vit_metadata: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        cfg = self.config.vision_config
        merge_area = cfg.spatial_merge_size**2
        grid_rows = (vit_metadata or {}).get("grid_thw_list")
        if grid_rows is not None:
            num_merged = sum(t * h * w for t, h, w in grid_rows) // merge_area
        else:
            num_merged = int(image_grid_thw.prod(dim=1).sum().item()) // merge_area
        return pixel_values.new_zeros(num_merged, cfg.out_hidden_size)

    def forward(
        self,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        vit_metadata: Optional[Dict[str, Any]] = None,
        is_dummy: bool = False,
    ) -> Dict[str, Any]:
        if pixel_values is None or image_grid_thw is None:
            return {
                "image_embeds": None,
                "image_grid_thw": None,
            }
        if is_dummy and not (self.training and is_parallel_state_initialized() and get_parallel_state().fsdp_enabled):
            image_embeds = self._dummy_outputs(pixel_values, image_grid_thw, vit_metadata)
        else:
            image_embeds = self._encode(pixel_values, image_grid_thw, vit_metadata)
        return {
            "image_embeds": image_embeds,
            "image_grid_thw": image_grid_thw,
        }


__all__ = [
    "Qwen4VisionEncoder",
    "build_qwen4_vit_metadata",
    "pixels_and_grid_from_items",
    "process_qwen4_visual_items",
    "scatter_qwen4_visual_embeds",
]
