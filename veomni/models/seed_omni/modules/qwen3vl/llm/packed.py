"""Qwen3-VL LLM packed training hooks — packed features in, packed hidden out."""

from typing import Any, Dict, Optional

import torch

from veomni.distributed.parallel_state import get_parallel_state
from veomni.distributed.sequence_parallel import gather_outputs, slice_input_tensor, sp_pad

from ....mixins.training_module_mixin import packed_post_forward, packed_pre_forward
from ...base.sp_shard import sp_valid_in_window


class PackedTrainingMixin:
    """Packed hooks for ``qwen3vl_llm`` (AR backbone over packed embeddings)."""

    device: torch.device
    training: bool

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._pack_sp_own_len: Optional[int] = None

    @packed_pre_forward("forward")
    def packed_forward_pre(
        self,
        inputs_embeds: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_length: Optional[int] = None,
        visual_pos_mask: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if inputs_embeds is None or position_ids is None or cu_seqlens is None:
            raise ValueError("Qwen3-VL LLM packed forward: inputs_embeds, position_ids, cu_seqlens are required.")
        from ..packing import ensure_packed_batch_dim

        inputs_embeds = ensure_packed_batch_dim(inputs_embeds).to(device=self.device, non_blocking=True)
        position_ids = position_ids.to(device=self.device, non_blocking=True)
        if position_ids.dim() == 2:
            position_ids = position_ids.unsqueeze(1)
        cu = cu_seqlens.to(device=self.device, non_blocking=True)
        max_length = int(max_length) if max_length is not None else int((cu[1:] - cu[:-1]).max().item())
        # Metering: per-sample packed lengths straight from the collator's
        # `cu_seqlens`, stashed BEFORE any SP slice.
        self.metric_meter_set_seqlens("forward", [int(s) for s in (cu[1:] - cu[:-1]).tolist()])
        full_len = position_ids.size(-1)
        if visual_pos_mask is None:
            visual_pos_masks = torch.zeros(1, full_len, dtype=torch.bool, device=self.device)
            deepstack = inputs_embeds.new_zeros(0, 0, inputs_embeds.size(-1))
        else:
            visual_pos_masks = visual_pos_mask.to(device=self.device, non_blocking=True)
            if visual_pos_masks.dim() == 1:
                visual_pos_masks = visual_pos_masks.unsqueeze(0)
            deepstack = deepstack_visual_embeds
            if deepstack is None:
                deepstack = inputs_embeds.new_zeros(0, 0, inputs_embeds.size(-1))
            else:
                deepstack = deepstack.to(device=self.device, non_blocking=True)

        if get_parallel_state().sp_size > 1:
            ps = get_parallel_state()
            group, sp_size, sp_rank = ps.sp_group, ps.sp_size, ps.sp_rank
            self._pack_sp_own_len = full_len
            pids = sp_pad(position_ids, dim=2, pad_value=0)
            mask = sp_pad(visual_pos_masks, dim=1, pad_value=0)
            padded_len = pids.size(2)
            pad_len = padded_len - self._pack_sp_own_len
            if pad_len > 0:
                tail = torch.tensor([padded_len], dtype=cu.dtype, device=cu.device)
                cu = torch.cat([cu, tail], dim=0)
                max_length = max(max_length, pad_len)
            unit = padded_len // sp_size
            n_before = int(mask[:, : unit * sp_rank].sum().item())
            if ps.skip_sp_gather_between_modules:
                embeds = inputs_embeds
            else:
                embeds = sp_pad(inputs_embeds, dim=1, pad_value=0)
                embeds = slice_input_tensor(embeds, dim=1, padding=False, group=group)
            pids = slice_input_tensor(pids, dim=2, padding=False, group=group)
            mask = slice_input_tensor(mask, dim=1, padding=False, group=group)
            if deepstack is not None and deepstack.numel() > 0:
                k_local = int(mask.sum().item())
                deepstack = deepstack[:, n_before : n_before + k_local, :]
            return dict(
                inputs_embeds=embeds,
                position_ids=pids,
                visual_pos_masks=mask,
                deepstack_visual_embeds=deepstack,
                cu_seq_lens_q=cu,
                cu_seq_lens_k=cu,
                max_length_q=max_length,
                max_length_k=max_length,
            )
        return dict(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack,
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=max_length,
            max_length_k=max_length,
        )

    @packed_post_forward("forward")
    def packed_forward_post(self, **outputs: Any) -> Dict[str, Any]:
        hidden_states = outputs.get("hidden_states")
        ps = get_parallel_state()
        if ps.sp_size > 1:
            if not ps.skip_sp_gather_between_modules:
                hidden_states = gather_outputs(hidden_states, gather_dim=1, group=ps.sp_group)
                hidden_states = hidden_states.narrow(1, 0, self._pack_sp_own_len)
            else:
                valid_rows = sp_valid_in_window(self._pack_sp_own_len, ps.sp_rank, ps.sp_size)
                hidden_states = hidden_states.narrow(1, 0, valid_rows)
        from ..packing import PACKED_HIDDEN, ensure_packed_batch_dim

        return {PACKED_HIDDEN: ensure_packed_batch_dim(hidden_states)}


__all__ = ["PackedTrainingMixin"]
