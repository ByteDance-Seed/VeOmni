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

"""
Base RL Trainer class for distributed RL.

The main difference between BaseRLTrainer and BaseTrainer is that
BaseTrainer: pack and sp slice data in dataloader worker
RLTrainer:
    1. pack and sp slice data in training loop before forward
    2. postforward to gather outputs to get sample-wise logits
"""

from dataclasses import asdict
from typing import Any, Dict, List

import torch
import torch.nn as nn
from transformers.modeling_outputs import ModelOutput

from ..data.data_collator import MainCollator as Preforward
from ..data.data_collator import PostCollator as Postforward
from ..distributed.parallel_state import get_parallel_state, use_parallel_state
from ..distributed.sequence_parallel import gather_outputs
from ..utils import helper
from .base import BaseTrainer, VeOmniArguments, build_dataloader


class BaseRLTrainer(BaseTrainer):
    def __init__(self, args: VeOmniArguments):
        super().__init__(args)
        # ``super().__init__`` builds under its own ``use_parallel_state`` scope
        # and exits it; the collators built here also read the current
        # ParallelState, so re-enter this model's mesh for them.
        with use_parallel_state(self.model.parallel_state):
            self._build_preforward_postforward()

    def _build_preforward_postforward(self):
        """Build preforward and postforward hooks."""
        self.pre_forward = Preforward()
        self.post_forward = Postforward()

    # rewrite: do not build collate_fn in dataloader, as we pack and sp slice data in training loop in preforward
    def _build_dataloader(self):
        """Do not build collate_fn for RL trainer."""
        args: VeOmniArguments = self.args
        dataloader_kwargs = asdict(args.data.dataloader)
        dataloader_type = dataloader_kwargs.pop("type")
        self.train_dataloader = build_dataloader(
            dataloader_type=dataloader_type,
            dataset=self.train_dataset,
            micro_batch_size=args.train.micro_batch_size,
            global_batch_size=args.train.global_batch_size,
            dataloader_batch_size=args.train.dataloader_batch_size,
            max_seq_len=args.data.max_seq_len,
            train_steps=args.train_steps,
            bsz_warmup_ratio=args.train.bsz_warmup_ratio,
            bsz_warmup_init_mbtoken=args.train.bsz_warmup_init_mbtoken,
            dyn_bsz=args.train.dyn_bsz,
            dyn_bsz_runtime=args.train.dyn_bsz_runtime,
            dyn_bsz_count_mode=args.train.dyn_bsz_count_mode,
            dyn_bsz_physical_overflow_ratio=args.train.dyn_bsz_physical_overflow_ratio,
            dyn_bsz_buffer_size=args.data.dyn_bsz_buffer_size,
            seed=args.train.seed,
            build_collate_fn=False,
            save_steps=args.train.checkpoint.save_steps,
            hf_save_steps=args.train.checkpoint.hf_save_steps,
            save_hf_weights=args.train.checkpoint.save_hf_weights,
            save_epochs=args.train.checkpoint.save_epochs,
            **dataloader_kwargs,
        )

    def preforward(self, micro_batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        raw_samples = micro_batch if isinstance(micro_batch, list) else None
        needs_meter_backfill = (
            getattr(self, "environ_meter", None) is not None
            and raw_samples is not None
            and len(raw_samples) > 0
            and all(
                isinstance(sample, dict)
                and "cu_seq_lens_q" not in sample
                and "attention_mask" not in sample
                and "chosen_attention_mask" not in sample
                for sample in raw_samples
            )
        )
        packed_batch = self.pre_forward(micro_batch)
        if needs_meter_backfill:
            meter = self.environ_meter
            batch_seqlens = getattr(meter, "batch_seqlens", None)
            if isinstance(batch_seqlens, list):
                zeros_to_strip = len(raw_samples)
                cleaned = []
                for val in batch_seqlens:
                    if val == 0 and zeros_to_strip > 0:
                        zeros_to_strip -= 1
                    else:
                        cleaned.append(val)
                batch_seqlens[:] = cleaned
                seqlens = helper._compute_seqlens(packed_batch)
                if seqlens == [0] and isinstance(packed_batch.get("input_ids"), torch.Tensor):
                    ids = packed_batch["input_ids"]
                    seqlens = [int(ids.shape[-1])] * (int(ids.shape[0]) if ids.ndim >= 2 else 1)
                batch_seqlens.extend(seqlens)
            if hasattr(meter, "_record_token_stats"):
                if not getattr(meter, "_batch_token_stats", None):
                    meter._batch_token_stats_complete = True
                meter._record_token_stats(packed_batch)
        return super().preforward(packed_batch)

    def postforward(self, outputs: ModelOutput, micro_batch: Dict[str, torch.Tensor]) -> None:
        """Postprocess model outputs after forward pass."""
        outputs = self.post_forward(outputs, micro_batch)

        logits = outputs.logits
        labels = micro_batch["labels"]

        logits = torch.cat(logits, dim=0)

        if get_parallel_state().sp_enabled:
            labels = gather_outputs(labels, gather_dim=-1, group=get_parallel_state().sp_group)
            labels = labels[:, : logits.shape[0]]  # unpad sp_pad
        else:
            labels = nn.functional.pad(labels, (0, 1), value=-100)
            labels = labels[..., 1:].contiguous()

        logits = logits.float()
        shift_labels = labels.view(-1)

        loss = nn.functional.cross_entropy(logits, shift_labels, ignore_index=-100, reduction="mean")

        outputs.loss = loss
        outputs.logits = logits  # logits_list
        return super().postforward(outputs, micro_batch)
